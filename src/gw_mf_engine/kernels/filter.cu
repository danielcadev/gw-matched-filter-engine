// Two pinned slots per detector. The FFT library handles complete rows. Only the
// guarded hybrid path uses sparse FP64 inverse sums to recover the peaks.
#include "peaks.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace {

// Band widths can differ by orders of magnitude. Give every band its own
// independently scheduled wave. Preserve v2's lane order within each sum.
template <class Row>
__global__ void band_sums(const Row *rows, const int *count, const C *h, const C *x, const C *roots,
                          const int *cuts, C *partials) {
    int lane = threadIdx.x;
    for (int a = blockIdx.x; a < 8 * (*count); a += gridDim.x) {
        Row p = rows[a / 8];
        int t = p.tick & 65535, b = 8 * p.k + a % 8;
        const C *wave = h + p.k * STRIDE;
        int lo = cuts[b], hi = a % 8 < 7 ? cuts[b + 1] : M;
        C v{0., 0.};
#pragma unroll 4
        for (int i = lo + lane; i < hi; i += 32) {
            C u = term(wave[i], x[i], roots[((i + LO) * t) & (N - 1)]);
            v.x += u.x;
            v.y += u.y;
        }
        v = sum_wave(v);
        if (!lane) partials[a] = v;
    }
}

// A full FP64 FFT already supplies the complex SNR. For sparse jobs, combine
// the eight partials in the same order as the original hybrid kernel.
template <class Row>
__global__ void statistics(const Row *rows, const int *count, const C *partials,
                           const double *weights, Peak *values, Hit *hits, int base,
                           Status *status) {
    int lane = threadIdx.x;
    for (int i = blockIdx.x; i < *count; i += gridDim.x) {
        Row p = rows[i];
        C v = lane < 8 ? partials[8 * i + lane] : C{0., 0.};
        C z;
        if constexpr (std::is_same_v<Row, Peak>) {
            z = p.z;
        } else {
            C sum = sum_wave(v);
            z = {gpu::broadcast(sum.x), gpu::broadcast(sum.y)};
        }
        double c = 0.;
        if (lane < 8) {
            double w = weights[8 * p.k + lane];
            double r = v.x - w * z.x, s = v.y - w * z.y;
            c = (r * r + s * s) / w;
        }
        for (int delta = 1; delta <= 4; delta *= 2)
            c += gpu::down(c, delta);
        if (!lane) {
            c /= 14.;
            double rho = magnitude(z),
                   rw = c > 1. ? rho * pow((1. + c * c * c) * .5, -1. / 6.) : rho;
            if (!isfinite(rho) || !isfinite(c) || !isfinite(rw)) atomicAdd(&status->bad, 1);
            if constexpr (std::is_same_v<Row, Peak>)
                hits[i] = {p.k, base + p.tick, rho, c, rw};
            else
                values[i] = {p.k, p.tick & 65535, z, rho, c, rw};
        }
    }
}

struct Slot {
    gpu::StreamOwner stream;
    gpu::Transform<float> fft32;
    gpu::Transform<double> fft64;
    C *input, *x, *qd, *zd, *sums;
    F32 *q, *z;
    int *cnt, *ticks, *overflow, *kept, *countsD, *keptD;
    Job *jobs;
    Span *spans;
    Candidate *candidates;
    Peak *seeds, *seedsD, *packed, *values;
    Info *st, *report;
    Hit *out, *hits;
    int base;
    bool live;

    void init(gpu::Memory &mem, int rows, bool hybrid) {
        fft64.init(mem, stream.handle, db);
        mem.pin(input, M);
        mem.pin(report, 1);
        mem.pin(hits, rows * capacity);
        mem.allocate(x, M);
        mem.allocate(qd, db * N);
        mem.allocate(zd, db * N);
        mem.allocate(kept, rows);
        mem.allocate(st, 1);
        mem.allocate(countsD, rows);
        mem.allocate(keptD, rows);
        mem.allocate(candidates, db * max_local);
        mem.allocate(seeds, rows * capacity);
        mem.allocate(seedsD, rows * capacity);
        mem.allocate(packed, rows * capacity);
        mem.allocate(out, rows * capacity);
        mem.allocate(sums, rows * capacity * 8);
        std::vector<int> index(rows);
        std::iota(index.begin(), index.end(), 0);
        mem.allocate(overflow, rows, index.data());
        if (hybrid) {
            fft32.init(mem, stream.handle, rows);
            mem.allocate(q, rows * N);
            mem.allocate(z, rows * N);
            mem.allocate(cnt, rows);
            mem.allocate(ticks, rows * cap);
            mem.allocate(jobs, rows * cap);
            mem.allocate(spans, rows);
            mem.allocate(values, rows * cap);
        }
    }
    void checkpoint() {
        gpu::check_launch();
        gpu::download(report, st, sizeof(Info), stream.handle);
    }
    void wait() {
        gpu::wait(stream.handle);
        if (report->status.bad) throw std::runtime_error("Nonfinite GPU result or peak overflow");
    }
    ~Slot() { stream.drain(); }
};

struct Bank {
    C *h = nullptr;
    F32 *h32 = nullptr;
    int *cuts = nullptr;
    double *weights = nullptr;

    void allocate(gpu::Memory &mem, const Input &a, bool initial) {
        mem.allocate(h, a.rows * STRIDE, initial ? a.wave : nullptr);
        mem.allocate(cuts, a.rows * 8, initial ? a.cuts : nullptr);
        mem.allocate(weights, a.rows * 8, initial ? a.weights : nullptr);
        if (a.hybrid) mem.allocate(h32, a.rows * STRIDE);
    }

    void cast(int rows, gpu::Stream stream) {
        if (h32) {
            cast_bank<<<(rows * STRIDE + 255) / 256, 256, 0, stream>>>(h, h32, rows);
            gpu::check_launch();
        }
    }
};

struct Search {
    gpu::Memory mem;
    Bank bank;
    C *roots;
    int rows;
    bool hybrid;
    Slot slots[2];

    explicit Search(const Input &a) : rows(a.rows), hybrid(a.hybrid) {
        bank.allocate(mem, a, true);
        mem.allocate(roots, N, a.roots);
        for (auto &slot : slots)
            slot.init(mem, rows, hybrid);
        if (hybrid) {
            bank.cast(rows, slots[0].stream.handle);
            gpu::wait(slots[0].stream.handle);
        }
    }

    // Dense rows redo the whole inverse FFT in FP64. No queue is truncated.
    void dense(Slot &u, int count) {
        auto s = u.stream.handle;
        gpu::clear(u.countsD, count * sizeof(int), s);
        for (int j = 0; j < count; j += db) {
            int n = std::min(db, count - j);
            dense_product<<<dim3(N / 256, db), 256, 0, s>>>(bank.h, u.x, u.overflow + j, u.qd, n);
            u.fft64.run(u.qd, u.zd);
            if (!u.live) continue;
            local_maxima<<<dim3(N / 256, n), 256, 0, s>>>(u.zd, u.candidates, u.countsD + j,
                                                          &u.st->status);
            suppress<<<n, 32, 0, s>>>(u.zd, u.candidates, u.countsD + j, j, u.keptD, u.seedsD,
                                      &u.st->status);
        }
        if (u.live) {
            scatter<<<count, 64, 0, s>>>(u.overflow, u.keptD, u.seedsD, u.kept, u.seeds);
            pack_peaks<<<1, tile_size, 0, s>>>(rows, u.kept, u.seeds, u.packed, u.st, u.out, u.base,
                                               false);
            refine(u, u.packed, &u.st->status.n, nullptr);
        }
    }

    template <class Row> void refine(Slot &u, Row *items, int *n, Peak *values) {
        int blocks = std::min(32768, rows * capacity * 8);
        band_sums<<<blocks, 32, 0, u.stream.handle>>>(items, n, bank.h, u.x, roots, bank.cuts, u.sums);
        statistics<<<blocks / 8, 32, 0, u.stream.handle>>>(items, n, u.sums, bank.weights, values, u.out,
                                                    u.base, &u.st->status);
    }

    void submit(Slot &u, const Complex *data, int base, bool live) {
        u.base = base;
        u.live = live;
        auto s = u.stream.handle;
        std::memcpy(u.input, data, M * sizeof(C));
        gpu::upload(u.x, u.input, M * sizeof(C), s);
        gpu::clear(u.st, sizeof(Info), s);
        if (!hybrid) {
            dense(u, rows);
        } else {
            dim3 grid(N / 256, rows);
            product32<<<grid, 256, 0, s>>>(bank.h32, u.x, u.q);
            u.fft32.run(u.q, u.z);
            if (live) {
                gpu::clear(u.cnt, rows * sizeof(int), s);
                screen<<<grid, 256, 0, s>>>(u.z, u.cnt, u.ticks, u.st);
                schedule<<<rows, cap, 0, s>>>(u.cnt, u.ticks, u.jobs, u.spans, u.overflow, u.st);
                refine(u, u.jobs, &u.st->jobs, u.values);
                choose<<<rows, 32, 0, s>>>(u.jobs, u.spans, u.values, u.kept, u.seeds, u.st);
                pack_peaks<<<1, tile_size, 0, s>>>(rows, u.kept, u.seeds, u.packed, u.st, u.out,
                                                   base, true);
            }
        }
        u.checkpoint();
    }

    void finish(Slot &u, Output &result) {
        u.wait();
        if (!u.live) return;
        int d = u.report->dense;
        if (d < 0 || d > rows) throw std::runtime_error("Invalid dense row count");
        if (d) {
            dense(u, d);
            u.checkpoint();
            u.wait();
        }
        int n = u.report->status.n;
        if (n < 0 || n > rows * capacity) throw std::runtime_error("Invalid GPU peak count");
        if (n) {
            gpu::download(u.hits, u.out, n * sizeof(Hit), u.stream.handle);
            u.wait();
            result.hits.insert(result.hits.end(), u.hits, u.hits + n);
        }
    }

    void warmup(const Input &a, Output &result) {
        if (!hybrid) return;
        auto start = Clock::now();
        for (int i = 0; i < 2; ++i)
            submit(slots[i], a.strain + (i % a.frames) * M, 0, false);
        for (auto &slot : slots) finish(slot, result);
        result.warm = elapsed(start);
    }

    template <class Prefetch>
    void scan(const Input &a, Output &result, Prefetch prefetch) {
        auto start = Clock::now();
        for (int i = 0; i < a.frames + 2; ++i) {
            Slot &slot = slots[i % 2];
            if (i >= 2) finish(slot, result);
            if (i < a.frames) submit(slot, a.strain + size_t(i) * M, a.base[i], a.live[i]);
            if (i == 0) prefetch();
        }
        result.scan = elapsed(start);
    }
};

// One pair of bank buffers per detector. Both frame slots read the active
// bank. A third nonblocking stream fills the spare bank during those FFTs.
struct Pipeline final : BankStream {
    std::unique_ptr<Search> state;
    gpu::StreamOwner transfer;
    Bank spare, staging;
    int limit = 0;

    ~Pipeline() override { transfer.drain(); }

    Output step(const Input &a) override {
        Output result;
        auto start = Clock::now();
        gpu::select_device();
        if (!state) {
            if (!a.rows) throw std::invalid_argument("Empty first bank block");
            state = std::make_unique<Search>(a);
            limit = a.rows;
            auto &mem = state->mem;
            spare = {};
            spare.allocate(mem, a, false);
            mem.pin(staging.h, limit * STRIDE);
            mem.pin(staging.cuts, limit * 8);
            mem.pin(staging.weights, limit * 8);
            result.plan = elapsed(start);
            state->warmup(a, result);
            return result;
        }
        if (a.rows > limit || a.hybrid != state->hybrid)
            throw std::invalid_argument("Incompatible bank stream block");
        const size_t waves = size_t(a.rows) * STRIDE * sizeof(C);
        const size_t cuts = size_t(a.rows) * 8 * sizeof(int);
        const size_t weights = size_t(a.rows) * 8 * sizeof(double);
        if (a.rows) {
            std::memcpy(staging.h, a.wave, waves);
            std::memcpy(staging.cuts, a.cuts, cuts);
            std::memcpy(staging.weights, a.weights, weights);
        }
        result.plan = elapsed(start);
        state->scan(a, result, [&] {
            if (!a.rows) return;
            auto s = transfer.handle;
            gpu::upload(spare.h, staging.h, waves, s);
            gpu::upload(spare.cuts, staging.cuts, cuts, s);
            gpu::upload(spare.weights, staging.weights, weights, s);
            spare.cast(a.rows, s);
        });
        // Both frame streams have drained. The upload must finish before
        // swapping device buffers or reusing the pinned host staging area.
        if (a.rows) {
            start = Clock::now();
            gpu::wait(transfer.handle);
            result.plan += elapsed(start);
            std::swap(state->bank, spare);
            state->rows = a.rows;
        } else {
            state.reset();
        }
        return result;
    }
};
} // namespace

bool gpu_available() { return gpu::available(); }

std::unique_ptr<BankStream> make_bank_stream() {
    gpu::select_device();
    return std::make_unique<Pipeline>();
}

Output run_filter(const Input &a) {
    Output result;
    auto start = Clock::now();
    gpu::select_device();
    Search search(a);
    result.plan = elapsed(start);
    search.warmup(a, result);
    search.scan(a, result, [] {});
    return result;
}
