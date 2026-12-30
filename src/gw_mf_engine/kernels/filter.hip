// Two pinned slots per detector. rocFFT handles complete rows. Only the
// guarded hybrid path uses sparse FP64 inverse sums to recover the peaks.
#include "peaks.hpp"
#include <rocfft/rocfft.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
void check(hipError_t code) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(code));
}
void check(rocfft_status code) {
    if (code != rocfft_status_success)
        throw std::runtime_error("rocFFT status " + std::to_string(int(code)));
}

struct Runtime {
    Runtime() { check(rocfft_setup()); }
    ~Runtime() { rocfft_cleanup(); }
};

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
            z = {__shfl(sum.x, 0, 32), __shfl(sum.y, 0, 32)};
        }
        double c = 0.;
        if (lane < 8) {
            double w = weights[8 * p.k + lane];
            double r = v.x - w * z.x, s = v.y - w * z.y;
            c = (r * r + s * s) / w;
        }
        for (int delta = 1; delta <= 4; delta *= 2)
            c += __shfl_down(c, delta, 32);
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

struct Memory {
    std::vector<void *> device, host;
    template <class T> void allocate(T *&p, size_t n, const void *src = nullptr) {
        check(hipMalloc(&p, n * sizeof(T)));
        device.push_back(p);
        if (src) check(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice));
    }
    template <class T> void pin(T *&p, size_t n) {
        check(hipHostMalloc(&p, n * sizeof(T)));
        host.push_back(p);
    }
    ~Memory() {
        for (auto p : device)
            (void)hipFree(p);
        for (auto p : host)
            (void)hipHostFree(p);
    }
};

struct Transform {
    rocfft_plan plan = nullptr;
    rocfft_execution_info info = nullptr;

    void init(Memory &mem, hipStream_t stream, rocfft_precision prec, int batch) {
        const size_t length = N;
        check(rocfft_plan_create(&plan, rocfft_placement_notinplace,
                                 rocfft_transform_type_complex_inverse, prec, 1, &length, batch,
                                 nullptr));
        check(rocfft_execution_info_create(&info));
        check(rocfft_execution_info_set_stream(info, stream));
        size_t n;
        check(rocfft_plan_get_work_buffer_size(plan, &n));
        if (n) {
            unsigned char *work;
            mem.allocate(work, n);
            check(rocfft_execution_info_set_work_buffer(info, work, n));
        }
    }
    void run(void *in, void *out) { check(rocfft_execute(plan, &in, &out, info)); }
    ~Transform() {
        if (info) rocfft_execution_info_destroy(info);
        if (plan) rocfft_plan_destroy(plan);
    }
};

struct Slot {
    hipStream_t stream = nullptr;
    Transform fft32, fft64;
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

    void init(Memory &mem, int rows, bool hybrid) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        fft64.init(mem, stream, rocfft_precision_double, db);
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
            fft32.init(mem, stream, rocfft_precision_single, rows);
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
        check(hipGetLastError());
        check(hipMemcpyAsync(report, st, sizeof(Info), hipMemcpyDeviceToHost, stream));
    }
    void wait() {
        check(hipStreamSynchronize(stream));
        if (report->status.bad) throw std::runtime_error("Nonfinite HIP result or peak overflow");
    }
    ~Slot() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
        }
    }
};

struct Search {
    Memory mem;
    C *h, *roots;
    F32 *h32;
    int *cuts;
    double *weights;
    int rows;
    bool hybrid;
    Slot slots[2];

    explicit Search(const Input &a) : rows(a.rows), hybrid(a.hybrid) {
        check(hipSetDevice(0));
        static Runtime runtime;
        mem.allocate(h, rows * STRIDE, a.wave);
        mem.allocate(roots, N, a.roots);
        mem.allocate(cuts, rows * 8, a.cuts);
        mem.allocate(weights, rows * 8, a.weights);
        for (auto &slot : slots)
            slot.init(mem, rows, hybrid);
        if (hybrid) {
            mem.allocate(h32, rows * STRIDE);
            auto s = slots[0].stream;
            cast_bank<<<(rows * STRIDE + 255) / 256, 256, 0, s>>>(h, h32, rows);
            check(hipGetLastError());
            check(hipStreamSynchronize(s));
        }
    }

    // Dense rows redo the whole inverse FFT in FP64. No queue is truncated.
    void dense(Slot &u, int count) {
        auto s = u.stream;
        check(hipMemsetAsync(u.countsD, 0, count * sizeof(int), s));
        for (int j = 0; j < count; j += db) {
            int n = std::min(db, count - j);
            dense_product<<<dim3(N / 256, db), 256, 0, s>>>(h, u.x, u.overflow + j, u.qd, n);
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
        band_sums<<<blocks, 32, 0, u.stream>>>(items, n, h, u.x, roots, cuts, u.sums);
        statistics<<<blocks / 8, 32, 0, u.stream>>>(items, n, u.sums, weights, values, u.out,
                                                    u.base, &u.st->status);
    }

    void submit(Slot &u, const Complex *data, int base, bool live) {
        u.base = base;
        u.live = live;
        auto s = u.stream;
        std::memcpy(u.input, data, M * sizeof(C));
        check(hipMemcpyAsync(u.x, u.input, M * sizeof(C), hipMemcpyHostToDevice, s));
        check(hipMemsetAsync(u.st, 0, sizeof(Info), s));
        if (!hybrid) {
            dense(u, rows);
        } else {
            dim3 grid(N / 256, rows);
            product32<<<grid, 256, 0, s>>>(h32, u.x, u.q);
            u.fft32.run(u.q, u.z);
            if (live) {
                check(hipMemsetAsync(u.cnt, 0, rows * sizeof(int), s));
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
        if (n < 0 || n > rows * capacity) throw std::runtime_error("Invalid HIP peak count");
        if (n) {
            check(hipMemcpyAsync(u.hits, u.out, n * sizeof(Hit), hipMemcpyDeviceToHost, u.stream));
            u.wait();
            result.hits.insert(result.hits.end(), u.hits, u.hits + n);
        }
    }
};
} // namespace

bool hip_available() {
    int count = 0;
    return hipGetDeviceCount(&count) == hipSuccess && count > 0;
}

Output run_filter(const Input &a) {
    Output result;
    auto start = Clock::now();
    Search search(a);
    result.plan = elapsed(start);
    start = Clock::now();
    if (a.hybrid) {
        for (int i = 0; i < 2; ++i)
            search.submit(search.slots[i], a.strain + (i % a.frames) * M, 0, false);
        for (auto &slot : search.slots)
            search.finish(slot, result);
    }
    result.warm = elapsed(start);
    start = Clock::now();
    for (int i = 0; i < a.frames + 2; ++i) {
        Slot &slot = search.slots[i % 2];
        if (i >= 2) search.finish(slot, result);
        if (i < a.frames) search.submit(slot, a.strain + size_t(i) * M, a.base[i], a.live[i]);
    }
    result.scan = elapsed(start);
    return result;
}
