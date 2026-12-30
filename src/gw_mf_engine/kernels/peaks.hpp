
// HIP peak selection on the v2 time grid. One tile contains at most 1024 rows.
#pragma once
#include "search.hpp"
#include <hip/hip_runtime.h>

struct C {
    double x, y;
};
static_assert(sizeof(C) == sizeof(Complex));
struct Peak {
    int k, tick;
    C z;
    double rho, chi, rw;
};
struct Status {
    int n, bad, ties, plateaus;
};
struct Info {
    Status status;
    int jobs, dense;
};
struct Job {
    int k, tick;
};
struct Span {
    int start, n;
};
struct F32 {
    float x, y;
};
constexpr int cap = 64, db = 8;
constexpr float cut = 3.99f, guard = .021f;
constexpr int capacity = (end_tick - begin_tick + distance_ticks - 1) / distance_ticks;
constexpr int max_local = N / 2;
struct Candidate {
    double rho;
    int tick;
};
__device__ inline double magnitude(C u) { return hypot(u.x, u.y); }

// Find all eligible local maxima, including the parts outside the output mask.
// An even plateau is represented by its earlier midpoint, as in SciPy.
__global__ void local_maxima(const C *z, Candidate *candidates, int *cnt, Status *status) {
    int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const C *row = z + j * N;
    C v = row[i];
    if (!isfinite(v.x) || !isfinite(v.y)) {
        atomicAdd(&status->bad, 1);
        return;
    }
    if (!i || i == N - 1) return;
    // This square lies strictly inside the circle of radius 4.
    if (fabs(v.x) < 2.0 && fabs(v.y) < 2.0) return;
    double rho = magnitude(v);
    if (rho < 4. || magnitude(row[i - 1]) >= rho) return;
    int r = i + 1;
    double right = magnitude(row[r]);
    while (right == rho && r < N - 1)
        right = magnitude(row[++r]);
    if (right >= rho) return;
    if (r > i + 1) atomicAdd(&status->plateaus, 1);
    int at = atomicAdd(cnt + j, 1);
    if (at >= max_local) {
        atomicAdd(&status->bad, 1);
        return;
    }
    candidates[j * max_local + at] = {rho, (i + r - 1) / 2};
}

// One wave per template. A candidate is suppressed only by a *retained*
// stronger peak. An exact priority tie prefers the later tick and is logged.
__global__ void suppress(const C *z, Candidate *candidates, const int *cnt, int first, int *kept,
                         Peak *seeds, Status *status) {
    int j = blockIdx.x, k = first + j, lane = threadIdx.x;
    int n = cnt[j];
    if (n > max_local) {
        if (!lane) kept[k] = 0;
        return;
    }
    Candidate *list = candidates + j * max_local;
    __shared__ int ticks[capacity];
    int selected = 0, previous = -distance_ticks;
    double previous_rho = 0.;
    for (;;) {
        double best = 0.;
        int at = -1;
        for (int i = lane; i < n; i += 32) {
            Candidate c = list[i];
            if (c.rho == 0.) continue;
            if (abs(c.tick - previous) < distance_ticks) {
                if (c.tick != previous && c.rho == previous_rho) atomicAdd(&status->ties, 1);
                list[i].rho = 0.;
            } else if (c.rho > best || (c.rho == best && c.tick > at)) {
                best = c.rho;
                at = c.tick;
            }
        }
        for (int a = 16; a; a /= 2) {
            double y = __shfl_xor(best, a, 32);
            int t = __shfl_xor(at, a, 32);
            if (y > best || (y == best && t > at)) {
                best = y;
                at = t;
            }
        }
        if (at < 0) break;
        previous = at;
        previous_rho = best;
        if (at >= begin_tick && at < end_tick) {
            if (selected >= capacity) {
                if (!lane) atomicAdd(&status->bad, 1);
                break;
            }
            if (!lane) ticks[selected] = at;
            ++selected;
        }
    }
    __syncthreads();
    if (!lane) kept[k] = selected;
    // Restore chronological order deterministically, regardless of atomic arrival.
    for (int a = lane; a < selected; a += 32) {
        int t = ticks[a], pos = 0;
        for (int i = 0; i < selected; i++)
            pos += ticks[i] < t;
        C u = z[j * N + t];
        seeds[k * capacity + pos] = {k, t, u, magnitude(u), 0., 0.};
    }
}

__global__ void dense_product(const C *h, const C *x, const int *index, C *q, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    C v{0., 0.};
    if (j < rows && i >= LO && i < LO + M) {
        C a = h[index[j] * STRIDE + i - LO], b = x[i - LO];
        v = {a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x};
    }
    q[j * N + i] = v;
}
__global__ void scatter(const int *index, const int *count, const Peak *dense, int *kept,
                        Peak *seeds) {
    int j = blockIdx.x, k = index[j];
    if (!threadIdx.x) kept[k] = count[j];
    for (int i = threadIdx.x; i < count[j]; i += blockDim.x) {
        Peak p = dense[j * capacity + i];
        p.k = k;
        seeds[k * capacity + i] = p;
    }
}
__global__ void cast_bank(const C *h, F32 *h32, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * STRIDE) h32[i] = {float(h[i].x), float(h[i].y)};
}
__global__ void product32(const F32 *__restrict__ h, const C *__restrict__ x, F32 *__restrict__ q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    F32 w{0, 0};
    if (i >= LO && i < LO + M) {
        F32 u = h[blockIdx.y * STRIDE + i - LO];
        C b = x[i - LO];
        float r = float(b.x), s = float(b.y);
        w = {u.x * r + u.y * s, u.x * s - u.y * r};
    }
    q[blockIdx.y * N + i] = w;
}
__device__ inline float power(F32 v) { return v.x * v.x + v.y * v.y; }
// Fused dominance test. Only skip a definitely weaker point when
// neither neighbor could be tied. A retained but dominated point can still
// be needed to resolve a near tie with its other neighbor.
__device__ inline int classify(const F32 *row, int t) {
    float a = power(row[t]);
    if (a < cut * cut) return 0;
    if (t == 0 || t == N - 1) return 1;
    float v = sqrtf(a), left = sqrtf(power(row[t - 1])), right = sqrtf(power(row[t + 1]));
    if (v + guard >= fmaxf(left, right)) return 1;
    return (fabsf(v - left) <= guard || fabsf(v - right) <= guard) ? 2 : 0;
}
__global__ void screen(const F32 *z, int *cnt, int *ticks, Info *st) {
    int j = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    const F32 *row = z + j * N;
    if (!isfinite(row[t].x) || !isfinite(row[t].y)) {
        atomicAdd(&st->status.bad, 1);
        return;
    }
    int keep = classify(row, t);
    if (keep) {
        int at = atomicAdd(cnt + j, 1);
        if (at < cap) ticks[j * cap + at] = t | ((keep - 1) << 16);
    }
}
// Reconstruction by rank removes any dependency on atomic ordering. A gap
// of 103 ticks separates components of the distance competition exactly.
__global__ void schedule(const int *cnt, const int *ticks, Job *jobs, Span *spans, int *overflow,
                         Info *st) {
    int k = blockIdx.x, i = threadIdx.x, n = cnt[k];
    if (n > cap) {
        if (!i) {
            overflow[atomicAdd(&st->dense, 1)] = k;
            spans[k] = {0, -1};
        }
        return;
    }
    if (!n) {
        if (!i) spans[k] = {0, 0};
        return;
    }
    __shared__ int sorted[cap];
    __shared__ int lo, hi, base;
    if (i < n) {
        int t = ticks[k * cap + i], pos = 0;
        for (int r = 0; r < n; r++)
            pos += (ticks[k * cap + r] & 65535) < (t & 65535);
        sorted[pos] = t;
    }
    __syncthreads();
    if (!i) {
        int a = 0, b = n;
        while (a < n && (sorted[a] & 65535) < begin_tick)
            ++a;
        while (b > a && (sorted[b - 1] & 65535) >= end_tick)
            --b;
        if (a < b) {
            while (a && (sorted[a] & 65535) - (sorted[a - 1] & 65535) < distance_ticks)
                --a;
            while (b < n && (sorted[b] & 65535) - (sorted[b - 1] & 65535) < distance_ticks)
                ++b;
        }
        lo = a;
        hi = b;
        base = atomicAdd(&st->jobs, b - a);
        spans[k] = {base, b - a};
    }
    __syncthreads();
    if (i >= lo && i < hi) jobs[base + i - lo] = {k, sorted[i]};
}
__device__ inline C sum_wave(C v) {
    for (int s = 16; s; s /= 2) {
        v.x += __shfl_down(v.x, s, 32);
        v.y += __shfl_down(v.y, s, 32);
    }
    return v;
}
__device__ inline C term(C a, C b, C root) {
    double qr = a.x * b.x + a.y * b.y, qi = a.x * b.y - a.y * b.x;
    return {qr * root.x - qi * root.y, qr * root.y + qi * root.x};
}
// One wave per sparse row. A missing adjacent point is either below the
// guarded cut or provably dominated. Resolve all ambiguous neighbors in FP64.
__global__ void choose(const Job *jobs, const Span *spans, const Peak *data, int *kept, Peak *seeds,
                       Info *info) {
    int k = blockIdx.x, lane = threadIdx.x;
    Span r = spans[k];
    if (r.n <= 0) {
        if (!lane) kept[k] = 0;
        return;
    }
    __shared__ int tick[cap], win[cap], index[cap];
    __shared__ double score[cap];
    for (int i = lane; i < r.n; i += 32) {
        tick[i] = jobs[r.start + i].tick & 65535;
        score[i] = data[r.start + i].rho;
    }
    __syncthreads();
    double val[2] = {0., 0.};
    int at[2] = {-1, -1};
    for (int i = lane; i < r.n; i += 32) {
        double rho = score[i];
        int t = tick[i];
        if (rho < 4. || !t || t == N - 1 || jobs[r.start + i].tick > 65535) continue;
        if (i && tick[i - 1] == t - 1 && score[i - 1] >= rho) continue;
        int a = i + 1;
        while (a < r.n && tick[a] == tick[a - 1] + 1 && score[a] == rho)
            ++a;
        if (a < r.n && tick[a] == tick[a - 1] + 1 && score[a] > rho) continue;
        if (tick[a - 1] == N - 1) continue;
        if (a > i + 1) atomicAdd(&info->status.plateaus, 1);
        at[i / 32] = (i + a - 1) / 2;
        val[i / 32] = rho;
    }
    int n = 0;
    for (;;) {
        int idx = val[1] >= val[0] ? 1 : 0;
        double best = val[idx];
        int q = at[idx];
        for (int j = 16; j; j /= 2) {
            double v = __shfl_xor(best, j, 32);
            int b = __shfl_xor(q, j, 32);
            if (v > best || (v == best && b > q)) {
                best = v;
                q = b;
            }
        }
        if (best == 0.) break;
        int t = tick[q];
        if (t >= begin_tick && t < end_tick) {
            if (!lane) {
                win[n] = t;
                index[n] = r.start + q;
            }
            ++n;
        }
        for (int j = 0; j < 2; ++j)
            if (val[j] > 0. && abs(tick[at[j]] - t) < distance_ticks) {
                if (at[j] != q && val[j] == best) atomicAdd(&info->status.ties, 1);
                val[j] = 0.;
            }
    }
    if (!lane) kept[k] = n;
    __syncthreads();
    for (int j = lane; j < n; j += 32) {
        int p = 0;
        for (int i = 0; i < n; i++)
            p += win[i] < win[j];
        seeds[k * capacity + p] = data[index[j]];
    }
}
// The bank fits in one workgroup. Emit peaks in (template, tick) order.
__global__ void pack_peaks(int k, const int *kept, const Peak *seeds, Peak *dense, Info *info,
                           Hit *out, int base, bool ready) {
    if (ready && info->dense) return;
    Status *status = &info->status;
    __shared__ int sum[1024];
    int i = threadIdx.x, n = i < k ? kept[i] : 0;
    sum[i] = n;
    __syncthreads();
    for (int d = 1; d < blockDim.x; d *= 2) {
        int y = i >= d ? sum[i - d] : 0;
        __syncthreads();
        sum[i] += y;
        __syncthreads();
    }
    if (i == k - 1) status->n = sum[i];
    int start = sum[i] - n;
    for (int j = 0; j < n; j++) {
        Peak p = seeds[i * capacity + j];
        if (ready)
            out[start + j] = {i, base + p.tick, p.rho, p.chi, p.rw};
        else
            dense[start + j] = p;
    }
}
