#pragma once

#include <chrono>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

constexpr int N = 32768, LO = 960, M = 13441, STRIDE = 13448;
constexpr int begin_tick = 8192, end_tick = 24576, distance_ticks = 103;
constexpr int tile_size = 1024, slides = 200;
using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;

struct Hit {
    int k, t;
    double snr, chi, rw;
};
struct Pair {
    int shift, k, h, l;
    double rank;
    int h_index, l_index;
};

struct Input {
    const Complex *wave, *strain, *roots;
    const int *cuts, *base;
    const double *weights;
    const bool *live;
    int rows, frames;
    bool hybrid;
};

struct Output {
    std::vector<Hit> hits;
    double plan = 0, warm = 0, scan = 0;
};

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// A step consumes the previously staged bank. A zero-row input drains it.
struct BankStream {
    virtual ~BankStream() = default;
    virtual Output step(const Input &next) = 0;
};

std::unique_ptr<BankStream> make_bank_stream();
Output run_filter(const Input &data);
bool gpu_available();
struct Matches {
    std::vector<Pair> raw, veto;
};
Matches coincidences(const Hit *h, int nh, const Hit *l, int nl, int k, const bool *live,
                     const bool *noise, int seconds, int window, bool cluster);
std::vector<int> network_indices(const std::vector<const Hit *> &peaks, const std::vector<int> &sizes,
                                 int rows, const bool *live, const bool *noise, int seconds,
                                 const int *windows);
