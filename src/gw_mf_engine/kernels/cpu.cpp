#include "search.hpp"
#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace {
// Execution is independent per detector. FFTW planning and destruction share state.
std::mutex planner;

struct Filter {
    using Float = std::complex<float>;
    std::vector<Complex> q, z;
    std::vector<Float> q32, z32;
    fftw_plan inverse;
    fftwf_plan screen = nullptr;

    explicit Filter(bool hybrid) : q(N), z(N), q32(hybrid ? N : 0), z32(q32.size()) {
        std::lock_guard<std::mutex> lock(planner);
        inverse = fftw_plan_dft_1d(N, reinterpret_cast<fftw_complex *>(q.data()),
                                   reinterpret_cast<fftw_complex *>(z.data()), FFTW_BACKWARD,
                                   FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
        if (!inverse) throw std::runtime_error("FFTW could not create an inverse plan");
        if (hybrid) {
            screen = fftwf_plan_dft_1d(N, reinterpret_cast<fftwf_complex *>(q32.data()),
                                       reinterpret_cast<fftwf_complex *>(z32.data()), FFTW_BACKWARD,
                                       FFTW_ESTIMATE);
            if (!screen) {
                fftw_destroy_plan(inverse);
                throw std::runtime_error("FFTW could not create a screening plan");
            }
        }
    }
    ~Filter() {
        std::lock_guard<std::mutex> lock(planner);
        fftw_destroy_plan(inverse);
        if (screen) fftwf_destroy_plan(screen);
    }

    // CPU hybrid admits a complete row for FP64 whenever any lag passes the guard.
    bool passes() {
        if (!screen) return true;
        for (int i = LO; i < LO + M; ++i)
            q32[i] = Float(q[i]);
        fftwf_execute(screen);
        bool active = false;
        for (auto v : z32) {
            if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                throw std::runtime_error("Nonfinite FFTW screening output");
            active |= std::norm(v) >= 3.99f * 3.99f;
        }
        return active;
    }

    Hit statistic(const Input &a, int k, int base, int t) const {
        double sum = 0;
        for (int g = 0; g < 8; ++g) {
            int b = k * 8 + g, stop = g == 7 ? M : a.cuts[b + 1];
            Complex part = 0;
            for (int i = a.cuts[b]; i < stop; ++i)
                part += q[LO + i] * a.roots[((LO + i) * t) & (N - 1)];
            const double w = a.weights[b];
            sum += std::norm(part - w * z[t]) / w;
        }
        const double chi = sum / 14, rho = std::abs(z[t]);
        const double rw = chi > 1 ? rho * std::pow((1 + chi * chi * chi) * .5, -1. / 6.) : rho;
        if (!std::isfinite(chi) || !std::isfinite(rw))
            throw std::runtime_error("Nonfinite CPU statistic");
        return {k, base + t, rho, chi, rw};
    }
};

struct Peak {
    double rho;
    int tick;
};

void select_peaks(const std::vector<Complex> &z, std::vector<Peak> &peaks, std::vector<int> &kept) {
    peaks.clear();
    kept.clear();
    for (int t = 0; t < N; ++t) {
        auto v = z[t];
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
            throw std::runtime_error("Nonfinite FFTW output");
        if (t == 0 || t == N - 1 || (std::abs(v.real()) < 2 && std::abs(v.imag()) < 2)) continue;
        const double rho = std::abs(v);
        if (rho < 4 || std::abs(z[t - 1]) >= rho) continue;
        int right = t + 1;
        while (right < N - 1 && std::abs(z[right]) == rho)
            ++right;
        if (std::abs(z[right]) < rho) peaks.push_back({rho, (t + right - 1) / 2});
    }
    std::sort(peaks.begin(), peaks.end(),
              [](Peak a, Peak b) { return a.rho == b.rho ? a.tick > b.tick : a.rho > b.rho; });
    // Suppress on the whole frame, including competitors outside the live center.
    for (auto p : peaks) {
        if (std::none_of(kept.begin(), kept.end(),
                         [&](int t) { return std::abs(t - p.tick) < distance_ticks; }))
            kept.push_back(p.tick);
    }
    std::sort(kept.begin(), kept.end());
}
} // namespace

Output run_filter(const Input &a) {
    Output result;
    auto start = Clock::now();
    Filter filter(a.hybrid);
    std::vector<Peak> peaks;
    std::vector<int> kept;
    result.plan = elapsed(start);
    start = Clock::now();
    for (int j = 0; j < a.frames; ++j) {
        const Complex *x = a.strain + size_t(j) * M;
        for (int k = 0; k < a.rows; ++k) {
            const Complex *h = a.wave + k * STRIDE;
            for (int i = 0; i < M; ++i)
                filter.q[LO + i] = std::conj(h[i]) * x[i];
            if (!filter.passes()) continue;
            fftw_execute(filter.inverse);
            if (!a.live[j]) continue;
            select_peaks(filter.z, peaks, kept);
            for (int t : kept)
                if (t >= begin_tick && t < end_tick)
                    result.hits.push_back(filter.statistic(a, k, a.base[j], t));
        }
    }
    result.scan = elapsed(start);
    return result;
}
