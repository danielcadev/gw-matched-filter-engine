#include "search.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr int offsets = 2 * slides + 1;
struct Single {
    int t, index;
    double snr, rw;
};
using Bank = std::vector<std::vector<Single>>;
struct Match {
    int k, h, l, ih, il;
    double raw, weighted;
};
using Groups = std::array<std::vector<Match>, offsets>;

Bank group(const Hit *peaks, int n, int rows, int seconds) {
    Bank bank(rows);
    for (int i = 0; i < n; ++i) {
        auto p = peaks[i];
        if (p.k < 0 || p.k >= rows || p.t < 0 || p.t >= seconds * 1024 || !std::isfinite(p.snr) ||
            !std::isfinite(p.chi) || !std::isfinite(p.rw))
            throw std::invalid_argument("Invalid peak");
        auto &list = bank[p.k];
        if (!list.empty() && p.t <= list.back().t)
            throw std::invalid_argument("Peaks must be chronological within each template");
        list.push_back({p.t, i, p.snr, p.chi > 3 ? 0. : p.rw});
    }
    return bank;
}

// The same compensated two-component norm as v2 preserves very close ranks.
double norm2(double a, double b) {
    if (a < b) std::swap(a, b);
    const double aa = a * a, bb = b * b, s = aa + bb, z = std::sqrt(s);
    const double e =
        ((aa - s) + bb) + (std::fma(a, a, -aa) + std::fma(b, b, -bb)) + std::fma(-z, z, s);
    return z + e / (2 * z);
}

// A 12-tick tolerance intersects at most two cyclic 32-tick bins.
void match(int k, const std::vector<Single> &h, const std::vector<Single> &l, const bool *live,
           const bool *noise, int seconds, Groups &result) {
    std::vector<Single> bins[32];
    size_t first[32] = {};
    for (auto y : l)
        bins[(y.t >> 5) & 31].push_back(y);
    for (auto x : h) {
        int lo = (x.t - 12) >> 5, hi = (x.t + 12) >> 5;
        for (int i = lo; i <= hi; ++i) {
            auto &list = bins[i & 31];
            auto &start = first[i & 31];
            while (start < list.size() && list[start].t < x.t - slides * 1024 - 12)
                ++start;
            for (size_t j = start; j < list.size(); ++j) {
                auto y = list[j];
                int diff = x.t - y.t;
                if (diff < -slides * 1024 - 12) break;
                int s = ((diff + slides * 1024 + 512) >> 10) - slides;
                if (std::abs(diff - s * 1024) > 12) continue;
                int u = x.t >> 10, v = y.t >> 10;
                const bool *mask = s ? noise : live;
                if (u - s < 0 || u - s >= seconds || v + s < 0 || v + s >= seconds ||
                    !(mask[u] && mask[v] && mask[u - s] && mask[v + s]))
                    continue;
                double raw = norm2(x.snr, y.snr);
                double w = x.rw == 0 || y.rw == 0           ? 0.
                           : x.rw == x.snr && y.rw == y.snr ? raw
                                                            : norm2(x.rw, y.rw);
                result[s + slides].push_back({k, x.t, y.t, x.index, y.index, raw, w});
            }
        }
    }
}

std::vector<Pair> cluster(const std::vector<Groups> &parts, int i, int seconds, bool veto) {
    std::vector<Pair> pairs, kept;
    size_t count = 0;
    for (auto &p : parts)
        count += p[i].size();
    if (!count) return kept;
    pairs.reserve(count);
    for (auto &p : parts)
        for (auto &m : p[i]) {
            double score = veto ? m.weighted : m.raw;
            if (score > 0.) pairs.push_back({i - slides, m.k, m.h, m.l, score, m.ih, m.il});
        }
    std::sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) {
        if (a.rank != b.rank) return a.rank > b.rank;
        if (a.k != b.k) return a.k < b.k;
        return a.h != b.h ? a.h < b.h : a.l < b.l;
    });
    // At most one accepted H1 time in each 256-tick cell.
    std::vector<int> cell(seconds * 4 + 2, -1024);
    for (const auto &p : pairs) {
        int t = p.h, c = 1 + (t >> 8);
        if (cell[c] >= 0 || std::abs(t - cell[c - 1]) <= 256 || std::abs(t - cell[c + 1]) <= 256)
            continue;
        cell[c] = t;
        kept.push_back(p);
    }
    return kept;
}
} // namespace

Matches coincidences(const Hit *hp, int nh, const Hit *lp, int nl, int rows, const bool *live,
                     const bool *noise, int seconds) {
    auto h = group(hp, nh, rows, seconds), l = group(lp, nl, rows, seconds);
    std::vector<Groups> parts(2);
#pragma omp parallel for num_threads(2) schedule(static)
    for (int k = 0; k < rows; ++k) {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        match(k, h[k], l[k], live, noise, seconds, parts[thread]);
    }
    std::array<Matches, offsets> groups;
#pragma omp parallel for num_threads(2) schedule(dynamic, 4)
    for (int i = 0; i < offsets; ++i) {
        groups[i].raw = cluster(parts, i, seconds, false);
        groups[i].veto = cluster(parts, i, seconds, true);
    }
    Matches out;
    for (auto &g : groups) {
        out.raw.insert(out.raw.end(), g.raw.begin(), g.raw.end());
        out.veto.insert(out.veto.end(), g.veto.begin(), g.veto.end());
    }
    return out;
}
