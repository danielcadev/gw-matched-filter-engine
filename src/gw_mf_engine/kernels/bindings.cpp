#include "search.hpp"
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <limits>

namespace py = pybind11;
template <typename T> using Array = py::array_t<T, py::array::c_style>;

template <typename T> static py::array_t<T> owned(std::vector<T> &&values) {
    auto *data = new std::vector<T>(std::move(values));
    py::capsule owner(data, [](void *p) { delete static_cast<std::vector<T> *>(p); });
    return py::array_t<T>(data->size(), data->data(), owner);
}

static py::tuple filter(BankStream *stream, Array<Complex> wave, Array<Complex> x,
                        Array<Complex> roots, Array<int> cuts, Array<double> weights,
                        Array<int> base, Array<bool> live, bool hybrid) {
    if (wave.ndim() != 2 || wave.shape(1) != STRIDE || (!stream && !wave.shape(0)) ||
        wave.shape(0) > tile_size || x.ndim() != 2 || x.shape(1) != M || x.shape(0) < 1 ||
        x.shape(0) > std::numeric_limits<int>::max() / N || roots.size() != N ||
        cuts.size() != wave.shape(0) * 8 || weights.size() != cuts.size() ||
        base.size() != x.shape(0) || live.size() != base.size())
        throw py::value_error("Invalid filter shapes");
    for (int i = 0; i < cuts.size(); ++i) {
        const int c = cuts.data()[i];
        if ((i % 8 == 0 ? c != 0 : c <= cuts.data()[i - 1]) || c >= M || !(weights.data()[i] > 0))
            throw py::value_error("Invalid chi-square bands");
    }
    for (int i = 0; i < base.size(); ++i) {
        if (base.data()[i] < 0 || base.data()[i] > std::numeric_limits<int>::max() - N)
            throw py::value_error("Invalid frame offset");
    }
    Input data{wave.data(),    x.data(),    roots.data(),       cuts.data(),     base.data(),
               weights.data(), live.data(), int(wave.shape(0)), int(x.shape(0)), hybrid};
    Output result;
    auto start = Clock::now();
    {
        py::gil_scoped_release release;
        result = stream ? stream->step(data) : run_filter(data);
    }
    double close = elapsed(start) - result.plan - result.warm - result.scan;
    return py::make_tuple(owned(std::move(result.hits)), result.plan, result.warm, result.scan,
                          close);
}

static py::tuple scan(Array<Complex> wave, Array<Complex> x, Array<Complex> roots, Array<int> cuts,
                      Array<double> weights, Array<int> base, Array<bool> live, bool hybrid) {
    return filter(nullptr, wave, x, roots, cuts, weights, base, live, hybrid);
}

#ifdef GW_GPU_MODULE
PYBIND11_MODULE(GW_GPU_MODULE, m) {
    py::class_<BankStream>(m, "BankStream")
        .def(py::init(&make_bank_stream))
        .def("step", [](BankStream &stream, py::object block, Array<Complex> x, Array<Complex> roots,
                        Array<int> base, Array<bool> live, bool hybrid) {
            Array<Complex> wave(py::array::ShapeContainer{0, STRIDE});
            Array<int> cuts;
            Array<double> weights;
            if (!block.is_none()) {
                using Block = std::tuple<Array<Complex>, Array<int>, Array<double>>;
                std::tie(wave, cuts, weights) = block.cast<Block>();
            }
            return filter(&stream, wave, x, roots, cuts, weights, base, live, hybrid);
        });
    m.def("available", gpu_available);
    m.def("scan", scan);
}
#else
static void check_masks(int k, const Array<bool> &live, const Array<bool> &noise) {
    if (k <= 0 || live.ndim() != 1 || noise.ndim() != 1 || live.size() != noise.size() ||
        live.size() == 0 || live.size() > std::numeric_limits<int>::max() / 1024 - slides)
        throw py::value_error("Invalid coincidence dimensions");
}

static int hit_count(const Array<Hit> &hits) {
    if (hits.ndim() != 1 || hits.size() > std::numeric_limits<int>::max())
        throw py::value_error("Invalid peak dimensions");
    return int(hits.size());
}

PYBIND11_MODULE(_cpu, m) {
    PYBIND11_NUMPY_DTYPE(Hit, k, t, snr, chi, rw);
    PYBIND11_NUMPY_DTYPE(Pair, shift, k, h, l, rank, h_index, l_index);
    m.def("scan", scan);
    m.def("coincidences",
          [](Array<Hit> h, Array<Hit> l, int k, Array<bool> live, Array<bool> noise,
             int window, bool cluster) {
              check_masks(k, live, noise);
              if (window < 0 || window >= 512) throw py::value_error("Invalid coincidence window");
              int nh = hit_count(h), nl = hit_count(l);
              Matches pairs;
              {
                  py::gil_scoped_release release;
                  pairs = coincidences(h.data(), nh, l.data(), nl, k, live.data(), noise.data(),
                                       int(live.size()), window, cluster);
              }
              return py::make_tuple(owned(std::move(pairs.raw)), owned(std::move(pairs.veto)));
          }, py::arg("h"), py::arg("l"), py::arg("k"), py::arg("live"), py::arg("noise"),
          py::arg("window") = 12, py::arg("cluster") = true);
    m.def("network_indices",
          [](const std::vector<Array<Hit>> &peaks, int k, Array<bool> live, Array<bool> noise,
             Array<int> windows) {
              check_masks(k, live, noise);
              auto n = py::ssize_t(peaks.size());
              if (n < 3 || windows.ndim() != 2 || windows.shape(0) != n || windows.shape(1) != n)
                  throw py::value_error("Expected a square matrix of coincidence windows");
              for (py::ssize_t i = 0; i < windows.size(); ++i)
                  if (windows.data()[i] < 0 || windows.data()[i] >= 512)
                      throw py::value_error("Invalid coincidence window");
              std::vector<int> sizes, result;
              std::vector<const Hit *> data;
              for (const auto &site : peaks) {
                  sizes.push_back(hit_count(site));
                  data.push_back(site.data());
              }
              {
                  py::gil_scoped_release release;
                  result = network_indices(data, sizes, k, live.data(), noise.data(),
                                           int(live.size()), windows.data());
              }
              return owned(std::move(result)).reshape({-1, int(n) + 1});
          });
}
#endif
