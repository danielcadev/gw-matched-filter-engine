#include "search.hpp"
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <limits>

namespace py = pybind11;
template <typename T> using Array = py::array_t<T, py::array::c_style>;

template <typename T> static py::array_t<T> owned(std::vector<T> &&values) {
    auto *data = new std::vector<T>(std::move(values));
    py::capsule owner(data, [](void *p) { delete static_cast<std::vector<T> *>(p); });
    return py::array_t<T>(data->size(), data->data(), owner);
}

static py::tuple scan(Array<Complex> wave, Array<Complex> x, Array<Complex> roots, Array<int> cuts,
                      Array<double> weights, Array<int> base, Array<bool> live, bool hybrid) {
    if (wave.ndim() != 2 || wave.shape(1) != STRIDE || wave.shape(0) < 1 ||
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
        result = run_filter(data);
    }
    double close = elapsed(start) - result.plan - result.warm - result.scan;
    return py::make_tuple(owned(std::move(result.hits)), result.plan, result.warm, result.scan,
                          close);
}

#ifdef GW_GPU_MODULE
PYBIND11_MODULE(GW_GPU_MODULE, m) {
    m.def("available", gpu_available);
    m.def("scan", scan);
}
#else
PYBIND11_MODULE(_cpu, m) {
    PYBIND11_NUMPY_DTYPE(Hit, k, t, snr, chi, rw);
    PYBIND11_NUMPY_DTYPE(Pair, shift, k, h, l, rank, h_index, l_index);
    m.def("scan", scan);
    m.def("coincidences",
          [](Array<Hit> h, Array<Hit> l, int k, Array<bool> live, Array<bool> noise) {
              if (k <= 0 || live.size() != noise.size() || live.size() == 0 ||
                  live.size() > std::numeric_limits<int>::max() / 1024 - slides ||
                  h.size() > std::numeric_limits<int>::max() ||
                  l.size() > std::numeric_limits<int>::max())
                  throw py::value_error("Invalid coincidence dimensions");
              Matches pairs;
              {
                  py::gil_scoped_release release;
                  pairs = coincidences(h.data(), int(h.size()), l.data(), int(l.size()), k,
                                       live.data(), noise.data(), int(live.size()));
              }
              return py::make_tuple(owned(std::move(pairs.raw)), owned(std::move(pairs.veto)));
          });
}
#endif
