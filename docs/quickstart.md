# Getting started with gw-mf-engine

Search open strain from two or more detectors for coincident, short gravitational-wave
signals. The command and Python API run the same offline analysis. Start
with CPU FP64 when checking a new bank. The experimental false-alarm rate
(FAR) describes this specific search, its selected background and its cuts.

## Install from source

Use a checkout containing `pyproject.toml` or unpack the source distribution.
Run commands from its root. You need Python 3.11 or newer, a C++17 compiler
and FFTW development files for **both** double and single precision
(`fftw3.h`, `libfftw3` and `libfftw3f`). Linux is the tested platform.
OpenMP is optional. The build uses CMake, scikit-build-core and pybind11.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[waveforms,test]' -Ccmake.define.GW_HIP=OFF
gw-mf-engine search --help
```

Use `python -m pip install .` for precomputed spectra. The `waveforms` extra
provides LALSuite for mass tables. The `test` extra provides pytest.
The default build includes HIP when it finds hipcc, rocFFT and the HIP runtime.
For a required GPU build, expose the ROCm toolchain, set `ROCM_PATH` if
necessary and use the target for your GPU. This example selects the tested
Radeon RX 9060 XT target. Make sure the runtime loader can find the ROCm
libraries and the process has GPU access.

```bash
python -m pip install '.[waveforms,test]' -Ccmake.define.GW_HIP=ON -Ccmake.define.GW_ARCH=gfx1200
GW_MF_GPU=hip python -m pytest -q -m 'gpu and not regression'
```

### NVIDIA CUDA

CUDA is opt-in. Install the CUDA toolkit with `nvcc`, cuFFT and a compatible
host compiler. Make the shared libraries visible to the loader. For cloud
or Colab, use a Linux GPU runtime and run shell commands in one terminal
or one `%%bash` cell from the source root with the virtual environment active.
The CPU extension always builds, so the FFTW headers are required here too.
For the reference environment use Python 3.12 and the constraints below.

```bash
python -m pip install -c environment.lock '.[waveforms,test]' \
  -Ccmake.define.GW_HIP=OFF -Ccmake.define.GW_CUDA=ON \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=native
GW_MF_GPU=cuda python -m pytest -q -m 'gpu and not regression'
```

[CMake's `native` setting](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)
requires CMake 3.24+ and a visible device. For a build without a GPU, specify
the compute capability instead, such as `75` for a T4 or `80` for an A100.
To include both GPU extensions, enable `GW_HIP=ON` and `GW_CUDA=ON` in the
same build. `GW_ARCH` applies only to HIP. Each extension loads independently.

## Search your data

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --bank templates.npy \
  --backend cpu --precision fp64 --out run-01
```

Each site can take several files, for example `--h1 a.h5 b.h5`. The program
sorts them by GPS and rejects overlaps within a site. It checks detector,
duration, sample spacing and the common time span. Rates may differ between
sites. Files for a given detector must share a rate. The tested native
rates are 4096 and 16384 Hz. No resampling or gap filling takes place.

- Give `--start` in integer GPS seconds and `--duration` in multiples of 16 s.
  These refer to the scored centers. Supply 8 s of context at both ends.
  Defaults use the first complete common center and as many full centers
  as fit. A pair of 32 s files provides one center.
- A valid frame needs 32 s of finite data at every site and the GWOSC
  `DATA` bit. The reader enforces `CBC_CAT1`, `CBC_CAT2`, `NO_CBC_HW_INJ`
  and `NO_BURST_HW_INJ` where present. Inspect `unavailable_flags` and
  `invalid_gps` in the summary before interpreting results.
- `--exclude A B` removes centers intersecting the half-open interval
  `[A, B)` from all statistics. `--exclude-background A B` removes them only
  from noise estimation and time slides. Both options are repeatable.
  At least one complete joint background center is required.
- `auto` tries HIP, CUDA and CPU in that order. Explicit `hip` and `cuda`
  require the matching extension and a visible device. Errors during a
  search propagate to the caller. The summary records the selected backend.
  `fp64` is the default. `hybrid` screens at SNR 3.99 in FP32. CPU refines
  admitted rows. Both GPUs refine guarded samples with a dense FP64 fallback.
  On CPU, rows with many peaks can make hybrid slower than FP64. The
  safety margin is empirical. Recheck new inputs against FP64.

### Search a detector network

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --v1 V1.h5 \
  --bank templates.npy --backend cpu --details --out hlv
```

```python
from gw_mf_engine import search

result = search(
    detectors={"H1": "H1.h5", "L1": "L1.h5", "V1": "V1.h5"},
    bank="templates.npy", backend="cpu",
)
print(result.metadata["network"]["light_travel_s"])
print(result.candidates[:1])
```

Use `--detector K1 file1.h5 file2.h5` once per additional site. This form
also works on its own, for example `--detector L1 L1.h5 --detector V1 V1.h5`.
The codes must match the HDF5 detector metadata. Built-in H1, H2, L1, V1,
K1, G1, I1 and T1 locations use [LALSuite detector vertices](https://lscsoft.docs.ligo.org/lalsuite/7.26/lal/group___l_a_l_detectors__h.html).
For a new code such as X1, provide its Earth-centred, Earth-fixed position
in metres with `--position X1 X Y Z` or `positions={"X1": (x, y, z)}`.

The search requires a peak from the same template at **every** site.
It tests every pair against the straight-line distance between vertices
divided by 299,792,458 m/s. The largest accepted lag on the 1,024 Hz grid
is the floor of this time in ticks. For H1, L1 and V1 the limits are
10 ticks for H1–L1 and 27 for both Virgo baselines. These are maximum
delays over sky directions. Passing them alone does not establish a common
sky location. **H1 and L1 alone** retain the v2 window of 12 ticks,
including the original timing allowance.

Sites sort by code. For a slide of `s` seconds the search adds `i × s`
to site `i` starting at index zero, so H1, L1 and V1 shift by 0, `s`
and `2s`. Every shifted peak must fall in the intersection of all shifted
live masks. This same intersection gives the exposure. There is no wrap.
The two branches cluster independently within 256 ticks of the first
site's arrival, using the quadrature sum of SNRs or of reweighted SNRs.
The latter requires reduced χ² ≤ 3 at every site. A missing site removes
the frame from the whole network. Run a smaller network separately to
study a subset. Each selection has its own background and FAR.

## Supply a bank

Row numbers are zero-based template IDs. Rows can contain different waveforms
and the bank can have any positive number of rows that fits available memory.
Filtering uses tiles of at most 1,024 templates. Strain, input templates and
returned records must fit in host memory.

| Input | Required content |
| --- | --- |
| NumPy array, `.npy` or HDF5 `templates` dataset | Two-dimensional complex spectra, one template per row. Use 1/32 Hz spacing with 13,441 bins from 30 to 450 Hz inclusive, or a DC-first spectrum covering at least 450 Hz. |
| CSV with a header or HDF5 columns | `mass1,mass2` or `m1,m2` in solar masses. Optional aligned dimensionless `spin1z,spin2z` or common `spin`. Default spins are zero. |

Supply the positive-frequency waveform before conjugation, PSD weighting
or normalization, with coalescence at lag zero. The engine uses only
30–450 Hz. A stored HDF5 `delta_f` attribute on `templates` must agree with
the grid. For mass tables the generator uses IMRPhenomD at 100 Mpc with
zero phase and inclination. An optional CSV `sha256_c128` field enforces a
waveform checksum. Use [the v2 environment versions](https://github.com/danielcadev/gw-matched-filter-engine/blob/8c4bf00/environment.lock)
for exact replay. Convert other waveform models or bank formats into the
spectral matrix first. Each row needs eight nonempty power bands and a
waveform short enough for the 32 s frame and its boundary guards.

## Use Python

```python
from gw_mf_engine import load_bank, search

bank = load_bank("templates.npy")
result = search("H1.h5", "L1.h5", bank, backend="cpu", precision="fp64")
print(result.metadata["live_seconds"])
print(result.candidates[:1])
result.write("run-02", details=True)
```

Both interfaces require a new output directory. They write the following files.

| File | Meaning |
| --- | --- |
| `candidates.csv` | Zero-lag coincidences after the reduced χ² veto, clustered and sorted by reweighted network rank. |
| `raw.csv` | Independently clustered zero-lag coincidences ranked by unweighted network SNR. |
| `slides.csv` | Shift in seconds, overlap exposure and both cluster counts for every shift including zero. |
| `summary.json` | Selected backend, masks, input checksums, PSD and normalized bank hashes, counts and timings. |

`--details` or `details=True` also writes one peak file per site, such as
`V1.npy`, plus `raw.npy` and `veto.npy`. Load them with `numpy.load` and
`allow_pickle=False`. The same
structured arrays are in `result.peaks` and `result.pairs`. Peak fields
`k,t,snr,chi,rw` hold the template row, tick, SNR, reduced χ² and reweighted
SNR. For H1 and L1 alone, fields `shift,k,h,l,rank,h_index,l_index` give the integer slide in
seconds, template, original detector ticks, score and indices into both peak
arrays. GPS is `tick_epoch_gps + tick / 1024`. Lag is H1 minus L1.

Other networks use `shift,k,ticks,rank,indices`. The two array fields give
original ticks and peak indices in `summary.json`'s `network.sites` order.
The summary also records positions, light-travel times, accepted tick
limits and slide multipliers. CSV delays are first site minus second,
using `lag_ms` for a pair or names such as `h1_v1_lag_ms` for larger networks.

## Replay GW190412

The bundled download helper needs `curl` and verifies the four GWOSC files
against their published project checksums. This search uses the complete
hour, the frozen 1,000 rows and the v2 background exclusion.

```bash
python fetch.py GW190412
gw-mf-engine search \
  --h1 phase5_5/H1-early.h5 phase5_5/H1-late.h5 \
  --l1 phase5_5/L1-early.h5 phase5_5/L1-late.h5 \
  --bank measurements/phase2/bank.csv --start 1239079391 --duration 3600 \
  --exclude-background 1239082223 1239082303 \
  --backend hip --precision hybrid --details --out gw190412-run
```

For CUDA use `--backend cuda`. For CPU use `--backend cpu --precision fp64`.
The leading post-veto coincidence
has template 658, network SNR 18.1447 and FAR 0.06437576 per day. The raw
and reweighted scores differ. Changing the span changes both PSD and FAR.

The search finds peaks with SNR ≥ 4 separated by at least 103 ticks, then
keeps the central 16 s. It accepts reduced χ² ≤ 3 in both detectors and
matches the same template within 12 ticks. Clustering uses an inclusive
256-tick H1 radius. The 400 nonzero slides cover ±1 through ±200 s without
wrapping. For each foreground rank, `tail` counts background clusters with
equal or higher rank in the same branch. FAR per day is
`(tail + 1) × 86400 / slide_seconds`. A short run can have a very high
minimum reportable FAR. Reused detector data make slides correlated. Do
not interpret this statistic as an astrophysical probability.

## Benchmark and verify a GPU

Use `cuda` for NVIDIA or `hip` for AMD. Run from the source root after
installing both Python extras. The command below uses the installed CLI.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark_gpu.py cuda --fetch
```

`--fetch` uses `curl` for missing files and checks SHA-256 on all six files.
For an offline run, set `GW_MF_DATA` to a directory containing `hour/H1.h5`,
`hour/L1.h5` and `phase5_5/{H1,L1}-{early,late}.h5`. The source root is
the default. With those files present, `--fetch` verifies them locally.
The benchmark never substitutes CPU or a different GPU for the named backend.

Each of the three repetitions starts a fresh hybrid CLI process. Wall time
includes I/O, both detectors, all 1,000 templates, veto, 400 nonzero shifts,
clustering, FAR and detailed output. The GW150914 run masks the event and
builds its bank from CSV. GW190412 remains in the foreground and uses the
same bank saved as NPY before timing. Downloads, builds, NPY preparation,
verification and temporary file cleanup are outside the timer.

Each verified run appends a row to `bench/hip.csv` or `bench/cuda.csv`
before temporary files are removed. Use `--timings FILE` for another path.
`wall_s` covers the CLI process. `scan_s` measures the native frame loop
through veto for the worker with the longer total time (`scan_site`).
The workers overlap. `outside_scan_s` is the difference, including setup,
I/O, post-processing and any other work outside that interval. These
elapsed times cannot isolate kernel time or CPU utilization.

Each run must reproduce v2 input hashes, all ordered peak IDs and veto bits,
all coincidence IDs and both branches' exact tails and FARs. The two hours
contain 3,692,766 peaks and 1,773 foreground FARs per repetition. GW190412
must rank first after veto with template 658 and network SNR 18.1447.
Any mismatch stops the benchmark. Keep Python assertions enabled. A different
preprocessing stack can change the hashes even before the GPU runs.
Use the [full suite](#test-the-installation) to exercise both precisions.

## Test the installation

```bash
python -m pytest -q -m 'not gpu and not regression'
GW_MF_DATA=. python -m pytest -q -m 'regression and not gpu' -k 190412
```

For the full suite add `hour/H1.h5` and `hour/L1.h5` from `data/hour.json`.
The existing `python fetch.py controls` also fetches four other historical
controls. An existing `hour/bank.npy` is used if present. Otherwise the
tests generate the bank from the supplied CSV. With all six strain files,
a working HIP or CUDA build and both extras installed, run

```bash
GW_MF_DATA=. GW_MF_REQUIRE_GPU=1 python -m pytest -q
```

Set `GW_MF_GPU=hip` or `GW_MF_GPU=cuda` to require a specific vendor.
If the original v2 binary outputs are available, also set `GW_MF_V2_RESULTS`
to the directory containing `150914-1-v2` and `190412-1-v2`. This adds
pointwise numerical checks to the public fingerprints. All tests run
offline. See [profiling and validation](performance.md) for the measured
scope and [contribution guidelines](../CONTRIBUTING.md) for development.
