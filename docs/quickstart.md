# Getting started with gw-mf-engine

[![PyPI version](https://img.shields.io/pypi/v/gw-mf-engine.svg)](https://pypi.org/project/gw-mf-engine/) [![Zenodo DOI for all versions](https://zenodo.org/badge/DOI/10.5281/zenodo.25794930.svg)](https://doi.org/10.5281/zenodo.25794930)

```bash
pip install gw-mf-engine
gw-mf-engine search --help
```

For a CPU installation without a compiler, use CPython 3.12 on Linux x86-64
in a virtual environment. The [2.1.0 wheel](https://pypi.org/project/gw-mf-engine/2.1.0/#files)
includes FFTW and the OpenMP runtime. The base package accepts precomputed
spectra. For mass and spin tables, run `pip install 'gw-mf-engine[waveforms]'`.
If pip cannot find a matching wheel, it builds from source and needs the
tools below. GPU backends also require a source build.

Search open strain from two or more detectors for coincident, short gravitational-wave
signals. The command and Python API run the same offline analysis. Start
with CPU FP64 when checking a new bank. The experimental false-alarm rate
(FAR) describes this specific search, its selected background and its cuts.
With the CPU wheel installed, go straight to [Search your data](#search-your-data).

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

The default `strict` search requires a peak from the same template at **every** site.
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
the frame from the whole network. Each selection has its own
background and FAR.

### Combine HL doubles and HLV triples

In the 2.2.0 source build, add `--coincidence combined` to the H1, L1 and
V1 search. The default remains `strict`. Both modes use frames valid at
all three sites. The combined search can keep an H1/L1 double when Virgo
has no compatible peak or fails the veto. To study Virgo outages, run an
H1/L1 search on those intervals separately.

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --v1 V1.h5 \
  --bank templates.npy --backend cpu --coincidence combined --out joint
```

```python
result = search("H1.h5", "L1.h5", "templates.npy", v1="V1.h5",
                backend="cpu", coincidence="combined")
for row in result.candidates[:5]:
    print(row["subnetwork"], row["network_snr"], row["far_per_day"])
```

The engine filters each site once. It forms and clusters HL and HLV
independently with the windows above. In each raw or veto stream, the local
rate is `f = (1 + tail) × 86400 / T` per day. The tail counts equal or
louder slide scores for that specific subnetwork and branch. Its exposure
`T` is in seconds. The two streams have different exposures and correlated
backgrounds.

The reported combined rate is `F = 2 × max(f, 86400 / min(T_HL, T_HLV))`.
The common floor avoids favoring the longer background at zero tail.
Each search receives half of the requested false-alarm budget. This
conservative trials adjustment can discard a double close to a FAR cut.
The rate estimates the search background with finite slides. It does
not measure the exact rate after cross-network clustering.

Within each branch the engine ranks by `1 / F` in days, then keeps at most
one winner within 256 H1 ticks. Equal rates favor HLV, then the higher
local score within a subnetwork, lower template ID and earlier site times.
The winning row retains its own SNR, `tail`, `subnetwork_rank` and
`subnetwork_far_per_day`. A double has empty Virgo fields (`None` in
Python) and uses `h1_l1_lag_ms`. The corrected rate is `far_per_day`.

In combined mode, `slides.csv` labels the pre-merge shift counts with
`subnetwork`. The summary records `slide_seconds` and `subnetworks` by
HL and HLV. Detailed coincidence arrays use the keys and filename stems
`HL_raw`, `HL_veto`, `HLV_raw` and `HLV_veto`. The foreground CSVs and
the Python lists contain the merged winners.

### Replay GW170814 with Virgo

Save the 4,096 s GWOSC files for
[H1](https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/H-H1_GWOSC_4KHZ_R1-1186739814-4096.hdf5),
[L1](https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/L-L1_GWOSC_4KHZ_R1-1186739814-4096.hdf5)
and [V1](https://gwosc.org/eventapi/json/GWTC-1-confident/GW170814/v3/V-V1_GWOSC_4KHZ_R1-1186739814-4096.hdf5)
as `H1.hdf5`, `L1.hdf5` and `V1.hdf5` in the source root. Install the
`waveforms` extra for the 1,000-template bank. This targeted replay keeps
the event in the foreground and excludes 80 s from the background.

```bash
gw-mf-engine search --h1 H1.hdf5 --l1 L1.hdf5 --v1 V1.hdf5 \
  --bank measurements/phase2/bank.csv --start 1186740062 --duration 3600 \
  --exclude-background 1186741822 1186741902 \
  --backend cpu --precision fp64 --out gw170814-run
head -n 2 gw170814-run/candidates.csv
```

Template 13 ranked first among seven post-veto coincidences. The network
SNR was **16.8277** (H1 9.3051, L1 13.4216, V1 4.0556). Virgo was just
above the per-site threshold of 4. No background coincidence reached this
rank in 1,276,240 s of time slides. The reported FAR of **0.06770/day**
is the resolution floor for this search. CPU and Radeon RX 9060 XT
FP64 runs agreed on all 2,458,625 peak IDs, veto decisions and all
14 foreground FARs across the raw and post-veto branches.

## Supply a bank

Row numbers are zero-based template IDs. Pass the file path directly to
`search` or `--bank` to stream the bank. The separate `load_bank` helper
returns the entire matrix and is intended for smaller banks.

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

### Stream a large bank

For a distributed search, see [bank sharding on Slurm](hpc.md). The
source build supports `search --shard k/N` and one `merge-shards` step
for the entire bank, including the time-slide background.

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --bank bank.hdf \
  --bank-chunk-size 256 --backend hip --precision hybrid --out run-large
```

Use `bank_chunk_size=256` in Python. The cap accepts 1–1,024 rows
(default 1,024) on CPU, HIP and CUDA. Smaller blocks reduce memory per
detector. The same command accepts `.npy` files. Each input block is
mapped or synthesized once and shared across detectors. GPU searches
reuse FFT plans and copy the next bank block into a second device buffer
while filtering the current one.

Output order follows fixed groups of 1,024 templates, regardless of
the scan cap. Each detector's `normalized_bank_sha256` covers its complete
normalized bank in row order. The legacy `normalized_tile_sha256` list
is empty for multi-group banks. Coincidences from all groups compete
in the same time slide before clustering and FAR calculation. For larger banks, peaks
are read-only memory maps backed by temporary files. Keep enough **disk**
space for all peaks and unclustered matches. Temporary storage defaults
to the working directory unless `TMPDIR` selects another location.
Use a disk-backed directory. Peak files are released with the last array
reference. Saving `--details` or `--pycbc-hdf` requires additional space.

The working memory bound assumes a fixed observation length, detector
count and block size. Longer stretches need more strain, peak and slide
storage. Split the observation before a site exceeds 2,147,483,647 peaks.
The GPU scan timer includes overlapped copies. Bank preparation and
detector work overlap, so use wall time for throughput.

### PyCBC HDF5 interchange

Use this source build with the `waveforms` extra for PyCBC parameter banks.
The engine reads and writes HDF5 directly with h5py. PyCBC is optional.

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --bank bank.hdf \
  --backend cpu --pycbc-hdf --out run-pycbc
```

The reader recognizes `.hdf`, `.h5` and `.hdf5` files with root-level
`mass1`, `mass2`, `spin1z` and `spin2z` columns. Keep the original bank
to join fields such as `template_hash` by zero-based row ID. The engine
regenerates aligned-spin IMRPhenomD spectra on the fixed grid above.
It warns about a different `approximant` or an `f_lower` above 30 Hz.
For other models or cutoffs, supply precomputed spectra.

`--pycbc-hdf` or `result.write("run-pycbc", pycbc_hdf=True)` adds two kinds of files.

- `H1-triggers.hdf`, `L1-triggers.hdf` and one file per additional site
  contain all peaks under the detector code. Each group has GPS
  `end_time`, `snr`, `template_id`, raw `chisq` and `chisq_dof` (8 bins).
  Recover reduced χ² as `chisq / (2 * chisq_dof - 2)`.
- `coincidences.hdf` contains the post-veto zero-lag `foreground` with
  `template_id`, engine rank `stat`, `network_snr`, `far_per_day` and
  `ifar` in Julian years (`1 / (365.25 * far_per_day)`). Each site's
  `trigger_id` indexes its sorted trigger file. Missing Virgo IDs and
  times are −1 for HL doubles. The FAR comes from the engine's slides.

With PyCBC installed, read these fields directly. The export covers the
listed quantities and excludes unmeasured fields such as coalescence phase.

```python
from pycbc.io.hdf import ForegroundTriggers

fg = ForegroundTriggers(
    "run-pycbc/coincidences.hdf", "bank.hdf",
    sngl_files=["run-pycbc/H1-triggers.hdf", "run-pycbc/L1-triggers.hdf"],
)
print(fg.template_id, fg.get_coincfile_array("ifar"))
```

## Use Python

```python
from gw_mf_engine import load_bank, search

bank = load_bank("templates.npy")
result = search("H1.h5", "L1.h5", bank, backend="cpu", precision="fp64")
print(result.metadata["live_seconds"])
print(result.candidates[:1])
result.write("run-02", details=True)
```

Both interfaces require a new output directory. The default strict search writes the following files.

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

From a source checkout or extracted sdist, use the `waveforms` extra.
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
  --backend cpu --precision fp64 --details --out gw190412-run
```

For a GPU build use `--backend hip` or `--backend cuda` and optionally `--precision hybrid`.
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

Run the tests from the matching source tree with the `waveforms` and `test`
extras installed. The regression command uses the files from the GW190412 replay.

**To reproduce v2, use Python 3.12 with the versions in `environment.lock`.**
The 2.1.0 CPU wheels passed all 35 tests on Python 3.12 and 3.13. Python
3.11 passed the 31 offline tests. With NumPy 2.4.6 and SciPy 1.17.1, its
four full-hour tests failed the preprocessing hash check. In both FP64 and
hybrid mode, 205 L1 SNR values and four raw coincidence scores on GW190412
exceeded the pointwise tolerances. Peak IDs, veto decisions and all 1,773
foreground FARs across the two hours still matched in each mode.
With the GW190412 input arrays prepared under Python 3.12, the 3.11
native filter and coincidence analysis passed all checks in both modes.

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
offline. See [profiling and validation](https://github.com/danielcadev/gw-matched-filter-engine/blob/main/docs/performance.md)
for the measured scope and [contribution guidelines](https://github.com/danielcadev/gw-matched-filter-engine/blob/main/CONTRIBUTING.md)
for development.
