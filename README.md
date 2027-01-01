# GW matched-filter engine

[![PyPI version](https://img.shields.io/pypi/v/gw-mf-engine.svg)](https://pypi.org/project/gw-mf-engine/) [![Zenodo DOI for all versions](https://zenodo.org/badge/DOI/10.5281/zenodo.25794930.svg)](https://doi.org/10.5281/zenodo.25794930)

```bash
pip install gw-mf-engine
gw-mf-engine search --help
```

For the prebuilt CPU wheel on [PyPI](https://pypi.org/project/gw-mf-engine/#files), use CPython 3.12 on Linux x86-64. It bundles FFTW and OpenMP. For mass tables, run `pip install 'gw-mf-engine[waveforms]'`. Other Python versions may require a [source build](docs/quickstart.md#install-from-source). [HIP and CUDA](#enable-gpu-filtering) require a source build.

For exact v2 regressions, use Python 3.12. See the [Python 3.11 preprocessing limitation](docs/quickstart.md#test-the-installation).

`gw-mf-engine` searches for short gravitational-wave signals in GWOSC strain from two or more interferometers. By default, the same template must produce a peak at every selected site. Each candidate includes detector and network signal-to-noise ratios (SNRs), reduced χ² consistency tests, arrival times, pairwise delays and an empirical false-alarm rate (FAR).

**Version 2.2.0 is available from this source tree.** The [2.1.0 wheel on PyPI](https://pypi.org/project/gw-mf-engine/2.1.0/) supports the basic search. Install from source for [combined HL and HLV coincidences](docs/quickstart.md#combine-hl-doubles-and-hlv-triples), [PyCBC HDF5 interchange](docs/quickstart.md#pycbc-hdf5-interchange), [streaming banks](docs/quickstart.md#stream-a-large-bank) and [Slurm sharding](docs/hpc.md).

**Four GPUs, zero missed peaks.** The same hybrid search ranked GW190412 first after veto on the Radeon RX 9060 XT, Tesla T4, NVIDIA L4 and A100 40 GB. Each GPU reproduced **5,319/5,319 foreground FARs** from v2 across two benchmark hours and three repetitions.

[Quickstart](#quickstart) · [Python API and file formats](docs/quickstart.md) · [Package benchmarks](#package-benchmarks) · [Validation](docs/performance.md#numerical-contract) · [Contributing](CONTRIBUTING.md)

Record the installed package version or source commit when reporting a search. The [archived v2 study](#archived-v2-study) and its [version DOI](#cite-v2) describe the earlier benchmark implementation.

## Quickstart

To test the 2.2.0 CPU code, use Python 3.12, a C++17 compiler and the FFTW development files for both precisions. The following commands install this checkout with waveform generation and the test suite.

```bash
git clone https://github.com/danielcadev/gw-matched-filter-engine.git
cd gw-matched-filter-engine
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[waveforms,test]' -Ccmake.define.GW_HIP=OFF -Ccmake.define.GW_CUDA=OFF
gw-mf-engine search --help
python -m pytest -q -m 'not gpu and not regression'
```

### Replay GW190412 on CPU

The download helper uses `curl` and checks the SHA-256 of four public GWOSC files. The 80 s exclusion keeps the event in the foreground while leaving it out of the noise estimate and time-slide background.

```bash
python fetch.py GW190412
gw-mf-engine search \
  --h1 phase5_5/H1-early.h5 phase5_5/H1-late.h5 \
  --l1 phase5_5/L1-early.h5 phase5_5/L1-late.h5 \
  --bank measurements/phase2/bank.csv \
  --start 1239079391 --duration 3600 \
  --exclude-background 1239082223 1239082303 \
  --backend cpu --precision fp64 --out gw190412-run
head -n 2 gw190412-run/candidates.csv
```

With the [reference library versions](environment.lock), the first post-veto row has **template 658**, network SNR **18.1447** and FAR **0.06438/day**. That rate is the resolution floor for this background. `raw.csv` contains the independently ranked pre-veto results, `slides.csv` gives the exposure and counts for each shift, and `summary.json` records input hashes, live intervals and timings. Use a new output directory for each run.

### Use your own data

Supply one or more non-overlapping GWOSC HDF5 files per detector. The search uses complete, jointly valid 32 s frames and scores their central 16 s. Gaps remain excluded. Banks can be complex spectra in NPY or HDF5, or mass and aligned-spin tables in CSV or HDF5. See the [frequency grid and input requirements](docs/quickstart.md#supply-a-bank).

```python
from gw_mf_engine import search

result = search("H1.h5", "L1.h5", "templates.npy", backend="auto", precision="fp64")
print(result.candidates[:1])
result.write("my-search", details=True)
```

To require a coincidence across Hanford, Livingston and Virgo, add the Virgo files.

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --v1 V1.h5 --bank templates.npy \
  --backend cpu --out hlv-search
```

The [network search](docs/quickstart.md#search-a-detector-network) checks the light-travel limit for every pair. H1 and L1 alone retain the archived 12-tick window. In a [three-detector replay of GW170814](docs/quickstart.md#replay-gw170814-with-virgo), the event ranked first after the veto with a network SNR of **16.8277**. The GPU benchmarks below cover H1 and L1.

The 2.2.0 source build also accepts `--coincidence combined` or Python
`coincidence="combined"` with H1, L1 and V1. On jointly valid data this keeps
HL doubles when Virgo has no compatible trigger. The [combined search](docs/quickstart.md#combine-hl-doubles-and-hlv-triples)
uses each subnetwork’s own time slides, adjusts the FAR for two searches
and keeps one winner per 250 ms H1 clustering radius. The default remains
`strict`.

### Stream or distribute a bank

```bash
gw-mf-engine search --h1 H1.h5 --l1 L1.h5 --bank bank.hdf \
  --backend cpu --bank-chunk-size 256 --pycbc-hdf --out streamed
```

For a distributed search, assign each task a zero-based `--shard k/N` or let
Slurm supply the ranks. Run `gw-mf-engine merge-shards` once on all the
worker directories. It restores global template order before clustering and
estimating FAR. In CPU checks, eight shards reproduced all 3,692,766 peaks
and 1,773 foreground FARs across the two reference hours. See the
[HIP and CUDA launch templates](docs/hpc.md). Multi-GPU throughput remains
unmeasured.

### Enable GPU filtering

Start in a source checkout with a fresh environment, a C++17 compiler and the FFTW development files for both precisions. The [same kernels](src/gw_mf_engine/kernels/filter.cu) build with AMD HIP/rocFFT or NVIDIA CUDA/cuFFT. The [adapter](src/gw_mf_engine/kernels/gpu.hpp) handles streams, memory, FFT plans and 32-lane shuffles. CPU coincidence, clustering and FAR are shared. Select the backend at runtime with `--backend auto|cpu|hip|cuda` or the Python `backend` argument. `auto` tries HIP, then CUDA, then CPU. Explicit GPU requests fail if unavailable.

For the tested AMD Radeon RX 9060 XT, expose ROCm and use the following commands. Replace `gfx1200` for other cards.

```bash
python -m pip install '.[waveforms,test]' -Ccmake.define.GW_HIP=ON -Ccmake.define.GW_ARCH=gfx1200
GW_MF_GPU=hip python -m pytest -q -m 'gpu and not regression'
```

For a visible NVIDIA GPU, use Python 3.12 with the pinned library versions, a CUDA toolkit with `nvcc` and cuFFT, and CMake 3.24 or newer for `native`. The last command verifies or downloads six GWOSC files and checks three timed CLI runs per hour against the frozen v2 results.

```bash
python -m pip install -c environment.lock '.[waveforms,test]' -Ccmake.define.GW_HIP=OFF -Ccmake.define.GW_CUDA=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=native
GW_MF_GPU=cuda python -m pytest -q -m 'gpu and not regression'
python benchmark_gpu.py cuda --fetch
```

For a single search, set `--backend hip` or `--backend cuda` and choose a new output directory. FP64 is the default. `--precision hybrid` screens in FP32 and refines in FP64. Validate the margin against FP64 on new inputs. See the [cloud and offline instructions](docs/quickstart.md#benchmark-and-verify-a-gpu).

## Package benchmarks

### Portable GPU results

The [4470e83 source](https://github.com/danielcadev/gw-matched-filter-engine/tree/4470e8386f497900632355da7099d958831d8bdb) searched one hour of H1/L1 data per run with 1,000 templates and 225 frames per detector. Values are medians in seconds from three fresh hybrid CLI processes per hour. The GW150914 signal was masked. GW190412 was included in the foreground and excluded from the background.

| GPU | Host | GW150914 `wall_s` | GW150914 `scan_s` | GW190412 `wall_s` | GW190412 `scan_s` |
|---|---|---:|---:|---:|---:|
| Radeon RX 9060 XT · HIP | Local Ryzen 7 5700X | 9.979 | 5.175 | 9.840 | 5.877 |
| Tesla T4 · CUDA | Colab, 2 vCPUs | 23.268 | — | 22.348 | — |
| NVIDIA L4 · CUDA | Colab, 12 vCPUs | 16.566 | — | 15.160 | — |
| NVIDIA A100 40 GB · CUDA | Colab, 12 vCPUs | 12.138 | — | 10.206 | — |

`wall_s` covers the full CLI from launch through output and exit. `scan_s` measures the GPU frame loop through the χ² veto for the detector worker that took longer overall. **—** means the original CUDA logs retained only the total time. The [current benchmark](docs/quickstart.md#benchmark-and-verify-a-gpu) saves both times to CSV. Colab's virtual CPUs and storage affect file reads, conditioning and post-processing. These times compare complete systems and cannot isolate GPU speed or the cost of virtualization.

The CPU, HIP and CUDA regression tests passed in FP64 and hybrid mode. GW190412 had network SNR **18.1447** and FAR **0.06438/day**. See the [individual timings, host details and parity checks](docs/performance.md#portable-gpu-validation).

### Earlier package comparison with v2

These measurements refer to [the original package commit](https://github.com/danielcadev/gw-matched-filter-engine/tree/39cad6a). Each case filters 225 frames per site against 1,000 templates. The table gives median process wall times over three fresh runs per implementation on a shared Ryzen 7 5700X and Radeon RX 9060 XT. **Speedups use the v2 replay from the same session.** The clock includes startup, local file reads, bank preparation, filtering, veto, coincidence, clustering, 400 time slides, FAR calculation and output. Downloads and builds are separate.

| Input hour | Archived v2 | v2 replay | Package, HIP hybrid | Speedup | Time saved |
|---|---:|---:|---:|---:|---:|
| GW150914, event masked | 11.53 s | 12.14 s | **10.18 s** | **1.19×** | 16.2% |
| GW190412, event included | 12.15 s | 12.34 s | **9.71 s** | **1.27×** | 21.3% |

Two changes account for the main gains. The [shared GPU kernel](src/gw_mf_engine/kernels/filter.cu) schedules the eight FP64 power bands independently and combines their sums in the original order. The [HDF5 reader](src/gw_mf_engine/strain.py) decompresses the chunks covering the requested interval and its context while hashing the complete input files. The GW150914 benchmark regenerates the bank from CSV. The GW190412 benchmark loads a precomputed NPY bank. The quickstart generates the same templates from CSV.

**Validation.** All 28 tests passed on the reference host, including both hours on CPU and HIP at both precisions. Across the two hours, the package reproduced all 3,692,766 single-detector peak identities and veto decisions. All 1,773 foreground FARs per round matched v2 exactly across the raw and post-veto branches. These checks cover the stated inputs and tolerances.

[Stage breakdown and methodology](docs/performance.md) · [All timings](docs/timings.csv) · [GPU traces by detector](docs/kernels.csv) · [Run the regressions](docs/quickstart.md#test-the-installation)

## Archived v2 study

The [v2 source and measurements](https://github.com/danielcadev/gw-matched-filter-engine/tree/8c4bf00) remain available at their original commit. The results below refer to the archived experiments.

**The v2 search processed 24 hours of public O4a data in 4 min 19 s on one Radeon RX 9060 XT.** All three known controls ranked first after veto in their respective hours. Two met the review threshold. In separate one-hour benchmarks, v2 ran **14.95–15.50×** as fast as the two-worker Ryzen 7 5700X reference. These measurements cover one shared machine and a fixed bank of 1,000 templates.

[Reproduce the runs](REPRODUCE.md) · [Inspect the measurements](measurements/) · [Read the search protocol](PROTOCOL.md) · [Cite v2](#cite-v2)

## Check the numbers first

From the checkout root, run the following with standard Python 3. No strain download, numerical packages or GPU are required.

```bash
python3 verify_results.py
```

The script recomputes the headline timings and rates. It checks v2 peak and FAR fingerprints against both FP64 references, rebuilds every O4a post-veto foreground FAR from its tail and exposure, and checks the three PyCBC replay reports. [Full verification](REPRODUCE.md) regenerates the background from strain.

## V2 on the same hardware

One hour of Hanford and Livingston strain involves 450,000 matched filters. The [hybrid GPU path](phase6_v2/hybrid.hip) reduced the median end-to-end time to **11.53 s** on the GW150914 benchmark and **12.15 s** on the GW190412 replay. Both the CPU and phase 5 GPU references were run again in the same session.

| Hour | CPU FP64 | Phase 5 GPU FP64 | V2 hybrid | V2 vs CPU | V2 vs phase 5 | V2 real time |
|---|---:|---:|---:|---:|---:|---:|
| GW150914, event masked | 178.75 s | 19.92 s | **11.53 s** | **15.50×** | 1.73× | 312× |
| GW190412, event included | 181.58 s | 19.26 s | **12.15 s** | **14.95×** | 1.59× | 296× |

These are ratios of medians from [18 completed runs](measurements/phase6_v2/timings.csv), with a rotating order over three rounds. V2 ranged from 11.32–13.17 s and 11.78–12.85 s respectively. One interrupted CPU run was repeated in full. All complete runs count, including the slower ones. The clock includes local input, preparation, two warm frames per site, search, veto, time slides, clustering and FAR output. [Dispersion and host load](measurements/phase6_v2/statistics.json) matter on this shared machine. The historical 23.53 s figure below comes from a separate, single GW190412 run.

- **GPU.** Each detector has two nonblocking HIP streams, pinned host buffers and a resident bank. An FP32 inverse FFT screens at SNR 3.99 for the final cut of 4. Ambiguous neighbors remain eligible. The GPU recomputes candidates from the original FP64 spectra, combining the inverse sum and eight-band χ² with wave reductions and shared memory (LDS). Rows with more than 64 candidates use a full FP64 transform. Final peak spacing, veto and reweighting use FP64.
- **CPU.** [C++ and OpenMP](phase6_v2/pairs.cpp) join peaks on template and time, enforce the masks, cluster by score and count inclusive background tails. With two threads this stage fell from 5.23 s to 0.27 s on the first hour and from 4.75 s to 0.23 s on the second. See the [GPU profile](measurements/phase6_v2/profile.json) and [one- versus two-thread comparison](measurements/phase6_v2/pairs.json).
- **Decisions.** The margin retained 24 samples that would have fallen below an FP32 cut at 4. No eligible maximum was lost among 15,399,058 checked. Peak identities, order, vetoes, pair membership and **5,319/5,319 foreground FARs** agreed with both FP64 references across the three rounds. GW190412 remained first after veto with template 658 and network SNR 18.1447. [Full comparisons](measurements/phase6_v2/checks.json) · [PyCBC event check](measurements/phase6_v2/pycbc-event.json) · [84 injections](measurements/phase6_v2/injections/checks.json).
- **Numerical limit.** In five loud L1 frames of GW190412, [59,499 intermediate FP32 samples](measurements/phase6_v2/final/190412/summary.json) exceeded the original pointwise tolerance. All rows in those frames already took the dense FP64 path. The refined samples passed the frozen FP64 limits. This is empirical coverage of these inputs. The margin has no universal error guarantee.

## O4a · 24 hours on public strain

The frozen v2 search processed **86,400 s of joint H1/L1 live time in 259.01 s** (333.6× real time, 10.8 million template–frame evaluations). The first launch counted. Download, compilation and independent validation were separate. The 24 fresh processes spanned 259.07 s from first start to last exit. The [preselected schedule](measurements/o4a_sweep/metadata/hours.json) combines 22 consecutive October hours with one hour each in September and December. All three blocks passed the joint quality and injection flags, including the real padding. No gap filling or repeated observing time was used.

| Catalog control | Network SNR | Rank after veto in its hour | FAR per day | Below 1/day |
|---|---:|---:|---:|---|
| GW230927_153832 | 19.0327 | 1 | 0.06438 | Yes |
| GW231020_142947 | 10.0328 | 1 | 4.37755 | No |
| GW231226_101520 | 33.2297 | 1 | 0.06438 | Yes |

**No uncatalogued coincidence passed the veto and FAR < 1/day.** Among the remaining 12,373 post-veto coincidences the smallest FAR was 1.80252/day. October's top score had 67 background scores at least as large. The two stronger controls reached the resolution floor of their respective hourly backgrounds.

PyCBC 2.12.1 verified all templates in six detector frames. We also recomputed the three complete control hours with FP64 PyCBC filtering and Python coincidence and background code. All **6,364,353 peak identities and 3,595 foreground FARs** agreed. The other 21 hours received internal checks. Catalog information guided window selection before filtering. This event-enriched sample and its per-hour FARs cannot establish population sensitivity or discovery significance.

[Detailed O4a results](measurements/o4a_sweep/README.md) · [Hourly counts and timing](measurements/o4a_sweep/hours.csv) · [All post-veto coincidences](measurements/o4a_sweep/foreground.csv) · [Independent replays](measurements/o4a_sweep/pycbc-controls.json) · [GWOSC input hashes](measurements/o4a_sweep/metadata/downloads.json)

## Original FP64 measurements


Each pass filters 225 overlapping frames per detector with 1,000 distinct IMRPhenomD templates. The 16 s centers of consecutive 32 s frames cover 3,600 s of wall-clock data. Both sites run concurrently, giving 450,000 template–frame evaluations. The original performance benchmark uses the [GW150914 hour](data/hour.json), GPS [1126257663, 1126261263). Five frames around the known event are excluded from peak selection and the noise estimate, leaving 3,520 s of blind time.

| FP64 search path | Median time | Range, 3 passes | GPU → host per pass | CPU time / path time |
|---|---:|---:|---:|---:|
| C++ / FFTW, two CPU workers | 186.49 s | 183.98–194.54 s | — | 1.00× |
| Phase 4 GPU, peaks and χ² on CPU | 134.54 s | 133.40–135.34 s | 439.45 GiB | 1.39× |
| **Phase 5 GPU, peaks and χ² on device** | **23.78 s** | **21.28–23.83 s** | **58.26 MiB** | **7.84×** |

All three paths were [timed together in phase 5](measurements/phase5/passes.csv), rotating their order across rounds. The [original phase 4 session](measurements/phase4/passes.csv) measured 130.54 s on GPU and 185.64 s on CPU. The clock runs from process launch to exit, including local file reads, conditioning, bank generation, two warm frames, search, coincidence, time slides and writing FARs. Downloads, compilation and independent validation are outside the clock.

Phase 4 sent both the complex time series and the spectral products across PCIe. That meant 450,000 × 32,768 × 2 arrays × 16 bytes. The host then scanned the time series and computed χ². Those two CPU stages accounted for a median **77.29%** of the original phase 4 GPU run. Transfer sizes count explicit device-to-host requests during the scan, excluding warmup. The timings do not isolate PCIe latency.

[Phase 5](phase5/peaks.hip) keeps the arrays on device. It selects peaks across the full frame before applying the center mask, reconstructs spectral products for eight χ² bands, and returns trigger records, veto flags and counters. The CPU handles coincidence, clustering and FAR. This change made the complete search **5.66×** faster than the remeasured phase 4 path. [Trigger, pair and FAR fingerprints](measurements/phase5/identities.json) agreed across all three FP64 paths.

## Held-out recovery of GW190412

Phase 5.5 used a known binary black hole event outside the five original controls. The source and reserved window were known. The [selection rules and cuts](phase5_5/PLAN.md) were fixed before filtering, and the search results stayed hidden until both full-hour runs finished. This tests recovery of a known event with a frozen bank. It does not establish discovery sensitivity.

The [GWOSC v4 catalog](https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190412/v4/) quotes GPS 1239082262.1 to tenths of a second. H1 had a gap later in the event file. We selected the nearest valid hour on the same grid using [consecutive O3a files](phase5_5/data.json), GPS [1239079391, 1239082991). No gaps, repeated data or padding entered the analysis. All 3,600 s contributed at zero lag. We excluded 80 s around the event from the power spectral density (PSD) and background.

| Detector | Peak GPS time, 1/1,024 s grid | SNR | Reduced χ² |
|---|---:|---:|---:|
| H1 | 1239082262.1669921875 | 9.2320 | 0.509189 |
| L1 | 1239082262.1630859375 | 15.6204 | 1.095002 |

- **Network SNR 18.1447**, reweighted score 17.8238. L1 led H1 by 3.90625 ms. Both peaks were within 0.10 s of the catalog time. All three implementations chose the same sample indices and [template 658](measurements/phase2/bank.csv). The template masses and spin identify the search filter. Source parameter estimation is outside this test.
- The event moved from **25th of 415** raw coincidences to **1st of 350** after the veto and reweighting. It was the only survivor below one false alarm per day. **FAR = 0.06438/day**, the smallest value this background can resolve. None of the 130,742 clustered background pairs reached the event score.
- [One pass per route](measurements/phase5_5/result.json) took **23.53 s on GPU** and **191.50 s on CPU**, or **8.14×**. Both loaded the same precomputed bank. This single comparison has no repeat-based uncertainty estimate.
- CPU and GPU agreed on 1,841,941 peak identities, 382,182 vetoes, pair membership and order, and **765/765 foreground FARs** across the two branches. The [four foreground tables](measurements/phase5_5/) retain the unrounded scores and inclusive tail counts.
- [PyCBC 2.12.1](measurements/phase5_5/pycbc.json) independently filtered the 32 s event frame, covering 65,536,000 complex samples per route. The largest GPU–PyCBC difference in reduced χ² **for the event** was **2.22e-16**. The maximum complex error across the frame was 1.04e-14 on GPU and 5.96e-15 on CPU. The local PyCBC check reused the two measured backgrounds for FAR.

## CPU, PyCBC and GPU filter benchmarks

These tests time correlation, a batched inverse FFT and a common output check on preweighted inputs. Peak selection and statistics are excluded. The phase 3 GPU returns every complex lag to the host. Each entry is a median of three passes over the same hour and 1,000 templates.

| Precision | [Phase 2 C++ FFTW](measurements/phase2/passes.csv) | Phase 2 PyCBC CPU | [Phase 3 C++ FFTW](measurements/phase3/runs.csv) | Phase 3 AMD GPU |
|---|---:|---:|---:|---:|
| FP64 | 80.83 s | 89.80 s | 76.61 s | 13.32 s |
| FP32 | 38.61 s | 38.13 s | 39.13 s | 7.74 s |

[PyCBC CPU](engines.py) uses its compiled correlator, reusable buffers and batched FFTW transforms. C++ was faster in FP64 and PyCBC slightly faster in FP32. The FP64 PyCBC median retains a 176.17 s pass under memory pressure. The phase 3 tables also include a `compact` mode returning only one sample per template. It cannot support a host peak search.

PyCBC supports NVIDIA GPUs via [CUDA FFTs](https://pycbc.org/pycbc/latest/html/fft.html) and exposes [CUDA and CuPy schemes](https://pycbc.org/pycbc/latest/html/_modules/pycbc/scheme.html). The tested version has no native AMD ROCm/HIP matched-filter backend. This project implements its own AMD path. **The PyCBC measurements used CPU only.** The archived end-to-end speedups use the C++ CPU pipeline as the baseline. The [CUDA replays](#portable-gpu-results) measured this engine alone.

## Scientific checks and limits

| Test | Recovered | Also passed FAR ≤ 1/day |
|---|---:|---:|
| [Phase 1 catalog controls](measurements/phase1/controls.csv), 15 templates | 5/5 | Recovery test only |
| [Phase 1 in-bank injections](measurements/phase1/efficiency.csv) | 549/600 | 486/600 |
| [Off-grid injections](measurements/phase5/recovery.json), 1,000 templates | 81/84 | 65/84 |

The analysis uses 4,096 Hz strain, 30–450 Hz inclusive, an SNR threshold of 4 per detector, and an eight-band reduced χ² veto above 3. A pair must share a template and have |H1 − L1| ≤ 12 ms. Pairs are ranked by the quadrature sum of reweighted SNRs and clustered within 0.25 s. The bank samples aligned-spin waveforms and has no guaranteed astrophysical coverage.

For each branch, FAR per day is `(1 + number of background scores ≥ candidate score) × 86400 / slide seconds`. Shifting L1 by ±1 through ±200 s without wrapping yields 1,342,120 s of overlap for each hour. The slides reuse real data. The reported floor is a limit of this experiment, and the slide exposure is not independent observing time.

[Pointwise tolerances](PLAN.md) cover complex phase and magnitude, SNR, χ² and rank. FP64 passed the discrete checks. In the phase 2 CPU test, FP32 met continuous tolerances but moved one peak across the SNR cut and changed [42 of 504 vetoed CPU FARs](measurements/phase2/comparison.json) relative to FP64. No final one-per-day classification changed. The hybrid path addresses this threshold issue through guarded screening and FP64 refinement.

## Cite v2

Castrillón Pertuz, Daniel Javier (2026). *GW matched-filter engine — A hybrid AMD GPU and CPU search for gravitational waves in LIGO data* (v2) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25794931](https://doi.org/10.5281/zenodo.25794931)

## Data and license

The [MIT license](LICENSE) covers this project's code. Dependencies retain their own licenses. The [Gravitational Wave Open Science Center](https://gwosc.org/acknowledgement/), a service of the LIGO Scientific Collaboration, Virgo Collaboration and KAGRA, provides the open data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository contains selected catalog fields, source URLs and derived measurements. Strain downloads stay local. See the [O1/O2 data release](https://doi.org/10.1016/j.softx.2021.100658), [O3 data release](https://doi.org/10.3847/1538-4365/acdc9f) and [O4a release](https://gwosc.org/O4/O4a/) ([dataset DOI](https://doi.org/10.7935/kt51-6n86)).
