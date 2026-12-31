# Profiling and validation on the two v2 hours

For measurements on the RX 9060 XT, T4, L4 and A100, see
[Portable GPU validation](#portable-gpu-validation).

The first comparison uses the [original package](https://github.com/danielcadev/gw-matched-filter-engine/tree/39cad6a)
and reports the **median of three fresh processes per case**, in
seconds. The same-session control is an independent checkout of
[8c4bf00](https://github.com/danielcadev/gw-matched-filter-engine/tree/8c4bf00).
The two original measurements provide historical context. Speedups use the
same-session control. [All runs and stage times](timings.csv) include
sampled system load and total device memory in use.

| Input hour | Archived v2 | v2 replay, min / median / max | Package, min / median / max | Replay / package | Wall time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| GW150914 | 11.531 | 12.027 / 12.140 / 12.542 | 10.109 / 10.176 / 10.220 | 1.193× | 16.2% |
| GW190412 | 12.148 | 12.055 / 12.340 / 12.538 | 9.637 / 9.707 / 9.772 | 1.271× | 21.3% |

## Where the wall time went

Each column below is the **single run with the median wall time**. The two
detectors run concurrently. Worker times use the longer worker (L1 in all
six columns). Adding both detector times would double count overlap.
Small differences in sums reflect rounding.

| Stage, seconds | O1 archived | O1 replay | O1 package | O3a archived | O3a replay | O3a package |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Read, file checks and masks | 0.958 | 1.065 | 0.839 | 1.731 | 1.786 | 0.958 |
| Bank creation or memory map | 1.071 | 1.024 | 1.030 | <0.001 | <0.001 | <0.001 |
| Conditioning and PSD | 1.271 | 1.599 | 1.346 | 1.272 | 1.325 | 1.420 |
| Weights, bands and hashes | 0.302 | 0.510 | 0.383 | 0.378 | 0.319 | 0.282 |
| Plans, device setup and upload | 0.182 | 0.177 | 0.143 | 0.169 | 0.152 | 0.141 |
| Warm-up and teardown | 0.043 | 0.068 | 0.061 | 0.036 | 0.030 | 0.042 |
| Frame loop through veto | 6.768 | 6.722 | 5.389 | 7.660 | 7.801 | 5.878 |
| Coincidence, clustering and FAR | 0.267 | 0.272 | 0.254 | 0.225 | 0.231 | 0.234 |
| Remaining process and worker time | 0.669 | 0.703 | 0.731 | 0.678 | 0.695 | 0.752 |
| **Process wall** | **11.531** | **12.140** | **10.176** | **12.148** | **12.340** | **9.707** |

The residual covers startup, imports, backend selection, worker coordination,
output outside measured stages and process exit. v2 writes peaks inside
its frame loop and reads them back for coincidence. The package passes
arrays in memory and writes detailed results at the end. The O1 v2 reader
also checks an older 512 s extract. Both paths hash the full HDF5 files.
The package computes its weighted strain at the end of conditioning. v2
charges this operation to the weights stage. Compare preparation as a whole
when interpreting small changes.

## Two measured changes

1. **Schedule the eight FP64 power bands independently.** The original
   workgroup assigned one wave to each band and waited for the longest one.
   The new kernel writes partial sums from independent 32-lane waves.
   A second kernel combines the sums in the original order. A preliminary
   experiment changed only the sparse refinement in a disposable v2 build.
   Median end-to-end times fell from 12.673 to 11.113 s on O1 and from
   13.176 to 11.694 s on O3a. The 12 trial processes reproduced all ten
   output files per run byte for byte. These `trial-v2` and `trial-split`
   runs used an environment without precompiled Python bytecode. Compare
   within that experiment only. The package also uses this band reduction
   for the dense veto.
2. **Read the requested strain interval directly.** HDF5 decompresses the
   chunks covering the interval and its context. The selected samples span
   3,616 s per site out of 4,096 s on O1 or 8,192 s on O3a. In the same
   package, materializing the whole data set before slicing (`whole`)
   took 10.471 and 10.481 s. Direct reads saved 0.295 and 0.773 s at the
   median. This gain depends on file layout and requested duration.

These comparisons have different controls. Their savings cannot be added
to predict a future run. The package keeps the two pinned HIP buffers and
two streams per detector, the screening guard, and the native slide search.

## Device traces

Separate, single-detector rocprofv3 runs collected kernel, memory-copy
and HIP runtime traces. [Per-detector measurements](kernels.csv) include
the two warm-up transforms. Values here sum the H1 and L1 **kernel
durations** across isolated replays. Dispatches may overlap and profiling
affects scheduling. These times cannot be added to process wall times.

| Accumulated kernel seconds | O1 v2 | O1 package | O3a v2 | O3a package |
| --- | ---: | ---: | ---: | ---: |
| Sparse FP64 refinement | 6.002 | 3.582 | 6.582 | 4.056 |
| Dense χ² | 0 | 0 | 1.739 | 1.023 |
| FP32 products | 2.502 | 1.490 | 1.991 | 1.331 |
| FP32 rocFFT | 2.113 | 2.123 | 2.369 | 2.165 |
| FP64 rocFFT | 0 | 0 | 0.435 | 0.462 |
| Screening | 0.657 | 0.510 | 0.669 | 0.504 |
| All other kernels | 0.277 | 0.105 | 0.970 | 0.882 |

FP64 refinement and the dense veto account for 52.0% and 56.4% of v2
kernel time in these traces. Each detector spent about 11–12 ms in
host-to-device transfers and 3–4 ms in device-to-host transfers. In v2
the frame loop outside timed native submit/finish calls and explicit
peak writes used 11–16 ms per detector, including timing overhead. The
package enters native code once per detector tile. No transfer or Python
loop speedup is inferred from the change in kernel durations.

## Measurement and replay

The shared test host used an AMD Ryzen 7 5700X, Radeon RX 9060 XT (gfx1200),
ROCm 7.2, FFTW 3.3.10, Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, h5py
3.16.0 and LALSuite 8.0.2. Processes used logical CPUs 5 and 6, niceness
10, one thread per detector, single-threaded BLAS and two OpenMP threads
for coincidence. Sampled one-minute system load ranged from 3.25 to 4.71
during the controlled comparison. The filesystem and rocFFT caches were
reused. Runs were sequential. Each round rotated the order of `v2`,
`whole` and `package`, reversing the initial order for O3a.

Use the [quickstart](quickstart.md) to install the package and prepare
the inputs. Run these commands in a fresh analysis directory containing
the inputs and the supplied `measurements/phase2/bank.csv`. The O1 run
synthesizes and checks every row. The O3a run uses the matching NPY bank
prepared once outside the timer. Replace output directories for each trial.

```bash
python - <<'PYTHON'
import numpy as np
from gw_mf_engine import load_bank

with open("hour/bank.npy", "xb") as output:
    np.save(output, load_bank("measurements/phase2/bank.csv"))
PYTHON
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
time taskset -c 5,6 nice -n 10 gw-mf-engine search \
  --h1 hour/H1.h5 --l1 hour/L1.h5 --bank measurements/phase2/bank.csv \
  --start 1126257663 --duration 3600 --exclude 1126259423 1126259503 \
  --backend hip --precision hybrid --details --out o1-run
time taskset -c 5,6 nice -n 10 gw-mf-engine search \
  --h1 phase5_5/H1-early.h5 phase5_5/H1-late.h5 \
  --l1 phase5_5/L1-early.h5 phase5_5/L1-late.h5 --bank hour/bank.npy \
  --start 1239079391 --duration 3600 --exclude-background 1239082223 1239082303 \
  --backend hip --precision hybrid --details --out o3a-run
```

Adapt CPU affinity to the host. Use the
[archived instructions](https://github.com/danielcadev/gw-matched-filter-engine/blob/8c4bf00/REPRODUCE.md)
in a separate checkout for the v2 baseline. Time `phase6_v2/search6.py`
with the hour label, `v2` and a fresh output directory after the builds.
Wall time runs from process creation through exit. Both implementations
process 225 frames × 1,000 templates × 2 detectors. Result verification
is outside the timer.

## Numerical contract

| Input | Live seconds | H1 + L1 peaks | Raw + veto FARs | Slide seconds |
| --- | ---: | ---: | ---: | ---: |
| GW150914 | 3,520 | 866,946 + 983,879 | 504 + 504 | 1,342,120 |
| GW190412 | 3,600 | 844,725 + 997,216 | 415 + 350 | 1,342,120 |

The six timed package runs lost zero peaks and reproduced all **5,319
foreground FARs**, including all tails. The comparison also covered every
peak's veto, ordered cluster members for all 401 shifts, slide exposures,
SNR, reduced χ², reweighted SNR and rank. All saved values in these HIP
hybrid runs matched the corresponding local v2 records exactly.

The regression tests enforce exact discrete fingerprints on CPU, HIP
and CUDA. With reference binaries, the absolute pointwise limits are
`2e-10 + 2e-11 × |reference|` for SNR, reweighted SNR and rank and
`1e-8 + 1e-9 × |reference|` for reduced χ². FP64 implementations may
differ in the last digits. GW190412 remained first after veto with template
658, H1 tick 2,948,267 and L1 tick 2,948,263 relative to GPS 1239079383.
The network SNR was 18.14465556 and the reweighted rank was 17.82377382.
The O1 event interval was masked in the reference experiment. These are
regression replays of known inputs. No new discovery or blind test is claimed.

## Portable GPU validation

All four systems ran the hybrid search from the source published in
[4470e83](https://github.com/danielcadev/gw-matched-filter-engine/tree/4470e8386f497900632355da7099d958831d8bdb).
Each run used the same checksummed H1/L1 inputs, masks and 1,000 templates
for 225 frames per detector. Times are in seconds, with three fresh CLI
processes per hour. We calculated the medians of `wall_s` and `scan_s`
independently.

| GPU | Hour | `wall_s` in run order | Median `wall_s` | Median `scan_s` |
| --- | --- | ---: | ---: | ---: |
| Radeon RX 9060 XT · HIP | GW150914 | 9.936 / 9.979 / 10.087 | 9.979 | 5.175 |
| Radeon RX 9060 XT · HIP | GW190412 | 9.840 / 9.586 / 9.937 | 9.840 | 5.877 |
| Tesla T4 · CUDA | GW150914 | 23.268 / 23.748 / 22.710 | 23.268 | — |
| Tesla T4 · CUDA | GW190412 | 22.348 / 23.092 / 21.703 | 22.348 | — |
| NVIDIA L4 · CUDA | GW150914 | 16.580 / 16.532 / 16.566 | 16.566 | — |
| NVIDIA L4 · CUDA | GW190412 | 15.147 / 15.160 / 15.291 | 15.160 | — |
| NVIDIA A100 40 GB · CUDA | GW150914 | 12.341 / 12.138 / 12.084 | 12.138 | — |
| NVIDIA A100 40 GB · CUDA | GW190412 | 10.161 / 10.253 / 10.206 | 10.206 | — |

**What the clocks measure**

- `wall_s` runs from CLI launch through exit. It includes HDF5 reads and
  hashing, bank preparation, conditioning, GPU setup and warm-up, filtering,
  veto, coincidence, clustering, time slides, FARs and detailed output.
  The GW150914 run builds templates from CSV. GW190412 loads the same bank
  from NPY. Downloads, compilation, NPY conversion and verification fall
  outside the timer.
- `scan_s` is host elapsed time in the [native frame loop](../src/gw_mf_engine/kernels/filter.cu),
  including transfers, screening, refinement and veto. It excludes plan
  setup and warm-up. H1 and L1 overlap, so we take `seconds.scan` from the
  detector with the larger `seconds.total` in each run's `summary.json`.
  The [HIP measurements](portable.csv) use `build=portable` and
  `bytecode=precompiled`.
- **—** means the scan time was not retained. The [benchmark at 4470e83](https://github.com/danielcadev/gw-matched-filter-engine/blob/4470e8386f497900632355da7099d958831d8bdb/benchmark_gpu.py)
  printed only the total time before removing its temporary output.
  That total cannot recover the scan or separate CPU and I/O costs.
  [New runs](quickstart.md#benchmark-and-verify-a-gpu) save both timings.

**Host differences**

The local Ryzen 7 5700X used logical CPUs 5 and 6 with ROCm 7.2. Colab
provided two Xeon vCPUs for the T4 and twelve for each of the L4 and
A100-SXM4-40GB. The Colab runs used nvcc 13.0.88, cuFFT 12 and driver
580.82.07. The local series included a separate full-hour warm-up per
input. Colab ran the three timed repetitions directly.

Virtual CPU scheduling, storage and cache state can change the time spent
reading strain, preparing templates and computing coincidences on the CPU.
The hosts differed along with the GPUs, so a difference in `wall_s` cannot
be attributed to the accelerator or to virtualization alone.

**Parity with v2**

Each GPU matched all 3,692,766 peak identities per pair of hours, with
**zero missing or extra peaks**. Veto decisions, ordered coincidences
across 401 shifts and foreground tail counts agreed. Each GPU reproduced
**5,319/5,319 foreground FARs** exactly. Counting both raw and post-veto
results, each of the three rounds contributed 1,008 rows for GW150914
and 765 for GW190412. SNR, reduced χ², reweighted SNR and rank passed the
[pointwise tolerances](#numerical-contract). GW190412 ranked first after
veto with template 658, network SNR 18.1447 and FAR 0.06438/day.

Each NVIDIA device also passed two fast GPU tests and four full-hour
regressions covering FP64 and hybrid mode on both inputs. The separate
CPU-only installation passed 19 offline tests and four full-hour regressions.
See the [GPU replay instructions](quickstart.md#benchmark-and-verify-a-gpu).

### Same-host HIP control

The AMD check used a fresh build of [the published package](https://github.com/danielcadev/gw-matched-filter-engine/tree/39cad6a)
and the shared HIP/CUDA source on the same Ryzen 7 5700X and RX 9060 XT.
Both used ROCm 7.2, the library versions above, logical CPUs 5 and 6, and the
same two input hours and masks. For each build and hour we ran one warm-up
process, then three timed processes with the order of the builds alternating
by round and hour. The timer covers the installed hybrid CLI through exit,
including detailed result files. Result comparison is outside the timer.
The table shows **minimum / median / maximum** wall seconds. The difference
uses the unrounded portable median minus the control median.

| Hour | 39cad6a (s) | Portable HIP (s) | Difference (s) |
| --- | ---: | ---: | ---: |
| GW150914 | 9.913 / 9.993 / 9.999 | 9.936 / 9.979 / 10.087 | -0.013 |
| GW190412 | 9.701 / 9.836 / 9.852 | 9.586 / 9.840 / 9.937 | +0.004 |

These installations used precompiled Python bytecode, as in the published
benchmark. We retained a separate series in which both installations ran
without bytecode caches. Its median times for GW150914 and GW190412 were
10.942 and 10.448 s for the control and 10.596 and 10.416 s for the port.
[All local runs](portable.csv) include one-minute system load and device
memory use sampled on the shared host. The scan column uses the detector
with the longer worker time. Small timing differences include host activity.

The 26,308 bytes of gfx1200 device instructions were identical in both builds
(SHA-256 of the device ELF `.text` section
`62f314ea05f075bfef4727adf6636477a0cce449f04075bc61c8d1e7f7100bb6`).
All 29 tests passed, including eight CPU and HIP replays covering both
precisions. In each timing series the six portable runs matched all 5,319
foreground FARs and lost zero peaks. All saved peak and coincidence arrays, foreground tables and
401 shift rows agreed with the control. GW190412 remained first after veto.

A separate CUDA 13.5 build linked cuFFT and contained device code for
`sm_75`, `sm_80`, `sm_89` and `sm_90`. A combined wheel also loaded both
extensions on the AMD host. The CUDA timings above come from the native
Colab builds.
