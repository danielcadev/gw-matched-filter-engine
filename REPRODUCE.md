# Reproducing the measurements

Run commands in Bash at the checkout root. Use a clean checkout for a new run. The scripts write new results to ignored directories. The [recorded measurements](measurements/) remain separate. The compact verification works without the research environment.

```bash
sha256sum --check --quiet measurements/SHA256SUMS
python3 verify_results.py
```

## Build

The reference machine used Linux, a Ryzen 7 5700X, a Radeon RX 9060 XT (gfx1200), CPython 3.12, GCC 16.2, FFTW 3.3.10, ROCm 7.2.0 and rocFFT 1.0.36. CPU builds require a C++17 compiler, pkg-config and FFTW development files for both precisions. The download and benchmark scripts use curl, GNU coreutils, taskset and Linux process statistics. Keep Python assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment.lock
source env.sh
bash build.sh
python numeric.py
```

The CPU edge test uses synthetic tones at 30 and 450 Hz. Check `edge_check.json` for zero `bad` and `nonfinite` counts. The original protocol and CPU plan are hash-locked. For phases 5 and 5.5 the English plans record the digests of the original local plans. Public checksums cover the published sources and English documents. A local digest does not certify a timestamp.

For GPU runs, make hipcc and the ROCm development libraries available. If needed, set `ROCM_PATH` to the installation prefix before sourcing `env.sh`. The original build used ROCm libraries from a local image. This checkout builds directly against the selected toolchain. Set `GPU_ARCH` for another supported target. Only gfx1200 was measured.

```bash
source env.sh
bash build_gpu.sh
./phase3/smoke
python phase3/gpu.py
```

The benchmark drivers mirror the reference host. They pin H1/L1 workers to logical CPUs 5 and 6, use one compute thread per detector, and read the AMD device counters at `/sys/class/drm/renderD128/device`. The CPU suite also reads the scaling governor for CPU 5. They check for more than 105 GiB free as a shared-host precaution, and pause before starting a pass under memory pressure. The scripts assume these host resources. The CPU filter and the offline table check can be used separately.

## Shortest path to the GW190412 search

After both builds, this run needs only the four adjacent O3a strain files listed in [data.json](phase5_5/data.json). The bank can be regenerated without the five control data sets. Compare its waveform hashes against the recorded bank before starting. The two timed searches use this same precomputed bank.

```bash
sha256sum --check --quiet PLAN.sha256 phase5/code.sha256 phase5_5/PLAN.sha256
python prepare.py --bank-only
cmp hour/bank.csv measurements/phase2/bank.csv
python fetch.py GW190412
nice -n 10 python -u phase5_5/hour55.py
taskset -c 5 nice -n 10 python -u phase5_5/check55.py
```

The driver skips completed paths. It expects a fresh output directory for each new pass. Read `phase5_5/result.json`, `checks.json` and `pycbc.json` in the same directory. The verification step reads the full stored CPU and GPU trigger lists, checks mask membership, recomputes pair scores and inclusive tails, and compares every lag in the event frame to PyCBC. Its extra GPU copies are outside the timing.

## Full sequence for phases 1–5

Each step below uses files produced by earlier steps. Downloads are local HDF5 files from the versioned URLs in [data](data/). The public downloader extracts the same 512 s control slices from complete files. The original preparation used HTTP ranges for these slices. The two complete GW150914 files also supply the long benchmark. The [protocol](PROTOCOL.md) describes the earlier five-control study. Its final packaging instructions apply to that study alone.

### 1–2 · CPU reference, controls and injections

```bash
python fetch.py controls
bash run_cpu.sh all
python bench_summary.py
python phase2_compare.py
python verify_products.py
```

The driver builds both libraries and runs the control replay, numerical checks, preparation, CPU benchmark, long-window search and injection trials. Inspect `logs/` for per-stage output, `bench/passes.csv` for individual timings and `phase2/comparison.json` for differences, including the FP32 threshold crossing.

### 3 · Matched filtering on AMD

```bash
nice -n 10 python -u phase3/timing.py
python phase3/summarize.py
bash phase3/scan.sh
```

The timing driver runs the same inputs on CPU, on GPU with full lag output and on GPU with only a central sample returned. The validation driver saves extra products for the eight-band test. It also prepares the trigger lists used in later cross-checks.

### 4–5 · End-to-end timings and verification

```bash
nice -n 10 python -u phase4/measure.py
python phase4/summary.py
python phase4/verify.py

taskset -c 5 python phase5/test_peaks.py
taskset -c 5 python phase5/test_veto.py
nice -n 10 python -u phase5/bench5.py
python phase5/summarize5.py
python phase5/check5.py
for part in small H1 L1 trials; do
    taskset -c 5 nice -n 10 python -u phase5/validate5.py "$part" || exit 1
done
```

The phase 5 timing table uses `device` for GPU filtering and veto, `gpu` for GPU filtering with host postprocessing, and `cpu` for FFTW. Each pass has a separate directory under `runs/`. The summary uses wall time of overlapping workers. Compare the new `phase5/identities.json` with the [published fingerprints](measurements/phase5/identities.json).

## Conventions

- [engines.py](engines.py) folds normalization and the PSD into the inputs before filtering. The conjugated product is equivalent to `4 Δf conj(h) x / (σ S)`, with `σ² = 4 Δf Σ |h|²/S`. The inverse complex transform is unscaled. [numeric.py](numeric.py) checks all complex lags, retaining the carrier phase. The inclusive bins are 960 through 14,400, so PyCBC receives an exclusive upper cutoff of 450.03125 Hz.
- The bank uses LALSimulation IMRPhenomD. The original 15 templates are followed by 985 distinct mass and aligned-spin combinations. The [CPU plan](PLAN.md) gives the ordering and injection seeds. Batch sizes are 5 and 8 for the two banks.
- [phase2.py](phase2.py) defines the binary single-trigger records, and [coincidence.py](coincidence.py) defines the pairs. Times are integer ticks at 1,024 Hz from the input epoch, GPS 1126257415 for the first hour and 1239079383 for GW190412. The L1 slide is an integer number of seconds.
- A local maximum must survive 0.10 s spacing on the full frame. For reduced χ² above 1, multiply SNR by `[(1 + (χ²red)³)/2]^(-1/6)`. Reject values above 3 in the vetoed branch. [The GPU code](phase5/peaks.hip) returns one veto byte per peak. The host verifies the decisions after timing.
- The prescribed tolerances allow floating-point rounding. Index, ordering, acceptance and FAR checks are exact. Compiler, library and GPU differences can affect threshold crossings or ties. Report differences before drawing timing conclusions.
