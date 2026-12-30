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

## V2 · build and replay

Activate the environment above and run the CPU and GPU builds first. The v2 kernels reuse the phase 5 source. The HIP implementation assumes 32-lane waves. Use the measured target for direct comparisons. The public manifests cover portable source files, settings, plans and tables. Locally compiled binaries and downloaded strain are excluded from Git.

```bash
set -eo pipefail
source phase6_v2/env.sh
sha256sum --check --quiet phase6_v2/{PLAN,code,validation}.sha256
bash phase6_v2/build_cpu.sh
bash phase6_v2/build_gpu.sh
bash phase6_v2/tests/boundaries.sh
```

For a single v2 recovery run, generate the bank and fetch the four GW190412 files as above. This example has a separate output folder so it does not enter the benchmark.

```bash
source phase6_v2/env.sh
mkdir phase6_v2/runs/190412-smoke
taskset -c 5,6 nice -n 10 python -u phase6_v2/search6.py 190412 v2 phase6_v2/runs/190412-smoke
head -2 phase6_v2/runs/190412-smoke/veto.csv
```

The recorded first row uses template 658, ticks 2948267 and 2948263 and tail 0. The full comparison requires the regenerated phase 1–5 results **and** the phase 5.5 CPU, GPU and verification products above. The diagnostic uses the phase 5 and 5.5 reference streams. Run it once on a fresh output tree before the final checks.

```bash
source phase6_v2/env.sh
taskset -c 5,6 nice -n 10 python -u phase6_v2/audit6.py final
taskset -c 5,6 nice -n 10 python -u phase6_v2/bench6.py
bash phase6_v2/verify6.sh
```

The 18 fresh processes rotate the three paths across two hours and three rounds. Completed runs are skipped on restart. Inspect `phase6_v2/timings.csv`, `statistics.json` and `checks.json`. Optional profiling uses `phase6_v2/profile6.py` and `phase6_v2/test_pairs.py` under the same affinity, outside the benchmarks. These scripts do not change the measured [configuration](phase6_v2/config.json).

## O4a · fixed 24-hour sweep

This replay requires the builds, bank and environment, but runs independently of the older benchmark outputs. Read the [selection plan](o4a_sweep/PLAN.md) before downloading. The original shared-host guard requires more than 205 GiB free before transfers and passes, with a 200 GiB floor. The actual 50 HDF5 inputs total 6,428,098,677 bytes. The downloader resumes partial transfers, checks the published MD5 values and records SHA-256. The checks below compare the regenerated schedule, source URLs and file digests with the recorded selection. Stop on any mismatch.

```bash
set -eo pipefail
source o4a_sweep/env.sh
sha256sum --check --quiet o4a_sweep/{PLAN,search}.sha256
python prepare.py --bank-only
cmp hour/bank.csv measurements/phase2/bank.csv
bash o4a_sweep/metadata.sh
python o4a_sweep/selection.py
for f in hours.json files.json clean.csv; do
    cmp "o4a_sweep/metadata/$f" "measurements/o4a_sweep/metadata/$f"
done
python -u o4a_sweep/download.py
python o4a_sweep/seal_inputs.py
cmp o4a_sweep/inputs.sha256 measurements/o4a_sweep/inputs.sha256
taskset -c 5,6 nice -n 10 python -u o4a_sweep/sweep.py
for step in review verify_frames verify_hours; do
    taskset -c 5,6 nice -n 10 python -u "o4a_sweep/$step.py"
done
```

The first check uses GWTC-4.0 for selection. The recorded [catalog cross-check](measurements/o4a_sweep/metadata/crosscheck.json) also used the [GWTC-4.1](https://gwosc.org/eventapi/json/GWTC-4.1/) and [cumulative GWTC](https://gwosc.org/eventapi/json/GWTC/) snapshots. To repeat that check, save those two JSON responses in `o4a_sweep/metadata/` as `GWTC-4.1.json` and `GWTC.json` before running `seal_inputs.py`. The cumulative catalog can change.

The hourly results are under `o4a_sweep/runs/`. The [published foreground](measurements/o4a_sweep/foreground.csv) combines each hour's `veto.csv` with its hour ID, one-based position and matching control name. The frame audit calls PyCBC on all templates in both detectors. The full-hour audit runs automatically for every uncatalogued passing candidate, so the recorded `pycbc-hours.json` is empty. The following supplemental check recomputes the three catalog control hours, including their backgrounds.

```bash
taskset -c 5,6 nice -n 10 python -u - <<'PY'
from verify_hours import W, one, read, save
ids = sorted({r["id"] for r in read(W / "review.json") if r["control"]})
assert ids == [0, 18, 23]
save(W / "pycbc-controls.json", {i: one(i) for i in ids})
PY
```

Keep the strain until verification finishes. The published [results](measurements/o4a_sweep/README.md) separate the timed pass from these checks.

## Conventions

- [engines.py](engines.py) folds normalization and the PSD into the inputs before filtering. The conjugated product is equivalent to `4 Δf conj(h) x / (σ S)`, with `σ² = 4 Δf Σ |h|²/S`. The inverse complex transform is unscaled. [numeric.py](numeric.py) checks all complex lags, retaining the carrier phase. The inclusive bins are 960 through 14,400, so PyCBC receives an exclusive upper cutoff of 450.03125 Hz.
- The bank uses LALSimulation IMRPhenomD. The original 15 templates are followed by 985 distinct mass and aligned-spin combinations. The [CPU plan](PLAN.md) gives the ordering and injection seeds. Batch sizes are 5 and 8 for the two banks.
- [phase2.py](phase2.py) defines the binary single-trigger records, and [coincidence.py](coincidence.py) defines the pairs. Times are integer ticks at 1,024 Hz from the input epoch, GPS 1126257415 for the first hour and 1239079383 for GW190412. The L1 slide is an integer number of seconds.
- A local maximum must survive 0.10 s spacing on the full frame. For reduced χ² above 1, multiply SNR by `[(1 + (χ²red)³)/2]^(-1/6)`. Reject values above 3 in the vetoed branch. [The GPU code](phase5/peaks.hip) returns one veto byte per peak. The host verifies the decisions after timing.
- The prescribed tolerances allow floating-point rounding. Index, ordering, acceptance and FAR checks are exact. Compiler, library and GPU differences can affect threshold crossings or ties. Report differences before drawing timing conclusions.
