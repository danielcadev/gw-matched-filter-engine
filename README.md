# GW matched-filter engine

A two-detector gravitational-wave search in C++ and Python, with FFTW on CPU and HIP/rocFFT on AMD GPUs. It takes public LIGO strain from Hanford (H1) and Livingston (L1) through matched filtering, peak selection, a signal-consistency test, coincidence and an empirical false-alarm rate (FAR).

**One hour of simultaneous H1/L1 data, 1,000 templates, 23.78 s end to end.** On a Radeon RX 9060 XT, the FP64 search ran **7.84×** as fast as the two-worker Ryzen 7 5700X reference, or **151× real time**. A separate held-out search recovered [GW190412](#held-out-recovery-of-gw190412) as the highest-ranked coincidence. These results describe one shared machine and a fixed research bank.

[Reproduce the runs](REPRODUCE.md) · [Inspect the measurements](measurements/) · [Read the search protocol](PROTOCOL.md)

## Check the numbers first

From the checkout root, run the following with standard Python 3. No strain download, numerical packages or GPU are required.

```bash
python3 verify_results.py
```

The script recomputes timing medians, speed ratios and transfer sizes from the recorded passes. It compares every foreground FAR for GW190412 across CPU and GPU and rebuilds each rate from the published tail count and slide exposure. [Full verification](REPRODUCE.md) also regenerates the background from strain.

## Where the time went

Each pass filters 225 overlapping frames per detector with 1,000 distinct IMRPhenomD templates. The 16 s centers of consecutive 32 s frames cover 3,600 s of wall-clock data. Both sites run concurrently, giving 450,000 template–frame evaluations. The main benchmark uses the [GW150914 hour](data/hour.json), GPS [1126257663, 1126261263). Five frames around the known event are excluded from peak selection and the noise estimate, leaving 3,520 s of blind time.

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

PyCBC supports NVIDIA GPUs via [CUDA FFTs](https://pycbc.org/pycbc/latest/html/fft.html) and exposes [CUDA and CuPy schemes](https://pycbc.org/pycbc/latest/html/_modules/pycbc/scheme.html). The tested version has no native AMD ROCm/HIP matched-filter backend. This project implements its own AMD path. **No NVIDIA hardware or PyCBC GPU backend was benchmarked.** The end-to-end speedups use the C++ CPU pipeline as the baseline.

## Scientific checks and limits

| Test | Recovered | Also passed FAR ≤ 1/day |
|---|---:|---:|
| [Phase 1 catalog controls](measurements/phase1/controls.csv), 15 templates | 5/5 | Recovery test only |
| [Phase 1 in-bank injections](measurements/phase1/efficiency.csv) | 549/600 | 486/600 |
| [Off-grid injections](measurements/phase5/recovery.json), 1,000 templates | 81/84 | 65/84 |

The analysis uses 4,096 Hz strain, 30–450 Hz inclusive, an SNR threshold of 4 per detector, and an eight-band reduced χ² veto above 3. A pair must share a template and have |H1 − L1| ≤ 12 ms. Pairs are ranked by the quadrature sum of reweighted SNRs and clustered within 0.25 s. The bank samples aligned-spin waveforms and has no guaranteed astrophysical coverage.

For each branch, FAR per day is `(1 + number of background scores ≥ candidate score) × 86400 / slide seconds`. Shifting L1 by ±1 through ±200 s without wrapping yields 1,342,120 s of overlap for each hour. The slides reuse real data. The reported floor is a limit of this experiment, and the slide exposure is not independent observing time.

[Pointwise tolerances](PLAN.md) cover complex phase and magnitude, SNR, χ² and rank. FP64 passed the discrete checks. FP32 met continuous tolerances but moved one CPU peak across the SNR cut and changed [42 of 504 vetoed CPU FARs](measurements/phase2/comparison.json) relative to FP64. No final one-per-day classification changed. Use FP64 when exact decision agreement matters.

## Data and license

The [MIT license](LICENSE) covers this project's code. Dependencies retain their own licenses. The [Gravitational Wave Open Science Center](https://gwosc.org/acknowledgement/), a service of the LIGO Scientific Collaboration, Virgo Collaboration and KAGRA, provides the open data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository contains selected catalog fields, source URLs and derived measurements. Strain downloads stay local. See the [O1/O2 data release](https://doi.org/10.1016/j.softx.2021.100658) and [O3 data release](https://doi.org/10.3847/1538-4365/acdc9f).
