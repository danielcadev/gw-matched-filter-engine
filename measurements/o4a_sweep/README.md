# O4a · 24 hours in Hanford and Livingston

All three catalog controls ranked first in their own hour after the reduced χ² veto and reweighting. **Two met the strict review threshold of FAR < 1 per day.** None of the other 12,373 zero-lag coincidences met it. The lowest FAR among them was 1.80252 per day (27 background scores at least as large). We make no claim of a new event.

| Control | Hour, GPS [start, end) | Template | H1 / L1 SNR | Network SNR | H1 / L1 reduced χ² | Reweighted score | Tail | FAR per day |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GW230927_153832 | [1379862530, 1379866130) | 489 | 11.66 / 15.05 | 19.0327 | 1.181 / 1.245 | 17.9759 | 0 | 0.06438 |
| GW231020_142947 | [1381845605, 1381849205) | 0 | 9.02 / 4.39 | 10.0328 | 2.367 / 2.032 | 7.3348 | 67 | 4.37755 |
| GW231226_101520 | [1387619138, 1387622738) | 11 | 26.26 / 20.37 | 33.2297 | 1.120 / 0.928 | 32.6069 | 0 | 0.06438 |

The table gives the winning template after veto and the unweighted network SNR for that pair. In September the raw branch chose a different template. [Review records](review.csv) give both branches, GPS times, lags, scores and tails. All six post-veto detector times were within 19 ms of the published catalog times. October shows why first place in an hour does not establish significance.

## Coverage and controls

The [plan](../../o4a_sweep/PLAN.md) fixed the selection and tests before filtering. We intersected the [GWOSC O4a](https://gwosc.org/O4/O4a/) H1 and L1 flags for data availability, CBC categories 1 and 2, and absence of CBC and burst hardware injections. This gave [944 stretches](metadata/clean.csv) totaling 10,927,015 seconds. Three could accommodate 24 hours plus padding. To include three controls we chose **22 consecutive hours** in October, GPS [1381784405, 1381863605), plus the September and December hours above. Each of the three blocks was continuous. We checked these flags again in the HDF5 data along with channel, rate, timestamps and finite samples. No gaps were filled. No scored time was repeated.

Selection used [GWTC-4.0](https://gwosc.org/eventapi/html/GWTC-4.0/) metadata including SNR and estimated detector-frame chirp mass. [GWTC-4.1](https://gwosc.org/GWTC-4.1/) and the cumulative GWTC catalog gave the same three events at the same times in these windows. We held the outcomes back until all searches finished. The filter evaluated every template across every hour. The sample was deliberately enriched for known events, so these counts cannot estimate sensitivity or an astrophysical rate.

## Search and background

Each hour used the frozen [v2 engine](../../phase6_v2/) and 1,000 templates. We read 3,616 seconds at 4,096 Hz with eight seconds of real padding on each side. Adjacent hours share only 16 seconds of input context. Each 32-second frame contributes its central 16 seconds. All 225 centers contribute at zero lag. We withheld the same five central frames in each hour from the PSD and background. The search used 30–450 Hz inclusive, an SNR cut of 4 per detector, a shared template, lag ≤ 12 ms, reduced χ² ≤ 3 per detector and the original 256-tick clustering radius. A control also required network SNR ≥ 8 and both peaks within 0.10 seconds of catalog GPS.

Each hour has its **own** 400 nonzero shifts of ±1 through ±200 seconds, with no wrapping or pairing across hours. The exposure is 1,342,120 seconds per hour. FAR per day is `(1 + count(background >= score)) × 86400 / 1342120`. The minimum reportable FAR is 0.06437576 per day. These local estimates depend on this bank and background. They do not account for the 24 hours of trials or reproduce the catalog significance. The [hour table](hours.csv) records both branches. The [post-veto foreground](foreground.csv) gives all zero-lag scores and tails. Detector ticks `h` and `l` count from `read_gps` at 1,024 Hz. The vetoed branch has 12,376 foreground and 4,631,336 background coincidences.

## Wall time

A single serial pass took **259.01 s** summed over 24 fresh processes (259.07 s from first start to last exit). That is 333.6× real time or 41,696 template–frame evaluations/s for 10.8 million evaluations. Median time per hour was 10.15 s, range 9.62–17.46 s. The first launch is included. This is a throughput measurement on a shared Ryzen 7 5700X and Radeon RX 9060 XT with ROCm 7.2, one worker per detector on logical CPUs 5 and 6, and two OpenMP threads for coincidences.

| Component | Total seconds |
|---|---:|
| Local HDF5 reads, checks and bank mapping | 20.42 |
| Overlapping detector workers, including conditioning, setup, warmup, filtering, peaks, χ² and writes | 217.47 |
| Masks, native coincidences, clustering, background and FAR output | 6.31 |
| Process startup, imports and remaining overhead | 14.81 |

The sum of the longer detector scan in each hour was 167.07 s. This is a subset of worker time and includes transfers and output. Download, compilation, file hashing before the run and independent verification are outside the clock. Across 165 samples, one-minute load ranged from 0.12 to 2.93 and available RAM stayed above 7.84 GiB. The minimum free disk space was 229.40 GiB. [Machine-readable totals](summary.json) include timing and resource measurements.

## Independent checks

We checked all 24 hourly masks, slide exposures and counts, pair membership in detector streams, vetoes, ranks and inclusive tails. PyCBC 2.12.1 `matched_filter_core` in FP64 checked both detectors and all 1,000 templates in the three event frames. All 29,670 peaks agreed in identity, order and veto. The six raw and post-veto comparisons agreed in tail and FAR using the hourly background. The largest absolute reduced χ² difference at the reviewed pairs was 1.33 × 10⁻¹⁵. There were no tolerance violations in the checked frames, covering 196,608,000 complex samples per full-series comparison and 83,068 sparse FP64 refinements. See the [frame comparisons](pycbc-frames.json) and [error statistics](pycbc-errors.json).

We also [replayed the three full control hours](pycbc-controls.json) using batched FP64 PyCBC filtering and the Python coincidence, clustering and background implementation. The other 21 hours received internal consistency checks. No additional hour met the uncatalogued review criterion. Two incomplete attempts at the supplemental December replay were archived and the hour was run again in full. These attempts had no effect on the uninterrupted timed search.

Across the three completed replays, all 6,364,353 detector peaks, rejection flags, 1,203 shift records, pair identities and order agreed. All **3,595 zero-lag FARs** matched exactly (1,834 raw and 1,761 after veto). Floating-point differences stayed within the frozen tolerances. Maximum absolute differences were 4.55 × 10⁻¹³ in single-detector SNR, 2.91 × 10⁻¹⁰ in reduced χ² and 3.41 × 10⁻¹³ in pair score. This is a numerical cross-check using shared input conditioning and templates. It does not independently establish astrophysical significance.

[Input list](metadata/downloads.json) · [SHA-256](inputs.sha256) · [Catalog cross-check](metadata/crosscheck.json) · [Schedule](metadata/hours.json) · [Availability](metadata/availability.json)
