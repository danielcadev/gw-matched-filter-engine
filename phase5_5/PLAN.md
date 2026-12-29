# Phase 5.5 · Held-out event recovery

English rendering of the local pre-run plan. Original SHA-256
`284613afbecb57aef84c4859bbe7284324cedb2c81fd054a9cd761a87e3e7553`.
The public manifest covers the translation.

Select a single event from catalog metadata, GW190412 v4 from GWTC-2.1-confident. It is outside the original five controls and inside the bank's mass range. Use H1 and L1 at 4,096 Hz. Relative to the event file epoch 1239080215, first try frame starts 240 + 16j for 225 frames. If quality rules prevent this, use the nearest valid 225-frame interval on the same grid containing the event. Require 3,600 consecutive central seconds and complete valid input frames. No padding, missing intervals or outcome-based replacement.

The source and reserved interval are known. Fix the analysis before inspecting peaks and compare against the catalog time only after the full searches finish. Keep the precomputed 1,000-template bank and the phase 5 engine. No injections, catalog-SNR cuts or tuning. All 225 central intervals contribute to zero lag. Exclude every frame touching [2024, 2072) relative to the event epoch from the PSD and background. Apply the same two-detector masks at both members of each nonzero slide, without wrapping. Keep the raw and vetoed branches and use 400 integer offsets from ±1 through ±200 s. FAR per day is (1 + inclusive tail) × 86,400 / slide seconds.

Recover a common template after vetoing reduced chi-square above 3. Require an absolute lag ≤ 12 ms, both times within 0.10 s of GPS 1239082262.1 and raw network SNR ≥ 8. Separately report FAR ≤ 1/day, full-hour position, GPS times and all discrepancies. The catalog quotes tenths of a second. Arrival times can differ between sites.

Time one fresh process per route from launch through exit. Run phase 5 GPU FP64 first, then FFTW CPU FP64, with identical inputs and two warm frames. Include local reads, preparation, search and statistics. Exclude downloads and external checks. Use logical CPUs 5 and 6 and monitor load and free space. Treat timing as descriptive. Check all peaks, pairs, decisions and FAR. For the 32 s frame starting at offset 2032, verify both detectors, every template and all lags against PyCBC FP64 matched_filter_core. Compare singles and local coincidences and use the already measured backgrounds for their FAR. Apply the phase 5 tolerances and exact discrete checks without a second scientific attempt.

## Input selection record

The event release has no valid H1 data from GPS 1239083006 onward in the file. The last valid grid start is GPS 1239079383. Use two adjacent O3a_4KHZ_R1 files per site to keep a single release throughout. The required 3,616 s include 8 s of margins at each end. The central hour is [1239079391, 1239082991). Exclude [1239082223, 1239082303) from PSD and slides. The PyCBC frame remains [1239082247, 1239082279). The selection used quality flags and continuity before filtering.
