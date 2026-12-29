# Locked analysis plan | H1 and L1

This is a local pre-analysis commitment. Freeze this file with sha256sum before filtering strain or examining trigger results. Record the digest in the output. No tuning after looking at controls or the foreground. The lock is not an independent timestamp.

## Data and blinding

Use GWOSC event-release HDF5, 4,096 samples/s, H1 and L1 only. Take seconds [1792,2304) from each 4,096 s file. Use the versioned JSON snapshots for file URLs and reference GPS. Files and offsets were chosen from metadata, without viewing matched-filter outputs.

|Run|Release and event|File GPS start|Control GPS|
|---|---|---:|---:|
|O1|GWTC-1-confident GW150914 v3|1126257415|1126259462.4|
|O1|GWTC-1-confident GW151226 v2|1135134303|1135136350.6|
|O2|GWTC-1-confident GW170104 v2|1167557889|1167559936.6|
|O2|GWTC-1-confident GW170814 v3|1186739814|1186741861.5|
|O3a|GWTC-2.1-confident GW190521_074359 v2|1242457810|1242459857.4|

Work in 32 s frames every 16 s starting at slice time 0. Use only the central [8,24) s per frame. Require all 32 seconds finite in both instruments and all seconds flagged DATA, CBC_CAT1, CBC_CAT2, NO_CBC_HW_INJ and NO_BURST_HW_INJ where defined. Report exclusions. Reserve slice [232,280) s from both singles streams before pairing or sliding. No blind-search frame contains the target event. Use frame start 240 only for control recovery. Score the blind windows without looking for hand-selected times. Use no control triggers in the null or injections. Report any unavailable segment, never replace based on outcome.

## Filter

High-pass each frame at 20 Hz with a fourth-order Butterworth applied forward and backward. Per detector and slice estimate a stationary one-sided PSD from eligible blind central intervals only, pooling Hann 4 s periodograms at 2 s stride within each 16 s interval. Use the median with exponential median bias correction and linear interpolation in power to 1/32 Hz bins. Apply a Tukey window with alpha 0.25 to each 32 s frame. Use the 30 to 450 Hz band inclusive without line notches. Whiten data and template implicitly by dividing their product by the PSD. Use the magnitude of the complex one-sided correlation, normalized by sqrt(4 df sum |h|²/S), with numerator 4 df sum x conj(h) exp(2πift)/S. Use a 1,024 Hz lag grid by zero-padding the positive band to 32,768 bins. No phase consistency cut.

Use LALSimulation IMRPhenomD plus, circular, face-on, distance 100 Mpc before normalization, reference frequency 30 Hz, zero reference phase. Fixed detector-frame bank below, in solar masses, with the same dimensionless aligned spin on both bodies. The bank intentionally includes catalog-informed controls and is sparse.

- (15,8.5) with spins 0.1, 0.2, 0.3 and (14,9), (16,8) with spin 0.2
- (20,15), (23,20), (30,20), (36,24), (39,33), (45,35), (53,40) with spin 0
- (36,24) with spin −0.1, (34,28) with spin 0.07, (53,40) with spin 0.1

## Triggers and veto

Find local maxima with raw SNR ≥ 4 and at least 0.10 s separation per template per frame (loudest first). Retain centers only. Use eight contiguous approximately equal expected power bands. At each trigger compute reduced chi-square as sum |z_j − w_j z|²/w_j divided by 14, with exact fractional template power w_j and complex band contribution z_j. Reject above 3. For reduced chi-square c > 1 reweight SNR by [(1+c³)/2]^(−1/6), otherwise leave unchanged. Log raw and rejected counts. This tests waveform consistency, not instrumental origin.

Pair only identical templates with absolute H1 minus L1 lag ≤ 12 ms (approximately 10 ms flight plus timing allowance). Rank by quadrature sum of reweighted SNRs. Cluster pairs within 0.25 s in H1 time, retaining highest rank first, per slice and offset. For comparison repeat with raw network SNR and no chi-square cut. A control recovery requires a surviving pair with both times within 0.10 s of catalog GPS and raw network SNR ≥ 8. Report the highest ranked surviving pair in the time window even if weak, and any misses.

## Null and decision

Shift L1 by every integer second from −200 through −1 and +1 through +200 separately within each slice. Do not wrap. Use overlap of the H1 and shifted L1 eligible time masks for both trigger times and for live seconds. Pool clustered slide coincidences over templates, offsets and slices. For rank r report (1 + number of slide ranks ≥ r) / total slide live seconds, converted to events per 86,400 s. Use the same prescription separately for the raw comparison. A significant blind candidate requires post-veto FAR ≤ 1 per day. Report the floor and the loudest surviving coincidences or zero. No tail fits or extrapolation to catalog sensitivity. Slides reuse data and may mix noise states. This is an exploratory threshold.

## Injections

Seed NumPy default_rng with 150914. Within each usable slice and each cell run eight trials with replacement, one signal per trial on independent copies of real blind frames. Choose an eligible frame uniformly and H1 arrival uniformly on the lag grid in [10,22) s, L1 lag uniformly in integer ticks from −9 to +9 inclusive, random shared phase uniform on [0,2π) with reversed L1 sign. Add the in-band template to the conditioned frame spectrum with equal optimal SNR in each detector, normalized using the fixed PSD. Use (15,8.5,0.2), (36,24,0), (53,40,0.1) at optimal network SNR 6, 8, 10, 12, 16. Rerun the same bank, veto, pairing and clustering. Count recovery if both times match their own injection within 50 ms. Report separately the fraction also passing the frozen slide threshold. Give binomial Wilson 95% intervals as descriptive summaries. These in-bank trials measure conditional pipeline efficiency, not astrophysical completeness.

## Reproducibility

Keep the workspace below 3,000,000,000 bytes. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 2. Retain input arrays, metadata, code, tabulated trials and null statistics, English reports and offline explorer. Hash all durable deliverables except the manifest itself. Keep everything local.
