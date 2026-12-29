# Phase 5 · FP64 peak selection and veto on the GPU

English rendering of the local pre-run plan. Original SHA-256
`7c2a5ec405ca3ed65eb2352591d4469f07f9cc73964d43d379143e300edda36b`.
The public manifest covers this translation and the published files.

Keep the phase 4 GPU as the scientific reference and also compare with the C++ FFTW CPU. Preserve the protocol, data selection, masks, bank, seeds and cuts. Compare finite values pointwise. For complex series, SNR and rank require absolute error ≤ 2e-10 + 2e-11 |reference|. For reduced chi-square require ≤ 1e-8 + 1e-9 |reference|. The norm must agree to 2e-11 relative. Report rounding separately from any change in identity, sample index, decision, order, veto, exposure, counts, inclusive tails or FAR. No truncation or replacement of outputs.

Keep spectral products and inverse transforms on device. Choose local maxima at least 0.10 s apart over the complete frame, including competition from outside [8, 24) s. Use the lower midpoint for a plateau. Test boundaries and ties. Compute the eight-band chi-square, reweighted SNR and veto flag on device. Return triggers and decisions for the raw and vetoed branches. Use the device flag on the host for coincidence selection. Cluster and estimate FAR on the CPU. Verify all flags outside the timed interval.

Run the new GPU, phase 4 GPU and CPU paths for both 15 and 1,000 templates. Rotate this order left by one position in each of three rounds. Use the existing phase 4 driver for the two baselines. Compare medians, paired ratios, ranges, median absolute deviations and dispersion. Report the earlier phase 4 measurements separately. Keep slow complete runs. Restart any incomplete pass from scratch. Sample host and device load every two seconds. Use logical CPUs 5 and 6, one compute worker per instrument and a shared GPU. Maintain more than 100 GiB free.

Measure launch to exit and separately local input to written FAR. Include file checks, bank construction and hashes, conditioning, PSD, normalization, bands, plans, two warm frames, all 225 filtered frames per detector, 220 blind frames for peaks and chi-square, 401 offsets, clustering, background and output. Do not sum concurrent detector times. Retain the 3,600 s GPS interval [1126257663, 1126261263), 3,520 s blind, 1,342,120 slide seconds, batches of 5 or 8 and the inclusive 30–450 Hz band. Leave caches in place. Time the GPU block with transfers, without adding per-kernel synchronization.

Compare every pass with phase 4, including both branches, all peaks, pair membership and order, scores, per-offset counts, tails and FAR. Separately verify five controls, 600 protocol injections, 84 off-grid injections and the prescribed complex series. Exclude validation and injections from the benchmark. Record failures and fixes. Use one identified phase 5 binary throughout the final measurements.
