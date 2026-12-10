## xtim at d = 2: per-Pauli and biased channels, DEM lines, speed

Run 2026-12-10T20:30:17 to 2026-12-10T21:15:37: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 7.6/8.0/7.2 at the start and 6.8/7.5/7.6 at the end; 1 thread(s) per tool; timeout 300.0 s per cell.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 63d124b
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0

Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: every column's non-zero rate, every pair's joint non-zero rate and every histogram cell, with a Bonferroni threshold at family-wise level 1e-3. `xtim twirl` is xtim's twirl record sampler, which draws each noise channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler (`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `resolution` is the standard error of the difference of a rate at the median rate, so differences of a few times it are detected. `dep` is stim-style circuit noise (DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.

Verdicts: 48 agree (of 48 comparisons).

| circuit | samplers | verdict | tests | max abs z | threshold | mean z^2 | shots | median rate | resolution |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 54 | 2.39 | 4.28 | 1.40 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 54 | 2.86 | 4.28 | 1.79 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 54 | 3.29 | 4.28 | 1.24 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 54 | 2.79 | 4.28 | 1.07 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 54 | 1.79 | 4.28 | 0.78 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 54 | 2.92 | 4.28 | 0.81 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 |
| repetition-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 54 | 2.43 | 4.28 | 1.01 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 54 | 2.44 | 4.28 | 0.64 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 350 | 2.59 | 4.68 | 0.83 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 350 | 2.64 | 4.68 | 0.91 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 350 | 2.95 | 4.68 | 1.09 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 350 | 2.67 | 4.68 | 0.90 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 350 | 3.50 | 4.68 | 1.30 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 350 | 3.61 | 4.68 | 1.15 | 1,000,000 / 1,000,000 | 0.1095 | 4.4e-04 |
| rotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 350 | 3.10 | 4.68 | 1.07 | 1,000,000 / 1,000,000 | 0.1094 | 4.4e-04 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 350 | 4.19 | 4.68 | 1.50 | 1,000,000 / 1,000,000 | 0.1096 | 4.4e-04 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 740 | 2.84 | 4.83 | 0.94 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 740 | 3.56 | 4.83 | 1.02 | 1,000,000 / 1,000,000 | 0.0648 | 3.5e-04 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 740 | 2.97 | 4.83 | 0.99 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 740 | 3.24 | 4.83 | 1.07 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 740 | 3.70 | 4.83 | 1.05 | 1,000,000 / 1,000,000 | 0.1188 | 4.6e-04 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 740 | 3.17 | 4.83 | 0.88 | 1,000,000 / 1,000,000 | 0.1189 | 4.6e-04 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 740 | 2.93 | 4.83 | 0.96 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 740 | 3.31 | 4.83 | 0.88 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 350 | 2.64 | 4.68 | 0.89 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 350 | 2.85 | 4.68 | 0.84 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 350 | 2.76 | 4.68 | 0.93 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 350 | 2.88 | 4.68 | 0.83 | 1,000,000 / 1,000,000 | 0.0464 | 3.0e-04 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 350 | 2.98 | 4.68 | 1.18 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 350 | 2.93 | 4.68 | 0.93 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 |
| repetition-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 350 | 3.32 | 4.68 | 0.95 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 350 | 2.99 | 4.68 | 1.01 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 7,502 | 4.71 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 7,502 | 3.66 | 5.27 | 1.04 | 1,000,000 / 1,000,000 | 0.0696 | 3.6e-04 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 7,502 | 3.75 | 5.27 | 0.96 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 7,502 | 4.69 | 5.27 | 0.97 | 1,000,000 / 1,000,000 | 0.0694 | 3.6e-04 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 7,502 | 3.64 | 5.27 | 0.91 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 7,502 | 3.47 | 5.27 | 0.96 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 |
| rotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 7,502 | 3.80 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 7,502 | 3.65 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 20,502 | 3.73 | 5.46 | 0.96 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 20,502 | 3.96 | 5.46 | 0.99 | 1,000,000 / 1,000,000 | 0.0691 | 3.6e-04 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 20,502 | 4.56 | 5.46 | 0.98 | 1,000,000 / 1,000,000 | 0.0689 | 3.6e-04 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 20,502 | 3.99 | 5.46 | 0.95 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 20,502 | 4.16 | 5.46 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 20,502 | 4.02 | 5.46 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 20,502 | 4.95 | 5.46 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 20,502 | 4.29 | 5.46 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 |

DEM lines. sdim's lines are `DetectorErrorModel.to_lines()` (each with the probability that it moves the outcome); xtim's are the `error(p)` lines of `detector_error_model_text()` (exact: no approximation of disjoint errors, no decomposition). The lines of each tool are grouped by symptom and the lines of a group combined as independent events (p + q - 2pq). `only` counts symptoms that one tool has and the other does not; the differences are over the common symptoms, relative to xtim's probability.

Verdicts: 12 equal (of 12 circuits).

| circuit | verdict | lines sdim / xtim | symptoms sdim / xtim | common | only sdim / only xtim | largest p only in sdim / xtim | max abs diff | max rel diff | sdim empty-symptom p |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 2.91e-16 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 / 159 | 159 / 159 | 159 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.11e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 / 221 | 221 / 221 | 221 | 0 / 0 | 0.00e+00 / 0.00e+00 | 4.16e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 / 283 | 283 / 283 | 283 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-16 | 1.27e-15 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 / 431 | 431 / 431 | 431 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 6.48e-16 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 2.91e-16 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 / 1075 | 1075 / 1075 | 1075 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.67e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 / 1679 | 1679 / 1679 | 1679 | 0 / 0 | 0.00e+00 / 0.00e+00 | 4.86e-17 | 9.10e-16 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 / 1995 | 1995 / 1995 | 1995 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-16 | 1.27e-15 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 / 3235 | 3235 / 3235 | 3235 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 6.54e-16 | 0.00e+00 |

Both DEMs are exact, so after merging by symptom the probabilities should agree to rounding. A mechanism that is uniform on a group of 2^k Paulis and fires with probability pi is exactly 2^k - 1 independent lines, one per non-identity element, each with probability q where (1 - 2q)^(2^(k-1)) = 1 - pi. stim's format, which xtim writes, splits DEPOLARIZE1, DEPOLARIZE2 and PAULI_CHANNEL_1 into such independent lines. sdim splits the biased channel into subgroup mechanisms by a Moebius inversion of the channel's Fourier transform (xtim also solves each channel exactly from its Fourier coefficients): here one uniform on {I, Z} and one uniform on the whole group, and none on {I, X}, whose rate is 0 because px = py. `to_lines` writes each as its independent lines.


xtim's decomposed DEM (`decompose_errors=True`, the form a matching decoder reads): each line's `^`-separated parts are XORed back into one symptom and compared with the plain DEM the same way.

| circuit | composed parts = plain DEM | lines | lines split by ^ | most parts | max rel diff |
|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 | 63 | 3 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 | 113 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 | 117 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 | 249 | 3 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 | 525 | 3 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 | 1101 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 | 993 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 | 2197 | 3 | 0.00e+00 |

Speed at p = 0.001, 1 thread per tool. Each cell is the median of the timed runs after a warm-up, with the minimum and maximum. `sdim / xtim` is the ratio of the medians: above 1 xtim is faster, below 1 sdim is faster. xtim's samplers return bit-packed bytes (stim's b8 order); sdim's return one byte per value. `xtim + unpack` adds the time of `numpy.unpackbits` to one byte per value. xtim's `build` is `xtim.Circuit(to_stim_text(ir))` (writing the text and parsing it); sdim's builds an `sdim.Circuit` from the IR. `dem` is xtim's `detector_error_model_text()` (the stim-format text) and sdim's `DetectorErrorModel.from_circuit`. xtim's frame sampler is its twirl record sampler (self-check off), sdim's its compiled `Program`; xtim's DEM sampler is `XdemSampler` with `status=False, compute_cspace=False`, sdim's `DetectorErrorModel.compile_sampler`. The compile steps include one sampled shot.

Timings measured on a loaded machine; to be re-run.

- `build`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.19 to 23.7.
- `dem`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.84 to 97.7.
- `frame_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.12 to 36.6.
- `frame_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.31 to 230.
- `dem_compile`: xtim faster on 37 of 38 circuits, sdim on 1; sdim / xtim from 0.636 to 51.4.
- `dem_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.76 to 13.8.


#### build

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 338 us (315 us - 8.52 ms) | 80.8 us (77.5 us - 84.1 us) | 4.18 |
| biased | repetition L=9 | 1.47 ms (1.32 ms - 13.5 ms) | 407 us (385 us - 12.5 ms) | 3.61 |
| biased | repetition L=27 | 32.2 ms (27.7 ms - 323 ms) | 4.39 ms (2.44 ms - 14.5 ms) | 7.34 |
| biased | repetition L=81 | 669 ms (386 ms - 765 ms) | 90.6 ms (78.4 ms - 105 ms) | 7.39 |
| biased | rotated L=3 | 818 us (765 us - 13 ms) | 199 us (192 us - 220 us) | 4.11 |
| biased | rotated L=5 | 14.5 ms (2.09 ms - 26.4 ms) | 615 us (601 us - 642 us) | 23.7 |
| biased | rotated L=7 | 33.3 ms (21.3 ms - 454 ms) | 3.37 ms (1.51 ms - 17.6 ms) | 9.88 |
| biased | rotated L=9 | 62.6 ms (43.1 ms - 455 ms) | 15.3 ms (3.14 ms - 19.2 ms) | 4.1 |
| biased | rotated L=11 | 89.4 ms (77.1 ms - 580 ms) | 17.5 ms (17.4 ms - 37.5 ms) | 5.12 |
| biased | rotated L=13 | 467 ms (125 ms - 483 ms) | 40.9 ms (40.8 ms - 56.9 ms) | 11.4 |
| biased | rotated L=15 | 610 ms (187 ms - 636 ms) | 67.1 ms (52.1 ms - 97.2 ms) | 9.1 |
| biased | rotated L=17 | 771 ms (634 ms - 932 ms) | 112 ms (82.9 ms - 163 ms) | 6.9 |
| biased | rotated L=19 | 1.35 s (942 ms - 1.36 s) | 127 ms (124 ms - 140 ms) | 10.6 |
| biased | unrotated L=3 | 983 us (932 us - 9.08 ms) | 249 us (244 us - 256 us) | 3.95 |
| biased | unrotated L=5 | 12.3 ms (3.18 ms - 18.3 ms) | 938 us (903 us - 4.97 ms) | 13.1 |
| biased | unrotated L=7 | 24.1 ms (18.3 ms - 242 ms) | 10.1 ms (2.47 ms - 14.6 ms) | 2.4 |
| biased | unrotated L=9 | 59 ms (37.8 ms - 305 ms) | 17.2 ms (13.2 ms - 21.4 ms) | 3.42 |
| biased | unrotated L=11 | 338 ms (94.9 ms - 348 ms) | 35.7 ms (25.9 ms - 46.1 ms) | 9.45 |
| biased | unrotated L=13 | 395 ms (131 ms - 415 ms) | 56 ms (44.1 ms - 78.7 ms) | 7.05 |
| dep | repetition L=3 | 256 us (235 us - 5.96 ms) | 64.5 us (62.8 us - 72 us) | 3.97 |
| dep | repetition L=9 | 1.16 ms (954 us - 13.5 ms) | 379 us (324 us - 24.5 ms) | 3.07 |
| dep | repetition L=27 | 32.2 ms (27.8 ms - 433 ms) | 18.5 ms (2.25 ms - 22.4 ms) | 1.74 |
| dep | repetition L=81 | 745 ms (728 ms - 1.27 s) | 79.7 ms (73.4 ms - 89.8 ms) | 9.35 |
| dep | rotated L=3 | 542 us (504 us - 7.13 ms) | 206 us (168 us - 8.09 ms) | 2.63 |
| dep | rotated L=5 | 1.57 ms (1.51 ms - 9.74 ms) | 563 us (547 us - 12.6 ms) | 2.78 |
| dep | rotated L=7 | 11.6 ms (10.2 ms - 11.8 ms) | 1.4 ms (1.39 ms - 13.5 ms) | 8.33 |
| dep | rotated L=9 | 22.5 ms (14.3 ms - 255 ms) | 19 ms (2.88 ms - 19.1 ms) | 1.19 |
| dep | rotated L=11 | 51.8 ms (13.6 ms - 185 ms) | 13.2 ms (12.4 ms - 21.5 ms) | 3.91 |
| dep | rotated L=13 | 491 ms (94.1 ms - 565 ms) | 59.2 ms (57 ms - 80.4 ms) | 8.29 |
| dep | rotated L=15 | 566 ms (189 ms - 591 ms) | 63.6 ms (59.6 ms - 108 ms) | 8.9 |
| dep | rotated L=17 | 668 ms (551 ms - 1.04 s) | 88.4 ms (88 ms - 98.9 ms) | 7.56 |
| dep | rotated L=19 | 1.2 s (691 ms - 1.29 s) | 145 ms (126 ms - 169 ms) | 8.31 |
| dep | unrotated L=3 | 709 us (601 us - 16.8 ms) | 218 us (211 us - 225 us) | 3.25 |
| dep | unrotated L=5 | 15.6 ms (2.23 ms - 18.4 ms) | 873 us (848 us - 21 ms) | 17.8 |
| dep | unrotated L=7 | 36.1 ms (22.7 ms - 424 ms) | 15.7 ms (2.37 ms - 25.8 ms) | 2.3 |
| dep | unrotated L=9 | 82 ms (39.5 ms - 426 ms) | 21.2 ms (17.8 ms - 36.9 ms) | 3.87 |
| dep | unrotated L=11 | 567 ms (134 ms - 645 ms) | 48.7 ms (37.9 ms - 58.7 ms) | 11.6 |
| dep | unrotated L=13 | 546 ms (202 ms - 652 ms) | 75.4 ms (67.8 ms - 117 ms) | 7.24 |

#### dem

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 7.98 ms (1.66 ms - 10.1 ms) | 81.7 us (78.1 us - 140 us) | 97.7 |
| biased | repetition L=9 | 21.9 ms (16.2 ms - 31.4 ms) | 398 us (391 us - 438 us) | 55 |
| biased | repetition L=27 | 156 ms (119 ms - 166 ms) | 12.6 ms (9.73 ms - 17.7 ms) | 12.4 |
| biased | repetition L=81 | 1.02 s (1 s - 1.14 s) | 144 ms (131 ms - 155 ms) | 7.09 |
| biased | rotated L=3 | 19.5 ms (3.32 ms - 19.6 ms) | 306 us (298 us - 342 us) | 63.6 |
| biased | rotated L=5 | 48.2 ms (39.1 ms - 53.1 ms) | 2.13 ms (1.7 ms - 17.9 ms) | 22.6 |
| biased | rotated L=7 | 113 ms (108 ms - 131 ms) | 16.2 ms (11.9 ms - 19.6 ms) | 6.99 |
| biased | rotated L=9 | 274 ms (240 ms - 339 ms) | 53.9 ms (37.9 ms - 61.7 ms) | 5.08 |
| biased | rotated L=11 | 552 ms (450 ms - 673 ms) | 69.9 ms (61.7 ms - 80.4 ms) | 7.9 |
| biased | rotated L=13 | 851 ms (786 ms - 983 ms) | 130 ms (124 ms - 250 ms) | 6.53 |
| biased | rotated L=15 | 1.3 s (1.2 s - 1.51 s) | 269 ms (249 ms - 285 ms) | 4.84 |
| biased | rotated L=17 | 1.8 s (1.64 s - 2.3 s) | 410 ms (355 ms - 462 ms) | 4.4 |
| biased | rotated L=19 | 3.3 s (2.99 s - 3.5 s) | 535 ms (104 ms - 573 ms) | 6.17 |
| biased | unrotated L=3 | 13 ms (12.4 ms - 16.3 ms) | 457 us (416 us - 4.52 ms) | 28.4 |
| biased | unrotated L=5 | 71.8 ms (67.9 ms - 131 ms) | 6.5 ms (2.47 ms - 8.7 ms) | 11.1 |
| biased | unrotated L=7 | 113 ms (50.2 ms - 151 ms) | 18.9 ms (15.2 ms - 29 ms) | 5.96 |
| biased | unrotated L=9 | 138 ms (106 ms - 235 ms) | 49.5 ms (48 ms - 58.9 ms) | 2.79 |
| biased | unrotated L=11 | 665 ms (607 ms - 719 ms) | 105 ms (98.5 ms - 152 ms) | 6.31 |
| biased | unrotated L=13 | 1.18 s (1.13 s - 1.43 s) | 235 ms (216 ms - 289 ms) | 5.01 |
| dep | repetition L=3 | 842 us (807 us - 11.2 ms) | 81.2 us (78.1 us - 95.4 us) | 10.4 |
| dep | repetition L=9 | 16.4 ms (16.1 ms - 20.4 ms) | 429 us (414 us - 476 us) | 38.3 |
| dep | repetition L=27 | 220 ms (166 ms - 253 ms) | 24.2 ms (8.12 ms - 48.4 ms) | 9.12 |
| dep | repetition L=81 | 1.03 s (869 ms - 1.23 s) | 165 ms (157 ms - 175 ms) | 6.25 |
| dep | rotated L=3 | 2 ms (1.92 ms - 10 ms) | 349 us (334 us - 364 us) | 5.72 |
| dep | rotated L=5 | 23.2 ms (19.1 ms - 30.6 ms) | 1.88 ms (1.72 ms - 14.7 ms) | 12.4 |
| dep | rotated L=7 | 63.1 ms (57.7 ms - 72.8 ms) | 13.3 ms (13 ms - 21.2 ms) | 4.75 |
| dep | rotated L=9 | 122 ms (108 ms - 136 ms) | 36.4 ms (32 ms - 39.5 ms) | 3.37 |
| dep | rotated L=11 | 235 ms (232 ms - 313 ms) | 77.3 ms (69.5 ms - 245 ms) | 3.05 |
| dep | rotated L=13 | 566 ms (540 ms - 601 ms) | 307 ms (234 ms - 317 ms) | 1.84 |
| dep | rotated L=15 | 924 ms (918 ms - 1.03 s) | 429 ms (390 ms - 587 ms) | 2.15 |
| dep | rotated L=17 | 1.4 s (1.29 s - 1.55 s) | 579 ms (449 ms - 637 ms) | 2.42 |
| dep | rotated L=19 | 1.96 s (1.61 s - 1.99 s) | 995 ms (817 ms - 1.1 s) | 1.97 |
| dep | unrotated L=3 | 18.9 ms (2.87 ms - 41.8 ms) | 507 us (504 us - 20.7 ms) | 37.3 |
| dep | unrotated L=5 | 72.3 ms (68.1 ms - 84.7 ms) | 23.5 ms (16.4 ms - 34.8 ms) | 3.08 |
| dep | unrotated L=7 | 176 ms (170 ms - 242 ms) | 50 ms (47.7 ms - 67.2 ms) | 3.52 |
| dep | unrotated L=9 | 433 ms (317 ms - 449 ms) | 114 ms (95.9 ms - 140 ms) | 3.79 |
| dep | unrotated L=11 | 790 ms (630 ms - 812 ms) | 273 ms (258 ms - 286 ms) | 2.89 |
| dep | unrotated L=13 | 1.35 s (1.21 s - 1.62 s) | 438 ms (410 ms - 474 ms) | 3.09 |

#### frame_compile

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.36 ms (1.25 ms - 13.4 ms) | 162 us (155 us - 182 us) | 8.42 |
| biased | repetition L=9 | 24.7 ms (14.5 ms - 45 ms) | 758 us (708 us - 12.8 ms) | 32.6 |
| biased | repetition L=27 | 178 ms (166 ms - 190 ms) | 21.6 ms (9.59 ms - 25.7 ms) | 8.24 |
| biased | repetition L=81 | 1.57 s (1.18 s - 1.64 s) | 246 ms (206 ms - 307 ms) | 6.4 |
| biased | rotated L=3 | 13.5 ms (11.1 ms - 15 ms) | 635 us (544 us - 16.7 ms) | 21.2 |
| biased | rotated L=5 | 46.5 ms (30.9 ms - 53.1 ms) | 7.96 ms (1.94 ms - 14.1 ms) | 5.85 |
| biased | rotated L=7 | 120 ms (95.7 ms - 126 ms) | 21.3 ms (13 ms - 30 ms) | 5.62 |
| biased | rotated L=9 | 243 ms (225 ms - 730 ms) | 62.5 ms (59.8 ms - 76.1 ms) | 3.89 |
| biased | rotated L=11 | 438 ms (416 ms - 598 ms) | 97.2 ms (82.6 ms - 145 ms) | 4.51 |
| biased | rotated L=13 | 718 ms (677 ms - 1.15 s) | 192 ms (169 ms - 216 ms) | 3.73 |
| biased | rotated L=15 | 1.15 s (741 ms - 1.72 s) | 334 ms (314 ms - 346 ms) | 3.45 |
| biased | rotated L=17 | 2.19 s (2.12 s - 2.97 s) | 495 ms (450 ms - 522 ms) | 4.43 |
| biased | rotated L=19 | 2.91 s (2.53 s - 3.6 s) | 747 ms (634 ms - 764 ms) | 3.9 |
| biased | unrotated L=3 | 12 ms (7.92 ms - 15.8 ms) | 735 us (717 us - 8.95 ms) | 16.4 |
| biased | unrotated L=5 | 63 ms (50.7 ms - 398 ms) | 6.11 ms (5.61 ms - 7.33 ms) | 10.3 |
| biased | unrotated L=7 | 112 ms (103 ms - 125 ms) | 29.1 ms (14.5 ms - 33.5 ms) | 3.85 |
| biased | unrotated L=9 | 204 ms (106 ms - 307 ms) | 47.3 ms (42.5 ms - 67.3 ms) | 4.31 |
| biased | unrotated L=11 | 587 ms (509 ms - 919 ms) | 146 ms (128 ms - 177 ms) | 4.02 |
| biased | unrotated L=13 | 1.06 s (930 ms - 1.5 s) | 335 ms (328 ms - 360 ms) | 3.17 |
| dep | repetition L=3 | 985 us (915 us - 13.1 ms) | 186 us (176 us - 273 us) | 5.3 |
| dep | repetition L=9 | 24.5 ms (6.44 ms - 30 ms) | 964 us (947 us - 21.1 ms) | 25.4 |
| dep | repetition L=27 | 210 ms (195 ms - 813 ms) | 52.6 ms (42.8 ms - 65.4 ms) | 3.99 |
| dep | repetition L=81 | 1.79 s (1.31 s - 2.31 s) | 449 ms (443 ms - 497 ms) | 3.99 |
| dep | rotated L=3 | 2.37 ms (2.21 ms - 21 ms) | 677 us (641 us - 16.8 ms) | 3.51 |
| dep | rotated L=5 | 23.6 ms (14.9 ms - 29.1 ms) | 14.7 ms (2.71 ms - 15.2 ms) | 1.6 |
| dep | rotated L=7 | 62.3 ms (60.2 ms - 63.9 ms) | 23.2 ms (15.3 ms - 27.1 ms) | 2.68 |
| dep | rotated L=9 | 135 ms (123 ms - 169 ms) | 47.4 ms (43.3 ms - 51 ms) | 2.84 |
| dep | rotated L=11 | 228 ms (184 ms - 254 ms) | 204 ms (138 ms - 355 ms) | 1.12 |
| dep | rotated L=13 | 563 ms (531 ms - 1.05 s) | 341 ms (266 ms - 363 ms) | 1.65 |
| dep | rotated L=15 | 1.33 s (1.07 s - 2 s) | 427 ms (423 ms - 483 ms) | 3.11 |
| dep | rotated L=17 | 1.6 s (1.42 s - 2.14 s) | 738 ms (703 ms - 857 ms) | 2.16 |
| dep | rotated L=19 | 2.01 s (1.89 s - 2.76 s) | 1.33 s (749 ms - 1.36 s) | 1.5 |
| dep | unrotated L=3 | 35.4 ms (7.96 ms - 39.7 ms) | 968 us (911 us - 17.1 ms) | 36.6 |
| dep | unrotated L=5 | 83.3 ms (79.6 ms - 91.4 ms) | 29 ms (24.4 ms - 44.6 ms) | 2.87 |
| dep | unrotated L=7 | 150 ms (124 ms - 590 ms) | 61.7 ms (53.9 ms - 81.4 ms) | 2.43 |
| dep | unrotated L=9 | 438 ms (89.5 ms - 538 ms) | 198 ms (185 ms - 243 ms) | 2.21 |
| dep | unrotated L=11 | 765 ms (694 ms - 1.52 s) | 407 ms (371 ms - 451 ms) | 1.88 |
| dep | unrotated L=13 | 1.4 s (1.23 s - 2.16 s) | 673 ms (598 ms - 761 ms) | 2.08 |

#### frame_sample

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 115 ns (96.8 ns - 146 ns) | 49.8 ns (43.4 ns - 60.1 ns) | 58.3 ns | 2.31 |
| biased | repetition L=9 | 1.35 us (1.28 us - 1.51 us) | 80.3 ns (68.5 ns - 95.5 ns) | 92.6 ns | 16.8 |
| biased | repetition L=27 | 16.5 us (15.7 us - 17.7 us) | 187 ns (174 ns - 203 ns) | 381 ns | 88 |
| biased | repetition L=81 | 517 us (404 us - 605 us) | 2.25 us (2.06 us - 2.5 us) | 5.82 us | 230 |
| biased | rotated L=3 | 955 ns (851 ns - 1.18 us) | 77.7 ns (61.4 ns - 82.9 ns) | 87 ns | 12.3 |
| biased | rotated L=5 | 4.56 us (4.51 us - 5.05 us) | 232 ns (210 ns - 237 ns) | 246 ns | 19.7 |
| biased | rotated L=7 | 15 us (11.3 us - 26.9 us) | 571 ns (402 ns - 616 ns) | 598 ns | 26.2 |
| biased | rotated L=9 | 51 us (49.5 us - 51.8 us) | 1.19 us (1.15 us - 1.22 us) | 1.54 us | 43 |
| biased | rotated L=11 | 184 us (140 us - 278 us) | 2.06 us (1.82 us - 2.11 us) | 2.96 us | 89.2 |
| biased | rotated L=13 | 336 us (283 us - 490 us) | 3.52 us (3.42 us - 3.96 us) | 4.96 us | 95.5 |
| biased | rotated L=15 | 508 us (418 us - 658 us) | 6.48 us (4.91 us - 6.76 us) | 8.41 us | 78.4 |
| biased | rotated L=17 | 1.06 ms (898 us - 1.2 ms) | 10 us (8.4 us - 12.3 us) | 13.1 us | 106 |
| biased | rotated L=19 | 1.13 ms (919 us - 1.22 ms) | 12.7 us (11.5 us - 13.2 us) | 15.4 us | 89.1 |
| biased | unrotated L=3 | 934 ns (826 ns - 1.04 us) | 78.2 ns (68.8 ns - 97.2 ns) | 89.5 ns | 12 |
| biased | unrotated L=5 | 6.07 us (5.68 us - 6.36 us) | 163 ns (157 ns - 405 ns) | 180 ns | 37.3 |
| biased | unrotated L=7 | 14 us (13.2 us - 15.6 us) | 614 ns (602 ns - 640 ns) | 827 ns | 22.8 |
| biased | unrotated L=9 | 35.2 us (31.8 us - 44.6 us) | 1.16 us (985 ns - 1.23 us) | 1.6 us | 30.4 |
| biased | unrotated L=11 | 127 us (112 us - 163 us) | 2.98 us (2.52 us - 3.16 us) | 3.89 us | 42.4 |
| biased | unrotated L=13 | 444 us (412 us - 604 us) | 5.38 us (5.24 us - 5.67 us) | 6.95 us | 82.5 |
| dep | repetition L=3 | 136 ns (119 ns - 160 ns) | 58.9 ns (41.9 ns - 72.3 ns) | 67.3 ns | 2.32 |
| dep | repetition L=9 | 1.31 us (1.17 us - 1.45 us) | 140 ns (114 ns - 158 ns) | 152 ns | 9.39 |
| dep | repetition L=27 | 30.3 us (26.2 us - 46.4 us) | 594 ns (579 ns - 610 ns) | 1.22 us | 50.9 |
| dep | repetition L=81 | 490 us (456 us - 662 us) | 4.16 us (3.87 us - 4.66 us) | 7.54 us | 118 |
| dep | rotated L=3 | 688 ns (652 ns - 767 ns) | 68.8 ns (59.7 ns - 77.8 ns) | 78 ns | 10 |
| dep | rotated L=5 | 3.35 us (3.23 us - 3.74 us) | 139 ns (121 ns - 143 ns) | 153 ns | 24.1 |
| dep | rotated L=7 | 9.44 us (8.38 us - 11 us) | 259 ns (239 ns - 292 ns) | 337 ns | 36.4 |
| dep | rotated L=9 | 18.8 us (17.8 us - 20.7 us) | 548 ns (527 ns - 572 ns) | 793 ns | 34.2 |
| dep | rotated L=11 | 42.3 us (37.5 us - 53.3 us) | 1.52 us (1.47 us - 1.79 us) | 2.53 us | 27.8 |
| dep | rotated L=13 | 255 us (224 us - 376 us) | 4 us (3.73 us - 4.47 us) | 4.84 us | 63.7 |
| dep | rotated L=15 | 396 us (361 us - 528 us) | 4.91 us (4.69 us - 5.09 us) | 6.74 us | 80.7 |
| dep | rotated L=17 | 624 us (521 us - 753 us) | 7.68 us (7.23 us - 11.2 us) | 10.2 us | 81.3 |
| dep | rotated L=19 | 1.06 ms (913 us - 1.2 ms) | 13.6 us (13.2 us - 14 us) | 18.1 us | 77.7 |
| dep | unrotated L=3 | 1.66 us (1.3 us - 1.76 us) | 116 ns (112 ns - 128 ns) | 127 ns | 14.4 |
| dep | unrotated L=5 | 8.84 us (8.09 us - 9.42 us) | 343 ns (262 ns - 397 ns) | 360 ns | 25.8 |
| dep | unrotated L=7 | 32 us (31.6 us - 45.9 us) | 807 ns (762 ns - 842 ns) | 1.35 us | 39.7 |
| dep | unrotated L=9 | 119 us (114 us - 139 us) | 1.95 us (1.81 us - 2.03 us) | 2.81 us | 61 |
| dep | unrotated L=11 | 298 us (246 us - 460 us) | 3.86 us (3.57 us - 4.6 us) | 4.77 us | 77.1 |
| dep | unrotated L=13 | 558 us (547 us - 708 us) | 7.24 us (6.84 us - 7.72 us) | 10.4 us | 77.1 |

#### dem_compile

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 197 us (173 us - 316 us) | 10.6 us (9.93 us - 14.2 us) | 18.6 |
| biased | repetition L=9 | 310 us (290 us - 334 us) | 45.9 us (43.9 us - 51.7 us) | 6.76 |
| biased | repetition L=27 | 1.55 ms (1.48 ms - 13.7 ms) | 384 us (375 us - 2.32 ms) | 4.04 |
| biased | repetition L=81 | 42.5 ms (36.7 ms - 59.1 ms) | 14.1 ms (11.6 ms - 26.2 ms) | 3.02 |
| biased | rotated L=3 | 337 us (317 us - 471 us) | 51.8 us (46.5 us - 60.5 us) | 6.52 |
| biased | rotated L=5 | 1.26 ms (1.04 ms - 13.4 ms) | 310 us (270 us - 3.77 ms) | 4.05 |
| biased | rotated L=7 | 15.6 ms (13.8 ms - 19.2 ms) | 806 us (772 us - 11 ms) | 19.4 |
| biased | rotated L=9 | 39.8 ms (27.7 ms - 47.9 ms) | 1.79 ms (1.72 ms - 22.1 ms) | 22.3 |
| biased | rotated L=11 | 69.2 ms (61.8 ms - 80.4 ms) | 14.5 ms (3.26 ms - 23.5 ms) | 4.78 |
| biased | rotated L=13 | 104 ms (98.5 ms - 117 ms) | 29.5 ms (13.4 ms - 37.6 ms) | 3.53 |
| biased | rotated L=15 | 162 ms (152 ms - 166 ms) | 35.1 ms (26.8 ms - 41 ms) | 4.62 |
| biased | rotated L=17 | 381 ms (321 ms - 392 ms) | 61 ms (52.6 ms - 81.1 ms) | 6.25 |
| biased | rotated L=19 | 397 ms (356 ms - 455 ms) | 55.1 ms (45.5 ms - 62.5 ms) | 7.2 |
| biased | unrotated L=3 | 531 us (411 us - 656 us) | 74.5 us (70.8 us - 85.3 us) | 7.13 |
| biased | unrotated L=5 | 1.84 ms (1.79 ms - 5.84 ms) | 452 us (443 us - 543 us) | 4.06 |
| biased | unrotated L=7 | 9.59 ms (8.27 ms - 13.4 ms) | 1.48 ms (1.42 ms - 9.53 ms) | 6.47 |
| biased | unrotated L=9 | 29.8 ms (26.2 ms - 38.6 ms) | 8.99 ms (5.14 ms - 15.2 ms) | 3.32 |
| biased | unrotated L=11 | 53.9 ms (48.9 ms - 70.9 ms) | 19.7 ms (18.4 ms - 40.4 ms) | 2.74 |
| biased | unrotated L=13 | 163 ms (132 ms - 167 ms) | 40.5 ms (27.1 ms - 43.4 ms) | 4.04 |
| dep | repetition L=3 | 210 us (179 us - 12.4 ms) | 12.7 us (10.9 us - 15.9 us) | 16.5 |
| dep | repetition L=9 | 456 us (420 us - 12.6 ms) | 45.7 us (44.3 us - 54 us) | 9.98 |
| dep | repetition L=27 | 18.8 ms (2.5 ms - 26.7 ms) | 366 us (361 us - 382 us) | 51.4 |
| dep | repetition L=81 | 91.1 ms (85.9 ms - 102 ms) | 15.7 ms (3.69 ms - 23.7 ms) | 5.8 |
| dep | rotated L=3 | 353 us (323 us - 12.5 ms) | 66.2 us (62.7 us - 81.6 us) | 5.33 |
| dep | rotated L=5 | 1.09 ms (989 us - 13.2 ms) | 421 us (409 us - 4.48 ms) | 2.59 |
| dep | rotated L=7 | 12.5 ms (2.66 ms - 18.7 ms) | 1.31 ms (1.3 ms - 5.46 ms) | 9.49 |
| dep | rotated L=9 | 13.7 ms (11.8 ms - 22.7 ms) | 11 ms (2.9 ms - 15 ms) | 1.24 |
| dep | rotated L=11 | 34.2 ms (25.3 ms - 38.2 ms) | 21.8 ms (17.8 ms - 46 ms) | 1.57 |
| dep | rotated L=13 | 90.3 ms (82.3 ms - 98.6 ms) | 42.1 ms (33.5 ms - 48.3 ms) | 2.15 |
| dep | rotated L=15 | 134 ms (117 ms - 144 ms) | 61.7 ms (37.3 ms - 84.1 ms) | 2.18 |
| dep | rotated L=17 | 195 ms (141 ms - 215 ms) | 104 ms (95.3 ms - 120 ms) | 1.87 |
| dep | rotated L=19 | 306 ms (298 ms - 334 ms) | 180 ms (166 ms - 196 ms) | 1.7 |
| dep | unrotated L=3 | 415 us (407 us - 527 us) | 119 us (111 us - 129 us) | 3.48 |
| dep | unrotated L=5 | 1.78 ms (1.68 ms - 17.9 ms) | 771 us (753 us - 24.9 ms) | 2.31 |
| dep | unrotated L=7 | 11.8 ms (4.7 ms - 20.8 ms) | 18.5 ms (2.41 ms - 26.7 ms) | 0.636 |
| dep | unrotated L=9 | 46.6 ms (37.8 ms - 63.7 ms) | 26.5 ms (21.6 ms - 36.1 ms) | 1.76 |
| dep | unrotated L=11 | 108 ms (102 ms - 127 ms) | 41.7 ms (36.9 ms - 53.4 ms) | 2.58 |
| dep | unrotated L=13 | 188 ms (173 ms - 209 ms) | 99.6 ms (90.4 ms - 123 ms) | 1.89 |

#### dem_sample

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 26.8 ns (23.7 ns - 32.1 ns) | 15.2 ns (15.2 ns - 19.1 ns) | 24.1 ns | 1.76 |
| biased | repetition L=9 | 233 ns (203 ns - 271 ns) | 24.8 ns (17.3 ns - 29.4 ns) | 36.7 ns | 9.37 |
| biased | repetition L=27 | 1.59 us (1.49 us - 1.79 us) | 123 ns (109 ns - 169 ns) | 354 ns | 12.9 |
| biased | repetition L=81 | 17.2 us (14.7 us - 18.6 us) | 1.25 us (1.13 us - 1.29 us) | 3.66 us | 13.8 |
| biased | rotated L=3 | 111 ns (96.4 ns - 135 ns) | 23.9 ns (21.9 ns - 31.3 ns) | 32.9 ns | 4.66 |
| biased | rotated L=5 | 637 ns (608 ns - 790 ns) | 104 ns (76.2 ns - 211 ns) | 118 ns | 6.13 |
| biased | rotated L=7 | 2.02 us (1.87 us - 2.15 us) | 288 ns (222 ns - 315 ns) | 314 ns | 7.01 |
| biased | rotated L=9 | 5.17 us (4.96 us - 5.47 us) | 564 ns (419 ns - 597 ns) | 855 ns | 9.16 |
| biased | rotated L=11 | 8.86 us (7.24 us - 14.7 us) | 999 ns (932 ns - 1.04 us) | 1.68 us | 8.86 |
| biased | rotated L=13 | 14.4 us (12.1 us - 14.8 us) | 1.57 us (1.41 us - 1.7 us) | 2.76 us | 9.19 |
| biased | rotated L=15 | 19.7 us (18.3 us - 24.4 us) | 2.79 us (2.49 us - 3.29 us) | 4.89 us | 7.07 |
| biased | rotated L=17 | 39 us (33.4 us - 46.6 us) | 4.58 us (4.29 us - 4.87 us) | 7.1 us | 8.5 |
| biased | rotated L=19 | 48.1 us (42.2 us - 50 us) | 3.95 us (3.7 us - 4.1 us) | 6.14 us | 12.2 |
| biased | unrotated L=3 | 144 ns (126 ns - 160 ns) | 25.1 ns (23 ns - 34.5 ns) | 36.4 ns | 5.76 |
| biased | unrotated L=5 | 773 ns (585 ns - 906 ns) | 85.9 ns (61 ns - 91.1 ns) | 104 ns | 9.01 |
| biased | unrotated L=7 | 2.41 us (1.96 us - 2.96 us) | 272 ns (250 ns - 330 ns) | 496 ns | 8.84 |
| biased | unrotated L=9 | 4.18 us (3.99 us - 4.64 us) | 602 ns (576 ns - 671 ns) | 1.08 us | 6.95 |
| biased | unrotated L=11 | 10.1 us (9.21 us - 10.8 us) | 1.21 us (1.1 us - 1.3 us) | 2.02 us | 8.33 |
| biased | unrotated L=13 | 20.3 us (19.3 us - 21.5 us) | 2.57 us (2.05 us - 2.77 us) | 4.68 us | 7.89 |
| dep | repetition L=3 | 60.5 ns (38.6 ns - 77 ns) | 19.2 ns (11.6 ns - 22.9 ns) | 28.1 ns | 3.15 |
| dep | repetition L=9 | 418 ns (413 ns - 478 ns) | 33.3 ns (27.8 ns - 38.2 ns) | 45.2 ns | 12.6 |
| dep | repetition L=27 | 3.7 us (3.44 us - 3.72 us) | 340 ns (306 ns - 350 ns) | 688 ns | 10.9 |
| dep | repetition L=81 | 21.9 us (17.2 us - 22.7 us) | 1.87 us (1.7 us - 1.97 us) | 4.89 us | 11.7 |
| dep | rotated L=3 | 86.9 ns (67.2 ns - 120 ns) | 24.3 ns (14.3 ns - 32.9 ns) | 33.4 ns | 3.58 |
| dep | rotated L=5 | 530 ns (440 ns - 558 ns) | 62.3 ns (56.4 ns - 74.7 ns) | 76.4 ns | 8.5 |
| dep | rotated L=7 | 1.24 us (1.14 us - 1.28 us) | 114 ns (91.8 ns - 134 ns) | 139 ns | 10.9 |
| dep | rotated L=9 | 2.38 us (2.18 us - 2.55 us) | 271 ns (269 ns - 281 ns) | 495 ns | 8.79 |
| dep | rotated L=11 | 4.79 us (3.51 us - 5.83 us) | 811 ns (759 ns - 860 ns) | 1.5 us | 5.91 |
| dep | rotated L=13 | 11 us (8.81 us - 13.8 us) | 1.31 us (1.27 us - 1.41 us) | 2.44 us | 8.36 |
| dep | rotated L=15 | 19.5 us (17 us - 20.9 us) | 2.02 us (1.92 us - 2.45 us) | 3.98 us | 9.68 |
| dep | rotated L=17 | 28.1 us (27 us - 32.6 us) | 3.73 us (3.23 us - 4.25 us) | 6.21 us | 7.53 |
| dep | rotated L=19 | 49.8 us (45.2 us - 52.6 us) | 7.9 us (6.63 us - 9.46 us) | 12.4 us | 6.3 |
| dep | unrotated L=3 | 206 ns (185 ns - 237 ns) | 45.8 ns (38.1 ns - 51.4 ns) | 57 ns | 4.51 |
| dep | unrotated L=5 | 1.13 us (1.09 us - 1.33 us) | 132 ns (117 ns - 137 ns) | 149 ns | 8.59 |
| dep | unrotated L=7 | 3.32 us (3.2 us - 3.96 us) | 356 ns (318 ns - 414 ns) | 633 ns | 9.35 |
| dep | unrotated L=9 | 7.67 us (7.3 us - 8.39 us) | 872 ns (855 ns - 906 ns) | 1.73 us | 8.8 |
| dep | unrotated L=11 | 14.5 us (14.1 us - 16 us) | 1.76 us (1.38 us - 1.98 us) | 3.07 us | 8.25 |
| dep | unrotated L=13 | 26.3 us (23.3 us - 26.7 us) | 2.78 us (2.58 us - 3.06 us) | 4.89 us | 9.46 |

#### First calls

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.

Timings measured on a loaded machine; to be re-run.


frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 201 ms | 7.5 ms | 26.8 |
| biased | repetition L=9 | 195 ms | 3.24 ms | 60.2 |
| biased | repetition L=27 | 468 ms | 31 ms | 15.1 |
| biased | repetition L=81 | 1.86 s | 367 ms | 5.06 |
| biased | rotated L=3 | 265 ms | 8.03 ms | 33 |
| biased | rotated L=5 | 257 ms | 21 ms | 12.2 |
| biased | rotated L=7 | 366 ms | 26.9 ms | 13.6 |
| biased | rotated L=9 | 571 ms | 78.9 ms | 7.24 |
| biased | rotated L=11 | 1.39 s | 135 ms | 10.4 |
| biased | rotated L=13 | 1.72 s | 243 ms | 7.07 |
| biased | rotated L=15 | 1.93 s | 371 ms | 5.2 |
| biased | rotated L=17 | 2.92 s | 707 ms | 4.13 |
| biased | rotated L=19 | 3.96 s | 904 ms | 4.38 |
| biased | unrotated L=3 | 166 ms | 19.5 ms | 8.51 |
| biased | unrotated L=5 | 197 ms | 10.6 ms | 18.6 |
| biased | unrotated L=7 | 483 ms | 41.4 ms | 11.7 |
| biased | unrotated L=9 | 450 ms | 67.6 ms | 6.66 |
| biased | unrotated L=11 | 1.07 s | 157 ms | 6.82 |
| biased | unrotated L=13 | 1.52 s | 290 ms | 5.25 |
| dep | repetition L=3 | 206 ms | 2.41 ms | 85.3 |
| dep | repetition L=9 | 206 ms | 3.54 ms | 58.3 |
| dep | repetition L=27 | 554 ms | 121 ms | 4.59 |
| dep | repetition L=81 | 1.71 s | 546 ms | 3.13 |
| dep | rotated L=3 | 171 ms | 11.9 ms | 14.3 |
| dep | rotated L=5 | 236 ms | 17.8 ms | 13.3 |
| dep | rotated L=7 | 219 ms | 27.5 ms | 7.98 |
| dep | rotated L=9 | 223 ms | 82.5 ms | 2.7 |
| dep | rotated L=11 | 360 ms | 182 ms | 1.98 |
| dep | rotated L=13 | 956 ms | 467 ms | 2.05 |
| dep | rotated L=15 | 2.13 s | 541 ms | 3.93 |
| dep | rotated L=17 | 2.22 s | 886 ms | 2.51 |
| dep | rotated L=19 | 2.92 s | 1.43 s | 2.05 |
| dep | unrotated L=3 | 260 ms | 20.4 ms | 12.7 |
| dep | unrotated L=5 | 376 ms | 56.7 ms | 6.63 |
| dep | unrotated L=7 | 460 ms | 110 ms | 4.18 |
| dep | unrotated L=9 | 653 ms | 250 ms | 2.61 |
| dep | unrotated L=11 | 1.74 s | 420 ms | 4.14 |
| dep | unrotated L=13 | 2.34 s | 805 ms | 2.91 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 23.3 ms | 152 us | 153 |
| biased | repetition L=9 | 20.6 ms | 203 us | 102 |
| biased | repetition L=27 | 28.8 ms | 567 us | 50.8 |
| biased | repetition L=81 | 80.5 ms | 16 ms | 5.02 |
| biased | rotated L=3 | 23.4 ms | 221 us | 106 |
| biased | rotated L=5 | 45.5 ms | 473 us | 96 |
| biased | rotated L=7 | 34.6 ms | 3.86 ms | 8.98 |
| biased | rotated L=9 | 62.8 ms | 2.18 ms | 28.8 |
| biased | rotated L=11 | 93.4 ms | 15.8 ms | 5.91 |
| biased | rotated L=13 | 124 ms | 21.3 ms | 5.82 |
| biased | rotated L=15 | 329 ms | 27.1 ms | 12.1 |
| biased | rotated L=17 | 413 ms | 68.3 ms | 6.05 |
| biased | rotated L=19 | 462 ms | 74.9 ms | 6.17 |
| biased | unrotated L=3 | 23.7 ms | 249 us | 95.1 |
| biased | unrotated L=5 | 15.1 ms | 748 us | 20.2 |
| biased | unrotated L=7 | 38.5 ms | 1.69 ms | 22.8 |
| biased | unrotated L=9 | 50.7 ms | 11.5 ms | 4.39 |
| biased | unrotated L=11 | 91.6 ms | 14.6 ms | 6.25 |
| biased | unrotated L=13 | 171 ms | 40.4 ms | 4.23 |
| dep | repetition L=3 | 15.2 ms | 157 us | 97 |
| dep | repetition L=9 | 19.2 ms | 207 us | 92.9 |
| dep | repetition L=27 | 78.8 ms | 566 us | 139 |
| dep | repetition L=81 | 127 ms | 16 ms | 7.93 |
| dep | rotated L=3 | 18.5 ms | 239 us | 77.5 |
| dep | rotated L=5 | 36.6 ms | 615 us | 59.5 |
| dep | rotated L=7 | 29.8 ms | 1.51 ms | 19.7 |
| dep | rotated L=9 | 29.3 ms | 3.26 ms | 8.99 |
| dep | rotated L=11 | 46.8 ms | 18.1 ms | 2.58 |
| dep | rotated L=13 | 103 ms | 36 ms | 2.87 |
| dep | rotated L=15 | 158 ms | 57.2 ms | 2.77 |
| dep | rotated L=17 | 231 ms | 103 ms | 2.25 |
| dep | rotated L=19 | 305 ms | 171 ms | 1.78 |
| dep | unrotated L=3 | 8.42 ms | 303 us | 27.8 |
| dep | unrotated L=5 | 38.4 ms | 974 us | 39.4 |
| dep | unrotated L=7 | 109 ms | 2.65 ms | 41.3 |
| dep | unrotated L=9 | 132 ms | 22 ms | 6.01 |
| dep | unrotated L=11 | 137 ms | 35 ms | 3.92 |
| dep | unrotated L=13 | 228 ms | 104 ms | 2.2 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 3.83 (9 pts) | 3.74 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 2.82 (9 pts) | 4.10 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 2.93 (9 pts) | 3.70 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 4.10 (9 pts) | 2.84 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 4.00 (9 pts) | 4.15 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 3.28 (9 pts) | 2.89 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 4.08 (6 pts) | 3.90 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 2.87 (6 pts) | 4.11 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 2.93 (6 pts) | 4.07 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.97 (6 pts) | 2.97 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.92 (6 pts) | 4.41 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 3.29 (6 pts) | 3.14 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 2.35 (4 pts) | 2.13 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.50 (4 pts) | 2.36 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 2.11 (4 pts) | 2.31 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 2.52 (4 pts) | 1.12 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.61 (4 pts) | 2.16 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.94 (4 pts) | 1.35 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 4.51 (9 pts) | 3.84 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.63 (9 pts) | 4.48 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 3.65 (9 pts) | 3.88 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 4.11 (9 pts) | 3.02 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.79 (9 pts) | 4.42 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.37 (9 pts) | 3.15 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 4.54 (6 pts) | 4.23 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 2.93 (6 pts) | 4.38 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.53 (6 pts) | 4.32 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 4.06 (6 pts) | 2.83 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 4.40 (6 pts) | 4.71 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.29 (6 pts) | 2.88 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.48 (4 pts) | 2.30 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.18 (4 pts) | 2.45 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 2.25 (4 pts) | 2.49 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.52 (4 pts) | 1.29 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 2.00 (4 pts) | 2.13 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.81 (4 pts) | 1.46 (4 pts) |

Timings measured on a loaded machine; to be re-run.

![rotated biased](xtim_rotated_biased.png)
![rotated dep](xtim_rotated_dep.png)
![repetition biased](xtim_repetition_biased.png)
![repetition dep](xtim_repetition_dep.png)

### Steps xtim has no equivalent of, and d > 2

| circuit | step | xtim | reason |
|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | measure_sample | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | stats_measure | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | decode | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | ler | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d3-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d2147483629-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |

### T gates

Neither tool's T-gate route is timed here: xtim runs T gates on qubits and sdim runs them at odd
prime d >= 3, so no circuit runs in both, and a timing would not compare like with like. This
section states what each tool supports and how its extended DEM is built, from the two tools'
documentation and code (xtim `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/usage.md`;
sdim `sdim/magic.py`, `sdim/tableau/MAGIC.md`).

What each tool supports:

| | xtim | sdim |
|---|---|---|
| Dimension | qubits only | odd prime d >= 3 below 2^31; d = 2 and composite d are refused (`UNSUPPORTED_DIMENSION`) |
| Non-Clifford gates | `T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, and `TPP` / `TPP_DAG` (Pauli-product pi/8 rotations), on top of stim's gates | `T` and `T_INV` on top of sdim's qudit Clifford gates: T = diag(omega^(k^3/6)) for d >= 5 and diag(1, xi, xi^-1) with xi = e^(2 pi i/9) at d = 3 |
| Accepted circuits | the pi/8 rotations, folded back through the Cliffords, mutually commute ("generalized T-depth 1"); a same-axis pair that multiplies to a Clifford merges (`T; H; T; T` is accepted). Otherwise refused by class: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`, `LAW_LIMITATION_PROPAGATION` | the axes of all `T` / `T_INV` gates commute pairwise as written, with no merging (`T; H; T; T_INV` is refused), and every detector and observable is deterministic without noise. Otherwise `NONCOMMUTING_T_GATES` or `NONDETERMINISTIC_DETECTOR`, naming the gates or the detector |
| Circuit sampler | the twirl record sampler: the exact joint law of the records; its cost grows with chi = 2^(rank of the folded layer) | `sdim.magic.compile_sampler`: the exact law (offset plus coin space, `MAGIC.md` 6.4); the faults come from the walk of `sdim.dem`'s sampler |
| Extended DEM | `detector_error_model_text(format="xdem")`, sampled by `xtim.XdemSampler` | `sdim.magic.to_dem` (a `MagicDetectorErrorModel`), sampled by `compile_sampler`, with a text form that reads back to an equal object |
| Model for a decoder | the stim DEM, in which a fault before a T or CCZ gate that leaves a Clifford error (an S or CZ residue) is written as its own independent pattern lines `error[clifford:f<id>]` on at most `clifford_cutoff` detectors (2 by default, graphlike; `math.inf` keeps every pattern, exact, for v <= 12 coins), or with `erasure=True` as one `erasure[...]` line (a research option that no decoder reads) | `to_generator_lines(approximate=True)`: per mechanism, lines spanning the smallest subspace that holds all its outcomes (the first-order decoder model, `MAGIC.md` 6.6); it keeps the support of each mechanism, not its law |
| Decoder in the loop | `XdemSampler.score` / `infidelity` with the user's decoder and a correction (`r2b` by default, or `optimal`) | not implemented (corrections that depend on measured detectors are an open point of `MAGIC.md`) |

How the extended DEM is built. xtim defines the extended detector error model in `docs/xdem.md`
(sections 1 to 3); sdim's `MAGIC.md` gives its qudit version, after that definition and I. H. Kim,
"Extended detector error model" (arXiv 2612.09313). In both, the outcome of a set of fired faults
is uniform on an offset plus a span of coins, over GF(2) in xtim and over Z_d in sdim. The
objects:

| Object | xtim (xdem version 1) | sdim (`MagicDetectorErrorModel`) |
|---|---|---|
| Model register | n readout, r gauge and m hidden-syndrome qubits | one readout qudit per detector and observable and the gauge columns that the compression of the gauge rows keeps; no hidden qudits: they belong to the operator form of `MAGIC.md` 5.4, which `sdim.magic` does not build (its law needs only the rows tau) |
| One axis per T location | `axis Q<a> [sign -] img <D.. L..> gauge <g..> hidden <h..>` | `AXIS A<g> T|T_INV b img | kappa`: the gate's sign, a phase b_g in Z_d, the image over the targets and the gauge row |
| A fault | `error(p) <targets> x <Q..> rot <+-Q..> late <+-Q..>`: the flips, the axes its X part anticommutes with (tau), and its pi/4 rotations E in Z_4, folded to +-1, split at t_c | `ERROR(p)` (a subgroup of faults) or `ERROR[T<k>]` (a table of faults) with rows `D<j>=v A<g>=v`: the symptom f and the axis shifts tau, in Z_d |
| What a fault does to later T gates | it leaves a pi/4 rotation about each axis it shifts, and its X part negates every later rotation about the axes in `x`, so the lines act in file (time) order | it leaves a quadratic phase gate with exponent e = lambda sigma tau, linear in the fault, and a Pauli quadratic in the fault; an X part adds a Pauli instead of negating, so the composite depends only on the summed rows (F, T) and the order of the faults does not enter |
| Clifford circuit | the text is the stim DEM, byte for byte | the mechanisms are those of `sdim.dem` with no axis entries |

Cost per shot: xtim's DEM sampler composes the fired lines in file order; sdim's adds up the
fired rows and then draws one coin per gauge column of the rotated axes, in O(sum over rotated
axes of (|kappa_g| + |img_g|)), with nothing that depends on d (`MAGIC.md` section 11).
