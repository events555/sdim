## stim at d = 2: sdim against stim

Run 2026-12-17T03:49:15 to 2026-12-17T04:08:44: Intel(R) Xeon(R) Processor, 4 cores, 16087 MB, Python 3.13.18; load average 0.2/0.5/0.9 at the start and 2.1/1.9/1.6 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 32e5c9ef27fc with uncommitted changes. Timings provisional: measured on a shared machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.3, pymatching 2.4.0, sdim 2.0.0, sdim_commit 32e5c9e
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.12 (0.96) | 3.02 (0.96) | 3.02 (1.06) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 2.72 (0.92) | 3.27 (0.90) | 3.42 (1.01) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.30 (0.83) | 2.79 (0.80) | 2.92 (1.02) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.75 (1.12) | 3.14 (1.01) | 2.82 (0.98) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.30 (1.02) | 2.90 (0.89) | 2.96 (1.02) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.19 (0.89) | 2.89 (0.76) | 2.87 (0.91) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.49 (0.75) | 1.42 (0.63) | 2.54 (1.06) | 0.0652 | 1.1e-04 | 6.8e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.92 (1.27) | 1.65 (0.57) | 2.47 (1.06) | 0.0688 | 1.1e-04 | 7.0e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.30 (0.98) | 1.98 (0.75) | 2.30 (0.79) | 0.0430 | 9.1e-05 | 5.6e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.04) | 3.51 (0.98) | 4.09 (0.99) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.06 (1.12) | 3.57 (1.01) | 4.02 (1.10) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.03) | 3.90 (0.97) | 3.80 (1.00) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 3.74 (1.00) | 4.07 (1.04) | 4.09 (1.00) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.74 (1.02) | 3.82 (1.03) | 3.80 (0.95) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.36 (1.00) | 3.76 (0.96) | 4.23 (1.00) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.87 (0.86) | 2.77 (0.92) | 3.00 (0.99) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.73 (0.77) | 2.83 (0.87) | 3.29 (0.83) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 3.70 (1.24) | 2.67 (0.94) | 3.37 (1.21) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 261,720 tests is 4.74; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.4e-16 | 6.4e-15 | agree |
| rotated L=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 4.3e-16 | 8.2e-15 | agree |
| rotated L=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated L=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition L=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated L=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.4e-16 | 6.7e-15 | agree |
| rotated L=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 4.4e-16 | 8.2e-15 | agree |
| rotated L=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated L=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition L=5 biased eta=10 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |

#### Logical error rate

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when the predicted observable differs from the sampled one. stim's shots: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. sdim's shots: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`), which decomposes sdim's hyperedges into edges itself, so its matching graph is not stim's. Every sdim shot is also decoded by PyMatching built from stim's decomposed model (the file the stim job wrote, `Matching.from_detector_error_model_file`), the same decoder as stim's shots get: `z (same decoder)` compares the samplers alone and gives the verdict. `McNemar z` compares the two decoders on the same sdim shots, (b - c) / sqrt(b + c) over the shots where exactly one of them fails; `z` with shepherd's decoder mixes both differences. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

| circuit | shots each | stim [95%] | sdim, shepherd's decoder [95%] | z | sdim, stim's graph [95%] | z (same decoder) | sdim shots: only shepherd fails / only stim's graph fails | McNemar z | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.005 | 1,000,000 | 0.01753 [0.01728, 0.01779] | 0.01812 [0.01786, 0.01838] | +3.14 | 0.01802 [0.01776, 0.01828] | +2.62 | 1,849 / 1,751 | +1.63 | agree |
| unrotated L=3 dep p=0.005 | 1,000,000 | 0.02377 [0.02347, 0.02407] | 0.02347 [0.02318, 0.02377] | -1.38 | 0.02395 [0.02365, 0.02425] | +0.81 | 693 / 1,164 | -10.93 | agree |
| repetition L=3 dep p=0.01 | 1,000,000 | 0.00707 [0.00691, 0.00724] | 0.00685 [0.00669, 0.00701] | -1.94 | 0.00716 [0.00700, 0.00733] | +0.74 | 151 / 467 | -12.71 | agree |
| rotated L=5 dep p=0.005 | 1,000,000 | 0.01414 [0.01391, 0.01437] | 0.01417 [0.01394, 0.01440] | +0.17 | 0.01405 [0.01382, 0.01429] | -0.53 | 1,107 / 990 | +2.55 | agree |
| unrotated L=5 dep p=0.005 | 1,000,000 | 0.01544 [0.01520, 0.01568] | 0.01531 [0.01507, 0.01555] | -0.75 | 0.01544 [0.01520, 0.01568] | +0.01 | 882 / 1,015 | -3.05 | agree |
| repetition L=5 dep p=0.01 | 1,000,000 | 0.00146 [0.00139, 0.00154] | 0.00140 [0.00132, 0.00147] | -1.18 | 0.00143 [0.00135, 0.00150] | -0.60 | 53 / 84 | -2.65 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's default `decode_shots` and its opt-in `fast=True` setting against stim's `decode_batch` on bit-packed shots. The fast decoder may break minimum-weight ties differently; ratios and the summary use the default, not the faster of the two.

Provisional timings: measured on a shared machine; to be re-run.

Who is faster, by step:

- build: stim faster in 1 of 24 circuits (sdim / stim from 0.631 at unrotated L=5 to 1.1 at repetition L=3); sdim faster at unrotated L=5 (1.59x), unrotated L=13 (1.55x), rotated L=11 (1.54x), unrotated L=11 (1.54x), unrotated L=9 (1.52x), rotated L=7 (1.49x), rotated L=9 (1.48x), rotated L=13 (1.48x), rotated L=15 (1.47x), rotated L=17 (1.46x), unrotated L=17 (1.43x), rotated L=5 (1.39x), rotated L=21 (1.38x), repetition L=17 (1.37x), unrotated L=7 (1.37x), unrotated L=3 (1.25x), repetition L=101 (1.25x), repetition L=33 (1.23x), repetition L=65 (1.21x), rotated L=3 (1.21x), unrotated L=15 (1.19x), repetition L=9 (1.15x), repetition L=5 (1.07x).
- dem: stim faster in 1 of 24 circuits (sdim / stim from 0.101 at rotated L=9 to 1.1 at repetition L=3); sdim faster at rotated L=9 (9.88x), rotated L=11 (9.87x), unrotated L=9 (9.84x), rotated L=13 (9.56x), unrotated L=7 (9.51x), rotated L=7 (8.89x), unrotated L=11 (8.47x), unrotated L=5 (8.23x), rotated L=21 (8.13x), rotated L=17 (7.67x), unrotated L=15 (7.29x), rotated L=5 (7.23x), rotated L=15 (7.11x), unrotated L=13 (7.03x), unrotated L=17 (6.96x), repetition L=33 (5.83x), repetition L=65 (5.56x), unrotated L=3 (5.35x), repetition L=101 (5.04x), repetition L=17 (4.67x), rotated L=3 (3.96x), repetition L=9 (3.72x), repetition L=5 (1.92x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 15.5 at repetition L=65 to 27.7 at unrotated L=13).
- frame_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0397 at repetition L=9 to 0.453 at repetition L=3); sdim faster at repetition L=9 (25.2x), rotated L=11 (21x), unrotated L=9 (19.2x), rotated L=13 (18.9x), unrotated L=5 (15.5x), rotated L=15 (14.5x), repetition L=65 (11.7x), rotated L=5 (10.4x), repetition L=33 (9.66x), repetition L=17 (9.01x), unrotated L=13 (7.91x), rotated L=7 (7.86x), rotated L=17 (7.74x), repetition L=101 (7.67x), unrotated L=15 (7.53x), rotated L=9 (7.5x), unrotated L=11 (7.43x), unrotated L=7 (7.18x), unrotated L=17 (5.67x), rotated L=21 (5.44x), repetition L=5 (4.4x), unrotated L=3 (4.16x), rotated L=3 (3.65x), repetition L=3 (2.21x).
- dem_compile: stim faster in 15 of 24 circuits (sdim / stim from 0.695 at unrotated L=7 to 5.11 at repetition L=101); sdim faster at unrotated L=7 (1.44x), rotated L=9 (1.38x), rotated L=7 (1.31x), rotated L=11 (1.27x), unrotated L=9 (1.26x), unrotated L=5 (1.22x), rotated L=13 (1.18x), unrotated L=3 (1.12x), rotated L=5 (1.03x).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0363 at unrotated L=9 to 0.137 at repetition L=101); sdim faster at unrotated L=9 (27.6x), rotated L=11 (24.3x), rotated L=13 (24x), unrotated L=11 (21.1x), rotated L=15 (19.8x), repetition L=9 (19.7x), unrotated L=5 (15.7x), rotated L=17 (11.2x), rotated L=9 (11.2x), rotated L=5 (10.9x), unrotated L=15 (10.7x), unrotated L=7 (10.4x), repetition L=33 (9.96x), rotated L=7 (9.89x), repetition L=5 (9.34x), repetition L=17 (9.17x), unrotated L=13 (8.85x), unrotated L=3 (8.65x), rotated L=3 (8.31x), rotated L=21 (8.12x), repetition L=3 (8.02x), unrotated L=17 (7.85x), repetition L=65 (7.52x), repetition L=101 (7.32x).
- decoder_compile: stim faster in 3 of 24 circuits (sdim / stim from 0.226 at unrotated L=9 to 1.73 at repetition L=3); sdim faster at unrotated L=9 (4.43x), rotated L=9 (4.32x), unrotated L=7 (4.27x), rotated L=11 (4.16x), rotated L=13 (4x), unrotated L=11 (3.93x), rotated L=7 (3.93x), unrotated L=5 (3.78x), rotated L=15 (3.48x), unrotated L=15 (3.44x), rotated L=17 (3.43x), unrotated L=13 (3.15x), rotated L=5 (3.14x), unrotated L=3 (3.1x), rotated L=21 (2.93x), unrotated L=17 (2.84x), rotated L=3 (2.12x), repetition L=33 (1.37x), repetition L=9 (1.27x), repetition L=17 (1.2x), repetition L=65 (1.15x).
- decode: stim faster in 0 of 24 circuits (sdim / stim from 0.42 at unrotated L=5 to 0.799 at unrotated L=17); sdim faster at unrotated L=5 (2.38x), rotated L=7 (2.32x), rotated L=5 (2.3x), repetition L=33 (2.28x), repetition L=17 (2.22x), unrotated L=7 (2.21x), repetition L=9 (2.2x), rotated L=9 (2.18x), repetition L=5 (2.13x), repetition L=65 (2.1x), unrotated L=9 (2.05x), rotated L=11 (2.04x), rotated L=3 (1.95x), unrotated L=3 (1.92x), repetition L=101 (1.89x), repetition L=3 (1.83x), rotated L=13 (1.83x), unrotated L=11 (1.79x), rotated L=15 (1.61x), unrotated L=13 (1.56x), rotated L=17 (1.55x), unrotated L=15 (1.32x), rotated L=21 (1.29x), unrotated L=17 (1.25x).

#### build

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 71.1 us (69.4 us - 79.6 us) | 86 us (82.8 us - 93 us) | 0.827 | 12.9 us (12.8 us - 14.2 us) |
| rotated L=5 | 207 us (202 us - 241 us) | 287 us (279 us - 331 us) | 0.721 | 43.8 us (43.1 us - 44.4 us) |
| rotated L=7 | 493 us (471 us - 503 us) | 736 us (706 us - 967 us) | 0.669 | 105 us (105 us - 144 us) |
| rotated L=9 | 1 ms (977 us - 1.01 ms) | 1.48 ms (1.45 ms - 1.51 ms) | 0.676 | 220 us (214 us - 239 us) |
| rotated L=11 | 1.74 ms (1.69 ms - 1.78 ms) | 2.68 ms (2.67 ms - 2.78 ms) | 0.648 | 406 us (393 us - 417 us) |
| rotated L=13 | 3.17 ms (3.01 ms - 3.21 ms) | 4.68 ms (4.58 ms - 5.16 ms) | 0.678 | 659 us (636 us - 664 us) |
| rotated L=15 | 4.78 ms (4.68 ms - 5.03 ms) | 7.03 ms (6.88 ms - 7.14 ms) | 0.679 | 994 us (983 us - 1.01 ms) |
| rotated L=17 | 7 ms (6.81 ms - 36.7 ms) | 10.2 ms (10.2 ms - 10.5 ms) | 0.687 | 1.48 ms (1.44 ms - 1.62 ms) |
| rotated L=21 | 13.8 ms (13.8 ms - 14.4 ms) | 19 ms (19 ms - 40.3 ms) | 0.727 | 2.74 ms (2.71 ms - 2.78 ms) |
| unrotated L=3 | 89 us (84.4 us - 97.3 us) | 111 us (109 us - 119 us) | 0.798 | 17.2 us (17 us - 17.7 us) |
| unrotated L=5 | 300 us (295 us - 366 us) | 476 us (457 us - 680 us) | 0.631 | 71 us (67.3 us - 85 us) |
| unrotated L=7 | 903 us (891 us - 951 us) | 1.23 ms (1.23 ms - 1.41 ms) | 0.733 | 186 us (184 us - 210 us) |
| unrotated L=9 | 1.73 ms (1.69 ms - 1.8 ms) | 2.64 ms (2.57 ms - 2.68 ms) | 0.657 | 393 us (389 us - 407 us) |
| unrotated L=11 | 3.38 ms (3.35 ms - 3.62 ms) | 5.21 ms (5.19 ms - 5.91 ms) | 0.648 | 741 us (715 us - 745 us) |
| unrotated L=13 | 5.74 ms (5.61 ms - 5.99 ms) | 8.88 ms (8.84 ms - 10.3 ms) | 0.647 | 1.26 ms (1.22 ms - 1.26 ms) |
| unrotated L=15 | 11.2 ms (9.67 ms - 48.6 ms) | 13.3 ms (13.2 ms - 13.5 ms) | 0.843 | 1.91 ms (1.87 ms - 1.93 ms) |
| unrotated L=17 | 13.6 ms (13.6 ms - 14.5 ms) | 19.5 ms (19.4 ms - 41.1 ms) | 0.697 | 2.81 ms (2.79 ms - 2.83 ms) |
| repetition L=3 | 40 us (37 us - 44.3 us) | 36.2 us (34.1 us - 39.9 us) | 1.1 | 5.21 us (5.17 us - 5.45 us) |
| repetition L=5 | 68.7 us (67.7 us - 116 us) | 73.4 us (70.8 us - 76.3 us) | 0.937 | 10.6 us (10.5 us - 15.3 us) |
| repetition L=9 | 155 us (153 us - 215 us) | 178 us (173 us - 198 us) | 0.869 | 25.5 us (25.1 us - 25.7 us) |
| repetition L=17 | 440 us (418 us - 486 us) | 603 us (545 us - 740 us) | 0.73 | 76 us (75 us - 84.4 us) |
| repetition L=33 | 1.46 ms (1.43 ms - 1.5 ms) | 1.79 ms (1.77 ms - 1.83 ms) | 0.815 | 246 us (237 us - 264 us) |
| repetition L=65 | 5.73 ms (5.61 ms - 37.9 ms) | 6.94 ms (6.86 ms - 7.24 ms) | 0.826 | 898 us (891 us - 909 us) |
| repetition L=101 | 14.2 ms (14.1 ms - 14.3 ms) | 17.7 ms (17.2 ms - 41.9 ms) | 0.8 | 2.38 ms (2.37 ms - 2.46 ms) |

#### dem

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 135 us (132 us - 160 us) | 535 us (516 us - 546 us) | 0.253 | 811 us (807 us - 819 us) |
| rotated L=5 | 545 us (531 us - 629 us) | 3.94 ms (3.93 ms - 3.96 ms) | 0.138 | 5.75 ms (5.73 ms - 5.8 ms) |
| rotated L=7 | 1.52 ms (1.47 ms - 1.56 ms) | 13.5 ms (13.5 ms - 13.5 ms) | 0.113 | 18.5 ms (18.4 ms - 18.6 ms) |
| rotated L=9 | 3.25 ms (3.17 ms - 3.34 ms) | 32.1 ms (32 ms - 32.2 ms) | 0.101 | 43.2 ms (43 ms - 43.3 ms) |
| rotated L=11 | 6.31 ms (6.16 ms - 6.69 ms) | 62.3 ms (62.1 ms - 62.4 ms) | 0.101 | 83.2 ms (82.8 ms - 84 ms) |
| rotated L=13 | 11.6 ms (11.3 ms - 12.2 ms) | 111 ms (110 ms - 111 ms) | 0.105 | 146 ms (145 ms - 158 ms) |
| rotated L=15 | 24.8 ms (24.1 ms - 26.1 ms) | 176 ms (176 ms - 178 ms) | 0.141 | 229 ms (228 ms - 230 ms) |
| rotated L=17 | 34.5 ms (34 ms - 34.8 ms) | 265 ms (262 ms - 269 ms) | 0.13 | 346 ms (346 ms - 354 ms) |
| rotated L=21 | 64.4 ms (62.7 ms - 67.3 ms) | 523 ms (522 ms - 539 ms) | 0.123 | 694 ms (691 ms - 703 ms) |
| unrotated L=3 | 186 us (179 us - 200 us) | 992 us (985 us - 1.02 ms) | 0.187 | 1.48 ms (1.46 ms - 1.52 ms) |
| unrotated L=5 | 934 us (927 us - 972 us) | 7.69 ms (7.69 ms - 7.7 ms) | 0.121 | 10.6 ms (10.6 ms - 10.6 ms) |
| unrotated L=7 | 2.73 ms (2.6 ms - 2.77 ms) | 26 ms (25.9 ms - 28.4 ms) | 0.105 | 35.2 ms (35.2 ms - 35.2 ms) |
| unrotated L=9 | 6.23 ms (6.1 ms - 6.56 ms) | 61.3 ms (61.2 ms - 62.1 ms) | 0.102 | 82 ms (82 ms - 82.8 ms) |
| unrotated L=11 | 14.6 ms (14.1 ms - 14.8 ms) | 124 ms (123 ms - 124 ms) | 0.118 | 164 ms (162 ms - 171 ms) |
| unrotated L=13 | 31.2 ms (30.6 ms - 32.4 ms) | 219 ms (217 ms - 236 ms) | 0.142 | 306 ms (297 ms - 323 ms) |
| unrotated L=15 | 48.2 ms (47.3 ms - 49 ms) | 351 ms (351 ms - 371 ms) | 0.137 | 459 ms (456 ms - 461 ms) |
| unrotated L=17 | 74.4 ms (71.6 ms - 75.7 ms) | 518 ms (517 ms - 519 ms) | 0.144 | 710 ms (705 ms - 711 ms) |
| repetition L=3 | 47.8 us (45.8 us - 70.5 us) | 43.7 us (42.9 us - 47.5 us) | 1.1 | 49.6 us (48.2 us - 70.3 us) |
| repetition L=5 | 93.3 us (86.2 us - 111 us) | 179 us (174 us - 202 us) | 0.52 | 192 us (188 us - 211 us) |
| repetition L=9 | 227 us (220 us - 260 us) | 845 us (829 us - 876 us) | 0.269 | 875 us (866 us - 896 us) |
| repetition L=17 | 804 us (755 us - 832 us) | 3.75 ms (3.72 ms - 3.78 ms) | 0.214 | 3.84 ms (3.82 ms - 3.84 ms) |
| repetition L=33 | 2.95 ms (2.79 ms - 3.21 ms) | 17.2 ms (17.2 ms - 17.3 ms) | 0.172 | 17.6 ms (17.6 ms - 17.6 ms) |
| repetition L=65 | 14.2 ms (13.7 ms - 14.7 ms) | 78.9 ms (78.5 ms - 87.3 ms) | 0.18 | 79.3 ms (79.1 ms - 80.4 ms) |
| repetition L=101 | 40.6 ms (40 ms - 41.3 ms) | 205 ms (204 ms - 213 ms) | 0.199 | 207 ms (206 ms - 208 ms) |

#### frame_compile

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 180 us (161 us - 204 us) | 9.73 us (8.93 us - 14 us) | 18.5 |
| rotated L=5 | 299 us (285 us - 356 us) | 18.2 us (17.8 us - 19.4 us) | 16.4 |
| rotated L=7 | 777 us (730 us - 789 us) | 34.5 us (33.5 us - 35.6 us) | 22.5 |
| rotated L=9 | 1.49 ms (1.41 ms - 1.58 ms) | 61.2 us (61.1 us - 63.8 us) | 24.4 |
| rotated L=11 | 2.37 ms (2.16 ms - 2.4 ms) | 103 us (101 us - 105 us) | 23 |
| rotated L=13 | 3.47 ms (3.4 ms - 4.24 ms) | 163 us (161 us - 190 us) | 21.4 |
| rotated L=15 | 6.4 ms (5.94 ms - 7.51 ms) | 262 us (253 us - 283 us) | 24.4 |
| rotated L=17 | 8.34 ms (7.92 ms - 9.4 ms) | 400 us (362 us - 436 us) | 20.8 |
| rotated L=21 | 14.1 ms (13.3 ms - 19.1 ms) | 766 us (762 us - 780 us) | 18.4 |
| unrotated L=3 | 206 us (174 us - 207 us) | 10.8 us (10.3 us - 12.2 us) | 19 |
| unrotated L=5 | 461 us (428 us - 468 us) | 24.5 us (23.7 us - 30.6 us) | 18.8 |
| unrotated L=7 | 1.38 ms (1.24 ms - 1.53 ms) | 52.2 us (51.6 us - 56.9 us) | 26.4 |
| unrotated L=9 | 2.49 ms (2.24 ms - 2.56 ms) | 103 us (100 us - 116 us) | 24.2 |
| unrotated L=11 | 4.36 ms (3.97 ms - 5.67 ms) | 184 us (182 us - 232 us) | 23.7 |
| unrotated L=13 | 8.86 ms (8.67 ms - 11.6 ms) | 320 us (313 us - 374 us) | 27.7 |
| unrotated L=15 | 12.5 ms (11.7 ms - 14 ms) | 518 us (489 us - 568 us) | 24.2 |
| unrotated L=17 | 19.2 ms (17.8 ms - 20 ms) | 767 us (719 us - 791 us) | 25 |
| repetition L=3 | 141 us (129 us - 154 us) | 7.28 us (6.26 us - 8.55 us) | 19.4 |
| repetition L=5 | 157 us (148 us - 188 us) | 9.5 us (8.61 us - 10.8 us) | 16.5 |
| repetition L=9 | 222 us (211 us - 283 us) | 14 us (12.9 us - 15.6 us) | 15.9 |
| repetition L=17 | 572 us (569 us - 603 us) | 28.2 us (27.3 us - 30 us) | 20.3 |
| repetition L=33 | 1.5 ms (1.39 ms - 1.6 ms) | 80.4 us (78.3 us - 110 us) | 18.6 |
| repetition L=65 | 4.35 ms (4.08 ms - 4.63 ms) | 281 us (270 us - 334 us) | 15.5 |
| repetition L=101 | 13.8 ms (13.4 ms - 16.2 ms) | 694 us (674 us - 704 us) | 19.9 |

#### frame_sample

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 13.4 ns (13.3 ns - 17.4 ns) | 72.6 ns (72.4 ns - 74.4 ns) | 0.184 | 48.8 ns (48.1 ns - 50.4 ns) | 0.274 |
| rotated L=5 | 43.9 ns (43.8 ns - 44.3 ns) | 456 ns (451 ns - 474 ns) | 0.0963 | 1.02 us (793 ns - 1.29 us) | 0.0963 |
| rotated L=7 | 114 ns (112 ns - 114 ns) | 892 ns (860 ns - 1.02 us) | 0.127 | 3.26 us (3.25 us - 3.31 us) | 0.127 |
| rotated L=9 | 253 ns (252 ns - 258 ns) | 1.9 us (1.86 us - 1.92 us) | 0.133 | 5.13 us (5.07 us - 5.2 us) | 0.133 |
| rotated L=11 | 477 ns (475 ns - 488 ns) | 10.6 us (9.8 us - 11 us) | 0.0452 | 10 us (9.95 us - 10 us) | 0.0477 |
| rotated L=13 | 858 ns (853 ns - 860 ns) | 17.5 us (15.5 us - 18.4 us) | 0.0492 | 16.2 us (16.2 us - 16.3 us) | 0.0529 |
| rotated L=15 | 1.55 us (1.51 us - 1.58 us) | 22.4 us (20.3 us - 22.7 us) | 0.0692 | 22.9 us (22.5 us - 23.1 us) | 0.0692 |
| rotated L=17 | 2.08 us (2.05 us - 2.16 us) | 16.1 us (16 us - 16.2 us) | 0.129 | 34.4 us (34.1 us - 34.6 us) | 0.129 |
| rotated L=21 | 3.94 us (3.84 us - 3.98 us) | 27.4 us (27.4 us - 27.5 us) | 0.144 | 21.4 us (21.3 us - 21.5 us) | 0.184 |
| unrotated L=3 | 19.8 ns (19.6 ns - 22 ns) | 106 ns (104 ns - 120 ns) | 0.187 | 82.3 ns (79.8 ns - 82.5 ns) | 0.24 |
| unrotated L=5 | 71.3 ns (71.3 ns - 71.5 ns) | 1.1 us (1.03 us - 1.16 us) | 0.0647 | 1.65 us (1.64 us - 1.73 us) | 0.0647 |
| unrotated L=7 | 209 ns (207 ns - 212 ns) | 1.5 us (1.49 us - 1.5 us) | 0.139 | 4.34 us (4.17 us - 4.43 us) | 0.139 |
| unrotated L=9 | 497 ns (490 ns - 512 ns) | 10.4 us (9.23 us - 10.9 us) | 0.0477 | 9.52 us (9.4 us - 9.75 us) | 0.0522 |
| unrotated L=11 | 956 ns (950 ns - 961 ns) | 7.1 us (6.97 us - 7.21 us) | 0.135 | 16.3 us (16.3 us - 16.4 us) | 0.135 |
| unrotated L=13 | 2.07 us (2.04 us - 2.12 us) | 16.4 us (16 us - 21.8 us) | 0.126 | 29.5 us (28.8 us - 31 us) | 0.126 |
| unrotated L=15 | 2.68 us (2.66 us - 2.72 us) | 20.2 us (20.2 us - 20.3 us) | 0.133 | 33.9 us (33.9 us - 34 us) | 0.133 |
| unrotated L=17 | 4.03 us (3.99 us - 4.12 us) | 27.6 us (27.5 us - 27.8 us) | 0.146 | 22.8 us (22.8 us - 23.7 us) | 0.176 |
| repetition L=3 | 9.49 ns (8.98 ns - 12.4 ns) | 28.3 ns (28.2 ns - 28.8 ns) | 0.335 | 21 ns (20.8 ns - 21.2 ns) | 0.453 |
| repetition L=5 | 10.4 ns (10.4 ns - 14.9 ns) | 68.7 ns (68.3 ns - 69.2 ns) | 0.152 | 45.9 ns (45.7 ns - 48.4 ns) | 0.227 |
| repetition L=9 | 23.6 ns (23.3 ns - 23.8 ns) | 594 ns (505 ns - 658 ns) | 0.0397 | 604 ns (540 ns - 649 ns) | 0.0397 |
| repetition L=17 | 69.9 ns (69.2 ns - 70.2 ns) | 630 ns (627 ns - 636 ns) | 0.111 | 2.37 us (2.34 us - 2.5 us) | 0.111 |
| repetition L=33 | 280 ns (278 ns - 285 ns) | 2.7 us (2.69 us - 2.88 us) | 0.104 | 7.19 us (7.15 us - 7.36 us) | 0.104 |
| repetition L=65 | 1.15 us (1.12 us - 1.26 us) | 13.4 us (13.2 us - 13.6 us) | 0.0858 | 20.2 us (20 us - 20.3 us) | 0.0858 |
| repetition L=101 | 2.87 us (2.78 us - 3.3 us) | 28.4 us (28.3 us - 28.5 us) | 0.101 | 22 us (21.9 us - 22.7 us) | 0.13 |

#### dem_compile

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 26.5 us (24.9 us - 31.3 us) | 23.5 us (20.4 us - 52.9 us) | 1.13 |
| rotated L=5 | 140 us (138 us - 2.2 ms) | 144 us (140 us - 168 us) | 0.971 |
| rotated L=7 | 360 us (356 us - 386 us) | 473 us (462 us - 528 us) | 0.761 |
| rotated L=9 | 843 us (839 us - 895 us) | 1.16 ms (1.12 ms - 1.2 ms) | 0.726 |
| rotated L=11 | 1.79 ms (1.75 ms - 5.13 ms) | 2.28 ms (2.23 ms - 2.42 ms) | 0.785 |
| rotated L=13 | 3.25 ms (3.21 ms - 3.62 ms) | 3.84 ms (3.81 ms - 3.9 ms) | 0.847 |
| rotated L=15 | 6.66 ms (6.46 ms - 7.11 ms) | 6.02 ms (5.97 ms - 6.15 ms) | 1.11 |
| rotated L=17 | 9.74 ms (9.35 ms - 10.4 ms) | 9.73 ms (9.44 ms - 10.3 ms) | 1 |
| rotated L=21 | 22.4 ms (20.1 ms - 23.1 ms) | 19 ms (18.8 ms - 19 ms) | 1.18 |
| unrotated L=3 | 35 us (33 us - 41.2 us) | 39 us (38.4 us - 47.2 us) | 0.897 |
| unrotated L=5 | 219 us (216 us - 292 us) | 267 us (264 us - 292 us) | 0.82 |
| unrotated L=7 | 671 us (633 us - 743 us) | 965 us (883 us - 967 us) | 0.695 |
| unrotated L=9 | 1.78 ms (1.75 ms - 5.2 ms) | 2.23 ms (2.17 ms - 2.29 ms) | 0.797 |
| unrotated L=11 | 5.09 ms (4.61 ms - 5.38 ms) | 4.88 ms (4.69 ms - 4.91 ms) | 1.04 |
| unrotated L=13 | 10.9 ms (10.2 ms - 12.9 ms) | 7.5 ms (7.43 ms - 8.06 ms) | 1.46 |
| unrotated L=15 | 16.2 ms (14.6 ms - 17.4 ms) | 13.1 ms (13 ms - 13.2 ms) | 1.24 |
| unrotated L=17 | 27 ms (26 ms - 27.2 ms) | 19.6 ms (19.5 ms - 19.7 ms) | 1.38 |
| repetition L=3 | 13.2 us (12 us - 22 us) | 7.43 us (6.91 us - 13.5 us) | 1.77 |
| repetition L=5 | 20.7 us (17.4 us - 21.9 us) | 9.75 us (9.47 us - 10.6 us) | 2.12 |
| repetition L=9 | 39.7 us (36.1 us - 66.4 us) | 20.2 us (19.8 us - 20.7 us) | 1.97 |
| repetition L=17 | 171 us (166 us - 202 us) | 61.7 us (58.9 us - 93.8 us) | 2.77 |
| repetition L=33 | 680 us (650 us - 839 us) | 220 us (215 us - 245 us) | 3.1 |
| repetition L=65 | 3.86 ms (3.65 ms - 4.12 ms) | 968 us (924 us - 1.01 ms) | 3.98 |
| repetition L=101 | 12 ms (10.6 ms - 84.2 ms) | 2.34 ms (2.26 ms - 2.4 ms) | 5.11 |

#### dem_sample

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 5.57 ns (5.49 ns - 6.49 ns) | 70.4 ns (69.8 ns - 71.3 ns) | 0.0792 | 46.3 ns (45.3 ns - 46.8 ns) | 0.12 |
| rotated L=5 | 32.5 ns (32.4 ns - 32.9 ns) | 354 ns (352 ns - 359 ns) | 0.0918 | 1.34 us (1.33 us - 1.38 us) | 0.0918 |
| rotated L=7 | 90.9 ns (90.2 ns - 92.2 ns) | 899 ns (899 ns - 904 ns) | 0.101 | 3.31 us (3.21 us - 3.33 us) | 0.101 |
| rotated L=9 | 194 ns (192 ns - 194 ns) | 2.16 us (2.14 us - 2.22 us) | 0.0896 | 5.49 us (5.39 us - 5.52 us) | 0.0896 |
| rotated L=11 | 380 ns (378 ns - 393 ns) | 9.21 us (8.9 us - 9.32 us) | 0.0412 | 10.4 us (10.4 us - 10.4 us) | 0.0412 |
| rotated L=13 | 636 ns (624 ns - 746 ns) | 15.3 us (14.5 us - 16.7 us) | 0.0417 | 17.1 us (17 us - 24 us) | 0.0417 |
| rotated L=15 | 1.15 us (1.1 us - 1.2 us) | 22.8 us (22.3 us - 23.5 us) | 0.0504 | 24.4 us (24.2 us - 24.8 us) | 0.0504 |
| rotated L=17 | 1.59 us (1.56 us - 1.61 us) | 17.8 us (17.7 us - 18 us) | 0.0894 | 35.5 us (35.3 us - 35.6 us) | 0.0894 |
| rotated L=21 | 3.21 us (3.18 us - 3.33 us) | 31.8 us (30.8 us - 32.1 us) | 0.101 | 26 us (25.3 us - 29.5 us) | 0.123 |
| unrotated L=3 | 9.56 ns (8.92 ns - 11.5 ns) | 109 ns (107 ns - 128 ns) | 0.0881 | 82.7 ns (81.1 ns - 85 ns) | 0.116 |
| unrotated L=5 | 54.5 ns (53.6 ns - 55.3 ns) | 858 ns (805 ns - 867 ns) | 0.0636 | 1.71 us (1.65 us - 1.72 us) | 0.0636 |
| unrotated L=7 | 161 ns (161 ns - 164 ns) | 1.68 us (1.66 us - 1.74 us) | 0.0963 | 4.37 us (4.31 us - 4.47 us) | 0.0963 |
| unrotated L=9 | 363 ns (358 ns - 366 ns) | 10.4 us (9.92 us - 10.9 us) | 0.0351 | 10 us (9.78 us - 10.1 us) | 0.0363 |
| unrotated L=11 | 723 ns (719 ns - 825 ns) | 15.2 us (15 us - 16.8 us) | 0.0475 | 17.4 us (17.1 us - 17.5 us) | 0.0475 |
| unrotated L=13 | 1.53 us (1.5 us - 1.58 us) | 13.6 us (13.5 us - 14.3 us) | 0.113 | 31.3 us (30.5 us - 31.4 us) | 0.113 |
| unrotated L=15 | 2.04 us (1.98 us - 2.11 us) | 21.8 us (21.5 us - 22 us) | 0.0935 | 36.3 us (33.8 us - 37.1 us) | 0.0935 |
| unrotated L=17 | 3.39 us (3.34 us - 3.53 us) | 31.1 us (31.1 us - 32.1 us) | 0.109 | 26.6 us (26.6 us - 28.1 us) | 0.127 |
| repetition L=3 | 2.26 ns (2.22 ns - 2.37 ns) | 24.7 ns (24.6 ns - 24.9 ns) | 0.0914 | 18.1 ns (18 ns - 18.5 ns) | 0.125 |
| repetition L=5 | 4.42 ns (4.3 ns - 5.99 ns) | 64.3 ns (64 ns - 64.6 ns) | 0.0688 | 41.3 ns (40.5 ns - 41.9 ns) | 0.107 |
| repetition L=9 | 19.1 ns (18.6 ns - 19.7 ns) | 470 ns (446 ns - 518 ns) | 0.0406 | 375 ns (338 ns - 565 ns) | 0.0509 |
| repetition L=17 | 65.6 ns (64.4 ns - 66.7 ns) | 602 ns (601 ns - 602 ns) | 0.109 | 2.45 us (2.38 us - 2.48 us) | 0.109 |
| repetition L=33 | 263 ns (260 ns - 269 ns) | 2.62 us (2.61 us - 2.64 us) | 0.1 | 6.79 us (6.71 us - 6.82 us) | 0.1 |
| repetition L=65 | 1.18 us (1.11 us - 1.32 us) | 8.9 us (8.89 us - 8.98 us) | 0.133 | 19.6 us (19.6 us - 19.8 us) | 0.133 |
| repetition L=101 | 2.92 us (2.87 us - 2.96 us) | 28 us (27.9 us - 28.1 us) | 0.104 | 21.4 us (21.3 us - 23.2 us) | 0.137 |

#### decoder_compile

Provisional timings: measured on a shared machine; to be re-run.

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 111 us (102 us - 113 us) | 111 us (106 us - 115 us) | 235 us (225 us - 287 us) | 0.472 |
| rotated L=5 | 491 us (444 us - 545 us) | 481 us (448 us - 1.85 ms) | 1.54 ms (1.51 ms - 1.56 ms) | 0.318 |
| rotated L=7 | 1.19 ms (1.14 ms - 1.23 ms) | 1.21 ms (1.2 ms - 2.91 ms) | 4.67 ms (4.63 ms - 4.7 ms) | 0.254 |
| rotated L=9 | 2.44 ms (2.42 ms - 2.59 ms) | 2.49 ms (2.43 ms - 4.24 ms) | 10.5 ms (10.5 ms - 11.1 ms) | 0.232 |
| rotated L=11 | 4.8 ms (4.76 ms - 5.02 ms) | 5.05 ms (5.04 ms - 5.09 ms) | 20 ms (19.9 ms - 21.6 ms) | 0.24 |
| rotated L=13 | 8.52 ms (8.19 ms - 8.8 ms) | 10.5 ms (10.3 ms - 11.5 ms) | 34.1 ms (33.8 ms - 34.1 ms) | 0.25 |
| rotated L=15 | 15.5 ms (15.3 ms - 18.8 ms) | 16.1 ms (15.7 ms - 16.7 ms) | 53.7 ms (53.4 ms - 55.4 ms) | 0.288 |
| rotated L=17 | 23.3 ms (21.9 ms - 25.3 ms) | 24.1 ms (22.9 ms - 24.4 ms) | 80 ms (79.6 ms - 80.5 ms) | 0.292 |
| rotated L=21 | 52.3 ms (49.5 ms - 53 ms) | 51.8 ms (49.9 ms - 53.3 ms) | 153 ms (152 ms - 174 ms) | 0.342 |
| unrotated L=3 | 144 us (139 us - 152 us) | 150 us (142 us - 189 us) | 448 us (428 us - 477 us) | 0.322 |
| unrotated L=5 | 767 us (702 us - 842 us) | 740 us (693 us - 2.04 ms) | 2.9 ms (2.87 ms - 2.93 ms) | 0.265 |
| unrotated L=7 | 2.09 ms (2.04 ms - 2.15 ms) | 2.07 ms (2.03 ms - 4.13 ms) | 8.94 ms (8.85 ms - 9.04 ms) | 0.234 |
| unrotated L=9 | 4.57 ms (4.52 ms - 4.91 ms) | 5.06 ms (5.03 ms - 5.18 ms) | 20.2 ms (20.2 ms - 20.3 ms) | 0.226 |
| unrotated L=11 | 10 ms (9.71 ms - 10.6 ms) | 10.9 ms (10.3 ms - 11.4 ms) | 39.5 ms (39.2 ms - 39.7 ms) | 0.254 |
| unrotated L=13 | 21.6 ms (20.9 ms - 22.5 ms) | 21 ms (19.7 ms - 21.4 ms) | 68.2 ms (67.4 ms - 81.8 ms) | 0.317 |
| unrotated L=15 | 31 ms (30.2 ms - 37.5 ms) | 35.3 ms (33.7 ms - 36.5 ms) | 107 ms (107 ms - 108 ms) | 0.29 |
| unrotated L=17 | 55.7 ms (54.2 ms - 59 ms) | 56.8 ms (53.5 ms - 108 ms) | 158 ms (157 ms - 159 ms) | 0.352 |
| repetition L=3 | 37.1 us (34.5 us - 42.9 us) | 41.7 us (37.7 us - 65.2 us) | 21.5 us (20.9 us - 23.7 us) | 1.73 |
| repetition L=5 | 59.7 us (55.5 us - 90 us) | 60.8 us (57.4 us - 94.4 us) | 52 us (51.6 us - 95 us) | 1.15 |
| repetition L=9 | 124 us (115 us - 145 us) | 121 us (115 us - 154 us) | 157 us (152 us - 217 us) | 0.789 |
| repetition L=17 | 451 us (410 us - 520 us) | 465 us (442 us - 1.71 ms) | 543 us (523 us - 551 us) | 0.831 |
| repetition L=33 | 1.46 ms (1.41 ms - 1.48 ms) | 1.47 ms (1.42 ms - 1.55 ms) | 2 ms (1.94 ms - 2 ms) | 0.729 |
| repetition L=65 | 6.69 ms (6.35 ms - 6.97 ms) | 7.59 ms (6.96 ms - 19.4 ms) | 7.71 ms (7.61 ms - 7.79 ms) | 0.868 |
| repetition L=101 | 22.8 ms (22.4 ms - 36.5 ms) | 21.1 ms (20.4 ms - 21.5 ms) | 19.6 ms (19.2 ms - 19.8 ms) | 1.17 |

#### decode

Provisional timings: measured on a shared machine; to be re-run.

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 26.2 ns (25.7 ns - 26.4 ns) | 47.2 ns (46.8 ns - 47.7 ns) | 50.9 ns (50.5 ns - 51.2 ns) | 0.514 |
| rotated L=5 | 147 ns (146 ns - 147 ns) | 349 ns (348 ns - 349 ns) | 337 ns (337 ns - 339 ns) | 0.435 |
| rotated L=7 | 465 ns (464 ns - 470 ns) | 1.12 us (1.11 us - 1.12 us) | 1.08 us (1.08 us - 1.09 us) | 0.431 |
| rotated L=9 | 1.12 us (1.12 us - 1.13 us) | 2.57 us (2.55 us - 2.63 us) | 2.45 us (2.44 us - 2.56 us) | 0.458 |
| rotated L=11 | 2.27 us (2.26 us - 2.29 us) | 4.87 us (4.86 us - 4.97 us) | 4.63 us (4.62 us - 4.73 us) | 0.491 |
| rotated L=13 | 4.35 us (4.33 us - 4.41 us) | 9.04 us (9.01 us - 9.15 us) | 7.96 us (7.92 us - 7.96 us) | 0.546 |
| rotated L=15 | 7.97 us (7.6 us - 8.16 us) | 13.7 us (13.5 us - 13.8 us) | 12.8 us (12.8 us - 13 us) | 0.622 |
| rotated L=17 | 12.7 us (12.6 us - 13.2 us) | 20.6 us (20.6 us - 21.2 us) | 19.7 us (19.6 us - 19.8 us) | 0.646 |
| rotated L=21 | 30.9 us (30.7 us - 31.5 us) | 41.8 us (41.5 us - 43.2 us) | 39.8 us (39.7 us - 40.6 us) | 0.776 |
| unrotated L=3 | 45.8 ns (45.3 ns - 46.7 ns) | 97.3 ns (95.2 ns - 101 ns) | 87.8 ns (87.4 ns - 89.4 ns) | 0.521 |
| unrotated L=5 | 272 ns (270 ns - 284 ns) | 699 ns (692 ns - 701 ns) | 648 ns (646 ns - 655 ns) | 0.42 |
| unrotated L=7 | 968 ns (967 ns - 996 ns) | 2.2 us (2.19 us - 2.27 us) | 2.14 us (2.09 us - 2.2 us) | 0.453 |
| unrotated L=9 | 2.34 us (2.33 us - 2.35 us) | 5.13 us (5.12 us - 5.3 us) | 4.8 us (4.78 us - 4.93 us) | 0.487 |
| unrotated L=11 | 5.34 us (5.31 us - 5.36 us) | 10.5 us (10.4 us - 10.6 us) | 9.57 us (9.42 us - 9.64 us) | 0.558 |
| unrotated L=13 | 10.8 us (10.7 us - 10.9 us) | 18 us (17.6 us - 18.2 us) | 16.9 us (16.7 us - 17.1 us) | 0.64 |
| unrotated L=15 | 20.7 us (20.2 us - 21 us) | 28.8 us (28.5 us - 29.3 us) | 27.4 us (27.2 us - 28 us) | 0.756 |
| unrotated L=17 | 34.4 us (34.3 us - 35.4 us) | 44.3 us (43.3 us - 45.5 us) | 43.1 us (42.4 us - 43.7 us) | 0.799 |
| repetition L=3 | 10.2 ns (9.97 ns - 10.8 ns) | 18.2 ns (17.9 ns - 19 ns) | 18.8 ns (18.7 ns - 18.8 ns) | 0.546 |
| repetition L=5 | 18.2 ns (17.6 ns - 18.4 ns) | 35.1 ns (35 ns - 36 ns) | 38.7 ns (38.6 ns - 38.8 ns) | 0.469 |
| repetition L=9 | 48.5 ns (48 ns - 49.2 ns) | 113 ns (113 ns - 114 ns) | 107 ns (107 ns - 109 ns) | 0.454 |
| repetition L=17 | 160 ns (158 ns - 161 ns) | 390 ns (389 ns - 391 ns) | 354 ns (354 ns - 355 ns) | 0.45 |
| repetition L=33 | 599 ns (593 ns - 685 ns) | 1.49 us (1.49 us - 1.5 us) | 1.36 us (1.36 us - 1.37 us) | 0.439 |
| repetition L=65 | 2.79 us (2.78 us - 2.8 us) | 6.37 us (6.37 us - 6.39 us) | 5.86 us (5.68 us - 5.95 us) | 0.475 |
| repetition L=101 | 8.7 us (8.54 us - 8.72 us) | 17.1 us (17 us - 17.2 us) | 16.4 us (16.1 us - 16.7 us) | 0.529 |

#### First call in a warm process (compile or JIT included)

Provisional timings: measured on a shared machine; to be re-run.

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 5.04 ms | 406 us | 3.06 ms | 787 us | 160 us | 9.06 us | 2.36 ms | 267 us |
| rotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 1.93 ms | 199 us |
| rotated L=3 | stim | 153 us | 579 us | 172 us | 10.1 us | 109 us | 17 us | 333 us | 260 us |
| rotated L=5 | sdim | 4.86 ms | 1.29 ms | 3.67 ms | 1.13 ms | 468 us | 13.8 us | 2.66 ms | 689 us |
| rotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 2.8 ms | 552 us |
| rotated L=5 | stim | 455 us | 4.19 ms | 295 us | 18.9 us | 264 us | 110 us | 1.67 ms | 492 us |
| rotated L=7 | sdim | 5.39 ms | 3.32 ms | 4.75 ms | 896 us | 3.44 ms | 20.7 us | 3.72 ms | 1.3 ms |
| rotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 3.78 ms | 976 us |
| rotated L=7 | stim | 857 us | 13.8 ms | 388 us | 43.8 us | 720 us | 323 us | 5.13 ms | 921 us |
| rotated L=9 | sdim | 5.92 ms | 6.86 ms | 5.78 ms | 1.37 ms | 1.59 ms | 29.8 us | 5.61 ms | 2.47 ms |
| rotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 5.41 ms | 1.68 ms |
| rotated L=9 | stim | 1.74 ms | 32.9 ms | 415 us | 63.7 us | 2.56 ms | 776 us | 11.2 ms | 1.57 ms |
| rotated L=11 | sdim | 7.15 ms | 13.4 ms | 8.28 ms | 2.34 ms | 2.83 ms | 46.8 us | 8.78 ms | 4.58 ms |
| rotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 9.92 ms | 3.02 ms |
| rotated L=11 | stim | 3.14 ms | 64.7 ms | 486 us | 109 us | 3.14 ms | 1.43 ms | 20.8 ms | 2.67 ms |
| rotated L=13 | sdim | 9.92 ms | 22.6 ms | 11.1 ms | 3.45 ms | 4.53 ms | 50.6 us | 12.7 ms | 7.65 ms |
| rotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 14.3 ms | 6.15 ms |
| rotated L=13 | stim | 4.98 ms | 113 ms | 873 us | 170 us | 4.54 ms | 2.39 ms | 35.9 ms | 4.78 ms |
| rotated L=15 | sdim | 12.7 ms | 35.8 ms | 16.6 ms | 7.27 ms | 10.5 ms | 90.9 us | 20.2 ms | 13.4 ms |
| rotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 20 ms | 8.22 ms |
| rotated L=15 | stim | 8.65 ms | 180 ms | 803 us | 280 us | 7.07 ms | 3.84 ms | 54.3 ms | 7.51 ms |
| rotated L=17 | sdim | 13.4 ms | 48.9 ms | 18.9 ms | 7.66 ms | 12.2 ms | 86.8 us | 25.8 ms | 17.9 ms |
| rotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 27.2 ms | 12.2 ms |
| rotated L=17 | stim | 11.4 ms | 276 ms | 1.05 ms | 369 us | 10.5 ms | 5.83 ms | 79.9 ms | 14.5 ms |
| rotated L=21 | sdim | 21.9 ms | 95.7 ms | 30.6 ms | 15.5 ms | 22.3 ms | 154 us | 53.8 ms | 38.9 ms |
| rotated L=21 | sdim fast | not run | not run | not run | not run | not run | not run | 53.5 ms | 27.7 ms |
| rotated L=21 | stim | 22.1 ms | 531 ms | 1.48 ms | 693 us | 20.2 ms | 10.8 ms | 160 ms | 21.9 ms |
| unrotated L=3 | sdim | 5.33 ms | 846 us | 3.24 ms | 820 us | 175 us | 10.1 us | 2.77 ms | 308 us |
| unrotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 2.24 ms | 212 us |
| unrotated L=3 | stim | 184 us | 1.1 ms | 198 us | 12.2 us | 121 us | 30.5 us | 751 us | 358 us |
| unrotated L=5 | sdim | 4.71 ms | 2.24 ms | 4.31 ms | 1.3 ms | 695 us | 15.8 us | 3.12 ms | 881 us |
| unrotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 2.79 ms | 628 us |
| unrotated L=5 | stim | 596 us | 7.95 ms | 278 us | 34.3 us | 465 us | 191 us | 3.16 ms | 641 us |
| unrotated L=7 | sdim | 5.68 ms | 6.42 ms | 5.94 ms | 1.31 ms | 1.31 ms | 70.7 us | 5.66 ms | 2.24 ms |
| unrotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 4.69 ms | 1.49 ms |
| unrotated L=7 | stim | 1.42 ms | 26.7 ms | 387 us | 58.5 us | 1.44 ms | 678 us | 10.3 ms | 1.64 ms |
| unrotated L=9 | sdim | 6.91 ms | 13.5 ms | 8.87 ms | 2.23 ms | 2.99 ms | 38.1 us | 7.95 ms | 4.4 ms |
| unrotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 9.61 ms | 8.97 ms |
| unrotated L=9 | stim | 3.03 ms | 63.3 ms | 478 us | 110 us | 2.75 ms | 1.46 ms | 21.3 ms | 2.71 ms |
| unrotated L=11 | sdim | 10.2 ms | 24.4 ms | 12.6 ms | 3.92 ms | 6.57 ms | 70.8 us | 14 ms | 8.46 ms |
| unrotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 14.1 ms | 6.8 ms |
| unrotated L=11 | stim | 5.7 ms | 126 ms | 720 us | 201 us | 5.39 ms | 2.78 ms | 40.1 ms | 5.31 ms |
| unrotated L=13 | sdim | 13.7 ms | 45 ms | 20.8 ms | 8.16 ms | 10.1 ms | 102 us | 25.8 ms | 17 ms |
| unrotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 24 ms | 10.7 ms |
| unrotated L=13 | stim | 11.2 ms | 225 ms | 1.03 ms | 325 us | 8.65 ms | 4.86 ms | 74.7 ms | 10.1 ms |
| unrotated L=15 | sdim | 18 ms | 65.9 ms | 25.9 ms | 12.2 ms | 14.8 ms | 116 us | 34.7 ms | 25.6 ms |
| unrotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 38.9 ms | 16.7 ms |
| unrotated L=15 | stim | 14.7 ms | 355 ms | 1.3 ms | 515 us | 14 ms | 7.42 ms | 110 ms | 15.3 ms |
| unrotated L=17 | sdim | 22.5 ms | 95.7 ms | 38.6 ms | 16.9 ms | 24.3 ms | 213 us | 60.7 ms | 37.8 ms |
| unrotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 59.6 ms | 25 ms |
| unrotated L=17 | stim | 22.5 ms | 524 ms | 1.32 ms | 748 us | 21.1 ms | 11 ms | 165 ms | 27.3 ms |
| repetition L=3 | sdim | 6.27 ms | 492 us | 2.68 ms | 682 us | 144 us | 7.68 us | 2.45 ms | 171 us |
| repetition L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 1.99 ms | 163 us |
| repetition L=3 | stim | 93.6 us | 83.3 us | 180 us | 8.08 us | 70.6 us | 7.38 us | 118 us | 248 us |
| repetition L=5 | sdim | 4.69 ms | 380 us | 2.74 ms | 620 us | 508 us | 10.4 us | 2.14 ms | 208 us |
| repetition L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 2.04 ms | 187 us |
| repetition L=5 | stim | 132 us | 228 us | 236 us | 10.8 us | 73.4 us | 10.2 us | 167 us | 311 us |
| repetition L=9 | sdim | 4.79 ms | 620 us | 3.16 ms | 864 us | 177 us | 11 us | 2.34 ms | 501 us |
| repetition L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 2.04 ms | 338 us |
| repetition L=9 | stim | 394 us | 919 us | 252 us | 14.5 us | 88.1 us | 20.2 us | 252 us | 288 us |
| repetition L=17 | sdim | 5.32 ms | 1.81 ms | 3.65 ms | 700 us | 2.84 ms | 16.7 us | 2.79 ms | 925 us |
| repetition L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 2.54 ms | 614 us |
| repetition L=17 | stim | 699 us | 3.85 ms | 302 us | 37.8 us | 231 us | 54.5 us | 687 us | 612 us |
| repetition L=33 | sdim | 6.65 ms | 6.43 ms | 5.87 ms | 1.41 ms | 1.14 ms | 30.4 us | 4.04 ms | 2.33 ms |
| repetition L=33 | sdim fast | not run | not run | not run | not run | not run | not run | 5.87 ms | 1.54 ms |
| repetition L=33 | stim | 2.13 ms | 17.4 ms | 438 us | 82.3 us | 425 us | 196 us | 2.51 ms | 1.6 ms |
| repetition L=65 | sdim | 11.6 ms | 22.3 ms | 11.4 ms | 4.22 ms | 4.45 ms | 59.1 us | 10.3 ms | 9.08 ms |
| repetition L=65 | sdim fast | not run | not run | not run | not run | not run | not run | 11.6 ms | 7.25 ms |
| repetition L=65 | stim | 9.11 ms | 78.7 ms | 1.06 ms | 340 us | 1.5 ms | 741 us | 8.52 ms | 5.26 ms |
| repetition L=101 | sdim | 22.2 ms | 57.8 ms | 24 ms | 11.7 ms | 12 ms | 123 us | 23.9 ms | 28.7 ms |
| repetition L=101 | sdim fast | not run | not run | not run | not run | not run | not run | 26.4 ms | 23.4 ms |
| repetition L=101 | stim | 19.7 ms | 205 ms | 1.68 ms | 678 us | 3.7 ms | 1.86 ms | 20.5 ms | 14.2 ms |

#### Fitted exponents

Provisional timings: measured on a shared machine; to be re-run.

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 2.75 (9 pts) | 2.82 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.24 (9 pts) | 3.52 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.37 (9 pts) | 2.29 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.01 (9 pts) | 3.28 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.46 (9 pts) | 3.44 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.25 (9 pts) | 3.38 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 3.14 (9 pts) | 3.30 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 3.62 (9 pts) | 3.39 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 2.98 (8 pts) | 3.00 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.51 (8 pts) | 3.59 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.69 (8 pts) | 2.51 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.16 (8 pts) | 3.14 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.90 (8 pts) | 3.58 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.38 (8 pts) | 3.27 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.41 (8 pts) | 3.36 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 3.82 (8 pts) | 3.52 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.69 (7 pts) | 1.77 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.94 (7 pts) | 2.39 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.32 (7 pts) | 1.31 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 1.71 (7 pts) | 1.93 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.99 (7 pts) | 1.70 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 2.08 (7 pts) | 1.92 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 1.84 (7 pts) | 1.94 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.93 (7 pts) | 1.94 (7 pts) |

#### Plots

Provisional timings: measured on a shared machine; to be re-run.

![rotated per_shot](stim_rotated_per_shot.png)
![rotated per_call](stim_rotated_per_call.png)
![unrotated per_shot](stim_unrotated_per_shot.png)
![unrotated per_call](stim_unrotated_per_call.png)
![repetition per_shot](stim_repetition_per_shot.png)
![repetition per_call](stim_repetition_per_call.png)

### d > 2

stim simulates qubits only. At d > 2 its adapter reports the circuit itself (`build`) as "not supported", and every other step needs it. The sdim suite covers sdim at d > 2.

| circuit | step | stim | reason |
|---|---|---|---|
| rotated L=3 d=3 | build | not supported | stim simulates qubits only; this circuit has d = 3 |
| rotated L=3 d=5 | build | not supported | stim simulates qubits only; this circuit has d = 5 |
| rotated L=3 d=65537 | build | not supported | stim simulates qubits only; this circuit has d = 65537 |
| rotated L=3 d=2147483629 | build | not supported | stim simulates qubits only; this circuit has d = 2147483629 |

### sdim setup by input lifetime

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | dem | 406 us | 135 us (132 us - 160 us) | 63.8 us (60.2 us - 83.7 us) |
| rotated-L3-r3-d2-dep-p0.001 | frame_compile | 3.06 ms | 180 us (161 us - 204 us) | 94 us (64.2 us - 368 us) |
| rotated-L3-r3-d2-dep-p0.001 | dem_compile | 160 us | 26.5 us (24.9 us - 31.3 us) | 17 us (16.6 us - 18.2 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | 2.36 ms | 111 us (102 us - 113 us) | 97 us (78.7 us - 111 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 1.93 ms | 111 us (106 us - 115 us) | 80.2 us (70.6 us - 88.8 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem | 1.29 ms | 545 us (531 us - 629 us) | 282 us (266 us - 299 us) |
| rotated-L5-r5-d2-dep-p0.001 | frame_compile | 3.67 ms | 299 us (285 us - 356 us) | 107 us (76.4 us - 433 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem_compile | 468 us | 140 us (138 us - 2.2 ms) | 67.6 us (65.6 us - 68.6 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile | 2.66 ms | 491 us (444 us - 545 us) | 339 us (328 us - 382 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 2.8 ms | 481 us (448 us - 1.85 ms) | 341 us (330 us - 367 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem | 3.32 ms | 1.52 ms (1.47 ms - 1.56 ms) | 851 us (839 us - 858 us) |
| rotated-L7-r7-d2-dep-p0.001 | frame_compile | 4.75 ms | 777 us (730 us - 789 us) | 183 us (95.8 us - 406 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem_compile | 3.44 ms | 360 us (356 us - 386 us) | 190 us (187 us - 233 us) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile | 3.72 ms | 1.19 ms (1.14 ms - 1.23 ms) | 1.02 ms (1.01 ms - 1.03 ms) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 3.78 ms | 1.21 ms (1.2 ms - 2.91 ms) | 1.01 ms (1 ms - 1.05 ms) |
| rotated-L9-r9-d2-dep-p0.001 | dem | 6.86 ms | 3.25 ms (3.17 ms - 3.34 ms) | 1.82 ms (1.8 ms - 2.07 ms) |
| rotated-L9-r9-d2-dep-p0.001 | frame_compile | 5.78 ms | 1.49 ms (1.41 ms - 1.58 ms) | 155 us (138 us - 485 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.59 ms | 843 us (839 us - 895 us) | 445 us (435 us - 531 us) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile | 5.61 ms | 2.44 ms (2.42 ms - 2.59 ms) | 2.07 ms (2.06 ms - 2.12 ms) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 5.41 ms | 2.49 ms (2.43 ms - 4.24 ms) | 2.06 ms (2.02 ms - 2.11 ms) |
| rotated-L11-r11-d2-dep-p0.001 | dem | 13.4 ms | 6.31 ms (6.16 ms - 6.69 ms) | 3.32 ms (3.24 ms - 4.4 ms) |
| rotated-L11-r11-d2-dep-p0.001 | frame_compile | 8.28 ms | 2.37 ms (2.16 ms - 2.4 ms) | 224 us (203 us - 571 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem_compile | 2.83 ms | 1.79 ms (1.75 ms - 5.13 ms) | 905 us (858 us - 962 us) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile | 8.78 ms | 4.8 ms (4.76 ms - 5.02 ms) | 3.82 ms (3.81 ms - 4 ms) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 9.92 ms | 5.05 ms (5.04 ms - 5.09 ms) | 4.22 ms (4.18 ms - 4.34 ms) |
| rotated-L13-r13-d2-dep-p0.001 | dem | 22.6 ms | 11.6 ms (11.3 ms - 12.2 ms) | 6.72 ms (6.61 ms - 7.83 ms) |
| rotated-L13-r13-d2-dep-p0.001 | frame_compile | 11.1 ms | 3.47 ms (3.4 ms - 4.24 ms) | 353 us (324 us - 764 us) |
| rotated-L13-r13-d2-dep-p0.001 | dem_compile | 4.53 ms | 3.25 ms (3.21 ms - 3.62 ms) | 1.65 ms (1.6 ms - 1.68 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile | 12.7 ms | 8.52 ms (8.19 ms - 8.8 ms) | 6.56 ms (6.46 ms - 6.6 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 14.3 ms | 10.5 ms (10.3 ms - 11.5 ms) | 8.1 ms (8.06 ms - 9.14 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem | 35.8 ms | 24.8 ms (24.1 ms - 26.1 ms) | 13 ms (12.2 ms - 14.9 ms) |
| rotated-L15-r15-d2-dep-p0.001 | frame_compile | 16.6 ms | 6.4 ms (5.94 ms - 7.51 ms) | 612 us (560 us - 973 us) |
| rotated-L15-r15-d2-dep-p0.001 | dem_compile | 10.5 ms | 6.66 ms (6.46 ms - 7.11 ms) | 3.13 ms (3.12 ms - 3.37 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile | 20.2 ms | 15.5 ms (15.3 ms - 18.8 ms) | 11.3 ms (11 ms - 12 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 20 ms | 16.1 ms (15.7 ms - 16.7 ms) | 12.7 ms (12.4 ms - 12.8 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem | 48.9 ms | 34.5 ms (34 ms - 34.8 ms) | 21.5 ms (20.4 ms - 24.8 ms) |
| rotated-L17-r17-d2-dep-p0.001 | frame_compile | 18.9 ms | 8.34 ms (7.92 ms - 9.4 ms) | 687 us (609 us - 1.04 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem_compile | 12.2 ms | 9.74 ms (9.35 ms - 10.4 ms) | 3.99 ms (3.73 ms - 4.13 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile | 25.8 ms | 23.3 ms (21.9 ms - 25.3 ms) | 17.4 ms (16.8 ms - 17.6 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 27.2 ms | 24.1 ms (22.9 ms - 24.4 ms) | 18.1 ms (17.9 ms - 18.7 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem | 95.7 ms | 64.4 ms (62.7 ms - 67.3 ms) | 41.9 ms (40.2 ms - 44.8 ms) |
| rotated-L21-r21-d2-dep-p0.001 | frame_compile | 30.6 ms | 14.1 ms (13.3 ms - 19.1 ms) | 1.15 ms (1.03 ms - 2.09 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem_compile | 22.3 ms | 22.4 ms (20.1 ms - 23.1 ms) | 9.5 ms (9.28 ms - 9.65 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile | 53.8 ms | 52.3 ms (49.5 ms - 53 ms) | 39.1 ms (38 ms - 40.4 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile fast | 53.5 ms | 51.8 ms (49.9 ms - 53.3 ms) | 40.9 ms (38.5 ms - 42.3 ms) |
| unrotated-L3-r3-d2-dep-p0.001 | dem | 846 us | 186 us (179 us - 200 us) | 87.2 us (83.7 us - 97.1 us) |
| unrotated-L3-r3-d2-dep-p0.001 | frame_compile | 3.24 ms | 206 us (174 us - 207 us) | 102 us (64.3 us - 363 us) |
| unrotated-L3-r3-d2-dep-p0.001 | dem_compile | 175 us | 35 us (33 us - 41.2 us) | 25.5 us (24.6 us - 49.7 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile | 2.77 ms | 144 us (139 us - 152 us) | 106 us (99.3 us - 119 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 2.24 ms | 150 us (142 us - 189 us) | 125 us (114 us - 209 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem | 2.24 ms | 934 us (927 us - 972 us) | 494 us (457 us - 533 us) |
| unrotated-L5-r5-d2-dep-p0.001 | frame_compile | 4.31 ms | 461 us (428 us - 468 us) | 124 us (85.7 us - 396 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem_compile | 695 us | 219 us (216 us - 292 us) | 114 us (113 us - 154 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile | 3.12 ms | 767 us (702 us - 842 us) | 620 us (586 us - 679 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 2.79 ms | 740 us (693 us - 2.04 ms) | 608 us (577 us - 629 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem | 6.42 ms | 2.73 ms (2.6 ms - 2.77 ms) | 1.49 ms (1.43 ms - 1.81 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | frame_compile | 5.94 ms | 1.38 ms (1.24 ms - 1.53 ms) | 129 us (120 us - 519 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem_compile | 1.31 ms | 671 us (633 us - 743 us) | 400 us (358 us - 425 us) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile | 5.66 ms | 2.09 ms (2.04 ms - 2.15 ms) | 1.75 ms (1.7 ms - 1.78 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 4.69 ms | 2.07 ms (2.03 ms - 4.13 ms) | 1.76 ms (1.74 ms - 1.78 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | dem | 13.5 ms | 6.23 ms (6.1 ms - 6.56 ms) | 3.36 ms (3.29 ms - 4.15 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | frame_compile | 8.87 ms | 2.49 ms (2.24 ms - 2.56 ms) | 228 us (208 us - 563 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem_compile | 2.99 ms | 1.78 ms (1.75 ms - 5.2 ms) | 885 us (828 us - 940 us) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile | 7.95 ms | 4.57 ms (4.52 ms - 4.91 ms) | 3.76 ms (3.71 ms - 3.78 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 9.61 ms | 5.06 ms (5.03 ms - 5.18 ms) | 4.23 ms (4.2 ms - 4.41 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem | 24.4 ms | 14.6 ms (14.1 ms - 14.8 ms) | 7.88 ms (7.45 ms - 9.31 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | frame_compile | 12.6 ms | 4.36 ms (3.97 ms - 5.67 ms) | 380 us (350 us - 803 us) |
| unrotated-L11-r11-d2-dep-p0.001 | dem_compile | 6.57 ms | 5.09 ms (4.61 ms - 5.38 ms) | 1.85 ms (1.8 ms - 1.92 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile | 14 ms | 10 ms (9.71 ms - 10.6 ms) | 7.54 ms (7.49 ms - 7.75 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 14.1 ms | 10.9 ms (10.3 ms - 11.4 ms) | 7.89 ms (7.77 ms - 7.97 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem | 45 ms | 31.2 ms (30.6 ms - 32.4 ms) | 18.8 ms (18.6 ms - 21.5 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | frame_compile | 20.8 ms | 8.86 ms (8.67 ms - 11.6 ms) | 821 us (699 us - 1.78 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem_compile | 10.1 ms | 10.9 ms (10.2 ms - 12.9 ms) | 4.64 ms (4.55 ms - 5.26 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile | 25.8 ms | 21.6 ms (20.9 ms - 22.5 ms) | 15.5 ms (14.8 ms - 18.4 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 24 ms | 21 ms (19.7 ms - 21.4 ms) | 16 ms (15.5 ms - 16.9 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | dem | 65.9 ms | 48.2 ms (47.3 ms - 49 ms) | 30.2 ms (29.3 ms - 33.2 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | frame_compile | 25.9 ms | 12.5 ms (11.7 ms - 14 ms) | 953 us (794 us - 1.92 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | dem_compile | 14.8 ms | 16.2 ms (14.6 ms - 17.4 ms) | 5.63 ms (5.11 ms - 7.05 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile | 34.7 ms | 31 ms (30.2 ms - 37.5 ms) | 25.3 ms (23.8 ms - 26.1 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 38.9 ms | 35.3 ms (33.7 ms - 36.5 ms) | 28.2 ms (27.4 ms - 29.2 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem | 95.7 ms | 74.4 ms (71.6 ms - 75.7 ms) | 47.6 ms (46.6 ms - 52.3 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | frame_compile | 38.6 ms | 19.2 ms (17.8 ms - 20 ms) | 1.24 ms (1.09 ms - 2.32 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem_compile | 24.3 ms | 27 ms (26 ms - 27.2 ms) | 11.2 ms (10.9 ms - 11.9 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile | 60.7 ms | 55.7 ms (54.2 ms - 59 ms) | 41.4 ms (40.5 ms - 43.5 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 59.6 ms | 56.8 ms (53.5 ms - 108 ms) | 40.4 ms (39.5 ms - 42 ms) |
| repetition-L3-r3-d2-dep-p0.001 | dem | 492 us | 47.8 us (45.8 us - 70.5 us) | 16.6 us (13.8 us - 22 us) |
| repetition-L3-r3-d2-dep-p0.001 | frame_compile | 2.68 ms | 141 us (129 us - 154 us) | 61.3 us (47.7 us - 408 us) |
| repetition-L3-r3-d2-dep-p0.001 | dem_compile | 144 us | 13.2 us (12 us - 22 us) | 7.49 us (7.05 us - 8.08 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile | 2.45 ms | 37.1 us (34.5 us - 42.9 us) | 26.5 us (23.7 us - 162 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile fast | 1.99 ms | 41.7 us (37.7 us - 65.2 us) | 25.8 us (24.4 us - 27.2 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem | 380 us | 93.3 us (86.2 us - 111 us) | 37.1 us (34.2 us - 42.7 us) |
| repetition-L5-r5-d2-dep-p0.001 | frame_compile | 2.74 ms | 157 us (148 us - 188 us) | 123 us (56.9 us - 345 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem_compile | 508 us | 20.7 us (17.4 us - 21.9 us) | 13.2 us (12.9 us - 14 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile | 2.14 ms | 59.7 us (55.5 us - 90 us) | 41.8 us (39.5 us - 43.6 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile fast | 2.04 ms | 60.8 us (57.4 us - 94.4 us) | 43.4 us (40.8 us - 52.3 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem | 620 us | 227 us (220 us - 260 us) | 106 us (103 us - 114 us) |
| repetition-L9-r9-d2-dep-p0.001 | frame_compile | 3.16 ms | 222 us (211 us - 283 us) | 77.4 us (54.3 us - 425 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem_compile | 177 us | 39.7 us (36.1 us - 66.4 us) | 27.9 us (27 us - 28.5 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile | 2.34 ms | 124 us (115 us - 145 us) | 90.8 us (84.4 us - 104 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile fast | 2.04 ms | 121 us (115 us - 154 us) | 90.3 us (85.8 us - 94.9 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem | 1.81 ms | 804 us (755 us - 832 us) | 392 us (383 us - 418 us) |
| repetition-L17-r17-d2-dep-p0.001 | frame_compile | 3.65 ms | 572 us (569 us - 603 us) | 79 us (63.8 us - 423 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem_compile | 2.84 ms | 171 us (166 us - 202 us) | 80.3 us (79.7 us - 80.9 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile | 2.79 ms | 451 us (410 us - 520 us) | 294 us (287 us - 348 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile fast | 2.54 ms | 465 us (442 us - 1.71 ms) | 301 us (278 us - 369 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem | 6.43 ms | 2.95 ms (2.79 ms - 3.21 ms) | 1.57 ms (1.56 ms - 1.6 ms) |
| repetition-L33-r33-d2-dep-p0.001 | frame_compile | 5.87 ms | 1.5 ms (1.39 ms - 1.6 ms) | 117 us (106 us - 522 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem_compile | 1.14 ms | 680 us (650 us - 839 us) | 358 us (335 us - 385 us) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile | 4.04 ms | 1.46 ms (1.41 ms - 1.48 ms) | 1.11 ms (1.09 ms - 1.16 ms) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile fast | 5.87 ms | 1.47 ms (1.42 ms - 1.55 ms) | 1.16 ms (1.15 ms - 1.2 ms) |
| repetition-L65-r65-d2-dep-p0.001 | dem | 22.3 ms | 14.2 ms (13.7 ms - 14.7 ms) | 6.85 ms (6.76 ms - 8.21 ms) |
| repetition-L65-r65-d2-dep-p0.001 | frame_compile | 11.4 ms | 4.35 ms (4.08 ms - 4.63 ms) | 387 us (352 us - 733 us) |
| repetition-L65-r65-d2-dep-p0.001 | dem_compile | 4.45 ms | 3.86 ms (3.65 ms - 4.12 ms) | 1.51 ms (1.45 ms - 1.55 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile | 10.3 ms | 6.69 ms (6.35 ms - 6.97 ms) | 4.42 ms (4.34 ms - 4.52 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile fast | 11.6 ms | 7.59 ms (6.96 ms - 19.4 ms) | 4.97 ms (4.75 ms - 5.12 ms) |
| repetition-L101-r101-d2-dep-p0.001 | dem | 57.8 ms | 40.6 ms (40 ms - 41.3 ms) | 24.4 ms (23.9 ms - 27.9 ms) |
| repetition-L101-r101-d2-dep-p0.001 | frame_compile | 24 ms | 13.8 ms (13.4 ms - 16.2 ms) | 808 us (759 us - 1.37 ms) |
| repetition-L101-r101-d2-dep-p0.001 | dem_compile | 12 ms | 12 ms (10.6 ms - 84.2 ms) | 3.96 ms (3.74 ms - 4.03 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile | 23.9 ms | 22.8 ms (22.4 ms - 36.5 ms) | 14.1 ms (13.8 ms - 14.4 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile fast | 26.4 ms | 21.1 ms (20.4 ms - 21.5 ms) | 13.7 ms (13.5 ms - 14.4 ms) |
