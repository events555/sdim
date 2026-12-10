## stim at d = 2: sdim against stim

Run 2026-12-10T21:47:17 to 2026-12-10T22:44:20: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 5.7/4.9/5.1 at the start and 4.0/4.3/4.5 at the end; 1 thread(s) per tool; timeout 300.0 s per cell.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit daa50a0
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

### Correctness


#### Detector and observable statistics

Two-proportion z-tests of every detector's and the observable's non-zero rate, every pair's joint non-zero rate and the value histogram (at d = 2 the same as the rate), sdim against stim. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two samplers agree. `resolution` is the standard error of the difference of two rates at the median rate, so `threshold x resolution` is the difference that one test detects for sure. frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | threshold x resolution |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 3.12 (0.98) | 3.61 (1.27) | 2.34 (0.89) | 0.1095 | 1.4e-04 | 6.5e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 2.72 (0.90) | 2.62 (0.84) | 3.32 (0.97) | 0.1329 | 1.5e-04 | 7.1e-04 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 3.30 (0.81) | 2.79 (1.10) | 2.70 (0.72) | 0.0666 | 1.1e-04 | 5.2e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.75 (1.12) | 3.23 (0.95) | 2.71 (0.92) | 0.1188 | 1.4e-04 | 7.0e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.30 (1.01) | 3.34 (0.89) | 3.37 (1.22) | 0.1521 | 1.6e-04 | 7.8e-04 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.19 (0.88) | 3.12 (0.97) | 3.50 (0.99) | 0.0649 | 1.1e-04 | 5.3e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.49 (0.73) | 1.59 (0.48) | 2.09 (0.82) | 0.0652 | 1.1e-04 | 4.7e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.92 (1.36) | 1.98 (0.67) | 2.01 (0.87) | 0.0688 | 1.1e-04 | 4.8e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.30 (0.92) | 3.04 (1.11) | 2.03 (0.81) | 0.0430 | 9.1e-05 | 3.9e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.04 (1.04) | 3.83 (0.99) | 3.84 (0.98) | 0.1358 | 4.8e-04 | 2.6e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.06 (1.12) | 3.83 (1.01) | 3.96 (1.08) | 0.1833 | 5.5e-04 | 2.9e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.04 (1.03) | 4.66 (0.99) | 4.72 (1.01) | 0.0692 | 3.6e-04 | 1.9e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 3.74 (1.00) | 3.84 (0.95) | 3.64 (0.93) | 0.1390 | 4.9e-04 | 2.7e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 4.74 (1.01) | 4.77 (1.06) | 3.94 (0.98) | 0.1749 | 5.4e-04 | 2.9e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 4.36 (1.00) | 3.73 (0.99) | 4.48 (1.01) | 0.0690 | 3.6e-04 | 2.0e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 2.87 (0.85) | 3.01 (0.94) | 3.18 (1.02) | 0.0745 | 3.7e-04 | 1.7e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 2.73 (0.75) | 3.42 (1.09) | 3.29 (0.88) | 0.0913 | 4.1e-04 | 1.9e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 3.70 (1.25) | 2.64 (0.76) | 3.54 (1.14) | 0.0463 | 3.0e-04 | 1.4e-03 |

54 of 54 comparisons agree. The largest |z| over all 265,482 tests is 4.77; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.1e-16 | 6.4e-15 | agree |
| rotated L=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 5.0e-16 | 8.2e-15 | agree |
| rotated L=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated L=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.5e-16 | 6.8e-15 | agree |
| unrotated L=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.4e-16 | 8.2e-15 | agree |
| unrotated L=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.5e-16 | 6.7e-14 | agree |
| repetition L=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.3e-17 | 6.1e-15 | agree |
| repetition L=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.0e-16 | 8.1e-15 | agree |
| repetition L=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated L=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.1e-16 | 6.8e-15 | agree |
| rotated L=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 5.3e-16 | 8.2e-15 | agree |
| rotated L=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated L=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.5e-16 | 6.8e-15 | agree |
| unrotated L=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.4e-16 | 8.2e-15 | agree |
| unrotated L=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.5e-16 | 6.7e-14 | agree |
| repetition L=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.3e-17 | 6.1e-15 | agree |
| repetition L=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.0e-16 | 8.1e-15 | agree |
| repetition L=5 biased eta=10 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |

#### Logical error rate with the same decoder

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0. sdim: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`). stim: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. A shot fails when the predicted observable differs from the sampled one. The two matching graphs are built differently (shepherd decomposes sdim's hyperedges into edges itself, stim's model is decomposed by stim), so the decoders can decide some shots differently, and part of a difference in rate can be the decoders' rather than the samplers'. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

| circuit | shots each | sdim failures | sdim rate [95%] | stim failures | stim rate [95%] | z | verdict |
|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.005 | 1,000,000 | 18,119 | 0.01812 [0.01786, 0.01838] | 17,531 | 0.01753 [0.01728, 0.01779] | +3.14 | agree |
| unrotated L=3 dep p=0.005 | 1,000,000 | 23,474 | 0.02347 [0.02318, 0.02377] | 23,770 | 0.02377 [0.02347, 0.02407] | -1.38 | agree |
| repetition L=3 dep p=0.01 | 1,000,000 | 6,845 | 0.00685 [0.00669, 0.00701] | 7,073 | 0.00707 [0.00691, 0.00724] | -1.94 | agree |
| rotated L=5 dep p=0.005 | 1,000,000 | 14,170 | 0.01417 [0.01394, 0.01440] | 14,141 | 0.01414 [0.01391, 0.01437] | +0.17 | agree |
| unrotated L=5 dep p=0.005 | 1,000,000 | 15,308 | 0.01531 [0.01507, 0.01555] | 15,439 | 0.01544 [0.01520, 0.01568] | -0.75 | agree |
| repetition L=5 dep p=0.01 | 1,000,000 | 1,396 | 0.00140 [0.00132, 0.00147] | 1,459 | 0.00146 [0.00139, 0.00154] | -1.18 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's `decode_shots` (one PyMatching call per shot, then lifting) against `decode_batch` on bit-packed shots.

Timings measured on a loaded machine; to be re-run.

Who is faster, by step:

- build: stim faster in 24 of 24 circuits (sdim / stim from 2.41 at unrotated L=7 to 15.8 at rotated L=21).
- dem: stim faster in 19 of 24 circuits (sdim / stim from 0.657 at rotated L=9 to 19.8 at repetition L=3); sdim faster at rotated L=9 (1.52x), unrotated L=11 (1.22x), rotated L=11 (1.21x), rotated L=15 (1.03x), rotated L=17 (1.01x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 136 at repetition L=3 to 1.81e+03 at unrotated L=13).
- frame_sample (stim in its faster output form): stim faster in 24 of 24 circuits (sdim / stim from 1.05 at repetition L=9 to 13.4 at rotated L=21).
- dem_compile: stim faster in 24 of 24 circuits (sdim / stim from 3.24 at unrotated L=11 to 43.1 at repetition L=65).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.213 at repetition L=5 to 0.593 at unrotated L=17); sdim faster at repetition L=5 (4.7x), unrotated L=5 (4.06x), rotated L=11 (3.64x), rotated L=9 (3.54x), unrotated L=9 (3.19x), repetition L=17 (3.01x), rotated L=5 (2.78x), unrotated L=3 (2.66x), repetition L=9 (2.61x), unrotated L=7 (2.5x), rotated L=15 (2.45x), unrotated L=15 (2.41x), unrotated L=11 (2.37x), repetition L=3 (2.36x), rotated L=7 (2.3x), repetition L=65 (2.22x), repetition L=101 (2.2x), repetition L=33 (2.08x), rotated L=13 (2.05x), unrotated L=13 (1.9x), rotated L=3 (1.84x), rotated L=21 (1.71x), rotated L=17 (1.7x), unrotated L=17 (1.69x).
- decoder_compile: stim faster in 24 of 24 circuits (sdim / stim from 4.77 at unrotated L=5 to 30.7 at repetition L=17).
- decode: stim faster in 24 of 24 circuits (sdim / stim from 3.12 at unrotated L=11 to 19.6 at repetition L=9).

#### build

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 545 us (524 us - 4.69 ms) | 197 us (125 us - 2.04 ms) | 2.76 | 13.9 us (13.6 us - 44.9 us) |
| rotated L=5 | 5.63 ms (1.55 ms - 7.21 ms) | 443 us (431 us - 1.85 ms) | 12.7 | 46.5 us (46.2 us - 66.6 us) |
| rotated L=7 | 9.04 ms (8.22 ms - 16.1 ms) | 2.79 ms (1.1 ms - 3.78 ms) | 3.24 | 116 us (116 us - 117 us) |
| rotated L=9 | 16.3 ms (14.2 ms - 189 ms) | 6.49 ms (2.35 ms - 10.4 ms) | 2.51 | 244 us (243 us - 4.3 ms) |
| rotated L=11 | 46 ms (29.6 ms - 256 ms) | 12.3 ms (10 ms - 20.4 ms) | 3.74 | 441 us (440 us - 443 us) |
| rotated L=13 | 108 ms (27.3 ms - 230 ms) | 11.2 ms (7.34 ms - 19.5 ms) | 9.66 | 731 us (726 us - 2.14 ms) |
| rotated L=15 | 203 ms (79.9 ms - 264 ms) | 27 ms (23.1 ms - 27.4 ms) | 7.54 | 1.14 ms (1.11 ms - 5.16 ms) |
| rotated L=17 | 313 ms (195 ms - 484 ms) | 43.5 ms (31.9 ms - 83.5 ms) | 7.19 | 5.66 ms (1.62 ms - 6.14 ms) |
| rotated L=21 | 620 ms (396 ms - 658 ms) | 39.3 ms (30.3 ms - 60.4 ms) | 15.8 | 3.08 ms (3.05 ms - 3.12 ms) |
| unrotated L=3 | 630 us (603 us - 933 us) | 164 us (160 us - 170 us) | 3.84 | 18 us (17.6 us - 18.9 us) |
| unrotated L=5 | 3.97 ms (2.28 ms - 6.32 ms) | 701 us (674 us - 4.75 ms) | 5.67 | 73.3 us (73.1 us - 93.4 us) |
| unrotated L=7 | 14.5 ms (10.3 ms - 243 ms) | 6 ms (1.99 ms - 6.1 ms) | 2.41 | 205 us (204 us - 205 us) |
| unrotated L=9 | 30.7 ms (23.1 ms - 191 ms) | 4.13 ms (4.08 ms - 4.22 ms) | 7.44 | 439 us (437 us - 454 us) |
| unrotated L=11 | 182 ms (25.4 ms - 220 ms) | 16.4 ms (14.6 ms - 19.2 ms) | 11.1 | 814 us (810 us - 4.62 ms) |
| unrotated L=13 | 323 ms (118 ms - 378 ms) | 28.4 ms (25.5 ms - 31.5 ms) | 11.4 | 1.76 ms (1.61 ms - 5.66 ms) |
| unrotated L=15 | 498 ms (328 ms - 556 ms) | 41 ms (36.8 ms - 121 ms) | 12.1 | 2.11 ms (2.11 ms - 6.16 ms) |
| unrotated L=17 | 532 ms (527 ms - 632 ms) | 62.1 ms (31.3 ms - 69.5 ms) | 8.57 | 3.12 ms (3.09 ms - 3.13 ms) |
| repetition L=3 | 226 us (222 us - 237 us) | 51.2 us (49.7 us - 54.2 us) | 4.42 | 6.45 us (6.31 us - 6.54 us) |
| repetition L=5 | 417 us (413 us - 532 us) | 101 us (97.6 us - 104 us) | 4.15 | 10.7 us (10.4 us - 11.5 us) |
| repetition L=9 | 1.02 ms (985 us - 1.73 ms) | 260 us (255 us - 4.34 ms) | 3.93 | 26.9 us (26.7 us - 27.3 us) |
| repetition L=17 | 2.74 ms (2.66 ms - 2.87 ms) | 873 us (834 us - 45 ms) | 3.14 | 246 us (83.8 us - 1.16 ms) |
| repetition L=33 | 19.6 ms (16.6 ms - 214 ms) | 2.64 ms (2.63 ms - 2.87 ms) | 7.41 | 261 us (260 us - 285 us) |
| repetition L=65 | 169 ms (136 ms - 208 ms) | 25.3 ms (22.2 ms - 101 ms) | 6.69 | 971 us (962 us - 9.09 ms) |
| repetition L=101 | 422 ms (353 ms - 552 ms) | 38.1 ms (33.6 ms - 56.8 ms) | 11.1 | 6.84 ms (2.76 ms - 10.9 ms) |

#### dem

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 2.07 ms (1.96 ms - 6.17 ms) | 498 us (473 us - 2.51 ms) | 4.16 | 790 us (744 us - 5.58 ms) |
| rotated L=5 | 15.1 ms (11.2 ms - 19.3 ms) | 7.85 ms (3.75 ms - 10.9 ms) | 1.93 | 9.95 ms (9.32 ms - 21.6 ms) |
| rotated L=7 | 48.2 ms (44.4 ms - 50.2 ms) | 26.3 ms (25.5 ms - 30.9 ms) | 1.83 | 43.4 ms (24.7 ms - 45.9 ms) |
| rotated L=9 | 49.6 ms (41.1 ms - 87.8 ms) | 75.5 ms (33.6 ms - 162 ms) | 0.657 | 87.8 ms (84.5 ms - 94 ms) |
| rotated L=11 | 160 ms (156 ms - 236 ms) | 194 ms (149 ms - 204 ms) | 0.824 | 189 ms (180 ms - 205 ms) |
| rotated L=13 | 237 ms (153 ms - 266 ms) | 177 ms (111 ms - 216 ms) | 1.34 | 390 ms (269 ms - 419 ms) |
| rotated L=15 | 393 ms (315 ms - 462 ms) | 405 ms (382 ms - 420 ms) | 0.97 | 490 ms (479 ms - 544 ms) |
| rotated L=17 | 631 ms (615 ms - 674 ms) | 635 ms (610 ms - 643 ms) | 0.994 | 863 ms (720 ms - 972 ms) |
| rotated L=21 | 897 ms (814 ms - 1.12 s) | 600 ms (584 ms - 716 ms) | 1.49 | 1.02 s (802 ms - 1.12 s) |
| unrotated L=3 | 6.7 ms (2.69 ms - 16.5 ms) | 1.2 ms (1.14 ms - 5.23 ms) | 5.57 | 1.94 ms (1.88 ms - 5.92 ms) |
| unrotated L=5 | 12.1 ms (11.4 ms - 23.4 ms) | 7.52 ms (7.51 ms - 11.5 ms) | 1.61 | 10.3 ms (10.3 ms - 10.5 ms) |
| unrotated L=7 | 70.9 ms (65 ms - 72.2 ms) | 52.3 ms (50.5 ms - 57.2 ms) | 1.36 | 70.2 ms (69.7 ms - 74.3 ms) |
| unrotated L=9 | 132 ms (81.5 ms - 172 ms) | 93.7 ms (61.2 ms - 128 ms) | 1.4 | 168 ms (109 ms - 172 ms) |
| unrotated L=11 | 209 ms (198 ms - 306 ms) | 255 ms (250 ms - 255 ms) | 0.823 | 340 ms (226 ms - 375 ms) |
| unrotated L=13 | 676 ms (641 ms - 717 ms) | 454 ms (445 ms - 536 ms) | 1.49 | 745 ms (631 ms - 787 ms) |
| unrotated L=15 | 773 ms (662 ms - 811 ms) | 668 ms (626 ms - 835 ms) | 1.16 | 973 ms (899 ms - 1.06 s) |
| unrotated L=17 | 1.17 s (1.12 s - 1.24 s) | 886 ms (665 ms - 1.11 s) | 1.32 | 1.12 s (960 ms - 1.36 s) |
| repetition L=3 | 842 us (809 us - 909 us) | 42.5 us (41.8 us - 47.8 us) | 19.8 | 47.8 us (47.1 us - 49.1 us) |
| repetition L=5 | 1.68 ms (1.59 ms - 5.76 ms) | 165 us (162 us - 199 us) | 10.2 | 174 us (172 us - 177 us) |
| repetition L=9 | 5.18 ms (3.92 ms - 8 ms) | 789 us (769 us - 5.76 ms) | 6.57 | 806 us (800 us - 852 us) |
| repetition L=17 | 12.7 ms (12.4 ms - 18.3 ms) | 7.69 ms (3.54 ms - 11.5 ms) | 1.65 | 7.68 ms (3.61 ms - 11.6 ms) |
| repetition L=33 | 93.7 ms (88.2 ms - 103 ms) | 37.4 ms (33.6 ms - 39 ms) | 2.51 | 26.1 ms (20.8 ms - 41.1 ms) |
| repetition L=65 | 341 ms (213 ms - 401 ms) | 189 ms (180 ms - 255 ms) | 1.8 | 221 ms (178 ms - 259 ms) |
| repetition L=101 | 952 ms (935 ms - 1.05 s) | 303 ms (271 ms - 427 ms) | 3.14 | 309 ms (235 ms - 317 ms) |

#### frame_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 6.16 ms (2.09 ms - 6.27 ms) | 11.3 us (10.6 us - 53.1 us) | 543 |
| rotated L=5 | 15.8 ms (15.5 ms - 18.9 ms) | 23.5 us (20.7 us - 45.6 us) | 672 |
| rotated L=7 | 48.5 ms (44.7 ms - 53 ms) | 43.7 us (41.4 us - 71.5 us) | 1.11e+03 |
| rotated L=9 | 91.2 ms (86.9 ms - 112 ms) | 78.8 us (71.3 us - 111 us) | 1.16e+03 |
| rotated L=11 | 195 ms (173 ms - 266 ms) | 123 us (121 us - 158 us) | 1.58e+03 |
| rotated L=13 | 201 ms (174 ms - 471 ms) | 200 us (195 us - 340 us) | 1e+03 |
| rotated L=15 | 292 ms (264 ms - 681 ms) | 297 us (289 us - 320 us) | 982 |
| rotated L=17 | 752 ms (711 ms - 1.06 s) | 436 us (425 us - 4.47 ms) | 1.72e+03 |
| rotated L=21 | 1.24 s (1.11 s - 1.48 s) | 800 us (770 us - 820 us) | 1.56e+03 |
| unrotated L=3 | 6.92 ms (2.95 ms - 13.1 ms) | 12.9 us (12 us - 15.3 us) | 536 |
| unrotated L=5 | 12.7 ms (12.4 ms - 24.7 ms) | 29.1 us (27.2 us - 32.3 us) | 438 |
| unrotated L=7 | 72.3 ms (50.9 ms - 270 ms) | 60.9 us (60 us - 66.3 us) | 1.19e+03 |
| unrotated L=9 | 99.4 ms (77 ms - 169 ms) | 127 us (123 us - 134 us) | 780 |
| unrotated L=11 | 236 ms (178 ms - 492 ms) | 214 us (211 us - 257 us) | 1.1e+03 |
| unrotated L=13 | 660 ms (496 ms - 1.1 s) | 364 us (362 us - 379 us) | 1.81e+03 |
| unrotated L=15 | 878 ms (770 ms - 1.15 s) | 573 us (547 us - 4.59 ms) | 1.53e+03 |
| unrotated L=17 | 1.55 s (1.16 s - 1.68 s) | 1.39 ms (1.39 ms - 1.58 ms) | 1.11e+03 |
| repetition L=3 | 959 us (924 us - 5.05 ms) | 7.07 us (6.98 us - 9.71 us) | 136 |
| repetition L=5 | 1.69 ms (1.64 ms - 5.77 ms) | 10.5 us (9.67 us - 13.3 us) | 161 |
| repetition L=9 | 5.74 ms (4.18 ms - 13.1 ms) | 14.6 us (14.2 us - 21.2 us) | 394 |
| repetition L=17 | 18.2 ms (16 ms - 20 ms) | 32.3 us (31.4 us - 36 us) | 562 |
| repetition L=33 | 134 ms (120 ms - 369 ms) | 93.1 us (90.2 us - 98.3 us) | 1.44e+03 |
| repetition L=65 | 412 ms (262 ms - 542 ms) | 314 us (309 us - 319 us) | 1.31e+03 |
| repetition L=101 | 1.29 s (1.05 s - 1.47 s) | 732 us (732 us - 768 us) | 1.77e+03 |

#### frame_sample

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 409 ns (400 ns - 477 ns) | 189 ns (84.8 ns - 373 ns) | 2.17 | 143 ns (128 ns - 153 ns) | 2.87 |
| rotated L=5 | 2.05 us (1.94 us - 2.19 us) | 1.15 us (977 ns - 1.18 us) | 1.78 | 1.49 us (1.29 us - 1.74 us) | 1.78 |
| rotated L=7 | 6.52 us (5.79 us - 7.66 us) | 1.99 us (1.85 us - 2.63 us) | 3.28 | 5.54 us (5.22 us - 6.22 us) | 3.28 |
| rotated L=9 | 14.4 us (13.1 us - 16 us) | 3.96 us (3.44 us - 4.74 us) | 3.63 | 12.3 us (11.9 us - 14.5 us) | 3.63 |
| rotated L=11 | 28.3 us (26.4 us - 39.9 us) | 13 us (11.3 us - 15.3 us) | 2.18 | 13.9 us (12.5 us - 14.9 us) | 2.18 |
| rotated L=13 | 42.2 us (37.4 us - 61.4 us) | 15.4 us (13.7 us - 18.9 us) | 2.74 | 15.7 us (13.7 us - 17.4 us) | 2.74 |
| rotated L=15 | 77.8 us (57.9 us - 94.7 us) | 24.6 us (22.3 us - 26.1 us) | 3.16 | 28.1 us (25.1 us - 35.8 us) | 3.16 |
| rotated L=17 | 297 us (268 us - 340 us) | 41.4 us (39.5 us - 45.3 us) | 7.17 | 26.2 us (22.3 us - 32.1 us) | 11.3 |
| rotated L=21 | 451 us (347 us - 513 us) | 42.9 us (39.7 us - 48.4 us) | 10.5 | 33.6 us (31.2 us - 34.7 us) | 13.4 |
| unrotated L=3 | 367 ns (313 ns - 501 ns) | 167 ns (140 ns - 252 ns) | 2.2 | 201 ns (177 ns - 210 ns) | 2.2 |
| unrotated L=5 | 2.59 us (2.17 us - 3.29 us) | 1.54 us (1.5 us - 1.64 us) | 1.69 | 2.44 us (2.13 us - 2.78 us) | 1.69 |
| unrotated L=7 | 10.8 us (9.6 us - 12.4 us) | 3.19 us (3.17 us - 3.38 us) | 3.38 | 6.91 us (6.65 us - 7.79 us) | 3.38 |
| unrotated L=9 | 19.6 us (18.8 us - 23.5 us) | 5.83 us (5.1 us - 6.22 us) | 3.36 | 7.62 us (6.37 us - 8.8 us) | 3.36 |
| unrotated L=11 | 52.9 us (50.3 us - 56.3 us) | 24.6 us (23.9 us - 25 us) | 2.15 | 19.3 us (18.6 us - 21.2 us) | 2.75 |
| unrotated L=13 | 213 us (177 us - 235 us) | 36.3 us (33.4 us - 43.3 us) | 5.88 | 25.8 us (24 us - 26.2 us) | 8.26 |
| unrotated L=15 | 345 us (339 us - 420 us) | 43.9 us (43.6 us - 45.3 us) | 7.85 | 38.5 us (37.8 us - 41.3 us) | 8.96 |
| unrotated L=17 | 532 us (485 us - 582 us) | 45 us (43.1 us - 50.8 us) | 11.8 | 41.9 us (39.2 us - 45.2 us) | 12.7 |
| repetition L=3 | 54.5 ns (33 ns - 70 ns) | 59.3 ns (58.3 ns - 66.3 ns) | 0.919 | 44.6 ns (38.1 ns - 51 ns) | 1.22 |
| repetition L=5 | 174 ns (92.8 ns - 191 ns) | 119 ns (84.1 ns - 159 ns) | 1.47 | 74.7 ns (60.2 ns - 123 ns) | 2.33 |
| repetition L=9 | 408 ns (362 ns - 544 ns) | 387 ns (284 ns - 418 ns) | 1.05 | 455 ns (229 ns - 660 ns) | 1.05 |
| repetition L=17 | 2.16 us (1.97 us - 2.42 us) | 1.37 us (1.25 us - 1.48 us) | 1.58 | 2.66 us (2.58 us - 2.87 us) | 1.58 |
| repetition L=33 | 11.2 us (9.2 us - 12.1 us) | 3.31 us (3.15 us - 4.6 us) | 3.36 | 8 us (7.03 us - 8.59 us) | 3.36 |
| repetition L=65 | 73.1 us (58.1 us - 108 us) | 36.6 us (35.9 us - 37 us) | 2 | 30.9 us (25.2 us - 33 us) | 2.36 |
| repetition L=101 | 327 us (282 us - 422 us) | 65.9 us (54.3 us - 71.1 us) | 4.96 | 31.8 us (31.2 us - 35.9 us) | 10.3 |

#### dem_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 332 us (307 us - 346 us) | 23.2 us (22.6 us - 32.3 us) | 14.3 |
| rotated L=5 | 1.05 ms (998 us - 5.12 ms) | 137 us (136 us - 142 us) | 7.73 |
| rotated L=7 | 10.8 ms (2.62 ms - 17 ms) | 466 us (451 us - 569 us) | 23.2 |
| rotated L=9 | 12.2 ms (9.02 ms - 16.3 ms) | 1.11 ms (1.1 ms - 13.2 ms) | 10.9 |
| rotated L=11 | 21.7 ms (18.7 ms - 24.5 ms) | 3.96 ms (2.19 ms - 6.46 ms) | 5.49 |
| rotated L=13 | 52.8 ms (29.9 ms - 66.7 ms) | 7.67 ms (3.68 ms - 8.22 ms) | 6.88 |
| rotated L=15 | 55.9 ms (35.6 ms - 68.6 ms) | 11.8 ms (8.76 ms - 14.3 ms) | 4.75 |
| rotated L=17 | 88.5 ms (58.2 ms - 90.6 ms) | 21 ms (20.9 ms - 26.3 ms) | 4.21 |
| rotated L=21 | 124 ms (78.9 ms - 178 ms) | 17.5 ms (17.4 ms - 21.4 ms) | 7.08 |
| unrotated L=3 | 444 us (416 us - 534 us) | 39.4 us (38.7 us - 41.3 us) | 11.3 |
| unrotated L=5 | 1.69 ms (1.67 ms - 1.84 ms) | 271 us (265 us - 4.33 ms) | 6.24 |
| unrotated L=7 | 9.13 ms (8.7 ms - 25.6 ms) | 943 us (912 us - 4.98 ms) | 9.69 |
| unrotated L=9 | 24.1 ms (18.6 ms - 24.5 ms) | 6.38 ms (2.23 ms - 10.3 ms) | 3.78 |
| unrotated L=11 | 39.9 ms (39.2 ms - 56.6 ms) | 12.3 ms (11.9 ms - 12.3 ms) | 3.24 |
| unrotated L=13 | 106 ms (75.7 ms - 120 ms) | 15.6 ms (13.8 ms - 15.7 ms) | 6.79 |
| unrotated L=15 | 109 ms (105 ms - 114 ms) | 24 ms (22.1 ms - 24.1 ms) | 4.55 |
| unrotated L=17 | 174 ms (80 ms - 200 ms) | 41.6 ms (33 ms - 44.3 ms) | 4.19 |
| repetition L=3 | 205 us (173 us - 3.29 ms) | 8.1 us (7.69 us - 13.9 us) | 25.3 |
| repetition L=5 | 241 us (228 us - 306 us) | 10.7 us (10 us - 11.5 us) | 22.5 |
| repetition L=9 | 417 us (401 us - 477 us) | 21.2 us (20.4 us - 22.6 us) | 19.7 |
| repetition L=17 | 1.1 ms (1.07 ms - 5.14 ms) | 67.2 us (64.4 us - 127 us) | 16.4 |
| repetition L=33 | 3.73 ms (3.64 ms - 8.44 ms) | 234 us (233 us - 239 us) | 15.9 |
| repetition L=65 | 44.4 ms (39.3 ms - 57.2 ms) | 1.03 ms (957 us - 7.63 ms) | 43.1 |
| repetition L=101 | 35.8 ms (34.5 ms - 51 ms) | 2.46 ms (2.37 ms - 6.49 ms) | 14.6 |

#### dem_sample

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 49 ns (46.5 ns - 52.4 ns) | 212 ns (157 ns - 235 ns) | 0.231 | 90 ns (69.5 ns - 183 ns) | 0.545 |
| rotated L=5 | 327 ns (315 ns - 482 ns) | 909 ns (841 ns - 943 ns) | 0.359 | 1.63 us (1.5 us - 2.05 us) | 0.359 |
| rotated L=7 | 864 ns (751 ns - 946 ns) | 1.99 us (1.76 us - 2.42 us) | 0.434 | 5.07 us (4.78 us - 5.64 us) | 0.434 |
| rotated L=9 | 1.7 us (1.7 us - 1.89 us) | 7.07 us (6.62 us - 7.66 us) | 0.241 | 6.04 us (5.24 us - 6.61 us) | 0.282 |
| rotated L=11 | 3.26 us (3.01 us - 3.54 us) | 11.9 us (10.4 us - 12.7 us) | 0.275 | 12.9 us (9.51 us - 14.5 us) | 0.275 |
| rotated L=13 | 5.14 us (4.68 us - 5.63 us) | 10.5 us (9.39 us - 12.2 us) | 0.489 | 11.4 us (9.93 us - 14.1 us) | 0.489 |
| rotated L=15 | 8.42 us (7.69 us - 8.84 us) | 20.6 us (19.1 us - 21.4 us) | 0.408 | 28.6 us (26.9 us - 29.1 us) | 0.408 |
| rotated L=17 | 14.5 us (11.8 us - 17.4 us) | 35.8 us (32.2 us - 38.4 us) | 0.404 | 24.5 us (22 us - 29.2 us) | 0.59 |
| rotated L=21 | 20.1 us (16.5 us - 27.1 us) | 42.4 us (41.7 us - 49.4 us) | 0.474 | 34.3 us (30.6 us - 40.4 us) | 0.586 |
| unrotated L=3 | 63.1 ns (51.4 ns - 82.2 ns) | 168 ns (130 ns - 275 ns) | 0.376 | 177 ns (124 ns - 188 ns) | 0.376 |
| unrotated L=5 | 350 ns (251 ns - 439 ns) | 1.42 us (1.21 us - 1.47 us) | 0.247 | 3.49 us (3.12 us - 3.66 us) | 0.247 |
| unrotated L=7 | 1.29 us (1.18 us - 1.36 us) | 3.23 us (3.16 us - 3.37 us) | 0.399 | 4.66 us (4.06 us - 5.22 us) | 0.399 |
| unrotated L=9 | 2.04 us (1.98 us - 2.3 us) | 9.94 us (9.6 us - 10.1 us) | 0.205 | 6.51 us (5.7 us - 8.43 us) | 0.313 |
| unrotated L=11 | 5.4 us (5.15 us - 5.62 us) | 12.8 us (9.76 us - 14.3 us) | 0.423 | 20.3 us (18.1 us - 25.9 us) | 0.423 |
| unrotated L=13 | 12.8 us (8.83 us - 13.2 us) | 24.4 us (21.7 us - 29.8 us) | 0.525 | 26.3 us (25.2 us - 27.6 us) | 0.525 |
| unrotated L=15 | 15.9 us (15.5 us - 16.1 us) | 46.4 us (44.3 us - 50.8 us) | 0.343 | 38.4 us (35.3 us - 39.3 us) | 0.414 |
| unrotated L=17 | 23.1 us (18 us - 23.4 us) | 38.9 us (33.7 us - 47.2 us) | 0.593 | 46.6 us (33.4 us - 54.9 us) | 0.593 |
| repetition L=3 | 16.7 ns (9.57 ns - 19.1 ns) | 50.8 ns (50.3 ns - 54.8 ns) | 0.328 | 39.3 ns (19.7 ns - 41 ns) | 0.424 |
| repetition L=5 | 17.7 ns (16.6 ns - 33.7 ns) | 152 ns (146 ns - 154 ns) | 0.116 | 83.1 ns (52.4 ns - 109 ns) | 0.213 |
| repetition L=9 | 82.4 ns (78.6 ns - 84.2 ns) | 1.62 us (1.14 us - 2.25 us) | 0.0509 | 215 ns (212 ns - 391 ns) | 0.384 |
| repetition L=17 | 409 ns (366 ns - 521 ns) | 1.23 us (1.21 us - 1.42 us) | 0.332 | 2.78 us (2.54 us - 5.24 us) | 0.332 |
| repetition L=33 | 1.59 us (1.28 us - 1.82 us) | 3.31 us (3.05 us - 3.92 us) | 0.48 | 9.52 us (7.44 us - 14 us) | 0.48 |
| repetition L=65 | 8.82 us (8.16 us - 10.3 us) | 29.6 us (28.3 us - 32.6 us) | 0.298 | 19.6 us (15.3 us - 21.2 us) | 0.45 |
| repetition L=101 | 15.3 us (13.6 us - 15.8 us) | 43.4 us (42.8 us - 45.3 us) | 0.353 | 33.6 us (31.2 us - 51.1 us) | 0.455 |

#### decoder_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 6.48 ms (2.39 ms - 10.6 ms) | 229 us (222 us - 240 us) | 28.4 |
| rotated L=5 | 30.5 ms (24.9 ms - 37.6 ms) | 1.52 ms (1.5 ms - 5.79 ms) | 20 |
| rotated L=7 | 110 ms (63.5 ms - 341 ms) | 12.8 ms (8 ms - 16.8 ms) | 8.57 |
| rotated L=9 | 211 ms (194 ms - 492 ms) | 31.8 ms (26.1 ms - 36.5 ms) | 6.62 |
| rotated L=11 | 373 ms (290 ms - 778 ms) | 56.7 ms (48.4 ms - 83.6 ms) | 6.58 |
| rotated L=13 | 766 ms (519 ms - 1.08 s) | 50.4 ms (33.4 ms - 67.6 ms) | 15.2 |
| rotated L=15 | 1.16 s (1.05 s - 1.57 s) | 65 ms (52.4 ms - 96.9 ms) | 17.8 |
| rotated L=17 | 1.82 s (1.66 s - 1.86 s) | 170 ms (155 ms - 183 ms) | 10.7 |
| rotated L=21 | 2.81 s (2.57 s - 2.95 s) | 178 ms (164 ms - 194 ms) | 15.8 |
| unrotated L=3 | 4.35 ms (3.94 ms - 7.96 ms) | 435 us (431 us - 439 us) | 10 |
| unrotated L=5 | 52.1 ms (45.8 ms - 54.8 ms) | 10.9 ms (2.86 ms - 14.9 ms) | 4.77 |
| unrotated L=7 | 158 ms (88.1 ms - 352 ms) | 17 ms (13.7 ms - 21.9 ms) | 9.28 |
| unrotated L=9 | 298 ms (242 ms - 544 ms) | 45.5 ms (40.2 ms - 64.1 ms) | 6.55 |
| unrotated L=11 | 932 ms (734 ms - 1.01 s) | 83.5 ms (75 ms - 114 ms) | 11.2 |
| unrotated L=13 | 1.5 s (1.44 s - 1.95 s) | 133 ms (126 ms - 154 ms) | 11.3 |
| unrotated L=15 | 2.32 s (2.24 s - 2.92 s) | 203 ms (201 ms - 206 ms) | 11.4 |
| unrotated L=17 | 4.15 s (3.66 s - 4.48 s) | 248 ms (162 ms - 277 ms) | 16.8 |
| repetition L=3 | 481 us (468 us - 552 us) | 24.4 us (22.9 us - 25.6 us) | 19.7 |
| repetition L=5 | 792 us (754 us - 4.83 ms) | 54.5 us (52.5 us - 54.6 us) | 14.5 |
| repetition L=9 | 2.18 ms (2.17 ms - 2.24 ms) | 154 us (151 us - 194 us) | 14.2 |
| repetition L=17 | 15.9 ms (15.9 ms - 20.1 ms) | 519 us (506 us - 543 us) | 30.7 |
| repetition L=33 | 70.5 ms (58.5 ms - 71.9 ms) | 5.97 ms (1.94 ms - 10.1 ms) | 11.8 |
| repetition L=65 | 317 ms (297 ms - 613 ms) | 19.8 ms (15.7 ms - 23.8 ms) | 16 |
| repetition L=101 | 733 ms (486 ms - 1.04 s) | 26.3 ms (18.7 ms - 38.6 ms) | 27.8 |

#### decode

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 1.66 us (1.49 us - 1.92 us) | 112 ns (110 ns - 117 ns) | 14.8 |
| rotated L=5 | 7.86 us (6.39 us - 9.4 us) | 935 ns (743 ns - 985 ns) | 8.41 |
| rotated L=7 | 17.5 us (15.3 us - 21.1 us) | 2.36 us (2.26 us - 2.55 us) | 7.41 |
| rotated L=9 | 28.4 us (27.1 us - 30.2 us) | 5.22 us (5.05 us - 5.45 us) | 5.43 |
| rotated L=11 | 56.7 us (43.3 us - 66.5 us) | 14.4 us (14 us - 16.4 us) | 3.93 |
| rotated L=13 | 78.8 us (71.7 us - 94.9 us) | 12.8 us (12.2 us - 15.3 us) | 6.16 |
| rotated L=15 | 108 us (103 us - 111 us) | 27.8 us (15.1 us - 36 us) | 3.9 |
| rotated L=17 | 185 us (175 us - 191 us) | 37.5 us (29.8 us - 39.2 us) | 4.92 |
| rotated L=21 | 278 us (263 us - 318 us) | 43.4 us (41.9 us - 53.7 us) | 6.41 |
| unrotated L=3 | 1.85 us (1.51 us - 2.28 us) | 171 ns (123 ns - 175 ns) | 10.8 |
| unrotated L=5 | 6.51 us (6.11 us - 11.1 us) | 1.32 us (1.22 us - 1.44 us) | 4.94 |
| unrotated L=7 | 19.9 us (19.4 us - 23.5 us) | 4.1 us (3.51 us - 4.25 us) | 4.85 |
| unrotated L=9 | 30.6 us (28.7 us - 44.2 us) | 9.67 us (9.48 us - 10.5 us) | 3.17 |
| unrotated L=11 | 76.4 us (74.4 us - 82.5 us) | 24.5 us (23.6 us - 25.3 us) | 3.12 |
| unrotated L=13 | 179 us (166 us - 206 us) | 36.7 us (31.1 us - 42.7 us) | 4.87 |
| unrotated L=15 | 203 us (200 us - 218 us) | 55.1 us (50 us - 58.6 us) | 3.68 |
| unrotated L=17 | 289 us (217 us - 368 us) | 64.1 us (59.3 us - 69.3 us) | 4.5 |
| repetition L=3 | 247 ns (162 ns - 274 ns) | 39.5 ns (37.2 ns - 43.3 ns) | 6.24 |
| repetition L=5 | 744 ns (623 ns - 943 ns) | 58.4 ns (38.7 ns - 76.7 ns) | 12.7 |
| repetition L=9 | 2 us (1.83 us - 2.33 us) | 102 ns (100 ns - 107 ns) | 19.6 |
| repetition L=17 | 8.16 us (8.06 us - 8.62 us) | 720 ns (499 ns - 904 ns) | 11.3 |
| repetition L=33 | 20.2 us (18 us - 21.1 us) | 3.25 us (3.2 us - 3.31 us) | 6.21 |
| repetition L=65 | 121 us (95.1 us - 132 us) | 14.8 us (13.8 us - 15.4 us) | 8.19 |
| repetition L=101 | 176 us (164 us - 208 us) | 16.7 us (16.1 us - 19.7 us) | 10.5 |

#### First call (compile or JIT included)

Timings measured on a loaded machine; to be re-run.

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 725 us | 290 ms | 117 ms | 6.25 ms | 12.1 ms | 67 us | 12.9 ms | 15.4 ms |
| rotated L=3 | stim | 187 us | 1.9 ms | 235 us | 10.9 us | 90.6 us | 19.4 us | 352 us | 261 us |
| rotated L=5 | sdim | 1.99 ms | 283 ms | 147 ms | 15.8 ms | 19.9 ms | 55.1 us | 38.1 ms | 10.8 ms |
| rotated L=5 | stim | 582 us | 4.19 ms | 278 us | 31.8 us | 231 us | 102 us | 1.76 ms | 419 us |
| rotated L=7 | sdim | 13.7 ms | 289 ms | 196 ms | 44.7 ms | 25.8 ms | 88.6 us | 126 ms | 20 ms |
| rotated L=7 | stim | 1.3 ms | 43.4 ms | 328 us | 51.3 us | 613 us | 382 us | 9.03 ms | 4.8 ms |
| rotated L=9 | sdim | 33.9 ms | 334 ms | 193 ms | 90.3 ms | 25.2 ms | 154 us | 221 ms | 16.4 ms |
| rotated L=9 | stim | 6.72 ms | 133 ms | 350 us | 75.9 us | 1.26 ms | 779 us | 29.3 ms | 1.28 ms |
| rotated L=11 | sdim | 34.3 ms | 425 ms | 219 ms | 169 ms | 35.3 ms | 255 us | 718 ms | 20.4 ms |
| rotated L=11 | stim | 8.93 ms | 176 ms | 428 us | 182 us | 2.32 ms | 1.54 ms | 61 ms | 10.6 ms |
| rotated L=13 | sdim | 62.5 ms | 309 ms | 409 ms | 217 ms | 26.9 ms | 405 us | 1.08 s | 12.7 ms |
| rotated L=13 | stim | 13.3 ms | 242 ms | 508 us | 233 us | 3.84 ms | 6.79 ms | 69.6 ms | 3.71 ms |
| rotated L=15 | sdim | 200 ms | 396 ms | 685 ms | 514 ms | 69.2 ms | 4.63 ms | 1.33 s | 17.3 ms |
| rotated L=15 | stim | 24.4 ms | 418 ms | 632 us | 316 us | 7.05 ms | 8.02 ms | 119 ms | 7.29 ms |
| rotated L=17 | sdim | 316 ms | 952 ms | 1.02 s | 707 ms | 72.1 ms | 5.99 ms | 2.15 s | 45 ms |
| rotated L=17 | stim | 36.8 ms | 709 ms | 755 us | 453 us | 17.1 ms | 22 ms | 193 ms | 23.6 ms |
| rotated L=21 | sdim | 633 ms | 1.14 s | 1.22 s | 961 ms | 184 ms | 1.69 ms | 2.93 s | 53.3 ms |
| rotated L=21 | stim | 32.4 ms | 625 ms | 1.18 ms | 834 us | 18.7 ms | 15.6 ms | 169 ms | 20.4 ms |
| unrotated L=3 | sdim | 2.54 ms | 204 ms | 92.4 ms | 6.87 ms | 7.22 ms | 38.3 us | 12.6 ms | 6.48 ms |
| unrotated L=3 | stim | 231 us | 1.06 ms | 316 us | 17.2 us | 108 us | 30.5 us | 558 us | 279 us |
| unrotated L=5 | sdim | 7.42 ms | 319 ms | 61.6 ms | 12.3 ms | 8.43 ms | 61.8 us | 45.6 ms | 7.86 ms |
| unrotated L=5 | stim | 5.37 ms | 15.9 ms | 301 us | 39.2 us | 370 us | 184 us | 2.97 ms | 548 us |
| unrotated L=7 | sdim | 16.1 ms | 278 ms | 82.7 ms | 34.7 ms | 25.9 ms | 164 us | 299 ms | 27.3 ms |
| unrotated L=7 | stim | 6.27 ms | 50.8 ms | 339 us | 65.5 us | 1.08 ms | 650 us | 17 ms | 1.14 ms |
| unrotated L=9 | sdim | 15.8 ms | 225 ms | 290 ms | 77.9 ms | 41.8 ms | 246 us | 259 ms | 21.3 ms |
| unrotated L=9 | stim | 4.69 ms | 128 ms | 432 us | 133 us | 2.43 ms | 1.53 ms | 44 ms | 2.62 ms |
| unrotated L=11 | sdim | 28.9 ms | 332 ms | 483 ms | 241 ms | 55 ms | 448 us | 975 ms | 34.2 ms |
| unrotated L=11 | stim | 15.5 ms | 258 ms | 537 us | 236 us | 7.25 ms | 10.9 ms | 75.6 ms | 12.5 ms |
| unrotated L=13 | sdim | 351 ms | 1.02 s | 1.3 s | 769 ms | 133 ms | 694 us | 1.92 s | 64.3 ms |
| unrotated L=13 | stim | 34.1 ms | 467 ms | 695 us | 378 us | 15.7 ms | 9.91 ms | 136 ms | 16.2 ms |
| unrotated L=15 | sdim | 520 ms | 1.03 s | 1.25 s | 1.11 s | 125 ms | 1.17 ms | 2.44 s | 50.4 ms |
| unrotated L=15 | stim | 46.5 ms | 637 ms | 914 us | 3.13 ms | 24.2 ms | 16.1 ms | 204 ms | 25.5 ms |
| unrotated L=17 | sdim | 548 ms | 1.21 s | 1.66 s | 1.5 s | 181 ms | 1.92 ms | 3.37 s | 107 ms |
| unrotated L=17 | stim | 33.3 ms | 765 ms | 1.84 ms | 1.5 ms | 32.8 ms | 26.1 ms | 188 ms | 40.6 ms |
| repetition L=3 | sdim | 504 us | 141 ms | 42.6 ms | 978 us | 7.1 ms | 27.6 us | 12.1 ms | 6.58 ms |
| repetition L=3 | stim | 99.5 us | 88 us | 206 us | 7.7 us | 58.3 us | 8.25 us | 121 us | 233 us |
| repetition L=5 | sdim | 592 us | 94.6 ms | 89.3 ms | 1.7 ms | 6.93 ms | 33.1 us | 16.7 ms | 14.5 ms |
| repetition L=5 | stim | 168 us | 241 us | 246 us | 18.4 us | 73.3 us | 10.7 us | 153 us | 244 us |
| repetition L=9 | sdim | 1.57 ms | 124 ms | 80.6 ms | 6.24 ms | 7.09 ms | 38.6 us | 16.4 ms | 6.85 ms |
| repetition L=9 | stim | 372 us | 865 us | 227 us | 16.8 us | 92.5 us | 20 us | 250 us | 334 us |
| repetition L=17 | sdim | 3.83 ms | 108 ms | 67.2 ms | 186 ms | 16.1 ms | 59.3 us | 37.3 ms | 11.4 ms |
| repetition L=17 | stim | 1 ms | 8.64 ms | 487 us | 45.2 us | 142 us | 63.8 us | 620 us | 475 us |
| repetition L=33 | sdim | 25.8 ms | 313 ms | 197 ms | 112 ms | 17.6 ms | 123 us | 84.9 ms | 22.2 ms |
| repetition L=33 | stim | 3.08 ms | 20.4 ms | 372 us | 104 us | 328 us | 209 us | 2.12 ms | 1.64 ms |
| repetition L=65 | sdim | 277 ms | 422 ms | 738 ms | 517 ms | 76.6 ms | 409 us | 746 ms | 51.2 ms |
| repetition L=65 | stim | 31.6 ms | 193 ms | 629 us | 365 us | 3.38 ms | 853 us | 23.9 ms | 12.5 ms |
| repetition L=101 | sdim | 447 ms | 1.52 s | 1.4 s | 755 ms | 70.6 ms | 10.1 ms | 485 ms | 71 ms |
| repetition L=101 | stim | 37.9 ms | 405 ms | 1.28 ms | 801 us | 6.87 ms | 2.09 ms | 18.5 ms | 11.7 ms |

#### Fitted exponents

Timings measured on a loaded machine; to be re-run.

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 3.57 (9 pts) | 3.02 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.11 (9 pts) | 3.71 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.74 (9 pts) | 2.22 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.59 (9 pts) | 2.92 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.18 (9 pts) | 3.76 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.10 (9 pts) | 2.82 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 3.19 (9 pts) | 3.47 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 2.60 (9 pts) | 3.12 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 4.17 (8 pts) | 3.46 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.19 (8 pts) | 3.92 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.27 (8 pts) | 2.60 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 4.26 (8 pts) | 3.34 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.60 (8 pts) | 4.12 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.46 (8 pts) | 3.21 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.84 (8 pts) | 3.47 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 3.01 (8 pts) | 3.49 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.22 (7 pts) | 1.96 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.04 (7 pts) | 2.63 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 2.11 (7 pts) | 1.33 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.44 (7 pts) | 2.04 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.67 (7 pts) | 1.69 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 2.12 (7 pts) | 1.85 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 2.21 (7 pts) | 2.16 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.90 (7 pts) | 1.94 (7 pts) |

#### Plots

Timings measured on a loaded machine; to be re-run.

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
