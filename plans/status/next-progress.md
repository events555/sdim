# Progress of 2.1

One line for each finished step. The branches are in the fork `Sohan100/sdim`.

| Date | Step | Branch and commit | Result |
|---|---|---|---|
| Dec 22 | C1 | `single-shot-odd-q` f81f9c83 | Gate maps, measurement, noise and feedback for one point at odd q. 51 tests, run again by the planner |
| Dec 22 | C7, first check | `plans/prototypes/next/phase_space_composite.py` | The method holds at q = 9 and 15, largest difference 1e-14 |
| Dec 22 | B1 | `poisson-sampler-tables` 8b0ad2f6 | Rates of every noise channel with proofs. 103 tests, run again by the planner. Every model of `sdim.dem` can use events |
| Dec 22 | A2a | `benchmark-grid` 7ec4d1fa | Circuits, batches and steps of the grid as data |
| Dec 22 | J1a | `faster-dense-decoding` b5a335fe | In the four lost cells every shot goes to PyMatching. Decides on J1b after the share of ties is known |
| Dec 22 | G3, step 1 | `flat-circuit-storage` | Array layout approved |
| Dec 22 | B3, rules | `poisson-sampler-tables` | Tiles, blocks, streams and tables approved with changes. Own checks in `plans/prototypes/next/event_tables_check.py` and `event_streams_check.py` |
| Dec 22 | I1 | `native-xdem-files` 0a3ee8f3 | Native parser for xdem files, the Python reader still makes every error. 12 of 36 reads beat xtim 4.4.0 by 3 percent, 1 before. The rest waits for I2, lines made on demand |
| Dec 22 | B2 | `poisson-sampler-tables` 49394f58 | Count and choice tables, exact. Equal bytes on the other platforms still to be shown by the wheel jobs |
| Dec 22 | B3, reference | `poisson-sampler-tables` 63ae8265 | The whole draw in plain Python with 15 stored cases, q = 2 to 2147483629. The kernels have to equal it |
| Dec 22 | A8, frame line | `optional-chain-streams` f25d388f | Chain stream behind SDIM_FRAME_CHAIN=1. Switch off, all 2,120 fingerprints equal 2.0.0. The DEM line is next |
| Dec 22 | I2 | `native-xdem-files`, not pushed yet | Axes and lines built at first use. 36 of 36 reads beat xtim 4.4.0, one run order. Reads followed by the first use still have to be compared |
| Dec 22 | B5a | `poisson-sampler-tables` cd8a66d2, not pushed yet | Numba event kernel, faster than today's numba sampler in all 16 cells and both orders (d = 5 86 to 15 ns, d = 11 738 to 196, d = 21 8,466 to 2,527 per shot at q = 2). Set-up is too slow, d = 21 168 ms against 94 |
| Dec 22 | C2, C7, C3 | `single-shot-odd-q`, not pushed yet | Engine for every odd q, options `sample_measurements(method="phase_space")` and `reference="phase_space"`. First rough time, q = 9, d = 7: 0.042 ms against 789 ms on the Weyl tableau. Suites running |
| Dec 22 | J1b | `faster-dense-decoding` f07c0f41 | Exact native matching. Predictions equal 2.0.0, checked again by the planner on 546,000 shots (`plans/prototypes/next/decoder_compare.py`). All nine cells beat PyMatching, r = 1,000 194 to 41.5 us, p = 0.01 134 to 51.7. Set-up at d = 21 maybe 5 percent slower, to be checked |
| Dec 22 | G2 | `stim-text-reader-writer` 06457719 | Native writers. DEM text at d = 21 164 to 44.5 ms, Stim takes 107. Circuit text 907 to 40.6 ms. `.chp` comes last |
| Dec 22 | B5, spans | `poisson-sampler-tables` | One source for each mechanism wins or ties large batches too, d = 21 2,460 to 1,763 ns per shot, about 5 times faster than 2.0.0's numba path. Set-up at d = 21 78 to 82 ms, 94 to 96 before. The same session goes on with B4 and B12 |
| Dec 22 | G3, steps 2 to 5 | `flat-circuit-storage` 3ac1aa6c | Build beats Stim and xtim in all three cells, r = 5,000 346 to 149 ms, Stim 196, xtim 303. Memory there 65 to 19 MB. Two slower rows of the error model and the suites are open |
| Dec 22 | I2, I4 | `native-xdem-files` 5dffa736 | Reads win 36 of 36 against xtim 4.4.0 in both orders, the writer gives equal bytes. Read plus first use still loses: one shot wins 10 of 36, law 14, a batch 28. The set-up of the first sample is next. Eight batch cells wait for I3 |
| Dec 22 | B4, first result | `poisson-sampler-tables`, after 8c1c146d | Native event kernel at q = 2, equal bytes in plain C++, AVX2 and AVX-512, NEON only in qemu so far. Against today's native sampler, ns per shot: d = 5 19 to 6.5, d = 11 276 to 89, d = 21 2,697 to 1,065, biased 707 to 79. Set-up still slower (B12). xtim and Stim not compared yet |
| Dec 22 | G6 | `stim-text-reader-writer` 86e99ab1 | Native reader of model text, d = 21 442 to 64 to 67 ms, Stim 71 to 74. Still 10 percent behind at d = 5, r = 1,000, which G7 should fix. Suites pass |
| Dec 22 | A8, DEM line | `optional-chain-streams` 4ffe748b | Behind SDIM_DEM_CHAIN=1. Switches off, all 2,120 fingerprints equal 2.0.0 with and without the native part. The failure of test_shared_state.py is a bug of 2.0.0, see below |
| Dec 22 | B12, first part | `poisson-sampler-tables`, not pushed yet | C++ builder from flat arrays, prime q without tables: 0.15, 1.0 and 7.4 ms at d = 5, 11, 21, q = 2. Today's sampler with one shot takes 0.16, 1.6 and 20. It needs G7, since `_flatten` alone takes 22 ms at d = 21. q = 3 at d = 5 and tables are open |
| Dec 22 | J2 | `faster-dense-decoding` 5dcf50ac | Native union find. q = 3, d = 11 23.4 to 6.96 us per shot, d = 21 215 to 64.9, q = 2147483629 at d = 11 31.8 to 10.5, predictions unchanged. High noise in d343db2e, not pushed yet: q = 3, d = 11 at p = 0.005 236 to 78 us, at p = 0.01 1,897 to 318, no shot goes to numba |
| Dec 22 | J3, prototype | `faster-dense-decoding` 9c0306d0 | Decoding in windows costs the same per round from r = 100 to 100,000 and loses no accuracy up to r = 1,000. In large batches it is much slower than decoding all rounds at once. Waits for loops (E6) |
| Dec 22 | C2, C3, C4, C7 | `single-shot-odd-q` 4e127082 | One shot at d = 21, q = 3 0.50 ms against 144 by default, raw records at d = 11, q = 3 through Program 1,378 to 1,600 ns per shot with dtype auto and 3,092 to 4,171 with int64, where the frame simulator takes 11,431 and 12,824 (the session's numbers), every odd q. Checked by the planner against exact laws with noise (`plans/prototypes/next/phase_space_noise_law.py`, `phase_space_detectors.py`). Before the merge: changelog, two docstrings, suites on the merged commit, grid. 0.3 ms through Program waits for the flat circuits |
| Dec 22 | A2, A3 | `benchmark-grid` e2d1e200 | The grid and its win table. First run, warm calls, grown batches, one thread, 2.0.0: 150 won, 6 ties, 50 lost of 206. This run replaces section 1 as the baseline |
| Dec 22 | A4 | `benchmark-grid` e9714927, not pushed yet | Memory and thread columns. Memory at d = 11 and repetition 81: 23 won, 1 tie, 64 lost of 88, sdim 1.1 to 2.1 times Stim. Import is equal, the objects of the error model and the int64 output make the difference (planner's own measurement). New task L9 |
| Dec 22 | G3, checked | `flat-circuit-storage` 7d22d5e5 | 1,500 random programs on circuits give the same results, errors and object identities as 2.0.0, with and without the native part (planner, `plans/prototypes/next/circuit_programs_compare.py`). Build at r = 1,000 114 to 56 ms, first error model 242 to 198. Numba-off run, tomography and changelog are open |
| Dec 22 | G7, layout | same branch, after the merge | Approved. Arrays as the sampler builder reads them, sources as gate rows or one text buffer, made with the list |
| Dec 22 | B4, B12 | `poisson-sampler-tables` 2caafb46 | Packed output 2 to 11 times faster than today's native sampler in every cell measured, equal to the prototype. Dense output still loses at d = 3, a dense writer is next. First shot with flat models beats Stim from d = 5, loses at d = 3 (0.075 against 0.026 ms) and for repetition codes |
| Dec 22 | A5 | `benchmark-grid` bcfd3f3a | Advisory speed check in the canary. It flags a planted 1.5 times slowdown. The baseline has to come from a CI runner |
| Dec 22 | A8 done | `optional-chain-streams` b2813233 | Suites, tomography and all 2,120 fingerprints pass with the switches off. The planner squashed it into two commits after the two bug fixes, ready to push to `upgrades-2.1` when its own suites pass. The fixes alone are 7bc798ce and 8d18425e, on `main` |
| Dec 22 | A6 | `benchmark-grid` 7d6c8fde | The fingerprint check peaks at 1.8 GB instead of 3.5 to 3.7, all 2,120 equal. Five growth tests fit an exponent over four sizes and catch a planted quadratic step that the old ratio let through |
| Dec 22 | B4 and B12, dense output and small set-ups | `poisson-sampler-tables`, after 2caafb46 | Dense output beats today's sampler in every type and cell timed (uint8 at d = 11 520 to 205 ns, int64 2,330 to 1,890). A first call for up to 32 shots draws only its own rows. First shot with flat models 0.026 ms at d = 3 (Stim 0.023), 0.65 at d = 11 (3.0), 7.1 at d = 21 (28 to 31). Repetition d = 9 still loses to Stim (0.034 against 0.022) and q = 3 waits for B8 |
| Dec 22 | J1, J2 finished | `faster-dense-decoding` 8e5685b2 | Checked by the planner: 436 models (surface codes, biased noise, random graphs, q = 2 to 2147483629) give the predictions and statistics of 2.0.0, 2 to 7 times faster (`plans/prototypes/next/union_find_compare.py`). The session is closed, the branch waits for the merge |
| Dec 22 | A8 finished, C1 to C4 and C7 finished | `optional-chain-streams` b2813233, `single-shot-odd-q` 80cc22c4 | Both merged locally together with the decoders, pushed when every suite passes. The first run of the suites on the merge used the source folder, which has no native module, so its native part proved nothing (849 skipped where 70 are expected). It was stopped. `plans/tools/runsuites.sh` now uses `--import-mode=append` and `sdim_guard.py` stops a run that tests the wrong copy |
| Dec 22 | G3 finished | `flat-circuit-storage` 1d494f1c | Merged locally on top of the three branches before it (727961c1 in the planner's worktree). One full run of the suites on this tree decides about the push of all four. `_store_params_snapshot` keeps the native function of the streams branch and reads the params from `params_list`. The session goes on with G7 |

## Decisions

- Poisson sampler. Each block draws its own count. One extra generator for all counts was measured and lost by 40 to 50 percent at d = 3, p = 1e-5, so it was dropped. Fired lists come from a second draw that also adds the zero events, so rows are the same with and without `return_fired`. Block sizes may change until B13.
- Circuit storage. int64 operands with a recorded item size, detectors and feedback as numbers, loops as rows. `circuit * n` keeps sharing its instructions.
- Point engine. An option, the default keeps its seeded values. It covers every odd q.
- Dense decoding. Default predictions stay the same, so shots with a tie between different predictions go to PyMatching.
- `pymatching` at q > 2 stays as it is. It makes more logical errors than `union_find` there (0.0655 against 0 in 7,417 shots at q = 3, d = 11), so speeding it up helps nobody.
- `optional-chain-streams` is squashed into two commits when it is merged, since an old merge message names a release branch.
- Event sources. One source for each mechanism instead of merged single effects. Measured, it is also faster in large batches. At d = 21 that is 54,182 sources instead of 407,574 before merging (`plans/prototypes/next/event_sources_count.py`). A rule that draws the first shots with today's sampler is put aside.

## Bugs of 2.0.0 found so far

- `to_stim` of a circuit with default `N2` noise draws from NumPy's global generator in about 1 of 16 calls at q = 2 (`_program_ir.py`, the redraw leaves out `rng=rng`). A caller's later seeded draws then shift. Fixed in a commit of its own on `optional-chain-streams`, which should also apply on `main`.
- shepherd's `is_magic_model` can raise an AttributeError while another thread loads `sdim.magic`. Same branch, own commit.
