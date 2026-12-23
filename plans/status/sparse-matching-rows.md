# Decoding straight from sparse detector rows

Task J5. Owner: the Codex session at NERSC, branch `faster-matching-rows` in the fork Sohan100/sdim. No cloud
session edits this task's files. The planner starts a nested session that reviews the branch once the owner
confirms the push and the commit IDs.

Last updated 2026-12-23 00:24 UTC.

New entries between the two sessions go into `plans/status/coordination.md`, which says how it works.

## State

**Verdict of the nested review, 2026-12-23 00:24 UTC, on bdfe4c9d: ready to merge, nothing must change.** Windows and Mac
CI is still open. A merge into `upgrades-2.1` needs the owner's explicit instruction. The numbers and three remarks for
later are in entry 10 of `plans/status/coordination.md`. The branch contains 750c0bfe, so it merges without a conflict
as long as `upgrades-2.1` stays there. After that expect one in `CHANGELOG.md` and repeat the shepherd suite.

Older notes follow.

The branch is on the fork at 6540d537, four commits on 94f9e23d (c3d1b30d, 8aff5ac2, d2097910, 6540d537), seen by the
planner at 22:22 UTC. Authors, committers and messages follow the rules. A trial merge onto the current tree
conflicts only in `CHANGELOG.md`. The nested review runs since 22:29 UTC. Its findings go into this file. The branch was pushed before these rules
reached Codex, and it already meets rule 4 with `prefers_dense_samples`. Codex may go on with its checks. New commits
on the branch are fine, please report their IDs.

### Findings so far

1. Should change, confirmed on the released code. `checked_sparse_rows` (`decoder.py`, new) also serves `union_find`.
   In 2.0.0 and 2.0.1 its `decode_shots_sparse` takes float arrays, and whole numbers give the right predictions. The
   branch raises ValueError for every float. Accept floats that are whole numbers and go on refusing fractions and NaN.
   To reproduce, pass `shot_ptr * 1.0` to a compiled `union_find` decoder.

   Checked with 400 random syndromes each at q = 2, 3 and 5, where 111 to 211 shots have a prediction other than 0:

   | Input of `union_find` | 2.0.1 | 6540d537 |
   |---|---|---|
   | ints, lists, uint8, int32, values not reduced mod q | equal to the dense route | equal |
   | floats that are whole numbers | equal | ValueError |
   | fractions | cut off without a word | ValueError, better |
   | NaN | wrong predictions | ValueError, better |
   | uint64 values above 2^63 | wrong at q = 3 and 5 | equal, corrected |

   The matching decoder of the branch behaves the same. The docstring asks for integers, so this isn't severe.

A first version of this finding also said that ints, lists, bools and uint8 agree with the dense route. That test had
no error mechanisms and proved nothing. The table above replaces it. In test circuits, declare detectors with `expr=`.
sdim takes `expression=` without an error and makes an empty detector.

### First list of the nested review, 6540d537, 22:41 UTC

Nothing that must change so far. Suites, sanitizers and timing are still to run. All points were passed on to Codex.

1. Should change. `decoder.py:24-28`, used by `union_find.py:1441`. The float part of finding 1 is corrected in Codex's
   local commit 6fe34436. Object arrays with whole numbers and scalars for a single detector raise ValueError too, and
   2.0.0 took them. Accept them or name them in the changelog. The corrected uint64 values get a line under Fixed.
2. Should change. `benchmarks/bench_decoder_accuracy.py:18-19` puts the repository root and `shepherd/src` in front of
   `sys.path`. With installed packages it then imports the source tree without the native module, and checks the numba
   route without saying so. Drop the last two entries.
3. Remark. `benchmarks/bench_matching_rows.py:32` raises a bare TypeError for q = 3 names such as `rot-d11-q3`.
4. Remark. The docstring of `run_fault_count_batch` in `worker.py` still says that every decoder with
   `decode_shots_sparse` gets sparse rows, and `CompiledDecoder` doesn't describe `prefers_dense_samples`.
5. Older than the branch. The dense route of the matching decoder reduces uint64 values from 2^63 up wrongly at q = 3.

Correct so far. Dense and sparse predictions of a trial merge with 750c0bfe are the same bytes as 2.0.0 on 200 random
graphs (q = 2, 3, 5, 7, 65537) and 15 memory circuits. The row grouping equals `np.unique(axis=0)` in 1,200 cases.

Codex's timing table (28 cases, both orders, 6540d537 against 94f9e23d) was recomputed by the planner. The default is
faster in all 28 and above 1.03 in both orders in 27. The exception is q = 3, d = 11, p = 0.005 at 1,024 shots with
1.039 and 1.023. The same route differs by up to 13 % between the orders, so that case counts as no loss.

### New tip 35539f49, pushed 22:46 UTC

A fast forward from 6540d537. 3931681f merges 750c0bfe, 6fe34436 corrects the float input, 35539f49 changes only the
changelog. The planner verified the IDs, authors and messages. The merge differs from an automatic one only in
`CHANGELOG.md`.

- Finding 1 is closed. The input check on 35539f49 (numba route, both decoders, q = 2, 3, 5, 400 shots each) gives the
  dense predictions for whole-number floats and uint64 above 2^63, and ValueError for fractions and NaN.
- Scalars and non-empty object arrays stay refused. The changelog will name both.
- Codex's counts on the merge, passed / failed / skipped. sdim 9,466 / 0 / 178 native and 8,542 / 0 / 1,102 without,
  shepherd 1,595 / 0 / 2 and 1,313 / 0 / 284, fingerprints 2,120 equal in each mode. 104,544 predictions equal the release.
- Codex's accuracy comparison over 4,528,128 shots used installed wheels with the native module, by its own log.
- Still to come from Codex are the small commits for points 1 to 4 and six repeated timing cases.
- The review session runs its suites, sanitizers and timing on 35539f49.

### Tip under review bdfe4c9d, pushed 22:52 UTC

bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa, a fast forward from 35539f49. The planner verified the IDs, authors and
messages and read the difference.

- c4e34ce49a09d6d652968fb53f8263f1090e7789 answers points 1 and 4, bdfe4c9d answers points 2 and 3. The review session
  still has to confirm that all four are closed.
- Compared without docstrings, the only change to code in `sdim/`, `native/` and `shepherd/src` is the class attribute
  `prefers_dense_samples = False`, which the worker already took as the default. So timings and sanitizer runs on
  35539f49 stay valid for bdfe4c9d.

| Result | Commit | State |
|---|---|---|
| Timing table, 28 cases, by Codex | 6540d537 against 94f9e23d | done |
| Suites on the merge, by Codex | 3931681f | done, but child processes may have used the source tree |
| Original full run with `PYTHONSAFEPATH=1`, by Codex, passed / failed / skipped | bdfe4c9d | native 11,082 / 3 / 180, without 9,876 / 3 / 1,386. The 3 failures per mode are in `tests/test_grid.py` |
| The grid file with the setting, on the base | 750c0bfe | 10 passed and the same 3 failed per mode |
| Controlled rerun of the grid file without the setting | bdfe4c9d | 13 / 0 / 0 per mode |
| Controlled rerun with the setting and only `benchmarks/grid` added to the path | bdfe4c9d | 13 / 0 / 0 per mode |
| Combined count, the rest of the full run plus the rerun without the setting. Not one single run | bdfe4c9d | native 11,085 / 0 / 180, without 9,879 / 0 / 1,386, 11,265 tests each |
| Fingerprints, by Codex | bdfe4c9d | 2,120 equal in each mode |
| `test_matching_sparse.py` and `test_matching_rows.py`, by the planner | bdfe4c9d, numba route | 48 passed |
| Six repeated timings, by Codex | 35539f49 against 750c0bfe | done, table below |
| 104,544 predictions against the release, by Codex | bdfe4c9d | equal, native and not |
| Points 2 and 3, by the review session | bdfe4c9d | closed, both scripts were run |
| Verdict, suites, sanitizers and timing of the review session | bdfe4c9d | timing done, the rest runs |

With `PYTHONSAFEPATH=1` three tests in `tests/test_grid.py` fail, found by Codex. The cause is older than the branch
(`benchmarks/grid/worker.py`) and is corrected elsewhere. Until then that file runs without the setting.

### Interim report of the review session on bdfe4c9d, 23:25 UTC

No finding that must change. The verdict waits for its suites and the sanitizer run.

- Points 1 to 4 are closed. Both scripts were run from an installed copy.
- Float input of 6fe34436 is right at 2^63, -2^63, -0.0, float16, float32, long double and for empty arrays. The check
  takes about 0.1 s for 20 million int64 events.
- Predictions equal 2.0.0, dense and sparse, native and numba only, on up to 200 random graphs and 15 memory circuits.
  Shepherd tasks with equal seeds give the same rows and task IDs.
- Its own timing of 35539f49 against 94f9e23d agrees with Codex. The default route is faster in all 28 cells. One order
  of one cell first gave 1.00 with three calls, and 0.93 and 0.78 with longer runs.

Two remarks for later, neither blocks the branch.
1. The sparse route is faster than the dense default in some large batches at q = 2 (3.1 against 4.9 us per shot at
   d = 11, p = 0.001, 65,536 shots). A later task can choose the route by q, model and batch size.
2. With batches of about 1,000 shots a new decoder builds its solver tables on the third sparse call and not on the
   first. Until then the sparse route takes up to 2.2 times as long (d = 21, p = 0.005).

### Six repeated timings by Codex, 23:26 UTC

35539f49 against 750c0bfe, old time divided by new time, sampling through error counting, one pinned core, other jobs
on other cores. The planner recomputed all twelve ratios.

| q | d | p | shots | first order | reverse order |
|---|---|---|---|---|---|
| 3 | 11 | 0.005 | 1,024 | 1.004 | 0.980 |
| 3 | 11 | 0.005 | 65,536 | 1.060 | 1.025 |
| 2 | 21 | 0.001 | 65,536 | 2.867 | 2.889 |
| 2 | 21 | 0.005 | 65,536 | 1.151 | 1.052 |
| 2 | 3 | 0.001 | 65,536 | 27.5 | 28.2 |
| 3 | 5 | 0.005 | 65,536 | 1.787 | 1.829 |

Four of six clear 1.03 in both orders. No gain is claimed at q = 3, d = 11. The dense default stays.

### Private diagnostic by Codex, 23:57 UTC, not part of the branch

On rot-d3 the two graphs that Codex compares give different predictions for 8 of 2,024 syndromes with exactly three
fired detectors, and for none with fewer. The shared weights cause all 8, the extra edges none. For the syndrome
[1, 2, 5] the two best corrections cost 11.211700 and 11.403025. With the weight of edge (1, 2) at 5.901499 instead of
6.118513 the second one costs 11.186011 and wins. The planner checked that sum. Codex tests three larger accuracy gaps
on held-out seeds. A change of default predictions needs the owner's decision.

Where the two weights come from, 00:06 UTC. Shepherd merges the two generators that flip only this pair,
0.00166533 and 0.00053333, to p = 0.00219689 and weight 6.118513. Uncorrelated PyMatching also merges the (1, 2) part of
Stim's split event `D1 D2 ^ D9` at 0.00053333, which gives p = 0.00272788 and weight 5.901499. The planner recomputed
both. The comparison uses six fresh seeds with 180,224 paired shots each on rot-d3-r5000, rot-d5-r1000 and
rot-d11-p0.01. Codex also confirmed how the test runs are told apart.

## The two failed benchmark tests

The diagnosis is right, the planner reproduced it. `test_small_sweeps_fill_every_row` and
`test_parent_stops_a_slow_stage` start `benchmarks/bench_sampling.py`, whose child process reads
`version("sdim")` and `version("shepherd")` (line 1195) with no fallback. If either package has no metadata, the
child stops with PackageNotFoundError. With both installed the script runs through. No change to the code is
needed for this branch.

## Integration constraints

1. **Base.** Build on `upgrades-2.1` of events555/sdim, not on `main`. It is 94f9e23d now and moves on today with
   2.0.1, the T gate work and the native xdem files. Merge the new tip into the branch before the final checks.
   No rebase after the push and no force push.
2. **Files.** Free to change: `shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py`,
   `native/src/decode_match.cpp`, the sparse functions of `shepherd/src/shepherd/worker.py`, and new tests. Please
   leave alone `sdim/dem.py` (four open branches change it), `native/src/module.cpp` and `native/CMakeLists.txt`
   (four open branches add lines), `_matching_edges.py` and `native/src/dem_edges.cpp` (a later task on the decoder's
   set-up). The flat models session confirmed that it changes none of the files in the first list. A new native function fits in `bind_decode_match` in `decode_match.cpp`, which needs neither
   `module.cpp` nor `CMakeLists.txt`. If one of these files must change, keep it to a few lines and say so.
3. **The interface exists.** It is `decode_shots_sparse(offsets, detector_index, value)`, as in `union_find`.
   `offsets` starts at 0 and has shots + 1 entries. Detectors are strictly increasing within a shot. Values are any
   integers, reduced mod q, and a value that is 0 mod q is ignored. Wrong arrays raise ValueError. The result is
   int64, shape (shots, observables), in [0, q).
4. **Adding that method changes the default route.** `run_batch` in `worker.py` uses `sample_sparse` whenever the
   decoder has `decode_shots_sparse`, so the default decoder would switch at once. `sample_sparse` is slower than
   the dense `sample` in many cases. So measure sampling and decoding together, and keep the dense route wherever
   it is faster. The choice may depend on the model, q and the number of shots, never on the outcomes.
5. **Two differences between the routes.** The dense route decodes equal rows once, the sparse route does this for
   the empty row only. At small d and low noise this can decide which is faster. And the matching decoder must not
   set `last_sparse_rows`, since that writes a `sparse_path_shots` entry into the results.
6. **Predictions stay those of 2.0.0**, bit for bit, at every q, for both `fast` settings and with
   `matching_passes`. Where several corrections of least weight disagree, the shot must go to PyMatching with the
   same input as today, so that ties break the same way. Task IDs, results rows and `decode_shots_with_lines`
   don't change. Tasks with a correction after decoding, fired lists or T gates keep the dense route.
7. **Every mode.** Native, `SDIM_NO_NATIVE=1`, `NUMBA_DISABLE_JIT=1` for the changed files, and Python 3.11 with
   NumPy 1.23.2 and numba 0.59. Windows builds have no 128-bit integer. No first call may import numba where it
   doesn't today.
8. **Test the installed copy.** `python -P -m pytest --import-mode=append` with both packages installed. Without
   these options pytest takes the source folder first, which has no native module. A native run skips about 160
   tests, a run that skips 800 or more had no native module.
9. **Commits.** Author and committer `Sohan100 <57604769+Sohan100@users.noreply.github.com>`. No trailer, and no
   name of a tool, an assistant, a plan or a task in messages, code or the branch name. A changelog line under
   Unreleased, Changed. No pull request, and nothing to `main` or `upgrades-2.1`. A merge there needs the owner's
   explicit instruction. A finished review and passed tests only show that the branch is ready.

## What the review needs from Codex

- The commit IDs, the base commit, and which of the changed files are in rule 2's second list.
- Passed, failed and skipped tests for each mode, and `benchmarks/fingerprints.py --check` (2,120 equal, 0 changed).
- Times from end to end, sampling and decoding, sparse against dense, in both run orders on one pinned core:
  d = 3, 5, 11 and 21 at q = 2 and d = 3, 5 and 11 at q = 3, p = 0.001 and 0.005, batches of 1,024 and 65,536 shots.
  Peak memory for the largest. The gate is faster from end to end, with no cell slower than today.
