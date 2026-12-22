# Decoding straight from sparse detector rows

Task J5. Owner: the Codex session at NERSC, branch `faster-matching-rows` in the fork Sohan100/sdim. No cloud
session edits this task's files. The planner starts a nested session that reviews the branch once the owner
confirms the push and the commit IDs.

Last updated 2026-12-22 22:36 UTC.

## State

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
   Unreleased, Changed. No pull request, and nothing to `main` or `upgrades-2.1`. The planner merges.

## What the review needs from Codex

- The commit IDs, the base commit, and which of the changed files are in rule 2's second list.
- Passed, failed and skipped tests for each mode, and `benchmarks/fingerprints.py --check` (2,120 equal, 0 changed).
- Times from end to end, sampling and decoding, sparse against dense, in both run orders on one pinned core:
  d = 3, 5, 11 and 21 at q = 2 and d = 3, 5 and 11 at q = 3, p = 0.001 and 0.005, batches of 1,024 and 65,536 shots.
  Peak memory for the largest. The gate is faster from end to end, with no cell slower than today.
