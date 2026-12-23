# Decoding straight from sparse detector rows

Task J5. Owner: the Codex session, branch `faster-matching-rows` in the fork Sohan100/sdim. No cloud session edits this
task's files. This file holds the rules for the branch and the results of the planner's own review session. The
author's measurements stay with the author.

Last updated 2026-12-23 00:57 UTC.

## State

**Verdict of the nested review on bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa: ready to merge, nothing must change.**
Windows and Mac CI is still open. A merge into `upgrades-2.1` needs the owner's explicit instruction. The numbers and
three remarks for later are in `plans/status/coordination.md`. The branch contains 750c0bfe, so it merges without a
conflict as long as `upgrades-2.1` stays there. After that expect one in `CHANGELOG.md` and repeat the shepherd suite.

## What the review found on the way

1. On 6540d537 the new input check refused every float array, also in `union_find`, which takes whole numbers as
   floats in 2.0.1. Closed in 6fe34436. Whole-number floats give the dense predictions, fractions and NaN raise
   ValueError, and uint64 values above 2^63 are now right.
2. Four smaller points on the two benchmark scripts and the docstrings. Closed in c4e34ce4 and bdfe4c9d.
3. With `PYTHONSAFEPATH=1` three tests in `tests/test_grid.py` fail on the base too, because
   `benchmarks/grid/worker.py` doesn't add its own folder. The text session corrects it.

In test circuits, declare detectors with `expr=`. sdim takes `expression=` without an error and makes an empty detector.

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
