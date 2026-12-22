# Brief: review of `faster-matching-rows`

Model Opus 5.6. Read `plans/briefs/next-common.md` and `plans/status/sparse-matching-rows.md` first. Someone else
wrote the branch and stays its owner. You review it and push nothing to it.

1. Check that the branch has the commit IDs the planner names, its base, authors, committers and messages.
2. Read every changed line. Look at bounds of the CSR arrays, values that are 0 mod q, empty shots, detectors
   without an edge, integer types, several threads, pickled decoders, and who picks the route.
3. Merge it into a local copy of `upgrades-2.1`. Compare predictions with 2.0.0 on random models at q = 2, 3, 5 and 7
   and on the memory circuits, dense and sparse, `fast` on and off, native and not, many ties included.
4. Run both suites in each mode with the installed copy, and the fingerprints.
5. Time the cells of the status file in both run orders. Compare with the times the owner gave.
6. Report to the planner: findings ordered by severity, each with file, line and a way to reproduce it, then a clear
   yes or no for the merge. Fixes go back to the owner.

Points the planner saw in a first reading of 6540d537. Settle each one, with a test or a measurement.

- `checked_sparse_rows` in `decoder.py` now also serves `union_find`. That decoder took float and bool arrays before,
  and now it raises ValueError for some of them. Is that a change for callers of 2.0.0?
- `decode_shots_sparse` in the matching decoder at q = 2 when `_batch` is false, when `fast` is off, with
  `matching_passes` above 1, and with more than 64 observables. Which route runs, and is it the dense one's result?
- `_predict_packed` catches ValueError and returns no shift for a shot that can't be matched. Compare with what the
  dense route gives for the same shot, also for the other shots of its block.
- `decode_match_sparse` with empty shots, with more events than `kMaxEvents`, with nodes beyond `n`, and with the last
  byte of a row where `n` isn't a multiple of 8.
- `_timed` and `_certified` now get times from both routes. Can a sparse call change which route a later dense call
  takes? The predictions must not depend on it.
- The faster grouping of equal rows in `worker.py` views a row as opaque bytes. Check its order, the decoded result,
  the counts on the sparse path, rows of width 1, and arrays that aren't contiguous.
- `np.bitwise_or.at` in the route without the native solver, its time on old NumPy (1.23.2).
- The two new benchmark scripts. Do they run from an installed package, and do they need sinter or Stim in the tests?
