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
