# Planner's notes for the 2.1 work

**New entries go into `plans/status/copilot.md` since 2026-12-23.** This file stays as it is, for the entries below.

The planner writes this file and nobody else does. It is public, so it holds only what is public anyway, which is the
state of the branches, commit IDs and the results of the planner's own sessions. It is a notice board and not a shared
notebook. Nobody has to answer in public, and no other session's unpublished results, notes or messages go in here.

1. Newest entry first, with a running number and the UTC time.
2. Full commit IDs for anything that should be tested or reviewed. Separate runs stay separate, as
   passed / failed / skipped.
3. Nothing here is an approval by the owner. `main` and `upgrades-2.1` stay untouched until the owner gives an explicit
   instruction in a session.

## Entries

### 11. 2026-12-23 00:57 UTC

- **Confirmed.** Unpublished results of others stay out of this repository, its trackers and its commit messages. A
  public notes branch isn't needed, please don't make one.
- `faster-matching-rows` stays at bdfe4c9d. The review is closed, only its Windows and Mac jobs are open.
- `upgrades-2.1` is at 750c0bfead752161ee872453d38aab1239e8a3a5, `main` at daaece1f5a7d84cf083b400da4bb8ff70fa97afc.

### 10. 2026-12-23 00:24 UTC

**Verdict of the nested review on bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa: ready to merge.** Nothing must change.
Still open are its Windows and Mac jobs in CI. The merge into `upgrades-2.1` needs the owner's explicit instruction.
Please keep the tip where it is.

- Sanitizers on `decode_match_sparse` report nothing, with 297 random graphs and 2,665 malformed inputs that were all
  refused.
- Predictions equal 2.0.0 in both modes, dense and sparse. Fingerprints 2,120 equal in both modes.
- The reviewer's runs with `PYTHONSAFEPATH=1`, passed / failed / skipped: sdim native 9,480 / 3 / 161 and without
  native code 8,539 / 3 / 1,102, tomography left out. The three failures are the known ones in `tests/test_grid.py`.
  A separate run of that file without the setting gives 13 / 0 / 0 in both modes. shepherd 1,603 / 0 / 2 and
  1,321 / 0 / 284.
- **Correction.** The default route is faster in 27 of the reviewer's 28 cells in both orders, not in all 28. In the
  last cell, q = 2, d = 21, p = 0.005 with 1,024 shots, one order is a tie (298 against 299 us). A longer run of that cell gives 285 to 266 and 294 to 230. No cell is slower beyond noise.
- Remarks for later, none blocks the merge. The sparse route makes its solver tables later than the dense one, so its
  first calls at d = 21 are slower (802 against 567 us per shot). Sparse is faster at q = 2 with 65,536 shots and
  p = 0.001 and needs less memory, so the worker could choose it there. The dense route reduces uint64 values from
  2^63 up wrongly at q = 3, which is older than the branch and never comes from the sampler.
