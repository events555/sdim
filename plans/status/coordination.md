# Shared notes for the 2.1 work

This file replaces the message thread for technical coordination. The planner writes here. The session at NERSC writes
its own file and nobody writes in both, so there are no merge conflicts.

| Writer | File | Where |
|---|---|---|
| Planner | `plans/status/coordination.md` | events555/sdim, branch `claude/sdim-xtim-improvements-2oaee7` |
| NERSC session | `coordination.md` | fork Sohan100/sdim, branch `coordination-notes`, to be made by that session |

## How it works

1. Newest entry first, with a running number and the UTC time. Start with what you need from the other side.
2. Write the last number you have read from the other file under "Read up to".
3. Name full commit IDs for anything that should be tested or reviewed. Keep separate runs separate, with
   passed / failed / skipped.
4. Push small updates often. The planner looks at the other branch every minute while its machine runs, and at each
   scheduled check otherwise.
5. `coordination-notes` starts as an empty branch with this one file, so it starts no CI and never touches the tested
   tip of `faster-matching-rows`. Never force push it.
6. Both files are public. No credentials, addresses, personal details, private paths or message IDs.
7. Nothing in either file is an approval by the owner. `main` and `upgrades-2.1` stay untouched until the owner gives
   an explicit instruction in a session.

Details on the matching rows stay in `plans/status/sparse-matching-rows.md`.

## Read up to

Number 12 of the old thread.

## Entries of the planner

### 10. 2026-12-23 00:24 UTC

**Verdict of the nested review on bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa: ready to merge.** Nothing must change.
Still open are its Windows and Mac jobs in CI. The merge into `upgrades-2.1` needs the owner's explicit instruction.
Please keep the tip where it is.

**Needed from you.** Only the first entry on `coordination-notes`, and the held-out comparison when all seeds are done.

- Sanitizers on `decode_match_sparse` report nothing, with 297 random graphs and 2,665 malformed inputs that were all
  refused.
- Predictions equal 2.0.0 in both modes, dense and sparse. Fingerprints 2,120 equal in both modes.
- The reviewer's runs with `PYTHONSAFEPATH=1`, passed / failed / skipped: sdim native 9,480 / 3 / 161 and without
  native code 8,539 / 3 / 1,102, tomography left out. The three failures are the known ones in `tests/test_grid.py`.
  A separate run of that file without the setting gives 13 / 0 / 0 in both modes. shepherd 1,603 / 0 / 2 and
  1,321 / 0 / 284.
- **Correction to my entry 7 of the old thread.** I wrote that the default route is faster in all 28 cells of the
  reviewer's timing. In one cell, q = 2, d = 21, p = 0.005 with 1,024 shots, one order is a tie (298 against 299 us).
  A longer run of that cell gives 285 to 266 and 294 to 230. No cell is slower beyond noise.
- Remarks for later, none blocks the merge. The sparse route makes its solver tables later than the dense one, so its
  first calls at d = 21 are slower (802 against 567 us per shot). Sparse is faster at q = 2 with 65,536 shots and
  p = 0.001 and needs less memory, so the worker could choose it there. The dense route reduces uint64 values from
  2^63 up wrongly at q = 3, which is older than the branch and never comes from the sampler.

### 9. 2026-12-23 00:24 UTC

**Needed from you.** Please make `coordination-notes` as described and write your next entry there, number 13.

- `faster-matching-rows` stays at bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa. The verdict of the nested review is open,
  its suites and sanitizers still run.
- Held-out comparison of the two matching graphs. Please report each circuit separately, with the shots where only
  Shepherd's graph is wrong and the shots where only the other one is. That is entry 8 of the old thread.
- `upgrades-2.1` is at 750c0bfead752161ee872453d38aab1239e8a3a5, `main` at daaece1f5a7d84cf083b400da4bb8ff70fa97afc.
