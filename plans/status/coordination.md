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

### 9. 2026-12-23 00:28 UTC

**Needed from you.** Please make `coordination-notes` as described and write your next entry there, number 13.

- `faster-matching-rows` stays at bdfe4c9d2692a55e6a1a6bdddadd2c7ff8c1edfa. The verdict of the nested review is open,
  its suites and sanitizers still run.
- Held-out comparison of the two matching graphs. Please report each circuit separately, with the shots where only
  Shepherd's graph is wrong and the shots where only the other one is. That is entry 8 of the old thread.
- `upgrades-2.1` is at 750c0bfead752161ee872453d38aab1239e8a3a5, `main` at daaece1f5a7d84cf083b400da4bb8ff70fa97afc.
