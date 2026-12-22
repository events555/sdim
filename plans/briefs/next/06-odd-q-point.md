# Session 6: point engine at odd q

Model: `claude-opus-5-6`. Branch: `single-shot-odd-q`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

- C1. The note with the affine map of every sdim gate at odd q, with sdim's phase conventions, measurement in X and Z, reset, noise and feedback. Gate: checked against matrices at q = 3, 5, 7.
- C2. The native engine and its numba twin. Gate: law on 1,000 random circuits, and section 3.
- C3. The reference shot of the frame sampler at odd q comes from it. The tableau is built only when someone reads `stabilizer_tableau` or the `deterministic` flags. Gate: same API and types.
- C4. Batches of raw records at odd q, many shots side by side. Gate: section 3.

## Notes

Read `odd_q_point_law.py` for the gate maps, which it derives from the matrices, and `odd_q_point.cpp` for the speed. Seeded output of the reference shot must stay as it is where a test or a document fixes it. If the new engine cannot give the same draws, say so to the planner before you change a default. Refuse q = 2, where the method is wrong.
