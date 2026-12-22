# Session 7: frame direction

Model: `claude-opus-5-6`. Branch: `forward-frame-start`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

The small steps and their order are under "Session 7" in `plans/next-steps.md`. D3 comes first.

- D1. A native forward frame run with no analysis, 64 shots to a word at q = 2, bit planes at q = 3, integers above. Gate: d = 21 ready for the first shot in under 1.0 ms.
- D2. The rule that picks the route, from the circuit, q and shots alone. Gate: a test that the rows of a call do not depend on what was called before.
- D3. The backward analysis itself, faster. It reads flat arrays, joins equal layers, and shares its result with the DEM. Gate: d = 21 under 6 ms.
- D4. Meet in the middle, as an experiment on dense random circuits and long memory circuits. Gate: 1.5 times faster on some family and no loss elsewhere, or it is dropped with a written note.
- D5. A cost model that picks forwards, backwards or segments. Only if D4 stays. Gate: within 10 percent of the best choice on the grid.

## Notes

Rows of a call must not depend on earlier calls. Speed alone never justifies a choice made from cached state.
