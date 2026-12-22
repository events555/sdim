# Session 7: frame direction

Model: `claude-opus-5-6`. Branch: `forward-frame-start`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

The small steps and their order are under "Session 7" in `plans/next-steps.md`. D1 comes first.

- D1. A native forward frame run with no analysis, 64 shots to a word at q = 2, bit planes at q = 3, integers above. Gate: d = 21 ready for the first shot in under 1.0 ms.
- D2. The rule that picks the route, from the circuit, q and shots alone. Gate: a test that the rows of a call do not depend on what was called before.
- D3. The backward analysis itself, faster. It reads flat arrays, joins equal layers, and shares its result with the DEM. Gate: d = 21 under 6 ms.
- D4. Meet in the middle, as an experiment on dense random circuits and long memory circuits. Gate: 1.5 times faster on some family and no loss elsewhere, or it is dropped with a written note.
- D5. A cost model that picks forwards, backwards or segments. Only if D4 stays. Gate: within 10 percent of the best choice on the grid.

## Notes

Rows of a call must not depend on earlier calls. Speed alone never justifies a choice made from cached state.

Cells to win first, set-up of the frame sampler, times behind Stim in the first grid run
(`plans/status/losses-first-run.md`): d = 5 29.7, d = 21 21.4, d = 5 with 1,000 rounds 19.2, d = 11 p = 0.01 18.4,
d = 11 18.1, repetition d = 9 17.9, repetition d = 81 15.4, d = 3 with 5,000 rounds 12.4, d = 11 biased 2.4.

The base has flat circuit storage (`native/circuit-store.md`), so the run can read the arrays without instruction
objects. The event tables come from `poisson-sampler-tables` at b3a87e14, which you merge into your branch. Read
`native/event-sampler.md` there. Today's stream of the frame samplers stays the default until the owner agrees to
other seeded rows, so the forward run is an option behind a switch of its own at first. A session on the text reader
may add a `kind` bit to the store for rows with one params dict per operation. Read rows through the header, never by
offset.
