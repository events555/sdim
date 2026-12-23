# Session 10: tableau

Model: `claude-opus-5-6`. Branch: `batched-tableau-measurements`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Base

Cut the branch from `upgrades-2.1` at 750c0bfead752161ee872453d38aab1239e8a3a5. Then merge the fork's
`stim-text-reader-writer` at d1b7b0fa, which holds the native tableau gates. Its author still runs the full suites on
it, so merge its tested tip before your first push. `upgrades-2.1` stays untouched until the owner gives an explicit
instruction.

## Tasks

F1, F2, M3, M5, F3, F4. The small steps are under "Session 10" in `plans/next-steps.md`, the gates in `plans/next-version.md`.

## Notes

Records, `deterministic` flags and `stabilizer_tableau` for a seed stay those of 2.0.0. Do not open the source of ultsim, and don't
build or run it. Its paper is arXiv 2612.28715. Session 21 measures it, you compare with Stim.

Cells to win first, one tableau shot, times behind Stim in the first grid run (`plans/status/losses-first-run.md`):
repetition d = 9 6.2 (1.25 on a second circuit object), d = 3 with 5,000 rounds 3.7, d = 5 with 1,000 rounds 3.1,
repetition d = 81 2.6, d = 5 2.5, d = 11 1.8 (also biased and at p = 0.01), d = 21 1.5.

The base has flat circuit storage (`native/circuit-store.md`). Read rows through the header, never by offset, since the
text reader session may add a `kind` bit. The phase-space engine is in the base too, for odd q and as an option.

The text reader session wrote native tableau gates and a native frame kernel that take numba out of the first calls
(b2706f15 and 9023d6da in the fork). Build on them, and take over what they leave of `simulate`, `method="tableau"` and
`sample_measurements` at q > 2.
