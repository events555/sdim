# Check of the base branch upgrades-2.1

`upgrades-2.1` of events555/sdim is `main` (2.0.0) plus the small finished pieces: the lazy tableau
kernels, frame stream lines, seeded `prob_dist`, timings and review tests. All 2.1 sessions start from it, so it has to be clean.

1. Build and install it into its own environment, outside the checkout, with its own `NUMBA_CACHE_DIR`.
2. Run both suites (sdim and shepherd) with the compiled part, a file at a time, in parallel but at most one
   process per core. Then again with `SDIM_NO_NATIVE=1`. Then with `NUMBA_DISABLE_JIT=1` for the
   files that can run so in reasonable time, and list the ones you left out.
3. Compare with 2.0.0 (`main`): `benchmarks/fingerprints.json` unchanged, seeded output unchanged, first
   call and warm time of tableau shots, frame setup and `import sdim`, in both run orders.
4. `ruff check sdim shepherd/src`, and the docs build without warnings.
5. Watch the GitHub runs of its head. Do not cancel or re-run them.

If something fails, find the cause first. Fix it only if the fix is small, on a branch `fix-<what>` cut from
`upgrades-2.1`, with a test that fails without it. The planner merges. Never weaken a test.
The common rules are in `plans/briefs/next-common.md`.
