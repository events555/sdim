# Session 1: grid and gates

Model: `claude-sonnet-5-6`. Branch: `benchmark-grid`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Tasks

- A2. One grid script for every step: build, read, DEM, setup, sampling, decoding, one shot, with `REPEAT` kept, batches of 1, 64, 1,024, 65,536 and 1,048,576 shots, and first calls apart. Gate: it reproduces section 1 within 10 percent.
- A3. A win table made from the grid, with the rule of section 3 and every loss listed. Gate: a test with made-up timings.
- A4. Peak memory and thread scaling columns. Gate: numbers for Linux, and a clear "not measured" elsewhere.
- A5. A speed check for CI that compares sdim with a pinned Stim on the same runner, so a slow machine cannot fail it. Advisory at first. Gate: it catches a planted 1.5 times slowdown.
- A6. Fix two known costs of the test tools. `fingerprints.py --check` needs 5.9 GB because of one `to_lines` call at q = 65537, and the linear-time tests need a fitted exponent and not one ratio. Gate: under 2 GB, and a planted quadratic step fails.

## Notes

Start from `benchmarks/compare/`. The present grid unrolls every circuit, which hides the cost of long `REPEAT` circuits, so keep the loop in the new one. `run.py` puts its own repository first on the path, so check that the compiled extension is really the one being timed. A result without it is wrong by a factor of ten or more. Merge A2 first, since the other sessions need it.
