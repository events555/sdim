# Session 0: Stream lines

Model: `claude-opus-5-6`. Branch: `optional-chain-streams`, cut from `upgrades-2.1`.

Read `plans/briefs/next-common.md` on the planning branch first. All its rules hold here.

## Task

- A8. Fold the frame and DEM chain streams into one branch, each behind a switch that is off.

## Notes

- The old branches are in the history of one branch in the owner's fork now
  (`git fetch https://github.com/Sohan100/sdim finished-work-history`). `plans/status/branch-verdicts.tsv` gives the
  SHA of each old name used below, and what it does.
- Drop `assist-dem-responses`. All six of its own commits have equal patches in `main`.
- Look at `assist-frame-reference-records` (`c8e4ade1`). Its reference buffer part isn't in `main`. Take it if it
  still helps and passes, or say why not.

- Frame line: start from `assist-frame-layout`, which holds most of it. It lacks 4 commits of
  `assist-frame-windows`, 3 of `-table-workspace`, 1 of `-batch`, 3 of `-runs`, 1 of `assist-raw-q2`, 3 of
  `assist-frame-cdf` and 6 of `assist-tableau-runner-kernels` (some may be equal patches under other ids).
  `7c7a92df` is already in the base.
- DEM line: start from `assist-dem-bounded-exact`. It lacks 4 commits of `-pair`, 1 of `-count`, 2 of
  `-serial` and 6 of `-responses`. It holds all of `speed-dem-sampler`.
- `sdim/frame_chain.py` is on unless `SDIM_FRAME_CHAIN=0`. Turn that round, so it is on only with
  `SDIM_FRAME_CHAIN=1`. Give the DEM line the same kind of switch, `SDIM_DEM_CHAIN=1`, and keep the walk of
  2.0.0 as the default.
- With both switches off, seeded output and `benchmarks/fingerprints.json` must equal those of 2.0.0. Keep
  the changed fingerprints of the lines in a second file that is checked with the switches on.
- `plans/next-version.md` section 5 has the notes of the branch review. A trial merge onto the release gives
  up to 4 conflicted files a branch.
- Do not tune anything. Another session builds a Poisson sampler that may replace both streams, and the
  comparison between them needs yours as it was. Finish fast, since the frame direction session waits.
