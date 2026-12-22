# After 2.0.0: win every comparison

Last updated 2026-12-21 23:05 UTC. q is the qudit dimension, d the code distance.

2.0.0 ships commit `a6c937de` (PR #6). This page holds everything left for later. Rules, correctness
gates and commit rules are those of `plans/release-2.0.md`.

## Where 2.0.0 stands

Copilot's runs on one EPYC 7713 core, on `c60e6555`. The release has later fixes and was not timed again on this grid.

| Comparison | Won | What is lost |
|---|---:|---|
| Sampling against Stim | 48/48 | nothing |
| All steps against Stim | 156/192 | mostly frame setup (0 of 24), then DEM sampler setup |
| Default steps against xtim, Clifford | 63/104 | default frame and DEM sampling, and setup |
| Non-Clifford sampling against xtim | 114/126 | small rotating circuits |
| Non-Clifford parse, compile and DEM text against xtim | 17/136 | almost everything |
| xdem files against xtim | 19/54 | reads (2 of 36), sampling of the widest file (1.85x) |
| QuickQudits | 128/128 | nothing (measured on `03e3835f`, not on the release head) |

Private builds with the chain streams won 383 to 384 of 384 sampling cells against xtim.

## What sdim does today, and what is missing

- DEM extraction already makes one backward sweep, as Stim does (`dem_core.cpp`, `backward_sweep`).
- The frame sampler also analyses the circuit backwards, before the first shot. Stim does not: it
  runs the frame forwards at once. That is why frame setup takes about 15 times Stim's time at the
  median (rotated d = 21: about 19 to 21 ms against 1.0 ms). Two days of small speedups moved it by
  about 10 percent, so it needs a different design.
- `Circuit * n` and `REPEAT` are unrolled, so every setup step costs one unit per round. Stim folds
  loops in its error analysis.

## One branch for all of it

Set by the owner on 2026-12-21: once 2.0.0 is merged, the upgrade branches are folded into one branch,
and the work after 2.0.0 starts from there.

- Name: `upgrades-2.1`, cut from `main` right after the merge. Nothing is pushed to it before that.
- 119 of the 173 branches on 2026-12-21 are already inside `2be44b2b`. They need no folding.
- What goes in, in this order. Trial merges onto `2be44b2b` give 0 to 4 conflicted files each.
  1. Both chain streams with every fix, if possible as the one private build that already resolved the
     conflicts (`2f84a1d0`). Otherwise the frame line (`assist-frame-layout`, then `-windows`,
     `-table-workspace`, `-batch`, `-runs`, `-stream-lines`, `assist-raw-q2`, `assist-frame-cdf`,
     `assist-legacy-prob-dist`) and the DEM line (`assist-dem-bounded-exact`, then `-pair`, `-count`,
     `-serial`, `-responses`).
  2. `assist-tableau-runner-kernels`, `parity-accepted-class`, `parity-gates` (timings).
  3. The review tests that the release lacks: `review-magic-xdem`, `review-columns`, `review-qubit-t`,
     `review-section20`. Each must pass or give a fix.
  4. The magic sampler on the chain stream (`speed-magic-port`), only through the bridge.
  5. Benchmark only, kept as candidates: `assist-fused-qudit-benchmark`, `assist-qudit-event-probe`.
- Notes from the branch review of 2026-12-21:
  - `assist-frame-reference-records` (`c8e4ade1`): only its reference buffer change beyond `ef58763e` is
    missing from the release. Review that part alone.
  - `parity-columns-2` (`71faaafa`) is a merge whose parents are both in the release. Nothing to fold.
  - `speed-magic-port`: keep the lazy kernels `7c7a92df`, the algorithm of `193eb484` and the
    compiled-row tests. Six builder patches and `9d27a2b6` are already in the release.
  - Keep the missing tests `5e188374` and `0b208452`. `4c82452c` edits text that no longer exists.
  - The private chain build isn't published as it is, since it holds unpublished failed history. The fold
    starts from the public branch tips, with a clean bridge that is reviewed on its own and states its
    seed and `fast` stream rules.
  - The chain streams change 30 of the magic fingerprints as well as the sampler ones: `x_memory` at all
    seven primes, and rows of `active_reset`, `magic_state_verification`, `coin_reads_axis`,
    `phased_coins`, `checked_t_state_decisions` and `encoded_magic_state_clifford`.
- What stays out: `parity-columns` (its clean copy is in the release), the planning branch, and two older
  branches by another author, `quality` (a cupy frame sampler, useful for item 13) and
  `claude/pyo3-tableau-rust-port-XNBSO`. Ask the owner before using those.
- Done when both suites pass in three modes, the fingerprints are regenerated once with the seeded output
  change in the changelog, and the sampling grid is no worse than the best earlier build.
- After that, new work branches from `upgrades-2.1` and merges back into it. Old branches are deleted
  only with the owner's OK.

## Work, in order

Each item needs a failing benchmark gate first, the law checked exactly, native equal to numba, q = 2,
3, 5, 7, 65537 and 2147483629, and cost that does not grow with q.

1. **Chain streams by default** for the frame and DEM samplers. The code exists (`8257b8b3`,
   `c8cce4f3` and the fixes on them). Rebase on 2.0.0, regenerate the affected fingerprints once,
   write the seeded output change in the changelog.
2. **Forward start for the frame sampler.** Run small first calls forwards with no analysis, 64 shots to
   a word at q = 2, bit planes at q = 3, int64 above. Do the backward analysis only when the shots asked
   for will pay for it. The choice must not change the rows, so both routes draw from one stream.
3. **Loop folding.** Keep `REPEAT` in `Circuit`. Sweep one round backwards until the sensitivities
   repeat up to a shift in the round, then reuse that round. Setup then costs the rounds up to the
   period, not all of them.
4. **Folded sampling.** Store the DEM and the frame events of one period and shift them while
   sampling, so memory does not grow with the rounds. Stim folds its error analysis but samples
   unrolled, so this would go past it.
5. **Mixed direction.** Choose forwards or backwards for each segment of a circuit from its noise
   density. An experiment: keep it only if it wins.
6. **xdem files.** A native reader into flat arrays, with lines made only when someone looks at them.
   A native law step for wide files, with packed output.
7. **Non-Clifford front end.** A native Stim text parser that adds one instruction at a time, native
   sweep and compile, a native DEM text writer, and no numba import when the extension is there
   (about 150 ms per process).
8. **Small rotating circuits.** Batch the rotation kernel. Port the magic sampler to the chain stream.
9. **Tableau and decoder setup.** A native single shot, and a decision by the owner on a native
   `MeasurementResult` class, which changes the API.
10. **q > 2.** The fused variant (`fd8f6d3d`, 177 of 180 faster, median 1.43x) and native chain runners.
11. **Proof on every platform.** The full grid on an idle Linux machine, macOS and Windows, against
    Stim, three xtim builds and QuickQudits, with first calls counted separately.
12. **Features Stim has and sdim lacks:** shortest error search, detecting regions, flows, diagrams,
    a tableau from a unitary, and expectation values without measuring.
13. **GPU sampling**, which xtim has (row 6.11 of `docs/xtim-features.md`). Needs a GPU machine.
14. **Input frames that suit only one of two merges.** On a carried state, when either of two merges
    across a port is enough, the model makes one of them for every frame and refuses a frame that only
    suits the other. The retry for a refused decision also merges every rotation of a `CS`, `CCZ` or
    `CH` at once, where one can be enough (11 of 1,450 refused frames in the reviewer's fuzz at q = 2).
    Name the axes and not the instructions in `across` (`sdim/_magic_merge.py`), and choose the merge
    per frame. These refusals are safe, and no served law is wrong.
15. **Tidy the repository.** `benchmarks/` holds hundreds of files of internal records, with paths of one
    NERSC account and names of old builds. Decide with the owner what stays, and move the rest out of
    `main`. Add `CONTRIBUTING.md` and `SECURITY.md`. None of this is in the package on PyPI.
16. **Raise the canary's time limit, first commit of the branch.** `timeout-minutes` in `.github/workflows/canary.yml` from 30 to
    90. On a slow runner the tests need just over 30 minutes: on `a6c937de` two runs were stopped there, the second
    at 8,424 of about 8,460 tests with no failure, and the third passed in 21. GitHub's own cap is 360.
