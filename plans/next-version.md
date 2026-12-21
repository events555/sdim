# After 2.0.0: win every comparison

Last updated 2026-12-21 22:00 UTC. q is the qudit dimension, d the code distance.

2.0.0 ships commit `2be44b2b` (PR #6). This page holds everything left for later. Rules, correctness
gates and commit rules are those of `plans/release-2.0.md`.

## Where 2.0.0 stands

Copilot's runs on one EPYC 7713 core, on `c60e6555` (the release differs from it by one test file).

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
