NO ISSUES (provisional, 03:28 PST: nothing re-timed yet; see Status)

## BLOCKERS
none so far. The re-timing is queued behind the bench session on `/tmp/sdim-bench.lock` of nid004963 (their b12m gate/profiling, then the b17 run hold it).

## Status
- 04:40 PST: still no timing slot; the b17 run (flock pid 703199) held the lock since 03:25, my queued batch has not started. Plan: if it starts by ~05:00 run the shortened batch, otherwise the final report states the timed reproduction as NOT DONE (cannot time without breaking lock rules).
- 03:28 PST: the bench session's b17 full run (`/tmp/bench/81ec04d`) took the lock at about 03:25 and will hold it for roughly an hour; my 61-cell batch then runs (two copies queued, so each cell gets two fresh-process runs). If it has not started by 04:45 I will cut the batch, not the lock rules.
- 02:57 PST. Branch `wp7-bench-review` merged with `origin/wp7-bench-wp76` and b17 (81ec04d), pushed.
- Own driver written (`benchmarks/compare/review/r5_driver.py`, `r5_cells.py`, `r5_cells2.py`, `r5_run.sh`, `r5_analyze.py`): one fresh process per cell and step, `taskset -c 0`, all thread variables 1, setup inputs built outside the timer, median of 9. 61 + 59 commands queued under the outer flock (b12m wheel, then b17).
- Venvs (b12m and b17 wheels) built node-local in `/tmp/sdim-bench-review` on nid004963 and nid006755.
- Correctness cross-checks done on b17 (nid006755, no timing): see Results.

## Results (so far)
Sampler distributions, 400k shots, b17 wheel, same circuit text, max |z| of per-detector rates (Bonferroni threshold about 3.9-4.1; all within):

| pair | circuits | max z |
|---|---|---|
| sdim frame vs Stim frame | rot5, rep9, unrot3, biased rot3 | 3.10, 1.87, 2.56, 2.27 |
| sdim DEM vs Stim DEM | same | 2.76, 2.64, 3.62 (thr 3.9), 1.92 |
| xtim twirl/xdem vs Stim | same | all below 2.8 |
| sdim packed vs sdim frame/DEM | same | all below 3.1 |
| sdim vs QuickQudits (d=3, fresh ancillas, dep1, per-value rates) | rot3, rep5 | 2.11, 2.33 |

Observable rates agree for all pairs (z below 1.5, except the single xtim/Stim bias3 observable at 2.66 and unrot3 DEM at 2.62).
Competitor builds: xtim is built from source on the node (`setup.py`: -O3 -funroll-loops -march=native unless `QECCORE_PORTABLE`), Stim 1.16.0 and PyMatching 2.4.0 are pip wheels, QuickQudits 1.0.1 with numba 0.68.1.

## Findings (ranked)
Provisional; every number below is from reading the code or from a correctness host, none from a timed run.
1. The b12m headline now times fresh sdim objects (`_compile_times`): the round-1 cache defect is fixed. Still to check: whether sdim caches keyed by circuit *content* make equal fresh objects hit (test queued: `--vary`).
2. Tableau rows (`sdim_adapter.step_tableau_run`) rebuild `Program` but reuse one `Circuit` across repetitions, unlike the fresh-object setup rows: check queued (`--same` against fresh).
3. All sweeps use one noise strength (p = 0.001, depolarising or dep1): sdim's sampling wins may not hold at other p. p = 0.01 cells queued.
4. First calls are in a warm process by the bench's own label; my first calls in a fresh process include numba JIT (4-6 s on the first sdim sampling and decoder call when the numba cache is cold).
