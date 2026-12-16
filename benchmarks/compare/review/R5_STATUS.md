FINAL-HEAD t31 bench-review: ISSUES (2 caveats, no blocker; none flips a headline direction) 462ab47

## Final head t31 (first table, 05:10 PST)

Setup: nid005722 (job 63212446, quiet, load 0.00), `flock /tmp/sdim-bench.lock`, `taskset -c 0`, one thread, fresh process per cell, my own driver (`benchmarks/compare/review/r5_driver.py`, cells `r5_cells3.py`, runner `r5_run3.sh`, aggregation `r5_final.py`, raw `t31_raw.jsonl`). t31 wheel verified by SHA256SUMS (462ab47); b17 wheel (dist/t19) as control; venvs built with UV_LINK_MODE=copy. Each cell: 2 fresh-process runs, each the median of 9; the table shows the median of the 2 runs (spread between runs at most 1.15x, almost all 1.00-1.02x). 175 of 176 commands produced a result line. Ratio = sdim/competitor, so >1 is an sdim LOSS. This is a different node than the bench session's, so absolute values differ; only the side of 1 and the ratio range are compared.

```
step | key | flags | sdim t31 | b17 ctl | t31/b17 | vs stim | vs xtim | vs qq   (ratio >1 = sdim slower; competitor value in brackets)
decode | rotated-L3-r3-d2-dep | - | 2.729e-08 | - | - | 0.456 [5.99e-08] | - | -
decode | rotated-L9-r9-d2-dep | - | 1.173e-06 | - | - | 0.447 [2.62e-06] | - | -
decoder_setup | rotated-L9-r9-d2-dep | - | 0.002274 | - | - | 0.170 [0.0134] | - | -
dem | repetition-L33-r33-d2-dep | - | 0.003908 | 0.004 | 0.977 | 0.215 [0.0182] | - | -
dem | rotated-L9-r9-d2-dep | - | 0.00449 | 0.004582 | 0.980 | 0.132 [0.034] | 0.348 [0.0129] | -
dem | rotated-L9-r9-d2-dep | V | 0.004477 | - | - | 0.131 [0.0341] | - | -
dem | unrotated-L7-r7-d2-dep | - | 0.003752 | 0.00386 | 0.972 | 0.135 [0.0279] | - | -
dem_sample | rotated-L7-r7-d2-dep | - | 1.124e-07 | 1.129e-07 | 0.996 | - | 2.396 [4.69e-08] | -
dem_sample | rotated-L7-r7-d2-dep | P | 8.333e-08 | 8.291e-08 | 1.005 | - | 1.775 [4.69e-08] | -
dem_sample | rotated-L9-r9-d2-dep | - | 2.378e-07 | - | - | 0.095 [2.51e-06] | - | -
dem_sample | unrotated-L13-r13-d2-dep | - | 1.286e-06 | - | - | - | 2.055 [6.26e-07] | -
dem_sample | unrotated-L13-r13-d2-dep | P | 1.013e-06 | - | - | - | 1.619 [6.26e-07] | -
dem_setup | repetition-L33-r33-d2-dep | - | 0.0004895 | 0.000588 | 0.833 | 1.566 [0.000313] | - | -
dem_setup | rotated-L9-r9-d2-dep | - | 0.000585 | 0.0006995 | 0.836 | 0.441 [0.00133] | 0.183 [0.0032] | -
dem_setup | unrotated-L7-r7-d2-dep | - | 0.0004907 | 0.0005735 | 0.856 | 0.443 [0.00111] | - | -
frame_sample | rotated-L15-r15-d2-dep | - | 1.292e-06 | - | - | 0.116 [1.11e-05] | 1.414 [9.14e-07] | -
frame_sample | rotated-L15-r15-d2-dep | P | 1.002e-06 | - | - | 0.108 [9.3e-06] | 1.096 [9.14e-07] | -
frame_sample | rotated-L7-r7-d2-dep | - | 1.319e-07 | 1.622e-07 | 0.813 | - | 1.410 [9.36e-08] | -
frame_sample | rotated-L7-r7-d2-dep | P | 9.04e-08 | 9.052e-08 | 0.999 | - | 0.966 [9.36e-08] | -
frame_sample | unrotated-L13-r13-d2-dep | - | 1.68e-06 | - | - | - | 1.518 [1.11e-06] | -
frame_sample | unrotated-L13-r13-d2-dep | P | 1.324e-06 | - | - | - | 1.197 [1.11e-06] | -
frame_sample | unrotated-L3-r3-d2-dep | - | 2.456e-08 | - | - | 0.212 [1.16e-07] | - | -
frame_setup | repetition-L33-r33-d2-dep | - | 0.001615 | 0.001682 | 0.960 | 14.309 [0.000113] | - | -
frame_setup | rotated-L9-r9-d2-dep | - | 0.001599 | 0.001642 | 0.974 | 17.470 [9.15e-05] | 0.087 [0.0185] | -
frame_setup | rotated-L9-r9-d2-dep | V | 0.001624 | - | - | - | - | -
frame_setup | rotated-L9-r9-d3-dep1 | - | 0.02663 | - | - | - | - | 0.045 [0.586]
frame_setup | unrotated-L3-r3-d2-dep | - | 0.0002915 | 0.0003016 | 0.967 | 12.452 [2.34e-05] | - | -
measure_sample | repetition-L13-r13-d3-dep1 | - | 6.735e-07 | - | - | - | - | 0.018 [3.83e-05]
measure_sample | rotated-L9-r9-d3-dep1 | - | 5.272e-06 | - | - | - | - | 0.012 [0.000423]
tableau_array | repetition-L33-r33-d2-dep | - | 0.0005652 | - | - | 4.103 [0.000138] | - | -
tableau_array | rotated-L3-r3-d2-dep | - | 0.0001402 | - | - | 5.710 [2.46e-05] | - | -
tableau_array | rotated-L9-r9-d2-dep | - | 0.000563 | - | - | 2.230 [0.000252] | - | -
tableau_array | rotated-L9-r9-d2-dep | S | 0.0001853 | - | - | - | - | -
tableau_sim | repetition-L33-r33-d2-dep | - | 0.001087 | - | - | 7.889 [0.000138] | - | -
tableau_sim | rotated-L3-r3-d2-dep | - | 0.000147 | - | - | 5.986 [2.46e-05] | - | -
tableau_sim | rotated-L9-r9-d2-dep | - | 0.0009312 | 0.001074 | 0.867 | 3.689 [0.000252] | - | -
tableau_sim | rotated-L9-r9-d2-dep | S | 0.0004775 | - | - | - | - | -
tableau_sim | rotated-L9-r9-d3-dep1 | - | 0.01276 | - | - | - | - | 0.052 [0.244]
```

### Claim, my number, verdict (t31)
| claim (bench session, b17/b12m published) | my number (t31) | verdict |
|---|---|---|
| fresh frame setup loses to Stim 13.8-21.8x | 12.5x (unrot L3), 14.3x (rep L33), 17.5x (rot L9) | REPRODUCED (loss) |
| default frame sampling loses to xtim (1-2/38 wins) | 1.41x (rot L7), 1.41x (rot L15), 1.52x (unrot L13) | REPRODUCED (loss) |
| packed frame sampling nearer parity vs xtim | 0.97x (rot L7, tie within noise), 1.10x (rot L15), 1.20x (unrot L13) | REPRODUCED (mixed) |
| default DEM sampling loses to xtim | 2.40x (rot L7), 2.06x (unrot L13); packed 1.78x, 1.62x | REPRODUCED (loss) |
| default tableau loses to Stim (0/24) | 3.7x (rot L9), 6.0x (rot L3), 7.9x (rep L33) | REPRODUCED (loss) |
| tableau array wins 15/24 vs Stim | fresh Circuit per repetition: loses 2.2x (rot L9), 5.7x (rot L3), 4.1x (rep L33); same Circuit reused: 0.74x (win) | NOT REPRODUCED with fresh Circuits; the wins depend on reusing one Circuit (finding 1) |
| default frame / DEM sampling beats Stim | 0.12x frame (rot L15), 0.21x (unrot L3), DEM 0.095x | REPRODUCED (win) |
| default decode beats Stim 24/24 | 0.46x (rot L3), 0.45x (rot L9) | REPRODUCED (win); matching graphs still differ (earlier report) |
| decoder setup and DEM compile beat Stim | 0.17x; 0.13-0.22x (also 0.13x with `--vary`) | REPRODUCED (win) |
| DEM setup beats Stim 14/24 | 0.44x (rot L9, unrot L7) win, 1.57x (rep L33) LOSS | REPRODUCED (mixed) |
| frame setup, DEM setup beat xtim | 0.087x, 0.18x; dem compile 0.35x | REPRODUCED (win) |
| beats QuickQudits everywhere | frame setup 0.045x, measure_sample 0.012-0.018x, tableau 0.052x | REPRODUCED (win) |
| t31 native DEM compile, about 13% fewer instructions | t31/b17 wall time: dem compile 0.97-0.98, dem_setup 0.83-0.86, frame_setup 0.96-0.97, dem_sample 1.00, frame_sample default 0.81 (rot L7 only), packed 1.00, tableau_sim 0.87 (one cell) | PARTLY: dem_setup gain reproduced (14-17%); dem compile only 2-3% in time; no regression seen |
| setup rows are uncached | `--vary` (new noise strength every repetition, no content-keyed cache can hit) matches equal-content rows within 1% (sdim frame_setup 1.62 vs 1.60 ms, dem 4.48 vs 4.49 ms) | REPRODUCED (no cache effect) |

### Findings (ranked)
1. Tableau rows: the bench harness reuses one Circuit across repetitions (its setup rows build fresh ones). In my driver a fresh Circuit per repetition makes sdim tableau_sim 1.95x and tableau_array 3.0x slower than reuse (rot L9: 0.93 vs 0.48 ms; 0.56 vs 0.19 ms). The array-API "wins" against Stim depend on that reuse; with fresh Circuits I see losses at all three cells tried. Default tableau is a loss either way. Fix: report both rows (`--same` and fresh) or build a fresh Circuit per repetition, and say how Stim's circuit object is treated (reused). The 15/24 count is unreliable until then.
2. The t31 DEM-compile gain is small in wall time (2-3% dem, 14-17% dem_setup); the "13% fewer instructions" statement is about instructions, not time. Print the wall-time figure next to it.
3. Carried over, not re-checked: decode compares different matching graphs; "first call in a warm process" labels hide a cold first call of several seconds (numba JIT).

### Correctness, t31 wheel (400k shots, same circuit text, per-detector max |z|)
All OK, same pattern as b17: sdim vs Stim frame max|z| 3.10 (rot5), 1.87, 2.56, 2.27; DEM 2.76, 2.64, 3.62 (threshold 3.9), 1.92; observables all < 1.5; xtim vs Stim all < 2.9 (observables 2.66 and 2.62, threshold 3.3); sdim vs QuickQudits d=3 2.11 and 2.33. The native DEM compile changes nothing statistically visible.

### Batch 2 on t31 (p = 0.01 and content-keyed-cache checks; same method, 1 run per cell)
| cell | my number | verdict / note |
|---|---|---|
| default frame sampling vs xtim at p=0.01 | rep L33 0.98x, rot L9 0.93x (packed 0.88x, 0.87x) | Flips from a 1.4x loss at p=0.001 to near-parity or a small win. Published suites use only p=0.001, so the headline "loses to xtim" is specific to that noise level. Report a second noise level. |
| default DEM sampling vs xtim at p=0.01 | rep L33 2.62x, rot L9 2.23x | loss stays |
| default decode vs Stim at p=0.01 | rot L9 1.02x | tie/loss; the "24/24 decode wins" holds only at p=0.001 (0.45x) |
| default frame sampling vs Stim at p=0.01 | 0.21x, 0.33x | win stays |
| `--vary` vs equal content (frame_setup, dem, dem_setup, decoder_setup) | equal within 1-3% except dem_setup rot L3 (49 vs 84 us, a 35 us cost for a fresh noise value) | no hidden cache effect in setup rows; dem_setup at tiny sizes pays a real per-content cost |
| tableau rot L15 | 3.6x loss vs Stim; reused Circuit 2.2x faster than fresh (2.16 vs 4.70 ms) | confirms finding 1 |

### Not yet done
The bench session's t31 matrix was not published when I finished (05:17 PST); comparisons above are against their published b17/b12m ranges, not their t31 medians. Rerun `r5_final.py` against their t31 cells.json when available. The remaining cells of the earlier plan were not run on t31.


## BLOCKERS
none so far. The re-timing is queued behind the bench session on `/tmp/sdim-bench.lock` of nid004963 (their b12m gate/profiling, then the b17 run hold it).

## Status
- 04:40 PST: still no timing slot; the b17 run (flock pid 703199) held the lock since 03:25, my queued batch has not started. Plan: if it starts by ~05:00 run the shortened batch, otherwise the final report states the timed reproduction as NOT DONE (cannot time without breaking lock rules).
- 03:28 PST: the bench session's b17 full run (`/tmp/bench/16e71e5`) took the lock at about 03:25 and will hold it for roughly an hour; my 61-cell batch then runs (two copies queued, so each cell gets two fresh-process runs). If it has not started by 04:45 I will cut the batch, not the lock rules.
- 02:57 PST. Branch `wp7-bench-review` merged with `origin/wp7-bench-wp76` and b17 (16e71e5), pushed.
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
