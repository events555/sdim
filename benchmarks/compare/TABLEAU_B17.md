# Tableau b17 round-5 report

Base: `81ec04d` (b17). Merge: `070190a72b3734d4670a55e8160ddeffbc1aabb9`,
whose tree is identical to b17. The previous native-19 pilot was already
integrated as `7288d60` and `ad6f9f3`; restoring it is not a new optimization.

## Blockers and decision

**No new optimization is approved.** The guarded allocation pilot failed an
existing representation regression and was completely reverted. The benchmark
node's required one-CPU steps use CPUs 0/128; another stream's fingerprint
workers repeatedly occupied the sibling outside the timing lock. No other
stream's files or processes were changed.

Three full b17-versus-b17 controls demonstrate the problem. The first produced
false gains above 11%; the second had a 3.62% false gain in rotated-21 objects;
the third had a false 5.40% gain with disjoint spreads in repetition-5 objects,
and false regressions above 6% elsewhere. None satisfies the all-cell 2% noise
budget. Waiting for one sweep to finish was insufficient: another started.
Slurm rejected placement on core 3 as outside the one-CPU step allocation.

These are **provisional shared-core observations**, not accepted speed claims
or a replacement for the official comparison. All three controls are retained;
the table below uses the third, not a selection of the fastest runs.

## Method

Job `63198523`, node `nid004964`; `srun --overlap -n1 -c 1 --chdir=/tmp`,
`flock /tmp/sdim-bench.lock`, `taskset -c 0`; single-threaded BLAS/Numba/OpenMP.
Each of five rounds alternates baseline/control order, then starts a fresh
Stim process. Each process uses the official adapter's 31 warm repetitions.
Tables report the median of the five process medians, in microseconds.

The default call creates a new `Program` and returns real, mutable
`MeasurementResult` objects. The array call creates a new `Program` and uses
`sample_measurements(1, method="tableau")` on a separate circuit, avoiding
accidental instruction-list exposure. Stim creates a `TableauSimulator`, runs
the circuit, and reads its measurement record. The adapters verify detector
and observable zeros and array/default equivalence outside timing.
No GC policy, return types, RNG streams, or benchmark definitions were changed.

## All 24 Stim cells

Both SDIM columns in each API are the **same b17 wheel**. They are a control,
not an optimization comparison.

| circuit / distance | objects A | objects B | array A | array B | Stim |
|---|---:|---:|---:|---:|---:|
| rotated 3 | 87.03 | 87.02 | 71.92 | 72.58 | 36.51 |
| rotated 5 | 214.94 | 211.27 | 101.06 | 106.24 | 75.97 |
| rotated 7 | 539.43 | 535.47 | 181.45 | 185.10 | 174.85 |
| rotated 9 | 1075.66 | 1082.22 | 312.00 | 311.22 | 433.82 |
| rotated 11 | 1923.68 | 1918.17 | 516.11 | 509.10 | 860.30 |
| rotated 13 | 3087.75 | 3132.66 | 865.29 | 876.54 | 1377.93 |
| rotated 15 | 4820.87 | 4834.26 | 1394.50 | 1426.91 | 2328.13 |
| rotated 17 | 7128.09 | 7141.66 | 2195.74 | 2187.07 | 3610.57 |
| rotated 21 | 14058.76 | 14588.91 | 4687.15 | 4705.02 | 8110.96 |
| unrotated 3 | 97.42 | 103.47 | 75.24 | 80.01 | 42.47 |
| unrotated 5 | 328.01 | 337.30 | 141.08 | 147.45 | 120.89 |
| unrotated 7 | 923.82 | 943.46 | 299.30 | 292.99 | 381.74 |
| unrotated 9 | 2010.57 | 2009.05 | 609.41 | 593.51 | 890.73 |
| unrotated 11 | 3645.75 | 3639.27 | 1150.47 | 1102.26 | 1921.85 |
| unrotated 13 | 6232.49 | 6231.97 | 2068.33 | 2095.90 | 3676.89 |
| unrotated 15 | 10101.22 | 10100.49 | 3722.52 | 3784.46 | 6428.16 |
| unrotated 17 | 15517.37 | 15533.61 | 6127.16 | 6103.12 | 10424.00 |
| repetition 3 | 57.11 | 58.14 | 66.91 | 66.23 | 8.24 |
| repetition 5 | 76.27 | 72.15 | 65.02 | 65.49 | 11.66 |
| repetition 9 | 136.18 | 132.95 | 79.22 | 79.38 | 23.03 |
| repetition 17 | 352.95 | 341.89 | 110.12 | 101.45 | 66.15 |
| repetition 33 | 1308.23 | 1281.55 | 201.27 | 194.39 | 225.98 |
| repetition 65 | 4880.69 | 4860.29 | 533.31 | 535.62 | 898.08 |
| repetition 101 | 11690.58 | 11584.39 | 1201.92 | 1177.19 | 2165.37 |

The provisional default loses all 24 cells; the provisional array wins 15/24,
with losses at rotated 3/5/7, unrotated 3/5, and repetition 3/5/9/17.
The rotated-7 boundary changed relative to the previous official 16/24
standing; the failed controls do not support calling that a regression.

## Matched QuickQudits cells

Five alternating fresh-process rounds, nine warm repetitions per process,
same node/lock/thread limits, 02:53:52-02:54:21 PST. These use **fresh ancillas
on both sides** and are not the Stim workloads. Entries are median
[minimum, maximum] of process medians, in microseconds. The nearly twofold
spread also reflects the shared-core interference: these are provisional,
not an update to all 26 cells of the official QuickQudits table.

| circuit / distance / q | b17 objects | b17 array | QuickQudits |
|---|---:|---:|---:|
| repetition 3 / 3 | 46.14 [29.63, 48.17] | 53.74 [32.83, 56.50] | 1366.07 [734.54, 1423.08] |
| rotated 3 / 3 | 98.66 [55.81, 100.76] | 94.70 [54.77, 99.28] | 7201.76 [3829.50, 7584.86] |
| rotated 5 / 3 | 812.51 [447.20, 816.66] | 756.69 [419.69, 766.10] | 40053.07 [21412.02, 41316.44] |
| rotated 5 / 17 | 809.02 [452.34, 824.17] | 758.78 [419.37, 763.35] | 45794.67 [24740.89, 47620.33] |
| rotated 5 / 257 | 843.36 [463.27, 847.33] | 778.69 [437.59, 790.47] | 54529.80 [29943.96, 56139.57] |

Each observed b17 default and array range is below its matched QuickQudits
range. No round-5 optimization was present on the SDIM side.

## Attempt and remaining floors

The highest-value target remains medium/large default-object construction.
The isolated pilot kept the first normal `object.__new__` call, then used
`tp_alloc(type, 0)` for subsequent concrete classes, rechecking `tp_new` and
`Py_TPFLAGS_IS_ABSTRACT` after allocations. Installed native focused tests:
**478 passed, 36 skipped, 1 failed**. The first-results shared-key regression
found GC referents changing from `['NoneType', 'bool', 'int', 'type']` to
`['NoneType', 'bool', 'dict', 'int', 'type']`. It was rejected before timing.
No test or baseline was changed. Using private CPython initialization APIs
to patch around this would add portability risk, not a release-ready win.

The current measured floors are implementation/workload observations, **not
proof that a faster correct implementation is impossible**:

- Tiny circuits pay Python construction, options/validation, lock, compilation
  and dispatch overhead. Repetition-3 remains about 57 us objects / 67 us
  arrays versus Stim 8 us in the third shared-core control.
- Medium/large default calls additionally allocate and initialize every real
  dataclass, preserve grouping and identity, and participate in normal GC.
  Rotated-17 has 9,793 result objects; unrotated-17 has 18,497.
- In the separate component profile's first process, rotated-17's raw engine
  was 1,867 us and its full default call 7,211 us; unrotated-17 was 5,423 us
  raw versus 15,600 us full. Those are interfered diagnostics, not independent
  additive components or accepted before/after timings.
- The array engine is not the observed large-distance loss against Stim in
  this grid. Default result construction is. For small array cells, Python
  setup is a large fraction of the entire shot.
- QuickQudits requires a separate fresh-ancilla workload; its times cannot be
  put beside the reused-ancilla Stim rows as though they were the same circuit.
  xtim has no equivalent public raw-tableau shot in the existing adapters.

## Reproduction and evidence

Small text evidence and rerunners are retained under
`$HOME/sdim-wp7-val/reports/stream-tableau.d/`: `cells.py`, `rounds.sh`,
`stats.py`, `profile.py`, the three control JSONL files, and
`rejected-tp-alloc.patch`. `run.sh <wheel> <unique-label>` reinstalls only the
candidate wheel and takes the lock once. It assumes the baseline/candidate
venvs and official competitor envs have been prepared on the timing node:

```bash
srun --jobid=63198523 --overlap -n1 -c 1 --chdir=/tmp \
  bash "$HOME/sdim-wp7-val/reports/stream-tableau.d/run.sh" \
  /path/to/candidate.whl comparison
```

The third control's shell reported a trailing parse error after all five
rounds because its script was edited while the shell was reading it.
Every cell has exactly rounds 1-5 for both SDIM APIs and Stim; `stats.py`
checked that, and `bash -n` passed on the final rerunners. The error is
retained, not presented as a clean shell exit.

The definitive validation, push and archive manifest is
`$HOME/sdim-wp7-val/reports/stream-tableau.md`.

## Validation of the unchanged b17 code

Rebuilt native and pure wheels on login11; tests use installed `site-packages`,
`python -P`, `--import-mode=append`, `nice -n 19`, and single-thread limits.
Full SDIM native suite: **6174 passed, 40 skipped**. Full SDIM pure suite:
**5727 passed, 487 skipped**. Native shepherd: **1263 passed, 2 skipped**.
Pure shepherd: **1165 passed, 100 skipped**.
Four fingerprint modes: 1726/1726/994/994 equal, none failed. XLIBM modes 1
and 2: 1726 equal each, zero changed/missing/new. Cache/thread stress:
`STRESS_SHARED=0`, 40 rounds, seed 98123, 320 checks, zero mismatches/errors.
The GNU-extension regression passes. All translation units pass the
MSVC-like syntax lint; this is **not** a real MSVC/AppleClang build.

The initial libm wrapper stopped before libm because it ran `compileall` on
the shared tools tree, including plain-text result logs named `.py`.
Compilation was restricted to the installed packages, benchmark sources
and stress script before resuming the successful libm/stress checks.
That edit also caused the already-running suite wrapper to report a trailing
shell error after its successful pytest summaries. The individual pytest
results were verified from the saved logs; the wrapper exit is not described
as clean. The retained validation and timing launchers now execute frozen
copies of their drivers, so later edits cannot change a running shell's input.
The source, tests and fingerprint baseline remain identical to b17.
