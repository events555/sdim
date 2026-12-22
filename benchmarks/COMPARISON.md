# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at q = 2. QuickQudits handles
prime q, so it is compared at prime q up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

Three development builds of sdim 2.0.0 appear below under short names. Build t31 is commit
`462ab471`, build b17 is `16e71e55` and build b12m is `021b640f`. The newest is t31, and the release
itself was not timed again on this grid.

## Latest full run, build t31

**Default warm wins:** 156/192 against Stim, 125/228 against xtim and 128/128
against QuickQudits. The matched packed sampler wins were 48/48 against Stim
and 15/76 against xtim. No alternate API replaces a default result.

The code is commit `462ab4719b8c87c3ef101e0bf1f1423d918854c9`, with the installed
native wheel SHA-256
`af6148deee200f22c0379294451890c5a0df32baeb75993b8938838c8d714a0b`.
Same harness (`e1b0c3f`), settings and competitors as b17. We ran each full
suite once with `--suites NAME --quiet-machine --timeout 600`. First came
xtim and Stim, then packed xtim and both Stim tableau APIs. After releasing
and reacquiring the lock we ran the sdim self-checks, QuickQudits and packed
Stim. All 358 supplemental adapter calls used the original batch rules.
All four statistical analyses agreed with b17. The 101 unsupported and 12
memory-excluded records are not wins.

Strict warm wins / comparable cells, 2026-12-15 13:02-14:14 UTC, nid004963 CPU 0,
job 63198521, flock PIDs 722728 (first phase), 727363 (second phase).

| Step | Stim | xtim | QuickQudits |
|---|---:|---:|---:|
| Build / raw measurements | 24/24, - | 38/38, - | 23/23, 28/28 |
| Fresh DEM / frame setup / DEM sampler setup / decoder setup | 23/24, 0/24, 15/24, 22/24 | 19/38, 34/38, 31/38, - | -, 23/23, -, - |
| Default frame / DEM sampling | 24/24, 24/24 | 1/38, 2/38 | 28/28, - |
| Packed frame / DEM sampling | 24/24, 24/24 | 13/38, 2/38 | - |
| Packed detector via DEM (different stream) | 24/24 | 38/38 | - |
| Default tableau / array | 0/24, 16/24 | - | 26/26, 26/26 |
| Decode default / optional fast | 24/24, 18/24 | - | - |
| Optional fast decoder setup | 22/24 | - | - |

Relative to b17, median per-cell SDIM DEM sampler setup time fell 9.17%
on the Stim grid and 10.29% on the xtim grid. This gained one win on each.
Default and packed sampling win counts did not change. Default SDIM output is
unpacked against packed xtim. Fresh frame setup still took 13.27-20.96 times
Stim's time. The tableau rows reuse a circuit across calls with a new Program
each time; array wins do not imply wins on fresh circuits. Decoder graphs differ.

These were separate runs, not interleaved A/B. Across all variants, 62 warm
and 206 first-call SDIM times rose by more than 2% versus b17. First calls
are individual observations, not medians.

## Earlier full run, build b17

This separate full run used the same harness (`e1b0c3f`), node, commands,
competitors and settings as b12m below. The installed native wheel was from
commit `16e71e5562adfb7b98550295ac0dcc224108724f`,
SHA-256 `4a59bdc9ec0c06a3b25bddc186dddfdabe1fbe991c25b5735c0ae062692d7a9f`.
The four statistical analyses were unchanged. Of 1,951 records, 1,838 were OK,
101 unsupported and 12 excluded by the memory check. No exclusion counts as a win.

Strict warm wins / comparable cells, 2026-12-15 11:18-12:32 UTC, nid004963 CPU 0,
job 63198521, flock PID 703199. Setup uses fresh inputs. Default sampling is
unpacked against packed xtim; packed and alternative APIs are separate.

| Step | Stim | xtim | QuickQudits |
|---|---:|---:|---:|
| Build / raw measurements | 24/24, - | 38/38, - | 23/23, 28/28 |
| Fresh DEM / frame setup / DEM sampler setup / decoder setup | 23/24, 0/24, 14/24, 22/24 | 19/38, 34/38, 30/38, - | -, 23/23, -, - |
| Default frame / DEM sampling | 24/24, 24/24 | 1/38, 2/38 | 28/28, - |
| Packed frame / DEM sampling | 24/24, 24/24 | 13/38, 2/38 | - |
| Packed detector via DEM (different stream) | 24/24 | 38/38 | - |
| Default tableau / array | 0/24, 15/24 | - | 26/26, 26/26 |
| Decode default / optional fast | 24/24, 16/24 | - | - |
| Optional fast decoder setup | 22/24 | - | - |

Fresh frame setup was 13.78-21.76 times slower than Stim. Default decode won
all 24 cells, but the matching graphs differ. Against xtim, packed frame wins
rose from 9 to 13 while default frame wins fell from 2 to 1: biased repetition
d=3 crossed from 0.9979 to 1.0019 times xtim's time. These are separate runs,
not interleaved A/B. Across all variants 105 warm and 144 first-call SDIM
timings were more than 2% slower than b12m. First calls are single observations.
The detailed tables and committed suite summaries below are the **b12m baseline**.

## b12 (= b12m, no-op guard)

On 2026-12-15 UTC we ran the full comparison on an exclusive Perlmutter CPU node.
Each adapter ran alone on logical CPU 0, one thread at a time. The four suite sections
use the fresh-input harness at `e1b0c3f` and the installed b12m native wheel. From the extracted b12m archive,
with this revision's `benchmarks/compare/` scripts and the source package moved **outside** the checkout so it cannot shadow the wheel:

```bash
export PATH=/tmp/sdim-bench-wp76/b12m/bin:$PATH
export PYTHONPATH=$PWD:$PWD/shepherd/src
export COMPARE_PYTHON_STIM=/tmp/sdim-bench/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/tmp/sdim-bench/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/tmp/sdim-bench/venv-qq/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TZ=UTC
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONHASHSEED=0
python -P -c 'import sdim, sdim._native, sys; print(sdim.__file__); assert sdim.__file__.startswith(sys.prefix + "/lib/python3.12/site-packages/")'
flock /tmp/sdim-bench.lock taskset -c 0 python benchmarks/compare/run.py --quiet-machine --timeout 600
flock /tmp/sdim-bench.lock taskset -c 0 python benchmarks/compare/supplement.py
```

A tool whose Python is not given gets the status `unavailable` in every cell.

A full run rewrites the sections between the `BEGIN suite` and `END suite` markers below. The
headline is checked against `review/recount.py`. The method and deviations are written by hand. `--report-only
--update-report` rebuilds the tables from the summaries in `compare/results/` without running
anything. See
[`compare/README.md`](compare/README.md) for the harness, its options and how each tool's
environment is installed. The generated sections and the suite titles keep the harness's names, d
for the qudit dimension and L for the code distance; the hand-written parts write q and d.

### Later decoder remeasurement

The nine historically losing decoder cells were remeasured with the b17 native wheel
(`16e71e5`) and Stim+PyMatching on Perlmutter node `nid004964`. Each value is the median of
five fresh-process rounds, with the two tools and an experimental candidate interleaved under
a node-local lock and pinned to CPU 1. Six groups potentially affected by an unlocked
diagnostic were rerun in full, irrespective of their values. Each process used one thread.
Noise was depolarizing at p = 0.001, with d rounds
at distance d. The graphs and sampled inputs differ between the tools; close medians are not
evidence of a statistically significant difference. These results do not replace the b12a
headline table or establish the result of a full b17 sweep.

| Cell | b17 ns/shot | Stim+PyMatching ns/shot |
|---|---:|---:|
| default repetition L5 | 19.22 | 43.58 |
| default rotated L3 | 26.59 | 58.85 |
| fast unrotated L5 | 687.62 | 681.53 |
| fast unrotated L11 | 10214.58 | 10269.51 |
| fast unrotated L13 | 17354.94 | 17532.47 |
| fast unrotated L15 | 27854.49 | 27964.53 |
| fast unrotated L17 | 42468.50 | 42009.70 |
| fast rotated L17 | 20626.41 | 20559.12 |
| fast rotated L21 | 41297.11 | 38850.21 |

## Summary

**Correctness.** Every comparison agrees:

- sdim agrees with stim and with xtim at q = 2 on detector and observable statistics and on its
  detector error models, mechanism by mechanism. It also agrees with stim on logical error rates
  with the same decoder (xtim has no decoder).
- sdim agrees with QuickQudits at q = 3, 5, 7, 257 and 1031 on detector and measurement
  statistics.
- Both sdim and QuickQudits give deterministic noiseless circuits up to q = 2147483629.

The table under "Correctness at a glance" gives the error bars.

**Speed.** Strict counts of comparable speed cells, not a claim of statistical
significance. Lower is better: all ratios here are sdim / other. We use the default API,
the faster warm Stim sampler format, and Stim's packed first call. A first call includes
startup work and uses 16 shots for sampling or decoding, not the warm batch size.

**Read before comparing.**

- Setup (`dem`, `frame_compile`, `dem_compile`, `decoder_compile`) uses a fresh
  sdim circuit or DEM per repetition, built outside the timer. The separate
  warm-cached results reuse an object and can substantially understate cost.
  Do not quote the previous cached xtim setup win count (38/38) as fresh.
- Default sdim sampling against xtim is **unpacked uint8 vs packed**. For
  like-for-like outputs see the packed supplement, not the default ratios.
- Matching graphs differ: the [review](compare/review/REPORT.md) found about
  0.2% different predictions on two surface-code examples despite similar
  logical error rates. Stim graph decomposition is excluded from its build;
  Shepherd decomposes inside its build.
- Stim and xtim builds include the harness's text writer as well as parsing.
  QuickQudits frame timing includes NumPy detector derivation; use
  `measure_sample` for the direct comparison.
- Steps share a warm process within each job. Cold-input first calls exclude
  interpreter startup and package imports before the timer, but can include JIT, cache loading or lazy imports. They
  are separate observations, with many losses even where the median wins.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

<!-- BEGIN headline -->
| Other | Step | Default wins / compared | Ratio range | First-call losses |
|---|---|---:|---:|---:|
| stim | build | 24/24 | 0.4525-0.9067 | 11 |
| stim | dem | 23/24 | 0.1325-1.382 | 2 |
| stim | frame_compile | 0/24 | 12.01-29.75 | 24 |
| stim | frame_sample | 24/24 | 0.07291-0.5198 | 24 |
| stim | dem_compile | 14/24 | 0.664-3.158 | 11 |
| stim | dem_sample | 24/24 | 0.053-0.1346 | 0 |
| stim | decoder_compile | 22/24 | 0.1852-2.177 | 12 |
| stim | decode | 22/24 | 0.3749-1.117 | 21 |
| xtim | build | 38/38 | 0.5738-0.9617 | 9 |
| xtim | dem | 19/38 | 0.3334-8.713 | 20 |
| xtim | frame_compile | 33/38 | 0.04477-4.24 | 24 |
| xtim | frame_sample | 2/38 | 0.9453-5.618 | 38 |
| xtim | dem_compile | 30/38 | 0.2856-2.136 | 9 |
| xtim | dem_sample | 2/38 | 0.4037-4.843 | 5 |
| quickqudits | build | 23/23 | 0.003201-0.4627 | 0 |
| quickqudits | tableau_run | 26/26 | 0.00736-0.1241 | 0 |
| quickqudits | frame_compile | 23/23 | 9.23e-05-0.1511 | 8 |
| quickqudits | frame_sample | 28/28 | 7.052e-05-0.01057 | 3 |
| quickqudits | measure_sample | 28/28 | 0.0004942-0.08248 | 5 |
<!-- END headline -->

**Effect of reusing inputs, same run.** Only the fresh column is comparable.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Other | Setup | Warm-cached wins | Fresh wins | Median fresh / cached |
|---|---|---:|---:|---:|
| stim | dem | 24/24 | 23/24 | 1.57 |
| stim | frame_compile | 1/24 | 0/24 | 8.46 |
| stim | dem_compile | 16/24 | 14/24 | 1.53 |
| stim | decoder_compile | 22/24 | 22/24 | 1.19 |
| xtim | dem | 38/38 | 19/38 | 2.97 |
| xtim | frame_compile | 38/38 | 33/38 | 8.67 |
| xtim | dem_compile | 38/38 | 30/38 | 1.57 |

The surface-code sweeps end at rotated d=21 and unrotated d=17 against Stim.
Default decode ratios rise from 0.437 at rotated d=7 to 0.787 at d=21,
and from 0.454 at unrotated d=7 to 0.790 at d=17. Do not extrapolate
wins past these sizes. Frame sampling ratios span 0.158-0.177 for these
surface codes at d >= 7. Between d=5 and d=7 the faster Stim output
switches from unpacked to packed, and both tools drop below the
1,048,576-shot cap. The fits include these different regimes.

These are the headline default results. An unsupported or memory-limited cell
does not count as a win. The generated QuickQudits tables use the inverse ratio.
The opt-in decoder can break ties differently. Neither its results nor the
supplemental timings below replace any headline cell.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Other | Separate variant / step | Wins / compared | Warm ratio range | First-call losses |
|---|---|---:|---:|---:|
| stim | speed_fast_decode / decoder_compile | 22/24 | 0.1933-2.348 | 12 |
| stim | speed_fast_decode / decode | 17/24 | 0.8785-1.052 | 17 |
| quickqudits | speed / array | 26/26 | 0.007019-0.1226 | 0 |
| stim | packed / frame_sample | 24/24 | 0.01273-0.1547 | 24 |
| stim | packed / dem_sample | 24/24 | 0.01163-0.1021 | 3 |
| stim | via_dem / frame_sample | 24/24 | 0.005916-0.1243 | 24 |
| stim | tableau / tableau_run | 0/24 | 1.606-7.6 | 24 |
| stim | tableau / array | 16/24 | 0.5055-8.162 | 24 |
| xtim | packed / frame_sample | 9/38 | 0.3418-4.005 | 38 |
| xtim | packed / dem_sample | 2/38 | 0.5328-3.868 | 15 |
| xtim | via_dem / frame_sample | 38/38 | 0.26-0.6192 | 38 |

### One noiseless tableau shot

Both sdim paths construct a Program on the same gate list, excluding unused initial
resets. `simulate(shots=1)` builds MeasurementResult objects; `sample_measurements(1,
method="tableau")` returns a NumPy array. The adapter times the latter on a freshly
translated circuit, not the object whose operations were read to check the default
results. The seeded M columns matched in all 26 speed jobs. The table uses medians of
five in microseconds, from `tableau_run` and its raw `extra.array_values_s`.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Fresh ancillas, dep1 sweep (noise removed) | Dimension | Default | Array | QuickQudits |
|---|---:|---:|---:|---:|
| rotated d=3 | 3 | 61.219 | 61.228 | 4497.5 |
| rotated d=5 | 3 | 454.53 | 423.11 | 24359 |
| rotated d=7 | 3 | 2831.9 | 2708.2 | 84467 |
| rotated d=9 | 3 | 12193 | 11649 | 2.4499e+05 |
| rotated d=11 | 3 | 62909 | 61714 | 6.2901e+05 |
| rotated d=13 | 3 | 1.8453e+05 | 1.8231e+05 | 1.4874e+06 |
| repetition d=3 | 3 | 32.633 | 37.964 | 852.26 |
| repetition d=5 | 3 | 40.078 | 40.558 | 2548.4 |
| repetition d=9 | 3 | 94.333 | 79.003 | 8981.3 |
| repetition d=13 | 3 | 242.01 | 201.51 | 20294 |
| repetition d=17 | 3 | 620.32 | 494.76 | 38256 |
| repetition d=25 | 3 | 2366.2 | 2044.5 | 1.0266e+05 |
| unrotated d=3 | 3 | 92.508 | 86.516 | 7195.8 |
| unrotated d=5 | 3 | 1149.1 | 1092.8 | 47800 |
| unrotated d=7 | 3 | 8551 | 8280.6 | 2.009e+05 |
| rotated d=5 | 5 | 449.28 | 426.44 | 25633 |
| rotated d=5 | 7 | 461.35 | 422.86 | 27142 |
| rotated d=5 | 11 | 454.48 | 425.6 | 28363 |
| rotated d=5 | 13 | 453.02 | 425.55 | 28861 |
| rotated d=5 | 31 | 453.09 | 422.99 | 32212 |
| rotated d=5 | 127 | 458.85 | 428.57 | 37138 |
| rotated d=5 | 257 | 467.58 | 438.46 | 33850 |
| rotated d=5 | 1031 | 466.63 | 437.05 | 39161 |
| rotated d=5 | 65537 | 492.74 | 461.84 | 35297 |
| rotated d=5 | 1000003 | 479.96 | 449 | 45155 |
| rotated d=5 | 2147483629 | 585.31 | 558.26 | 79530 |

**Stim supplement, dimension 2.** Same 24 speed specifications, noiseless
`tableau_run` on both sides (Stim: `TableauSimulator.do_circuit` and current
measurement record), medians in microseconds. This is not a frame sampler.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Circuit | Default objects | Array | Stim |
|---|---:|---:|---:|
| rotated d=3 | 54.034 | 43.093 | 19.167 |
| rotated d=5 | 119.54 | 59.636 | 42.552 |
| rotated d=7 | 311.75 | 100.11 | 100.4 |
| rotated d=9 | 618.4 | 163.23 | 246.83 |
| rotated d=11 | 1156.1 | 288.18 | 482.56 |
| rotated d=13 | 1807.1 | 464.71 | 777.15 |
| rotated d=15 | 2863.1 | 758.67 | 1309.6 |
| rotated d=17 | 4233.5 | 1158.1 | 2000.5 |
| rotated d=21 | 8839.9 | 2524.1 | 4577.9 |
| unrotated d=3 | 59.836 | 44.626 | 22.543 |
| unrotated d=5 | 186.41 | 78.992 | 68.291 |
| unrotated d=7 | 533.37 | 154.04 | 227.27 |
| unrotated d=9 | 1209.4 | 318.86 | 533.7 |
| unrotated d=11 | 2112 | 608.62 | 1085 |
| unrotated d=13 | 3701 | 1106.8 | 2038.2 |
| unrotated d=15 | 5986.6 | 2045.6 | 3580.9 |
| unrotated d=17 | 9644.8 | 3397.4 | 6005.5 |
| repetition d=3 | 35.789 | 38.435 | 4.709 |
| repetition d=5 | 44.717 | 40.308 | 6.603 |
| repetition d=9 | 77.39 | 43.313 | 13.496 |
| repetition d=17 | 195.16 | 57.742 | 38.294 |
| repetition d=33 | 741.45 | 111.49 | 135.5 |
| repetition d=65 | 2847.8 | 287.24 | 526.91 |
| repetition d=101 | 7139.4 | 638.34 | 1262.7 |

### Packed vs packed only

`supplement.py` runs each step in a fresh adapter process with the same harness.
The packed competitor sets the batch by the usual growth rule. For this step,
sdim uses that exact batch for all five repeats. These are detector and
observable outputs, not raw measurements. `frame` is `sample_detectors` with
`bit_packed=True`; `via_dem` adds `method="dem"` and uses a different random
stream. Both compare with the competitor's circuit sampler. `DEM` is the
compiled model sampler's `sample(bit_packed=True)` against its counterpart.
Times are ns/shot; parentheses show sdim / packed competitor. The separate
[summary](compare/results/supplement.json) includes first calls and spreads.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Other | Circuit | Frame shots | Other frame | sdim frame | sdim via_dem | DEM shots | Other DEM | sdim DEM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| stim | rotated d=3 dep | 1048576 | 293.31 | 10.647 (0.0363) | 7.1694 (0.02444) | 1048576 | 332.47 | 7.8977 (0.02375) |
| stim | rotated d=5 dep | 1048576 | 2286.8 | 38.44 (0.01681) | 21.156 (0.009251) | 1048576 | 1975.8 | 32.926 (0.01666) |
| stim | rotated d=7 dep | 697234 | 936.83 | 103.22 (0.1102) | 53.836 (0.05747) | 697234 | 953.34 | 87.045 (0.09131) |
| stim | rotated d=9 dep | 335125 | 2006.1 | 242.25 (0.1208) | 111.74 (0.0557) | 335125 | 2069.3 | 170.86 (0.08257) |
| stim | rotated d=11 dep | 186284 | 3658.6 | 428.61 (0.1172) | 202.79 (0.05543) | 186284 | 3806.3 | 334.04 (0.08776) |
| stim | rotated d=13 dep | 114082 | 6015.4 | 763.42 (0.1269) | 338.72 (0.05631) | 114082 | 6303.6 | 567.24 (0.08999) |
| stim | rotated d=15 dep | 74877 | 9641 | 1151.5 (0.1194) | 522.79 (0.05423) | 74877 | 9985 | 863.88 (0.08652) |
| stim | rotated d=17 dep | 51771 | 13567 | 1842.3 (0.1358) | 773.76 (0.05703) | 51771 | 14312 | 1259.4 (0.088) |
| stim | rotated d=21 dep | 27728 | 26156 | 3352.2 (0.1282) | 1518 (0.05804) | 27728 | 28052 | 2332.6 (0.08315) |
| stim | unrotated d=3 dep | 1048576 | 593.36 | 14.017 (0.02362) | 9.7436 (0.01642) | 1048576 | 536.44 | 11.261 (0.02099) |
| stim | unrotated d=5 dep | 1048576 | 3497.4 | 68.115 (0.01948) | 33.647 (0.009621) | 1048576 | 3520.3 | 50.931 (0.01447) |
| stim | unrotated d=7 dep | 398863 | 1644.3 | 196.11 (0.1193) | 90.812 (0.05523) | 398863 | 1692.3 | 137.5 (0.08125) |
| stim | unrotated d=9 dep | 186284 | 3625.9 | 469.27 (0.1294) | 199.85 (0.05512) | 186284 | 3777.5 | 329.61 (0.08726) |
| stim | unrotated d=11 dep | 101641 | 6702.7 | 837.43 (0.1249) | 372.81 (0.05562) | 101641 | 7016.3 | 617.73 (0.08804) |
| stim | unrotated d=13 dep | 61440 | 11838 | 1520 (0.1284) | 628.46 (0.05309) | 61440 | 12470 | 1009.6 (0.08096) |
| stim | unrotated d=15 dep | 39939 | 17697 | 2254.3 (0.1274) | 1002.3 (0.05663) | 39939 | 18865 | 1553 (0.08232) |
| stim | unrotated d=17 dep | 27410 | 26245 | 3287 (0.1252) | 1496.5 (0.05702) | 27410 | 28036 | 2299.4 (0.08202) |
| stim | repetition d=3 dep | 1048576 | 35.615 | 5.5099 (0.1547) | 4.4279 (0.1243) | 1048576 | 31.113 | 3.176 (0.1021) |
| stim | repetition d=5 dep | 1048576 | 261.3 | 6.4891 (0.02483) | 4.7262 (0.01809) | 1048576 | 325.58 | 5.8232 (0.01789) |
| stim | repetition d=9 dep | 1048576 | 1260.8 | 16.053 (0.01273) | 7.4595 (0.005916) | 1048576 | 1224.9 | 14.243 (0.01163) |
| stim | repetition d=17 dep | 928842 | 771.82 | 53.221 (0.06896) | 19.639 (0.02544) | 928842 | 727.73 | 43.404 (0.05964) |
| stim | repetition d=33 dep | 246497 | 2841.5 | 177.13 (0.06234) | 65.948 (0.02321) | 246497 | 2700.1 | 155.27 (0.0575) |
| stim | repetition d=65 dep | 63535 | 11061 | 748.11 (0.06763) | 252.8 (0.02285) | 63535 | 10558 | 596.85 (0.05653) |
| stim | repetition d=101 dep | 26314 | 27725 | 1938.1 (0.0699) | 733.53 (0.02646) | 26314 | 26433 | 1484.5 (0.05616) |
| xtim | rotated d=3 biased | 1048576 | 21.106 | 13.905 (0.6588) | 7.202 (0.3412) | 1048576 | 6.9173 | 20.256 (2.928) |
| xtim | rotated d=5 biased | 1048576 | 51.695 | 51.745 (1.001) | 17.641 (0.3413) | 1048576 | 20.333 | 74.853 (3.681) |
| xtim | rotated d=7 biased | 697234 | 122.25 | 144.44 (1.181) | 41.01 (0.3355) | 697234 | 52.7 | 195.84 (3.716) |
| xtim | rotated d=9 biased | 335125 | 256.31 | 320.68 (1.251) | 82.367 (0.3214) | 335125 | 110.78 | 377.71 (3.409) |
| xtim | rotated d=11 biased | 186284 | 471.58 | 599.84 (1.272) | 153.68 (0.3259) | 186284 | 208.22 | 585.49 (2.812) |
| xtim | rotated d=13 biased | 114082 | 774.78 | 1066.2 (1.376) | 259.16 (0.3345) | 114082 | 357.72 | 833.48 (2.33) |
| xtim | rotated d=15 biased | 74877 | 1220.3 | 1609.3 (1.319) | 403.9 (0.331) | 74877 | 580.82 | 1161.6 (2) |
| xtim | rotated d=17 biased | 51771 | 1772.1 | 2638.7 (1.489) | 609.29 (0.3438) | 51771 | 855.88 | 1586.9 (1.854) |
| xtim | rotated d=19 biased | 37277 | 2617.8 | 3642.9 (1.392) | 886.64 (0.3387) | 37277 | 1205.4 | 2123.8 (1.762) |
| xtim | unrotated d=3 biased | 1048576 | 25.559 | 19.31 (0.7555) | 9.1843 (0.3593) | 1048576 | 8.344 | 30.698 (3.679) |
| xtim | unrotated d=5 biased | 1048576 | 78.245 | 87.38 (1.117) | 27.487 (0.3513) | 1048576 | 33.782 | 130.68 (3.868) |
| xtim | unrotated d=7 biased | 398863 | 215.4 | 265.09 (1.231) | 68.59 (0.3184) | 398863 | 91.763 | 326.6 (3.559) |
| xtim | unrotated d=9 biased | 186284 | 468.69 | 661.04 (1.41) | 151.6 (0.3234) | 186284 | 205.3 | 596.09 (2.904) |
| xtim | unrotated d=11 biased | 101641 | 869.21 | 1191.8 (1.371) | 291 (0.3348) | 101641 | 404.78 | 928.3 (2.293) |
| xtim | unrotated d=13 biased | 61440 | 1476.5 | 2145.7 (1.453) | 503.09 (0.3407) | 61440 | 706.01 | 1387.1 (1.965) |
| xtim | repetition d=3 biased | 1048576 | 15.17 | 5.7336 (0.378) | 3.9446 (0.26) | 1048576 | 5.1054 | 2.72 (0.5328) |
| xtim | repetition d=9 biased | 1048576 | 20.569 | 19.734 (0.9594) | 5.5407 (0.2694) | 1048576 | 6.5829 | 8.2126 (1.248) |
| xtim | repetition d=27 biased | 368224 | 63.359 | 159.05 (2.51) | 26.925 (0.425) | 368224 | 31.605 | 76.705 (2.427) |
| xtim | repetition d=81 biased | 40913 | 417.16 | 1670.9 (4.005) | 258.32 (0.6192) | 40913 | 295.39 | 599.86 (2.031) |
| xtim | rotated d=3 dep | 1048576 | 19.034 | 10.64 (0.559) | 7.1695 (0.3767) | 1048576 | 6.7528 | 7.8766 (1.166) |
| xtim | rotated d=5 dep | 1048576 | 41.067 | 38.382 (0.9346) | 21.129 (0.5145) | 1048576 | 17.661 | 32.834 (1.859) |
| xtim | rotated d=7 dep | 697234 | 91.443 | 103.6 (1.133) | 54.099 (0.5916) | 697234 | 42.507 | 87.413 (2.056) |
| xtim | rotated d=9 dep | 335125 | 186.44 | 239.08 (1.282) | 113.44 (0.6084) | 335125 | 94.809 | 170.73 (1.801) |
| xtim | rotated d=11 dep | 186284 | 346.12 | 424.37 (1.226) | 203.29 (0.5873) | 186284 | 180.62 | 334.1 (1.85) |
| xtim | rotated d=13 dep | 114082 | 577.55 | 774.96 (1.342) | 338.5 (0.5861) | 114082 | 310.19 | 568.48 (1.833) |
| xtim | rotated d=15 dep | 74877 | 892.55 | 1147.6 (1.286) | 523.03 (0.586) | 74877 | 476.44 | 863.43 (1.812) |
| xtim | rotated d=17 dep | 51771 | 1301.5 | 1832.8 (1.408) | 770.12 (0.5917) | 51771 | 724.11 | 1249.6 (1.726) |
| xtim | rotated d=19 dep | 37277 | 1896.3 | 2458.4 (1.296) | 1097.1 (0.5786) | 37277 | 1030.9 | 1736 (1.684) |
| xtim | unrotated d=3 dep | 1048576 | 21.398 | 14.073 (0.6577) | 9.762 (0.4562) | 1048576 | 8.1549 | 11.306 (1.386) |
| xtim | unrotated d=5 dep | 1048576 | 58.654 | 68.383 (1.166) | 33.729 (0.5751) | 1048576 | 27.434 | 50.878 (1.855) |
| xtim | unrotated d=7 dep | 398863 | 157.53 | 195.48 (1.241) | 91.458 (0.5806) | 398863 | 77.748 | 138.29 (1.779) |
| xtim | unrotated d=9 dep | 186284 | 351.96 | 466.87 (1.326) | 199.33 (0.5663) | 186284 | 177.54 | 329.44 (1.856) |
| xtim | unrotated d=11 dep | 101641 | 639.9 | 836.81 (1.308) | 371.27 (0.5802) | 101641 | 340.59 | 617.64 (1.813) |
| xtim | unrotated d=13 dep | 61440 | 1058.2 | 1523.9 (1.44) | 633.15 (0.5983) | 61440 | 597 | 1005 (1.683) |
| xtim | repetition d=3 dep | 1048576 | 15.489 | 5.2948 (0.3418) | 4.4121 (0.2849) | 1048576 | 5.3347 | 3.1721 (0.5946) |
| xtim | repetition d=9 dep | 1048576 | 24.824 | 15.996 (0.6444) | 7.4217 (0.299) | 1048576 | 8.578 | 14.269 (1.663) |
| xtim | repetition d=27 dep | 368224 | 98.779 | 117.51 (1.19) | 45.376 (0.4594) | 368224 | 49.783 | 103.23 (2.074) |
| xtim | repetition d=81 dep | 40913 | 789.48 | 1170.3 (1.482) | 408.3 (0.5172) | 40913 | 453.39 | 919.86 (2.029) |

## Correctness at a glance

The statistics checks are two-proportion z-tests of sdim against the other tool on:
- every detector's and observable's non-zero rate,
- every pair's joint non-zero rate,
- at 2 < q <= 16, every non-zero value of every detector,
- at q > 2, the joint values of every pair: the rate of D_i + c D_j != 0 (mod q), for every c in
  1..q-1 at q <= 16 and for c = 1, -1 and 2 at larger q. These catch a sign or joint-value error
  that leaves every rate and every joint non-zero rate unchanged, such as negating every other
  detector (`compare/test_compare.py` checks that this case fails).

Columns and pairs that are zero on both sides are not tested. Each comparison uses a Bonferroni
threshold at a family-wise level of 1e-3 over all its tests. The columns are:
- `resolution`: the standard error of the difference between two rates, at the median rate of
  the tested columns.
- `detectable`: `(threshold + 1.96) x resolution`, the difference in a rate near that median that
  its own test detects with probability about 97.5%. A difference of `threshold x resolution`
  is detected only about half the time.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Check | Circuits | Verdict | Shots each side | Error bars |
|---|---|---|---|---|
| sdim circuit sampler vs sdim DEM sampler (suite `sdim`) | 54 circuits: repetition, rotated, unrotated at d = 3; q = 2, 3, 5, 7, 65537, 2147483629; noise dep, biased, dep1; p = 0.01 | 54 of 54 agree over 75,978 tests; largest \|z\| / threshold 0.87 (see below) | 10^6 | resolution 2.9e-4 to 5.9e-4 (detectable 1.8e-3 to 4.1e-3) |
| The same, rerun of the closest circuit (repetition d = 3, q = 2, biased) with 11 seeds | 1 circuit | 11 of 11 agree; largest \|z\| / threshold 0.75 | 4 x 10^6 | resolution 1.4e-4 (detectable 8.9e-4) |
| sdim vs stim, statistics (3 pairs: frame/frame, DEM/DEM, sdim DEM/stim frame) | 18 circuits: 3 codes x 3 noises at d = 3 and 5, p = 0.01 | 54 of 54 agree; largest \|z\| 4.74 over 261,720 tests (global threshold 5.89) | 10^7 at d = 3, 10^6 at d = 5 | d = 3: resolution 0.9e-4 to 1.6e-4 (detectable 5.6e-4 to 1.1e-3); d = 5: 3.0e-4 to 5.5e-4 (detectable 2.0e-3 to 4.0e-3) |
| sdim DEM vs stim DEM, mechanism by mechanism | the same 18 circuits | 18 of 18 identical symptom sets | - | probabilities differ by at most 4.5e-16 absolute, 6.7e-14 relative |
| Logical error rate, both tools' shots decoded by PyMatching 2.4.0 on stim's decomposed DEM | 6 circuits (3 codes at d = 3 and 5) | 6 of 6 agree (\|z\| <= 2.62, threshold 3.76) | 10^6 | Wilson 95% half-widths 0.7e-4 to 3.0e-4 on rates 0.0014 to 0.024 |
| sdim vs xtim, statistics (4 pairs: xtim twirl vs sdim frame, xtim twirl vs sdim DEM, DEM vs DEM, xtim twirl vs xtim DEM) | 12 circuits: 3 codes x noise dep and biased at d = 3 and 5, p = 0.01 | 48 of 48 agree; largest \|z\| 4.79 over 232,640 tests (global threshold 5.87) | 10^6 | resolution 2.9e-4 to 4.9e-4 (detectable 1.8e-3 to 3.6e-3) |
| sdim DEM vs xtim DEM, mechanism by mechanism | the same 12 circuits | 12 of 12 identical symptom sets | - | at most 1.2e-16 absolute, 1.3e-15 relative |
| sdim vs QuickQudits, detector and measurement statistics | repetition, rotated, unrotated at d = 3 and 5; q = 3, 5, 7, 257 and 1031; noise dep1 and biased | 52 of 52 noisy comparisons agree over 592,512 tests; largest \|z\| / threshold 0.86 | 3 x 10^5 at q = 3 (10^5 at d = 5); 10^5 otherwise | resolution 1.4e-4 to 2.1e-3 (detectable 1.0e-3 to 1.6e-2) |
| Noiseless determinism, sdim and QuickQudits | every noiseless tableau run of the suite (3 codes, d = 3 to 25, q = 3 to 2147483629) and frame-sampler batches at q = 3, 65537, 1000003, 2147483629 | 104 of 104 all zero, 52 per tool (and the 26 noiseless statistics comparisons agree) | 1 shot per tableau run, 2 x 10^4 frame shots | exact |
| Translation of the circuit into QuickQudits, op by op | 49 builds | 49 of 49 equal (gates, qudits, noise tables) | - | exact |

**Self-check.** The suite also reruns the closest case from the original study
(repetition d = 3, q = 2, biased) with eleven seeds. All eleven passed; this is
not a selection based on this run's statistics.

**Where fewer than 10^7 shots were used.** The target was 10^7 shots per tool for the stim
marginals and correlations. This was reached at d = 3 for all 9 stim circuits. At d = 5, and for
xtim and QuickQudits, the shots were cut to what fits in minutes on this machine. At 10^6 shots
the resolution is about 3e-4 to 5.5e-4, so one test detects a difference in a detector rate of
about 2e-3 to 4e-3 with probability about 97.5%.

**What the stim logical error rate check found.** The verdict decodes both tools' shots with
PyMatching on stim's decomposed DEM. All six agree, and the closest is rotated d = 3 with
z = +2.62 against a threshold of 3.76. sdim's shots are also decoded by shepherd's decoder, which
decomposes sdim's hyperedges itself; against stim this gives z from -1.94 to +3.14. On the same
sdim shots, McNemar's test of the two decoders shows that shepherd's decoder fails less often on
the unrotated and repetition codes at d = 3 (z = -10.9 and -12.7; 693 against 1164 and 151
against 467 shots where only one decoder fails), and a little more often on the rotated code
(z = +1.6 at d = 3, +2.6 at d = 5). These differences come from the decoders' matching graphs,
not from the samplers.

## Method

### Circuits

There is one tool-neutral description of each circuit: `benchmarks/compare/circuits.py`. Every
tool's circuit is written from it, so all tools run the same gates in the same order. The circuits
are:

- **Repetition code** memory, checks Z_i Z_{i+1}^-1.
- **Rotated surface code** memory, Z basis: d x d data qudits, d x d - 1 checks.
- **Unrotated surface code** memory, Z basis: d x d + (d - 1) x (d - 1) data qudits.

The surface codes' CX orders keep the circuit distance at d. Each memory runs d rounds, and each
round measures every check into an ancilla (SUM gates, and H / H_INV around the X checks). The
detectors are:
- the Z checks of round 0,
- the change of every check between consecutive rounds,
- the Z checks recomputed from the final data measurement, against their last outcome.

The one observable is the logical Z.

At q > 2 the X checks carry coefficients +1 and -1, arranged so that every overlap with a Z check
sums to 0 mod q, so the checks commute at every q. At q = 2 these are the usual circuits. The
tests in `compare/test_compare.py` need no external tool. They check:
- that the checks and the logical Z commute at q = 2, 3, 5, 7 and 65537 (d = 2 to 5),
- the detector counts and records,
- noiseless determinism in sdim at q = 2, 3, 5 and 65537,
- the sdim writer op by op, and the stim text.

When the harness was written, two more properties were checked once with stim: the circuit
distance is d at q = 2 (`shortest_graphlike_error`, d = 2 to 5), and the qubit and detector
counts equal those of `stim.Circuit.generated`.

The noise models are:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Noise | Where it goes |
|---|---|
| `dep` | stim's generated-circuit noise: DEP1(p) on the data at the start of each round and after every H, DEP2(p) after every CX, X error p after every reset and before every measurement |
| `dep1` | the same with DEP1(p) on each qudit of a two-qudit gate instead of DEP2 (QuickQudits has no two-qudit noise) |
| `biased` | `dep` (or `dep1`) with every DEP1(p) replaced by a Pauli channel with p_Z = p eta / (1 + eta), p_X = p_Y = p / (2 (1 + eta)), eta = 10. At q > 2, p_X is spread over the X^a, p_Y over the X^a Z^b with a, b non-zero, and p_Z over the Z^b |

`fresh_ancillas=True` gives every round its own ancillas, each reset right before its first use.
The QuickQudits comparison needs this form, because QuickQudits has no reset. See its section
below for the details.

### Steps

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Step | What is timed |
|---|---|
| `build` | IR to the tool's circuit object (per call) |
| `dem` | detector error model from the circuit (per call) |
| `frame_compile` | circuit sampler set-up; its first call holds any compile or JIT (per call) |
| `frame_sample` | detector and observable samples from the circuit sampler (per shot) |
| `measure_sample` | measurement samples from the circuit sampler (per shot) |
| `tableau_run` | one full tableau simulation (QuickQudits suite; per call) |
| `dem_compile` | DEM sampler set-up (per call) |
| `dem_sample` | detector and observable samples from the DEM sampler (per shot) |
| `decoder_compile` | decoder built from the DEM (per call) |
| `decode` | decoding sampled detectors (per shot) |

Each suite section says which call of each tool implements each step.

### Fair-comparison rules

- **One thread per tool.** The runner sets `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`,
  `RAYON_NUM_THREADS` and the other usual thread variables to 1, and xtim's samplers are called
  with `threads=1`.
- **Separate processes and environments.** Each tool runs in its own Python environment, through
  an adapter process that the runner drives over a JSON protocol on its standard input and
  output. No tool is patched, and none of their code is copied into this repository.
- **Compile and JIT time are reported apart.** The first call of each step in a warm process is timed and reported
  in the "first call" tables.
- **Median and spread.** A cell is the median of 5 timed calls after one untimed warm-up, with
  the minimum and maximum in parentheses.
- **Per-shot batches.** Per-shot steps grow the batch until one call takes about 1 s and holds at
  least 4096 shots. A fixed cost per call is therefore spread over many shots, as in real use;
  sdim's frame sampler can defer reference work on cache hits. A batch holds at most 2^20 shots and at
  most 2^28 values: the shot limit is lowered to 2^28 over the circuit's widest record
  (measurements, or detectors plus observables), the same for every tool, so that a fast sampler
  on a large circuit does not hit the memory limit.
- **Limits per cell.** Each cell has a timeout of 600 s and a memory limit of 2048 MB per
  adapter. The runner checks both every 0.5 s, kills an adapter that goes past either limit and
  restarts it for the next step.
- **Everything is a table entry.** A cell that does not produce a number shows a status, and the
  reason is listed under its table:
  - `not supported`: the tool has no equivalent of the step, or cannot express the circuit.
  - `refused`: the tool raised for one of its documented limits.
  - `memory`: the adapter went past the memory limit, or the cell was not attempted because a
    pre-check estimated more memory than the machine has (QuickQudits' noisy cells at
    q >= 65537: over 550 GB).
  - `error`, `timeout`, `crashed`.
  - `blocked`: an earlier step it needs failed.
  - `unavailable`: the tool's environment is missing.
- **Sweeps.** The suites sweep in d, and in q where a tool accepts q > 2, including q = 65537,
  1000003 and 2147483629.
- **Fitted exponents.** These are least-squares slopes of log time against log d (or log q) over
  the sizes that ran.

### Machine

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| | |
|---|---|
| CPU | Perlmutter nid004963, two AMD EPYC 7763 sockets, 128 physical cores / 256 logical CPUs |
| Memory | 515140 MB as reported by the runner |
| OS / Python | Linux x86_64, Python 3.12.12 |
| Threads | 1 per tool, CPU 0, exclusive allocation |
| Load | 1-minute average 1.0-1.2 at suite boundaries; no competing job before or after either run |
| Full run (UTC) | 2026-12-15T08:33:12 to 2026-12-15T09:37:19 |

### Versions

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Tool | Version | Environment |
|---|---|---|
| sdim | 1.4.0, native b12m wheel (see "Which code" below) | `/tmp/sdim-bench-wp76/b12m`: numpy 2.5.5, numba 0.68.1, pymatching 2.4.0 (for shepherd's decoder) |
| stim | 1.16.0 from PyPI; the wheel loads `stim._stim_sse2` on this CPU | `/tmp/sdim-bench/venv-stim`: pymatching 2.4.0, numpy 2.5.5 |
| xtim | 4.4.0 (engine `xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`, which the summaries record as `xtim_commit` (PyPI has 4.3.0 only), MIT licence | `/tmp/sdim-bench/venv-xtim`: numpy 2.5.5 |
| QuickQudits | 1.0.1, installed from commit `20094b0bb533ca8a32b0199ca92ac95e31a46415`, which the summaries record as `quickqudits_commit`, with the `numba` and `plot` extras (arXiv 2603.23641), Apache-2.0 licence | `/tmp/sdim-bench/venv-qq`: numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2, sympy 1.14.0 |

`compare/README.md` gives the install commands of each environment. The paths are this machine's;
the runner takes each tool's Python from `--python TOOL=PATH` or `COMPARE_PYTHON_<TOOL>`.

### Which code

Shepherd and the installed native wheel are from b12m
(commit `021b640fa28e2e01efe05bb4f49e702e98f7b6d4`, wheel SHA-256
`890d4aa6d6fe3908a2847fe4bd38b52007673712b11cb24a17af88cb7d20c250`).
The comparison harness was taken from `e1b0c3fea40290609d6e71281fef55c7122e3bbb`, not the wheel snapshot.
The MSVC guard in b12m does not change the Linux x86-64 extension: its SHA-256 in both
`5356780` and `021b640` is `b77c0f46e1dfdd47516d72d0966fbd8a67f6d43fa38ba78614fe6a5e018aeb8e`.
The wheel hashes differ. The table captions identify the process holding `/tmp/sdim-bench.lock`.
The verified source archive has no Git metadata and the adapter falls back to the
project version. The summaries supply the wheel label and commit from the distribution
manifest in place of the fallback "(checkout)" and empty commit. No timing, verdict
or record was edited. No cell errored or timed out.

## Deviations and limits

- **One machine.** Ratios near one can change sign on repeat runs. First calls are
  individual observations, not five-call medians. JIT and filesystem caches can persist
  between processes.

- **Fewer than 10^7 shots** outside stim at d = 3. See "Correctness at a glance" for the
  resolution reached.
- **The QuickQudits circuits differ from the stim and xtim ones.** QuickQudits has no reset and no
  two-qudit noise, so its comparison runs the `fresh_ancillas=True` circuits with noise `dep1`,
  `biased` and none. Its noisy cells at q >= 65537 have the status `memory`. They are not
  attempted: a pre-check estimates its dense q^2 noise tables at 550 GB or more, and the reason
  gives the size. It has no DEM, detectors or decoder, so its detector values are computed from
  its records with NumPy inside the timed call.
- **No op-by-op check for xtim.** xtim does not expose its parsed instructions, so its translation
  is checked by its qubit, measurement and detector counts and by the statistics. stim (from the
  instruction list) and QuickQudits (from its circuit object) are checked op by op.
- **Two decoders in the stim logical error rate check.** sdim's shots are decoded twice, both
  times with PyMatching 2.4.0:
  - by shepherd's decoder, built from sdim's undecomposed DEM: shepherd decomposes the
    hyperedges itself and, at q = 2, calls PyMatching's `decode_batch` on the whole block;
  - by `pymatching.Matching.from_detector_error_model` on stim's decomposed DEM, with
    `decode_batch`. This is the decoder stim's shots get.

  The verdict uses the second, so it compares the two samplers under one decoder. The table
  gives both rates. The `decode` timing rows time shepherd's decoder, wrapper included, against
  stim's PyMatching call. Making shepherd's matching graph the same as stim's decomposition is
  out of scope here.
- **Output formats differ.** stim's and xtim's samplers return bit-packed bytes, and sdim's return
  one byte per value by default. The packed supplement compares like formats. The stim tables also time stim's unpacked form and compare sdim with the
  faster of the two. The xtim tables add `numpy.unpackbits` in their own column.
- **T gates are not timed.** xtim runs T gates on qubits and sdim runs them at odd prime q, so no
  circuit runs in both. The xtim section compares what each supports and how each builds its
  extended DEM, from their documentation and code.

## Open points

The frame setup comparisons include one shot. In particular, sdim's reference
sample is work that Stim's detector sampler does not require. The sampling tables
also include the cost of producing each API's output format. They do not isolate
the cost of each kernel or predict performance with different shot counts.

## Results by suite

`benchmarks/compare/run.py` writes the four sections below from the summaries in
[`compare/results/`](compare/results/), one `<suite>.json` per suite. A summary holds the run's
header (machine, load average, threads, timeout, tool versions and commits, sdim commit,
whether the timings are provisional), the suite's analysis (every verdict, rate and z value) and
one row per cell (status, median, minimum, maximum, first call, seed, repeats, batch target).
The plots are there too. A run's raw data (every timed repeat, the per-detector statistics and
the DEM lines) is not kept: the runner writes it to `compare/results/raw/`, which git ignores.
`run.py --report-only` remakes these sections, and a `.md` and `.csv` file per suite, from the
summaries alone.

## sdim: circuit sampler against DEM sampler

Every other comparison relies on sdim's two samplers agreeing, so this suite checks them against
each other on the same statistics, at q = 2 to 2147483629.

<!-- BEGIN suite:sdim -->
Run 2026-12-15T08:33:12 to 2026-12-15T08:36:22: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.1/1.1/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. sdim from commit 021b640fa28e.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 021b640fa28e2e01efe05bb4f49e702e98f7b6d4

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < q <= 16 every non-zero value of every column, and for q > 2 the joint values: the rate of D_i + c D_j != 0 (mod q) for every pair that is non-zero together on either side, with every c in 1..q-1 at q <= 16 and c = 1, -1, 2 at larger q. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-dep-p0.01 | agree | 45 | 2.32 | 4.24 | 1.00 | 1,000,000 | 0.0652 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | agree | 45 | 2.18 | 4.24 | 1.23 | 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep1-p0.01 | agree | 45 | 2.95 | 4.24 | 1.24 | 1,000,000 | 0.0687 | 3.6e-04 | 2.2e-03 |
| repetition-L3-r3-d3-dep-p0.01 | agree | 135 | 2.57 | 4.48 | 0.89 | 1,000,000 | 0.0715 | 3.6e-04 | 2.3e-03 |
| repetition-L3-r3-d3-biased10-p0.01 | agree | 135 | 2.97 | 4.48 | 1.48 | 1,000,000 | 0.0436 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d3-dep1-p0.01 | agree | 135 | 2.39 | 4.48 | 0.66 | 1,000,000 | 0.0738 | 3.7e-04 | 2.4e-03 |
| repetition-L3-r3-d5-dep-p0.01 | agree | 225 | 3.50 | 4.59 | 1.37 | 1,000,000 | 0.0772 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d5-biased10-p0.01 | agree | 225 | 2.46 | 4.59 | 1.02 | 1,000,000 | 0.0439 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d5-dep1-p0.01 | agree | 225 | 2.33 | 4.59 | 0.74 | 1,000,000 | 0.0781 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-dep-p0.01 | agree | 315 | 2.54 | 4.66 | 0.78 | 1,000,000 | 0.0800 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-biased10-p0.01 | agree | 315 | 2.90 | 4.66 | 2.02 | 1,000,000 | 0.0438 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d7-dep1-p0.01 | agree | 315 | 2.54 | 4.66 | 0.60 | 1,000,000 | 0.0802 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d65537-dep-p0.01 | agree | 153 | 1.77 | 4.51 | 0.50 | 1,000,000 | 0.0865 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d65537-biased10-p0.01 | agree | 153 | 2.31 | 4.51 | 1.27 | 1,000,000 | 0.0441 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d65537-dep1-p0.01 | agree | 153 | 1.84 | 4.51 | 0.68 | 1,000,000 | 0.0867 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-dep-p0.01 | agree | 153 | 1.92 | 4.51 | 0.54 | 1,000,000 | 0.0865 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-biased10-p0.01 | agree | 153 | 2.56 | 4.51 | 1.33 | 1,000,000 | 0.0441 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d2147483629-dep1-p0.01 | agree | 153 | 1.87 | 4.51 | 0.63 | 1,000,000 | 0.0867 | 4.0e-04 | 2.6e-03 |
| rotated-L3-r3-d2-dep-p0.01 | agree | 325 | 2.69 | 4.67 | 0.93 | 1,000,000 | 0.1097 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | agree | 325 | 3.18 | 4.67 | 0.90 | 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep1-p0.01 | agree | 325 | 2.96 | 4.67 | 0.92 | 1,000,000 | 0.1330 | 4.8e-04 | 3.2e-03 |
| rotated-L3-r3-d3-dep-p0.01 | agree | 975 | 4.04 | 4.89 | 0.92 | 1,000,000 | 0.1260 | 4.7e-04 | 3.2e-03 |
| rotated-L3-r3-d3-biased10-p0.01 | agree | 975 | 3.26 | 4.89 | 1.00 | 1,000,000 | 0.0677 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d3-dep1-p0.01 | agree | 975 | 3.20 | 4.89 | 0.61 | 1,000,000 | 0.1487 | 5.0e-04 | 3.4e-03 |
| rotated-L3-r3-d5-dep-p0.01 | agree | 1,625 | 3.75 | 4.99 | 1.29 | 1,000,000 | 0.1410 | 4.9e-04 | 3.4e-03 |
| rotated-L3-r3-d5-biased10-p0.01 | agree | 1,625 | 3.29 | 4.99 | 0.85 | 1,000,000 | 0.0681 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d5-dep1-p0.01 | agree | 1,625 | 3.02 | 4.99 | 0.87 | 1,000,000 | 0.1632 | 5.2e-04 | 3.6e-03 |
| rotated-L3-r3-d7-dep-p0.01 | agree | 2,275 | 3.57 | 5.05 | 1.34 | 1,000,000 | 0.1474 | 5.0e-04 | 3.5e-03 |
| rotated-L3-r3-d7-biased10-p0.01 | agree | 2,275 | 2.75 | 5.05 | 0.82 | 1,000,000 | 0.0683 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d7-dep1-p0.01 | agree | 2,275 | 3.61 | 5.05 | 0.85 | 1,000,000 | 0.1703 | 5.3e-04 | 3.7e-03 |
| rotated-L3-r3-d65537-dep-p0.01 | agree | 1,225 | 2.95 | 4.93 | 0.93 | 1,000,000 | 0.1653 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d65537-biased10-p0.01 | agree | 1,225 | 2.80 | 4.93 | 0.81 | 1,000,000 | 0.0688 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d65537-dep1-p0.01 | agree | 1,225 | 2.85 | 4.93 | 0.75 | 1,000,000 | 0.1903 | 5.6e-04 | 3.8e-03 |
| rotated-L3-r3-d2147483629-dep-p0.01 | agree | 1,225 | 3.82 | 4.93 | 1.57 | 1,000,000 | 0.1657 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d2147483629-biased10-p0.01 | agree | 1,225 | 2.59 | 4.93 | 0.61 | 1,000,000 | 0.0686 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d2147483629-dep1-p0.01 | agree | 1,225 | 2.88 | 4.93 | 0.93 | 1,000,000 | 0.1900 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | agree | 703 | 4.19 | 4.82 | 1.25 | 1,000,000 | 0.1188 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | agree | 703 | 3.80 | 4.82 | 1.07 | 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep1-p0.01 | agree | 703 | 3.36 | 4.82 | 0.97 | 1,000,000 | 0.1520 | 5.1e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-dep-p0.01 | agree | 2,109 | 2.97 | 5.04 | 0.84 | 1,000,000 | 0.1357 | 4.8e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-biased10-p0.01 | agree | 2,109 | 3.27 | 5.04 | 1.10 | 1,000,000 | 0.0660 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d3-dep1-p0.01 | agree | 2,109 | 3.46 | 5.04 | 1.05 | 1,000,000 | 0.1718 | 5.3e-04 | 3.7e-03 |
| unrotated-L3-r3-d5-dep-p0.01 | agree | 3,515 | 3.34 | 5.13 | 0.86 | 1,000,000 | 0.1535 | 5.1e-04 | 3.6e-03 |
| unrotated-L3-r3-d5-biased10-p0.01 | agree | 3,515 | 3.46 | 5.13 | 1.11 | 1,000,000 | 0.0663 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d5-dep1-p0.01 | agree | 3,515 | 3.49 | 5.13 | 0.74 | 1,000,000 | 0.1894 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d7-dep-p0.01 | agree | 4,921 | 3.86 | 5.20 | 1.61 | 1,000,000 | 0.1609 | 5.2e-04 | 3.7e-03 |
| unrotated-L3-r3-d7-biased10-p0.01 | agree | 4,921 | 4.07 | 5.20 | 0.78 | 1,000,000 | 0.0665 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d7-dep1-p0.01 | agree | 4,921 | 3.16 | 5.20 | 1.09 | 1,000,000 | 0.1976 | 5.6e-04 | 4.0e-03 |
| unrotated-L3-r3-d65537-dep-p0.01 | agree | 2,701 | 3.26 | 5.08 | 1.71 | 1,000,000 | 0.1828 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d65537-biased10-p0.01 | agree | 2,701 | 3.29 | 5.08 | 0.89 | 1,000,000 | 0.0668 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d65537-dep1-p0.01 | agree | 2,701 | 3.91 | 5.08 | 0.87 | 1,000,000 | 0.2220 | 5.9e-04 | 4.1e-03 |
| unrotated-L3-r3-d2147483629-dep-p0.01 | agree | 2,701 | 3.44 | 5.08 | 1.70 | 1,000,000 | 0.1829 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d2147483629-biased10-p0.01 | agree | 2,701 | 3.66 | 5.08 | 1.00 | 1,000,000 | 0.0669 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d2147483629-dep1-p0.01 | agree | 2,701 | 3.94 | 5.08 | 0.86 | 1,000,000 | 0.2220 | 5.9e-04 | 4.1e-03 |

The closest comparison of the first full run, repetition-L3-r3-d2-biased10-p0.01, run again with the default seed and 10 other seed(s) at 4,000,000 shots each (the seed is the base seed of both samplers): 11 of 11 agree.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| seed | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| 12345 | agree | 45 | 2.34 | 4.24 | 0.87 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 1 | agree | 45 | 2.37 | 4.24 | 0.81 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 2 | agree | 45 | 2.28 | 4.24 | 1.11 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 3 | agree | 45 | 2.04 | 4.24 | 0.62 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 4 | agree | 45 | 2.17 | 4.24 | 0.88 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 5 | agree | 45 | 2.71 | 4.24 | 1.02 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 6 | agree | 45 | 1.67 | 4.24 | 0.65 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 7 | agree | 45 | 3.18 | 4.24 | 1.14 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 8 | agree | 45 | 2.56 | 4.24 | 1.42 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 9 | agree | 45 | 2.34 | 4.24 | 1.08 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 10 | agree | 45 | 2.34 | 4.24 | 0.87 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
<!-- END suite:sdim -->

## stim at q = 2: sdim against stim

<!-- BEGIN suite:stim -->
Run 2026-12-15T08:36:22 to 2026-12-15T08:56:00: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. sdim from commit 021b640fa28e.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 021b640fa28e2e01efe05bb4f49e702e98f7b6d4
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < q <= 16 every non-zero value of every column, and for q > 2 the joint values: the rate of D_i + c D_j != 0 (mod q) for every pair that is non-zero together on either side, with every c in 1..q-1 at q <= 16 and c = 1, -1, 2 at larger q. Columns and pairs that are zero on both sides are not tested. At q = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated d=3 dep p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.12 (0.96) | 3.02 (0.96) | 3.02 (1.06) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated d=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 2.72 (0.92) | 3.27 (0.90) | 3.42 (1.01) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated d=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.30 (0.83) | 2.79 (0.80) | 2.92 (1.02) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated d=3 dep p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.75 (1.12) | 3.14 (1.01) | 2.82 (0.98) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated d=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.30 (1.02) | 2.90 (0.89) | 2.96 (1.02) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated d=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.19 (0.89) | 2.89 (0.76) | 2.87 (0.91) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition d=3 dep p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.49 (0.75) | 1.42 (0.63) | 2.54 (1.06) | 0.0652 | 1.1e-04 | 6.8e-04 |
| repetition d=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.92 (1.27) | 1.65 (0.57) | 2.47 (1.06) | 0.0688 | 1.1e-04 | 7.0e-04 |
| repetition d=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.30 (0.98) | 1.98 (0.75) | 2.30 (0.79) | 0.0430 | 9.1e-05 | 5.6e-04 |
| rotated d=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.04) | 3.51 (0.98) | 4.09 (0.99) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated d=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.06 (1.12) | 3.57 (1.01) | 4.02 (1.10) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated d=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.03) | 3.90 (0.97) | 3.80 (1.00) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated d=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 3.74 (1.00) | 4.07 (1.04) | 4.09 (1.00) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated d=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.74 (1.02) | 3.82 (1.03) | 3.80 (0.95) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated d=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.36 (1.00) | 3.76 (0.96) | 4.23 (1.00) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition d=5 dep p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.87 (0.86) | 2.77 (0.92) | 3.00 (0.99) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition d=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.73 (0.77) | 2.83 (0.87) | 3.29 (0.83) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition d=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 3.70 (1.24) | 2.67 (0.94) | 3.37 (1.21) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 261,720 tests is 4.74; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated d=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.4e-16 | 6.4e-15 | agree |
| rotated d=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 4.3e-16 | 8.2e-15 | agree |
| rotated d=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated d=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated d=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated d=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition d=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition d=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition d=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated d=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.4e-16 | 6.7e-15 | agree |
| rotated d=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 4.4e-16 | 8.2e-15 | agree |
| rotated d=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated d=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated d=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated d=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition d=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition d=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition d=5 biased eta=10 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |

#### Logical error rate

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when the predicted observable differs from the sampled one. stim's shots: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. sdim's shots: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`), which decomposes sdim's hyperedges into edges itself, so its matching graph is not stim's. Every sdim shot is also decoded by PyMatching built from stim's decomposed model (the file the stim job wrote, `Matching.from_detector_error_model_file`), the same decoder as stim's shots get: `z (same decoder)` compares the samplers alone and gives the verdict. `McNemar z` compares the two decoders on the same sdim shots, (b - c) / sqrt(b + c) over the shots where exactly one of them fails; `z` with shepherd's decoder mixes both differences. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | shots each | stim [95%] | sdim, shepherd's decoder [95%] | z | sdim, stim's graph [95%] | z (same decoder) | sdim shots: only shepherd fails / only stim's graph fails | McNemar z | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated d=3 dep p=0.005 | 1,000,000 | 0.01753 [0.01728, 0.01779] | 0.01812 [0.01786, 0.01838] | +3.14 | 0.01802 [0.01776, 0.01828] | +2.62 | 1,849 / 1,751 | +1.63 | agree |
| unrotated d=3 dep p=0.005 | 1,000,000 | 0.02377 [0.02347, 0.02407] | 0.02347 [0.02318, 0.02377] | -1.38 | 0.02395 [0.02365, 0.02425] | +0.81 | 693 / 1,164 | -10.93 | agree |
| repetition d=3 dep p=0.01 | 1,000,000 | 0.00707 [0.00691, 0.00724] | 0.00685 [0.00669, 0.00701] | -1.94 | 0.00716 [0.00700, 0.00733] | +0.74 | 151 / 467 | -12.71 | agree |
| rotated d=5 dep p=0.005 | 1,000,000 | 0.01414 [0.01391, 0.01437] | 0.01417 [0.01394, 0.01440] | +0.17 | 0.01405 [0.01382, 0.01429] | -0.53 | 1,107 / 990 | +2.55 | agree |
| unrotated d=5 dep p=0.005 | 1,000,000 | 0.01544 [0.01520, 0.01568] | 0.01531 [0.01507, 0.01555] | -0.75 | 0.01544 [0.01520, 0.01568] | +0.01 | 882 / 1,015 | -3.05 | agree |
| repetition d=5 dep p=0.01 | 1,000,000 | 0.00146 [0.00139, 0.00154] | 0.00140 [0.00132, 0.00147] | -1.18 | 0.00143 [0.00135, 0.00150] | -0.60 | 53 / 84 | -2.65 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's default `decode_shots` and its opt-in `fast=True` setting against stim's `decode_batch` on bit-packed shots. The fast decoder may break minimum-weight ties differently; ratios and the summary use the default, not the faster of the two.

Who is faster, by step:

- build: stim faster in 0 of 24 circuits (sdim / stim from 0.452 at unrotated d=11 to 0.907 at repetition d=3); sdim faster at unrotated d=11 (2.21x), rotated d=13 (2.16x), unrotated d=9 (2.16x), rotated d=15 (2.16x), rotated d=11 (2.16x), rotated d=7 (2.12x), unrotated d=15 (2.11x), rotated d=9 (2.09x), unrotated d=7 (2.08x), unrotated d=13 (2.07x), unrotated d=17 (2.07x), rotated d=17 (2.03x), unrotated d=5 (2.03x), rotated d=21 (2.02x), rotated d=5 (1.86x), unrotated d=3 (1.65x), repetition d=101 (1.6x), repetition d=33 (1.59x), repetition d=65 (1.56x), rotated d=3 (1.52x), repetition d=17 (1.47x), repetition d=9 (1.45x), repetition d=5 (1.25x), repetition d=3 (1.1x).
- dem: stim faster in 1 of 24 circuits (sdim / stim from 0.132 at unrotated d=7 to 1.38 at repetition d=3); sdim faster at unrotated d=7 (7.55x), rotated d=9 (6.99x), rotated d=13 (6.92x), rotated d=11 (6.86x), rotated d=7 (6.84x), unrotated d=9 (6.77x), rotated d=15 (6.36x), unrotated d=11 (6.35x), unrotated d=5 (6.21x), rotated d=17 (6.16x), rotated d=21 (6.13x), unrotated d=15 (6.11x), unrotated d=13 (5.98x), unrotated d=17 (5.9x), rotated d=5 (5.17x), repetition d=65 (4.76x), repetition d=33 (4.64x), repetition d=101 (4.36x), unrotated d=3 (3.67x), repetition d=17 (3.61x), rotated d=3 (2.82x), repetition d=9 (2.65x), repetition d=5 (1.46x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 12 at repetition d=101 to 29.7 at rotated d=7).
- frame_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0729 at unrotated d=5 to 0.52 at repetition d=3); sdim faster at unrotated d=5 (13.7x), repetition d=17 (9.96x), rotated d=5 (9.58x), repetition d=33 (9.42x), repetition d=101 (9.4x), repetition d=65 (9.3x), repetition d=9 (9.28x), rotated d=11 (6.34x), rotated d=7 (6.31x), rotated d=15 (6.29x), unrotated d=11 (6.08x), unrotated d=17 (6.05x), unrotated d=7 (6.05x), rotated d=9 (6x), rotated d=13 (5.94x), rotated d=21 (5.91x), unrotated d=13 (5.88x), unrotated d=15 (5.86x), unrotated d=9 (5.79x), rotated d=17 (5.66x), unrotated d=3 (4.49x), repetition d=5 (2.74x), rotated d=3 (2.52x), repetition d=3 (1.92x).
- dem_compile: stim faster in 10 of 24 circuits (sdim / stim from 0.664 at unrotated d=5 to 3.16 at repetition d=9); sdim faster at unrotated d=5 (1.51x), unrotated d=7 (1.45x), rotated d=11 (1.41x), unrotated d=9 (1.41x), rotated d=15 (1.41x), rotated d=13 (1.4x), unrotated d=11 (1.36x), unrotated d=13 (1.35x), rotated d=17 (1.33x), rotated d=9 (1.31x), unrotated d=15 (1.26x), rotated d=7 (1.22x), unrotated d=17 (1.01x), rotated d=21 (1.01x).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.053 at unrotated d=5 to 0.135 at unrotated d=3); sdim faster at unrotated d=5 (18.9x), rotated d=5 (14.1x), repetition d=9 (13.8x), repetition d=101 (10.8x), repetition d=65 (10.5x), repetition d=5 (10.4x), repetition d=33 (10.1x), repetition d=17 (9.98x), repetition d=3 (9.59x), unrotated d=17 (9.51x), unrotated d=13 (9.46x), unrotated d=15 (9.23x), rotated d=21 (9.21x), rotated d=15 (9.12x), rotated d=17 (8.86x), unrotated d=11 (8.73x), unrotated d=9 (8.7x), unrotated d=7 (8.45x), rotated d=13 (8.45x), rotated d=9 (8.34x), rotated d=11 (8.32x), rotated d=3 (8.06x), rotated d=7 (7.79x), unrotated d=3 (7.43x).
- decoder_compile: stim faster in 2 of 24 circuits (sdim / stim from 0.185 at unrotated d=9 to 2.18 at repetition d=3); sdim faster at unrotated d=9 (5.4x), unrotated d=11 (5.38x), unrotated d=13 (5.32x), rotated d=15 (5.29x), rotated d=13 (5.27x), rotated d=11 (5.25x), rotated d=9 (5.13x), rotated d=17 (5.12x), unrotated d=7 (5.09x), unrotated d=15 (5.04x), rotated d=7 (4.72x), unrotated d=5 (4.62x), unrotated d=17 (4.31x), rotated d=21 (4.03x), rotated d=5 (3.8x), unrotated d=3 (2.59x), rotated d=3 (2.13x), repetition d=65 (1.51x), repetition d=33 (1.49x), repetition d=17 (1.39x), repetition d=101 (1.32x), repetition d=9 (1.05x).
- decode: stim faster in 2 of 24 circuits (sdim / stim from 0.375 at repetition d=65 to 1.12 at repetition d=5); sdim faster at repetition d=65 (2.67x), repetition d=101 (2.53x), repetition d=33 (2.49x), unrotated d=5 (2.39x), repetition d=17 (2.31x), rotated d=7 (2.29x), rotated d=9 (2.23x), unrotated d=7 (2.2x), rotated d=5 (2.2x), rotated d=11 (2.18x), repetition d=3 (2.18x), unrotated d=9 (2.17x), repetition d=9 (2.1x), rotated d=13 (1.99x), unrotated d=11 (1.92x), rotated d=15 (1.81x), unrotated d=13 (1.66x), rotated d=17 (1.57x), unrotated d=15 (1.43x), rotated d=21 (1.27x), unrotated d=17 (1.27x), unrotated d=3 (1.07x).

#### build

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated d=3 | 169 us (167 us - 181 us) | 257 us (253 us - 268 us) | 0.659 | 17 us (16.8 us - 17.9 us) |
| rotated d=5 | 494 us (490 us - 590 us) | 920 us (910 us - 1.32 ms) | 0.537 | 57.5 us (57.4 us - 57.9 us) |
| rotated d=7 | 1.13 ms (1.13 ms - 1.24 ms) | 2.4 ms (2.37 ms - 2.41 ms) | 0.472 | 143 us (142 us - 144 us) |
| rotated d=9 | 2.35 ms (2.35 ms - 2.36 ms) | 4.92 ms (4.91 ms - 4.93 ms) | 0.478 | 299 us (298 us - 303 us) |
| rotated d=11 | 4.16 ms (4.16 ms - 4.2 ms) | 8.99 ms (8.91 ms - 9.02 ms) | 0.463 | 538 us (537 us - 543 us) |
| rotated d=13 | 6.89 ms (6.84 ms - 22.9 ms) | 14.9 ms (14.9 ms - 15.3 ms) | 0.462 | 883 us (882 us - 888 us) |
| rotated d=15 | 10.5 ms (10.3 ms - 10.8 ms) | 22.8 ms (22.7 ms - 23.1 ms) | 0.463 | 1.35 ms (1.34 ms - 1.35 ms) |
| rotated d=17 | 16.4 ms (16.1 ms - 16.4 ms) | 33.3 ms (33 ms - 43.8 ms) | 0.492 | 1.96 ms (1.95 ms - 1.96 ms) |
| rotated d=21 | 30.9 ms (30.9 ms - 46.1 ms) | 62.5 ms (62.3 ms - 63.1 ms) | 0.494 | 3.69 ms (3.68 ms - 3.69 ms) |
| unrotated d=3 | 206 us (203 us - 211 us) | 340 us (336 us - 598 us) | 0.607 | 25.1 us (24.6 us - 25.2 us) |
| unrotated d=5 | 713 us (708 us - 825 us) | 1.44 ms (1.43 ms - 1.66 ms) | 0.494 | 90.4 us (89.9 us - 103 us) |
| unrotated d=7 | 1.96 ms (1.96 ms - 1.98 ms) | 4.08 ms (4.06 ms - 4.1 ms) | 0.481 | 248 us (248 us - 289 us) |
| unrotated d=9 | 4.05 ms (4.04 ms - 4.12 ms) | 8.76 ms (8.76 ms - 8.85 ms) | 0.463 | 538 us (538 us - 544 us) |
| unrotated d=11 | 7.5 ms (7.47 ms - 22.7 ms) | 16.6 ms (16.5 ms - 16.6 ms) | 0.452 | 983 us (982 us - 987 us) |
| unrotated d=13 | 13.4 ms (13.3 ms - 13.6 ms) | 27.8 ms (27.8 ms - 27.9 ms) | 0.483 | 1.88 ms (1.87 ms - 1.88 ms) |
| unrotated d=15 | 20.4 ms (20.3 ms - 34.4 ms) | 43 ms (42.9 ms - 53.9 ms) | 0.475 | 2.53 ms (2.53 ms - 2.54 ms) |
| unrotated d=17 | 30.5 ms (30.4 ms - 46.4 ms) | 63 ms (62.9 ms - 63.1 ms) | 0.484 | 3.74 ms (3.73 ms - 3.74 ms) |
| repetition d=3 | 90.9 us (87.6 us - 97.2 us) | 100 us (99.8 us - 104 us) | 0.907 | 7.24 us (7.18 us - 7.42 us) |
| repetition d=5 | 163 us (159 us - 173 us) | 203 us (199 us - 210 us) | 0.801 | 13.4 us (13.3 us - 13.5 us) |
| repetition d=9 | 369 us (367 us - 375 us) | 536 us (524 us - 620 us) | 0.689 | 32.6 us (32.4 us - 32.9 us) |
| repetition d=17 | 1.11 ms (1.11 ms - 1.15 ms) | 1.63 ms (1.6 ms - 1.64 ms) | 0.683 | 96.7 us (96.5 us - 102 us) |
| repetition d=33 | 3.56 ms (3.53 ms - 3.67 ms) | 5.67 ms (5.61 ms - 5.75 ms) | 0.629 | 319 us (319 us - 322 us) |
| repetition d=65 | 13.7 ms (13.6 ms - 13.7 ms) | 21.3 ms (21.3 ms - 32.6 ms) | 0.642 | 1.18 ms (1.18 ms - 1.19 ms) |
| repetition d=101 | 32 ms (31.9 ms - 47.1 ms) | 51.2 ms (51 ms - 51.5 ms) | 0.626 | 3.27 ms (3.26 ms - 3.27 ms) |

#### dem

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated d=3 | 186 us (181 us - 199 us) | 525 us (516 us - 548 us) | 0.355 | 813 us (807 us - 818 us) |
| rotated d=5 | 786 us (769 us - 791 us) | 4.06 ms (4.06 ms - 4.1 ms) | 0.193 | 5.98 ms (5.98 ms - 6.04 ms) |
| rotated d=7 | 2.08 ms (2.07 ms - 2.09 ms) | 14.2 ms (14.2 ms - 14.2 ms) | 0.146 | 19.6 ms (19.5 ms - 19.6 ms) |
| rotated d=9 | 4.88 ms (4.64 ms - 4.89 ms) | 34.1 ms (34.1 ms - 34.5 ms) | 0.143 | 45.8 ms (45.8 ms - 46.7 ms) |
| rotated d=11 | 9.71 ms (9.6 ms - 10.1 ms) | 66.6 ms (65.8 ms - 67.2 ms) | 0.146 | 89.2 ms (89 ms - 89.6 ms) |
| rotated d=13 | 16.8 ms (16.8 ms - 17.3 ms) | 117 ms (116 ms - 118 ms) | 0.144 | 156 ms (156 ms - 157 ms) |
| rotated d=15 | 29.3 ms (28.9 ms - 30.3 ms) | 187 ms (186 ms - 188 ms) | 0.157 | 244 ms (244 ms - 245 ms) |
| rotated d=17 | 45.5 ms (45.4 ms - 46.1 ms) | 280 ms (279 ms - 282 ms) | 0.162 | 372 ms (371 ms - 374 ms) |
| rotated d=21 | 92 ms (91.7 ms - 92.4 ms) | 564 ms (560 ms - 565 ms) | 0.163 | 757 ms (756 ms - 761 ms) |
| unrotated d=3 | 272 us (266 us - 279 us) | 1e+03 us (996 us - 1.01 ms) | 0.272 | 1.53 ms (1.51 ms - 1.58 ms) |
| unrotated d=5 | 1.31 ms (1.29 ms - 1.61 ms) | 8.16 ms (8.13 ms - 8.18 ms) | 0.161 | 11.2 ms (11.2 ms - 11.2 ms) |
| unrotated d=7 | 3.68 ms (3.66 ms - 3.84 ms) | 27.8 ms (27.7 ms - 28 ms) | 0.132 | 37.7 ms (37.7 ms - 37.7 ms) |
| unrotated d=9 | 9.85 ms (9.63 ms - 10.1 ms) | 66.7 ms (66.2 ms - 66.9 ms) | 0.148 | 88.9 ms (88.5 ms - 89.1 ms) |
| unrotated d=11 | 20.5 ms (20.2 ms - 20.7 ms) | 130 ms (130 ms - 130 ms) | 0.158 | 172 ms (172 ms - 172 ms) |
| unrotated d=13 | 37.8 ms (37.4 ms - 38.1 ms) | 226 ms (226 ms - 227 ms) | 0.167 | 305 ms (305 ms - 306 ms) |
| unrotated d=15 | 61.3 ms (60.9 ms - 62 ms) | 375 ms (373 ms - 375 ms) | 0.164 | 494 ms (493 ms - 496 ms) |
| unrotated d=17 | 94 ms (93.4 ms - 94.3 ms) | 554 ms (553 ms - 556 ms) | 0.169 | 768 ms (766 ms - 769 ms) |
| repetition d=3 | 67.8 us (64.1 us - 73.9 us) | 49 us (48.2 us - 52.5 us) | 1.38 | 55.3 us (54.9 us - 59 us) |
| repetition d=5 | 127 us (121 us - 134 us) | 185 us (184 us - 193 us) | 0.687 | 202 us (200 us - 209 us) |
| repetition d=9 | 328 us (326 us - 342 us) | 870 us (867 us - 1 ms) | 0.377 | 905 us (905 us - 911 us) |
| repetition d=17 | 1.07 ms (1.07 ms - 1.09 ms) | 3.87 ms (3.87 ms - 4.32 ms) | 0.277 | 3.98 ms (3.97 ms - 3.98 ms) |
| repetition d=33 | 3.89 ms (3.88 ms - 3.94 ms) | 18.1 ms (18.1 ms - 18.2 ms) | 0.215 | 18.4 ms (18.4 ms - 18.5 ms) |
| repetition d=65 | 17.2 ms (17 ms - 18.1 ms) | 81.7 ms (81.4 ms - 81.9 ms) | 0.21 | 82.8 ms (82.5 ms - 83.2 ms) |
| repetition d=101 | 48.5 ms (48.5 ms - 49.4 ms) | 211 ms (211 ms - 212 ms) | 0.229 | 214 ms (214 ms - 215 ms) |

#### frame_compile

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated d=3 | 275 us (258 us - 295 us) | 14.9 us (13.2 us - 16.7 us) | 18.4 |
| rotated d=5 | 423 us (411 us - 461 us) | 24.5 us (23.6 us - 27.5 us) | 17.3 |
| rotated d=7 | 1.36 ms (1.32 ms - 1.5 ms) | 45.6 us (44.7 us - 49.3 us) | 29.7 |
| rotated d=9 | 1.8 ms (1.76 ms - 1.83 ms) | 82.6 us (80.7 us - 87.1 us) | 21.8 |
| rotated d=11 | 2.69 ms (2.68 ms - 2.82 ms) | 143 us (141 us - 150 us) | 18.9 |
| rotated d=13 | 3.78 ms (3.77 ms - 3.8 ms) | 225 us (218 us - 229 us) | 16.8 |
| rotated d=15 | 5.48 ms (5.43 ms - 5.92 ms) | 334 us (331 us - 353 us) | 16.4 |
| rotated d=17 | 7.8 ms (7.69 ms - 8.51 ms) | 483 us (468 us - 651 us) | 16.2 |
| rotated d=21 | 15.3 ms (15.2 ms - 16.6 ms) | 872 us (856 us - 1.24 ms) | 17.5 |
| unrotated d=3 | 294 us (284 us - 308 us) | 15.8 us (14.4 us - 18.4 us) | 18.7 |
| unrotated d=5 | 608 us (593 us - 624 us) | 32.5 us (32 us - 35.9 us) | 18.7 |
| unrotated d=7 | 1.66 ms (1.62 ms - 1.67 ms) | 70.1 us (68.5 us - 72.8 us) | 23.7 |
| unrotated d=9 | 2.67 ms (2.66 ms - 2.7 ms) | 139 us (138 us - 143 us) | 19.2 |
| unrotated d=11 | 5.71 ms (4.46 ms - 29.9 ms) | 247 us (242 us - 386 us) | 23.1 |
| unrotated d=13 | 6.78 ms (6.71 ms - 7.46 ms) | 413 us (398 us - 417 us) | 16.4 |
| unrotated d=15 | 10.6 ms (10.5 ms - 12.3 ms) | 617 us (596 us - 875 us) | 17.2 |
| unrotated d=17 | 16.3 ms (16.2 ms - 16.4 ms) | 871 us (867 us - 874 us) | 18.7 |
| repetition d=3 | 228 us (214 us - 242 us) | 11.6 us (10.6 us - 14.8 us) | 19.6 |
| repetition d=5 | 274 us (255 us - 285 us) | 15.9 us (13.8 us - 170 us) | 17.2 |
| repetition d=9 | 351 us (338 us - 361 us) | 18.9 us (18.3 us - 22.1 us) | 18.6 |
| repetition d=17 | 940 us (936 us - 953 us) | 39 us (36.5 us - 141 us) | 24.1 |
| repetition d=33 | 1.69 ms (1.66 ms - 1.72 ms) | 105 us (103 us - 111 us) | 16.1 |
| repetition d=65 | 4.44 ms (4.29 ms - 5.87 ms) | 355 us (347 us - 360 us) | 12.5 |
| repetition d=101 | 9.55 ms (9.4 ms - 10.2 ms) | 795 us (790 us - 806 us) | 12 |

#### frame_sample

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated d=3 | 29.8 ns (29.7 ns - 32.3 ns) | 307 ns (307 ns - 308 ns) | 0.0968 | 75.1 ns (74.7 ns - 76.6 ns) | 0.396 |
| rotated d=5 | 70.6 ns (70.4 ns - 70.9 ns) | 2.03 us (2.03 us - 2.04 us) | 0.0347 | 676 ns (675 ns - 677 ns) | 0.104 |
| rotated d=7 | 152 ns (152 ns - 153 ns) | 961 ns (939 ns - 983 ns) | 0.159 | 2.14 us (2.14 us - 2.15 us) | 0.159 |
| rotated d=9 | 332 ns (332 ns - 334 ns) | 1.99 us (1.99 us - 2.01 us) | 0.167 | 2.92 us (2.9 us - 3.02 us) | 0.167 |
| rotated d=11 | 576 ns (575 ns - 577 ns) | 3.65 us (3.64 us - 3.66 us) | 0.158 | 4.49 us (4.47 us - 4.5 us) | 0.158 |
| rotated d=13 | 1.01 us (1 us - 1.02 us) | 5.99 us (5.98 us - 5.99 us) | 0.168 | 7.17 us (7.16 us - 7.18 us) | 0.168 |
| rotated d=15 | 1.53 us (1.53 us - 1.55 us) | 9.62 us (9.61 us - 9.64 us) | 0.159 | 11.1 us (11 us - 11.1 us) | 0.159 |
| rotated d=17 | 2.39 us (2.38 us - 2.41 us) | 13.5 us (13.5 us - 13.6 us) | 0.177 | 16.1 us (16.1 us - 16.2 us) | 0.177 |
| rotated d=21 | 4.44 us (4.43 us - 4.46 us) | 26.2 us (26.2 us - 26.3 us) | 0.169 | 30.6 us (30.6 us - 30.8 us) | 0.169 |
| unrotated d=3 | 25.8 ns (25.7 ns - 26.5 ns) | 596 ns (594 ns - 597 ns) | 0.0433 | 116 ns (115 ns - 116 ns) | 0.223 |
| unrotated d=5 | 100 ns (99.9 ns - 101 ns) | 3.51 us (3.49 us - 3.52 us) | 0.0285 | 1.37 us (1.37 us - 1.38 us) | 0.0729 |
| unrotated d=7 | 272 ns (271 ns - 273 ns) | 1.64 us (1.64 us - 1.65 us) | 0.165 | 3.24 us (3.23 us - 3.25 us) | 0.165 |
| unrotated d=9 | 619 ns (618 ns - 628 ns) | 3.58 us (3.57 us - 3.58 us) | 0.173 | 4.38 us (4.36 us - 4.4 us) | 0.173 |
| unrotated d=11 | 1.11 us (1.1 us - 1.11 us) | 6.72 us (6.72 us - 6.73 us) | 0.164 | 8 us (7.99 us - 8.01 us) | 0.164 |
| unrotated d=13 | 1.99 us (1.99 us - 2.06 us) | 11.7 us (11.7 us - 11.7 us) | 0.17 | 13.4 us (13.4 us - 13.4 us) | 0.17 |
| unrotated d=15 | 3.01 us (3 us - 3.03 us) | 17.6 us (17.6 us - 17.7 us) | 0.171 | 21.7 us (21 us - 22.1 us) | 0.171 |
| unrotated d=17 | 4.34 us (4.33 us - 4.35 us) | 26.3 us (26.2 us - 26.4 us) | 0.165 | 30.5 us (30.5 us - 30.6 us) | 0.165 |
| repetition d=3 | 14.7 ns (14.6 ns - 15.9 ns) | 35.6 ns (35.6 ns - 36.1 ns) | 0.413 | 28.3 ns (27.9 ns - 28.5 ns) | 0.52 |
| repetition d=5 | 26.1 ns (25.8 ns - 28.4 ns) | 330 ns (329 ns - 330 ns) | 0.0791 | 71.5 ns (71.2 ns - 73 ns) | 0.365 |
| repetition d=9 | 35.7 ns (35.6 ns - 36 ns) | 1.26 us (1.26 us - 1.26 us) | 0.0283 | 331 ns (331 ns - 334 ns) | 0.108 |
| repetition d=17 | 77.3 ns (77 ns - 77.5 ns) | 770 ns (769 ns - 774 ns) | 0.1 | 1.87 us (1.87 us - 1.87 us) | 0.1 |
| repetition d=33 | 301 ns (300 ns - 302 ns) | 2.84 us (2.84 us - 2.85 us) | 0.106 | 3.59 us (3.58 us - 3.63 us) | 0.106 |
| repetition d=65 | 1.19 us (1.19 us - 1.19 us) | 11.1 us (11.1 us - 11.1 us) | 0.107 | 13.4 us (13.4 us - 13.4 us) | 0.107 |
| repetition d=101 | 2.93 us (2.93 us - 2.94 us) | 27.6 us (27.5 us - 27.6 us) | 0.106 | 32.1 us (32.1 us - 32.1 us) | 0.106 |

#### dem_compile

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated d=3 | 43.8 us (42.5 us - 45.7 us) | 28.8 us (27.8 us - 34.3 us) | 1.52 |
| rotated d=5 | 185 us (183 us - 189 us) | 176 us (174 us - 180 us) | 1.06 |
| rotated d=7 | 468 us (466 us - 475 us) | 572 us (567 us - 700 us) | 0.817 |
| rotated d=9 | 1 ms (984 us - 1.03 ms) | 1.32 ms (1.31 ms - 1.45 ms) | 0.761 |
| rotated d=11 | 1.79 ms (1.77 ms - 1.79 ms) | 2.53 ms (2.52 ms - 2.53 ms) | 0.707 |
| rotated d=13 | 3.07 ms (3.02 ms - 3.12 ms) | 4.31 ms (4.3 ms - 4.52 ms) | 0.712 |
| rotated d=15 | 4.85 ms (4.8 ms - 5.07 ms) | 6.82 ms (6.79 ms - 6.89 ms) | 0.712 |
| rotated d=17 | 7.76 ms (7.7 ms - 8.11 ms) | 10.3 ms (10.3 ms - 10.4 ms) | 0.751 |
| rotated d=21 | 20.4 ms (19.8 ms - 20.9 ms) | 20.6 ms (20.5 ms - 20.8 ms) | 0.992 |
| unrotated d=3 | 77 us (75 us - 80 us) | 49.8 us (48.7 us - 51.3 us) | 1.55 |
| unrotated d=5 | 295 us (292 us - 534 us) | 444 us (336 us - 596 us) | 0.664 |
| unrotated d=7 | 821 us (815 us - 834 us) | 1.19 ms (1.1 ms - 1.52 ms) | 0.691 |
| unrotated d=9 | 1.8 ms (1.79 ms - 1.82 ms) | 2.55 ms (2.54 ms - 2.83 ms) | 0.707 |
| unrotated d=11 | 3.61 ms (3.48 ms - 3.75 ms) | 4.92 ms (4.91 ms - 4.97 ms) | 0.735 |
| unrotated d=13 | 6.32 ms (6.19 ms - 6.51 ms) | 8.51 ms (8.49 ms - 8.55 ms) | 0.742 |
| unrotated d=15 | 11 ms (10.7 ms - 11.1 ms) | 13.8 ms (13.8 ms - 14 ms) | 0.795 |
| unrotated d=17 | 20.7 ms (20.2 ms - 21.1 ms) | 20.9 ms (20.9 ms - 21.2 ms) | 0.989 |
| repetition d=3 | 24.8 us (23.6 us - 26.1 us) | 9.71 us (9.38 us - 10.9 us) | 2.55 |
| repetition d=5 | 33.4 us (32.2 us - 35 us) | 13.2 us (12.8 us - 14.2 us) | 2.53 |
| repetition d=9 | 88.4 us (85.8 us - 262 us) | 28 us (26.8 us - 28.7 us) | 3.16 |
| repetition d=17 | 247 us (245 us - 251 us) | 83.6 us (82.7 us - 85.7 us) | 2.95 |
| repetition d=33 | 851 us (848 us - 886 us) | 306 us (303 us - 452 us) | 2.78 |
| repetition d=65 | 3.38 ms (3.32 ms - 3.38 ms) | 1.18 ms (1.16 ms - 1.22 ms) | 2.87 |
| repetition d=101 | 8.43 ms (8.37 ms - 8.56 ms) | 2.84 ms (2.83 ms - 2.84 ms) | 2.97 |

#### dem_sample

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated d=3 | 8.58 ns (8.49 ns - 8.66 ns) | 254 ns (254 ns - 256 ns) | 0.0338 | 69.2 ns (68.5 ns - 69.9 ns) | 0.124 |
| rotated d=5 | 47.3 ns (47.2 ns - 47.3 ns) | 2.11 us (2.1 us - 2.11 us) | 0.0225 | 668 ns (667 ns - 671 ns) | 0.0708 |
| rotated d=7 | 122 ns (122 ns - 122 ns) | 951 ns (951 ns - 952 ns) | 0.128 | 2.15 us (2.15 us - 2.16 us) | 0.128 |
| rotated d=9 | 247 ns (247 ns - 249 ns) | 2.06 us (2.06 us - 2.06 us) | 0.12 | 3.28 us (3.26 us - 3.29 us) | 0.12 |
| rotated d=11 | 457 ns (456 ns - 460 ns) | 3.8 us (3.8 us - 3.8 us) | 0.12 | 4.54 us (4.54 us - 4.55 us) | 0.12 |
| rotated d=13 | 743 ns (741 ns - 747 ns) | 6.27 us (6.26 us - 6.29 us) | 0.118 | 7.5 us (7.49 us - 7.51 us) | 0.118 |
| rotated d=15 | 1.12 us (1.11 us - 1.12 us) | 10.2 us (10.2 us - 10.2 us) | 0.11 | 11.5 us (11.5 us - 11.5 us) | 0.11 |
| rotated d=17 | 1.62 us (1.62 us - 1.63 us) | 14.3 us (14.3 us - 14.3 us) | 0.113 | 16.9 us (16.9 us - 17 us) | 0.113 |
| rotated d=21 | 3.04 us (3.03 us - 3.08 us) | 28 us (28 us - 28.1 us) | 0.109 | 32.1 us (32.1 us - 32.2 us) | 0.109 |
| unrotated d=3 | 14.7 ns (14.7 ns - 15 ns) | 514 ns (513 ns - 515 ns) | 0.0286 | 109 ns (109 ns - 110 ns) | 0.135 |
| unrotated d=5 | 72.2 ns (72.1 ns - 72.6 ns) | 3.8 us (3.79 us - 3.8 us) | 0.019 | 1.36 us (1.36 us - 1.36 us) | 0.053 |
| unrotated d=7 | 200 ns (199 ns - 200 ns) | 1.69 us (1.69 us - 1.69 us) | 0.118 | 3.06 us (3.03 us - 3.07 us) | 0.118 |
| unrotated d=9 | 432 ns (430 ns - 444 ns) | 3.76 us (3.75 us - 3.77 us) | 0.115 | 4.54 us (4.54 us - 4.57 us) | 0.115 |
| unrotated d=11 | 804 ns (803 ns - 808 ns) | 7.02 us (7.01 us - 7.03 us) | 0.115 | 8.34 us (8.33 us - 8.35 us) | 0.115 |
| unrotated d=13 | 1.31 us (1.31 us - 1.32 us) | 12.4 us (12.4 us - 12.5 us) | 0.106 | 14.1 us (14.1 us - 14.1 us) | 0.106 |
| unrotated d=15 | 2.03 us (2.03 us - 2.03 us) | 18.7 us (18.7 us - 18.7 us) | 0.108 | 22 us (21.9 us - 22 us) | 0.108 |
| unrotated d=17 | 2.96 us (2.96 us - 2.97 us) | 28.2 us (28.2 us - 28.2 us) | 0.105 | 32.6 us (32.5 us - 32.6 us) | 0.105 |
| repetition d=3 | 2.47 ns (2.46 ns - 2.57 ns) | 29.7 ns (29.5 ns - 29.8 ns) | 0.0834 | 23.7 ns (23.6 ns - 24.6 ns) | 0.104 |
| repetition d=5 | 6.26 ns (6.23 ns - 6.29 ns) | 113 ns (113 ns - 114 ns) | 0.0553 | 65.1 ns (64.7 ns - 65.4 ns) | 0.0962 |
| repetition d=9 | 22.9 ns (22.8 ns - 23 ns) | 1.09 us (1.08 us - 1.09 us) | 0.021 | 315 ns (315 ns - 316 ns) | 0.0726 |
| repetition d=17 | 72.8 ns (72.6 ns - 73 ns) | 727 ns (727 ns - 728 ns) | 0.1 | 1.83 us (1.83 us - 1.83 us) | 0.1 |
| repetition d=33 | 268 ns (268 ns - 269 ns) | 2.7 us (2.69 us - 2.7 us) | 0.0994 | 3.45 us (3.43 us - 3.47 us) | 0.0994 |
| repetition d=65 | 1.01 us (1 us - 1.02 us) | 10.6 us (10.5 us - 10.6 us) | 0.0954 | 13 us (13 us - 13 us) | 0.0954 |
| repetition d=101 | 2.44 us (2.41 us - 2.46 us) | 26.4 us (26.4 us - 27.4 us) | 0.0922 | 31.1 us (31 us - 31.1 us) | 0.0922 |

#### decoder_compile

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated d=3 | 127 us (125 us - 136 us) | 127 us (121 us - 140 us) | 271 us (269 us - 276 us) | 0.47 |
| rotated d=5 | 470 us (469 us - 488 us) | 465 us (457 us - 670 us) | 1.79 ms (1.79 ms - 1.8 ms) | 0.263 |
| rotated d=7 | 1.17 ms (1.15 ms - 1.17 ms) | 1.19 ms (1.19 ms - 1.46 ms) | 5.5 ms (5.46 ms - 5.54 ms) | 0.212 |
| rotated d=9 | 2.4 ms (2.36 ms - 2.56 ms) | 2.47 ms (2.41 ms - 20.1 ms) | 12.3 ms (12.2 ms - 12.3 ms) | 0.195 |
| rotated d=11 | 4.42 ms (4.39 ms - 4.44 ms) | 4.88 ms (4.74 ms - 23.1 ms) | 23.2 ms (23.1 ms - 23.4 ms) | 0.19 |
| rotated d=13 | 7.47 ms (7.45 ms - 7.58 ms) | 8.35 ms (8.26 ms - 8.61 ms) | 39.4 ms (39.2 ms - 39.4 ms) | 0.19 |
| rotated d=15 | 11.7 ms (11.6 ms - 11.8 ms) | 14.5 ms (14.2 ms - 14.8 ms) | 61.8 ms (61.6 ms - 62 ms) | 0.189 |
| rotated d=17 | 17.8 ms (17.7 ms - 18.1 ms) | 20.7 ms (19.6 ms - 23.3 ms) | 91.3 ms (91.1 ms - 92 ms) | 0.195 |
| rotated d=21 | 44.2 ms (42.8 ms - 47.3 ms) | 41.2 ms (39.3 ms - 42.8 ms) | 178 ms (178 ms - 178 ms) | 0.248 |
| unrotated d=3 | 201 us (185 us - 20.6 ms) | 181 us (177 us - 198 us) | 522 us (519 us - 661 us) | 0.386 |
| unrotated d=5 | 751 us (732 us - 815 us) | 749 us (725 us - 943 us) | 3.47 ms (3.44 ms - 3.52 ms) | 0.217 |
| unrotated d=7 | 2.05 ms (2.03 ms - 2.2 ms) | 2.01 ms (1.97 ms - 2.35 ms) | 10.4 ms (10.4 ms - 10.4 ms) | 0.196 |
| unrotated d=9 | 4.43 ms (4.38 ms - 4.77 ms) | 5.04 ms (4.98 ms - 24.5 ms) | 23.9 ms (23.8 ms - 24.1 ms) | 0.185 |
| unrotated d=11 | 8.55 ms (8.41 ms - 9.13 ms) | 9.71 ms (9.51 ms - 9.79 ms) | 46 ms (45.9 ms - 46 ms) | 0.186 |
| unrotated d=13 | 14.5 ms (14.4 ms - 14.9 ms) | 16.9 ms (16.7 ms - 16.9 ms) | 77.2 ms (76.9 ms - 77.7 ms) | 0.188 |
| unrotated d=15 | 24.1 ms (24.1 ms - 24.4 ms) | 26.4 ms (26.1 ms - 28.1 ms) | 122 ms (121 ms - 122 ms) | 0.199 |
| unrotated d=17 | 41.9 ms (41 ms - 46.6 ms) | 42.8 ms (41.2 ms - 43.1 ms) | 180 ms (180 ms - 181 ms) | 0.232 |
| repetition d=3 | 60.4 us (58.7 us - 65 us) | 65.1 us (61 us - 67.2 us) | 27.7 us (27.4 us - 30.7 us) | 2.18 |
| repetition d=5 | 83.5 us (80.2 us - 88.9 us) | 84.7 us (82.4 us - 90.4 us) | 67 us (65.2 us - 69 us) | 1.25 |
| repetition d=9 | 181 us (180 us - 189 us) | 171 us (168 us - 367 us) | 191 us (188 us - 193 us) | 0.951 |
| repetition d=17 | 471 us (458 us - 473 us) | 475 us (464 us - 751 us) | 656 us (652 us - 796 us) | 0.719 |
| repetition d=33 | 1.63 ms (1.62 ms - 1.69 ms) | 1.61 ms (1.58 ms - 1.73 ms) | 2.42 ms (2.38 ms - 2.45 ms) | 0.673 |
| repetition d=65 | 6.25 ms (6.17 ms - 6.27 ms) | 6.73 ms (6.7 ms - 6.84 ms) | 9.43 ms (9.39 ms - 9.48 ms) | 0.662 |
| repetition d=101 | 17.1 ms (16.3 ms - 17.5 ms) | 17 ms (17 ms - 17.1 ms) | 22.5 ms (22.5 ms - 22.7 ms) | 0.759 |

#### decode

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated d=3 | 63.5 ns (24.9 ns - 70.9 ns) | 53 ns (52.9 ns - 54.8 ns) | 58.9 ns (58.8 ns - 59.6 ns) | 1.08 |
| rotated d=5 | 165 ns (150 ns - 228 ns) | 351 ns (351 ns - 352 ns) | 362 ns (361 ns - 363 ns) | 0.455 |
| rotated d=7 | 495 ns (494 ns - 495 ns) | 1.11 us (1.11 us - 1.11 us) | 1.13 us (1.13 us - 1.14 us) | 0.437 |
| rotated d=9 | 1.16 us (1.16 us - 1.17 us) | 2.58 us (2.58 us - 2.59 us) | 2.59 us (2.59 us - 2.59 us) | 0.449 |
| rotated d=11 | 2.33 us (2.33 us - 2.37 us) | 5.03 us (5.02 us - 5.03 us) | 5.09 us (5.08 us - 5.09 us) | 0.459 |
| rotated d=13 | 4.38 us (4.38 us - 4.38 us) | 8.64 us (8.63 us - 8.68 us) | 8.7 us (8.69 us - 8.71 us) | 0.503 |
| rotated d=15 | 7.63 us (7.63 us - 7.64 us) | 13.8 us (13.8 us - 13.8 us) | 13.8 us (13.8 us - 13.9 us) | 0.553 |
| rotated d=17 | 12.9 us (12.9 us - 13 us) | 20.4 us (20.4 us - 20.5 us) | 20.4 us (20.3 us - 20.4 us) | 0.636 |
| rotated d=21 | 30.5 us (30.4 us - 30.6 us) | 40.2 us (40.1 us - 40.2 us) | 38.7 us (38.6 us - 38.9 us) | 0.787 |
| unrotated d=3 | 90.4 ns (49.9 ns - 94 ns) | 96.7 ns (96.4 ns - 98 ns) | 97.1 ns (96.8 ns - 97.3 ns) | 0.931 |
| unrotated d=5 | 285 ns (285 ns - 286 ns) | 688 ns (687 ns - 690 ns) | 682 ns (681 ns - 686 ns) | 0.419 |
| unrotated d=7 | 1.01 us (1 us - 1.01 us) | 2.21 us (2.2 us - 2.21 us) | 2.22 us (2.21 us - 2.22 us) | 0.454 |
| unrotated d=9 | 2.43 us (2.43 us - 2.43 us) | 5.22 us (5.22 us - 5.23 us) | 5.27 us (5.27 us - 5.28 us) | 0.46 |
| unrotated d=11 | 5.35 us (5.34 us - 5.35 us) | 10.2 us (10.2 us - 10.3 us) | 10.2 us (10.2 us - 10.3 us) | 0.522 |
| unrotated d=13 | 10.4 us (10.4 us - 10.4 us) | 17.5 us (17.5 us - 17.6 us) | 17.4 us (17.3 us - 17.4 us) | 0.601 |
| unrotated d=15 | 19.1 us (19.1 us - 19.1 us) | 27.4 us (27.4 us - 27.5 us) | 27.3 us (27.1 us - 27.4 us) | 0.697 |
| unrotated d=17 | 32.1 us (32.1 us - 32.1 us) | 42.8 us (42.7 us - 42.9 us) | 40.7 us (40.4 us - 41 us) | 0.79 |
| repetition d=3 | 10.6 ns (10.6 ns - 10.7 ns) | 20.4 ns (20.3 ns - 22.5 ns) | 23.2 ns (23.2 ns - 23.2 ns) | 0.459 |
| repetition d=5 | 48.6 ns (17.8 ns - 54.2 ns) | 39.8 ns (39.7 ns - 43.6 ns) | 43.5 ns (43.3 ns - 43.7 ns) | 1.12 |
| repetition d=9 | 58.3 ns (50 ns - 81.9 ns) | 115 ns (115 ns - 117 ns) | 122 ns (122 ns - 122 ns) | 0.477 |
| repetition d=17 | 176 ns (176 ns - 179 ns) | 390 ns (389 ns - 393 ns) | 407 ns (405 ns - 408 ns) | 0.432 |
| repetition d=33 | 617 ns (615 ns - 618 ns) | 1.5 us (1.5 us - 1.51 us) | 1.53 us (1.53 us - 1.54 us) | 0.402 |
| repetition d=65 | 2.45 us (2.44 us - 2.46 us) | 6.18 us (6.16 us - 6.21 us) | 6.54 us (6.52 us - 6.56 us) | 0.375 |
| repetition d=101 | 6.33 us (6.31 us - 6.35 us) | 15.9 us (15.9 us - 15.9 us) | 16 us (15.9 us - 16 us) | 0.396 |

#### First call in a warm process (compile or JIT included)

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated d=3 | sdim | 1.41 ms | 531 us | 13.9 ms | 23.7 ms | 170 us | 10.4 us | 7.84 ms | 171 us |
| rotated d=3 | sdim fast | not run | not run | not run | not run | not run | not run | 7.02 ms | 162 us |
| rotated d=3 | stim | 318 us | 633 us | 203 us | 16.4 us | 66.5 us | 24.1 us | 377 us | 274 us |
| rotated d=5 | sdim | 1.76 ms | 1.77 ms | 15.2 ms | 24.4 ms | 350 us | 11.4 us | 27.3 ms | 534 us |
| rotated d=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.36 ms | 434 us |
| rotated d=5 | stim | 1.06 ms | 4.51 ms | 217 us | 25.5 us | 243 us | 128 us | 1.91 ms | 434 us |
| rotated d=7 | sdim | 2.59 ms | 4.56 ms | 15.9 ms | 1.3 ms | 616 us | 14.5 us | 8.39 ms | 1.1 ms |
| rotated d=7 | sdim fast | not run | not run | not run | not run | not run | not run | 8.11 ms | 717 us |
| rotated d=7 | stim | 2.79 ms | 14.7 ms | 238 us | 54 us | 670 us | 407 us | 5.77 ms | 766 us |
| rotated d=9 | sdim | 4.31 ms | 9.69 ms | 19 ms | 1.95 ms | 1.1 ms | 21.3 us | 9.43 ms | 2.16 ms |
| rotated d=9 | sdim fast | not run | not run | not run | not run | not run | not run | 10 ms | 1.66 ms |
| rotated d=9 | stim | 5.44 ms | 35.2 ms | 297 us | 85.5 us | 1.48 ms | 929 us | 12.9 ms | 1.46 ms |
| rotated d=11 | sdim | 6.06 ms | 17.4 ms | 20.4 ms | 2.68 ms | 1.93 ms | 27.1 us | 12 ms | 3.85 ms |
| rotated d=11 | sdim fast | not run | not run | not run | not run | not run | not run | 11.7 ms | 3.03 ms |
| rotated d=11 | stim | 9.52 ms | 68.6 ms | 394 us | 147 us | 3.23 ms | 1.87 ms | 23.7 ms | 2.48 ms |
| rotated d=13 | sdim | 9.33 ms | 28.8 ms | 24.7 ms | 4.27 ms | 3.33 ms | 30.6 us | 14.4 ms | 6.91 ms |
| rotated d=13 | sdim fast | not run | not run | not run | not run | not run | not run | 16.3 ms | 4.7 ms |
| rotated d=13 | stim | 15.4 ms | 121 ms | 656 us | 228 us | 4.84 ms | 3.13 ms | 40.3 ms | 4.14 ms |
| rotated d=15 | sdim | 13.4 ms | 44.6 ms | 28.3 ms | 5.9 ms | 5.05 ms | 51.1 us | 20.3 ms | 9.91 ms |
| rotated d=15 | sdim fast | not run | not run | not run | not run | not run | not run | 21.6 ms | 7.31 ms |
| rotated d=15 | stim | 23.7 ms | 192 ms | 839 us | 345 us | 7.89 ms | 4.94 ms | 62.4 ms | 6.79 ms |
| rotated d=17 | sdim | 35.6 ms | 65.6 ms | 32.9 ms | 8.51 ms | 7.8 ms | 68.6 us | 27 ms | 14.3 ms |
| rotated d=17 | sdim fast | not run | not run | not run | not run | not run | not run | 27.7 ms | 12.1 ms |
| rotated d=17 | stim | 34.3 ms | 288 ms | 856 us | 486 us | 11.2 ms | 7.18 ms | 92.3 ms | 9.39 ms |
| rotated d=21 | sdim | 35.1 ms | 122 ms | 99.3 ms | 16.5 ms | 17.3 ms | 109 us | 47.8 ms | 37.1 ms |
| rotated d=21 | sdim fast | not run | not run | not run | not run | not run | not run | 47.4 ms | 23.6 ms |
| rotated d=21 | stim | 64.6 ms | 579 ms | 1.28 ms | 891 us | 21.5 ms | 13.9 ms | 178 ms | 18.3 ms |
| unrotated d=3 | sdim | 1.45 ms | 696 us | 14.1 ms | 24.1 ms | 1.18 ms | 10.5 us | 7.74 ms | 310 us |
| unrotated d=3 | sdim fast | not run | not run | not run | not run | not run | not run | 7.05 ms | 234 us |
| unrotated d=3 | stim | 411 us | 1.26 ms | 383 us | 17.9 us | 219 us | 39.4 us | 630 us | 291 us |
| unrotated d=5 | sdim | 2.05 ms | 2.99 ms | 16.6 ms | 24.5 ms | 424 us | 12.4 us | 7.82 ms | 756 us |
| unrotated d=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.56 ms | 542 us |
| unrotated d=5 | stim | 2.01 ms | 8.54 ms | 226 us | 39.3 us | 423 us | 272 us | 3.58 ms | 563 us |
| unrotated d=7 | sdim | 4.13 ms | 8.28 ms | 18.2 ms | 1.69 ms | 933 us | 16.5 us | 9 ms | 2.03 ms |
| unrotated d=7 | sdim fast | not run | not run | not run | not run | not run | not run | 9.24 ms | 1.38 ms |
| unrotated d=7 | stim | 4.57 ms | 28.5 ms | 277 us | 73.4 us | 1.33 ms | 781 us | 10.8 ms | 1.3 ms |
| unrotated d=9 | sdim | 6.02 ms | 17.8 ms | 21.6 ms | 2.93 ms | 1.93 ms | 23.7 us | 11.3 ms | 3.95 ms |
| unrotated d=9 | sdim fast | not run | not run | not run | not run | not run | not run | 12 ms | 3.09 ms |
| unrotated d=9 | stim | 9.27 ms | 68.7 ms | 374 us | 144 us | 2.95 ms | 1.8 ms | 24.3 ms | 2.69 ms |
| unrotated d=11 | sdim | 10 ms | 33 ms | 27.6 ms | 4.68 ms | 3.74 ms | 37 us | 15.4 ms | 7.27 ms |
| unrotated d=11 | sdim fast | not run | not run | not run | not run | not run | not run | 16.7 ms | 5.23 ms |
| unrotated d=11 | stim | 17 ms | 134 ms | 536 us | 250 us | 5.6 ms | 3.6 ms | 46.7 ms | 4.58 ms |
| unrotated d=13 | sdim | 33.8 ms | 55.2 ms | 32.1 ms | 7.38 ms | 6.47 ms | 60.2 us | 23.7 ms | 12.4 ms |
| unrotated d=13 | sdim fast | not run | not run | not run | not run | not run | not run | 25.2 ms | 8.73 ms |
| unrotated d=13 | stim | 28.9 ms | 234 ms | 899 us | 408 us | 9.26 ms | 6 ms | 77.9 ms | 7.81 ms |
| unrotated d=15 | sdim | 39.1 ms | 83.4 ms | 40.5 ms | 11.5 ms | 10.6 ms | 72.3 us | 31.5 ms | 19.6 ms |
| unrotated d=15 | sdim fast | not run | not run | not run | not run | not run | not run | 36.2 ms | 13.2 ms |
| unrotated d=15 | stim | 44.8 ms | 378 ms | 1.01 ms | 617 us | 14.8 ms | 9.53 ms | 122 ms | 12.7 ms |
| unrotated d=17 | sdim | 34.9 ms | 124 ms | 51.5 ms | 17.3 ms | 18.4 ms | 102 us | 55.5 ms | 33.5 ms |
| unrotated d=17 | sdim fast | not run | not run | not run | not run | not run | not run | 49.8 ms | 24.9 ms |
| unrotated d=17 | stim | 65.3 ms | 569 ms | 1.26 ms | 897 us | 21.9 ms | 14.2 ms | 180 ms | 18 ms |
| repetition d=3 | sdim | 1.19 ms | 271 us | 13.5 ms | 23.8 ms | 131 us | 9.35 us | 7.37 ms | 92.7 us |
| repetition d=3 | sdim fast | not run | not run | not run | not run | not run | not run | 6.92 ms | 90.8 us |
| repetition d=3 | stim | 151 us | 89 us | 208 us | 12.4 us | 39.3 us | 10.6 us | 114 us | 239 us |
| repetition d=5 | sdim | 1.38 ms | 397 us | 13.7 ms | 23.6 ms | 278 us | 9.93 us | 8.06 ms | 155 us |
| repetition d=5 | sdim fast | not run | not run | not run | not run | not run | not run | 6.98 ms | 146 us |
| repetition d=5 | stim | 261 us | 251 us | 202 us | 15.5 us | 49.2 us | 14.3 us | 153 us | 262 us |
| repetition d=9 | sdim | 1.62 ms | 733 us | 14.1 ms | 24.3 ms | 233 us | 10.7 us | 8.01 ms | 375 us |
| repetition d=9 | sdim fast | not run | not run | not run | not run | not run | not run | 7.05 ms | 308 us |
| repetition d=9 | stim | 657 us | 947 us | 208 us | 20.2 us | 67.9 us | 26.8 us | 280 us | 320 us |
| repetition d=17 | sdim | 2.62 ms | 2.26 ms | 14.9 ms | 994 us | 394 us | 12.7 us | 7.46 ms | 675 us |
| repetition d=17 | sdim fast | not run | not run | not run | not run | not run | not run | 7.34 ms | 585 us |
| repetition d=17 | stim | 2.01 ms | 4.12 ms | 231 us | 46.7 us | 148 us | 75.7 us | 750 us | 506 us |
| repetition d=33 | sdim | 5.27 ms | 7.78 ms | 16.8 ms | 1.76 ms | 1.23 ms | 17.8 us | 8.61 ms | 2.03 ms |
| repetition d=33 | sdim fast | not run | not run | not run | not run | not run | not run | 8.62 ms | 1.75 ms |
| repetition d=33 | stim | 6.08 ms | 18.3 ms | 348 us | 113 us | 395 us | 265 us | 2.62 ms | 1.3 ms |
| repetition d=65 | sdim | 32.3 ms | 29.2 ms | 24.4 ms | 4.94 ms | 3.65 ms | 39 us | 13.2 ms | 7.63 ms |
| repetition d=65 | sdim fast | not run | not run | not run | not run | not run | not run | 14 ms | 6.63 ms |
| repetition d=65 | stim | 22.6 ms | 82.4 ms | 582 us | 387 us | 1.54 ms | 1.01 ms | 9.72 ms | 4.4 ms |
| repetition d=101 | sdim | 36.9 ms | 68 ms | 34.6 ms | 11 ms | 8.81 ms | 80.8 us | 25.3 ms | 27.1 ms |
| repetition d=101 | sdim fast | not run | not run | not run | not run | not run | not run | 25.3 ms | 16.7 ms |
| repetition d=101 | stim | 53.4 ms | 213 ms | 1.36 ms | 874 us | 3.53 ms | 2.46 ms | 22.9 ms | 11.1 ms |

#### Fitted exponents

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuits | step | sdim: b in t ~ d^b | stim: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, q=2, noise=dep | build | 2.71 (9 pts) | 2.85 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem | 3.22 (9 pts) | 3.56 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | frame_compile | 2.07 (9 pts) | 2.18 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | frame_sample | 2.65 (9 pts) | 2.11 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem_compile | 3.07 (9 pts) | 3.36 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem_sample | 2.98 (9 pts) | 2.21 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | decoder_compile | 2.96 (9 pts) | 3.30 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | decode | 3.25 (9 pts) | 3.33 (9 pts) |
| family=surface, rotated=False, q=2, noise=dep | build | 2.92 (8 pts) | 3.03 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem | 3.42 (8 pts) | 3.61 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | frame_compile | 2.36 (8 pts) | 2.40 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | frame_sample | 3.00 (8 pts) | 2.00 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem_compile | 3.19 (8 pts) | 3.39 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem_sample | 3.06 (8 pts) | 2.09 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | decoder_compile | 3.06 (8 pts) | 3.34 (8 pts) |
| family=surface, rotated=False, q=2, noise=dep | decode | 3.47 (8 pts) | 3.46 (8 pts) |
| family=repetition, rotated=True, q=2, noise=dep | build | 1.69 (7 pts) | 1.79 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem | 1.89 (7 pts) | 2.37 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | frame_compile | 1.08 (7 pts) | 1.22 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | frame_sample | 1.51 (7 pts) | 1.62 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem_compile | 1.71 (7 pts) | 1.68 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem_sample | 1.96 (7 pts) | 1.78 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | decoder_compile | 1.64 (7 pts) | 1.92 (7 pts) |
| family=repetition, rotated=True, q=2, noise=dep | decode | 1.73 (7 pts) | 1.90 (7 pts) |

#### Plots

![rotated per_shot](compare/results/stim_rotated_per_shot.png)
![rotated per_call](compare/results/stim_rotated_per_call.png)
![unrotated per_shot](compare/results/stim_unrotated_per_shot.png)
![unrotated per_call](compare/results/stim_unrotated_per_call.png)
![repetition per_shot](compare/results/stim_repetition_per_shot.png)
![repetition per_call](compare/results/stim_repetition_per_call.png)

### q > 2

stim simulates qubits only. At q > 2 its adapter reports the circuit itself (`build`) as "not supported", and every other step needs it. The sdim suite covers sdim at q > 2.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | step | stim | reason |
|---|---|---|---|
| rotated d=3 q=3 | build | not supported | stim simulates qubits only; this circuit has q = 3 |
| rotated d=3 q=5 | build | not supported | stim simulates qubits only; this circuit has q = 5 |
| rotated d=3 q=65537 | build | not supported | stim simulates qubits only; this circuit has q = 65537 |
| rotated d=3 q=2147483629 | build | not supported | stim simulates qubits only; this circuit has q = 2147483629 |

### sdim setup by input lifetime

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | dem | 531 us | 186 us (181 us - 199 us) | 104 us (99 us - 145 us) |
| rotated-L3-r3-d2-dep-p0.001 | frame_compile | 13.9 ms | 275 us (258 us - 295 us) | 118 us (107 us - 571 us) |
| rotated-L3-r3-d2-dep-p0.001 | dem_compile | 170 us | 43.8 us (42.5 us - 45.7 us) | 32.7 us (30 us - 34.2 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | 7.84 ms | 127 us (125 us - 136 us) | 96.7 us (93.3 us - 102 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 7.02 ms | 127 us (121 us - 140 us) | 100 us (94 us - 105 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem | 1.77 ms | 786 us (769 us - 791 us) | 497 us (482 us - 577 us) |
| rotated-L5-r5-d2-dep-p0.001 | frame_compile | 15.2 ms | 423 us (411 us - 461 us) | 134 us (122 us - 592 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem_compile | 350 us | 185 us (183 us - 189 us) | 117 us (114 us - 125 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile | 27.3 ms | 470 us (469 us - 488 us) | 366 us (356 us - 374 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 7.36 ms | 465 us (457 us - 670 us) | 358 us (351 us - 369 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem | 4.56 ms | 2.08 ms (2.07 ms - 2.09 ms) | 1.39 ms (1.37 ms - 1.39 ms) |
| rotated-L7-r7-d2-dep-p0.001 | frame_compile | 15.9 ms | 1.36 ms (1.32 ms - 1.5 ms) | 173 us (161 us - 637 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem_compile | 616 us | 468 us (466 us - 475 us) | 304 us (304 us - 305 us) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile | 8.39 ms | 1.17 ms (1.15 ms - 1.17 ms) | 979 us (968 us - 988 us) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 8.11 ms | 1.19 ms (1.19 ms - 1.46 ms) | 994 us (988 us - 1.01 ms) |
| rotated-L9-r9-d2-dep-p0.001 | dem | 9.69 ms | 4.88 ms (4.64 ms - 4.89 ms) | 3.03 ms (3.02 ms - 20.5 ms) |
| rotated-L9-r9-d2-dep-p0.001 | frame_compile | 19 ms | 1.8 ms (1.76 ms - 1.83 ms) | 222 us (209 us - 709 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.1 ms | 1 ms (984 us - 1.03 ms) | 660 us (656 us - 667 us) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile | 9.43 ms | 2.4 ms (2.36 ms - 2.56 ms) | 2.23 ms (2.06 ms - 2.26 ms) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 10 ms | 2.47 ms (2.41 ms - 20.1 ms) | 2.07 ms (2.07 ms - 2.08 ms) |
| rotated-L11-r11-d2-dep-p0.001 | dem | 17.4 ms | 9.71 ms (9.6 ms - 10.1 ms) | 5.95 ms (5.58 ms - 6.35 ms) |
| rotated-L11-r11-d2-dep-p0.001 | frame_compile | 20.4 ms | 2.69 ms (2.68 ms - 2.82 ms) | 291 us (281 us - 767 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem_compile | 1.93 ms | 1.79 ms (1.77 ms - 1.79 ms) | 1.21 ms (1.21 ms - 1.22 ms) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile | 12 ms | 4.42 ms (4.39 ms - 4.44 ms) | 3.82 ms (3.81 ms - 3.84 ms) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 11.7 ms | 4.88 ms (4.74 ms - 23.1 ms) | 4.53 ms (4.5 ms - 4.56 ms) |
| rotated-L13-r13-d2-dep-p0.001 | dem | 28.8 ms | 16.8 ms (16.8 ms - 17.3 ms) | 10.9 ms (10.9 ms - 12.9 ms) |
| rotated-L13-r13-d2-dep-p0.001 | frame_compile | 24.7 ms | 3.78 ms (3.77 ms - 3.8 ms) | 390 us (376 us - 857 us) |
| rotated-L13-r13-d2-dep-p0.001 | dem_compile | 3.33 ms | 3.07 ms (3.02 ms - 3.12 ms) | 2.12 ms (2.11 ms - 2.14 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile | 14.4 ms | 7.47 ms (7.45 ms - 7.58 ms) | 6.38 ms (6.32 ms - 6.41 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 16.3 ms | 8.35 ms (8.26 ms - 8.61 ms) | 7.71 ms (7.69 ms - 7.85 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem | 44.6 ms | 29.3 ms (28.9 ms - 30.3 ms) | 17.8 ms (17.7 ms - 19.6 ms) |
| rotated-L15-r15-d2-dep-p0.001 | frame_compile | 28.3 ms | 5.48 ms (5.43 ms - 5.92 ms) | 515 us (505 us - 1.2 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem_compile | 5.05 ms | 4.85 ms (4.8 ms - 5.07 ms) | 3.17 ms (3.15 ms - 3.17 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile | 20.3 ms | 11.7 ms (11.6 ms - 11.8 ms) | 10.2 ms (10.1 ms - 10.5 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 21.6 ms | 14.5 ms (14.2 ms - 14.8 ms) | 12.9 ms (10.5 ms - 13.7 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem | 65.6 ms | 45.5 ms (45.4 ms - 46.1 ms) | 31.9 ms (31.5 ms - 34.5 ms) |
| rotated-L17-r17-d2-dep-p0.001 | frame_compile | 32.9 ms | 7.8 ms (7.69 ms - 8.51 ms) | 676 us (658 us - 1.61 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem_compile | 7.8 ms | 7.76 ms (7.7 ms - 8.11 ms) | 5.45 ms (5.43 ms - 5.47 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile | 27 ms | 17.8 ms (17.7 ms - 18.1 ms) | 16.1 ms (15.7 ms - 16.4 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 27.7 ms | 20.7 ms (19.6 ms - 23.3 ms) | 19.7 ms (19.3 ms - 19.9 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem | 122 ms | 92 ms (91.7 ms - 92.4 ms) | 66.4 ms (66.1 ms - 72.9 ms) |
| rotated-L21-r21-d2-dep-p0.001 | frame_compile | 99.3 ms | 15.3 ms (15.2 ms - 16.6 ms) | 1.61 ms (998 us - 2.91 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem_compile | 17.3 ms | 20.4 ms (19.8 ms - 20.9 ms) | 11.9 ms (11.9 ms - 12.3 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile | 47.8 ms | 44.2 ms (42.8 ms - 47.3 ms) | 39.3 ms (37.4 ms - 40.1 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile fast | 47.4 ms | 41.2 ms (39.3 ms - 42.8 ms) | 34.3 ms (33.1 ms - 35.8 ms) |
| unrotated-L3-r3-d2-dep-p0.001 | dem | 696 us | 272 us (266 us - 279 us) | 155 us (153 us - 165 us) |
| unrotated-L3-r3-d2-dep-p0.001 | frame_compile | 14.1 ms | 294 us (284 us - 308 us) | 121 us (109 us - 576 us) |
| unrotated-L3-r3-d2-dep-p0.001 | dem_compile | 1.18 ms | 77 us (75 us - 80 us) | 43.7 us (41.9 us - 46.3 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile | 7.74 ms | 201 us (185 us - 20.6 ms) | 134 us (130 us - 145 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 7.05 ms | 181 us (177 us - 198 us) | 134 us (128 us - 147 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem | 2.99 ms | 1.31 ms (1.29 ms - 1.61 ms) | 845 us (838 us - 976 us) |
| unrotated-L5-r5-d2-dep-p0.001 | frame_compile | 16.6 ms | 608 us (593 us - 624 us) | 152 us (141 us - 612 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem_compile | 424 us | 295 us (292 us - 534 us) | 190 us (188 us - 207 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile | 7.82 ms | 751 us (732 us - 815 us) | 605 us (604 us - 693 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 7.56 ms | 749 us (725 us - 943 us) | 601 us (596 us - 612 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem | 8.28 ms | 3.68 ms (3.66 ms - 3.84 ms) | 2.52 ms (2.51 ms - 2.93 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | frame_compile | 18.2 ms | 1.66 ms (1.62 ms - 1.67 ms) | 210 us (200 us - 674 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem_compile | 933 us | 821 us (815 us - 834 us) | 552 us (550 us - 560 us) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile | 9 ms | 2.05 ms (2.03 ms - 2.2 ms) | 1.73 ms (1.71 ms - 1.89 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 9.24 ms | 2.01 ms (1.97 ms - 2.35 ms) | 1.73 ms (1.72 ms - 1.73 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | dem | 17.8 ms | 9.85 ms (9.63 ms - 10.1 ms) | 5.95 ms (5.67 ms - 6.41 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | frame_compile | 21.6 ms | 2.67 ms (2.66 ms - 2.7 ms) | 303 us (287 us - 759 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.93 ms | 1.8 ms (1.79 ms - 1.82 ms) | 1.22 ms (1.22 ms - 1.23 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile | 11.3 ms | 4.43 ms (4.38 ms - 4.77 ms) | 3.84 ms (3.81 ms - 3.86 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 12 ms | 5.04 ms (4.98 ms - 24.5 ms) | 4.53 ms (4.5 ms - 4.58 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem | 33 ms | 20.5 ms (20.2 ms - 20.7 ms) | 13.1 ms (13 ms - 14.9 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | frame_compile | 27.6 ms | 5.71 ms (4.46 ms - 29.9 ms) | 435 us (420 us - 975 us) |
| unrotated-L11-r11-d2-dep-p0.001 | dem_compile | 3.74 ms | 3.61 ms (3.48 ms - 3.75 ms) | 2.4 ms (2.39 ms - 2.41 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile | 15.4 ms | 8.55 ms (8.41 ms - 9.13 ms) | 7.25 ms (7.22 ms - 7.26 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 16.7 ms | 9.71 ms (9.51 ms - 9.79 ms) | 8.55 ms (8.47 ms - 8.95 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem | 55.2 ms | 37.8 ms (37.4 ms - 38.1 ms) | 25.8 ms (25.7 ms - 27.8 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | frame_compile | 32.1 ms | 6.78 ms (6.71 ms - 7.46 ms) | 621 us (616 us - 1.5 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem_compile | 6.47 ms | 6.32 ms (6.19 ms - 6.51 ms) | 4.51 ms (4.23 ms - 4.77 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile | 23.7 ms | 14.5 ms (14.4 ms - 14.9 ms) | 12.9 ms (12.8 ms - 13 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 25.2 ms | 16.9 ms (16.7 ms - 16.9 ms) | 16.3 ms (15.7 ms - 16.8 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | dem | 83.4 ms | 61.3 ms (60.9 ms - 62 ms) | 42 ms (41.9 ms - 44.4 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | frame_compile | 40.5 ms | 10.6 ms (10.5 ms - 12.3 ms) | 1.32 ms (756 us - 2.14 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | dem_compile | 10.6 ms | 11 ms (10.7 ms - 11.1 ms) | 7.3 ms (7.2 ms - 7.59 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile | 31.5 ms | 24.1 ms (24.1 ms - 24.4 ms) | 21.5 ms (21.4 ms - 21.9 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 36.2 ms | 26.4 ms (26.1 ms - 28.1 ms) | 21.8 ms (21.5 ms - 24.6 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem | 124 ms | 94 ms (93.4 ms - 94.3 ms) | 69.1 ms (68.9 ms - 75.1 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | frame_compile | 51.5 ms | 16.3 ms (16.2 ms - 16.4 ms) | 1.68 ms (995 us - 3.01 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem_compile | 18.4 ms | 20.7 ms (20.2 ms - 21.1 ms) | 12.5 ms (12.4 ms - 12.7 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile | 55.5 ms | 41.9 ms (41 ms - 46.6 ms) | 36 ms (35.3 ms - 38.5 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 49.8 ms | 42.8 ms (41.2 ms - 43.1 ms) | 41 ms (38.1 ms - 43.2 ms) |
| repetition-L3-r3-d2-dep-p0.001 | dem | 271 us | 67.8 us (64.1 us - 73.9 us) | 27.2 us (24.7 us - 33.7 us) |
| repetition-L3-r3-d2-dep-p0.001 | frame_compile | 13.5 ms | 228 us (214 us - 242 us) | 95.3 us (83.1 us - 583 us) |
| repetition-L3-r3-d2-dep-p0.001 | dem_compile | 131 us | 24.8 us (23.6 us - 26.1 us) | 14.8 us (13.5 us - 16 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile | 7.37 ms | 60.4 us (58.7 us - 65 us) | 44.1 us (42.4 us - 47.8 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile fast | 6.92 ms | 65.1 us (61 us - 67.2 us) | 46 us (43.4 us - 47.3 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem | 397 us | 127 us (121 us - 134 us) | 63 us (59 us - 71 us) |
| repetition-L5-r5-d2-dep-p0.001 | frame_compile | 13.7 ms | 274 us (255 us - 285 us) | 95.1 us (86 us - 556 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem_compile | 278 us | 33.4 us (32.2 us - 35 us) | 22.5 us (21.6 us - 22.8 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile | 8.06 ms | 83.5 us (80.2 us - 88.9 us) | 68.1 us (65 us - 80.1 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile fast | 6.98 ms | 84.7 us (82.4 us - 90.4 us) | 65.1 us (64.4 us - 71.4 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem | 733 us | 328 us (326 us - 342 us) | 192 us (188 us - 200 us) |
| repetition-L9-r9-d2-dep-p0.001 | frame_compile | 14.1 ms | 351 us (338 us - 361 us) | 99.4 us (90.1 us - 557 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem_compile | 233 us | 88.4 us (85.8 us - 262 us) | 52.2 us (50.3 us - 53.1 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile | 8.01 ms | 181 us (180 us - 189 us) | 135 us (131 us - 142 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile fast | 7.05 ms | 171 us (168 us - 367 us) | 128 us (127 us - 133 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem | 2.26 ms | 1.07 ms (1.07 ms - 1.09 ms) | 675 us (670 us - 699 us) |
| repetition-L17-r17-d2-dep-p0.001 | frame_compile | 14.9 ms | 940 us (936 us - 953 us) | 119 us (107 us - 589 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem_compile | 394 us | 247 us (245 us - 251 us) | 159 us (159 us - 162 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile | 7.46 ms | 471 us (458 us - 473 us) | 361 us (356 us - 370 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile fast | 7.34 ms | 475 us (464 us - 751 us) | 372 us (365 us - 385 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem | 7.78 ms | 3.89 ms (3.88 ms - 3.94 ms) | 2.64 ms (2.63 ms - 3.09 ms) |
| repetition-L33-r33-d2-dep-p0.001 | frame_compile | 16.8 ms | 1.69 ms (1.66 ms - 1.72 ms) | 172 us (161 us - 626 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem_compile | 1.23 ms | 851 us (848 us - 886 us) | 565 us (565 us - 571 us) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile | 8.61 ms | 1.63 ms (1.62 ms - 1.69 ms) | 1.32 ms (1.31 ms - 1.33 ms) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile fast | 8.62 ms | 1.61 ms (1.58 ms - 1.73 ms) | 1.32 ms (1.32 ms - 1.33 ms) |
| repetition-L65-r65-d2-dep-p0.001 | dem | 29.2 ms | 17.2 ms (17 ms - 18.1 ms) | 10.7 ms (10.7 ms - 12.5 ms) |
| repetition-L65-r65-d2-dep-p0.001 | frame_compile | 24.4 ms | 4.44 ms (4.29 ms - 5.87 ms) | 358 us (349 us - 912 us) |
| repetition-L65-r65-d2-dep-p0.001 | dem_compile | 3.65 ms | 3.38 ms (3.32 ms - 3.38 ms) | 2.2 ms (2.2 ms - 2.21 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile | 13.2 ms | 6.25 ms (6.17 ms - 6.27 ms) | 5.1 ms (5.07 ms - 5.14 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile fast | 14 ms | 6.73 ms (6.7 ms - 6.84 ms) | 5.66 ms (5.64 ms - 5.69 ms) |
| repetition-L101-r101-d2-dep-p0.001 | dem | 68 ms | 48.5 ms (48.5 ms - 49.4 ms) | 33.9 ms (33.9 ms - 37.1 ms) |
| repetition-L101-r101-d2-dep-p0.001 | frame_compile | 34.6 ms | 9.55 ms (9.4 ms - 10.2 ms) | 700 us (688 us - 1.91 ms) |
| repetition-L101-r101-d2-dep-p0.001 | dem_compile | 8.81 ms | 8.43 ms (8.37 ms - 8.56 ms) | 5.43 ms (5.41 ms - 5.46 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile | 25.3 ms | 17.1 ms (16.3 ms - 17.5 ms) | 13.1 ms (13 ms - 13.1 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile fast | 25.3 ms | 17 ms (17 ms - 17.1 ms) | 14.7 ms (14.7 ms - 14.9 ms) |
<!-- END suite:stim -->

## xtim at q = 2: per-Pauli and biased channels, DEM lines, speed

<!-- BEGIN suite:xtim -->
Run 2026-12-15T08:56:03 to 2026-12-15T09:00:10: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/1.0/1.0 at the start and 1.2/1.1/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. sdim from commit 021b640fa28e.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 021b640fa28e2e01efe05bb4f49e702e98f7b6d4
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0, xtim_commit 112136dcacde

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: every column's non-zero rate, every pair's joint non-zero rate, for 2 < q <= 16 every non-zero value of every column, and for q > 2 the joint values: the rate of D_i + c D_j != 0 (mod q) for every pair that is non-zero together on either side, with every c in 1..q-1 at q <= 16 and c = 1, -1, 2 at larger q. Columns and pairs that are zero on both sides are not tested. At q = 2 only the rates and joint rates apply. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). `xtim twirl` is xtim's twirl record sampler, which draws each noise channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler (`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `dep` is stim-style circuit noise (DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.

Verdicts: 48 agree (of 48 comparisons).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | samplers | verdict | tests | max abs z | threshold | mean z^2 | shots | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 45 | 2.39 | 4.24 | 1.37 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 45 | 2.71 | 4.24 | 1.39 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 45 | 3.29 | 4.24 | 0.98 | 1,000,000 / 1,000,000 | 0.0430 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.79 | 4.24 | 1.08 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 45 | 1.79 | 4.24 | 0.73 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 45 | 1.82 | 4.24 | 0.70 | 1,000,000 / 1,000,000 | 0.0653 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 45 | 2.03 | 4.24 | 0.62 | 1,000,000 / 1,000,000 | 0.0652 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.44 | 4.24 | 0.65 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.59 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.91 | 4.67 | 1.04 | 1,000,000 / 1,000,000 | 0.0667 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.06 | 4.67 | 0.96 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.67 | 4.67 | 0.93 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 3.50 | 4.67 | 1.30 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.35 | 4.67 | 1.35 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.05 | 4.67 | 1.13 | 1,000,000 / 1,000,000 | 0.1095 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 4.19 | 4.67 | 1.50 | 1,000,000 / 1,000,000 | 0.1096 | 4.4e-04 | 2.9e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 703 | 2.84 | 4.82 | 0.95 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 703 | 2.94 | 4.82 | 0.94 | 1,000,000 / 1,000,000 | 0.0650 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 703 | 3.08 | 4.82 | 0.97 | 1,000,000 / 1,000,000 | 0.0650 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.24 | 4.82 | 1.07 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 703 | 3.70 | 4.82 | 1.06 | 1,000,000 / 1,000,000 | 0.1188 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 703 | 2.85 | 4.82 | 1.02 | 1,000,000 / 1,000,000 | 0.1189 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 703 | 2.93 | 4.82 | 1.04 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.31 | 4.82 | 0.89 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.64 | 4.67 | 0.90 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.09 | 4.67 | 1.01 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.72 | 4.67 | 0.98 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.88 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0464 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.98 | 4.67 | 1.17 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.12 | 4.67 | 1.06 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.60 | 4.67 | 0.94 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.99 | 4.67 | 1.02 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 4.71 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 3.86 | 5.27 | 1.03 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 3.63 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 4.69 | 5.27 | 0.97 | 1,000,000 / 1,000,000 | 0.0694 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 3.64 | 5.27 | 0.91 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 4.13 | 5.27 | 0.93 | 1,000,000 / 1,000,000 | 0.1359 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 4.14 | 5.27 | 1.00 | 1,000,000 / 1,000,000 | 0.1359 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 3.65 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 3.73 | 5.45 | 0.96 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 4.79 | 5.45 | 1.04 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.04 | 5.45 | 0.99 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 3.99 | 5.45 | 0.95 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 4.16 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 4.30 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.25 | 5.45 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 4.29 | 5.45 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |

DEM lines. sdim's lines are `DetectorErrorModel.to_lines()` (each with the probability that it moves the outcome); xtim's are the `error(p)` lines of `detector_error_model_text()` (exact: no approximation of disjoint errors, no decomposition). The lines of each tool are grouped by symptom and the lines of a group combined as independent events (p + q - 2pq). `only` counts symptoms that one tool has and the other does not; the differences are over the common symptoms, relative to xtim's probability.

Verdicts: 12 equal (of 12 circuits).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | verdict | lines sdim / xtim | symptoms sdim / xtim | common | only sdim / only xtim | largest p only in sdim / xtim | max abs diff | max rel diff | sdim empty-symptom p |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.61e-16 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.45e-16 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 / 159 | 159 / 159 | 159 | 0 / 0 | 0.00e+00 / 0.00e+00 | 5.55e-17 | 1.27e-15 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 / 221 | 221 / 221 | 221 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 / 283 | 283 / 283 | 283 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 1.27e-15 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 / 431 | 431 / 431 | 431 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.08e-17 | 6.48e-16 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.61e-16 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.45e-16 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 / 1075 | 1075 / 1075 | 1075 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.11e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 / 1679 | 1679 / 1679 | 1679 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 / 1995 | 1995 / 1995 | 1995 | 0 / 0 | 0.00e+00 / 0.00e+00 | 5.55e-17 | 1.27e-15 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 / 3235 | 3235 / 3235 | 3235 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.08e-17 | 6.48e-16 | 0.00e+00 |

Both DEMs are exact, so after merging by symptom the probabilities should agree to rounding. A mechanism that is uniform on a group of 2^k Paulis and fires with probability pi is exactly 2^k - 1 independent lines, one per non-identity element, each with probability q where (1 - 2q)^(2^(k-1)) = 1 - pi. stim's format, which xtim writes, splits DEPOLARIZE1, DEPOLARIZE2 and PAULI_CHANNEL_1 into such independent lines. sdim splits the biased channel into subgroup mechanisms by a Moebius inversion of the channel's Fourier transform (xtim also solves each channel exactly from its Fourier coefficients): here one uniform on {I, Z} and one uniform on the whole group, and none on {I, X}, whose rate is 0 because px = py. `to_lines` writes each as its independent lines.


xtim's decomposed DEM (`decompose_errors=True`, the form a matching decoder reads): each line's `^`-separated parts are XORed back into one symptom and compared with the plain DEM the same way.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | composed parts = plain DEM | lines | lines split by ^ | most parts | max rel diff |
|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 | 63 | 3 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 | 113 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 | 117 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 | 249 | 3 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 | 525 | 3 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 | 1101 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 | 993 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 | 2197 | 3 | 0.00e+00 |

Speed at p = 0.001, 1 thread per tool. Each cell is the median of the timed runs after a warm-up, with the minimum and maximum. `sdim / xtim` is the ratio of the medians: above 1 xtim is faster, below 1 sdim is faster. xtim's samplers return bit-packed bytes (stim's b8 order); sdim's return one byte per value. `xtim + unpack` adds the time of `numpy.unpackbits` to one byte per value. xtim's `build` is `xtim.Circuit(to_stim_text(ir))` (writing the text and parsing it); sdim's builds an `sdim.Circuit` from the IR. `dem` is xtim's `detector_error_model_text()` (the stim-format text) and sdim's `DetectorErrorModel.from_circuit`. xtim's frame sampler is its twirl record sampler (self-check off), sdim's its compiled `Program`; xtim's DEM sampler is `XdemSampler` with `status=False, compute_cspace=False`, sdim's `DetectorErrorModel.compile_sampler`. The compile steps include one sampled shot.

- `build`: xtim faster on 0 of 38 circuits, sdim on 38; sdim / xtim from 0.574 to 0.962.
- `dem`: xtim faster on 19 of 38 circuits, sdim on 19; sdim / xtim from 0.333 to 8.71.
- `frame_compile`: xtim faster on 5 of 38 circuits, sdim on 33; sdim / xtim from 0.0448 to 4.24.
- `frame_sample`: xtim faster on 36 of 38 circuits, sdim on 2; sdim / xtim from 0.945 to 5.62.
- `dem_compile`: xtim faster on 8 of 38 circuits, sdim on 30; sdim / xtim from 0.286 to 2.14.
- `dem_sample`: xtim faster on 36 of 38 circuits, sdim on 2; sdim / xtim from 0.404 to 4.84.


#### build


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 109 us (106 us - 116 us) | 114 us (112 us - 122 us) | 0.957 |
| biased | repetition d=9 | 428 us (417 us - 514 us) | 608 us (538 us - 1.26 ms) | 0.703 |
| biased | repetition d=27 | 2.64 ms (2.63 ms - 2.64 ms) | 3.44 ms (3.4 ms - 3.55 ms) | 0.768 |
| biased | repetition d=81 | 21.2 ms (21 ms - 35.1 ms) | 27.2 ms (27.2 ms - 27.5 ms) | 0.778 |
| biased | rotated d=3 | 212 us (206 us - 224 us) | 284 us (272 us - 340 us) | 0.745 |
| biased | rotated d=5 | 551 us (545 us - 663 us) | 861 us (847 us - 1.12 ms) | 0.64 |
| biased | rotated d=7 | 1.24 ms (1.22 ms - 1.25 ms) | 2.03 ms (2.02 ms - 2.07 ms) | 0.608 |
| biased | rotated d=9 | 2.44 ms (2.43 ms - 2.45 ms) | 4.16 ms (4.14 ms - 4.21 ms) | 0.586 |
| biased | rotated d=11 | 4.26 ms (4.25 ms - 4.29 ms) | 7.42 ms (7.4 ms - 7.43 ms) | 0.574 |
| biased | rotated d=13 | 7.02 ms (7.01 ms - 22.7 ms) | 11.9 ms (11.9 ms - 12 ms) | 0.589 |
| biased | rotated d=15 | 10.8 ms (10.6 ms - 11.1 ms) | 18.2 ms (17.9 ms - 21.2 ms) | 0.594 |
| biased | rotated d=17 | 16.1 ms (15.8 ms - 16.2 ms) | 26.2 ms (26.1 ms - 30.1 ms) | 0.613 |
| biased | rotated d=19 | 22.2 ms (22.1 ms - 35.9 ms) | 36.3 ms (36.2 ms - 36.6 ms) | 0.611 |
| biased | unrotated d=3 | 244 us (240 us - 259 us) | 346 us (341 us - 351 us) | 0.706 |
| biased | unrotated d=5 | 771 us (766 us - 989 us) | 1.29 ms (1.27 ms - 1.29 ms) | 0.598 |
| biased | unrotated d=7 | 2.03 ms (2.02 ms - 2.03 ms) | 3.43 ms (3.38 ms - 3.44 ms) | 0.591 |
| biased | unrotated d=9 | 4.21 ms (4.2 ms - 4.31 ms) | 7.15 ms (7.13 ms - 7.25 ms) | 0.589 |
| biased | unrotated d=11 | 7.58 ms (7.54 ms - 25.1 ms) | 13.1 ms (13 ms - 13.2 ms) | 0.579 |
| biased | unrotated d=13 | 12.8 ms (12.7 ms - 12.9 ms) | 21.8 ms (21.6 ms - 25.4 ms) | 0.589 |
| dep | repetition d=3 | 89.4 us (86 us - 95 us) | 92.9 us (89.9 us - 103 us) | 0.962 |
| dep | repetition d=9 | 371 us (370 us - 378 us) | 466 us (460 us - 956 us) | 0.797 |
| dep | repetition d=27 | 2.49 ms (2.48 ms - 2.56 ms) | 3.28 ms (3.21 ms - 3.35 ms) | 0.76 |
| dep | repetition d=81 | 20.9 ms (20.8 ms - 34.3 ms) | 26.5 ms (26.5 ms - 26.9 ms) | 0.788 |
| dep | rotated d=3 | 172 us (169 us - 184 us) | 238 us (230 us - 406 us) | 0.726 |
| dep | rotated d=5 | 488 us (483 us - 590 us) | 797 us (781 us - 992 us) | 0.612 |
| dep | rotated d=7 | 1.14 ms (1.13 ms - 1.24 ms) | 1.94 ms (1.92 ms - 1.96 ms) | 0.589 |
| dep | rotated d=9 | 2.37 ms (2.36 ms - 2.39 ms) | 4.03 ms (4.02 ms - 4.08 ms) | 0.588 |
| dep | rotated d=11 | 4.15 ms (4.14 ms - 4.17 ms) | 7.12 ms (7.1 ms - 7.18 ms) | 0.583 |
| dep | rotated d=13 | 7.07 ms (6.86 ms - 22.9 ms) | 11.9 ms (11.9 ms - 12 ms) | 0.594 |
| dep | rotated d=15 | 10.7 ms (10.5 ms - 11.1 ms) | 17.7 ms (17.6 ms - 21.1 ms) | 0.603 |
| dep | rotated d=17 | 16.2 ms (16.1 ms - 16.7 ms) | 26.1 ms (26 ms - 29.7 ms) | 0.621 |
| dep | rotated d=19 | 22.6 ms (22.3 ms - 37.1 ms) | 35.8 ms (35.7 ms - 36.1 ms) | 0.631 |
| dep | unrotated d=3 | 205 us (203 us - 219 us) | 301 us (291 us - 317 us) | 0.681 |
| dep | unrotated d=5 | 733 us (727 us - 749 us) | 1.21 ms (1.19 ms - 1.22 ms) | 0.605 |
| dep | unrotated d=7 | 1.96 ms (1.95 ms - 1.98 ms) | 3.29 ms (3.27 ms - 3.36 ms) | 0.594 |
| dep | unrotated d=9 | 4.11 ms (4.1 ms - 4.16 ms) | 6.99 ms (6.97 ms - 7.06 ms) | 0.588 |
| dep | unrotated d=11 | 7.55 ms (7.52 ms - 23.4 ms) | 12.9 ms (12.9 ms - 13.5 ms) | 0.584 |
| dep | unrotated d=13 | 12.8 ms (12.7 ms - 12.9 ms) | 21.6 ms (21.5 ms - 25.1 ms) | 0.593 |

#### dem


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 948 us (940 us - 976 us) | 109 us (105 us - 121 us) | 8.71 |
| biased | repetition d=9 | 3.08 ms (3.06 ms - 3.11 ms) | 517 us (479 us - 548 us) | 5.96 |
| biased | repetition d=27 | 16.4 ms (16.3 ms - 16.6 ms) | 4.42 ms (4.24 ms - 4.45 ms) | 3.71 |
| biased | repetition d=81 | 129 ms (128 ms - 132 ms) | 33 ms (32.9 ms - 33.2 ms) | 3.92 |
| biased | rotated d=3 | 2.09 ms (2.08 ms - 2.12 ms) | 361 us (353 us - 589 us) | 5.8 |
| biased | rotated d=5 | 5.57 ms (5.55 ms - 5.63 ms) | 1.58 ms (1.54 ms - 1.65 ms) | 3.52 |
| biased | rotated d=7 | 12.7 ms (12.7 ms - 12.8 ms) | 3.85 ms (3.82 ms - 4.3 ms) | 3.31 |
| biased | rotated d=9 | 25.3 ms (24.9 ms - 25.6 ms) | 9.8 ms (9.7 ms - 9.94 ms) | 2.58 |
| biased | rotated d=11 | 44.5 ms (44.3 ms - 45.1 ms) | 17.4 ms (16.5 ms - 18.6 ms) | 2.55 |
| biased | rotated d=13 | 76.2 ms (74.2 ms - 76.9 ms) | 29.5 ms (29.2 ms - 29.5 ms) | 2.59 |
| biased | rotated d=15 | 116 ms (114 ms - 118 ms) | 46.7 ms (46.3 ms - 50.4 ms) | 2.49 |
| biased | rotated d=17 | 173 ms (171 ms - 179 ms) | 66.8 ms (65.3 ms - 67.3 ms) | 2.59 |
| biased | rotated d=19 | 247 ms (241 ms - 251 ms) | 99.4 ms (98.8 ms - 101 ms) | 2.49 |
| biased | unrotated d=3 | 2.49 ms (2.48 ms - 2.51 ms) | 496 us (478 us - 515 us) | 5.01 |
| biased | unrotated d=5 | 7.94 ms (7.93 ms - 7.95 ms) | 2.74 ms (2.73 ms - 2.91 ms) | 2.9 |
| biased | unrotated d=7 | 20.2 ms (20 ms - 21.2 ms) | 7.85 ms (7.64 ms - 7.99 ms) | 2.57 |
| biased | unrotated d=9 | 43.3 ms (43.1 ms - 44.4 ms) | 16.7 ms (16.6 ms - 18.3 ms) | 2.6 |
| biased | unrotated d=11 | 83.8 ms (83 ms - 86.2 ms) | 32.3 ms (30.6 ms - 33.3 ms) | 2.6 |
| biased | unrotated d=13 | 142 ms (140 ms - 146 ms) | 57.4 ms (56.6 ms - 58.1 ms) | 2.47 |
| dep | repetition d=3 | 65 us (62.2 us - 73.4 us) | 108 us (104 us - 120 us) | 0.6 |
| dep | repetition d=9 | 327 us (324 us - 343 us) | 511 us (491 us - 619 us) | 0.64 |
| dep | repetition d=27 | 2.6 ms (2.58 ms - 2.81 ms) | 4.34 ms (4.22 ms - 4.46 ms) | 0.601 |
| dep | repetition d=81 | 29.2 ms (29.2 ms - 29.5 ms) | 37.1 ms (35.9 ms - 37.2 ms) | 0.786 |
| dep | rotated d=3 | 191 us (181 us - 197 us) | 409 us (391 us - 589 us) | 0.465 |
| dep | rotated d=5 | 789 us (778 us - 816 us) | 2.06 ms (1.95 ms - 2.09 ms) | 0.382 |
| dep | rotated d=7 | 2.1 ms (2.08 ms - 2.1 ms) | 5.65 ms (5.61 ms - 5.71 ms) | 0.371 |
| dep | rotated d=9 | 4.45 ms (4.42 ms - 4.67 ms) | 12.9 ms (12.1 ms - 13.1 ms) | 0.345 |
| dep | rotated d=11 | 9.64 ms (9.59 ms - 10.1 ms) | 25.5 ms (25.1 ms - 25.7 ms) | 0.378 |
| dep | rotated d=13 | 17.5 ms (17.4 ms - 17.9 ms) | 42.7 ms (42.4 ms - 43.6 ms) | 0.409 |
| dep | rotated d=15 | 30 ms (29.3 ms - 31 ms) | 65.2 ms (62 ms - 66.5 ms) | 0.46 |
| dep | rotated d=17 | 46.6 ms (46.3 ms - 46.7 ms) | 95.2 ms (90.6 ms - 95.5 ms) | 0.489 |
| dep | rotated d=19 | 65.8 ms (65.4 ms - 66.6 ms) | 139 ms (139 ms - 141 ms) | 0.472 |
| dep | unrotated d=3 | 269 us (262 us - 277 us) | 654 us (578 us - 893 us) | 0.412 |
| dep | unrotated d=5 | 1.29 ms (1.29 ms - 1.3 ms) | 3.87 ms (3.4 ms - 3.88 ms) | 0.333 |
| dep | unrotated d=7 | 3.67 ms (3.66 ms - 3.87 ms) | 10.7 ms (10.4 ms - 10.9 ms) | 0.344 |
| dep | unrotated d=9 | 9.81 ms (9.73 ms - 10.2 ms) | 25.5 ms (25.3 ms - 26.3 ms) | 0.385 |
| dep | unrotated d=11 | 19.8 ms (19.8 ms - 20.3 ms) | 46.3 ms (45.7 ms - 46.8 ms) | 0.428 |
| dep | unrotated d=13 | 38 ms (37.5 ms - 38.2 ms) | 82.4 ms (81.8 ms - 82.9 ms) | 0.461 |

#### frame_compile


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 836 us (816 us - 860 us) | 197 us (186 us - 213 us) | 4.24 |
| biased | repetition d=9 | 1.38 ms (1.37 ms - 1.81 ms) | 816 us (786 us - 872 us) | 1.69 |
| biased | repetition d=27 | 3.23 ms (3.22 ms - 3.26 ms) | 6.09 ms (6.04 ms - 6.21 ms) | 0.531 |
| biased | repetition d=81 | 20.6 ms (20.5 ms - 21.2 ms) | 64.1 ms (64 ms - 64.5 ms) | 0.322 |
| biased | rotated d=3 | 1.06 ms (1.05 ms - 1.16 ms) | 580 us (557 us - 612 us) | 1.83 |
| biased | rotated d=5 | 1.86 ms (1.84 ms - 1.87 ms) | 2.07 ms (2.05 ms - 2.35 ms) | 0.9 |
| biased | rotated d=7 | 2.72 ms (2.71 ms - 2.73 ms) | 5.41 ms (5.39 ms - 5.66 ms) | 0.503 |
| biased | rotated d=9 | 4.93 ms (4.88 ms - 5.09 ms) | 11.9 ms (11.9 ms - 12 ms) | 0.413 |
| biased | rotated d=11 | 7.67 ms (7.49 ms - 7.76 ms) | 23.2 ms (23 ms - 24.2 ms) | 0.33 |
| biased | rotated d=13 | 11.8 ms (11.5 ms - 48.5 ms) | 38 ms (37.9 ms - 39.1 ms) | 0.312 |
| biased | rotated d=15 | 17 ms (17 ms - 17.9 ms) | 62.6 ms (62.1 ms - 64 ms) | 0.272 |
| biased | rotated d=17 | 24.4 ms (24.4 ms - 80.7 ms) | 100 ms (99.9 ms - 101 ms) | 0.244 |
| biased | rotated d=19 | 35.2 ms (35.1 ms - 35.5 ms) | 155 ms (154 ms - 156 ms) | 0.227 |
| biased | unrotated d=3 | 1.16 ms (1.13 ms - 1.24 ms) | 791 us (772 us - 828 us) | 1.47 |
| biased | unrotated d=5 | 2.4 ms (2.38 ms - 2.4 ms) | 3.39 ms (3.37 ms - 3.56 ms) | 0.708 |
| biased | unrotated d=7 | 3.62 ms (3.58 ms - 3.69 ms) | 9.64 ms (9.62 ms - 9.68 ms) | 0.375 |
| biased | unrotated d=9 | 7.77 ms (7.67 ms - 7.97 ms) | 22.8 ms (22.7 ms - 22.9 ms) | 0.341 |
| biased | unrotated d=11 | 17.2 ms (17.2 ms - 17.7 ms) | 43.7 ms (43.4 ms - 44 ms) | 0.394 |
| biased | unrotated d=13 | 28.5 ms (28.2 ms - 28.6 ms) | 81.1 ms (81 ms - 82.1 ms) | 0.351 |
| dep | repetition d=3 | 231 us (215 us - 242 us) | 230 us (210 us - 335 us) | 1 |
| dep | repetition d=9 | 353 us (336 us - 363 us) | 1.08 ms (1.06 ms - 1.12 ms) | 0.326 |
| dep | repetition d=27 | 1.37 ms (1.35 ms - 1.44 ms) | 8.78 ms (8.77 ms - 9.26 ms) | 0.156 |
| dep | repetition d=81 | 8.78 ms (8.51 ms - 9.51 ms) | 106 ms (105 ms - 107 ms) | 0.083 |
| dep | rotated d=3 | 275 us (261 us - 289 us) | 759 us (728 us - 807 us) | 0.363 |
| dep | rotated d=5 | 422 us (412 us - 436 us) | 3.23 ms (2.89 ms - 3.36 ms) | 0.131 |
| dep | rotated d=7 | 1.33 ms (1.32 ms - 1.48 ms) | 7.79 ms (7.74 ms - 7.84 ms) | 0.17 |
| dep | rotated d=9 | 1.79 ms (1.78 ms - 1.81 ms) | 17.2 ms (17.1 ms - 18.8 ms) | 0.104 |
| dep | rotated d=11 | 2.67 ms (2.67 ms - 2.87 ms) | 36.6 ms (36.2 ms - 36.8 ms) | 0.0731 |
| dep | rotated d=13 | 3.78 ms (3.72 ms - 3.85 ms) | 59.4 ms (58 ms - 62.5 ms) | 0.0637 |
| dep | rotated d=15 | 5.46 ms (5.42 ms - 6.02 ms) | 98.3 ms (97.4 ms - 99.3 ms) | 0.0555 |
| dep | rotated d=17 | 7.63 ms (7.58 ms - 8.44 ms) | 159 ms (159 ms - 160 ms) | 0.0479 |
| dep | rotated d=19 | 10.8 ms (10.8 ms - 12.7 ms) | 242 ms (241 ms - 242 ms) | 0.0448 |
| dep | unrotated d=3 | 304 us (280 us - 310 us) | 1.05 ms (1.03 ms - 1.15 ms) | 0.289 |
| dep | unrotated d=5 | 604 us (593 us - 611 us) | 4.89 ms (4.87 ms - 5.08 ms) | 0.123 |
| dep | unrotated d=7 | 1.67 ms (1.64 ms - 1.68 ms) | 14.3 ms (14 ms - 15.3 ms) | 0.117 |
| dep | unrotated d=9 | 2.69 ms (2.69 ms - 2.72 ms) | 37.5 ms (35.6 ms - 37.9 ms) | 0.0717 |
| dep | unrotated d=11 | 4.5 ms (4.42 ms - 29.9 ms) | 67.7 ms (67.3 ms - 72.1 ms) | 0.0665 |
| dep | unrotated d=13 | 6.74 ms (6.65 ms - 7.51 ms) | 130 ms (129 ms - 131 ms) | 0.0518 |

#### frame_sample


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition d=3 | 15.1 ns (15 ns - 16.4 ns) | 15.2 ns (15.1 ns - 15.2 ns) | 24.4 ns | 0.998 |
| biased | repetition d=9 | 39.4 ns (39.4 ns - 39.5 ns) | 20.5 ns (20.5 ns - 21.9 ns) | 33.1 ns | 1.93 |
| biased | repetition d=27 | 234 ns (234 ns - 235 ns) | 62.6 ns (62.4 ns - 67.5 ns) | 177 ns | 3.74 |
| biased | repetition d=81 | 2.4 us (2.39 us - 2.4 us) | 426 ns (425 ns - 473 ns) | 1.29 us | 5.62 |
| biased | rotated d=3 | 32.4 ns (32.3 ns - 34.3 ns) | 21.1 ns (21 ns - 22.2 ns) | 30.9 ns | 1.54 |
| biased | rotated d=5 | 84.9 ns (84.7 ns - 85.7 ns) | 51.4 ns (51.3 ns - 53.3 ns) | 66 ns | 1.65 |
| biased | rotated d=7 | 198 ns (197 ns - 198 ns) | 122 ns (122 ns - 127 ns) | 148 ns | 1.62 |
| biased | rotated d=9 | 417 ns (416 ns - 418 ns) | 257 ns (256 ns - 263 ns) | 366 ns | 1.62 |
| biased | rotated d=11 | 771 ns (769 ns - 777 ns) | 471 ns (469 ns - 480 ns) | 659 ns | 1.64 |
| biased | rotated d=13 | 1.32 us (1.32 us - 1.34 us) | 780 ns (779 ns - 804 ns) | 1.08 us | 1.69 |
| biased | rotated d=15 | 2.04 us (2.03 us - 2.05 us) | 1.23 us (1.22 us - 1.26 us) | 1.68 us | 1.66 |
| biased | rotated d=17 | 3.27 us (3.26 us - 3.28 us) | 1.79 us (1.79 us - 1.82 us) | 2.44 us | 1.83 |
| biased | rotated d=19 | 4.56 us (4.55 us - 4.57 us) | 2.62 us (2.62 us - 2.69 us) | 3.54 us | 1.74 |
| biased | unrotated d=3 | 30.1 ns (29.9 ns - 30.5 ns) | 25.3 ns (25.2 ns - 26.5 ns) | 37.3 ns | 1.19 |
| biased | unrotated d=5 | 121 ns (121 ns - 121 ns) | 78.3 ns (77.9 ns - 81.1 ns) | 97.2 ns | 1.55 |
| biased | unrotated d=7 | 348 ns (346 ns - 349 ns) | 215 ns (215 ns - 219 ns) | 307 ns | 1.61 |
| biased | unrotated d=9 | 812 ns (811 ns - 822 ns) | 467 ns (467 ns - 478 ns) | 656 ns | 1.74 |
| biased | unrotated d=11 | 1.49 us (1.48 us - 1.5 us) | 874 ns (873 ns - 902 ns) | 1.21 us | 1.7 |
| biased | unrotated d=13 | 2.65 us (2.64 us - 2.66 us) | 1.46 us (1.46 us - 1.5 us) | 2.01 us | 1.81 |
| dep | repetition d=3 | 14.7 ns (14.7 ns - 15.9 ns) | 15.5 ns (15.5 ns - 15.6 ns) | 24.7 ns | 0.945 |
| dep | repetition d=9 | 35.6 ns (35.6 ns - 35.8 ns) | 24.7 ns (24.7 ns - 26.6 ns) | 37.2 ns | 1.44 |
| dep | repetition d=27 | 194 ns (194 ns - 194 ns) | 98.3 ns (98.1 ns - 105 ns) | 213 ns | 1.98 |
| dep | repetition d=81 | 1.85 us (1.85 us - 1.9 us) | 789 ns (782 ns - 847 ns) | 1.65 us | 2.35 |
| dep | rotated d=3 | 29.7 ns (29.7 ns - 32.4 ns) | 19 ns (18.9 ns - 20.5 ns) | 28.9 ns | 1.56 |
| dep | rotated d=5 | 70.7 ns (70.3 ns - 72.4 ns) | 40.7 ns (40.5 ns - 42.3 ns) | 55.3 ns | 1.74 |
| dep | rotated d=7 | 153 ns (153 ns - 153 ns) | 90 ns (89.9 ns - 93.7 ns) | 116 ns | 1.7 |
| dep | rotated d=9 | 333 ns (332 ns - 335 ns) | 186 ns (186 ns - 193 ns) | 282 ns | 1.79 |
| dep | rotated d=11 | 579 ns (578 ns - 581 ns) | 351 ns (350 ns - 362 ns) | 540 ns | 1.65 |
| dep | rotated d=13 | 1.01 us (1.01 us - 1.02 us) | 577 ns (576 ns - 603 ns) | 865 ns | 1.75 |
| dep | rotated d=15 | 1.52 us (1.52 us - 1.54 us) | 892 ns (888 ns - 922 ns) | 1.34 us | 1.71 |
| dep | rotated d=17 | 2.39 us (2.38 us - 2.4 us) | 1.31 us (1.3 us - 1.38 us) | 1.97 us | 1.83 |
| dep | rotated d=19 | 3.25 us (3.24 us - 3.3 us) | 1.89 us (1.87 us - 2 us) | 2.8 us | 1.73 |
| dep | unrotated d=3 | 25.6 ns (25.5 ns - 25.9 ns) | 21.4 ns (21.4 ns - 22.7 ns) | 33.4 ns | 1.2 |
| dep | unrotated d=5 | 100 ns (100 ns - 100 ns) | 59.6 ns (59.5 ns - 61.7 ns) | 78.4 ns | 1.68 |
| dep | unrotated d=7 | 271 ns (271 ns - 272 ns) | 158 ns (158 ns - 164 ns) | 251 ns | 1.71 |
| dep | unrotated d=9 | 617 ns (616 ns - 626 ns) | 350 ns (349 ns - 361 ns) | 527 ns | 1.76 |
| dep | unrotated d=11 | 1.12 us (1.11 us - 1.12 us) | 637 ns (636 ns - 666 ns) | 964 ns | 1.76 |
| dep | unrotated d=13 | 1.99 us (1.98 us - 2.02 us) | 1.07 us (1.07 us - 1.12 us) | 1.61 us | 1.86 |

#### dem_compile


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 30.1 us (29.5 us - 31.5 us) | 14.1 us (13.1 us - 17.6 us) | 2.14 |
| biased | repetition d=9 | 80.8 us (80.1 us - 81.8 us) | 56.8 us (52.6 us - 165 us) | 1.42 |
| biased | repetition d=27 | 426 us (416 us - 429 us) | 440 us (424 us - 621 us) | 0.968 |
| biased | repetition d=81 | 3.53 ms (3.51 ms - 3.6 ms) | 4.15 ms (4.15 ms - 4.15 ms) | 0.852 |
| biased | rotated d=3 | 75.2 us (74.5 us - 76.7 us) | 58.6 us (55.8 us - 71 us) | 1.28 |
| biased | rotated d=5 | 255 us (250 us - 361 us) | 304 us (298 us - 428 us) | 0.839 |
| biased | rotated d=7 | 668 us (658 us - 677 us) | 878 us (866 us - 899 us) | 0.76 |
| biased | rotated d=9 | 1.39 ms (1.39 ms - 1.45 ms) | 1.99 ms (1.98 ms - 2 ms) | 0.699 |
| biased | rotated d=11 | 2.65 ms (2.58 ms - 2.95 ms) | 3.57 ms (3.56 ms - 3.59 ms) | 0.742 |
| biased | rotated d=13 | 4.43 ms (4.39 ms - 4.46 ms) | 6.03 ms (6.02 ms - 6.11 ms) | 0.734 |
| biased | rotated d=15 | 7.53 ms (7.39 ms - 7.6 ms) | 9.26 ms (9.24 ms - 9.27 ms) | 0.814 |
| biased | rotated d=17 | 11.3 ms (11.2 ms - 11.4 ms) | 13.5 ms (13.5 ms - 13.5 ms) | 0.839 |
| biased | rotated d=19 | 17 ms (17 ms - 17.5 ms) | 20.7 ms (20.7 ms - 20.8 ms) | 0.82 |
| biased | unrotated d=3 | 101 us (98.9 us - 102 us) | 82.4 us (79.5 us - 95.9 us) | 1.23 |
| biased | unrotated d=5 | 413 us (402 us - 415 us) | 521 us (514 us - 556 us) | 0.793 |
| biased | unrotated d=7 | 1.17 ms (1.15 ms - 1.36 ms) | 1.59 ms (1.59 ms - 1.67 ms) | 0.733 |
| biased | unrotated d=9 | 2.6 ms (2.53 ms - 2.62 ms) | 3.55 ms (3.54 ms - 3.56 ms) | 0.733 |
| biased | unrotated d=11 | 5.02 ms (5 ms - 5.2 ms) | 6.62 ms (6.61 ms - 6.74 ms) | 0.759 |
| biased | unrotated d=13 | 9.21 ms (9.19 ms - 9.38 ms) | 11.2 ms (11.2 ms - 11.2 ms) | 0.821 |
| dep | repetition d=3 | 23.9 us (22.8 us - 25.5 us) | 14.9 us (13.4 us - 18.2 us) | 1.61 |
| dep | repetition d=9 | 87.2 us (85.2 us - 93.6 us) | 53.3 us (50.1 us - 58.7 us) | 1.63 |
| dep | repetition d=27 | 577 us (566 us - 595 us) | 429 us (424 us - 442 us) | 1.35 |
| dep | repetition d=81 | 5.09 ms (5.04 ms - 42.7 ms) | 3.87 ms (3.85 ms - 3.88 ms) | 1.32 |
| dep | rotated d=3 | 45.6 us (43.1 us - 51.4 us) | 80.6 us (77.8 us - 93.1 us) | 0.565 |
| dep | rotated d=5 | 182 us (181 us - 205 us) | 466 us (461 us - 484 us) | 0.391 |
| dep | rotated d=7 | 469 us (468 us - 472 us) | 1.45 ms (1.44 ms - 1.75 ms) | 0.324 |
| dep | rotated d=9 | 995 us (972 us - 1.01 ms) | 3.19 ms (3.19 ms - 3.26 ms) | 0.312 |
| dep | rotated d=11 | 1.78 ms (1.77 ms - 1.79 ms) | 6.04 ms (6.03 ms - 6.05 ms) | 0.295 |
| dep | rotated d=13 | 3.09 ms (3.02 ms - 3.32 ms) | 10.2 ms (10.2 ms - 10.3 ms) | 0.302 |
| dep | rotated d=15 | 4.8 ms (4.79 ms - 5.03 ms) | 15.9 ms (15.9 ms - 16 ms) | 0.301 |
| dep | rotated d=17 | 7.75 ms (7.72 ms - 7.78 ms) | 24 ms (24 ms - 24.1 ms) | 0.323 |
| dep | rotated d=19 | 12.7 ms (11.9 ms - 13 ms) | 37.2 ms (37.2 ms - 37.2 ms) | 0.34 |
| dep | unrotated d=3 | 76 us (73.9 us - 79.4 us) | 142 us (130 us - 160 us) | 0.536 |
| dep | unrotated d=5 | 298 us (295 us - 531 us) | 848 us (838 us - 861 us) | 0.351 |
| dep | unrotated d=7 | 804 us (799 us - 852 us) | 2.82 ms (2.79 ms - 2.83 ms) | 0.286 |
| dep | unrotated d=9 | 1.79 ms (1.78 ms - 1.81 ms) | 6.08 ms (6.08 ms - 6.14 ms) | 0.295 |
| dep | unrotated d=11 | 3.53 ms (3.42 ms - 3.57 ms) | 11.5 ms (11.5 ms - 11.5 ms) | 0.307 |
| dep | unrotated d=13 | 6.43 ms (6.26 ms - 6.63 ms) | 20.1 ms (20.1 ms - 20.1 ms) | 0.321 |

#### dem_sample


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition d=3 | 2.07 ns (2.05 ns - 2.1 ns) | 5.12 ns (5.11 ns - 5.13 ns) | 14.3 ns | 0.404 |
| biased | repetition d=9 | 15.9 ns (15.9 ns - 16 ns) | 6.55 ns (6.54 ns - 6.56 ns) | 19.1 ns | 2.43 |
| biased | repetition d=27 | 145 ns (144 ns - 146 ns) | 31.8 ns (31.5 ns - 32.7 ns) | 145 ns | 4.55 |
| biased | repetition d=81 | 1.21 us (1.2 us - 1.22 us) | 289 ns (288 ns - 298 ns) | 1.15 us | 4.18 |
| biased | rotated d=3 | 21.7 ns (21.7 ns - 22 ns) | 6.8 ns (6.79 ns - 6.81 ns) | 16.7 ns | 3.19 |
| biased | rotated d=5 | 93.3 ns (93.2 ns - 93.8 ns) | 20.4 ns (20.3 ns - 20.4 ns) | 35.1 ns | 4.58 |
| biased | rotated d=7 | 250 ns (250 ns - 251 ns) | 52.5 ns (52.5 ns - 52.7 ns) | 78.4 ns | 4.76 |
| biased | rotated d=9 | 491 ns (491 ns - 496 ns) | 109 ns (109 ns - 110 ns) | 218 ns | 4.49 |
| biased | rotated d=11 | 792 ns (791 ns - 794 ns) | 207 ns (207 ns - 207 ns) | 394 ns | 3.83 |
| biased | rotated d=13 | 1.17 us (1.16 us - 1.17 us) | 356 ns (355 ns - 357 ns) | 657 ns | 3.27 |
| biased | rotated d=15 | 1.66 us (1.66 us - 1.66 us) | 568 ns (567 ns - 573 ns) | 1.02 us | 2.92 |
| biased | rotated d=17 | 2.29 us (2.28 us - 2.3 us) | 864 ns (862 ns - 869 ns) | 1.51 us | 2.65 |
| biased | rotated d=19 | 3.1 us (3.08 us - 3.12 us) | 1.21 us (1.21 us - 1.22 us) | 2.13 us | 2.55 |
| biased | unrotated d=3 | 37.1 ns (36.6 ns - 37.5 ns) | 8.38 ns (8.37 ns - 8.42 ns) | 20.4 ns | 4.42 |
| biased | unrotated d=5 | 162 ns (161 ns - 162 ns) | 33.4 ns (33.4 ns - 33.7 ns) | 52.3 ns | 4.84 |
| biased | unrotated d=7 | 424 ns (423 ns - 424 ns) | 91.4 ns (91.3 ns - 91.5 ns) | 183 ns | 4.63 |
| biased | unrotated d=9 | 799 ns (799 ns - 802 ns) | 204 ns (204 ns - 205 ns) | 391 ns | 3.91 |
| biased | unrotated d=11 | 1.29 us (1.29 us - 1.3 us) | 400 ns (400 ns - 402 ns) | 738 ns | 3.22 |
| biased | unrotated d=13 | 1.98 us (1.98 us - 1.98 us) | 696 ns (695 ns - 702 ns) | 1.25 us | 2.85 |
| dep | repetition d=3 | 2.48 ns (2.47 ns - 2.48 ns) | 5.33 ns (5.33 ns - 5.33 ns) | 14.6 ns | 0.465 |
| dep | repetition d=9 | 22.7 ns (22.7 ns - 22.8 ns) | 8.42 ns (8.41 ns - 8.42 ns) | 21 ns | 2.7 |
| dep | repetition d=27 | 179 ns (178 ns - 179 ns) | 49.3 ns (49.2 ns - 49.4 ns) | 162 ns | 3.63 |
| dep | repetition d=81 | 1.55 us (1.54 us - 1.56 us) | 462 ns (458 ns - 487 ns) | 1.32 us | 3.36 |
| dep | rotated d=3 | 8.58 ns (8.56 ns - 8.63 ns) | 6.69 ns (6.68 ns - 6.7 ns) | 16.5 ns | 1.28 |
| dep | rotated d=5 | 47.3 ns (47.2 ns - 47.4 ns) | 17.5 ns (17.5 ns - 17.6 ns) | 32.2 ns | 2.7 |
| dep | rotated d=7 | 122 ns (122 ns - 122 ns) | 42.5 ns (42.5 ns - 42.5 ns) | 68.3 ns | 2.87 |
| dep | rotated d=9 | 249 ns (247 ns - 253 ns) | 95.2 ns (95 ns - 96.5 ns) | 191 ns | 2.61 |
| dep | rotated d=11 | 458 ns (455 ns - 463 ns) | 179 ns (178 ns - 179 ns) | 367 ns | 2.56 |
| dep | rotated d=13 | 742 ns (741 ns - 744 ns) | 304 ns (303 ns - 304 ns) | 593 ns | 2.44 |
| dep | rotated d=15 | 1.12 us (1.11 us - 1.12 us) | 482 ns (482 ns - 485 ns) | 932 ns | 2.32 |
| dep | rotated d=17 | 1.62 us (1.61 us - 1.63 us) | 702 ns (699 ns - 714 ns) | 1.36 us | 2.31 |
| dep | rotated d=19 | 2.24 us (2.23 us - 2.25 us) | 1.01 us (1.01 us - 1.03 us) | 1.92 us | 2.22 |
| dep | unrotated d=3 | 14.4 ns (14.3 ns - 14.5 ns) | 8.05 ns (8.03 ns - 8.06 ns) | 20 ns | 1.79 |
| dep | unrotated d=5 | 72.3 ns (72.2 ns - 72.5 ns) | 27.5 ns (27.4 ns - 27.7 ns) | 46.4 ns | 2.63 |
| dep | unrotated d=7 | 203 ns (200 ns - 204 ns) | 77.4 ns (77.4 ns - 77.5 ns) | 169 ns | 2.62 |
| dep | unrotated d=9 | 435 ns (434 ns - 440 ns) | 175 ns (175 ns - 176 ns) | 351 ns | 2.48 |
| dep | unrotated d=11 | 801 ns (799 ns - 805 ns) | 347 ns (345 ns - 353 ns) | 675 ns | 2.31 |
| dep | unrotated d=13 | 1.31 us (1.31 us - 1.31 us) | 582 ns (582 ns - 583 ns) | 1.12 us | 2.25 |

#### First calls in a warm process

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.



frame_compile, first call:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 77.4 ms | 2.55 ms | 30.3 |
| biased | repetition d=9 | 74.1 ms | 3.27 ms | 22.7 |
| biased | repetition d=27 | 58.6 ms | 10.7 ms | 5.48 |
| biased | repetition d=81 | 76.4 ms | 77.1 ms | 0.991 |
| biased | rotated d=3 | 75.7 ms | 3.11 ms | 24.4 |
| biased | rotated d=5 | 78.9 ms | 5.01 ms | 15.7 |
| biased | rotated d=7 | 78.6 ms | 8.76 ms | 8.97 |
| biased | rotated d=9 | 62.2 ms | 16.9 ms | 3.67 |
| biased | rotated d=11 | 64.4 ms | 30.8 ms | 2.09 |
| biased | rotated d=13 | 74 ms | 48.6 ms | 1.52 |
| biased | rotated d=15 | 78 ms | 77.6 ms | 1.01 |
| biased | rotated d=17 | 86.1 ms | 111 ms | 0.779 |
| biased | rotated d=19 | 101 ms | 166 ms | 0.608 |
| biased | unrotated d=3 | 73.7 ms | 4.08 ms | 18.1 |
| biased | unrotated d=5 | 77.7 ms | 6.52 ms | 11.9 |
| biased | unrotated d=7 | 60.9 ms | 13.9 ms | 4.38 |
| biased | unrotated d=9 | 69.1 ms | 30.1 ms | 2.29 |
| biased | unrotated d=11 | 76 ms | 50.7 ms | 1.5 |
| biased | unrotated d=13 | 136 ms | 91.9 ms | 1.48 |
| dep | repetition d=3 | 13.5 ms | 2.65 ms | 5.09 |
| dep | repetition d=9 | 14.1 ms | 3.75 ms | 3.76 |
| dep | repetition d=27 | 16.1 ms | 14.1 ms | 1.14 |
| dep | repetition d=81 | 28.4 ms | 128 ms | 0.222 |
| dep | rotated d=3 | 13.9 ms | 3.32 ms | 4.2 |
| dep | rotated d=5 | 15.5 ms | 6.12 ms | 2.54 |
| dep | rotated d=7 | 16.1 ms | 12.8 ms | 1.26 |
| dep | rotated d=9 | 18.8 ms | 24.7 ms | 0.761 |
| dep | rotated d=11 | 20.4 ms | 47.1 ms | 0.433 |
| dep | rotated d=13 | 25 ms | 73.8 ms | 0.339 |
| dep | rotated d=15 | 28.3 ms | 115 ms | 0.247 |
| dep | rotated d=17 | 34 ms | 184 ms | 0.185 |
| dep | rotated d=19 | 40.4 ms | 274 ms | 0.148 |
| dep | unrotated d=3 | 14.3 ms | 4.2 ms | 3.41 |
| dep | unrotated d=5 | 16.6 ms | 9.04 ms | 1.83 |
| dep | unrotated d=7 | 18.4 ms | 21.3 ms | 0.867 |
| dep | unrotated d=9 | 21.7 ms | 47.6 ms | 0.457 |
| dep | unrotated d=11 | 27.6 ms | 85.2 ms | 0.324 |
| dep | unrotated d=13 | 31.6 ms | 152 ms | 0.208 |

dem_compile, first call:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition d=3 | 122 us | 119 us | 1.03 |
| biased | repetition d=9 | 207 us | 167 us | 1.24 |
| biased | repetition d=27 | 521 us | 616 us | 0.846 |
| biased | repetition d=81 | 3.91 ms | 4.78 ms | 0.819 |
| biased | rotated d=3 | 272 us | 183 us | 1.49 |
| biased | rotated d=5 | 395 us | 441 us | 0.894 |
| biased | rotated d=7 | 781 us | 1.07 ms | 0.732 |
| biased | rotated d=9 | 1.78 ms | 2.25 ms | 0.793 |
| biased | rotated d=11 | 3.33 ms | 4.05 ms | 0.82 |
| biased | rotated d=13 | 4.79 ms | 6.69 ms | 0.716 |
| biased | rotated d=15 | 7.92 ms | 9.94 ms | 0.797 |
| biased | rotated d=17 | 11.1 ms | 14.3 ms | 0.777 |
| biased | rotated d=19 | 17 ms | 21.8 ms | 0.781 |
| biased | unrotated d=3 | 306 us | 211 us | 1.45 |
| biased | unrotated d=5 | 568 us | 688 us | 0.826 |
| biased | unrotated d=7 | 1.34 ms | 1.83 ms | 0.732 |
| biased | unrotated d=9 | 2.75 ms | 4.09 ms | 0.672 |
| biased | unrotated d=11 | 5.57 ms | 7.23 ms | 0.77 |
| biased | unrotated d=13 | 9.68 ms | 12 ms | 0.809 |
| dep | repetition d=3 | 123 us | 121 us | 1.02 |
| dep | repetition d=9 | 235 us | 169 us | 1.39 |
| dep | repetition d=27 | 903 us | 621 us | 1.45 |
| dep | repetition d=81 | 5.58 ms | 4.5 ms | 1.24 |
| dep | rotated d=3 | 171 us | 206 us | 0.83 |
| dep | rotated d=5 | 371 us | 725 us | 0.512 |
| dep | rotated d=7 | 663 us | 1.64 ms | 0.404 |
| dep | rotated d=9 | 1.1 ms | 3.54 ms | 0.31 |
| dep | rotated d=11 | 1.9 ms | 6.59 ms | 0.289 |
| dep | rotated d=13 | 3.35 ms | 11.1 ms | 0.301 |
| dep | rotated d=15 | 5.05 ms | 16.9 ms | 0.298 |
| dep | rotated d=17 | 8.07 ms | 25.2 ms | 0.32 |
| dep | rotated d=19 | 11.5 ms | 38 ms | 0.302 |
| dep | unrotated d=3 | 875 us | 262 us | 3.34 |
| dep | unrotated d=5 | 432 us | 1.02 ms | 0.423 |
| dep | unrotated d=7 | 927 us | 3.43 ms | 0.27 |
| dep | unrotated d=9 | 1.93 ms | 6.84 ms | 0.282 |
| dep | unrotated d=11 | 3.63 ms | 12.3 ms | 0.294 |
| dep | unrotated d=13 | 6.28 ms | 21.2 ms | 0.297 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuits | step | sdim: b in t ~ d^b | xtim: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, q=2, noise=biased | build | 2.58 (9 pts) | 2.67 (9 pts) |
| family=surface, rotated=True, q=2, noise=biased | dem | 2.64 (9 pts) | 3.06 (9 pts) |
| family=surface, rotated=True, q=2, noise=biased | frame_compile | 1.93 (9 pts) | 3.04 (9 pts) |
| family=surface, rotated=True, q=2, noise=biased | frame_sample | 2.75 (9 pts) | 2.69 (9 pts) |
| family=surface, rotated=True, q=2, noise=biased | dem_compile | 2.97 (9 pts) | 3.15 (9 pts) |
| family=surface, rotated=True, q=2, noise=biased | dem_sample | 2.66 (9 pts) | 2.87 (9 pts) |
| family=surface, rotated=False, q=2, noise=biased | build | 2.72 (6 pts) | 2.84 (6 pts) |
| family=surface, rotated=False, q=2, noise=biased | dem | 2.78 (6 pts) | 3.21 (6 pts) |
| family=surface, rotated=False, q=2, noise=biased | frame_compile | 2.17 (6 pts) | 3.16 (6 pts) |
| family=surface, rotated=False, q=2, noise=biased | frame_sample | 3.07 (6 pts) | 2.81 (6 pts) |
| family=surface, rotated=False, q=2, noise=biased | dem_compile | 3.07 (6 pts) | 3.34 (6 pts) |
| family=surface, rotated=False, q=2, noise=biased | dem_sample | 2.71 (6 pts) | 3.02 (6 pts) |
| family=repetition, rotated=True, q=2, noise=biased | build | 1.61 (4 pts) | 1.65 (4 pts) |
| family=repetition, rotated=True, q=2, noise=biased | dem | 1.49 (4 pts) | 1.76 (4 pts) |
| family=repetition, rotated=True, q=2, noise=biased | frame_compile | 0.95 (4 pts) | 1.76 (4 pts) |
| family=repetition, rotated=True, q=2, noise=biased | frame_sample | 1.55 (4 pts) | 1.01 (4 pts) |
| family=repetition, rotated=True, q=2, noise=biased | dem_compile | 1.45 (4 pts) | 1.74 (4 pts) |
| family=repetition, rotated=True, q=2, noise=biased | dem_sample | 1.94 (4 pts) | 1.25 (4 pts) |
| family=surface, rotated=True, q=2, noise=dep | build | 2.70 (9 pts) | 2.75 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem | 3.22 (9 pts) | 3.16 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | frame_compile | 2.03 (9 pts) | 3.12 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | frame_sample | 2.63 (9 pts) | 2.59 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem_compile | 3.01 (9 pts) | 3.28 (9 pts) |
| family=surface, rotated=True, q=2, noise=dep | dem_sample | 2.98 (9 pts) | 2.81 (9 pts) |
| family=surface, rotated=False, q=2, noise=dep | build | 2.83 (6 pts) | 2.92 (6 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem | 3.38 (6 pts) | 3.27 (6 pts) |
| family=surface, rotated=False, q=2, noise=dep | frame_compile | 2.17 (6 pts) | 3.29 (6 pts) |
| family=surface, rotated=False, q=2, noise=dep | frame_sample | 2.97 (6 pts) | 2.71 (6 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem_compile | 3.02 (6 pts) | 3.37 (6 pts) |
| family=surface, rotated=False, q=2, noise=dep | dem_sample | 3.07 (6 pts) | 2.96 (6 pts) |
| family=repetition, rotated=True, q=2, noise=dep | build | 1.66 (4 pts) | 1.72 (4 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem | 1.86 (4 pts) | 1.79 (4 pts) |
| family=repetition, rotated=True, q=2, noise=dep | frame_compile | 1.12 (4 pts) | 1.86 (4 pts) |
| family=repetition, rotated=True, q=2, noise=dep | frame_sample | 1.48 (4 pts) | 1.20 (4 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem_compile | 1.64 (4 pts) | 1.71 (4 pts) |
| family=repetition, rotated=True, q=2, noise=dep | dem_sample | 1.95 (4 pts) | 1.38 (4 pts) |

![rotated biased](compare/results/xtim_rotated_biased.png)
![rotated dep](compare/results/xtim_rotated_dep.png)
![repetition biased](compare/results/xtim_repetition_biased.png)
![repetition dep](compare/results/xtim_repetition_dep.png)

### Steps xtim has no equivalent of, and q > 2

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | step | xtim | reason |
|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | measure_sample | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | stats_measure | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | decode | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | ler | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d3-dep-p0.001 | build | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d3-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (q = 2); this circuit has q = 3 |
| rotated-L3-r3-d2147483629-dep-p0.001 | build | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (q = 2); this circuit has q = 2147483629 |

### T gates

Neither tool's T-gate route is timed here: xtim runs T gates on qubits and sdim runs them at odd
prime q >= 3, so no circuit runs in both, and a timing would not compare like with like. This
section states what each tool supports and how its extended DEM is built, from the two tools'
documentation and code (xtim `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/usage.md`;
sdim `sdim/magic.py`, `sdim/tableau/MAGIC.md`).

What each tool supports:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| | xtim | sdim |
|---|---|---|
| Dimension | qubits only | odd prime q >= 3 below 2^31; q = 2 and composite q are refused (`UNSUPPORTED_DIMENSION`) |
| Non-Clifford gates | `T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, and `TPP` / `TPP_DAG` (Pauli-product pi/8 rotations), on top of stim's gates | `T` and `T_INV` on top of sdim's qudit Clifford gates: T = diag(omega^(k^3/6)) for q >= 5 and diag(1, xi, xi^-1) with xi = e^(2 pi i/9) at q = 3 |
| Accepted circuits | the pi/8 rotations, folded back through the Cliffords, mutually commute ("generalized T-depth 1"); a same-axis pair that multiplies to a Clifford merges (`T; H; T; T` is accepted). Otherwise refused by class: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`, `LAW_LIMITATION_PROPAGATION` | the axes of all `T` / `T_INV` gates commute pairwise as written, with no merging (`T; H; T; T_INV` is refused), and every detector and observable is deterministic without noise. Otherwise `NONCOMMUTING_T_GATES` or `NONDETERMINISTIC_DETECTOR`, naming the gates or the detector |
| Circuit sampler | the twirl record sampler: the exact joint law of the records; its cost grows with chi = 2^(rank of the folded layer) | `sdim.magic.compile_sampler`: the exact law (offset plus coin space, `MAGIC.md` 6.4); the faults come from the walk of `sdim.dem`'s sampler |
| Extended DEM | `detector_error_model_text(format="xdem")`, sampled by `xtim.XdemSampler` | `sdim.magic.to_dem` (a `MagicDetectorErrorModel`), sampled by `compile_sampler`, with a text form that reads back to an equal object |
| Model for a decoder | the stim DEM, in which a fault before a T or CCZ gate that leaves a Clifford error (an S or CZ residue) is written as its own independent pattern lines `error[clifford:f<id>]` on at most `clifford_cutoff` detectors (2 by default, graphlike; `math.inf` keeps every pattern, exact, for v <= 12 coins), or with `erasure=True` as one `erasure[...]` line (a research option that no decoder reads) | `to_generator_lines(approximate=True)`: per mechanism, lines spanning the smallest subspace that holds all its outcomes (the first-order decoder model, `MAGIC.md` 6.6); it keeps the support of each mechanism, not its law |
| Decoder in the loop | `XdemSampler.score` / `infidelity` with the user's decoder and a correction (`r2b` by default, or `optimal`) | not implemented (corrections that depend on measured detectors are an open point of `MAGIC.md`) |

How the extended DEM is built. xtim defines the extended detector error model in `docs/xdem.md`
(sections 1 to 3); sdim's `MAGIC.md` gives its qudit version, after that definition and I. H. Kim,
"Extended detector error model" (arXiv 2612.09313). In both, the outcome of a set of fired faults
is uniform on an offset plus a span of coins, over GF(2) in xtim and over Z_d in sdim. The
objects:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| Object | xtim (xdem version 1) | sdim (`MagicDetectorErrorModel`) |
|---|---|---|
| Model register | n readout, r gauge and m hidden-syndrome qubits | one readout qudit per detector and observable and the gauge columns that the compression of the gauge rows keeps; no hidden qudits: they belong to the operator form of `MAGIC.md` 5.4, which `sdim.magic` does not build (its law needs only the rows tau) |
| One axis per T location | `axis Q<a> [sign -] img <D.. L..> gauge <g..> hidden <h..>` | `AXIS A<g> T|T_INV b img | kappa`: the gate's sign, a phase b_g in Z_d, the image over the targets and the gauge row |
| A fault | `error(p) <targets> x <Q..> rot <+-Q..> late <+-Q..>`: the flips, the axes its X part anticommutes with (tau), and its pi/4 rotations E in Z_4, folded to +-1, split at t_c | `ERROR(p)` (a subgroup of faults) or `ERROR[T<k>]` (a table of faults) with rows `D<j>=v A<g>=v`: the symptom f and the axis shifts tau, in Z_d |
| What a fault does to later T gates | it leaves a pi/4 rotation about each axis it shifts, and its X part negates every later rotation about the axes in `x`, so the lines act in file (time) order | it leaves a quadratic phase gate with exponent e = lambda sigma tau, linear in the fault, and a Pauli quadratic in the fault; an X part adds a Pauli instead of negating, so the composite depends only on the summed rows (F, T) and the order of the faults does not enter |
| Clifford circuit | the text is the stim DEM, byte for byte | the mechanisms are those of `sdim.dem` with no axis entries |

Cost per shot: xtim's DEM sampler composes the fired lines in file order; sdim's adds up the
fired rows and then draws one coin per gauge column of the rotated axes, in O(sum over rotated
axes of (|kappa_g| + |img_g|)), with nothing that depends on d (`MAGIC.md` section 11).

### sdim setup by input lifetime

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d2-biased10-p0.001 | dem | 3.27 ms | 2.09 ms (2.08 ms - 2.12 ms) | 259 us (252 us - 330 us) |
| rotated-L3-r3-d2-biased10-p0.001 | frame_compile | 75.7 ms | 1.06 ms (1.05 ms - 1.16 ms) | 213 us (203 us - 663 us) |
| rotated-L3-r3-d2-biased10-p0.001 | dem_compile | 272 us | 75.2 us (74.5 us - 76.7 us) | 36.5 us (35.1 us - 38.4 us) |
| rotated-L5-r5-d2-biased10-p0.001 | dem | 8.2 ms | 5.57 ms (5.55 ms - 5.63 ms) | 1.02 ms (1.01 ms - 1.04 ms) |
| rotated-L5-r5-d2-biased10-p0.001 | frame_compile | 78.9 ms | 1.86 ms (1.84 ms - 1.87 ms) | 288 us (280 us - 762 us) |
| rotated-L5-r5-d2-biased10-p0.001 | dem_compile | 395 us | 255 us (250 us - 361 us) | 150 us (148 us - 152 us) |
| rotated-L7-r7-d2-biased10-p0.001 | dem | 17.6 ms | 12.7 ms (12.7 ms - 12.8 ms) | 2.87 ms (2.86 ms - 2.9 ms) |
| rotated-L7-r7-d2-biased10-p0.001 | frame_compile | 78.6 ms | 2.72 ms (2.71 ms - 2.73 ms) | 395 us (382 us - 891 us) |
| rotated-L7-r7-d2-biased10-p0.001 | dem_compile | 781 us | 668 us (658 us - 677 us) | 415 us (414 us - 417 us) |
| rotated-L9-r9-d2-biased10-p0.001 | dem | 33.4 ms | 25.3 ms (24.9 ms - 25.6 ms) | 5.85 ms (5.81 ms - 6.3 ms) |
| rotated-L9-r9-d2-biased10-p0.001 | frame_compile | 62.2 ms | 4.93 ms (4.88 ms - 5.09 ms) | 520 us (500 us - 976 us) |
| rotated-L9-r9-d2-biased10-p0.001 | dem_compile | 1.78 ms | 1.39 ms (1.39 ms - 1.45 ms) | 898 us (896 us - 906 us) |
| rotated-L11-r11-d2-biased10-p0.001 | dem | 58.1 ms | 44.5 ms (44.3 ms - 45.1 ms) | 10.7 ms (10.6 ms - 11.8 ms) |
| rotated-L11-r11-d2-biased10-p0.001 | frame_compile | 64.4 ms | 7.67 ms (7.49 ms - 7.76 ms) | 652 us (640 us - 1.1 ms) |
| rotated-L11-r11-d2-biased10-p0.001 | dem_compile | 3.33 ms | 2.65 ms (2.58 ms - 2.95 ms) | 1.66 ms (1.66 ms - 1.69 ms) |
| rotated-L13-r13-d2-biased10-p0.001 | dem | 97 ms | 76.2 ms (74.2 ms - 76.9 ms) | 18.4 ms (18.1 ms - 20.4 ms) |
| rotated-L13-r13-d2-biased10-p0.001 | frame_compile | 74 ms | 11.8 ms (11.5 ms - 48.5 ms) | 838 us (822 us - 1.3 ms) |
| rotated-L13-r13-d2-biased10-p0.001 | dem_compile | 4.79 ms | 4.43 ms (4.39 ms - 4.46 ms) | 2.76 ms (2.76 ms - 2.8 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | dem | 149 ms | 116 ms (114 ms - 118 ms) | 31.2 ms (31.2 ms - 34.5 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | frame_compile | 78 ms | 17 ms (17 ms - 17.9 ms) | 1.05 ms (1.04 ms - 1.63 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | dem_compile | 7.92 ms | 7.53 ms (7.39 ms - 7.6 ms) | 4.47 ms (4.46 ms - 4.54 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | dem | 214 ms | 173 ms (171 ms - 179 ms) | 45.9 ms (45.5 ms - 49.9 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | frame_compile | 86.1 ms | 24.4 ms (24.4 ms - 80.7 ms) | 1.31 ms (1.3 ms - 2.01 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | dem_compile | 11.1 ms | 11.3 ms (11.2 ms - 11.4 ms) | 6.64 ms (6.61 ms - 6.83 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | dem | 303 ms | 247 ms (241 ms - 251 ms) | 69.6 ms (68.7 ms - 74.2 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | frame_compile | 101 ms | 35.2 ms (35.1 ms - 35.5 ms) | 2.36 ms (1.63 ms - 2.95 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | dem_compile | 17 ms | 17 ms (17 ms - 17.5 ms) | 9.76 ms (9.73 ms - 9.99 ms) |
| unrotated-L3-r3-d2-biased10-p0.001 | dem | 3.91 ms | 2.49 ms (2.48 ms - 2.51 ms) | 357 us (350 us - 381 us) |
| unrotated-L3-r3-d2-biased10-p0.001 | frame_compile | 73.7 ms | 1.16 ms (1.13 ms - 1.24 ms) | 214 us (203 us - 671 us) |
| unrotated-L3-r3-d2-biased10-p0.001 | dem_compile | 306 us | 101 us (98.9 us - 102 us) | 53.5 us (52.4 us - 56.5 us) |
| unrotated-L5-r5-d2-biased10-p0.001 | dem | 11.9 ms | 7.94 ms (7.93 ms - 7.95 ms) | 1.66 ms (1.65 ms - 1.69 ms) |
| unrotated-L5-r5-d2-biased10-p0.001 | frame_compile | 77.7 ms | 2.4 ms (2.38 ms - 2.4 ms) | 308 us (296 us - 776 us) |
| unrotated-L5-r5-d2-biased10-p0.001 | dem_compile | 568 us | 413 us (402 us - 415 us) | 257 us (256 us - 259 us) |
| unrotated-L7-r7-d2-biased10-p0.001 | dem | 28.1 ms | 20.2 ms (20 ms - 21.2 ms) | 4.83 ms (4.81 ms - 5.2 ms) |
| unrotated-L7-r7-d2-biased10-p0.001 | frame_compile | 60.9 ms | 3.62 ms (3.58 ms - 3.69 ms) | 436 us (420 us - 885 us) |
| unrotated-L7-r7-d2-biased10-p0.001 | dem_compile | 1.34 ms | 1.17 ms (1.15 ms - 1.36 ms) | 748 us (747 us - 758 us) |
| unrotated-L9-r9-d2-biased10-p0.001 | dem | 58.2 ms | 43.3 ms (43.1 ms - 44.4 ms) | 10.7 ms (10.7 ms - 12 ms) |
| unrotated-L9-r9-d2-biased10-p0.001 | frame_compile | 69.1 ms | 7.77 ms (7.67 ms - 7.97 ms) | 607 us (598 us - 1.07 ms) |
| unrotated-L9-r9-d2-biased10-p0.001 | dem_compile | 2.75 ms | 2.6 ms (2.53 ms - 2.62 ms) | 1.68 ms (1.68 ms - 1.69 ms) |
| unrotated-L11-r11-d2-biased10-p0.001 | dem | 110 ms | 83.8 ms (83 ms - 86.2 ms) | 21.3 ms (21.2 ms - 24.5 ms) |
| unrotated-L11-r11-d2-biased10-p0.001 | frame_compile | 76 ms | 17.2 ms (17.2 ms - 17.7 ms) | 827 us (814 us - 1.28 ms) |
| unrotated-L11-r11-d2-biased10-p0.001 | dem_compile | 5.57 ms | 5.02 ms (5 ms - 5.2 ms) | 3.11 ms (3.11 ms - 3.12 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | dem | 183 ms | 142 ms (140 ms - 146 ms) | 38.8 ms (38.5 ms - 42.5 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | frame_compile | 136 ms | 28.5 ms (28.2 ms - 28.6 ms) | 1.23 ms (1.1 ms - 1.7 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | dem_compile | 9.68 ms | 9.21 ms (9.19 ms - 9.38 ms) | 5.53 ms (5.53 ms - 5.55 ms) |
| repetition-L3-r3-d2-biased10-p0.001 | dem | 1.76 ms | 948 us (940 us - 976 us) | 75 us (70.9 us - 96.3 us) |
| repetition-L3-r3-d2-biased10-p0.001 | frame_compile | 77.4 ms | 836 us (816 us - 860 us) | 137 us (124 us - 600 us) |
| repetition-L3-r3-d2-biased10-p0.001 | dem_compile | 122 us | 30.1 us (29.5 us - 31.5 us) | 13.7 us (12.5 us - 15.2 us) |
| repetition-L9-r9-d2-biased10-p0.001 | dem | 4.37 ms | 3.08 ms (3.06 ms - 3.11 ms) | 347 us (342 us - 372 us) |
| repetition-L9-r9-d2-biased10-p0.001 | frame_compile | 74.1 ms | 1.38 ms (1.37 ms - 1.81 ms) | 221 us (208 us - 688 us) |
| repetition-L9-r9-d2-biased10-p0.001 | dem_compile | 207 us | 80.8 us (80.1 us - 81.8 us) | 38.8 us (37.9 us - 40.7 us) |
| repetition-L27-r27-d2-biased10-p0.001 | dem | 21.5 ms | 16.4 ms (16.3 ms - 16.6 ms) | 2.4 ms (2.39 ms - 2.69 ms) |
| repetition-L27-r27-d2-biased10-p0.001 | frame_compile | 58.6 ms | 3.23 ms (3.22 ms - 3.26 ms) | 505 us (491 us - 971 us) |
| repetition-L27-r27-d2-biased10-p0.001 | dem_compile | 521 us | 426 us (416 us - 429 us) | 286 us (282 us - 291 us) |
| repetition-L81-r81-d2-biased10-p0.001 | dem | 161 ms | 129 ms (128 ms - 132 ms) | 20.2 ms (20.1 ms - 22.6 ms) |
| repetition-L81-r81-d2-biased10-p0.001 | frame_compile | 76.4 ms | 20.6 ms (20.5 ms - 21.2 ms) | 1.64 ms (1.61 ms - 2.64 ms) |
| repetition-L81-r81-d2-biased10-p0.001 | dem_compile | 3.91 ms | 3.53 ms (3.51 ms - 3.6 ms) | 2.14 ms (2.13 ms - 2.14 ms) |
| rotated-L3-r3-d2-dep-p0.001 | dem | 528 us | 191 us (181 us - 197 us) | 100 us (97.1 us - 113 us) |
| rotated-L3-r3-d2-dep-p0.001 | frame_compile | 13.9 ms | 275 us (261 us - 289 us) | 119 us (108 us - 579 us) |
| rotated-L3-r3-d2-dep-p0.001 | dem_compile | 171 us | 45.6 us (43.1 us - 51.4 us) | 30.7 us (29.6 us - 32.2 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem | 1.73 ms | 789 us (778 us - 816 us) | 495 us (490 us - 586 us) |
| rotated-L5-r5-d2-dep-p0.001 | frame_compile | 15.5 ms | 422 us (412 us - 436 us) | 136 us (127 us - 587 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem_compile | 371 us | 182 us (181 us - 205 us) | 116 us (115 us - 124 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem | 4.56 ms | 2.1 ms (2.08 ms - 2.1 ms) | 1.4 ms (1.39 ms - 1.42 ms) |
| rotated-L7-r7-d2-dep-p0.001 | frame_compile | 16.1 ms | 1.33 ms (1.32 ms - 1.48 ms) | 173 us (161 us - 637 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem_compile | 663 us | 469 us (468 us - 472 us) | 310 us (308 us - 311 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem | 9.68 ms | 4.45 ms (4.42 ms - 4.67 ms) | 3.02 ms (3 ms - 21.2 ms) |
| rotated-L9-r9-d2-dep-p0.001 | frame_compile | 18.8 ms | 1.79 ms (1.78 ms - 1.81 ms) | 220 us (212 us - 686 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.1 ms | 995 us (972 us - 1.01 ms) | 653 us (652 us - 661 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem | 17.3 ms | 9.64 ms (9.59 ms - 10.1 ms) | 5.79 ms (5.61 ms - 6.44 ms) |
| rotated-L11-r11-d2-dep-p0.001 | frame_compile | 20.4 ms | 2.67 ms (2.67 ms - 2.87 ms) | 290 us (282 us - 763 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem_compile | 1.9 ms | 1.78 ms (1.77 ms - 1.79 ms) | 1.2 ms (1.2 ms - 1.21 ms) |
| rotated-L13-r13-d2-dep-p0.001 | dem | 29.1 ms | 17.5 ms (17.4 ms - 17.9 ms) | 11 ms (10.9 ms - 13 ms) |
| rotated-L13-r13-d2-dep-p0.001 | frame_compile | 25 ms | 3.78 ms (3.72 ms - 3.85 ms) | 389 us (376 us - 905 us) |
| rotated-L13-r13-d2-dep-p0.001 | dem_compile | 3.35 ms | 3.09 ms (3.02 ms - 3.32 ms) | 2.06 ms (2.06 ms - 2.08 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem | 43.9 ms | 30 ms (29.3 ms - 31 ms) | 19.4 ms (19.2 ms - 21.3 ms) |
| rotated-L15-r15-d2-dep-p0.001 | frame_compile | 28.3 ms | 5.46 ms (5.42 ms - 6.02 ms) | 525 us (503 us - 1.18 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem_compile | 5.05 ms | 4.8 ms (4.79 ms - 5.03 ms) | 3.16 ms (3.15 ms - 3.25 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem | 65.2 ms | 46.6 ms (46.3 ms - 46.7 ms) | 32.1 ms (32 ms - 34.7 ms) |
| rotated-L17-r17-d2-dep-p0.001 | frame_compile | 34 ms | 7.63 ms (7.58 ms - 8.44 ms) | 672 us (659 us - 1.63 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem_compile | 8.07 ms | 7.75 ms (7.72 ms - 7.78 ms) | 5.44 ms (5.43 ms - 5.49 ms) |
| rotated-L19-r19-d2-dep-p0.001 | dem | 89.4 ms | 65.8 ms (65.4 ms - 66.6 ms) | 47.6 ms (47.3 ms - 52.2 ms) |
| rotated-L19-r19-d2-dep-p0.001 | frame_compile | 40.4 ms | 10.8 ms (10.8 ms - 12.7 ms) | 1.35 ms (867 us - 2.21 ms) |
| rotated-L19-r19-d2-dep-p0.001 | dem_compile | 11.5 ms | 12.7 ms (11.9 ms - 13 ms) | 8.52 ms (8.44 ms - 8.53 ms) |
| unrotated-L3-r3-d2-dep-p0.001 | dem | 712 us | 269 us (262 us - 277 us) | 157 us (153 us - 183 us) |
| unrotated-L3-r3-d2-dep-p0.001 | frame_compile | 14.3 ms | 304 us (280 us - 310 us) | 121 us (110 us - 596 us) |
| unrotated-L3-r3-d2-dep-p0.001 | dem_compile | 875 us | 76 us (73.9 us - 79.4 us) | 44.8 us (43.6 us - 46.2 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem | 3 ms | 1.29 ms (1.29 ms - 1.3 ms) | 846 us (835 us - 982 us) |
| unrotated-L5-r5-d2-dep-p0.001 | frame_compile | 16.6 ms | 604 us (593 us - 611 us) | 152 us (142 us - 620 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem_compile | 432 us | 298 us (295 us - 531 us) | 190 us (188 us - 192 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem | 8.36 ms | 3.67 ms (3.66 ms - 3.87 ms) | 2.49 ms (2.49 ms - 2.89 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | frame_compile | 18.4 ms | 1.67 ms (1.64 ms - 1.68 ms) | 211 us (203 us - 685 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem_compile | 927 us | 804 us (799 us - 852 us) | 539 us (537 us - 549 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem | 17.8 ms | 9.81 ms (9.73 ms - 10.2 ms) | 5.88 ms (5.65 ms - 6.58 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | frame_compile | 21.7 ms | 2.69 ms (2.69 ms - 2.72 ms) | 297 us (287 us - 767 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.93 ms | 1.79 ms (1.78 ms - 1.81 ms) | 1.22 ms (1.22 ms - 1.25 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem | 32.6 ms | 19.8 ms (19.8 ms - 20.3 ms) | 13.2 ms (13.1 ms - 14.9 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | frame_compile | 27.6 ms | 4.5 ms (4.42 ms - 29.9 ms) | 433 us (420 us - 1 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem_compile | 3.63 ms | 3.53 ms (3.42 ms - 3.57 ms) | 2.35 ms (2.34 ms - 2.36 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem | 55.3 ms | 38 ms (37.5 ms - 38.2 ms) | 26.1 ms (25.8 ms - 28 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | frame_compile | 31.6 ms | 6.74 ms (6.65 ms - 7.51 ms) | 617 us (604 us - 1.43 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem_compile | 6.28 ms | 6.43 ms (6.26 ms - 6.63 ms) | 4.47 ms (4.46 ms - 4.75 ms) |
| repetition-L3-r3-d2-dep-p0.001 | dem | 272 us | 65 us (62.2 us - 73.4 us) | 27.2 us (24.1 us - 34.1 us) |
| repetition-L3-r3-d2-dep-p0.001 | frame_compile | 13.5 ms | 231 us (215 us - 242 us) | 94.3 us (81.8 us - 546 us) |
| repetition-L3-r3-d2-dep-p0.001 | dem_compile | 123 us | 23.9 us (22.8 us - 25.5 us) | 14.7 us (14 us - 15.5 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem | 731 us | 327 us (324 us - 343 us) | 190 us (186 us - 199 us) |
| repetition-L9-r9-d2-dep-p0.001 | frame_compile | 14.1 ms | 353 us (336 us - 363 us) | 101 us (89.4 us - 556 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem_compile | 235 us | 87.2 us (85.2 us - 93.6 us) | 50.9 us (49.2 us - 51.3 us) |
| repetition-L27-r27-d2-dep-p0.001 | dem | 5.28 ms | 2.6 ms (2.58 ms - 2.81 ms) | 1.71 ms (1.69 ms - 2.02 ms) |
| repetition-L27-r27-d2-dep-p0.001 | frame_compile | 16.1 ms | 1.37 ms (1.35 ms - 1.44 ms) | 148 us (137 us - 607 us) |
| repetition-L27-r27-d2-dep-p0.001 | dem_compile | 903 us | 577 us (566 us - 595 us) | 375 us (373 us - 384 us) |
| repetition-L81-r81-d2-dep-p0.001 | dem | 44.2 ms | 29.2 ms (29.2 ms - 29.5 ms) | 19.4 ms (19.4 ms - 21.6 ms) |
| repetition-L81-r81-d2-dep-p0.001 | frame_compile | 28.4 ms | 8.78 ms (8.51 ms - 9.51 ms) | 493 us (482 us - 1.33 ms) |
| repetition-L81-r81-d2-dep-p0.001 | dem_compile | 5.58 ms | 5.09 ms (5.04 ms - 42.7 ms) | 3.29 ms (3.29 ms - 3.5 ms) |
<!-- END suite:xtim -->

## sdim against QuickQudits at prime q

<!-- BEGIN suite:quickqudits -->
Run 2026-12-15T09:00:12 to 2026-12-15T09:37:19: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.2/1.1/1.0 at the start and 1.1/1.1/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. sdim from commit 021b640fa28e.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 021b640fa28e2e01efe05bb4f49e702e98f7b6d4

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

Modelling differences, all forced by what QuickQudits 1.0.1 supports:

- Both tools run the `fresh_ancillas=True` circuits: every round has its own ancillas, every qudit starts
  in |0> with an R right before its first use and is never touched after its measurement. QuickQudits
  has no reset, so its circuit leaves out R (the qudit is in |0> there) and keeps the noise after it.
  sdim runs the circuit with its RESETs (each one a measurement and a correction in its tableau and
  frame sampler), except in `tableau_run`, where both run the same gate list without R; the last column
  of the tableau table below is sdim's one run with the R ops kept.
- QuickQudits' samplers measure every qudit once, at the end (an M gate is a placeholder they skip).
  Since no qudit is used after its M, this gives the same distribution; record k is the final value of
  qudit `record_qudit[k]`.
- Noise "dep" (DEP2 after two-qudit gates) has no QuickQudits equivalent, so both tools run "dep1"
  (DEP1 on each qudit of a two-qudit gate instead) and "biased" (PAULI1). DEP1(p) is QuickQudits'
  scalar `add_noise_channel(q, p)` (1 - p for the identity, p / (d^2 - 1) for each other Weyl
  operator), XERR and PAULI1 are (d, d) tables of the probability of X^a Z^b.
- QuickQudits stores every noise channel as a dense table of d^2 probabilities and samples it with
  `rng.choice(d * d, p=table)` at every noise location of every sampling call, so noisy circuits at
  q >= 65537 need tens of GB or more: those cells are "memory", decided before trying (the reason gives
  the estimate). Without noise QuickQudits runs at every prime q up to 2147483629.
- QuickQudits has no detectors: its detector values are computed from its records by
  `circuits.detector_values` (NumPy), which is inside the timed `frame_sample` and `frame_compile` calls.
  `measure_sample` is its sampler alone. It has no detector error model, so the DEM steps are sdim only.
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference,
  and returns int64 (shots, qudits) arrays; shots per call are capped so that a call stays within about
  40% of the memory limit. sdim's frame sampler must preserve reference-shot semantics, but repeated
  calls on an unchanged program can replay the random draws and defer the tableau work. The per-shot
  timings spread each tool's actual per-call work over its batch.
- The QuickQudits circuit is built with its public API, creating each distinct noise model once with
  `add_noise_channel` and appending the same NoiseChannel gate elsewhere with `QuantumCircuit.append`;
  `add_noise_channel` at every location would rebuild and hash a d^2 table each time. The build step
  checks the translation op by op (gate, qudits, dagger flag, stored noise table) and checks the gate
  conventions on a small circuit at the job's d on QuickQudits' Python engine (the one its Pauli frame
  sampler uses); `tableau_run` checks them on its Numba engine after its timing.
- QuickQudits' `tableau_run` is `Tableau(n, d)`, `apply_circuit` (its Numba engine) and
  `measure_all`; sdim's is `Program(circuit).simulate(shots=1)` (its compiled tableau runner). Both
  include building the tableau.


### Correctness: noisy statistics

Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the same circuits, for detectors and the observable (`stats_frame`) and for the measurement records (`stats_measure`, record k is the k-th M of the circuit on both sides): every column's non-zero rate, every pair's joint non-zero rate, for 2 < q <= 16 every non-zero value of every column, and for q > 2 the joint values: the rate of D_i + c D_j != 0 (mod q) for every pair that is non-zero together on either side, with every c in 1..q-1 at q <= 16 and c = 1, -1, 2 at larger q. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | statistics | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition d=3 q=3 dep1 p=0.01 | detectors | agree | 135 | 3.19 | 4.48 | 0.71 | 300,000 | 0.0741 | 6.8e-04 | 4.4e-03 |
| repetition d=3 q=3 dep1 p=0.01 | measurements | agree | 135 | 1.95 | 4.48 | 0.50 | 300,000 | 0.0825 | 7.1e-04 | 4.6e-03 |
| repetition d=3 q=3 biased(10) p=0.01 | detectors | agree | 135 | 3.44 | 4.48 | 2.61 | 300,000 | 0.0439 | 5.3e-04 | 3.4e-03 |
| repetition d=3 q=3 biased(10) p=0.01 | measurements | agree | 135 | 3.19 | 4.48 | 1.86 | 300,000 | 0.0433 | 5.3e-04 | 3.4e-03 |
| rotated d=3 q=3 dep1 p=0.01 | detectors | agree | 975 | 3.44 | 4.89 | 0.85 | 300,000 | 0.1487 | 9.2e-04 | 6.3e-03 |
| rotated d=3 q=3 dep1 p=0.01 | measurements | agree | 1,683 | 3.24 | 4.99 | 1.09 | 300,000 | 0.6662 | 1.2e-03 | 8.5e-03 |
| rotated d=3 q=3 biased(10) p=0.01 | detectors | agree | 975 | 3.73 | 4.89 | 1.14 | 300,000 | 0.0679 | 6.5e-04 | 4.4e-03 |
| rotated d=3 q=3 biased(10) p=0.01 | measurements | agree | 1,683 | 3.52 | 4.99 | 0.96 | 300,000 | 0.6660 | 1.2e-03 | 8.5e-03 |
| unrotated d=3 q=3 dep1 p=0.01 | detectors | agree | 2,109 | 2.68 | 5.04 | 0.65 | 300,000 | 0.1722 | 9.7e-04 | 6.8e-03 |
| unrotated d=3 q=3 dep1 p=0.01 | measurements | agree | 3,675 | 4.04 | 5.14 | 1.02 | 300,000 | 0.6662 | 1.2e-03 | 8.6e-03 |
| unrotated d=3 q=3 biased(10) p=0.01 | detectors | agree | 2,109 | 2.88 | 5.04 | 0.85 | 300,000 | 0.0662 | 6.4e-04 | 4.5e-03 |
| unrotated d=3 q=3 biased(10) p=0.01 | measurements | agree | 3,675 | 3.46 | 5.14 | 1.15 | 300,000 | 0.6659 | 1.2e-03 | 8.6e-03 |
| repetition d=3 q=5 dep1 p=0.01 | detectors | agree | 225 | 2.63 | 4.59 | 1.19 | 100,000 | 0.0787 | 1.2e-03 | 7.9e-03 |
| repetition d=3 q=5 dep1 p=0.01 | measurements | agree | 225 | 2.16 | 4.59 | 0.64 | 100,000 | 0.0904 | 1.3e-03 | 8.4e-03 |
| repetition d=3 q=5 biased(10) p=0.01 | detectors | agree | 225 | 2.90 | 4.59 | 1.43 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition d=3 q=5 biased(10) p=0.01 | measurements | agree | 225 | 2.86 | 4.59 | 1.17 | 100,000 | 0.0437 | 9.1e-04 | 6.0e-03 |
| rotated d=3 q=5 dep1 p=0.01 | detectors | agree | 1,625 | 3.08 | 4.99 | 0.70 | 100,000 | 0.1640 | 1.7e-03 | 1.2e-02 |
| rotated d=3 q=5 dep1 p=0.01 | measurements | agree | 2,805 | 3.34 | 5.09 | 1.02 | 100,000 | 0.7993 | 1.8e-03 | 1.3e-02 |
| rotated d=3 q=5 biased(10) p=0.01 | detectors | agree | 1,625 | 3.87 | 4.99 | 0.94 | 100,000 | 0.0680 | 1.1e-03 | 7.8e-03 |
| rotated d=3 q=5 biased(10) p=0.01 | measurements | agree | 2,805 | 3.11 | 5.09 | 0.95 | 100,000 | 0.7997 | 1.8e-03 | 1.3e-02 |
| unrotated d=3 q=5 dep1 p=0.01 | detectors | agree | 3,515 | 3.57 | 5.13 | 0.83 | 100,000 | 0.1895 | 1.8e-03 | 1.2e-02 |
| unrotated d=3 q=5 dep1 p=0.01 | measurements | agree | 6,125 | 4.50 | 5.24 | 1.01 | 100,000 | 0.7994 | 1.8e-03 | 1.3e-02 |
| unrotated d=3 q=5 biased(10) p=0.01 | detectors | agree | 3,515 | 3.23 | 5.13 | 0.85 | 100,000 | 0.0670 | 1.1e-03 | 7.9e-03 |
| unrotated d=3 q=5 biased(10) p=0.01 | measurements | agree | 6,125 | 3.59 | 5.24 | 0.96 | 100,000 | 0.8000 | 1.8e-03 | 1.3e-02 |
| repetition d=3 q=7 dep1 p=0.01 | detectors | agree | 315 | 2.43 | 4.66 | 1.11 | 100,000 | 0.0810 | 1.2e-03 | 8.1e-03 |
| repetition d=3 q=7 dep1 p=0.01 | measurements | agree | 315 | 2.21 | 4.66 | 0.52 | 100,000 | 0.0940 | 1.3e-03 | 8.6e-03 |
| repetition d=3 q=7 biased(10) p=0.01 | detectors | agree | 315 | 3.25 | 4.66 | 1.48 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition d=3 q=7 biased(10) p=0.01 | measurements | agree | 315 | 2.89 | 4.66 | 1.13 | 100,000 | 0.0437 | 9.1e-04 | 6.1e-03 |
| rotated d=3 q=7 dep1 p=0.01 | detectors | agree | 2,275 | 3.06 | 5.05 | 0.68 | 100,000 | 0.1704 | 1.7e-03 | 1.2e-02 |
| rotated d=3 q=7 dep1 p=0.01 | measurements | agree | 3,927 | 3.23 | 5.15 | 0.99 | 100,000 | 0.8573 | 1.6e-03 | 1.1e-02 |
| rotated d=3 q=7 biased(10) p=0.01 | detectors | agree | 2,275 | 4.00 | 5.05 | 0.94 | 100,000 | 0.0682 | 1.1e-03 | 7.9e-03 |
| rotated d=3 q=7 biased(10) p=0.01 | measurements | agree | 3,927 | 3.95 | 5.15 | 0.90 | 100,000 | 0.8568 | 1.6e-03 | 1.1e-02 |
| unrotated d=3 q=7 dep1 p=0.01 | detectors | agree | 4,921 | 3.37 | 5.20 | 0.83 | 100,000 | 0.1983 | 1.8e-03 | 1.3e-02 |
| unrotated d=3 q=7 dep1 p=0.01 | measurements | agree | 8,575 | 4.34 | 5.30 | 1.17 | 100,000 | 0.8565 | 1.6e-03 | 1.1e-02 |
| unrotated d=3 q=7 biased(10) p=0.01 | detectors | agree | 4,921 | 3.05 | 5.20 | 0.76 | 100,000 | 0.0672 | 1.1e-03 | 8.0e-03 |
| unrotated d=3 q=7 biased(10) p=0.01 | measurements | agree | 8,575 | 3.19 | 5.30 | 0.90 | 100,000 | 0.8564 | 1.6e-03 | 1.1e-02 |
| rotated d=5 q=3 dep1 p=0.01 | detectors | agree | 22,143 | 4.26 | 5.47 | 1.00 | 100,000 | 0.2099 | 1.8e-03 | 1.4e-02 |
| rotated d=5 q=3 dep1 p=0.01 | measurements | agree | 31,755 | 4.68 | 5.53 | 1.07 | 100,000 | 0.6658 | 2.1e-03 | 1.6e-02 |
| rotated d=5 q=5 biased(10) p=0.01 | detectors | agree | 36,905 | 4.08 | 5.56 | 1.40 | 100,000 | 0.0710 | 1.1e-03 | 8.6e-03 |
| rotated d=5 q=5 biased(10) p=0.01 | measurements | agree | 52,925 | 4.13 | 5.62 | 1.24 | 100,000 | 0.7991 | 1.8e-03 | 1.4e-02 |
| unrotated d=5 q=7 dep1 p=0.01 | detectors | agree | 142,107 | 4.81 | 5.79 | 1.07 | 100,000 | 0.2323 | 1.9e-03 | 1.5e-02 |
| unrotated d=5 q=7 dep1 p=0.01 | measurements | agree | 204,127 | 4.32 | 5.85 | 1.01 | 100,000 | 0.8561 | 1.6e-03 | 1.2e-02 |
| repetition d=5 q=3 biased(10) p=0.01 | detectors | agree | 975 | 3.27 | 4.89 | 0.96 | 100,000 | 0.0466 | 9.4e-04 | 6.5e-03 |
| repetition d=5 q=3 biased(10) p=0.01 | measurements | agree | 975 | 2.87 | 4.89 | 0.83 | 100,000 | 0.0483 | 9.6e-04 | 6.6e-03 |
| rotated d=3 q=257 dep1 p=0.01 | detectors | agree | 1,225 | 3.45 | 4.93 | 0.77 | 100,000 | 0.1900 | 1.8e-03 | 1.2e-02 |
| rotated d=3 q=257 dep1 p=0.01 | measurements | agree | 2,145 | 3.71 | 5.04 | 0.98 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated d=3 q=257 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated d=3 q=257 biased(10) p=0.01 | measurements | agree | 2,145 | 3.30 | 5.04 | 0.82 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated d=3 q=1031 dep1 p=0.01 | detectors | agree | 1,225 | 4.06 | 4.93 | 0.94 | 100,000 | 0.1903 | 1.8e-03 | 1.2e-02 |
| rotated d=3 q=1031 dep1 p=0.01 | measurements | agree | 2,145 | 3.27 | 5.04 | 1.24 | 100,000 | 0.9990 | 1.4e-04 | 1.0e-03 |
| rotated d=3 q=1031 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated d=3 q=1031 biased(10) p=0.01 | measurements | agree | 2,145 | 3.16 | 5.04 | 0.94 | 100,000 | 0.9989 | 1.5e-04 | 1.0e-03 |

### Correctness: noiseless determinism

Detectors and the observable of the noiseless circuits must all be 0. `tableau run` is one shot of `tableau_run` (also the noiseless tableau runs of the speed sweeps), `frame sampler` the shots of `stats_frame`.

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | path | sdim | quickqudits |
|---|---|---|---|
| rotated d=3 q=3 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=3 q=3 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=3 q=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=3 q=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=3 q=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=3 q=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=3 q=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=3 q=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition d=3 q=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=3 q=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated d=3 q=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=3 q=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition d=3 q=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=3 q=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated d=3 q=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=3 q=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition d=3 q=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=3 q=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated d=3 q=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=3 q=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=7 q=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=7 q=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=7 q=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=7 q=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=7 q=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=7 q=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated d=3 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=7 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=9 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=11 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=13 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=3 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=5 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=9 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=13 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=17 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition d=25 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=3 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=5 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated d=7 q=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=5 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=7 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=11 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=13 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=31 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=127 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=257 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=1031 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=65537 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=1000003 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated d=5 q=2147483629 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |

Measurement records of the noiseless circuits (which outcomes are random, and their pairwise correlations and joint values; histograms for q <= 16), sdim against QuickQudits:

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | verdict | tests | max abs z | threshold | shots each |
|---|---|---|---|---|---|
| rotated d=3 q=3 none | agree | 693 | 2.81 | 4.82 | 20,000 |
| rotated d=3 q=65537 none | agree | 861 | 1.73 | 4.86 | 20,000 |
| rotated d=3 q=1000003 none | agree | 861 | 1.00 | 4.86 | 20,000 |
| rotated d=3 q=2147483629 none | agree | 861 | 0.00 | 4.86 | 20,000 |
| repetition d=3 q=65537 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated d=3 q=65537 none | agree | 1,891 | 1.73 | 5.02 | 20,000 |
| repetition d=3 q=1000003 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated d=3 q=1000003 none | agree | 1,891 | 1.00 | 5.02 | 20,000 |
| repetition d=3 q=2147483629 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated d=3 q=2147483629 none | agree | 1,891 | 0.00 | 5.02 | 20,000 |
| rotated d=7 q=65537 none | agree | 93,961 | 2.00 | 5.72 | 20,000 |
| rotated d=7 q=1000003 none | agree | 93,961 | 1.41 | 5.72 | 20,000 |
| rotated d=7 q=2147483629 none | agree | 93,961 | 0.00 | 5.72 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against d (q = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 173 us (170 us - 185 us) | 530 us (521 us - 540 us) | 3.06 |
| rotated d=5 q=3 dep1 p=0.001 | 492 us (489 us - 508 us) | 2.06 ms (2.04 ms - 2.06 ms) | 4.18 |
| rotated d=7 q=3 dep1 p=0.001 | 1.16 ms (1.15 ms - 1.17 ms) | 6.21 ms (6.11 ms - 6.28 ms) | 5.35 |
| rotated d=9 q=3 dep1 p=0.001 | 2.37 ms (2.36 ms - 2.6 ms) | 13.5 ms (13.5 ms - 27.5 ms) | 5.72 |
| rotated d=11 q=3 dep1 p=0.001 | 4.2 ms (4.18 ms - 4.26 ms) | 38.9 ms (25.3 ms - 39.9 ms) | 9.27 |
| rotated d=13 q=3 dep1 p=0.001 | 6.98 ms (6.89 ms - 22.6 ms) | 56.8 ms (42.3 ms - 57.1 ms) | 8.14 |
| repetition d=3 q=3 dep1 p=0.001 | 89.4 us (87.5 us - 95.8 us) | 193 us (193 us - 207 us) | 2.16 |
| repetition d=5 q=3 dep1 p=0.001 | 162 us (158 us - 261 us) | 350 us (346 us - 362 us) | 2.17 |
| repetition d=9 q=3 dep1 p=0.001 | 371 us (370 us - 380 us) | 892 us (883 us - 901 us) | 2.41 |
| repetition d=13 q=3 dep1 p=0.001 | 658 us (648 us - 751 us) | 1.75 ms (1.73 ms - 1.75 ms) | 2.66 |
| repetition d=17 q=3 dep1 p=0.001 | 1.1 ms (1.1 ms - 1.22 ms) | 3.14 ms (3.1 ms - 3.27 ms) | 2.86 |
| repetition d=25 q=3 dep1 p=0.001 | 2.15 ms (2.14 ms - 2.19 ms) | 6.79 ms (6.67 ms - 6.86 ms) | 3.15 |
| unrotated d=3 q=3 dep1 p=0.001 | 212 us (208 us - 216 us) | 739 us (730 us - 749 us) | 3.49 |
| unrotated d=5 q=3 dep1 p=0.001 | 738 us (717 us - 828 us) | 3.75 ms (3.72 ms - 3.78 ms) | 5.08 |
| unrotated d=7 q=3 dep1 p=0.001 | 2 ms (1.99 ms - 2.01 ms) | 11.3 ms (11.1 ms - 25.4 ms) | 5.64 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 61.2 us (57.4 us - 70.7 us) | 4.5 ms (4.47 ms - 4.53 ms) | 73.5 |
| rotated d=5 q=3 dep1 p=0.001 | 455 us (445 us - 527 us) | 24.4 ms (24.3 ms - 24.4 ms) | 53.6 |
| rotated d=7 q=3 dep1 p=0.001 | 2.83 ms (2.82 ms - 2.85 ms) | 84.5 ms (84.1 ms - 84.5 ms) | 29.8 |
| rotated d=9 q=3 dep1 p=0.001 | 12.2 ms (12.1 ms - 31.5 ms) | 245 ms (245 ms - 246 ms) | 20.1 |
| rotated d=11 q=3 dep1 p=0.001 | 62.9 ms (62.6 ms - 64.8 ms) | 629 ms (627 ms - 630 ms) | 10 |
| rotated d=13 q=3 dep1 p=0.001 | 185 ms (184 ms - 185 ms) | 1.49 s (1.48 s - 1.5 s) | 8.06 |
| repetition d=3 q=3 dep1 p=0.001 | 32.6 us (28.8 us - 40.2 us) | 852 us (848 us - 872 us) | 26.1 |
| repetition d=5 q=3 dep1 p=0.001 | 40.1 us (34.9 us - 47.8 us) | 2.55 ms (2.54 ms - 2.6 ms) | 63.6 |
| repetition d=9 q=3 dep1 p=0.001 | 94.3 us (89.7 us - 102 us) | 8.98 ms (8.97 ms - 8.99 ms) | 95.2 |
| repetition d=13 q=3 dep1 p=0.001 | 242 us (237 us - 248 us) | 20.3 ms (20.3 ms - 20.4 ms) | 83.9 |
| repetition d=17 q=3 dep1 p=0.001 | 620 us (602 us - 983 us) | 38.3 ms (38.1 ms - 38.5 ms) | 61.7 |
| repetition d=25 q=3 dep1 p=0.001 | 2.37 ms (2.33 ms - 22.3 ms) | 103 ms (102 ms - 103 ms) | 43.4 |
| unrotated d=3 q=3 dep1 p=0.001 | 92.5 us (88.3 us - 101 us) | 7.2 ms (7.18 ms - 7.23 ms) | 77.8 |
| unrotated d=5 q=3 dep1 p=0.001 | 1.15 ms (1.14 ms - 1.18 ms) | 47.8 ms (47.7 ms - 48.2 ms) | 41.6 |
| unrotated d=7 q=3 dep1 p=0.001 | 8.55 ms (8.53 ms - 26.6 ms) | 201 ms (200 ms - 203 ms) | 23.5 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 604 us (554 us - 645 us) | 14.5 ms (14.4 ms - 14.6 ms) | 24 |
| rotated d=5 q=3 dep1 p=0.001 | 977 us (968 us - 1.01 ms) | 75.4 ms (75.4 ms - 75.6 ms) | 77.2 |
| rotated d=7 q=3 dep1 p=0.001 | 4.97 ms (4.95 ms - 5.2 ms) | 239 ms (238 ms - 239 ms) | 48 |
| rotated d=9 q=3 dep1 p=0.001 | 20.1 ms (19.9 ms - 21.1 ms) | 591 ms (589 ms - 593 ms) | 29.3 |
| rotated d=11 q=3 dep1 p=0.001 | 77 ms (77 ms - 78.2 ms) | 1.32 s (1.31 s - 1.33 s) | 17.1 |
| rotated d=13 q=3 dep1 p=0.001 | 212 ms (211 ms - 213 ms) | 2.86 s (2.64 s - 2.88 s) | 13.5 |
| repetition d=3 q=3 dep1 p=0.001 | 430 us (425 us - 442 us) | 2.85 ms (2.82 ms - 2.86 ms) | 6.62 |
| repetition d=5 q=3 dep1 p=0.001 | 484 us (468 us - 515 us) | 8.26 ms (8.23 ms - 8.51 ms) | 17.1 |
| repetition d=9 q=3 dep1 p=0.001 | 430 us (424 us - 444 us) | 28.1 ms (28.1 ms - 28.2 ms) | 65.4 |
| repetition d=13 q=3 dep1 p=0.001 | 926 us (905 us - 959 us) | 61.8 ms (61.6 ms - 63.2 ms) | 66.7 |
| repetition d=17 q=3 dep1 p=0.001 | 1.98 ms (1.96 ms - 1.99 ms) | 113 ms (112 ms - 113 ms) | 57.1 |
| repetition d=25 q=3 dep1 p=0.001 | 6.01 ms (6.01 ms - 6.31 ms) | 272 ms (271 ms - 299 ms) | 45.2 |
| unrotated d=3 q=3 dep1 p=0.001 | 654 us (644 us - 733 us) | 23 ms (22.9 ms - 23.3 ms) | 35.2 |
| unrotated d=5 q=3 dep1 p=0.001 | 2.11 ms (2.1 ms - 2.13 ms) | 138 ms (137 ms - 139 ms) | 65.3 |
| unrotated d=7 q=3 dep1 p=0.001 | 13 ms (13 ms - 13 ms) | 489 ms (488 ms - 492 ms) | 37.6 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 40.5 ns (40.5 ns - 43.1 ns) | 10.8 us (10.6 us - 11 us) | 267 |
| rotated d=5 q=3 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 44.3 us (44.3 us - 44.8 us) | 252 |
| rotated d=7 q=3 dep1 p=0.001 | 485 ns (485 ns - 487 ns) | 142 us (141 us - 145 us) | 293 |
| rotated d=9 q=3 dep1 p=0.001 | 1.06 us (1.06 us - 1.06 us) | 415 us (414 us - 415 us) | 392 |
| rotated d=11 q=3 dep1 p=0.001 | 1.94 us (1.94 us - 1.95 us) | 867 us (859 us - 869 us) | 446 |
| rotated d=13 q=3 dep1 p=0.001 | 3.25 us (3.24 us - 3.26 us) | 1.64 ms (1.63 ms - 1.64 ms) | 504 |
| repetition d=3 q=3 dep1 p=0.001 | 7.45 ns (7.44 ns - 8.73 ns) | 1.96 us (1.95 us - 1.96 us) | 263 |
| repetition d=5 q=3 dep1 p=0.001 | 11.1 ns (11 ns - 13.7 ns) | 6.4 us (6.38 us - 6.42 us) | 577 |
| repetition d=9 q=3 dep1 p=0.001 | 36.5 ns (36.4 ns - 37.5 ns) | 18.5 us (18.4 us - 18.6 us) | 507 |
| repetition d=13 q=3 dep1 p=0.001 | 71.1 ns (71 ns - 71.6 ns) | 35.4 us (35.2 us - 35.6 us) | 498 |
| repetition d=17 q=3 dep1 p=0.001 | 120 ns (120 ns - 120 ns) | 62.3 us (62.2 us - 62.7 us) | 519 |
| repetition d=25 q=3 dep1 p=0.001 | 266 ns (266 ns - 267 ns) | 168 us (168 us - 173 us) | 632 |
| unrotated d=3 q=3 dep1 p=0.001 | 59.9 ns (59.8 ns - 60.2 ns) | 16.1 us (16.1 us - 16.1 us) | 269 |
| unrotated d=5 q=3 dep1 p=0.001 | 294 ns (294 ns - 295 ns) | 84.9 us (84.5 us - 84.9 us) | 288 |
| unrotated d=7 q=3 dep1 p=0.001 | 883 ns (882 ns - 884 ns) | 344 us (341 us - 345 us) | 390 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 181 ns (181 ns - 181 ns) | 10 us (10 us - 10.1 us) | 55.4 |
| rotated d=5 q=3 dep1 p=0.001 | 795 ns (795 ns - 795 ns) | 45.5 us (45.4 us - 45.8 us) | 57.3 |
| rotated d=7 q=3 dep1 p=0.001 | 2.19 us (2.19 us - 2.2 us) | 142 us (142 us - 143 us) | 64.9 |
| rotated d=9 q=3 dep1 p=0.001 | 4.88 us (4.88 us - 4.88 us) | 423 us (423 us - 424 us) | 86.8 |
| rotated d=11 q=3 dep1 p=0.001 | 8.84 us (8.84 us - 8.84 us) | 841 us (840 us - 849 us) | 95.1 |
| rotated d=13 q=3 dep1 p=0.001 | 14.5 us (14.5 us - 14.5 us) | 1.6 ms (1.59 ms - 1.61 ms) | 110 |
| repetition d=3 q=3 dep1 p=0.001 | 35.5 ns (35.5 ns - 38.1 ns) | 1.93 us (1.93 us - 1.93 us) | 54.3 |
| repetition d=5 q=3 dep1 p=0.001 | 94.7 ns (94.5 ns - 94.9 ns) | 5.99 us (5.98 us - 6.01 us) | 63.3 |
| repetition d=9 q=3 dep1 p=0.001 | 383 ns (381 ns - 386 ns) | 17.8 us (17.7 us - 17.8 us) | 46.3 |
| repetition d=13 q=3 dep1 p=0.001 | 673 ns (673 ns - 674 ns) | 34 us (33.8 us - 34.1 us) | 50.6 |
| repetition d=17 q=3 dep1 p=0.001 | 1.17 us (1.17 us - 1.17 us) | 59.2 us (58.6 us - 59.6 us) | 50.5 |
| repetition d=25 q=3 dep1 p=0.001 | 2.51 us (2.51 us - 2.52 us) | 160 us (160 us - 160 us) | 63.7 |
| unrotated d=3 q=3 dep1 p=0.001 | 261 ns (260 ns - 261 ns) | 15.8 us (15.8 us - 15.9 us) | 60.7 |
| unrotated d=5 q=3 dep1 p=0.001 | 1.33 us (1.33 us - 1.34 us) | 82.8 us (82.7 us - 83.2 us) | 62.1 |
| unrotated d=7 q=3 dep1 p=0.001 | 4.08 us (4.08 us - 4.11 us) | 347 us (346 us - 348 us) | 85.1 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 207 us (198 us - 228 us) | not supported | - |
| rotated d=5 q=3 dep1 p=0.001 | 894 us (885 us - 907 us) | not supported | - |
| rotated d=7 q=3 dep1 p=0.001 | 2.48 ms (2.48 ms - 2.61 ms) | not supported | - |
| rotated d=9 q=3 dep1 p=0.001 | 5.38 ms (5.36 ms - 5.51 ms) | not supported | - |
| rotated d=11 q=3 dep1 p=0.001 | 11.7 ms (11.7 ms - 12.2 ms) | not supported | - |
| rotated d=13 q=3 dep1 p=0.001 | 19.4 ms (19.2 ms - 21.2 ms) | not supported | - |
| repetition d=3 q=3 dep1 p=0.001 | 69.1 us (66 us - 75.2 us) | not supported | - |
| repetition d=5 q=3 dep1 p=0.001 | 133 us (130 us - 145 us) | not supported | - |
| repetition d=9 q=3 dep1 p=0.001 | 355 us (347 us - 373 us) | not supported | - |
| repetition d=13 q=3 dep1 p=0.001 | 707 us (699 us - 726 us) | not supported | - |
| repetition d=17 q=3 dep1 p=0.001 | 1.18 ms (1.17 ms - 1.18 ms) | not supported | - |
| repetition d=25 q=3 dep1 p=0.001 | 2.49 ms (2.48 ms - 2.5 ms) | not supported | - |
| unrotated d=3 q=3 dep1 p=0.001 | 310 us (305 us - 471 us) | not supported | - |
| unrotated d=5 q=3 dep1 p=0.001 | 1.51 ms (1.5 ms - 1.52 ms) | not supported | - |
| unrotated d=7 q=3 dep1 p=0.001 | 4.64 ms (4.63 ms - 4.81 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 42.9 us (41.4 us - 44.5 us) | not supported | - |
| rotated d=5 q=3 dep1 p=0.001 | 201 us (198 us - 543 us) | not supported | - |
| rotated d=7 q=3 dep1 p=0.001 | 552 us (551 us - 555 us) | not supported | - |
| rotated d=9 q=3 dep1 p=0.001 | 1.21 ms (1.19 ms - 1.23 ms) | not supported | - |
| rotated d=11 q=3 dep1 p=0.001 | 2.24 ms (2.23 ms - 2.25 ms) | not supported | - |
| rotated d=13 q=3 dep1 p=0.001 | 3.98 ms (3.92 ms - 4.06 ms) | not supported | - |
| repetition d=3 q=3 dep1 p=0.001 | 22 us (21.5 us - 29.9 us) | not supported | - |
| repetition d=5 q=3 dep1 p=0.001 | 29.2 us (27.3 us - 31.1 us) | not supported | - |
| repetition d=9 q=3 dep1 p=0.001 | 65.8 us (63 us - 72.7 us) | not supported | - |
| repetition d=13 q=3 dep1 p=0.001 | 111 us (110 us - 113 us) | not supported | - |
| repetition d=17 q=3 dep1 p=0.001 | 175 us (173 us - 383 us) | not supported | - |
| repetition d=25 q=3 dep1 p=0.001 | 341 us (341 us - 354 us) | not supported | - |
| unrotated d=3 q=3 dep1 p=0.001 | 77.3 us (75.1 us - 509 us) | not supported | - |
| unrotated d=5 q=3 dep1 p=0.001 | 340 us (339 us - 347 us) | not supported | - |
| unrotated d=7 q=3 dep1 p=0.001 | 993 us (991 us - 1 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 20.1 ns (20 ns - 20.8 ns) | not supported | - |
| rotated d=5 q=3 dep1 p=0.001 | 103 ns (102 ns - 103 ns) | not supported | - |
| rotated d=7 q=3 dep1 p=0.001 | 262 ns (261 ns - 262 ns) | not supported | - |
| rotated d=9 q=3 dep1 p=0.001 | 536 ns (534 ns - 537 ns) | not supported | - |
| rotated d=11 q=3 dep1 p=0.001 | 901 ns (896 ns - 902 ns) | not supported | - |
| rotated d=13 q=3 dep1 p=0.001 | 1.54 us (1.54 us - 1.54 us) | not supported | - |
| repetition d=3 q=3 dep1 p=0.001 | 4.69 ns (4.66 ns - 4.72 ns) | not supported | - |
| repetition d=5 q=3 dep1 p=0.001 | 10.6 ns (10.5 ns - 11.2 ns) | not supported | - |
| repetition d=9 q=3 dep1 p=0.001 | 40.1 ns (40 ns - 40.3 ns) | not supported | - |
| repetition d=13 q=3 dep1 p=0.001 | 81.8 ns (81.6 ns - 82.2 ns) | not supported | - |
| repetition d=17 q=3 dep1 p=0.001 | 146 ns (145 ns - 146 ns) | not supported | - |
| repetition d=25 q=3 dep1 p=0.001 | 293 ns (293 ns - 294 ns) | not supported | - |
| unrotated d=3 q=3 dep1 p=0.001 | 30.4 ns (30.3 ns - 30.6 ns) | not supported | - |
| unrotated d=5 q=3 dep1 p=0.001 | 164 ns (164 ns - 165 ns) | not supported | - |
| unrotated d=7 q=3 dep1 p=0.001 | 449 ns (448 ns - 450 ns) | not supported | - |


### Speed against q (rotated surface code, d = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 492 us (489 us - 508 us) | 2.06 ms (2.04 ms - 2.06 ms) | 4.18 |
| rotated d=5 q=5 dep1 p=0.001 | 499 us (495 us - 512 us) | 2.08 ms (2.06 ms - 2.14 ms) | 4.17 |
| rotated d=5 q=7 dep1 p=0.001 | 496 us (490 us - 560 us) | 2.09 ms (2.09 ms - 2.1 ms) | 4.22 |
| rotated d=5 q=11 dep1 p=0.001 | 499 us (493 us - 593 us) | 2.13 ms (2.12 ms - 2.15 ms) | 4.28 |
| rotated d=5 q=13 dep1 p=0.001 | 512 us (497 us - 602 us) | 2.09 ms (2.08 ms - 2.1 ms) | 4.07 |
| rotated d=5 q=31 dep1 p=0.001 | 495 us (491 us - 601 us) | 2.2 ms (2.19 ms - 2.22 ms) | 4.44 |
| rotated d=5 q=127 dep1 p=0.001 | 511 us (496 us - 610 us) | 3.96 ms (3.94 ms - 4.01 ms) | 7.75 |
| rotated d=5 q=257 dep1 p=0.001 | 502 us (492 us - 609 us) | 11.3 ms (11.3 ms - 11.7 ms) | 22.6 |
| rotated d=5 q=1031 dep1 p=0.001 | 520 us (512 us - 633 us) | 162 ms (161 ms - 163 ms) | 312 |
| rotated d=5 q=65537 dep1 p=0.001 | 528 us (516 us - 625 us) | memory | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 506 us (501 us - 514 us) | memory | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 517 us (513 us - 624 us) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 455 us (445 us - 527 us) | 24.4 ms (24.3 ms - 24.4 ms) | 53.6 |
| rotated d=5 q=5 dep1 p=0.001 | 449 us (444 us - 459 us) | 25.6 ms (25.6 ms - 26 ms) | 57.1 |
| rotated d=5 q=7 dep1 p=0.001 | 461 us (457 us - 469 us) | 27.1 ms (27.1 ms - 27.6 ms) | 58.8 |
| rotated d=5 q=11 dep1 p=0.001 | 454 us (448 us - 462 us) | 28.4 ms (28.3 ms - 28.4 ms) | 62.4 |
| rotated d=5 q=13 dep1 p=0.001 | 453 us (447 us - 470 us) | 28.9 ms (28.8 ms - 29 ms) | 63.7 |
| rotated d=5 q=31 dep1 p=0.001 | 453 us (450 us - 462 us) | 32.2 ms (32.1 ms - 32.3 ms) | 71.1 |
| rotated d=5 q=127 dep1 p=0.001 | 459 us (452 us - 467 us) | 37.1 ms (37.1 ms - 37.3 ms) | 80.9 |
| rotated d=5 q=257 dep1 p=0.001 | 468 us (461 us - 503 us) | 33.8 ms (33.8 ms - 34 ms) | 72.4 |
| rotated d=5 q=1031 dep1 p=0.001 | 467 us (458 us - 481 us) | 39.2 ms (39.1 ms - 39.2 ms) | 83.9 |
| rotated d=5 q=65537 dep1 p=0.001 | 493 us (485 us - 504 us) | 35.3 ms (35.3 ms - 35.6 ms) | 71.6 |
| rotated d=5 q=1000003 dep1 p=0.001 | 480 us (472 us - 489 us) | 45.2 ms (45.1 ms - 45.5 ms) | 94.1 |
| rotated d=5 q=2147483629 dep1 p=0.001 | 585 us (577 us - 596 us) | 79.5 ms (79.1 ms - 80.1 ms) | 136 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 977 us (968 us - 1.01 ms) | 75.4 ms (75.4 ms - 75.6 ms) | 77.2 |
| rotated d=5 q=5 dep1 p=0.001 | 991 us (977 us - 1 ms) | 76.2 ms (75.5 ms - 76.3 ms) | 77 |
| rotated d=5 q=7 dep1 p=0.001 | 927 us (918 us - 932 us) | 78.3 ms (78 ms - 78.7 ms) | 84.5 |
| rotated d=5 q=11 dep1 p=0.001 | 932 us (915 us - 959 us) | 81.2 ms (81 ms - 81.6 ms) | 87.2 |
| rotated d=5 q=13 dep1 p=0.001 | 928 us (917 us - 980 us) | 82.4 ms (81.9 ms - 82.8 ms) | 88.8 |
| rotated d=5 q=31 dep1 p=0.001 | 948 us (922 us - 979 us) | 94.4 ms (94.2 ms - 94.6 ms) | 99.6 |
| rotated d=5 q=127 dep1 p=0.001 | 932 us (925 us - 945 us) | 250 ms (250 ms - 252 ms) | 269 |
| rotated d=5 q=257 dep1 p=0.001 | 1.01 ms (1 ms - 1.03 ms) | 743 ms (742 ms - 743 ms) | 736 |
| rotated d=5 q=1031 dep1 p=0.001 | 971 us (960 us - 980 us) | 10.5 s (10.5 s - 10.5 s) | 1.08e+04 |
| rotated d=5 q=65537 dep1 p=0.001 | 1.04 ms (1.03 ms - 1.06 ms) | memory | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 955 us (945 us - 994 us) | memory | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 1.07 ms (1.06 ms - 1.08 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 44.3 us (44.3 us - 44.8 us) | 252 |
| rotated d=5 q=5 dep1 p=0.001 | 177 ns (177 ns - 178 ns) | 43.2 us (43 us - 43.3 us) | 244 |
| rotated d=5 q=7 dep1 p=0.001 | 176 ns (176 ns - 176 ns) | 42.9 us (42.6 us - 43 us) | 244 |
| rotated d=5 q=11 dep1 p=0.001 | 176 ns (176 ns - 176 ns) | 42.8 us (42.6 us - 43 us) | 243 |
| rotated d=5 q=13 dep1 p=0.001 | 176 ns (176 ns - 179 ns) | 43.3 us (43.2 us - 43.5 us) | 246 |
| rotated d=5 q=31 dep1 p=0.001 | 178 ns (178 ns - 179 ns) | 49.8 us (49.7 us - 49.8 us) | 279 |
| rotated d=5 q=127 dep1 p=0.001 | 177 ns (176 ns - 177 ns) | 56.8 us (56.6 us - 57.5 us) | 322 |
| rotated d=5 q=257 dep1 p=0.001 | 186 ns (186 ns - 187 ns) | 138 us (137 us - 138 us) | 739 |
| rotated d=5 q=1031 dep1 p=0.001 | 185 ns (184 ns - 185 ns) | 2.62 ms (2.62 ms - 2.64 ms) | 1.42e+04 |
| rotated d=5 q=65537 dep1 p=0.001 | 209 ns (209 ns - 210 ns) | memory | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 216 ns (215 ns - 217 ns) | memory | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 211 ns (210 ns - 211 ns) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 795 ns (795 ns - 795 ns) | 45.5 us (45.4 us - 45.8 us) | 57.3 |
| rotated d=5 q=5 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 44 us (43.8 us - 44.3 us) | 34.7 |
| rotated d=5 q=7 dep1 p=0.001 | 1.26 us (1.26 us - 1.27 us) | 43.2 us (43.2 us - 43.3 us) | 34.2 |
| rotated d=5 q=11 dep1 p=0.001 | 1.27 us (1.26 us - 1.27 us) | 43.4 us (43.2 us - 44.2 us) | 34.3 |
| rotated d=5 q=13 dep1 p=0.001 | 1.28 us (1.28 us - 1.28 us) | 43.7 us (43.4 us - 44.1 us) | 34.2 |
| rotated d=5 q=31 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 49.2 us (49 us - 49.3 us) | 38.7 |
| rotated d=5 q=127 dep1 p=0.001 | 1.27 us (1.26 us - 1.27 us) | 55.9 us (55.7 us - 56 us) | 44.1 |
| rotated d=5 q=257 dep1 p=0.001 | 1.3 us (1.3 us - 1.31 us) | 137 us (137 us - 138 us) | 105 |
| rotated d=5 q=1031 dep1 p=0.001 | 1.29 us (1.29 us - 1.3 us) | 2.62 ms (2.62 ms - 2.62 ms) | 2.02e+03 |
| rotated d=5 q=65537 dep1 p=0.001 | 1.33 us (1.33 us - 1.33 us) | memory | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 1.35 us (1.34 us - 1.35 us) | memory | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 1.34 us (1.33 us - 1.34 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 894 us (885 us - 907 us) | not supported | - |
| rotated d=5 q=5 dep1 p=0.001 | 1.18 ms (1.17 ms - 1.18 ms) | not supported | - |
| rotated d=5 q=7 dep1 p=0.001 | 900 us (891 us - 913 us) | not supported | - |
| rotated d=5 q=11 dep1 p=0.001 | 895 us (889 us - 916 us) | not supported | - |
| rotated d=5 q=13 dep1 p=0.001 | 896 us (887 us - 914 us) | not supported | - |
| rotated d=5 q=31 dep1 p=0.001 | 884 us (879 us - 906 us) | not supported | - |
| rotated d=5 q=127 dep1 p=0.001 | 893 us (884 us - 916 us) | not supported | - |
| rotated d=5 q=257 dep1 p=0.001 | 1.19 ms (1.19 ms - 1.22 ms) | not supported | - |
| rotated d=5 q=1031 dep1 p=0.001 | 922 us (915 us - 935 us) | not supported | - |
| rotated d=5 q=65537 dep1 p=0.001 | 1.22 ms (1.22 ms - 1.23 ms) | not supported | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 937 us (933 us - 948 us) | not supported | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 993 us (984 us - 1.01 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 201 us (198 us - 543 us) | not supported | - |
| rotated d=5 q=5 dep1 p=0.001 | 253 us (252 us - 256 us) | not supported | - |
| rotated d=5 q=7 dep1 p=0.001 | 213 us (208 us - 238 us) | not supported | - |
| rotated d=5 q=11 dep1 p=0.001 | 210 us (209 us - 215 us) | not supported | - |
| rotated d=5 q=13 dep1 p=0.001 | 209 us (209 us - 212 us) | not supported | - |
| rotated d=5 q=31 dep1 p=0.001 | 213 us (209 us - 222 us) | not supported | - |
| rotated d=5 q=127 dep1 p=0.001 | 211 us (210 us - 223 us) | not supported | - |
| rotated d=5 q=257 dep1 p=0.001 | 247 us (246 us - 248 us) | not supported | - |
| rotated d=5 q=1031 dep1 p=0.001 | 214 us (211 us - 224 us) | not supported | - |
| rotated d=5 q=65537 dep1 p=0.001 | 249 us (247 us - 250 us) | not supported | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 210 us (208 us - 214 us) | not supported | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 220 us (219 us - 221 us) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 dep1 p=0.001 | 103 ns (102 ns - 103 ns) | not supported | - |
| rotated d=5 q=5 dep1 p=0.001 | 91.3 ns (91.2 ns - 91.7 ns) | not supported | - |
| rotated d=5 q=7 dep1 p=0.001 | 89 ns (88.8 ns - 89.4 ns) | not supported | - |
| rotated d=5 q=11 dep1 p=0.001 | 88.9 ns (88.5 ns - 89 ns) | not supported | - |
| rotated d=5 q=13 dep1 p=0.001 | 89.1 ns (88.8 ns - 89.3 ns) | not supported | - |
| rotated d=5 q=31 dep1 p=0.001 | 88.4 ns (88.3 ns - 88.7 ns) | not supported | - |
| rotated d=5 q=127 dep1 p=0.001 | 88.6 ns (88.4 ns - 89 ns) | not supported | - |
| rotated d=5 q=257 dep1 p=0.001 | 92.5 ns (92.3 ns - 93.1 ns) | not supported | - |
| rotated d=5 q=1031 dep1 p=0.001 | 92.6 ns (92.5 ns - 92.9 ns) | not supported | - |
| rotated d=5 q=65537 dep1 p=0.001 | 117 ns (117 ns - 118 ns) | not supported | - |
| rotated d=5 q=1000003 dep1 p=0.001 | 117 ns (117 ns - 119 ns) | not supported | - |
| rotated d=5 q=2147483629 dep1 p=0.001 | 116 ns (116 ns - 117 ns) | not supported | - |


### Sampling against q without noise (rotated, d = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 none | 112 ns (112 ns - 112 ns) | 15 us (15 us - 15.1 us) | 134 |
| rotated d=5 q=257 none | 124 ns (124 ns - 125 ns) | 14.3 us (14.3 us - 14.3 us) | 115 |
| rotated d=5 q=65537 none | 149 ns (148 ns - 149 ns) | 14.5 us (14.4 us - 14.5 us) | 97.3 |
| rotated d=5 q=1000003 none | 154 ns (154 ns - 155 ns) | 14.6 us (14.6 us - 14.6 us) | 94.6 |
| rotated d=5 q=2147483629 none | 149 ns (149 ns - 149 ns) | 15.7 us (15.7 us - 15.7 us) | 105 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated d=5 q=3 none | 690 ns (689 ns - 690 ns) | 13.6 us (13.6 us - 13.7 us) | 19.7 |
| rotated d=5 q=257 none | 1.05 us (1.05 us - 1.05 us) | 13.1 us (13.1 us - 13.2 us) | 12.5 |
| rotated d=5 q=65537 none | 1.08 us (1.08 us - 1.08 us) | 13.1 us (13.1 us - 13.1 us) | 12.1 |
| rotated d=5 q=1000003 none | 1.08 us (1.08 us - 1.08 us) | 13.3 us (13.3 us - 13.3 us) | 12.3 |
| rotated d=5 q=2147483629 none | 1.1 us (1.1 us - 1.1 us) | 14.4 us (14.3 us - 14.4 us) | 13.1 |


### First calls in a warm process

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 1.41 ms | 237 ms |
| rotated d=5 q=3 dep1 p=0.001 | 1.76 ms | 153 ms |
| rotated d=7 q=3 dep1 p=0.001 | 2.69 ms | 140 ms |
| rotated d=9 q=3 dep1 p=0.001 | 4.43 ms | 143 ms |
| rotated d=11 q=3 dep1 p=0.001 | 6.2 ms | 183 ms |
| rotated d=13 q=3 dep1 p=0.001 | 9.32 ms | 179 ms |
| repetition d=3 q=3 dep1 p=0.001 | 1.2 ms | 112 ms |
| repetition d=5 q=3 dep1 p=0.001 | 1.35 ms | 145 ms |
| repetition d=9 q=3 dep1 p=0.001 | 1.62 ms | 171 ms |
| repetition d=13 q=3 dep1 p=0.001 | 1.92 ms | 167 ms |
| repetition d=17 q=3 dep1 p=0.001 | 2.4 ms | 143 ms |
| repetition d=25 q=3 dep1 p=0.001 | 4.13 ms | 175 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 1.45 ms | 120 ms |
| unrotated d=5 q=3 dep1 p=0.001 | 2.06 ms | 154 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 4.01 ms | 221 ms |

**tableau_run**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 2.96 ms | 155 ms |
| rotated d=5 q=3 dep1 p=0.001 | 4.04 ms | 176 ms |
| rotated d=7 q=3 dep1 p=0.001 | 7.27 ms | 257 ms |
| rotated d=9 q=3 dep1 p=0.001 | 18.6 ms | 413 ms |
| rotated d=11 q=3 dep1 p=0.001 | 67 ms | 786 ms |
| rotated d=13 q=3 dep1 p=0.001 | 190 ms | 1.64 s |
| repetition d=3 q=3 dep1 p=0.001 | 2.91 ms | 152 ms |
| repetition d=5 q=3 dep1 p=0.001 | 2.89 ms | 154 ms |
| repetition d=9 q=3 dep1 p=0.001 | 3.36 ms | 160 ms |
| repetition d=13 q=3 dep1 p=0.001 | 3.55 ms | 172 ms |
| repetition d=17 q=3 dep1 p=0.001 | 4.82 ms | 191 ms |
| repetition d=25 q=3 dep1 p=0.001 | 7.35 ms | 275 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 3.01 ms | 158 ms |
| unrotated d=5 q=3 dep1 p=0.001 | 5.11 ms | 223 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 13.8 ms | 374 ms |

**frame_compile**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 34.2 ms | 14.8 ms |
| rotated d=5 q=3 dep1 p=0.001 | 76.5 ms | 76 ms |
| rotated d=7 q=3 dep1 p=0.001 | 61.6 ms | 242 ms |
| rotated d=9 q=3 dep1 p=0.001 | 80.3 ms | 604 ms |
| rotated d=11 q=3 dep1 p=0.001 | 132 ms | 1.35 s |
| rotated d=13 q=3 dep1 p=0.001 | 272 ms | 2.83 s |
| repetition d=3 q=3 dep1 p=0.001 | 32.6 ms | 3.22 ms |
| repetition d=5 q=3 dep1 p=0.001 | 32.7 ms | 8.72 ms |
| repetition d=9 q=3 dep1 p=0.001 | 73.2 ms | 28.4 ms |
| repetition d=13 q=3 dep1 p=0.001 | 74.7 ms | 61.9 ms |
| repetition d=17 q=3 dep1 p=0.001 | 56.6 ms | 115 ms |
| repetition d=25 q=3 dep1 p=0.001 | 63 ms | 279 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 33.7 ms | 23.2 ms |
| unrotated d=5 q=3 dep1 p=0.001 | 77.7 ms | 139 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 73.9 ms | 530 ms |

**frame_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 602 us | 14.7 ms |
| rotated d=5 q=3 dep1 p=0.001 | 3.43 ms | 75.9 ms |
| rotated d=7 q=3 dep1 p=0.001 | 7.94 ms | 240 ms |
| rotated d=9 q=3 dep1 p=0.001 | 23.9 ms | 594 ms |
| rotated d=11 q=3 dep1 p=0.001 | 76.6 ms | 1.32 s |
| rotated d=13 q=3 dep1 p=0.001 | 212 ms | 2.79 s |
| repetition d=3 q=3 dep1 p=0.001 | 459 us | 3.01 ms |
| repetition d=5 q=3 dep1 p=0.001 | 525 us | 8.46 ms |
| repetition d=9 q=3 dep1 p=0.001 | 6.29 ms | 28.4 ms |
| repetition d=13 q=3 dep1 p=0.001 | 3 ms | 62 ms |
| repetition d=17 q=3 dep1 p=0.001 | 4.44 ms | 114 ms |
| repetition d=25 q=3 dep1 p=0.001 | 8.63 ms | 275 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 704 us | 23.4 ms |
| unrotated d=5 q=3 dep1 p=0.001 | 4.59 ms | 139 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 16.2 ms | 493 ms |

**measure_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 52.7 ms | 14.6 ms |
| rotated d=5 q=3 dep1 p=0.001 | 7.95 ms | 74.7 ms |
| rotated d=7 q=3 dep1 p=0.001 | 10.9 ms | 239 ms |
| rotated d=9 q=3 dep1 p=0.001 | 23.9 ms | 589 ms |
| rotated d=11 q=3 dep1 p=0.001 | 70.3 ms | 1.31 s |
| rotated d=13 q=3 dep1 p=0.001 | 197 ms | 2.88 s |
| repetition d=3 q=3 dep1 p=0.001 | 42.2 ms | 3.71 ms |
| repetition d=5 q=3 dep1 p=0.001 | 40.9 ms | 9.37 ms |
| repetition d=9 q=3 dep1 p=0.001 | 313 us | 28 ms |
| repetition d=13 q=3 dep1 p=0.001 | 338 us | 60.7 ms |
| repetition d=17 q=3 dep1 p=0.001 | 381 us | 112 ms |
| repetition d=25 q=3 dep1 p=0.001 | 424 us | 268 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 49.2 ms | 23.3 ms |
| unrotated d=5 q=3 dep1 p=0.001 | 8.79 ms | 137 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 22.5 ms | 491 ms |

**dem**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 586 us | not supported |
| rotated d=5 q=3 dep1 p=0.001 | 1.79 ms | not supported |
| rotated d=7 q=3 dep1 p=0.001 | 4.32 ms | not supported |
| rotated d=9 q=3 dep1 p=0.001 | 8.92 ms | not supported |
| rotated d=11 q=3 dep1 p=0.001 | 16.4 ms | not supported |
| rotated d=13 q=3 dep1 p=0.001 | 29.4 ms | not supported |
| repetition d=3 q=3 dep1 p=0.001 | 288 us | not supported |
| repetition d=5 q=3 dep1 p=0.001 | 428 us | not supported |
| repetition d=9 q=3 dep1 p=0.001 | 771 us | not supported |
| repetition d=13 q=3 dep1 p=0.001 | 1.35 ms | not supported |
| repetition d=17 q=3 dep1 p=0.001 | 2.15 ms | not supported |
| repetition d=25 q=3 dep1 p=0.001 | 3.97 ms | not supported |
| unrotated d=3 q=3 dep1 p=0.001 | 772 us | not supported |
| unrotated d=5 q=3 dep1 p=0.001 | 3.04 ms | not supported |
| unrotated d=7 q=3 dep1 p=0.001 | 7.9 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 186 us | not supported |
| rotated d=5 q=3 dep1 p=0.001 | 320 us | not supported |
| rotated d=7 q=3 dep1 p=0.001 | 655 us | not supported |
| rotated d=9 q=3 dep1 p=0.001 | 1.29 ms | not supported |
| rotated d=11 q=3 dep1 p=0.001 | 2.32 ms | not supported |
| rotated d=13 q=3 dep1 p=0.001 | 3.93 ms | not supported |
| repetition d=3 q=3 dep1 p=0.001 | 130 us | not supported |
| repetition d=5 q=3 dep1 p=0.001 | 153 us | not supported |
| repetition d=9 q=3 dep1 p=0.001 | 874 us | not supported |
| repetition d=13 q=3 dep1 p=0.001 | 219 us | not supported |
| repetition d=17 q=3 dep1 p=0.001 | 287 us | not supported |
| repetition d=25 q=3 dep1 p=0.001 | 447 us | not supported |
| unrotated d=3 q=3 dep1 p=0.001 | 206 us | not supported |
| unrotated d=5 q=3 dep1 p=0.001 | 554 us | not supported |
| unrotated d=7 q=3 dep1 p=0.001 | 1.1 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=3 q=3 dep1 p=0.001 | 10.5 us | not supported |
| rotated d=5 q=3 dep1 p=0.001 | 12.5 us | not supported |
| rotated d=7 q=3 dep1 p=0.001 | 15.5 us | not supported |
| rotated d=9 q=3 dep1 p=0.001 | 21 us | not supported |
| rotated d=11 q=3 dep1 p=0.001 | 31.3 us | not supported |
| rotated d=13 q=3 dep1 p=0.001 | 47.2 us | not supported |
| repetition d=3 q=3 dep1 p=0.001 | 9.27 us | not supported |
| repetition d=5 q=3 dep1 p=0.001 | 9.94 us | not supported |
| repetition d=9 q=3 dep1 p=0.001 | 10.7 us | not supported |
| repetition d=13 q=3 dep1 p=0.001 | 12.6 us | not supported |
| repetition d=17 q=3 dep1 p=0.001 | 12.2 us | not supported |
| repetition d=25 q=3 dep1 p=0.001 | 15.7 us | not supported |
| unrotated d=3 q=3 dep1 p=0.001 | 10.1 us | not supported |
| unrotated d=5 q=3 dep1 p=0.001 | 14.3 us | not supported |
| unrotated d=7 q=3 dep1 p=0.001 | 19.8 us | not supported |

**build**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 1.74 ms | 131 ms |
| rotated d=5 q=7 dep1 p=0.001 | 2.04 ms | 114 ms |
| rotated d=5 q=11 dep1 p=0.001 | 1.77 ms | 167 ms |
| rotated d=5 q=13 dep1 p=0.001 | 1.75 ms | 152 ms |
| rotated d=5 q=31 dep1 p=0.001 | 1.76 ms | 162 ms |
| rotated d=5 q=127 dep1 p=0.001 | 1.76 ms | 126 ms |
| rotated d=5 q=257 dep1 p=0.001 | 1.75 ms | 181 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 1.79 ms | 402 ms |
| rotated d=5 q=65537 dep1 p=0.001 | 1.79 ms | memory |
| rotated d=5 q=1000003 dep1 p=0.001 | 1.76 ms | memory |
| rotated d=5 q=2147483629 dep1 p=0.001 | 1.81 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 4.09 ms | 177 ms |
| rotated d=5 q=7 dep1 p=0.001 | 4.02 ms | 178 ms |
| rotated d=5 q=11 dep1 p=0.001 | 4.1 ms | 180 ms |
| rotated d=5 q=13 dep1 p=0.001 | 4.1 ms | 181 ms |
| rotated d=5 q=31 dep1 p=0.001 | 4.04 ms | 183 ms |
| rotated d=5 q=127 dep1 p=0.001 | 4.06 ms | 187 ms |
| rotated d=5 q=257 dep1 p=0.001 | 4.03 ms | 182 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 4.11 ms | 188 ms |
| rotated d=5 q=65537 dep1 p=0.001 | 4.16 ms | 189 ms |
| rotated d=5 q=1000003 dep1 p=0.001 | 4.06 ms | 201 ms |
| rotated d=5 q=2147483629 dep1 p=0.001 | 4.25 ms | 233 ms |

**frame_compile**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 587 ms | 76.5 ms |
| rotated d=5 q=7 dep1 p=0.001 | 35.6 ms | 78.2 ms |
| rotated d=5 q=11 dep1 p=0.001 | 35.6 ms | 82 ms |
| rotated d=5 q=13 dep1 p=0.001 | 35.7 ms | 82.9 ms |
| rotated d=5 q=31 dep1 p=0.001 | 35.9 ms | 94.8 ms |
| rotated d=5 q=127 dep1 p=0.001 | 35.7 ms | 251 ms |
| rotated d=5 q=257 dep1 p=0.001 | 587 ms | 743 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 36.1 ms | 10.5 s |
| rotated d=5 q=65537 dep1 p=0.001 | 590 ms | memory |
| rotated d=5 q=1000003 dep1 p=0.001 | 35.5 ms | memory |
| rotated d=5 q=2147483629 dep1 p=0.001 | 35.8 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 3.43 ms | 76.2 ms |
| rotated d=5 q=7 dep1 p=0.001 | 3.25 ms | 78.1 ms |
| rotated d=5 q=11 dep1 p=0.001 | 3.28 ms | 81.5 ms |
| rotated d=5 q=13 dep1 p=0.001 | 3.3 ms | 82.9 ms |
| rotated d=5 q=31 dep1 p=0.001 | 3.25 ms | 95 ms |
| rotated d=5 q=127 dep1 p=0.001 | 3.3 ms | 252 ms |
| rotated d=5 q=257 dep1 p=0.001 | 3.41 ms | 743 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 3.39 ms | 10.5 s |
| rotated d=5 q=65537 dep1 p=0.001 | 3.42 ms | memory |
| rotated d=5 q=1000003 dep1 p=0.001 | 3.3 ms | memory |
| rotated d=5 q=2147483629 dep1 p=0.001 | 3.23 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 7.85 ms | 75.9 ms |
| rotated d=5 q=7 dep1 p=0.001 | 7.14 ms | 77.4 ms |
| rotated d=5 q=11 dep1 p=0.001 | 6.99 ms | 81 ms |
| rotated d=5 q=13 dep1 p=0.001 | 7.19 ms | 81.7 ms |
| rotated d=5 q=31 dep1 p=0.001 | 7.31 ms | 94.2 ms |
| rotated d=5 q=127 dep1 p=0.001 | 7.33 ms | 250 ms |
| rotated d=5 q=257 dep1 p=0.001 | 7.85 ms | 742 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 7.32 ms | 10.5 s |
| rotated d=5 q=65537 dep1 p=0.001 | 7.91 ms | memory |
| rotated d=5 q=1000003 dep1 p=0.001 | 7.09 ms | memory |
| rotated d=5 q=2147483629 dep1 p=0.001 | 7.04 ms | memory |

**dem**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 1.86 ms | not supported |
| rotated d=5 q=7 dep1 p=0.001 | 1.98 ms | not supported |
| rotated d=5 q=11 dep1 p=0.001 | 1.95 ms | not supported |
| rotated d=5 q=13 dep1 p=0.001 | 1.89 ms | not supported |
| rotated d=5 q=31 dep1 p=0.001 | 1.73 ms | not supported |
| rotated d=5 q=127 dep1 p=0.001 | 1.76 ms | not supported |
| rotated d=5 q=257 dep1 p=0.001 | 1.88 ms | not supported |
| rotated d=5 q=1031 dep1 p=0.001 | 1.79 ms | not supported |
| rotated d=5 q=65537 dep1 p=0.001 | 1.93 ms | not supported |
| rotated d=5 q=1000003 dep1 p=0.001 | 1.82 ms | not supported |
| rotated d=5 q=2147483629 dep1 p=0.001 | 2.12 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 365 us | not supported |
| rotated d=5 q=7 dep1 p=0.001 | 18.8 ms | not supported |
| rotated d=5 q=11 dep1 p=0.001 | 19.2 ms | not supported |
| rotated d=5 q=13 dep1 p=0.001 | 19 ms | not supported |
| rotated d=5 q=31 dep1 p=0.001 | 19.2 ms | not supported |
| rotated d=5 q=127 dep1 p=0.001 | 19.1 ms | not supported |
| rotated d=5 q=257 dep1 p=0.001 | 372 us | not supported |
| rotated d=5 q=1031 dep1 p=0.001 | 19.1 ms | not supported |
| rotated d=5 q=65537 dep1 p=0.001 | 366 us | not supported |
| rotated d=5 q=1000003 dep1 p=0.001 | 18.8 ms | not supported |
| rotated d=5 q=2147483629 dep1 p=0.001 | 19.1 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated d=5 q=5 dep1 p=0.001 | 13.3 us | not supported |
| rotated d=5 q=7 dep1 p=0.001 | 12.4 us | not supported |
| rotated d=5 q=11 dep1 p=0.001 | 13.7 us | not supported |
| rotated d=5 q=13 dep1 p=0.001 | 12.3 us | not supported |
| rotated d=5 q=31 dep1 p=0.001 | 12.6 us | not supported |
| rotated d=5 q=127 dep1 p=0.001 | 12.5 us | not supported |
| rotated d=5 q=257 dep1 p=0.001 | 12.8 us | not supported |
| rotated d=5 q=1031 dep1 p=0.001 | 12.1 us | not supported |
| rotated d=5 q=65537 dep1 p=0.001 | 12.4 us | not supported |
| rotated d=5 q=1000003 dep1 p=0.001 | 11.7 us | not supported |
| rotated d=5 q=2147483629 dep1 p=0.001 | 12 us | not supported |


### Tableau run in detail

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated d=3 q=3 none | 33 | int8 | 137 us | 3.69 ms | 275 us |
| rotated d=3 q=65537 none | 33 | int64 | 143 us | 6.01 ms | 302 us |
| rotated d=3 q=1000003 none | 33 | int64 | 144 us | 7.86 ms | 291 us |
| rotated d=3 q=2147483629 none | 33 | int64 | 147 us | 14.7 ms | 404 us |
| repetition d=3 q=65537 none | 9 | int64 | 30.6 us | 1.15 ms | 173 us |
| unrotated d=3 q=65537 none | 49 | int64 | 255 us | 10 ms | 334 us |
| repetition d=3 q=1000003 none | 9 | int64 | 29.7 us | 1.54 ms | 164 us |
| unrotated d=3 q=1000003 none | 49 | int64 | 257 us | 13.3 ms | 321 us |
| repetition d=3 q=2147483629 none | 9 | int64 | 29.5 us | 3.71 ms | 267 us |
| unrotated d=3 q=2147483629 none | 49 | int64 | 257 us | 24.6 ms | 432 us |
| rotated d=7 q=65537 none | 385 | int64 | 13.2 ms | 110 ms | 4.99 ms |
| rotated d=7 q=1000003 none | 385 | int64 | 13.3 ms | 143 ms | 4.32 ms |
| rotated d=7 q=2147483629 none | 385 | int64 | 13.1 ms | 244 ms | 5.01 ms |
| rotated d=3 q=3 dep1 p=0.001 | 33 | int8 | 153 us | 4.35 ms | 199 us |
| rotated d=5 q=3 dep1 p=0.001 | 145 | int8 | 1.56 ms | 22.8 ms | 1.01 ms |
| rotated d=7 q=3 dep1 p=0.001 | 385 | int8 | 10 ms | 73.8 ms | 4.87 ms |
| rotated d=9 q=3 dep1 p=0.001 | 801 | int8 | 52 ms | 193 ms | 15.9 ms |
| rotated d=11 q=3 dep1 p=0.001 | 1,441 | int8 | 184 ms | 444 ms | 65.8 ms |
| rotated d=13 q=3 dep1 p=0.001 | 2,353 | int8 | 575 ms | 914 ms | 191 ms |
| repetition d=3 q=3 dep1 p=0.001 | 9 | int8 | 32.4 us | 820 us | 140 us |
| repetition d=5 q=3 dep1 p=0.001 | 25 | int8 | 71.1 us | 2.49 ms | 177 us |
| repetition d=9 q=3 dep1 p=0.001 | 81 | int8 | 304 us | 8.65 ms | 410 us |
| repetition d=13 q=3 dep1 p=0.001 | 169 | int8 | 1 ms | 19.3 ms | 972 us |
| repetition d=17 q=3 dep1 p=0.001 | 289 | int8 | 2.66 ms | 35.5 ms | 2.2 ms |
| repetition d=25 q=3 dep1 p=0.001 | 625 | int8 | 12.8 ms | 89.9 ms | 5.12 ms |
| unrotated d=3 q=3 dep1 p=0.001 | 49 | int8 | 267 us | 6.94 ms | 610 us |
| unrotated d=5 q=3 dep1 p=0.001 | 241 | int8 | 4.09 ms | 43.4 ms | 2.41 ms |
| unrotated d=7 q=3 dep1 p=0.001 | 673 | int8 | 34.2 ms | 166 ms | 11.7 ms |
| rotated d=5 q=5 dep1 p=0.001 | 145 | int8 | 1.56 ms | 24 ms | 1 ms |
| rotated d=5 q=7 dep1 p=0.001 | 145 | int8 | 1.57 ms | 25.6 ms | 994 us |
| rotated d=5 q=11 dep1 p=0.001 | 145 | int16 | 1.56 ms | 26.9 ms | 1.02 ms |
| rotated d=5 q=13 dep1 p=0.001 | 145 | int16 | 1.54 ms | 27.3 ms | 1 ms |
| rotated d=5 q=31 dep1 p=0.001 | 145 | int16 | 1.55 ms | 30.6 ms | 1 ms |
| rotated d=5 q=127 dep1 p=0.001 | 145 | int16 | 1.53 ms | 35.6 ms | 999 us |
| rotated d=5 q=257 dep1 p=0.001 | 145 | int32 | 1.58 ms | 32.4 ms | 1.01 ms |
| rotated d=5 q=1031 dep1 p=0.001 | 145 | int32 | 1.59 ms | 37.6 ms | 1.03 ms |
| rotated d=5 q=65537 dep1 p=0.001 | 145 | int64 | 1.61 ms | 33.8 ms | 1.05 ms |
| rotated d=5 q=1000003 dep1 p=0.001 | 145 | int64 | 1.64 ms | 43.6 ms | 1.03 ms |
| rotated d=5 q=2147483629 dep1 p=0.001 | 145 | int64 | 1.63 ms | 77.3 ms | 1.14 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, q=3, noise=dep1 | build | 2.53 (6 pts) | 3.26 (6 pts) |
| family=surface, rotated=True, q=3, noise=dep1 | tableau_run | 5.51 (6 pts) | 3.93 (6 pts) |
| family=surface, rotated=True, q=3, noise=dep1 | frame_compile | 4.16 (6 pts) | 3.57 (6 pts) |
| family=surface, rotated=True, q=3, noise=dep1 | frame_sample | 3.00 (6 pts) | 3.47 (6 pts) |
| family=surface, rotated=True, q=3, noise=dep1 | measure_sample | 3.01 (6 pts) | 3.50 (6 pts) |
| family=surface, rotated=True, q=3, noise=dep1 | dem | 3.11 (6 pts) | - |
| family=surface, rotated=True, q=3, noise=dep1 | dem_compile | 3.07 (6 pts) | - |
| family=surface, rotated=True, q=3, noise=dep1 | dem_sample | 2.92 (6 pts) | - |
| family=repetition, rotated=True, q=3, noise=dep1 | build | 1.50 (6 pts) | 1.69 (6 pts) |
| family=repetition, rotated=True, q=3, noise=dep1 | tableau_run | 2.01 (6 pts) | 2.24 (6 pts) |
| family=repetition, rotated=True, q=3, noise=dep1 | frame_compile | 1.15 (6 pts) | 2.14 (6 pts) |
| family=repetition, rotated=True, q=3, noise=dep1 | frame_sample | 1.74 (6 pts) | 2.03 (6 pts) |
| family=repetition, rotated=True, q=3, noise=dep1 | measure_sample | 2.02 (6 pts) | 2.02 (6 pts) |
| family=repetition, rotated=True, q=3, noise=dep1 | dem | 1.70 (6 pts) | - |
| family=repetition, rotated=True, q=3, noise=dep1 | dem_compile | 1.32 (6 pts) | - |
| family=repetition, rotated=True, q=3, noise=dep1 | dem_sample | 2.00 (6 pts) | - |
| family=surface, rotated=False, q=3, noise=dep1 | build | 2.63 (3 pts) | 3.21 (3 pts) |
| family=surface, rotated=False, q=3, noise=dep1 | tableau_run | 5.31 (3 pts) | 3.91 (3 pts) |
| family=surface, rotated=False, q=3, noise=dep1 | frame_compile | 3.43 (3 pts) | 3.60 (3 pts) |
| family=surface, rotated=False, q=3, noise=dep1 | frame_sample | 3.17 (3 pts) | 3.58 (3 pts) |
| family=surface, rotated=False, q=3, noise=dep1 | measure_sample | 3.24 (3 pts) | 3.61 (3 pts) |
| family=surface, rotated=False, q=3, noise=dep1 | dem | 3.18 (3 pts) | - |
| family=surface, rotated=False, q=3, noise=dep1 | dem_compile | 3.00 (3 pts) | - |
| family=surface, rotated=False, q=3, noise=dep1 | dem_sample | 3.19 (3 pts) | - |


2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuits | step | sdim: b in t ~ q^b | quickqudits: b in t ~ q^b |
|---|---|---|---|
| family=surface, rotated=True, d=5, noise=dep1 | build | 0.00 (12 pts) | 0.64 (9 pts) |
| family=surface, rotated=True, d=5, noise=dep1 | tableau_run | 0.01 (12 pts) | 0.05 (12 pts) |
| family=surface, rotated=True, d=5, noise=dep1 | frame_compile | 0.01 (12 pts) | 0.76 (9 pts) |
| family=surface, rotated=True, d=5, noise=dep1 | frame_sample | 0.01 (12 pts) | 0.56 (9 pts) |
| family=surface, rotated=True, d=5, noise=dep1 | measure_sample | 0.01 (12 pts) | 0.55 (9 pts) |
| family=surface, rotated=True, d=5, noise=dep1 | dem | 0.00 (12 pts) | - |
| family=surface, rotated=True, d=5, noise=dep1 | dem_compile | 0.00 (12 pts) | - |
| family=surface, rotated=True, d=5, noise=dep1 | dem_sample | 0.02 (12 pts) | - |
| family=surface, rotated=True, d=5, noise=none | frame_sample | 0.02 (5 pts) | 0.00 (5 pts) |
| family=surface, rotated=True, d=5, noise=none | measure_sample | 0.02 (5 pts) | 0.00 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

![time against d](compare/results/quickqudits_L.png)

![time against q](compare/results/quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')

### sdim setup by input lifetime

2026-12-15 UTC, nid004963 CPU 0, job 63198521, flock PID 663286.

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 34.2 ms | 604 us (554 us - 645 us) | 139 us (121 us - 647 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem | 586 us | 207 us (198 us - 228 us) | 115 us (112 us - 128 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 186 us | 42.9 us (41.4 us - 44.5 us) | 32 us (30.9 us - 32.7 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 76.5 ms | 977 us (968 us - 1.01 ms) | 179 us (162 us - 623 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem | 1.79 ms | 894 us (885 us - 907 us) | 576 us (572 us - 670 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 320 us | 201 us (198 us - 543 us) | 126 us (125 us - 127 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 61.6 ms | 4.97 ms (4.95 ms - 5.2 ms) | 225 us (212 us - 701 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem | 4.32 ms | 2.48 ms (2.48 ms - 2.61 ms) | 1.68 ms (1.66 ms - 1.7 ms) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 655 us | 552 us (551 us - 555 us) | 356 us (356 us - 358 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 80.3 ms | 20.1 ms (19.9 ms - 21.1 ms) | 333 us (319 us - 801 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem | 8.92 ms | 5.38 ms (5.36 ms - 5.51 ms) | 3.71 ms (3.7 ms - 4.25 ms) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 1.29 ms | 1.21 ms (1.19 ms - 1.23 ms) | 783 us (779 us - 791 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | frame_compile | 132 ms | 77 ms (77 ms - 78.2 ms) | 491 us (473 us - 949 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem | 16.4 ms | 11.7 ms (11.7 ms - 12.2 ms) | 7.55 ms (7.17 ms - 8.31 ms) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem_compile | 2.32 ms | 2.24 ms (2.23 ms - 2.25 ms) | 1.49 ms (1.48 ms - 1.5 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 272 ms | 212 ms (211 ms - 213 ms) | 732 us (694 us - 1.2 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem | 29.4 ms | 19.4 ms (19.2 ms - 21.2 ms) | 11.9 ms (11.8 ms - 13.7 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 3.93 ms | 3.98 ms (3.92 ms - 4.06 ms) | 2.51 ms (2.49 ms - 2.52 ms) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 32.6 ms | 430 us (425 us - 442 us) | 108 us (95.6 us - 556 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem | 288 us | 69.1 us (66 us - 75.2 us) | 27.2 us (25.3 us - 101 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 130 us | 22 us (21.5 us - 29.9 us) | 13.2 us (12.2 us - 13.6 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 32.7 ms | 484 us (468 us - 515 us) | 111 us (99.1 us - 551 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem | 428 us | 133 us (130 us - 145 us) | 65.3 us (62.4 us - 73.7 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 153 us | 29.2 us (27.3 us - 31.1 us) | 17.9 us (16.9 us - 19.1 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 73.2 ms | 430 us (424 us - 444 us) | 118 us (109 us - 566 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem | 771 us | 355 us (347 us - 373 us) | 203 us (199 us - 209 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 874 us | 65.8 us (63 us - 72.7 us) | 35.9 us (35.3 us - 37.6 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 74.7 ms | 926 us (905 us - 959 us) | 140 us (132 us - 648 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem | 1.35 ms | 707 us (699 us - 726 us) | 417 us (414 us - 517 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 219 us | 111 us (110 us - 113 us) | 67.3 us (66.3 us - 68.3 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | frame_compile | 56.6 ms | 1.98 ms (1.96 ms - 1.99 ms) | 150 us (141 us - 648 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem | 2.15 ms | 1.18 ms (1.17 ms - 1.18 ms) | 726 us (717 us - 743 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem_compile | 287 us | 175 us (173 us - 383 us) | 108 us (107 us - 109 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | frame_compile | 63 ms | 6.01 ms (6.01 ms - 6.31 ms) | 200 us (189 us - 658 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem | 3.97 ms | 2.49 ms (2.48 ms - 2.5 ms) | 1.58 ms (1.57 ms - 1.78 ms) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem_compile | 447 us | 341 us (341 us - 354 us) | 215 us (214 us - 226 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 33.7 ms | 654 us (644 us - 733 us) | 140 us (127 us - 590 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem | 772 us | 310 us (305 us - 471 us) | 179 us (176 us - 187 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 206 us | 77.3 us (75.1 us - 509 us) | 46.1 us (45.2 us - 47.4 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 77.7 ms | 2.11 ms (2.1 ms - 2.13 ms) | 188 us (179 us - 659 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem | 3.04 ms | 1.51 ms (1.5 ms - 1.52 ms) | 991 us (981 us - 1.13 ms) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 554 us | 340 us (339 us - 347 us) | 215 us (214 us - 216 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 73.9 ms | 13 ms (13 ms - 13 ms) | 300 us (287 us - 756 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem | 7.9 ms | 4.64 ms (4.63 ms - 4.81 ms) | 3.27 ms (3.24 ms - 3.77 ms) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 1.1 ms | 993 us (991 us - 1 ms) | 661 us (657 us - 669 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | frame_compile | 587 ms | 991 us (977 us - 1 ms) | 152 us (142 us - 763 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem | 1.86 ms | 1.18 ms (1.17 ms - 1.18 ms) | 818 us (813 us - 924 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem_compile | 365 us | 253 us (252 us - 256 us) | 163 us (163 us - 165 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | frame_compile | 35.6 ms | 927 us (918 us - 932 us) | 138 us (127 us - 920 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem | 1.98 ms | 900 us (891 us - 913 us) | 579 us (576 us - 681 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem_compile | 18.8 ms | 213 us (208 us - 238 us) | 133 us (132 us - 134 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | frame_compile | 35.6 ms | 932 us (915 us - 959 us) | 133 us (124 us - 582 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem | 1.95 ms | 895 us (889 us - 916 us) | 574 us (572 us - 685 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem_compile | 19.2 ms | 210 us (209 us - 215 us) | 133 us (132 us - 136 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | frame_compile | 35.7 ms | 928 us (917 us - 980 us) | 135 us (124 us - 589 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem | 1.89 ms | 896 us (887 us - 914 us) | 578 us (575 us - 683 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem_compile | 19 ms | 209 us (209 us - 212 us) | 130 us (128 us - 131 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | frame_compile | 35.9 ms | 948 us (922 us - 979 us) | 134 us (123 us - 578 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem | 1.73 ms | 884 us (879 us - 906 us) | 572 us (566 us - 673 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem_compile | 19.2 ms | 213 us (209 us - 222 us) | 134 us (132 us - 134 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | frame_compile | 35.7 ms | 932 us (925 us - 945 us) | 139 us (129 us - 579 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem | 1.76 ms | 893 us (884 us - 916 us) | 582 us (578 us - 684 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem_compile | 19.1 ms | 211 us (210 us - 223 us) | 133 us (131 us - 134 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | frame_compile | 587 ms | 1.01 ms (1 ms - 1.03 ms) | 163 us (155 us - 781 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem | 1.88 ms | 1.19 ms (1.19 ms - 1.22 ms) | 831 us (825 us - 937 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem_compile | 372 us | 247 us (246 us - 248 us) | 159 us (159 us - 161 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | frame_compile | 36.1 ms | 971 us (960 us - 980 us) | 156 us (144 us - 646 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem | 1.79 ms | 922 us (915 us - 935 us) | 612 us (606 us - 710 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem_compile | 19.1 ms | 214 us (211 us - 224 us) | 135 us (133 us - 136 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | frame_compile | 590 ms | 1.04 ms (1.03 ms - 1.06 ms) | 180 us (170 us - 820 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem | 1.93 ms | 1.22 ms (1.22 ms - 1.23 ms) | 876 us (871 us - 979 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem_compile | 366 us | 249 us (247 us - 250 us) | 160 us (159 us - 161 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | frame_compile | 35.5 ms | 955 us (945 us - 994 us) | 150 us (137 us - 609 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem | 1.82 ms | 937 us (933 us - 948 us) | 625 us (618 us - 730 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem_compile | 18.8 ms | 210 us (208 us - 214 us) | 131 us (130 us - 132 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | frame_compile | 35.8 ms | 1.07 ms (1.06 ms - 1.08 ms) | 206 us (193 us - 659 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem | 2.12 ms | 993 us (984 us - 1.01 ms) | 677 us (674 us - 787 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem_compile | 19.1 ms | 220 us (219 us - 221 us) | 143 us (140 us - 168 us) |
<!-- END suite:quickqudits -->
