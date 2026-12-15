# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at d = 2. QuickQudits handles
prime d, so it is compared at prime d up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

On 2026-12-15 UTC we ran the full comparison on an exclusive Perlmutter CPU node.
Each adapter ran alone on logical CPU 0, one thread at a time. The four suite sections
use the fresh-input harness in this revision and the installed b12a native wheel. From the extracted b12a archive,
with this revision's `benchmarks/compare/` scripts and the source package moved **outside** the checkout so it cannot shadow the wheel:

```bash
export PATH=/tmp/sdim-bench-wp76/b12a/bin:$PATH
export PYTHONPATH=$PWD:$PWD/shepherd/src
export COMPARE_PYTHON_STIM=/tmp/sdim-bench/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/tmp/sdim-bench/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/tmp/sdim-bench/venv-qq/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TZ=UTC
python -P -c 'import sdim, sdim._native, sys; print(sdim.__file__); assert sdim.__file__.startswith(sys.prefix + "/lib/python3.12/site-packages/")'
flock /tmp/sdim-bench.lock taskset -c 0 python benchmarks/compare/run.py --quiet-machine --timeout 600
flock /tmp/sdim-bench.lock taskset -c 0 python benchmarks/compare/supplement.py
```

A tool whose Python is not given gets the status `unavailable` in every cell.

A full run rewrites the sections between the `BEGIN suite` and `END suite` markers below. The
rest of this file (summary, method, deviations) is written by hand. `--report-only
--update-report` rebuilds the tables from the summaries in `compare/results/` without running
anything. See
[`compare/README.md`](compare/README.md) for the harness, its options and how each tool's
environment is installed.

### Later decoder remeasurement

The nine historically losing decoder cells were remeasured with the b17 native wheel
(`81ec04d`) and Stim+PyMatching on Perlmutter node `nid004964`. Each value is the median of
five fresh-process rounds, with the two tools and an experimental candidate interleaved under
a node-local lock and pinned to CPU 1. Six groups potentially affected by an unlocked
diagnostic were rerun in full, irrespective of their values. Each process used one thread.
Noise was depolarizing at p = 0.001, with L rounds
at distance L. The graphs and sampled inputs differ between the tools; close medians are not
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

- sdim agrees with stim and with xtim at d = 2 on detector and observable statistics and on its
  detector error models, mechanism by mechanism. It also agrees with stim on logical error rates
  with the same decoder (xtim has no decoder).
- sdim agrees with QuickQudits at d = 3, 5, 7, 257 and 1031 on detector and measurement
  statistics.
- Both sdim and QuickQudits give deterministic noiseless circuits up to d = 2147483629.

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
  interpreter startup but can include JIT, cache loading or lazy imports. They
  are separate observations, with many losses even where the median wins.

<!-- BEGIN headline -->
| Other | Step | Default wins / compared | Ratio range | First-call losses |
|---|---|---:|---:|---:|
| stim | build | 24/24 | 0.4537-0.9228 | 10 |
| stim | dem | 23/24 | 0.1328-1.324 | 2 |
| stim | frame_compile | 0/24 | 16.18-33.17 | 24 |
| stim | frame_sample | 24/24 | 0.07225-0.5258 | 24 |
| stim | dem_compile | 14/24 | 0.7197-3.536 | 11 |
| stim | dem_sample | 24/24 | 0.05559-0.1394 | 2 |
| stim | decoder_compile | 22/24 | 0.1885-2.166 | 12 |
| stim | decode | 21/24 | 0.3727-1.21 | 20 |
| xtim | build | 38/38 | 0.5681-0.9438 | 9 |
| xtim | dem | 19/38 | 0.3313-9.078 | 20 |
| xtim | frame_compile | 34/38 | 0.06534-4.055 | 24 |
| xtim | frame_sample | 1/38 | 0.9502-5.614 | 38 |
| xtim | dem_compile | 29/38 | 0.2986-2.436 | 11 |
| xtim | dem_sample | 2/38 | 0.5056-5.616 | 9 |
| quickqudits | build | 23/23 | 0.003066-0.4642 | 0 |
| quickqudits | tableau_run | 26/26 | 0.00736-0.122 | 0 |
| quickqudits | frame_compile | 23/23 | 9.063e-05-0.1383 | 7 |
| quickqudits | frame_sample | 28/28 | 7.041e-05-0.01064 | 3 |
| quickqudits | measure_sample | 28/28 | 0.0005019-0.08214 | 5 |
<!-- END headline -->

**How much caching mattered here.** Against xtim, the warm-cached sdim
results would have given 38/38 DEM builds, 38/38 frame setups and 35/38 DEM
setups. The fresh counts are 19, 34 and 29. Against Stim, DEM builds fall
from 24 to 23 and DEM setups from 15 to 14. Across Stim's circuits the median
fresh/cached ratio for frame setup is 10.56, not a small first-call effect.

These are the headline default results. An unsupported or memory-limited cell
does not count as a win. The generated QuickQudits tables use the inverse ratio.
The opt-in decoder can break ties differently. Neither its results nor the
supplemental timings below replace any headline cell.

| Other | Separate variant / step | Wins / compared | Warm ratio range | First-call losses |
|---|---|---:|---:|---:|
| stim | speed_fast_decode / decoder_compile | 22/24 | 0.1962-2.249 | 12 |
| stim | speed_fast_decode / decode | 21/24 | 0.9023-1.023 | 18 |
| quickqudits | speed / array | 26/26 | 0.006936-0.1212 | 0 |
| stim | packed / frame_sample | 24/24 | 0.01198-0.1348 | 24 |
| stim | packed / dem_sample | 24/24 | 0.01262-0.1062 | 3 |
| stim | via_dem / frame_sample | 24/24 | 0.005523-0.1013 | 24 |
| stim | tableau / tableau_run | 0/24 | 1.788-8.496 | 24 |
| stim | tableau / array | 15/24 | 0.5105-8.748 | 24 |
| xtim | packed / frame_sample | 9/38 | 0.3393-3.923 | 38 |
| xtim | packed / dem_sample | 2/38 | 0.4913-4.532 | 17 |
| xtim | via_dem / frame_sample | 38/38 | 0.2627-0.6152 | 38 |

### One noiseless tableau shot

Both sdim paths construct a Program on the same gate list, excluding unused initial
resets. `simulate(shots=1)` builds MeasurementResult objects; `sample_measurements(1,
method="tableau")` returns a NumPy array. The adapter times the latter on a freshly
translated circuit, not the object whose operations were read to check the default
results. The seeded M columns matched in all 26 speed jobs. The table uses medians of
five in microseconds, from `tableau_run` and its raw `extra.array_values_s`.

| Fresh ancillas, dep1 sweep (noise removed) | Dimension | Default | Array | QuickQudits |
|---|---:|---:|---:|---:|
| rotated L=3 | 3 | 64.034 | 63.152 | 4492.8 |
| rotated L=5 | 3 | 458.77 | 421.23 | 24831 |
| rotated L=7 | 3 | 2766.7 | 2709.3 | 82603 |
| rotated L=9 | 3 | 11870 | 11556 | 2.4468e+05 |
| rotated L=11 | 3 | 62549 | 60501 | 6.3181e+05 |
| rotated L=13 | 3 | 1.8152e+05 | 1.8043e+05 | 1.4883e+06 |
| repetition L=3 | 3 | 33.835 | 38.234 | 864.8 |
| repetition L=5 | 3 | 41.54 | 41.81 | 2580.7 |
| repetition L=9 | 3 | 96.316 | 83.011 | 8968.9 |
| repetition L=13 | 3 | 260.74 | 214.1 | 20115 |
| repetition L=17 | 3 | 608.32 | 521.75 | 38765 |
| repetition L=25 | 3 | 2346.6 | 2150.9 | 1.0381e+05 |
| unrotated L=3 | 3 | 91.698 | 86.256 | 7443.4 |
| unrotated L=5 | 3 | 1134.6 | 1084 | 48187 |
| unrotated L=7 | 3 | 8419.7 | 8214.5 | 1.9882e+05 |
| rotated L=5 | 5 | 450.15 | 422.59 | 25840 |
| rotated L=5 | 7 | 448.37 | 422.01 | 27161 |
| rotated L=5 | 11 | 450.55 | 423.01 | 28635 |
| rotated L=5 | 13 | 450.69 | 422.65 | 28754 |
| rotated L=5 | 31 | 453.35 | 420.81 | 32584 |
| rotated L=5 | 127 | 454.74 | 429.36 | 37746 |
| rotated L=5 | 257 | 464.16 | 438.61 | 33983 |
| rotated L=5 | 1031 | 464.41 | 437.48 | 38696 |
| rotated L=5 | 65537 | 487.39 | 455.28 | 35010 |
| rotated L=5 | 1000003 | 477.97 | 449.68 | 45545 |
| rotated L=5 | 2147483629 | 585.83 | 552.11 | 79596 |

**Stim supplement, dimension 2.** Same 24 speed specifications, noiseless
`tableau_run` on both sides (Stim: `TableauSimulator.do_circuit` and current
measurement record), medians in microseconds. This is not a frame sampler.

| Circuit | Default objects | Array | Stim |
|---|---:|---:|---:|
| rotated L=3 | 51.109 | 44.556 | 19.448 |
| rotated L=5 | 116.74 | 62.801 | 43.444 |
| rotated L=7 | 295.09 | 101.48 | 99.893 |
| rotated L=9 | 576.56 | 177.94 | 245.56 |
| rotated L=11 | 1029.2 | 306.95 | 486.45 |
| rotated L=13 | 1798.7 | 540.85 | 774.2 |
| rotated L=15 | 2864.1 | 924.3 | 1283.4 |
| rotated L=17 | 4468.7 | 1457 | 2003.6 |
| rotated L=21 | 9311 | 3464.3 | 4630 |
| unrotated L=3 | 60.547 | 46.891 | 22.474 |
| unrotated L=5 | 182.48 | 81.657 | 68.132 |
| unrotated L=7 | 506.17 | 171.72 | 228.85 |
| unrotated L=9 | 1107.2 | 370.12 | 533.04 |
| unrotated L=11 | 2166.2 | 766.9 | 1078.1 |
| unrotated L=13 | 3820 | 1440.3 | 2136.8 |
| unrotated L=15 | 6799.9 | 2904.4 | 3654.5 |
| unrotated L=17 | 11985 | 5613.5 | 6134.2 |
| repetition L=3 | 39.496 | 40.668 | 4.649 |
| repetition L=5 | 45.357 | 41.26 | 6.673 |
| repetition L=9 | 74.083 | 44.807 | 13.716 |
| repetition L=17 | 181.22 | 60.386 | 38.985 |
| repetition L=33 | 699.58 | 107.35 | 134.05 |
| repetition L=65 | 2657.8 | 290.61 | 529.53 |
| repetition L=101 | 7240 | 647.43 | 1268.4 |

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

| Other | Circuit | Frame shots | Other frame | sdim frame | sdim via_dem | DEM shots | Other DEM | sdim DEM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| stim | rotated L=3 dep | 1048576 | 250.47 | 10.521 (0.04201) | 7.1946 (0.02872) | 1048576 | 231.1 | 9.4475 (0.04088) |
| stim | rotated L=5 dep | 1048576 | 1999.6 | 38.485 (0.01925) | 21.202 (0.0106) | 1048576 | 1999.4 | 39.316 (0.01966) |
| stim | rotated L=7 dep | 697234 | 935.53 | 102.76 (0.1098) | 53.988 (0.05771) | 697234 | 953.33 | 101.2 (0.1062) |
| stim | rotated L=9 dep | 335125 | 1996.7 | 240.03 (0.1202) | 112.5 (0.05634) | 335125 | 2060.4 | 190.86 (0.09263) |
| stim | rotated L=11 dep | 186284 | 3661.2 | 433.3 (0.1183) | 204.58 (0.05588) | 186284 | 3831.8 | 369.3 (0.09638) |
| stim | rotated L=13 dep | 114082 | 5991 | 770.86 (0.1287) | 338.9 (0.05657) | 114082 | 6281.1 | 631.72 (0.1006) |
| stim | rotated L=15 dep | 74877 | 9583.5 | 1143.5 (0.1193) | 525.04 (0.05479) | 74877 | 10132 | 955.4 (0.09429) |
| stim | rotated L=17 dep | 51771 | 13561 | 1827.9 (0.1348) | 770.01 (0.05678) | 51771 | 14366 | 1381.3 (0.09615) |
| stim | rotated L=21 dep | 27728 | 26334 | 3314.5 (0.1259) | 1529.7 (0.05809) | 27728 | 28023 | 2615.5 (0.09333) |
| stim | unrotated L=3 dep | 1048576 | 450.76 | 14.789 (0.03281) | 9.7238 (0.02157) | 1048576 | 589.38 | 13.062 (0.02216) |
| stim | unrotated L=5 dep | 1048576 | 3505 | 68.398 (0.01951) | 33.735 (0.009625) | 1048576 | 3583.3 | 56.697 (0.01582) |
| stim | unrotated L=7 dep | 398863 | 1645.6 | 197.93 (0.1203) | 91.158 (0.05539) | 398863 | 1690.8 | 148.76 (0.08799) |
| stim | unrotated L=9 dep | 186284 | 3589 | 464.61 (0.1295) | 199.14 (0.05549) | 186284 | 3752.6 | 353.24 (0.09413) |
| stim | unrotated L=11 dep | 101641 | 6683.1 | 840.22 (0.1257) | 372.07 (0.05567) | 101641 | 7034.4 | 669.57 (0.09519) |
| stim | unrotated L=13 dep | 61440 | 11993 | 1519.8 (0.1267) | 640.11 (0.05337) | 61440 | 12429 | 1091.4 (0.08781) |
| stim | unrotated L=15 dep | 39939 | 17599 | 2249.1 (0.1278) | 1000.7 (0.05686) | 39939 | 18786 | 1723.8 (0.09176) |
| stim | unrotated L=17 dep | 27410 | 26222 | 3252.1 (0.124) | 1513.8 (0.05773) | 27410 | 28110 | 2505.5 (0.08913) |
| stim | repetition L=3 dep | 1048576 | 43.665 | 5.2846 (0.121) | 4.4237 (0.1013) | 1048576 | 42.87 | 3.8614 (0.09007) |
| stim | repetition L=5 dep | 1048576 | 263.05 | 6.5078 (0.02474) | 4.7132 (0.01792) | 1048576 | 239.91 | 7.1777 (0.02992) |
| stim | repetition L=9 dep | 1048576 | 1341.2 | 16.071 (0.01198) | 7.4069 (0.005523) | 1048576 | 1355.6 | 17.111 (0.01262) |
| stim | repetition L=17 dep | 928842 | 769.8 | 52.664 (0.06841) | 19.428 (0.02524) | 928842 | 727.94 | 49.033 (0.06736) |
| stim | repetition L=33 dep | 246497 | 2833.6 | 176.96 (0.06245) | 66.228 (0.02337) | 246497 | 2704.6 | 172.01 (0.0636) |
| stim | repetition L=65 dep | 63535 | 11010 | 746.86 (0.06783) | 251.1 (0.02281) | 63535 | 10548 | 641.93 (0.06086) |
| stim | repetition L=101 dep | 26314 | 27492 | 1932.2 (0.07028) | 730.43 (0.02657) | 26314 | 26304 | 1622.6 (0.06168) |
| xtim | rotated L=3 biased | 1048576 | 21.099 | 13.439 (0.637) | 7.122 (0.3376) | 1048576 | 6.8359 | 22.396 (3.276) |
| xtim | rotated L=5 biased | 1048576 | 51.461 | 51.872 (1.008) | 18.493 (0.3593) | 1048576 | 20.315 | 83.005 (4.086) |
| xtim | rotated L=7 biased | 697234 | 122.51 | 143.95 (1.175) | 44.975 (0.3671) | 697234 | 53.638 | 221.7 (4.133) |
| xtim | rotated L=9 biased | 335125 | 256.5 | 320.91 (1.251) | 85.21 (0.3322) | 335125 | 112.12 | 476.26 (4.248) |
| xtim | rotated L=11 biased | 186284 | 469.89 | 604.32 (1.286) | 153.18 (0.326) | 186284 | 206.07 | 811.78 (3.939) |
| xtim | rotated L=13 biased | 114082 | 778.56 | 1061 (1.363) | 262.83 (0.3376) | 114082 | 361.05 | 1365.6 (3.782) |
| xtim | rotated L=15 biased | 74877 | 1218.4 | 1635.4 (1.342) | 408.6 (0.3354) | 74877 | 578.69 | 1764.3 (3.049) |
| xtim | rotated L=17 biased | 51771 | 1786.9 | 2659.1 (1.488) | 612.41 (0.3427) | 51771 | 854.9 | 2235.5 (2.615) |
| xtim | rotated L=19 biased | 37277 | 2614.5 | 3641.1 (1.393) | 868.5 (0.3322) | 37277 | 1216.9 | 2901.4 (2.384) |
| xtim | unrotated L=3 biased | 1048576 | 25.244 | 19.327 (0.7656) | 9.0727 (0.3594) | 1048576 | 8.5008 | 34.268 (4.031) |
| xtim | unrotated L=5 biased | 1048576 | 78.142 | 87.501 (1.12) | 26.856 (0.3437) | 1048576 | 33.665 | 147.4 (4.378) |
| xtim | unrotated L=7 biased | 398863 | 215.59 | 266.96 (1.238) | 68.841 (0.3193) | 398863 | 91.685 | 415.47 (4.532) |
| xtim | unrotated L=9 biased | 186284 | 468.3 | 660.93 (1.411) | 154.48 (0.3299) | 186284 | 207.67 | 936.2 (4.508) |
| xtim | unrotated L=11 biased | 101641 | 870.97 | 1192.8 (1.37) | 294.09 (0.3377) | 101641 | 407.59 | 1516.1 (3.72) |
| xtim | unrotated L=13 biased | 61440 | 1457.7 | 2138.5 (1.467) | 505.01 (0.3464) | 61440 | 703.73 | 1988.9 (2.826) |
| xtim | repetition L=3 biased | 1048576 | 15.098 | 5.7192 (0.3788) | 3.9656 (0.2627) | 1048576 | 5.1111 | 2.5111 (0.4913) |
| xtim | repetition L=9 biased | 1048576 | 20.557 | 19.804 (0.9634) | 5.5619 (0.2706) | 1048576 | 6.6196 | 9.217 (1.392) |
| xtim | repetition L=27 biased | 368224 | 63.482 | 158.97 (2.504) | 27.497 (0.4331) | 368224 | 31.911 | 90.861 (2.847) |
| xtim | repetition L=81 biased | 40913 | 423.22 | 1660.4 (3.923) | 260.35 (0.6152) | 40913 | 286.67 | 659.9 (2.302) |
| xtim | rotated L=3 dep | 1048576 | 18.954 | 10.631 (0.5609) | 7.1649 (0.378) | 1048576 | 6.7204 | 9.4531 (1.407) |
| xtim | rotated L=5 dep | 1048576 | 40.579 | 38.344 (0.9449) | 21.158 (0.5214) | 1048576 | 17.76 | 39.33 (2.215) |
| xtim | rotated L=7 dep | 697234 | 90.051 | 102.76 (1.141) | 54.324 (0.6033) | 697234 | 42.59 | 100.6 (2.362) |
| xtim | rotated L=9 dep | 335125 | 187.01 | 240.14 (1.284) | 112.32 (0.6006) | 335125 | 94.548 | 190.56 (2.016) |
| xtim | rotated L=11 dep | 186284 | 347.16 | 425.84 (1.227) | 202.95 (0.5846) | 186284 | 181.89 | 368.57 (2.026) |
| xtim | rotated L=13 dep | 114082 | 574.08 | 770.89 (1.343) | 339.16 (0.5908) | 114082 | 310.21 | 631.18 (2.035) |
| xtim | rotated L=15 dep | 74877 | 895.8 | 1147.8 (1.281) | 523.01 (0.5839) | 74877 | 478.54 | 952.08 (1.99) |
| xtim | rotated L=17 dep | 51771 | 1300.4 | 1815 (1.396) | 775.27 (0.5962) | 51771 | 723.4 | 1382.1 (1.911) |
| xtim | rotated L=19 dep | 37277 | 1896 | 2470.8 (1.303) | 1098.6 (0.5794) | 37277 | 1023.3 | 1933.4 (1.889) |
| xtim | unrotated L=3 dep | 1048576 | 21.458 | 14.104 (0.6573) | 9.7701 (0.4553) | 1048576 | 8.2075 | 12.969 (1.58) |
| xtim | unrotated L=5 dep | 1048576 | 58.622 | 67.856 (1.158) | 33.745 (0.5756) | 1048576 | 27.758 | 56.534 (2.037) |
| xtim | unrotated L=7 dep | 398863 | 157.17 | 194.56 (1.238) | 90.602 (0.5765) | 398863 | 77.072 | 149.08 (1.934) |
| xtim | unrotated L=9 dep | 186284 | 348.07 | 467.2 (1.342) | 197.47 (0.5673) | 186284 | 178.61 | 354.05 (1.982) |
| xtim | unrotated L=11 dep | 101641 | 634.97 | 828.07 (1.304) | 372 (0.5859) | 101641 | 340.25 | 667.12 (1.961) |
| xtim | unrotated L=13 dep | 61440 | 1060.8 | 1523.1 (1.436) | 630.27 (0.5941) | 61440 | 591.85 | 1085.8 (1.835) |
| xtim | repetition L=3 dep | 1048576 | 15.576 | 5.2844 (0.3393) | 4.4287 (0.2843) | 1048576 | 5.3355 | 3.8462 (0.7209) |
| xtim | repetition L=9 dep | 1048576 | 24.939 | 16.225 (0.6506) | 7.452 (0.2988) | 1048576 | 8.4407 | 17.019 (2.016) |
| xtim | repetition L=27 dep | 368224 | 99.094 | 117.83 (1.189) | 44.979 (0.4539) | 368224 | 49.233 | 115.43 (2.345) |
| xtim | repetition L=81 dep | 40913 | 783.61 | 1175 (1.499) | 410.5 (0.5239) | 40913 | 454.31 | 989.48 (2.178) |

## Correctness at a glance

The statistics checks are two-proportion z-tests of sdim against the other tool on:
- every detector's and observable's non-zero rate,
- every pair's joint non-zero rate,
- at 2 < d <= 16, every non-zero value of every detector,
- at d > 2, the joint values of every pair: the rate of D_i + c D_j != 0 (mod d), for every c in
  1..d-1 at d <= 16 and for c = 1, -1 and 2 at larger d. These catch a sign or joint-value error
  that leaves every rate and every joint non-zero rate unchanged, such as negating every other
  detector (`compare/test_compare.py` checks that this case fails).

Columns and pairs that are zero on both sides are not tested. Each comparison uses a Bonferroni
threshold at a family-wise level of 1e-3 over all its tests. The columns are:
- `resolution`: the standard error of the difference between two rates, at the median rate of
  the tested columns.
- `detectable`: `(threshold + 1.96) x resolution`, the difference in a rate near that median that
  its own test detects with probability about 97.5%. A difference of `threshold x resolution`
  is detected only about half the time.

| Check | Circuits | Verdict | Shots each side | Error bars |
|---|---|---|---|---|
| sdim circuit sampler vs sdim DEM sampler (suite `sdim`) | 54 circuits: repetition, rotated, unrotated at L = 3; d = 2, 3, 5, 7, 65537, 2147483629; noise dep, biased, dep1; p = 0.01 | 54 of 54 agree over 75,978 tests; largest \|z\| / threshold 0.87 (see below) | 10^6 | resolution 2.9e-4 to 5.9e-4 (detectable 1.8e-3 to 4.1e-3) |
| The same, rerun of the closest circuit (repetition L = 3, d = 2, biased) with 11 seeds | 1 circuit | 11 of 11 agree; largest \|z\| / threshold 0.75 | 4 x 10^6 | resolution 1.4e-4 (detectable 8.9e-4) |
| sdim vs stim, statistics (3 pairs: frame/frame, DEM/DEM, sdim DEM/stim frame) | 18 circuits: 3 codes x 3 noises at L = 3 and 5, p = 0.01 | 54 of 54 agree; largest \|z\| 4.74 over 261,720 tests (global threshold 5.89) | 10^7 at L = 3, 10^6 at L = 5 | L = 3: resolution 0.9e-4 to 1.6e-4 (detectable 5.6e-4 to 1.1e-3); L = 5: 3.0e-4 to 5.5e-4 (detectable 2.0e-3 to 4.0e-3) |
| sdim DEM vs stim DEM, mechanism by mechanism | the same 18 circuits | 18 of 18 identical symptom sets | - | probabilities differ by at most 4.5e-16 absolute, 6.7e-14 relative |
| Logical error rate, both tools' shots decoded by PyMatching 2.4.0 on stim's decomposed DEM | 6 circuits (3 codes at L = 3 and 5) | 6 of 6 agree (\|z\| <= 2.62, threshold 3.76) | 10^6 | Wilson 95% half-widths 0.7e-4 to 3.0e-4 on rates 0.0014 to 0.024 |
| sdim vs xtim, statistics (4 pairs: xtim twirl vs sdim frame, xtim twirl vs sdim DEM, DEM vs DEM, xtim twirl vs xtim DEM) | 12 circuits: 3 codes x noise dep and biased at L = 3 and 5, p = 0.01 | 48 of 48 agree; largest \|z\| 4.79 over 232,640 tests (global threshold 5.87) | 10^6 | resolution 2.9e-4 to 4.9e-4 (detectable 1.8e-3 to 3.6e-3) |
| sdim DEM vs xtim DEM, mechanism by mechanism | the same 12 circuits | 12 of 12 identical symptom sets | - | at most 1.2e-16 absolute, 1.3e-15 relative |
| sdim vs QuickQudits, detector and measurement statistics | repetition, rotated, unrotated at L = 3 and 5; d = 3, 5, 7, 257 and 1031; noise dep1 and biased | 52 of 52 noisy comparisons agree over 592,512 tests; largest \|z\| / threshold 0.86 | 3 x 10^5 at d = 3 (10^5 at L = 5); 10^5 otherwise | resolution 1.4e-4 to 2.1e-3 (detectable 1.0e-3 to 1.6e-2) |
| Noiseless determinism, sdim and QuickQudits | every noiseless tableau run of the suite (3 codes, L = 3 to 25, d = 3 to 2147483629) and frame-sampler batches at d = 3, 65537, 1000003, 2147483629 | 104 of 104 all zero, 52 per tool (and the 26 noiseless statistics comparisons agree) | 1 shot per tableau run, 2 x 10^4 frame shots | exact |
| Translation of the circuit into QuickQudits, op by op | 49 builds | 49 of 49 equal (gates, qudits, noise tables) | - | exact |

**Self-check.** The suite also reruns the closest case from the original study
(repetition L = 3, d = 2, biased) with eleven seeds. All eleven passed; this is
not a selection based on this run's statistics.

**Where fewer than 10^7 shots were used.** The target was 10^7 shots per tool for the stim
marginals and correlations. This was reached at L = 3 for all 9 stim circuits. At L = 5, and for
xtim and QuickQudits, the shots were cut to what fits in minutes on this machine. At 10^6 shots
the resolution is about 3e-4 to 5.5e-4, so one test detects a difference in a detector rate of
about 2e-3 to 4e-3 with probability about 97.5%.

**What the stim logical error rate check found.** The verdict decodes both tools' shots with
PyMatching on stim's decomposed DEM. All six agree, and the closest is rotated L = 3 with
z = +2.62 against a threshold of 3.76. sdim's shots are also decoded by shepherd's decoder, which
decomposes sdim's hyperedges itself; against stim this gives z from -1.94 to +3.14. On the same
sdim shots, McNemar's test of the two decoders shows that shepherd's decoder fails less often on
the unrotated and repetition codes at L = 3 (z = -10.9 and -12.7; 693 against 1164 and 151
against 467 shots where only one decoder fails), and a little more often on the rotated code
(z = +1.6 at L = 3, +2.6 at L = 5). These differences come from the decoders' matching graphs,
not from the samplers.

## Method

### Circuits

There is one tool-neutral description of each circuit: `benchmarks/compare/circuits.py`. Every
tool's circuit is written from it, so all tools run the same gates in the same order. The circuits
are:

- **Repetition code** memory, checks Z_i Z_{i+1}^-1.
- **Rotated surface code** memory, Z basis: L x L data qudits, L x L - 1 checks.
- **Unrotated surface code** memory, Z basis: L x L + (L - 1) x (L - 1) data qudits.

The surface codes' CX orders keep the circuit distance at L. Each memory runs L rounds, and each
round measures every check into an ancilla (SUM gates, and H / H_INV around the X checks). The
detectors are:
- the Z checks of round 0,
- the change of every check between consecutive rounds,
- the Z checks recomputed from the final data measurement, against their last outcome.

The one observable is the logical Z.

At d > 2 the X checks carry coefficients +1 and -1, arranged so that every overlap with a Z check
sums to 0 mod d, so the checks commute at every d. At d = 2 these are the usual circuits. The
tests in `compare/test_compare.py` need no external tool. They check:
- that the checks and the logical Z commute at d = 2, 3, 5, 7 and 65537 (L = 2 to 5),
- the detector counts and records,
- noiseless determinism in sdim at d = 2, 3, 5 and 65537,
- the sdim writer op by op, and the stim text.

When the harness was written, two more properties were checked once with stim: the circuit
distance is L at d = 2 (`shortest_graphlike_error`, L = 2 to 5), and the qubit and detector
counts equal those of `stim.Circuit.generated`.

The noise models are:

| Noise | Where it goes |
|---|---|
| `dep` | stim's generated-circuit noise: DEP1(p) on the data at the start of each round and after every H, DEP2(p) after every CX, X error p after every reset and before every measurement |
| `dep1` | the same with DEP1(p) on each qudit of a two-qudit gate instead of DEP2 (QuickQudits has no two-qudit noise) |
| `biased` | `dep` (or `dep1`) with every DEP1(p) replaced by a Pauli channel with p_Z = p eta / (1 + eta), p_X = p_Y = p / (2 (1 + eta)), eta = 10. At d > 2, p_X is spread over the X^a, p_Y over the X^a Z^b with a, b non-zero, and p_Z over the Z^b |

`fresh_ancillas=True` gives every round its own ancillas, each reset right before its first use.
The QuickQudits comparison needs this form, because QuickQudits has no reset. See its section
below for the details.

### Steps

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
  sdim's samplers rerun a reference shot on every call. A batch holds at most 2^20 shots and at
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
    d >= 65537: over 550 GB).
  - `error`, `timeout`, `crashed`.
  - `blocked`: an earlier step it needs failed.
  - `unavailable`: the tool's environment is missing.
- **Sweeps.** The suites sweep in L, and in d where a tool accepts d > 2, including d = 65537,
  1000003 and 2147483629.
- **Fitted exponents.** These are least-squares slopes of log time against log L (or log d) over
  the sizes that ran.

### Machine

| | |
|---|---|
| CPU | Perlmutter nid004963, two AMD EPYC 7763 sockets, 128 physical cores / 256 logical CPUs |
| Memory | 515140 MB as reported by the runner |
| OS / Python | Linux x86_64, Python 3.12.12 |
| Threads | 1 per tool, CPU 0, exclusive allocation |
| Load | 1-minute average 0.7-1.1 at suite boundaries; no competing job before or after either run |
| Full run (UTC) | 2026-12-15T05:21:40 to 2026-12-15T06:25:28 |

### Versions

| Tool | Version | Environment |
|---|---|---|
| sdim | 1.4.0, native b12a wheel (see "Which code" below) | `/tmp/sdim-bench-wp76/b12a`: numpy 2.5.5, numba 0.68.1, pymatching 2.4.0 (for shepherd's decoder) |
| stim | 1.16.0 from PyPI; the wheel loads `stim._stim_sse2` on this CPU | `/tmp/sdim-bench/venv-stim`: pymatching 2.4.0, numpy 2.5.5 |
| xtim | 4.4.0 (engine `xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`, which the summaries record as `xtim_commit` (PyPI has 4.3.0 only), MIT licence | `/tmp/sdim-bench/venv-xtim`: numpy 2.5.5 |
| QuickQudits | 1.0.1, installed from commit `20094b0bb533ca8a32b0199ca92ac95e31a46415`, which the summaries record as `quickqudits_commit`, with the `numba` and `plot` extras (arXiv 2603.23641), Apache-2.0 licence | `/tmp/sdim-bench/venv-qq`: numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2, sympy 1.14.0 |

`compare/README.md` gives the install commands of each environment. The paths are this machine's;
the runner takes each tool's Python from `--python TOOL=PATH` or `COMPARE_PYTHON_<TOOL>`.

### Which code

Shepherd and the installed native wheel are from b12a
(`git rev-parse origin/wp7-merge-b12a`: `9e221039a22694b96e86b458f6b8f1c6e0004927`, wheel SHA-256
`a7e641890ec9765941da63c932b1d7fed2654a3965b323ab5a8fc47b90a0d3da`).
The comparison harness is from this report revision, not the wheel snapshot.
The verified source archive has no Git metadata and the adapter falls back to the
project version. The summaries supply the wheel label and commit from the distribution
manifest in place of the fallback "(checkout)" and empty commit. No timing, verdict
or record was edited. No cell errored or timed out.

## Deviations and limits

- **One machine.** Ratios near one can change sign on repeat runs. First calls are
  individual observations, not five-call medians. JIT and filesystem caches can persist
  between processes.

- **Fewer than 10^7 shots** outside stim at L = 3. See "Correctness at a glance" for the
  resolution reached.
- **The QuickQudits circuits differ from the stim and xtim ones.** QuickQudits has no reset and no
  two-qudit noise, so its comparison runs the `fresh_ancillas=True` circuits with noise `dep1`,
  `biased` and none. Its noisy cells at d >= 65537 have the status `memory`. They are not
  attempted: a pre-check estimates its dense d^2 noise tables at 550 GB or more, and the reason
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
  one byte per value. The stim tables also time stim's unpacked form and compare sdim with the
  faster of the two. The xtim tables add `numpy.unpackbits` in their own column.
- **T gates are not timed.** xtim runs T gates on qubits and sdim runs them at odd prime d, so no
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
each other on the same statistics, at d = 2 to 2147483629.

<!-- BEGIN suite:sdim -->
Run 2026-12-15T05:21:40 to 2026-12-15T05:24:43: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 0.7/0.9/1.0 at the start and 1.1/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 9e221039a226.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 9e221039a22694b96e86b458f6b8f1c6e0004927

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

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

## stim at d = 2: sdim against stim

<!-- BEGIN suite:stim -->
Run 2026-12-15T05:24:43 to 2026-12-15T05:44:24: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.1/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 9e221039a226.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 9e221039a22694b96e86b458f6b8f1c6e0004927
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.12 (0.96) | 3.02 (0.96) | 3.02 (1.06) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 2.72 (0.92) | 3.27 (0.90) | 3.42 (1.01) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.30 (0.83) | 2.79 (0.80) | 2.92 (1.02) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.75 (1.12) | 3.14 (1.01) | 2.82 (0.98) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.30 (1.02) | 2.90 (0.89) | 2.96 (1.02) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.19 (0.89) | 2.89 (0.76) | 2.87 (0.91) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.49 (0.75) | 1.42 (0.63) | 2.54 (1.06) | 0.0652 | 1.1e-04 | 6.8e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.92 (1.27) | 1.65 (0.57) | 2.47 (1.06) | 0.0688 | 1.1e-04 | 7.0e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.30 (0.98) | 1.98 (0.75) | 2.30 (0.79) | 0.0430 | 9.1e-05 | 5.6e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.04) | 3.51 (0.98) | 4.09 (0.99) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.06 (1.12) | 3.57 (1.01) | 4.02 (1.10) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.03) | 3.90 (0.97) | 3.80 (1.00) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 3.74 (1.00) | 4.07 (1.04) | 4.09 (1.00) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.74 (1.02) | 3.82 (1.03) | 3.80 (0.95) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.36 (1.00) | 3.76 (0.96) | 4.23 (1.00) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.87 (0.86) | 2.77 (0.92) | 3.00 (0.99) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.73 (0.77) | 2.83 (0.87) | 3.29 (0.83) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 3.70 (1.24) | 2.67 (0.94) | 3.37 (1.21) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 261,720 tests is 4.74; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.4e-16 | 6.4e-15 | agree |
| rotated L=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 4.3e-16 | 8.2e-15 | agree |
| rotated L=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated L=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition L=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated L=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.4e-16 | 6.7e-15 | agree |
| rotated L=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 4.4e-16 | 8.2e-15 | agree |
| rotated L=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated L=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition L=5 biased eta=10 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |

#### Logical error rate

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when the predicted observable differs from the sampled one. stim's shots: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. sdim's shots: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`), which decomposes sdim's hyperedges into edges itself, so its matching graph is not stim's. Every sdim shot is also decoded by PyMatching built from stim's decomposed model (the file the stim job wrote, `Matching.from_detector_error_model_file`), the same decoder as stim's shots get: `z (same decoder)` compares the samplers alone and gives the verdict. `McNemar z` compares the two decoders on the same sdim shots, (b - c) / sqrt(b + c) over the shots where exactly one of them fails; `z` with shepherd's decoder mixes both differences. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

| circuit | shots each | stim [95%] | sdim, shepherd's decoder [95%] | z | sdim, stim's graph [95%] | z (same decoder) | sdim shots: only shepherd fails / only stim's graph fails | McNemar z | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.005 | 1,000,000 | 0.01753 [0.01728, 0.01779] | 0.01812 [0.01786, 0.01838] | +3.14 | 0.01802 [0.01776, 0.01828] | +2.62 | 1,849 / 1,751 | +1.63 | agree |
| unrotated L=3 dep p=0.005 | 1,000,000 | 0.02377 [0.02347, 0.02407] | 0.02347 [0.02318, 0.02377] | -1.38 | 0.02395 [0.02365, 0.02425] | +0.81 | 693 / 1,164 | -10.93 | agree |
| repetition L=3 dep p=0.01 | 1,000,000 | 0.00707 [0.00691, 0.00724] | 0.00685 [0.00669, 0.00701] | -1.94 | 0.00716 [0.00700, 0.00733] | +0.74 | 151 / 467 | -12.71 | agree |
| rotated L=5 dep p=0.005 | 1,000,000 | 0.01414 [0.01391, 0.01437] | 0.01417 [0.01394, 0.01440] | +0.17 | 0.01405 [0.01382, 0.01429] | -0.53 | 1,107 / 990 | +2.55 | agree |
| unrotated L=5 dep p=0.005 | 1,000,000 | 0.01544 [0.01520, 0.01568] | 0.01531 [0.01507, 0.01555] | -0.75 | 0.01544 [0.01520, 0.01568] | +0.01 | 882 / 1,015 | -3.05 | agree |
| repetition L=5 dep p=0.01 | 1,000,000 | 0.00146 [0.00139, 0.00154] | 0.00140 [0.00132, 0.00147] | -1.18 | 0.00143 [0.00135, 0.00150] | -0.60 | 53 / 84 | -2.65 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's default `decode_shots` and its opt-in `fast=True` setting against stim's `decode_batch` on bit-packed shots. The fast decoder may break minimum-weight ties differently; ratios and the summary use the default, not the faster of the two.

Who is faster, by step:

- build: stim faster in 0 of 24 circuits (sdim / stim from 0.454 at unrotated L=11 to 0.923 at repetition L=3); sdim faster at unrotated L=11 (2.2x), rotated L=11 (2.17x), rotated L=13 (2.17x), unrotated L=13 (2.17x), unrotated L=9 (2.14x), unrotated L=15 (2.12x), rotated L=15 (2.11x), rotated L=7 (2.09x), unrotated L=7 (2.09x), rotated L=21 (2.07x), unrotated L=5 (2.06x), rotated L=17 (2.06x), rotated L=9 (2.05x), unrotated L=17 (2.05x), rotated L=5 (1.86x), unrotated L=3 (1.64x), repetition L=101 (1.61x), repetition L=65 (1.59x), repetition L=33 (1.55x), rotated L=3 (1.54x), repetition L=17 (1.47x), repetition L=9 (1.41x), repetition L=5 (1.26x), repetition L=3 (1.08x).
- dem: stim faster in 1 of 24 circuits (sdim / stim from 0.133 at unrotated L=7 to 1.32 at repetition L=3); sdim faster at unrotated L=7 (7.53x), rotated L=9 (7.33x), rotated L=11 (6.91x), unrotated L=9 (6.88x), rotated L=7 (6.84x), rotated L=13 (6.62x), unrotated L=11 (6.28x), unrotated L=5 (6.27x), rotated L=15 (6.26x), rotated L=21 (6.13x), unrotated L=15 (6.08x), rotated L=17 (6.01x), unrotated L=13 (5.97x), unrotated L=17 (5.82x), rotated L=5 (5.17x), repetition L=65 (4.76x), repetition L=33 (4.54x), repetition L=101 (4.31x), unrotated L=3 (3.76x), repetition L=17 (3.63x), rotated L=3 (2.81x), repetition L=9 (2.62x), repetition L=5 (1.49x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 16.2 at repetition L=65 to 33.2 at unrotated L=17).
- frame_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0723 at unrotated L=5 to 0.526 at repetition L=3); sdim faster at unrotated L=5 (13.8x), repetition L=17 (9.99x), rotated L=5 (9.52x), repetition L=33 (9.44x), repetition L=9 (9.37x), repetition L=101 (9.31x), repetition L=65 (9.19x), rotated L=11 (6.41x), rotated L=15 (6.27x), rotated L=7 (6.13x), unrotated L=7 (6.05x), unrotated L=11 (6.01x), unrotated L=17 (6.01x), rotated L=9 (5.99x), rotated L=13 (5.92x), rotated L=21 (5.91x), unrotated L=15 (5.87x), unrotated L=9 (5.86x), unrotated L=13 (5.84x), rotated L=17 (5.65x), unrotated L=3 (4.5x), repetition L=5 (2.77x), rotated L=3 (2.51x), repetition L=3 (1.9x).
- dem_compile: stim faster in 10 of 24 circuits (sdim / stim from 0.72 at rotated L=11 to 3.54 at repetition L=9); sdim faster at rotated L=11 (1.39x), unrotated L=9 (1.39x), rotated L=13 (1.37x), rotated L=15 (1.36x), unrotated L=11 (1.36x), rotated L=17 (1.34x), unrotated L=13 (1.34x), rotated L=9 (1.31x), unrotated L=7 (1.28x), unrotated L=15 (1.22x), rotated L=7 (1.16x), unrotated L=5 (1.08x), rotated L=21 (1.03x), unrotated L=17 (1.01x).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0556 at unrotated L=5 to 0.139 at rotated L=7); sdim faster at unrotated L=5 (18x), rotated L=5 (12.7x), repetition L=9 (12.5x), repetition L=101 (10.3x), repetition L=65 (9.87x), repetition L=33 (9.4x), repetition L=17 (9.24x), unrotated L=13 (9.04x), unrotated L=15 (8.81x), unrotated L=17 (8.81x), repetition L=5 (8.68x), rotated L=21 (8.56x), rotated L=15 (8.55x), unrotated L=9 (8.45x), unrotated L=11 (8.4x), rotated L=17 (8.26x), unrotated L=7 (8.14x), rotated L=13 (7.97x), rotated L=11 (7.93x), rotated L=9 (7.93x), repetition L=3 (7.74x), unrotated L=3 (7.26x), rotated L=3 (7.22x), rotated L=7 (7.17x).
- decoder_compile: stim faster in 2 of 24 circuits (sdim / stim from 0.189 at unrotated L=9 to 2.17 at repetition L=3); sdim faster at unrotated L=9 (5.3x), rotated L=13 (5.3x), unrotated L=11 (5.24x), rotated L=15 (5.22x), unrotated L=13 (5.2x), rotated L=17 (5.15x), rotated L=11 (5.12x), rotated L=9 (5.12x), unrotated L=7 (5.12x), unrotated L=15 (5.04x), rotated L=7 (4.5x), unrotated L=5 (4.45x), unrotated L=17 (4.35x), rotated L=21 (4.06x), rotated L=5 (3.79x), unrotated L=3 (2.53x), rotated L=3 (2.18x), repetition L=33 (1.52x), repetition L=65 (1.5x), repetition L=17 (1.38x), repetition L=101 (1.29x), repetition L=9 (1.04x).
- decode: stim faster in 3 of 24 circuits (sdim / stim from 0.373 at repetition L=65 to 1.21 at repetition L=3); sdim faster at repetition L=65 (2.68x), repetition L=101 (2.54x), repetition L=33 (2.5x), repetition L=9 (2.44x), unrotated L=5 (2.44x), repetition L=17 (2.38x), rotated L=7 (2.32x), rotated L=5 (2.3x), rotated L=9 (2.23x), unrotated L=7 (2.21x), rotated L=11 (2.18x), unrotated L=9 (2.13x), rotated L=13 (2.07x), unrotated L=11 (1.94x), rotated L=15 (1.81x), unrotated L=13 (1.7x), rotated L=17 (1.63x), unrotated L=15 (1.46x), unrotated L=3 (1.32x), unrotated L=17 (1.29x), rotated L=21 (1.29x).

#### build

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 170 us (165 us - 179 us) | 261 us (255 us - 272 us) | 0.65 | 17 us (16.8 us - 17.9 us) |
| rotated L=5 | 496 us (488 us - 574 us) | 924 us (909 us - 1.32 ms) | 0.536 | 57.8 us (57.5 us - 57.9 us) |
| rotated L=7 | 1.14 ms (1.13 ms - 1.15 ms) | 2.39 ms (2.37 ms - 2.43 ms) | 0.478 | 165 us (164 us - 170 us) |
| rotated L=9 | 2.4 ms (2.39 ms - 2.58 ms) | 4.93 ms (4.91 ms - 4.94 ms) | 0.487 | 298 us (297 us - 303 us) |
| rotated L=11 | 4.16 ms (4.15 ms - 4.17 ms) | 9.03 ms (9.02 ms - 9.09 ms) | 0.46 | 537 us (537 us - 538 us) |
| rotated L=13 | 6.9 ms (6.84 ms - 22.4 ms) | 15 ms (14.9 ms - 15 ms) | 0.461 | 882 us (881 us - 887 us) |
| rotated L=15 | 10.7 ms (10.5 ms - 11 ms) | 22.6 ms (22.5 ms - 22.7 ms) | 0.474 | 1.34 ms (1.34 ms - 1.35 ms) |
| rotated L=17 | 16.2 ms (16.1 ms - 16.3 ms) | 33.3 ms (33.1 ms - 43.9 ms) | 0.485 | 1.96 ms (1.95 ms - 1.99 ms) |
| rotated L=21 | 30.3 ms (30.2 ms - 45.7 ms) | 62.8 ms (62.7 ms - 63.4 ms) | 0.483 | 3.68 ms (3.68 ms - 3.68 ms) |
| unrotated L=3 | 207 us (201 us - 212 us) | 338 us (335 us - 341 us) | 0.612 | 22.3 us (22.2 us - 23.2 us) |
| unrotated L=5 | 707 us (704 us - 776 us) | 1.46 ms (1.45 ms - 2.03 ms) | 0.485 | 90.8 us (90.7 us - 90.9 us) |
| unrotated L=7 | 1.95 ms (1.95 ms - 1.96 ms) | 4.08 ms (4.06 ms - 4.11 ms) | 0.478 | 248 us (248 us - 249 us) |
| unrotated L=9 | 4.08 ms (4.05 ms - 4.38 ms) | 8.74 ms (8.73 ms - 8.8 ms) | 0.467 | 534 us (534 us - 541 us) |
| unrotated L=11 | 7.49 ms (7.47 ms - 23.4 ms) | 16.5 ms (16.5 ms - 16.6 ms) | 0.454 | 984 us (982 us - 993 us) |
| unrotated L=13 | 12.8 ms (12.7 ms - 12.9 ms) | 27.7 ms (27.6 ms - 27.8 ms) | 0.461 | 1.64 ms (1.64 ms - 1.65 ms) |
| unrotated L=15 | 20.5 ms (20.3 ms - 34.7 ms) | 43.4 ms (43.2 ms - 55.2 ms) | 0.471 | 2.53 ms (2.53 ms - 2.55 ms) |
| unrotated L=17 | 30.6 ms (30 ms - 46.3 ms) | 62.7 ms (62.7 ms - 63.3 ms) | 0.488 | 3.73 ms (3.73 ms - 3.74 ms) |
| repetition L=3 | 90.5 us (87.5 us - 95.5 us) | 98.1 us (96.3 us - 102 us) | 0.923 | 7.28 us (7.17 us - 8.05 us) |
| repetition L=5 | 164 us (161 us - 175 us) | 207 us (201 us - 209 us) | 0.794 | 13.4 us (13.4 us - 13.5 us) |
| repetition L=9 | 373 us (370 us - 380 us) | 527 us (521 us - 741 us) | 0.709 | 32.7 us (32.4 us - 33.3 us) |
| repetition L=17 | 1.1 ms (1.1 ms - 1.11 ms) | 1.63 ms (1.61 ms - 1.68 ms) | 0.679 | 97 us (96.2 us - 97.4 us) |
| repetition L=33 | 3.63 ms (3.63 ms - 3.76 ms) | 5.62 ms (5.61 ms - 5.76 ms) | 0.647 | 322 us (320 us - 324 us) |
| repetition L=65 | 13.4 ms (13.3 ms - 13.7 ms) | 21.4 ms (21.3 ms - 32.1 ms) | 0.628 | 1.18 ms (1.18 ms - 1.19 ms) |
| repetition L=101 | 32.1 ms (32 ms - 48.2 ms) | 51.6 ms (51.4 ms - 52.1 ms) | 0.623 | 3.28 ms (3.27 ms - 3.28 ms) |

#### dem

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 187 us (184 us - 195 us) | 527 us (517 us - 808 us) | 0.356 | 813 us (810 us - 821 us) |
| rotated L=5 | 784 us (775 us - 806 us) | 4.05 ms (4.05 ms - 4.06 ms) | 0.193 | 5.96 ms (5.96 ms - 6.06 ms) |
| rotated L=7 | 2.09 ms (2.08 ms - 2.1 ms) | 14.3 ms (14.3 ms - 14.3 ms) | 0.146 | 19.7 ms (19.6 ms - 20 ms) |
| rotated L=9 | 4.67 ms (4.62 ms - 4.88 ms) | 34.3 ms (34.1 ms - 35 ms) | 0.136 | 45.8 ms (45.7 ms - 45.9 ms) |
| rotated L=11 | 9.63 ms (9.58 ms - 10.4 ms) | 66.5 ms (66.4 ms - 66.8 ms) | 0.145 | 89.4 ms (89.3 ms - 89.7 ms) |
| rotated L=13 | 17.6 ms (17.5 ms - 18 ms) | 117 ms (116 ms - 117 ms) | 0.151 | 156 ms (156 ms - 157 ms) |
| rotated L=15 | 29.7 ms (29.2 ms - 30.9 ms) | 186 ms (185 ms - 186 ms) | 0.16 | 244 ms (244 ms - 244 ms) |
| rotated L=17 | 46.5 ms (46.3 ms - 47 ms) | 279 ms (278 ms - 280 ms) | 0.166 | 371 ms (371 ms - 372 ms) |
| rotated L=21 | 92.2 ms (91.5 ms - 92.9 ms) | 565 ms (563 ms - 566 ms) | 0.163 | 759 ms (757 ms - 760 ms) |
| unrotated L=3 | 269 us (262 us - 277 us) | 1.01 ms (1e+03 us - 1.13 ms) | 0.266 | 1.53 ms (1.52 ms - 1.54 ms) |
| unrotated L=5 | 1.3 ms (1.29 ms - 1.33 ms) | 8.15 ms (8.12 ms - 8.17 ms) | 0.16 | 11.4 ms (11.4 ms - 11.4 ms) |
| unrotated L=7 | 3.67 ms (3.65 ms - 3.82 ms) | 27.6 ms (27.6 ms - 27.8 ms) | 0.133 | 37.6 ms (37.6 ms - 38.1 ms) |
| unrotated L=9 | 9.75 ms (9.65 ms - 10.2 ms) | 67.1 ms (66.2 ms - 67.3 ms) | 0.145 | 89.3 ms (89.1 ms - 89.8 ms) |
| unrotated L=11 | 20.7 ms (20.6 ms - 21 ms) | 130 ms (129 ms - 130 ms) | 0.159 | 173 ms (173 ms - 174 ms) |
| unrotated L=13 | 37.9 ms (37.5 ms - 38.4 ms) | 226 ms (226 ms - 227 ms) | 0.168 | 306 ms (306 ms - 307 ms) |
| unrotated L=15 | 61.6 ms (61.2 ms - 61.7 ms) | 375 ms (373 ms - 375 ms) | 0.164 | 495 ms (493 ms - 496 ms) |
| unrotated L=17 | 95.4 ms (93.3 ms - 96.4 ms) | 555 ms (555 ms - 557 ms) | 0.172 | 768 ms (767 ms - 769 ms) |
| repetition L=3 | 65.5 us (63.2 us - 72.8 us) | 49.5 us (48.2 us - 52.2 us) | 1.32 | 55.5 us (55.1 us - 57.4 us) |
| repetition L=5 | 126 us (123 us - 135 us) | 187 us (183 us - 192 us) | 0.673 | 201 us (200 us - 208 us) |
| repetition L=9 | 333 us (326 us - 341 us) | 872 us (867 us - 922 us) | 0.382 | 907 us (905 us - 910 us) |
| repetition L=17 | 1.06 ms (1.06 ms - 1.07 ms) | 3.85 ms (3.85 ms - 3.89 ms) | 0.276 | 3.96 ms (3.96 ms - 3.96 ms) |
| repetition L=33 | 4.01 ms (4 ms - 4.02 ms) | 18.2 ms (18.1 ms - 18.3 ms) | 0.22 | 18.5 ms (18.4 ms - 18.5 ms) |
| repetition L=65 | 17.1 ms (16.9 ms - 17.9 ms) | 81.4 ms (81.3 ms - 81.8 ms) | 0.21 | 82.5 ms (82.5 ms - 83 ms) |
| repetition L=101 | 49.2 ms (48.3 ms - 49.8 ms) | 212 ms (211 ms - 212 ms) | 0.232 | 214 ms (214 ms - 215 ms) |

#### frame_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 259 us (239 us - 277 us) | 14.1 us (13.7 us - 17.4 us) | 18.4 |
| rotated L=5 | 431 us (421 us - 442 us) | 24.8 us (23.6 us - 28.5 us) | 17.4 |
| rotated L=7 | 1.45 ms (1.42 ms - 1.58 ms) | 48.4 us (45.6 us - 154 us) | 29.9 |
| rotated L=9 | 2.12 ms (2.12 ms - 2.34 ms) | 82.8 us (81.8 us - 88 us) | 25.6 |
| rotated L=11 | 3.23 ms (3.23 ms - 3.3 ms) | 138 us (138 us - 146 us) | 23.4 |
| rotated L=13 | 6.21 ms (5.99 ms - 6.94 ms) | 229 us (225 us - 362 us) | 27.1 |
| rotated L=15 | 8.53 ms (8.3 ms - 9.17 ms) | 338 us (331 us - 341 us) | 25.2 |
| rotated L=17 | 10.5 ms (10.2 ms - 47.7 ms) | 484 us (474 us - 667 us) | 21.7 |
| rotated L=21 | 22.9 ms (22.7 ms - 26.9 ms) | 897 us (864 us - 1.05 ms) | 25.5 |
| unrotated L=3 | 280 us (264 us - 297 us) | 15.6 us (15 us - 18.2 us) | 17.9 |
| unrotated L=5 | 640 us (631 us - 651 us) | 32.8 us (32.2 us - 36.5 us) | 19.5 |
| unrotated L=7 | 1.97 ms (1.95 ms - 1.99 ms) | 70.6 us (69.7 us - 75.7 us) | 27.9 |
| unrotated L=9 | 3.34 ms (3.32 ms - 3.36 ms) | 137 us (136 us - 142 us) | 24.5 |
| unrotated L=11 | 7.13 ms (6.97 ms - 7.7 ms) | 251 us (243 us - 390 us) | 28.4 |
| unrotated L=13 | 8.95 ms (8.88 ms - 11.5 ms) | 414 us (394 us - 450 us) | 21.6 |
| unrotated L=15 | 15.1 ms (15 ms - 16.2 ms) | 622 us (609 us - 637 us) | 24.3 |
| unrotated L=17 | 29.8 ms (29.7 ms - 30.2 ms) | 899 us (879 us - 1.03 ms) | 33.2 |
| repetition L=3 | 193 us (183 us - 207 us) | 11.7 us (10.6 us - 14.2 us) | 16.6 |
| repetition L=5 | 241 us (228 us - 256 us) | 13.6 us (12.8 us - 16.4 us) | 17.8 |
| repetition L=9 | 334 us (315 us - 338 us) | 20 us (18.2 us - 24 us) | 16.7 |
| repetition L=17 | 974 us (962 us - 976 us) | 37 us (36.3 us - 41.1 us) | 26.3 |
| repetition L=33 | 2.06 ms (2.04 ms - 2.38 ms) | 102 us (101 us - 106 us) | 20.2 |
| repetition L=65 | 5.62 ms (5.57 ms - 6.12 ms) | 347 us (346 us - 359 us) | 16.2 |
| repetition L=101 | 13.7 ms (13.2 ms - 17.2 ms) | 812 us (801 us - 935 us) | 16.8 |

#### frame_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 29.9 ns (29.8 ns - 32.3 ns) | 333 ns (332 ns - 334 ns) | 0.09 | 75.3 ns (74.7 ns - 77.9 ns) | 0.398 |
| rotated L=5 | 70.7 ns (70.6 ns - 70.9 ns) | 2.01 us (2.01 us - 2.01 us) | 0.0352 | 673 ns (673 ns - 675 ns) | 0.105 |
| rotated L=7 | 153 ns (153 ns - 154 ns) | 936 ns (936 ns - 938 ns) | 0.163 | 2.14 us (2.14 us - 2.15 us) | 0.163 |
| rotated L=9 | 333 ns (332 ns - 333 ns) | 2 us (2 us - 2.01 us) | 0.167 | 3.06 us (3.05 us - 3.08 us) | 0.167 |
| rotated L=11 | 572 ns (570 ns - 574 ns) | 3.67 us (3.67 us - 3.67 us) | 0.156 | 4.49 us (4.47 us - 4.52 us) | 0.156 |
| rotated L=13 | 1.01 us (1.01 us - 1.01 us) | 5.99 us (5.97 us - 5.99 us) | 0.169 | 7.22 us (7.21 us - 7.23 us) | 0.169 |
| rotated L=15 | 1.53 us (1.52 us - 1.54 us) | 9.57 us (9.54 us - 9.58 us) | 0.159 | 11.1 us (11.1 us - 11.1 us) | 0.159 |
| rotated L=17 | 2.4 us (2.39 us - 2.42 us) | 13.5 us (13.5 us - 13.6 us) | 0.177 | 16.1 us (16.1 us - 16.2 us) | 0.177 |
| rotated L=21 | 4.44 us (4.43 us - 4.45 us) | 26.2 us (26.2 us - 26.4 us) | 0.169 | 30.4 us (30.3 us - 30.4 us) | 0.169 |
| unrotated L=3 | 25.6 ns (25.6 ns - 26.1 ns) | 433 ns (431 ns - 434 ns) | 0.0592 | 115 ns (115 ns - 116 ns) | 0.222 |
| unrotated L=5 | 99.8 ns (99.7 ns - 99.9 ns) | 3.46 us (3.45 us - 3.46 us) | 0.0288 | 1.38 us (1.38 us - 1.38 us) | 0.0723 |
| unrotated L=7 | 272 ns (271 ns - 273 ns) | 1.64 us (1.64 us - 1.65 us) | 0.165 | 3.01 us (2.98 us - 3.05 us) | 0.165 |
| unrotated L=9 | 613 ns (613 ns - 631 ns) | 3.59 us (3.58 us - 3.6 us) | 0.171 | 4.37 us (4.34 us - 4.41 us) | 0.171 |
| unrotated L=11 | 1.11 us (1.11 us - 1.12 us) | 6.68 us (6.67 us - 6.69 us) | 0.166 | 7.96 us (7.96 us - 7.99 us) | 0.166 |
| unrotated L=13 | 2 us (2 us - 2.03 us) | 11.7 us (11.7 us - 11.7 us) | 0.171 | 13.4 us (13.4 us - 13.4 us) | 0.171 |
| unrotated L=15 | 3.01 us (3 us - 3.01 us) | 17.6 us (17.6 us - 17.7 us) | 0.17 | 20.9 us (20.8 us - 21 us) | 0.17 |
| unrotated L=17 | 4.35 us (4.33 us - 4.37 us) | 26.1 us (26.1 us - 26.3 us) | 0.166 | 30.6 us (30.6 us - 30.6 us) | 0.166 |
| repetition L=3 | 14.7 ns (14.6 ns - 16 ns) | 45.4 ns (44.5 ns - 45.8 ns) | 0.323 | 27.9 ns (27.9 ns - 28.9 ns) | 0.526 |
| repetition L=5 | 25.9 ns (25.8 ns - 28.6 ns) | 264 ns (262 ns - 267 ns) | 0.0983 | 71.8 ns (70.9 ns - 73.7 ns) | 0.361 |
| repetition L=9 | 35.7 ns (35.6 ns - 36.4 ns) | 1.35 us (1.35 us - 1.36 us) | 0.0263 | 334 ns (333 ns - 335 ns) | 0.107 |
| repetition L=17 | 77 ns (76.8 ns - 77.5 ns) | 770 ns (769 ns - 773 ns) | 0.1 | 1.87 us (1.87 us - 1.87 us) | 0.1 |
| repetition L=33 | 301 ns (301 ns - 302 ns) | 2.84 us (2.83 us - 2.85 us) | 0.106 | 3.74 us (3.73 us - 3.74 us) | 0.106 |
| repetition L=65 | 1.2 us (1.2 us - 1.23 us) | 11 us (11 us - 11.1 us) | 0.109 | 13.6 us (13.6 us - 13.6 us) | 0.109 |
| repetition L=101 | 2.95 us (2.94 us - 2.96 us) | 27.5 us (27.4 us - 27.5 us) | 0.107 | 32 us (32 us - 32 us) | 0.107 |

#### dem_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 50.5 us (49.7 us - 54.2 us) | 28.1 us (27.7 us - 33.1 us) | 1.8 |
| rotated L=5 | 200 us (200 us - 204 us) | 179 us (177 us - 372 us) | 1.12 |
| rotated L=7 | 489 us (485 us - 737 us) | 567 us (566 us - 577 us) | 0.862 |
| rotated L=9 | 1.01 ms (987 us - 1.03 ms) | 1.32 ms (1.31 ms - 1.36 ms) | 0.765 |
| rotated L=11 | 1.82 ms (1.8 ms - 1.84 ms) | 2.53 ms (2.52 ms - 2.55 ms) | 0.72 |
| rotated L=13 | 3.13 ms (3.06 ms - 3.16 ms) | 4.29 ms (4.29 ms - 4.31 ms) | 0.729 |
| rotated L=15 | 4.99 ms (4.87 ms - 5.02 ms) | 6.79 ms (6.78 ms - 6.82 ms) | 0.736 |
| rotated L=17 | 7.63 ms (7.56 ms - 7.69 ms) | 10.2 ms (10.2 ms - 10.3 ms) | 0.747 |
| rotated L=21 | 20 ms (19.4 ms - 20.5 ms) | 20.5 ms (20.5 ms - 20.8 ms) | 0.974 |
| unrotated L=3 | 88.4 us (85 us - 92.8 us) | 51.3 us (49.5 us - 194 us) | 1.72 |
| unrotated L=5 | 312 us (308 us - 653 us) | 338 us (335 us - 481 us) | 0.924 |
| unrotated L=7 | 851 us (841 us - 899 us) | 1.09 ms (1.09 ms - 1.1 ms) | 0.778 |
| unrotated L=9 | 1.83 ms (1.8 ms - 1.84 ms) | 2.54 ms (2.54 ms - 2.56 ms) | 0.721 |
| unrotated L=11 | 3.63 ms (3.56 ms - 3.66 ms) | 4.92 ms (4.92 ms - 4.94 ms) | 0.737 |
| unrotated L=13 | 6.38 ms (6.26 ms - 6.53 ms) | 8.54 ms (8.49 ms - 8.57 ms) | 0.747 |
| unrotated L=15 | 11.4 ms (11.2 ms - 11.5 ms) | 13.9 ms (13.8 ms - 14 ms) | 0.82 |
| unrotated L=17 | 20.7 ms (20.1 ms - 20.9 ms) | 20.9 ms (20.9 ms - 21.1 ms) | 0.989 |
| repetition L=3 | 28.6 us (27.8 us - 30 us) | 10.8 us (9.94 us - 13.8 us) | 2.65 |
| repetition L=5 | 40.8 us (39.5 us - 45.8 us) | 13.8 us (13.7 us - 14.4 us) | 2.96 |
| repetition L=9 | 98.7 us (94.7 us - 101 us) | 27.9 us (27.7 us - 28.8 us) | 3.54 |
| repetition L=17 | 260 us (253 us - 468 us) | 84 us (83.7 us - 88.2 us) | 3.09 |
| repetition L=33 | 874 us (862 us - 881 us) | 301 us (299 us - 445 us) | 2.9 |
| repetition L=65 | 3.3 ms (3.29 ms - 4.75 ms) | 1.17 ms (1.16 ms - 1.17 ms) | 2.82 |
| repetition L=101 | 8.57 ms (8.52 ms - 8.74 ms) | 2.83 ms (2.82 ms - 2.83 ms) | 3.03 |

#### dem_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 9.48 ns (9.47 ns - 9.59 ns) | 250 ns (249 ns - 252 ns) | 0.038 | 68.4 ns (68.2 ns - 69.1 ns) | 0.139 |
| rotated L=5 | 52.7 ns (52.7 ns - 53 ns) | 2.1 us (2.1 us - 2.1 us) | 0.0251 | 668 ns (667 ns - 668 ns) | 0.079 |
| rotated L=7 | 133 ns (133 ns - 134 ns) | 953 ns (952 ns - 954 ns) | 0.139 | 2.15 us (2.15 us - 2.15 us) | 0.139 |
| rotated L=9 | 260 ns (260 ns - 261 ns) | 2.06 us (2.06 us - 2.07 us) | 0.126 | 3.33 us (3.29 us - 3.35 us) | 0.126 |
| rotated L=11 | 480 ns (479 ns - 484 ns) | 3.8 us (3.8 us - 3.81 us) | 0.126 | 4.59 us (4.58 us - 4.61 us) | 0.126 |
| rotated L=13 | 787 ns (784 ns - 791 ns) | 6.27 us (6.27 us - 6.28 us) | 0.125 | 7.49 us (7.48 us - 7.52 us) | 0.125 |
| rotated L=15 | 1.19 us (1.19 us - 1.2 us) | 10.2 us (10.2 us - 10.2 us) | 0.117 | 11.6 us (11.5 us - 11.6 us) | 0.117 |
| rotated L=17 | 1.73 us (1.73 us - 1.75 us) | 14.3 us (14.3 us - 14.4 us) | 0.121 | 16.9 us (16.9 us - 16.9 us) | 0.121 |
| rotated L=21 | 3.28 us (3.27 us - 3.32 us) | 28.1 us (28 us - 28.1 us) | 0.117 | 32.4 us (32.4 us - 32.5 us) | 0.117 |
| unrotated L=3 | 15.2 ns (15.2 ns - 15.3 ns) | 517 ns (514 ns - 518 ns) | 0.0295 | 111 ns (110 ns - 111 ns) | 0.138 |
| unrotated L=5 | 76.1 ns (76 ns - 76.3 ns) | 3.47 us (3.46 us - 3.48 us) | 0.0219 | 1.37 us (1.37 us - 1.37 us) | 0.0556 |
| unrotated L=7 | 207 ns (206 ns - 207 ns) | 1.68 us (1.68 us - 1.69 us) | 0.123 | 3.13 us (3.09 us - 3.14 us) | 0.123 |
| unrotated L=9 | 448 ns (447 ns - 453 ns) | 3.78 us (3.78 us - 3.79 us) | 0.118 | 4.55 us (4.53 us - 4.58 us) | 0.118 |
| unrotated L=11 | 834 ns (831 ns - 836 ns) | 7.01 us (7.01 us - 7.01 us) | 0.119 | 8.36 us (8.33 us - 8.49 us) | 0.119 |
| unrotated L=13 | 1.37 us (1.37 us - 1.38 us) | 12.4 us (12.4 us - 12.4 us) | 0.111 | 14.1 us (14.1 us - 14.5 us) | 0.111 |
| unrotated L=15 | 2.14 us (2.13 us - 2.16 us) | 18.8 us (18.8 us - 18.9 us) | 0.114 | 22 us (22 us - 22.1 us) | 0.114 |
| unrotated L=17 | 3.2 us (3.15 us - 3.28 us) | 28.2 us (28.1 us - 28.3 us) | 0.114 | 32.5 us (32.4 us - 32.6 us) | 0.114 |
| repetition L=3 | 3.05 ns (3.04 ns - 3.06 ns) | 29.7 ns (29.6 ns - 30.1 ns) | 0.103 | 23.6 ns (23.5 ns - 24.4 ns) | 0.129 |
| repetition L=5 | 7.45 ns (7.44 ns - 7.56 ns) | 113 ns (112 ns - 113 ns) | 0.0662 | 64.6 ns (64.5 ns - 65.3 ns) | 0.115 |
| repetition L=9 | 25.4 ns (25.4 ns - 25.8 ns) | 1.09 us (1.09 us - 1.09 us) | 0.0233 | 318 ns (318 ns - 319 ns) | 0.0798 |
| repetition L=17 | 78.7 ns (78.5 ns - 78.9 ns) | 727 ns (726 ns - 728 ns) | 0.108 | 1.83 us (1.83 us - 1.83 us) | 0.108 |
| repetition L=33 | 287 ns (287 ns - 287 ns) | 2.7 us (2.69 us - 2.7 us) | 0.106 | 3.58 us (3.58 us - 3.61 us) | 0.106 |
| repetition L=65 | 1.07 us (1.06 us - 1.07 us) | 10.5 us (10.5 us - 10.5 us) | 0.101 | 12.9 us (12.8 us - 12.9 us) | 0.101 |
| repetition L=101 | 2.57 us (2.53 us - 2.59 us) | 26.4 us (26.4 us - 26.5 us) | 0.0971 | 30.9 us (30.8 us - 30.9 us) | 0.0971 |

#### decoder_compile

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 129 us (125 us - 138 us) | 125 us (123 us - 136 us) | 282 us (271 us - 413 us) | 0.459 |
| rotated L=5 | 475 us (473 us - 481 us) | 473 us (469 us - 671 us) | 1.8 ms (1.79 ms - 1.81 ms) | 0.264 |
| rotated L=7 | 1.22 ms (1.2 ms - 1.37 ms) | 1.19 ms (1.16 ms - 1.47 ms) | 5.49 ms (5.47 ms - 5.5 ms) | 0.222 |
| rotated L=9 | 2.41 ms (2.4 ms - 2.42 ms) | 2.51 ms (2.43 ms - 20.5 ms) | 12.3 ms (12.3 ms - 12.5 ms) | 0.195 |
| rotated L=11 | 4.6 ms (4.54 ms - 4.7 ms) | 4.9 ms (4.7 ms - 24.1 ms) | 23.5 ms (23.5 ms - 23.7 ms) | 0.195 |
| rotated L=13 | 7.51 ms (7.47 ms - 7.58 ms) | 8.5 ms (8.45 ms - 8.59 ms) | 39.7 ms (39.7 ms - 40 ms) | 0.189 |
| rotated L=15 | 11.8 ms (11.7 ms - 12 ms) | 15 ms (14.5 ms - 15.1 ms) | 61.5 ms (61.3 ms - 61.8 ms) | 0.191 |
| rotated L=17 | 17.7 ms (17.6 ms - 18.8 ms) | 21.6 ms (21.2 ms - 22 ms) | 91.4 ms (91.2 ms - 91.8 ms) | 0.194 |
| rotated L=21 | 43.6 ms (43 ms - 47.9 ms) | 41.3 ms (40.9 ms - 42.3 ms) | 177 ms (176 ms - 178 ms) | 0.246 |
| unrotated L=3 | 204 us (191 us - 22.6 ms) | 188 us (181 us - 193 us) | 517 us (513 us - 530 us) | 0.396 |
| unrotated L=5 | 765 us (763 us - 772 us) | 744 us (736 us - 955 us) | 3.41 ms (3.4 ms - 3.43 ms) | 0.225 |
| unrotated L=7 | 2.05 ms (2.03 ms - 3.17 ms) | 2.09 ms (2.04 ms - 2.17 ms) | 10.5 ms (10.5 ms - 10.5 ms) | 0.195 |
| unrotated L=9 | 4.49 ms (4.41 ms - 4.62 ms) | 4.94 ms (4.89 ms - 5.13 ms) | 23.8 ms (23.8 ms - 23.9 ms) | 0.189 |
| unrotated L=11 | 8.62 ms (8.6 ms - 8.76 ms) | 9.88 ms (9.74 ms - 10.3 ms) | 45.2 ms (45.1 ms - 45.8 ms) | 0.191 |
| unrotated L=13 | 14.8 ms (14.7 ms - 15 ms) | 17.4 ms (17.1 ms - 19.3 ms) | 77.1 ms (77 ms - 77.5 ms) | 0.192 |
| unrotated L=15 | 24.2 ms (24 ms - 24.7 ms) | 23.9 ms (23.7 ms - 24.5 ms) | 122 ms (122 ms - 123 ms) | 0.198 |
| unrotated L=17 | 41.5 ms (40.9 ms - 44 ms) | 40.2 ms (39.2 ms - 40.9 ms) | 180 ms (180 ms - 181 ms) | 0.23 |
| repetition L=3 | 61.4 us (58.2 us - 63 us) | 63.8 us (60.9 us - 67.1 us) | 28.4 us (27.2 us - 31.1 us) | 2.17 |
| repetition L=5 | 86 us (82.9 us - 89.3 us) | 83.2 us (82.1 us - 88.3 us) | 65.4 us (64.8 us - 67.8 us) | 1.31 |
| repetition L=9 | 180 us (176 us - 189 us) | 170 us (168 us - 365 us) | 189 us (187 us - 192 us) | 0.957 |
| repetition L=17 | 481 us (474 us - 588 us) | 464 us (461 us - 753 us) | 663 us (658 us - 811 us) | 0.726 |
| repetition L=33 | 1.6 ms (1.56 ms - 1.75 ms) | 1.61 ms (1.56 ms - 1.7 ms) | 2.43 ms (2.38 ms - 2.44 ms) | 0.66 |
| repetition L=65 | 6.31 ms (6.23 ms - 6.44 ms) | 6.79 ms (6.35 ms - 6.83 ms) | 9.44 ms (9.4 ms - 9.47 ms) | 0.669 |
| repetition L=101 | 17.5 ms (17.3 ms - 17.7 ms) | 17.2 ms (17.1 ms - 17.6 ms) | 22.6 ms (22.5 ms - 22.6 ms) | 0.775 |

#### decode

**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder build; Stim's graph is already decomposed. Predictions can differ on identical syndromes. See the same-decoder logical error rates above.

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 65.4 ns (24.7 ns - 123 ns) | 52.9 ns (52.8 ns - 55.4 ns) | 58.6 ns (58.5 ns - 59.1 ns) | 1.12 |
| rotated L=5 | 158 ns (148 ns - 214 ns) | 351 ns (350 ns - 353 ns) | 363 ns (362 ns - 364 ns) | 0.435 |
| rotated L=7 | 489 ns (488 ns - 495 ns) | 1.12 us (1.11 us - 1.12 us) | 1.13 us (1.13 us - 1.13 us) | 0.431 |
| rotated L=9 | 1.17 us (1.16 us - 1.17 us) | 2.59 us (2.59 us - 2.6 us) | 2.6 us (2.6 us - 2.61 us) | 0.448 |
| rotated L=11 | 2.35 us (2.35 us - 2.35 us) | 5 us (4.99 us - 5.01 us) | 5.11 us (5.1 us - 5.11 us) | 0.459 |
| rotated L=13 | 4.38 us (4.38 us - 4.39 us) | 8.72 us (8.71 us - 8.73 us) | 9.06 us (9.02 us - 9.08 us) | 0.484 |
| rotated L=15 | 7.64 us (7.64 us - 7.65 us) | 13.8 us (13.8 us - 13.8 us) | 13.8 us (13.8 us - 13.8 us) | 0.553 |
| rotated L=17 | 12.6 us (12.6 us - 12.6 us) | 20.6 us (20.6 us - 20.6 us) | 20.6 us (20.5 us - 20.6 us) | 0.612 |
| rotated L=21 | 30.6 us (30.6 us - 30.7 us) | 40.4 us (40.4 us - 40.5 us) | 39.5 us (39.3 us - 39.8 us) | 0.775 |
| unrotated L=3 | 73.1 ns (47.3 ns - 132 ns) | 95.9 ns (95.7 ns - 98 ns) | 96.4 ns (96.1 ns - 96.4 ns) | 0.758 |
| unrotated L=5 | 281 ns (281 ns - 281 ns) | 685 ns (684 ns - 688 ns) | 685 ns (684 ns - 686 ns) | 0.41 |
| unrotated L=7 | 994 ns (992 ns - 995 ns) | 2.21 us (2.2 us - 2.21 us) | 2.2 us (2.2 us - 2.2 us) | 0.452 |
| unrotated L=9 | 2.45 us (2.45 us - 2.45 us) | 5.21 us (5.2 us - 5.22 us) | 5.23 us (5.22 us - 5.24 us) | 0.469 |
| unrotated L=11 | 5.35 us (5.34 us - 5.35 us) | 10.2 us (10.1 us - 10.2 us) | 10.4 us (10.4 us - 10.4 us) | 0.515 |
| unrotated L=13 | 10.4 us (10.4 us - 10.4 us) | 17.4 us (17.4 us - 17.5 us) | 17.6 us (17.6 us - 17.6 us) | 0.589 |
| unrotated L=15 | 18.8 us (18.8 us - 18.9 us) | 27.3 us (27.3 us - 27.4 us) | 27.5 us (27.3 us - 27.5 us) | 0.686 |
| unrotated L=17 | 32.1 us (32.1 us - 32.2 us) | 40.7 us (40.7 us - 40.8 us) | 41.5 us (41.5 us - 41.7 us) | 0.772 |
| repetition L=3 | 28.1 ns (28 ns - 28.1 ns) | 21.2 ns (21.1 ns - 23.6 ns) | 23.2 ns (23.2 ns - 23.3 ns) | 1.21 |
| repetition L=5 | 48.9 ns (17.8 ns - 117 ns) | 39.8 ns (39.7 ns - 41.6 ns) | 43.5 ns (43.4 ns - 43.6 ns) | 1.12 |
| repetition L=9 | 50.1 ns (49.9 ns - 52.2 ns) | 116 ns (116 ns - 118 ns) | 122 ns (122 ns - 123 ns) | 0.41 |
| repetition L=17 | 168 ns (168 ns - 170 ns) | 392 ns (390 ns - 393 ns) | 401 ns (400 ns - 403 ns) | 0.42 |
| repetition L=33 | 605 ns (603 ns - 607 ns) | 1.5 us (1.5 us - 1.51 us) | 1.51 us (1.51 us - 1.52 us) | 0.399 |
| repetition L=65 | 2.48 us (2.48 us - 2.48 us) | 6.26 us (6.24 us - 6.3 us) | 6.66 us (6.64 us - 6.68 us) | 0.373 |
| repetition L=101 | 6.31 us (6.29 us - 15.8 us) | 15.8 us (15.8 us - 15.8 us) | 16 us (16 us - 16.1 us) | 0.394 |

#### First call in a warm process (compile or JIT included)

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 1.35 ms | 533 us | 13.9 ms | 24.1 ms | 1.09 ms | 14.9 us | 7.35 ms | 172 us |
| rotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 6.9 ms | 159 us |
| rotated L=3 | stim | 318 us | 632 us | 202 us | 15.7 us | 67.3 us | 24.3 us | 367 us | 270 us |
| rotated L=5 | sdim | 1.7 ms | 1.73 ms | 15.3 ms | 24.2 ms | 375 us | 15.7 us | 26.6 ms | 529 us |
| rotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.31 ms | 435 us |
| rotated L=5 | stim | 1.07 ms | 4.48 ms | 319 us | 30.9 us | 244 us | 129 us | 1.93 ms | 425 us |
| rotated L=7 | sdim | 2.77 ms | 4.66 ms | 16.4 ms | 1.76 ms | 630 us | 18.9 us | 8.45 ms | 1.12 ms |
| rotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 8.06 ms | 952 us |
| rotated L=7 | stim | 2.79 ms | 14.7 ms | 241 us | 53.7 us | 807 us | 503 us | 5.86 ms | 750 us |
| rotated L=9 | sdim | 4.31 ms | 9.62 ms | 19.7 ms | 3.07 ms | 1.12 ms | 24.3 us | 9.44 ms | 2.12 ms |
| rotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 9.97 ms | 1.62 ms |
| rotated L=9 | stim | 5.44 ms | 35.2 ms | 302 us | 85.6 us | 1.49 ms | 942 us | 12.7 ms | 1.46 ms |
| rotated L=11 | sdim | 6.04 ms | 17.4 ms | 21.4 ms | 4.7 ms | 1.94 ms | 30.2 us | 11.4 ms | 3.87 ms |
| rotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 12 ms | 2.95 ms |
| rotated L=11 | stim | 9.54 ms | 68.3 ms | 380 us | 144 us | 3.36 ms | 1.89 ms | 24 ms | 2.51 ms |
| rotated L=13 | sdim | 9.26 ms | 29.2 ms | 26.7 ms | 7.33 ms | 3.38 ms | 41.4 us | 14.4 ms | 6.34 ms |
| rotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 37.3 ms | 4.76 ms |
| rotated L=13 | stim | 15.4 ms | 121 ms | 504 us | 227 us | 4.83 ms | 3.14 ms | 40 ms | 4.46 ms |
| rotated L=15 | sdim | 13.6 ms | 43.9 ms | 31.9 ms | 12.5 ms | 5.13 ms | 59.6 us | 20.5 ms | 9.87 ms |
| rotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 21.7 ms | 7.27 ms |
| rotated L=15 | stim | 23.6 ms | 191 ms | 667 us | 338 us | 7.58 ms | 4.92 ms | 62.2 ms | 6.44 ms |
| rotated L=17 | sdim | 34.6 ms | 65.5 ms | 38.7 ms | 16.9 ms | 7.5 ms | 83.5 us | 25.1 ms | 14.3 ms |
| rotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 28.1 ms | 10.9 ms |
| rotated L=17 | stim | 34.4 ms | 288 ms | 832 us | 491 us | 11.3 ms | 7.16 ms | 92 ms | 9.44 ms |
| rotated L=21 | sdim | 34.3 ms | 121 ms | 105 ms | 32.2 ms | 16.8 ms | 116 us | 52.1 ms | 36.2 ms |
| rotated L=21 | sdim fast | not run | not run | not run | not run | not run | not run | 49.1 ms | 19.4 ms |
| rotated L=21 | stim | 64.9 ms | 580 ms | 1.29 ms | 978 us | 21.4 ms | 13.9 ms | 177 ms | 17.9 ms |
| unrotated L=3 | sdim | 1.41 ms | 709 us | 14.1 ms | 24.2 ms | 1.09 ms | 15.7 us | 7.55 ms | 280 us |
| unrotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 7.11 ms | 241 us |
| unrotated L=3 | stim | 404 us | 1.14 ms | 201 us | 17.8 us | 96.3 us | 40 us | 757 us | 294 us |
| unrotated L=5 | sdim | 2.01 ms | 2.96 ms | 16.6 ms | 25.3 ms | 647 us | 17.6 us | 8 ms | 744 us |
| unrotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.57 ms | 531 us |
| unrotated L=5 | stim | 2.05 ms | 8.52 ms | 224 us | 40.5 us | 420 us | 241 us | 3.74 ms | 559 us |
| unrotated L=7 | sdim | 4.03 ms | 8.25 ms | 19.4 ms | 2.64 ms | 973 us | 22 us | 9.09 ms | 1.97 ms |
| unrotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 9.26 ms | 1.36 ms |
| unrotated L=7 | stim | 4.38 ms | 28.4 ms | 293 us | 74.5 us | 1.24 ms | 776 us | 10.9 ms | 1.3 ms |
| unrotated L=9 | sdim | 5.92 ms | 18 ms | 22.7 ms | 4.86 ms | 1.98 ms | 29 us | 11.3 ms | 3.97 ms |
| unrotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 12 ms | 3.05 ms |
| unrotated L=9 | stim | 9.58 ms | 68.8 ms | 384 us | 143 us | 2.81 ms | 1.9 ms | 24.9 ms | 2.7 ms |
| unrotated L=11 | sdim | 9.98 ms | 33.2 ms | 30 ms | 8.45 ms | 3.85 ms | 45.6 us | 15.6 ms | 7.28 ms |
| unrotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 16.8 ms | 5.29 ms |
| unrotated L=11 | stim | 17 ms | 134 ms | 535 us | 268 us | 5.5 ms | 3.58 ms | 46.2 ms | 4.6 ms |
| unrotated L=13 | sdim | 32 ms | 55 ms | 36 ms | 16.1 ms | 6.27 ms | 68.8 us | 22 ms | 12.5 ms |
| unrotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 27 ms | 9.67 ms |
| unrotated L=13 | stim | 29 ms | 236 ms | 747 us | 420 us | 9.25 ms | 6.16 ms | 78.2 ms | 7.85 ms |
| unrotated L=15 | sdim | 40.5 ms | 84.3 ms | 48.1 ms | 24.6 ms | 10.6 ms | 87.4 us | 32 ms | 19.8 ms |
| unrotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 35.7 ms | 12.9 ms |
| unrotated L=15 | stim | 45.2 ms | 379 ms | 1.19 ms | 620 us | 14.5 ms | 9.58 ms | 122 ms | 12.7 ms |
| unrotated L=17 | sdim | 34.7 ms | 125 ms | 118 ms | 34.7 ms | 17.8 ms | 116 us | 53.2 ms | 34.4 ms |
| unrotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 50.3 ms | 19.5 ms |
| unrotated L=17 | stim | 65.3 ms | 570 ms | 1.3 ms | 990 us | 21.7 ms | 14.1 ms | 181 ms | 17.9 ms |
| repetition L=3 | sdim | 1.16 ms | 267 us | 13.3 ms | 23.5 ms | 142 us | 13.4 us | 7.18 ms | 84.9 us |
| repetition L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 6.79 ms | 99.4 us |
| repetition L=3 | stim | 146 us | 93.4 us | 205 us | 12.2 us | 41.8 us | 10.5 us | 116 us | 240 us |
| repetition L=5 | sdim | 1.31 ms | 397 us | 13.7 ms | 24.1 ms | 172 us | 14.6 us | 8.11 ms | 187 us |
| repetition L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 6.93 ms | 155 us |
| repetition L=5 | stim | 260 us | 246 us | 206 us | 15.6 us | 45.2 us | 14.4 us | 151 us | 260 us |
| repetition L=9 | sdim | 1.59 ms | 741 us | 14.4 ms | 25.2 ms | 414 us | 15.6 us | 7.54 ms | 362 us |
| repetition L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 6.96 ms | 306 us |
| repetition L=9 | stim | 641 us | 950 us | 208 us | 20.8 us | 68.7 us | 26.8 us | 280 us | 308 us |
| repetition L=17 | sdim | 2.42 ms | 2.27 ms | 15.1 ms | 1.19 ms | 391 us | 17.5 us | 7.66 ms | 679 us |
| repetition L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 7.25 ms | 570 us |
| repetition L=17 | stim | 1.82 ms | 4.13 ms | 231 us | 46.9 us | 143 us | 76.3 us | 749 us | 508 us |
| repetition L=33 | sdim | 5.34 ms | 7.93 ms | 17.2 ms | 2.93 ms | 991 us | 22.2 us | 8.54 ms | 2.02 ms |
| repetition L=33 | sdim fast | not run | not run | not run | not run | not run | not run | 8.56 ms | 1.74 ms |
| repetition L=33 | stim | 6.26 ms | 18.3 ms | 349 us | 111 us | 411 us | 264 us | 2.5 ms | 1.3 ms |
| repetition L=65 | sdim | 32.7 ms | 28.9 ms | 25.9 ms | 9.76 ms | 3.62 ms | 42.1 us | 13.1 ms | 7.6 ms |
| repetition L=65 | sdim fast | not run | not run | not run | not run | not run | not run | 14 ms | 7.35 ms |
| repetition L=65 | stim | 22.5 ms | 82.3 ms | 605 us | 378 us | 1.47 ms | 1.16 ms | 9.78 ms | 4.46 ms |
| repetition L=101 | sdim | 37.2 ms | 68.2 ms | 40.2 ms | 20.2 ms | 8.77 ms | 88.7 us | 27.3 ms | 28.2 ms |
| repetition L=101 | sdim fast | not run | not run | not run | not run | not run | not run | 25.6 ms | 16.6 ms |
| repetition L=101 | stim | 53.9 ms | 213 ms | 1.41 ms | 878 us | 3.49 ms | 2.53 ms | 23 ms | 11.2 ms |

#### Fitted exponents

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 2.71 (9 pts) | 2.85 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.23 (9 pts) | 3.55 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.36 (9 pts) | 2.20 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 2.65 (9 pts) | 2.08 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.00 (9 pts) | 3.37 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 2.96 (9 pts) | 2.22 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 2.94 (9 pts) | 3.29 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 3.25 (9 pts) | 3.35 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 2.91 (8 pts) | 3.03 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.43 (8 pts) | 3.60 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.66 (8 pts) | 2.41 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.00 (8 pts) | 2.14 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.12 (8 pts) | 3.45 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.07 (8 pts) | 2.11 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.05 (8 pts) | 3.35 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 3.56 (8 pts) | 3.48 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.69 (7 pts) | 1.79 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.90 (7 pts) | 2.37 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.23 (7 pts) | 1.23 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 1.52 (7 pts) | 1.60 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.66 (7 pts) | 1.65 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.92 (7 pts) | 1.78 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 1.64 (7 pts) | 1.92 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.57 (7 pts) | 1.90 (7 pts) |

#### Plots

![rotated per_shot](compare/results/stim_rotated_per_shot.png)
![rotated per_call](compare/results/stim_rotated_per_call.png)
![unrotated per_shot](compare/results/stim_unrotated_per_shot.png)
![unrotated per_call](compare/results/stim_unrotated_per_call.png)
![repetition per_shot](compare/results/stim_repetition_per_shot.png)
![repetition per_call](compare/results/stim_repetition_per_call.png)

### d > 2

stim simulates qubits only. At d > 2 its adapter reports the circuit itself (`build`) as "not supported", and every other step needs it. The sdim suite covers sdim at d > 2.

| circuit | step | stim | reason |
|---|---|---|---|
| rotated L=3 d=3 | build | not supported | stim simulates qubits only; this circuit has d = 3 |
| rotated L=3 d=5 | build | not supported | stim simulates qubits only; this circuit has d = 5 |
| rotated L=3 d=65537 | build | not supported | stim simulates qubits only; this circuit has d = 65537 |
| rotated L=3 d=2147483629 | build | not supported | stim simulates qubits only; this circuit has d = 2147483629 |

### sdim setup by input lifetime

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | dem | 533 us | 187 us (184 us - 195 us) | 103 us (99.7 us - 112 us) |
| rotated-L3-r3-d2-dep-p0.001 | frame_compile | 13.9 ms | 259 us (239 us - 277 us) | 139 us (122 us - 177 us) |
| rotated-L3-r3-d2-dep-p0.001 | dem_compile | 1.09 ms | 50.5 us (49.7 us - 54.2 us) | 39.8 us (37.5 us - 48 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | 7.35 ms | 129 us (125 us - 138 us) | 97.1 us (93.2 us - 100 us) |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 6.9 ms | 125 us (123 us - 136 us) | 95.3 us (92.6 us - 111 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem | 1.73 ms | 784 us (775 us - 806 us) | 489 us (484 us - 583 us) |
| rotated-L5-r5-d2-dep-p0.001 | frame_compile | 15.3 ms | 431 us (421 us - 442 us) | 162 us (144 us - 185 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem_compile | 375 us | 200 us (200 us - 204 us) | 133 us (131 us - 164 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile | 26.6 ms | 475 us (473 us - 481 us) | 366 us (359 us - 399 us) |
| rotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 7.31 ms | 473 us (469 us - 671 us) | 367 us (358 us - 379 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem | 4.66 ms | 2.09 ms (2.08 ms - 2.1 ms) | 1.38 ms (1.38 ms - 1.4 ms) |
| rotated-L7-r7-d2-dep-p0.001 | frame_compile | 16.4 ms | 1.45 ms (1.42 ms - 1.58 ms) | 196 us (186 us - 285 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem_compile | 630 us | 489 us (485 us - 737 us) | 328 us (325 us - 330 us) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile | 8.45 ms | 1.22 ms (1.2 ms - 1.37 ms) | 1.02 ms (1 ms - 1.06 ms) |
| rotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 8.06 ms | 1.19 ms (1.16 ms - 1.47 ms) | 1 ms (996 us - 1.01 ms) |
| rotated-L9-r9-d2-dep-p0.001 | dem | 9.62 ms | 4.67 ms (4.62 ms - 4.88 ms) | 3.04 ms (3.02 ms - 20.6 ms) |
| rotated-L9-r9-d2-dep-p0.001 | frame_compile | 19.7 ms | 2.12 ms (2.12 ms - 2.34 ms) | 259 us (239 us - 285 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.12 ms | 1.01 ms (987 us - 1.03 ms) | 660 us (659 us - 666 us) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile | 9.44 ms | 2.41 ms (2.4 ms - 2.42 ms) | 2.09 ms (2.07 ms - 2.11 ms) |
| rotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 9.97 ms | 2.51 ms (2.43 ms - 20.5 ms) | 2.11 ms (2.1 ms - 2.12 ms) |
| rotated-L11-r11-d2-dep-p0.001 | dem | 17.4 ms | 9.63 ms (9.58 ms - 10.4 ms) | 5.87 ms (5.6 ms - 6.37 ms) |
| rotated-L11-r11-d2-dep-p0.001 | frame_compile | 21.4 ms | 3.23 ms (3.23 ms - 3.3 ms) | 312 us (298 us - 346 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem_compile | 1.94 ms | 1.82 ms (1.8 ms - 1.84 ms) | 1.23 ms (1.23 ms - 1.24 ms) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile | 11.4 ms | 4.6 ms (4.54 ms - 4.7 ms) | 3.88 ms (3.85 ms - 3.92 ms) |
| rotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 12 ms | 4.9 ms (4.7 ms - 24.1 ms) | 4.59 ms (4.58 ms - 4.61 ms) |
| rotated-L13-r13-d2-dep-p0.001 | dem | 29.2 ms | 17.6 ms (17.5 ms - 18 ms) | 11.3 ms (11 ms - 13 ms) |
| rotated-L13-r13-d2-dep-p0.001 | frame_compile | 26.7 ms | 6.21 ms (5.99 ms - 6.94 ms) | 406 us (395 us - 450 us) |
| rotated-L13-r13-d2-dep-p0.001 | dem_compile | 3.38 ms | 3.13 ms (3.06 ms - 3.16 ms) | 2.08 ms (2.07 ms - 2.09 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile | 14.4 ms | 7.51 ms (7.47 ms - 7.58 ms) | 6.44 ms (6.42 ms - 6.56 ms) |
| rotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 37.3 ms | 8.5 ms (8.45 ms - 8.59 ms) | 7.6 ms (7.54 ms - 7.64 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem | 43.9 ms | 29.7 ms (29.2 ms - 30.9 ms) | 19.1 ms (19 ms - 21.3 ms) |
| rotated-L15-r15-d2-dep-p0.001 | frame_compile | 31.9 ms | 8.53 ms (8.3 ms - 9.17 ms) | 520 us (514 us - 576 us) |
| rotated-L15-r15-d2-dep-p0.001 | dem_compile | 5.13 ms | 4.99 ms (4.87 ms - 5.02 ms) | 3.33 ms (3.32 ms - 3.34 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile | 20.5 ms | 11.8 ms (11.7 ms - 12 ms) | 10.2 ms (10.1 ms - 10.6 ms) |
| rotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 21.7 ms | 15 ms (14.5 ms - 15.1 ms) | 13.3 ms (13.2 ms - 13.6 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem | 65.5 ms | 46.5 ms (46.3 ms - 47 ms) | 32.3 ms (32.1 ms - 35.1 ms) |
| rotated-L17-r17-d2-dep-p0.001 | frame_compile | 38.7 ms | 10.5 ms (10.2 ms - 47.7 ms) | 703 us (679 us - 750 us) |
| rotated-L17-r17-d2-dep-p0.001 | dem_compile | 7.5 ms | 7.63 ms (7.56 ms - 7.69 ms) | 5.26 ms (5.21 ms - 5.29 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile | 25.1 ms | 17.7 ms (17.6 ms - 18.8 ms) | 16.1 ms (15.7 ms - 16.3 ms) |
| rotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 28.1 ms | 21.6 ms (21.2 ms - 22 ms) | 19.3 ms (18.8 ms - 19.4 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem | 121 ms | 92.2 ms (91.5 ms - 92.9 ms) | 66.7 ms (66.4 ms - 71.2 ms) |
| rotated-L21-r21-d2-dep-p0.001 | frame_compile | 105 ms | 22.9 ms (22.7 ms - 26.9 ms) | 1.15 ms (1.13 ms - 1.3 ms) |
| rotated-L21-r21-d2-dep-p0.001 | dem_compile | 16.8 ms | 20 ms (19.4 ms - 20.5 ms) | 12.1 ms (12.1 ms - 12.2 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile | 52.1 ms | 43.6 ms (43 ms - 47.9 ms) | 37.2 ms (36.3 ms - 38.4 ms) |
| rotated-L21-r21-d2-dep-p0.001 | decoder_compile fast | 49.1 ms | 41.3 ms (40.9 ms - 42.3 ms) | 36 ms (35.7 ms - 37.9 ms) |
| unrotated-L3-r3-d2-dep-p0.001 | dem | 709 us | 269 us (262 us - 277 us) | 161 us (153 us - 217 us) |
| unrotated-L3-r3-d2-dep-p0.001 | frame_compile | 14.1 ms | 280 us (264 us - 297 us) | 134 us (129 us - 170 us) |
| unrotated-L3-r3-d2-dep-p0.001 | dem_compile | 1.09 ms | 88.4 us (85 us - 92.8 us) | 54.5 us (52.5 us - 62.6 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile | 7.55 ms | 204 us (191 us - 22.6 ms) | 134 us (132 us - 143 us) |
| unrotated-L3-r3-d2-dep-p0.001 | decoder_compile fast | 7.11 ms | 188 us (181 us - 193 us) | 131 us (129 us - 139 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem | 2.96 ms | 1.3 ms (1.29 ms - 1.33 ms) | 844 us (840 us - 985 us) |
| unrotated-L5-r5-d2-dep-p0.001 | frame_compile | 16.6 ms | 640 us (631 us - 651 us) | 175 us (163 us - 197 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem_compile | 647 us | 312 us (308 us - 653 us) | 205 us (204 us - 207 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile | 8 ms | 765 us (763 us - 772 us) | 631 us (626 us - 651 us) |
| unrotated-L5-r5-d2-dep-p0.001 | decoder_compile fast | 7.57 ms | 744 us (736 us - 955 us) | 613 us (605 us - 633 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem | 8.25 ms | 3.67 ms (3.65 ms - 3.82 ms) | 2.49 ms (2.48 ms - 2.93 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | frame_compile | 19.4 ms | 1.97 ms (1.95 ms - 1.99 ms) | 234 us (222 us - 260 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem_compile | 973 us | 851 us (841 us - 899 us) | 569 us (567 us - 575 us) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile | 9.09 ms | 2.05 ms (2.03 ms - 3.17 ms) | 1.79 ms (1.78 ms - 1.8 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | decoder_compile fast | 9.26 ms | 2.09 ms (2.04 ms - 2.17 ms) | 1.79 ms (1.79 ms - 1.82 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | dem | 18 ms | 9.75 ms (9.65 ms - 10.2 ms) | 5.91 ms (5.67 ms - 6.45 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | frame_compile | 22.7 ms | 3.34 ms (3.32 ms - 3.36 ms) | 311 us (293 us - 343 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.98 ms | 1.83 ms (1.8 ms - 1.84 ms) | 1.25 ms (1.24 ms - 1.26 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile | 11.3 ms | 4.49 ms (4.41 ms - 4.62 ms) | 3.85 ms (3.82 ms - 3.86 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | decoder_compile fast | 12 ms | 4.94 ms (4.89 ms - 5.13 ms) | 4.31 ms (4.29 ms - 4.32 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem | 33.2 ms | 20.7 ms (20.6 ms - 21 ms) | 13.3 ms (13.3 ms - 15.2 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | frame_compile | 30 ms | 7.13 ms (6.97 ms - 7.7 ms) | 433 us (419 us - 482 us) |
| unrotated-L11-r11-d2-dep-p0.001 | dem_compile | 3.85 ms | 3.63 ms (3.56 ms - 3.66 ms) | 2.4 ms (2.39 ms - 2.4 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile | 15.6 ms | 8.62 ms (8.6 ms - 8.76 ms) | 7.3 ms (7.25 ms - 7.32 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | decoder_compile fast | 16.8 ms | 9.88 ms (9.74 ms - 10.3 ms) | 9.11 ms (8.47 ms - 9.15 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem | 55 ms | 37.9 ms (37.5 ms - 38.4 ms) | 25.8 ms (25.8 ms - 28 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | frame_compile | 36 ms | 8.95 ms (8.88 ms - 11.5 ms) | 610 us (590 us - 657 us) |
| unrotated-L13-r13-d2-dep-p0.001 | dem_compile | 6.27 ms | 6.38 ms (6.26 ms - 6.53 ms) | 4.26 ms (4.24 ms - 4.3 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile | 22 ms | 14.8 ms (14.7 ms - 15 ms) | 13.3 ms (13.2 ms - 14.6 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | decoder_compile fast | 27 ms | 17.4 ms (17.1 ms - 19.3 ms) | 17.3 ms (17.2 ms - 17.6 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | dem | 84.3 ms | 61.6 ms (61.2 ms - 61.7 ms) | 43.3 ms (43.1 ms - 46.1 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | frame_compile | 48.1 ms | 15.1 ms (15 ms - 16.2 ms) | 846 us (835 us - 891 us) |
| unrotated-L15-r15-d2-dep-p0.001 | dem_compile | 10.6 ms | 11.4 ms (11.2 ms - 11.5 ms) | 7.6 ms (7.33 ms - 7.94 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile | 32 ms | 24.2 ms (24 ms - 24.7 ms) | 22 ms (21.7 ms - 22.3 ms) |
| unrotated-L15-r15-d2-dep-p0.001 | decoder_compile fast | 35.7 ms | 23.9 ms (23.7 ms - 24.5 ms) | 21 ms (20.7 ms - 21.9 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem | 125 ms | 95.4 ms (93.3 ms - 96.4 ms) | 70 ms (69.8 ms - 75.9 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | frame_compile | 118 ms | 29.8 ms (29.7 ms - 30.2 ms) | 1.15 ms (1.13 ms - 1.29 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | dem_compile | 17.8 ms | 20.7 ms (20.1 ms - 20.9 ms) | 12.3 ms (12.2 ms - 12.3 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile | 53.2 ms | 41.5 ms (40.9 ms - 44 ms) | 38.1 ms (37.3 ms - 39.5 ms) |
| unrotated-L17-r17-d2-dep-p0.001 | decoder_compile fast | 50.3 ms | 40.2 ms (39.2 ms - 40.9 ms) | 37.7 ms (37.2 ms - 37.9 ms) |
| repetition-L3-r3-d2-dep-p0.001 | dem | 267 us | 65.5 us (63.2 us - 72.8 us) | 27.2 us (24.1 us - 34 us) |
| repetition-L3-r3-d2-dep-p0.001 | frame_compile | 13.3 ms | 193 us (183 us - 207 us) | 86.3 us (79.6 us - 117 us) |
| repetition-L3-r3-d2-dep-p0.001 | dem_compile | 142 us | 28.6 us (27.8 us - 30 us) | 19.2 us (18.3 us - 20.3 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile | 7.18 ms | 61.4 us (58.2 us - 63 us) | 44.6 us (43.5 us - 53.2 us) |
| repetition-L3-r3-d2-dep-p0.001 | decoder_compile fast | 6.79 ms | 63.8 us (60.9 us - 67.1 us) | 45 us (43.4 us - 47.7 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem | 397 us | 126 us (123 us - 135 us) | 62.3 us (59.2 us - 70.9 us) |
| repetition-L5-r5-d2-dep-p0.001 | frame_compile | 13.7 ms | 241 us (228 us - 256 us) | 88.5 us (80.4 us - 118 us) |
| repetition-L5-r5-d2-dep-p0.001 | dem_compile | 172 us | 40.8 us (39.5 us - 45.8 us) | 29.3 us (27.6 us - 30.2 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile | 8.11 ms | 86 us (82.9 us - 89.3 us) | 68.3 us (66.4 us - 70.8 us) |
| repetition-L5-r5-d2-dep-p0.001 | decoder_compile fast | 6.93 ms | 83.2 us (82.1 us - 88.3 us) | 66.8 us (64.2 us - 68.5 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem | 741 us | 333 us (326 us - 341 us) | 191 us (186 us - 199 us) |
| repetition-L9-r9-d2-dep-p0.001 | frame_compile | 14.4 ms | 334 us (315 us - 338 us) | 97.6 us (92.5 us - 132 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem_compile | 414 us | 98.7 us (94.7 us - 101 us) | 60.1 us (58.6 us - 61.2 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile | 7.54 ms | 180 us (176 us - 189 us) | 136 us (131 us - 143 us) |
| repetition-L9-r9-d2-dep-p0.001 | decoder_compile fast | 6.96 ms | 170 us (168 us - 365 us) | 128 us (126 us - 133 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem | 2.27 ms | 1.06 ms (1.06 ms - 1.07 ms) | 676 us (669 us - 693 us) |
| repetition-L17-r17-d2-dep-p0.001 | frame_compile | 15.1 ms | 974 us (962 us - 976 us) | 123 us (116 us - 156 us) |
| repetition-L17-r17-d2-dep-p0.001 | dem_compile | 391 us | 260 us (253 us - 468 us) | 161 us (161 us - 162 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile | 7.66 ms | 481 us (474 us - 588 us) | 378 us (367 us - 390 us) |
| repetition-L17-r17-d2-dep-p0.001 | decoder_compile fast | 7.25 ms | 464 us (461 us - 753 us) | 365 us (363 us - 370 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem | 7.93 ms | 4.01 ms (4 ms - 4.02 ms) | 2.74 ms (2.72 ms - 3.09 ms) |
| repetition-L33-r33-d2-dep-p0.001 | frame_compile | 17.2 ms | 2.06 ms (2.04 ms - 2.38 ms) | 186 us (179 us - 223 us) |
| repetition-L33-r33-d2-dep-p0.001 | dem_compile | 991 us | 874 us (862 us - 881 us) | 577 us (574 us - 589 us) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile | 8.54 ms | 1.6 ms (1.56 ms - 1.75 ms) | 1.28 ms (1.27 ms - 1.29 ms) |
| repetition-L33-r33-d2-dep-p0.001 | decoder_compile fast | 8.56 ms | 1.61 ms (1.56 ms - 1.7 ms) | 1.3 ms (1.29 ms - 1.33 ms) |
| repetition-L65-r65-d2-dep-p0.001 | dem | 28.9 ms | 17.1 ms (16.9 ms - 17.9 ms) | 10.5 ms (10.5 ms - 12.3 ms) |
| repetition-L65-r65-d2-dep-p0.001 | frame_compile | 25.9 ms | 5.62 ms (5.57 ms - 6.12 ms) | 423 us (417 us - 465 us) |
| repetition-L65-r65-d2-dep-p0.001 | dem_compile | 3.62 ms | 3.3 ms (3.29 ms - 4.75 ms) | 2.16 ms (2.16 ms - 2.17 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile | 13.1 ms | 6.31 ms (6.23 ms - 6.44 ms) | 5.01 ms (5 ms - 5.02 ms) |
| repetition-L65-r65-d2-dep-p0.001 | decoder_compile fast | 14 ms | 6.79 ms (6.35 ms - 6.83 ms) | 5.55 ms (5.54 ms - 5.6 ms) |
| repetition-L101-r101-d2-dep-p0.001 | dem | 68.2 ms | 49.2 ms (48.3 ms - 49.8 ms) | 34.1 ms (34 ms - 37.3 ms) |
| repetition-L101-r101-d2-dep-p0.001 | frame_compile | 40.2 ms | 13.7 ms (13.2 ms - 17.2 ms) | 851 us (833 us - 919 us) |
| repetition-L101-r101-d2-dep-p0.001 | dem_compile | 8.77 ms | 8.57 ms (8.52 ms - 8.74 ms) | 5.4 ms (5.34 ms - 5.44 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile | 27.3 ms | 17.5 ms (17.3 ms - 17.7 ms) | 13.2 ms (13.1 ms - 13.2 ms) |
| repetition-L101-r101-d2-dep-p0.001 | decoder_compile fast | 25.6 ms | 17.2 ms (17.1 ms - 17.6 ms) | 14.9 ms (14.9 ms - 15 ms) |
<!-- END suite:stim -->

## xtim at d = 2: per-Pauli and biased channels, DEM lines, speed

<!-- BEGIN suite:xtim -->
Run 2026-12-15T05:44:28 to 2026-12-15T05:48:32: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 9e221039a226.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 9e221039a22694b96e86b458f6b8f1c6e0004927
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0, xtim_commit 112136dcacde

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). `xtim twirl` is xtim's twirl record sampler, which draws each noise channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler (`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `dep` is stim-style circuit noise (DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.

Verdicts: 48 agree (of 48 comparisons).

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

- `build`: xtim faster on 0 of 38 circuits, sdim on 38; sdim / xtim from 0.568 to 0.944.
- `dem`: xtim faster on 19 of 38 circuits, sdim on 19; sdim / xtim from 0.331 to 9.08.
- `frame_compile`: xtim faster on 4 of 38 circuits, sdim on 34; sdim / xtim from 0.0653 to 4.06.
- `frame_sample`: xtim faster on 37 of 38 circuits, sdim on 1; sdim / xtim from 0.95 to 5.61.
- `dem_compile`: xtim faster on 9 of 38 circuits, sdim on 29; sdim / xtim from 0.299 to 2.44.
- `dem_sample`: xtim faster on 36 of 38 circuits, sdim on 2; sdim / xtim from 0.506 to 5.62.


#### build


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 107 us (106 us - 117 us) | 116 us (112 us - 122 us) | 0.924 |
| biased | repetition L=9 | 429 us (414 us - 621 us) | 537 us (534 us - 1.01 ms) | 0.799 |
| biased | repetition L=27 | 2.64 ms (2.62 ms - 2.69 ms) | 3.45 ms (3.41 ms - 3.49 ms) | 0.765 |
| biased | repetition L=81 | 21.5 ms (21.2 ms - 34.6 ms) | 27.1 ms (27.1 ms - 27.2 ms) | 0.795 |
| biased | rotated L=3 | 213 us (207 us - 225 us) | 290 us (282 us - 341 us) | 0.733 |
| biased | rotated L=5 | 563 us (549 us - 783 us) | 867 us (851 us - 1.05 ms) | 0.649 |
| biased | rotated L=7 | 1.22 ms (1.22 ms - 1.24 ms) | 2.03 ms (2.03 ms - 2.06 ms) | 0.602 |
| biased | rotated L=9 | 2.46 ms (2.46 ms - 2.49 ms) | 4.18 ms (4.13 ms - 4.27 ms) | 0.589 |
| biased | rotated L=11 | 4.25 ms (4.24 ms - 4.26 ms) | 7.27 ms (7.26 ms - 7.31 ms) | 0.585 |
| biased | rotated L=13 | 7.06 ms (7.02 ms - 22.5 ms) | 11.9 ms (11.8 ms - 12 ms) | 0.593 |
| biased | rotated L=15 | 10.8 ms (10.6 ms - 11.1 ms) | 18.2 ms (18 ms - 21.4 ms) | 0.596 |
| biased | rotated L=17 | 16 ms (15.7 ms - 16.1 ms) | 26 ms (25.9 ms - 29.8 ms) | 0.617 |
| biased | rotated L=19 | 22 ms (21.9 ms - 36.4 ms) | 37.2 ms (37.1 ms - 37.5 ms) | 0.591 |
| biased | unrotated L=3 | 246 us (241 us - 260 us) | 345 us (339 us - 356 us) | 0.715 |
| biased | unrotated L=5 | 790 us (771 us - 997 us) | 1.3 ms (1.28 ms - 1.32 ms) | 0.607 |
| biased | unrotated L=7 | 2.04 ms (2.03 ms - 2.22 ms) | 3.42 ms (3.4 ms - 3.45 ms) | 0.596 |
| biased | unrotated L=9 | 4.15 ms (4.14 ms - 4.15 ms) | 7.21 ms (7.17 ms - 7.22 ms) | 0.575 |
| biased | unrotated L=11 | 7.65 ms (7.59 ms - 24.4 ms) | 13.3 ms (13.2 ms - 13.3 ms) | 0.576 |
| biased | unrotated L=13 | 13 ms (12.9 ms - 13 ms) | 21.7 ms (21.6 ms - 25.3 ms) | 0.598 |
| dep | repetition L=3 | 89 us (85.2 us - 94.3 us) | 94.3 us (89.7 us - 98.6 us) | 0.944 |
| dep | repetition L=9 | 370 us (364 us - 593 us) | 474 us (468 us - 961 us) | 0.782 |
| dep | repetition L=27 | 2.52 ms (2.51 ms - 2.6 ms) | 3.22 ms (3.21 ms - 3.26 ms) | 0.784 |
| dep | repetition L=81 | 20.9 ms (20.8 ms - 34.6 ms) | 26.5 ms (26.4 ms - 26.7 ms) | 0.792 |
| dep | rotated L=3 | 170 us (166 us - 184 us) | 239 us (226 us - 286 us) | 0.711 |
| dep | rotated L=5 | 495 us (490 us - 700 us) | 780 us (774 us - 782 us) | 0.634 |
| dep | rotated L=7 | 1.11 ms (1.11 ms - 1.33 ms) | 1.93 ms (1.91 ms - 1.95 ms) | 0.576 |
| dep | rotated L=9 | 2.37 ms (2.36 ms - 2.44 ms) | 4.02 ms (4.01 ms - 4.05 ms) | 0.59 |
| dep | rotated L=11 | 4.61 ms (4.12 ms - 4.72 ms) | 7.12 ms (7.11 ms - 7.22 ms) | 0.647 |
| dep | rotated L=13 | 6.94 ms (6.88 ms - 24.1 ms) | 12.1 ms (12.1 ms - 12.2 ms) | 0.574 |
| dep | rotated L=15 | 10.6 ms (10.4 ms - 10.9 ms) | 17.8 ms (17.6 ms - 21 ms) | 0.593 |
| dep | rotated L=17 | 16.1 ms (16 ms - 16.3 ms) | 26.1 ms (25.9 ms - 29.8 ms) | 0.619 |
| dep | rotated L=19 | 22 ms (22 ms - 35.9 ms) | 36.2 ms (36 ms - 36.5 ms) | 0.608 |
| dep | unrotated L=3 | 208 us (205 us - 412 us) | 299 us (294 us - 302 us) | 0.694 |
| dep | unrotated L=5 | 703 us (699 us - 727 us) | 1.2 ms (1.19 ms - 1.22 ms) | 0.585 |
| dep | unrotated L=7 | 1.96 ms (1.94 ms - 1.96 ms) | 3.39 ms (3.35 ms - 3.41 ms) | 0.579 |
| dep | unrotated L=9 | 4.14 ms (4.13 ms - 4.19 ms) | 7.01 ms (6.99 ms - 7.04 ms) | 0.59 |
| dep | unrotated L=11 | 7.49 ms (7.46 ms - 25.3 ms) | 13.2 ms (13.2 ms - 13.3 ms) | 0.568 |
| dep | unrotated L=13 | 12.9 ms (12.8 ms - 13.5 ms) | 21.6 ms (21.4 ms - 24.9 ms) | 0.595 |

#### dem


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 978 us (963 us - 1.05 ms) | 108 us (106 us - 122 us) | 9.08 |
| biased | repetition L=9 | 3.05 ms (3.02 ms - 3.05 ms) | 483 us (477 us - 631 us) | 6.3 |
| biased | repetition L=27 | 16.4 ms (16.4 ms - 16.5 ms) | 4.35 ms (4.17 ms - 4.43 ms) | 3.78 |
| biased | repetition L=81 | 130 ms (127 ms - 131 ms) | 36.1 ms (34.6 ms - 36.1 ms) | 3.6 |
| biased | rotated L=3 | 2.15 ms (2.13 ms - 2.21 ms) | 355 us (350 us - 375 us) | 6.04 |
| biased | rotated L=5 | 5.58 ms (5.55 ms - 5.64 ms) | 1.74 ms (1.72 ms - 1.79 ms) | 3.21 |
| biased | rotated L=7 | 12.6 ms (12.5 ms - 12.9 ms) | 4.12 ms (3.84 ms - 4.29 ms) | 3.05 |
| biased | rotated L=9 | 24.9 ms (24.3 ms - 25.3 ms) | 9.07 ms (8.59 ms - 9.63 ms) | 2.74 |
| biased | rotated L=11 | 44.4 ms (43.6 ms - 44.5 ms) | 18.5 ms (16.3 ms - 19.2 ms) | 2.4 |
| biased | rotated L=13 | 76.5 ms (75.1 ms - 78 ms) | 28.5 ms (27.6 ms - 29.5 ms) | 2.68 |
| biased | rotated L=15 | 117 ms (116 ms - 119 ms) | 47.4 ms (46.7 ms - 47.7 ms) | 2.46 |
| biased | rotated L=17 | 179 ms (176 ms - 181 ms) | 65.9 ms (64.2 ms - 67 ms) | 2.71 |
| biased | rotated L=19 | 254 ms (249 ms - 262 ms) | 99.3 ms (98.7 ms - 101 ms) | 2.55 |
| biased | unrotated L=3 | 2.48 ms (2.46 ms - 2.52 ms) | 494 us (476 us - 537 us) | 5.03 |
| biased | unrotated L=5 | 8.05 ms (8.05 ms - 8.09 ms) | 2.79 ms (2.64 ms - 2.86 ms) | 2.89 |
| biased | unrotated L=7 | 20.2 ms (20.1 ms - 20.5 ms) | 7.67 ms (7.66 ms - 7.99 ms) | 2.63 |
| biased | unrotated L=9 | 43.3 ms (42.9 ms - 44.6 ms) | 16.9 ms (16.6 ms - 18.5 ms) | 2.56 |
| biased | unrotated L=11 | 84 ms (82.1 ms - 84.7 ms) | 32 ms (30.9 ms - 32.9 ms) | 2.62 |
| biased | unrotated L=13 | 145 ms (141 ms - 147 ms) | 56.7 ms (56.4 ms - 57.1 ms) | 2.55 |
| dep | repetition L=3 | 65.5 us (63.5 us - 76.5 us) | 115 us (107 us - 380 us) | 0.569 |
| dep | repetition L=9 | 332 us (329 us - 338 us) | 494 us (486 us - 519 us) | 0.672 |
| dep | repetition L=27 | 2.62 ms (2.6 ms - 2.75 ms) | 4.32 ms (4.23 ms - 4.46 ms) | 0.606 |
| dep | repetition L=81 | 29.2 ms (29 ms - 30.1 ms) | 37.1 ms (35.9 ms - 37.3 ms) | 0.786 |
| dep | rotated L=3 | 190 us (182 us - 196 us) | 428 us (407 us - 681 us) | 0.444 |
| dep | rotated L=5 | 773 us (761 us - 786 us) | 2.1 ms (2.09 ms - 2.14 ms) | 0.368 |
| dep | rotated L=7 | 2.08 ms (2.07 ms - 2.08 ms) | 5.67 ms (5.64 ms - 5.7 ms) | 0.366 |
| dep | rotated L=9 | 4.65 ms (4.61 ms - 4.86 ms) | 12.9 ms (12.2 ms - 13 ms) | 0.362 |
| dep | rotated L=11 | 9.99 ms (9.75 ms - 10.3 ms) | 25.4 ms (24.4 ms - 25.7 ms) | 0.394 |
| dep | rotated L=13 | 17.6 ms (17.3 ms - 17.8 ms) | 42.5 ms (42 ms - 43.5 ms) | 0.415 |
| dep | rotated L=15 | 29.8 ms (29.2 ms - 30.5 ms) | 65.5 ms (62.2 ms - 66.6 ms) | 0.455 |
| dep | rotated L=17 | 45.8 ms (45.5 ms - 46.1 ms) | 95.6 ms (90.9 ms - 96 ms) | 0.479 |
| dep | rotated L=19 | 66.2 ms (65.7 ms - 66.6 ms) | 139 ms (135 ms - 140 ms) | 0.477 |
| dep | unrotated L=3 | 269 us (261 us - 330 us) | 592 us (570 us - 852 us) | 0.454 |
| dep | unrotated L=5 | 1.28 ms (1.27 ms - 1.32 ms) | 3.87 ms (3.37 ms - 3.89 ms) | 0.331 |
| dep | unrotated L=7 | 3.72 ms (3.69 ms - 3.83 ms) | 10.7 ms (10.4 ms - 10.9 ms) | 0.348 |
| dep | unrotated L=9 | 9.73 ms (9.68 ms - 10.2 ms) | 25.4 ms (25.1 ms - 25.7 ms) | 0.383 |
| dep | unrotated L=11 | 19.8 ms (19.8 ms - 20.2 ms) | 46.4 ms (45.7 ms - 46.5 ms) | 0.427 |
| dep | unrotated L=13 | 37.9 ms (37.5 ms - 38.6 ms) | 82.8 ms (81.8 ms - 83.2 ms) | 0.457 |

#### frame_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 824 us (777 us - 908 us) | 203 us (191 us - 219 us) | 4.06 |
| biased | repetition L=9 | 1.47 ms (1.45 ms - 1.49 ms) | 812 us (771 us - 869 us) | 1.81 |
| biased | repetition L=27 | 3.71 ms (3.27 ms - 3.98 ms) | 6 ms (5.98 ms - 6.02 ms) | 0.618 |
| biased | repetition L=81 | 25.3 ms (24.5 ms - 26.3 ms) | 64.3 ms (64.1 ms - 65.9 ms) | 0.394 |
| biased | rotated L=3 | 1.11 ms (1.02 ms - 1.5 ms) | 578 us (560 us - 622 us) | 1.92 |
| biased | rotated L=5 | 1.95 ms (1.92 ms - 1.98 ms) | 2.03 ms (2.02 ms - 2.05 ms) | 0.959 |
| biased | rotated L=7 | 2.97 ms (2.72 ms - 3.21 ms) | 5.38 ms (5.35 ms - 5.55 ms) | 0.553 |
| biased | rotated L=9 | 4.8 ms (4.26 ms - 5.73 ms) | 11.9 ms (11.9 ms - 12.4 ms) | 0.403 |
| biased | rotated L=11 | 9.13 ms (7.73 ms - 9.41 ms) | 23 ms (23 ms - 25.2 ms) | 0.396 |
| biased | rotated L=13 | 14.9 ms (13.9 ms - 15.4 ms) | 37.9 ms (37.9 ms - 38.2 ms) | 0.392 |
| biased | rotated L=15 | 15.7 ms (14.2 ms - 26.2 ms) | 62.7 ms (62.3 ms - 64.7 ms) | 0.25 |
| biased | rotated L=17 | 31.7 ms (26.2 ms - 33.6 ms) | 101 ms (100 ms - 101 ms) | 0.314 |
| biased | rotated L=19 | 43.6 ms (32.9 ms - 48 ms) | 154 ms (154 ms - 155 ms) | 0.283 |
| biased | unrotated L=3 | 1.19 ms (1.11 ms - 1.6 ms) | 778 us (774 us - 863 us) | 1.54 |
| biased | unrotated L=5 | 2.59 ms (2.41 ms - 3 ms) | 3.62 ms (3.58 ms - 3.88 ms) | 0.714 |
| biased | unrotated L=7 | 4.97 ms (3.92 ms - 5.14 ms) | 9.71 ms (9.63 ms - 9.75 ms) | 0.512 |
| biased | unrotated L=9 | 9.79 ms (8.39 ms - 11.3 ms) | 22.8 ms (22.7 ms - 23 ms) | 0.43 |
| biased | unrotated L=11 | 19 ms (17.1 ms - 20.2 ms) | 43.7 ms (43.5 ms - 43.8 ms) | 0.435 |
| biased | unrotated L=13 | 28.9 ms (27.7 ms - 32.5 ms) | 81.8 ms (81.5 ms - 82 ms) | 0.353 |
| dep | repetition L=3 | 194 us (181 us - 205 us) | 218 us (211 us - 246 us) | 0.889 |
| dep | repetition L=9 | 327 us (318 us - 357 us) | 1.11 ms (1.05 ms - 1.13 ms) | 0.295 |
| dep | repetition L=27 | 1.56 ms (1.54 ms - 1.59 ms) | 8.69 ms (8.64 ms - 9.15 ms) | 0.18 |
| dep | repetition L=81 | 8.8 ms (8.39 ms - 9.5 ms) | 106 ms (105 ms - 106 ms) | 0.0833 |
| dep | rotated L=3 | 267 us (242 us - 269 us) | 751 us (740 us - 778 us) | 0.355 |
| dep | rotated L=5 | 435 us (416 us - 444 us) | 2.93 ms (2.87 ms - 2.96 ms) | 0.148 |
| dep | rotated L=7 | 1.43 ms (1.41 ms - 1.58 ms) | 7.83 ms (7.78 ms - 7.92 ms) | 0.182 |
| dep | rotated L=9 | 2.15 ms (2.14 ms - 2.4 ms) | 18.1 ms (17.9 ms - 19.5 ms) | 0.119 |
| dep | rotated L=11 | 3.26 ms (3.25 ms - 3.29 ms) | 36.6 ms (36.5 ms - 36.7 ms) | 0.0891 |
| dep | rotated L=13 | 6.13 ms (6.07 ms - 6.87 ms) | 59.5 ms (58.1 ms - 63.2 ms) | 0.103 |
| dep | rotated L=15 | 8.48 ms (8.26 ms - 9.07 ms) | 98.2 ms (98.1 ms - 98.9 ms) | 0.0863 |
| dep | rotated L=17 | 10.4 ms (10.3 ms - 45.2 ms) | 160 ms (159 ms - 160 ms) | 0.0653 |
| dep | rotated L=19 | 18.1 ms (17.7 ms - 19.6 ms) | 241 ms (241 ms - 242 ms) | 0.0752 |
| dep | unrotated L=3 | 285 us (265 us - 293 us) | 1.04 ms (1.03 ms - 1.14 ms) | 0.274 |
| dep | unrotated L=5 | 643 us (629 us - 648 us) | 4.86 ms (4.85 ms - 5.08 ms) | 0.132 |
| dep | unrotated L=7 | 1.97 ms (1.95 ms - 2.02 ms) | 14.3 ms (14.1 ms - 15.4 ms) | 0.137 |
| dep | unrotated L=9 | 3.38 ms (3.36 ms - 3.4 ms) | 36.1 ms (36.1 ms - 36.5 ms) | 0.0935 |
| dep | unrotated L=11 | 7.11 ms (7.08 ms - 7.41 ms) | 67.4 ms (66.7 ms - 72.2 ms) | 0.106 |
| dep | unrotated L=13 | 9.14 ms (9.01 ms - 11.7 ms) | 130 ms (130 ms - 130 ms) | 0.0703 |

#### frame_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 15.1 ns (15.1 ns - 16.6 ns) | 15.1 ns (15.1 ns - 15.2 ns) | 24.3 ns | 1 |
| biased | repetition L=9 | 39.7 ns (39.6 ns - 39.8 ns) | 20.5 ns (20.5 ns - 21.9 ns) | 33 ns | 1.94 |
| biased | repetition L=27 | 235 ns (234 ns - 235 ns) | 62.9 ns (62.8 ns - 68.1 ns) | 164 ns | 3.73 |
| biased | repetition L=81 | 2.38 us (2.38 us - 2.39 us) | 424 ns (423 ns - 487 ns) | 1.29 us | 5.61 |
| biased | rotated L=3 | 32.5 ns (32.4 ns - 35 ns) | 21.1 ns (21.1 ns - 22.3 ns) | 30.9 ns | 1.54 |
| biased | rotated L=5 | 84.9 ns (84.7 ns - 85.5 ns) | 51.9 ns (51.7 ns - 53.6 ns) | 67 ns | 1.63 |
| biased | rotated L=7 | 196 ns (196 ns - 197 ns) | 123 ns (122 ns - 126 ns) | 149 ns | 1.6 |
| biased | rotated L=9 | 419 ns (418 ns - 420 ns) | 256 ns (255 ns - 260 ns) | 352 ns | 1.64 |
| biased | rotated L=11 | 771 ns (770 ns - 778 ns) | 469 ns (468 ns - 479 ns) | 657 ns | 1.64 |
| biased | rotated L=13 | 1.33 us (1.33 us - 1.34 us) | 772 ns (770 ns - 793 ns) | 1.07 us | 1.73 |
| biased | rotated L=15 | 2.01 us (2.01 us - 2.02 us) | 1.22 us (1.22 us - 1.26 us) | 1.68 us | 1.64 |
| biased | rotated L=17 | 3.27 us (3.24 us - 3.28 us) | 1.78 us (1.78 us - 1.83 us) | 2.43 us | 1.84 |
| biased | rotated L=19 | 4.57 us (4.53 us - 4.58 us) | 2.62 us (2.61 us - 2.69 us) | 3.53 us | 1.74 |
| biased | unrotated L=3 | 29.8 ns (29.7 ns - 30 ns) | 25.5 ns (25.5 ns - 27.3 ns) | 37.5 ns | 1.17 |
| biased | unrotated L=5 | 122 ns (121 ns - 122 ns) | 77.7 ns (77.6 ns - 80.3 ns) | 96.6 ns | 1.57 |
| biased | unrotated L=7 | 347 ns (346 ns - 348 ns) | 215 ns (214 ns - 219 ns) | 308 ns | 1.61 |
| biased | unrotated L=9 | 806 ns (804 ns - 810 ns) | 469 ns (467 ns - 476 ns) | 644 ns | 1.72 |
| biased | unrotated L=11 | 1.48 us (1.48 us - 1.49 us) | 868 ns (868 ns - 892 ns) | 1.21 us | 1.71 |
| biased | unrotated L=13 | 2.65 us (2.65 us - 2.66 us) | 1.47 us (1.46 us - 1.49 us) | 2.01 us | 1.81 |
| dep | repetition L=3 | 14.8 ns (14.7 ns - 16 ns) | 15.6 ns (15.5 ns - 15.8 ns) | 24.8 ns | 0.95 |
| dep | repetition L=9 | 35.6 ns (35.6 ns - 35.9 ns) | 24.7 ns (24.7 ns - 26.6 ns) | 37.3 ns | 1.44 |
| dep | repetition L=27 | 194 ns (194 ns - 195 ns) | 99.1 ns (99.1 ns - 106 ns) | 199 ns | 1.96 |
| dep | repetition L=81 | 1.87 us (1.86 us - 1.9 us) | 784 ns (780 ns - 848 ns) | 1.65 us | 2.38 |
| dep | rotated L=3 | 29.7 ns (29.7 ns - 32.3 ns) | 18.9 ns (18.9 ns - 20.2 ns) | 28.8 ns | 1.57 |
| dep | rotated L=5 | 70.7 ns (70.5 ns - 71.6 ns) | 40.5 ns (40.4 ns - 42.2 ns) | 55.2 ns | 1.75 |
| dep | rotated L=7 | 153 ns (152 ns - 153 ns) | 90.2 ns (90 ns - 93.8 ns) | 116 ns | 1.69 |
| dep | rotated L=9 | 331 ns (330 ns - 333 ns) | 187 ns (186 ns - 193 ns) | 283 ns | 1.77 |
| dep | rotated L=11 | 589 ns (589 ns - 593 ns) | 349 ns (348 ns - 362 ns) | 538 ns | 1.69 |
| dep | rotated L=13 | 1.01 us (1.01 us - 1.03 us) | 574 ns (573 ns - 598 ns) | 876 ns | 1.76 |
| dep | rotated L=15 | 1.52 us (1.52 us - 1.54 us) | 887 ns (885 ns - 917 ns) | 1.34 us | 1.72 |
| dep | rotated L=17 | 2.39 us (2.38 us - 2.42 us) | 1.31 us (1.3 us - 1.38 us) | 1.96 us | 1.82 |
| dep | rotated L=19 | 3.25 us (3.24 us - 3.28 us) | 1.88 us (1.87 us - 2 us) | 2.77 us | 1.73 |
| dep | unrotated L=3 | 25.7 ns (25.6 ns - 26 ns) | 21.5 ns (21.4 ns - 22.8 ns) | 33.5 ns | 1.2 |
| dep | unrotated L=5 | 99.7 ns (99.6 ns - 100 ns) | 58.3 ns (58.3 ns - 60.5 ns) | 77.2 ns | 1.71 |
| dep | unrotated L=7 | 271 ns (270 ns - 272 ns) | 158 ns (158 ns - 164 ns) | 254 ns | 1.72 |
| dep | unrotated L=9 | 616 ns (614 ns - 617 ns) | 354 ns (351 ns - 363 ns) | 542 ns | 1.74 |
| dep | unrotated L=11 | 1.11 us (1.11 us - 1.11 us) | 641 ns (639 ns - 669 ns) | 980 ns | 1.74 |
| dep | unrotated L=13 | 1.99 us (1.98 us - 2.02 us) | 1.07 us (1.07 us - 1.11 us) | 1.62 us | 1.86 |

#### dem_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 34.9 us (33.8 us - 108 us) | 14.3 us (13.4 us - 18 us) | 2.44 |
| biased | repetition L=9 | 91.2 us (90.7 us - 92.6 us) | 52.6 us (49.9 us - 58.1 us) | 1.74 |
| biased | repetition L=27 | 428 us (422 us - 640 us) | 408 us (402 us - 424 us) | 1.05 |
| biased | repetition L=81 | 3.64 ms (3.54 ms - 3.7 ms) | 3.9 ms (3.89 ms - 3.92 ms) | 0.933 |
| biased | rotated L=3 | 76.4 us (76 us - 77.6 us) | 63.7 us (54.7 us - 69.4 us) | 1.2 |
| biased | rotated L=5 | 256 us (255 us - 259 us) | 317 us (309 us - 446 us) | 0.807 |
| biased | rotated L=7 | 685 us (668 us - 691 us) | 875 us (872 us - 888 us) | 0.783 |
| biased | rotated L=9 | 1.42 ms (1.4 ms - 1.44 ms) | 1.91 ms (1.9 ms - 1.92 ms) | 0.742 |
| biased | rotated L=11 | 2.71 ms (2.61 ms - 2.77 ms) | 3.55 ms (3.54 ms - 3.57 ms) | 0.764 |
| biased | rotated L=13 | 4.51 ms (4.47 ms - 4.6 ms) | 5.96 ms (5.94 ms - 5.97 ms) | 0.757 |
| biased | rotated L=15 | 7.69 ms (7.43 ms - 7.73 ms) | 9.15 ms (9.14 ms - 9.17 ms) | 0.841 |
| biased | rotated L=17 | 11.5 ms (11.3 ms - 12 ms) | 13.5 ms (13.5 ms - 13.7 ms) | 0.854 |
| biased | rotated L=19 | 17.3 ms (17.1 ms - 17.4 ms) | 20.6 ms (20.5 ms - 20.9 ms) | 0.838 |
| biased | unrotated L=3 | 101 us (100 us - 102 us) | 90.8 us (83.9 us - 211 us) | 1.11 |
| biased | unrotated L=5 | 436 us (433 us - 930 us) | 539 us (528 us - 680 us) | 0.808 |
| biased | unrotated L=7 | 1.17 ms (1.15 ms - 1.19 ms) | 1.59 ms (1.57 ms - 1.88 ms) | 0.735 |
| biased | unrotated L=9 | 2.59 ms (2.56 ms - 2.64 ms) | 3.51 ms (3.5 ms - 3.52 ms) | 0.738 |
| biased | unrotated L=11 | 5.09 ms (5.07 ms - 5.12 ms) | 6.73 ms (6.72 ms - 6.74 ms) | 0.757 |
| biased | unrotated L=13 | 9.25 ms (9.11 ms - 81.5 ms) | 11.8 ms (11.2 ms - 12.3 ms) | 0.785 |
| dep | repetition L=3 | 29.3 us (27.8 us - 30.6 us) | 14.7 us (13.9 us - 18.5 us) | 1.99 |
| dep | repetition L=9 | 93.9 us (91.1 us - 94.5 us) | 52.3 us (49.7 us - 57.6 us) | 1.8 |
| dep | repetition L=27 | 603 us (597 us - 613 us) | 446 us (434 us - 634 us) | 1.35 |
| dep | repetition L=81 | 5.26 ms (5.23 ms - 5.37 ms) | 3.84 ms (3.81 ms - 3.87 ms) | 1.37 |
| dep | rotated L=3 | 49.7 us (48.1 us - 54.3 us) | 85.3 us (77.1 us - 94 us) | 0.583 |
| dep | rotated L=5 | 203 us (200 us - 216 us) | 463 us (461 us - 488 us) | 0.439 |
| dep | rotated L=7 | 492 us (489 us - 741 us) | 1.43 ms (1.42 ms - 1.45 ms) | 0.344 |
| dep | rotated L=9 | 999 us (990 us - 1 ms) | 3.21 ms (3.2 ms - 3.29 ms) | 0.311 |
| dep | rotated L=11 | 1.9 ms (1.85 ms - 2.21 ms) | 6.11 ms (6.1 ms - 6.11 ms) | 0.311 |
| dep | rotated L=13 | 3.15 ms (3.11 ms - 3.23 ms) | 10.2 ms (10.2 ms - 10.3 ms) | 0.308 |
| dep | rotated L=15 | 4.88 ms (4.85 ms - 4.98 ms) | 16.1 ms (16 ms - 16.3 ms) | 0.304 |
| dep | rotated L=17 | 7.75 ms (7.64 ms - 7.78 ms) | 24.1 ms (23.9 ms - 24.3 ms) | 0.321 |
| dep | rotated L=19 | 12.4 ms (12.1 ms - 12.7 ms) | 37.3 ms (37.2 ms - 37.4 ms) | 0.331 |
| dep | unrotated L=3 | 88.4 us (86.9 us - 95.2 us) | 140 us (132 us - 254 us) | 0.632 |
| dep | unrotated L=5 | 316 us (311 us - 655 us) | 844 us (835 us - 855 us) | 0.374 |
| dep | unrotated L=7 | 844 us (836 us - 850 us) | 2.83 ms (2.81 ms - 2.87 ms) | 0.299 |
| dep | unrotated L=9 | 1.94 ms (1.89 ms - 1.96 ms) | 6.07 ms (6.07 ms - 6.13 ms) | 0.32 |
| dep | unrotated L=11 | 3.54 ms (3.48 ms - 3.6 ms) | 11.7 ms (11.7 ms - 11.7 ms) | 0.304 |
| dep | unrotated L=13 | 6.3 ms (6.28 ms - 6.38 ms) | 20 ms (19.9 ms - 20 ms) | 0.315 |

#### dem_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 2.59 ns (2.58 ns - 2.73 ns) | 5.12 ns (5.11 ns - 5.13 ns) | 14.4 ns | 0.506 |
| biased | repetition L=9 | 16.9 ns (16.9 ns - 16.9 ns) | 6.52 ns (6.51 ns - 6.59 ns) | 19 ns | 2.59 |
| biased | repetition L=27 | 156 ns (155 ns - 156 ns) | 31.9 ns (31.7 ns - 32 ns) | 133 ns | 4.87 |
| biased | repetition L=81 | 1.24 us (1.23 us - 1.25 us) | 292 ns (290 ns - 300 ns) | 1.15 us | 4.25 |
| biased | rotated L=3 | 24.3 ns (24.2 ns - 24.4 ns) | 6.88 ns (6.86 ns - 6.88 ns) | 16.7 ns | 3.53 |
| biased | rotated L=5 | 103 ns (103 ns - 103 ns) | 20.3 ns (20.3 ns - 20.3 ns) | 35.4 ns | 5.06 |
| biased | rotated L=7 | 279 ns (279 ns - 279 ns) | 53.5 ns (53.4 ns - 53.7 ns) | 79.2 ns | 5.22 |
| biased | rotated L=9 | 595 ns (594 ns - 598 ns) | 112 ns (112 ns - 113 ns) | 208 ns | 5.31 |
| biased | rotated L=11 | 1.02 us (1.02 us - 1.02 us) | 206 ns (206 ns - 208 ns) | 394 ns | 4.95 |
| biased | rotated L=13 | 1.71 us (1.7 us - 1.71 us) | 356 ns (355 ns - 359 ns) | 658 ns | 4.79 |
| biased | rotated L=15 | 2.27 us (2.26 us - 2.28 us) | 570 ns (570 ns - 571 ns) | 1.02 us | 3.97 |
| biased | rotated L=17 | 2.97 us (2.96 us - 2.99 us) | 870 ns (867 ns - 873 ns) | 1.52 us | 3.41 |
| biased | rotated L=19 | 3.92 us (3.88 us - 3.93 us) | 1.21 us (1.2 us - 1.21 us) | 2.12 us | 3.25 |
| biased | unrotated L=3 | 39.6 ns (39.6 ns - 40.2 ns) | 8.49 ns (8.47 ns - 8.54 ns) | 20.5 ns | 4.67 |
| biased | unrotated L=5 | 181 ns (181 ns - 182 ns) | 33.5 ns (33.5 ns - 33.6 ns) | 52.4 ns | 5.41 |
| biased | unrotated L=7 | 517 ns (516 ns - 520 ns) | 92 ns (91.8 ns - 92.1 ns) | 184 ns | 5.62 |
| biased | unrotated L=9 | 1.15 us (1.14 us - 1.15 us) | 205 ns (204 ns - 206 ns) | 380 ns | 5.59 |
| biased | unrotated L=11 | 1.9 us (1.9 us - 1.91 us) | 399 ns (399 ns - 401 ns) | 738 ns | 4.75 |
| biased | unrotated L=13 | 2.6 us (2.59 us - 2.6 us) | 710 ns (708 ns - 712 ns) | 1.25 us | 3.66 |
| dep | repetition L=3 | 3.06 ns (3.06 ns - 3.08 ns) | 5.34 ns (5.33 ns - 5.34 ns) | 14.6 ns | 0.573 |
| dep | repetition L=9 | 25.4 ns (25.3 ns - 25.7 ns) | 8.39 ns (8.39 ns - 8.4 ns) | 20.9 ns | 3.02 |
| dep | repetition L=27 | 190 ns (189 ns - 191 ns) | 49.5 ns (49.3 ns - 49.6 ns) | 150 ns | 3.84 |
| dep | repetition L=81 | 1.64 us (1.62 us - 1.65 us) | 470 ns (462 ns - 493 ns) | 1.33 us | 3.48 |
| dep | rotated L=3 | 9.49 ns (9.45 ns - 9.53 ns) | 6.73 ns (6.72 ns - 6.93 ns) | 16.6 ns | 1.41 |
| dep | rotated L=5 | 52.9 ns (52.8 ns - 53 ns) | 17.4 ns (17.4 ns - 17.7 ns) | 32 ns | 3.04 |
| dep | rotated L=7 | 133 ns (132 ns - 133 ns) | 42.4 ns (42.4 ns - 42.5 ns) | 68.2 ns | 3.13 |
| dep | rotated L=9 | 259 ns (259 ns - 262 ns) | 94.6 ns (94.5 ns - 94.9 ns) | 191 ns | 2.74 |
| dep | rotated L=11 | 483 ns (481 ns - 488 ns) | 180 ns (180 ns - 181 ns) | 367 ns | 2.69 |
| dep | rotated L=13 | 789 ns (785 ns - 790 ns) | 307 ns (306 ns - 310 ns) | 608 ns | 2.57 |
| dep | rotated L=15 | 1.19 us (1.18 us - 1.2 us) | 483 ns (483 ns - 487 ns) | 932 ns | 2.46 |
| dep | rotated L=17 | 1.75 us (1.75 us - 1.76 us) | 704 ns (703 ns - 707 ns) | 1.35 us | 2.49 |
| dep | rotated L=19 | 2.43 us (2.42 us - 2.45 us) | 994 ns (993 ns - 1 us) | 1.88 us | 2.45 |
| dep | unrotated L=3 | 15.2 ns (15.1 ns - 15.2 ns) | 8.06 ns (8.06 ns - 8.08 ns) | 20 ns | 1.88 |
| dep | unrotated L=5 | 76.1 ns (75.9 ns - 76.1 ns) | 27.6 ns (27.6 ns - 27.7 ns) | 46.7 ns | 2.75 |
| dep | unrotated L=7 | 206 ns (205 ns - 206 ns) | 78.3 ns (78.1 ns - 78.4 ns) | 171 ns | 2.63 |
| dep | unrotated L=9 | 449 ns (447 ns - 457 ns) | 178 ns (178 ns - 179 ns) | 366 ns | 2.52 |
| dep | unrotated L=11 | 831 ns (831 ns - 833 ns) | 342 ns (340 ns - 354 ns) | 680 ns | 2.43 |
| dep | unrotated L=13 | 1.36 us (1.36 us - 1.37 us) | 581 ns (579 ns - 584 ns) | 1.13 us | 2.35 |

#### First calls in a warm process

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.



frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 74.8 ms | 2.56 ms | 29.2 |
| biased | repetition L=9 | 74.6 ms | 3.38 ms | 22.1 |
| biased | repetition L=27 | 58.7 ms | 10.7 ms | 5.46 |
| biased | repetition L=81 | 79 ms | 80.3 ms | 0.985 |
| biased | rotated L=3 | 73.5 ms | 3.11 ms | 23.6 |
| biased | rotated L=5 | 75.6 ms | 5.01 ms | 15.1 |
| biased | rotated L=7 | 78.7 ms | 8.96 ms | 8.78 |
| biased | rotated L=9 | 62.1 ms | 17.8 ms | 3.48 |
| biased | rotated L=11 | 64 ms | 31.3 ms | 2.05 |
| biased | rotated L=13 | 75.1 ms | 46 ms | 1.63 |
| biased | rotated L=15 | 79 ms | 73.3 ms | 1.08 |
| biased | rotated L=17 | 89.8 ms | 113 ms | 0.798 |
| biased | rotated L=19 | 101 ms | 167 ms | 0.607 |
| biased | unrotated L=3 | 74.4 ms | 4.08 ms | 18.2 |
| biased | unrotated L=5 | 79.9 ms | 6.61 ms | 12.1 |
| biased | unrotated L=7 | 61.3 ms | 13.9 ms | 4.4 |
| biased | unrotated L=9 | 69.4 ms | 30 ms | 2.31 |
| biased | unrotated L=11 | 75.1 ms | 53.1 ms | 1.41 |
| biased | unrotated L=13 | 140 ms | 92 ms | 1.52 |
| dep | repetition L=3 | 13.4 ms | 2.63 ms | 5.08 |
| dep | repetition L=9 | 14 ms | 3.71 ms | 3.77 |
| dep | repetition L=27 | 16.4 ms | 14.1 ms | 1.16 |
| dep | repetition L=81 | 31.2 ms | 128 ms | 0.244 |
| dep | rotated L=3 | 13.9 ms | 3.33 ms | 4.17 |
| dep | rotated L=5 | 15.3 ms | 6.11 ms | 2.51 |
| dep | rotated L=7 | 16 ms | 12.8 ms | 1.25 |
| dep | rotated L=9 | 19.6 ms | 25.1 ms | 0.78 |
| dep | rotated L=11 | 21.3 ms | 46.1 ms | 0.463 |
| dep | rotated L=13 | 26.9 ms | 74.5 ms | 0.36 |
| dep | rotated L=15 | 31.7 ms | 114 ms | 0.277 |
| dep | rotated L=17 | 38.5 ms | 185 ms | 0.208 |
| dep | rotated L=19 | 47 ms | 264 ms | 0.178 |
| dep | unrotated L=3 | 14 ms | 4.26 ms | 3.3 |
| dep | unrotated L=5 | 16.5 ms | 9.1 ms | 1.81 |
| dep | unrotated L=7 | 19 ms | 21.3 ms | 0.894 |
| dep | unrotated L=9 | 22.8 ms | 47.1 ms | 0.484 |
| dep | unrotated L=11 | 30 ms | 86.1 ms | 0.348 |
| dep | unrotated L=13 | 36.4 ms | 152 ms | 0.24 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 130 us | 122 us | 1.07 |
| biased | repetition L=9 | 990 us | 166 us | 5.96 |
| biased | repetition L=27 | 544 us | 607 us | 0.897 |
| biased | repetition L=81 | 3.77 ms | 4.49 ms | 0.84 |
| biased | rotated L=3 | 233 us | 183 us | 1.28 |
| biased | rotated L=5 | 547 us | 449 us | 1.22 |
| biased | rotated L=7 | 832 us | 1.22 ms | 0.682 |
| biased | rotated L=9 | 1.58 ms | 2.35 ms | 0.671 |
| biased | rotated L=11 | 2.85 ms | 4.12 ms | 0.691 |
| biased | rotated L=13 | 4.8 ms | 6.51 ms | 0.737 |
| biased | rotated L=15 | 7.9 ms | 9.9 ms | 0.797 |
| biased | rotated L=17 | 11.7 ms | 14.5 ms | 0.807 |
| biased | rotated L=19 | 16.9 ms | 21.4 ms | 0.787 |
| biased | unrotated L=3 | 307 us | 208 us | 1.48 |
| biased | unrotated L=5 | 637 us | 684 us | 0.931 |
| biased | unrotated L=7 | 1.34 ms | 1.99 ms | 0.675 |
| biased | unrotated L=9 | 2.72 ms | 4 ms | 0.679 |
| biased | unrotated L=11 | 5.32 ms | 7.4 ms | 0.719 |
| biased | unrotated L=13 | 9.5 ms | 12 ms | 0.794 |
| dep | repetition L=3 | 142 us | 121 us | 1.17 |
| dep | repetition L=9 | 390 us | 170 us | 2.3 |
| dep | repetition L=27 | 727 us | 627 us | 1.16 |
| dep | repetition L=81 | 5.41 ms | 4.48 ms | 1.21 |
| dep | rotated L=3 | 922 us | 205 us | 4.51 |
| dep | rotated L=5 | 427 us | 610 us | 0.699 |
| dep | rotated L=7 | 637 us | 1.64 ms | 0.389 |
| dep | rotated L=9 | 1.13 ms | 3.79 ms | 0.298 |
| dep | rotated L=11 | 2.06 ms | 6.81 ms | 0.303 |
| dep | rotated L=13 | 3.43 ms | 11 ms | 0.311 |
| dep | rotated L=15 | 5.11 ms | 17 ms | 0.3 |
| dep | rotated L=17 | 7.68 ms | 25.2 ms | 0.305 |
| dep | rotated L=19 | 11.4 ms | 38.3 ms | 0.297 |
| dep | unrotated L=3 | 1.12 ms | 262 us | 4.27 |
| dep | unrotated L=5 | 639 us | 1.19 ms | 0.538 |
| dep | unrotated L=7 | 977 us | 3.11 ms | 0.314 |
| dep | unrotated L=9 | 2.02 ms | 6.83 ms | 0.295 |
| dep | unrotated L=11 | 3.71 ms | 12.4 ms | 0.3 |
| dep | unrotated L=13 | 6.28 ms | 21 ms | 0.3 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.


| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 2.57 (9 pts) | 2.66 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 2.64 (9 pts) | 3.04 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 2.01 (9 pts) | 3.05 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 2.75 (9 pts) | 2.68 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 2.97 (9 pts) | 3.10 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 2.78 (9 pts) | 2.87 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 2.71 (6 pts) | 2.84 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 2.78 (6 pts) | 3.20 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 2.20 (6 pts) | 3.15 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.07 (6 pts) | 2.80 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.06 (6 pts) | 3.30 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 2.92 (6 pts) | 3.02 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 1.61 (4 pts) | 1.66 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.49 (4 pts) | 1.79 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 1.02 (4 pts) | 1.75 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 1.54 (4 pts) | 1.01 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.41 (4 pts) | 1.72 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.89 (4 pts) | 1.25 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 2.69 (9 pts) | 2.76 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.22 (9 pts) | 3.14 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.33 (9 pts) | 3.15 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 2.63 (9 pts) | 2.59 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.95 (9 pts) | 3.26 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 2.96 (9 pts) | 2.81 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 2.83 (6 pts) | 2.93 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.37 (6 pts) | 3.33 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.48 (6 pts) | 3.29 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 2.97 (6 pts) | 2.72 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 2.92 (6 pts) | 3.38 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.06 (6 pts) | 2.95 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.67 (4 pts) | 1.71 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.85 (4 pts) | 1.77 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.18 (4 pts) | 1.88 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 1.48 (4 pts) | 1.20 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.59 (4 pts) | 1.71 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.90 (4 pts) | 1.38 (4 pts) |

![rotated biased](compare/results/xtim_rotated_biased.png)
![rotated dep](compare/results/xtim_rotated_dep.png)
![repetition biased](compare/results/xtim_repetition_biased.png)
![repetition dep](compare/results/xtim_repetition_dep.png)

### Steps xtim has no equivalent of, and d > 2

| circuit | step | xtim | reason |
|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | measure_sample | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | stats_measure | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | decode | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | ler | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d3-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d2147483629-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |

### T gates

Neither tool's T-gate route is timed here: xtim runs T gates on qubits and sdim runs them at odd
prime d >= 3, so no circuit runs in both, and a timing would not compare like with like. This
section states what each tool supports and how its extended DEM is built, from the two tools'
documentation and code (xtim `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/usage.md`;
sdim `sdim/magic.py`, `sdim/tableau/MAGIC.md`).

What each tool supports:

| | xtim | sdim |
|---|---|---|
| Dimension | qubits only | odd prime d >= 3 below 2^31; d = 2 and composite d are refused (`UNSUPPORTED_DIMENSION`) |
| Non-Clifford gates | `T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, and `TPP` / `TPP_DAG` (Pauli-product pi/8 rotations), on top of stim's gates | `T` and `T_INV` on top of sdim's qudit Clifford gates: T = diag(omega^(k^3/6)) for d >= 5 and diag(1, xi, xi^-1) with xi = e^(2 pi i/9) at d = 3 |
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

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d2-biased10-p0.001 | dem | 3.32 ms | 2.15 ms (2.13 ms - 2.21 ms) | 262 us (255 us - 332 us) |
| rotated-L3-r3-d2-biased10-p0.001 | frame_compile | 73.5 ms | 1.11 ms (1.02 ms - 1.5 ms) | 230 us (214 us - 275 us) |
| rotated-L3-r3-d2-biased10-p0.001 | dem_compile | 233 us | 76.4 us (76 us - 77.6 us) | 37.5 us (35.4 us - 39.7 us) |
| rotated-L5-r5-d2-biased10-p0.001 | dem | 8.2 ms | 5.58 ms (5.55 ms - 5.64 ms) | 1.06 ms (1.05 ms - 1.09 ms) |
| rotated-L5-r5-d2-biased10-p0.001 | frame_compile | 75.6 ms | 1.95 ms (1.92 ms - 1.98 ms) | 314 us (300 us - 343 us) |
| rotated-L5-r5-d2-biased10-p0.001 | dem_compile | 547 us | 256 us (255 us - 259 us) | 151 us (150 us - 163 us) |
| rotated-L7-r7-d2-biased10-p0.001 | dem | 17.3 ms | 12.6 ms (12.5 ms - 12.9 ms) | 2.75 ms (2.73 ms - 2.78 ms) |
| rotated-L7-r7-d2-biased10-p0.001 | frame_compile | 78.7 ms | 2.97 ms (2.72 ms - 3.21 ms) | 405 us (394 us - 444 us) |
| rotated-L7-r7-d2-biased10-p0.001 | dem_compile | 832 us | 685 us (668 us - 691 us) | 428 us (426 us - 434 us) |
| rotated-L9-r9-d2-biased10-p0.001 | dem | 33.2 ms | 24.9 ms (24.3 ms - 25.3 ms) | 5.84 ms (5.82 ms - 6.26 ms) |
| rotated-L9-r9-d2-biased10-p0.001 | frame_compile | 62.1 ms | 4.8 ms (4.26 ms - 5.73 ms) | 519 us (502 us - 547 us) |
| rotated-L9-r9-d2-biased10-p0.001 | dem_compile | 1.58 ms | 1.42 ms (1.4 ms - 1.44 ms) | 912 us (909 us - 919 us) |
| rotated-L11-r11-d2-biased10-p0.001 | dem | 58.5 ms | 44.4 ms (43.6 ms - 44.5 ms) | 10.8 ms (10.7 ms - 11.7 ms) |
| rotated-L11-r11-d2-biased10-p0.001 | frame_compile | 64 ms | 9.13 ms (7.73 ms - 9.41 ms) | 644 us (622 us - 682 us) |
| rotated-L11-r11-d2-biased10-p0.001 | dem_compile | 2.85 ms | 2.71 ms (2.61 ms - 2.77 ms) | 1.71 ms (1.71 ms - 1.72 ms) |
| rotated-L13-r13-d2-biased10-p0.001 | dem | 97.8 ms | 76.5 ms (75.1 ms - 78 ms) | 19.5 ms (19.4 ms - 21.8 ms) |
| rotated-L13-r13-d2-biased10-p0.001 | frame_compile | 75.1 ms | 14.9 ms (13.9 ms - 15.4 ms) | 820 us (803 us - 884 us) |
| rotated-L13-r13-d2-biased10-p0.001 | dem_compile | 4.8 ms | 4.51 ms (4.47 ms - 4.6 ms) | 2.83 ms (2.83 ms - 2.84 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | dem | 149 ms | 117 ms (116 ms - 119 ms) | 30.6 ms (30.3 ms - 33.8 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | frame_compile | 79 ms | 15.7 ms (14.2 ms - 26.2 ms) | 1.01 ms (1 ms - 1.08 ms) |
| rotated-L15-r15-d2-biased10-p0.001 | dem_compile | 7.9 ms | 7.69 ms (7.43 ms - 7.73 ms) | 4.54 ms (4.53 ms - 4.58 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | dem | 219 ms | 179 ms (176 ms - 181 ms) | 47.6 ms (47.3 ms - 52.6 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | frame_compile | 89.8 ms | 31.7 ms (26.2 ms - 33.6 ms) | 1.26 ms (1.24 ms - 1.45 ms) |
| rotated-L17-r17-d2-biased10-p0.001 | dem_compile | 11.7 ms | 11.5 ms (11.3 ms - 12 ms) | 6.83 ms (6.8 ms - 6.99 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | dem | 306 ms | 254 ms (249 ms - 262 ms) | 71.3 ms (70.9 ms - 77 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | frame_compile | 101 ms | 43.6 ms (32.9 ms - 48 ms) | 1.56 ms (1.54 ms - 1.67 ms) |
| rotated-L19-r19-d2-biased10-p0.001 | dem_compile | 16.9 ms | 17.3 ms (17.1 ms - 17.4 ms) | 9.93 ms (9.82 ms - 9.95 ms) |
| unrotated-L3-r3-d2-biased10-p0.001 | dem | 3.92 ms | 2.48 ms (2.46 ms - 2.52 ms) | 353 us (349 us - 377 us) |
| unrotated-L3-r3-d2-biased10-p0.001 | frame_compile | 74.4 ms | 1.19 ms (1.11 ms - 1.6 ms) | 229 us (222 us - 262 us) |
| unrotated-L3-r3-d2-biased10-p0.001 | dem_compile | 307 us | 101 us (100 us - 102 us) | 53.8 us (52.5 us - 56.1 us) |
| unrotated-L5-r5-d2-biased10-p0.001 | dem | 12.1 ms | 8.05 ms (8.05 ms - 8.09 ms) | 1.69 ms (1.68 ms - 1.71 ms) |
| unrotated-L5-r5-d2-biased10-p0.001 | frame_compile | 79.9 ms | 2.59 ms (2.41 ms - 3 ms) | 332 us (315 us - 354 us) |
| unrotated-L5-r5-d2-biased10-p0.001 | dem_compile | 637 us | 436 us (433 us - 930 us) | 283 us (282 us - 293 us) |
| unrotated-L7-r7-d2-biased10-p0.001 | dem | 28 ms | 20.2 ms (20.1 ms - 20.5 ms) | 4.83 ms (4.81 ms - 5.21 ms) |
| unrotated-L7-r7-d2-biased10-p0.001 | frame_compile | 61.3 ms | 4.97 ms (3.92 ms - 5.14 ms) | 437 us (426 us - 473 us) |
| unrotated-L7-r7-d2-biased10-p0.001 | dem_compile | 1.34 ms | 1.17 ms (1.15 ms - 1.19 ms) | 753 us (751 us - 766 us) |
| unrotated-L9-r9-d2-biased10-p0.001 | dem | 57.9 ms | 43.3 ms (42.9 ms - 44.6 ms) | 10.7 ms (10.6 ms - 11.5 ms) |
| unrotated-L9-r9-d2-biased10-p0.001 | frame_compile | 69.4 ms | 9.79 ms (8.39 ms - 11.3 ms) | 599 us (574 us - 624 us) |
| unrotated-L9-r9-d2-biased10-p0.001 | dem_compile | 2.72 ms | 2.59 ms (2.56 ms - 2.64 ms) | 1.68 ms (1.67 ms - 1.68 ms) |
| unrotated-L11-r11-d2-biased10-p0.001 | dem | 109 ms | 84 ms (82.1 ms - 84.7 ms) | 20.5 ms (20.2 ms - 23.2 ms) |
| unrotated-L11-r11-d2-biased10-p0.001 | frame_compile | 75.1 ms | 19 ms (17.1 ms - 20.2 ms) | 827 us (784 us - 869 us) |
| unrotated-L11-r11-d2-biased10-p0.001 | dem_compile | 5.32 ms | 5.09 ms (5.07 ms - 5.12 ms) | 3.16 ms (3.15 ms - 3.16 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | dem | 185 ms | 145 ms (141 ms - 147 ms) | 38.2 ms (37.9 ms - 41.9 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | frame_compile | 140 ms | 28.9 ms (27.7 ms - 32.5 ms) | 1.08 ms (1.06 ms - 1.23 ms) |
| unrotated-L13-r13-d2-biased10-p0.001 | dem_compile | 9.5 ms | 9.25 ms (9.11 ms - 81.5 ms) | 5.59 ms (5.58 ms - 5.6 ms) |
| repetition-L3-r3-d2-biased10-p0.001 | dem | 1.73 ms | 978 us (963 us - 1.05 ms) | 74.4 us (70.1 us - 138 us) |
| repetition-L3-r3-d2-biased10-p0.001 | frame_compile | 74.8 ms | 824 us (777 us - 908 us) | 129 us (121 us - 165 us) |
| repetition-L3-r3-d2-biased10-p0.001 | dem_compile | 130 us | 34.9 us (33.8 us - 108 us) | 17.9 us (16.9 us - 19.3 us) |
| repetition-L9-r9-d2-biased10-p0.001 | dem | 4.36 ms | 3.05 ms (3.02 ms - 3.05 ms) | 345 us (339 us - 396 us) |
| repetition-L9-r9-d2-biased10-p0.001 | frame_compile | 74.6 ms | 1.47 ms (1.45 ms - 1.49 ms) | 212 us (203 us - 247 us) |
| repetition-L9-r9-d2-biased10-p0.001 | dem_compile | 990 us | 91.2 us (90.7 us - 92.6 us) | 45.4 us (44.1 us - 47.8 us) |
| repetition-L27-r27-d2-biased10-p0.001 | dem | 21.6 ms | 16.4 ms (16.4 ms - 16.5 ms) | 2.41 ms (2.41 ms - 2.7 ms) |
| repetition-L27-r27-d2-biased10-p0.001 | frame_compile | 58.7 ms | 3.71 ms (3.27 ms - 3.98 ms) | 488 us (480 us - 525 us) |
| repetition-L27-r27-d2-biased10-p0.001 | dem_compile | 544 us | 428 us (422 us - 640 us) | 263 us (260 us - 284 us) |
| repetition-L81-r81-d2-biased10-p0.001 | dem | 161 ms | 130 ms (127 ms - 131 ms) | 20.3 ms (20.2 ms - 23.6 ms) |
| repetition-L81-r81-d2-biased10-p0.001 | frame_compile | 79 ms | 25.3 ms (24.5 ms - 26.3 ms) | 1.67 ms (1.66 ms - 1.78 ms) |
| repetition-L81-r81-d2-biased10-p0.001 | dem_compile | 3.77 ms | 3.64 ms (3.54 ms - 3.7 ms) | 2.12 ms (2.11 ms - 2.15 ms) |
| rotated-L3-r3-d2-dep-p0.001 | dem | 526 us | 190 us (182 us - 196 us) | 108 us (99.3 us - 114 us) |
| rotated-L3-r3-d2-dep-p0.001 | frame_compile | 13.9 ms | 267 us (242 us - 269 us) | 139 us (122 us - 176 us) |
| rotated-L3-r3-d2-dep-p0.001 | dem_compile | 922 us | 49.7 us (48.1 us - 54.3 us) | 38.3 us (36.7 us - 39.9 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem | 1.77 ms | 773 us (761 us - 786 us) | 486 us (478 us - 569 us) |
| rotated-L5-r5-d2-dep-p0.001 | frame_compile | 15.3 ms | 435 us (416 us - 444 us) | 158 us (149 us - 188 us) |
| rotated-L5-r5-d2-dep-p0.001 | dem_compile | 427 us | 203 us (200 us - 216 us) | 128 us (127 us - 130 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem | 4.58 ms | 2.08 ms (2.07 ms - 2.08 ms) | 1.39 ms (1.37 ms - 1.39 ms) |
| rotated-L7-r7-d2-dep-p0.001 | frame_compile | 16 ms | 1.43 ms (1.41 ms - 1.58 ms) | 194 us (182 us - 234 us) |
| rotated-L7-r7-d2-dep-p0.001 | dem_compile | 637 us | 492 us (489 us - 741 us) | 327 us (323 us - 335 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem | 9.74 ms | 4.65 ms (4.61 ms - 4.86 ms) | 3.01 ms (2.98 ms - 23.7 ms) |
| rotated-L9-r9-d2-dep-p0.001 | frame_compile | 19.6 ms | 2.15 ms (2.14 ms - 2.4 ms) | 276 us (241 us - 280 us) |
| rotated-L9-r9-d2-dep-p0.001 | dem_compile | 1.13 ms | 999 us (990 us - 1 ms) | 669 us (668 us - 679 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem | 17.6 ms | 9.99 ms (9.75 ms - 10.3 ms) | 6.09 ms (5.84 ms - 6.59 ms) |
| rotated-L11-r11-d2-dep-p0.001 | frame_compile | 21.3 ms | 3.26 ms (3.25 ms - 3.29 ms) | 310 us (293 us - 347 us) |
| rotated-L11-r11-d2-dep-p0.001 | dem_compile | 2.06 ms | 1.9 ms (1.85 ms - 2.21 ms) | 1.3 ms (1.29 ms - 1.3 ms) |
| rotated-L13-r13-d2-dep-p0.001 | dem | 29.2 ms | 17.6 ms (17.3 ms - 17.8 ms) | 10.9 ms (10.8 ms - 13.1 ms) |
| rotated-L13-r13-d2-dep-p0.001 | frame_compile | 26.9 ms | 6.13 ms (6.07 ms - 6.87 ms) | 405 us (395 us - 452 us) |
| rotated-L13-r13-d2-dep-p0.001 | dem_compile | 3.43 ms | 3.15 ms (3.11 ms - 3.23 ms) | 2.12 ms (2.12 ms - 2.14 ms) |
| rotated-L15-r15-d2-dep-p0.001 | dem | 43.8 ms | 29.8 ms (29.2 ms - 30.5 ms) | 19.1 ms (18.9 ms - 21.1 ms) |
| rotated-L15-r15-d2-dep-p0.001 | frame_compile | 31.7 ms | 8.48 ms (8.26 ms - 9.07 ms) | 528 us (521 us - 589 us) |
| rotated-L15-r15-d2-dep-p0.001 | dem_compile | 5.11 ms | 4.88 ms (4.85 ms - 4.98 ms) | 3.23 ms (3.22 ms - 3.25 ms) |
| rotated-L17-r17-d2-dep-p0.001 | dem | 65.2 ms | 45.8 ms (45.5 ms - 46.1 ms) | 31.5 ms (31.3 ms - 33.9 ms) |
| rotated-L17-r17-d2-dep-p0.001 | frame_compile | 38.5 ms | 10.4 ms (10.3 ms - 45.2 ms) | 690 us (680 us - 736 us) |
| rotated-L17-r17-d2-dep-p0.001 | dem_compile | 7.68 ms | 7.75 ms (7.64 ms - 7.78 ms) | 5.36 ms (5.33 ms - 5.42 ms) |
| rotated-L19-r19-d2-dep-p0.001 | dem | 89.3 ms | 66.2 ms (65.7 ms - 66.6 ms) | 47.4 ms (47.1 ms - 50 ms) |
| rotated-L19-r19-d2-dep-p0.001 | frame_compile | 47 ms | 18.1 ms (17.7 ms - 19.6 ms) | 913 us (871 us - 968 us) |
| rotated-L19-r19-d2-dep-p0.001 | dem_compile | 11.4 ms | 12.4 ms (12.1 ms - 12.7 ms) | 8.35 ms (8.33 ms - 8.41 ms) |
| unrotated-L3-r3-d2-dep-p0.001 | dem | 696 us | 269 us (261 us - 330 us) | 155 us (151 us - 164 us) |
| unrotated-L3-r3-d2-dep-p0.001 | frame_compile | 14 ms | 285 us (265 us - 293 us) | 135 us (129 us - 167 us) |
| unrotated-L3-r3-d2-dep-p0.001 | dem_compile | 1.12 ms | 88.4 us (86.9 us - 95.2 us) | 53.8 us (51.1 us - 55 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem | 2.98 ms | 1.28 ms (1.27 ms - 1.32 ms) | 834 us (829 us - 974 us) |
| unrotated-L5-r5-d2-dep-p0.001 | frame_compile | 16.5 ms | 643 us (629 us - 648 us) | 173 us (164 us - 196 us) |
| unrotated-L5-r5-d2-dep-p0.001 | dem_compile | 639 us | 316 us (311 us - 655 us) | 204 us (203 us - 208 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem | 8.32 ms | 3.72 ms (3.69 ms - 3.83 ms) | 2.52 ms (2.5 ms - 2.87 ms) |
| unrotated-L7-r7-d2-dep-p0.001 | frame_compile | 19 ms | 1.97 ms (1.95 ms - 2.02 ms) | 231 us (219 us - 279 us) |
| unrotated-L7-r7-d2-dep-p0.001 | dem_compile | 977 us | 844 us (836 us - 850 us) | 564 us (562 us - 570 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem | 17.9 ms | 9.73 ms (9.68 ms - 10.2 ms) | 6.03 ms (5.74 ms - 6.43 ms) |
| unrotated-L9-r9-d2-dep-p0.001 | frame_compile | 22.8 ms | 3.38 ms (3.36 ms - 3.4 ms) | 315 us (295 us - 349 us) |
| unrotated-L9-r9-d2-dep-p0.001 | dem_compile | 2.02 ms | 1.94 ms (1.89 ms - 1.96 ms) | 1.28 ms (1.28 ms - 1.29 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | dem | 32.7 ms | 19.8 ms (19.8 ms - 20.2 ms) | 12.5 ms (12.5 ms - 14.6 ms) |
| unrotated-L11-r11-d2-dep-p0.001 | frame_compile | 30 ms | 7.11 ms (7.08 ms - 7.41 ms) | 453 us (424 us - 488 us) |
| unrotated-L11-r11-d2-dep-p0.001 | dem_compile | 3.71 ms | 3.54 ms (3.48 ms - 3.6 ms) | 2.4 ms (2.39 ms - 2.4 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | dem | 55.1 ms | 37.9 ms (37.5 ms - 38.6 ms) | 25.8 ms (25.7 ms - 28 ms) |
| unrotated-L13-r13-d2-dep-p0.001 | frame_compile | 36.4 ms | 9.14 ms (9.01 ms - 11.7 ms) | 621 us (595 us - 660 us) |
| unrotated-L13-r13-d2-dep-p0.001 | dem_compile | 6.28 ms | 6.3 ms (6.28 ms - 6.38 ms) | 4.29 ms (4.24 ms - 4.85 ms) |
| repetition-L3-r3-d2-dep-p0.001 | dem | 274 us | 65.5 us (63.5 us - 76.5 us) | 27.1 us (24.8 us - 33.9 us) |
| repetition-L3-r3-d2-dep-p0.001 | frame_compile | 13.4 ms | 194 us (181 us - 205 us) | 85.6 us (80.7 us - 118 us) |
| repetition-L3-r3-d2-dep-p0.001 | dem_compile | 142 us | 29.3 us (27.8 us - 30.6 us) | 20.9 us (19.7 us - 23.9 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem | 810 us | 332 us (329 us - 338 us) | 192 us (189 us - 200 us) |
| repetition-L9-r9-d2-dep-p0.001 | frame_compile | 14 ms | 327 us (318 us - 357 us) | 95.8 us (89.6 us - 131 us) |
| repetition-L9-r9-d2-dep-p0.001 | dem_compile | 390 us | 93.9 us (91.1 us - 94.5 us) | 58 us (56.3 us - 59 us) |
| repetition-L27-r27-d2-dep-p0.001 | dem | 5.33 ms | 2.62 ms (2.6 ms - 2.75 ms) | 1.72 ms (1.71 ms - 1.92 ms) |
| repetition-L27-r27-d2-dep-p0.001 | frame_compile | 16.4 ms | 1.56 ms (1.54 ms - 1.59 ms) | 160 us (151 us - 195 us) |
| repetition-L27-r27-d2-dep-p0.001 | dem_compile | 727 us | 603 us (597 us - 613 us) | 382 us (381 us - 390 us) |
| repetition-L81-r81-d2-dep-p0.001 | dem | 44.2 ms | 29.2 ms (29 ms - 30.1 ms) | 18.9 ms (18.8 ms - 21.2 ms) |
| repetition-L81-r81-d2-dep-p0.001 | frame_compile | 31.2 ms | 8.8 ms (8.39 ms - 9.5 ms) | 581 us (573 us - 629 us) |
| repetition-L81-r81-d2-dep-p0.001 | dem_compile | 5.41 ms | 5.26 ms (5.23 ms - 5.37 ms) | 3.35 ms (3.34 ms - 3.41 ms) |
<!-- END suite:xtim -->

## sdim against QuickQudits at prime d

<!-- BEGIN suite:quickqudits -->
Run 2026-12-15T05:48:34 to 2026-12-15T06:25:28: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 9e221039a226.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit 9e221039a22694b96e86b458f6b8f1c6e0004927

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
  the estimate). Without noise QuickQudits runs at every prime d up to 2147483629.
- QuickQudits has no detectors: its detector values are computed from its records by
  `circuits.detector_values` (NumPy), which is inside the timed `frame_sample` and `frame_compile` calls.
  `measure_sample` is its sampler alone. It has no detector error model, so the DEM steps are sdim only.
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference
  (as each sdim call runs a reference shot), and returns int64 (shots, qudits) arrays; shots per call
  are capped so that a call stays within about 40% of the memory limit. For both tools the per-shot
  times therefore hold that reference run spread over the batch (at least `min_batch` = 4096 shots
  and 1 s per call), which is a large part of the per-shot time at the largest L.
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

Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the same circuits, for detectors and the observable (`stats_frame`) and for the measurement records (`stats_measure`, record k is the k-th M of the circuit on both sides): every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | statistics | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition L=3 d=3 dep1 p=0.01 | detectors | agree | 135 | 3.19 | 4.48 | 0.71 | 300,000 | 0.0741 | 6.8e-04 | 4.4e-03 |
| repetition L=3 d=3 dep1 p=0.01 | measurements | agree | 135 | 1.95 | 4.48 | 0.50 | 300,000 | 0.0825 | 7.1e-04 | 4.6e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | detectors | agree | 135 | 3.44 | 4.48 | 2.61 | 300,000 | 0.0439 | 5.3e-04 | 3.4e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | measurements | agree | 135 | 3.19 | 4.48 | 1.86 | 300,000 | 0.0433 | 5.3e-04 | 3.4e-03 |
| rotated L=3 d=3 dep1 p=0.01 | detectors | agree | 975 | 3.44 | 4.89 | 0.85 | 300,000 | 0.1487 | 9.2e-04 | 6.3e-03 |
| rotated L=3 d=3 dep1 p=0.01 | measurements | agree | 1,683 | 3.24 | 4.99 | 1.09 | 300,000 | 0.6662 | 1.2e-03 | 8.5e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.73 | 4.89 | 1.14 | 300,000 | 0.0679 | 6.5e-04 | 4.4e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 1,683 | 3.52 | 4.99 | 0.96 | 300,000 | 0.6660 | 1.2e-03 | 8.5e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | detectors | agree | 2,109 | 2.68 | 5.04 | 0.65 | 300,000 | 0.1722 | 9.7e-04 | 6.8e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | measurements | agree | 3,675 | 4.04 | 5.14 | 1.02 | 300,000 | 0.6662 | 1.2e-03 | 8.6e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 2,109 | 2.88 | 5.04 | 0.85 | 300,000 | 0.0662 | 6.4e-04 | 4.5e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 3,675 | 3.46 | 5.14 | 1.15 | 300,000 | 0.6659 | 1.2e-03 | 8.6e-03 |
| repetition L=3 d=5 dep1 p=0.01 | detectors | agree | 225 | 2.63 | 4.59 | 1.19 | 100,000 | 0.0787 | 1.2e-03 | 7.9e-03 |
| repetition L=3 d=5 dep1 p=0.01 | measurements | agree | 225 | 2.16 | 4.59 | 0.64 | 100,000 | 0.0904 | 1.3e-03 | 8.4e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | detectors | agree | 225 | 2.90 | 4.59 | 1.43 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | measurements | agree | 225 | 2.86 | 4.59 | 1.17 | 100,000 | 0.0437 | 9.1e-04 | 6.0e-03 |
| rotated L=3 d=5 dep1 p=0.01 | detectors | agree | 1,625 | 3.08 | 4.99 | 0.70 | 100,000 | 0.1640 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=5 dep1 p=0.01 | measurements | agree | 2,805 | 3.34 | 5.09 | 1.02 | 100,000 | 0.7993 | 1.8e-03 | 1.3e-02 |
| rotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 1,625 | 3.87 | 4.99 | 0.94 | 100,000 | 0.0680 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 2,805 | 3.11 | 5.09 | 0.95 | 100,000 | 0.7997 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | detectors | agree | 3,515 | 3.57 | 5.13 | 0.83 | 100,000 | 0.1895 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | measurements | agree | 6,125 | 4.50 | 5.24 | 1.01 | 100,000 | 0.7994 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 3,515 | 3.23 | 5.13 | 0.85 | 100,000 | 0.0670 | 1.1e-03 | 7.9e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 6,125 | 3.59 | 5.24 | 0.96 | 100,000 | 0.8000 | 1.8e-03 | 1.3e-02 |
| repetition L=3 d=7 dep1 p=0.01 | detectors | agree | 315 | 2.43 | 4.66 | 1.11 | 100,000 | 0.0810 | 1.2e-03 | 8.1e-03 |
| repetition L=3 d=7 dep1 p=0.01 | measurements | agree | 315 | 2.21 | 4.66 | 0.52 | 100,000 | 0.0940 | 1.3e-03 | 8.6e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | detectors | agree | 315 | 3.25 | 4.66 | 1.48 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | measurements | agree | 315 | 2.89 | 4.66 | 1.13 | 100,000 | 0.0437 | 9.1e-04 | 6.1e-03 |
| rotated L=3 d=7 dep1 p=0.01 | detectors | agree | 2,275 | 3.06 | 5.05 | 0.68 | 100,000 | 0.1704 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=7 dep1 p=0.01 | measurements | agree | 3,927 | 3.23 | 5.15 | 0.99 | 100,000 | 0.8573 | 1.6e-03 | 1.1e-02 |
| rotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 2,275 | 4.00 | 5.05 | 0.94 | 100,000 | 0.0682 | 1.1e-03 | 7.9e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 3,927 | 3.95 | 5.15 | 0.90 | 100,000 | 0.8568 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | detectors | agree | 4,921 | 3.37 | 5.20 | 0.83 | 100,000 | 0.1983 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | measurements | agree | 8,575 | 4.34 | 5.30 | 1.17 | 100,000 | 0.8565 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 4,921 | 3.05 | 5.20 | 0.76 | 100,000 | 0.0672 | 1.1e-03 | 8.0e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 8,575 | 3.19 | 5.30 | 0.90 | 100,000 | 0.8564 | 1.6e-03 | 1.1e-02 |
| rotated L=5 d=3 dep1 p=0.01 | detectors | agree | 22,143 | 4.26 | 5.47 | 1.00 | 100,000 | 0.2099 | 1.8e-03 | 1.4e-02 |
| rotated L=5 d=3 dep1 p=0.01 | measurements | agree | 31,755 | 4.68 | 5.53 | 1.07 | 100,000 | 0.6658 | 2.1e-03 | 1.6e-02 |
| rotated L=5 d=5 biased(10) p=0.01 | detectors | agree | 36,905 | 4.08 | 5.56 | 1.40 | 100,000 | 0.0710 | 1.1e-03 | 8.6e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | measurements | agree | 52,925 | 4.13 | 5.62 | 1.24 | 100,000 | 0.7991 | 1.8e-03 | 1.4e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | detectors | agree | 142,107 | 4.81 | 5.79 | 1.07 | 100,000 | 0.2323 | 1.9e-03 | 1.5e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | measurements | agree | 204,127 | 4.32 | 5.85 | 1.01 | 100,000 | 0.8561 | 1.6e-03 | 1.2e-02 |
| repetition L=5 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.27 | 4.89 | 0.96 | 100,000 | 0.0466 | 9.4e-04 | 6.5e-03 |
| repetition L=5 d=3 biased(10) p=0.01 | measurements | agree | 975 | 2.87 | 4.89 | 0.83 | 100,000 | 0.0483 | 9.6e-04 | 6.6e-03 |
| rotated L=3 d=257 dep1 p=0.01 | detectors | agree | 1,225 | 3.45 | 4.93 | 0.77 | 100,000 | 0.1900 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=257 dep1 p=0.01 | measurements | agree | 2,145 | 3.71 | 5.04 | 0.98 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | measurements | agree | 2,145 | 3.30 | 5.04 | 0.82 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=1031 dep1 p=0.01 | detectors | agree | 1,225 | 4.06 | 4.93 | 0.94 | 100,000 | 0.1903 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=1031 dep1 p=0.01 | measurements | agree | 2,145 | 3.27 | 5.04 | 1.24 | 100,000 | 0.9990 | 1.4e-04 | 1.0e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | measurements | agree | 2,145 | 3.16 | 5.04 | 0.94 | 100,000 | 0.9989 | 1.5e-04 | 1.0e-03 |

### Correctness: noiseless determinism

Detectors and the observable of the noiseless circuits must all be 0. `tableau run` is one shot of `tableau_run` (also the noiseless tableau runs of the speed sweeps), `frame sampler` the shots of `stats_frame`.

| circuit | path | sdim | quickqudits |
|---|---|---|---|
| rotated L=3 d=3 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=3 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=11 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=17 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=25 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=5 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=7 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=11 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=13 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=31 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=127 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=257 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1031 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=65537 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1000003 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=2147483629 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |

Measurement records of the noiseless circuits (which outcomes are random, and their pairwise correlations and joint values; histograms for d <= 16), sdim against QuickQudits:

| circuit | verdict | tests | max abs z | threshold | shots each |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | agree | 693 | 2.81 | 4.82 | 20,000 |
| rotated L=3 d=65537 none | agree | 861 | 1.73 | 4.86 | 20,000 |
| rotated L=3 d=1000003 none | agree | 861 | 1.00 | 4.86 | 20,000 |
| rotated L=3 d=2147483629 none | agree | 861 | 0.00 | 4.86 | 20,000 |
| repetition L=3 d=65537 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=65537 none | agree | 1,891 | 1.73 | 5.02 | 20,000 |
| repetition L=3 d=1000003 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=1000003 none | agree | 1,891 | 1.00 | 5.02 | 20,000 |
| repetition L=3 d=2147483629 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=2147483629 none | agree | 1,891 | 0.00 | 5.02 | 20,000 |
| rotated L=7 d=65537 none | agree | 93,961 | 2.00 | 5.72 | 20,000 |
| rotated L=7 d=1000003 none | agree | 93,961 | 1.41 | 5.72 | 20,000 |
| rotated L=7 d=2147483629 none | agree | 93,961 | 0.00 | 5.72 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against L (d = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 175 us (171 us - 184 us) | 527 us (522 us - 540 us) | 3.02 |
| rotated L=5 d=3 dep1 p=0.001 | 494 us (490 us - 695 us) | 2.11 ms (2.1 ms - 2.11 ms) | 4.26 |
| rotated L=7 d=3 dep1 p=0.001 | 1.16 ms (1.15 ms - 1.18 ms) | 6.21 ms (6.12 ms - 6.28 ms) | 5.36 |
| rotated L=9 d=3 dep1 p=0.001 | 2.36 ms (2.35 ms - 2.37 ms) | 13.5 ms (13.5 ms - 27.3 ms) | 5.73 |
| rotated L=11 d=3 dep1 p=0.001 | 4.15 ms (4.14 ms - 4.48 ms) | 38.5 ms (25 ms - 39.3 ms) | 9.26 |
| rotated L=13 d=3 dep1 p=0.001 | 6.99 ms (6.92 ms - 24.6 ms) | 56.6 ms (42.8 ms - 57.8 ms) | 8.1 |
| repetition L=3 d=3 dep1 p=0.001 | 89.1 us (86.6 us - 94.3 us) | 199 us (194 us - 223 us) | 2.23 |
| repetition L=5 d=3 dep1 p=0.001 | 165 us (160 us - 173 us) | 356 us (350 us - 367 us) | 2.15 |
| repetition L=9 d=3 dep1 p=0.001 | 369 us (366 us - 374 us) | 907 us (899 us - 912 us) | 2.46 |
| repetition L=13 d=3 dep1 p=0.001 | 670 us (647 us - 689 us) | 1.76 ms (1.75 ms - 1.78 ms) | 2.64 |
| repetition L=17 d=3 dep1 p=0.001 | 1.09 ms (1.09 ms - 1.11 ms) | 3.1 ms (3.07 ms - 3.19 ms) | 2.83 |
| repetition L=25 d=3 dep1 p=0.001 | 2.14 ms (2.12 ms - 2.15 ms) | 7.01 ms (6.83 ms - 7.04 ms) | 3.28 |
| unrotated L=3 d=3 dep1 p=0.001 | 210 us (210 us - 225 us) | 748 us (739 us - 752 us) | 3.55 |
| unrotated L=5 d=3 dep1 p=0.001 | 724 us (717 us - 819 us) | 3.78 ms (3.77 ms - 3.81 ms) | 5.22 |
| unrotated L=7 d=3 dep1 p=0.001 | 1.99 ms (1.97 ms - 2.01 ms) | 11.4 ms (11.2 ms - 24.9 ms) | 5.71 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 64 us (58.4 us - 73.3 us) | 4.49 ms (4.46 ms - 4.59 ms) | 70.2 |
| rotated L=5 d=3 dep1 p=0.001 | 459 us (453 us - 469 us) | 24.8 ms (24.8 ms - 24.9 ms) | 54.1 |
| rotated L=7 d=3 dep1 p=0.001 | 2.77 ms (2.76 ms - 2.83 ms) | 82.6 ms (82.1 ms - 82.9 ms) | 29.9 |
| rotated L=9 d=3 dep1 p=0.001 | 11.9 ms (11.8 ms - 31 ms) | 245 ms (244 ms - 245 ms) | 20.6 |
| rotated L=11 d=3 dep1 p=0.001 | 62.5 ms (62.2 ms - 62.7 ms) | 632 ms (631 ms - 633 ms) | 10.1 |
| rotated L=13 d=3 dep1 p=0.001 | 182 ms (181 ms - 182 ms) | 1.49 s (1.49 s - 1.5 s) | 8.2 |
| repetition L=3 d=3 dep1 p=0.001 | 33.8 us (30.4 us - 42.7 us) | 865 us (860 us - 870 us) | 25.6 |
| repetition L=5 d=3 dep1 p=0.001 | 41.5 us (37.3 us - 51.3 us) | 2.58 ms (2.57 ms - 2.61 ms) | 62.1 |
| repetition L=9 d=3 dep1 p=0.001 | 96.3 us (91.8 us - 106 us) | 8.97 ms (8.95 ms - 9 ms) | 93.1 |
| repetition L=13 d=3 dep1 p=0.001 | 261 us (247 us - 275 us) | 20.1 ms (20.1 ms - 20.2 ms) | 77.1 |
| repetition L=17 d=3 dep1 p=0.001 | 608 us (603 us - 937 us) | 38.8 ms (38.6 ms - 38.8 ms) | 63.7 |
| repetition L=25 d=3 dep1 p=0.001 | 2.35 ms (2.34 ms - 19.7 ms) | 104 ms (104 ms - 104 ms) | 44.2 |
| unrotated L=3 d=3 dep1 p=0.001 | 91.7 us (88.1 us - 102 us) | 7.44 ms (7.39 ms - 7.5 ms) | 81.2 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.13 ms (1.12 ms - 1.14 ms) | 48.2 ms (48.1 ms - 49 ms) | 42.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 8.42 ms (8.32 ms - 26.6 ms) | 199 ms (198 ms - 200 ms) | 23.6 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 539 us (527 us - 562 us) | 14.4 ms (14.4 ms - 14.4 ms) | 26.7 |
| rotated L=5 d=3 dep1 p=0.001 | 996 us (988 us - 1.29 ms) | 76.1 ms (76 ms - 76.7 ms) | 76.5 |
| rotated L=7 d=3 dep1 p=0.001 | 5.12 ms (5.11 ms - 5.42 ms) | 235 ms (234 ms - 235 ms) | 45.8 |
| rotated L=9 d=3 dep1 p=0.001 | 20.3 ms (20.3 ms - 21.1 ms) | 591 ms (589 ms - 592 ms) | 29.1 |
| rotated L=11 d=3 dep1 p=0.001 | 77.3 ms (77.1 ms - 78.7 ms) | 1.32 s (1.31 s - 1.32 s) | 17 |
| rotated L=13 d=3 dep1 p=0.001 | 212 ms (211 ms - 212 ms) | 2.86 s (2.63 s - 2.87 s) | 13.5 |
| repetition L=3 d=3 dep1 p=0.001 | 399 us (375 us - 409 us) | 2.89 ms (2.88 ms - 3.01 ms) | 7.23 |
| repetition L=5 d=3 dep1 p=0.001 | 447 us (435 us - 466 us) | 8.37 ms (8.32 ms - 8.39 ms) | 18.7 |
| repetition L=9 d=3 dep1 p=0.001 | 418 us (409 us - 432 us) | 28.3 ms (28.3 ms - 28.5 ms) | 67.7 |
| repetition L=13 d=3 dep1 p=0.001 | 855 us (846 us - 877 us) | 61.7 ms (61.6 ms - 61.8 ms) | 72.2 |
| repetition L=17 d=3 dep1 p=0.001 | 2.03 ms (2.02 ms - 2.08 ms) | 114 ms (114 ms - 115 ms) | 56.3 |
| repetition L=25 d=3 dep1 p=0.001 | 6.16 ms (6.15 ms - 6.21 ms) | 271 ms (270 ms - 298 ms) | 44 |
| unrotated L=3 d=3 dep1 p=0.001 | 635 us (619 us - 651 us) | 23.2 ms (23.1 ms - 23.5 ms) | 36.5 |
| unrotated L=5 d=3 dep1 p=0.001 | 2.16 ms (2.14 ms - 2.25 ms) | 139 ms (138 ms - 139 ms) | 64.2 |
| unrotated L=7 d=3 dep1 p=0.001 | 13.5 ms (13.4 ms - 15.4 ms) | 487 ms (487 ms - 491 ms) | 36.1 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 39.8 ns (39.8 ns - 42.8 ns) | 10.7 us (10.6 us - 10.7 us) | 268 |
| rotated L=5 d=3 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 44.9 us (44.8 us - 45.3 us) | 255 |
| rotated L=7 d=3 dep1 p=0.001 | 484 ns (483 ns - 485 ns) | 142 us (141 us - 144 us) | 293 |
| rotated L=9 d=3 dep1 p=0.001 | 1.06 us (1.06 us - 1.06 us) | 414 us (414 us - 415 us) | 391 |
| rotated L=11 d=3 dep1 p=0.001 | 1.98 us (1.97 us - 1.98 us) | 859 us (858 us - 863 us) | 435 |
| rotated L=13 d=3 dep1 p=0.001 | 3.27 us (3.27 us - 3.28 us) | 1.64 ms (1.61 ms - 1.69 ms) | 501 |
| repetition L=3 d=3 dep1 p=0.001 | 7.45 ns (7.43 ns - 8.73 ns) | 1.95 us (1.94 us - 1.95 us) | 262 |
| repetition L=5 d=3 dep1 p=0.001 | 11 ns (11 ns - 13.6 ns) | 6.4 us (6.39 us - 6.43 us) | 579 |
| repetition L=9 d=3 dep1 p=0.001 | 36.2 ns (36.1 ns - 36.2 ns) | 18.4 us (18.4 us - 18.4 us) | 509 |
| repetition L=13 d=3 dep1 p=0.001 | 71.5 ns (71.5 ns - 71.6 ns) | 35.2 us (35 us - 35.6 us) | 492 |
| repetition L=17 d=3 dep1 p=0.001 | 120 ns (120 ns - 120 ns) | 62.1 us (62 us - 62.2 us) | 517 |
| repetition L=25 d=3 dep1 p=0.001 | 267 ns (267 ns - 268 ns) | 168 us (166 us - 172 us) | 628 |
| unrotated L=3 d=3 dep1 p=0.001 | 59.8 ns (59.4 ns - 60 ns) | 16 us (16 us - 16 us) | 268 |
| unrotated L=5 d=3 dep1 p=0.001 | 294 ns (293 ns - 295 ns) | 84.7 us (84.6 us - 85 us) | 289 |
| unrotated L=7 d=3 dep1 p=0.001 | 883 ns (882 ns - 886 ns) | 337 us (337 us - 338 us) | 382 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 181 ns (180 ns - 182 ns) | 10.1 us (10 us - 10.1 us) | 55.7 |
| rotated L=5 d=3 dep1 p=0.001 | 794 ns (793 ns - 795 ns) | 45.5 us (45.3 us - 45.6 us) | 57.3 |
| rotated L=7 d=3 dep1 p=0.001 | 2.19 us (2.19 us - 2.19 us) | 142 us (142 us - 143 us) | 64.9 |
| rotated L=9 d=3 dep1 p=0.001 | 4.86 us (4.86 us - 4.87 us) | 422 us (420 us - 425 us) | 86.7 |
| rotated L=11 d=3 dep1 p=0.001 | 8.82 us (8.82 us - 8.82 us) | 844 us (842 us - 848 us) | 95.7 |
| rotated L=13 d=3 dep1 p=0.001 | 14.5 us (14.5 us - 14.5 us) | 1.61 ms (1.61 ms - 1.61 ms) | 111 |
| repetition L=3 d=3 dep1 p=0.001 | 35.8 ns (35.5 ns - 38 ns) | 1.91 us (1.91 us - 1.92 us) | 53.4 |
| repetition L=5 d=3 dep1 p=0.001 | 95 ns (94.7 ns - 96.1 ns) | 6.01 us (5.99 us - 6.02 us) | 63.3 |
| repetition L=9 d=3 dep1 p=0.001 | 320 ns (320 ns - 322 ns) | 17.8 us (17.8 us - 17.8 us) | 55.6 |
| repetition L=13 d=3 dep1 p=0.001 | 671 ns (671 ns - 672 ns) | 34.1 us (34 us - 34.2 us) | 50.8 |
| repetition L=17 d=3 dep1 p=0.001 | 1.17 us (1.17 us - 1.17 us) | 59.1 us (59 us - 59.3 us) | 50.6 |
| repetition L=25 d=3 dep1 p=0.001 | 2.51 us (2.51 us - 2.52 us) | 156 us (156 us - 156 us) | 62.1 |
| unrotated L=3 d=3 dep1 p=0.001 | 260 ns (260 ns - 261 ns) | 15.8 us (15.8 us - 15.8 us) | 60.8 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.33 us (1.33 us - 1.33 us) | 83.7 us (83.4 us - 84.7 us) | 62.8 |
| unrotated L=7 d=3 dep1 p=0.001 | 4.07 us (4.07 us - 4.08 us) | 347 us (347 us - 347 us) | 85.2 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 213 us (202 us - 225 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 911 us (901 us - 919 us) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 2.57 ms (2.56 ms - 2.58 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 5.74 ms (5.42 ms - 5.83 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 11.2 ms (11.2 ms - 11.7 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 19.9 ms (19.7 ms - 20.2 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 67.6 us (66 us - 74.6 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 136 us (131 us - 146 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 356 us (348 us - 377 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 705 us (694 us - 724 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 1.18 ms (1.18 ms - 1.18 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 2.48 ms (2.48 ms - 2.5 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 304 us (298 us - 322 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.51 ms (1.5 ms - 1.53 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 4.44 ms (4.42 ms - 4.53 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 48.5 us (46.1 us - 52.7 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 205 us (202 us - 566 us) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 551 us (548 us - 555 us) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 1.22 ms (1.21 ms - 1.28 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 2.23 ms (2.22 ms - 2.24 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 3.97 ms (3.81 ms - 4.04 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 27.7 us (26.3 us - 29.3 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 34.3 us (33.3 us - 36 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 70.4 us (68.9 us - 72.4 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 115 us (115 us - 117 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 179 us (175 us - 179 us) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 352 us (349 us - 362 us) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 82.5 us (79.7 us - 84.3 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 345 us (341 us - 777 us) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 989 us (978 us - 1.04 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 21.4 ns (21.4 ns - 22.2 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 104 ns (103 ns - 105 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 260 ns (259 ns - 260 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 532 ns (531 ns - 533 ns) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 1.15 us (1.15 us - 1.15 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 1.86 us (1.85 us - 1.86 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 5.42 ns (5.4 ns - 5.46 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 10.7 ns (10.6 ns - 10.9 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 40.1 ns (39.9 ns - 40.2 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 79.8 ns (79.5 ns - 80.4 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 144 ns (144 ns - 145 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 289 ns (286 ns - 290 ns) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 30.9 ns (30.9 ns - 31 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 164 ns (164 ns - 165 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 446 ns (445 ns - 450 ns) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 494 us (490 us - 695 us) | 2.11 ms (2.1 ms - 2.11 ms) | 4.26 |
| rotated L=5 d=5 dep1 p=0.001 | 498 us (493 us - 607 us) | 2.07 ms (2.07 ms - 2.1 ms) | 4.17 |
| rotated L=5 d=7 dep1 p=0.001 | 510 us (504 us - 706 us) | 2.06 ms (2.05 ms - 2.1 ms) | 4.05 |
| rotated L=5 d=11 dep1 p=0.001 | 520 us (512 us - 708 us) | 2.08 ms (2.06 ms - 2.15 ms) | 4.01 |
| rotated L=5 d=13 dep1 p=0.001 | 506 us (483 us - 528 us) | 2.1 ms (2.09 ms - 2.11 ms) | 4.15 |
| rotated L=5 d=31 dep1 p=0.001 | 503 us (488 us - 704 us) | 2.19 ms (2.19 ms - 2.22 ms) | 4.36 |
| rotated L=5 d=127 dep1 p=0.001 | 504 us (503 us - 708 us) | 3.96 ms (3.95 ms - 4.27 ms) | 7.85 |
| rotated L=5 d=257 dep1 p=0.001 | 496 us (493 us - 716 us) | 11.3 ms (11.3 ms - 11.7 ms) | 22.7 |
| rotated L=5 d=1031 dep1 p=0.001 | 499 us (495 us - 526 us) | 163 ms (161 ms - 165 ms) | 326 |
| rotated L=5 d=65537 dep1 p=0.001 | 511 us (507 us - 520 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 515 us (506 us - 714 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 526 us (522 us - 532 us) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 459 us (453 us - 469 us) | 24.8 ms (24.8 ms - 24.9 ms) | 54.1 |
| rotated L=5 d=5 dep1 p=0.001 | 450 us (444 us - 459 us) | 25.8 ms (25.8 ms - 25.9 ms) | 57.4 |
| rotated L=5 d=7 dep1 p=0.001 | 448 us (442 us - 455 us) | 27.2 ms (27.1 ms - 27.2 ms) | 60.6 |
| rotated L=5 d=11 dep1 p=0.001 | 451 us (447 us - 459 us) | 28.6 ms (28.6 ms - 28.7 ms) | 63.6 |
| rotated L=5 d=13 dep1 p=0.001 | 451 us (445 us - 458 us) | 28.8 ms (28.7 ms - 28.8 ms) | 63.8 |
| rotated L=5 d=31 dep1 p=0.001 | 453 us (446 us - 512 us) | 32.6 ms (32.5 ms - 32.7 ms) | 71.9 |
| rotated L=5 d=127 dep1 p=0.001 | 455 us (454 us - 481 us) | 37.7 ms (37.7 ms - 37.8 ms) | 83 |
| rotated L=5 d=257 dep1 p=0.001 | 464 us (459 us - 475 us) | 34 ms (34 ms - 34.1 ms) | 73.2 |
| rotated L=5 d=1031 dep1 p=0.001 | 464 us (458 us - 475 us) | 38.7 ms (38.6 ms - 39.4 ms) | 83.3 |
| rotated L=5 d=65537 dep1 p=0.001 | 487 us (478 us - 495 us) | 35 ms (35 ms - 35.2 ms) | 71.8 |
| rotated L=5 d=1000003 dep1 p=0.001 | 478 us (476 us - 487 us) | 45.5 ms (45.5 ms - 45.8 ms) | 95.3 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 586 us (581 us - 597 us) | 79.6 ms (79.4 ms - 79.8 ms) | 136 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 996 us (988 us - 1.29 ms) | 76.1 ms (76 ms - 76.7 ms) | 76.5 |
| rotated L=5 d=5 dep1 p=0.001 | 997 us (986 us - 1.04 ms) | 77.8 ms (77.6 ms - 78 ms) | 78 |
| rotated L=5 d=7 dep1 p=0.001 | 943 us (931 us - 979 us) | 77.8 ms (77.3 ms - 78 ms) | 82.5 |
| rotated L=5 d=11 dep1 p=0.001 | 937 us (928 us - 970 us) | 82 ms (81.6 ms - 82.5 ms) | 87.5 |
| rotated L=5 d=13 dep1 p=0.001 | 943 us (933 us - 984 us) | 81.2 ms (81.2 ms - 81.3 ms) | 86.2 |
| rotated L=5 d=31 dep1 p=0.001 | 941 us (926 us - 947 us) | 94 ms (93.8 ms - 94.1 ms) | 99.9 |
| rotated L=5 d=127 dep1 p=0.001 | 948 us (941 us - 962 us) | 252 ms (251 ms - 253 ms) | 265 |
| rotated L=5 d=257 dep1 p=0.001 | 1.03 ms (1.01 ms - 1.04 ms) | 741 ms (741 ms - 742 ms) | 721 |
| rotated L=5 d=1031 dep1 p=0.001 | 954 us (944 us - 967 us) | 10.5 s (10.5 s - 10.5 s) | 1.1e+04 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.05 ms (1.04 ms - 1.09 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 993 us (983 us - 1.01 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.08 ms (1.08 ms - 1.09 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 44.9 us (44.8 us - 45.3 us) | 255 |
| rotated L=5 d=5 dep1 p=0.001 | 175 ns (175 ns - 176 ns) | 43.3 us (43 us - 43.7 us) | 247 |
| rotated L=5 d=7 dep1 p=0.001 | 176 ns (176 ns - 180 ns) | 42.7 us (42.7 us - 42.9 us) | 243 |
| rotated L=5 d=11 dep1 p=0.001 | 177 ns (177 ns - 177 ns) | 43.1 us (42.8 us - 43.2 us) | 244 |
| rotated L=5 d=13 dep1 p=0.001 | 176 ns (176 ns - 176 ns) | 43.4 us (43.4 us - 43.9 us) | 247 |
| rotated L=5 d=31 dep1 p=0.001 | 177 ns (177 ns - 178 ns) | 49.9 us (49.8 us - 50 us) | 281 |
| rotated L=5 d=127 dep1 p=0.001 | 176 ns (175 ns - 176 ns) | 56.9 us (56.8 us - 57.1 us) | 324 |
| rotated L=5 d=257 dep1 p=0.001 | 185 ns (185 ns - 186 ns) | 137 us (137 us - 138 us) | 742 |
| rotated L=5 d=1031 dep1 p=0.001 | 185 ns (184 ns - 185 ns) | 2.62 ms (2.62 ms - 2.64 ms) | 1.42e+04 |
| rotated L=5 d=65537 dep1 p=0.001 | 209 ns (209 ns - 211 ns) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 216 ns (215 ns - 216 ns) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 209 ns (209 ns - 209 ns) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 794 ns (793 ns - 795 ns) | 45.5 us (45.3 us - 45.6 us) | 57.3 |
| rotated L=5 d=5 dep1 p=0.001 | 1.28 us (1.28 us - 1.31 us) | 44 us (43.5 us - 44.3 us) | 34.4 |
| rotated L=5 d=7 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 43.7 us (43.7 us - 43.8 us) | 34.4 |
| rotated L=5 d=11 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 43.3 us (43.3 us - 43.4 us) | 34.2 |
| rotated L=5 d=13 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 44.1 us (43.9 us - 44.1 us) | 34.7 |
| rotated L=5 d=31 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 49 us (49 us - 49.2 us) | 38.5 |
| rotated L=5 d=127 dep1 p=0.001 | 1.31 us (1.29 us - 1.31 us) | 55.6 us (55.5 us - 55.8 us) | 42.4 |
| rotated L=5 d=257 dep1 p=0.001 | 1.27 us (1.27 us - 1.31 us) | 137 us (137 us - 137 us) | 108 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.31 us (1.31 us - 1.32 us) | 2.62 ms (2.62 ms - 2.62 ms) | 1.99e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.34 us (1.34 us - 1.37 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.35 us (1.35 us - 1.36 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.36 us (1.35 us - 1.36 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 911 us (901 us - 919 us) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 1.17 ms (1.16 ms - 1.18 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 894 us (883 us - 912 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 888 us (877 us - 903 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 893 us (885 us - 906 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 899 us (894 us - 914 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 894 us (891 us - 901 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 1.18 ms (1.17 ms - 1.2 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 925 us (921 us - 927 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 1.22 ms (1.21 ms - 1.24 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 960 us (955 us - 972 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.02 ms (997 us - 1.03 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 205 us (202 us - 566 us) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 261 us (260 us - 481 us) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 220 us (219 us - 223 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 222 us (220 us - 229 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 222 us (220 us - 227 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 222 us (221 us - 223 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 220 us (218 us - 221 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 267 us (259 us - 477 us) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 224 us (220 us - 228 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 263 us (260 us - 470 us) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 222 us (221 us - 229 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 228 us (225 us - 229 us) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 104 ns (103 ns - 105 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 90.7 ns (90.3 ns - 90.9 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 88.9 ns (88.9 ns - 89.2 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 88.4 ns (88.2 ns - 88.4 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 88.4 ns (88.2 ns - 88.7 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 88.5 ns (88.2 ns - 88.6 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 88.4 ns (88.4 ns - 88.6 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 99.5 ns (99.4 ns - 100 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 99.6 ns (99.5 ns - 99.9 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 123 ns (123 ns - 124 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 124 ns (124 ns - 124 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 124 ns (124 ns - 124 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 112 ns (112 ns - 113 ns) | 15.1 us (15.1 us - 15.1 us) | 135 |
| rotated L=5 d=257 none | 125 ns (124 ns - 125 ns) | 14.5 us (14.4 us - 14.5 us) | 116 |
| rotated L=5 d=65537 none | 150 ns (149 ns - 150 ns) | 14.4 us (14.3 us - 14.4 us) | 96.1 |
| rotated L=5 d=1000003 none | 155 ns (155 ns - 155 ns) | 14.6 us (14.5 us - 14.6 us) | 94 |
| rotated L=5 d=2147483629 none | 150 ns (150 ns - 151 ns) | 15.7 us (15.7 us - 15.8 us) | 105 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 689 ns (689 ns - 690 ns) | 13.6 us (13.6 us - 13.7 us) | 19.8 |
| rotated L=5 d=257 none | 1.04 us (1.04 us - 1.04 us) | 13.2 us (13.2 us - 13.2 us) | 12.7 |
| rotated L=5 d=65537 none | 1.08 us (1.08 us - 1.08 us) | 13.2 us (13.2 us - 13.3 us) | 12.3 |
| rotated L=5 d=1000003 none | 1.08 us (1.08 us - 1.08 us) | 13.2 us (13.2 us - 13.2 us) | 12.2 |
| rotated L=5 d=2147483629 none | 1.09 us (1.09 us - 1.09 us) | 14.4 us (14.3 us - 14.4 us) | 13.1 |


### First calls in a warm process

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 1.36 ms | 110 ms |
| rotated L=5 d=3 dep1 p=0.001 | 1.74 ms | 115 ms |
| rotated L=7 d=3 dep1 p=0.001 | 2.78 ms | 114 ms |
| rotated L=9 d=3 dep1 p=0.001 | 4.47 ms | 125 ms |
| rotated L=11 d=3 dep1 p=0.001 | 6.04 ms | 135 ms |
| rotated L=13 d=3 dep1 p=0.001 | 9.38 ms | 153 ms |
| repetition L=3 d=3 dep1 p=0.001 | 1.16 ms | 91.6 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.31 ms | 110 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.57 ms | 112 ms |
| repetition L=13 d=3 dep1 p=0.001 | 1.91 ms | 114 ms |
| repetition L=17 d=3 dep1 p=0.001 | 2.36 ms | 112 ms |
| repetition L=25 d=3 dep1 p=0.001 | 4.18 ms | 127 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 1.41 ms | 110 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 2.02 ms | 114 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 4.09 ms | 122 ms |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 3.04 ms | 156 ms |
| rotated L=5 d=3 dep1 p=0.001 | 3.99 ms | 176 ms |
| rotated L=7 d=3 dep1 p=0.001 | 6.55 ms | 253 ms |
| rotated L=9 d=3 dep1 p=0.001 | 17.5 ms | 411 ms |
| rotated L=11 d=3 dep1 p=0.001 | 66.6 ms | 786 ms |
| rotated L=13 d=3 dep1 p=0.001 | 187 ms | 1.62 s |
| repetition L=3 d=3 dep1 p=0.001 | 2.9 ms | 153 ms |
| repetition L=5 d=3 dep1 p=0.001 | 2.91 ms | 154 ms |
| repetition L=9 d=3 dep1 p=0.001 | 3.34 ms | 160 ms |
| repetition L=13 d=3 dep1 p=0.001 | 3.64 ms | 172 ms |
| repetition L=17 d=3 dep1 p=0.001 | 4.81 ms | 190 ms |
| repetition L=25 d=3 dep1 p=0.001 | 7.34 ms | 274 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3 ms | 160 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 5 ms | 223 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 13.9 ms | 375 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 33.1 ms | 14.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 73.7 ms | 77.1 ms |
| rotated L=7 d=3 dep1 p=0.001 | 61.3 ms | 239 ms |
| rotated L=9 d=3 dep1 p=0.001 | 82.5 ms | 605 ms |
| rotated L=11 d=3 dep1 p=0.001 | 154 ms | 1.35 s |
| rotated L=13 d=3 dep1 p=0.001 | 274 ms | 2.83 s |
| repetition L=3 d=3 dep1 p=0.001 | 32.5 ms | 3.18 ms |
| repetition L=5 d=3 dep1 p=0.001 | 32.6 ms | 8.59 ms |
| repetition L=9 d=3 dep1 p=0.001 | 72 ms | 28.6 ms |
| repetition L=13 d=3 dep1 p=0.001 | 74.6 ms | 62.1 ms |
| repetition L=17 d=3 dep1 p=0.001 | 56.8 ms | 116 ms |
| repetition L=25 d=3 dep1 p=0.001 | 64.8 ms | 277 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 33.2 ms | 23.3 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 75.3 ms | 140 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 73.9 ms | 523 ms |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 750 us | 14.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 3.55 ms | 76.7 ms |
| rotated L=7 d=3 dep1 p=0.001 | 7.99 ms | 236 ms |
| rotated L=9 d=3 dep1 p=0.001 | 25.9 ms | 596 ms |
| rotated L=11 d=3 dep1 p=0.001 | 76 ms | 1.33 s |
| rotated L=13 d=3 dep1 p=0.001 | 212 ms | 2.89 s |
| repetition L=3 d=3 dep1 p=0.001 | 407 us | 2.89 ms |
| repetition L=5 d=3 dep1 p=0.001 | 623 us | 8.56 ms |
| repetition L=9 d=3 dep1 p=0.001 | 6.13 ms | 28.6 ms |
| repetition L=13 d=3 dep1 p=0.001 | 3.22 ms | 61.8 ms |
| repetition L=17 d=3 dep1 p=0.001 | 4.48 ms | 115 ms |
| repetition L=25 d=3 dep1 p=0.001 | 8.66 ms | 274 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 872 us | 23.3 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 4.89 ms | 139 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 16.9 ms | 491 ms |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 47.2 ms | 14.5 ms |
| rotated L=5 d=3 dep1 p=0.001 | 7.69 ms | 76 ms |
| rotated L=7 d=3 dep1 p=0.001 | 10.6 ms | 233 ms |
| rotated L=9 d=3 dep1 p=0.001 | 24 ms | 589 ms |
| rotated L=11 d=3 dep1 p=0.001 | 68.7 ms | 1.31 s |
| rotated L=13 d=3 dep1 p=0.001 | 197 ms | 2.86 s |
| repetition L=3 d=3 dep1 p=0.001 | 40.7 ms | 2.91 ms |
| repetition L=5 d=3 dep1 p=0.001 | 41 ms | 8.46 ms |
| repetition L=9 d=3 dep1 p=0.001 | 302 us | 28 ms |
| repetition L=13 d=3 dep1 p=0.001 | 345 us | 60.7 ms |
| repetition L=17 d=3 dep1 p=0.001 | 398 us | 113 ms |
| repetition L=25 d=3 dep1 p=0.001 | 508 us | 267 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 48.7 ms | 23 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 9.23 ms | 137 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 22.7 ms | 490 ms |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 588 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 1.95 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 4.59 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 8.82 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 15.6 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 26.9 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 277 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 425 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 777 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 1.3 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 2.11 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 3.87 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 766 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 2.87 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 7.85 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 203 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 332 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 662 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 2.16 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 2.34 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 3.93 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 348 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 167 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 199 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 246 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 293 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 873 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 209 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 458 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 1.81 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 15.2 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 16.9 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 20.8 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 26.5 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 38.1 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 56.6 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 14.2 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 15.1 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 15.7 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 16.5 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 17.9 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 21.7 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 15.2 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 17.8 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 25.3 us | not supported |

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.74 ms | 112 ms |
| rotated L=5 d=7 dep1 p=0.001 | 1.74 ms | 115 ms |
| rotated L=5 d=11 dep1 p=0.001 | 1.74 ms | 111 ms |
| rotated L=5 d=13 dep1 p=0.001 | 1.7 ms | 113 ms |
| rotated L=5 d=31 dep1 p=0.001 | 1.72 ms | 110 ms |
| rotated L=5 d=127 dep1 p=0.001 | 1.73 ms | 115 ms |
| rotated L=5 d=257 dep1 p=0.001 | 1.72 ms | 122 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 1.74 ms | 287 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 1.74 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.77 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.75 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 4.07 ms | 178 ms |
| rotated L=5 d=7 dep1 p=0.001 | 4.11 ms | 179 ms |
| rotated L=5 d=11 dep1 p=0.001 | 4.05 ms | 180 ms |
| rotated L=5 d=13 dep1 p=0.001 | 4.02 ms | 181 ms |
| rotated L=5 d=31 dep1 p=0.001 | 4.03 ms | 185 ms |
| rotated L=5 d=127 dep1 p=0.001 | 4.06 ms | 190 ms |
| rotated L=5 d=257 dep1 p=0.001 | 4.07 ms | 182 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 4.09 ms | 187 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 4.09 ms | 191 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 4.33 ms | 204 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 4.22 ms | 235 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 591 ms | 78.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 35.6 ms | 78.3 ms |
| rotated L=5 d=11 dep1 p=0.001 | 35.7 ms | 82.8 ms |
| rotated L=5 d=13 dep1 p=0.001 | 35.8 ms | 82.6 ms |
| rotated L=5 d=31 dep1 p=0.001 | 36.1 ms | 95.5 ms |
| rotated L=5 d=127 dep1 p=0.001 | 36 ms | 254 ms |
| rotated L=5 d=257 dep1 p=0.001 | 589 ms | 742 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 36.2 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 588 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 36.1 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 35.8 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 3.33 ms | 77.9 ms |
| rotated L=5 d=7 dep1 p=0.001 | 3.42 ms | 78.4 ms |
| rotated L=5 d=11 dep1 p=0.001 | 3.28 ms | 82.3 ms |
| rotated L=5 d=13 dep1 p=0.001 | 3.44 ms | 81.9 ms |
| rotated L=5 d=31 dep1 p=0.001 | 3.4 ms | 94.7 ms |
| rotated L=5 d=127 dep1 p=0.001 | 3.25 ms | 253 ms |
| rotated L=5 d=257 dep1 p=0.001 | 3.23 ms | 743 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 3.33 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 3.41 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 3.5 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 3.46 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 8.03 ms | 76.7 ms |
| rotated L=5 d=7 dep1 p=0.001 | 7.24 ms | 77.5 ms |
| rotated L=5 d=11 dep1 p=0.001 | 7.25 ms | 81.9 ms |
| rotated L=5 d=13 dep1 p=0.001 | 7.32 ms | 81 ms |
| rotated L=5 d=31 dep1 p=0.001 | 7.32 ms | 93.3 ms |
| rotated L=5 d=127 dep1 p=0.001 | 7.16 ms | 251 ms |
| rotated L=5 d=257 dep1 p=0.001 | 7.77 ms | 741 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 7.07 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 7.85 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.11 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.19 ms | memory |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.94 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 1.81 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 2.01 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 1.74 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 1.92 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 1.95 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 2.02 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 1.8 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 2.18 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.85 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 2.18 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 400 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 21.7 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 22 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 19.5 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 22.3 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 21.9 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 557 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 19.3 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 390 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 21 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 20.5 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 18.3 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 16.9 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 17.2 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 17.3 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 16.6 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 16.6 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 18 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 17.1 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 17.9 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 17.1 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 17.3 us | not supported |


### Tableau run in detail

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 137 us | 3.64 ms | 221 us |
| rotated L=3 d=65537 none | 33 | int64 | 146 us | 5.92 ms | 254 us |
| rotated L=3 d=1000003 none | 33 | int64 | 145 us | 7.8 ms | 247 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 145 us | 14.4 ms | 370 us |
| repetition L=3 d=65537 none | 9 | int64 | 28.7 us | 1.15 ms | 181 us |
| unrotated L=3 d=65537 none | 49 | int64 | 257 us | 10 ms | 345 us |
| repetition L=3 d=1000003 none | 9 | int64 | 30.1 us | 1.53 ms | 172 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 254 us | 13.4 ms | 326 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 30.2 us | 3.7 ms | 279 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 263 us | 24.6 ms | 437 us |
| rotated L=7 d=65537 none | 385 | int64 | 13.1 ms | 110 ms | 5.13 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 13.2 ms | 141 ms | 4.9 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 13.1 ms | 243 ms | 5 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 154 us | 4.31 ms | 203 us |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.57 ms | 23.2 ms | 1.07 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 10.1 ms | 72 ms | 4.96 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 51.3 ms | 193 ms | 16 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 183 ms | 447 ms | 66 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 570 ms | 920 ms | 189 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 31.8 us | 830 us | 145 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 71 us | 2.49 ms | 172 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 311 us | 8.66 ms | 429 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 1 ms | 19.1 ms | 1.01 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.62 ms | 36.1 ms | 2.24 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 13.2 ms | 90.4 ms | 5.31 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 267 us | 7.09 ms | 258 us |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 4.18 ms | 43.6 ms | 2.4 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 34.6 ms | 165 ms | 11.7 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.56 ms | 24.2 ms | 1.08 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.58 ms | 25.5 ms | 1.09 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.54 ms | 27.2 ms | 1.09 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.54 ms | 27.4 ms | 1.1 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.54 ms | 31 ms | 1.09 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.55 ms | 36.2 ms | 1.1 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.58 ms | 32.5 ms | 1.11 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.58 ms | 37.1 ms | 1.11 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.6 ms | 33.8 ms | 1.11 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 1.65 ms | 44.3 ms | 1.14 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.62 ms | 78 ms | 1.21 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.


| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 2.53 (6 pts) | 3.25 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 5.47 (6 pts) | 3.93 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 4.22 (6 pts) | 3.57 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.02 (6 pts) | 3.48 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.01 (6 pts) | 3.50 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 3.09 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 3.00 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 3.03 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.50 (6 pts) | 1.68 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 1.99 (6 pts) | 2.24 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.20 (6 pts) | 2.13 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 1.74 (6 pts) | 2.03 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.02 (6 pts) | 2.01 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 1.71 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 1.22 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.93 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 2.63 (3 pts) | 3.21 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 5.30 (3 pts) | 3.86 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.51 (3 pts) | 3.59 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.17 (3 pts) | 3.57 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.24 (3 pts) | 3.61 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 3.16 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 2.92 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.16 (3 pts) | - |


| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | 0.00 (12 pts) | 0.64 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | 0.01 (12 pts) | 0.05 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | 0.01 (12 pts) | 0.76 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | 0.01 (12 pts) | 0.55 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | 0.01 (12 pts) | 0.55 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | 0.01 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.02 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.02 (5 pts) | 0.00 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.02 (5 pts) | 0.00 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

![time against L](compare/results/quickqudits_L.png)

![time against q](compare/results/quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')

### sdim setup by input lifetime

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 33.1 ms | 539 us (527 us - 562 us) | 139 us (131 us - 185 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem | 588 us | 213 us (202 us - 225 us) | 114 us (112 us - 123 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 203 us | 48.5 us (46.1 us - 52.7 us) | 37.7 us (36.6 us - 39.3 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 73.7 ms | 996 us (988 us - 1.29 ms) | 174 us (166 us - 211 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem | 1.95 ms | 911 us (901 us - 919 us) | 576 us (573 us - 590 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 332 us | 205 us (202 us - 566 us) | 149 us (146 us - 149 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 61.3 ms | 5.12 ms (5.11 ms - 5.42 ms) | 241 us (225 us - 282 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem | 4.59 ms | 2.57 ms (2.56 ms - 2.58 ms) | 1.73 ms (1.72 ms - 1.74 ms) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 662 us | 551 us (548 us - 555 us) | 352 us (352 us - 354 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 82.5 ms | 20.3 ms (20.3 ms - 21.1 ms) | 341 us (327 us - 397 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem | 8.82 ms | 5.74 ms (5.42 ms - 5.83 ms) | 3.62 ms (3.6 ms - 3.92 ms) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 2.16 ms | 1.22 ms (1.21 ms - 1.28 ms) | 803 us (796 us - 812 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | frame_compile | 154 ms | 77.3 ms (77.1 ms - 78.7 ms) | 492 us (483 us - 548 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem | 15.6 ms | 11.2 ms (11.2 ms - 11.7 ms) | 6.72 ms (6.7 ms - 7.49 ms) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem_compile | 2.34 ms | 2.23 ms (2.22 ms - 2.24 ms) | 1.47 ms (1.47 ms - 1.48 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 274 ms | 212 ms (211 ms - 212 ms) | 736 us (705 us - 815 us) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem | 26.9 ms | 19.9 ms (19.7 ms - 20.2 ms) | 12.4 ms (12.3 ms - 14.2 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 3.93 ms | 3.97 ms (3.81 ms - 4.04 ms) | 2.5 ms (2.49 ms - 2.51 ms) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 32.5 ms | 399 us (375 us - 409 us) | 101 us (91.6 us - 138 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem | 277 us | 67.6 us (66 us - 74.6 us) | 27.2 us (25.2 us - 32.9 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 348 us | 27.7 us (26.3 us - 29.3 us) | 18.3 us (17.6 us - 19.8 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 32.6 ms | 447 us (435 us - 466 us) | 103 us (97.1 us - 135 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem | 425 us | 136 us (131 us - 146 us) | 66.8 us (63.7 us - 77.4 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 167 us | 34.3 us (33.3 us - 36 us) | 26.9 us (23.7 us - 149 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 72 ms | 418 us (409 us - 432 us) | 150 us (127 us - 185 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem | 777 us | 356 us (348 us - 377 us) | 209 us (200 us - 861 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 199 us | 70.4 us (68.9 us - 72.4 us) | 42.8 us (41.6 us - 44.2 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 74.6 ms | 855 us (846 us - 877 us) | 130 us (125 us - 164 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem | 1.3 ms | 705 us (694 us - 724 us) | 422 us (418 us - 530 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 246 us | 115 us (115 us - 117 us) | 71.9 us (71.1 us - 72.7 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | frame_compile | 56.8 ms | 2.03 ms (2.02 ms - 2.08 ms) | 154 us (148 us - 194 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem | 2.11 ms | 1.18 ms (1.18 ms - 1.18 ms) | 728 us (726 us - 770 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem_compile | 293 us | 179 us (175 us - 179 us) | 112 us (111 us - 115 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | frame_compile | 64.8 ms | 6.16 ms (6.15 ms - 6.21 ms) | 199 us (194 us - 236 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem | 3.87 ms | 2.48 ms (2.48 ms - 2.5 ms) | 1.58 ms (1.57 ms - 1.79 ms) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem_compile | 873 us | 352 us (349 us - 362 us) | 221 us (220 us - 222 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 33.2 ms | 635 us (619 us - 651 us) | 148 us (141 us - 184 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem | 766 us | 304 us (298 us - 322 us) | 177 us (176 us - 187 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 209 us | 82.5 us (79.7 us - 84.3 us) | 52.9 us (51.3 us - 53.3 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 75.3 ms | 2.16 ms (2.14 ms - 2.25 ms) | 206 us (197 us - 237 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem | 2.87 ms | 1.51 ms (1.5 ms - 1.53 ms) | 1 ms (995 us - 1.14 ms) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 458 us | 345 us (341 us - 777 us) | 220 us (218 us - 249 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 73.9 ms | 13.5 ms (13.4 ms - 15.4 ms) | 304 us (297 us - 346 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem | 7.85 ms | 4.44 ms (4.42 ms - 4.53 ms) | 3.02 ms (3.01 ms - 3.27 ms) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 1.81 ms | 989 us (978 us - 1.04 ms) | 652 us (648 us - 665 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | frame_compile | 591 ms | 997 us (986 us - 1.04 ms) | 178 us (164 us - 194 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem | 1.94 ms | 1.17 ms (1.16 ms - 1.18 ms) | 813 us (810 us - 904 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem_compile | 400 us | 261 us (260 us - 481 us) | 169 us (168 us - 170 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | frame_compile | 35.6 ms | 943 us (931 us - 979 us) | 146 us (140 us - 180 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem | 1.81 ms | 894 us (883 us - 912 us) | 574 us (571 us - 687 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem_compile | 21.7 ms | 220 us (219 us - 223 us) | 142 us (141 us - 143 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | frame_compile | 35.7 ms | 937 us (928 us - 970 us) | 149 us (142 us - 174 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem | 2.01 ms | 888 us (877 us - 903 us) | 566 us (564 us - 680 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem_compile | 22 ms | 222 us (220 us - 229 us) | 144 us (142 us - 149 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | frame_compile | 35.8 ms | 943 us (933 us - 984 us) | 151 us (143 us - 177 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem | 1.74 ms | 893 us (885 us - 906 us) | 576 us (569 us - 688 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem_compile | 19.5 ms | 222 us (220 us - 227 us) | 143 us (141 us - 144 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | frame_compile | 36.1 ms | 941 us (926 us - 947 us) | 138 us (130 us - 163 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem | 1.92 ms | 899 us (894 us - 914 us) | 574 us (571 us - 689 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem_compile | 22.3 ms | 222 us (221 us - 223 us) | 143 us (141 us - 150 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | frame_compile | 36 ms | 948 us (941 us - 962 us) | 146 us (135 us - 169 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem | 1.95 ms | 894 us (891 us - 901 us) | 591 us (586 us - 715 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem_compile | 21.9 ms | 220 us (218 us - 221 us) | 141 us (139 us - 142 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | frame_compile | 589 ms | 1.03 ms (1.01 ms - 1.04 ms) | 189 us (176 us - 211 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem | 2.02 ms | 1.18 ms (1.17 ms - 1.2 ms) | 823 us (819 us - 912 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem_compile | 557 us | 267 us (259 us - 477 us) | 170 us (168 us - 170 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | frame_compile | 36.2 ms | 954 us (944 us - 967 us) | 170 us (154 us - 184 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem | 1.8 ms | 925 us (921 us - 927 us) | 605 us (602 us - 715 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem_compile | 19.3 ms | 224 us (220 us - 228 us) | 146 us (144 us - 165 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | frame_compile | 588 ms | 1.05 ms (1.04 ms - 1.09 ms) | 201 us (187 us - 223 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem | 2.18 ms | 1.22 ms (1.21 ms - 1.24 ms) | 872 us (867 us - 978 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem_compile | 390 us | 263 us (260 us - 470 us) | 170 us (167 us - 171 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | frame_compile | 36.1 ms | 993 us (983 us - 1.01 ms) | 165 us (151 us - 187 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem | 1.85 ms | 960 us (955 us - 972 us) | 641 us (632 us - 752 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem_compile | 21 ms | 222 us (221 us - 229 us) | 142 us (140 us - 142 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | frame_compile | 35.8 ms | 1.08 ms (1.08 ms - 1.09 ms) | 204 us (198 us - 237 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem | 2.18 ms | 1.02 ms (997 us - 1.03 ms) | 668 us (666 us - 787 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem_compile | 20.5 ms | 228 us (225 us - 229 us) | 148 us (146 us - 149 us) |
<!-- END suite:quickqudits -->
