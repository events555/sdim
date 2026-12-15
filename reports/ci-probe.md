# ci-probe: preparing ONE deliberate GitHub Actions run of the WP7 release candidate

## Timing fix (FINAL, 07:05 PST): `wp7-timing-fix` = 2c7315229464138a5e311a35fc6bf502bf6acaf0 (v3, test files only)

`FINAL-HEAD t35 ci-probe-2 timing-fix: v2 exponent test + v3 law-oracle refusal windows, A/B proof on macOS Intel run 3, no further trigger 2c7315229464138a5e311a35fc6bf502bf6acaf0`

`FINAL-HEAD t32 ci-probe-2 timing-fix: v2 (63fe74f) = interleaved best-of-11 exponent test with up to 4 batches, wall clock; pooled A/B old 4/90 + 1/90 on macOS arm64/Intel, v2 0/30 on every leg; superseded by 2c73152 (adds the law refusal windows, test files only) 63fe74f37bef7659461a6c26baaae9150904afe4`

This report, `READING-THE-RUN.md` section 12, the run data and the control outputs are on `wp7-ci-probe-2` (ed46f59, `[skip ci]`, only `reports/` added).
`wp7-timing-fix` is a fast-forward chain on `origin/wp7-merge-b24` 833185b: 4082c49 (v1) -> 63fe74f (v2) -> **2c73152 (v3)**,
pushed 07:04 PST, `[skip ci]`, trailer present. Against b24 it changes `tests/test_dem_tables.py` and `tests/test_law_oracle.py`
only (89 insertions, 56 deletions); no bound, parametrization, later assertion or environment switch is changed.

### v3 (the request of 15:00Z): the law-oracle refusal windows

The window of `test_refuses_a_long_repetition_code_quickly` is the call `law.circuit_law(circuit)` (2.4 ms warm, 70 ms on its
first call, login01 Python 3.13) against `time_budget(0.5)`. Five windows in `tests/test_law_oracle.py` had this shape (wall clock,
one call, 0.5 s): `test_refuses_large_channels_before_building_them`, `test_refuses_a_long_repetition_code_quickly`,
`test_refuses_a_long_noise_chain_before_propagating` (two windows), `test_refuses_convolutions_that_cost_too_much`. Warm costs on
login01 (best, worst of 5): channels 0.5 ms (0.7), repetition code 2.4 ms (70 ms first), noise chain 9.5 ms (53 ms first), late noise
1.8 ms (3.2), convolutions 0.35 ms (0.37). Change (one helper, `best_cpu_time(window, repeats=3)` in the test file): each window
becomes a local function `refuse*()` that is run three times, timed with `cpu_clock` from `tests/_timing.py` (CPU time on
Linux and macOS, wall time on Windows, as documented there), and the shortest of the three is compared with the unchanged
`time_budget(0.5)`. cpu_clock alone leaves Windows on wall time and a stalled call there still fails; best-of-3 alone still sees a
stall that lasts three calls; both together: a stall must hit all three runs (wall) or the CPU time of all three (Linux/macOS).
`test_expression_cost_does_not_grow_with_the_record_count` is NOT changed in v3 (v2: wall clock, best of three): its negative
control is a sleep, which CPU time does not see (a cpu_clock version would pass the 1.5 s sleep).

Verification (login01, the t31 wheel venv; commands in `ci-probe.d/timing-fix/ctl_plugin.py` mode `CTL=refusal` and
`.copilot/.../timing2/v3/controls.sh`; outputs `ci-probe.d/timing-fix/ctl3-*.txt`). PREV = 63fe74f file, NEW = v3:
- `pytest -p no:cacheprovider tests/test_law_oracle.py`: `105 passed, 7 skipped in 3.97s`. Unmodified sdim, the five timing
  tests in 20 fresh processes: `5 passed, 107 deselected` 20 of 20 (`ctl3-rep20.txt`).
- Refusal after preparation, simulated (every refusing call first burns 0.7 s of CPU), one fresh process per test: PREV fails
  4 of 4 (`assert (318579.41 - 318578.67) < 0.5` ...), NEW fails 4 of 4 (`assert 0.7025835239999996 < 0.5`, `1.4128 < 0.5`,
  `0.7005 < 0.5`, `15.40 < 0.5`).
- Refusal after the REAL preparation (`circuit_law` first runs `_walk` and `_check_deterministic`, 68 s here, repetition test):
  PREV `1 failed in 70.54s`; NEW `assert 68.015040526 < 0.5`, `1 failed in 209.26s` (`ctl3-prepare.txt`). Note: `_walk` alone
  costs 0.22 s, which stays under the 0.5 s window, so the window detects the determinism check (67.6 s) before the size
  check, not `_walk` before it (true of PREV as well).
- One stalled call (the first call of each function sleeps 1.6 s, then the process is normal): PREV fails 3 of 4 (the
  convolutions test makes its first `dem_law` call outside its window, so it does not see the stall), NEW passes 4 of 4. The same
  with 1.6 s of CPU work on the first call (a stall that cpu_clock counts, and the Windows case): PREV 3 of 4 fail, NEW 4 of 4 pass
  (best-of-3 carries it).
- Expression-cost test, `CTL=sleep` (1.5 s per `propagate_fault`): `E assert 1.618633005011361 < 1.0`, `1 failed in 5.05s`.
- Not done: a hosted run of the six windows. The v3 tests are not on `wp7-probe-timing2`, and my stopping rule (three runs)
  is used up; one trigger on that branch (v3 tests copied in, no new tooling) would sample the macOS legs for 6 windows
  x 30 fresh processes if you want it.

### Survey: other wall-clock windows around millisecond calls (not changed)

Nothing else in `tests/` has a window <= 0.5 s. Windows of 1 s or 2 s, wall clock, around calls that cost milliseconds:
`test_composite_tableau.py:451` `test_prime_check_is_fast` (`time.time()`, 1.0 s), `test_dem_table_lines.py:263`
`test_large_dimension_lines` (1.0 s, test total 0.05 s), `:284` `test_large_dimension_costs_the_rows_and_not_d` (2.0 s, test total
0.11-0.26 s), `:305` (1.0 s), `:414` (1.0 s refusals), `test_dem_table_sampler.py:91` (1.0 s, alias table of 1e5 rows: test
total 0.04 s), `test_dem_tables.py:991` `test_large_dimension_refusals_cost_nothing` (1.0 s). Margin 4x-50x on a quiet node
(the law windows had 200x and still tripped once). Windows of >= 5 s are not listed. The tests that already use `cpu_clock`:
`test_dem_backward.py`, `test_dem_fast_paths.py`, `test_dem_robustness.py`. The five wall-clock windows of 1 s are candidates for the same
helper if one more trip appears; I did not touch them.

### Run 3 (49564241034, 14:33Z, v2 in `tests/`, probe branch a0e1709): raw data first

All five legs green, `continue-on-error`; job minutes: macos-arm64 7.3, linux-aarch64 12.3, windows-msvc 12.7, linux-x86_64 13.2,
macos-intel 14.7 (7 of 30 rounds, windows-msvc 19 of 30, the others 30). Data: `ci-probe.d/timing-fix/run3-49564241034/`.
A/B invocations with a failed test / invocations, one fresh pytest process per invocation, two exponent cases + the law test each
(old = b24 files, v1 = 4082c49, new = v2 = 63fe74f):

| leg | run 3 old | run 3 v1 | run 3 new (v2) | pooled old (3 runs) | pooled v1 (3 runs) | pooled v2 |
|---|---|---|---|---|---|---|
| macos-arm64 | 0/30 | 0/30 | 0/30 | 4/90 (cases 5/270) | 1/90 (cases 2/270) | 0/30 (cases 0/90) |
| macos-intel | **1/30** | 0/30 | 0/30 | 1/90 | 0/90 | 0/30 |
| windows-msvc | 0/30 | 0/30 | 0/30 | 0/90 | 0/90 | 0/30 |
| linux-x86_64 | 0/30 | 0/30 | 0/30 | 0/90 | 0/90 | 0/30 |
| linux-aarch64 | 0/30 | 0/30 | 0/30 | 0/90 | 0/90 | 0/30 |

(Pooled with `ci-probe.d/pool_ab.py run1=v1 run2=v1 run3`; runs 1 and 2 had `old` and `new` = v1 only.)

**The proof requested** (old fails, a fix passes, same round): macOS Intel run 3, round 4: old `[3-False]` failed with
`AssertionError: (0.001565337000101863, 0.030987323999966065, 1.439946283481111)` (exponent 1.44 against 1.35; `1 failed, 2 passed in
1.24s`); v1 passed (`3.24 s`) and v2 passed (`4.87 s`) in the same round, immediately before it (rotation of the order in round 4: v1,
v2, old). Together with macOS arm64 run 2 (old failed in rounds 0, 13, 27, 29; v1 passed rounds 0, 13, 29 and failed round 27,
a stall longer than one batch, the case v2 was built for) that is four old failures in which a fix passed the same round (arm64
run 2 rounds 0, 13, 29 for v1; Intel run 3 round 4 for v1 and v2), and one (arm64 round 27) in which v1 failed too. v2 has 0 failures in 30 invocations (90 cases) on every leg, all in run 3, a calm
run on macOS arm64 (old 0/30 there): so v2 on arm64 has no failing-old round of its own; its evidence is the Intel round, the
design (tests below) and the synthetic stall.

**Synthetic transient stall (the arm64 round-27 case)**: `CTL=quad CTL_EPISODE=2.5 CTL_SCALE=0.5` adds O(n^2) work to
`from_circuit` only during 2.5 s after its first call (`ctl_plugin.py`, `ctl2-episode.txt`): v1 `E AssertionError:
(0.006513579981401563, 0.16617399401729926, 1.5622951920953563)`, `1 failed in 2.25s`; v2 `1 passed in 3.41s` and `1 passed in 3.53s`;
v2 with a stall that does not end (no episode): `AssertionError: (0.006172282970510423, 0.15090176201192662, 1.5417552850379848)`,
`1 failed in 10.86s`. Older controls of v2 (quadratic stand-in fails near exponent 2; 1.5 s sleep per `propagate_fault` fails;
unmodified sdim 20 of 20) are in the next section.

**Estimator I recommend**: the v2 exponent test (interleaved small/large rounds, best of 11 per size, up to four batches with a 1 s
pause, wall clock, no cpu_clock: the variants phase found no difference between wall and cpu on any leg) and, for the law oracle,
the expression-cost test with three wall-clock calls and the v3 `best_cpu_time` windows for the refusals. The variants phase of run 3
(30 fresh processes per series) had 0 over the limit on every leg for every series; macOS arm64 interleaved wall N11 max 0.9987
(sequential N3 max 1.10), macOS Intel interleaved N11 max 1.019 (sequential N3 1.281).

**Fork repeats, run 3** (`test_circuit_bulk.py -k fork`, 20 fresh processes): 0 failures on linux-x86_64, linux-aarch64, macos-arm64,
macos-intel (Windows has no fork). First invocation 19.9, 17.3, 9.4 and 25.3 s, the others 1.3-3.9 s (the cold numba cache of
section "Fork repeats" below, which stays an open item for the test file `test_circuit_bulk.py`: warm the kernels in the parent
before the fork, or lengthen the alarm; macOS Intel run 2 failed once with wait status 14 on its first invocation).

## Timing fix v1/v2 detail (b24 + pyver; written after probe run 2, 06:40 PST)

`ci-probe-2`. Branches (at the time of this section `wp7-timing-fix` was `63fe74f`; it is now `2c73152`, see above): `63fe74f` (v2, parent `4082c49` v1, parent `origin/wp7-merge-b24` 833185b; the
diff of v2 against b24 is `tests/test_dem_tables.py` and `tests/test_law_oracle.py` only, +25/-10). Probe branch `wp7-probe-timing2`
= b24 + `wp7-timing-fix` + the cherry-pick of `wp7-pyver` 194afcf (`tests/test_lazy_imports.py`) + the probe files (`.github/` only).
Runs of `wp7-probe.yml` (PROBE_MODE timing2): run 1 **49555466999** (trigger 13:50:26Z), run 2 **49558650028** (14:06:14Z, trigger
1773181), run 3 **49564241034** (14:33:03Z, trigger a0e1709, three-version A/B; finished, see above). All jobs of the three runs are green (`continue-on-error`).

**A/B of the REAL pytest invocations** (the two plain exponent cases `[3-False]`, `[2147483629-False]` and the law test, one fresh
pytest process per invocation, 30 invocations per version and leg and run, the order alternating inside a round; old = the b24
files, new = v1 `4082c49`: interleaved rounds, best of 11, law best of 3). Cell = invocations with a failed test / invocations.

| leg | run 1 old | run 1 new | run 2 old | run 2 new |
|---|---|---|---|---|
| macos-arm64 | 0/30 | 0/30 | **4/30** | **1/30** |
| macos-intel | 0/30 | 0/30 | 0/30 | 0/30 |
| windows-msvc | 0/30 | 0/30 | 0/30 | 0/30 |
| linux-x86_64 | 0/30 | 0/30 | 0/30 | 0/30 |
| linux-aarch64 | 0/30 | 0/30 | 0/30 | 0/30 |

macos-arm64 run 2, old: failures in rounds 0 (`[3-False]`, exponent 1.837), 13 (`[2147483629-False]`, 1.363), 27 (both: 1.504 and
1.543) and 29 (`[2147483629-False]`, 1.380); the law test passed 60/60 invocations on every version of every leg. New (v1): one
failing invocation, round 27, both cases: exponent 1.567 (t_small 0.95 ms, t_large 24.6 ms) and 1.518 (1.25 ms, 29.2 ms). The
old test failed in that same round, right after the new one (order of round 27: new, then old): the machine was slow for the large
circuit (4x the usual 6.5 ms) for at least the 3 s of those two processes, so the 11 interleaved rounds of one batch (about 0.3 s)
all fell inside it. Interleaving does remove the short-stall failures (rounds 0, 13 and 29 passed under v1: 3 of 4 old failures)
but not a stall of seconds. That is why v2 `63fe74f` repeats the batch (at most 4 batches, pause of 1 s between them, the best times
of all batches kept, stops at the first batch whose exponent is below 1.35). A quadratic step fails every batch (controls below).
Strict proof condition ("old failed, new passed, in the same A/B"): met in rounds 0, 13, 29 of run 2 (old failed, v1 passed in
the same round, adjacent invocations), but v1 also failed in round 27, so v1 alone is not "0 over limit in >= 90 trials".

**Variants phase** (30 fresh processes per series, wall and cpu_clock, sequential best-of-N vs interleaved best-of-N): 0 over the
limit on every leg of runs 1 and 2 (macos-arm64 run 2: seq wall N3 max 1.333, inter wall N11 max 1.111, N15 max 1.093; run 1: 1.193
and 1.069). The variants child measures the same quantity as the test: on login01 its steady-state calls (small circuit 0.62-0.67 ms,
`bis8.py` block/loop/listcomp modes) equal those of a plain script; the 3.6 ms I noted earlier were the first two calls of a fresh
process (2.4-3.5 ms small, about 20 ms large before the steady 6.5 ms), which is what the fresh-trial series is meant to measure. The
variants show the estimators over the same fresh and warm processes, and the A/B of the real invocations is the authoritative series.
Note that the variants phase and the A/B phase run in different minutes of the same job: macos-arm64 run 2 had 0 over the limit in
180+ variant trials of `seq wall N3` (the old estimator) but 5 failed cases in 60 old A/B cases, so the slow phases fell in the A/B
window and the two phases cannot be compared on the same stall. Whether a pytest process is itself more prone (larger heap, collector, assertion
rewriting) than the variants child is untested.

**Fork repeats** (`tests/test_circuit_bulk.py -k fork`, 20 fresh processes, installed wheel): runs 1 and 2: 0/20 failures on linux-x86_64,
linux-aarch64, macos-arm64; **macos-intel run 2: 1/20 failed** (run 0: `test_fork_while_another_thread_runs_a_program[False]`,
`AssertionError: 14` = child killed by SIGALRM after `signal.alarm(20)`, `1 failed, 6 passed, 403 deselected in 34.21s`); run 1 on
macos-intel 0/20. **The slow run is always the first one**: first invocation 9.5-35.4 s, the other 19 invocations 1.3-5.3 s, on every
leg in both runs (run 1: 16.1, 14.9, 9.5, 24.2 s; run 2: 16.3, 18.2, 19.1, 35.4 s). Cause (reproduced on login01 with an empty
`NUMBA_CACHE_DIR`): the first process compiles the numba kernels, `7 passed in 21.35 s` and 105 cache files written, the second
`7 passed in 2.38 s` with the same 105 files. The forked child calls `Program.simulate()` and `sample_measurements(4)` inside
`signal.alarm(20)`, so a cold numba cache on a slow runner can exhaust the 20 s (observed once, macOS Intel). Whether the real
full-suite run has a warm cache by the time `test_circuit_bulk.py` runs I have not measured (earlier test files compile the same
kernels, but the probe did not run them first). The test-side remedy (outside my two files; not applied): run `Program(c).sample_measurements(1)` and
one `simulate()` in the parent before the fork, or give the alarm more than 20 s. A loaded warm node is a different case (sanitize O1).

**Negative controls of v2** (`63fe74f`, the committed test files; plugin `ci-probe.d/timing-fix/ctl_plugin.py`, `PYTHONPATH` the
directory of the plugin, `P=venv313/bin/python`, `F='-P -m pytest -q -p no:cacheprovider --import-mode=append'`; outputs in
`ci-probe.d/timing-fix/ctl2-*.txt`):
- `CTL=sleep $P $F -p ctl_plugin tests/test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count`: `E assert 1.6210492849932052 < 1.0`
  `+ where 1.62... = min([1.6343572149635293, 1.6217544520040974, 1.6210492849932052])`, `1 failed in 5.02s` (1.5 s sleep per `propagate_fault`).
- `CTL=quad CTL_REPEAT=1 $P $F -p ctl_plugin tests/test_dem_tables.py -k 'test_compile_time_is_near_linear and False'`: exponents 1.687
  (`(0.00816, 0.26947, 1.6865)`) and 1.663, `2 failed, 251 deselected in 33.48s` (the batches repeat: 4 batches with pauses, still failing).
  With `CTL_REPEAT=4` (all four cases): 1.597, 1.879, 1.603, 1.871, `4 failed, 249 deselected in 231.96s`.
- Unmodified sdim, the two tests (5 cases) 20 times in a row, fresh processes: `5 passed in 7.59-8.30s` 20 of 20 (`ci-probe.d/timing-fix/rep20-v2.txt`;
  v1: 20 of 20, `rep20.txt`).

Data: `ci-probe.d/timing-fix/run1-49555466999/`, `run2-49558650028/` (`timing-LEG.json.gz` + `.md`); reader: `ci-probe.d/analyze_timing2.py DIR`.

## Timing on hosted runners (t31)

Written 2026-12-15 05:36 PST by `ci-probe-2`. Run **49549094381** of `wp7-probe.yml` on branch `wp7-probe-timing`
(`b37c948` + `dd692ea` the timing mode, `[skip ci]` + `3a5df76` the empty trigger `wp7 probe timing on t31`, the one non-skip push;
triggered 13:17:36Z = 05:17:36 PST, finished 13:28:46Z, 11.2 min, every job success). `git diff --name-only
origin/wp7-merge-t31 3a5df76` lists only `.github/` paths (0 others). Nothing else was triggered; the run needed no approval.
Hosted images: macos-15 (arm64, Python 3.13.17, AppleClang 17), macos-15-intel (x86_64, 3.13.17), windows-latest (MSVC, 3.13.17),
ubuntu-latest (3.13.18, GCC 15.2), ubuntu-24.04-arm (3.13.18, GCC 13.3). Each leg: cp313 wheel (cibuildwheel 4.4.0), install, then
the two real tests once each, then fresh processes of each quantity, serial, no other load (`probe.py timing`, `timing.py`).
**Both real tests passed on all five legs** (`PROBE-TIMING-TEST ... failed=0`; expo 4 passed, law 1 passed). Per-leg limits:
exponent `< 1.35` (a fixed constant: `tests/test_dem_tables.py` line 1082 has no `time_budget`, so `SDIM_TEST_TIME_SCALE` does not
change it), law `time_budget(1.0)` = 1.0 s (the scale does apply).

| leg | fresh runs n | job wall | timing phase | exponent N=3 (the test as it is): runs where the whole test (4 cases) fails | per case [d3 plain, d3 tables, d2147483629 plain, d2147483629 tables] | exponent N=7: whole test fails | law cold, 1st call (median, max; over 1.0 s) | law warm, calls 2-6 (median, max; over) |
|---|---|---|---|---|---|---|---|---|
| macos-arm64 | 30/30 | 7.6 min | 5.8 min | **6/30** | 4, 0, 3, 0 of 30 | **1/30** | 0.099 s, 0.269 s; 0/30 | 0.095, 0.239; 0/150 |
| macos-intel | 11/30 (cut, 392 s) | 10.7 min | 6.8 min | 0/11 | 0, 0, 0, 0 | 0/11 | 0.311, 0.364; 0/11 | 0.301, 0.479; 0/55 |
| windows-msvc | 22/30 (cut, 405 s) | 10.5 min | 6.8 min | 0/22 | 0, 0, 0, 0 | 0/22 | 0.185, 0.212; 0/22 | 0.173, 0.215; 0/110 |
| linux-x86_64 | 30/30 | 6.0 min | 4.1 min | 0/30 | 0, 0, 0, 0 | 0/30 | 0.082, 0.087; 0/30 | 0.077, 0.082; 0/150 |
| linux-aarch64 | 30/30 | 8.2 min | 6.0 min | 0/30 | 0, 0, 0, 0 | 0/30 | 0.123, 0.125; 0/30 | 0.114, 0.117; 0/150 |

Fitted exponents (median / p90 / max over the 4 cases' fresh runs, N=3): macos-arm64 the plain (tables=False) cases 1.16 / 1.37 / 1.59
(d=3) and 1.08 / 1.31 / 1.43 (d=2147483629), the tables cases 1.02-1.03 / 1.10-1.14 / 1.20-1.28; the other four legs medians 0.99-1.15 and
maxima 1.00-1.26 (all in `ci-probe.d/timing-run-49549094381/analysis.txt` and the `PROBE-TIMING` lines). Same-process repeats (`_warm`, 2 trials
per process; any of 4 cases over): macos-arm64 N=3 6/60 and N=7 1/60, macos-intel N=3 1/22 (1.405), windows N=3 1/44 (1.356), the Linux legs 0.
Minutes per leg are all under 15 (job wall above; wheel 0.9-2.4 min, install 0.3-1.4 min); the two cut legs stopped at the 7-minute
budget of the fresh-process rounds (macos-intel needs 35 s per round, windows 18 s, arm64 11 s, linux 8-12 s).

**Reading (data only; the choice between a scale factor and more repeats is the user's).** The exponent test is at risk on
**macos-arm64 only**, and only in the two `tables=False` cases: the test as it is (best of 3) fails in 6 of 30 fresh processes
(20%, 95% interval 8-39%; per case 4/30 and 3/30; the 1.3516 of the t31 quick run is a draw of this kind, the worst here is 1.593), against
0 of 30, 22, 11 and 30 on the other four legs (upper bounds 12-29% for so few runs, so "no risk elsewhere" is not shown for macos-intel). The cause
is visible in the raw samples: on macos-arm64 the first three to four 480-round compiles of a fresh process take 11-32 ms against 5-6 ms in steady
state (e.g. d=2147483629, round 13: 15.1, 20.9, 15.4, 8.7, 5.6, 12.8, 5.3 ms), while the 60-round compile (0.5-0.7 ms steady) is slow only in its first
one or two samples (1.4-3.1 ms), so its best of 3 is nearly steady, `min(first 3)` of the large size stays at 1.6-2.2x the median best-of-3 and the
exponent is inflated by about ln(2)/ln(7.95) = 0.33; best of 7 reaches the steady state in most processes (the repeats in the same process, trials 2-3, fail at N=3 in 6/60 = 10%
against 20% fresh, and at N=7 in 1/60: a start-of-process effect plus ordinary noise). N=7 lowers the failure rate on macos-arm64 from 6/30 to 1/30 (3.3%, 95% interval 0.1-17%, d3-plain 1.379 at round 25), it does
not remove it: it is a large reduction, not a guarantee, and one hosted VM in 11 minutes cannot show the tail. The law-oracle test is **not** at risk in
this run on any leg: 0 over the limit in 30 cold and 150 warm calls on macos-arm64 (max 0.27 s), and no leg's maximum is above 0.48 s, so the
1.35 s of run 49535469049 (b20, full suite, macos-15) is **not reproduced by a fresh process**; whether it comes from the context of the full suite
(a large heap or many live objects before that test) or from a slow VM that day is unverified, and the data here cannot tell. A scale
factor (`SDIM_TEST_TIME_SCALE`) acts on the law test and the other `time_budget` tests but not on the exponent assertion, so for the exponent test the options
are a more robust measurement (more repeats, or a warm-up of the large circuit before timing) or a looser fixed limit (the worst draw here, 1.59, is 18% above 1.35).

Files: `ci-probe.d/timing-run-49549094381/` (`timing-<leg>.json` raw values of every process, `timing-<leg>.md`, `analysis.txt` from
`ci-probe.d/analyze_timing.py`; the same artifacts are in the run as `probe-<leg>`, kept to 2027-03-15), `ci-probe.d/READING-THE-RUN.md` section 11
(how the mode works and how to read it), `ci-probe.d/timing-local/` (the node dry run, no timing claim). Branch tooling: `.github/wp7-probe/timing.py`,
`probe.py` (`PROBE_MODE=timing`), 12 unit tests in `test_probe.py` pass, actionlint 1.7.12 clean.

Session `ci-probe-2`, continuing `ci-probe` (login01, clone `/tmp/ci-probe2/repo`).
Current probe: **v2**, branch `wp7-probe-b20` = `wp7-merge-b20` `d85771704fcfe37e34e5b460948b889aff52a2d5`
plus the probe tooling (only `.github/` differs from b20). v1 = `wp7-probe-b17`
(run 49522287857, all four legs green). Nothing here triggers a run: every commit carries `[skip ci]`; only
loop C pushes the trigger. Evidence lives in `reports/ci-probe.d/` (v2 local run: `ci-probe.d/b20-local/`);
how to read the run: `ci-probe.d/READING-THE-RUN.md` (rewritten for v2).

## BLOCKERS
No probe blocker. Real MSVC/Apple/aarch64 execution remains coordinator-only.
Cleanup residual: predecessor-owned orphan PIDs `1610666` and `1615597` still reference
`/tmp/ci-probe/dryvenv` on login01. This worker did not start them and did not kill them or remove their
environment.

## Status
PROBE READY wp7-probe-t27 6f2cb982e9346cbbae9d37a9a7b6f9d6c747ade0

2026-12-15 04:21 PST (login01 `date`). Quick probe of the newer native code (coordinator task of 04:06 PST).
`wp7-probe-t27` = `wp7-merge-t27` 61121ee + `839988a` (merge of the v2 tooling 4eb97bc: 46f431c..1ab5a0b
plus the b20 merge; not the trigger d883f9f) + `6f2cb98` (the switch), pushed as a new branch at 04:17:21 PST,
no force. The 7 commits not in t27 all end `[skip ci]`; mine carry the Copilot trailer, author Sohan Ghosh
<57604769+Sohan100@users.noreply.github.com>. `git diff --name-only 61121ee 6f2cb98` lists only `.github/`
paths; `.github/workflows/` holds only `wp7-probe.yml`. GitHub lists 0 runs for the branch (04:17). Nothing
triggered; `wp7-probe-b20` and run 49535469049 untouched.

- **Switch:** `env: PROBE_MODE: quick` at the top of `wp7-probe.yml` (`full` = v2 as on b20). A matrix cannot
  read env, so a first job `legs (PROBE_MODE)` prints the matrix (`probe.py matrix`) and `probe` uses
  `fromJSON(needs.legs.outputs.matrix)`; any other value fails the legs job at once (exit 2).
- **Quick = the five main legs only** (windows-msvc, macos-arm64, macos-intel, linux-x86_64,
  linux-aarch64): census/compile/link (`ninja -k 0`), wheel (cibuildwheel 4.4.0, its repair included),
  install, backend, fingerprints `--all-modes --no-fail --q 2 3 --isa-q 2`, the five CI files, and as the
  suite `tests/test_native.py tests/test_native_dem_args.py tests/test_dem*.py` (23 files on t27). Table:
  `(PROBE_MODE=quick)`, estimate `n/a (quick probe)`.
- **Expected wall (not measured):** windows-msvc 15-25 min, macos-arm64 10-15, macos-intel 20-30,
  linux-x86_64 10-15, linux-aarch64 15-30; whole run about 30 min.
- **Local quick run on 6f2cb98 (04:08-04:20 PST, login01, GNU 14.3.0, CMake 3.28.3, fresh uv venv Python
  3.13.16, `UV_LINK_MODE=copy`, the workflow's own PROBE_MODE, no injected test): PASS, no failing id.**
  compile `units=26/26 other=11/11`, link, wheel, install, backend PASS; fingerprints `changed=0 total=1536
  modes=4/4`; five files PASS (test_native 100 passed, 36 skipped); quick suite `files=23 passed=1914
  failed=0 errors=0 skipped=51`; table with the 5 main legs only. Evidence: `ci-probe.d/t27-local/`.
- **Checks:** `test_probe.py` 10/10 OK (the old matrix check replaced by a PROBE_MODE check: switch line,
  matrix of both modes, bad value, quick suite files, quick fingerprint args); against v2's probe.py it
  fails, as it should. actionlint 1.7.12 with shellcheck: clean.
- **Re-basing (one input):** `bash ci-probe.d/rebase_probe.sh <NEW_BASE_SHA> [--push]` in a clean clone: new
  branch `wp7-probe-<short>` = NEW + one `[skip ci]` commit that takes `.github/workflows/wp7-probe.yml`
  and `.github/wp7-probe/` from 6f2cb98 and drops the other workflows; it checks that only `.github/`
  differs, that the tooling is identical, that the 10 checks pass, and refuses an existing branch; it prints
  the trigger, which it never runs. It is an overlay, not a merge, so it works on heads without t27. Tested
  without push on `wp7-merge-t28a` 4b5a339 and `wp7-dem-speed` 0289151 (the merge route conflicts there in
  `native/src/dem_walk.{cpp,hpp}`); shellcheck clean. READING-THE-RUN.md section 10.
- **After it:** remote `wp7-probe-t27` = 6f2cb98 and 0 runs at 04:22 PST (read-only `actions_list`); no
  test branch on origin; staged copies byte-identical to the pushed `.github/`. `/tmp/ci-probe3` (clone,
  venv, caches, actionlint/shellcheck from the CFS archive) removed 04:22:38 PST; no process of mine is left.
  The predecessor's two orphaned processes (1610666, 1615597) and `/tmp/ci-probe/dryvenv`: untouched, for
  loop C. ci-probe-2 STOPPED.

## v2 status (b20, history)
v2 (triggered by loop C as d883f9f, run 49535469049): PROBE READY wp7-probe-b20 4eb97bc9742a2c999944df57e6c8cd04f8eb91a0

2026-12-15 03:49 PST (login01 `date`). History of the branch (all pushes fast-forward, no force, every
commit `[skip ci]`, author Sohan Ghosh, Copilot trailer): built on `wp7-merge-b19` 353af3a (the newest
`wp7-merge-b*` at build time) as 46f431c, ae670e3, 2df2ad8 (cherry-picks `-x` of the b17 probe commits
925d6f2, f72f03a, 023b35d) and 1ab5a0b (v2), pushed 03:43 PST; `wp7-merge-b20` d857717 appeared at about
03:47 (b19 is its ancestor; it changes no `.github/`, `pyproject.toml` or CMake file, and modifies
`native/src/frame_detectors.cpp` without adding a unit), so 03:48:46 PST `4eb97bc` = merge of b20, after
checking that no run existed and the remote head was still 1ab5a0b. `git diff wp7-merge-b20 4eb97bc` touches
only `.github/` (`.github/workflows/` holds only `wp7-probe.yml`); the merge left `.github/` unchanged;
the 10 checks and actionlint pass on it. GitHub lists no run for the branch. Nothing triggered, approved or
re-run.

**Expected wall per leg** (v1 run 49522287857 minutes plus a suite estimate from wheels.yml run 48901025953;
not measured for v2):

| leg | runner | expected wall |
|---|---|---|
| windows-msvc | windows-latest | about 40-50 min (v1 21 + suite 15-28) |
| macos-arm64 | macos-15 | about 25-35 min (v1 14.5 + suite 8-17) |
| macos-intel | macos-15-intel | about 80-95 min (v1 39 + suite 36-55); job timeout 180, phase deadline 150 |
| linux-x86_64 | ubuntu-latest | about 25-35 min (v1 14 + suite 10-21) |
| linux-aarch64 | ubuntu-24.04-arm | about 30-50 min (unmeasured; includes pymatching's source build) |
| 8 other-Python legs | windows-latest, macos-15, macos-15-intel | about 4-9 min each |
| table (every leg) | ubuntu-latest | under 2 min after the last leg |

Suite ranges: the historical Intel cp313 suite (run 48901025953, Dec 11) ran 4440 tests (4411 passed,
29 skipped) in 36 min; b19's suite has 6200 (6135 passed, 65 skipped, standalone run below), so the
upper ends allow about 1.4x. Whole run: about 90-100 min, set by Intel, unless macOS concurrency (7 macOS
jobs; 5 at a time assumed for a free public repo) queues Intel; the main legs come first in the matrix.

Early warning for the real `binary` job (timeout 120): on macos-15-intel it runs three wheels (about 3.5
min each with install), fingerprints (32 min in v1) and this suite (36-55 min), plus the five files of
cp311/cp312: about 80-100 min, against 83.7 min measured in run 48901025953 with the smaller suite. The run's
`PROBE-ESTIMATE leg=macos-intel` line measures this; above about 100, the Intel job's timeout is at risk.
I push nothing more to `wp7-probe-b20` (a later push could race the trigger).

What v2 does (details and how to read each field: `READING-THE-RUN.md` sections 0, 1, 4):
- **Task 1, census fix.** Only units under `<checkout>/native/` are counted (`units`, 26 on b19 and b20); every
  other unit in `compile_commands.json` (nanobind's 11; CMake 4.5's `import std` units std.cc/std.compat.cc
  on GCC 15, std.ixx/std.compat.ixx under `C:\Program Files\...\MSVC\14.52.37025\modules` on MSVC) is
  `other_units`/`other_built`/`other_not_built` and never decides compile. The native-unit test guards
  `ValueError` (other drive = not native). Any census exception now writes `census.json` with `probe_error`
  and compile/link `PROBE-ERROR` instead of a silent NOT-RUN. Offline checks with synthesized
  `compile_commands.json`: `test_census_counts_only_native_units_posix` (full `census()`, GCC std.cc
  scanned-not-built: PASS 2/2, other 1/3) and `test_census_units_windows_other_drive` (ntpath, `C:` units
  against a `D:` checkout; asserts `ntpath.relpath` itself raises). Against v1's probe.py the POSIX check
  fails exactly as the run did (`census()` returns 1, compile FAIL); the Windows check only errors there
  because v1 has no `classify_units`; v1's failing line is `failed.append(os.path.relpath(unit["file"],
  ROOT)...)` (v1 line 257), and `ntpath.relpath` of the MSVC `std.ixx` against `D:\\a\\sdim\\sdim` prints the
  run's message `ValueError: path is on mount 'C:', start on mount 'D:'`. Against v2 both checks pass.
- **Task 2, full suite.** Last phase `suite` on the five cp313 legs: wheels.yml's cp313 command
  (`python -P -m pytest -q -p no:cacheprovider --import-mode=append <checkout>/tests
  --ignore=<checkout>/tests/test_tomography.py`), serial, no `-x`, plus `-rfE --durations=40`, junit
  `junit-suite.xml`, own wall time, limit 75 min (step 85). The summary lists every failing/erroring id with
  its first 5 error lines (50 in markdown, 500 in JSON), the 40 slowest tests and
  passed/failed/errors/skipped; log lines `PROBE-SUITE`, `PROBE-SUITE-FAILURE`, `PROBE-SUITE-ERROR`.
- **Per-phase minutes.** `PROBE-MINUTES leg=... census wheel install pymatching backend fingerprints tests
  suite total`, and in the table job "wall minutes per phase" with a `binary job estimate (timeout 120)` per
  main runner (`PROBE-ESTIMATE`). Intel's and Windows' serial full-suite minutes are the `suite` cells of
  `macos-intel` and `windows-msvc`. The estimate says `n/a` without minutes and marks a lower bound when a
  cp313 phase has none (`missing=...`).
- **Optional legs: done.** Eight separate matrix entries (one failure hides nothing): windows-latest and
  macos-15 cp311/cp312/cp314, macos-15-intel cp311/cp312 (`pyproject.toml` skips `cp314-macosx_x86_64`):
  wheel (cibuildwheel 4.4.0, `CIBW_BUILD=cpXY-*`), install (pytest only), backend, five test files;
  census/fingerprints/suite show `SKIP`. Each is expected at 4-9 min (v1 wheel+install+five files plus
  setup), inside the 15-minute bound; unmeasured.
- **Fifth main leg `linux-aarch64`** on `ubuntu-24.04-arm`: same phases as linux-x86_64 (census with the
  runner's compiler, the cibuildwheel cp313 manylinux_2_28 aarch64 wheel in its container as wheels.yml,
  install, backend (expect `neon`), fingerprints, five files, suite). The label is available to this public
  repository: it ran this repo's `binary` job in run 48901025953 (29.5 min).
- **pymatching, timed.** On both Linux legs `install` first builds pymatching in cibuildwheel's own
  container image (read from build.log's `Starting container image ...`, else
  `quay.io/pypa/manylinux_2_28_<machine>`): `docker run --rm -u UID:GID ... /opt/python/cp313-cp313/bin/python
  -m pip wheel -v --no-deps pymatching`, limit 30 min, then the host installs with `--find-links`. Reported as
  `PROBE-PYMATCHING leg=... rc=... source="built from source"|"wheel from PyPI" seconds=... wheel=...
  image=...`, the install detail, and `minutes.pymatching`. If it fails, host pip tries again itself.
- **Safety.** `kill_tree` raises ValueError for a non-int pid or pid <= 1 before `taskkill`/`killpg`; it is
  the only signalling call in probe.py, the harness and the workflow (grep). Its check mocks `os.killpg` and
  `subprocess.run`, so it signals nothing even when run against v1.
- `continue-on-error` on every diagnostic step; the `table (every leg)` aggregate prints `MISSING` rows for
  absent legs (seen locally for 12 legs).

Validation (03:20-03:58 PST, login01):
- `.github/wp7-probe/test_probe.py`: 10 offline checks, all OK on v2 (python3.11); against v1's probe.py 9
  of 10 fail or error, as they should (only the old checks pass).
- actionlint 1.7.12 with shellcheck: clean. PyYAML parses the 13-row matrix; a check asserts the matrix
  legs equal probe.py's `LEGS`. `.github/workflows/` on the branch holds only `wp7-probe.yml`.
- Local end-to-end dry run of the linux-x86_64 row with [probe_dryrun2.py](ci-probe.d/probe_dryrun2.py)
  (`--quick`, GNU 14.3.0, CMake 3.28.3, cibuildwheel shim = `pip wheel`, `PROBE_SUITE_ARGS="-k test_native"`,
  one injected failing test and one setup error, deleted afterwards): compile PASS `units=26/26 other=11/11`,
  link, wheel, install, backend, fingerprints (0 changed of 1536, quick) and test_native (99/0/0) PASS;
  suite FAIL `passed=486 failed=1 errors=1 skipped=36` listing exactly the two injected ids with their error
  lines and the 40 slowest; all step conclusions success; aggregate with 12 MISSING rows. Repeated on the
  pushed head 4eb97bc (b20, 03:50-03:57 PST): the same (census 26/26, other 11/11; fingerprints 0 of 1536;
  test_native 100/0/0; suite 487 passed plus exactly the two injected ids). Evidence:
  `ci-probe.d/b20-local/` (log, script, records, summary, junit). Login-node minutes are not performance.
- The v1 records of b17 (`ci-probe.d/b17-local/`) pass through v2's `summary`/`aggregate` without error;
  their missing minutes give `n/a`, not 0 (fixed during this check; the re-summarized leg shows wheel FAIL
  only because that evidence directory holds no `.whl`).
- `candidate-edits.patch` still applies forward and reverse on b19 and on b20 (temporary worktree, removed)
  and passes actionlint (b20: all workflows, shellcheck off for the pre-existing findings); b17..b20 have no
  diff in `pyproject.toml` or `.github/`.

Not verified here (the run decides): MSVC, Apple clang, aarch64 and hosted Actions; docker as `-u UID:GID`
in the manylinux image and pymatching's aarch64 source build; Python 3.14 on the extra legs; real suite
minutes on Windows, arm64 and both Linux runners.

Standalone b19 full suite on login01 (control for the suite phase; `ci-probe.d/b19-suite/`): cp313 wheel
of b19 built with `SDIM_REQUIRE_NATIVE=1 pip wheel` (GNU 14.3.0), installed with pytest, pymatching and
shepherd, then `SDIM_REQUIRE_NATIVE=1 python -P -m pytest -q -p no:cacheprovider -p wp7_probe_where
--import-mode=append --durations=40 -rfE --junitxml=junit-suite.xml <clone>/tests
--ignore=<clone>/tests/test_tomography.py`, serial: rc=0, `6135 passed, 65 skipped`, 0 failed, 0 errors;
sdim imported from the venv's site-packages. (Started 03:28 on b19; the clone moved to b20 at 03:48, 30 s
before the end, after every module had been collected. Login-node wall time is not a runner estimate.)

Scope: probe preparation, NOT a GO CANDIDATE.

Cleanup 03:58:53 PST (login01 `date`): `/tmp/ci-probe2` (repo clone, venv0, venv313, caches, actionlint
bin; about 1.9 GB) removed; evidence kept in `ci-probe.d/b20-local/` and `ci-probe.d/b19-suite/` (HOME,
2.7 MB for all of `ci-probe.d/`). Left untouched for the coordinator: `/tmp/ci-probe/dryvenv` (873 MB) and
two orphaned processes of the predecessor's 23:1x dry run using it (ppid 1, state SN, since about 23:14):
pid 1610666 (multiprocessing resource_tracker, 8 MB) and pid 1615597 (spawn child, 0.3% CPU, 548 MB RSS).
I sent them no signal; once they are gone, `rm -rf /tmp/ci-probe` frees the rest. No shell or process of
mine is running. GitHub at 03:59 PST: `wp7-probe-b20` head 4eb97bc, 0 workflow runs (read-only
`actions_list`). ci-probe-2 STOPPED.

## v1 status (b17, history)
v1 (superseded by the Status above): PROBE READY wp7-probe-b17 023b35d9f86d27b686d14d8046c6aae45cd0d71b

2026-12-15 02:36 PST FINAL: pushed, dry-validated, handoff written and new scratch cleaned; no Actions run triggered.
- Cherry-picked `-x f64072a a4d6975` onto b17 as `925d6f2` and `f72f03a`; only `.github/` differs.
- The only remaining workflow is the push-only `wp7-probe.yml`; all commit subjects end `[skip ci]`.
- Fresh checks confirm checkout@v5, setup-python@v6, upload-artifact@v6 and download-artifact@v7 exist and use Node 24.
- All four runner labels are in the live runner-images README. No Actions run exists on `wp7-probe-b17`.
- Inherited inactive evidence was archived before freeing scratch; no other stream's files or processes were touched.
- Full Linux CPython 3.13 installed-wheel dry run passed every phase: census 37/37, link, wheel,
  install, backend, four fingerprint modes (0/5440 changed), and five files (303 passed, 37 skipped,
  zero failures/errors). No run triggered, approved or re-run.
- Pushed `wp7-probe-b17` at 02:25:51 PST, remote head verified:
  `023b35d9f86d27b686d14d8046c6aae45cd0d71b`. All three preparation commits end `[skip ci]`.
- Static validation passed: actionlint 1.7.12 with shellcheck, Python syntax, identity/trailers, and unchanged
  b17 content outside `.github/`. Three focused checks pass.
- The standalone arm64 census used 10.15 instead of cibuildwheel's 11.0 floor; fixed in `023b35d`.
  The regression check fails on the inherited script and passes on the fixed script; Intel stays 10.15.
- Unmerged `candidate-edits.patch` is ready; clean b17 applicability, actionlint and seven actual cibuildwheel
  resolved option comparisons pass. See `READING-THE-RUN.md` for the diagnostic-only macOS `--no-fail` decision.
- Scope of readiness: probe execution preparation, NOT a GO CANDIDATE. Real MSVC, Apple clang,
  hosted Actions and manylinux/repair remain untested here.

## b17 81ec04d

This section and the current Status supersede the historical b12a findings and draft runbook below.
The predecessor's RUNBOOK is historical: its five-leg matrix, strict verdict and 180-minute probe are NOT the
current four-leg, diagnostic-green, 120-minute workflow. `READING-THE-RUN.md` will be the b17 handoff.

Inherited evidence archive:
`/global/cfs/cdirs/m4980/sohan100/sdim-archive/ci-probe-inherited-20261215T101517Z.tar.zst`
SHA256 `6007dee87bb2fdc7d4ba6e4273a44d9e6e311c3134327d748a811808bf7bac33`.
It contains the old `dry/` and `d2/` directories (3,153 entries, verified by archive-done.sh).

### Current findings (ranked)

1. **MED / fixed, probe setup:** `.github/wp7-probe/probe.py:227` did not mirror cibuildwheel's arm64 deployment
   floor. `023b35d` selects 11.0 for RUNNER_ARCH=ARM64 and 10.15 otherwise. No candidate code or pyproject changed.
   The installed cibuildwheel 4.4.0 implementation, `platforms/macos.py:344-367`, explicitly clamps the wheel
   target to 11.0. This is a setup parity fix, not a claim that Apple clang was run locally.
2. **HIGH / interpretation:** diagnostic-green jobs are not release approval. Read the phase table and all eight
   artifacts. `failed_only=true` can return nothing even when compilation, fingerprints or tests failed.
3. **MED / remaining hosted verification:** MSVC environment discovery uses the same
   `cmd /u /c "vcvarsall.bat" x64 && set` recipe as CPython 3.11's distutils `_msvccompiler.py:124-128`.
   Read-reviewed VSWhere/component discovery and UTF-16 parsing; no real MSVC or Apple compiler executed here,
   and no Apple/Microsoft licenses accepted. Live image tools are in `ci-probe.d/b17-action-runners.txt`.
4. **MED / deadlines:** commands share the 100-minute budget inside a 120-minute job. Slow phases consume later
   phases' allowance; rc=125 means NOT-RUN, not a candidate pass. Checkout/setup and artifact upload are outside
   the Python deadline. Phase limits and uncertainty are documented in the reading guide.
5. **USER DECISION / not merged:** the candidate patch increases only Intel macOS's timeout to 180, adds distinct
   wheels/tests concurrency groups, and offers a macOS cp313 `--no-fail` override. That last hunk prevents an early
   mismatch hiding pytest, but requires manual zero-diff enforcement; leave release b17 strict unless explicitly
   accepted. Linux commands and deadlines are unchanged; Windows already has `--no-fail`.

### Current static evidence

- `ninja-keep-going.log`: deliberately broken GCC fixture with two independent `#error` sources and one good
  source. `ninja -j 1 -k 0` emitted both failures, built the good object, did not link, and exited 1.
  The reading guide's per-TU first-error extractor was executed against this log and returned both errors.
- `candidate-validation.txt`: seven identifiers resolved through cibuildwheel 4.4.0. Only the two macOS cp313
  test commands change, solely by `--no-fail`; repair commands, dependencies and environments stay identical.
- `candidate-identifiers.txt`: 19 wheels, including three Intel macOS interpreters and four on each other leg.
- Live MCP schema checked with historical run 32, its ten jobs, Intel job log and artifact listing. The older
  report/runbook is preserved below for provenance, not as the specification of the current probe.

### b17 installed-wheel results and provenance

The full log and small JSON/JUnit/log records are in `ci-probe.d/b17-local/`.

| phase | result |
|---|---|
| CPython / compiler | 3.13.16 / GNU 14.3.0; CMake 3.28.3; login01 |
| census | configure PASS, compile 37/37 (26 SDIM + 11 nanobind), link PASS |
| wheel / install | PASS; native cp313 Linux wheel; installed package and extension verified in site-packages |
| backend | native avx2; scalar, sse2 and avx2 small-kernel parity PASS |
| fingerprints | native avx2 1726 equal; numba 1726 equal; scalar 994 equal; sse2 994 equal |
| aggregate fingerprints | changed=0 total=5440 modes=4/4 failed_modes=none |
| test_native | 99 passed, 36 skipped, 0 failures/errors |
| test_frame_sampler | 88 passed, 0 skipped, 0 failures/errors |
| test_program | 11 passed, 0 skipped, 0 failures/errors |
| test_circuit | 25 passed, 0 skipped, 0 failures/errors |
| test_dem_compact | 80 passed, 1 skipped, 0 failures/errors |
| aggregate / missing legs | Linux all PASS; Windows and both macOS rows correctly MISSING in the local-only table |

Wheel SHA256: `9dc2c2e408cd5b6a4123d70e9c6d1c39ac31b42717b607dde35762ef75464ad1`.
Filename: `sdim-1.4.0-cp313-cp313-linux_x86_64.whl`.

The inherited dry runner substitutes `pip wheel --no-deps --no-build-isolation` for cibuildwheel's container
invocation, and skips `uses:` actions. Its summary still labels the install source `cibuildwheel`; for this
local run that label means the explicit shim, NOT a repaired manylinux wheel. There was no Docker/podman build,
auditwheel, artifact upload, Windows/MSVC or Apple execution. Actual workflow settings are unchanged.
The installed import was `/tmp/ci-probe/venv313/lib/python3.13/site-packages/sdim/__init__.py`.

The dry run started before the fix commit was recorded, so `start.json` reports HEAD `f72f03a`; the tested
probe.py already contained the arm64 fix and exactly matches committed `023b35d`:
SHA256 `ae865cc12804f54feba53176e61bb0af368fa3cdc5fa9c8cfd5ac106a66b16c0`.
The only subsequently added file was the focused test helper. All SDIM/package code was unchanged b17.

Exact rerun entry point: `nice -n 19 python reports/ci-probe.d/probe_dryrun2.py /tmp/ci-probe/repo`,
with the isolated cp313 venv first on PATH, eight CMake workers, and OMP/NUMBA/OPENBLAS threads set to one.
The reading guide records the full environment and limitations. No performance benchmark was run.

### Storage and retained evidence

Before builds, memory.current was checked on login01 and stayed far below 25 GB (initial 3,496,022,016 bytes;
before baseline census 1,860,689,920; before full dry run 1,987,190,784). Nothing was created on pscratch.
At 02:27, the completed default-mode fingerprint dump made the inherited combined tree briefly reach 3.1 GiB.
This was corrected immediately: completed census/build/tools were removed (2.9 GiB), then the finished dump
was verified/archived (1.8 GiB). No additional build was started while over the cap.

Default-mode fingerprint evidence (1,612 entries, 1,132,464 KB before compression):
`/global/cfs/cdirs/m4980/sohan100/sdim-archive/ci-probe-b17-fingerprints-20261215T102721Z.tar.zst`
SHA256 `e992eeff60ddea4b6eaa1800d998995649ec6d138e64d7071af1f1586b389c82`.
The first mode had finished before this directory was archived; later modes do not write a dump.

Final source, wheel, small logs and actionlint/shellcheck binaries (1,320 entries, 51,944 KB):
`/global/cfs/cdirs/m4980/sohan100/sdim-archive/ci-probe-b17-20261215T103548Z.tar.zst`
SHA256 `11740ff3106be8062367cb78aa02e76d5eb09b6e2e550bc0f362690d64954c0d`.
The archive's top-level `repo/` is the final probe checkout and includes the locally built wheel under
`repo/probe-out/`; `bin/` contains the validated actionlint and shellcheck executables.
Restore on login01 into your own `/tmp` directory with `zstd -dc ARCHIVE | tar -xf - -C DEST`.
The cp313 venv, its downloaded interpreter and all completed build/tool environments were deleted after use.
Final login01 memory.current: 1,641,537,536 bytes. Only the predecessor's live 873 MiB dryvenv remains;
its two orphan processes are listed in BLOCKERS and were deliberately not touched.

### What to merge / decisions

- **Merge none of this probe branch into the candidate.** It intentionally deletes the real workflows.
- Loop C may add the single non-skip trigger on `wp7-probe-b17` only after its offline gates; this worker did not.
- `candidate-edits.patch` is a standalone unmerged proposal against b17, not a commit to cherry-pick.
  USER DECISION: adopt timeout/concurrency independently; keep release fingerprints strict unless choosing
  diagnostic macOS `--no-fail` with manual zero-diff enforcement.

## Historical predecessor status (b12a, not b17)

2026-12-14 23:45 PST (first findings; preserved for provenance).
- Done:
  - static checks and run-32 mining; ranked risks below; finding 1 corrected with the coordinator's gate proof;
  - the probe workflow (b12a version) is actionlint-clean;
  - its quick local dry run of the Linux leg passes end to end: build, install, smoke, fingerprints
    (4 modes, changed=0), tests, `VERDICT strict=PASS` (`ci-probe.d/dryrun/dry-quick.out`);
  - RUNBOOK.md drafted.
- In progress:
  - re-deriving the probe from b12m (462192d) per the coordinator's 23:38 update: keep-going compile of every native
    unit, then backend report, fingerprints `--no-fail` and the five CI test files;
  - a full Linux dry run and a local replica of the tests.yml floors job (b12a).
- Nothing pushed yet.

## Findings (ranked, workflow level)

1. **HIGH (trigger, corrected 23:05): the only trigger is a push, and a plain `git push` over SSH from a login node runs
   ungated. Every push of a head commit without `[skip ci]` starts wheels.yml and tests.yml at once.**
   - Proved by the coordinator at 06:55Z with three one-commit orphan branches, each holding only a one-job echo
     workflow ("gate-probe"). All have committer Sohan Ghosh <57604769+Sohan100@users.noreply.github.com>:
     - A: our trailer `Co-authored-by: Copilot <223556219+...>`, run 49483388822;
     - B: no trailer, run 49483376812;
     - C: the old `copilot-swe-agent[bot] <198982749+...>` trailer, run 49483401826.
     All three finished `success` in 5 s; none was `action_required`.
   - The actor is NOT the gate: the 58 gated wheels.yml runs 33-90 also list actor and triggering_actor Sohan100.
   - The trailer is NOT the gate: C carries the cloud-agent trailer and ran.
   - The gate was the head commit being **created server-side by the Copilot cloud agent**: committer
     `GitHub <noreply@github.com>` (web-flow).
     - Gated head commits I checked: d79eeb0, 38b1882, 8b18277, 2cea9bb, 428d629, b6a29b3; all have that committer.
     - The runs that executed (wheels 31 = 5d22493 and 32 = d95e5bf; tests 766/768) have committer Sohan100
       (local git).
     - This matches GitHub's documented "Approve and run workflows" default for the cloud agent's pushes
       (https://docs.github.com/copilot/how-tos/use-copilot-agents/coding-agent/configuring-agent-settings).
   - The 58 pending runs 33-90 must stay unapproved: each would run 10 jobs on an old commit.
   - All WP7 merge commits carry `[skip ci]` (e.g. 9e22103), so they start no run at all.
   - `main` has no wheels.yml (`git ls-tree origin/main .github/workflows/` lists docs, publish, publish_test and
     tests only), so wheels.yml **cannot** be started by `workflow_dispatch`: the workflow must be on the default
     branch. tests.yml can be dispatched; it is on main.
   - Consequence: the deliberate run is ONE plain `git push` by the coordinator (loop C), from a login node, of ONE
     commit without `[skip ci]`, on `wp7-candidate-bN` (or `wp7-probe-bN` for the probe). The user does nothing
     (RUNBOOK.md).
   - What that one push starts:
     - wheels.yml: 10 jobs;
     - tests.yml: 10 jobs;
     - 3 of the 20 on macOS: binary macos-15-intel, binary macos-15 and source macos-15.
   - Each failing run emails the user.
   - The repo is public, so runner minutes are free.
2. **HIGH: one failure hides the rest of a platform.**
   - Since 64c02e3, the macOS fingerprint check in the cp313 test-command is strict
     (pyproject.toml:118-125; only cp313-win_amd64 keeps `--no-fail`, :135-141).
   - In run 32, macOS changed 558/1582 + 278/886 keys on Intel (macos-intel.log:2844,5369) and 218/1582 + 113/886
     on arm64.
   - The test-command is one `&&` chain, and cibuildwheel stops at the first failing wheel. So a single changed key
     on macOS means: no full pytest on cp313, no build or test of cp314, and the job fails after ~70 min.
   - The same applies to any test failure on Windows cp313: run 32 stopped there (windows.log:8061-8063), so
     cp314-win_amd64 was never built.
   - Fix status: the probe workflow (to come) runs fingerprints with `--no-fail`, then the full suite, as separate
     steps for one Python. The release workflow keeps its strict gate.
3. **HIGH: macos-15-intel may hit `timeout-minutes: 120`.**
   - The job took 83.7 min in run 32 (jobs.json), with 3 native TUs and the fingerprint check non-blocking.
   - The cp313 test phase alone took 72 min (macos-intel.log:1022 → 6281): fingerprints 35.5 min (avx2 1010.9 s,
     numba 599.1 s, ...) plus pytest 36.2 min (`4411 passed, 29 skipped in 2173.14s`).
   - b12a compiles 25 sdim TUs instead of 3. On login01 (GCC 14.3, one thread, `pip wheel`), d95e5bf builds in
     22 s and b12a in 154 s: 7.0×.
   - Run 32's per-wheel build+repair on macOS Intel was 22-91 s. 7× that adds about 10-15 min for its three wheels.
     So the job lands near 95-100 of 120 min, before any slowdown of the runner.
   - Windows builds serially (VS generator, no `/MP`): 42-71 s per wheel → about 5-8 min per wheel, about 20-30 min
     for four.
   - Fix status: the recommendation raises the binary job's timeout to 180 min. The probe job has 180 min.
4. **MED: Windows image and compiler drift.**
   - `windows-latest` is the image `windows-2025-vs2026`: VS 2026 18.12, MSVC 19.52.37029 / toolset 14.52, CMake
     generator `Visual Studio 18 2026` (windows.log:17-18,468-471; images/Windows2025-VS2026-Readme.md).
   - runner-images issue 15373 (2026-11-20): "Visual Studio 2027 are now available; Visual Studio 2026 labels begin
     deprecation in December". `windows-latest`/`windows-2025` move to VS 2027 without a label change.
   - So the probe and the release run may use different MSVC majors. The ClangCL toolset is on the image
     (`Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset`, README:355), as is LLVM 20.1.8.
   - The VS 2026 image still carries toolset 14.44 (`VC.14.44.17.14.x86.x64`, README:342), a possible pin via
     `-T v143` if 14.5x misbehaves.
   - Fix status: the runbook records the image version from each job's "Set up job" log.
5. **MED: MSVC runtime vendoring.**
   - In run 32, cibuildwheel's default `delvewheel repair` (windows.log:331) vendored the first msvcp140.dll on PATH:
     the JDK's 14.40 copy under `C:\hostedtoolcache\windows\Java_Temurin-Hotspot_jdk\17.0.21...`, while the extension
     was linked by toolset 14.52 (warning at windows.log:521).
   - Two fixes are pending on `wp7-xplat-windows` (not in b12a): 8a3551e (`--add-path C:\Windows\System32`) and
     7f67496 (`/MT`). xplat-windows-msvcrt.md covers them.
   - Workflow-level point: with `/MT` the delvewheel command has nothing to vendor. That is safe: delvewheel 1.13.4
     (the newest) prints `no external dependencies are needed`, copies the wheel unchanged and returns 0
     (`delvewheel/_wheel_repair.py:888-892`).
   - But the comment in 8a3551e ("MSVC links the extension against ... MSVCP140.dll") becomes false if both land.
   - The probe's verdict reports which repair path ran (`repair=` on its BUILD line).
6. **MED: Node 20 actions.**
   - Every job of run 32 warns "Node.js 20 is deprecated ... forced to run on Node.js 24: actions/checkout@v4,
     actions/upload-artifact@v4" (windows.log:8124; tests.yml jobs: checkout@v4, setup-python@v5).
   - They work under forcing (run 32 uploaded every artifact). Removal of Node 20 would break them.
   - `runs.using` (action_runtimes.txt):
     - node20: checkout@v4, setup-python@v5, upload-artifact@v4 **and @v5**, download-artifact@v4, deploy-pages@v4.
     - node24: checkout@v5+, setup-python@v6+, upload-artifact@v6+, download-artifact@v7+, deploy-pages@v5.
   - cibuildwheel v4.4.0 itself pins setup-python v7.1.0, so it is fine.
7. **MED: the tests.yml floors job has no run on WP7 code since the floor change.**
   - Last executed: run 768 (d95e5bf), job 150391794205: `FAILED tests/test_dem_sparse.py::test_sparse_rows_are_the_nonzeros_of_the_dense_rows[mixed-6] - TypeError: can't unbox array from PyObject into native value`
     with numba then at 0.57.
   - The numba floor is now 0.59 (e04e573); not re-run here yet.
8. **LOW: no `concurrency` group in any workflow.**
   - A second push to the candidate branch doubles the run: 10 wheels.yml jobs + 10 tests.yml jobs, 3 of them on
     macOS. The free plan's macOS concurrency is 5 jobs.
   - wheels.yml also has `pull_request:` (wheels.yml:10), so opening a PR from the candidate branch runs it again.
9. **LOW: tests.yml jobs have no `timeout-minutes` except canary (default 360 min).** A hung thread test would hold a
   runner for 6 h.
10. **LOW: build dependencies are unpinned** (`scikit-build-core>=0.11`, `nanobind>=2.0`, CMake from PyPI).
    - Run 32 got CMake 4.5.0 on Windows, 4.4.3 on macOS, skbuild 1.2.0 and nanobind 3.1.0.
    - Today PyPI has cmake 4.5.1 and the same skbuild/nanobind (pypi_wheels.txt).
    - A release in between changes the build silently.
11. **LOW: C++20 module scanning runs on MSVC** ("Scanning sources for module dependencies" in windows.log).
    - `cmake_minimum_required(VERSION 3.18...3.31)` (native/CMakeLists.txt:8) sets policy CMP0155 to NEW, so CMake
      4.x scans every TU of the `cxx_std_20` target.
    - It costs time per TU and adds one more MSVC code path. `CMAKE_CXX_SCAN_FOR_MODULES OFF` would skip it.
    - Run 32 passed with it, so this is not proposed for the one run.
15. **INFO: the ClangCL experiment builds with GNU-style flags.**
    - Under clang-cl `CMAKE_CXX_COMPILER_ID` is `Clang`, so native/CMakeLists.txt:136-143 passes `-ffp-contract=off`
      and `-fwrapv`, not the `/fp:precise` branch.
    - clang-cl may warn "unknown argument ignored" for them. Contraction would matter only in a function whose target
      enables FMA. The kernels use `__attribute__((target(...)))` under GNU/Clang (axpy_mod.cpp, dem_walk.cpp,
      frame_events_shared.hpp), and cpu.cpp:14 takes the GNU path for clang-cl too (`_MSC_VER && !__clang__`).
    - The leg is experimental: `continue-on-error`, never in the pass criterion. Its fingerprints are information,
      not a verdict on MSVC.
12. **INFO: the matrix is as intended: 19 wheels** (`cibuildwheel 4.4.0 --print-build-identifiers`):
    - linux x86_64 and aarch64 cp311-314;
    - macOS arm64 cp311-314; macOS x86_64 cp311-313;
    - win AMD64 cp311-314.
    - No free-threaded identifiers. The cp314 macOS x86_64 skip is still needed: the newest numba/llvmlite with
      macOS x86_64 wheels is 0.62.1/0.45.1, cp311-313 only.
    - pymatching 2.4.0 and stim 1.16.0 have no linux aarch64 wheels, so cp313 aarch64 builds pymatching from source,
      as in run 32.
13. **INFO: actionlint 1.7.12 + shellcheck 0.12.0 show no errors.**
    - Infos/warnings only: SC2086 for the intentional `$TESTS` split (wheels.yml:79) and for
      `--password $TWINE_PASSWORD` (publish.yml:43, publish_test.yml:43); SC2155 (wheels.yml:79,138); SC2012
      (wheels.yml:42).
14. **INFO (release, not probe): publish.yml fires on any push to `main`, with no environment or approval gate.**
    - It calls wheels.yml, then uploads with `secrets.OIDC_TOKEN` as a twine API token (publish.yml:40-45). The step
      says OIDC, but `id-token: write` is unused.
    - So merging the candidate into main is a release. The probe never touches main.

## What I ran
- actionlint v1.7.12 (sha256-verified) and shellcheck v0.12.0 (tarball sha256
  28827970d4166f58329182a0593f506ea54b40e34f18414ff43392baff9dc754) on `.github/workflows/*.yml` of 9e22103.
- `uvx cibuildwheel==4.4.0 --print-build-identifiers --platform {linux,macos,windows} --archs ...` on 9e22103.
- GitHub API: wheels.yml runs 1-90 and tests.yml runs 757-856; jobs and logs of wheels run 32 (48901025953) and
  tests run 768 (48901025952), saved under `ci-probe.d/run32/` and `ci-probe.d/run768/jobs.json`.
- runner-images: README.md and the per-image readmes (Windows2025-VS2026, Windows2025, macos-15, macos-15-arm64,
  Ubuntu2604, Ubuntu2404-Arm64) saved under `ci-probe.d/images/`; issue 15373.
- `ci-probe.d/pypi_wheels.py` → `pypi_wheels.txt`: the newest release with a wheel per platform and CPython for every
  runtime/test/build dependency.
- `runs.using` of every action tag in use and of the newer majors → `ci-probe.d/action_runtimes.txt`.

## Results
- Run 32 (d95e5bf, 3 native TUs). For each job: result, wall time, image, compiler/backend, tests, fingerprints.
  - wheels ubuntu-latest: ok, 36m25.
    - Image: container manylinux.
    - Backend: avx512.
    - Tests: cp313 `4412 passed, 28 skipped in 861.02s`.
    - Fingerprints: 5 modes, `failed: none`.
  - wheels ubuntu-24.04-arm: ok, 29m28.
    - Fingerprints: neon, equal.
  - wheels macos-15 (arm64): ok, 30m00.
    - Image: macos-15-arm64 20261207.0585.1.
    - Compiler: AppleClang 17.0.0.
    - Tests: `4411 passed, 29 skipped in 571.24s`.
    - Fingerprints: 218/1582 changed.
  - wheels macos-15-intel: ok, 83m41.
    - Image: macos-15 20261207.0896.
    - Tests: `4411 passed, 29 skipped in 2173.14s`.
    - Fingerprints: 558/1582 changed.
    - numba 0.62.1, numpy 2.3.5.
  - wheels windows-latest: **failure**, 39m55.
    - Image: windows-2025-vs2026 20261207.335.1.
    - Compiler: MSVC 19.52.
    - Tests: cp313 `1 failed, 4404 passed, 35 skipped in 979.69s`. The failure was
      `test_frame_cache_threads.py::test_reading_the_reference_shot_does_not_rewind_random_in_another_thread`
      (since reworked by d2ba5d7 and b5ac8f0).
    - Fingerprints: 723/1582 changed.
  - source ubuntu/macos-15/windows: ok, 0m52/1m21/2m48.
  - pure: ok, 0m15.
  - no-compiler: ok, 18m52.
- Per-wheel build+repair time in run 32 (3 native TUs), from "Building" to "Repairing":
  - macOS Intel: 91 s (cp311), 38 s, 22 s.
  - arm64: 24 s, 11 s, 14 s.
  - Windows: 71 s, 43 s, 42 s.
  - Linux: 11 s each.
- Build scaling 3 → 25 TUs (login01, GCC 14.3, one thread): d95e5bf 22 s; b12a pending.

## Open risks
- The macOS fingerprints on b12a are unknown until a real Mac runs them; finding 2 decides how much one run tells.
- Whether `windows-latest` switches to VS 2027 between the probe and the release run.
- Whether delvewheel with `--add-path System32` and `/MT` behaves (nothing to vendor); the kit run decides.

## Pushes
Timing task (05:06-05:40 PST 2026-12-15), all by `ci-probe-2`, no force:
- `wp7-probe-timing` (new branch): `dd692ea` timing mode, `[skip ci]` (05:17:24 PST, no run listed after it); `3a5df76` empty trigger
  `wp7 probe timing on t31`, the only non-skip push (05:17:32 PST) -> run 49549094381.
- `wp7-ci-probe-2` (new branch, did not exist; created from `3a5df76`): this report, `READING-THE-RUN.md`, the run's raw timing files and
  scripts under `reports/`, one `[skip ci]` commit (its head is the branch head). Not matched by the `wp7-probe-**` push filter.
- Earlier branches `wp7-probe-b17`, `wp7-probe-b20`, `wp7-probe-t27` untouched.

FINAL-HEAD t31 ci-probe-2 timing: run 49549094381 all five legs green; the exponent test over 1.35 in 6/30 fresh processes at N=3 (1/30 at N=7) on macos-arm64 only, 0 elsewhere; law test 0/180 over 1.0 s on every leg; macos-intel and windows cut to 11 and 22 rounds b37c948
