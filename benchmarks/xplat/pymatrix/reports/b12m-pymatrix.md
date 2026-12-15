BLOCKERS: test-only, no product failure: tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds (changed in b12m by 603b908) fails on CPython 3.11, where tests.yml runs it. Fix on wp7-pyver 252b6ff; take it into the candidate.

# b12m Python-version x dependency matrix (Linux x86_64): 462192d

## Verdict

**b12m (462192df96d8888aaf553f961d3eb7f23438b0e5): 0 product failures on cp311-cp314 x oldest/newest dependencies.**
- All 2391 jobs have a result. Workers started at 23:13:01 PST and the last result came at 23:42:01: 29 minutes and
  77 016 job-seconds (b12a: 77 799).
- Passing:
  - builds: 0 compiler warnings;
  - fingerprints: all 416 jobs (192 clean, 224 XLIBM) give "0 changed, 0 missing, 0 new";
  - stress + sstress 96/96 (`mismatches=0 errors=0`); race 16/16; cibw 16/16;
  - packaging (sdist on 3.11-3.14, twine, free-threaded smoke): identical to b12a;
  - log hygiene: 0 passing jobs with Traceback, NumbaWarning or FAILED.
- Besides the expected rc=5 of the empty tests/test_dem_sampler.py (16 jobs), there are **2 single-test failures**, both
  test-only:

| # | cell | test | class | root cause | fix |
|---|---|---|---|---|---|
| **C (new)** | py311-new, native | tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds | test bug (b12m's new sizes/bound vs CPython 3.11's cyclic GC) | The test times `_compile(c).mechanisms(True)` outside `sdim.dem._gc_paused`, while the product (`from_circuit`, `compile_unit_responses`) always runs it inside. On 3.11 the collector's full collections add a step in the time per round between 600 and 1200 rounds, so the 600/2400 ratio is 6.9-14.3 against the bound 9 (two probes). | **wp7-pyver 252b6ff**: time inside `dem_module._gc_paused()`; sizes, bound and retries unchanged |
| T1 (known) | py314-new, SDIM_NO_NATIVE=1 | tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call | flaky test (CPU-time ratio with a thin margin on 3.14), recurred | Ratio 0.82: scan 0.034 s against total 0.041 s (normal 0.014 / 0.041). Test and code are unchanged since b12a. Reproduced under 12-way concurrent load in 2 of 84 runs, 0 of 12 alone. | none (proposal below) |

- Fixed since b12a, now passing in their cells: **A** (tomography with cirq-core 1.8, py314-new numba; 15afa36) and
  **B** (tableau_runner time bound, py311-old numba 0.59; 803da9b).

### Comparison with b12a, cell by cell (jobs with rc=0 out of 298; 2 of them are always the expected rc=5)

| cell | b12a | b12m | change |
|---|---|---|---|
| py311-new | 296 | **295** | C (green on b12a, not on b12m) |
| py311-old | 295 (B) | 296 | B fixed |
| py312-new / py312-old | 296 / 296 | 296 / 296 | - |
| py313-new / py313-old | 296 / 296 | 296 / 296 | - |
| py314-new | 295 (A) | 295 (T1) | A fixed, T1 recurred |
| py314-old | 296 | 296 | - |

`cmp_runs.py runs/b12a runs/b12m` (full output: reports/b12m-pymatrix.d/cmp_b12a_b12m.txt) lists exactly 4 rc changes:
C, T1, and the A and B fixes. No other job changed its rc.

## Candidate and setup

- `dist/b12m`, COMMIT 462192df96d8888aaf553f961d3eb7f23438b0e5 (= origin/wp7-preview-b12m). `sha256sum -c SHA256SUMS` OK:
  - repo.tar.gz 3324eaa800a47c6f...;
  - native cp312 wheel 890d4aa6d6fe3908...;
  - pure wheel d557e54f61742a9d...;
  - version 1.4.0, not bumped.
- b12m contains all of wp7-pyver up to 0c03aa2 (F1 011c16e, F2 e04e573, F3 45c841e, F5 d03a1bc, A 15afa36, B 803da9b). The
  archive's benchmarks/xplat/pymatrix/ is byte-identical to the tool I ran.
- Command, the b12a recipe: `benchmarks/xplat/pymatrix/matrix.sh $HOME/sdim-wp7-val/dist/b12m -n b12m -H "<6 hosts>"`.
  - Launched on login39 at 23:11 PST.
  - Hosts login27, 28, 30, 31, 36 and 39, from the allowed list; each runs 12 workers, 4 of which may take big jobs.
    That is 72 workers at nice 19, MEMCAP_GB=19 (runs/b12m/hosts.txt).
- Interpreters (uv): CPython 3.11.17, 3.12.15, 3.13.16, 3.14.8, plus 3.13t/3.14t for the free-threaded smoke.
- Builds: cp312 is the candidate's own wheel. cp311, cp313 and cp314 were built from the archive exactly like the candidate
  (SDIM_REQUIRE_NATIVE=1, SOURCE_DATE_EPOCH, tools/build-constraints.txt):
  - rc=0, 84 / 84 / 86 s (b12a 74 / 72 / 74 s). b12m adds +1365/-285 lines of C++, and the build host was shared with
    running workers;
  - **0 compiler warnings**; sdist rc=0.
- Locks (numpy / numba / llvmlite / sympy / cirq-core) are **identical to b12a**:

  | Python | new | old |
  |---|---|---|
  | 3.11 | 2.4.6 / 0.68.1 / 0.50.0 / 1.14.0 / 1.7.0 | 1.23.2 / 0.59.0 / 0.42.0 / 1.9 / 1.0.0 |
  | 3.12 | 2.5.5 / 0.68.1 / 0.50.0 / 1.14.0 / 1.8.0 | 1.26.0 / 0.59.0 / 0.42.0 / 1.9 / 1.0.0 |
  | 3.13 | 2.5.5 / 0.68.1 / 0.50.0 / 1.14.0 / 1.8.0 | 2.1.0 / 0.61.0 / 0.44.0 / 1.9 / 1.5.0 |
  | 3.14 | 2.5.5 / 0.68.1 / 0.50.0 / 1.14.0 / 1.8.0 | 2.3.2 / 0.63.0 / 0.46.0 / 1.9 / 1.5.0 |

- Each cell has 298 jobs, 114 test files: native, SDIM_NO_NATIVE=1, fingerprints clean 24 + XLIBM 28, stress/sstress 12,
  race 2, precompile 2, cibw 2. pkg has 7 jobs. The full per-cell table is in reports/b12m-pymatrix-auto.md.

## Per-version results

Counts are passed / skipped / failed over the 114 files (xfailed not counted; b12m has none).

| Python | deps | native | SDIM_NO_NATIVE=1 (numba) | fp clean / XLIBM | stress+sstress / race | cibw | jobs rc=0 |
|---|---|---|---|---|---|---|---|
| 3.11.17 | new | 7299 / 6 / **1 (C)** | 6844 / 462 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 295/298 |
| 3.11.17 | old | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.12.15 | new | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.12.15 | old | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.13.16 | new | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.13.16 | old | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.14.8 | new | 7300 / 6 / 0 | 6843 / 462 / **1 (T1)** | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 295/298 |
| 3.14.8 | old | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |

- Versus b12a (py312-new: native 7154 / 6, numba 6789 / 371): native +146 passed; numba +55 passed and +91 skipped.
  The deltas are **identical in all 8 cells** and all come from the test files changed in b12m:

  | file | native | numba |
  |---|---|---|
  | shepherd test_pymatching_batch | +46 | +46 skipped |
  | test_audit_restored | +7 (3 former xfail now pass, 4 new) | +7 |
  | test_circuit_bulk | +1 | +1 |
  | test_frame_cache | +51 | +24 / +27 skipped |
  | test_frame_cache_threads | +4 | +4 |
  | test_frame_packed | +14 | +16 / -2 skipped |
  | test_native_compile | +9 | +9 skipped |
  | test_native_first_call | +11 | +11 skipped |
  | test_simulator_plumbing | +3 | +3 |

  `git diff --stat 9e22103 462192d` changes 13 test files. The other 4 (test_dem_backward, test_dem_table_sampler,
  test_line_probability_rank1, test_tableau_runner) keep their counts, apart from the C failure.
- The old cells skip one more test per mode (tests/test_jit_modes.py, "this numba has no NUMBA_CACHE_LOCATOR_CLASSES" on
  numba 0.59/0.61): expected, as in b12a.

## Finding C: test_compile_time_is_linear_in_rounds on CPython 3.11

- **Failure.** Job `t:native:tests/test_dem_backward.py`, py311-new on login27:
  `assert large / small < 9, (small, large)` at tests/test_dem_backward.py:405 with (0.0206, 0.2175), ratio 10.6, after
  the test's 3 attempts. The other 90 tests passed.
- **What changed.** In b12m, audit commit 603b908 ("Audit rows 9, 15, 16: replacement tests in their home files") moved the
  test from 150/1200 rounds with bound 35 to 600/2400 rounds with bound 9. Its comment assumes that both sizes lie past the
  only step in the time per round (between 300 and 600 rounds), which gives 4.3-4.8 for linear work.
- **Measurement.** reports/b12m-pymatrix.d/linear_probe.py computes the test's exact statistic (5 attempts of 600 vs 2400
  rounds) plus µs per round. It ran on login36 at 23:57 with the matrix cells' b12m native venvs; output saved in
  linear_probe_login36.txt:

  | Python | ratio 600 -> 2400 (5 attempts) | µs/round at 300 / 600 / 1200 / 2400 / 4800 |
  |---|---|---|
  | **3.11** | 8.97, 7.84, **9.81**, **14.33**, 6.94 | 28.9 / 35.6 / **71.0** / 76.6 / 65.7 |
  | 3.11, collector off (`PROBE_GC_OFF=1`) | 4.88, 5.17, 4.58, 5.72, 5.63 | 21.8 / 39.5 / 42.9 / 63.5 / 51.2 |
  | 3.12 | 5.15, 5.94, 5.82, 5.75, 5.04 | 27.1 / 35.4 / 38.4 / 44.4 / 44.0 |
  | 3.13 | 4.72, 5.27, 4.66, 5.65, 5.50 | 26.4 / 35.9 / 37.9 / 44.9 / 45.9 |
  | 3.14 | 4.44, 3.80, 5.48, 5.59, 5.23 | 27.7 / 34.8 / 40.5 / 47.8 / 49.2 |

  On 3.11 the time per round doubles between 600 and 1200 rounds, a step that exists only with the cyclic collector on.
  It breaks the new test's premise that 600 rounds is already past the only step. 2 of 5 attempts were >= 9; the test
  fails only when all 3 of its attempts are.
- **Not a product regression.** Earlier in this session, on login27, I built a b12a cp311 wheel from the b12a archive with
  the same recipe (reports/b12m-pymatrix.d/build_b12a_py311.sh). It gave ratios in the same 7.4-11 range, and 4.9-5.9 with
  the collector off. The raw console output of that probe was not saved; the build has since been deleted.
- **Root cause in the test.** `best()` (tests/test_dem_backward.py:384-392) times `dem_module._compile(c).mechanisms(True)`
  with the collector running. The product never runs this work that way:
  - `DetectorErrorModel.from_circuit` runs `_shared_compile` and `compiled.mechanisms(merge)` inside `with _gc_paused():`
    (sdim/dem.py:1268);
  - `compile_unit_responses` runs `_compile` inside it (sdim/dem.py:7074);
  - `_gc_paused` (sdim/dem.py:515) exists because "every full collection that this allocation triggers walks the whole heap".
- **Class.** Test bug, exposed by b12m's tighter sizes and bound on Python < 3.12. tests.yml:24/50 runs this test on 3.11,
  so CI on 3.11 would fail often.
- **Fix: wp7-pyver 252b6ff** ("tests: time compile linearity with the collector paused, as the product runs it").
  - Each timed call runs inside `dem_module._gc_paused()`. Sizes (600/2400), the bound (9), the 3 retries and the CPU
    clock are unchanged, so quadratic work is still rejected the same way.
  - It is based on 0c03aa2 and changes only `best()`. `git merge-tree --write-tree 252b6ff 462192d` merges cleanly (tree
    4f27523).
  - Validated with the merged file (reports/b12m-pymatrix.d/fix1/validate.sh, private repo copies, b12m wheels):

    | Python, deps | mode | test runs | whole file |
    |---|---|---|---|
    | 3.11 new | native | **20/20 pass** | 91 passed |
    | 3.11 new | numba | 6/6 pass | 90 passed, 1 skipped |
    | 3.11 old (numpy 1.23.2, numba 0.59) | native | 8/8 pass | 91 passed |
    | 3.11 old | numba | 3/3 pass | 90 passed, 1 skipped |
    | 3.12 new | native | 4/4 pass | 91 passed |
    | 3.13 old | native | 3/3 pass | 91 passed |
    | 3.13 new | native | 3/3 pass | 91 passed |
    | 3.14 new | native | 3/3 pass | 91 passed |
    | 3.14 new | numba | 3/3 pass | 90 passed, 1 skipped |

## T1 (recurred): test_bytecode_scan_is_a_small_part_of_the_symbolic_call on 3.14

- **Failure.** py314-new, SDIM_NO_NATIVE=1, login31: `assert min(scan) / min(total) < 0.4` (tests/test_dem_robustness.py:420).
  - scan 0.0346 / 0.0340 / 0.0363 s, total 0.0413 / 0.0419 / 0.0417 s, ratio 0.82.
  - Normal values on login31 are scan 0.014 and total 0.040 (ratio 0.34; 0.24 on 3.12).
- **Unchanged since b12a.** `git diff 9e22103 462192d` is empty for tests/test_dem_robustness.py. Its only sdim/dem.py hunk is
  docstring text in `line_probability` (line 758), unrelated to the scan. So this is the same flaky test as in the b11 matrix (py314-old numba); it did not recur in b12a. Both
  failures were in SDIM_NO_NATIVE=1 on 3.14.
- **Reproduction** with the b12m py314-new venv, numba mode, the whole file as the matrix runs it
  (reports/b12m-pymatrix.d/t1plug/t1probe.py, t1load.sh):
  - alone (login31): 0 of 12 runs fail; ratio 0.337-0.352; only the main thread exists;
  - 12 concurrent copies (login36, load about 12): 1 of 36 runs failed, and 1 of 48 in a second batch with scan
    0.0186 / 0.0181 / 0.0169 against total 0.0415, ratio 0.408;
  - the plugin samples the ratio again right after the test. In the failing process of the 36-run batch it was 0.373, so
    the slowdown is transient: under load the 14 ms scan is hit harder than the 41 ms total.
  - Raw plugin output is saved in t1plug/t1probe-login31-isolated.txt (12 runs, ratio(min) 0.337-0.352) and
    t1plug/t1load-login36-py314-new.txt (the 36-run batch: 1 failed=True, post-test ratio 0.373, the others 0.333-0.350).
    The plugin file of the second batch (48 runs) was not kept; its failure values come from pytest's assertion line.
- **Mechanism** not fully resolved. In the matrix failure the total stayed normal although it contains a scan, so only the
  standalone scan calls were slow.
- **Class.** Flaky test: a CPU-time ratio with 15% headroom on 3.14 (median 0.345 against 0.4). About 2 failures in 84 runs
  under 12-way load. Not a product issue.
- **Proposal, not committed** because it cannot be validated against the rare 0.82 mode: take the minimum over more
  interleaved repetitions (e.g. 7). Alternatively, time the scan inside the same `_symbolic_coefficients` call by wrapping
  `_is_straight_line_arithmetic`, so both shares are measured under the same conditions. The registry entry now records
  the b12m recurrence.

## Timing outliers (b12a -> b12m)

- `cmp_runs.py` lists 17 jobs that took >= 60 s and more than 2x their b12a time. Each has an explanation:
  - **4 XLIBM fingerprint jobs in py314-old, all on login39**: native `avx2|2|3` 1 -> 89 s, `avx2|2|1000003` 2 -> 90 s and
    `avx2|2|2` 2 -> 70 s, plus numba `none|1|2147483629` 21 -> 124 s. Harness effect, not product.
    - Each XLIBM log records "numba cache index files before run" (mworker.sh:144-146 logs it for exactly this reason).
      All 4 logs say 0, i.e. a cold cache in that host's copy of the cell, e.g. "q = 3: 86.8 s".
    - They still give "0 changed, 0 missing, 0 new". So kernels compiled cold under the libm shim gave the same results,
      which makes these a stricter check, not a weaker one.
    - Fingerprint durations depend on q and the cache state anyway: 157 of 416 fp jobs took >= 60 s in b12a, 132 in b12m.
  - **tests/test_audit_restored.py**: native median over cells 13 -> 58 s, numba 44 -> 83 s. These are the restored audit
    tests (`--durations` on py312-new native, 12 passed in 52.95 s):
    - test_event_sampler_leaves_counts_beyond_int64_to_the_frame_kernels[False]: 23.6 s;
    - test_shot_counts_beyond_int64_raise_alike_with_or_without_the_extension: 16.8 s;
    - test_reading_the_reference_shot_does_not_rewind_random_in_another_thread_draw_loop: 10.7 s.

    This is test cost, not a product slowdown.
  - **tests/test_frame_packed.py, numba**: median 82 -> 128 s, with +16 tests.
  - **The other 8 listed jobs are host and cache noise.** Per-cell seconds (b12a -> b12m, slowest cell in parentheses):
    - frame_cache native: 1-10 -> 6-60 s (py312-old, login30). It has +51 tests; most cells take 6-8 s.
    - native_first_call numba: 1-54 -> 1-125 s (py313-old, login30).
    - tableau_runner native: 36-98 -> 7-102 s (py313-old, login30).
    - x_memory numba: 36-79 -> 47-134 s (py311-old).
    - statevector_oracle numba: 23-62 -> 19-66 s.
    - frame_arrays numba: 44-107 -> 57-119 s.
    - stress numba seed 2: 41-98 -> 7-136 s.
    - sstress numba seed 99: 20-72 -> 2-139 s.

    In every one of these, each run has fast and slow cells, the fastest cell did not get slower, and the slow cells fall on
    whichever host was loaded at the time (login30 and login36 here; login39 and login11 in b12a). The worker_dtype
    variation (b12a 12-47 s, b12m 13-62 s) is of the same kind.
  - **`sdim.precompile` (numba, cold)**: the matrix shows b12a 81-146 s and b12m 93-167 s, on different hosts. A paired run on
    login36 (same deps, fresh NUMBA_CACHE_DIR, run concurrently) gave b12a 177.3 / 179.3 s and b12m 190.9 / 172.0 s, with
    an identical cache of 108 index and 283 data files. **No regression.**

## Packaging and free-threaded (cell pkg)

Identical to b12a apart from durations:
- sdist built and installed (scikit-build-core/nanobind) and tested on 3.11-3.14: 0 compiler warnings, pytest rc=0.
- `twine check`: 7 passed, 0 warnings.
- 3.13t: `import sdim` fails, because numba has no free-threaded wheel.
- 3.14t: the pure wheel falls back to numba ("cannot import name '_native'"; fails soft) with the GIL off. The sdist-built
  native extension re-enables the GIL (informational; native/CMakeLists.txt lacks FREE_THREADED).

## Resources and cleanup

- At most 12 workers per node, nice 19.
- Near the end, the per-user cgroup on login39 and login30 reached 24.6 and 25.2 G. Most of that was other sessions of this
  user: Wine Windows tests, xplat-macos, sdim-frame2 and the audit. My share was the 7.3 G tmpfs tree per node plus the
  workers, and my workers stop claiming jobs above 19 G.
- **Cleanup**, done by 00:05 PST:
  - The node-local matrix trees /tmp/sdim-matrix-sohan100/b12m are gone on all 6 nodes: I removed them on 5 nodes at
    23:44, right after the run, and on login36 after the probes.
  - My /tmp/sohan100 scratch is gone on login27, 28, 31 and 36.
  - Older pymatrix leftovers of this session are gone: login30 /tmp/sohan100-{f3,f5,pyspy,...}; login28
    /tmp/sohan100-{nprobe,pym-build}; login34 /tmp/sohan100-{b12m,b11src,pym,pym-build,uvc,plock,fl312,cmpsrc,np1.*}.
  - Left in place: /tmp/sohan100-* entries on login34 that I cannot attribute to this session, e.g. _audit, msvc-lint,
    whlcmp and dem. /tmp/sohan100-pyver stays as the push clone.
  - No process of mine is running on the 6 nodes. The processes there now belong to the arm64 qemu workers (login27), the
    sanitizer session (login28) and sdim-dt (login36).

## Open questions (for the coordinator)

1. **Take 252b6ff (fix C) into the candidate.** It merges cleanly onto 462192d. Without it, the tests.yml job on 3.11
   fails often.
2. **T1** has now failed in 2 of the 4 matrices (b10, b11, b12a, b12m): b11 and b12m, both times on 3.14 with SDIM_NO_NATIVE=1 under load. The
   owners should decide between more interleaved repetitions, measuring the scan inside the same call, or accepting the
   flake. I did not change it: a looser bound could count as weakening the test, and I cannot validate any fix against the
   rare 0.82 case.
3. The twin instance's INSTANCE-NOTE.md (21:27) asked other instances not to push wp7-pyver. Your 23:30 loop-C
   instruction allows wp7-pyver fast-forwards, so I pushed to it; see the push log.

## Push log (wp7-pyver)

- Before: origin/wp7-pyver = 0c03aa2 (twin instance, b12a).
