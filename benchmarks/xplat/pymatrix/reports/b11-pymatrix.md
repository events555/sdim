# b11 Python x dependency matrix (Linux x86_64) - c1dcfe2

Candidate: dist/b11 (COMMIT c1dcfe2052e22df6849958826392c28ab1b4b011; repo.tar.gz sha256 c6b9f6bf462c9646...,
native cp312 wheel a2b36b7aea38eed3..., pure wheel 08c41c74dbb5613a...; `sha256sum -c SHA256SUMS` OK, archive commit =
COMMIT). b11 does not contain the wp7-pyver fixes (F1 6de8522 is accepted for b12; F2/F3/F5 are proposals), so the
floor cells are expected to show F1, F2, F3 and F5 again.

Produced by the one-command matrix (section 6), run directory `$HOME/sdim-wp7-val/pymatrix/runs/b11`; the
generated report is `reports/b11-pymatrix-auto.md` (this file adds the analysis).

```
pymatrix/matrix/matrix.sh dist/b11 -n b11 -H "login13:20 login27:20 login28:20 login11:16 login06:14 login16:12" -t 180 \
    -o reports/b11-pymatrix-auto.md
```

Hosts: 6 login nodes, 102 workers (`nice -n 19`), avoiding login21 (sanitizer session) and login30/39 (win/mac
sessions). Start 20:37 PST. The 7 cells other than py311-old finished their 294 jobs each in 9-12 min of wall time
(all done by 20:58); py311-old: section 5.

## 1. Grid

Interpreters: uv-managed python-build-standalone CPython 3.11.17, 3.12.15, 3.13.16, 3.14.8 (GIL builds), and the
free-threaded 3.13.16t / 3.14.8t for the informational smoke. Every cell installs the candidate's wheels (native and
pure) into two fresh venvs per host, with dependencies locked by `uv pip compile --only-binary :all:`.

- `new` = the newest wheels today;
- `old` = uv `--resolution lowest-direct`: the oldest release of every direct dependency (numpy, numba, sympy,
  cirq-core; the declared floors are numpy>=1.23.2, numba>=0.57, sympy>=1.9, cirq-core>=1.0) that has a wheel for
  that Python. So the floor actually reachable rises with the Python version: numpy 1.23.2 and numba 0.57.0 have
  wheels only up to 3.11; on 3.13 and 3.14 the lowest cirq-core that uv resolves with wheels only is 1.5.0.

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py312-new | 3.12.15 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.18.1 | 1.16.0 | 294/294 | 292 | 7139 / 6 / 0 | 6778 / 367 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 55 / 92 | ok / ok | 12 |
| py311-new | 3.11.17 | 2.4.6 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.17.1 | 1.16.0 | 294/294 | 292 | 7139 / 6 / 0 | 6778 / 367 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 52 / 114 | ok / ok | 11 |
| py313-new | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.18.1 | 1.16.0 | 294/294 | 292 | 7139 / 6 / 0 | 6778 / 367 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 45 / 82 | ok / ok | 9 |
| py314-new | 3.14.8 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.18.1 | 1.16.0 | 294/294 | 292 | 7139 / 6 / 0 | 6778 / 367 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 43 / 88 | ok / ok | 9 |
| py311-old | 3.11 (lock) | 1.23.2 | 0.57.0 / 0.40.1 | 1.9 | 1.0.0 | 1.13.1 | 1.16.0 | 10/294 | 9 | 528 / 0 / 40 | 253 / 0 / 0 | 0/0 / 0/0 | 0/0 | 0/0 | - / - (prewarmed) | - / - | 3 |
| py312-old | 3.12.15 | 1.26.0 | 0.59.0 / 0.42.0 | 1.9 | 1.0.0 | 1.16.3 | 1.16.0 | 294/294 | 289 | 7097 / 7 / 41 | 6737 / 368 / 40 | 24/24 / 28/28 | 12/12 | 2/2 | 87 / 182 | ok / ok | 10 |
| py313-old | 3.13.16 | 2.1.0 | 0.61.0 / 0.44.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 294/294 | 291 | 7137 / 7 / 1 | 6777 / 368 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 48 / 86 | ok / ok | 9 |
| py314-old | 3.14.8 | 2.3.2 | 0.63.0 / 0.46.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 294/294 | 291 | 7139 / 6 / 0 | 6777 / 367 / 1 | 24/24 / 28/28 | 12/12 | 2/2 | 49 / 100 | ok / ok | 9 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

Native wheels for cp311, cp313 and cp314 were built from the archive exactly like dist/b11 (`uv build`,
`SDIM_REQUIRE_NATIVE=1`, `SOURCE_DATE_EPOCH` from the archive, `tools/build-constraints.txt`, GCC 14): 58 s each,
**0 compiler warnings, 0 errors**; cp312 is the candidate's own wheel. The sdist built in 3 s.

## 2. Results

- **Today's dependencies (py311-new, py312-new, py313-new, py314-new): identical on every interpreter.**
  - native 7139 passed / 6 skipped and numba 6778 passed / 367 skipped in every cell, 0 failed;
  - fingerprints `--check`: 24/24 clean (native avx2 and numba at q = 2, 3, 5, 7, 65537, 1000003, 2147483629;
    sse2 and scalar at 2, 3, 65537, 2147483629, plus the pure and nonative modes) and 28/28 XLIBM 1/2 jobs rc=0,
    0 changed keys;
  - stress + sstress (shared Programs, in-place circuit mutation; seeds 1234, 7, 99, native and numba): 12/12 with
    mismatches=0 errors=0; race 2/2;
  - cibuildwheel test command: pure wheel without any variable and native wheel with `SDIM_NO_NATIVE=1`: ok on
    every Python;
  - the only rc != 0: `tests/test_dem_sampler.py` rc=5 (no tests), native and numba, as in every sweep.
- **Versus b10** (same mode, 3.12, today's dependencies): native 7077 -> 7139 passed, numba 6737 -> 6778 passed and
  346 -> 367 skipped. Every difference is a test added in b11, in 8 files, and no file lost a test:
  test_pymatching_batch +21 (numba +12 passed, +9 skipped), test_tableau_runner +15, test_frame_cache +8 (numba +5/+3
  skipped), test_native_compile +7 (skipped in numba mode), test_simulator_plumbing +7, test_frame_events +2,
  test_frame_packed +1 (numba: skipped), test_native_first_call +1 (numba: skipped).
- **Floor cells** (`old`): every failure is one of the findings below; every count difference from py312-new is
  explained (auto report, section "Differences").

| cell | numpy / numba / sympy / cirq-core | failures | finding |
|---|---|---|---|
| py312-old | 1.26.0 / 0.59.0 / 1.9 / 1.0.0 | test_pymatching_batch 40 failed (native and numba); test_native_first_call 1 failed (native) | F1, F3 |
| py313-old | 2.1.0 / 0.61.0 / 1.9 / 1.5.0 | test_native_first_call 1 failed (native) | F3 |
| py314-old | 2.3.2 / 0.63.0 / 1.9 / 1.5.0 | test_dem_robustness 1 failed (numba) | T1 (flaky timing, section 3) |
| py311-old | 1.23.2 / 0.57.0 / 1.9 / 1.0.0 | partial, 10 of 294 jobs (section 5): test_pymatching_batch native 40 failed (F1); the other 9 passed | F1 seen; F2 as memory pressure (section 5); F3, F5 not reached |

Expected skips: on numba < 0.63 `tests/test_jit_modes.py` skips one test, "this numba has no
NUMBA_CACHE_LOCATOR_CLASSES" (py311/312/313-old, both modes).

All fingerprints, stress, sstress and race jobs of the floor cells are clean too: the findings do not change any
sample.

## 3. Findings

### F1, F3, F5, F2: as in b10 (fixes on wp7-pyver, not in b11)

- **F1** (test bug, numpy < 2): `shepherd/tests/test_pymatching_batch.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables`
  (40 parametrizations), native and numba. Fix wp7-pyver 6de8522, accepted for b12.
- **F3** (product numerics, numpy < 2.3): `tests/test_native_first_call.py::test_native_block_states_and_sum_match_numpy`
  fails at tests/test_native_first_call.py:1198, `assert native.numpy_sum(x) == float(x.sum())`:
  751064.957412878 vs 751064.9574128782 (py312-old and py313-old, identical values). NumPy < 2.3 sums float64 in
  8192-element blocks, the native `numpy_sum` (sdim/native/dem_sampler.cpp:75) sums the whole array pairwise, so
  the Python DEM-sampler cost and the native one can differ in the last bit; only the thread-count choice uses it,
  samples are unaffected. py314-old (numpy 2.3.2) passes. Fix wp7-pyver 340e726.
- **F5** (test bug, numpy < 1.24): py311-old only. Fix wp7-pyver e201e8a.
- **F2** (dependency version, numba < 0.59): py311-old only (numba 0.57.0 is the oldest wheel, cp311 only). Proposed
  floor numba>=0.59, wp7-pyver d879351. Seen again in this run as a harness problem: 20 workers per host each
  compiling cold needed 1.3-1.9 GB per process, filled the hosts' 30 GiB per-user memory cgroups, and two jobs were
  OOM-killed (rc=137). Handling in section 5.

### T1 - CPU-time ratio test with a thin margin on Python 3.14 (flaky test; not a product bug)

`tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call` failed once, py314-old,
numba mode, login11, 20:52:25:

```
>       assert min(scan) / min(total) < 0.4, (min(scan), min(total))
E       AssertionError: (0.02387559699999997, 0.04120243400000012)
E        +  where 0.02387559699999997 = min([0.02387559699999997, 0.023948643000000214, 0.024298629000000016])
E        +  and   0.04120243400000012 = min([0.04120243400000012, 0.041905513000000116, 0.041267866999999736])
tests/test_dem_robustness.py:420: AssertionError
```

The test (tests/test_dem_robustness.py:406-420) times `_is_straight_line_arithmetic` (sdim/dem.py:4927, a Python loop
over `co_code`) against `_symbolic_coefficients` (sdim/dem.py:4968, which runs the same scan first, dem.py:4999,
then evaluates the function symbolically) with `time.process_time`, min of 3 interleaved runs, and requires a
ratio below 0.4 ("about 0.25 now; it was about 0.9").

Evidence (each "ratio" sample = the test's exact statistic, min of 3 interleaved runs):

| condition | samples | ratio (scan / total) | failures |
|---|---|---|---|
| 3.12 (py312-new), full test file | 3 | 0.23-0.24 | 0 |
| 3.14 py314-old, full test file, login28 | 3 | 0.33-0.35 | 0 |
| 3.14 py314-new, full test file, login28 | 3 | 0.33-0.36 | 0 |
| 3.14 py314-old / py314-new, test alone, login28 | 6 + 6 runs | - | 0 |
| 3.14 py314-old, full file, cold numba cache each run, login11 | 4 runs | - | 0 |
| 3.14 py314-old, login11 under the matrix load, sequential | 48 | 0.33-0.35 | 0 |
| 3.14 py314-old / py314-new, 16 concurrent copies on login11 | 256 + 256 | max 0.36 / 0.37 | 0 |
| 3.14, sibling hyperthread busy (pinned) | 16 | 0.35-0.37 (scan 0.025, total 0.067-0.071) | 0 |
| 3.14, 7 L3/DRAM streamers on the same CCX (pinned) | 16 | 0.25-0.31 (total slows, scan does not) | 0 |
| 3.14, heap of 0 / 2M / 6M live dicts; gc.callbacks | 12 | 0.33-0.36; no collection in any timed window | 0 |

- The margin is Python-version specific, not dependency specific: 3.14 runs the `co_code` loop about 45% slower
  than 3.12 (0.0125-0.014 s vs 0.0085-0.009 s) while the symbolic call costs the same, so the ratio is 0.33-0.36
  on 3.14 (both py314-old and py314-new) against 0.24 on 3.12, with the limit at 0.4.
- In the failing process the three standalone scans each took 0.024 s (1.85x the quiet value) while the totals,
  which include the same scan, stayed at 0.041 s. None of host load, a cold numba cache, SMT contention, shared-L3
  contention or cyclic GC reproduces that pattern (table above), so the trigger of the one outlier is not
  identified; it is a one-off on a shared login node (1 of 4 runs of this test on 3.14 in this matrix, 0 of about
  600 samples in reproduction).
- Classification: **flaky test** (timing assertion with 10-17% headroom on 3.14), not a product bug: the function's
  result is not involved and py314-new passed in the same matrix. No change proposed now (I cannot reproduce the
  outlier, so I could not show that a change fixes it); if it recurs, a min over more interleaved repetitions
  (e.g. 7 instead of 3) keeps the 0.4 bound and the test's intent. Registered as T1 in mreport.

### FT1 - free-threaded CPython (informational; not a supported configuration)

- 3.13t: numba has no free-threaded wheel, so `import sdim` fails (`No module named 'numba'`), both for the pure wheel
  and for an sdist build.
- 3.14t: the pure wheel works (numba backend; GIL stays off). The sdist-built native extension works too (avx2), but
  importing it re-enables the GIL (`sys._is_gil_enabled()` False -> True), because native/CMakeLists.txt:121
  `nanobind_add_module(_native NB_STATIC NOMINSIZE ${SDIM_SOURCES})` does not pass `FREE_THREADED`.
- pyproject.toml:91 builds `cp311-*` ... `cp314-*` only (no `cp31Xt`), so this is not a defect; adding free-threaded
  wheels would need `FREE_THREADED` and a thread-safety review of the extension's global state.

## 4. Packaging (F4 checks)

- sdist: `pip install` from the sdist on 3.11, 3.12, 3.13, 3.14 compiles through scikit-build-core and nanobind with
  0 compiler warnings, and the cibuildwheel tests pass (rc=0) on each.
- `twine check`: 7 passed, 0 warnings (the sdist, the pure wheel, the cp311/cp313/cp314 wheels, and the candidate's
  cp312 wheel twice, from dist/b11 and from the run's wheel directory).
- Pure wheel (py3-none-any) on every Python, without any variable (native import fails soft: documented fallback to
  numba) and with `SDIM_NO_NATIVE=1`: ok (the `pure` and `cibw:pure` jobs).

## 5. Harness notes for this run

- `$HOME` quota (40 GiB, shared by every session) was full at the first launch (20:25): uv/pip caches. The matrix now
  keeps uv, pip, XDG and matplotlib caches in each host's /tmp; I removed pip cache files older than 2 days.
- py311-old (numpy 1.23.2, numba 0.57.0, sympy 1.9, cirq-core 1.0.0; F2): with 20 workers per host its cold
  numba-0.57 compiles took 1.3-1.9 GB per process, filled the per-user 30 GiB memory cgroups and got two jobs
  OOM-killed (rc=137), so at 20:44 I held its unclaimed jobs back and stopped its 190 running processes, letting
  the other 7 cells finish. At 21:03 I restarted it alone with 8 workers on each of 5 hosts (login16 withdrawn at
  21:14: it is the audit session's host and its cgroup was at 27 GiB), each host first filling numba's cache with
  `python -m sdim.precompile` (the new `matrix.sh -w CELL`). After 18 min that prewarm was still compiling the
  numba-mode kernels (as F2 predicts: py311-new needs 114 s for the same precompile).
- **At 21:22:57 the run was stopped from outside this session**: `runs/b11/STOP` was created (empty file; matrix.sh
  only writes it at its deadline, 23:37, and logs that), and within a minute both of my driver shells on login34
  got SIGTERM, every matrix process on the 5 hosts was gone (the per-user cgroups of login28 and login11 dropped to
  0 GiB) and `/tmp/sdim-matrix-sohan100/b11` was removed on login13/27/28. No host rebooted. I took it as a deliberate
  stop and did not restart py311-old. Its 10 results from the first wave are valid and classified: 9 passed, and
  shepherd test_pymatching_batch native has 40 failed (F1). The remaining 284 jobs are reported as not run.
  numpy 1.23.2 itself ran the full b10 job set in the b10 matrix (reports/b10-pymatrix.md section 7, numpy 1.23.2
  with numba 0.59: 235/238 rc=0, the only failure F5, fixed by e201e8a; fingerprints 50/50 equal), and numba 0.57
  is the floor that wp7-pyver d879351 proposes to drop.
- Killed jobs (rc 143, 137, 124, -9) are never counted as results: they are rerun, or reported as "environment" and
  kept out of the comparison.
- Informational (dependency floor): with sympy 1.9, tests/test_magic_theory.py reports 4 DeprecationWarnings from
  mpmath (`mpnumeric is deprecated`, `the rational private module is deprecated`: private mpmath modules that
  sympy 1.9 imports), in every old cell (mpmath 1.4.1) and in no new cell (mpmath 1.3.0). Harmless today; a future
  mpmath that drops those modules could break `import sympy` 1.9 and force the sympy floor up.

## 6. The one-command matrix

`benchmarks/xplat/pymatrix/` on wp7-pyver (README.md there documents options, steps, modes, the classification
registry and how to rerun part of a run):

```
benchmarks/xplat/pymatrix/matrix.sh CAND_DIR -n NAME -H "host:workers[:big] ..." [-t DEADLINE_MIN] [-w "CELL ..."] -o REPORT.md
```

`CAND_DIR` = `dist/<name>/` with `COMMIT`, `repo.tar.gz`, `SHA256SUMS`, `wheels/native/*.whl`, `wheels/pure/*.whl`.
It checks the checksums and the archive's commit, installs the interpreters with uv, builds the missing native
wheels and the sdist, locks `new`/`old` dependencies per Python, generates ~294 jobs per cell from the candidate's
own test files, runs them over the hosts (memory-capped, barrier before the XLIBM jobs, bytecode compiled first),
and writes the report: versions, counts per mode, fingerprints/stress/race, the packaging cell, every failure with
its class (product bug / test bug / dependency version / environment / expected / UNCLASSIFIED) and finding id, and
every count difference from the reference cell. Rerunning the same command resumes the run; `-r` regenerates
the report.

## 7. Verdict

- **Today's dependencies on cp311, cp312, cp313, cp314 (native wheel, pure wheel, numba and nonative modes): CLEAN.**
  - Every cell: native 7139 passed / 6 skipped and numba 6778 passed / 367 skipped, 0 failed;
  - fingerprints 24/24 + XLIBM 28/28 with 0 changed keys;
  - stress + sstress 12/12 clean, race 2/2;
  - cibuildwheel tests ok, cp311/cp313/cp314 build with 0 warnings, and the sdist installs and passes on every Python;
  - only the expected `tests/test_dem_sampler.py` rc=5.
- **Oldest installable dependencies: NOT CLEAN, by known findings only. b11 has none of the wp7-pyver fixes; no new
  product bug.**
  - py312-old (numpy 1.26.0, numba 0.59.0, sympy 1.9, cirq-core 1.0.0): F1 (40 failed per mode) and F3 (1 failed).
  - py313-old (numpy 2.1.0, numba 0.61.0, sympy 1.9, cirq-core 1.5.0): F3 (1 failed).
  - py314-old (numpy 2.3.2, numba 0.63.0, sympy 1.9, cirq-core 1.5.0): one flaky timing failure (T1). It is not a
    floor effect (the same 0.33-0.36 ratio with the newest deps), the test has 10-17% headroom on Python 3.14, and the
    outlier did not reproduce in ~600 samples.
  - py311-old (numpy 1.23.2, numba 0.57.0, sympy 1.9, cirq-core 1.0.0): partial (10/294) because the run was
    stopped externally at 21:22:57. What ran shows F1; F2 showed up as memory pressure.
  - All fingerprints, stress, sstress and race jobs of the floor cells are clean: no finding changes a sample.
- With wp7-pyver's 6de8522 (F1, accepted for b12), 340e726 (F3), e201e8a (F5) and d879351 (numba>=0.59, F2), every
  failure above except T1 goes away (validated on b10, reports/b10-pymatrix.md section 7).
- Free-threaded (informational): 3.13t cannot import sdim (numba has no free-threaded wheel). On 3.14t the pure
  wheel works with the GIL off; the native extension built from the sdist works but re-enables the GIL (no
  `FREE_THREADED` in nanobind_add_module). Not a supported configuration.

## Pushes (branch wp7-pyver; nothing pushed to integration)

- wp7-pyver e201e8a..9aaf4b0 (fast-forward, 21:10 PST): 9aaf4b0 "Python x dependency matrix: one command over CPython
  3.11-3.14, newest and lowest deps, all modes [skip ci]" - benchmarks/xplat/pymatrix/ (matrix.sh, mworker.sh,
  pkgcheck.sh, mjobs.py, mreport.py, stress_cache.py, perturb.c, constraints, README.md). Tooling only.
