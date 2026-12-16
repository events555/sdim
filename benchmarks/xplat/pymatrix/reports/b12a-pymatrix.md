# b12a Python-version x dependency matrix (Linux x86_64)

- Candidate: `dist/b12a`, COMMIT 4bdaa2ea0ce821cd31963d97cdcc11774ef51df1 (= origin/test-wp7-native-integration
  = origin/wp7-merge-b12a), `sha256sum -c SHA256SUMS` OK; the archive's commit id matches.
  - repo.tar.gz 551f6e82..., native cp312 wheel a7e64189..., pure py3-none-any wheel f9db472e...
- Tool: the one-command matrix `benchmarks/xplat/pymatrix/matrix.sh dist/b12a -n b12a -H "..."` (on wp7-pyver), with
  94 workers at nice 19 on 6 login nodes (login28 20, login11 18, login13 16, login27 14, login06 14, login39 12).
  Workers started at 21:26:51 PST; all 2391 jobs had a result by 21:49 (about 23 min, 77 799 job-seconds).
  Auto report: `reports/b12a-pymatrix-auto.md` (per-job table and classification).
- Every Python that wheels.yml / cibuildwheel builds (pyproject.toml:92 `build = ["cp311-*","cp312-*","cp313-*","cp314-*"]`):
  CPython 3.11.17, 3.12.15, 3.13.16, 3.14.8 (uv-managed). cp312 uses the candidate's own wheel; cp311, cp313 and cp314
  native wheels were built from the archive exactly like the candidate (SDIM_REQUIRE_NATIVE=1, SOURCE_DATE_EPOCH,
  tools/build-constraints.txt): rc=0, 72-74 s each, **0 compiler warnings**; sdist rc=0.
- Two dependency sets per Python: **new** = what pip resolves today, **old** = the oldest versions that install on that
  Python, given the declared floors (numpy>=1.23.2, numba>=0.59, sympy>=1.9, cirq-core>=1.0).
- Each cell runs 298 jobs:
  - all 114 test files of sdim and shepherd in **native** (native wheel, SDIM_REQUIRE_NATIVE=1) and in **SDIM_NO_NATIVE=1**
    (numba backend, pure wheel): 228 jobs;
  - fingerprints `--check --all-modes` clean (24) and, after a barrier with compileall and a warm numba cache,
    XLIBM 1/2 (28);
  - stress_cache and STRESS_SHARED=1 sstress, seeds 1234/7/99, both modes (12); the thread race test (2);
    `sdim.precompile` timing (2);
  - the cibuildwheel test files with the pure wheel and no variable, and with the native wheel under SDIM_NO_NATIVE=1 (2).
- A ninth cell, pkg, runs the packaging checks (7 jobs).

## Verdict

**b12a: 0 product failures on cp311-cp314.** 2391/2391 jobs have a result. Every fingerprint (192 clean, 224 XLIBM), stress and
race job passes, and so do the builds, the sdist builds, twine and log hygiene. Besides the expected rc=5 of the empty
tests/test_dem_sampler.py (16 jobs), there are **2 single-test failures**, both root-caused, neither an SDIM bug:

| # | cell | test | class | root cause | fix |
|---|---|---|---|---|---|
| A | py314-new (cirq-core 1.8.0), SDIM_NO_NATIVE=1 | tests/test_tomography.py::test_random_circuits[1000-3] | dependency version (cirq-core 1.8.0) + thin test tolerance; flaky, about 15% per run | cirq 1.8.0 removed the final-state renormalization; complex64 drift up to 1.14e-5 vs bound 1.1e-5 | wp7-pyver 2625c25: the reference helper simulates in complex128 |
| B | py311-old (numba 0.59.0), SDIM_NO_NATIVE=1 | tests/test_tableau_runner.py::test_matches_gate_loop_at_large_dimension[narrow-65537-frame] | test bug (wall-clock bound includes JIT compilation); depends on job order and cache state | cold numba compile of the int32 narrow-copy kernels: 20-31 s inside a 20 s bound | wp7-pyver e9b329d: bound excludes numba's compile time |

## Per-version results

Counts are passed / skipped / failed summed over the 114 test files (xfailed not counted: test_audit_restored.py has
3 xfail in every cell and mode).

| Python | deps | numpy | numba | sympy | cirq-core | native | SDIM_NO_NATIVE=1 (numba) | fp clean / XLIBM | stress+sstress / race | cibw pure / native+NO_NATIVE | jobs rc=0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.11.17 | new | 2.4.6 | 0.68.1 | 1.14.0 | 1.7.0 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 (2 = rc 5 expected) |
| 3.11.17 | old | 1.23.2 | 0.59.0 | 1.9 | 1.0.0 | 7153 / 7 / 0 | 6787 / 372 / **1 (B)** | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 295/298 |
| 3.12.15 | new | 2.5.5 | 0.68.1 | 1.14.0 | 1.8.0 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.12.15 | old | 1.26.0 | 0.59.0 | 1.9 | 1.0.0 | 7153 / 7 / 0 | 6788 / 372 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.13.16 | new | 2.5.5 | 0.68.1 | 1.14.0 | 1.8.0 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.13.16 | old | 2.1.0 | 0.61.0 | 1.9 | 1.5.0 | 7153 / 7 / 0 | 6788 / 372 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |
| 3.14.8 | new | 2.5.5 | 0.68.1 | 1.14.0 | 1.8.0 | 7154 / 6 / 0 | 6788 / 371 / **1 (A)** | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 295/298 |
| 3.14.8 | old | 2.3.2 | 0.63.0 | 1.9 | 1.5.0 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24, 28/28 | 12/12, 2/2 | ok / ok | 296/298 |

Per Python (both dependency sets): failed tests native / SDIM_NO_NATIVE=1: **cp311 0 / 1 (B)**, **cp312 0 / 0**,
**cp313 0 / 0**, **cp314 0 / 1 (A)**.

- The old cells skip one more test per mode than the new ones: tests/test_jit_modes.py skips "this numba has no
  NUMBA_CACHE_LOCATOR_CLASSES" on numba 0.59/0.61 (expected; numba 0.63 in py314-old has it).
- Versus b11 (py312-new, native 7139 / 6, numba 6778 / 367): +15 native passed, +11 numba passed, +4 numba skipped, all from
  b12a's new tests: shepherd/tests/test_audit_pickle_compat.py +2/+2, tests/test_audit_restored.py +5/+5 (and 3 xfail),
  test_frame_cache.py +1/+1, test_frame_packed.py +2 / +2 skipped, test_native.py +1/+1, test_native_compile.py +1 / +1 skipped,
  test_native_first_call.py +1 / +1 skipped, test_simulator_plumbing.py +2/+2. Identical deltas in py311-new.
- Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED. Not run: 0.

## Failure A: tomography total probability with cirq-core 1.8.0

- Job `t:numba:tests/test_tomography.py`, py314-new on login13 (cirq-core 1.8.0): `Circuit 425: The sum of the amplitudes is not
  approximately 1`, sum = 0.99998885 (float32), |dev| = 1.115e-5. The assertion (tests/test_tomography.py:61) is
  `np.isclose(np.sum(amplitudes), 1, atol=1e-6)`, i.e. |dev| <= atol + rtol = 1.1e-5. The test is unseeded (1000 new random
  circuits per parametrization and run, sdim/random_circuit.py with Python `random`).
- The amplitudes come from the reference helper `cirq_statevector_from_circuit` (sdim/circuit_io.py:512-536,
  `cirq.Simulator().simulate(...).final_state_vector`, complex64), not from SDIM's sampler.
- Root cause: cirq-core 1.8.0 removed the renormalization from `StateVectorTrialResult.final_state_vector`
  (cirq/sim/state_vector_simulator.py; 1.7.0: `norm = np.linalg.norm(ret)`, `ret / norm` kept when it reduces the
  round-off of the total probability; 1.8.0: `return self._get_merged_sim_state().target_tensor.reshape(-1)`).
- Measured, d = 3, depth 1000, 12000 random circuits (scratch/tomo_norm.py, same statistic as the test):

  | cirq-core / dtype | Python | median dev | max dev | failures |
  |---|---|---|---|---|
  | 1.7.0 / complex64 | 3.12 | 1.19e-7 | 3.58e-7 | 0 |
  | 1.8.0 / complex64, seed set 1 | 3.12 | 9.18e-6 | 1.109e-5 | 1 |
  | 1.8.0 / complex64, seed set 2 | 3.12 and 3.14 (identical values) | 9.18e-6 | 1.138e-5 | 3 |
  | 1.8.0 / complex128 (fix) | 3.12 | 1.06e-13 | 1.30e-13 | 0 |

  Pooled, p = 4/24000 = 1.7e-4 per circuit: about 15% per run of [1000-3] (1000 circuits) and about 63% for at least one
  failure over the six runs of the matrix with cirq-core 1.8.0 (py312/313/314-new, native and numba; the reference comes
  from Cirq in both modes).

- Class: dependency version (cirq-core 1.8.0) exposing a float32 reference with a thin margin; flaky; not an SDIM bug.
- Fix (wp7-pyver 2625c25, "Simulate the Cirq reference state in complex128"): `cirq.Simulator(dtype=np.complex128)` in
  the helper (available in cirq-core 1.0 through 1.8), plus a CHANGELOG entry under Unreleased / Fixed, because the
  public helper now returns complex128 instead of complex64. The test is unchanged.
- Checked: every caller of the helper (tests/test_tomography.py, test_circuit_io.py, test_unitary_protocols.py,
  test_t_gates.py, test_circuit.py; 281 tests) passes in each of four environments:
  - cirq-core 1.8.0 on 3.12 with numba (488 s);
  - cirq-core 1.8.0 on 3.14 with numba (462 s);
  - cirq-core 1.8.0 on 3.12, native (438 s);
  - cirq-core 1.0.0 with numpy 1.23.2 on 3.11, numba (492 s).

## Failure B: large-dimension time bound with numba 0.59.0

- Job `t:numba:tests/test_tableau_runner.py`, py311-old on login06 (numba 0.59.0): `assert time.perf_counter() - start < 20`
  (tests/test_tableau_runner.py:230) failed with 29.96 s; the other 268 tests passed.
- Not a b11->b12a regression:
  - b12a's changes to sdim/tableau/tableau_runner.py are a native list compiler (`native.list_runner_program`, with a
    `has_noise` argument it fills) and how the result tableau's dict is filled (`_fresh_keys`). They do not touch the numba
    kernels that the bound timed.
  - The only change to the test file (line 862) is in another test.
  - In b11 the whole file passed in all 7 numba cells that ran it, in 47-92 s; the failing b12a job took 145.5 s.
  - Warm, the failing case takes 0.03 s on both numba versions.
- Root cause, measured on login28 with the installed b12a pure wheel (`--import-mode=append` as in the matrix), SDIM_NO_NATIVE=1:

  | numba | cold cache: [narrow-65537-one-shot] / [narrow-65537-frame] | warm cache |
  |---|---|---|
  | 0.68.1 | 15.35 s / 20.47 s (frame fails) | 0.14 s / 0.03 s |
  | 0.59.0 | 26.29 s / 31.17 s (both fail) | 0.08 s / 0.03 s |

  So the 20 s bound covers the first compilation of the kernels for the int32 narrow copy of the tableau (d = 65537 is the
  first int32 width; the run itself takes 0.03 s). Whether the matrix job fails depends on whether an earlier job on that
  host and venv had already cached them; with numba 0.59 (slower compiler) the frame case takes about 30 s, as observed
  (`E assert (281374.385614461 - 281344.423954622) < 20`).
- Class: test bug (timing bound includes one-time JIT compilation), order- and cache-dependent; not an SDIM bug.
- Fix (wp7-pyver e9b329d, "Leave numba's compiles out of the large-dimension time bound"): the bound subtracts the wall time
  of numba's compiles, recorded with numba's documented event API (`numba.core.event.install_recorder("numba:compile")`;
  loads from the cache are not compile events), so everything else stays bounded by 20 s. Cold: `-k large_dimension`
  24 passed on numba 0.59.0 and 0.68.1; whole file 269 passed on numba 0.59.0, 0.68.1 and native.

## Informational

- **P1, precompile coverage (performance, not correctness).** `python -m sdim.precompile` does not compile the
  noiseless narrow-copy tableau-runner kernels:
  - Its circuit (`_circuit`, sdim/precompile.py:30) has N1/N2 noise in every round (lines 45-51).
  - `TableauRunner._run` takes the narrow copy only without noise and with at least 2n operations
    (sdim/tableau/tableau_runner.py:871).
  - Measured: precompile into a fresh NUMBA_CACHE_DIR (283 cache files, 122 s), then the [narrow-65537-one-shot] test still
    took 10.9-11.4 s and left 25 more cache files. They cover 17 functions: tableau_runner `_run_kernel`, `_count_x_kernel`,
    `_recount_x_kernel`, `_hadamard_counted`, `_cnot_counted`, `_det_phase_counted`, `_any_nonzero`, `_first_nonzero`,
    `_hadamard_qubit_rows`, and the tableau_optimized `_hadamard`, `_phase`, `_pauli` and `_multiply` kernels and rows.
    [narrow-65537-frame] then took 1.4 s.
  - So a user's first noiseless tableau run of at least 2n operations on the numba backend pays that compile despite
    precompile, whose docstring (sdim/precompile.py:5) covers each tableau width (int8, int16 and int32).
  - Suggested fix for the precompile owner: also run a noiseless copy of `_circuit(q)` with shots in
    `_compile_dimension` (sdim/precompile.py:63). Not changed here.
- Free-threaded (informational, unchanged from b11): 3.13t `import sdim` fails (numba has no free-threaded wheel);
  3.14t pure wheel works with the GIL off; the sdist-built native extension re-enables the GIL (native/CMakeLists.txt
  lacks FREE_THREADED).
- T1 (tests/test_dem_robustness.py CPU-time ratio on 3.14) did not recur in b12a.

## Packaging (cell pkg)

- sdist built and installed (scikit-build-core/nanobind) and tested on 3.11, 3.12, 3.13, 3.14: compiler warnings 0, pytest rc=0.
- `twine check` on sdist + all wheels: 7 passed, 0 warnings.

## Push log (wp7-pyver)

Pushed at about 22:17 PST (commit time of 2625c25: 22:16:52), before the 23:00 b12 cut: `git push origin HEAD:refs/heads/wp7-pyver` gave
`10a8949..2625c25  HEAD -> wp7-pyver`. It was a fast-forward, checked with `git ls-remote` and `git merge-base --is-ancestor`.

| commit | subject |
|---|---|
| 28d92e8 | Merge test-wp7-native-integration b12a (4bdaa2e) into wp7-pyver [skip ci]. Against 4bdaa2e it adds only benchmarks/xplat/pymatrix/ |
| e9b329d | Leave numba's compiles out of the large-dimension time bound [skip ci] (fix B, tests/test_tableau_runner.py) |
| 2625c25 | Simulate the Cirq reference state in complex128 [skip ci] (fix A, sdim/circuit_io.py and CHANGELOG.md) |

`git diff 4bdaa2e 2625c25 -- sdim tests CHANGELOG.md` is the two fixes only. For b12, take e9b329d and 2625c25 (or
merge wp7-pyver; besides them it adds only benchmarks/xplat/pymatrix/).

Tooling: A and B are now entries of the KNOWN registry of benchmarks/xplat/pymatrix/mreport.py (and of its README), so a
matrix run on a later candidate classifies them if they recur. `reports/b12a-pymatrix-auto.md` was regenerated with them
(`matrix.sh dist/b12a -n b12a -r`): "By class: dependency version (cirq-core >= 1.8) + thin test tolerance: 1, expected: 16,
test bug (time bound includes numba's first compile): 1", 0 UNCLASSIFIED. This commit and the b12a reports went into
wp7-pyver after 2625c25 (see the next line).
