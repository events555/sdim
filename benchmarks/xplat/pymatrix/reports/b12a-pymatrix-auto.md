# Python x dependency matrix: b12a

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/b12a, COMMIT 4bdaa2ea0ce821cd31963d97cdcc11774ef51df1
  - sha256 551f6e82919e4526... repo.tar.gz
  - sha256 a7e641890ec97659... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 f9db472ed3b9408e... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: /global/homes/s/sohan100/sdim-wp7-val/pymatrix/runs/b12a; hosts: login06, login11, login13, login27, login28, login39
- Reference cell for the differences: py312-new

## Builds (native wheel per Python, sdist)

- cp311 rc=0 secs=74 compiler_warnings=0 out=sdim-1.4.0-cp311-cp311-linux_x86_64.whl 
- cp312 candidate wheel sdim-1.4.0-cp312-cp312-linux_x86_64.whl
- cp313 rc=0 secs=72 compiler_warnings=0 out=sdim-1.4.0-cp313-cp313-linux_x86_64.whl 
- cp314 rc=0 secs=74 compiler_warnings=0 out=sdim-1.4.0-cp314-cp314-linux_x86_64.whl 
- sdist rc=0 secs=2 compiler_warnings=0 out=sdim-1.4.0.tar.gz 

## Cells

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py312-new | 3.12.15 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 52 / 85 | ok / ok | 9 |
| py311-new | 3.11.17 | 2.4.6 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.17.1 | 1.16.0 | 298/298 | 296 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 57 / 114 | ok / ok | 10 |
| py313-new | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 55 / 81 | ok / ok | 10 |
| py314-new | 3.14.8 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 295 | 7154 / 6 / 0 | 6788 / 371 / 1 | 24/24 / 28/28 | 12/12 | 2/2 | 47 / 84 | ok / ok | 9 |
| py311-old | 3.11.17 | 1.23.2 | 0.59.0 / 0.42.0 | 1.9 | 1.0.0 | 1.13.1 | 1.16.0 | 298/298 | 295 | 7153 / 7 / 0 | 6787 / 372 / 1 | 24/24 / 28/28 | 12/12 | 2/2 | 79 / 141 | ok / ok | 11 |
| py312-old | 3.12.15 | 1.26.0 | 0.59.0 / 0.42.0 | 1.9 | 1.0.0 | 1.16.3 | 1.16.0 | 298/298 | 296 | 7153 / 7 / 0 | 6788 / 372 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 81 / 146 | ok / ok | 10 |
| py313-old | 3.13.16 | 2.1.0 | 0.61.0 / 0.44.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7153 / 7 / 0 | 6788 / 372 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 52 / 95 | ok / ok | 10 |
| py314-old | 3.14.8 | 2.3.2 | 0.63.0 / 0.46.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7154 / 6 / 0 | 6789 / 371 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 55 / 92 | ok / ok | 9 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

## Failures and their classification

| cell | job | rc | failed tests | tests | class | finding | note |
|---|---|---|---|---|---|---|---|
| py312-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:numba:tests/test_tomography.py` | 1 | 1 | tests/test_tomography.py::test_random_circuits | dependency version (cirq-core >= 1.8) + thin test tolerance | A | cirq-core 1.8 no longer renormalizes final_state_vector, so the complex64 reference drifts up to 1.14e-5 against the 1.1e-5 bound (about 15% per run of [1000-3]); fixed on wp7-pyver 2625c25 (complex128) |
| py311-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-old | `t:numba:tests/test_tableau_runner.py` | 1 | 1 | tests/test_tableau_runner.py::test_matches_gate_loop_at_large_dimension | test bug (time bound includes numba's first compile) | B | a cold numba cache compiles the int32 narrow-copy kernels inside the 20 s bound (20-31 s; warm 0.03 s); fixed on wp7-pyver e9b329d (the bound leaves numba's compile events out) |
| py312-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: dependency version (cirq-core >= 1.8) + thin test tolerance: 1, expected: 16, test bug (time bound includes numba's first compile): 1

## Differences from py312-new

- py314-new `t:numba:tests/test_tomography.py`: {'passed': 16} -> {'failed': 1, 'passed': 15}: +1 failed (A)
- py311-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py311-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py311-old `t:numba:tests/test_tableau_runner.py`: {'passed': 269} -> {'failed': 1, 'passed': 268}: +1 failed (B)
- py312-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py312-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES

## Packaging (cell pkg)

- `pkg:sdist:3.11` rc=0 (126 s): sdist on 3.11: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.12` rc=0 (127 s): sdist on 3.12: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.13` rc=0 (122 s): sdist on 3.13: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.14` rc=0 (119 s): sdist on 3.14: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (2 s): twine check rc=0: 7 passed, 0 warnings, 0 failed
- `pkg:ft:3.13t` rc=0 (127 s): ft 3.13t: pure wheel with deps rc=1 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False); sdist (deps with wheels) rc=0 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False)
- `pkg:ft:3.14t` rc=0 (114 s): ft 3.14t: pure wheel with deps rc=0 (report: sdim backend: numba (ImportError: cannot import name '_native' from 'sdim' (/tmp/sdim-matr; GIL before/after False False); sdist (deps with wheels) rc=0 (report: sdim backend: native, isa avx2 (supported: scalar, sse2, avx2); GIL before/after False True)

## Not run: 0 jobs


## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED

