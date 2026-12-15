# Python x dependency matrix: b12m

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/b12m, COMMIT 462192df96d8888aaf553f961d3eb7f23438b0e5
  - sha256 3324eaa800a47c6f... repo.tar.gz
  - sha256 890d4aa6d6fe3908... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 d557e54f61742a9d... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: /global/homes/s/sohan100/sdim-wp7-val/pymatrix/runs/b12m; hosts: login27, login28, login30, login31, login36, login39
- Reference cell for the differences: py312-new

## Builds (native wheel per Python, sdist)

- cp311 rc=0 secs=84 compiler_warnings=0 out=sdim-1.4.0-cp311-cp311-linux_x86_64.whl 
- cp312 candidate wheel sdim-1.4.0-cp312-cp312-linux_x86_64.whl
- cp313 rc=0 secs=84 compiler_warnings=0 out=sdim-1.4.0-cp313-cp313-linux_x86_64.whl 
- cp314 rc=0 secs=86 compiler_warnings=0 out=sdim-1.4.0-cp314-cp314-linux_x86_64.whl 
- sdist rc=0 secs=2 compiler_warnings=0 out=sdim-1.4.0.tar.gz 

## Cells

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py312-new | 3.12.15 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 72 / 110 | ok / ok | 10 |
| py311-new | 3.11.17 | 2.4.6 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.17.1 | 1.16.0 | 298/298 | 295 | 7299 / 6 / 1 | 6844 / 462 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 57 / 125 | ok / ok | 11 |
| py313-new | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 45 / 93 | ok / ok | 10 |
| py314-new | 3.14.8 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 298/298 | 295 | 7300 / 6 / 0 | 6843 / 462 / 1 | 24/24 / 28/28 | 12/12 | 2/2 | 44 / 93 | ok / ok | 9 |
| py311-old | 3.11.17 | 1.23.2 | 0.59.0 / 0.42.0 | 1.9 | 1.0.0 | 1.13.1 | 1.16.0 | 298/298 | 296 | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 88 / 148 | ok / ok | 11 |
| py312-old | 3.12.15 | 1.26.0 | 0.59.0 / 0.42.0 | 1.9 | 1.0.0 | 1.16.3 | 1.16.0 | 298/298 | 296 | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 84 / 167 | ok / ok | 10 |
| py313-old | 3.13.16 | 2.1.0 | 0.61.0 / 0.44.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7299 / 7 / 0 | 6843 / 463 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 66 / 105 | ok / ok | 10 |
| py314-old | 3.14.8 | 2.3.2 | 0.63.0 / 0.46.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 298/298 | 296 | 7300 / 6 / 0 | 6844 / 462 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 64 / 162 | ok / ok | 10 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

## Failures and their classification

| cell | job | rc | failed tests | tests | class | finding | note |
|---|---|---|---|---|---|---|---|
| py312-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-new | `t:native:tests/test_dem_backward.py` | 1 | 1 | tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds | test bug (timed outside the product's GC pause) | C | timed _compile(c).mechanisms(True) with the cyclic collector running, which from_circuit pauses; on 3.11 its collections add a step between 600 and 1200 rounds, ratio 7.4-11 vs bound 9; fixed on wp7-pyver 252b6ff (times inside sdim.dem._gc_paused) |
| py311-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:numba:tests/test_dem_robustness.py` | 1 | 1 | tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call | flaky test (CPU-time ratio, thin margin on Python 3.14) | T1 | asserts scan/total CPU time < 0.4; the ratio is 0.33-0.36 on 3.14 (0.24 on 3.12) whatever the dependencies, so a rare outlier fails it (b11 and b12m matrices: 1 failure each, both SDIM_NO_NATIVE=1; 0 in ~600 + 12 reruns) |
| py314-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py311-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: expected: 16, flaky test (CPU-time ratio, thin margin on Python 3.14): 1, test bug (timed outside the product's GC pause): 1

## Differences from py312-new

- py311-new `t:native:tests/test_dem_backward.py`: {'passed': 91} -> {'failed': 1, 'passed': 90}: +1 failed (C)
- py314-new `t:numba:tests/test_dem_robustness.py`: {'passed': 37} -> {'failed': 1, 'passed': 36}: +1 failed (T1)
- py311-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py311-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py312-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py312-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES

## Packaging (cell pkg)

- `pkg:sdist:3.11` rc=0 (132 s): sdist on 3.11: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.12` rc=0 (130 s): sdist on 3.12: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.13` rc=0 (130 s): sdist on 3.13: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.14` rc=0 (158 s): sdist on 3.14: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (2 s): twine check rc=0: 7 passed, 0 warnings, 0 failed
- `pkg:ft:3.13t` rc=0 (133 s): ft 3.13t: pure wheel with deps rc=1 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False); sdist (deps with wheels) rc=0 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False)
- `pkg:ft:3.14t` rc=0 (121 s): ft 3.14t: pure wheel with deps rc=0 (report: sdim backend: numba (ImportError: cannot import name '_native' from 'sdim' (/tmp/sdim-matr; GIL before/after False False); sdist (deps with wheels) rc=0 (report: sdim backend: native, isa avx2 (supported: scalar, sse2, avx2); GIL before/after False True)

## Not run: 0 jobs


## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED

