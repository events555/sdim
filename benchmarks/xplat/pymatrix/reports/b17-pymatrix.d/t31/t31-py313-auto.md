# Python x dependency matrix: t31-py313

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/t31, COMMIT 82edc39e9be4f9ecfbf3d85377d35c1c5ba3bf99
  - sha256 6d9533d74653d2b9... repo.tar.gz
  - sha256 af6148deee200f22... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 79fcd82ac7bbd48e... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: /tmp/pymatrix-t31/runs/t31-py313; hosts: login31
- Reference cell for the differences: py313-new

## Builds (native wheel per Python, sdist)

- cp313 rc=0 secs=74 compiler_warnings=0 out=sdim-1.4.0-cp313-cp313-linux_x86_64.whl 
- sdist rc=0 secs=1 compiler_warnings=0 out=sdim-1.4.0.tar.gz 

## Cells

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py313-old | 3.13.16 | 2.1.0 | 0.61.0 / 0.44.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 304/304 | 302 | 7482 / 43 / 0 | 6920 / 605 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 1 / 1 (prewarmed) | ok / ok | 17 |
| py313-new | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 304/304 | 302 | 7483 / 42 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 1 / 1 (prewarmed) | ok / ok | 28 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

## Failures and their classification

| cell | job | rc | failed tests | tests | class | finding | note |
|---|---|---|---|---|---|---|---|
| py313-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: expected: 4

## Differences from py313-new

- py313-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES

## Packaging (cell pkg)

- `pkg:sdist:3.13` rc=0 (129 s): sdist on 3.13: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (1 s): twine check rc=0: 4 passed, 0 warnings, 0 failed

## Not run: 0 jobs


## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED

