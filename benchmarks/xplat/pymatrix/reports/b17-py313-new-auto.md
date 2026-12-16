# Python x dependency matrix: b17-py313-new

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/t19, COMMIT 16e71e5562adfb7b98550295ac0dcc224108724f
  - sha256 bf0355ef2655d25d... repo.tar.gz
  - sha256 4a59bdc9ec0c06a3... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 2cfdf612ec628032... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: /tmp/pymatrix-b17/runs/b17-py313-new; hosts: login30
- Reference cell for the differences: py313-new

## Builds (native wheel per Python, sdist)

- cp313 rc=0 secs=86 compiler_warnings=0 out=sdim-1.4.0-cp313-cp313-linux_x86_64.whl
- sdist rc=0 secs=2 compiler_warnings=0 out=sdim-1.4.0.tar.gz

## Cells

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py313-new | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 300/300 | 298 | 7437 / 42 / 0 | 6892 / 587 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 2 / 1 (prewarmed) | ok / ok | 26 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

## Failures and their classification

| cell | job | rc | failed tests | tests | class | finding | note |
|---|---|---|---|---|---|---|---|
| py313-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: expected: 2

## Differences from py313-new

None: every pytest count, fingerprint, stress and race summary line equals the reference cell's.

## Packaging (cell pkg)

- `pkg:sdist:3.13` rc=0 (167 s): sdist on 3.13: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (2 s): twine check rc=0: 4 passed, 0 warnings, 0 failed

## Not run: 0 jobs


## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED
