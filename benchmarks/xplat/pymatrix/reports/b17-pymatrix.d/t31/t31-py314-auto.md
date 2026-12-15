# Python x dependency matrix: t31-py314

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/t31, COMMIT 82edc39e9be4f9ecfbf3d85377d35c1c5ba3bf99
  - sha256 6d9533d74653d2b9... repo.tar.gz
  - sha256 af6148deee200f22... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 79fcd82ac7bbd48e... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: /tmp/pymatrix-t31/runs/t31-py314; hosts: login13
- Reference cell for the differences: py314-new

## Builds (native wheel per Python, sdist)

- cp314 rc=0 secs=72 compiler_warnings=0 out=sdim-1.4.0-cp314-cp314-linux_x86_64.whl 
- sdist rc=0 secs=2 compiler_warnings=0 out=sdim-1.4.0.tar.gz 

## Cells

| cell | Python | numpy | numba / llvmlite | sympy | cirq-core | scipy | stim | results | rc=0 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / xlibm rc=0 | stress + sstress | race | precompile s (native / numba) | cibw pure / nonative | wall min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| py314-old | 3.14.8 | 2.3.2 | 0.63.0 / 0.46.0 | 1.9 | 1.5.0 | 1.18.1 | 1.16.0 | 304/304 | 302 | 7483 / 42 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 | 2/2 | 1 / 1 (prewarmed) | ok / ok | 18 |
| py314-new | 3.14.8 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.8.0 | 1.18.1 | 1.16.0 | 304/304 | 301 | 7483 / 42 / 0 | 6921 / 604 / 0 | 23/24 / 28/28 | 12/12 | 2/2 | 0 / 1 (prewarmed) | ok / ok | 18 |

Columns: results = jobs with a result / jobs; fp = fingerprint jobs with `--check` passing; stress counts the jobs with `mismatches=0 errors=0`; precompile = seconds of `python -m sdim.precompile --processes 1` on a cold cache (warm in prewarmed cells, whose hosts ran it before their first job); cibw = the cibuildwheel test files with the pure wheel and no variable / with the native wheel and SDIM_NO_NATIVE=1.

## Failures and their classification

| cell | job | rc | failed tests | tests | class | finding | note |
|---|---|---|---|---|---|---|---|
| py314-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `big:fp:native:scalar|none|65537` | 143 | 0 |  | environment | killed | SIGTERM |
| py314-new | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-new | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: environment: 1, expected: 4

## Differences from py314-new

- **py314-old `big:fp:native:scalar|none|65537`**:  -> check against benchmarks/fingerprints.json: 244 equal, 0 changed, 0 missing, 0 new: summary line differs

## Packaging (cell pkg)

- `pkg:sdist:3.14` rc=0 (130 s): sdist on 3.14: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (2 s): twine check rc=0: 4 passed, 0 warnings, 0 failed

## Not run: 0 jobs


## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED

