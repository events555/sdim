# Python x dependency matrix: b11

- Candidate: /global/u1/s/sohan100/sdim-wp7-val/dist/b11, COMMIT c1dcfe2052e22df6849958826392c28ab1b4b011
  - sha256 c6b9f6bf462c9646... repo.tar.gz
  - sha256 a2b36b7aea38eed3... wheels/native/sdim-1.4.0-cp312-cp312-linux_x86_64.whl
  - sha256 08c41c74dbb5613a... wheels/pure/sdim-1.4.0-py3-none-any.whl
- Run directory: runs/b11; hosts: login06, login11, login13, login16, login27, login28
- The deadline stopped new claims: jobs without a result are listed as not run.
- Reference cell for the differences: py312-new

## Builds (native wheel per Python, sdist)

- cp311 rc=0 secs=58 compiler_warnings=0 out=sdim-1.4.0-cp311-cp311-linux_x86_64.whl 
- cp312 candidate wheel sdim-1.4.0-cp312-cp312-linux_x86_64.whl
- cp313 rc=0 secs=58 compiler_warnings=0 out=sdim-1.4.0-cp313-cp313-linux_x86_64.whl 
- cp314 rc=0 secs=58 compiler_warnings=0 out=sdim-1.4.0-cp314-cp314-linux_x86_64.whl 
- sdist rc=0 secs=3 compiler_warnings=0 out=sdim-1.4.0.tar.gz 

## Cells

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
| py311-old | `t:native:shepherd/tests/test_pymatching_batch.py` | 1 | 40 | shepherd/tests/test_pymatching_batch.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables | test bug | F1 | NumPy 1.x: the reference helper XORs a Python int with np.uint64 (float64, no bitwise_xor); fixed on wp7-pyver 6de8522 |
| py312-old | `t:native:shepherd/tests/test_pymatching_batch.py` | 1 | 40 | shepherd/tests/test_pymatching_batch.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables | test bug | F1 | NumPy 1.x: the reference helper XORs a Python int with np.uint64 (float64, no bitwise_xor); fixed on wp7-pyver 6de8522 |
| py312-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py312-old | `t:native:tests/test_native_first_call.py` | 1 | 1 | tests/test_native_first_call.py::test_native_block_states_and_sum_match_numpy | product bug (numerics of the thread-count cost; samples unaffected) | F3 | NumPy < 2.3 sums float64 in 8192-item buffers, native numpy_sum is whole-array pairwise; fix on wp7-pyver 340e726 |
| py312-old | `t:numba:shepherd/tests/test_pymatching_batch.py` | 1 | 40 | shepherd/tests/test_pymatching_batch.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables | test bug | F1 | NumPy 1.x: the reference helper XORs a Python int with np.uint64 (float64, no bitwise_xor); fixed on wp7-pyver 6de8522 |
| py312-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py313-old | `t:native:tests/test_native_first_call.py` | 1 | 1 | tests/test_native_first_call.py::test_native_block_states_and_sum_match_numpy | product bug (numerics of the thread-count cost; samples unaffected) | F3 | NumPy < 2.3 sums float64 in 8192-item buffers, native numpy_sum is whole-array pairwise; fix on wp7-pyver 340e726 |
| py313-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:native:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |
| py314-old | `t:numba:tests/test_dem_robustness.py` | 1 | 1 | tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call | flaky test (CPU-time ratio, thin margin on Python 3.14) | T1 | asserts scan/total CPU time < 0.4; the ratio is 0.33-0.36 on 3.14 (0.24 on 3.12) whatever the dependencies, so a rare outlier fails it (b11 matrix: 1 failure, 0 in ~600 reruns) |
| py314-old | `t:numba:tests/test_dem_sampler.py` | 5 | 0 |  | expected | no-tests | tests/test_dem_sampler.py holds no tests, so pytest exits with 5 |

By class: expected: 14, flaky test (CPU-time ratio, thin margin on Python 3.14): 1, product bug (numerics of the thread-count cost; samples unaffected): 2, test bug: 3

## Differences from py312-new

- py311-old `t:native:shepherd/tests/test_pymatching_batch.py`: {'passed': 176} -> {'failed': 40, 'passed': 136}: +40 failed (F1)
- py312-old `t:native:shepherd/tests/test_pymatching_batch.py`: {'passed': 176} -> {'failed': 40, 'passed': 136}: +40 failed (F1)
- py312-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py312-old `t:native:tests/test_native_first_call.py`: {'passed': 129} -> {'failed': 1, 'passed': 128}: +1 failed (F3)
- py312-old `t:numba:shepherd/tests/test_pymatching_batch.py`: {'passed': 158, 'skipped': 18} -> {'failed': 40, 'passed': 118, 'skipped': 18}: +40 failed (F1)
- py312-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:native:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py313-old `t:native:tests/test_native_first_call.py`: {'passed': 129} -> {'failed': 1, 'passed': 128}: +1 failed (F3)
- py313-old `t:numba:tests/test_jit_modes.py`: {'passed': 17} -> {'passed': 16, 'skipped': 1}: +1 skipped (this numba has no NUMBA_CACHE_LOCATOR_CLASSES): expected: this numba has no NUMBA_CACHE_LOCATOR_CLASSES
- py314-old `t:numba:tests/test_dem_robustness.py`: {'passed': 37} -> {'failed': 1, 'passed': 36}: +1 failed (T1)

## Packaging (cell pkg)

- `pkg:sdist:3.11` rc=0 (124 s): sdist on 3.11: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.12` rc=0 (123 s): sdist on 3.12: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.13` rc=0 (118 s): sdist on 3.13: compiler warnings=0 pytest rc=0
- `pkg:sdist:3.14` rc=0 (121 s): sdist on 3.14: compiler warnings=0 pytest rc=0
- `pkg:twine:all` rc=0 (2 s): twine check rc=0: 7 passed, 0 warnings, 0 failed
- `pkg:ft:3.13t` rc=0 (104 s): ft 3.13t: pure wheel with deps rc=1 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False); sdist (deps with wheels) rc=0 (import sdim FAILED: ModuleNotFoundError No module named 'numba'; GIL before/after False False)
- `pkg:ft:3.14t` rc=0 (110 s): ft 3.14t: pure wheel with deps rc=0 (report: sdim backend: numba (ImportError: cannot import name '_native' from 'sdim' (/tmp/sdim-matr; GIL before/after False False); sdist (deps with wheels) rc=0 (report: sdim backend: native, isa avx2 (supported: scalar, sse2, avx2); GIL before/after False True)

## Not run: 284 jobs

- py311-old: 284 (cibw:pure:tests/test_native.py,tests/test_frame_sampler.py,tests/test_program.py,tests/test_circuit.py,tests/test_dem_compact.py, cibw:nonative:tests/test_native.py,tests/test_frame_sampler.py,tests/test_program.py,tests/test_circuit.py,tests/test_dem_compact.py, big:fp:pure:none|none|3, big:fp:nonative:none|none|3, pc:native:x, pc:numba:x, ...)

## Log hygiene: 0 passing jobs whose log has Traceback, NumbaWarning or FAILED

