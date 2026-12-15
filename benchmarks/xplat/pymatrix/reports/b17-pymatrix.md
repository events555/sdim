FINAL-HEAD t31 python-matrix: ISSUES: (1) test-only, not a product bug: tests/test_lazy_imports.py:253 imports the PyMatching decoders without checking that PyMatching is installed. The test therefore fails in the tests.yml floors job (replicated: 1 failed, 6235 passed) and in the newest-deps test job (replicated on 3.14: 1 failed, 6200 passed); the wheel and 3.15 jobs do not install PyMatching either. Fix pushed on wp7-pyver 194afcf. Otherwise all 8 cells are clean; one fingerprint job was killed by an outside SIGTERM (environment) and re-ran clean 2/2. 82edc39

## Final head t31

Candidate `82edc39e9be4f9ecfbf3d85377d35c1c5ba3bf99` (`dist/t31`, `sha256sum -c SHA256SUMS` OK for repo.tar.gz and both wheels, 04:51 PST). The cp311/cp313/cp314 native wheels were built from the archive (SDIM_REQUIRE_NATIVE=1, SOURCE_DATE_EPOCH, tools/build-constraints.txt): rc=0, 72-74 s each, 0 compiler warnings. cp312 is the candidate's wheel. sdist builds and `twine check` pass on all 4 runs (4 passed, 0 warnings).

Setup: one matrix run per Python, with both cells (old first, then new) and 8 workers (2 of them big), nice 19 and the 22 GiB memory cap: 3.11 on login28, 3.12 on login36, 3.13 on login31, 3.14 on login13. Venvs are copied from uv's cache, not hard-linked. Every test file runs as its own pytest process. In each cell the 27 files under review run first, native and numba (`SDIM_NO_NATIVE=1`): test_lazy_imports, test_fork_resolution, test_circuit_bulk, test_jit_modes, test_dem_robustness, test_native, test_native_dem_args and all tests/test_dem*.py. Comparison is against the b17 archive of the same cell, job by job (`t31/t31cmp.py`).

Dependency sets are the same as b17: old = numpy 1.23.2/1.26.0/2.1.0/2.3.2 and numba 0.59.0/0.59.0/0.61.0/0.63.0 for 3.11/3.12/3.13/3.14, with sympy 1.9 and cirq-core 1.0.0 (1.5.0 on 3.13/3.14). new = numba 0.68.1, sympy 1.14.0, numpy 2.5.5 and cirq-core 1.8.0 (numpy 2.4.6 and cirq-core 1.7.0 on 3.11).

First pass (priority files, 54 jobs per cell):

| Cell | numpy / numba | priority jobs | unexpected nonzero | new warning signatures vs b17 | passed / skipped |
|---|---|---|---|---|---|
| py311-old | 1.23.2 / 0.59.0 | 54/54 (05:06) | 0 | 0 | 4691 / 125 |
| py312-old | 1.26.0 / 0.59.0 | 54/54 (05:06) | 0 | 0 | 4655 / 161 |
| py313-old | 2.1.0 / 0.61.0 | 54/54 (05:05) | 0 | 0 | 4655 / 161 |
| py314-old | 2.3.2 / 0.63.0 | 54/54 (05:05) | 0 | 0 | 4657 / 159 |
| py311-new | 2.4.6 / 0.68.1 | 54/54 (05:19) | 0 | 0 | 4693 / 123 |
| py312-new | 2.5.5 / 0.68.1 | 54/54 (05:38, with the full cell; login36 was shared and at times above the memory cap) | 0 | 0 | 4657 / 159 |
| py313-new | 2.5.5 / 0.68.1 | 54/54 (05:19) | 0 | 0 | 4657 / 159 |
| py314-new | 2.5.5 / 0.68.1 | 54/54 (05:19) | 0 | 0 | 4657 / 159 |

- The only rc≠0 results are the expected rc=5 of the empty `tests/test_dem_sampler.py`. No Numba warning in any log, and no traceback in any passing log.
- The 20 warnings per old cell are the b17 signatures: mpmath deprecations (`mpnumeric`, `rational`, `bitcount`) from sympy 1.9, in test_jit_modes and test_dem_sampler_dtype.
- Every count change from b17 comes from new tests:
  - test_lazy_imports: 5 → 12 test functions; passed 5 → 12 in both modes.
  - test_fork_resolution: new file, 3 tests; 3 passed in both modes.
  - test_circuit_bulk: 42 → 48 functions, with parametrized fork tests; passed 402 → 410.
  - test_native: 42 → 44 functions; native +2 passed, numba +2 skipped.
  - test_native_dem_args: 11 → 14 functions; native passed 34 → 42, numba skipped 34 → 42.
- 3.14/old `test_dem_robustness` (numba) now passes 37/37 (b17: rc=1, T1). The fix db5e31b is in t31.
- The old cells on numba < 0.63 (3.11, 3.12, 3.13) have 2 more skips and 2 fewer passes than the new cell of the same Python, the same as b17: `tests/test_jit_modes.py:122` skips with "this numba has no NUMBA_CACHE_LOCATOR_CLASSES", once in the native job and once in the numba job. 3.14/old (numba 0.63.0) and 3.14/new have equal counts.
- Static check of the numba internals `sdim/_lazy_jit.py` uses, on numba 0.59.0 as installed:
  - `_CompilerLock.is_locked` is at numba/core/compiler_lock.py:25.
  - `cpu_target` contexts are numba's `threadsafe_cached_property` (numba/core/registry.py:3,15,20).
  - `CPUContext.init` is under `@global_compiler_lock` (numba/core/cpu.py:48).
  - `refresh()` is at numba/core/base.py:261 and numba/core/typing/context.py:153.
- Python 3.14 fork and start-method behaviour:
  - The fork tests (test_fork_resolution.py:56,94 and test_circuit_bulk.py:1155-1344) call `os.fork()` directly and ignore the 3.12+ multi-threaded-fork `DeprecationWarning` locally. They do not depend on the multiprocessing default start method, which is forkserver on 3.14.
  - `tests/test_dem_fast_paths.py:717` asks for `mp.get_context("fork")` explicitly, after joining its threads.
  - `benchmarks/fingerprints.py:483` uses `spawn` explicitly.
  - `sdim.precompile` uses subprocesses and a ThreadPoolExecutor.
  - All of these passed on 3.14/old.


Full matrix (all 304 jobs per cell; every test file in its own process, native and numba; fingerprints clean 24 and XLIBM 28; stress, sstress and race; cibuildwheel test files; finished 05:29-05:38 PST):

| Cell | jobs | unexpected nonzero | new warning signatures vs b17 | native passed / skipped / failed | numba passed / skipped / failed | fp clean / XLIBM | stress+sstress / race | wall min |
|---|---|---|---|---|---|---|---|---|
| py311-old | 304/304 | 0 | 0 | 7518 / 7 / 0 | 6920 / 605 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 19 |
| py311-new | 304/304 | 0 | 0 | 7519 / 6 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 32 |
| py312-old | 304/304 | 0 | 0 | 7482 / 43 / 0 | 6920 / 605 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 22 |
| py312-new | 304/304 | 0 | 0 | 7483 / 42 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 37 |
| py313-old | 304/304 | 0 | 0 | 7482 / 43 / 0 | 6920 / 605 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 17 |
| py313-new | 304/304 | 0 | 0 | 7483 / 42 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 28 |
| py314-old | 304/304 | 0 | 0 | 7483 / 42 / 0 | 6921 / 604 / 0 | 24/24 / 28/28 | 12/12 / 2/2 | 18 |
| py314-new | 304/304 | 1: `big:fp:native:scalar\|none\|65537` rc=143, outside SIGTERM (finding 2); re-ran clean 2/2 | 1, from that kill: the 3.14 `resource_tracker` leaked-semaphore UserWarning | 7483 / 42 / 0 | 6921 / 604 / 0 | 23/24 (24/24 with the re-run) / 28/28 | 12/12 / 2/2 | 18 |

- The only other nonzero results are the expected rc=5 of the empty `tests/test_dem_sampler.py` (2 per cell). 0 jobs were not run. No passing log has a Traceback, NumbaWarning or FAILED line. No job is both 2x and 60 s slower than in b17.
- Warnings match b17 job by job: 162 per old cell (the sympy 1.9 mpmath deprecations); 614 on py312-old, from numpy 1.26.0 under numba, the same per-job counts as b17; 0 on the new cells.
- Builds: cp311, cp313 and cp314 rc=0 in 72-74 s with 0 compiler warnings; cp312 is the candidate wheel. `pkg:sdist` on every Python: rc=0, 0 compiler warnings, pytest rc=0. `twine check`: 4 passed, 0 warnings.
- Count changes against b17 are the same in all 8 cells, and every one is a new test:
  - test_lazy_imports 5 → 12; test_fork_resolution new (3); test_circuit_bulk 402 → 410; shepherd test_timing_budget new (3).
  - test_native: native 135 → 137, numba +2 skipped. test_native_dem_args: native 34 → 42, numba skipped 34 → 42.
  - test_audit_restored 27 → 35 (14 → 16 functions). test_tableau_runner: native 281 → 286, numba +5 skipped "needs sdim._native" (33 → 34 functions). test_frame_events: native 69 → 71, numba +2 skipped "needs the C++ extension" (16 → 18 functions).
  - test_api_hygiene and test_law_oracle changed but their counts did not.
  - On py314-old, test_dem_robustness (numba) also goes from 36 passed + T1 failure to 37 passed.
- Old versus new cell of the same Python: on numba < 0.63, `tests/test_jit_modes.py:122` skips once per mode. Native on 3.11 skips 6 tests (new cell), against 42 on 3.12-3.14; b17 had the same split (6 against 42).

### t31 findings

1. **Test bug (classified test-only, not a product bug): `tests/test_lazy_imports.py::test_native_pymatching_decoding_does_not_initialize_numba` fails wherever PyMatching is not installed.**
   - Cause: the subprocess code at tests/test_lazy_imports.py:253 (added in cd2d948) imports `shepherd.decoders.pymatching_keppens` and `shepherd.decoders.pymatching_binarized_qudit_syndromes` unconditionally. Both raise `ImportError: The 'pymatching_keppens' decoder needs PyMatching. Install it with: pip install -e ".[mwpm]"` (shepherd/src/shepherd/decoders/pymatching_keppens.py:67-69). The decode part was already guarded by `find_spec('pymatching')` at line 276; the imports were not.
   - Who hits it: PyMatching is an optional extra (`shepherd[mwpm]`). tests.yml's test job (`pip install -e . pytest stim`, 3.11-3.14), its floors job, its wheel job and its 3.15 job do not install it, so this test would fail in all of them. The matrix cells install shepherd with `mwpm`, which is why all 8 cells pass it.
   - Evidence: the replicated CI floors job (login36; Python 3.11; numpy==1.23.2, sympy==1.9, cirq-core==1.0, numba==0.59 read from pyproject.toml as tests.yml does; pytest stim; `pip install --no-deps -e .`; native required; one pytest process, `--ignore=tests/test_tomography.py`) gives rc=1: `1 failed, 6235 passed, 5 skipped, 17 warnings in 1815.64s`. The only FAILED is this test; the 17 warnings are the b17 mpmath deprecations (b17: 6193 passed, 5 skipped, 17 warnings). Run alone in that venv it fails the same way. In a tests.yml-style newest-deps venv (Python 3.12, `pip install -e . pytest stim`, login28, `t31/ci-newest-lazy-3.12.txt`), the shipped file gives 1 failed / 11 passed with native and with `SDIM_NO_NATIVE=1`.
   - The tests.yml newest-deps test job, replicated on Python 3.14 (login28; `pip install -e . pytest stim`, numpy 2.5.5, numba 0.68.1, sympy 1.14.0, cirq-core 1.8.0, no PyMatching; native required; one pytest process; `t31/ci-newest.sh`, `t31/cinew-3.14-result.txt`), gives rc=1: `1 failed, 6200 passed, 40 skipped in 1067.01s`, 0 warnings. The only FAILED is this test. So, run as one process without PyMatching, no other test fails or warns.
   - Fix (test-only, smallest change): guard those two imports with the same `importlib.util.find_spec('pymatching')` check. After the fix, newest deps: 12 passed without PyMatching (native and `SDIM_NO_NATIVE=1`), and 12 passed with pymatching 2.4.0. Floors setup on login31 (`t31/floors-lazy.txt`; numpy 1.23.2, numba 0.59.0, no PyMatching): shipped file 1 failed / 11 passed; fixed file 12 passed native and 12 passed with `SDIM_NO_NATIVE=1`. With PyMatching the decode check still runs and prints `checked True`. Pushed as `wp7-pyver` `194afcf` (fast-forward c4f8d6d..194afcf, on top of the merge of t31 `d060fc3`; the merge tree equals t31 except for the pymatrix report files).
2. **Environment, not a finding: py314-new `big:fp:native:scalar|none|65537` rc=143 after 52 s at 05:22:09 PST on login13.**
   - The log shows the job's `timeout 14400` process got SIGTERM from outside: `mworker.sh: line 123: 1348096 Terminated ... timeout 14400 nice -n 19 .../python -P benchmarks/fingerprints.py --quiet --check ... --q 65537`. Then comes the 3.14 `resource_tracker` warning about 5 leaked semaphores of the interrupted spawn pool (benchmarks/fingerprints.py:483).
   - Nothing in the matrix tool sends signals: mworker.sh, matrix.sh and run.sh contain no kill. A `timeout` that expires gives rc=124, not 143. None of my commands ran on login13 at 05:22. Another session's ASan fingerprint run (`/tmp/sanitize-t31`, same uid) started on login13 at about 05:20-05:22. I could not identify the sender: the system journal is not readable for this user.
   - The other 303 jobs of the cell, including the same check at avx2 (79 s) and sse2 (72 s) for q=65537, passed. b17 ran this job in 77 s with rc=0, and benchmarks/fingerprints.py is unchanged since b17.
   - Re-run (`t31/rerun-fp.sh`, `t31/rerun-py314-new-native-scalar_none_65537.txt`): same archived cp314 wheel (sha256 888672b1...), same requirements (numpy 2.5.5, numba 0.68.1), login13. 2/2 rc=0, `244 equal, 0 changed, 0 missing, 0 new`, 167 s cold numba cache then 81 s, no traceback or warning.

### t31 evidence and archives

- Scripts and small evidence: `reports/b17-pymatrix.d/t31/`, which holds run.sh, priority.py, t31cmp.py, check.sh, b17ref.sh, t31ref.sh, floors.sh, ci-newest.sh, ci-newest-lazy.sh, floors-lazy.sh and rerun-fp.sh, plus the auto reports `t31-py31X-auto.md`, the comparisons `full-py31X-{old,new}.txt` and the floors / CI / re-run outputs.
- Archives (`/global/cfs/cdirs/m4980/sohan100/sdim-archive/`, sha256):
  - `t31-py311-20261215T133319Z.tar.zst` 0c214585f01a227ddf43009903e6f32136f9226dac08c859b452d64ab19b2bdd
  - `t31-py312-20261215T133811Z.tar.zst` 35869beaa87b2929f67991efd6c83e992513e047665767093439c899a6dbb193
  - `t31-py313-20261215T132921Z.tar.zst` 509af8fe5ca64957d9f2008af791bda7009259fdfe173aca5b4133e936cd5077
  - `t31-py314-20261215T133119Z.tar.zst` 15e187e486ce177a460c69548ef8f6d2d47cf50865b0baeb83a7e7da152a65fc
  - `t31-ci-floors-20261215T132743Z.tar.zst` ef79f4084753a79fd0ec0f5d59762002007a8b21b3c548b6367cdb9627c3ab5c
  - `t31-ci-newest-3.14-20261215T134208Z.tar.zst` d87426ae94ea70558576e48500217ec726d6f99099e58a4f50509c23fcaad1cb
- Push: `wp7-pyver` c4f8d6d..194afcf at 05:20 PST, a fast-forward. d060fc3 merges origin/wp7-merge-t31 (82edc39); its tree equals t31 apart from the pymatrix report files. 194afcf is the test-only fix. No integration branch was pushed and no Actions run was triggered.
- Python 3.14: no test depends on the default start method (forkserver on 3.14). The fork tests fork directly and ignore the multi-threaded-fork DeprecationWarning locally; see the first-pass bullets. They passed in both 3.14 cells and in the single-process 3.14 CI replication.

---

# Earlier round: b17 (81ec04d)

## BLOCKERS

- b17 matrix has one known timing-test failure on 3.14/old. Test-only fix `eb98fe88fb70475a9f46114fe69aefa6f6664d4d` is validated and pushed to `wp7-pyver`; coordinator decision: merge the fix and validate the resulting candidate. The original b17 matrix is not clean. Python 3.9/3.10 are outside b17's declared support and its wheel refuses installation on both.

## Status

- 02:18 PST: b17 snapshot `81ec04deff9f5cb77f0ba8800cd375749be96ca3` SHA256SUMS verified. Fix 252b6ff is an ancestor and its GC pause is present in `tests/test_dem_backward.py`.
- Merged b17 into `wp7-pyver` as 4a2552c. At 02:44 PST pushed fast-forward `8e5a525..4a2552c` after the 3.12/latest cell passed; the merge tree is identical to b17. Remote head verified.
- The requested `$HOME/sdim-wp7-val/pymatrix/matrix.sh` does not exist; the actual tool is `pymatrix/matrix/matrix.sh`. Its unmodified defaults violate the new node-local storage rules, so the run uses isolated node-local copies.
- 02:21 PST: matrix processes running on login28 (3.11), login31 (3.12), and login30 (3.13 followed by 3.14), six workers per host. The separately replicated 3.11 CI floors job is running on login36.
- 02:25 PST: first matrix cells are in progress and the CI floors tests have started. login31's shared cgroup rose to 26.4 GB as other sessions started work there; the matrix stops claiming jobs above its 22 GiB cap. Its own node-local tree is 1.1 GiB. No completed-cell verdict yet.
- 02:31 PST: increased the three active cells from six to eight workers each (three big workers); shared cgroup memory was 14.2–19.9 GB and each scratch tree was 1.2 GiB or less. CI floors pytest reached 38%.
- 02:39 PST: first cells: 3.11 latest 274/302, 3.12 latest 277/302, 3.13 latest 164/302 jobs; no unexpected nonzero results observed yet. CI floors pytest reached 61%. These are partial results, not cell verdicts.
- 02:43 PST: 3.12/latest completed without unexpected failures or warnings; 3.12/old started. Other sessions temporarily raised shared cgroup use above 25 GB on login28 and login30, so our workers stopped claiming; their scratch trees were approximately 1.2 GiB.
- 02:48 PST: 3.11/latest completed without unexpected failures or warnings; 3.11/old started. Future login30 builds now wait for the shared cgroup to fall below 22 GiB before starting.
- 02:55 PST: 3.13/latest completed with no unexpected nonzero exits; its oldest cell is running. CI floors completed: 6193 passed, 5 skipped, 17 non-fatal third-party warnings. To avoid login28 memory contention, I stopped the incomplete 3.11/old run during prewarm (2/302 jobs completed), terminated only its identified prewarm processes, and restarted the entire cell on login39. The interrupted run is not counted as a product failure.
- 03:04 PST: 3.11/old, 3.12/old and 3.13/old are running on login39, login31 and login30, respectively, with eight workers each. The 3.14 cells follow the 3.13 cells on login30. No new workers were launched on login28.
- 03:12 PST: 3.12/old completed all 300 cell jobs with no unexpected exits, no missing jobs, and no new warning signatures against b12m. The other old cells remain in progress.
- 03:20 PST: 3.13/old completed all 300 jobs with no unexpected exits or new warning signatures; 3.14/latest has started building. The 3.11/old rerun remains in progress on login39.
- 03:23 PST: the full 3.11/old rerun completed and was audited: 300/300 jobs, no unexpected exit codes, no missing logs and no new warning signatures versus b12m. The 3.14/latest build has zero compiler warnings and its jobs are running.
- 03:29 PST status: six of eight supported cells are complete, with no unexpected exits or new warning signatures. 3.14/latest has 19/302 jobs complete and eight workers running on login30; 3.14/old is queued. CI floors passed. No final matrix verdict yet.
- 03:46 PST: 3.14/latest completed 300/300 jobs with no unexpected exits or new warning signatures; the 3.14/old cell is running. The b12m numba timing-test failure passed this time; one pass does not establish that the previously observed flakiness is fixed.
- 04:06 PST: all eight supported cells completed, and 3.14/old has the T1 timing-test failure described below. A focused load study reproduced the original failure in 1/48 full-file runs; a paired-measurement test change passed 48/48, and a deliberately slow scan still failed the unchanged 0.4 threshold. Cross-version validation is pending.
- 04:11 PST: cross-version full-file validation passed 37/37 for each of Python 3.11–3.14, both native and no-native, using installed b17 native wheels whose package files matched the wheel. The test-only fix was pushed as `wp7-pyver` `eb98fe8` (fast-forward from `4a2552c`); merge that commit, not the unmodified b17 matrix result.
- Report and supporting small evidence were pushed to `wp7-pyver` as `c4f8d6d` (fast-forward from `eb98fe8`); this branch includes the test fix. No integration branch was pushed.

## Findings (ranked)

- **Test failure, known T1 recurrence:** 3.14/old numba `tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call` failed on login30, scan 0.017551447 s / total 0.042550165 s = 0.4125 against 0.4. This cell passed on b12m, but the same unchanged test previously failed on b12m 3.14/latest and b11 3.14/old. The test and the involved scan/symbolic functions are unchanged between b12m and b17; the b12m load study observed 2/84 failures under load and 0/12 alone. On login39 with 3.14/old dependencies, the original failed 1/48 full-file runs under eight-way load (ratio 0.4099); paired measurements inside each symbolic call passed 48/48 under the same load. Injecting an extra 50 ms CPU-time scan failed the paired test at ratios 0.613–0.624, retaining the same 0.4 threshold. This finite experiment does not prove zero flakiness. Fix `eb98fe8` was validated in the full test file on 3.11–3.14, native and no-native.
- **Harness artifact:** the first cross-version fix-validation setup failed before running tests because it extracted an absolute wheel symlink without its target. The corrected setup extracts and verifies the actual wheel and completed all eight runs.

## What I ran

- `cd $HOME/sdim-wp7-val/dist/t19 && sha256sum -c SHA256SUMS`: all three files OK.
- `git merge-base --is-ancestor 252b6ff origin/wp7-merge-b17`: true.
- Python 3.9.25 and 3.10.22: `uv pip install --dry-run --no-deps` of the candidate pure wheel in isolated venvs; both reject `Requires-Python >=3.11`. The 3.10 interpreter was temporarily installed node-locally and removed.
- CI floors: exact workflow-generated dependency pins, `pip install -r floors.txt pytest stim`, `pip install --no-deps -e .`, and `python -m pytest -q --ignore=tests/test_tomography.py`; running with native extension required.
- On the installed b17 wheel and CPython 3.11.17, `tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds` passed in native mode (1 passed in 0.78s) and pure-wheel `SDIM_NO_NATIVE=1` mode (1 passed in 2.47s).

## Results

| Python | dependencies | native | no-native | fingerprints | CI warnings/errors |
|---|---|---|---|---|---|
| 3.9.25, 3.10.22 | any | unsupported; wheel rejects | unsupported; wheel rejects | not run | not run |
| 3.11 | latest | 7473 passed, 6 skipped | 6892 passed, 587 skipped | clean 24/24; XLIBM 28/28 | none observed |
| 3.11 | oldest | 7472 passed, 7 skipped | 6891 passed, 588 skipped | clean 24/24; XLIBM 28/28 | no fatal or new signatures |
| 3.12 | latest | 7437 passed, 42 skipped | 6892 passed, 587 skipped | clean 24/24; XLIBM 28/28 | none |
| 3.12 | oldest | 7436 passed, 43 skipped | 6891 passed, 588 skipped | clean 24/24; XLIBM 28/28 | no fatal or new signatures |
| 3.13 | latest | 7437 passed, 42 skipped | 6892 passed, 587 skipped | clean 24/24; XLIBM 28/28 | none observed |
| 3.13 | oldest | 7436 passed, 43 skipped | 6891 passed, 588 skipped | clean 24/24; XLIBM 28/28 | no fatal or new signatures |
| 3.14 | latest | 7437 passed, 42 skipped | 6892 passed, 587 skipped | clean 24/24; XLIBM 28/28 | none |
| 3.14 | oldest | 7437 passed, 42 skipped | 6891 passed, 587 skipped, **1 failed (T1)** | clean 24/24; XLIBM 28/28 | no fatal warning signatures |

Across all eight original cells: 2400/2400 cell jobs and 16/16 packaging jobs completed; 16 rc=5 results are the expected empty test file, and one rc=1 is T1. Native: 59565 passed, 267 skipped; no-native: 55132 passed, 4699 skipped, one failed. Fingerprints 416/416, stress 96/96 and race 16/16 passed. No warning treated as an error by `tests.yml` was observed.

## Open risks

- b17 declares Python >=3.11. Existing Python 3.9 and temporary Python 3.10 cannot install its wheel normally; a full dependency/test matrix on those runtimes would require overriding the package's support declaration and is not reported as supported.
- The 3.12/latest cell had 300/300 jobs and no unexpected exit codes (the two rc=5 results are the empty `tests/test_dem_sampler.py`); stress 12/12, race 2/2, cibuildwheel 2/2 and sdist/twine passed. Its per-test comparison against b12m has zero changed exit codes; new/changed test counts are detailed in `b17-pymatrix.d/compare-py312-new.txt`. No pytest warnings summary or Numba warning appeared in any job (`audit-py312-new.txt`).
- The 3.11/latest cell's sole exit-code change relative to b12m is the former GC-pause test failure changing from rc=1 to rc=0 (`test_dem_backward.py`: 91 passed). Its warning audit found none. The 36 extra native skips on Python 3.12 are new tests explicitly limited to 3.11's GC-inside-allocation behavior (`tests/test_native.py`:206,339,394,710; nine parameters each).
- The 3.13/latest per-job comparison against b12m has zero changed exit codes, and its pytest/build warning audit found none (`b17-pymatrix.d/compare-py313-new.txt`, `audit-py313-new.txt`).
- 3.12/old has zero exit-code changes and zero new per-job warning signatures relative to b12m. Its non-fatal warnings include mpmath deprecations and NumPy `product` deprecations attributed to `tests/test_t_gates.py:205` and `tests/test_unitary_protocols.py:105`; the same warnings occur in b12m. Full per-job summaries are in `b17-pymatrix.d/audit-py312-old.txt`.
- 3.11/old likewise has zero exit-code changes and zero new per-job warning signatures relative to b12m, including the existing non-fatal third-party warnings. Its 28 test-job count differences are recorded in `b17-pymatrix.d/compare-py311-old.txt`.
- 3.14/latest has no new warning signatures or failing jobs. Its one exit-code change versus b12m is `tests/test_dem_robustness.py::test_bytecode_scan_is_a_small_part_of_the_symbolic_call` in numba mode (b12m rc=1, b17 rc=0). The b12m report recorded load-dependent timing flakiness (2/84 under load, 0/12 alone); this passing run does not prove that the flakiness is fixed.
- 3.14/old has one exit-code change versus b12m, the T1 timing test described above; zero new warning signatures and no missing logs.
- One 3.13/latest fingerprint wall-time outlier, `big:fp:nonative:none|none|3`, took 86 s on login30 versus 41 s on login27 for b12m; both report 244 equal, 0 changed, 0 missing, 0 new. The runs used different shared hosts, so this is not a controlled performance comparison and its cause is unverified.
- The 3.12/old pure-wheel fingerprint job `big:fp:pure:none|none|3` took 66 s versus 5 s in b12m (both on login31 at different times); all fingerprints matched. Its wall-time difference has not been isolated, so it is not evidence of a controlled product regression.
- The exact 3.11 CI floors workflow completed with `numpy==1.23.2`, `sympy==1.9`, `cirq-core==1.0`, `numba==0.59.0`: **6193 passed, 5 skipped, 17 warnings**, exit 0. The backend was native, using the editable install as in the workflow. The warnings were `DeprecationWarning`s from mpmath 1.4.1 (mpnumeric, rational private module, bitcount); 13 were grouped under `test_circuit_io.py` (7), `test_dem_sampler_dtype.py` (2), and `test_t_gates.py` (4). These third-party warnings are not among b17's error filters (`sdim`-origin warnings and Numba deprecation categories); there were no warning-as-error failures. Details: `b17-pymatrix.d/floors-result.txt`.
- CI floors evidence archive: `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-ci-floors-20261215T105312Z.tar.zst`, SHA256 `a675a9a65bbb40992e1acfedf500d2a80f8dbb3bdea7f744b70d2c2372498889`.
- Completed 3.12/latest run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py312-new-20261215T104315Z.tar.zst`, SHA256 `1c2c051f5ebc26bdfce48e8a91095cafa1b8feaef74d9be8785f05a724c25439`.
- Completed 3.11/latest run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py311-new-20261215T104617Z.tar.zst`, SHA256 `0299a56b2b3f6ea3a1058221bcd5ed458a6f0f3f9643c987d7f9251ad6063b20`. All 300 jobs produced results; the only nonzero exits were the two expected empty-test-file rc=5 results.
- Completed 3.13/latest run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py313-new-20261215T105234Z.tar.zst`, SHA256 `cc96eb674288c0cf4aa151f5d79e7a244a336017da491768aa7276bbffe09502`.
- Completed 3.12/old run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py312-old-20261215T110919Z.tar.zst`, SHA256 `79c53433e4694d5f35adff454f88165de3d867ffdf8807ebe1e9d8ee17e918eb`.
- Completed 3.13/old run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py313-old-20261215T111906Z.tar.zst`, SHA256 `5947247227093aa3de51d0c5ee8237e3c873aaaeea3225b5797aa16ced246f5a`.
- Completed 3.11/old rerun archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py311-old-20261215T112254Z.tar.zst`, SHA256 `578d187e2b968e844156cc8896a97b8c3995702994454e1a9f1ca9a848a2812a`.
- Completed 3.14/latest run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py314-new-20261215T114236Z.tar.zst`, SHA256 `d8ee3dfe246be033baca06e8631244e2c0147941a1fa4cba92c1e0a2966c3a4a`.
- Completed 3.14/old run archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py314-old-20261215T120604Z.tar.zst`, SHA256 `cdc15d5ea6264d298211775316eb4ce52a778122d303f70f5c231ea674ff6e92`.
- T1 original/paired/injected load-study logs archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-t1-check-20261215T120519Z.tar.zst`, SHA256 `cf6703808b289f39ea3a5a27bf46ebcf4f5e1d5024cee419d3434bca81d89be8`.
- T1 cross-version validation logs archived at `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-t1-cross-20261215T121005Z.tar.zst`, SHA256 `692a7c592f5e39f9621ffb1af02c197e61b3ea81bdfc60a79f1d263ca9142065`.
- The deliberately interrupted 3.11/old run is archived separately as `/global/cfs/cdirs/m4980/sohan100/sdim-archive/b17-py311-old-20261215T105536Z.tar.zst` (SHA256 `3667646489a889a267cbb5c2b4c7cdb8ba1986d0916ee0580194a3ebe97fb38b`); it is incomplete and is superseded by the full login39 rerun. No exit 137 or -9 was found in the results before interruption.
- All b17 run directories and their built wheels were archived per cell, with checksums above; their node-local venvs and scratch were removed. The shared `pymatrix/runs` and `pymatrix/dist` roots still contain older b11/b12a/b12m and b10-era data, including another session's baseline, so they were not destructively archived or deleted without clear ownership. Standalone interpreters were retained.

## Final head t35: import-lock regression

Candidate `c3186b4a051888155469380428ec22929a68e770`; parent b25 `3d1e0e6c1cf7e84a887f27a46734bf496c242218`. The initializer, one test file and the changelog differ; native sources do not. Tested on the allocated Linux x86_64 compute node with fresh copy-mode environments and wheels built from the candidate. Installed native and pure package members were byte-compared with the wheels.

06:40 PST: **5/5 negative controls reproduced** `_frozen_importlib._DeadlockError: deadlock detected by _ModuleLock('sdim.tableau.dataclasses')` on the parent initializer; **5/5 candidate controls passed**. Each pair used the same new `two_submodules` test and dependencies. Cells: CPython 3.11.17, 3.12.15, 3.13.16, 3.14.8 and 3.11.17 with exact floors (NumPy 1.23.2, Numba 0.59.0, SymPy 1.9, cirq-core 1.0.0).

The repeat profiles are (1) native wheel with `shepherd[test,mwpm]` and Stim; (2) native editable `-e . pytest stim`, no PyMatching, as in CI; (3) pure wheel, pytest, neither PyMatching nor Stim. The CI command includes Stim. For the comparable full suites, native and pure both have Stim and no PyMatching. The runner verifies package path and backend before those suites.

One harness correction: collecting a second copy of `tests` against the native editable initially gave pytest `import file mismatch` at collection (the editable resolves its own source `tests` package). The native five-file and full runs use the editable's actual checkout; the initial collection errors remain in the evidence and are not test failures.

06:44 PST finding: two candidate repeats on **3.11 floors**, native extras and pure without Stim/PyMatching, failed `test_concurrent_first_import_and_first_kernel`: `NameError: name 'sys' is not defined` in `<frozen importlib._bootstrap>`, `_find_and_load` line 1170 (`module = sys.modules.get(name, _NEEDS_LOADING)`), called by `sdim.__getattr__` line 99. All eight threads reported the NameError in each log. This is **not** the `sdim.tableau.dataclasses` `_DeadlockError`. The old-tree barrier separately reproduced that original signature on 3.13 and 3.14. Investigating the distinct floors signature without replacing any first-run result.

06:47 PST: the same NameError is reproducible with **both initializers**, without manipulating module objects. In a separate diagnostic replay, pausing CPython 3.11's `importlib/__init__.py:31` immediately before it publishes the initialized `_frozen_importlib` alias lets another thread enter `sdim/dem.py:364` → `dataclasses.py:5` → `inspect.py:141` → `importlib.machinery` → `importlib._bootstrap`. The competing import executes the source copy of `_bootstrap`; `importlib._bootstrap is sys.modules['_frozen_importlib']` is then false, the copy lacks `sys`, and the canonical frozen module still has it. The next `sdim/__init__.py:99` dynamic import fails. With `import importlib` completed before starting the threads, the same controlled test passed on b25 and on t35. A stdlib-only control also reproduced the NameError without SDIM. The uninstrumented traces did not record module identity, so the scheduling experiment establishes a sufficient mechanism, not the precise interleaving of those two runs. Keep this failure separate from the tableau import-lock fix.

The candidate passed **750/750** fresh `loopc-conc.py` processes (`SWITCH=1e-5`, four CPUs per process, `RESULT bad=0` required). The parent failed 1/150 on 3.13 and 2/150 on 3.14. All three logs contain `_ModuleLock('sdim.tableau.dataclasses')`; 3.14 run 118 also records the opposite edge, `_ModuleLock('sdim.tableau')` from `gatedata.py:7`. The candidate passed 298/300 complete lazy-file runs (13 tests in each passing run); the two exceptions above were 12 passed / 1 failed. Separately, diagnostic replays without a forced schedule did not reproduce the NameError (160 per revision × two wheel profiles, plus the same counts with importlib preloaded). They do not replace the two original failures.

| Python | Lazy-file failures: extras / CI / bare (20 each) | Barrier failures: b25 / t35 (150 each) | t35 five CI files: native / pure, passed (skipped) | t35 full suite: native / pure, passed (skipped) |
|---|---|---|---|---|
| 3.11.17 | 0 / 0 / 0 | 0 / 0 | 341 (1) / 263 (79) | 6239 (4) / 5736 (507) |
| 3.12.15 | 0 / 0 / 0 | 0 / 0 | — | — |
| 3.13.16 | 0 / 0 / 0 | 1 / 0 | — | — |
| 3.14.8 | 0 / 0 / 0 | 2 / 0 | 305 (37) / 263 (79) | 6203 (40) / 5736 (507) |
| 3.11.17 floors | 1 / 0 / 1 | 0 / 0 | 341 (1) / 263 (79) | 6238 (5) / 5735 (508) |

The five CI files (`test_native`, `test_frame_sampler`, `test_program`, `test_circuit`, `test_dem_compact`) have identical counts on b25 and t35 for each matched mode. All requested full suites excluded only `tests/test_tomography.py` and returned zero. On b25, full native was 6238 (4 skipped) on 3.11 and 6202 (40 skipped) on 3.14: t35 adds one passing deterministic test. Full b25 pure-from-checkout was 5739 (503 skipped) on both versions. Comparing every collected node ID: the same new test passes, and four source-layout tests (three example notebooks and one circuit lookup) skip when the package is installed as a wheel. Those same four skip with identical reasons on the actual b25 and t35 pure wheels on **both** interpreters. There was no unexplained count difference. The floors full runs each emitted 17 non-fatal mpmath deprecation warnings.

**Decision:** the reported tableau import-lock cycle is fixed in the tested schedules. Do not mark the entire Python matrix green: the standard-library first-import failure on floors is separate and also reachable with b25. An isolated `-I -S` scheduling check reached the uninitialized bootstrap copy on 3.11 and 3.12, but not on 3.13 or 3.14. That check measures susceptibility, not a spontaneous SDIM failure on 3.12. For follow-up, evaluate initializing stdlib `importlib` before concurrent lazy lookup in the package; do not make the CI test pass by preloading it in the test itself.

Original process records, failure traces, and diagnostic scripts are in the validation workspace under `reports/b17-pymatrix.d/t35/`. Raw logs: `t35-pymatrix-c3186b4-20261215T150553Z.tar.zst` in the SDIM archive, SHA-256 `15922c68c09d9f10c98b5ac7a9b9f96d68feca9ecc6367e06591cec905834058` (1,852 entries). No candidate source, tests, or baselines were modified.

FINAL-HEAD t35 python-matrix: ISSUES CPython 3.11 floors: two lazy-file runs failed with importlib bootstrap NameError; original tableau lock cycle not observed on fix c3186b4
