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
