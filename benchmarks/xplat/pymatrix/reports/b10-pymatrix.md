# b10 Python-version and dependency matrix (Linux x86_64) - cdb535b

Candidate: dist/b10 (COMMIT cdb535bfccb8edc2b7cd8a189045f2c978c6ea9a = origin/test-wp7-native-integration).
Everything up to b10 ran on one interpreter (Cray CPython 3.12.12). This adds CPython 3.11, 3.13 and 3.14, and the lowest
dependency versions on 3.11 and 3.12. Work dir: $HOME/sdim-wp7-val/pymatrix (interpreters, builds, locks, worker), batches
val/b10-py{311,313,314,311low,312low}{,fp} and val/pyver-py311fl{,fp}. Nothing pushed to integration; fix proposals are on
branch wp7-pyver (see Pushes).

Interpreters: uv 0.13.1 `uv python install --no-bin -i pymatrix/python` (python-build-standalone, GIL builds):
CPython 3.11.17, 3.13.16, 3.14.8 (and 3.12.15, unused). The 3.12 runs use the Cray CPython 3.12.12 from dist/b10.
~/.local/bin untouched.

## 1. Native wheel builds (exactly like dist/b10)

`pymatrix/build.sh TAG PYTHON native`: clean extract of dist/b10/repo.tar.gz, `SDIM_REQUIRE_NATIVE=1`,
`SOURCE_DATE_EPOCH=1797302259` (commit time of cdb535b), `uv build --wheel -p PYTHON --build-constraint
tools/build-constraints.txt` (scikit-build-core 1.2.0, nanobind 3.1.0), CMake 3.28.3, Ninja. Logs: pymatrix/logs/build-*.log.

| tag | interpreter | result | secs | compiler | warnings | wheel sha256 |
|---|---|---|---|---|---|---|
| py311 | 3.11.17 (uv) | ok, sdim-1.4.0-cp311-cp311-linux_x86_64.whl | 63 | GNU 14.3.0 | 0 | 6aac8eb0016fc137 |
| py313 | 3.13.16 (uv) | ok, sdim-1.4.0-cp313-cp313-linux_x86_64.whl | 65 | GNU 14.3.0 | 0 | 80126042ae54b523 |
| py314 | 3.14.8 (uv) | ok, sdim-1.4.0-cp314-cp314-linux_x86_64.whl | 60 | GNU 14.3.0 | 0 | 0a028961e62581de |
| py312repro | Cray 3.12.12 | ok, sdim-1.4.0-cp312-cp312-linux_x86_64.whl | 63 | GNU 14.3.0 | 0 | cf140c40ec20afbd |

- The cp312 rebuild is byte-identical to dist/b10's native wheel (sha256 cf140c40ec20...), so the recipe reproduces dist/b10.
- 0 compiler warnings in every build. native/CMakeLists.txt adds no -W flags, so these are GCC 14 defaults.
  Each log has only the 37 ninja steps; the "error" in the logs is the nanobind file name error.cpp.o.
- HARNESS finding: the first cp311/cp313/cp314 builds failed at CMake configure:
  "SDIM_REQUIRE_NATIVE is set, but sdim._native cannot be built: the C++ compiler /usr/bin/c++ has no C++20 mode"
  (log: build-py311-native-gcc7.log).
  - Cause: scikit-build-core sets CXX from the interpreter's sysconfig (scikit_build_core/builder/generator.py:199-202).
    The python-build-standalone interpreters report `c++`, which is /usr/bin/c++ (GCC 7.5, no C++20) on Perlmutter.
    Cray Python reports `g++`, which is GCC 14.3.0 via gcc-native/14 on PATH.
  - This is the documented behaviour (README: GCC 10+ needed; SDIM_REQUIRE_NATIVE turns the fallback into an error), not an SDIM bug.
  - Rebuilt with CXX=/opt/cray/pe/gcc-native/14/bin/g++, the dist/b10 compiler.

## 2. Dependency sets, install and import

Locks are in pymatrix/req, resolved with `uv pip compile` against the real interpreter.
- Direct requirements: sdim's 4 runtime deps, plus the test/shepherd deps pytest, stim, pymatching, matplotlib and scipy, plus nanobind==3.1.0.
  nanobind is pinned to the build constraint because the new test_native macOS-symbol test reads nanobind's symbol list.
- "today" resolves every direct requirement at its highest version.
- "low" pins sdim's 4 deps at uv's `--resolution lowest-direct --only-binary :all:` result. The other direct requirements
  stay at their highest compatible versions, as in the CI floors job (tests.yml:39-48: floors.txt + unpinned pytest/stim).

| batch | interpreter | numpy | numba / llvmlite | sympy | cirq-core | scipy | pandas | matplotlib | stim | pymatching | pytest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b10-py311 | 3.11.17 | 2.4.6 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.17.1 | 3.0.6 | 3.11.2 | 1.16.0 | 2.4.0 | 9.2.0 |
| b10-py313 | 3.13.16 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.18.1 | 3.0.6 | 3.11.2 | 1.16.0 | 2.4.0 | 9.2.0 |
| b10-py314 | 3.14.8 | 2.5.5 | 0.68.1 / 0.50.0 | 1.14.0 | 1.7.0 | 1.18.1 | 3.0.6 | 3.11.2 | 1.16.0 | 2.4.0 | 9.2.0 |
| b10-py311low | 3.11.17 | **1.23.2** | **0.57.0** / 0.40.1 | **1.9** | **1.0.0** | 1.13.1 | 2.3.3 | 3.10.9 | 1.16.0 | 2.4.0 | 9.2.0 |
| b10-py312low | Cray 3.12.12 | **1.26.0** | **0.59.0** / 0.42.0 | **1.9** | **1.0.0** | 1.16.3 | 3.0.6 | 3.11.2 | 1.16.0 | 2.4.0 | 9.2.0 |

- numba has cp314 wheels today (0.68.1), so every interpreter runs both modes: native, and numba with the pure wheel
  plus SDIM_NO_NATIVE=1. No mode had to be dropped.
- On 3.11, uv's lowest-direct is exactly the declared floors (numpy 1.23.2, numba 0.57.0, sympy 1.9, cirq-core 1.0.0).
- The declared floors are 3.11-only. The lowest versions with wheels (`--only-binary :all:`) are:
  - 3.12: numpy 1.26.0, numba 0.59.0, cirq-core 1.0.0, sympy 1.9;
  - 3.13: numpy 2.1.0, numba 0.61.0, cirq-core 1.5.0, sympy 1.9;
  - 3.14: numpy 2.3.2, numba 0.63.0, cirq-core 1.5.0, sympy 1.9.
- Without --only-binary, lowest-direct on 3.12 picks the 3.11 floors as sdists (numba 0.57.0 / llvmlite 0.40.1, numpy 1.23.2).
  numba 0.57 does not support 3.12, so that set cannot be installed (see section 5).
- Import / `sdim._backend.report()` from the setup check of every venv:
  - native venvs: `sdim backend: native, isa avx2 (supported: scalar, sse2, avx2)`;
  - pure venvs: `sdim backend: numba (SDIM_NO_NATIVE is set)`.
  - This holds on 3.11.17, 3.13.16, 3.14.8, 3.11.17-floors and 3.12.12-low.

## 3. Fingerprints (`--check`, all modes, clean then XLIBM 1/2), per interpreter

Each fingerprint batch ran entirely on one login node, in its own workdir and venvs, as in val/b10:
- 22 clean jobs (native avx2 and numba at q 2,3,5,7,65537,1000003,2147483629; sse2 and scalar at q 2,3,65537,2147483629);
- then a barrier, then 28 XLIBM jobs (XLIBM_MODE 1 and 2 x native avx2 and numba x the 7 q).

Assumption: "numba" means the pure wheel's venv with SDIM_NO_NATIVE=1 (as in val/b10), not `--all-modes`' numba leg inside the native venv.
The login CPUs (AMD) have scalar, sse2 and avx2 but no avx512, as in the b10 sweep.

| batch | node | jobs rc=0 | lines identical to b10's | changed keys | XLIBM window | .pyc/.nbi/.nbc written in or after it |
|---|---|---|---|---|---|---|
| b10-py311fp (3.11.17, today) | login11 | 50/50 | 50/50 | 0 | 19:14:52-19:16:49 | 0 |
| b10-py313fp (3.13.16, today) | login16 | 50/50 (1 re-run, see below) | 50/50 | 0 | 19:14:15-19:15:55 (+ re-run 19:22) | 0 |
| b10-py314fp (3.14.8, today) | login28 | 50/50 | 50/50 | 0 | 19:14:16-19:15:49 | 0 |
| b10-py312lowfp (3.12.12, numpy 1.26.0/numba 0.59.0) | login27 | 50/50 | 50/50 | 0 | 19:16:32-19:19:30 | 0 |
| b10-py311lowfp (3.11.17, declared floors) | login13 | running | | | | |

- Every line is exactly b10's: "check against benchmarks/fingerprints.json: 262 equal, ..." at q=2 and "244 equal, 0 changed, 0 missing, 0 new" elsewhere.
- Seeded outputs, DEM text, decoder predictions and task ids are therefore the same on 3.11 (the `#else` code paths of
  circuit_append.cpp:38, dem_sampler.cpp:35 and dem_edges.cpp:93), 3.13 and 3.14, and with numpy 1.26/numba 0.59.
- Cache trees were warm and unchanged through every XLIBM phase: pyc 15532-16180, nbi 244, nbc 417-422.
  py314 has 422 nbc: numba 0.68.1 keeps 5 more cache entries on 3.14 than on 3.13.
- Harness events, both cgroup OOM kills (root cause in section 5, H2):
  - py313fp `big:fp:native:avx2|1|65537` failed rc=1 with `concurrent.futures.process.BrokenProcessPool` at
    benchmarks/fingerprints.py:484: the spawned `_comparison_case` child was SIGKILLed.
    login16's per-user cgroup was at memory.peak=30720M (= memory.max) with oom_kill 2. Evidence is in val/b10-py313fp/oom-evidence.
    Re-run alone on the same node and warm workdir: rc=0, line identical to b10's, 0 cache files written.
  - py311lowfp `big:fp:numba:none|none|2147483629` was killed (rc=137, "Killed" in its log) on login13
    (cgroup oom_kill 4, 30.5/32 GB). Evidence is in val/b10-py311lowfp/oom-evidence. Re-queued, no result yet.

## 4. F4 packaging (pymatrix/f4.sh, plain `python -m venv` + pip 25, login06)

- `uv build --sdist` from the cdb535b archive: sdim-1.4.0.tar.gz, 75 entries, sha256 649890194aef...
- `twine check --strict` (twine 7.0.0) PASSED for: the sdist, the 4 native wheels (cp311/cp312/cp313/cp314) and the pure py3-none-any wheel.
- The cibuildwheel test set (pyproject `[tool.cibuildwheel] test-command`: test_native, test_frame_sampler,
  test_program, test_circuit, test_dem_compact) was run with `-W error::RuntimeWarning`.

| case | install | compiler | `report()` without env | with SDIM_NO_NATIVE=1 | pytest, no env | pytest, SDIM_NO_NATIVE=1 |
|---|---|---|---|---|---|---|
| sdist on Cray 3.12.12 | rc=0, 89 s | GNU 14.3.0 (sysconfig CXX = g++) | native, isa avx2 | numba (SDIM_NO_NATIVE is set) | 284 passed, 2 skipped | 260 passed, 26 skipped |
| sdist on uv 3.11.17, CXX=g++-14 | rc=0, 86 s | GNU 14.3.0 | native, isa avx2 | numba | 284 passed, 2 skipped | 260 passed, 26 skipped |
| sdist on uv 3.13.16, CXX=g++-14 | rc=0, 84 s | GNU 14.3.0 | native, isa avx2 | numba | 284 passed, 2 skipped | 260 passed, 26 skipped |
| sdist on uv 3.14.8, CXX=g++-14 | rc=0, 86 s | GNU 14.3.0 | native, isa avx2 | numba | 284 passed, 2 skipped | 260 passed, 26 skipped |
| sdist on uv 3.13.16, default compiler | rc=0, 32 s, wheel without `_native` | GNU 7.5.0 (/usr/bin/c++, no C++20) | numba (ImportError: cannot import name '_native' ...) | numba | 260 passed, 26 skipped | 260 passed, 26 skipped |
| pure wheel, Cray 3.12.12 | rc=0 | - | numba (ImportError ...) | numba (SDIM_NO_NATIVE is set) | 260 passed, 26 skipped | 260 passed, 26 skipped |
| pure wheel, uv 3.11.17 / 3.13.16 / 3.14.8 | rc=0 | - | numba (ImportError ...) | numba | 260 passed, 26 skipped (each) | 260 passed, 26 skipped (each) |

- The GCC 7.5 build prints the documented fallback. The CMake warning quoted in full:
  "sdim: building without the C++ extension sdim._native (the C++ compiler /usr/bin/c++ has no C++20 mode).
  sdim runs its numba kernels instead, with the same output."
- The pure wheel never crashes without the env var: `import sdim._native` raises `ImportError: No module named 'sdim._native'`,
  and `sdim._backend._native()` (sdim/_backend.py:40-55) records the error and returns None, so dispatch goes to numba.
- SDIM_REQUIRE_NATIVE=1 is not enforced by the library: a pure install still reports numba.
  It is read only by the tests (tests/test_native.py:27) and by CMake.
- The 26 skips in pure mode are the module-level skip of tests/test_native.py (line 29) and test_dem_compact's stim test.
  The 2 skips in native mode are:
  - `tests/test_native.py:281: needs Linux, nanobind, nm and the native/ sources` (the new macOS-symbol test; F4 venvs have no nanobind);
  - `tests/test_dem_compact.py:280: could not import 'stim'`.
  With nanobind==3.1.0 installed, test_native.py gives 81 passed, 0 skipped. In the test batches nanobind is installed, so that test runs.

## 5. Full test sweeps (sdim + shepherd, native and SDIM_NO_NATIVE=1)

Each batch ran the 238 b10 jobs:
- 224 `t:` test files: 81 sdim and 31 shepherd, each native and numba;
- 6 `stress:` jobs, 6 `sstress:` jobs (STRESS_SHARED=1, seeds 1234/7/99, native and numba);
- 2 `race:` jobs, which run 5 times `-k thread` over test_pymatching_batch and test_magic_exact_correction.

Further details:
- tests/test_frame_cache_threads.py is one of the `t:` jobs in both modes.
- The tool is pymatrix/pyworker.sh, which is tools/worker.sh with per-batch interpreter and lock. Shards ran on login nodes, one thread per job, at nice 19.
- Comparisons use val/b10/cmp/cmp.py against the b10 sweep (cdb535b, Cray 3.12.12, today's deps). Outputs are in pymatrix/cmp/.

| batch | jobs rc=0 | native passed / skipped / failed | numba passed / skipped / failed | race | stress + sstress lines vs b10 | non-zero rc |
|---|---|---|---|---|---|---|
| b10 (reference) | 236/238 | 7077 / 6 / 0 | 6737 / 346 / 0 | 6+6 passed | - | test_dem_sampler rc=5 x2 (0 tests, expected) |
| b10-py311 (3.11.17, today) | 236/238 | 7077 / 6 / 0 | 6737 / 346 / 0 | 6+6 | 0 differ | same 2 |
| b10-py313 (3.13.16, today) | 236/238 | 7077 / 6 / 0 | 6737 / 346 / 0 | 6+6 | 0 differ | same 2 |
| b10-py314 (3.14.8, today) | 236/238 | 7077 / 6 / 0 | 6737 / 346 / 0 | 6+6 | 0 differ | same 2 |
| b10-py312low (3.12.12, numpy 1.26.0 / numba 0.59.0 / sympy 1.9 / cirq-core 1.0.0) | 233/238 | 7035 / 7 / 41 | 6696 / 347 / 40 | 6+6 | 0 differ | same 2 + F1 x2 + F3 x1 |
| b10-py311low (3.11.17, declared floors: numpy 1.23.2 / numba 0.57.0 / sympy 1.9 / cirq-core 1.0.0); stopped after 2.2 h, partial | 20/22 of 238 (+ fp 7/7 of 50) | 661 / 1 / 2 (10 files) | 682 / 9 / 40 (8 files) | numba 6 passed | sstress native x3 mismatches=0 errors=0; 7 fp jobs 244 equal, 0 changed | F1 x1 (numba); F2 x1 (test_jit_modes native: 2 child processes timed out) |

- b10-py311low was stopped at 20:30 PST. It had 22 of 238 test results and 7 of 50 fingerprint results. Most of the CPU time went to F2: numba 0.57's cold compiles.
  - Fingerprint jobs took 3789-3980 s each, against 77-231 s in b10. The two runs at 2 s (scalar q=3, sse2 q=2147483629) found a warm cache.
  - The numba test files took 6-10x longer than in b10, e.g. test_dem_fault_count.py 1407 s vs 151 s, test_magic_verification.py native 2456 s vs 109 s.
- Every file that finished equals b10 file by file, apart from:
  - F1: shepherd/tests/test_pymatching_batch.py numba, 40 failed. These are the parametrizations of test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables.
  - The expected extra locator skip in tests/test_jit_modes.py.
  - F2 in tests/test_jit_modes.py native: test_cached_kernels_load_without_numba_registries_and_sample_the_same and test_loaded_kernel_entry_points_resolve_while_another_thread_links_them failed with `subprocess.TimeoutExpired ... timed out after 600 seconds`.
    - The cause is the child processes' cold numba compile, which exceeds the tests' own `timeout=600` (tests/test_jit_modes.py:440 and :525).
    - The same file passes on numba 0.59 (pyver-py311fl: 16 passed, 1 skipped, 207 s) and on numba 0.68 (b10: 17 passed, 152 s).
    - Classification: dependency version (F2), and the proposed floor numba>=0.59 (e04e573) removes it. The test was not weakened; a 600 s budget for one cold compile is reasonable.
- The proposed-floor batches pyver-py311fl/flfp (numpy 1.23.2 with numba 0.59, section 7) cover the same NumPy floor end to end.

- Logs of py311, py313 and py314 have 0 lines with Traceback, FAILED, "warning" or NumbaWarning.
  The per-file counts equal b10's file by file, so the 3.11 `#else` dict-watcher paths and 3.13/3.14 pass every test.
- py312low against b10, file by file:
  - shepherd/tests/test_pymatching_batch.py: 40 failed in both modes (F1);
  - tests/test_native_first_call.py native: 1 failed (F3);
  - tests/test_jit_modes.py: 1 more skip in both modes, expected. tests/test_jit_modes.py:119 skips when numba has no
    NUMBA_CACHE_LOCATOR_CLASSES, which numba 0.59 lacks.
  - Everything else is equal to b10.
- py312low warnings come only from dependencies:
  - mpmath "bitcount function is deprecated" DeprecationWarnings, via sympy 1.9;
  - cirq-core 1.0's own `np.product` call (cirq/testing/circuit_compare.py:298), attributed by pytest to
    tests/test_unitary_protocols.py:105 and tests/test_t_gates.py:205. SDIM, shepherd and the tests never call np.product.

## 6. Findings

### F1 - shepherd test bug on NumPy 1.x (test-only; fixed on wp7-pyver 011c16e)

- Symptom: shepherd/tests/test_pymatching_batch.py::test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables,
  all 40 cases, TypeError at test_pymatching_batch.py:195, in both modes on numpy 1.26.0, and on 1.23.2 (py311low).
- Root cause: the reference helper `shortest_nonzero_closed_walk` (test_pymatching_batch.py:176) XORs a Python int walk
  label with np.uint64 masks. NumPy 1.x promotes Python int with uint64 to float64, which has no bitwise_xor.
  NumPy 2 (NEP 50) keeps uint64.
- Why CI never saw it: the floors job (tests.yml:39-50) runs only sdim's tests; the shepherd job installs the newest numpy.
- Fix (011c16e): the helper iterates `weights.tolist()` / `masks.tolist()`. The numba kernel under test still gets the
  original arrays, and the assertions are unchanged.
- Checked with numpy 1.26.0: native 155 passed; numba 146 passed, 9 skipped. numpy 2.5.5 gives the same counts as before.
- SDIM itself is not affected.

### F2 - numba 0.57/0.58 cold compile takes ~10 min and 1.8 GB (dependency-version issue; fix proposed: numba>=0.59)

The first `sample_detectors` call with an empty numba cache, Python 3.11.17, numpy 1.23.2, same circuit, login28.
Script: pymatrix/numba_probe.py.

| numba / llvmlite | cold first call | cold peak RSS | warm-cache first call |
|---|---|---|---|
| 0.57.0 / 0.40.1 (declared floor) | 583 s | 1833 MB | 0.2 s, 129 MB |
| 0.57.1 | 580 s | | |
| 0.58.1 | 602 s | | |
| **0.59.0** / 0.42.0 | **61 s** | **380 MB** | 0.2 s, 126 MB |
| 0.59.1 | 70 s | | |
| 0.60.0 | 70 s | | |
| 0.68.1 (numpy 2.4.6) | 39 s | | |

- Root cause: numba 0.57/0.58's InlineInlinables pass deep-copies the IR of nested `inline="always"` helpers again and
  again (numba/core/inline_closurecall.py:375-391, via untyped_passes.py:311). This hits the frame sampler's `_event_run`
  (sdim/frame_events.py:1201; 15 `inline="always"` helpers in that file) and the DEM block kernels (sdim/dem.py; 12 there).
  - Evidence: pymatrix/logs/pyspy-py311lowfp-numba057.txt holds 3 `py-spy dump`s, 5 s apart, of the
    py311lowfp `fp:native:avx2|none|7` process after 50 min.
  - All 3 are in `InlineInlinables.run_pass` -> `InlineWorker.inline_ir.copy_ir` (inline_closurecall.py:375/378) ->
    `copy.deepcopy`. They are compiling `_sample_chunks_magic` for `_draw_blocks` (dem.py:4479-4480, from
    MagicSampler.sample, magic.py:4054).
  - On 0.59.0 the probe's compile takes 61 s.
- The cost is one-time per empty cache, i.e. after install or `sdim.precompile`. For results on the floors, see sections 3 and 5 (py311low, py311lowfp).
- But in the sweep, every worker process compiles its own kernels until the cache is warm. On the declared floors that
  makes the py311low/py311lowfp batches 10-30x slower than the others, and their jobs peak at 2-3.8 GB RSS.
  The sstress numba jobs reached 3.5-3.8 GB, which led to OOM kills (H2).
- Test-visible on the declared floor: tests/test_jit_modes.py native has 2 tests whose child process compiles on an
  empty cache within `timeout=600` (tests/test_jit_modes.py:440, :525). On numba 0.57 both exceeded it
  (`subprocess.TimeoutExpired`; b10-py311low, section 5); on 0.59 and 0.68 they pass.
- Fix on wp7-pyver (e04e573): `numba>=0.59` in pyproject.toml, with a comment at the floor, a CHANGELOG entry, and the
  poetry.lock content-hash.
  - numba 0.59.0 supports numpy 1.22-1.26 and Python 3.9-3.12, so the numpy floor 1.23.2 stays.
  - `sdim/_jit.py:45` `_TESTED_NUMBA` (57..68) is left as is; it only gates a warning.
  - Python 3.13 needs numba >= 0.61 and 3.14 needs >= 0.63, which pip resolves by itself; no markers are proposed.

### F3 - native and Python DEM-sampler cost differ in the last bit on NumPy < 2.3 (SDIM numerics; breaks CI's floors job; fix proposed)

- Symptom: tests/test_native_first_call.py::test_native_block_states_and_sum_match_numpy fails deterministically on
  numpy 1.26.0 (py312low) and 1.23.2: `native.numpy_sum(x) == float(x.sum())` at size 50001.
  - This is the configuration of CI's floors job (tests.yml:39-50: Python 3.11, numpy 1.23.2, `pytest -q`), so that job
    fails on every WP7 candidate from b7 on.
  - Not a b10 regression: `numpy_sum` and the test are in the b7, b8, b9 and b10 trees, and not on main 865bebb.
- Root cause:
  - NumPy before 2.3 reduces a contiguous float64 `x.sum()` in `np.getbufsize()` (8192) item buffers. Each buffer is
    summed pairwise and the buffer sums are added in turn.
  - NumPy 2.3 and later sum the whole array pairwise.
  - Evidence (pymatrix/npsum_np.py): 60 of 60 random arrays match the buffered model on numpy 1.23.2, 1.26.0, 1.26.4,
    2.0.2, 2.1.3 and 2.2.6, and the whole-array model on 2.3.0, 2.3.5 and 2.4.6.
  - sdim._native's `numpy_sum` (native/src/dem_sampler.cpp:75) is one whole-array pairwise sum. It gives the cost at
    dem_sampler.cpp:231, used by `DemSamplerCore.cost` and `_native_sampler_plan`.
  - The Python plan sums with `x.sum()` (sdim/dem.py `_shared_sample_plan`, :8042 and :8059). That plan is used when
    `_native_sampler_plan` returns None (dem.py:4211): no extension, or a model it doesn't pack.
  - So with more than 8192 live mechanisms the two costs can differ in the last bits on NumPy < 2.3.
- Impact: none on samples.
  - The cost only selects the thread count (`shots * cost > _SAMPLE_PARALLEL_WORK`, dem.py:4438/4448/4506/4550).
  - Every block's random state comes from its chunk index (`stream.states(first, n_chunks)`), so the draws do not depend
    on the number of threads.
  - Fingerprints are equal to b10's on numpy 1.26.0 (py312lowfp, 50/50).
- Fix on wp7-pyver (45c841e):
  - `sdim.dem._pairwise_sum` (dem.py:8087) splits the array at NumPy's pairwise split points until each part fits in one
    buffer, then uses `x.sum()`. So it is NumPy 2.3's whole-array pairwise sum on every NumPy, and `numpy_sum` equals it
    bit for bit.
  - Both cost lines use it.
  - test_native_block_states_and_sum_match_numpy compares `numpy_sum` with `_pairwise_sum` everywhere, and with
    `x.sum()` where NumPy >= 2.3 or the array fits in one buffer.
  - The new test_native_sampler_cost_matches_numpy_past_one_buffer compares the native and Python costs of models with
    8193, 24581 and 50001 mechanisms (`float.hex`).
  - Without the fix it fails on numpy 1.26.0 and 1.23.2 (0x1.585e229458f5cp+11 vs 0x1.585e229458f5bp+11 at 8193).
- Validation: see section 7.

### F5 - test_native_first_call identity-dtype test fails on NumPy 1.23.x (test-only; fixed on wp7-pyver d03a1bc)

- Symptom: tests/test_native_first_call.py::test_native_tableau_identity_copies_and_basis_check_match_numpy, native
  mode, on numpy 1.23.2 only (found in pyver-py311fl; with numba 0.57 the py311low batch had not reached that file yet).
  `native.basis_state(...)` returns None where the test expects False.
- Root cause: the test builds its table with `int64 array * Python int >= 2**32`. NumPy 1.23.x gives that product the
  dtype 'q' (`long long`, type number 9), and 1.24 and later give 'l' (number 7). Both are 64-bit, but they are
  different descriptors.
  - Bisected: 'q' on 1.23.2 and 1.23.5; 'l' on 1.24.4, 1.25.0, 1.25.2, 1.26.0 and 2.4.6.
  - The native fast paths accept only the exact int64 descriptor (`dtype == np.i64`, native/src/frame_first.cpp:151;
    also :38, and dem_sampler.cpp:566) and return None otherwise. The caller then uses the Python path
    (sdim/program.py:5677-5681). So the library result is correct, just not native-accelerated, for such arrays.
- Not a b10 regression: the test has been in the tree since b7. CI's floors job (numpy 1.23.2) would fail on it too.
- Fix (d03a1bc, test-only): `x = x.astype(np.int64)` after the test's `np.asarray`, with a comment on why.
  The assertions are unchanged.
- Validated:
  - tests/test_native_first_call.py native: 129 passed on numpy 1.23.2, 1.26.0 and 2.4.6;
  - numba mode on 1.23.2: 23 passed, 106 skipped.

### Harness findings (not SDIM)

- H1: uv's python-build-standalone interpreters report `CXX = c++` (/usr/bin/c++, GCC 7.5, no C++20) in sysconfig, and
  scikit-build-core uses it. Builds need CXX=g++-14; see section 1.
- H2: all my sessions share one 30 GiB per-user cgroup per login node (user-108819.slice, memory.max 32212254720).
  /tmp tmpfs files count as shmem in it. The OOM kills were:
  - py313fp `big:fp:native:avx2|1|65537` (re-run: equal to b10);
  - py311lowfp `big:fp:numba:none|none|2147483629`;
  - py311low `sstress:numba:1234` and `sstress:numba:7` (rc=137 after 999 s and 2261 s on login30, while other sessions'
    jobs ran on the same node; 3.5-3.8 GB each under numba 0.57).
  - The killed jobs were released and re-queued on a node with headroom. Logs are kept in pymatrix/oom/.

## 7. Validation of the proposed fixes and floor (wp7-pyver)

- **pyver-py311fl / pyver-py311flfp**:
  - Configuration: cp311 native and pure wheels built from wp7-pyver e04e573 (0 warnings) on Python 3.11.17, with the
    proposed floors numpy 1.23.2, numba 0.59.0 / llvmlite 0.42.0, sympy 1.9 and cirq-core 1.0.0 (lowest-direct with
    `numba>=0.59`).
  - Result: the 238 + 50 b10 jobs ran in 10-15 min wall on 28 workers. The same jobs on numba 0.57 (py311low) take hours.

  | batch | jobs rc=0 | native passed / skipped / failed | numba passed / skipped / failed | race | stress + sstress + fp lines vs b10 |
  |---|---|---|---|---|---|
  | pyver-py311fl | 235/238 | 7076 / 7 / 1 (F5) | 6736 / 348 / 0 | 6+6 | 0 differ |
  | pyver-py311flfp | 50/50 | - | - | - | 0 differ (clean, sse2/scalar, XLIBM 1 and 2) |

  - Every delta from b10 (7077 / 6 and 6737 / 346) is explained:
    - the new F3 test: +1 passed native, +1 skipped numba;
    - test_jit_modes: +1 skipped in both modes (numba 0.59 has no NUMBA_CACHE_LOCATOR_CLASSES);
    - F5: 1 failed native, fixed in d03a1bc.
  - The non-zero results were test_dem_sampler rc=5 x2 (expected) and F5.
- **F3 fix** (45c841e), as an overlay of the wp7-pyver sdim/dem.py and tests on the installed b10 wheels (pymatrix/f3_check.sh), run over the 13 DEM/native
  test files:
  - py312low (numpy 1.26.0): native 1191 passed; numba 897 passed, 294 skipped (b10: 1190 + the new test).
  - numpy 1.23.2: passes in pyver-py311fl above.
  - The wp7-pyver cp311 wheels on today's deps (numpy 2.4.6, numba 0.68.1, sympy 1.14.0, cirq-core 1.7.0) give the same
    counts: native 1191 passed; numba 897 passed, 294 skipped.
- **F5 fix** (d03a1bc): see F5.
- **F1 fix** (011c16e): see F1. Accepted by the coordinator for b12.

## 8. Verdict

- **cp311, cp313, cp314 (and cp312) with today's dependencies: CLEAN.**
  - Builds have 0 warnings, F4 packaging is OK, and fingerprints are equal to b10 in every mode, including XLIBM.
  - The full sweeps are identical to b10 file by file. This includes the 3.11 `#else` dict-watcher paths.
- **Declared dependency floors: NOT CLEAN.** None of the findings changes a sample or a fingerprint.
  - F1 is a shepherd test bug on NumPy 1.x (011c16e, accepted for b12).
  - F3 is a last-bit cost mismatch on NumPy < 2.3. It only selects threads, but its test fails (45c841e).
  - F5 is a test dtype bug on NumPy 1.23.x (d03a1bc).
  - F2: numba 0.57/0.58 cold compile is about 10x slower and needs 1.8-3.8 GB per process (e04e573 raises the floor
    to numba>=0.59).
  - Consequence for CI: the floors job (tests.yml:39-50, Python 3.11 + floors) would fail on b10 and b11 through F3 and
    F5, and run 10x slower through F2.
  - With 45c841e, e04e573 and d03a1bc, the floors configuration is clean (section 7).

## Pushes (branch wp7-pyver, fix proposals only; nothing pushed to integration)

- wp7-pyver 011c16e: shepherd tests: odd-cycle reference walk on Python ints, so it runs on NumPy 1.x [skip ci] (finding F1; test-only, assertions unchanged).
- wp7-pyver 011c16e..d03a1bc (fast-forward; 3 commits):
  - 45c841e: F3, `_pairwise_sum` for the Python DEM-sampler cost, plus a test;
  - e04e573: F2, `numba>=0.59`;
  - d03a1bc: F5, test-only int64 cast.
- wp7-pyver d03a1bc..e8174f2 (fast-forward): the one-command matrix tooling, benchmarks/xplat/pymatrix/ (see
  reports/b11-pymatrix.md, which is its first full run).
