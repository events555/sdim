# t26 (da7fb31) on Linux aarch64 (emulated): results

Candidate: dist/t26 = da7fb31 (snapshot 03:24 PST), the coordinator's likely final candidate: b19 353af3a + t24
d857717 (review-native-core 8b1233f, audit 83e8623, sanitize a26fa5a, bench-review, xplat-arm64 9ac2b62, xplat-kit,
xplat-windows) + t25 (review-native-dem c980942, xplat-linux af8e89e) + startup c0c7364..review-startup 4dea450 (lazy
JIT, fork-safe no-JIT lock) + loop V fix 758c360. Its native sources are a superset of t24's (= b20 if its SDE sweep is
clean), so these runs also cover t24's native code; t24's own wheel was not built here. Same setup as the other results
files in this directory: static `qemu-aarch64` (TCG, `-cpu neoverse-n2` unless a row names another CPU) + static proot
+ the `quay.io/pypa/manylinux_2_28_aarch64` rootfs, on one Perlmutter compute node pinned to CPUs 64-127. Times are
PST on 2026-12-15. Nothing here ran on GitHub Actions.

Native changes b19 (= b18's wheel, RESULTS-b18.md) -> t26: `dem_walk.cpp`/`.hpp` (`make_plan_of` copies the pack it
plans from; the first tables that pass the checks are copied once and the walk reads those copies, including
`pmax_v`/`keep_v` copies of `bin_pmax`/`bin_log_keep`: the same values, no new arithmetic), `frame_detectors.cpp`
(`linear_groups` keeps a tuple of its groups and re-checks every place it reads), `frame_events.cpp`, `module.cpp`
and `tableau_run.cpp` (integer: GF(2) jump polynomials, `tableau_reduce`, a `thread_local` touched at import against
glibc bug 19924). `native/CMakeLists.txt`, `pyproject.toml`, `benchmarks/fingerprints.py`/`.json` and
`.github/workflows/wheels.yml` are unchanged since b12. Python: the lazy JIT (`sdim/_lazy_jit.py`, `_jit_words.py`,
`_sampling.py`, `_tls.py`, shepherd `decoders/_jit.py`) and the modules that now use it, `circuit.py`; tests:
test_fork_resolution.py and shepherd test_timing_budget.py (new), api_hygiene, audit_restored, frame_events,
jit_modes, lazy_imports, native, native_dem_args, tableau_runner, shepherd test_edges.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `b557d67733c4` | build 568 s (native 548, auditwheel 5, pure 9), 03:35-03:44; `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `85faf343b68e` | every file identical to x86_64's t26 pure wheel |

`objdump -d` of the t26 `_native` (464,683 lines, 464,092 instructions): fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul
1299, fadd 1959, fsub 2656, fdiv 1146 (b15-b18's counts); the only libm import is `log`. b18 -> t26 floating point
(`fp_seq.py` on the two disassemblies: every fmul/fadd/fsub/fdiv/fsqrt/fcvt*/scvtf/ucvtf/frint*/fneg/fabs/fmax*/fmin*/fcmp*/fcsel
with its registers): 14,012 instructions in both, the same multiset (0 only in b18, 0 only in t26); in address order 6
blocks of 219 instructions sit at other addresses (moved code). So the new native code adds no floating-point
instruction and changes none.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 t26 (.so f678e2cfe9e8 = the
wheel's): scalar = sse2 = avx2 = numba = b12 x86 scalar (0 of 4872 differ).

| CPU (`qemu -cpu`) | vector length | native neon | native scalar | numba |
| --- | --- | --- | --- | --- |
| neoverse-n2 (SVE2) | 128 | 0 of 4872 differ (101 s) | 0 of 4872 differ (90 s) | 0 of 4872 differ (141 s) |
| neoverse-n1 (no SVE) | - | 0 of 4872 differ (370 s) | 0 of 4872 differ (361 s) | 0 of 4872 differ (1176 s) |
| a64fx (SVE) | 512 | 0 of 4872 differ (520 s) | 0 of 4872 differ (511 s) | not run (b18: 0 differ) |

Each row is compared with x86_64 t26 native scalar; the native runs ran in parallel from 03:58:16 and the numba ones
from 04:11 (after the pure venv's precompile), so the times include contention. All 8 runs: 0 of 4872 differ.

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

neon 7 q then scalar 4 q from 03:58:36, XLIBM neon after each clean neon run, numba 7 q + XLIBM numba from 04:11.
Every finished run: `0 changed, 0 missing, 0 new` (262 keys equal at q=2, 244 at every other q).

| mode | q=2 | q=3 | q=5 | q=7 | q=65537 | q=1000003 | q=2147483629 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native neon | 429 s | 418 s | 574 s | 3006 s | 2747 s | 530 s | 513 s |
| native scalar | 350 s | 323 s | - | - | 2615 s | - | 466 s |
| numba | 451 s | 685 s | 734 s | 3038 s | 2800 s | 661 s | 505 s |

XLIBM (libm results moved by one ulp, `LD_PRELOAD=libperturb.so`, modes 1 and 2, each run in a copy of the venv made
after its clean run): neon and numba at q=2, 3, 5, 1000003, 2147483629, both modes: 20 of 20 runs `0 changed`
(102-265 s each); numba cache files before = after in every copy (nothing compiled under the shim).

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Queues q-t26n (121 native jobs: stress/race first, then the files t24-t26 change, the files on the dem_walk /
linear_groups / lazy-JIT paths, then every other file but tomography) from 03:59 and q-t26p (the same 121 in numba)
from 04:11, compared file by file with the x86_64 t26 sweep (val/t26, `compare_tests.py`):

| run | files | aarch64 passed / failed / skipped | x86_64, same files |
| --- | --- | --- | --- |
| native tests/ | 82 of 83 | 6035 / 6 / 64 | 6065 / 0 / 40 |
| native shepherd/tests | 33 of 33 | 1262 / 4 / 2 | 1266 / 0 / 2 |
| numba tests/ | 67 of 83 | 5049 / 8 / 517 | 5073 / 0 / 501 |
| numba shepherd/tests | 2 of 33 | 86 / 1 / 0 | 87 / 0 / 0 |
| stress, sstress, race | 5 + 5 | all rc=0, 0 mismatches, 0 errors | - |

Every difference is one of two known kinds. (1) 24 stim-only skips per mode (`test_dem_compact` 1, `test_dem_gates` 8,
`test_dem_table_sampler` 6, `test_law_oracle` 7, `test_pauli_classes` 2; numba so far 16 of them): stim 1.16.0 has no
cp313 aarch64 wheel. (2) Wall-clock bounds of the b9-b18 timing list, the same test IDs as on every earlier candidate:
`test_dem_fired` replay_of_one_shot, `test_dem_table_lines` large_dimension [65537, 1000003, 2147483629],
`test_law_oracle` refuses_a_long_repetition_code_quickly and expression_cost_does_not_grow, shepherd `test_benchmarks`
parent_stops_a_slow_stage, `test_bulk_build` apply_with_all_different_params [3] [2147483629], `test_edges`
[lines-65537]; numba also `test_dem_fast_paths` sampler_cost and `test_jit_modes` read_only_install (600 s subprocess
timeout). Not finished at 05:14: native `test_magic_theory` (5047 s on b18); numba 47 of 121 jobs (the cap is shared
with the t27 and t31 runs, which went first). `tests/test_dem_sampler.py` ends with rc=5 ("no tests ran") in both
modes on both platforms (x86_64 val/t26 too): at t26 it is a benchmark script with no `test_` function.

`test_edges` `[lines-65537]` was checked directly: t26 gives shepherd's bounds `time_budget()`
(`shepherd/tests/_timing.py`: the limit times `SDIM_TEST_TIME_SCALE`, which the module offers for slow builds). Run
alone unscaled it measured 9.98 s against 2.0 s and failed; with `SDIM_TEST_TIME_SCALE=20` the same test passed
(16.3 s).

Cross-version (`.xpyc.sh t26 ... cp311`, the CI job of CPython 3.11, the only one that runs the 36 3.11-only
`test_native.py` cases that run the GC inside the extension's allocations), 04:09-04:32: build 595 s, venv (wheel +
`pytest` from PyPI, as cibuildwheel's `test-requires = ["pytest"]`) 517 s, `report()` native neon, the CI's five
files **339 passed, 2 skipped** (261 s). cp313 in q-t26n has 304 passed, 37 skipped on the same files (x86_64 val/t26:
305 passed, 36 skipped; the extra aarch64 skip is `test_dem_compact.py`'s `importorskip("stim")`: stim 1.16.0 has no cp313
aarch64 wheel on PyPI and the aarch64 test venvs, like CI's, do not install it). cp311 = 304 + the 36 3.11-only cases - 1: `test_native.py:874` skips with "needs Linux,
nanobind, nm and the native/ sources" because the CI venv (like CI's) has no nanobind, while the pinned cp313 venv
does. Extra files (`XTESTS`: tableau_runner, frame_values, native_compile, lazy_imports; 04:32-04:58, 1570 s):
**467 passed, 1 failed**. The failure is `test_lazy_imports.py::test_native_pymatching_decoding_does_not_initialize_numba`:
`ModuleNotFoundError: No module named 'pymatching'` raised as "The 'pymatching_keppens' decoder needs PyMatching". The
CI-style venv has no PyMatching (an optional `[mwpm]` extra), and the test's subprocess imports
`shepherd.decoders.pymatching_keppens` (line 199; 253 at t31/t32) before its own `importlib.util.find_spec('pymatching')`
fallback (line 222; 276 at t31/t32), so it fails wherever PyMatching is absent, on any platform; CI never runs this file in such a venv.
With PyMatching installed (the pinned cp313 venvs) the file passes on aarch64 as on x86_64: 10 passed (t26), 12 passed
(t31). Not a platform difference; a test-guard gap, reported for the owner (moving the two pymatching decoder imports
under the guard would make the fallback reachable).

Wheel: `sdim-1.4.0-cp311-cp311-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` sha256 a67ae7be3743...; total cp311
run 2955 s (04:09:07-04:58:22).

## Proven / not proven

Proven for t26 (= b21) on emulated aarch64 (qemu neoverse-n2, manylinux_2_28 rootfs, GCC 14 toolset): native neon,
native scalar and numba give the x86_64 bits on every ISA digest case (8 of 8 runs 0 of 4872 differ, 3 CPU models)
and on every fingerprint key (18 of 18 clean runs, 20 XLIBM runs, all 0 changed); the test files that ran pass
as on x86_64 apart from the 24 stim-only skips per mode and the known wall-clock bounds. Not proven: real-silicon
timing (emulation is 20-36x slower; the hosted ubuntu-24.04-arm probes of loop C cover it), the unfinished jobs listed
above, and the cp311 file `test_lazy_imports.py` without PyMatching (test-guard gap above, all platforms).
