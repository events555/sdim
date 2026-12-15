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

Running (interim, 04:15): neon 7 q then scalar 4 q from 03:58:36, XLIBM neon after each clean neon run, numba 7 q +
XLIBM numba from 04:11. Done so far, all `0 changed, 0 missing, 0 new`: neon q=2 (262 equal, 429 s), q=3 (244, 418
s), q=5 (244, 574 s); scalar q=2 (262, 350 s), q=3 (244, 323 s).

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Running (interim, 04:15): queue q-t26n (121 native jobs: stress/race first, then the files t24-t26 change, the files
on the dem_walk / linear_groups / lazy-JIT paths, then every other file but tomography) from 03:59, q-t26p (numba)
from 04:11; compared with the x86_64 t26 sweep (val/t26) when they end. At 04:09, 20 of 121 native results, 19 rc=0;
the other is shepherd `test_edges`
`test_union_find_compiles_a_model_with_a_table_and_a_subgroup_mechanism[lines-65537]`, a wall-clock bound of the
b9-b18 timing list. t26 gives shepherd's bounds `time_budget()` (`shepherd/tests/_timing.py`: the limit times
`SDIM_TEST_TIME_SCALE`, which the module offers for slow builds), so this one was checked directly: run alone
unscaled it measured 9.98 s against 2.0 s and failed; with `SDIM_TEST_TIME_SCALE=20` the same test passed (16.3 s).

Cross-version (`.xpyc.sh t26 ... cp311`, the CI job of CPython 3.11, the only one that runs the 36 3.11-only
`test_native.py` cases that run the GC inside the extension's allocations), 04:09-04:32: build 595 s, venv (wheel +
`pytest` from PyPI, as cibuildwheel's `test-requires = ["pytest"]`) 517 s, `report()` native neon, the CI's five
files **339 passed, 2 skipped** (261 s). cp313 in q-t26n has 304 passed, 37 skipped on the same files (x86_64 val/t26:
305 passed, 36 skipped; the extra aarch64 skip is `test_dem_compact.py`'s `importorskip("stim")`: stim 1.16.0 has no cp313
aarch64 wheel on PyPI and the aarch64 test venvs, like CI's, do not install it). cp311 = 304 + the 36 3.11-only cases - 1: `test_native.py:874` skips with "needs Linux,
nanobind, nm and the native/ sources" because the CI venv (like CI's) has no nanobind, while the pinned cp313 venv
does. Extra files (tableau_runner, frame_values, native_compile, lazy_imports) running from 04:32.

## Proven / not proven

Interim (04:15): no difference from x86_64 so far. Written when the runs above end (before 05:30).
