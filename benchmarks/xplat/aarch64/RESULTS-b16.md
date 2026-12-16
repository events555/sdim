# b16 on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b16` 7d4d116 (`test-wp7-native-integration` from 01:46 to 02:07 PST) = the dist/t18
snapshot the runs used. Same setup as the other results files in this directory: static `qemu-aarch64` (TCG,
`-cpu neoverse-n2` unless a row names another CPU) + static proot + the `quay.io/pypa/manylinux_2_28_aarch64` rootfs,
a Perlmutter compute node pinned to CPUs 64-127 and two login nodes. Times are PST on 2026-12-15. Nothing here ran on
GitHub Actions. b17 (16e71e5) replaced b16 at 02:07, so the test queue below was stopped at 02:11 (claimed files
finish); the full runs moved to b17.

Native changes b15 (8704fc0) -> b16: dem_build.cpp holds each mechanism's probability and source text before Python
code can run; dem_sampler.cpp re-checks the list length and item type per mechanism; first_call.cpp re-checks the
parameters' length per block; dem_walk.cpp includes MSVC's `<intrin.h>` and writes `floor_sse41` with
`_mm_round_sd(..., _MM_FROUND_TO_NEG_INF)`, both inside `#if SDIM_WALK_X86`. No floating-point expression and no
aarch64 SIMD branch changed; CMakeLists.txt, fingerprints.py/.json, pyproject.toml and wheels.yml are unchanged.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `ae9baa770bf6` | `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `3c893aae788e` | every file identical to the x86_64 b16 pure wheel |

Build 613 s (native 590 s, auditwheel 5 s, pure 10 s). `objdump` of `_native` (458,195 lines): no fused multiply-add
instruction (fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 1299, fadd 1959, fsub 2656, fdiv 1146, the same counts as
b15); the only libm import is `log`.

## Fingerprints

Not run on b16's own tree: its floating-point object code has the same instruction counts as b15's, and the
fingerprint runs of b15 (t17) and b17 (t19, RESULTS-b18.md), on either side of it, are clean. b15 (8704fc0, its own
wheels, `fingerprints.py --check benchmarks/fingerprints.json --q <q>`, one process per mode and q, 01:26:53-03:05:47):

| mode | q values | result |
| --- | --- | --- |
| native neon | 2, 3, 5, 7, 65537, 1000003, 2147483629 | 7/7: 0 changed, 0 missing, 0 new |
| native scalar | 2, 3, 65537, 2147483629 | 4/4: 0 changed, 0 missing, 0 new |
| numba | 2, 3, 5, 7, 65537, 1000003, 2147483629 | 7/7: 0 changed, 0 missing, 0 new |
| XLIBM mode 1 (about half of libm's results moved by one ulp) | neon 7 q + numba 7 q | 14/14: 0 changed |
| XLIBM mode 2 (every finite nonzero libm result moved by one ulp) | neon 7 q + numba 7 q | 14/14: 0 changed |

XLIBM = `LD_PRELOAD` of the libperturb.so shim (tools/xlibm/perturb.c) over log, log1p, expm1, exp, log2, log10,
exp2 and pow; which results move, and in which direction, is a hash of the argument, so a run is reproducible.
q=2 has 262 keys, every other q 244. The numba cache file count is the same before and after every XLIBM run, so
nothing was compiled under the perturbed libm.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 b16 (.so sha256 13cd603e9ee9 = the
wheel's): scalar = sse2 = avx2 = numba = b12 x86 scalar. aarch64 (1554 s): native neon, native scalar and numba are
each **0 of 4872 cases different** from the x86_64 scalar reference on neoverse-n2 (SVE2-128; neon 106 s, scalar
96 s, numba 140 s), neoverse-n1 (no SVE; 443/432/1197 s) and a64fx (SVE-512; 602/592/1509 s).

## decode_tables (`decode_tables_native.py`, native vs the numba kernels it ports)

decode_tables.cpp and decode_presolve.cpp gained overflow and argument checks after b12, so the script ran again on
b16 (`run_dtn.sh`, one process per stage): every stage `ALL EQUAL` (random 849 s, shapes 470 s, presolve 164 s,
errors 29 s, inverses 21 s).

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Partial (the queue was stopped when b17 replaced b16). Compared with the x86_64 sweep of the same tree (val/t18):

| suite | mode | aarch64 passed / failed / skipped | x86_64 same files | files |
| --- | --- | --- | --- | --- |
| sdim tests | native | 2235 / 1 / 36 | 2236 / 0 / 36 | 21 of 83 |
| sdim tests | numba | 1771 / 0 / 388 | 1771 / 0 / 388 | 21 of 83 |
| shepherd tests | native | 179 / 1 / 0 | 180 / 0 / 0 | 4 of 32 |
| shepherd tests | numba | 315 / 1 / 65 | 316 / 0 / 65 | 5 of 32 |

The failures are wall-clock bounds that emulation exceeds (the b9/b11 list, probes 1-11 in the report):
`test_dem_fired::test_sampler_replay_of_one_shot_is_fast_after_the_first_call` and shepherd
`test_benchmarks::test_parent_stops_a_slow_stage`.

## Cache and thread stress (`stress_cache.py`, 8 threads, `sys.setswitchinterval(1e-6)`)

All 14 jobs of the x86_64 sweep's set pass: stress native 1-4 (18-24 s) and numba 1/2 (74-76 s) under bare qemu,
sstress native and numba seeds 7/99/1234 (proot, login nodes, 189-807 s): 320 checks each, 0 mismatches, 0 errors;
race native (538 s) and numba (680 s): 6 passed each.

## Other Python versions (`xpy.sh`, the CI job of another CPython)

Each row: the cp3xx wheel built in the rootfs as in CI, a fresh venv with the dependencies from PyPI (as in CI),
`report()`, the CI's five test files, then test_tableau_runner, test_frame_values, test_native_compile and
test_lazy_imports ("extra").

| CPython | build | venv | `report()` | CI test files | extra files | wheel sha256 (prefix) |
| --- | --- | --- | --- | --- | --- | --- |
| 3.12 | 604 s | 747 s | native, isa neon (supported: scalar, neon) | 302 passed, 38 skipped (289 s) | 458 passed (1673 s) | `588dbcdeea43` |
| 3.14 | 589 s | 695 s | native, isa neon (supported: scalar, neon) | 302 passed, 38 skipped (269 s) | 458 passed (1513 s) | `3348aed89fa5` |
| 3.11 | 603 s | 779 s | native, isa neon (supported: scalar, neon) | 338 passed, 2 skipped (296 s) | 458 passed (1752 s) | `52243490145b` |

Wheels `sdim-1.4.0-cp3xx-cp3xx-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl`; the three ran one after another,
01:22-04:06 (wall 9829 s). The 36 more passes on 3.11 are four `test_native.py` tests x `offset` 0-8 marked
`skipif(sys.version_info[:2] != (3, 11), reason="only 3.11 runs the GC inside an allocation")`
(`test_make_instructions_copies_the_lists_safely_when_the_gc_runs`,
`test_fill_results_checks_results_again_after_its_flat_list_allocation`,
`test_store_params_snapshot_checks_the_blocks_again_after_its_list_allocation`,
`test_detector_entries_holds_its_labels_across_its_allocations`): they run only on 3.11 on every platform.

## Proven / not proven

- Proven (emulated): the b16 aarch64 wheel builds without contracted FP instructions; native neon, native scalar and
  numba give the x86_64 bits on 4872 directed cases on CPUs with SVE2, SVE-512 and without SVE; the C++ decode_tables
  equal the numba kernels on aarch64; the cache/thread stress set passes; the cp311, cp312 and cp314 wheels build and
  pass the CI's test files.
- Not proven here: real silicon, the wall-clock tests (they need native speed), fingerprints on b16's own tree (see
  b15 and b17), and the test files the stopped queue did not reach.
