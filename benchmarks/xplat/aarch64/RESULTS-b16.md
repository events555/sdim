# b16 on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b16` 53a604b (`test-wp7-native-integration` from 01:46 to 02:07 PST) = the dist/t18
snapshot the runs used. Same setup as the other results files in this directory: static `qemu-aarch64` (TCG,
`-cpu neoverse-n2` unless a row names another CPU) + static proot + the `quay.io/pypa/manylinux_2_28_aarch64` rootfs,
a Perlmutter compute node pinned to CPUs 64-127 and two login nodes. Times are PST on 2026-12-15. Nothing here ran on
GitHub Actions. b17 (81ec04d) replaced b16 at 02:07, so the test queue below was stopped at 02:11 (claimed files
finish); the full runs moved to b17.

Native changes b15 (7cedd38) -> b16: dem_build.cpp holds each mechanism's probability and source text before Python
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
fingerprint runs of b15 (t17) and b17 (t19), on either side of it, are in the report.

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

cp312: build 604 s, venv (deps from PyPI, as in CI) 747 s, `sdim backend: native, isa neon (supported: scalar, neon)`,
the CI's five test files 302 passed, 38 skipped (289 s), and test_tableau_runner, test_frame_values,
test_native_compile and test_lazy_imports 458 passed (1673 s). Wheel
`sdim-1.4.0-cp312-cp312-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` sha256 588dbcdeea43. cp314 and cp311 were
running when this file was written.

## Proven / not proven

- Proven (emulated): the b16 aarch64 wheel builds without contracted FP instructions; native neon, native scalar and
  numba give the x86_64 bits on 4872 directed cases on CPUs with SVE2, SVE-512 and without SVE; the C++ decode_tables
  equal the numba kernels on aarch64; the cache/thread stress set passes; the cp312 wheel builds and passes the CI's
  test files.
- Not proven here: real silicon, the wall-clock tests (they need native speed), fingerprints on b16's own tree (see
  b15 and b17), and the test files the stopped queue did not reach.
