# b12a on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b12a` 9e22103 (= `test-wp7-native-integration` at 21:16 PST), built and run with the scripts
in this directory: static `qemu-aarch64` (TCG, `-cpu neoverse-n2` = Azure Cobalt 100, the CPU of GitHub's
`ubuntu-24.04-arm` runners, unless a row names another CPU) + static proot + the `quay.io/pypa/manylinux_2_28_aarch64`
rootfs, on a Perlmutter compute node pinned to CPUs 64-127 and two login nodes. Times are PST on 2026-12-14/15; walls
are measured with `date +%s`. Nothing here ran on GitHub Actions.

Native changes b11 -> b12a (9 files): dem_walk `SDIM_WALK_PREFETCH` (`__builtin_prefetch` on GCC/Clang) and the
`__int128` division replaced by 64-bit magic division (integers), frame_prep int64 row encoding and interned names,
compile.hpp `instruction_int64`. No floating-point expression and no SIMD branch changed; the `-ffp-contract=off` list
is the same.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `028000a08ac3` | `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `c1ff5d502c2a` | every file identical to the x86_64 b12a pure wheel |

Build 530 s (native 511 s, auditwheel 4 s, pure 8 s). `objdump` of `_native` (433,283 lines): no fused multiply-add
instruction (fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 2126, fadd 2335, fsub 2672, fdiv 574); the only libm import
is `log`.

## Fingerprints (`benchmarks/fingerprints.py --check benchmarks/fingerprints.json`, `--all-modes` split per q)

Expected and found: `failed: none` in every mode. Keys: q=2 262, every other q 244.

| mode | q | equal / changed / missing / new | first diverging key |
| --- | --- | --- | --- |
| native neon | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| native scalar | 2 3 65537 2147483629 (`--isa-q`) | all equal / 0 / 0 / 0 | none |
| numba (`SDIM_NO_NATIVE=1`, pure wheel) | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| libm perturbation XLIBM 1 and 2 (`xlibm_after.sh`) | native neon and numba, all 7 q each | all equal / 0 / 0 / 0 (28 runs) | none |

Walls: q=2 512-516 s (numba 142 s with a warm cache), q=3/5/1000003/2147483629 810-910 s (numba 251-818 s),
q=65537 neon 2755 s, scalar 2765 s, numba 2814 s, q=7 neon 2931 s, numba 3033 s. XLIBM runs 103-265 s per light q,
q=65537 2388-2463 s, q=7 2564-2611 s; native chain (clean + XLIBM) 5531 s, numba chain 5673 s. Numba cache file counts
before = after in all 14 XLIBM x1 runs, so nothing was compiled under the shim.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 b12a: scalar = sse2 = avx2 = numba,
and b12a x86 scalar = b11 x86 scalar. aarch64 (1618 s): native neon, native scalar and numba are each **0 of 4872
cases different** from the x86_64 scalar reference on neoverse-n2 (SVE2-128; scalar 75 s, neon 85 s, numba 134 s),
neoverse-n1 (no SVE; 316/436/1178 s) and a64fx (SVE-512; 595/550/1486 s). b11 also covered `max,sve=off,sme=off`,
cortex-a57 (ARMv8.0) and neoverse-v1 (SVE-256); b11 -> b12a changes no SIMD code.

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

| suite | mode | aarch64 passed / failed / skipped | x86_64 same files | files |
| --- | --- | --- | --- | --- |
| sdim tests | native | 5931 / 7 / 28 | 5962 / 0 / 4 | 82 of 82 |
| sdim tests | numba | 5597 / 8 / 361 | 5629 / 0 / 337 | 82 of 82 |
| shepherd tests | native | 1187 / 5 / 2 | 1192 / 0 / 2 | 32 of 32 |
| shepherd tests | numba | 1157 / 3 / 34 | 1160 / 0 / 34 | 32 of 32 |

The new files give the x86_64 result in both modes (tests/test_audit_restored.py 5 passed, 3 xfailed;
shepherd/tests/test_audit_pickle_compat.py 2 passed).
Every failure is a wall-clock bound that emulation exceeds, the list of b9 and b11 (probes 1-11 in the report):
`test_dem_fast_paths::test_sampler_cost_does_not_grow_with_shots_times_bins`,
`test_dem_fired::test_sampler_replay_of_one_shot_is_fast_after_the_first_call`,
`test_dem_table_lines::test_large_dimension_costs_the_rows_and_not_d[65537|1000003|2147483629]`,
`test_law_oracle::test_expression_cost_does_not_grow_with_the_record_count`,
`test_law_oracle::test_refuses_a_long_repetition_code_quickly`,
numba only `test_jit_modes::test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory`,
shepherd `test_benchmarks::test_parent_stops_a_slow_stage`, `test_edges::...[lines-65537]`,
`test_pymatching_batch::test_small_first_calls_do_not_make_the_certified_tables`, native only
`test_bulk_build::test_apply_with_all_different_params_costs_what_the_per_gate_path_costs[3|2147483629]`.
The extra skips (24 per mode) need stim, which the CI job does not install either.
Long files: test_magic_theory 119 passed in 5318 s (native) / 5307 s (numba); test_tomography 16 passed in 7151 s
(native, compute) / 7779 s (numba, login13); test_circuit_bulk 395 passed in 7964 s (native, login13) / 2858 s (numba),
2792 s of the numba run `test_threads_keep_every_call_whole` (threads under proot: every GIL handoff is a
ptrace-trapped futex, `probe/gil_switch.py`). The queue finished at 00:53:42 PST (242/242 jobs).

## Cache and thread stress (`stress_cache.py`, 8 threads, `sys.setswitchinterval(1e-6)`)

All 14 jobs of the x86_64 sweep's set pass: stress native 1-4 and numba 1/2 (bare qemu, `BARE=1`; 18 s native,
65-73 s numba), sstress native and numba seeds 7/99/1234 (proot, 144-311 s): 320 checks each, 0 mismatches, 0 errors;
race native (474 s) and numba (730 s): 6 passed each.

## Other Python versions (`xpy.sh`, the CI's cp311 test command)

cp311: build 513 s, venv (deps from PyPI, as in CI) 426 s, `sdim backend: native, isa neon (supported: scalar, neon)`,
tests/{test_native,test_frame_sampler,test_program,test_circuit,test_dem_compact}.py: 285 passed, 2 skipped (276 s).
cp312/cp314 were stopped for the compute cap (the coordinator's 48 emulated processes from 23:00) and moved to b12.

## Proven / not proven

- Proven (emulated): the b12a aarch64 wheel reproduces every x86_64 fingerprint bit for bit in all three CI modes, also
  with a perturbed libm; native neon, native scalar and numba give the x86_64 bits on 4872 directed cases on CPUs with
  SVE2, SVE-512 and without SVE; the cache/thread stress set passes; every test failure is a known wall-clock bound.
- Not proven here: real silicon and the wall-clock tests (they need native speed).
