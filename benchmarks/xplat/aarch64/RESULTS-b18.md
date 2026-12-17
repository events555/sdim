# b17, b18 and b19 on Linux aarch64 (emulated): results

Candidates: `origin/wp7-merge-b17` 16e71e5 (= dist/t19), `origin/wp7-merge-b18` 74065b1 (= dist/t20) and
`origin/wp7-merge-b19` 0eb544f. Same setup as the other results files in this directory: static `qemu-aarch64` (TCG,
`-cpu neoverse-n2` unless a row names another CPU) + static proot + the `quay.io/pypa/manylinux_2_28_aarch64` rootfs,
on one Perlmutter compute node pinned to CPUs 64-127. Times are PST on 2026-12-15. Nothing here ran on GitHub
Actions.

Native changes b16 (7d4d116) -> b17: `circuit_append.cpp` (argument and overflow checks) and `decode_tables.cpp`
(the native decode lift and its checks); integer code only. b17 -> b18: `dem_walk.cpp` `make_plan` checks that
`bin_ptr` never decreases before its loop reads and writes the bins' mechanisms (the in-loop `hi < lo` check moves up
front). b18 -> b19: no file of the sdim wheel or of shepherd's package changes; only
`shepherd/tests/test_pymatching_batch.py` (two tests get a fake clock), `benchmarks/compare/` and this directory. So
b19's wheels are b18's, and the b18 runs below validate b19. CMakeLists.txt, fingerprints.py/.json, pyproject.toml
and wheels.yml are unchanged since b12.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| candidate | wheel | sha256 (prefix) | notes |
| --- | --- | --- | --- |
| b17 | `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `d12c7e86b9d1` | build 617 s (native 597, auditwheel 5, pure 9) |
| b17 | `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `af60ab50da81` | every file identical to x86_64's |
| b18 | `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `7e50493c9d5e` | build 612 s (native 588, auditwheel 4, pure 11); `report()`: native, isa neon (supported: scalar, neon) |
| b18 | `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `10e0958da303` | same 40 files as b17's pure wheel and x86_64's |

`objdump -d` of the b18 `_native` (459,467 lines): fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 1299, fadd 1959,
fsub 2656, fdiv 1146 (the counts of b15, b16 and b17); the only libm import is `log`. b17 -> b18 machine code (objdump of both `.so`,
addresses normalized): 287 of 288 symbol ranges byte-identical; instruction for instruction (458,880 in both), every
difference lies in one internal function of the stripped module (0xcd3c0-0xd0228, which allocates the 632-byte plan
object, so `make_plan`): 2061 instructions of integer register allocation and loads/stores, no floating-point opcode
on either side. So every floating-point instruction of the b18 extension is b17's, in the same order with the same
registers.

ABI (`readelf -V` of the b18 `.so`): GLIBC_2.17, GCC_3.0, GLIBCXX up to 3.4.21, CXXABI up to 1.3.11 (from the
aligned `operator new/delete(std::align_val_t)`); NEEDED libstdc++, libm, libgcc_s, libc. auditwheel's policy allows
CXXABI_1.3.11 from manylinux_2_26 (not 2_24), so `repair` says "eligible for a higher priority tag" and writes both
`manylinux_2_26_aarch64` and `manylinux_2_28_aarch64`, as on b9-b16.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 b18 (.so f8b668cf6e06 = the
wheel's): scalar = sse2 = avx2 = numba = b12 x86 scalar (0 of 4872 differ; b17 the same). aarch64 b18 native neon and
native scalar: **0 of 4872 cases different** from the x86_64 scalar reference on neoverse-n2 (SVE2-128; neon 98 s,
scalar 92 s), neoverse-n1 (no SVE; 436 / 426 s) and a64fx (SVE-512; 587 / 484 s).
Numba (b18's pure files = b17's; b17 changed sdim/circuit.py and sdim/gatedata.py since the b16 numba digests):
**0 of 4872 cases different** on neoverse-n2 (LLVM CPU features +sve, +sve2; 118 s), neoverse-n1 (no SVE; 1191 s)
and a64fx (+sve, 512-bit; 1506 s), each run with its own numba cache compiled for that CPU.

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

Native runs use the b18 wheel (= b19's); numba runs use the b17 pure wheel, whose 40 files are b18's and b19's. Each
cell is `equal / changed / missing / new` against the committed `benchmarks/fingerprints.json` (unchanged since b12),
with the run's wall time.

| q | native neon | native scalar | numba |
| --- | --- | --- | --- |
| 2 | 262/0/0/0, 479 s | 262/0/0/0, 476 s | 262/0/0/0, 518 s |
| 3 | 244/0/0/0, 590 s | 244/0/0/0, 590 s | 244/0/0/0, 777 s |
| 5 | 244/0/0/0, 602 s | | 244/0/0/0, 784 s |
| 7 | 244/0/0/0, 2970 s | | 244/0/0/0, 3064 s |
| 65537 | 244/0/0/0, 2736 s | 244/0/0/0, 2714 s | 244/0/0/0, 2842 s |
| 1000003 | 244/0/0/0, 588 s | | 244/0/0/0, 783 s |
| 2147483629 | 244/0/0/0, 595 s | 244/0/0/0, 594 s | 244/0/0/0, 784 s |

**failed: none** in every mode: neon 7/7 q, scalar 4/4, numba 7/7.

XLIBM (the libm shim `tools/xlibm/perturb.c` through `LD_PRELOAD`; mode 1 moves about half of the results of log,
log1p, expm1, exp, log2, log10, exp2 and pow by one ulp, mode 2 every finite nonzero one, chosen by a hash of the
argument), each run after its q's clean run in a copy of that venv:

| q | neon x1 | neon x2 | numba x1 | numba x2 |
| --- | --- | --- | --- | --- |
| 2 | 262/0/0/0, 136 s | 262/0/0/0, 135 s | 262/0/0/0, 143 s | 262/0/0/0, 145 s |
| 3 | 244/0/0/0, 106 s | 244/0/0/0, 107 s | 244/0/0/0, 113 s | 244/0/0/0, 113 s |
| 5 | 244/0/0/0, 259 s | 244/0/0/0, 263 s | 244/0/0/0, 265 s | 244/0/0/0, 268 s |
| 7 | 244/0/0/0, 2603 s | 244/0/0/0, 2560 s | 244/0/0/0, 2546 s | 244/0/0/0, 2504 s |
| 65537 | 244/0/0/0, 2387 s | 244/0/0/0, 2397 s | 244/0/0/0, 2474 s | 244/0/0/0, 2448 s |
| 1000003 | 244/0/0/0, 104 s | 244/0/0/0, 103 s | 244/0/0/0, 110 s | 244/0/0/0, 111 s |
| 2147483629 | 244/0/0/0, 113 s | 244/0/0/0, 114 s | 244/0/0/0, 120 s | 244/0/0/0, 122 s |

The numba cache file count of each copied venv was the same before and after its two shim runs (283-603 native venv,
515-667 pure venv), so no kernel was compiled, or constant-folded, under the perturbed libm. **XLIBM: 28 of 28 runs
equal** (neon and numba, 7 q x 2 modes each; 02:30-04:10).

## decode_tables (`decode_tables_native.py`, native vs the numba kernels it ports)

b17 changed decode_tables.cpp (the native decode lift), so the script ran on b18 (`run_dtn.sh`, one process per
stage, 02:44-02:58, wall 836 s): every stage `ALL EQUAL` (random 823 s, shapes 437 s, presolve 137 s, lift 101 s,
errors 17 s, inverses 12 s).

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Queue q-b18 (244 jobs: every test file of `tests/` and `shepherd/tests/` in both modes, the stress, sstress and race
jobs; native = the b18 wheel, numba = the b17 pure wheel = b18's), 02:25 onward, compared file by file
(`compare_tests.py`) with the x86_64 b19 sweep (val/t21: the same wheels; clean apart from `test_dem_sampler.py`, which
collects nothing without stim on both platforms):

| suite / mode | files | aarch64 passed / failed / skipped | x86_64 (same files) |
| --- | --- | --- | --- |
| tests, native | 82 of 83 | 6130 / 6 / 64 | 6160 / 0 / 40 |
| shepherd/tests, native | 32 | 1259 / 4 / 2 | 1263 / 0 / 2 |
| tests, numba | 82 of 83 | 5679 / 8 / 513 | 5711 / 0 / 489 |
| shepherd/tests, numba | 32 | 1163 / 2 / 100 | 1165 / 0 / 100 |

The slowest file, `test_magic_theory.py`, passed 119 of 119 in both modes (native 5047 s, numba 5044 s; x86_64 133
and 136 s). `test_tomography.py` (16 tests; CI leaves it out) passed 16 of 16 in both modes: native in 7111.84 s
(1:58:31), numba in 7482.50 s (2:04:42), finished 04:47 PST.

Every failure is a wall-clock bound that emulation exceeds (the b9/b11 list, probes 1-11 in the report and
RESULTS-b11.md); none compares a value: `test_dem_table_lines` `test_large_dimension_costs_the_rows_and_not_d`
[65537, 1000003, 2147483629] and `test_law_oracle` `test_expression_cost_does_not_grow_with_the_record_count`,
`test_refuses_a_long_repetition_code_quickly` (both modes), `test_dem_fired`
`test_sampler_replay_of_one_shot_is_fast_after_the_first_call` (both), `test_dem_fast_paths`
`test_sampler_cost_does_not_grow_with_shots_times_bins` and `test_jit_modes`
`test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory` (numba), shepherd `test_benchmarks`
`test_parent_stops_a_slow_stage` and `test_edges` `test_union_find_compiles_a_model_with_a_table_and_a_subgroup_mechanism[lines-65537]`
(both), shepherd `test_bulk_build` `test_apply_with_all_different_params_costs_what_the_per_gate_path_costs` [3,
2147483629] (native). The 24 extra skips per mode are the stim-only tests (`pytest.importorskip("stim")` in
dem_compact 1, dem_gates 8, dem_table_sampler 6, law_oracle 7, pauli_classes 2); CI does not install stim either.
Stress, sstress and race jobs (`stress_cache.py`, under bare qemu): stress seeds 1-4 native and 1-2 numba, sstress
(shared cache) seeds 7, 99 and 1234 in both modes, each 320 checks with 0 mismatches and 0 errors; race 6 passed in
both modes.

## Proven / not proven

- Proven (emulated, qemu TCG): the b18 aarch64 wheel, and so b19's (the same wheel files), has no contracted
  floating-point instruction and the same floating-point instruction sequence as b17's; native neon, native scalar and
  numba give the x86_64 bits on the 4872 directed ISA cases on CPUs with SVE2-128, without SVE and with SVE-512; every
  fingerprint of `benchmarks/fingerprints.json` is equal in the three CI modes (neon 7 of 7 q, scalar 4 of 4, numba 7
  of 7), also with the libm perturbed both ways (XLIBM 28 of 28 runs), so no fingerprint rests on the last bit of
  this platform's libm; the
  C++ decode tables equal the numba kernels; every test file passes in both modes apart from wall-clock bounds that
  emulation exceeds and the stim-only skips; the cache/thread stress set finds no mismatch.
- Not proven here: real aarch64 silicon (qemu's softfloat follows IEEE 754, so a qemu bug or a CPU erratum is the
  remaining gap), the wall-clock tests at native speed, scalar fingerprints for q = 5, 7 and 1000003 (the digests cover
  neon = scalar), and macOS arm64 (another compiler and libm; not this job).
