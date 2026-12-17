# b12 on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b12` 021b640 (`test-wp7-native-integration` from 23:13 to 23:50 PST). The runs used the
tree of the b12 cut 5356780 (dist/b12); 021b640 differs from it only in native/src/dem_walk.cpp, an x86 inline-asm
guard (`#if SDIM_WALK_X86 && (defined(__GNUC__) || defined(__clang__))`) that aarch64 never compiles. On aarch64 the
two files give the same translation unit (`g++ -E -P`, 72,899 lines, sha256 1ef798e7... both) and the same object code
(`objdump -d`, 207,093 lines, sha256 89308a2f... both) with the wheel build's compiler and flags, so every result below
holds for 021b640. Same setup as the other results files in this directory: static `qemu-aarch64` (TCG, `-cpu
neoverse-n2` unless a row names another CPU) + static proot + the `quay.io/pypa/manylinux_2_28_aarch64` rootfs, a
Perlmutter compute node pinned to CPUs 64-127 and two login nodes. Times are PST on 2026-12-14/15. Nothing here ran on
GitHub Actions.

Native changes b12a -> b12: new decode_tables.cpp (C++ ports of shepherd's certified-table kernels; in the
`-ffp-contract=off` list and built with `-fwrapv`), dem_walk (x86-only AVX2 `ln_batch`, `unit_n` in integers, the
skip windows only with AVX-512, so the scalar path that aarch64 runs always uses `skip_from_ln`), refactors without
floating point in store_checks/frame_prep/tableau_run, moved code in frame_packed_setup. No NEON code changed;
fingerprints.py/.json unchanged.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `e22c0f292d1b` | `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `6f2b28b70a8b` | every file identical to the x86_64 b12 pure wheel |

Build 573 s (native 538 s, auditwheel 5 s, pure 9 s). `objdump` of `_native` (450,217 lines): no fused multiply-add
instruction (fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 1295, fadd 1958, fsub 2640, fdiv 1142); the only libm import
is `log`.

## Fingerprints (`benchmarks/fingerprints.py --check benchmarks/fingerprints.json`, `--all-modes` split per q)

Expected and found: `failed: none` in every mode. Keys: q=2 262, every other q 244.

| mode | q | equal / changed / missing / new | first diverging key |
| --- | --- | --- | --- |
| native neon | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| native scalar | 2 3 65537 2147483629 (`--isa-q`) | all equal / 0 / 0 / 0 | none |
| numba (`SDIM_NO_NATIVE=1`, pure wheel) | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| libm perturbation XLIBM 1 and 2 (`xlibm_after.sh`) | native neon and numba, all 7 q each | all equal / 0 / 0 / 0 (28 runs) | none |

Walls: q=2 514-515 s, q=3/5/1000003/2147483629 769-903 s, q=65537 neon 2753 s, scalar 2762 s, numba 2818 s, q=7 neon
2997 s, numba 2964 s. XLIBM 104-262 s per light q, q=65537 2410-2482 s, q=7 2609-2671 s; native chain (clean + XLIBM)
5678 s, numba chain 5610 s. Numba cache file counts before = after in all 14 XLIBM x1 runs.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 b12: scalar = sse2 = avx2 = numba,
and b12 x86 scalar = b12a x86 scalar. aarch64 (1541 s): native neon, native scalar and numba are each **0 of 4872
cases different** from the x86_64 scalar reference on neoverse-n2 (SVE2-128; scalar 75 s, neon 85 s, numba 141 s),
neoverse-n1 (no SVE; 368/439/1178 s) and a64fx (SVE-512; 599/542/1498 s).

## decode_tables (`decode_tables_native.py`, native vs the numba kernels it ports)

Every stage `ALL EQUAL` on aarch64 (918 s, the 5 stages in parallel): inverses for 155 dimensions, 6 invalid inputs
(same exception type and message), presolve on 342,000 shots, 63 circuits with tables, certify and 3000-4000
predictions each, and 20 random graph kinds x 400 graphs (NaN, huge, beyond-inf, negative and zero weights,
self-loops, 64/65 observables) with certify up to 80,000 shots per kind. `to_int64` of an out-of-range weight follows
numba's `fptosi` on each platform (AArch64 saturates and maps NaN to 0, x86-64 gives INT64_MIN), so native = numba on
both; the platforms differ only for a shot weight with weight*scale exactly 2^63, which PyMatching cannot return
(`probe/probe12.py`, the report's section "decode_tables `to_int64` per platform").

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

| suite | mode | aarch64 passed / failed / skipped | x86_64 same files | files |
| --- | --- | --- | --- | --- |
| sdim tests | native | 6031 / 7 / 28 | 6062 / 0 / 4 | 82 of 82 |
| sdim tests | numba | 5652 / 8 / 406 | 5684 / 0 / 382 | 82 of 82 |
| shepherd tests | native | 1234 / 4 / 2 | 1238 / 0 / 2 | 32 of 32 |
| shepherd tests | numba | 1158 / 2 / 80 | 1160 / 0 / 80 | 32 of 32 |

Every failure is a wall-clock bound that emulation exceeds (the b9/b11 list, probes 1-11 in the report):
`test_dem_fast_paths::test_sampler_cost_does_not_grow_with_shots_times_bins`,
`test_dem_fired::test_sampler_replay_of_one_shot_is_fast_after_the_first_call`,
`test_dem_table_lines::test_large_dimension_costs_the_rows_and_not_d[65537|1000003|2147483629]`,
`test_law_oracle::test_expression_cost_does_not_grow_with_the_record_count`,
`test_law_oracle::test_refuses_a_long_repetition_code_quickly`,
numba only `test_jit_modes::test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory`,
shepherd `test_benchmarks::test_parent_stops_a_slow_stage`, `test_edges::...[lines-65537]`, native only
`test_bulk_build::test_apply_with_all_different_params_costs_what_the_per_gate_path_costs[3|2147483629]`.
The extra skips (24 per mode) need stim, which the CI job does not install either; with stim 1.16.0 added (loop A,
`stim_extra.sh`) test_dem_compact, test_dem_gates, test_dem_table_sampler and test_pauli_classes pass in full in both
modes and test_law_oracle fails only its timing pair.
shepherd's native-vs-numba decode_tables tests (test_pymatching_batch native: 222 passed in 785 s) pass.
Long files: test_magic_sampler 49 passed in 3740 s (native) / 3699 s (numba); test_magic_theory 119 passed in 5145 s /
5046 s; test_tomography 16 passed in 7550 s (native, login13) / 7418 s (numba, compute; x86_64 596 s); shepherd
test_pymatching_batch numba 158 passed, 64 skipped in 9100 s (login13; x86_64 the same counts in 114 s);
test_circuit_bulk 396 passed in 1247 s / 251 s on the compute node (numba's
`test_threads_keep_every_call_whole` took 192 s there, and 2792 s on login13 for b12a: every GIL handoff under proot
is a ptrace-trapped futex, `probe/gil_switch.py`).

## Cache and thread stress (`stress_cache.py`, 8 threads, `sys.setswitchinterval(1e-6)`)

All 14 jobs of the x86_64 sweep's set pass: stress native 1-4 (17-18 s) and numba 1/2 (75-76 s) under bare qemu,
sstress native and numba seeds 7/99/1234 (proot, 76-255 s): 320 checks each, 0 mismatches, 0 errors; race native
(490 s) and numba (730 s): 6 passed each.

## Proven / not proven

- Proven (emulated): the b12 aarch64 wheel reproduces every x86_64 fingerprint bit for bit in all three CI modes, also
  with a perturbed libm; native neon, native scalar and numba give the x86_64 bits on 4872 directed cases on CPUs with
  SVE2, SVE-512 and without SVE; the new C++ decode_tables equal the numba kernels on aarch64; the cache/thread stress
  set passes; every test failure is a known wall-clock bound. All of it holds for 021b640 (same aarch64 object code).
- Not proven here: real silicon, the wall-clock tests (they need native speed), the other CPython versions (only
  cp311 b12a ran, see RESULTS-b12a.md).
