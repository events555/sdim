# b13 on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b13` 8513304 (`test-wp7-native-integration` from 00:05 to 00:51 PST). `git archive
8513304` is the dist/t14 snapshot the runs used (`diff -r`: identical). Same setup as the other results files in this
directory: static `qemu-aarch64` (TCG, `-cpu neoverse-n2` unless a row names another CPU) + static proot + the
`quay.io/pypa/manylinux_2_28_aarch64` rootfs, a Perlmutter compute node pinned to CPUs 64-127 and two login nodes.
Times are PST on 2026-12-15. Nothing here ran on GitHub Actions.

Native changes b12 -> b13: compile.cpp `params_expressions_at` (Python objects only), argument checks in
frame_events(_q).cpp and frame_packed.cpp (geometric next hit >= first, 16-bit shot offsets, `events_fit` without
forming cap + block), frame_packed_setup.cpp takes the super-block from both ends of the rate bound (one IEEE division
each; the file is in the `-ffp-contract=off` list). No SIMD branch and no other floating-point expression changed;
CMakeLists.txt, fingerprints.py/.json, pyproject.toml (sdim and shepherd) and wheels.yml are unchanged.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `a8271c644a0b` | `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `fe4cf0c831e5` | every file identical to the x86_64 b13 pure wheel |

Build 567 s (native 546 s, auditwheel 5 s, pure 8 s). `objdump` of `_native` (451,499 lines): no fused multiply-add
instruction (fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 1295, fadd 1957, fsub 2640, fdiv 1142); the only libm import
is `log`.

## Fingerprints (`benchmarks/fingerprints.py --check benchmarks/fingerprints.json`, `--all-modes` split per q)

Expected and found: `failed: none` in every mode. Keys: q=2 262, every other q 244.

| mode | q | equal / changed / missing / new | first diverging key |
| --- | --- | --- | --- |
| native neon | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| native scalar | 2 3 65537 2147483629 (`--isa-q`) | all equal / 0 / 0 / 0 | none |
| numba (`SDIM_NO_NATIVE=1`, pure wheel) | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| libm perturbation XLIBM 1 and 2 (`xlibm_after.sh`) | native neon and numba, all 7 q each (28 runs) | all equal / 0 / 0 / 0 | none |

Walls: q=2 514-525 s, q=3/5/1000003/2147483629 815-914 s, q=65537 scalar 2743 s, neon 2757 s, numba 2840 s, q=7 neon
2966 s, numba 3017 s. XLIBM runs (x1 / x2): q=2 136-144 s, q=3/1000003/2147483629 105-119 s, q=5 256-266 s,
q=65537 neon 2419 / 2402 s, numba 2473 / 2462 s, q=7 neon 2557 / 2557 s, numba 2583 / 2620 s; numba's cache held the
same number of files before and after each x1 run (248-596), so nothing compiled under the shim. Wall of the whole
fingerprint step (clean and XLIBM, 00:44:58-02:19:21): 5663 s.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

4872 cases (every vector-tail length, 65601-shot, n=65 and n=257 arrays). x86_64 b13 (.so sha256 1474ee565347 = the
wheel's): scalar = sse2 = avx2 = numba, and b13 x86 scalar = b12 x86 scalar. aarch64 (1954 s): native neon, native
scalar and numba are each **0 of 4872 cases different** from the x86_64 scalar reference on neoverse-n2 (SVE2-128;
scalar 95 s, neon 103 s, numba 140 s), neoverse-n1 (no SVE; 339/434/1190 s) and a64fx (SVE-512; 234/592/1490 s).

## decode_tables

decode_tables.cpp and decode_presolve.cpp are unchanged b12 -> b13, so RESULTS-b12.md's `decode_tables_native.py`
result (every stage `ALL EQUAL` on aarch64) carries over; shepherd's native-vs-numba tests in the queue below pass.

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

Compared with the x86_64 sweep of the same tree (val/t14; for the files still running, the counts of the unchanged
files in the x86_64 b12 sweep).

| suite | mode | aarch64 passed / failed / skipped | x86_64 same files | files |
| --- | --- | --- | --- | --- |
| sdim tests | native | 5899 / 6 / 28 | 5929 / 0 / 4 | 80 of 82 (test_magic_theory, test_tomography running) |
| sdim tests | numba | 5518 / 8 / 407 | 5550 / 0 / 383 | 80 of 82 (test_magic_theory, test_tomography running) |
| shepherd tests | native | 1234 / 4 / 2 | 1238 / 0 / 2 | 32 of 32 |
| shepherd tests | numba | 1000 / 2 / 16 | 1002 / 0 / 16 | 31 of 32 (test_pymatching_batch running) |

Every failure is a wall-clock bound that emulation exceeds (the b9/b11 list, probes 1-11 in the report):
`test_dem_fired::test_sampler_replay_of_one_shot_is_fast_after_the_first_call`,
`test_dem_table_lines::test_large_dimension_costs_the_rows_and_not_d[65537|1000003|2147483629]`,
`test_law_oracle::test_expression_cost_does_not_grow_with_the_record_count`,
`test_law_oracle::test_refuses_a_long_repetition_code_quickly`, numba only
`test_dem_fast_paths::test_sampler_cost_does_not_grow_with_shots_times_bins` and
`test_jit_modes::test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory`,
shepherd `test_benchmarks::test_parent_stops_a_slow_stage`, `test_edges::...[lines-65537]`, native only
`test_bulk_build::test_apply_with_all_different_params_costs_what_the_per_gate_path_costs[3|2147483629]`.
The extra skips (24 per mode) need stim, which the CI job does not install either. tests/test_dem_sampler.py has no
tests (pytest exit 5), as on x86_64.
Long files: test_magic_sampler 49 passed in 3679 s (native, login27) / 3735 s (numba, login13); test_circuit_bulk
396 passed in 1012 s / 300 s (compute); shepherd test_pymatching_batch native 222 passed in 1107 s (compute).
Still running at 02:20: test_magic_theory (both modes, since 00:54/00:58), test_tomography (both modes, since 01:24)
and numba shepherd test_pymatching_batch (since 00:59).

## Cache and thread stress (`stress_cache.py`, 8 threads, `sys.setswitchinterval(1e-6)`)

All 14 jobs of the x86_64 sweep's set pass: stress native 1-4 (16-18 s) and numba 1/2 (75 s) under bare qemu,
sstress native and numba seeds 7/99/1234 (proot, login nodes, 158-365 s): 320 checks each, 0 mismatches, 0 errors;
race native (350 s) and numba (551 s): 6 passed each.

## Proven / not proven

- Proven (emulated): the b13 aarch64 wheel reproduces every x86_64 fingerprint bit for bit in all three CI modes, also
  with a perturbed libm; native neon, native scalar and numba give the x86_64 bits on 4872 directed cases on CPUs with
  SVE2, SVE-512 and without SVE; the cache/thread stress set passes; every test failure is a known wall-clock bound.
- Not proven here: real silicon, the wall-clock tests (they need native speed), and the other CPython versions (see
  RESULTS-b16.md for cp312 and the report for cp311/cp314 on a later tree).
