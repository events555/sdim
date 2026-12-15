# b11 on Linux aarch64 (emulated): results

Candidate `origin/wp7-merge-b11` c05a317, built and run with the scripts in this directory: static `qemu-aarch64`
(TCG, default `-cpu neoverse-n2` = Azure Cobalt 100, the CPU of GitHub's `ubuntu-24.04-arm` runners) + static proot +
the `quay.io/pypa/manylinux_2_28_aarch64` rootfs, on a Perlmutter compute node pinned to CPUs 64-127 and two login nodes.
Times are PST on 2026-12-14; walls are measured with `date +%s`. Nothing here ran on GitHub Actions.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `351db903b755` | `report()`: native, isa neon (supported: scalar, neon) |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `14abb0bf95ee` | every file identical to the x86_64 b11 pure wheel |

Build 641 s (native 569 s). `objdump` of `_native`: no fused multiply-add instruction
(fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul 2126, fadd 2335); the only libm import is `log`.

## Fingerprints (`benchmarks/fingerprints.py --check benchmarks/fingerprints.json`, `--all-modes` split per q)

Expected and found: `failed: none` in every mode. Keys: q=2 262, every other q 244.

| CPU (qemu `-cpu`) | mode | q | equal / changed / missing / new | first diverging key |
| --- | --- | --- | --- | --- |
| neoverse-n2 | native neon | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| neoverse-n2 | native scalar | 2 3 65537 2147483629 (`--isa-q`) | all equal / 0 / 0 / 0 | none |
| neoverse-n2 | numba (`SDIM_NO_NATIVE=1`, pure wheel) | 2 3 5 7 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| a64fx (SVE-512) | native neon, numba | all 7 | all equal / 0 / 0 / 0 | none |
| neoverse-n1 (no SVE) | native neon, numba | all 7 | all equal / 0 / 0 / 0 | none |
| neoverse-n2 + libm perturbation (XLIBM modes 1, 2) | native neon | 2 3 5 65537 1000003 2147483629 | all equal / 0 / 0 / 0 | none |
| neoverse-n2 + libm perturbation (XLIBM modes 1, 2) | numba | 2 3 5 1000003 2147483629 | all equal / 0 / 0 / 0 | none |

Walls: neoverse-n2 clean 2820 s (q=2 137-405 s, q=3/5/1000003/2147483629 370-524 s, q=65537 2388-2720 s, q=7 2604-2820 s);
a64fx + neoverse-n1 2952 s; XLIBM 100-270 s per light q (warm numba cache; cache file counts before = after, so nothing
was compiled under the shim), q=65537 2380-2407 s. XLIBM neon q=7 and numba q=7/65537 were still running at the time of
writing: see the report.

## ISA digests (`isa_digest.py`)

4872 cases, including 65601-shot, n=65 and n=257 arrays that cross every 64-bit word and every 128/256/512-bit tail.
On x86_64 scalar = sse2 = avx2 = numba. On aarch64, native neon, native scalar and numba are each identical to that
reference (0 differing cases) on all six CPU models: neoverse-n2 (SVE2), neoverse-v1 (SVE-256), a64fx (SVE-512),
neoverse-n1 (no SVE), `max,sve=off,sme=off` (LLVM "generic") and cortex-a57 (ARMv8.0, ASIMD only). In b11 only
`axpy_mod.cpp` has a NEON branch; every other ISA branch of the new code (frame_packed fill/gate records,
frame_events) is x86-only (`SDIM_FE_X86`), so SVE can change only NumPy's and numba/LLVM's code paths, and those
digests are equal too. (`-cpu max,sve=off` alone dies with SIGILL while SciPy's bundled OpenBLAS initialises: SME
without SVE, a combination no Linux aarch64 server has; not sdim.)

## Tests (`python -P -m pytest --import-mode=append`, one process per file, installed wheel)

| suite | mode | aarch64 passed / failed / skipped | x86_64 same files | files |
| --- | --- | --- | --- | --- |
| sdim tests | native | 5902 / 7 / 28 | 5933 / 0 / 4 | 80 of 81 (tomography running; CI ignores it) |
| sdim tests | numba | 5572 / 8 / 357 | 5604 / 0 / 333 | 80 of 81 (tomography running; CI ignores it) |
| shepherd tests | native | 1185 / 5 / 2 | 1190 / 0 / 2 | 31 of 31 |
| shepherd tests | numba | 1155 / 3 / 34 | 1158 / 0 / 34 | 31 of 31 |

Every failure is a wall-clock bound that emulation (10-50x slower) exceeds, the same tests that fail on x86_64 under
qemu-x86_64 (probes 1-8 in the report; same list as b9):
`test_dem_fast_paths::test_sampler_cost_does_not_grow_with_shots_times_bins`,
`test_dem_fired::test_sampler_replay_of_one_shot_is_fast_after_the_first_call`,
`test_dem_table_lines::test_large_dimension_costs_the_rows_and_not_d[65537|1000003|2147483629]`,
`test_law_oracle::test_expression_cost_does_not_grow_with_the_record_count`,
`test_law_oracle::test_refuses_a_long_repetition_code_quickly`,
numba only `test_jit_modes::test_read_only_install_caches_precompiled_kernels_in_the_user_cache_directory`
(cold precompile subprocess > 600 s), shepherd `test_bulk_build::test_apply_with_all_different_params_costs_what_the_per_gate_path_costs[3|2147483629]`
(native), `test_edges::...[lines-65537]`, `test_pymatching_batch::test_small_first_calls_do_not_make_the_certified_tables`,
`test_benchmarks::test_parent_stops_a_slow_stage` (2 s `--time-limit`).
The extra skips (24 per mode) all need stim, which the CI job does not install either (cibuildwheel's test-requires are
pytest + pymatching): dem_compact 1, dem_gates 8, dem_table_sampler 6, law_oracle 7, pauli_classes 2. Those 5 files
are run separately with a stim 1.16.0 aarch64 wheel built from its sdist (below).

## Stim-using test files (extra, not in CI; `stim11.sh`)

| file | native | numba | x86_64 |
| --- | --- | --- | --- |
| test_dem_compact | 81 passed | 81 passed | 81 passed |
| test_dem_gates | 89 passed | 89 passed | 89 passed |
| test_dem_table_sampler | 67 passed | 67 passed | 67 passed |
| test_law_oracle | 110 passed, 2 failed | 110 passed, 2 failed | 112 passed |
| test_pauli_classes | 138 passed | 138 passed | 138 passed |

The 2 law_oracle failures are the two timing tests listed above. With stim, every one of the 24 skipped tests runs and
passes. Wall 415 s (10 processes; venv copies + stim install 8 s).

## Cache and thread stress (`stress_cache.py`, 8 threads, `sys.setswitchinterval(1e-6)`)

All 14 jobs of the x86_64 sweep's set pass. sstress (shared cache) native and numba seeds 7/99/1234 and stress native
1/2/3/4, numba 1/2: 320 checks each, 0 mismatches, 0 errors. Race (threaded shepherd tests, 5 repetitions): native and
numba 6 passed each. Under proot every GIL handoff at a 1 us switch interval is a ptrace-trapped futex (`probe/gil_switch.py`),
so stress native 1/3, numba 1/2 and the race jobs were rerun under bare qemu (`BARE=1`, `brun.sh`, result lines
`host=...-bare`): stress 17-73 s, race 303/546 s; under proot the same kind of job took 328 s to > 80 min.

## Proven / not proven

- Proven (emulated): the b11 aarch64 wheel reproduces every x86_64 fingerprint bit for bit in all three CI modes, on
  CPUs with SVE2, SVE-256, SVE-512 and without SVE, also with a perturbed libm; its native neon and scalar dispatch
  and numba give the same bits as x86_64 on 4872 directed cases including every vector-tail length.
- Not proven here: behaviour on real silicon (qemu TCG implements the architecture, not a particular core's timing),
  the wall-clock tests (they need native speed; the CI runner is native).
