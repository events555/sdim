# t27 (cef8b72) = b22 (838ae30) wheels on Linux aarch64 (emulated): results

Candidate: dist/t27 = cef8b72 (snapshot 03:47 PST), loop V's trial whose native code is final: t26 cf503a5 (= b21,
RESULTS-t26.md) + 55716eb (`#pragma GCC unroll n` -> `SDIM_WALK_UNROLL(n)`, which is `_Pragma("GCC unroll n")` under
GCC and clang and nothing elsewhere) + bc4b740 (`decode_tables.cpp`: the ball arrays reserve `n * min(n, size)` and
throw `std::length_error` when that overflows; integer) + `sdim/dem.py` `_merge_other` (the TypeError of a probability
that cannot be compared with a float) + `tests/_timing.py` `time_budget()` + test changes (audit_restored,
fork_resolution, law_oracle, native_dem_args). **b22 = 838ae30 = t28a = t27 + bff64d8/0ab0a48**, which change only
`pyproject.toml` `sdist.exclude` and `.github/scripts/bump_version.sh`: neither reaches a wheel, so the t27 wheels here
are b22's. Same setup as the other results files in this directory (static `qemu-aarch64 -cpu neoverse-n2`, static
proot, the `quay.io/pypa/manylinux_2_28_aarch64` rootfs, one Perlmutter compute node, CPUs 64-127). Times are PST on
2026-12-15. Nothing here ran on GitHub Actions.

## Wheels (cp313, `SDIM_REQUIRE_NATIVE=1`, auditwheel repair)

| wheel | sha256 (prefix) | notes |
| --- | --- | --- |
| `sdim-1.4.0-cp313-cp313-manylinux_2_26_aarch64.manylinux_2_28_aarch64.whl` | `98c83f3278e2` | build 584 s (native 564, auditwheel 4, pure 9), 04:14-04:24 |
| `sdim-1.4.0-py3-none-any.whl` (`SDIM_NO_NATIVE=1`) | `76ad372147d7` | every file identical to x86_64's t27 pure wheel |

`objdump -d` of the t27 `_native`: 464,116 instructions (t26 464,092); fmadd/fmsub/fnmadd/fnmsub/fmla/fmls 0; fmul
1299, fadd 1959, fsub 2656, fdiv 1146 (t26's counts); the only libm import is `log`.

- t26 -> t27 floating point (`fp_seq.py`): 14,012 instructions in both, the same multiset with registers, and in
  address order **0 differing blocks** (not even moved code).
- t26 -> t27 everything else (`fn_diff.py`; objdump splits the stripped `.so` at its 290 dynamic symbols): the
  mnemonic sequences of 289 of the 290 regions are identical. The one that differs gains 24 instructions at
  0x1b6424: `cmp x4, x0; csel x19, x4, x0, le` (`per_node = min(n, size)`), `udiv x3, x0, x19` (`max_size() /
  per_node`), `cmp x3, x4; b.cc` (to the `length_error` throw), i.e. the new reserve bound. The other operand
  differences (12 regions) are branch targets and constant offsets that the new code and its message string move,
  e.g. `ldr q31, [x2, #496]` -> `[x2, #544]`.
- So `SDIM_WALK_UNROLL(n)` compiles to the same aarch64 code as the pragma it replaces (as loop V found for the x86_64
  GCC objects), and t27's native code computes what t26's computes, whose results (RESULTS-t26.md) equal x86_64's.

## ISA digests (`isa_digest.py`, `run_digests.sh`)

x86_64 t27 (.so cffa35f36bbe = the wheel's): scalar = sse2 = avx2 = numba = b12 x86 scalar (0 of 4872 differ).

| emulated CPU | native neon | native scalar | numba |
| --- | --- | --- | --- |
| neoverse-n2 (SVE2-128) | 0 of 4872 differ (101 s) | 0 of 4872 differ (91 s) | 0 of 4872 differ (142 s) |

The other CPU models (neoverse-n1, a64fx) were not rerun for t27: its native code differs from t26's only in the
integer reserve bound (above), and t26's digests on all three CPUs are 0 of 4872 differ (RESULTS-t26.md).

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

Native (from 04:38:46) and numba (from 04:51:16), every run `0 changed, 0 missing, 0 new`:

| mode | q=2 | q=3 | q=5 | q=1000003 | q=2147483629 |
| --- | --- | --- | --- | --- | --- |
| neon | 262 equal (459 s) | 244 equal (731 s) | 244 equal (870 s) | 244 equal (705 s) | 244 equal (699 s) |
| scalar | 262 equal (386 s) | - | - | - | 244 equal (653 s) |
| numba | 262 equal (465 s) | 244 equal (739 s) | 244 equal (875 s) | 244 equal (651 s) | 244 equal (651 s) |

q=7 and q=65537 (40-50 min each under emulation) were not rerun for t27: t26's are clean in every mode, and t27's
native change is the integer reserve bound above.

## Tests (`python -P -m pytest --import-mode=append`, one process per file)

Queues q-t27n / q-t27p (34 jobs each: the files t27 changes and the dem / lazy-JIT paths), compared with the x86_64
t27 sweep (val/t27, `compare_tests.py`) after both queues finished (T27-DONE 05:23:29, wall 3524 s from 04:24:45,
precompiles included; 34 of 34 jobs per mode):

| run | files | aarch64 passed / failed / skipped | x86_64, same files |
| --- | --- | --- | --- |
| native tests/ | 26 | 2184 / 6 / 50 | 2204 / 0 / 36 |
| native shepherd/tests | 8 | 508 / 1 / 2 | 509 / 0 / 2 |
| numba tests/ | 26 | 1970 / 7 / 263 | 1991 / 0 / 249 |
| numba shepherd/tests | 8 | 410 / 1 / 100 | 411 / 0 / 100 |

The differences are the 14 stim-only skips of these files (`test_dem_compact` 1, `test_dem_table_sampler` 6,
`test_law_oracle` 7) and timing-list failures with the same IDs as t26 (`test_dem_fired` replay_of_one_shot,
`test_dem_table_lines` large_dimension x3, `test_law_oracle` x2, shepherd `test_edges` [lines-65537]; numba also
`test_dem_fast_paths` sampler_cost).

## Proven / not proven

Proven for t27 (= b22 wheels): native neon, native scalar and numba give the x86_64 bits on all 4872 digest cases and on
every fingerprint key run (12 of 12 runs, all 0 changed); the files run pass as on x86_64 apart from
stim-only skips and the known wall-clock bounds. Not proven: q=7/65537 fingerprints and the files outside the t27 queue
on t27 itself (both run clean on t26, whose native code differs only in the integer reserve bound), real-silicon timing.
