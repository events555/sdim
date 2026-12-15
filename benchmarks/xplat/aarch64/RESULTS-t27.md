# t27 (61121ee) = b22 (4b5a339) wheels on Linux aarch64 (emulated): results

Candidate: dist/t27 = 61121ee (snapshot 03:47 PST), loop V's trial whose native code is final: t26 da7fb31 (= b21,
RESULTS-t26.md) + f893722 (`#pragma GCC unroll n` -> `SDIM_WALK_UNROLL(n)`, which is `_Pragma("GCC unroll n")` under
GCC and clang and nothing elsewhere) + c7aced3 (`decode_tables.cpp`: the ball arrays reserve `n * min(n, size)` and
throw `std::length_error` when that overflows; integer) + `sdim/dem.py` `_merge_other` (the TypeError of a probability
that cannot be compared with a float) + `tests/_timing.py` `time_budget()` + test changes (audit_restored,
fork_resolution, law_oracle, native_dem_args). **b22 = 4b5a339 = t28a = t27 + 361e0f2/258e57a**, which change only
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
| neoverse-n2 (SVE2-128) | 0 of 4872 differ (101 s) | 0 of 4872 differ (91 s) | running |

The other CPU models (neoverse-n1, a64fx) were not rerun for t27: its native code differs from t26's only in the
integer reserve bound (above), and t26's digests on all three CPUs are 0 of 4872 differ (RESULTS-t26.md).

## Fingerprints (`fingerprints.py --check fingerprints.json`, one process per q)

Native (from 04:38:46), every run `0 changed, 0 missing, 0 new`:

| mode | q=2 | q=3 | q=5 | q=1000003 | q=2147483629 |
| --- | --- | --- | --- | --- | --- |
| neon | 262 equal (459 s) | 244 equal (731 s) | 244 equal (870 s) | 244 equal (705 s) | 244 equal (699 s) |
| scalar | 262 equal (386 s) | - | - | - | 244 equal (653 s) |

numba: running.

## Tests (`python -P -m pytest --import-mode=append`, one process per file)

Running.

## Proven / not proven

Interim (04:40): no difference from x86_64 so far.
