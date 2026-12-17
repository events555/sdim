# Windows checks: b17 (16e71e5)

This is supporting evidence, not a real Windows/MSVC validation. The LLVM-MinGW
build uses GNU-mode Clang and Wine's UCRT implementation, not Microsoft's UCRT.

## Static checks

- The unmodified b17 tree builds all 26 native translation units with
  LLVM-MinGW 20261202/Clang 23.1.7.
- `msvc_lint.sh` passes 26 translation units and three source checks.
- `strict_includes.py` passes 26 translation units, both normally and with
  `_LIBCPP_REMOVE_TRANSITIVE_INCLUDES` defined.
- The kit's `--level compile --fake-platform win-amd64` plan succeeds; it is
  a plan, not an actual MSVC build.
- The earlier `<string>` portability fix is present in b17. CMake sets C++20,
  `/MT`, and `/fp:precise` for the relevant MSVC translation units. It sets
  `-fwrapv` for the two decoder units only under GNU/Clang; MSVC has no
  equivalent flag.
- The new AVX2 frame-event log batch and the existing AVX2 DEM walk need
  validation with cl.exe and a real Windows CPU/UCRT. The AVX-512 walk and
  frame-event log probes are disabled by their non-GNU fallback under cl.exe.
- The separate MSVC review reports UBSan-reproduced signed overflow in a
  decoder ball-allocation size for an extreme direct native argument. Its
  reported fix is `bc4b740` on that review's branch; this finding has not
  been independently reproduced by this Windows run.

## Wine validation

Wine 11.0, CPython 3.13.17, LLVM-MinGW and the installed wheel were used.
The installed native extension has SHA-256
`b3bd7f41f20a7f38443fc590e85ed783b2d3072729450215508ba0c3fceeb1ce`.
The shim self-check passes; the smoke reports Windows 32-bit C `long`.

| Suite | Passed | Skipped | Failed |
|---|---:|---:|---:|
| sdim native | 6148 | 50 | 0 |
| sdim pure | 5704 | 494 | 0 |
| shepherd | 1263 | 2 | 0 |

Both sdim runs also contain the no-test `test_dem_sampler` shard (rc=5);
`test_tomography.py` is excluded as in CI. Native skips include 36 tests
specific to CPython 3.11 and two requiring `mprotect`; pure skips include
native-only tests. The full skip list is in the coordinator report.

Plain and UCRT-perturbed all-mode fingerprints match the b17 Linux baseline:
avx2 and numba 1726/1726 keys, scalar and sse2 994/994 keys, with no changed,
missing or new keys. The pure package also matches 1726/1726 keys, both plain
and perturbed. All completed checks returned rc=0.

The first plain pure run was stopped to relieve shared-node memory pressure,
so its role-B runner returned rc=1; a separate rerun passed. Fingerprints
were checked per key without `--dump` files. Wine's UCRT and MinGW do not
establish real-MSVC or Microsoft UCRT equivalence.
