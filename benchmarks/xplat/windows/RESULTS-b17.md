# Windows checks: b17 (81ec04d)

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
  decoder ball-allocation size for an extreme direct native argument. That
  finding is under investigation there and has not been independently
  reproduced by this Windows run.

## Wine validation

Native/pure tests, shepherd tests, and plain/perturbed fingerprint checks are
in progress. The test runner compares every fingerprint key without raw
`--dump` files to fit the round's temporary-storage limit.
