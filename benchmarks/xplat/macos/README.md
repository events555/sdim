# macOS checks without a Mac (no GitHub Actions)

These scripts check the macOS wheels' native code on an x86_64 Linux host. They were written on
NERSC Perlmutter (SLES 15) for WP7. Nothing here runs macOS code. Running the wheels and the
fingerprint gate on `macos-15` and `macos-15-intel` still needs a real Mac or the CI.

- `zig c++` 0.17.1 (`pip install ziglang`): clang 21 with libc++ and the macOS libc headers. It
  targets `aarch64-macos` and `x86_64-macos` at any deployment target.
- The CPython headers come from python-build-standalone 20261211 `*-apple-darwin-install_only`
  tarballs: 3.11.18, 3.12.16, 3.13.18 and 3.14.11. Only `include/` is unpacked.
- nanobind 3.1.0 from pip. It supplies its sources and the `-U` list `cmake/darwin-ld-cpython.sym`.

| script | does |
| --- | --- |
| `setup.sh [dir]` | Creates the venv and unpacks the headers into `dir` (default `$SDIM_MAC`, else `/tmp/sdim-mac`). |
| `compile_tus.sh <repo> <out>` | Compiles every unit of `native/CMakeLists.txt` with the flags that CMake and `nanobind_add_module` give AppleClang in Release, and the same units with `g++`. Both use `-Wall -Wextra`, and each unit gets its per-source options of `native/CMakeLists.txt` (`-ffp-contract=off`, `-fwrapv`). The macOS targets also compile nanobind's sources. libc++'s availability markup is turned back on, so a library feature newer than the deployment target fails to compile. zig's libc++ (22, newer than Xcode's) has no markup left for features of macOS 11 or older, so only features of macOS 12.3 and later are caught (see the comment at `AVAIL`). `TARGETS` picks the targets, e.g. `"aarch64-macos.11.0@3.11 x86_64-macos.10.15@3.14 linux-gcc"`. A bare target uses the 3.13 headers. `JOBS` sets the parallelism. zig prints no warnings for a unit it takes from its cache, so count warnings with a fresh `ZIG_CACHE`. |
| `matrix.sh <repo> <out>` | The whole check of a candidate: `compile_tus.sh` for both wheel targets at CPython 3.11–3.14 (`PYVERS`) and linux-gcc, with a fresh zig cache so that every warning is printed; `link_check.sh` on every macOS target; and the fused multiply-add count of sdim's objects (expected 0) with a positive control per architecture. `LLVM_BIN` names the directory of `llvm-nm` and `llvm-objdump`. |
| `link_check.sh <native/CMakeLists.txt> <out>/<target>...` | Links each target's objects into a bundle. Lists every undefined CPython symbol that neither nanobind's `-U` list nor `SDIM_DARWIN_UNDEFINED` covers; Apple's ld would reject such a symbol. `NM` must name an `llvm-nm` that reads Mach-O. |
| `ci_diff.py <dump A> <dump B> <keys>` | Compares two `fingerprints.py --dump` directories key by key. Float arrays and the floats of DEM lines are compared in ulps. Other values are compared line by line. Prints a summary per operation. |
| `edge_weights.py <out> [q ...]` | Writes the matching edge weights `log((1 - s) / s)` of every fingerprint circuit and decoder as hex. These weights are the last libm call on a fingerprinted result path. Diffing a run under a libm that rounds differently (an `LD_PRELOAD` shim, or a Mac) against a plain run shows whether that libm reaches them. |
| `mac_probe.py [wheel ...] [--macho FILE] [--no-libm]` | Runs **on the Mac** (standard library only; NumPy, numba and sdim are probed if they import) and prints the facts that tell the likely first-run failures apart, one `section: key: value` line each. It prints: Rosetta and `hw.optional.*` (AVX2/AVX-512 as macOS reports them); the Python's platform and architectures; `ARCHFLAGS`, `_PYTHON_HOST_PLATFORM` and `MACOSX_DEPLOYMENT_TARGET`; `xcode-select`, clang, ld and the SDK; package versions and NumPy's BLAS; the `import sdim._native` error or the backend report; and, read from the Mach-O itself, each slice's architecture, minos (expected 11.0 arm64, 10.15 x86_64), SDK, dylibs, undefined `_Py*` and `___cpu_model` symbols and the fused multiply-add count (expected 0). For a wheel it also checks the platform tag. The libm section compares `math.log`, `numpy.log` and numba's `math.log` on 124000 edge-weight arguments `(1 - s) / s` with a correctly rounded log (`decimal`, 50 digits) and with glibc's results (`glibc_log.txt`, written on Linux with `--write-glibc-table`). glibc 2.38 rounds 85 of them incorrectly. A non-zero "vs glibc" count means the Mac's edge weights differ from Linux's by 1 ulp at such arguments. The `LD_PRELOAD` shim gives 61123 (mode 1) and 122529 (mode 2). On Linux, `--macho` checks zig-linked bundles, including fat ones. |
| `TRIAGE.md` | The 8 most likely failures of a first real-Mac run (toolchain and Python setup, numba/llvmlite on x86_64, architecture and tag, Apple libm `log` in the edge weights, the ld64 `___cpu_model` link, the deployment target, dyld symbol lookup, AppleClang codegen). For each, ordered by likelihood: the exact output, the fix, and whether it blocks a release. It also says how to tell fingerprint causes apart, and how to run `mac_probe.py` on the kit's venv. |
| `apple-cpu-model.patch` | A ready fallback, not applied: use it only if Apple's ld stops with `Undefined symbols for architecture x86_64: "___cpu_model"`. It applies with `git apply benchmarks/xplat/macos/apple-cpu-model.patch` to a0e0c5c and later until those lines change. The patch adds `sdim_native::x86_avx512(dq, cd, bw)` to cpu.cpp: CPUID leaf 7 EBX bits 16/17/28/30, with the same XGETBV and `sysctl hw.optional.avx512f` state check as `Isa::avx512`. On `__APPLE__` it replaces the `__builtin_cpu_supports` calls of dem_walk.cpp, frame_events.cpp (2), frame_events_q.cpp and frame_packed.cpp with that function. Checked with `compile_tus.sh`: 36/36 units on x86_64-macos.10.15 and aarch64-macos.11.0, and no object references `___cpu_model` (4 did before). The warnings are unchanged. g++'s code for the 4 files is identical (only cpu.o gains the unused function). On an AMD EPYC 7713 (no AVX-512) both detections agree. |
| `libcxx_linux.sh <repo> <out> <python>` | Builds `sdim._native` for x86_64 Linux with zig c++ (clang + libc++, as on macOS) instead of g++ + libstdc++, with the same flags, and installs it into `<out>/site`, a copy of the sdim installed in `<python>`. Running the fingerprints and tests with `PYTHONPATH=<out>/site` checks libc++'s algorithms and containers and clang's code generation on Linux. The `.so` needs no libm: zig links its compiler_rt's `log` (a port of musl's), `floor` and `ceilf` into it, so the edge-weight `log` is not glibc's either. |

Example:

```sh
T=benchmarks/xplat/macos; ./$T/setup.sh
TARGETS="aarch64-macos.11.0 x86_64-macos.10.15 linux-gcc" ./$T/compile_tus.sh $PWD /tmp/mac-out
NM=llvm-nm ./$T/link_check.sh native/CMakeLists.txt /tmp/mac-out/aarch64-macos.11.0 /tmp/mac-out/x86_64-macos.10.15
for t in aarch64-macos.11.0 x86_64-macos.10.15; do   # fused multiply-adds in sdim's objects: expect 0
  ls /tmp/mac-out/$t/*.o | grep -v /nb_ | xargs -n1 llvm-objdump -d | grep -cE '\b(v?f(n)?m(add|sub)|fml[as])'
done
```

The same grep finds 2 fused instructions in `double f(double a, double b, double c) { return a * b + c; }` compiled for
`aarch64-macos.11.0` with clang's default `-ffp-contract=on`. It finds 1 in the same function compiled for
`x86_64-macos.10.15` with `__attribute__((target("fma")))`. A new floating-point unit must therefore be added to
the `-ffp-contract=off` list of `native/CMakeLists.txt`.

AppleClang raises an arm64 deployment target below 11.0 to 11.0, so `aarch64-macos.11.0` is the
arm64 wheel's target. `x86_64-macos.10.15` builds against zig's libc++ 22, which prints a
"platform no longer supported" `#warning` once per unit. That warning comes from zig's libc++, not
from Apple's SDK.
