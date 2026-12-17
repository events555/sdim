# Windows x86_64 validation under Wine (no GitHub Actions)

These scripts rerun the Windows parts of CI on an x86_64 Linux host without root. They cover the
`windows-latest` jobs of `.github/workflows/tests.yml` and `wheels.yml`: the backend report,
`fingerprints.py --check --all-modes`, the sdim and shepherd tests, and the pure package on numba.
They were written on NERSC Perlmutter (SLES 15) for WP7. No Microsoft license terms are accepted:
there is no MSVC, Windows SDK or xwin. The extension is cross-built with llvm-mingw instead.

| component | source | sha256 |
| --- | --- | --- |
| Wine 11.0, wow64, headless (`WINEDEBUG=-all`, no `DISPLAY`) | Kron4ek/Wine-Builds `wine-11.0-amd64-wow64.tar.xz` | `39574efa...0c40314` |
| llvm-mingw 20261202, UCRT, clang 23 | mstorsjo/llvm-mingw `llvm-mingw-20261202-ucrt-ubuntu-22.04-x86_64.tar.xz` | `a6e2251b...4b82f0802b` |
| CPython 3.13.17 for Windows amd64 | nuget.org `python.3.13.17.nupkg`, a zip of a full install, `tools/` | `dce40974...d30d475e5` |
| dependencies | `pip download --platform win_amd64 --python-version 3.13 --only-binary=:all: -r <requirements>` | |

Large files live outside git: the three downloads above in a shared directory such as
`$SCRATCH/sdim-xplat/dl`, and the dependency wheels (plus setuptools, for shepherd's build) in
`wheels-win313/` next to it. `<requirements>` is a pinned `name==version` list of sdim's and
shepherd's test dependencies, including pytest and pymatching (WP7 used 35 pins). Each node gets
its own work directory, `SDIM_WIN`, which defaults to `/tmp/sdim-win`. That directory holds the
Wine prefix, the Windows venvs `C:\venv` (native) and `C:\venv-pure` (pure), and the build tree.
Keep it off Lustre.

| script | does |
| --- | --- |
| `setup.sh <downloads> <wheels-win313> <requirements>` | Unpacks Wine, llvm-mingw and the CPython nupkg. Creates the prefix, the two venvs with the pinned wheels (`--no-index`), and a Linux host venv (uv) with cmake, ninja, nanobind and wheel. |
| `build_wheel.sh <checkout> [pure wheel]` | Configures `native/CMakeLists.txt` with `mingw-toolchain.cmake`, the Windows `include/` and `libs/python313.lib`, and `NB_SUFFIX=.cp313-win_amd64.pyd`, under `SDIM_REQUIRE_NATIVE=1`. Builds `_native.cp313-win_amd64.pyd`, with libc++, libunwind and the MinGW runtime linked statically and no PE timestamp, so rebuilds are byte-identical. Lists its CRT imports. Adds the `.pyd` to the `SDIM_NO_NATIVE=1` pure wheel and repacks it as `sdim-*-cp313-cp313-win_amd64.whl`. |
| `install.sh <checkout> <wheels-win313> [pure wheel]` | Installs the win_amd64 wheel into `C:\venv` and the pure wheel into `C:\venv-pure`, plus shepherd from the checkout, all with `--no-deps`. Builds the two Wine-only DLLs (`shim/build_shims.sh`) and copies them with their `.py`/`.pth` loaders into both venvs; the loaders stay inert unless their variable is set. Prints the backend report of each venv. |
| `fp_canon.sh <label> [args]` | CI's fingerprint step: `fingerprints.py --check benchmarks/fingerprints.json --all-modes --dump`. `MODES=` limits it to the current backend, `PY='C:\venv-pure\Scripts\python.exe' SDIM_NO_NATIVE=1` selects the pure package, `SRC` the checkout. |
| `run_shards.sh <label> <n> <tests\|shepherd/tests> [regex]` | One `python -P -m pytest --import-mode=append` process per test file, `n` at a time, from the checkout, so the installed package is tested. `test_tomography.py` is excluded, as in CI. Writes `out/<label>/summary.txt`. |
| `run_candidate.sh A\|B <repo.tar.gz> <tag>` | The whole recheck of one candidate snapshot on two nodes: build (stops if it fails), install, smoke and the UCRT shim self-check on both; then A runs the plain `--all-modes` fingerprints beside the native sdim tests (P=10), then the pure-package tests; B runs the `SDIM_WINE_LIBM_PERTURB=1` fingerprints beside the shepherd tests (P=8), then the pure-package fingerprints plain and with `SDIM_WINE_LIBM_PERTURB=2`. `WHEELS` is the wheel directory of setup.sh; extra `CXXFLAGS` reach the first configure. |
| `fp_calib_d95.sh <label> <q...>` | Calibration: 51c7348, the commit of the last real Windows CI run (48901025953), in numba mode against its own baseline. |
| `cmp_dumps.py <CI dump zip> <dump dir>` | Diffs a fingerprint dump made under Wine against CI's `--dump` artifact, file by file. |
| `stub_exposure.sh <ucrtbase.spec>` | Lists imports of the Windows Python and the venvs that hit functions Wine's ucrtbase only stubs. |
| `msvc_lint.sh <checkout> [python with nanobind]` | No MSVC needed: compiles every `native/src` file with `g++ -fsyntax-only` after a pre-include that loads the standard, Python and nanobind headers and then switches the predefined macros to MSVC x64's (`_MSC_VER`, `_M_X64`, `_WIN32`; no `__GNUC__`, `__clang__`, `__x86_64__`, `__SIZEOF_INT128__`). It poisons `__int128`, `__attribute__`, `__restrict__`, GNU inline assembly (`asm`, `__asm__`; MSVC x64 has none) and every `__builtin_*` that `native/src` names, and rejects variable-length arrays. Then, without a compiler, it requires `native/src` to be ASCII (C4819), rejects integer literals with a single `L`/`UL` suffix and every plain `long` that is not in its reviewed list (`long` is 32 bits on Windows). It finds GNU extensions that GCC and clang (llvm-mingw too) accept and MSVC rejects. It does not find MSVC's own conformance gaps or includes that only libstdc++ or libc++ provide transitively. |
| `strict_includes.py <compile_commands.json> [flags]` | Re-runs each `native/src` compile command of the llvm-mingw build (`ninja -t compdb` in the build directory, configured or built) with `-fsyntax-only`. libc++ 23 drops its transitive includes by default, so a translation unit that passes includes the standard headers it uses rather than relying on libc++ or libstdc++ to pull them in, which MSVC's STL may not do. |
| `probes/smoke_sdim.py <scratch dir>` | Import and smoke test of the installed package. After its `platform` lines (C long, NumPy's default integer, encoding) and the backend report, its output must equal a Linux run's line for line (strip the CRs). |
| `probes/` | Minimal reproducers for each Wine artifact and each Windows finding (see below). |

Example on one node, from the checkout root:

```sh
T=$PWD/benchmarks/xplat/windows; X=$SCRATCH/sdim-xplat
$T/setup.sh $X/dl $X/wheels-win313 $X/requirements-val.txt
$T/build_wheel.sh $PWD
$T/install.sh $PWD $X/wheels-win313
(source $T/winenv.sh; SDIM_WINE_UCRT_SHIM=1 wine 'C:\venv\Scripts\python.exe' -P \
  "$(winpath $T/shim/check_shim.py)" "$(winpath $T/shim)" "$(winpath $T/shim/ref-linux.json)")
SRC=$PWD $T/fp_canon.sh fp                                   # native + all modes
SRC=$PWD MODES= PY='C:\venv-pure\Scripts\python.exe' SDIM_NO_NATIVE=1 $T/fp_canon.sh fp-pure
SRC=$PWD SDIM_WINE_UCRT_SHIM=1 SDIM_REQUIRE_NATIVE=1 $T/run_shards.sh tests 12 tests
SRC=$PWD SDIM_WINE_UCRT_SHIM=1 $T/run_shards.sh shepherd 8 shepherd/tests
```

## Wine-only aids in `shim/` (never shipped)

- **`SDIM_WINE_UCRT_SHIM=1`**: Wine 11.0's `ucrtbase.dll` only stubs the C99 complex functions
  (`cpow`, `cabsf`, `csqrt`, complex trig, ...). Calling a stub aborts the process. NumPy imports
  them for complex ufuncs, so test files that use complex NumPy arithmetic crash under plain Wine.
  `_wine_ucrt_shim.py` jumps each stub to plain implementations in `wineucrtshim.dll`.
  `ucrtbase-stubs.txt` lists the 270 `@ stub` exports of Wine 11.0's `dlls/ucrtbase/ucrtbase.spec`
  (`awk '$2=="stub"{print $3}' ucrtbase.spec | sort -u`). The shim uses it to check that each
  stub has room for the 14-byte jump; regenerate it for another Wine version.
  `check_shim.py` compares the shim's results with Linux reference values (`ref-linux.json`).
  `probes/probe_cpow.py` is the minimal reproducer. sdim's `_native.pyd` imports none of these
  functions.
- **`SDIM_WINE_LIBM_PERTURB=<salt>`**: a perturbed libm for Windows processes. Wine's ucrtbase
  math is Wine's own port of musl's libm. On the inputs sdim feeds it, its `log`, `log1p`, `exp`,
  `expm1` and `pow` agree with glibc 2.38 on all but 2 to 153 of 200 000 inputs per function,
  by 1 ulp at most (`probes/probe_libm.py`, `probes/cmp_libm.py`). Plain Wine therefore cannot see
  the last-bit differences of Microsoft's UCRT.
  `_wine_ucrt_perturb.py` patches the entry points of 25 double-precision ucrtbase functions,
  including `log`, `log1p`, `exp`, `expm1`, `pow`, `atan2` and `hypot`. Each patched function
  returns the `msvcr120.dll` result (bit-identical to ucrtbase without the patch) moved by one ulp
  for a deterministic pseudo-random quarter of inexact results (`SDIM_WINE_LIBM_PERTURB_MASK`,
  default 3). Every caller that links ucrtbase sees the change: CPython's `math`, NumPy (both
  checked by `check_perturb.py`), numba's JIT code (through `_helperlib` thunks,
  `probes/probe_jitsym.py`) and `_native.pyd`, whose CRT math imports are `log` and the exact
  `ceilf` and `trunc`. `SDIM_WINE_LIBM_PERTURB_STATS=<Windows path>` appends call and bump counts per
  process. `check_perturb.py` checks the reference and the coverage. The patch does nothing on real
  Windows.

## Interpretation

Wine's ucrtbase is not Microsoft's UCRT, and llvm-mingw is not MSVC. Equal fingerprints under Wine
are supporting evidence, not proof, of equality on real Windows.

- **Plain Wine is blind to libm.** At 51c7348, real Windows CI changed 454 numba keys for
  q = 3, 5, 1000003 and 2147483629. Under plain Wine those keys are all equal. The dump diff traces
  every one of them to 1-ulp differences in DEM probabilities.
- **The perturbed libm makes the run sensitive to libm.** At 51c7348 with salt 1, 407 keys change,
  and 370 of them are among CI's 454. A candidate that stays equal under the perturbation does not
  depend on the last bits of libm on its fingerprinted paths.
- **The build flags differ from CI's.** MinGW clang takes the GNU branch of
  `native/CMakeLists.txt`, which uses `-ffp-contract=off` where MSVC uses `/fp:precise`. The
  compiler, its code generation and the C++ runtime (libc++ instead of MSVC's STL) also differ.

Known Wine and host artifacts:

- Stubbed complex functions (above).
- `time.process_time` ticks every 10 ms (`probes/probe_clock.py`). Real Windows ticks about every
  15.6 ms, which is why `tests/_timing.py` uses wall time on win32.
- Rooted POSIX paths such as `/proc/self/status` reach the Linux host (`probes/probe_proc.py`).
  This hides Windows-only code paths; `probes/probe_peakrss.py` hides `/proc` again.
- On a tmpfs prefix, DOS attributes are dropped silently and wineserver prints
  `file_set_error() can't map error: Operation not supported` (`probes/probe_xattr.py`). This is
  harmless.

What only real Windows can show:

- That MSVC compiles `native/src` at all. Since 51c7348, the last real Windows CI run, the
  extension grew from 3 to 25 translation units. Only `cpu.cpp` and `axpy_mod.cpp` are unchanged
  since then; the other 23 have never been compiled by MSVC or by any MSVC-mode front end.
  llvm-mingw's clang is GNU-mode and accepts GNU extensions that MSVC rejects (`msvc_lint.sh` and
  `test_native.py` catch the known ones). clang-cl would need MSVC's STL with the vcruntime and
  Windows SDK headers, which come under Microsoft's license. llvm-mingw's libc++ does not parse
  with `--target=x86_64-pc-windows-msvc`.
- MSVC code generation with `/fp:precise`, and MSVC's STL.
- Microsoft's UCRT libm.
- The GetProcessTimes tick.
- NT file locking and sharing modes.
- multiprocessing spawn on a real NT kernel.
- Which `msvcp140.dll` the wheel vendors, and whether the wheel loads without the VC++
  redistributable (next section).

## MSVC runtime DLLs (real Windows only)

With the default `/MD`, the MSVC-built `_native.pyd` imports `MSVCP140.dll`, `VCRUNTIME140.dll`,
`VCRUNTIME140_1.dll` and the `api-ms-win-crt-*` set. python.org's CPython ships only the two
vcruntime DLLs. cibuildwheel's default Windows repair command,
`delvewheel repair -w {dest_dir} -v {wheel}`, therefore vendors `msvcp140.dll` as
`sdim.libs/msvcp140-<hash>.dll` and patches `sdim/__init__.py`. In run 48901025953 it took the
first copy on the runner's PATH, a JDK's 14.40, for an extension built by toolset 14.52, and it
warned about the mismatch. If the DLL fails to load, `sdim._backend` falls back to numba without a
warning; only `report()` shows the `ImportError`.

This branch carries two fixes, in separate commits (336287a and a7d5436), so either can be
integrated alone:

- **delvewheel with `--add-path C:\Windows\System32`** in `[tool.cibuildwheel.windows]` of
  `pyproject.toml`. delvewheel searches that directory before PATH, so it vendors the runner's
  installed redistributable.
- **Static runtime `/MT`** (`CMAKE_MSVC_RUNTIME_LIBRARY` under `if(MSVC)` in
  `native/CMakeLists.txt`). Nothing is left to vendor. It is safe for this tree because NumPy
  buffers are freed by the extension's own capsule deleters, and nanobind's ABI tag keeps /MT and
  /MD modules apart.

Neither changes the compiled sdim code. With `/MT`, CRT math comes from the build SDK instead of
the machine's `ucrtbase.dll`, and the fingerprints do not depend on libm's last bits (see
`SDIM_WINE_LIBM_PERTURB`), so no fingerprint should change. On real Windows, check:

- the `copying ... msvcp140.dll` line of `delvewheel -v`, with no "newer platform toolset"
  warning;
- the imports of the `.pyd`:
  `python -c "import pefile,sys; p=pefile.PE(sys.argv[1]); print([e.dll.decode() for e in p.DIRECTORY_ENTRY_IMPORT])" <pyd>`;
- that `python -P -c "import sdim._backend as b; print(b.report())"` says `native` on a machine
  without the VC++ redistributable.
