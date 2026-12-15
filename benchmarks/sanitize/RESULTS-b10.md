# WP7 sanitizer audit of the native extension (b10 + decode-speed)

Target: branch `wp7-sanitize`, merge commit `1b0b8d3`. It merges origin/wp7-merge-b10 `cdb535b` with origin/wp7-decode-speed `2de4f5e`; the merge was textually clean and adds `native/src/decode_presolve.cpp`.

Setup:
- Node: login21, AMD EPYC 7713 (Zen 3, no AVX-512).
- Toolchain: GCC 14.3.0 (`/opt/cray/pe/gcc-native/14`), CPython 3.12.12 (uninstrumented), pinned validation dependencies.
- Isolation: each build has its own venv under `/tmp/sdim-sanitize/<variant>`.
- Resources: `nice -n 19`, single-threaded environment variables, at most 12 processes.

No GitHub Actions were triggered, approved or re-run. No tests or fingerprint baselines were changed.

## Verdict

**No real bug found.** The checks below gave 0 ASan, 0 UBSan and 0 TSan reports with an sdim frame, and in fact 0 reports of any kind:
- every test file of sdim and shepherd under ASan+UBSan;
- the native-heavy files again under ASan at the scalar and SSE2 ISAs;
- the threaded files under ASan with 4 numba threads;
- fingerprints at three ISAs under ASan;
- a new randomized differential fuzz (native vs fallback) at three ISAs under ASan: 13,200 cases, 0 reports and 0 differences;
- the TSan workload: thread tests at 1 and 4 numba threads, the shared and per-thread Program stress, shepherd `-k thread`.

Every test failure was a harness artifact. Each one is explained below and was confirmed against an uninstrumented build. The `-Wall -Wextra` review found one warning, a false positive. There is one low-severity hardening note on `decode_presolve.cpp`, which is not a bug.

## Builds

All builds use `uv build` with `--build-constraint` on the pinned requirements. Flags are passed through CXXFLAGS/LDFLAGS and built at `-j 4..8`. The scripts are committed as `benchmarks/sanitize/` on `wp7-sanitize`.

| variant | CMake type | extra flags | wheel sha256 |
| --- | --- | --- | --- |
| asan | RelWithDebInfo (-O2 -g) | `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined -D_GLIBCXX_ASSERTIONS` | `47e44a55c0949c08d564290b43d332b17c788927b6563776ca8d5619df839056` |
| tsan | RelWithDebInfo | `-fsanitize=thread -fno-omit-frame-pointer` | `9bbf29a4c883ca4d17881572af677af2369cc145e12bcb89ccd108f2386b60d0` |
| fortify | Release (-O3) | `-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 -D_GLIBCXX_ASSERTIONS -fstack-protector-strong -fstack-clash-protection` | `595cf0fc19b4b7d6ce92954cee9d3c0d66836642fd722b94fdc71533ebb3cfe0` |
| warn | Release (-O3) | `-Wall -Wextra` | `e26fe7a82b250f489fb8e56c7fb0b9b7261e2fa74e4a1a870dc2e61bf4ed8809` |

How each instrumented build was verified:
- **ASan/UBSan linkage:** the `_native` `.so` links `libasan.so.8` and `libubsan.so.1`.
- **TSan linkage:** the TSan `.so` links `libtsan.so.2`.
- **Flags:** they appear on every compile and link line of the verbose build logs.
- **Native backend in use:** `_backend._native()` is not None, at ISA avx2 by default. `SDIM_REQUIRE_NATIVE=1` only affects the build, so this was checked directly.
- **`decode_presolve.cpp`:** it keeps its own `-fwrapv`. That intentionally disables UBSan's signed-overflow check in that one file, because the file mirrors numba's wraparound.

Runtime (`benchmarks/sanitize/run.sh`):
- **asan:** `LD_PRELOAD="libasan.so libubsan.so"`, `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:detect_odr_violation=0`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`, `PYTHONMALLOC=malloc`.
- **tsan:** `LD_PRELOAD=libtsan.so`, `TSAN_OPTIONS=halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=tsan.supp:log_path=...`.

Leak detection is off because CPython and NumPy are uninstrumented and would flood it. ODR checking is off because the ASan runtime and the uninstrumented interpreter disagree on global layouts.

### Harness checks (the instruments work in this setup)

- **Canary** (`benchmarks/sanitize/canary/canary.cpp`, loaded via ctypes under the same preloads and the uninstrumented python):
  - ASan halts with rc=1 on a heap read past a 4-int malloc.
  - UBSan halts with rc=1 on `a + INT_MAX`.
  - TSan reports the unsynchronised counter race.
- **TSan positive control inside sdim** (`benchmarks/sanitize/tsan_control.py`): two Python threads call `_native.scatter_rows` (which releases the GIL) into the same output array. TSan reports `WARNING: ThreadSanitizer: data race` with `#0 operator() .../native/src/module.cpp:58 (_native...so)`. Race detection therefore works on our `.so` across GIL releases. This was re-run from the committed copy of the scripts.

## What was run, with counts

All commands run from the checkout on login21.

1. **ASan+UBSan, every test file**
   - Command: `benchmarks/sanitize/suite.sh asan 8`, one pytest process per file, sdim then shepherd.
   - Result: 112 files (81 sdim + 31 shepherd), **7095 passed, 6 skipped, 3 failed, 0 sanitizer reports**.
   - Covers `tests/test_native*.py`, `test_frame_*`, `test_tableau_*`, `test_dem_*`, `test_simulator_plumbing`, `test_program*`, `test_circuit*`, `test_magic_*`, `test_tomography` (28 min), and shepherd's pymatching, decode, union-find, matching-edges and worker tests.
   - Every native kernel is reached. A counting wrapper around `_native.decode_presolve` (pytest plugin, uninstrumented build) shows that shepherd `test_pymatching_batch` calls it 2095 times and `test_pymatching_lift` 7 times, so the new `decode_presolve.cpp` runs under ASan, and under TSan with 4 threads.
   - Failures (all harness; see triage):
     - `test_dem_postselect::test_peak_memory_stays_at_one_call_of_rows`
     - shepherd `test_benchmarks::{test_small_sweeps_fill_every_row, test_parent_stops_a_slow_stage}`
   - `test_dem_sampler.py` exits with rc=5: it is a script with no tests.
2. **ASan+UBSan at forced ISAs**
   - Command: `SDIM_NATIVE_ISA=scalar|sse2 run.sh asan pytest <file>`.
   - Files: 49 native-heavy files (`test_native*`, `test_frame_*`, `test_tableau_*`, `test_dem_*`, `test_simulator_plumbing`, `test_program*`, `test_circuit*`, `test_large_dimension`, `test_pauli_*`, `test_t_gates`).
   - Result per ISA: **4428 passed, 12 failed, 0 reports**.
   - Failures: the postselect RSS test, plus 11 cases of `test_native.py::test_native_gives_the_bytes_of_numba_for_every_isa`. That test asserts `native_isa() == widest supported`, which a forced ISA contradicts by design (harness). In the default run (item 1) the same test loops over every supported ISA itself and passes.
3. **ASan+UBSan with numba thread count 4**
   - Command: `NUMBA_NUM_THREADS=4`, which makes `dem._thread_count()` return 4, so `dem_walk` runs from `_run_tasks` threads on a shared plan.
   - Files: `test_dem_fast_paths`, `test_dem_sampler_compiled`, `test_dem_postselect`, `test_dem_bit_packed`, `test_frame_sampler`, `test_program`, `test_frame_cache_threads`, shepherd `test_pymatching_batch`.
   - Result: **567 passed, 1 failed (postselect RSS), 0 reports**.
4. **ASan+UBSan fingerprints**
   - Command: `SDIM_NATIVE_ISA=<isa> run.sh asan python -P benchmarks/fingerprints.py --check --quiet --q 2 3 5 65537 1000003 2147483629`.
   - Result for each of scalar, sse2 and avx2: `1482 fingerprints ...: 1482 equal, 0 changed, 0 missing, 0 new`, rc=0, about 490 s each, **0 reports**.
   - The baselines were not touched.
5. **Randomized differential fuzz under ASan+UBSan** (new, `benchmarks/sanitize/fuzz_native.py`)
   - Circuits: random Clifford circuits with N1/N2/class-key noise, M/M_X/RESET, random detectors and observables, and noisy memory circuits.
   - Dimensions q in {2, 3, 5, 7, 65537, 1000003, 2147483629}; widths 1–70 qudits, crossing 64.
   - Shots in {0, 1, 2, 7, 63, 64, 65, 127, 128, 129, 200, 513}, with odd chunk sizes and int64/int32/uint8 dtypes.
   - Calls: `Program.sample_detectors` (first call and cached), `sample_measurements` (frame and tableau), `iter_detectors`, `DetectorErrorModel.from_circuit/sample`, compiled `sample`/`sample_sparse`/`iter_sample`/`sample_with_fault_count`, with return_fired, postselect, bit_packed and fast.
   - Each call prints a digest of its arrays, or its exception type and message. The native ASan output is diffed against `SDIM_NO_NATIVE=1`.
   - Results: **13,200 cases, 0 ASan/UBSan reports, 0 differences from the fallback.**
     - Seeds 1–4 (300 cases each) ran at avx2, sse2 and scalar: 9,775 output lines per ISA.
     - Seeds 5–12 (1,500 cases each) ran at avx2 and scalar: 97,071 lines per ISA.
     - Every run had rc=0 and `diff` against `SDIM_NO_NATIVE=1` gave 0 lines, so native and fallback match in results, in random-number consumption and in exception type and message.
     - 747 of the first 1,200 cases reached a DEM. About 15% of calls end in a deliberate, identical API refusal, which is compared too: uint8 too small for q, non-deterministic detectors, `fast=True` with sparse/fired paths, and fault counts above the mechanism count.
     - Each 300-case run takes about 12 s under ASan, so the fuzz is cheap to repeat.
6. **TSan workload**
   - Command: `benchmarks/sanitize/tsan_jobs.sh`, 30 jobs, P=6.
   - Jobs:
     - 16 thread-using test files at numba threads = 1;
     - 6 files at numba threads = 4 (dem_fast_paths, dem_sampler_compiled, dem_postselect, dem_bit_packed, frame_sampler, program);
     - shepherd `test_pymatching_batch` at 4 threads;
     - shepherd `tests -k thread`;
     - `stress_cache.py 40 <seed>` with `STRESS_SHARED=1` and with `STRESS_SHARED=0`, for seeds 1234, 7 and 99.
   - Result: **2118 passed, 2 failed (postselect RSS, at threads 1 and 4), 0 ThreadSanitizer reports** (no `log_path` files written).
   - Each stress run: `checks=320 mismatches=0 errors=0`.
   - `tsan.supp` is empty; no suppression was needed. CPython's GIL handoffs go through intercepted pthread primitives, so they produced no noise.
7. **FORTIFY build**
   - Command: `suite.sh fortify 2`, every file, uninstrumented -O3.
   - Result: 112 files, **7098 passed, 6 skipped, 0 failed**. The only non-zero exit is the script-only `test_dem_sampler.py` (rc=5). No `buffer overflow detected`, stack smashing or `_GLIBCXX_ASSERTIONS` abort appeared in any log.
   - It confirms H1 and H2: `test_dem_postselect` passes (33 passed) and shepherd `test_benchmarks` passes (9 passed) without sanitizers.
8. **Warnings**
   - The `warn` build: 38 translation units, built twice (by hand and from the committed `build.sh`).
   - Result: exactly one warning (finding W1).

## Findings and triage

| id | where | report | verdict |
| --- | --- | --- | --- |
| H1 | `tests/test_dem_postselect.py::test_peak_memory_stays_at_one_call_of_rows` | `the peak grew by 59392 kB for a buffer of 39082 kB` (limit 1.15×) under ASan and TSan | **Harness.** The test measures peak RSS via `/proc/self/clear_refs`. ASan redzones/quarantine and TSan shadow memory inflate RSS. It passes on the uninstrumented FORTIFY build (33 passed). |
| H2 | shepherd `tests/test_benchmarks.py` (2 tests) | `ERROR: Failed to mmap` in the benchmark's child process | **Harness.** `benchmarks/bench_sampling.py` sets `RLIMIT_AS` for its point processes, and ASan's shadow memory (terabytes of virtual reservations) cannot be mapped under that limit. Both tests pass on the uninstrumented FORTIFY build (9 passed). |
| H3 | `tests/test_native.py::test_native_gives_the_bytes_of_numba_for_every_isa` (11) | `assert 'scalar' == 'avx2'` | **Harness.** It only fails when `SDIM_NATIVE_ISA` is forced. The test asserts the default ISA, and in the default run it covers all ISAs itself. |
| H4 | `tests/test_dem_sampler.py` | pytest rc=5 | **Harness.** The file is a script without tests. |
| W1 | `native/src/frame_events_q.cpp:1096` `QAnalysis A{uq};` | `-Wmissing-field-initializers` for `QAnalysis::tmp` | **False positive.** Aggregate init sets `q`; `work` has a default member initializer (`= 0`, line 1019) and `tmp` is a `std::vector` (line 1020), value-initialised to empty. No uninitialised read. No change made. |
| F1 | build flags | `-fno-stack-protector` follows `-fstack-protector-strong` on every compile line | **Coverage note, not a bug.** nanobind's `nanobind_add_module` adds `-fno-stack-protector` to optimised builds (`nanobind-config.cmake:343`), and the later flag wins. Making the stack protector effective needs nanobind's `PROTECT_STACK` option, a product decision for the build owner. ASan covered stack overflows in this audit. |
| F2 | FORTIFY effectiveness | `nm -D _native*.so` shows **0** `__*_chk` imports | **Coverage note.** `__USE_FORTIFY_LEVEL` is 3 (checked with the same g++). GCC only inserts `__memcpy_chk` where it knows the object size, which for this code base means none: a stack array gets a `_chk` call, `new[]`, vector and NumPy buffers do not (checked with a 2-function probe). FORTIFY therefore adds essentially nothing here; ASan is the effective overflow check. |
| N1 | `native/src/decode_presolve.cpp` (presolve, about lines 70 and 430) | review | **Hardening note, low.** The kernel checks array shapes but trusts table contents: node ids in `wide`/`ball_node` are taken to be `< n`, `ball_ptr` monotone, and `ball_dist` long enough. The numba twin makes the same assumptions. Its scratch `nb_j/nb_d/rev` holds `cap*size` entries, which is safe because shepherd's `_heads` (`shepherd/_certify.py`, about line 428) lists at most `size-1` ball members per row (`_WIDE=16`, `_BALL=48`). The entry point is private and only fed by shepherd's own builder, so this is not reachable from the public API. Bounds checks in a release build would cost a hot loop, so none were added. |

### Review of the GIL-release sections (manual, alongside TSan)

- **module.cpp:47/147/185/412** (`scatter_rows`, `fill_sample_pack`, `line_groups`):
  - They work only on buffers passed in and on locals.
  - Errors are thrown as C++ `nb::value_error`/`index_error` while the GIL is released and are translated after nanobind reacquires it. No Python API is touched without the GIL.
  - Racing two calls on the same output is the caller's data race; the positive control does exactly this deliberately.
- **dem_walk.cpp:1935/2348:**
  - `Plan::word_lists` is built once with double-checked locking (an atomic `words_done` plus a mutex, about lines 2259–2330).
  - `set_tables` runs with the GIL held.
  - Concurrent `dem_walk` calls on one plan (the `_run_tasks` threads, items 3 and 6) are clean under TSan.
- **frame_packed.cpp:543/1081/1134–1164:**
  - `PackedDraw2` members are written only in its constructor.
  - Per-call state lives in per-run layout/stream arrays.
- **frame_events.cpp:486:** `EventRunner` scratch comes from a mutex-guarded pool (524/542); `scratch_lease.hpp` provides per-thread scratch.
- **dem_edges.cpp:882:** uses only local data while the GIL is released.
- **Module declaration:** the module is not declared free-threaded (`NB_MODULE` at module.cpp:349), so under a free-threaded CPython it re-enables the GIL.

## Not covered

- **AVX-512 kernels.** Zen 3 has no AVX-512, so `SDIM_NATIVE_ISA=avx512` could not be run. A run on an Intel host with AVX-512 remains open.
- **Other platforms and toolchains.** MSVC and Windows, macOS (clang), ARM64 and musl were not run. The xplat work-package runs exercise them functionally, not under sanitizers.
- **Free-threaded CPython 3.13t** (the module does not opt in).
- **Leak detection.** It was off; a native leak would need a separate LSan run with suppressions for CPython.
- **MSan** (needs an instrumented libc++ and CPython).
- **Numba JIT code and the pure fallbacks** are not instrumented. Their bounds checks are numba's (off by default).
- **Fuzz scope.** The fuzz covers the public sampling API. Private native entry points fed with malformed tables (N1) were reviewed, not fuzzed.

## Re-running on b11

```
SAN_REQ=<pinned requirements> SAN_PYTHON=<python3.12> JOBS=8 benchmarks/sanitize/build.sh asan
benchmarks/sanitize/suite.sh asan 8
for isa in scalar sse2 avx2; do SDIM_NATIVE_ISA=$isa benchmarks/sanitize/run.sh asan python -P benchmarks/fingerprints.py --check --quiet --q 2 3 5 65537 1000003 2147483629; done
SDIM_NO_NATIVE=1 python -P benchmarks/sanitize/fuzz_native.py 300 <seed> > pure.txt   # any build
benchmarks/sanitize/run.sh asan python -P benchmarks/sanitize/fuzz_native.py 300 <seed> > native.txt; diff native.txt pure.txt
benchmarks/sanitize/build.sh tsan && P=6 benchmarks/sanitize/tsan_jobs.sh
benchmarks/sanitize/build.sh fortify && benchmarks/sanitize/suite.sh fortify 8
benchmarks/sanitize/build.sh warn   # then: grep 'warning:' in the build log
```

The scratch directory `/tmp/sdim-sanitize` on login21 is kept for the b11 re-run. It is outside `$HOME`.

## Push log

- `wp7-sanitize` `1b0b8d3`: merge of wp7-decode-speed 2de4f5e into b10 cdb535b (the audit target).
- `wp7-sanitize` `ff66ad5`: add `benchmarks/sanitize` (build/run/suite/TSan scripts, positive control, canary, stress driver).
- `wp7-sanitize` `1b47f25`: add `benchmarks/sanitize/fuzz_native.py` (differential native-vs-fallback fuzz) and README entries.


## Corrections (made in round 2, see RESULTS-b11.md)

- **F2 is wrong.** The FORTIFY `.so` imports 6 `__*_chk` functions, not 0: `__fprintf_chk`, `__memcpy_chk`, `__memset_chk`, `__snprintf_chk`, `__vfprintf_chk` and `__vsnprintf_chk`. Five come from nanobind's sources. The only sdim site is the `__memcpy_chk` into a fixed `VGroup` array in `dem_walk.cpp` `vl_service`. The conclusion stands: FORTIFY checks almost nothing here, and ASan is the effective overflow check.
- **Items 3 and 6 (4 numba threads) ran with 1 thread.** `run.sh` re-exported `NUMBA_NUM_THREADS=1` after the caller set 4, so `dem._thread_count()` was 1 in the "nt4" jobs. The tests force threads themselves, so the threaded native DEM paths still ran under ASan and TSan (measured on the b11 tests: for example 127 multi-thread `_run_tasks` calls in `test_dem_fast_paths`). Only the default-threaded `bit_packed` DEM path was missed. Fixed in `d36269d` (`SAN_NUMBA_THREADS`) and re-run on b11 with 0 reports.
