# WP7 sanitizer audit, round 2: candidate b11

Target: origin/wp7-merge-b11 `c05a317`, merged into my branch `wp7-sanitize` as `ee0999c`. That is b10 `cdb535b` plus the fused, frame, tableau, decode, xplat and bench heads. The native code new since b10 had never run under a sanitizer:
- `frame_packed.cpp`: compact op list, ApplyOps, gate-records kernel;
- `tableau_run.cpp`, `store_checks.cpp`, `frame_prep.cpp`, `decode_presolve.cpp`;
- `numpy_out.hpp` (copy at or below 32 KiB, wrap above);
- `cpu.cpp` dispatch;
- `circuit_append.cpp` watchers.

Setup:
- Node: login29, AMD EPYC 7713 (Zen 3, no AVX-512; `/proc/cpuinfo` has 0 `avx512f`).
- Toolchain: GCC 14.3.0, CPython 3.12.12 (uninstrumented), the pinned validation requirements.
- Isolation: each build has its own venv under `/tmp/sdim-sanitize-b11/<variant>`.
- Resources: `nice -n 19`, at most 16 processes.

Rules kept: no GitHub Actions were triggered, approved or re-run. No test was weakened and `fingerprints.json` was not touched. Every commit is `[skip ci]` with the Co-authored-by trailer. Pushes went only to `wp7-sanitize`, fast-forward.

## Verdict

**Cold mismatch fixed.** The differential checks found one error-semantics bug, B1/B7, fixed by `99fe553`. The product change is small and safe for the tested paths. No ASan, UBSan or TSan diagnostics were found in the workloads. In the original sweep and fuzz tables, "fixed" refers to the interim warm-only fix `9bc8cda`. See **B1/B7 final validation** for the separate checks of `99fe553` and the b12a merge.

**B1 (LOW, error semantics, a b11 regression):**
- **The bug:** for shot counts ≥ 2**63, native b11 raised a nanobind `TypeError: init_sampled_noise(): incompatible function arguments`. The fallback error depends on the sampler, count and prior calls.
- **Not affected:** results, RNG consumption and memory safety.
- **Fix:** `99fe553` preserves both cold and warm behavior. `9bc8cda` alone handled only warm calls.

**Everything else gave 0 ASan, 0 UBSan and 0 TSan reports of any kind, sdim frame or not:**
- every test file under ASan+UBSan;
- forced scalar/SSE2 ISAs;
- fingerprints at three ISAs;
- 4-thread runs;
- the full TSan workload;
- the extended differential fuzz (about 132,000 output lines across 6 configurations);
- a FORTIFY_SOURCE=3 build;
- a `-Wall -Wextra` build.

Apart from B1, the fuzz found no difference between native and fallback in results, RNG consumption or exception type and message. Every remaining test failure is a harness artifact and is explained below.

**Harness bug fixed (H5):** the audit's own "4 numba threads" jobs had silently run single-threaded, in b10 and in this round. This is now fixed (`d36269d`) and the affected jobs were re-run. The coverage lost was small, because the tests force threads themselves. Details are under H5.

## Builds

| variant | source | wheel sha256 |
| --- | --- | --- |
| asan (unfixed b11) | `ee0999c` | `c3d842c47c7d14da96c62e65a96aa6492528a5346b28b59185ef24fb2ae7fc57` |
| asan (with the B1 fix) | `7bf85cb`/`d36269d` (native identical to `9bc8cda`) | `5d99b1020d2d55b6d0eb136833efeda422af2e68f4cda1aa7565f2eb69bd33a2` |
| tsan (unfixed b11) | `ee0999c` | `9d4a2792607fb9ba05ac7224d6b73ff8ed93eab2d3520358e47c39673c3ffa68` |
| fortify (with the B1 fix) | `9bc8cda` | `6abdc054519ee85831dabdfc8276186fb0c6d2e4fefeac5c2aec634f6017e26b` |
| warn | `d36269d` | `2971b91a2977f47c7f697c348da654cef4215c875fb192aef4a4880b66f22c4e` |

The flags and runtime options are those of round 1 (`benchmarks/sanitize/build.sh` and `run.sh`; see `RESULTS-b10.md`):
- **asan:** `-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined -D_GLIBCXX_ASSERTIONS`, RelWithDebInfo. `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:detect_odr_violation=0`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`, `PYTHONMALLOC=malloc`.
- **tsan:** `-fsanitize=thread`, `halt_on_error=0`, `log_path` per job. `tsan.supp` is still empty.
- **fortify:** Release -O3 with `-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 -D_GLIBCXX_ASSERTIONS -fstack-protector-strong -fstack-clash-protection`.

`SDIM_REQUIRE_NATIVE=1` in every native run. Linkage of `libasan`/`libubsan`/`libtsan` was checked as in round 1, and so was `_backend._native()` being in use. `libtsan` was loaded in the TSan runs (checked through `/proc/self/maps` in a test process).

## What was run, with counts

The commands run from the `wp7-sanitize` checkout on login29 with `SAN_DIR=/tmp/sdim-sanitize-b11`.

1. **ASan+UBSan, every test file**
   - Command: `benchmarks/sanitize/suite.sh asan 7`, unfixed b11 venv.
   - Result: 112 files (81 sdim + 31 shepherd): **7135 passed, 6 skipped, 4 failed, 0 reports**.
   - Failures, all harness artifacts:
     - H1: `test_dem_postselect` peak-RSS test;
     - H2: shepherd `test_benchmarks` (2 tests, RLIMIT_AS);
     - H6: `test_law_oracle` wall-clock test.
   - `test_dem_sampler.py` exits with rc=5 because it has no tests.
   - `test_tomography` took 27.5 min.
   - The run's final summary step hit a bash syntax error, because I edited `suite.sh` while bash was still reading it. All 112 rows were already in `summary.tsv`, and the counts above come from that file.
2. **ASan+UBSan at forced ISAs**
   - Command: `SDIM_NATIVE_ISA=scalar|sse2` with `LOG_TAG=asan-<isa> FILES=<the 49 native-heavy files of round 1> suite.sh asan 4`.
   - Result per ISA: **4468 passed, 15 failed, 0 reports**.
   - Failures, all expected:
     - H1;
     - H3: 11 cases of `test_native.py::test_native_gives_the_bytes_of_numba_for_every_isa`, which asserts the default ISA;
     - 3 cases of `test_frame_packed.py`: the B1 regression tests (`f5c1d7c` version) running against the unfixed venv. That is the expected result: they detect the bug.
3. **ASan+UBSan fingerprints**
   - Command: `SDIM_NATIVE_ISA=<isa> run.sh asan python -P benchmarks/fingerprints.py --check --quiet --q 2 3 5 65537 1000003 2147483629`.
   - Result: scalar, sse2 and avx2 each gave **`1482 equal, 0 changed, 0 missing, 0 new`**, rc=0, 0 reports.
   - Each took 442–480 s with a peak RSS of 5.0 GB. The q=65537 set is about 420 s of that.
4. **ASan+UBSan with 4 numba threads**
   - Command: `SAN_NUMBA_THREADS=4 LOG_TAG=asan-nt4 FILES=... suite.sh asan 2`, plus shepherd `test_pymatching_batch` through `run.sh`.
   - Files: `test_dem_fast_paths`, `test_dem_sampler_compiled`, `test_dem_postselect`, `test_dem_bit_packed`, `test_frame_sampler`, `test_program`, `test_frame_cache_threads`, shepherd `test_pymatching_batch`.
   - Result: **567 passed, 1 failed (H1), 0 reports**.
   - This run used the H5 fix, so `dem._thread_count()` really was 4.
5. **ASan+UBSan on the fixed build** (the B1 fix's own C++ under the sanitizer)
   - Command: `LOG_TAG=asan-fixed FILES=... suite.sh asan 4`.
   - Files: `test_frame_packed` (132 passed, including the 4 new B1 tests), `test_native_first_call`, `test_program`, `test_frame_sampler`, `test_frame_cache`, `test_frame_cache_threads`, `test_native` (81 passed).
   - Result: 0 failures, 0 reports.
   - The fuzz jobs `invalid` (seeds 1 and 2), `boundary`, `threads:200:1` and `cases:400:1` also ran at avx2 and scalar: **0 differences from pure, 0 reports, 0 `fresh=0`, 0 thread errors** (17,608 lines over 10 runs).
6. **Differential fuzz, extended to the b11 surface** (`benchmarks/sanitize/fuzz_b11.py`, `fuzz_b11.sh`; see the next section).
7. **TSan workload**
   - Command: `P=6 benchmarks/sanitize/tsan_jobs.sh`, 35 jobs:
     - 20 thread-using test files at 1 numba thread (b11 adds `test_frame_packed`, `test_tableau_runner`, `test_native_first_call`, `test_native_compile`, `test_frame_cache`);
     - 6 files "at 4 threads" (see H5);
     - `stress_cache.py 40 <seed>` shared and per-thread for seeds 1234, 7 and 99;
     - shepherd `-k thread`, `test_magic_exact_correction`, and `test_pymatching_batch` at 4.
   - Result: **2687 passed, 2 failed (H1 twice), 0 ThreadSanitizer reports**.
   - Every stress run gave `checks=320 mismatches=0 errors=0`.
   - The 7 nt4 jobs were re-run with the H5 fix (`P=3 LOG_TAG=tsan-nt4 ONLY="sdim_.*_nt4|shepherd_pymatching_batch_nt4" tsan_jobs.sh`): **560 passed, 1 failed (H1), 0 reports**.
   - The fuzz's `threads` mode (one Program shared by 4 threads) also ran under TSan: 2 × 40 cases, 0 reports, 0 errors, `fresh=1` everywhere, identical to pure.
8. **FORTIFY build:** see FORTIFY_RESULTS.
9. **Warnings**
   - Command: `JOBS=4 build.sh warn`.
   - All 36 translation units compiled with `-Wall -Wextra`: the 25 sdim sources, including the new `tableau_run.cpp`, `store_checks.cpp`, `frame_prep.cpp` and `circuit_append.cpp`, plus 11 nanobind sources.
   - Result: exactly one warning, the round-1 false positive W1 (`frame_events_q.cpp:1096`, `-Wmissing-field-initializers`). The new b11 code adds no warnings.

### The extended differential fuzz

`fuzz_b11.py <mode> <cases> <seed>` prints, for every call, a digest of what it returned and of the state of both global generators (`rng=`), or the exception type and message. The native output under each sanitizer is diffed against `SDIM_NO_NATIVE=1` (`pure`).

Modes:
- **cases:** q ∈ {2, 3, 5, 7, 65537, 1000003}.
  - `bit_packed=True` for frame, tableau and DEM sampling at every dimension; the ValueError for d ≠ 2 must match.
  - `sample_measurements(method="tableau")` with and without exposed `circuit.operations`, then `measurement_results` and `stabilizer_tableau`.
- **mutate:** q ∈ {2, 3, 5, 65537}. `add_gate`, in-place instruction edits (qudit_index, gate_id, params), list edits (append, insert, del), pickled Programs and circuits, `copy.copy` and `copy.deepcopy`. After each edit, the old Program must equal a fresh Program of the edited circuit (`fresh=1`).
- **boundary:** q ∈ {2, 3, 5, 65537}.
  - empty circuit; 1, 64, 65, 127 and 128 qudits;
  - op and noise counts around the native chunk limits 128, 256 and 4096;
  - shots 0, 1, 63, 64 and 65;
  - odd measurement counts; detectors reaching back several rounds.
- **invalid:** q2, q3 and q65537.
  - Negative, huge, bool and float shots and chunk sizes; wrong dtypes; non-contiguous, readonly and 2-D arrays; bad methods, postselect masks and `add_gates` targets.
  - A valid warm-up call first compiles the fallback's kernels. See B1 for why the fallback's error depends on that.
- **threads:** q ∈ {2, 3, 5, 65537}. 4 threads share one Program and run 12 operations each: sampling, iterators, result reads and `add_gate`. A serial seeded check against a fresh Program follows.

| config | cases s1 / s2 | mutate s1 / s2 | boundary | invalid s1 / s2 | threads s1 / s2 | diff vs pure | reports |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fortify (fixed) | 3618 / 3622 | 2985 / 3111 | 3984 | 521 / 521 | 160 / 160 | **0** | n/a |
| asan avx2 (unfixed) | same | same | same | 569 / 569 | 160 / 160 | invalid only: 48 records per seed (B1) | 0 |
| asan scalar (unfixed) | same | same | same | 569 / 569 | 160 / 160 | invalid only: 48 records per seed (B1) | 0 |
| asan sse2 (unfixed) | same | same | same | only with the pre-fix harness (`fuzz/old-invalid`) | only with the pre-fix harness (`fuzz/old-threads`) | 0 in cases, mutate and boundary | 0 |
| tsan (unfixed) | same | same | same | 569 / 569 | 160 / 160 | invalid only: 48 records per seed (B1) | 0 |
| asan avx2 / scalar (fixed) | 3618 (s1) | – | 3984 | 521 / 521 | 160 (s1) | **0** | 0 |

Notes on the table:
- Line counts are output lines. Mismatched cases would show up as differing lines.
- **The 48 differing records per seed on the unfixed builds:**
  - All are huge shot counts: `2**63`, `2**64`, `np.uint64(2**63)` and `np.uint64(2**64-1)`, each passed to det, meas, iter and iter-meas, 24 times per value.
  - In every one of them the `rng=` digest is equal. Only the exception differs.
  - Records are counted after joining the multi-line nanobind TypeError; the 144 diff lines are those records.
- **asan sse2 invalid/threads:** these ran only in the first fuzz round, before the harness fixes in `7bf85cb`; those outputs are archived in `fuzz/old-*`. In that round invalid mode differed only on huge-shot lines (B1), and threads mode was vacuous (see the next note).
- **The threads mode before `7bf85cb` tested nothing.** It called `.shape` on tuples (`sample_detectors` returns `(det, obs)`, and `iter_detectors` yields tuples), and one `try` wrapped all of a thread's operations, so the first exception ended the thread silently. Each thread now runs 12 operations, each in its own `try`, and reports its errors. All threads rows above are from the fixed harness.
- **Totals:** 73,750 lines in the current matrix (pure, fortify, tsan and the fixed asan avx2/scalar), plus 54,876 on the unfixed ASan builds and 3,546 archived, so about 132,000 lines.
- **No `fresh=0` anywhere.**
- **numpy_out's 32 KiB split is reached on both sides.** Measured by wrapping the fuzz's `digest`:
  - `cases 400 1` returns 27,471 arrays: 27,028 at or below 32 KiB, 443 above (up to 143,448 B), 3,306 empty;
  - `boundary` returns 8,946 arrays: 84 above 32 KiB, 1,930 empty.

## FORTIFY_RESULTS

- **Suite:** `suite.sh fortify 6` on the fixed `9bc8cda` build (uninstrumented -O3, `_FORTIFY_SOURCE=3`, `_GLIBCXX_ASSERTIONS`).
  - Result: **112 files, 7142 passed, 6 skipped, 0 failed.** The only non-zero exit is the script-only `test_dem_sampler.py` (rc=5).
  - The counts match the ASan run: 7135 + 4 failures + the 3 B1 tests added since that run started.
  - `grep -E "buffer overflow detected|stack smashing|Assertion .* failed|Aborted|core dumped"` over all 112 logs found **0** matches.
  - It confirms H1, H2 and H6: the RSS, RLIMIT_AS and wall-clock tests all pass without a sanitizer (33, 9 and 112 passed).
  - `test_tomography` took 10.0 min.
- **Fuzz:** the full matrix (cases, mutate, boundary, invalid and threads, two seeds each) is identical to pure, invalid mode included (table above).
- **What FORTIFY actually checks in this `.so`:**
  - `nm -D` shows **6 `__*_chk` imports**: `__fprintf_chk`, `__memcpy_chk`, `__memset_chk`, `__snprintf_chk`, `__vfprintf_chk`, `__vsnprintf_chk`.
  - Five come from nanobind's sources.
  - The only sdim site is `dem_walk.cpp` `vl_service<...>`: a `__memcpy_chk` into a fixed `VGroup` array, in 23 instantiations.
  - Everything else writes into `new[]`, vector or NumPy buffers, whose sizes GCC does not know, so FORTIFY adds nothing there. ASan is the effective overflow check.
  - **Correction to round 1:** `RESULTS-b10.md` finding F2 says "0 `__*_chk` imports". That was wrong. The b10 FORTIFY `.so` also has these 6; I miscounted then.
- **Stack protector:**
  - The fortify build asks for `-fstack-protector-strong`, but nanobind's `nanobind_add_module` appends `-fno-stack-protector` (`nanobind-config.cmake:343`, nanobind 3.1.0), and the last flag wins.
  - The `.so` therefore imports no `__stack_chk_fail` (round-1 F1, unchanged).
  - The PROTECT_STACK measurement is in its own section below.

## Findings and triage

| id | where | report | verdict |
| --- | --- | --- | --- |
| **B1** | `native/src/frame_packed.cpp` `init_sampled_noise` (b11, from `a8da0e5`) | Native argument conversion raised `TypeError` for `shots` ≥ 2**63. The fallback raises different errors in fresh and warmed processes. | **Real bug, LOW (error semantics only). Fixed in `99fe553`.** Details below. |
| H1 | `test_dem_postselect.py::test_peak_memory_stays_at_one_call_of_rows` | peak RSS over 1.15× under ASan/TSan | Harness (shadow memory and redzones). Passes on FORTIFY (33 passed). Same as round 1. |
| H2 | shepherd `test_benchmarks.py` (2 tests) | `ERROR: Failed to mmap` under `RLIMIT_AS` | Harness. Passes on FORTIFY (9 passed). Same as round 1. |
| H3 | `test_native.py::test_native_gives_the_bytes_of_numba_for_every_isa` (11) | `assert 'scalar' == 'avx2'` | Harness: it fails only when the ISA is forced. Same as round 1. |
| H4 | `test_dem_sampler.py` | rc=5 | Harness: a script with no tests. |
| H5 | `benchmarks/sanitize/run.sh` (the audit's own harness) | The "4 numba threads" jobs ran with 1 thread. | **Harness bug, fixed in `d36269d`, affected jobs re-run.** Details below. |
| H6 | `test_law_oracle.py::test_expression_cost_does_not_grow_with_the_record_count` | `assert (271638.665 - 271637.610) < 1.0`: 1.055 s against a 1 s wall-clock limit | Harness: a timing assertion under ASan with 7 parallel workers. The timed call is the test oracle `tests/_law.py` `propagate_fault` (plain Python and NumPy, no sdim import). Passes on FORTIFY (112 passed, 2.6 s for the file). |
| W1 | `native/src/frame_events_q.cpp:1096` | `-Wmissing-field-initializers` | False positive, unchanged since round 1. |
| N1 | `native/src/decode_presolve.cpp` | review | Hardening note, low, unchanged since round 1: it trusts table contents from shepherd's own builder; not reachable from the public API. |

### B1: overflow error for shots ≥ 2**63

- **Mechanism:**
  - Since b11, every frame sampler with nonzero shots seeds its noise through `sdim/program.py` `_seed_sampled_noise` (around line 645), which calls native `init_sampled_noise`.
  - The binding took `int64_t shots`, so nanobind rejected out-of-range Python ints with its overload-resolution `TypeError`.
  - b10 and the fallback reach numba's compiled kernel, whose int64 argument conversion raises `OverflowError`.
  - The seed is drawn with `np.random.randint` before the call, so the RNG state is equal on both paths. Only the exception differs.
- **Why the obvious fix was wrong:**
  - The fallback's exception depends on process history. Before numba has compiled the int64 specialisation of the kernels, a huge `shots` gives one of three errors, depending on the API:
    - `ValueError: Maximum allowed dimension exceeded` from `np.empty`;
    - a numba `TypingError`;
    - `OverflowError: Python int too large to convert to C long`.
  - Once any valid call has compiled the kernels, every API raises `OverflowError: int too big to convert`.
  - My first fix, `f5c1d7c`, let the native call decline (return None) so the fallback raised. Its test passed only because earlier tests in the same file had warmed the kernels; in isolation it failed.
  - `iter_detectors`/`iter_measurements` also reached the native `run()`/`draw()` bindings, which still raised the TypeError.
- **Interim fix, `9bc8cda` (warm calls only):**
  - `init_sampled_noise` took `nb::handle shots_obj` and read it with `PyLong_AsLongLongAndOverflow` (`frame_packed.cpp:1462-1467` at that revision).
  - For any integer outside int64 (Python int, or NumPy int through `__index__`), it raises exactly the `OverflowError: int too big to convert` that `PyLong_AsLongLong` raises. That is the warm kernel's message, and nothing is changed.
  - Non-integers and negative values are still declined to the Python path. Negative shots never get there anyway: Program raises `ValueError: Cannot sample a negative number of shots` first.
  - The hot path is unchanged. This is one conversion per sampler construction, not per shot.
- **Tests** (`tests/test_frame_packed.py`):
  - `test_native_noise_seeding_matches_the_numba_kernel` (line 446) now checks two sets:
    - the raise set {2**63, 2**64, -(2**63)-1, np.uint64(2**63)} raises `OverflowError` matching `^int too big to convert$`, with the arrays and the generator unchanged;
    - the decline set {-1, 10.0, "10"} is declined.
  - `test_shot_counts_beyond_int64_raise_as_without_the_extension[2**63, 2**64, np.uint64(2**63)]` (line 508):
    - it records the native outcome first, for det, meas, iter and iter-meas;
    - then it warms the fallback with valid calls and compares exception type, message and RNG digest;
    - under `NUMBA_DISABLE_JIT=1` it compares the type only, because the interpreted fallback says `Python int too large to convert to C long`.
- **Validation:**
  - Without the fix: the new tests give 4 failed.
  - With the fix: 4 passed natively, 4 passed under `NUMBA_DISABLE_JIT=1`, skipped with `SDIM_NO_NATIVE=1`. The whole `test_frame_packed.py` gives 132 passed, under FORTIFY and under ASan.
  - Fuzz invalid mode, fixed builds (fortify, asan avx2, asan scalar): 0 differences from pure. Unfixed builds: 48 records per seed, all huge shots.
- **Severity:**
  - LOW. Error type and message only; no wrong result, no RNG change, no memory error.
  - It is reachable only with shot counts ≥ 2**63, which cannot be sampled anyway.
  - It is a b11 regression against b10 and the fallback.
- **Integration:** take `99fe553` (B4-3, below), which contains `9bc8cda`; neither `f5c1d7c` nor `9bc8cda` alone.
- **Residual, measured 21:20 PST:** `9bc8cda` matches the *warm* fallback, not a fresh process's.
  - Setup: a fresh process per call on the fixed FORTIFY build; 4 APIs × {2**63, 2**64}, native against `SDIM_NO_NATIVE=1`.
  - Native always raises `OverflowError: int too big to convert`.
  - The cold fallback raises one of:
    - `ValueError: Maximum allowed dimension exceeded` (det and meas at 2**63);
    - a numba `TypingError` (every API at 2**64, iter-meas at 2**63);
    - `OverflowError: Python int too large to convert to C long` (iter at 2**63).
  - The generators are consumed the same either way: in all 8 cold pairs the digest of both generators after the error is equal. The tests compare against the warmed fallback, so they do not depend on order: each of the four tests passes alone in a fresh process, natively and under `NUMBA_DISABLE_JIT=1`.
- **B7, the coordinator's finding on b12a:**
  - b12a carries `ba75759`, so it has `f5c1d7c`'s test, which fails when run alone. `9bc8cda`'s tests do not.
  - Always declining the call fixed cold behavior but broke warm parity: ordinary native calls do not compile numba's signed seeding kernel. The direct seeding test also requires an overflow error without modifying the buffers.
- **Final fix, `99fe553` (B4-3), supersedes the interim fix and tests above:**
  - Until the extension has seeded noise once in the process (`sdim/program.py:648`), `Program._array_sampler` (`sdim/program.py:4985` on b12a) runs a count ≥ 2**63 without the extension in the calling thread only (`sdim/_backend.py:68`), including lazy chunks (`sdim/program.py:3374`). The fallback determines the exception in a fresh process.
  - After the first native seed, `init_sampled_noise` uses `PyLong_AsLongLong` (`native/src/frame_packed.cpp:1462`) to raise the warm kernel's `OverflowError: int too big to convert` before writing any buffers. The same call history gives the same exception and generator states with and without the extension.
  - With `NUMBA_DISABLE_JIT=1` the flag stays false. `operator.index` reads a custom count once. The override exits on exceptions and does not span iterator yields.

### B1/B7 final validation (login29)

`99fe553` is the small, targeted product change selected for b12. The b12a merge (`9e22103` into `wp7-sanitize`) leaves that correction intact. `bf6d36e` pins the cold exception **class paths** only. The differential assertion still compares the full installed-library messages and both complete RNG states, so a library wording change on both paths is not itself a failure.

Fresh processes used the installed wheel (`python -P`), with its backend and package path asserted, and the same wheel with `SDIM_NO_NATIVE=1`. `_beyond_int64_outcomes` in `tests/test_frame_packed.py` ran each cold combination separately, then ran the same 12 calls per warm and mixed history. Seed 3 for each generator before each call; compare the SHA-256 of `pickle.dumps((random.getstate(), np.random.get_state()))`. Only function addresses in numba's multiline dispatcher reprs were normalized: they differed even between two fallback processes.

| Frame API | Cold `2**63` and `np.uint64(2**63)` | Cold `2**64` |
| --- | --- | --- |
| `sample_detectors`, `sample_measurements` | `ValueError: Maximum allowed dimension exceeded` | numba `TypingError` |
| `iter_detectors` | `OverflowError: Python int too large to convert to C long` | numba `TypingError` |
| `iter_measurements` | numba `TypingError` | numba `TypingError` |

- Before: `9bc8cda` mismatched all 8 cold Python-int pairs. After: **12/12 cold, 12/12 warm, 12/12 mixed** matched exceptions and RNG digests. Warm means each backend saw only its own ordinary calls; mixed means fallback calls before ordinary backend calls. Both warm histories gave `OverflowError: int too big to convert`. All 36 pairs had digest `765c3c7e049a57aee76bf1706fc56b631f7febc10c22a2daecfc937dfcc2ba48`.
- b11 + `99fe553`, fresh `build.sh asan`, `tsan` and `fortify` installs: 519 passed under ASan+UBSan and 519 under FORTIFY (frame packed/cache/cache threads/sampler, program, native and first-call). TSan `ONLY="sdim_test_frame_packed|sdim_test_frame_cache_threads|stress_shared_.*|stress_perthread_.*" P=2`: 152 passed and 1,920 checks, 0 mismatches/errors. `SDIM_NATIVE_ISA=avx2 JOBS="invalid:0:1 threads:200:1" P=3 benchmarks/sanitize/fuzz_b11.sh pure fortify asan asan-sse2 asan-scalar tsan`: 521 invalid and 160 four-thread lines per configuration, no differences, worker errors or sanitizer reports. This extends the earlier TSan and SSE2 coverage.
- Final b12a merge, separate native and pure wheels, `python -P -m pytest -q -p no:cacheprovider -p no:randomly --import-mode=append tests/test_frame_packed.py`: `-k beyond_int64` **14 passed per wheel**; each of the 14 node IDs also passed alone in its own pytest invocation per wheel. Whole file in normal and reversed collection order: **145 passed native; 143 passed, 2 native-only skips pure**, each order. Reverse used `pytest_collection_modifyitems` with `items.reverse()`. Focused `NUMBA_DISABLE_JIT=1`: 17 native passed, 16 pure passed and 1 skipped.
- Related merged suites (frame cache, cache threads, arrays, sampler, events, values, program and native first call): 561 passed native; 433 passed, 128 skipped pure. Both `STRESS_SHARED=0` and `1` with `stress_cache.py 40 1234` gave 320 checks each, 0 mismatches/errors. `fuzz_b11.py invalid 0 1` matched across native, pure and the original b11 fallback (521 lines).
- On both b11 + `99fe553` and the b12a merge, `python -P benchmarks/fingerprints.py --check --all-modes` gave `modes: 4, failed: none`: AVX2 and numba 1,726 equal each, scalar and SSE2 994 equal each. After the clean run and `python -m compileall -q <site-packages> benchmarks`, `XLIBM_MODE=<1 or 2> LD_PRELOAD=<libperturb.so> python -P benchmarks/fingerprints.py --check --quiet` gave 1,726 equal per mode on each build. No changed, missing or new keys.
- Portability scope: CPython 3.12.12, NumPy 2.5.5 and numba 0.68.1 here. The other Python versions and dependency floors were not run in this audit.

### H5: "4-thread" sanitizer jobs ran single-threaded

- **Bug:**
  - `tsan_jobs.sh` passed `NUMBA_NUM_THREADS=$nt` to `run.sh`, but `run.sh` then exported `NUMBA_NUM_THREADS=1`, which won.
  - Round 1's ASan "nt4" item was launched the same way.
  - Checked: `NUMBA_NUM_THREADS=4 run.sh fortify python -c ...` printed `1 1 1` (environment, numba config, `get_num_threads()`).
  - The b10 report's claims that `NUMBA_NUM_THREADS=4` made `dem._thread_count()` return 4 (items 3 and 6) are therefore wrong.
- **Fix, `d36269d`:**
  - `run.sh` takes `SAN_NUMBA_THREADS` (default 1; a stray caller `NUMBA_NUM_THREADS` is still ignored), and `tsan_jobs.sh` passes it.
  - `tsan_jobs.sh` also gets `ONLY=` and `LOG_TAG=`, so subsets can re-run without clearing the main logs.
  - Checked: `SAN_NUMBA_THREADS=4` gives `4 4`; without it, and with a caller's `NUMBA_NUM_THREADS=4`, it gives `1 1`.
- **Coverage that was actually lost:**
  - The tests force threads themselves, by monkeypatching `_thread_count` or starting `threading.Thread`.
  - I counted the `_run_tasks` calls that really used more than one thread, with a wrapper around `sdim.dem._run_tasks` on the uninstrumented build. Multi-thread calls (maximum threads):

    | file | nt=1 | nt=4 |
    | --- | --- | --- |
    | `test_dem_fast_paths` | 127 (16) | 136 |
    | `test_dem_sampler_compiled` | 225 (15) | 314 |
    | `test_dem_postselect` | 4 | 10 |
    | `test_dem_bit_packed` | **0** | **6** |
    | `test_frame_sampler`, `test_program` | 0 | 0 (they never reach `_run_tasks`) |

  - So the threaded native DEM paths ran under TSan and ASan in both rounds anyway. Only the default-threaded `bit_packed` DEM path was missed.
  - It is now covered: TSan nt4 re-run and ASan nt4 set, 0 reports.
  - Shepherd's thread tests start 4 Python threads explicitly, so the round-1 claim that `decode_presolve` ran under TSan with 4 threads stands.

## Coverage of the new native code

| new in b11 | bindings and Python callers | reached by (under ASan+UBSan and TSan) |
| --- | --- | --- |
| `frame_packed.cpp` (compact op list, ApplyOps, gate-records kernel, `init_sampled_noise`) | the frame samplers of `program.py` | `test_frame_packed` (132), `test_frame_sampler`, `test_frame_cache*`, fuzz cases/mutate/boundary/threads (bit_packed and int outputs, 64/65/127/128 qudits, op counts around 128, 256 and 4096) |
| `tableau_run.cpp` | `tableau_run`, `tableau_run_reference`, `fill_results` (`program.py`) | `test_tableau_runner` (269), `test_tableau_*`, fuzz `sample_measurements(method="tableau")` with and without exposed operations |
| `store_checks.cpp` | `relative_records_needed`, `list_records_in_range`, `store_detector_exprs` (`program.py`, detector stores) | every detector-sampling test, `test_native_first_call` (129), `test_program*`, fuzz first call vs cached, mutate, boundary (detectors reaching back several rounds) |
| `frame_prep.cpp` | `prepare_frame` (`program.py`), `sample_layout` (`dem.py`), `runner_codes` (`tableau/tableau_runner.py`) | `test_native_first_call`, `test_native_compile` (76), DEM tests, `test_tableau_runner`, the whole fuzz |
| `decode_presolve.cpp` | `decode_presolve` (shepherd) | shepherd `test_pymatching_batch` (176, 4 threads) and `test_pymatching_lift` |
| `numpy_out.hpp` | every native array return | both sides of the 32 KiB split measured (see the fuzz notes) |
| `cpu.cpp` dispatch | ISA selection | forced `SDIM_NATIVE_ISA=scalar/sse2` suites and fingerprints, plus the default avx2 |
| `circuit_append.cpp` watchers | `append_known`, `circuit_append_configure` (`circuit.py`, every `add_gate`) | all circuit construction; `test_circuit_bulk` (395); fuzz mutate (in-place edits, list edits, pickle and copy) and threads (`add_gate` racing sampling) |

## PROTECT_STACK measurement (optional item 4, not enabled in product code)

**Answer: no measurable cost.** On the native hot paths, `-fstack-protector-strong` (with nanobind's `PROTECT_STACK`) is within ±1% of the shipped build. This is inside the run-to-run noise. The product code is unchanged; this is data for the user's decision.

**What `PROTECT_STACK` does, and why it is not enough by itself.**
- nanobind 3.1.0's `nanobind_add_module` disables the stack protector in optimized builds (`nanobind_disable_stack_protector`, `nanobind-config.cmake:336-345`). It passes `-fno-stack-protector` with GCC and clang (line 343) and `/GS-` with MSVC (line 341). The base build's compile commands contain `-fno-stack-protector` 36 times.
- The `PROTECT_STACK` keyword skips that call and links nanobind's `-ps` static library (`nanobind-config.cmake:537-538`, `603-608`). With GCC and clang it does not turn the protector on; with MSVC it does, because `/GS` is MSVC's default.
- The GCC 14.3 used here has the stack protector off by default. With `PROTECT_STACK` alone, the `.so` is byte-identical to the shipped one: no protection and no cost.
- So a real product change would need `PROTECT_STACK` **and** `-fstack-protector-strong` (or a toolchain that enables it by default; Ubuntu's GCC does). I did not check the default of the manylinux images that build the released wheels.
- The variant measured here has both.

**The two wheels.** Both are built from `d36269d` (native code equal to `9bc8cda`) by `benchmarks/sanitize/protect_stack_build.sh d36269d OUT`. A rebuild with that script gave `.so` files byte-identical to the measured ones.

| build | flags | wheel sha256 | `_native` .so | `__stack_chk_fail` |
|---|---|---|---|---|
| base | shipped (Release, nanobind's `-fno-stack-protector`) | `d3a5e487f688d08bc5bdbe3f31e19beb55c5e8892dfb504e8e8e3cce55ea9400` | 2,984,000 B | 0 imports, 0 call sites |
| ps | `PROTECT_STACK` + `CXXFLAGS=-fstack-protector-strong` | `855750a1cc562f1f6fa69f116ac2ad495dfce02b6baeef2afda3e57ca1faaf29` | 3,045,472 B (+2.1%) | 1 import, 1,762 call sites |

**Method.**
- Compute node nid004964 (job 63198523, AMD EPYC 7763), with node-local venvs holding the same pinned requirements.
- `protect_stack_ab.sh` held `flock /tmp/sdim-bench.lock` once around the whole measurement loop, from 21:10:46 to 21:11:46 PST. Per-run locking had stalled behind other sessions' long benchmark batches, and one hold keeps every pair under the same conditions.
- 9 rounds; the order alternates base/ps and ps/base. Each run is a fresh process under `taskset -c 2`, single-threaded (`NUMBA_NUM_THREADS=1`, `OMP_NUM_THREADS=1`), with `SDIM_REQUIRE_NATIVE=1`.
- In each process, each workload's time is the minimum of 7 timed calls after one warm-up call (`protect_stack_ab.py`). One untimed warm-up process per variant ran first.
- Workloads: frame sampling with `sample_detectors` on surface codes; the DEM sampler; the tableau path; and 2,000 one-shot calls, which measure per-call overhead through nanobind's bindings.
- Raw data: `benchmarks/sanitize/RESULTS-b11-protect-stack.jsonl` (18 rows; also `reports/sanitize-b11-ps-ab.jsonl`).

| workload | base ms | ps ms | ps/base (of medians) | per-round ps/base: median, min to max | rounds ps faster | base CV |
|---|---|---|---|---|---|---|
| frame q2 L11, 65,536 shots, `dtype="auto"` | 38.387 | 38.411 | 1.001 | 1.001, 0.978 to 1.029 | 4/9 | 0.99% |
| frame q2 L11, 65,536 shots, `bit_packed=True` | 28.143 | 28.134 | 1.000 | 0.996, 0.985 to 1.013 | 5/9 | 0.49% |
| frame q3 L7, 32,768 shots | 22.909 | 23.118 | 1.009 | 1.009, 0.988 to 1.040 | 3/9 | 0.43% |
| frame q5 L5, 16,384 shots | 3.107 | 3.089 | 0.994 | 1.000, 0.976 to 1.010 | 5/9 | 0.63% |
| DEM q3 L7, 100,000 shots | 52.664 | 52.663 | 1.000 | 0.995, 0.980 to 1.019 | 6/9 | 1.30% |
| tableau q3 L3, 64 shots | 76.301 | 76.804 | 1.007 | 1.006, 0.985 to 1.026 | 3/9 | 0.91% |
| 2,000 calls of `sample_detectors(1)` | 117.140 | 117.249 | 1.001 | 0.996, 0.989 to 1.020 | 6/9 | 1.37% |

Reading the table:
- Every median ratio is between 0.994 and 1.009.
- Single rounds swing by 1-4% either way.
- ps is faster in 3 to 6 of the 9 rounds for every workload.
- The largest median, +0.9% on frame q3 (ps faster in 3/9), is not distinguishable from noise: a sign test gives p ≈ 0.5.
- Any cost is therefore below about 1% on these paths.

**What the decision rests on.**
- **For:** defence in depth against stack-buffer overruns in about 16k lines of native code with raw buffers.
- **Against:** a 2.1% larger extension (measured with GCC), plus a build change in `native/CMakeLists.txt`: the keyword, and the flag for GCC and clang. On Windows, the keyword alone brings back MSVC's default `/GS`. That was not built or timed here.
- **Evidence so far:** ASan found no stack overflow in either round.

## Not covered

- **AVX-512 kernels.** Zen 3 has no AVX-512. A run on an AVX-512 Intel host remains open.
- **Other platforms and toolchains.** Windows/MSVC, macOS/clang, ARM64 and musl were not run under sanitizers. Free-threaded CPython 3.13t was not run either; the module does not opt in.
- **Leak detection** (LSan) and **MSan**.
- **The fallbacks.** Numba JIT code and the pure fallbacks are not instrumented.
- The complete 35-job TSan sweep ran on the original b11 build. The corrected build ran the targeted TSan tests, stress and fuzz above, not a second full sweep.
- **N1.** The `decode_presolve` table contents are trusted (round-1 note); they were not fuzzed.

## Re-running on b12

As for b10, with `SAN_DIR` per round:

```
export SAN_DIR=/tmp/sdim-sanitize-b12 SAN_REQ=<pinned requirements> SAN_PYTHON=<python3.12>
for v in asan tsan fortify warn; do JOBS=8 benchmarks/sanitize/build.sh $v; done
benchmarks/sanitize/suite.sh asan 7 ; benchmarks/sanitize/suite.sh fortify 6
for isa in scalar sse2; do SDIM_NATIVE_ISA=$isa LOG_TAG=asan-$isa FILES="<49 files>" benchmarks/sanitize/suite.sh asan 4; done
for isa in scalar sse2 avx2; do SDIM_NATIVE_ISA=$isa benchmarks/sanitize/run.sh asan python -P benchmarks/fingerprints.py --check --quiet --q 2 3 5 65537 1000003 2147483629; done
SAN_NUMBA_THREADS=4 LOG_TAG=asan-nt4 FILES="<nt4 files>" benchmarks/sanitize/suite.sh asan 2
P=6 benchmarks/sanitize/tsan_jobs.sh
P=6 JOBS="cases:400:1 cases:400:2 mutate:150:1 mutate:150:2 boundary:0:1 invalid:0:1 invalid:0:2 threads:200:1 threads:200:2" benchmarks/sanitize/fuzz_b11.sh pure fortify asan asan-scalar asan-sse2 tsan
```

The round-2 scratch directory `/tmp/sdim-sanitize-b11` on login29 is kept for the b12 comparison. It is outside `$HOME`.

## Push log

- `wp7-sanitize` `ee0999c`: merge of wp7-merge-b11 c05a317 (the round-2 target).
- `wp7-sanitize` `f5c1d7c`: first B1 fix, declining huge shots. Superseded by `9bc8cda`.
- `wp7-sanitize` `ba75759`: `fuzz_b11.py` (b11 differential fuzz) and the new-surface TSan jobs.
- `wp7-sanitize` `9bc8cda`: **B1 fix**. Native `init_sampled_noise` raises the compiled kernel's `OverflowError` for shots outside int64; regression tests in `test_frame_packed.py`. Superseded by `99fe553`.
- `wp7-sanitize` `7bf85cb`: fuzz harness fixes (threads mode, invalid-mode warm-up, `np.uint64` huge values), `fuzz_b11.sh`, and `suite.sh` `FILES`/`LOG_TAG`.
- `wp7-sanitize` `d36269d`: H5 fix (`SAN_NUMBA_THREADS`), `tsan_jobs.sh` `ONLY`/`LOG_TAG`, README.
- `wp7-sanitize` `7e5f0ca`: stack-protector A/B tools (`protect_stack_build.sh`, `protect_stack_ab.sh`/`.py`) and README; results in the PROTECT_STACK section.
- `wp7-sanitize` `ef320ba`: b11 audit report and timing data.
- `wp7-sanitize` `99fe553`: B7/B4-3, shot counts ≥ 2**63 as without the extension until it seeded; order-independent fresh-process tests.
- `wp7-sanitize` `2b320b5`: merge of `wp7-merge-b12a` (`9e22103`); no code change to B4-3.
- `wp7-sanitize` `078bb6a`: identify `99fe553` as the integrated correction.
- `wp7-sanitize` `7cd77b6`, `bf6d36e`, `7bea9c9`: identical parallel b12a merge, portable class expectations, reconciliation with the pushed report. No additional product changes.
