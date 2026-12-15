# SDIM WP7 release-readiness checklist (living document)

Maintained by the coordinating Copilot session for the WP7 integration. "Session" below means one of the parallel
Copilot agent sessions that did the work; their reports hold the evidence (see `reports/`). Updated: 2026-12-15
04:55 UTC. Nothing here is a release approval: publishing, tagging, merging to `main`/`test` and PyPI upload are
the owner's decisions.

Status: PASS = evidence in hand for the current integration head; PEND = not yet run on the candidate;
OPEN = known defect or gap; N/A-HERE = cannot be proven on this machine (needs other hardware or CI).

## Candidate

| Item | Value |
|---|---|
| Integration head | **b12a = `9e22103`** on `test-wp7-native-integration` and `wp7-merge-b12a` (regular sweep clean, AVX-512 sweep with emulation artifacts only; pushed fast-forward 2026-12-15 ~05:16 UTC); previous heads b11 `c05a317`, b10 `cdb535b`, b9 `b7c4433`, b8 `6554ea0` |
| b11 contents | b10 + tableau `e125dc8` (finding-2 fix, array API) + fused `7e82e4b` + decode presolve `4bb988b` + frame `2121eb7` + windows `ee166f3` + arm64 `7294402` + macOS `64c02e3` + bench `5f8ad1e` (36 commits, merge conflicts only in `sdim/program.py` `_FrameCache.matches` and `CHANGELOG.md`) |
| b11 wheels (validation only, linux_x86_64 cp312) | native `a2b36b7aea38eed3c00c20c4dd6b6aee8b6e757ffa5f3e71e2bac8449aba1bf1`, pure `08c41c74dbb5613a84548fbe5480d7c9432e8561b9af63f26eaaee87baa46f97`, repo tarball `c6b9f6bf462c96468fd5daf2aa21c9f605776977470b7d0c7c8f23ce8220ed44` |
| b12a contents | b11 + tableau `eee2be1`, decode `c2dbee2`, fused `b7c001d`, audit `194ec1d`, sanitize `ba75759`, arm64 `5e38218`, windows `10cc0cb` (MSVC fix `a990ad0`), macOS `ca8d938`, frame `35eedf8`, pyver `d03a1bc`. Conflicts: `CHANGELOG.md` only (fused, frame, pyver; resolved by hand). Built in 1 minute, 0 warnings. b12a wheels (validation only): native `a7e641890ec9765941da63c932b1d7fed2654a3965b323ab5a8fc47b90a0d3da`, pure `f9db472ed3b9408e0d2fe2982a2f4365111681e83f95ba9021bfce36dd60da85`, repo tarball `551f6e82919e4526ba7cc522e0c01250def4a300320e8e2e77ef70370799313d`. Canary `t12` (the same merge without the Windows commits) was swept first, to find semantic conflicts early: 292/292 jobs, only the 2 expected rc=5 (`test_dem_sampler`, no tests), 0 fingerprint, stress, shared-stress or race result lines differ from b11 (50/50 equal incl. `XLIBM_MODE`), native 7,153 and numba 6,788 tests passed, 0 failed, 3 intentional strict xfails (audit A2 record). Merge-conflict lesson: a keep-both resolution of a CHANGELOG hunk once left a duplicated line; every hunk is read by hand. **b12a regular sweep (installed wheels, 292/292 jobs, 2026-12-14 20:37 to 20:48 PST): 0 fingerprint, stress, shared-stress or race result lines differ from b11 (50/50 equal incl. `XLIBM_MODE`); native 7,154 and numba 6,789 tests passed, 0 failed, 3 intentional strict xfails; only the 2 expected rc=5.** **b12a AVX-512 sweep (Intel SDE `-skx`, 206/206 jobs): 7/7 avx512 fingerprint jobs 0 changed (244 or 262 equal); 7,141 passed, 13 failed in 10 jobs, all explained: 11 wall-clock assertions (emulation is 10-15x slower, and the node also ran the aarch64 emulation; an interleaved native A/B of the slowest-looking file, `test_dem_table_lines.py`, gave b11 1.78/1.81/1.85 s vs b12a 1.77/1.80/1.75 s), `test_huge_exponents_reduce_by_fermat` (its subprocess exits 127 under Pin, as in b11), and the order-dependent test of gate B7** |
| Next candidate | b12 (cut 2026-12-14 23:00 PST) = b11 + newest tableau, fused, frame, decode, decode-tables, startup, dem-speed, wp7-pyver (F1, F2, F3, F5), wp7-audit fixes (B2-1 and the test replacements), xplat follow-ups; notation regenerated last on the final head |
| b10 wheels (validation only) | native `cf140c40ec20afbd0108cbb789179830d22dd8c376435f7cd9a5f44fa3bb95aa`, pure `66c1387cbeb911448c322a39f6cea9a876ad1585a0a26a490f3550b17dca1a4a`, repo tarball `1b7e51ef23b8ff2e938784673811ae39b6e8288005beb0d526e65a6c7c9f995f` |
| b9 wheels (validation only) | native cp312 `0e3ffd7b...fae`, pure `9ec6d188...d19` (zip timestamps differ from a reproducible rebuild; every file byte is equal) |
| Reproducible rebuild of b9 | native `1b4488ea0edfa3013c292134d00fb2528ce1f7604a7b819320fd40d75aebd103`, pure `b664cbe238ce69e66843856b25446435ab1c6a51c0076ad996655c2adaa143eb` (SOURCE_DATE_EPOCH = commit time) |

## Gates

### A. Process hygiene
| # | Gate | Status | Evidence |
|---|---|---|---|
| A1 | Every commit and merge subject has `[skip ci]`; authored as Sohan100; Copilot trailer | PASS (b12a: 50 commits) | checked for every commit of each push range (subject, author, trailer) before the push |
| A2 | `main` and `test` never modified; no force push; no release or PyPI upload | PASS | every push was a fast-forward, ancestry checked first; see "Push log" at the end |
| A3 | No GitHub Actions run triggered by us | PASS (checked 2026-12-14 21:17 PST against the Actions API, after the b12a push) | the newest push-triggered runs are from Dec 14 02:49 UTC and ended `action_required` (never executed); the pushes of b9, b10 and b11 (all `[skip ci]`) created no run; the only newer run is the repository's own scheduled `tests` run on `main` (Dec 15 01:28 UTC, success) |

### B. Linux x86_64 correctness (installed wheels, not the checkout)
| # | Gate | Status | Evidence |
|---|---|---|---|
| B1 | All SDIM and Shepherd tests, native and `SDIM_NO_NATIVE=1` | PASS (b12a) | b12a (installed wheels): 13,943 passed (native 7,154, numba 6,789), 0 failed, 377 skipped, 3 intentional strict xfails (audit A2 record); b11: 13,917 passed (native 7,139, numba 6,778), 0 failed, 373 skipped; 224 test jobs, only `tests/test_dem_sampler.py` reports rc=5 (no tests, same in b8 to b10) |
| B2 | Fingerprints, every testable mode (numba, native scalar, sse2, avx2) x 7 dimensions, plus both `XLIBM_MODE` perturbations | PASS (b12a) | b12a and b11: 50/50 jobs, 0 changed, 0 missing, 0 new (244 or 262 keys equal per job); b12a result lines identical to b11, b11 identical to b10 |
| B3 | Cache stress and decoder race checks | PASS (b12a) | 6/6 stress (320 checks each, mismatches=0 errors=0), 2/2 race (6 passed each) |
| B4 | Shared-Program stress (`STRESS_SHARED=1`) | PASS (b12a) | seeds 1234/7/99, native and numba, 6/6 jobs, 320 checks each, 0 mismatches, 0 errors |
| B5 | Mutation invalidation after in-place circuit changes | PASS (b12a) | mutation cases in `tests/test_frame_cache.py` and the circuit tests; shared mutation under threads is B4 |
| B6 | `sample_measurements(method="tableau")` equals successive `simulate()` calls, including custom tableaux with a copy hook | PASS (b11) | review finding 2 fixed by `9974f97`; `tests/test_tableau_runner.py` (default, custom and declined-copy runners, 1 to 3 shots): both b9 wheels failed 6 of 9 cases, all 9 pass on b11 |
| B7 | Tests pass alone and in any chunk (no hidden dependence on test order) | **OPEN (one test, fix requested for b12)** | The b12a AVX-512 sweep runs files in chunks and found `tests/test_frame_packed.py::test_shot_counts_beyond_int64_raise_as_without_the_extension` (new in sanitize `f5c1d7c`) failing when run alone, natively too, not only under emulation. Cause: a quirk that predates b12a, in numba dispatch state. With the pure wheel, `sample_detectors(2**63)` raises `ValueError('Maximum allowed dimension exceeded')` in a fresh process but `OverflowError('int too big to convert')` after one ordinary call, identically in b11 and b12a, with equal random-state consumption. The test only pins the second outcome. The product change itself is correct: native b12a now raises what the fallback raises in both states (b11's native path raised a divergent `TypeError`). The owner (sanitize) is fixing the test so it checks both states without loosening it |

### C. Cross-platform identity (release gate of the WP7 hand-off, `plans/wp7-status.md` at commit `fa89558`)
| # | Gate | Status | Evidence |
|---|---|---|---|
| C1 | Linux aarch64: fingerprints equal, tests pass | PASS on b9 and b11 by emulation (fingerprints); tests pass except wall-clock assertions under qemu (see the flake-risk note); native hardware N/A-HERE | qemu 11.1.4 (`-cpu neoverse-n2`) in a manylinux_2_28_aarch64 rootfs: every completed fingerprint job (numba, scalar, neon across q = 2, 3, 5, 7, 1000003 and 2147483629, plus pure-numba runs) shows 0 changed; q = 65537 was re-run on the compute node (report `xplat-arm64.md`). Test failures under emulation are timing assertions only (19-27x slowdown; the same tests fail on x86 under qemu). The b11 run, the NEON/scalar and SVE dispatch check and a stress run are with the arm64 session |
| C2 | Windows AMD64: builds with MSVC, fingerprints equal, tests pass | **OPEN: b9, b10 and b11 cannot be built with MSVC** (fixed on `wp7-xplat-windows`, in b12a); Wine evidence only | Wine 11.0, CPython 3.13, llvm-mingw clang: all Linux fingerprints equal in four modes, with and without a perturbed UCRT. CORRECTION to the b9 report: `dem_build.cpp`, `dem_edges.cpp` and `dem_walk.cpp` use `unsigned __int128`, `__builtin_clzll` and `__builtin_prefetch` unguarded (34 sites), which MSVC rejects, and CI's Windows wheel job sets `SDIM_REQUIRE_NATIVE=1`, so it would have failed. `a990ad0` replaces them with portable 64-bit arithmetic (`mul_wide`, carry-checked adds, division-checked bound), `std::countl_zero` and an `SDIM_WALK_PREFETCH` macro (an 11.9M-case old-versus-new comparison of the arithmetic found 0 differences; `--all-modes` fingerprints 1726/1726/994/994 equal), and adds a source-scan test (`tests/test_native.py`); `10cc0cb` adds `benchmarks/xplat/windows/msvc_lint.sh` (MSVC macro emulation) and a smoke probe. `c73fc39` (64-bit epoch counters, an ABA risk on LLP64) is in b11. **22 of the 25 translation units have never been compiled by real MSVC**, Wine is not Windows and llvm-mingw is not MSVC: real proof needs MSVC (a user-authorized one-off CI run, or `msvc-wine`, which needs the user to accept Microsoft's licence) |
| C1b | Wall-clock test margins (CI flake risk on slow or shared runners) | OPEN (risk, not a code defect) | b11 re-run by the arm64 session (merge `5e38218`): 7 or more wall-clock tests fail under qemu (19-33x slower); the same tests fail on x86 under qemu, so it is not an aarch64 problem. Native x86 margins are small, e.g. `test_small_first_calls_do_not_make_the_certified_tables` passes with about 2.8x headroom. Decision for the user: widen the thresholds (that is weakening a test, so it needs a justification) or accept the risk on the first CI run |
| C3 | macOS arm64 and x86_64: build, fingerprints, tests | PARTIAL (no Mac available) | 35 units compile for `aarch64-macos.11.0` and `x86_64-macos.10.15` with zig, link OK, no FMA contraction, clang+libc++ fingerprints equal on Linux, 582 tests pass. Real proof needs CI. NOTE: `64c02e3` makes the macOS cp313 fingerprint check blocking, so the first authorized CI run fails if Apple's libm differs on any new result path |
| C4 | AVX-512 equality (native avx512 vs numba) | PASS under emulation (b10, b11 and b12a); real hardware N/A-HERE | Perlmutter CPUs are AMD Zen 3 without AVX-512, so the sweep ran under Intel SDE 10.17 (`-skx`): b12a 206 jobs and b11 176 jobs, 7/7 avx512 fingerprint jobs 0 changed each time (244 or 262 equal); b11: the same 7 timing and RLIMIT assertions fail as in b10; b12a: see the candidate table (emulation is 10-15x slower; none is a result difference). An SDE instruction-mix run proves the AVX-512 paths executed: 2,346,492 ZMM instructions (AVX512F 1,997,002, DQ 274,815, CD 66,083, BW 8,592) |
| C5 | Remove `--no-fail` from the macOS/Windows cibuildwheel override | PEND | only after C1-C4 are equal; one user-authorized `wheels.yml` run |
| C6 | Dec 11 CI differences (Windows 723, macOS arm64 218 of 1,582 keys) explained and fixed | PEND | fixes merged in b8/b9 (classes A-D); never re-run on CI since |

### D. Performance (WP7.6, WP7.8)
| # | Gate | Status | Evidence |
|---|---|---|---|
| D1 | `benchmarks/compare/run.py --quiet-machine --timeout 600` on an idle node, `benchmarks/COMPARISON.md` updated | PARTIAL (b9 run done and pushed; final-candidate run PEND) | b9 run on nid004963 (EPYC 7763, single thread, 432 jobs, 1,951 rows, no errors or timeouts), pushed as `wp7-bench-wp76` `5f8ad1e`. The final run is on b12 |
| D2 | Every losing benchmark profiled, optimized, rerun | PEND | WP7.8; owner streams (frame, fused, tableau, decode, decode-tables, dem-speed, startup) |
| D3 | Default tableau API and the new array API reported separately; Stim tableau step supplemented | PARTIAL | separate QuickQudits array/default tables in b9 run; sdim `bit_packed=True` rows against Stim and xtim packed are being added |
| D4 | No regression against b9 in paired interleaved A/B runs | PARTIAL | per-stream A/B logs in `stream-*.md`; final paired run on b12 |
| D5 | Remaining losses and limitations written down, no benchmark manipulated | PEND | see Known limitations |

b9 headline (default API, warm, Stim, xtim, QuickQudits as in `benchmarks/COMPARISON.md`): sdim loses 40 of 192 cells against Stim, 75 of 228 against xtim and 0 of 128 against QuickQudits. Against Stim, `frame_compile` is lost in 24 of 24 cells (2.79-10.43x slower), `dem_compile` 9 of 24 (up to 2.14x), `decode` 5 of 24 (up to 1.29x) and `decoder_compile` 2 of 24; build, dem, frame_sample and dem_sample are won everywhere. Against xtim, `frame_sample` and `dem_sample` are won in only 2 of 38 cells each (unpacked uint8 output against bit-packed output; the packed-against-packed comparison is being added). First calls lose by tens of milliseconds (import, numba/NRT start, lazy imports). These are b9 numbers; b11/b12 are faster in several rows (see the stream reports), and the final comparison replaces them.

### E. Notation and documentation (WP7.9)
| # | Gate | Status | Evidence |
|---|---|---|---|
| E1 | Notation change (q for dimension, d for distance) is documentation only; executable AST equivalent | PEND | `tools/check_ast_equiv.py`, `tools/notation_rewrite.py` on `wp7-notation` |
| E2 | CHANGELOG, README, `benchmarks/README.md` current | PEND | |

### F. Packaging
| # | Gate | Status | Evidence |
|---|---|---|---|
| F1 | Native and pure wheels build from a clean `git archive`; SHA256 recorded | PASS (b11) | `dist/b11/SHA256SUMS` (values in the Candidate table) |
| F2 | Rebuild is bit-identical (SOURCE_DATE_EPOCH, pinned build deps) | PASS (b9, b10) | b9: 4 native builds (same directory twice, another directory, pinned constraints) all `1b4488ea...`; 2 pure builds `b664cbe2...`. b10: the cp312 rebuild by the Python-matrix session is byte-identical to `dist/b10` (`cf140c40...`) |
| F3 | manylinux/macOS/Windows wheels from cibuildwheel | PEND | needs one user-authorized CI run after C1-C3 |
| F4 | sdist installs and imports; `twine check` clean | PASS (b10) | sdist (75 entries) builds and imports on cp312, cp311, cp313, cp314 with GCC 14 (284 passed, 2 skipped native; 260 passed, 26 skipped with `SDIM_NO_NATIVE=1`); with the default GCC 7.5 (no C++20) it installs a pure wheel and prints the documented fallback; `twine check --strict` passes for the sdist, the four native wheels and the pure wheel. Report `b10-pymatrix.md` section 4 |
| F5 | Dependabot: 43 open alerts on the default branch (5 critical, 24 high, 14 moderate) | FIX READY (not on `main`) | `pip-audit` of `main`'s `poetry.lock`: 42 advisories, all in pillow 12.3.0 (a transitive dependency through matplotlib; fixed in 13.0.0). Branch `wp7-lock-pillow` (`829a60b`) changes only the pillow block with poetry 2.5.1; `pip-audit` then finds none, and the validation environment already ran pillow 13.0.0 (b9 sweep). GitHub closes the alerts only once the lock reaches `main`: the user's merge |

### H. Native memory safety and races (new gate, added 2026-12-15)
| # | Gate | Status | Evidence |
|---|---|---|---|
| H1 | ASan + UBSan (+ `_GLIBCXX_ASSERTIONS`) run of every test file that reaches native code, and fingerprints at scalar/sse2/avx2 for large q | PASS (b10 + decode presolve); b11 re-run PEND | `sanitize-b10.md`: 0 ASan and 0 UBSan reports over every test file of sdim and shepherd, 7,095 tests passed, the native-heavy files again at scalar and SSE2, threaded files with 4 numba threads, fingerprints at three ISAs, and a 13,200-case native-vs-fallback differential fuzz with 0 differences |
| H2 | TSan on the code that releases the GIL (frame cache threads, shared stress, decoder `-k thread`) | PASS (b10); b11 re-run PEND | 0 TSan reports in 30 jobs (CPython is uninstrumented, so only `sdim/_native` frames count) |
| H3 | `_FORTIFY_SOURCE=3` build and `-Wall -Wextra` review of `native/src` | PASS (b10) | one `-Wextra` warning, a false positive; FORTIFY adds nothing here; nanobind builds with `-fno-stack-protector` (enabling `PROTECT_STACK` is a product decision, cost being measured); `decode_presolve` trusts table contents (private entry point, low severity) |
| H4 | Re-run of H1-H3 on the final candidate (tableau, fused, frame, decode merged), extended to `bit_packed`, tableau with exposed operations, shared Programs and compact-op boundaries | PEND | sanitizer session, `sanitize-b11.md`; not covered anywhere yet: MSVC, macOS, ARM, musl, free-threaded Python, LSan, MSan |

### I. Python versions and dependency floors (new gate, added 2026-12-15)
| # | Gate | Status | Evidence |
|---|---|---|---|
| I1 | Native wheel builds, imports and passes fingerprints on cp311, cp313, cp314 (cibuildwheel builds cp311-cp314; until now only cp312 was ever run) | PASS (b10); b11 PEND | `b10-pymatrix.md`: 0 compiler warnings on each build; fingerprints 50/50 jobs on each interpreter with every line equal to b10's, including both `XLIBM_MODE` perturbations; full sweeps 236/238 jobs rc=0 with the same per-file counts as b10 |
| I2 | Declared minimums work: numpy 1.23.2, numba 0.57, sympy 1.9, cirq-core 1.0 on cp311 (lowest-direct) | NOT CLEAN on b10/b11; fixes on `wp7-pyver` (accepted for b12) | F1: shepherd test bug on NumPy 1.x (`011c16e`, test-only). F2: numba 0.57/0.58 need about 10 minutes and 1.8 GB to compile the frame sampler's event kernels into an empty cache (0.59: 61 s, 380 MB), so `e04e573` raises the floor to `numba>=0.59`. F3: native and Python DEM-sampler cost differ in the last bit on NumPy < 2.3, which fails a test and so CI's floors job (`45c841e`; no sample changes, the cost only picks the thread count). F5: a test dtype assumption fails on NumPy 1.23 (`d03a1bc`, test-only). With those four commits the floors configuration is clean (cp311, 238 + 50 jobs) |
| I3 | Full SDIM and Shepherd tests, native and `SDIM_NO_NATIVE=1`, on each interpreter | PASS (b10) | cp311, cp313, cp314: native 7,077 passed, numba 6,737 passed, 0 failed, identical to cp312; floors on cp312 with numpy 1.26.0 as in I2 |
| I4 | sdist installs (compiles) and imports; `twine check` clean; pure wheel works with and without `SDIM_NO_NATIVE=1` | PASS (b10) | this is F4; a one-command `matrix.sh <candidate>` for b11 and b12 is being written by the same session |

### J. Backward compatibility and test integrity (new gate, added 2026-12-15)
| # | Gate | Status | Evidence |
|---|---|---|---|
| J1 | Every deleted or modified test, golden value, tolerance and timing threshold since `test` (bc3bd5d) is classified: refactor with equal-or-stronger coverage, justified change, or weakening (restored) | PASS on b11 (audit-b11.md): all 10 test items changed since b10 are refactors or stronger, nothing new skipped or relaxed, `benchmarks/fingerprints.json` untouched; replacements on `wp7-audit` `5f80a8a` (mpmath accuracy tests instead of the strict xfail) merge in b12; b12 re-audit PEND | `audit.md` Part A: 34 items, 2 weakenings without data (scaling bound 20 to 35; relaxed thread test) each with a stronger replacement that passes on b10 and bc3bd5d, 1 dropped gc test restored, 2 unexplained de-flakes shown flaky at bc3bd5d too. Two baseline rewrites of `benchmarks/fingerprints.json`: `b1459c8` (721 keys, exact merges) and `0989e45` (422 keys, DEM stream), both justified and listed. Replacements to be applied on `wp7-audit` |
| J2 | Public API surface diff `test`/`main` vs candidate (names, signatures, defaults, exceptions, messages) has no breaking change | PASS (b10) | `benchmarks/compat/api_surface.py`: bc3bd5d to b10 0 breaking, 149 additive (new keyword-only parameters with defaults, new members and modules), 15 re-exports of one compatible change (`Circuit.operations` is a lazy property; 21 behavioural probes equal) |
| J3 | Pickles load both ways; objects behave identically after unpickling | FIX READY (b11 audit: still open in b11, fix `bd6855a` is on `wp7-audit`, in b12a) | 249 objects, 5,812 equal comparisons. One bug found and fixed on `wp7-audit`: a `MatchingDecoder` pickled by bc3bd5d loads in b10 but `resolved_params` and `compile_decoder_for_dem` raise `AttributeError: no attribute 'fast'` (fix `bd6855a`, class default `fast = False`, test `ac32c20` with the real old pickle bytes). Must be in b12 |
| J4 | Differential corpus OLD vs NEW is byte-identical (results, tableaux, `random`/NumPy RNG state), except the documented DEM sampler stream | PASS (b10) | 601 cases, 27,093 keys: 24,368 equal; the rest are the documented DEM and magic stream change (1,126), last-bit rounding of exact merges (141, within 8 ulp), new parameters (1,449, rejected by OLD with TypeError), and 3 documented non-ASCII-digit refusals. Native equals pure exactly, including random consumption; 491 invalid inputs raise the same exception type and message |
| J5 | README/CHANGELOG/docs truthful and complete; every example runs in native and fallback | PEND (two CHANGELOG gaps found by the b11 audit, being added on `wp7-audit`: shepherd `get_study("file.py:NAME")` now splits at the last colon on every platform; reading `Circuit.operations` makes later DEM/frame compilations 2.8-3.2x slower than from packed operations, still faster than `test`) | `audit.md` Part C (A2 needs a CHANGELOG paragraph) |

### G. Not done by us (the user decides)
Merge to `test` or `main`, tag, GitHub release, PyPI upload, and the authorization to run `wheels.yml`.

## Decisions waiting for the user

1. **Run `wheels.yml` once** on the final candidate (Windows MSVC, macOS arm64/x86_64, manylinux, Linux aarch64 natively) after C1-C3 look equal locally. Local emulation cannot replace it. Expect to read the Windows fingerprint dump; `64c02e3` makes the macOS cp313 fingerprint check blocking, so a macOS libm difference on any new result path fails that job. Risk to expect: 22 of the 25 native translation units have never been compiled by real MSVC (C2); the known blockers are fixed on `wp7-xplat-windows`, but a first real MSVC build can still find another.
2. **numba floor**: `e04e573` raises `numba>=0.59` (was 0.57). On 0.57 and 0.58 the first call into an empty numba cache takes about ten minutes and 1.8 GB. Recommended; it changes installability for users pinned to 0.57 or 0.58 on Python 3.11.
3. **Merging the work into `test` and `main`**: `test` is `bc3bd5d` (Dec 11), 333+ commits behind the integration branch; `main` is `865bebb`. Nothing here touches either.
4. **Dependabot**: the 43 alerts are all pillow 12.3.0 in `poetry.lock` (a transitive dependency of matplotlib). Branch `wp7-lock-pillow` (`829a60b`) fixes them; GitHub closes the alerts only when it reaches `main`.
5. **Known behaviour changes** below (the DEM sampler random stream above all): confirm they are acceptable for the release notes.
6. Optional hardening: enable nanobind `PROTECT_STACK` (stack protector); the sanitizer session is measuring the cost.
7. **MSVC without CI** (optional): `msvc-wine` would let us compile with the real MSVC here, but it requires accepting Microsoft's licence terms, which only you can do; the alternative is decision 1.
8. **Wall-clock test margins** (C1b): several timing assertions pass with a margin of about 3x on an idle Perlmutter node and fail under 19-33x emulation. Widening them needs a justification per test (it weakens a test); leaving them risks a flaky first CI run on slow runners.

## Reproducible build (verified on b9 and b10, Linux x86_64)

Toolchain used: CPython 3.12.12, GCC 14.3.0 (Cray `gcc-native/14`, SUSE), CMake 3.28.3, Ninja 1.10.0,
glibc 2.38, uv 0.13.1. Build-time Python dependencies are pinned in `benchmarks/validation/build-constraints.txt`
(`nanobind==3.1.0`, `packaging==26.4`, `pathspec==1.1.1`, `scikit-build-core==1.2.0`). A compiler without C++20
(for example GCC 7.5) silently produces a pure wheel unless `SDIM_REQUIRE_NATIVE=1` is set; export `CXX=g++-14` (or
any GCC 10+) when the interpreter's sysconfig names `c++`.

```
git clone git@github.com:events555/sdim.git && cd sdim && git checkout <commit>
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct <commit>)
git archive --format=tar.gz -o /tmp/sdim-src.tar.gz <commit> && mkdir /tmp/sdim-src && tar xzf /tmp/sdim-src.tar.gz -C /tmp/sdim-src
cd /tmp/sdim-src
SDIM_REQUIRE_NATIVE=1 uv build --wheel -p python3.12 --build-constraint /path/to/build-constraints.txt --out-dir out .   # native
SDIM_NO_NATIVE=1      uv build --wheel -p python3.12 --build-constraint /path/to/build-constraints.txt --out-dir out-pure .   # pure
sha256sum out/*.whl out-pure/*.whl
```

Local wheels are `linux_x86_64` validation builds. Release wheels come from cibuildwheel (manylinux_2_28,
macOS, Windows), which needs the user-authorized CI run.

## Known behaviour changes (user-visible, must be in the CHANGELOG and the release notes)
- DEM sampler random stream (`DetectorErrorModel.sample`, `CompiledDemSampler.sample`, `sdim.magic` sampler): seeded outputs differ from `main` and from releases before commit `0989e45` (Dec 13). The distribution is unchanged (argument and two-proportion z-tests in the commit; 422 of 1,726 fingerprint keys re-recorded, listed in `benchmarks/fingerprints-changes-dem-stream.txt`). Block-wise SplitMix64 states make the output independent of how shots are split across calls or threads.
- Exact merges of probabilities (`b1459c8`, 721 fingerprint keys re-recorded, listed in `benchmarks/fingerprints-changes-exact-merge.txt`): DEM text, `to_lines`, `to_generator_lines`, DEM and frame samples, decoder predictions and shepherd `Task.strong_id` can differ from `test` in the last bit of merged probabilities, so that every platform gives the same bits (needed for the Windows and macOS identity gate). Differences are within 8 ulp in the audit corpus.
- Rank >= 2 line probabilities (`b1459c8`, audit finding A2): the last bit changes for about 7.5% of inputs on Linux (227 of 3,018 random inputs, within 2 ulp), none of the fingerprinted ones; the new values are the same on every platform but not always closer to the exact value. The commit message "same bits as before on Linux" is true only for the fingerprinted lines. The CHANGELOG paragraph is being added on `wp7-audit`.
- DEM and magic text readers refuse non-ASCII digits (documented, `03327bb`; the old readers accepted them).
- New, additive and backward compatible: `bit_packed=True` (qubits only), `method="frame" | "tableau" | "dem"`, `sample_measurements(method="tableau")` as a NumPy array API, `fast=False` on `MatchingDecoder`, `Circuit.building`, `TableauRunner`. `Circuit.operations` is now a lazy property (behaviour probed equal in 21 cases); `hasattr(Circuit, "__slots__")` is now True.
- Dependency floor: `numba>=0.59` if decision 2 is accepted.

## Known limitations (so far)
- Frame compilation is still behind Stim (warm: 1.24-2.14x slower at distance 11 and above, 6-7.5x on tiny circuits; uncached compile 18-26x). Stim's detector sampler needs no reference sample, SDIM's API contract does.
- First-call and import latency are tens of milliseconds (import `sdim` about 73 ms, call 0 about 95-120 ms against Stim's 2 ms); the startup session is working on it.
- The default tableau path pays for MeasurementResult objects (repetition-3 41 us against Stim's 5 us); the array API avoids that and is reported separately.
- xtim's `frame_sample` and `dem_sample` beat sdim's default (unpacked uint8) API in most cells; the packed-against-packed comparison is being measured.
- Repetition-3 `decoder_compile` (46.6 against 28.6 us) and `decode` (28 against 23 ns) still lose to Stim plus PyMatching; the certified-table build (about 0.19 s in a fresh process) is what the decode-tables session ports to C++.
- AVX-512 and every non-Linux platform are proven here only indirectly (see C): emulation, cross-compilation and Wine are supporting evidence, not proof.
- Review blocker 1 (shared-Program thread safety) is fixed and swept (B4). Blocker 2 (tableau array API with custom copy hooks) is fixed and swept (B6).

## Push log (integration branch `test-wp7-native-integration`; all pushes fast-forward, `[skip ci]`, authored as Sohan100)

| When (UTC) | Branch | Range | Evidence |
|---|---|---|---|
| 2026-12-15 ~02:08 | `test-wp7-native-integration` | `6554ea0..b7c4433` (b9) | sweep 282/282 jobs (280 rc 0 and the 2 pre-existing rc 5 of `test_dem_sampler`), fingerprints 50/50 equal, stress 6/6, race 2/2, 13,777 passed 0 failed |
| 2026-12-15 ~03:25 | `test-wp7-native-integration` (also `wp7-merge-b10`) | `b7c4433..cdb535b` (b10) | sweep 288/288 jobs, fingerprints 50/50 equal including 28 `XLIBM_MODE` jobs, stress 6/6 and shared stress 6/6 (320 checks, 0 mismatches), race 2/2, native 7,077 and numba 6,737 passed, 0 failed |
| 2026-12-15 ~04:16 | `test-wp7-native-integration` (also `wp7-merge-b11`) | `cdb535b..c05a317` (b11, 36 commits) | sweep 288/288 jobs, native 7,139 and numba 6,778 passed, 0 failed, fingerprints 50/50 equal; AVX-512 under Intel SDE 176/176 jobs with 7 emulation-timing artifacts and 7/7 AVX-512 fingerprint jobs equal |
| 2026-12-15 ~05:16 | `test-wp7-native-integration` (also `wp7-merge-b12a`) | `c05a317..9e22103` (b12a, 50 commits) | sweep 292/292 jobs, native 7,154 and numba 6,789 passed, 0 failed, 3 intentional strict xfails, fingerprints 50/50 equal incl. `XLIBM_MODE`, stress, shared stress and race clean; AVX-512 under Intel SDE 206/206 jobs, 7/7 fingerprint jobs equal, failures are emulation timing plus one order-dependent test (B7) |
| 2026-12-15 ~02:05 and later | feature and review branches (`wp7-*`) | pushed by the sessions that own them | each after its own targeted validation |
| 2026-12-15 ~02:55 | `wp7-lock-pillow` | `b7c4433..829a60b` (new branch) | `poetry.lock` pillow 12.3.0 to 13.0.0 only; `pip-audit` finds 42 advisories before (all pillow) and none after |
