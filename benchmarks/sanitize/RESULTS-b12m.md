BLOCKERS: P1 (public shepherd CompiledMatchingDecoder segfaults in sdim._native.graph_columns on a wrapping num_observables; fix + regression test pushed: wp7-sanitize 680333e). Everything else NO ISSUES.

# Sanitizer gate H4 on wp7-preview-b12m 021b640 (loop C)

- Tree: origin/wp7-preview-b12m = 021b640fa28e2e01efe05bb4f49e702e98f7b6d4 (verified at start); snapshot
  `dist/b12m/repo.tar.gz` sha256 3324eaa8… verified. Nodes: login28 (ASan, release/pure, fix builds), login31 (TSan).
- Toolchain/pins: GCC 14.3, CPython 3.12.12, NumPy 2.5.5, numba 0.68.1, nanobind 3.1.0, pymatching 2.4.0; Zen3 (scalar/SSE2/AVX2).
- Everything is reproducible with `sanitize-b12m.d/run.sh <repo.tar.gz>`; logs under `sanitize-b12m.d/logs/`.

## Verdict per variant (new findings against b11 only)

| variant | result |
|---|---|
| ASan+UBSan (+_GLIBCXX_ASSERTIONS), default ISA (AVX2) | clean on public paths except P1 |
| ASan+UBSan, SDIM_NATIVE_ISA=scalar (fuzz) | clean |
| ASan+UBSan, SDIM_NATIVE_ISA=sse2 (fuzz) | clean |
| TSan (focused set + stress + fuzz) | clean |
| Release (-O3, FORTIFY=3 hardening) fuzz vs pure | clean (bit-identical) |

## Findings (ranked)

### P1 (medium; public API, RC decision): `graph_columns` signed-overflow size check → out-of-bounds read / SIGSEGV
- `native/src/dem_edges.cpp:1059` checked `obs.size() == m * no` with a signed int64 product. shepherd's
  `CompiledMatchingDecoder._native_columns` (shepherd/src/shepherd/decoders/pymatching_binarized_qudit_syndromes.py:238-239)
  admits any `no < 2**62`, so `m = 8, no = 2**61 + 1` wraps to 8 == `edge_obs.size` for an (8, 1) array and `find_columns`
  (dem_edges.cpp:960/972) reads `po[k * no + o]` far past it.
- Shortest public reproducer (`sanitize-b12m.d/p1_compiled_matching_decoder.py`):
  ```python
  import numpy as np
  from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder
  m = 8; a = lambda x: np.asarray(x, dtype=np.int64)
  CompiledMatchingDecoder(dimension=2, num_detectors=m, num_observables=2 ** 61 + 1,
      edge_u=a(range(m)), edge_cu=a([1] * m), edge_v=a([-1] * m), edge_cv=a([1] * m),
      edge_obs=np.zeros((m, 1), np.int64), edge_weight=np.ones(m))
  ```
  021b640 release wheel: `Segmentation fault`, rc 139. ASan+UBSan: `dem_edges.cpp:1059:90: runtime error: signed integer overflow:
  8 * 2305843009213693953 cannot be represented in type 'long int'` (#0 graph_columns dem_edges.cpp:1059). Pure (SDIM_NO_NATIVE=1): `built`.
- Exposure: the class is importable under a non-underscore name, its keyword constructor is used directly by shepherd's own tests
  (tests/test_pymatching_lift.py), and unpickling rebuilds it (`__setstate__` → `_build`). The input is self-inconsistent
  (num_observables disagrees with edge_obs), and `compile_decoder_for_dem` never produces it. Reported by the round-4 dem reviewer as
  `edges/repro_graph_columns_obs_overflow.py`. I classify it as a blocker only because it is a native crash reachable from a public
  constructor, and the fix is one bounded check; if the coordinator treats `CompiledMatchingDecoder(...)` as internal, it is b13 hardening.
- Fix: **wp7-sanitize 680333e**. The check is now `no < 0 || (no > 0 && m > INT64_MAX / no) || obs.size() != m * no`, so native returns None
  and the decoder takes the Python path, exactly as without the native module. The check runs once per decoder, outside any loop, so it is
  performance-neutral. Regression test `test_pymatching_lift.py::test_observable_count_whose_product_with_the_edges_wraps_is_left_to_python`:
  - 021b640: segfault (release), UBSan halt (ASan).
  - Fixed: pass (pure, ASan+UBSan, Release).
  - Fixed builds on test_pymatching_lift, test_pymatching_batch, test_edges, test_matching_edges and test_matching_edges_targets:
    - Release (`warn` variant, -O3 -Wall -Wextra): 384 passed. 0 warnings in dem_edges.cpp.
    - ASan: 383 passed, 1 failed. The failure is the wall-clock assertion `(…) < 2.0` in
      `test_edges.py::test_union_find_compiles_a_model_with_a_table_and_a_subgroup_mechanism[lines-65537]`, which took 2.09 s under ASan
      (harness, like H6).
  - Logs: `logs/login28/fix/`.

### N1 (low; private-only, b13 hardening): `decode_tables` head/wide width has no upper bound
- `decode_tables.cpp` (new since b11) checks `head_width`/`wide_width >= 3` but not an upper bound. `heads()` sizes its buffer
  `n * width`, which wraps: n = 4, width = 2**62 gives an empty vector, and the write to `row[0]` follows.
  UBSan: `decode_tables.cpp:340:16: runtime error: store to null pointer` (heads ← tables:430). Repro: `n1_decode_tables_width.py`.
- Not reachable: the only caller, shepherd `_certify.py:1258-1264`, passes the constants _BALL=48, _HEAD=8, _WIDE=16, _CYCLE_EDGES=16.

### Informational (not memory safety): parity of user callbacks that mutate a circuit mid-run
If user code mutates the circuit from inside a patched `random` draw during `simulate(force_tableau=True)` or
`sample_measurements(method="tableau")`, native and fallback can raise different messages or return different shapes. Examples:
- Native "could not broadcast input array from shape (7,) into shape (6,)" where pure succeeds.
- "H acts on qudit …" vs "M acts on qudit …".
- Shapes (0,)→(6,) vs (0,)→(1,).

There is never a memory error (public_probe.py, 0 reports under ASan). This is a contrived scenario; noted for completeness.

## Reviewer reproducers (round 4) on 021b640 under ASan+UBSan: reachability

None of the reviewer fix commits (3bf3503, 174641e, a34d336, 60b0e81, 973fb57, 8eb57a7) is an ancestor of 021b640, so every finding is
still present on direct `sdim._native` calls. Outcomes: `logs/login28/logs/repro-asan/summary.tsv` and per-repro logs.

| finding | 021b640 under ASan (direct call) | public API? | why |
|---|---|---|---|
| core F1 r01 make_instructions | SEGV module.cpp:242 | no | `cls` is always CircuitInstruction; monkeypatching `CircuitInstruction.__setattr__` to clear controls through `Circuit.add_gate` gives no crash (probe f1) |
| core F2 r02 gate_table_copy | SEGV | no | only internal classes are passed |
| core F3 r03 line_groups race | heap-buffer-overflow module.cpp:181 | no | arrays built and owned by dem.py `_line_groups` |
| core F4 r04 store_detector_exprs `__eq__` | SEGV store_checks.cpp:64 | no | params list rebuilt per call, never mutated in place; a str-subclass key with a mutating `__eq__` through the public paths gives no crash (probe f4) |
| core F4 r05 list_checks UAF | heap-use-after-free store_checks.cpp:111 | no | `_RECORDS_NEEDED` keys are exact `str`, so no user `__eq__` runs |
| core F6 r06/r07 program changed in draw | SEGV tableau_run.cpp:134 / assertion abort | no | the runner's `_program` is private; mutating the circuit from a draw callback (append, qudit 2**40, clear operations, num_qudits) gives no crash (probe f6) |
| core r08 fill_results gc | skipped (needs Py 3.11) | — | — |
| frame r1 next_hit (q2-dense/sched, q3, run2) | SEGV frame_events.cpp:724, frame_events_q.cpp:778; HBO frame_packed.cpp:685; draw2 garbage | no | Python keeps next_hit ≥ first |
| frame r2 klist ends (nonmono, wrap) | HBO frame_events.cpp:649 | no | ends are built non-decreasing and ≤ 0x7FFF |
| frame r4 draw2 ranges (table/cdf/cap/wide/run2cap) | SEGV frame_packed.cpp:607; assertion abort; silent overrun | no | cap = 2**18 and super-blocks ≤ 16384 fixed in Python; no public API accepts output buffers |
| frame r5 table/cdf | UBSan signed overflow frame_events.cpp:425/432 | no | same internal bounds |
| frame r3, r6 | clean | — | — |
| dem F1 narrow rows (narrow, obs, bits_obs, core_narrow) | FAIL (writes past rows) | no | Python passes rows of exactly nd/no (or ceil/8) |
| dem F2 plan_oob | SEGV dem_walk.cpp:2182 fill_flips | no | plans keyed by id(pack) with a weakref check |
| dem F3 lk0/lkpos/lknan | FAIL (UB accepted) | no | bin_log_keep/bin_pmax computed by dem.py |
| dem F5 dem_responses (qa/qb oob, probe kind/count, m_without_record, rptr) | `_GLIBCXX_ASSERTIONS` abort / ASan abort / accepted | no | only after `dem_prep`, which validates qa/qb; incidence from `dem_incidence` |
| dem edges graph_columns obs overflow | UBSan halt | **yes: P1** | see P1 |
| dem edges matching_edges max_lines / nd overflow | crash on direct call | no | shepherd passes `AUTO_MAX_LINES_PER_MECHANISM` or 10**6 or 1 and guards nd, no < 2**62 (`_matching_edges.py:415-428`) |
| dem edges presolve tables oob | ASan abort (3 variants), controls run | no | tables built by `_certify` |
| dem edges min_q = 0 | inf vs ZeroDivisionError | no | shepherd always passes `_MIN_Q` = 1e-300 |
| dem edges readonly/noncontig/strided | TypeError / same | — | fine |

Harness note: the reviewers' edges children set `RLIMIT_AS = 4 GiB`, which kills ASan at start-up with "ERROR: Failed to mmap". I re-ran them with
that one line removed (`repro/dem/edges/norl/`). Also, `repro_diff_matching_edges.py` hit my 900 s timeout under ASan; it had 0 reports
and 2550 answers so far at d = 2/3/5.

Public-API probe (`public_probe.py`: cases f6, f4, f1, threads with 3 samplers against 1 mutator on one circuit):
- `survived` and 0 sanitizer reports in pure, release and ASan modes (`logs/login28/logs/probe-*.txt`).
- Conclusion: apart from P1, every reviewer finding is private-API only, so it is b13 hardening, not an RC fix.

## What I ran (all nice -n 19, single-threaded env)

1. Builds (`benchmarks/sanitize/build.sh` of the snapshot):
   - asan (`-fsanitize=address,undefined -fno-sanitize-recover=undefined -D_GLIBCXX_ASSERTIONS`, RelWithDebInfo): wheel b64d74b3….
   - tsan: wheel faf5bca6….
   - Release wheel from dist/b12m (890d4aa6…) as "fortify"/release, and as "pure" with SDIM_NO_NATIVE=1.
2. ASan focused suite (`suite.sh asan 6`): 44 sdim test files (test_native*, frame_*, tableau_*, dem_*, program*, circuit*,
   simulator_plumbing). 3914 passed, 0 sanitizer reports. Nonzero rc only for the known harness artifacts H1 (test_dem_postselect
   peak-RSS bound under ASan) and H4 (test_dem_sampler rc=5).
3. Shepherd decode tests under ASan:
   - Results: test_pymatching 16, _batch 222, _fast_decode 14, _keppens 28, _lift 34, test_decoder_cache 10,
     test_magic_decoder_model 10. All rc 0, 0 reports.
   - Coverage, counted by wrapping the `sdim._native` decode kernels (`count_native.py`): test_pymatching_batch alone makes
     decode_tables 470, decode_certify 2180, decode_presolve 2095, decode_inverses 3706, decode_coboundary 85 and graph_columns 612
     calls. So the new decode_tables.cpp runs under ASan.
4. TSan focused set (`tsan_jobs.sh`, login31): 13 jobs, all rc 0, 0 reports.
   - Passed counts: test_frame_packed 145, frame_cache_threads 11, frame_cache 110, native_first_call 141, tableau_runner 269,
     shared_builds 13, program (numba threads 4) 11, dem_sampler_compiled (numba threads 4) 66, shepherd -k thread 6.
   - stress_cache STRESS_SHARED=1, seeds 1234/7/99, and per-thread 1234: checks=320 mismatches=0 errors=0 each.
5. Differential fuzz (`fuzz_b11.sh`, jobs `cases:400`, `mutate:150`, `boundary:0`, `invalid:0`, `threads:200`):
   - Configs pure, asan, asan-scalar, asan-sse2, fortify/release, and tsan (threads, mutate, boundary).
   - Every job's output is byte-identical across configs: md5 cases 083564d6, mutate 96e6a203, boundary 95e9fe4a, invalid 73adc24c,
     threads af6b7ed1 (`logs/login28/fuzz/md5.txt`). 0 sanitizer reports.
6. New native code review c1dcfe2..021b640 (17 files, +1545/−367):
   - decode_tables.cpp (new): N1.
   - tableau_run.cpp support-index collapse: fine; single-qubit gates keep the union, CNOT resets it; fuzz parity.
   - getrandbits Draw path; store_checks.cpp; compile.hpp `instruction_int64`; numpy_out.hpp RawArray; module.cpp refactor.
   - dem_walk.cpp AVX2 ln_batch, busy lanes and magic (shift bounded, l ≤ 30).
   - No public-path issue apart from P1, which came from the reviewer's set; a grep for other `size() != a * b` checks in native/src found only P1's line.

## Open risks / not covered
- frame_prep.cpp (+311) and the store_checks.cpp diff were only partly read; their public paths are covered by the suite and the fuzz.
- Not re-run on b12m: forced-ISA pytest suites (only the fuzz ran at scalar/SSE2), the full FORTIFY pytest set and the -Wall review of all
  sources. dem_edges.cpp under -Wall -Wextra: 0 warnings. The AVX-512 walk is uncovered on this Zen3 node.
- Harness: pytest's fd capture swallows a sanitizer report when UBSan/ASan halts the process (rc 1, empty log). All suite runs above
  exited 0 with a pytest summary, so no halt was missed; single-test reproductions used `-s`.
- Private-API memory-safety findings (core F1–F6, frame r1/r2/r4/r5, dem F1–F5, edges max_lines/nd/presolve, N1) remain on 021b640
  until the reviewer fix commits land (b13).

## Pushes
- wp7-sanitize 680333e: graph_columns overflow-safe size check + regression test (P1). The branch was fast-forwarded to 021b640 first.
