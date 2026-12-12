# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

**Checks in place of Actions (from 20:55 UTC on 11 December).** GitHub Actions runs on Copilot's pushes wait for an approval that cannot be automated, so nobody waits for them. The planner runs a local check workflow (both full suites and the fingerprints) on Copilot heads and sends the results to the lead. Runs on our sessions' own pushes start without approval and still give the Windows and macOS coverage. Nested sessions and Copilot keep working on the shared branches as before.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build (84a324a) | our session | interim deselects dropped; fingerprints 1582 keys (130 new to_lines and to_generator_lines keys taken on df75f2d), all modes equal on Linux | green CI with Windows and macOS fingerprints, then merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build (Copilot 5523ed1, 446744c) | Copilot; our session resumes when a slot frees | MUST-FIX before merge: (1) gc pause and restore in Circuit.add_gates and Circuit.building must be thread-safe (process-wide counter under a lock); (2) test_an_interrupted_read_keeps_the_gates_added is flaky: the Alarm escapes at line 654 while the loop at 665 waits, so make it deterministic. Local check at 5523ed1: 1 failure of 4645, shepherd 997+2, 1452 fingerprints equal | fix both, merge test, fingerprints, review, merge |
| 7.3 compile and set-up | test-wp7-3-compile-setup | done | merged into test (5c1d6d6) | none |
| 7.4 batch decoding | test-wp7-4-batch-decode | done | merged into test (402529d); decode 1.26x to 1.57x behind stim, reason measured (65 fault ids) | small docstring polish left for the notation rename |
| 7.5 packed sampling | test-wp7-5-packed-sampling | Copilot (packed frame kernels, bit_packed, method="dem") and our session (started 23:03, xhigh), shared | in progress; scope: packed frame kernel, opt-in fault sampler via the DEM sampler, bit-packed q = 2 reference tableau, native ports after 7.0 | build, review, merge |
| 7.7 first call | test-wp7-7-first-call, review fixes on test-wp7-review-first-call | done | merged into test (Copilot 93cde3a, review fixes bc3bd5d); import 62.7 ms, nothing compiles after precompile; cold cache still about 24 to 28 s | native kernels for the cold cache after 7.0 merges (7.8) |
| 7.10 opt-in fast decode (1 fault id) | test-wp7-10-fast-decode | Copilot (08bceb8) and our session (started 22:25), shared | user approved; off by default, own fingerprint keys, tie-only differences proven, LER within statistical error | build, review, merge |
| 7.8, 7.6, 7.9 | not started | | | after the above |

## Cross-platform identity (user, 2026-12-11: "everything should match")

| Item | Branch | State | Next step |
|---|---|---|---|
| rank-1 line probability returns p exactly | test-wp7-0-rank1-lines | merged into test (df75f2d); no decoder prediction moved | none |
| seeded draws int64 at every q | in 7.0 | in progress | Linux bytes identical; Windows small-q changes once |
| fingerprint check in CI on every platform, native and numba, every SIMD level | in 7.0 | Linux x86_64 and aarch64 all modes equal; Windows and macOS not reached yet (test-only failures, fixed) | add to_lines and to_generator_lines keys, drop interim deselects, green CI |
| portability audit | Copilot: test-wp7-xplat-exact-merge (line merges), test-wp7-xplat-det-log (geometric skips), test-wp7-xplat-text-io (line endings, encodings, int widths), test-wp7-xplat-class-split (correctly rounded log1p, log, expm1 in decimal) | in progress (Copilot) | each: changed-key list and changelog entry where Linux output moves; fresh review; class-split speed and cost in q measured |

## Pre-existing failures seen in CI (they fail on test too; open to anyone)

| Item | Where | Notes |
|---|---|---|
| numba 0.57: test_dem_sparse fails at random with "can't unbox array from PyObject" | sdim/dem.py _draw_blocks_sparse calling _sample_chunks_sparse and _sample_chunks_sparse_fired with det=None (4 compiled signatures) | floors job only; never with numba 0.68. Likely fix: a separate kernel or a typed empty array instead of None; check fingerprints |
| shepherd test_fault_count_collect::test_fits_on_fault_count_rows_agree_with_direct_rows | statistical interval missed by 4e-5 | flaky |
| shepherd test_fault_count_collect::test_max_errors_counts_effective_errors_of_the_stratified_estimate | "450.13 < 400" | flaky |
| test_dem_backward::test_compile_time_is_linear_in_rounds | timing: ratio 25 to 30 against a limit of 20 on CI runners (no-compiler, 3.11 and 3.14 newest, canary); 12 to 14 locally | flaky timing |

## Release gate (planner, 2026-12-11)

The PR to main waits until the fingerprint step in CI is blocking and equal on every platform (Linux x86_64 and aarch64, macOS arm64 and x86_64, Windows) in every mode (native at each SIMD level, numba). Until then the macOS and Windows fingerprint steps run, upload their dumps and do not block. Every differing class must have a fixing branch before the comparison rerun (7.6).

Libm sites (planner's suggestion): prefer correctly rounded log, log1p and expm1 (double-double with an exact fallback only for hard cases, CORE-MATH style), which match glibc almost everywhere and keep the one-time Linux change small; decimal only as the rare fallback. Measure the Linux changed-key count per option and choose the fewest changes with no measurable hot-path cost. The same for the geometric-skip log in the samplers.

Note for test-wp7-xplat-det-log (from 7.5): the default sampler walk must keep Linux's skip lengths, so it needs a correctly rounded log; floor(L * inv) only changes when L * inv is within about 1e-12 of an integer. 7.5's sdim.dem_fast._log_unit (256-entry table plus degree-5 polynomial, error at most 2.8e-16 max(1, |ln u|), about 6 ns per skip) can serve as the fast first guess, with the correctly rounded log called only near an integer boundary (as xtim's fast_geom_skip does). If the final correctly rounded log is as fast, the fast walk moves onto it and one implementation remains.

### Cross-platform class map (7.0, CI run 48900397269, head 5d22493)

Differing values against Linux: macOS arm64 218, macOS x86_64 558, Windows 723 (of 1469 dumped). No frame, tableau or circuit-text key differs anywhere; native and numba agree on every platform.

| Class | Platforms | Sites | Fixing branch | Linux keys a correctly rounded version would move |
|---|---|---|---|---|
| A. merged mechanisms | all three | dem.py merge_subgroup_probabilities, _merge_pair (775-788); numba _merge_line_groups (5078); shepherd _matching_edges _merged_edge_keys, _split_hyperedges | test-wp7-xplat-exact-merge | 173 (all from the Python merges; the numba merge kernels move 0) |
| B. lines of rank 2 and more | macOS x86_64, Windows | line_probability, float(q) ** (1 - k) with expm1 and log1p | test-wp7-xplat-exact-merge (0efe7be) | 0 |
| C. Pauli-table class split | macOS x86_64, Windows | _class_split, _implied_weight (4787-4826) | test-wp7-xplat-class-split | 0 |
| D. DEM samples and decoder predictions | all three | follow from A to C (no sampler-only difference); sampler logs are latent sites (_sample_plan log1p, np.log in the sampler kernels) | test-wp7-xplat-det-log | 0 for _sample_plan; kernel log only within 1 ulp of an integer skip |
| float ** int in depolarizing_subgroup_probability and _noise_rows | none seen | 712, 5276 | exact-merge (integer d ** k) | 0 |

No uncovered class. text-io shows no differing key.

Rule for every xplat fix (lead, from 7.0's measurements; approved by the planner 00:34): exact-merge accepts the one-time Linux change of about 173 keys (double-double with a decimal fallback, changed keys listed, changelog entry, DEM build at d = 21 measured against test); class-split must move 0 Linux keys. replace each libm call (log, log1p, expm1, exp, pow) by a correctly rounded equivalent and keep the float operations between calls exactly as they are. IEEE basic operations are identical on every platform, so this is portable. Per-call correctly rounded moves 0 Linux fingerprint keys at the class split, rank-2+ lines and _sample_plan, and 173 at the Python merges (where glibc's own log1p and expm1 are not correctly rounded). Evaluating a whole expression in decimal and rounding once (class-split 6fbaacb) moves 83 Linux keys for biased noise instead of 0, so prefer per-call. Use the decimal module only as the rare exact fallback inside a correctly rounded function, never on a hot path.
