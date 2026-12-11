# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

**Checks in place of Actions (from 20:55 UTC on 11 December).** GitHub Actions runs on Copilot's pushes wait for an approval that cannot be automated, so nobody waits for them. The planner runs a local check workflow (both full suites and the fingerprints) on Copilot heads and sends the results to the lead. Runs on our sessions' own pushes start without approval and still give the Windows and macOS coverage. Nested sessions and Copilot keep working on the shared branches as before.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build | our session | suites pass, 1452 fingerprints equal; CI: only the to_lines last-bit case failed on Windows and macOS Intel (fixed by the rank-1 branch) | int64 draws at every q; fingerprint check in CI on every platform, native and numba, every SIMD level; green, merge after the rank-1 branch |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build (9fad39d) | paused for us; open to Copilot | MUST-FIX before merge: the gc pause and restore in Circuit.add_gates and Circuit.building is not thread-safe (test_building_pauses_the_collector_and_restores_it fails depending on order; the Alarm in test_an_interrupted_read_keeps_the_gates_added escapes its try). Fix: a process-wide pause counter under a lock, so only the outermost pause restores the GC | fix, merge test, check the 1452-key fingerprints, review, merge (after 7.3) |
| 7.3 compile and set-up | test-wp7-3-compile-setup | done | merged into test (5c1d6d6) | none |
| 7.4 batch decoding | test-wp7-4-batch-decode | done | merged into test (402529d); decode 1.26x to 1.57x behind stim, reason measured (65 fault ids) | small docstring polish left for the notation rename |
| 7.5 packed sampling | test-wp7-5-packed-sampling (57f91d3) | Copilot | local check passed (4491, 991+2); recheck against the 1452-key fingerprints after merging test | merges after 7.3 and 7.0; our session joins when a slot frees |
| 7.7 first call | test-wp7-7-first-call (in test up to 8fdfca7 via Copilot merge 93cde3a) | hard review running (test-wp7-review-first-call) | b782805, 85dabad, 62da489 (numba internals) not in test yet | review fixes, then merge the review branch |
| 7.10 opt-in fast decode (1 fault id) | test-wp7-10-fast-decode | our session (started 22:25) | user approved; off by default, own fingerprint keys, tie-only differences proven, LER within statistical error | build, review, merge |
| 7.8, 7.6, 7.9 | not started | | | after the above |

## Cross-platform identity (user, 2026-12-11: "everything should match")

| Item | Branch | State | Next step |
|---|---|---|---|
| rank-1 line probability returns p exactly | test-wp7-0-rank1-lines | merged into test (df75f2d); no decoder prediction moved | none |
| seeded draws int64 at every q | in 7.0 | in progress | Linux bytes identical; Windows small-q changes once |
| fingerprint check in CI on every platform, native and numba, every SIMD level | in 7.0 | Linux x86_64 and aarch64 all modes equal; Windows and macOS not reached yet (test-only failures, fixed) | add to_lines and to_generator_lines keys, drop interim deselects, green CI |
| reading audit: libm calls reaching outputs, C long and default int dtypes, float sum order SIMD vs scalar, hash and set order, long double | not started | open. Known item: line merges (sdim.dem merge_subgroup_probabilities, _merge_pair, _merge_line_groups; shepherd _matching_edges merges) round through log1p and expm1, so merged line probabilities and matching weights can differ in the last bit between libm implementations | one session when a slot frees; Linux-changing fixes on their own small branches |
