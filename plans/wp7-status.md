# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

**Checks in place of Actions (from 20:55 UTC on 11 December).** GitHub Actions runs on Copilot's pushes wait for an approval that cannot be automated, so nobody waits for them. The planner runs a local check workflow (both full suites and the fingerprints) on Copilot heads and sends the results to the lead. Runs on our sessions' own pushes start without approval and still give the Windows and macOS coverage. Nested sessions and Copilot keep working on the shared branches as before.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build | our session (resumed 20:30) | review fixes in at ddd8e3d, 1452 fingerprints equal; tests and wheels workflows fail | read job logs, fix until green, merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build | paused 17:11 for usage (our session); open to Copilot | Copilot one-pass and deferred instruction creation; holds a merge of the unfinished 7.3 branch, so it merges after 7.3 | resume from the branch: check gc cost under 3.12 and 3.13, batch append, old-vs-new op-by-op test |
| 7.3 compile and set-up | test-wp7-3-compile-setup | our session (resumed 20:30) | review FAIL: out-of-range targets with edges="lines", global random state swap in _settle_reference | fix, merge test 052b860, short re-review, merge |
| 7.4 batch decoding | test-wp7-4-batch-decode | done | merged into test (402529d); decode 1.26x to 1.57x behind stim, reason measured (65 fault ids) | small docstring polish left for the notation rename |
| 7.5 packed sampling | test-wp7-5-packed-sampling | Copilot (05af33b: packed frame shots at q = 2 and 3), built on the unfinished 7.3 branch | in progress; merges after 7.3 and 7.0. Scope approved: packed frame kernel plus an opt-in fault sampler (check first whether it is the compiled DEM sampler behind sample_detectors), own fingerprint, frame sampler as oracle | Copilot continues; our session joins after 7.0 merges and usage allows |
| 7.7 first call | test-wp7-7-first-call (in test up to 8fdfca7 via Copilot merge 93cde3a) | hard review running (test-wp7-review-first-call) | b782805, 85dabad, 62da489 (numba internals) not in test yet | review fixes, then merge the review branch |
| 7.8, 7.6, 7.9 | not started | | | after the above |
