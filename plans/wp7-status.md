# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build (single branch) | our session (Copilot work merged in) | done at 8954526: suites and 1218 fingerprints pass, CI queued | fresh review running, then merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build | paused 17:11 for usage (our session); open to Copilot | Copilot one-pass and deferred instruction creation; holds a merge of the unfinished 7.3 branch, so it merges after 7.3 | resume from the branch: check gc cost under 3.12 and 3.13, batch append, old-vs-new op-by-op test |
| 7.3 compile and set-up | test-wp7-3-compile-setup | our session (started 15:59) | decoder compile, frame sample fixed cost, frame compile, DEM compile, DEM set-up | in progress |
| 7.4 batch decoding | test-wp7-4-batch-decode | done (Copilot decode_batch merged in) | c59234c: decode 1.14x to 1.89x behind stim (was 3.2x to 11.4x), predictions identical | fresh review running, then merge |
| 7.5 packed sampling | not started | open | needs 7.0 merged | after 7.0 |
| 7.7 first call | test-wp7-7-first-call | paused 17:11 for usage (our session); open to Copilot | lazy Cirq and SymPy, sdim.precompile | resume from the branch: lazy matplotlib and pymatching, cache load cost, AOT or native after 7.0 merges |
| 7.8, 7.6, 7.9 | not started | | | after the above |
