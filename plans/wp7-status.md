# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build (single branch) | our session (Copilot work merged in) | done at 8954526: suites and 1218 fingerprints pass, CI queued | fresh review running, then merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build | Copilot (one-pass and deferred instruction creation) and our session (started 16:44), shared | holds a merge of the unfinished 7.3 branch, so it merges after 7.3 | finish, review, merge after 7.3 |
| 7.3 compile and set-up | test-wp7-3-compile-setup | our session (started 15:59) | decoder compile, frame sample fixed cost, frame compile, DEM compile, DEM set-up | in progress |
| 7.4 batch decoding | test-wp7-4-batch-decode | our session; Copilot's b5c4cf3, 3d831ff on test-wp7-4-batch-decoding being merged in | in progress | finish, review, merge |
| 7.5 packed sampling | not started | open | needs 7.0 merged | after 7.0 |
| 7.7 first call | test-wp7-7-first-call | Copilot (ecb2833: import Cirq and SymPy only when used) | in progress | Copilot continues; our session joins when a slot frees |
| 7.8, 7.6, 7.9 | not started | | | after the above |
