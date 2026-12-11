# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build (single branch) | our session (Copilot work merged in) | done at 8954526: suites and 1218 fingerprints pass, CI queued | fresh review running, then merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build | Copilot (1ed3a6f, 604a922: one-pass instruction creation) | in progress; cause is gc over per-target objects (354 ms vs 68 ms with gc off, stim 30 ms) | Copilot continues; our session builds on it when a slot frees |
| 7.3 compile and set-up | test-wp7-3-compile-setup | our session (started 15:59) | decoder compile, frame sample fixed cost, frame compile, DEM compile, DEM set-up | in progress |
| 7.4 batch decoding | test-wp7-4-batch-decode | our session; Copilot's b5c4cf3, 3d831ff on test-wp7-4-batch-decoding being merged in | in progress | finish, review, merge |
| 7.5 packed sampling | not started | open | needs 7.0 merged | after 7.0 |
| 7.7 first call | not started | open | import 1.5 s (cirq 1.1 s, matplotlib 0.33 s), numba cache load 0.17 s, cold cache 21 s | next free slot |
| 7.8, 7.6, 7.9 | not started | | | after the above |
