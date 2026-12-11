# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-cxx (Copilot's start on test-wp7-0-native-build) | our session | built, CI and byte-equality tests | review, fold in Copilot's kernel if faster, merge |
| 7.1 profile | test-wp7-1-profile | our session, Copilot profiler merged in | ranking done | keep one profiler, merge |
| 7.2 circuit build | test-wp7-2-circuit-build | open (Copilot branch, no commits) | gc over per-target objects: 354 ms vs 68 ms with gc off, stim 30 ms | start |
| 7.3 compile and set-up | test-wp7-3-compile-setup | open (Copilot branch, no commits) | largest payoff, about 3.5 s at q = 2, d = 21 | start |
| 7.4 batch decoding | test-wp7-4-batch-decode (Copilot's start on test-wp7-4-batch-decoding, no commits) | our session | 74% of decode is the per-shot loop | finish, review, merge |
| 7.5 packed sampling | not started | | needs 7.0 | after 7.0 |
| 7.7 first call | not started | | import 1.5 s (cirq 1.1 s, matplotlib 0.33 s), cold numba 21 s | next free slot |
| 7.8, 7.6, 7.9 | not started | | | after the above |
