# WP7 status board

Kept current by the WP7 lead. q is the qudit dimension, d the code distance. Copilot and our
sessions share one branch per task; read the branch before starting, fetch and merge before every
push, never force push.

**Since 20:30 UTC on 11 December** a background workflow in the planner's session owns 7.0, 7.2, 7.3, 7.5 and 7.7: it finishes each branch, has it reviewed independently, fixes what the review requires, and merges into test one at a time (7.3 before 7.2 and 7.5, 7.0 before 7.5). The sessions above are idle and are not resumed. Copilot pushes to these branches still merge in, but each of its pushes needs a manual Actions approval, so the workflow does not wait for them.

| Task | Branch | Active | State | Next step |
|---|---|---|---|---|
| 7.0 native build | test-wp7-0-native-build | our session | review fixes in at ddd8e3d; 1452 fingerprints (234 new T-gate keys) equal | green CI, merge |
| 7.1 profile | test-wp7-1-profile | done | merged into test (a708bb7), benchmarks/PROFILE.md | none |
| 7.2 circuit build | test-wp7-2-circuit-build | paused 17:11 for usage (our session); open to Copilot | Copilot one-pass and deferred instruction creation; holds a merge of the unfinished 7.3 branch, so it merges after 7.3 | resume from the branch: check gc cost under 3.12 and 3.13, batch append, old-vs-new op-by-op test |
| 7.3 compile and set-up | test-wp7-3-compile-setup | our session (merging test a29f32b) | done at 022434c/dd3abb4; fresh review running | review, merge |
| 7.4 batch decoding | test-wp7-4-batch-decode | done | merged into test (402529d); decode 1.26x to 1.57x behind stim, reason measured (65 fault ids) | small docstring polish left for the notation rename |
| 7.5 packed sampling | test-wp7-5-packed-sampling | Copilot (05af33b: packed frame shots at q = 2 and 3), built on the unfinished 7.3 branch | in progress; merges after 7.3 and 7.0. Scope approved: packed frame kernel plus an opt-in fault sampler (check first whether it is the compiled DEM sampler behind sample_detectors), own fingerprint, frame sampler as oracle | Copilot continues; our session joins after 7.0 merges and usage allows |
| 7.7 first call | test-wp7-7-first-call | paused 17:11 for usage (our session); open to Copilot | lazy Cirq and SymPy, sdim.precompile | resume from the branch: lazy matplotlib and pymatching, cache load cost, AOT or native after 7.0 merges |
| 7.8, 7.6, 7.9 | not started | | | after the above |
