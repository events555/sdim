## CHANGELOG port to t32
FINAL-HEAD t32 docs-check: CHANGELOG only, one commit on 76749b0, wp7-docs-changelog 510a133de21a638942ecd93931c37d24aaca1a67

Merge `wp7-docs-changelog` into the trial. Its only parent is `76749b04d9db4b0fe8251c8ecf6e415f9111b5fa`. The separate `wp7-docs-check` update is this report only, not a product change.

**Applied against t32**

- Sampler methods, uint64 seed, read-only `fast`, active qubit mechanism limit, CSR/fired offsets and postselection temporaries. Qualified sparse speed by circuit and machine. The 65,535-generator case compiled and 65,536 raised `ValueError`; native and numba array sizes matched the formulas.
- Recounted the 24 matched b12a `decode` medians in `benchmarks/compare/results/stim.json`: fast beat default in 3, default beat Stim with PyMatching in 21, fast beat it in 21. Documented tie behavior, boolean validation, old pickles and resolved settings, including zero observables.
- Backend selection, source build diagnostics, wheel matrix, Windows non-blocking fingerprints, tomography exclusions and manual Linux coverage. Checked `pyproject.toml`, CMake and workflows; no workflow edits or CI run.
- Circuit slots, shared-program and circuit locking, iterator boundaries, t32 child lock handling, matching lift publication and star imports. Included `TableauRunner`: `sdim/tableau/tableau_runner.py:446,579,691` still takes and passes trailing arguments; the old subclass probe still raises in both modes. This documents B1, not a code fix.
- Merged decision 11 into `404a68e`: Python `int` packed pairs and updated counts, including `num_detectors`, `None`/float diagnostics, separate NumPy boolean conversion. Added the ragged `PauliTable` note. Qualified lazy numba loading: a local `.numba_config.yaml` can trigger config loading.

**Not repeated or dropped**

- Kept the existing measurement order/default, lazy operations, build flags, stream, exact merge, cache, Windows, Cirq, text, dependency and union-find notes. Preserved `f1af817`'s decoder setup and block-draw figures and the TLS paragraph. No separate legacy or startup bullet. The N3 probe now gives the original `<` message, so no exception-change note.
- Removed the unsupported universal speed and kernel-fallback claims, the old decoder timing comparison and the unverified tie denominator. No notation replay, version change or earlier release edits.

**Checks:** 29 focused tests and 320 cache-stress checks passed per backend on t32. All four fingerprint modes matched: 1,726 each for AVX2 and numba, 994 each for scalar and SSE2. Both libm perturbations matched all 1,726 fingerprints. No changed, missing or new keys. The previous releases, headings and startup measurements match the parent. `git diff --check` passed.
