# Fresh DEM setup investigation: b17 (`81ec04d`)

## Disposition

The class-channel fusion optimization is under validation.
The coordinator clarified the round-5 gate at 02:57 PST: byte identity
to b17 on every compared workload, including DEM contents and seeded
rows; identity to `test` (`bc3bd5d`) wherever b17 itself equals test,
including frame rows, both global RNG states, errors and pickles.
The documented earlier DEM changes belong to the user's commit 0989e45,
an ancestor of b17 but not bc3bd5d; they require no new user decision.
No tests or fingerprint baselines change.

The initial proposed change is retained outside the repository in
`$HOME/sdim-wp7-val/reports/stream-fused.d/proposed-class-fusion.patch`
(SHA256 `1fcf90b4a7a76cd3daa23f81a485ee68341926e5f74c8765e2c0d208dd1615d4`).
It must not be treated as an accepted optimization until all validation
and performance gates pass.

## Reproduction of the inherited incompatibility

Run [exact.py](exact.py) with each installed wheel, outside its source tree:

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/path/to/venv/bin/python -P exact.py > exact.json
sha256sum exact.json
```

The oracle covers 72 combinations of dimension (2, 3, 5, 7, 65537,
2147483629), seed (0, 7, 99), mutation and DEM merging. It records DEM
contents, three seeded sampler chunks, frame rows, and before/after Python
and NumPy global random states.

| Installed wheel | SHA256 of oracle output |
|---|---|
| b17 native | `a055505077d9bca1e03f196ed5c5c3116a45a6254a8d0ac28b15f9c8311d111d` |
| proposed native | `a055505077d9bca1e03f196ed5c5c3116a45a6254a8d0ac28b15f9c8311d111d` |
| proposed pure | `a055505077d9bca1e03f196ed5c5c3116a45a6254a8d0ac28b15f9c8311d111d` |
| test/bc3bd5d pure | `5a89c448d471f16bed277e1608df802945cc5cded869e45985575798c0dce36b` |

All 72 DEM-sampler row sets differ between test and b17. Twelve DEM
contents differ in merged probability last bits. Frame rows and both
global random states agree. For q=5, seed=0, merge=True, mechanism 1,
test yields `0x1.f851eb851eb86p-5` and b17 yields
`0x1.f851eb851eb85p-5`. The existing changelog documents the earlier DEM
stream and exact-probability changes. No baseline was changed here.

## Prototype and measurement

Biased class-noise channels fall out of the native fused compiler into
Python noise-row, splitting and detector-coefficient construction. The
prototype reuses the existing exact class splitter and expands its rows
inside the existing native fused call. It introduces no persistent/global
cache; temporary resolver state is per call and native scratch remains
covered by the existing reentrant lease.

Timing uses job 63212446 on nid005722, CPU 0, single-threaded environments,
fresh processes and five interleaved rounds. One outer lock on
`/tmp/sdim-bench.lock` covers each round; locks are never nested.
Warm means a warmed interpreter with a **fresh input object**, not a
cached-object call. Cold means the first setup after imports, not process
startup. The observed floor is the minimum process median, not a proven
lower bound.

Full measurements and final validation are recorded in
`$HOME/sdim-wp7-val/reports/stream-fused.md` and its `.d` directory.
No production speed claim is made from the prototype.
