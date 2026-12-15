# Fresh DEM setup investigation: b17 (`81ec04d`)

## Disposition

**No optimization is shipped.** Three byte-exact prototypes failed the
required performance gate: at least 5% on the target with non-overlapping
spread, and no compared cell more than 2% slower. Production code remains
identical to b17; this branch adds measurement and compatibility evidence.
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
Two subsequent proposals are retained beside it as
`proposed-class-local.patch` and `proposed-class-pooled.patch`. None is an
accepted optimization.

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

Sampler setup includes compilation and one shot. SDIM uses its default
unpacked output; Stim/xtim use their adapter's packed output. This is not
a packed-versus-packed sampling comparison. Competitor medians come from
the earlier five-round b17/Stim/xtim sweep, not from the later candidate
A/B runs.

## Results

The machine-readable [results.csv](results.csv) gives every measured
cell's warm/cold medians, full process-median spread and observed floor.
No rounds were discarded.

| Prototype | Biased fresh DEM gain | Sampler setup regressions | Disposition |
|---|---:|---:|---|
| Class fusion, existing scratch reuse | 34.10-58.81% in all 19 cells | Up to 41.97% | Rejected |
| Per-call class scratch (six-cell probe) | 34.32-50.58% in five biased cells | 12.55-24.44% in three large cells | Rejected |
| Class fusion plus pooled sampler temporaries | 34.66-59.69% in all 19 cells | Up to 32.75%; 29 cells exceed 2% | Rejected |

Each stated DEM gain has non-overlapping five-process-median spreads.
Plain DEM regressions also exceeded 2% in four original-prototype cells
and one pooled-prototype cell. Pooled scratch has the existing 64 MiB
thread-local/reentrant lease guard, tested with nested calls and four
simultaneous callback-bearing threads; it is not an unguarded cache.

For example, warm fresh rot-17 biased DEM setup was 175.21 ms in b17
and 91.93 ms with original fusion, versus xtim 66.00 ms. Its sampler
setup regressed from 12.06 to 17.12 ms, versus xtim 13.38 ms. The
end-to-end reduction cannot excuse the separate setup regression.

At rot-19 biased, the original constructor incurred approximately 1131
minor page faults per warm call, versus mostly zero in b17. Local and
pooled scratch reduced faults but did not remove the timing regression.
Allocation lifetime is a contributing factor, not a complete proven
explanation. No process-wide allocator settings were changed.

## Validation and remaining losses

- Original native wheel: 6182 passed, 40 skipped, including a full rerun
  after the final C++ ownership cleanup. Pure wheel: 5729 passed, 493 skipped.
- Pooled variant: 6183 passed, 40 skipped; targeted pure rerun 84 passed,
  242 skipped. The extra test is native-only; Python production code is
  unchanged from the fully tested pure wheel.
- Both variants: four fingerprint modes passed against the unchanged b17
  baseline; XLIBM 1/2 each reported 1726 equal, 0 changed after clean
  compileall; shared/unshared stress had no mismatches or errors.
- All 46 timed cells, three seeds and four modes matched b17 for models,
  sampler/frame rows, pickle bytes and global RNG states (digest
  `e014edf213b9f1d2ae7a250bf9e3c599e67c2ab2aa650f1251413d0afb6a42cb`).
- A 35-case error/pickle oracle matched test, b17 and both variants;
  GCC's MSVC syntax emulation passed. Real MSVC/AppleClang runtime testing
  was not available.

b17 won 23/24 fresh DEM cells versus Stim and 19/38 versus xtim;
sampler setup won 14/24 and 29/38 respectively. The CSV records a
numerical observed floor for every remaining loss. These are observed
minima, not claims that faster implementations are impossible.

Biased DEM losses include Python class/noise splitting and public
mechanism/dictionary materialization; xtim exports compact text instead.
The tiny plain DEM loss includes Python validation and model construction.
Sampler losses remain in native plan construction over Python mechanism
objects and allocation, especially repetition codes. Further work must
improve these without changing outputs or process-wide allocator policy.

Full raw measurements, scripts, retained patches and archive checksums are recorded in
`$HOME/sdim-wp7-val/reports/stream-fused.md` and its `.d` directory.
