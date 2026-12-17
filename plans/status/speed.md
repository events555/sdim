# Speed lead status

Last updated 2026-12-17 07:35 UTC by the speed lead (session_012n4FDwfsNpUfhrCiZeE2ST).

## Goal

sdim faster than xtim on every cell of the xtim grid: frame_sample and dem_sample first (packed
against packed, and sdim's default one-byte output against xtim's default bit-packed output), then
DEM build, DEM compile and frame compile, then first calls. Keep every win against Stim and
QuickQudits. Merge speed-xtim into wp7-release-2.0 when done, after an independent review.

## Setup that every measurement here uses

- Machine: cloud VM, Intel Xeon family 6 model 167, 4 vCPUs, AVX-512, 15 GB, Linux 6.18, Python
  3.13.18. Benchmarks pinned to CPU 3 with taskset. Ratios are only compared within one container.
- xtim at its only upstream commit 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0 (xtim 4.4.0, engine
  xtim-engine-19), built three ways into /root/venv-xtim-{gcc,clang,lto}: gcc 13.3 with setup.py's
  flags (-O3 -funroll-loops -march=native -ffp-contract=off), clang 18.1.3 with the same flags, gcc
  with -flto=auto added. Every cell compares sdim with the fastest of the three builds.
- Stim 1.16.0 + PyMatching 2.4.0 in /root/venv-stim; QuickQudits 20094b0 in /root/venv-qq.
- Grids run from a frozen git worktree with its own Release build of sdim._native (the editable
  install must not change under a running grid).

## How to rerun

```bash
# build the native module of a worktree at COMMIT and run everything there
/root/grid/run_after.sh COMMIT LABEL grid large q stim qq
# win counts and ratio tables against the fastest xtim build
python benchmarks/compare/review/speed_grid_report.py RUN.jsonl [RERUN.jsonl ...]
python benchmarks/compare/review/speed_grid_report.py --before BASE.jsonl --after HEAD.jsonl
python benchmarks/compare/review/speed_grid_report.py --before BASE-q.jsonl --after HEAD-q.jsonl --sdim-only
```

`benchmarks/compare/review/speed_grid.py` is the driver: per circuit, xtim build 1, sdim's six
steps, xtim build 2, sdim's packed samplers at xtim's batch, xtim build 3; p = 0.001 and 0.01;
`--sizes` for larger circuits, `--q` for sdim alone at other prime q. `run_after.sh` and the
worktree build script live in /root/grid and the lead's scratchpad, not in the repository. Their
steps are the commands above plus `cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`,
`cmake --build build`, and copying `build/_native*.so` into the worktree's `sdim/`.

## Baseline (sdim 32e5c9e, this container)

Data: `benchmarks/compare/results/speed/baseline*.jsonl.gz` (later files replace steps of earlier
ones; the p = 0.01 `dem` cells and rotated d=13 p = 0.01 were rerun from the frozen baseline after a
mixed build). Stim: `benchmarks/compare/results/speed/stim-base/`.

Warm wins, p = 0.001 / p = 0.01 (38 circuits each):

| Step | Output | p = 0.001 | p = 0.01 |
|---|---|---:|---:|
| build | default | 38 | 38 |
| dem | default | 19 | 19 |
| frame_compile | default | 34 | 35 |
| frame_sample | default | 4 | 18 |
| frame_sample | packed | 22 | 25 |
| dem_compile | default | 22 | 30 |
| dem_sample | default | 2 | 0 |
| dem_sample | packed | 6 | 0 |

First calls in a warm process (harness "first"), wins at p = 0.001 / 0.01: build 10 / 10, dem
17 / 17, frame_compile 29 / 32, frame_sample 0 / 24, dem_compile 21 / 21, dem_sample 27 / 36.

Stim suite on this container: 148/192 default warm wins (build 23, dem 23, frame_compile 0,
frame_sample 24, dem_compile 9, dem_sample 24, decoder_compile 21, decode 24, each of 24).
QuickQudits baseline: rerunning (the container restarted during the first run).

## Done (on speed-xtim)

- 5dc864c, b052a98, 3b3971c: grid driver, report script, baseline data.
- 850313b: biased (class-key `pauli_probs`) channels build their DEM on the native store path.
  The native noise rows read class-key tables through `sdim.dem._class_rows`, one row per
  subgroup, and the split is cached by table content. Models unchanged (checked at q = 2, 3, 5,
  65537, 2147483629).
- d4226bf: shared qudit ints and no unused gate column in the native noise rows.
- 1ff3910: exact merge of probabilities by double-double arithmetic when the rounding is certain
  (integer path otherwise), checked against exact rationals on 400k pairs.
- Effect on DEM build (biased, p = 0.001, against the baseline's xtim): rotated d=9 18.4 -> 6.6 ms
  (xtim 7.6), rotated d=13 54 -> 19 ms (26.0), repetition d=81 98 -> 27 ms (36.6), repetition d=9
  2.2 -> 0.29 ms (0.38). All 19 lost DEM build cells win in spot checks; the full grid comes later.
- Local test suites on speed-xtim 1ff3910: native 6337 passed, numba-only 5894 passed.

## In progress

| Worker | Session | Branch | Scope |
|---|---|---|---|
| DEM sampler | session_012n4FDvMEggK4YmMgADyJE1 | speed-dem-sampler | new default DEM stream: mechanism-major walk (sdim/dem_chain.py and C++), exact-p chains, all CompiledDemSampler features on it; dem_compile |
| Frame sampler | session_012n4FDv9QY65agRQkdcHfvG | speed-frame-sampler | EventRunner (native/src/frame_events.cpp) on the same stream; early result rotated d=19 biased packed 3172 -> 2190 ns |
| First calls | session_012n4FDvbWfHYniEzpRfUpgh | speed-first-calls | first calls of all six steps, warm frame_compile losses |

## Next steps, in order

1. Run the extended baselines (rotated d = 21, 23, 25; repetition d = 121, 161) and the q > 2
   baseline from the frozen baseline worktree (queued in /root/grid/queue_base.sh), and the
   QuickQudits baseline.
2. Review and merge each worker branch into speed-xtim as it lands, and rerun the grid after each.
3. Regenerate benchmarks/fingerprints.json once after the stream changes. Add CHANGELOG [2.0.0]
   lines for the DEM sampler stream, and for the frame stream if it changes.
4. Final grid, Stim and QuickQudits on one container. COMPARISON.md top section (and the q/d
   notation fixes in that file), RELEASE-READINESS.md row D5, CHANGELOG.
5. Independent review session of speed-xtim. Then merge into wp7-release-2.0 with git merge -m,
   tell the ship lead, report to the planner.

## Open questions

- Output buffer reuse (asked the planner at 07:25). Default one-byte output on the largest circuits
  costs more in page zeroing alone (0.14-0.17 ns/byte) than xtim's whole packed call (repetition
  d=81, rotated d=19 DEM). Without a bounded output pool those default cells stay lost.
- The frame worker's container cannot clone xtim, so the lead measures its branch.
