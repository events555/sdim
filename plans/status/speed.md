# Speed lead status

Last updated 2026-12-17 19:00 UTC by the speed lead (session_012n4FDwfsNpUfhrCiZeE2ST).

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
QuickQudits on this container: 128/128 (build 23, tableau_run 26, frame_compile 23, frame_sample 28,
measure_sample 28; worst ratio 0.45). Data in `benchmarks/compare/results/speed/qq-base/`.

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
- d6f1f93: COMPARISON.md uses q for the dimension and d for the distance throughout (the harness's
  report strings changed; generated sections regenerated from the committed summaries, numbers
  unchanged; fairness_lint clean).
- d0aca29: release head de217c5 merged. fe4b532, 079a949: Stim and QuickQudits baselines.
- 789c69a: baselines for larger circuits (rotated d=21..25, repetition d=121, 161) and q > 2.
- d8ad376: release head f0a38c3 merged.
- `speed_grid_report.py --first` counts first calls (commit after fe4b532).

- 852ee8b, 63f77e8, ad7b7f0: the frame worker's event runner speedups (same stream), cherry-picked
  (its merge commit c42b7e5 stays out). Both suites passed (native 6431, numba-only 5971),
  fingerprints 994 equal in 5 modes, independent review found nothing blocking.
- Intermediate grid at ad7b7f0 (`benchmarks/compare/results/speed/mid1-ad7b7f0.jsonl.gz`), warm wins
  p = 0.001 / 0.01: build 38 / 38, dem 38 / 38 (baseline 19 / 19), frame_compile 34 / 35,
  frame_sample default 4 / 27, packed 36 / 35 (baseline 22 / 25), dem_compile 24 / 32,
  dem_sample default 2 / 0, packed 10 / 0. First calls: build 11 / 10, dem 22 / 23, frame_compile
  30 / 32, frame_sample 0 / 24, dem_compile 17 / 28, dem_sample 27 / 36.

## In progress

All four workers stopped at each usage limit (03:55-07:20, 07:58-12:20, 14:00-17:50 UTC) and were
restarted at 18:15.

| Worker | Session | Branch | State at 18:15 |
|---|---|---|---|
| DEM sampler | session_012n4FDvMEggK4YmMgADyJE1 | speed-dem-sampler | 20d936e. The chain walk is THE DEM stream (sample, compile_sampler fast or not, sample_detectors(method="dem")), all CompiledDemSampler features on it, C++ byte-identical to numba on every ISA; MagicSampler moved onto it (_draw, _rotate_rows). Its numbers: rotated d=9 biased p=0.001 packed 35 ns / dense 62 (xtim 104); rotated d=19 dep p=0.01 packed 3540 (xtim 7576). Next: full suites, q > 2 regression fix, tuning at both p, pool adoption (zero per block in the walk), fast return_fired (parity lead's hot spot), merge plan with magic-parity's dem.py/magic.py changes. |
| Frame sampler | session_012n4FDv9QY65agRQkdcHfvG | speed-frame-sampler | 7fd4710 measured here: packed wins 36/38 (p=0.001) and 35/38 (p=0.01) against clang xtim (baseline 22, 25); dense 5/38, 27/38. Packed losses left: biased repetition d=27/81 (2x; 10/11 of the events are Z flips no detector sees, and the frame stream must draw them). Now building a new frame stream (per-group chains over gate x shot, keyed per block, as the DEM walk) behind a flag; expected about 5 ns/event against 20 now. 2da04b0: streaming stores on warm pages. Must revert 7a2bc9e. Its merge commit c42b7e5 must not reach speed-xtim: take its work by cherry-pick. |
| First calls | session_012n4FDvbWfHYniEzpRfUpgh | speed-first-calls | d49ca46. d4b7a08 (biased frame setup on the native store path, repetition d=3 frame_compile 595 -> 165 us), cheaper detector parse, lazy imports, hand-written dataclass methods (first build 5.2 -> 3.1-4.0 ms). Next: native EventModel.build. |
| Output pool | session_012n4FDxbzk82fgWrU5XGqjJ | speed-output-pool | 916eda9. SDIM_OUTPUT_POOL=0 plain numpy, =fresh fresh mmap per call; docs/installation.md and CHANGELOG line; frame rep81 biased dense 3183 -> 2508 ns pool on; output_zeros pools only up to 32 MiB (a memset of a reused 256 MiB buffer made the DEM walk 1.7x slower). Next: final suites, ASan, CI, then independent memory review and merge. |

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

## Decisions

- Output buffer pool approved by the planner (07:26) with six conditions: bounded (one buffer per
  size class, 512 MB cap), capsule-return only after the last view dies, thread-safe, cleared in a
  forked child, SDIM_OUTPUT_POOL=0 opt-out documented, identical bytes, tests including an ASan run
  and an independent memory review, and COMPARISON.md showing affected default cells pool-on and
  pool-off.
- No moving work out of the harness's timer (eager imports, GC pauses that only defer a
  collection, adapter changes). frame_sample first calls include sdim's lazy frame setup, which
  xtim does before the timer; that stays and is written down.
- Don't merge wp7-release-2.0 into speed-xtim while its CI is red (planner, 12:56). Release head
  f0a38c3 merged at 18:15 (d8ad376) once green.
- Biased frame setup: keep d4b7a08 (first calls) over 7a2bc9e (frame worker, to be reverted).
- Frame stream redesign approved (18:15): the old stream can't beat xtim on biased repetition codes.
- Merge commits with default messages (c42b7e5 on speed-frame-sampler) must not reach speed-xtim;
  eef3646 on speed-xtim predates the rule and stays.

## Copilot

`plans/status/copilot.md` lists one open task from this lead: native macOS and Windows timings of
the speed grid at the final head.

## Open questions

- The magic sampler: speed-dem-sampler moved it onto the new DEM walk while magic-parity changed
  the old magic walk in dem.py; the DEM worker proposes how the two merge (asked 18:15).
- Workers' containers mostly cannot clone xtim; the lead measures their branches.
