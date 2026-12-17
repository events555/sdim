# Speed lead status

Last updated 2026-12-17 23:30 UTC by the speed lead (session_012n4FDwfsNpUfhrCiZeE2ST).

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

All four workers stopped at each usage limit (03:55-07:20, 07:58-12:20, 14:00-17:50, 19:20-23:00
UTC) and were restarted at 23:05.

| Worker | Session | Branch | State at 23:05 |
|---|---|---|---|
| DEM sampler | session_012n4FDvMEggK4YmMgADyJE1 | speed-dem-sampler | 2df18ba. Chain walk as the DEM stream in C++ and numba; q > 2 regression fixed (20d936e); stream starts with blocks of 1, 1, 2, ..., 128 shots so sample(1) walks one shot (0970283); dense rows streamed to memory. Its grid on 20d936e: packed loses 2/76 (repetition d=3 p=0.001), dense loses all 38 at p=0.001 and wins all 38 at p=0.01, dem_compile loses 38/76. Next: dense p=0.001 with the pool, repetition d=3, fired lists, the two test gaps the external tester found. MagicSampler goes back to its speed-xtim version (see Decisions); the port moves to an unmerged branch speed-magic-port. |
| Frame sampler | session_012n4FDv9QY65agRQkdcHfvG | speed-frame-sampler | 7bfb293: block-keyed chain stream behind SDIM_FRAME_CHAIN, q = 2 detectors walk only the groups a column sees, packed kernels on it. Blocker from the external tester: under the flag q > 2 bypasses EventRunnerQ (5 native routing tests fail, q > 2 detectors 3.0-6.7x slower) and q = 2 raw measurement sampling is 35-42% slower. Told to keep q > 2 on the current stream unless a native q > 2 chain runner is at least as fast, and not to slow measurement sampling. Delivers by cherry-pick onto a branch cut from speed-xtim (c42b7e5 stays out). Q1 (one correctly rounded rounding per derived split rate) and Q2 (optional NoiseModel.table_probs) answered yes. |
| First calls | session_012n4FDvbWfHYniEzpRfUpgh | speed-first-calls, then speed-first-calls-2 | Done at 697a1d1 (native EventModel.build parts, regex-free class words, lazy loads, written-out dataclass methods). Merge into speed-xtim under test here (both suites and fingerprints running). Its estimates: first-call wins build 10/10 -> 17/14, frame_compile 29/32 -> 34/33; warm frame_compile 34/35 -> 37/37. Next: fresh-interpreter import cost (sdim.program 22 ms), warm frame_compile at repetition d=3. |
| Output pool | session_012n4FDxbzk82fgWrU5XGqjJ | speed-output-pool | 2652fe2. Asked to finish the six conditions and report (suites, ASan, CI, pool on/off timings); then an independent memory review and merge. |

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

- MagicSampler stays on its current stream in 2.0 (23:05, proposed to the parity lead): the xtim
  grid has no magic step and the old DEM kernels stay in sdim/dem.py, so speed-xtim changes nothing
  in sdim/magic.py or the magic tests. The DEM worker's port waits on branch speed-magic-port.
- The sdim adapter's versions() keeps importing numba (23:05). The first-calls worker measured that
  the import leaves about 8,600 objects for a gen1 collection inside some timed first call
  (frame_compile first calls 0.85x without it). The harness stays as it was for every earlier grid;
  COMPARISON.md will say so.
- Frame chain stream: q > 2 keeps the current stream and EventRunnerQ unless a native q > 2 chain
  runner is at least as fast; measurement sampling must not slow down; the flag stays off until the
  candidate passes correctness, qudit scaling and the sampling comparisons.

## Copilot

`plans/status/copilot.md` lists one open task from this lead (task 5): native macOS and Windows
timings of the speed grid at the final head. Reviewed at 23:20: `assist-speed-portability` (43c4739,
adapters without load averages, peak RSS in MiB on macOS; no timed call touched) and
`assist-sampling-gate` (ad31c14, opt-in checker of complete grids). Both merge into speed-xtim after
the current suite run.

## Open questions

- The parity lead has not yet answered the proposal to leave MagicSampler out of speed-xtim.
- Workers' containers mostly cannot clone xtim; the lead measures their branches.
