# Benchmark fairness review (bench-review, branch `wp7-bench-review`)

Subject: `benchmarks/compare/` and `benchmarks/COMPARISON.md` at origin/wp7-bench-wp76 (cb9b9d1).
Scripts: `benchmarks/compare/review/` on `wp7-bench-review`.

Limits of this review:
- No new absolute timings were taken. The timing run on node 63198523 stayed queued behind other streams on `/tmp/sdim-bench.lock`, so I cancelled it.
- Cached-vs-fresh figures below are ratios measured on a heavily loaded correctness host (load about 296). They are indicative only and not publishable.
- The sdim wheel used was b12a. The benchmark used b9. I assume the caching semantics are identical.
- Not reviewed in detail: `report.py`, `suite_stim/xtim/quickqudits.py` job sizes, the COMPARISON sections after line 665, and whether the import latency is reported.

## (a) Verdicts per family

| Family | Verdict | Evidence |
|---|---|---|
| build (stim, xtim, QQ) | FAIR WITH CAVEAT | The Stim/xtim "build" is mostly the harness's own text writer. Parsing is about 6% of it (17 of 256 µs). `Circuit.append` per instruction is far slower, so text-then-parse is the sensible path. sdim's build also includes the IR walk. Caveat: say that build measures harness text emission plus parse. |
| dem | UNFAIR (optimistic for sdim) until re-timed | The warm row reuses one Circuit object, so the per-object caches hit. A fresh circuit is about 1.7-1.8x slower. |
| frame_compile (Stim, xtim) | UNFAIR (optimistic for sdim) | The warm row reuses one Circuit, and a fresh one is about 2.7-3.1x slower. Competitors recompile from text on every call. The xtim "38/38 wins" is cache-inflated, because sdim loses 27/38 first calls. The Stim loss (0/24, 2.79-10.4x) is understated by about 3x. |
| dem_compile | FAIR WITH CAVEAT | The cache effect is only about 1.1-1.2x, but the 15/24 win count is borderline, so re-time with fresh objects. |
| decoder_compile | FAIR WITH CAVEAT | The cache effect is about 1.1-1.3x, and 22/24 is borderline in places. Stim's time excludes its decomposition, which is reported in `extra`. sdim's includes its own, which is conservative for sdim. |
| frame_sample, dem_sample vs Stim | FAIR | The harness uses the faster of Stim's packed and unpacked forms. |
| frame_sample, dem_sample vs xtim | FAIR WITH CAVEAT | There is no sdim `bit_packed=True` row anywhere. The comparison is sdim uint8 against xtim packed, which is the "2/38 wins" row. The brief requires the like-for-like packed row. |
| decode | FAIR WITH CAVEAT | sdim and Stim use different matching graphs (see (d)). pymatching packed vs unpacked differs by only 1-3%, so there is no Stim handicap. |
| QuickQudits rows | FAIR WITH CAVEAT | The documented batch API with numba is used, with JIT first-call handled separately. `frame_sample` includes the harness's NumPy `detector_values`, so `measure_sample` is the clean comparison. QQ has no reset or DEM, so circuits use the fresh-ancilla form. 3 cells at d ≥ 65537 are "memory" and are not counted. |
| tableau default vs array API | FAIR | They are reported separately, and the seeded M columns matched. |
| first call and import latency | CANNOT TELL | I did not verify that import latency appears. |
| statistics and process | FAIR WITH CAVEAT | Median of 5 with 1 warm-up, taskset on core 0, and skips listed as statuses (not dropped). Steps within a job share one process, so "fresh process per cell" is not strictly true. |

## (b) What each adapter times

| Step | sdim | Stim | xtim | QuickQudits |
|---|---|---|---|---|
| build | IR walk to Circuit | IR walk, text, `stim.Circuit` parse | IR walk, text, xtim parse | IR walk, tableau build |
| dem | `to_dem` on a reused Circuit (**cache hit**) | `detector_error_model` | n/a | n/a |
| frame_compile | frame compile on a reused Circuit (**cache hit**) | `compile_sampler` or `compile_detector_sampler` | `compile_twirl_sampler(text, selfcheck=0)`, which includes text parsing | n/a |
| frame_sample | sampler call, uint8 by default, and the reference sample is sdim-only work | sample with `bit_packed`, taking the faster form | `sample(status=False, compute_cspace=False)`, packed, threads=1, reseeded each call | `sample_measurements_noisy_pf` batch plus NumPy `detector_values` |
| dem_compile / dem_sample | compile on the same DEM object (cache hit); DEM sampler | the same operations on a fresh compile | `XdemSampler` | n/a |
| decoder_compile / decode | includes sdim's own DEM decomposition; `decode_shots` | pymatching built from `decompose_errors=True` (decomposition excluded); `decode_batch` | n/a | n/a |

## (c) Defects and proposed fixes

1. **Warm compile rows hit sdim caches** (`adapters/sdim_adapter.py`, `step_dem`, `step_frame_compile`, `step_dem_compile`, `step_decoder_compile`, about lines 150-240).
   - Cause: the same Circuit or DEM object is reused on every repetition.
   - Fix: build a fresh `to_sdim(ir)` outside the timer for each repetition. Report three rows: cold (first call), fresh-object, and warm-cached. Re-time the dem, frame_compile, dem_compile and decoder_compile families, and update the summary and win counts. `review/cache_check.py` demonstrates this.
2. **No sdim packed row.**
   - `suite_*.py` never sets `options["sampler_settings"]={"bit_packed":True,...}`, although the adapter supports it.
   - Fix: add packed frame_sample and dem_sample jobs, and compare against xtim and Stim with them.
3. **Hand-written summary table** (COMPARISON.md, about lines 51-70).
   - Fix: generate it from `review/recount.py`, or add a check that fails when the table differs from the recount.
4. **Shared process across steps.**
   - Later steps can inherit caches and heap state from earlier steps.
   - Fix: run each step in a fresh process for the first-call rows, or label them as "in a warm process".
5. **Decode graph mismatch** is not flagged next to the timings.
   - Fix: add a caveat, or time sdim with Stim's decomposed graph.

## (d) Correctness cross-checks

Setup: 400k shots each. I compared the sdim frame sampler and the sdim DEM sampler against a Stim frame sampler on the same text circuit. `max|z|` is the largest z-score across the circuit's detectors.

| Circuit | sdim frame vs Stim, max\|z\| | sdim DEM vs Stim, max\|z\| | Bonferroni threshold |
|---|---|---|---|
| rot5 (120 detectors) | 2.48 | 2.95 | about 4.1 |
| rep9 (80 detectors) | 3.08 | 2.01 | about 4.1 |
| unrot3 (36 detectors) | 2.07 | 2.23 | about 3.9 |

All cells are consistent with Stim.

Observable rates (sdim frame / sdim DEM / Stim):

| Circuit | sdim frame | sdim DEM | Stim |
|---|---|---|---|
| rot5 | 0.2299 | 0.2307 | 0.2298 |
| rep9 | 0.1127 | 0.1136 | 0.1137 |
| unrot3 | 0.1164 | 0.1159 | 0.1168 |

Decoders on identical syndromes (100k shots):

| Circuit | Predictions that differ | sdim logical failures | Stim logical failures |
|---|---|---|---|
| rot5 | 204 | 1445 | 1443 |
| unrot3 | 182 | 2367 | 2417 |
| rep9 | 1 | 6 | 7 |

- The matching graphs differ (sdim decomposes the hyperedges itself), but the logical error rates are near-equal.
- COMPARISON.md already reports the McNemar differences.
- sdim `decode_shots` does no same-input caching: the same array took 29.6 ms and a copied array 30.2 ms.

## (e) Recomputed win/loss counts

`review/recount.py` reproduces every COMPARISON.md headline count exactly, including the ranges and first-call losses. A win is sdim/other < 1, and statuses other than ok are excluded.

| Tool | Step | Wins | First-call losses |
|---|---|---|---|
| stim | build | 24/24 | 10 |
| stim | dem | 24/24 | 2 |
| stim | frame_compile | 0/24 | 24 |
| stim | frame_sample | 24/24 | 24 |
| stim | dem_compile | 15/24 | 11 |
| stim | dem_sample | 24/24 | 1 |
| stim | decoder_compile | 22/24 | 11 |
| stim | decode | 19/24 | 20 |
| xtim | build | 38/38 | 8 |
| xtim | dem | 38/38 | 20 |
| xtim | frame_compile | 38/38 | 27 |
| xtim | frame_sample | 2/38 | 25 |
| xtim | dem_compile | 35/38 | 10 |
| xtim | dem_sample | 2/38 | 8 |
| QuickQudits | build | 23/23 | 0 |
| QuickQudits | tableau_run | 26/26 | 0 |
| QuickQudits | frame_compile | 23/23 | 4 |
| QuickQudits | frame_sample | 28/28 | 5 |
| QuickQudits | measure_sample | 28/28 | 0 |

The counts are arithmetically right. The issue is what the sdim side measured (defect 1), not the counting.

## (f) Caveats to print next to the headline numbers

- Warm compile and dem rows for sdim reuse cached objects, so they are optimistic. Fresh-object timings are about 1.1-3x slower, and the cold first-call figure is the honest one. The xtim frame_compile "38/38" and the dem wins must not be quoted without this.
- sdim's frame_sample and dem_sample are compared as uint8 against xtim's bit-packed output, and no packed sdim row exists. The 2/38 should be reported as "unpacked vs packed".
- decode compares different matching graphs. Logical error rates are equal within binomial error, but predictions differ on about 0.2% of shots.
- The Stim build row includes the harness's text-writing time.
- QuickQudits frame_sample includes NumPy detector derivation, so quote measure_sample instead.
- Steps share a process within a job.
- First-call rows are separate and show sdim losing many cells (for example 24/24 against Stim frame_compile, and 27/38 against xtim).

## (g) Follow-up: remaining items and the lint

### g1. `report.py`
- It only formats: `cell()` prints median (min - max) or the status, `index()` keeps the last record per (tool, key, step), `exponent_rows` fits log t against log L (at least 3 points, ok cells only). I found no filtering or re-weighting of values.
- `step_table` shows a missing record as "not run" and a non-ok one as its status, so skipped cells stay visible.
- The summary table of COMPARISON.md is not generated by it (see defect 3). `review/fairness_lint.py` now checks it.

### g2. Job sizes (suite_stim / suite_xtim / suite_quickqudits)
- Same circuits and p = 0.001, noise dep, 1 thread for both tools in every speed sweep. The per-shot batch rule is shared (about 1 s per call, min 4096, max 2^20 shots), so the shot count does not favour either tool. Correctness runs use 10^6 shots at p = 0.01 (xtim, Stim) and 20k shots at d > 2 (QuickQudits).
- Distances are not identical across suites: rotated L up to 21 (Stim) vs 19 (xtim), unrotated 17 vs 13, repetition 101 vs 81. This is documented as "bounded by sdim's per-call steps", i.e. the sweep stops where sdim's compile steps take seconds. This favours sdim: sdim's slowest regime is cut off, and exponent fits are over a small L range.
- **Finding, decode:** the sdim/Stim decode ratio rises towards 1 with L (rotated: 0.68 at L=11, 0.79 at 17, 0.945 at 21; unrotated 0.65 at 9, 0.92 at 17; repetition goes the other way, 0.94 at L=17 falling to 0.475 at L=101). The 19/24 decode wins therefore shrink with L on surface codes, and a loss at L above 21 is likely. Print this next to the decode headline.
- **Finding, sampling:** the sdim/Stim ratio for frame_sample is 0.03-0.05 at L=3-5 but 0.16-0.18 for all L from 7 (rotated and unrotated), and 0.027-0.1 at repetition L=5-17 before settling at 0.108. The reported range 0.073-0.524 and the "24/24" are therefore dominated by small circuits. A wins range from larger L (about 0.17 for surface, 0.11 for repetition) is the representative one. I could not explain the jump between L=5 and L=7 without timing it (batch-size cap or Stim format choice are candidates); the bench session should check it.
- QuickQudits: surface L up to 13, repetition up to 25, q up to 2^31-19. Sizes look unfavourable to nobody, but d >= 65537 cells (3 per tool) are memory-limited and excluded from the counts, correctly stated.

### g3. Import latency
- Not reported in COMPARISON.md. "First call" tables start timing inside the step, after the harness has imported the tool (adapters import at module or step start), so package import time (sdim, Stim, xtim, QuickQudits and Numba/Matplotlib lazy imports) is outside every table except QuickQudits' lazy Matplotlib/Numba note. The brief's figures (sdim about 290 ms, Stim about 77 ms) live in reports/startup.md, not in COMPARISON.md. Proposed fix: add one row "import + first trivial call" per tool, measured with fresh `python -c` processes.

### g4. COMPARISON.md after line 665
- Structure (First call, Fitted exponents, Plots, xtim d = 2 section, QuickQudits sections, Tableau run, "Cells that are not numbers") is consistent with the raw rows: the tables are generated from the records by report.py, and the only hand-written numbers are the summary table and prose, which the lint covers (summary) or which I checked by recount (counts in prose, for example "36 of 38" xtim sampler losses = 2/38 wins).
- Fitted exponents are quoted for sdim against Stim with sdim's sampling exponent worse (surface frame_sample 2.66 vs 2.16, dem_sample 2.96 vs 2.23; rotated d=2): this is shown, not hidden, but it conflicts with the unqualified "sdim wins every warm sampling comparison" if L grows. Ratios are flat 0.16-0.18 above L=7 in the data, so the exponent difference comes from the small-L points. Say so.

### g5. `review/fairness_lint.py`
- Read-only, no timing, no lock. Run `python3.11 benchmarks/compare/review/fairness_lint.py` (needs Python 3.7+; `--skip-table` for the adapter check only). Exit status 1 on any problem.
- Check 1 (AST): in `sdim_adapter.py`, `step_dem`, `step_frame_compile`, `step_dem_compile`, `step_decoder_compile` must not time a lambda that closes over an object from `_circuit/_dem/_program/_dem_sampler/_decoder/ctx.get` built outside it. A `to_sdim(...)` or `*_fresh` call inside the timed callable passes.
- Check 2: every summary row (wins/compared, ratio range to the printed digits, first-call losses) must equal the `recount.py` output.
- Current result on cb9b9d1: check 2 passes for all 19 rows; check 1 fails 4 times, exactly the cache-reuse defect: lines 196 (dem), 207 (frame_compile), 233 (dem_compile), 257 (decoder_compile).
- No timings were taken for this follow-up (none were needed).
