# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at d = 2. QuickQudits handles
prime d, so it is compared at prime d up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

The timings were measured with `--quiet-machine` on a 2-core machine with no other job running:
the load average stayed between 0.6 and 1.05, which is the run itself. An earlier run under a load
of 3 to 8 gave ratios that differ from these by a factor of 2 or more at some steps; an earlier
quiet run on older code matched this one within 10% in 98% of the timing cells. The correctness
results do not depend on the load.

Every number below comes from one command, run from the repository root with the sdim
environment active:

```bash
export PYTHONPATH=$PWD:$PWD/shepherd/src
# Each other tool's Python (these paths are this machine's; see compare/README.md)
export COMPARE_PYTHON_STIM=/root/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/root/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/root/venv-qq/bin/python
python benchmarks/compare/run.py --quiet-machine --timeout 600   # every suite, full size
python benchmarks/compare/run.py --quick --quiet-machine         # smoke run of every step, about 5 minutes
```

A tool whose Python is not given gets the status `unavailable` in every cell.

A full run rewrites the sections between the `BEGIN suite` and `END suite` markers below. The
rest of this file (summary, method, deviations) is written by hand. `--report-only
--update-report` rebuilds the tables from the summaries in `compare/results/` without running
anything. See
[`compare/README.md`](compare/README.md) for the harness, its options and how each tool's
environment is installed.

## Summary

**Correctness.** Every comparison agrees:

- sdim agrees with stim and with xtim at d = 2 on detector and observable statistics and on its
  detector error models, mechanism by mechanism. It also agrees with stim on logical error rates
  with the same decoder (xtim has no decoder).
- sdim agrees with QuickQudits at d = 3, 5, 7, 257 and 1031 on detector and measurement
  statistics.
- Both sdim and QuickQudits give deterministic noiseless circuits up to d = 2147483629.

The table under "Correctness at a glance" gives the error bars.

Where each tool is ahead, at the sizes run here:

- **stim (d = 2) is faster than sdim at every step except DEM sampling**, and building the DEM
  at the largest rotated code is a tie. By step, sdim / stim over the 24 circuits of the speed
  sweep:
  - building the circuit: 2.4 to 12 times
  - building the DEM: 0.999 to 19.7 times. The gap closes as L grows: on the surface codes
    stim's DEM build grows as L^3.6 and sdim's as L^2.9 to L^3.1, and at rotated L = 21 sdim is
    faster by 0.1%.
  - compiling the circuit sampler: 126 to 932 times
  - sampling the circuit: 1.4 to 9.9 times, against stim's faster output form
  - compiling the DEM sampler: 4.5 to 27 times
  - building the decoder: 8.3 to 24.5 times
  - decoding: 2.9 to 12.6 times. This times shepherd's decoder, wrapper included, against
    stim's DEM decoded by PyMatching's `decode_batch`. These two ratios predate shepherd's
    `decode_batch` path at q = 2 and its check-matrix graph build; see "Later decoder
    measurements" below.

  sdim is ahead at one step. Sampling from the detector error model, sdim is 1.9 to 3.5 times
  faster in all 24 circuits, against stim's faster output form.
- **xtim (d = 2) is faster than sdim at every step it has**, in all 38 circuits of the speed
  sweep. By step, sdim / xtim:
  - building the circuit: 2.5 to 11.3 times
  - building the DEM: 2.7 to 16.5 times
  - compiling the circuit sampler: 1.8 to 7.9 times
  - sampling the circuit: 2.2 to 141 times
  - compiling the DEM sampler: 1.7 to 17.2 times
  - sampling the DEM: 2.3 to 16.2 times

- **Later decoder measurements** (not a rerun of this suite). The `decoder_compile` and `decode` ratios above were measured when shepherd still called PyMatching once per shot and built its graph one `add_edge` call at a time. With `decode_batch` at q = 2, the check-matrix build and the certified decoding below, the same adapters (`step_decoder_compile`, `step_decode` on up to 2**20 shots, dep noise at p = 0.001; median of 3, one fresh process per row, 1 thread, shared 2-core host) gave, before (the batch decoder alone) / after / stim + PyMatching 2.4.0:

  | circuit | decoder_compile before | after | stim | decode before | after | stim |
  |---|---|---|---|---|---|---|
  | repetition L=3 | 0.250 ms | 0.033 ms | 0.029 ms | 31 ns | 23 ns | 26 ns |
  | repetition L=5 | 0.336 ms | 0.053 ms | 0.069 ms | 61 ns | 28 ns | 52 ns |
  | repetition L=11 | 0.789 ms | 0.165 ms | 0.294 ms | 254 ns | 74 ns | 214 ns |
  | repetition L=17 | 1.40 ms | 0.364 ms | 0.676 ms | 621 ns | 184 ns | 507 ns |
  | rotated L=3 | 0.402 ms | 0.114 ms | 0.289 ms | 84 ns | 37 ns | 68 ns |
  | rotated L=5 | 1.36 ms | 0.449 ms | 1.93 ms | 598 ns | 247 ns | 446 ns |
  | rotated L=11 | 10.4 ms | 4.49 ms | 27.6 ms | 8.45 us | 4.87 us | 6.39 us |
  | rotated L=17 | 40.1 ms | 20.9 ms | 107 ms | 38.0 us | 21.8 us | 26.7 us |
  | unrotated L=3 | 0.624 ms | 0.142 ms | 0.561 ms | 158 ns | 71 ns | 115 ns |
  | unrotated L=5 | 2.02 ms | 0.738 ms | 3.63 ms | 1.22 us | 503 ns | 865 ns |
  | unrotated L=11 | 18.9 ms | 10.0 ms | 52.3 ms | 17.7 us | 9.93 us | 12.7 us |
  | unrotated L=17 | 77.1 ms | 44.2 ms | 219 ms | 79.3 us | 52.7 us | 54.2 us |

  The default decoder gives its graph 65 fault ids so that PyMatching reads the observables off the same shortest paths as shepherd's per-shot lift, which keeps its predictions identical to that lift, and makes PyMatching trace paths instead of XORing 64-bit masks. At q = 2 the default decoder now predicts without PyMatching every shot whose least-weight matching an LP-dual certificate proves unique (`shepherd.decoders._certify.presolve`), decodes the rest on a graph with 64-bit observable masks, keeps each shot that `_certify.certify` proves the 65-fault-id graph would predict the same, and decodes only the others again; predictions are unchanged. Under dep1 and biased surface-code noise the observables are not a coboundary of the graph, so `presolve` predicts only shots matched wholly to the boundary, and the certificates also require every pair's paths to be shorter than half the shortest cycle of nonzero observables (`_certify._odd_cycle`, searched up to 16 median edges). Syndromes reach PyMatching bit-packed (`decode_batch(bit_packed_shots=True)`), as `presolve` packs them, and the build reads the model's lines into edges in C++ (`native/src/dem_edges.cpp`, numba without the extension). A shot with no tied paths is certified from its pair distances alone, and the certificate tables (up to 0.7 s to build at L = 17) are built only once the shots decoded so far or still to decode pay for them, so a first call is no slower than the plain decoder. The build reads the model into PyMatching's check-matrix columns in one C++ call (`graph_columns`). The `after` column is from a later run with all of this (decoder_compile at every row, decode at L = 11 and 17; the other decode cells are unchanged from the run before). `presolve` finds its dual by coordinate ascent on each cluster of nearby events (exactly by dynamic programming up to 8 events), checks it against every listed pair and the balls' radii, and re-lists an event's whole ball where a pair breaks it; it solves about 86% of the shots at rotated L = 17 (16 us a shot) and 72% at unrotated L = 17 (33 us), so the default decoding now beats stim at every L = 11 and 17 cell (unrotated L = 17 only narrowly, 0.97 times). The build reads rank-4 mechanisms (which `auto` turns into generator edges, as at every rotated and unrotated L) in C++ as well, byte-identical to the numba path that stays the fallback, and shepherd runs the native build path once at import so that the first builds after it are warm. The decoder_compile `after` column is from a later run with this; it beats stim at every row but repetition L = 3 (0.033 against 0.028 ms in this harness, which times the first few calls; what is left there is PyMatching's loader, about 8 us, and the cold Python steps around one C++ call). `fast=True` gives PyMatching one fault id per observable, as stim does, and may break minimum-weight ties differently.

  `presolve` now runs in sdim's C++ extension (`sdim._native.decode_presolve`; same shots, same predictions, same shots left to PyMatching). On another host (one idle core of an AMD EPYC 7763, the same adapters, median of 7 interleaved rounds of fresh processes, before = the build without it):

  | circuit | decode before | after | stim |
  |---|---|---|---|
  | rotated L=17 | 16.2 us | 12.7 us | 20.7 us |
  | unrotated L=11 | 7.11 us | 5.34 us | 10.3 us |
  | unrotated L=17 | 38.9 us | 32.2 us | 42.7 us |
  | repetition L=3 | 28.0 ns | 28.0 ns | 23.2 ns |

  At repetition L = 3 the decoder keeps `decode_batch` on 65 fault ids for the whole run: its certificate tables (about 0.19 s to build in a fresh process, mostly numba loading its kernels) do not pay for themselves within the run. decoder_compile at repetition L = 3 was 46.6 us against stim's 28.6 us on that host (15 rounds), the same before and after.

  The circuit sampler gap grows with L: on the surface codes sdim's sampling time grows as about
  L^3.46 to L^3.54 and xtim's as about L^2.63 to L^2.77, and on the repetition code as L^2.2
  against L^1.0 to L^1.2. sdim's DEM build and DEM sampler set-up have the smaller exponents on
  the surface codes (L^2.85 to L^3.1 against xtim's L^3.1 to L^3.5), so those gaps narrow as L
  grows.

  xtim has no raw measurement sampler and no decoder of its own. It runs T gates on qubits only,
  and sdim runs them at odd prime d only, so no T-gate circuit runs in both.
- **sdim is faster than QuickQudits at every step except building the circuit at small d.**
  QuickQudits' time divided by sdim's (above 1, sdim is faster):
  - Building the circuit: QuickQudits is faster in 14 of the 15 cells of the L sweep at d = 3
    (0.41 to 0.86 times sdim's time) and at d = 5 to 31 (0.61 to 0.67 times). sdim is faster at
    rotated L = 11 (2.0 times) and from d = 127 on, because QuickQudits' build grows with d: 1.4
    times at d = 127, 81 times at d = 1031.
  - Running the tableau once: QuickQudits takes 3.3 to 14 times sdim's time at d = 3, and 11 to
    40 times at L = 5 for d = 5 to 2147483629.
  - Compiling the circuit sampler: 1.4 to 6.5 times at d = 3, 1080 times at d = 1031.
  - Sampling the circuit: QuickQudits is 43 to 79 times slower per shot at d = 3 (L = 3 to 25),
    and 2500 times slower at d = 1031.
  - Sampling without noise: QuickQudits is 15 to 20 times slower per shot at every d up to
    2147483629.
  - Scaling: sdim's time does not grow with d at any step (fitted exponents 0.00 to 0.05 in d).
    QuickQudits' noisy steps grow as d^0.5 to d^0.9 (the tableau run as d^0.06).
  - Its noisy circuits at d >= 65537 do not fit in memory, because it stores a dense table of d^2
    probabilities per noise channel. A pre-check estimated over 550 GB, so these cells were not
    attempted; the tables list them as `memory`.
  - QuickQudits has no detector error model, no detectors and no decoder interface. It also has
    no reset and no two-qudit noise, so this comparison uses circuits with fresh ancillas and
    one-qudit noise.
- **Only sdim** covers detector error models, DEM sampling and decoding at d > 2. None of the
  other tools has these at d > 2, so those steps are sdim-only in the QuickQudits tables.

## Correctness at a glance

The statistics checks are two-proportion z-tests of sdim against the other tool on:
- every detector's and observable's non-zero rate,
- every pair's joint non-zero rate,
- at 2 < d <= 16, every non-zero value of every detector,
- at d > 2, the joint values of every pair: the rate of D_i + c D_j != 0 (mod d), for every c in
  1..d-1 at d <= 16 and for c = 1, -1 and 2 at larger d. These catch a sign or joint-value error
  that leaves every rate and every joint non-zero rate unchanged, such as negating every other
  detector (`compare/test_compare.py` checks that this case fails).

Columns and pairs that are zero on both sides are not tested. Each comparison uses a Bonferroni
threshold at a family-wise level of 1e-3 over all its tests. The columns are:
- `resolution`: the standard error of the difference between two rates, at the median rate of
  the tested columns.
- `detectable`: `(threshold + 1.96) x resolution`, the difference in a rate near that median that
  its own test detects with probability about 97.5%. A difference of `threshold x resolution`
  is detected only about half the time.

| Check | Circuits | Verdict | Shots each side | Error bars |
|---|---|---|---|---|
| sdim circuit sampler vs sdim DEM sampler (suite `sdim`) | 54 circuits: repetition, rotated, unrotated at L = 3; d = 2, 3, 5, 7, 65537, 2147483629; noise dep, biased, dep1; p = 0.01 | 54 of 54 agree over 75,978 tests; largest \|z\| / threshold 0.98 (see below) | 10^6 | resolution 2.9e-4 to 5.9e-4 (detectable 1.8e-3 to 4.1e-3) |
| The same, rerun of the closest circuit (repetition L = 3, d = 2, biased) with 11 seeds | 1 circuit | 11 of 11 agree; largest \|z\| / threshold 0.95 | 4 x 10^6 | resolution 1.4e-4 (detectable 8.9e-4) |
| sdim vs stim, statistics (3 pairs: frame/frame, DEM/DEM, sdim DEM/stim frame) | 18 circuits: 3 codes x 3 noises at L = 3 and 5, p = 0.01 | 54 of 54 agree; largest \|z\| 4.77 over 261,720 tests (global threshold 5.89) | 10^7 at L = 3, 10^6 at L = 5 | L = 3: resolution 0.9e-4 to 1.6e-4 (detectable 5.6e-4 to 1.1e-3); L = 5: 3.0e-4 to 5.5e-4 (detectable 2.0e-3 to 4.0e-3) |
| sdim DEM vs stim DEM, mechanism by mechanism | the same 18 circuits | 18 of 18 identical symptom sets | - | probabilities differ by at most 5.3e-16 absolute, 6.7e-14 relative |
| Logical error rate, both tools' shots decoded by PyMatching 2.4.0 on stim's decomposed DEM | 6 circuits (3 codes at L = 3 and 5) | 6 of 6 agree (\|z\| <= 2.62, threshold 3.76) | 10^6 | Wilson 95% half-widths 0.7e-4 to 3.0e-4 on rates 0.0014 to 0.024 |
| sdim vs xtim, statistics (4 pairs: xtim twirl vs sdim frame, xtim twirl vs sdim DEM, DEM vs DEM, xtim twirl vs xtim DEM) | 12 circuits: 3 codes x noise dep and biased at L = 3 and 5, p = 0.01 | 48 of 48 agree; largest \|z\| 4.95 over 232,640 tests (global threshold 5.87) | 10^6 | resolution 2.9e-4 to 4.9e-4 (detectable 1.8e-3 to 3.6e-3) |
| sdim DEM vs xtim DEM, mechanism by mechanism | the same 12 circuits | 12 of 12 identical symptom sets | - | at most 1.7e-16 absolute, 1.3e-15 relative |
| sdim vs QuickQudits, detector and measurement statistics | repetition, rotated, unrotated at L = 3 and 5; d = 3, 5, 7, 257 and 1031; noise dep1 and biased | 52 of 52 noisy comparisons agree over 592,512 tests; largest \|z\| / threshold 0.86 | 3 x 10^5 at d = 3 (10^5 at L = 5); 10^5 otherwise | resolution 1.4e-4 to 2.1e-3 (detectable 1.0e-3 to 1.6e-2) |
| Noiseless determinism, sdim and QuickQudits | every noiseless tableau run of the suite (3 codes, L = 3 to 25, d = 3 to 2147483629) and frame-sampler batches at d = 3, 65537, 1000003, 2147483629 | 104 of 104 all zero, 52 per tool (and the 26 noiseless statistics comparisons agree) | 1 shot per tableau run, 2 x 10^4 frame shots | exact |
| Translation of the circuit into QuickQudits, op by op | 49 builds | 49 of 49 equal (gates, qudits, noise tables) | - | exact |

**The closest sdim self-check.** The repetition L = 3, d = 2, biased circuit came closest to
its threshold: max |z| 4.15 against 4.24, with a mean z^2 of 2.32 over its 45 tests. The suite
reruns this circuit (group `recheck` of the sdim suite) at 4 x 10^6 shots per sampler, with the
original seed and with seeds 1 to 10. All 11 runs agree, with max |z| 1.82 to 4.04 against 4.24
and mean z^2 0.64 to 1.96, and the worst tests of the 11 runs fall on 10 different pairs of
columns. At 4 x 10^6 shots a test detects a difference of 8.9e-4 in a rate near the median with
probability about 97.5%, against 1.8e-3 at 10^6. The stim suite compared each of sdim's samplers
with stim's on the same circuit at 10^7 shots, and both agree (max |z| 2.30 and 2.03 against
4.24). The first run was therefore a fluctuation. Its 45 tests share 9 columns, so one column
that deviates raises many z values together.

**Where fewer than 10^7 shots were used.** The target was 10^7 shots per tool for the stim
marginals and correlations. This was reached at L = 3 for all 9 stim circuits. At L = 5, and for
xtim and QuickQudits, the shots were cut to what fits in minutes on this machine. At 10^6 shots
the resolution is about 3e-4 to 5.5e-4, so one test detects a difference in a detector rate of
about 2e-3 to 4e-3 with probability about 97.5%.

**What the stim logical error rate check found.** The verdict decodes both tools' shots with
PyMatching on stim's decomposed DEM. All six agree, and the closest is rotated L = 3 with
z = +2.62 against a threshold of 3.76. sdim's shots are also decoded by shepherd's decoder, which
decomposes sdim's hyperedges itself; against stim this gives z from -1.94 to +3.14. On the same
sdim shots, McNemar's test of the two decoders shows that shepherd's decoder fails less often on
the unrotated and repetition codes at L = 3 (z = -10.9 and -12.7; 693 against 1164 and 151
against 467 shots where only one decoder fails), and a little more often on the rotated code
(z = +1.6 at L = 3, +2.6 at L = 5). These differences come from the decoders' matching graphs,
not from the samplers.

## Method

### Circuits

There is one tool-neutral description of each circuit: `benchmarks/compare/circuits.py`. Every
tool's circuit is written from it, so all tools run the same gates in the same order. The circuits
are:

- **Repetition code** memory, checks Z_i Z_{i+1}^-1.
- **Rotated surface code** memory, Z basis: L x L data qudits, L x L - 1 checks.
- **Unrotated surface code** memory, Z basis: L x L + (L - 1) x (L - 1) data qudits.

The surface codes' CX orders keep the circuit distance at L. Each memory runs L rounds, and each
round measures every check into an ancilla (SUM gates, and H / H_INV around the X checks). The
detectors are:
- the Z checks of round 0,
- the change of every check between consecutive rounds,
- the Z checks recomputed from the final data measurement, against their last outcome.

The one observable is the logical Z.

At d > 2 the X checks carry coefficients +1 and -1, arranged so that every overlap with a Z check
sums to 0 mod d, so the checks commute at every d. At d = 2 these are the usual circuits. The
tests in `compare/test_compare.py` need no external tool. They check:
- that the checks and the logical Z commute at d = 2, 3, 5, 7 and 65537 (L = 2 to 5),
- the detector counts and records,
- noiseless determinism in sdim at d = 2, 3, 5 and 65537,
- the sdim writer op by op, and the stim text.

When the harness was written, two more properties were checked once with stim: the circuit
distance is L at d = 2 (`shortest_graphlike_error`, L = 2 to 5), and the qubit and detector
counts equal those of `stim.Circuit.generated`.

The noise models are:

| Noise | Where it goes |
|---|---|
| `dep` | stim's generated-circuit noise: DEP1(p) on the data at the start of each round and after every H, DEP2(p) after every CX, X error p after every reset and before every measurement |
| `dep1` | the same with DEP1(p) on each qudit of a two-qudit gate instead of DEP2 (QuickQudits has no two-qudit noise) |
| `biased` | `dep` (or `dep1`) with every DEP1(p) replaced by a Pauli channel with p_Z = p eta / (1 + eta), p_X = p_Y = p / (2 (1 + eta)), eta = 10. At d > 2, p_X is spread over the X^a, p_Y over the X^a Z^b with a, b non-zero, and p_Z over the Z^b |

`fresh_ancillas=True` gives every round its own ancillas, each reset right before its first use.
The QuickQudits comparison needs this form, because QuickQudits has no reset. See its section
below for the details.

### Steps

| Step | What is timed |
|---|---|
| `build` | IR to the tool's circuit object (per call) |
| `dem` | detector error model from the circuit (per call) |
| `frame_compile` | circuit sampler set-up; its first call holds any compile or JIT (per call) |
| `frame_sample` | detector and observable samples from the circuit sampler (per shot) |
| `measure_sample` | measurement samples from the circuit sampler (per shot) |
| `tableau_run` | one full tableau simulation (QuickQudits suite; per call) |
| `dem_compile` | DEM sampler set-up (per call) |
| `dem_sample` | detector and observable samples from the DEM sampler (per shot) |
| `decoder_compile` | decoder built from the DEM (per call) |
| `decode` | decoding sampled detectors (per shot) |

Each suite section says which call of each tool implements each step.

### Fair-comparison rules

- **One thread per tool.** The runner sets `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`,
  `RAYON_NUM_THREADS` and the other usual thread variables to 1, and xtim's samplers are called
  with `threads=1`.
- **Separate processes and environments.** Each tool runs in its own Python environment, through
  an adapter process that the runner drives over a JSON protocol on its standard input and
  output. No tool is patched, and none of their code is copied into this repository.
- **Compile and JIT time are reported apart.** The first call of each step is timed and reported
  in the "first call" tables.
- **Median and spread.** A cell is the median of 5 timed calls after one untimed warm-up, with
  the minimum and maximum in parentheses.
- **Per-shot batches.** Per-shot steps grow the batch until one call takes about 1 s and holds at
  least 4096 shots. A fixed cost per call is therefore spread over many shots, as in real use;
  sdim's samplers rerun a reference shot on every call. A batch holds at most 2^20 shots and at
  most 2^28 values: the shot limit is lowered to 2^28 over the circuit's widest record
  (measurements, or detectors plus observables), the same for every tool, so that a fast sampler
  on a large circuit does not hit the memory limit.
- **Limits per cell.** Each cell has a timeout of 600 s and a memory limit of 2048 MB per
  adapter. The runner checks both every 0.5 s, kills an adapter that goes past either limit and
  restarts it for the next step.
- **Everything is a table entry.** A cell that does not produce a number shows a status, and the
  reason is listed under its table:
  - `not supported`: the tool has no equivalent of the step, or cannot express the circuit.
  - `refused`: the tool raised for one of its documented limits.
  - `memory`: the adapter went past the memory limit, or the cell was not attempted because a
    pre-check estimated more memory than the machine has (QuickQudits' noisy cells at
    d >= 65537: over 550 GB).
  - `error`, `timeout`, `crashed`.
  - `blocked`: an earlier step it needs failed.
  - `unavailable`: the tool's environment is missing.
- **Sweeps.** The suites sweep in L, and in d where a tool accepts d > 2, including d = 65537,
  1000003 and 2147483629.
- **Fitted exponents.** These are least-squares slopes of log time against log L (or log d) over
  the sizes that ran.

### Machine

| | |
|---|---|
| CPU | AMD EPYC 9V74 80-Core Processor, 2 cores visible |
| Memory | 7641 MB |
| OS / Python | Linux, Python 3.12.3 in every environment |
| Threads | 1 per tool |
| Load average | 0.6 to 1.05 over the full run (the run itself, with no other job) |
| Duration of the full runs | sdim self-check 4.4 min, stim 26.5 min, xtim 11.4 min, QuickQudits 40.6 min; `--quick` for all four 4.7 min (every verdict agrees, no error or timeout) |

### Versions

| Tool | Version | Environment |
|---|---|---|
| sdim | 1.4.0, this checkout (see "Which code" below) | `/root/sdim-venv`: numpy 2.5.5, numba 0.68.1, pymatching 2.4.0 (for shepherd's decoder) |
| stim | 1.16.0 from PyPI; the wheel loads `stim._stim_sse2` on this CPU | `/root/venv-stim`: pymatching 2.4.0, numpy 2.5.5 |
| xtim | 4.4.0 (engine `xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`, which the summaries record as `xtim_commit` (PyPI has 4.3.0 only), MIT licence | `/root/venv-xtim`: numpy 2.5.5 |
| QuickQudits | 1.0.1, installed from commit `20094b0bb533ca8a32b0199ca92ac95e31a46415`, which the summaries record as `quickqudits_commit`, with the `numba` and `plot` extras (arXiv 2603.23641), Apache-2.0 licence | `/root/venv-qq`: numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2, sympy 1.14.0 |

`compare/README.md` gives the install commands of each environment. The paths are this machine's;
the runner takes each tool's Python from `--python TOOL=PATH` or `COMPARE_PYTHON_<TOOL>`.

### Which code

Every table below comes from one full run, `run.py --quiet-machine --timeout 600`, of all four
suites at commit 3dfe6ec. That commit has the sdim and shepherd code of `test` at 14d95ec and the
harness committed with this report. Each suite's header names the commit, and its summary in
`compare/results/` records it as `sdim_commit`. The runner reads it from the checkout's HEAD and
sets `sdim_dirty` when `sdim/`, `shepherd/src` or `benchmarks/compare` (outside `results/`) have
uncommitted changes. It was false for every suite of this run.

The other commits named in this section are on the branch where the harness was developed, not
in the history of `test`. The previous version of this report used a full run at ea24424, with
the sdim and shepherd code of `test` at 3f80dee, on the same machine under the same load; its
correctness results are identical to this run's, and its timing medians are within 10% of this
run's in 98% of the cells. Earlier versions used full runs at commits 6c36dc8, daa50a0, 63d124b and 0b1879c,
with the sdim and shepherd code of `test` at 85ea26f. Those runs had no joint-value tests, no
same-decoder logical error rate and no reruns of the closest circuit. A full run at 1eab851 was
stopped during its third suite: without the cap on values per batch (see "Fair-comparison
rules"), four of sdim's `dem_sample` cells on the largest circuits went past the memory limit.
Every check of its first two suites (sdim and stim) agreed. An independent review re-ran
`run.py --quick` on commit 8bab5b0 (sdim and shepherd of `test` at c1934a4), and 18 of 18
statistical comparisons agreed.

`run.py --quick` on the code of this run ran every step of every suite, and every check agreed:
- sdim self-check: 18 of 18, and 2 of 2 reruns;
- stim: 18 of 18 statistical comparisons, 6 of 6 DEMs and 3 of 3 logical error rates;
- xtim: 12 of 12 statistical comparisons, 3 of 3 DEM line sets and 3 of 3 decompositions;
- QuickQudits: 10 of 10 statistical comparisons, 16 of 16 determinism checks and 6 of 6
  op-by-op translations.

No cell had an error or a timeout.

## Deviations and limits

- **One run on one 2-core machine.** Most cells are tight (the median cell's maximum is within
  about 2% of its median), but about 5% of the timing cells have a maximum more than 1.5 times
  their median, and close ratios can flip. An earlier run under a load of 3 to 8 showed this:
  there sdim's DEM build beat stim's in 5 of 24 circuits and one xtim `dem_compile` cell, and
  here it wins one of them, rotated L = 21, by 0.1%.
- **Fewer than 10^7 shots** outside stim at L = 3. See "Correctness at a glance" for the
  resolution reached.
- **The QuickQudits circuits differ from the stim and xtim ones.** QuickQudits has no reset and no
  two-qudit noise, so its comparison runs the `fresh_ancillas=True` circuits with noise `dep1`,
  `biased` and none. Its noisy cells at d >= 65537 have the status `memory`. They are not
  attempted: a pre-check estimates its dense d^2 noise tables at 550 GB or more, and the reason
  gives the size. It has no DEM, detectors or decoder, so its detector values are computed from
  its records with NumPy inside the timed call.
- **No op-by-op check for xtim.** xtim does not expose its parsed instructions, so its translation
  is checked by its qubit, measurement and detector counts and by the statistics. stim (from the
  instruction list) and QuickQudits (from its circuit object) are checked op by op.
- **Two decoders in the stim logical error rate check.** sdim's shots are decoded twice, both
  times with PyMatching 2.4.0:
  - by shepherd's decoder, built from sdim's undecomposed DEM: shepherd decomposes the
    hyperedges itself and, at q = 2, calls PyMatching's `decode_batch` on the whole block;
  - by `pymatching.Matching.from_detector_error_model` on stim's decomposed DEM, with
    `decode_batch`. This is the decoder stim's shots get.

  The verdict uses the second, so it compares the two samplers under one decoder. The table
  gives both rates. The `decode` timing rows time shepherd's decoder, wrapper included, against
  stim's PyMatching call. Making shepherd's matching graph the same as stim's decomposition is
  out of scope here.
- **Output formats differ.** stim's and xtim's samplers return bit-packed bytes, and sdim's return
  one byte per value. The stim tables also time stim's unpacked form and compare sdim with the
  faster of the two. The xtim tables add `numpy.unpackbits` in their own column.
- **T gates are not timed.** xtim runs T gates on qubits and sdim runs them at odd prime d, so no
  circuit runs in both. The xtim section compares what each supports and how each builds its
  extended DEM, from their documentation and code.

## Open points

These were seen in the results and not investigated:

- **sdim's lead in DEM sampling.** sdim's DEM sampler is 1.9 to 3.5 times faster than stim's in
  all 24 circuits. Whether part of this lead is a cache effect of how the cells are timed (the
  same compiled sampler and batch size on every call) was not checked.
- **sdim's tableau run grows as L^4.2** on the rotated code at d = 3, as fast as QuickQudits'
  (L^4.2) and faster than sdim's other steps on the same circuits (L^2.8 to L^3.4). Under load
  the fit gave L^4.5.

## Results by suite

`benchmarks/compare/run.py` writes the four sections below from the summaries in
[`compare/results/`](compare/results/), one `<suite>.json` per suite. A summary holds the run's
header (machine, load average, threads, timeout, tool versions and commits, sdim commit,
whether the timings are provisional), the suite's analysis (every verdict, rate and z value) and
one row per cell (status, median, minimum, maximum, first call, seed, repeats, batch target).
The plots are there too. A run's raw data (every timed repeat, the per-detector statistics and
the DEM lines) is not kept: the runner writes it to `compare/results/raw/`, which git ignores.
`run.py --report-only` remakes these sections, and a `.md` and `.csv` file per suite, from the
summaries alone.

## sdim: circuit sampler against DEM sampler

Every other comparison relies on sdim's two samplers agreeing, so this suite checks them against
each other on the same statistics, at d = 2 to 2147483629.

<!-- BEGIN suite:sdim -->
Run 2026-12-11T03:53:04 to 2026-12-11T03:57:27: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 0.6/0.9/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 3dfe6ec67585.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 3dfe6ec

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-dep-p0.01 | agree | 45 | 2.42 | 4.24 | 1.00 | 1,000,000 | 0.0650 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | agree | 45 | 4.15 | 4.24 | 2.32 | 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep1-p0.01 | agree | 45 | 2.84 | 4.24 | 1.18 | 1,000,000 | 0.0687 | 3.6e-04 | 2.2e-03 |
| repetition-L3-r3-d3-dep-p0.01 | agree | 135 | 2.47 | 4.48 | 0.61 | 1,000,000 | 0.0715 | 3.6e-04 | 2.3e-03 |
| repetition-L3-r3-d3-biased10-p0.01 | agree | 135 | 2.88 | 4.48 | 1.72 | 1,000,000 | 0.0435 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d3-dep1-p0.01 | agree | 135 | 2.59 | 4.48 | 1.04 | 1,000,000 | 0.0736 | 3.7e-04 | 2.4e-03 |
| repetition-L3-r3-d5-dep-p0.01 | agree | 225 | 3.13 | 4.59 | 1.12 | 1,000,000 | 0.0772 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d5-biased10-p0.01 | agree | 225 | 2.74 | 4.59 | 1.62 | 1,000,000 | 0.0436 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d5-dep1-p0.01 | agree | 225 | 2.22 | 4.59 | 0.51 | 1,000,000 | 0.0780 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-dep-p0.01 | agree | 315 | 2.70 | 4.66 | 1.32 | 1,000,000 | 0.0797 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-biased10-p0.01 | agree | 315 | 3.05 | 4.66 | 2.04 | 1,000,000 | 0.0439 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d7-dep1-p0.01 | agree | 315 | 2.47 | 4.66 | 0.80 | 1,000,000 | 0.0803 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d65537-dep-p0.01 | agree | 153 | 2.26 | 4.51 | 0.81 | 1,000,000 | 0.0861 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d65537-biased10-p0.01 | agree | 153 | 3.04 | 4.51 | 2.22 | 1,000,000 | 0.0438 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d65537-dep1-p0.01 | agree | 153 | 1.56 | 4.51 | 0.51 | 1,000,000 | 0.0868 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-dep-p0.01 | agree | 153 | 2.24 | 4.51 | 0.84 | 1,000,000 | 0.0861 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-biased10-p0.01 | agree | 153 | 3.22 | 4.51 | 2.37 | 1,000,000 | 0.0438 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d2147483629-dep1-p0.01 | agree | 153 | 1.62 | 4.51 | 0.46 | 1,000,000 | 0.0868 | 4.0e-04 | 2.6e-03 |
| rotated-L3-r3-d2-dep-p0.01 | agree | 325 | 2.65 | 4.67 | 1.01 | 1,000,000 | 0.1096 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | agree | 325 | 2.81 | 4.67 | 0.84 | 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep1-p0.01 | agree | 325 | 2.63 | 4.67 | 0.84 | 1,000,000 | 0.1329 | 4.8e-04 | 3.2e-03 |
| rotated-L3-r3-d3-dep-p0.01 | agree | 975 | 3.20 | 4.89 | 0.88 | 1,000,000 | 0.1260 | 4.7e-04 | 3.2e-03 |
| rotated-L3-r3-d3-biased10-p0.01 | agree | 975 | 3.51 | 4.89 | 0.72 | 1,000,000 | 0.0675 | 3.5e-04 | 2.4e-03 |
| rotated-L3-r3-d3-dep1-p0.01 | agree | 975 | 3.38 | 4.89 | 0.85 | 1,000,000 | 0.1489 | 5.0e-04 | 3.4e-03 |
| rotated-L3-r3-d5-dep-p0.01 | agree | 1,625 | 3.08 | 4.99 | 0.92 | 1,000,000 | 0.1409 | 4.9e-04 | 3.4e-03 |
| rotated-L3-r3-d5-biased10-p0.01 | agree | 1,625 | 3.94 | 4.99 | 0.64 | 1,000,000 | 0.0679 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d5-dep1-p0.01 | agree | 1,625 | 3.09 | 4.99 | 1.26 | 1,000,000 | 0.1633 | 5.2e-04 | 3.6e-03 |
| rotated-L3-r3-d7-dep-p0.01 | agree | 2,275 | 3.52 | 5.05 | 1.02 | 1,000,000 | 0.1474 | 5.0e-04 | 3.5e-03 |
| rotated-L3-r3-d7-biased10-p0.01 | agree | 2,275 | 3.31 | 5.05 | 0.86 | 1,000,000 | 0.0684 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d7-dep1-p0.01 | agree | 2,275 | 3.15 | 5.05 | 0.65 | 1,000,000 | 0.1702 | 5.3e-04 | 3.7e-03 |
| rotated-L3-r3-d65537-dep-p0.01 | agree | 1,225 | 3.99 | 4.93 | 1.30 | 1,000,000 | 0.1657 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d65537-biased10-p0.01 | agree | 1,225 | 2.50 | 4.93 | 0.59 | 1,000,000 | 0.0685 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d65537-dep1-p0.01 | agree | 1,225 | 3.32 | 4.93 | 0.99 | 1,000,000 | 0.1900 | 5.5e-04 | 3.8e-03 |
| rotated-L3-r3-d2147483629-dep-p0.01 | agree | 1,225 | 3.73 | 4.93 | 1.19 | 1,000,000 | 0.1655 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d2147483629-biased10-p0.01 | agree | 1,225 | 3.67 | 4.93 | 0.89 | 1,000,000 | 0.0685 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d2147483629-dep1-p0.01 | agree | 1,225 | 3.26 | 4.93 | 0.94 | 1,000,000 | 0.1901 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | agree | 703 | 3.03 | 4.82 | 1.01 | 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | agree | 703 | 2.91 | 4.82 | 0.99 | 1,000,000 | 0.0648 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep1-p0.01 | agree | 703 | 2.99 | 4.82 | 1.01 | 1,000,000 | 0.1521 | 5.1e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-dep-p0.01 | agree | 2,109 | 3.17 | 5.04 | 0.63 | 1,000,000 | 0.1357 | 4.8e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-biased10-p0.01 | agree | 2,109 | 3.09 | 5.04 | 0.95 | 1,000,000 | 0.0658 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d3-dep1-p0.01 | agree | 2,109 | 3.60 | 5.04 | 0.99 | 1,000,000 | 0.1719 | 5.3e-04 | 3.7e-03 |
| unrotated-L3-r3-d5-dep-p0.01 | agree | 3,515 | 3.62 | 5.13 | 1.14 | 1,000,000 | 0.1532 | 5.1e-04 | 3.6e-03 |
| unrotated-L3-r3-d5-biased10-p0.01 | agree | 3,515 | 3.39 | 5.13 | 1.05 | 1,000,000 | 0.0662 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d5-dep1-p0.01 | agree | 3,515 | 3.26 | 5.13 | 0.97 | 1,000,000 | 0.1891 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d7-dep-p0.01 | agree | 4,921 | 3.72 | 5.20 | 1.27 | 1,000,000 | 0.1613 | 5.2e-04 | 3.7e-03 |
| unrotated-L3-r3-d7-biased10-p0.01 | agree | 4,921 | 3.54 | 5.20 | 0.91 | 1,000,000 | 0.0666 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d7-dep1-p0.01 | agree | 4,921 | 3.18 | 5.20 | 0.91 | 1,000,000 | 0.1975 | 5.6e-04 | 4.0e-03 |
| unrotated-L3-r3-d65537-dep-p0.01 | agree | 2,701 | 2.87 | 5.08 | 0.88 | 1,000,000 | 0.1825 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d65537-biased10-p0.01 | agree | 2,701 | 3.59 | 5.08 | 0.71 | 1,000,000 | 0.0668 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d65537-dep1-p0.01 | agree | 2,701 | 2.74 | 5.08 | 0.75 | 1,000,000 | 0.2221 | 5.9e-04 | 4.1e-03 |
| unrotated-L3-r3-d2147483629-dep-p0.01 | agree | 2,701 | 3.34 | 5.08 | 1.05 | 1,000,000 | 0.1826 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d2147483629-biased10-p0.01 | agree | 2,701 | 3.05 | 5.08 | 0.95 | 1,000,000 | 0.0668 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d2147483629-dep1-p0.01 | agree | 2,701 | 2.77 | 5.08 | 0.77 | 1,000,000 | 0.2221 | 5.9e-04 | 4.1e-03 |

The closest comparison of the first full run, repetition-L3-r3-d2-biased10-p0.01, run again with the default seed and 10 other seed(s) at 4,000,000 shots each (the seed is the base seed of both samplers): 11 of 11 agree.

| seed | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| 12345 | agree | 45 | 2.00 | 4.24 | 0.74 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 1 | agree | 45 | 3.00 | 4.24 | 1.64 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 2 | agree | 45 | 4.04 | 4.24 | 1.42 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 3 | agree | 45 | 2.21 | 4.24 | 1.02 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 4 | agree | 45 | 2.67 | 4.24 | 1.02 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 5 | agree | 45 | 1.82 | 4.24 | 0.68 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 6 | agree | 45 | 1.82 | 4.24 | 0.64 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 7 | agree | 45 | 2.13 | 4.24 | 1.16 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 8 | agree | 45 | 2.88 | 4.24 | 1.37 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 9 | agree | 45 | 3.64 | 4.24 | 1.96 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 10 | agree | 45 | 2.25 | 4.24 | 1.05 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
<!-- END suite:sdim -->

## stim at d = 2: sdim against stim

<!-- BEGIN suite:stim -->
Run 2026-12-11T03:57:27 to 2026-12-11T04:23:55: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 3dfe6ec67585.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 3dfe6ec
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.12 (0.96) | 3.61 (1.30) | 2.34 (0.89) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 2.72 (0.92) | 2.62 (0.85) | 3.32 (0.99) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.30 (0.83) | 2.79 (1.09) | 2.70 (0.73) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.75 (1.12) | 3.23 (0.96) | 2.71 (0.93) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.30 (1.02) | 3.34 (0.90) | 3.37 (1.20) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.19 (0.89) | 3.12 (0.98) | 3.50 (1.00) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.49 (0.75) | 1.59 (0.53) | 2.09 (0.84) | 0.0652 | 1.1e-04 | 6.8e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.92 (1.27) | 1.98 (0.68) | 2.01 (0.88) | 0.0688 | 1.1e-04 | 7.0e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.30 (0.98) | 3.04 (1.15) | 2.03 (0.83) | 0.0430 | 9.1e-05 | 5.6e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.04) | 3.83 (0.99) | 3.84 (0.98) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.06 (1.12) | 3.83 (1.01) | 3.96 (1.08) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.03) | 4.66 (0.99) | 4.72 (1.01) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 3.74 (1.00) | 3.84 (0.95) | 3.64 (0.93) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.74 (1.02) | 4.77 (1.05) | 3.94 (0.98) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.36 (1.00) | 3.73 (1.00) | 4.48 (1.01) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.87 (0.86) | 3.01 (0.94) | 3.18 (1.02) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.73 (0.77) | 3.42 (1.09) | 3.29 (0.87) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 3.70 (1.24) | 2.64 (0.77) | 3.54 (1.15) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 261,720 tests is 4.77; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.1e-16 | 6.4e-15 | agree |
| rotated L=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 5.0e-16 | 8.2e-15 | agree |
| rotated L=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated L=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.5e-16 | 6.8e-15 | agree |
| unrotated L=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.4e-16 | 8.2e-15 | agree |
| unrotated L=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.5e-16 | 6.7e-14 | agree |
| repetition L=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.3e-17 | 6.1e-15 | agree |
| repetition L=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.0e-16 | 8.1e-15 | agree |
| repetition L=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated L=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.1e-16 | 6.8e-15 | agree |
| rotated L=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 5.3e-16 | 8.2e-15 | agree |
| rotated L=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated L=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.5e-16 | 6.8e-15 | agree |
| unrotated L=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.4e-16 | 8.2e-15 | agree |
| unrotated L=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.5e-16 | 6.7e-14 | agree |
| repetition L=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.3e-17 | 6.1e-15 | agree |
| repetition L=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.0e-16 | 8.1e-15 | agree |
| repetition L=5 biased eta=10 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |

#### Logical error rate

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when the predicted observable differs from the sampled one. stim's shots: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. sdim's shots: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`), which decomposes sdim's hyperedges into edges itself, so its matching graph is not stim's. Every sdim shot is also decoded by PyMatching built from stim's decomposed model (the file the stim job wrote, `Matching.from_detector_error_model_file`), the same decoder as stim's shots get: `z (same decoder)` compares the samplers alone and gives the verdict. `McNemar z` compares the two decoders on the same sdim shots, (b - c) / sqrt(b + c) over the shots where exactly one of them fails; `z` with shepherd's decoder mixes both differences. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

| circuit | shots each | stim [95%] | sdim, shepherd's decoder [95%] | z | sdim, stim's graph [95%] | z (same decoder) | sdim shots: only shepherd fails / only stim's graph fails | McNemar z | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.005 | 1,000,000 | 0.01753 [0.01728, 0.01779] | 0.01812 [0.01786, 0.01838] | +3.14 | 0.01802 [0.01776, 0.01828] | +2.62 | 1,849 / 1,751 | +1.63 | agree |
| unrotated L=3 dep p=0.005 | 1,000,000 | 0.02377 [0.02347, 0.02407] | 0.02347 [0.02318, 0.02377] | -1.38 | 0.02395 [0.02365, 0.02425] | +0.81 | 693 / 1,164 | -10.93 | agree |
| repetition L=3 dep p=0.01 | 1,000,000 | 0.00707 [0.00691, 0.00724] | 0.00685 [0.00669, 0.00701] | -1.94 | 0.00716 [0.00700, 0.00733] | +0.74 | 151 / 467 | -12.71 | agree |
| rotated L=5 dep p=0.005 | 1,000,000 | 0.01414 [0.01391, 0.01437] | 0.01417 [0.01394, 0.01440] | +0.17 | 0.01405 [0.01382, 0.01429] | -0.53 | 1,107 / 990 | +2.55 | agree |
| unrotated L=5 dep p=0.005 | 1,000,000 | 0.01544 [0.01520, 0.01568] | 0.01531 [0.01507, 0.01555] | -0.75 | 0.01544 [0.01520, 0.01568] | +0.01 | 882 / 1,015 | -3.05 | agree |
| repetition L=5 dep p=0.01 | 1,000,000 | 0.00146 [0.00139, 0.00154] | 0.00140 [0.00132, 0.00147] | -1.18 | 0.00143 [0.00135, 0.00150] | -0.60 | 53 / 84 | -2.65 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's `decode_shots` (one `decode_batch` call per block at q = 2) against `decode_batch` on bit-packed shots.

Who is faster, by step:

- build: stim faster in 24 of 24 circuits (sdim / stim from 2.44 at repetition L=5 to 12 at rotated L=13).
- dem: stim faster in 23 of 24 circuits (sdim / stim from 0.999 at rotated L=21 to 19.7 at repetition L=3); sdim faster at rotated L=21 (1x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 126 at repetition L=3 to 932 at unrotated L=17).
- frame_sample (stim in its faster output form): stim faster in 24 of 24 circuits (sdim / stim from 1.41 at repetition L=3 to 9.85 at unrotated L=17).
- dem_compile: stim faster in 24 of 24 circuits (sdim / stim from 4.48 at unrotated L=17 to 27.1 at repetition L=3).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.283 at unrotated L=5 to 0.525 at unrotated L=3); sdim faster at unrotated L=5 (3.53x), repetition L=101 (3.36x), repetition L=65 (3.32x), repetition L=5 (3.13x), repetition L=33 (3.11x), rotated L=5 (3.03x), repetition L=17 (3.02x), unrotated L=13 (2.93x), rotated L=15 (2.86x), repetition L=9 (2.85x), unrotated L=15 (2.82x), unrotated L=17 (2.77x), rotated L=17 (2.75x), unrotated L=11 (2.71x), rotated L=21 (2.71x), unrotated L=7 (2.61x), rotated L=11 (2.61x), rotated L=9 (2.6x), rotated L=13 (2.6x), unrotated L=9 (2.58x), rotated L=7 (2.54x), rotated L=3 (2.38x), repetition L=3 (2.07x), unrotated L=3 (1.9x).
- decoder_compile: stim faster in 24 of 24 circuits (sdim / stim from 8.3 at unrotated L=5 to 24.5 at repetition L=101).
- decode: stim faster in 24 of 24 circuits (sdim / stim from 2.9 at unrotated L=13 to 12.6 at rotated L=3).

#### build

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 537 us (518 us - 739 us) | 124 us (121 us - 134 us) | 4.35 | 14.1 us (13.9 us - 14.5 us) |
| rotated L=5 | 1.51 ms (1.5 ms - 1.6 ms) | 448 us (429 us - 877 us) | 3.38 | 48.2 us (47.7 us - 49.4 us) |
| rotated L=7 | 3.75 ms (3.61 ms - 3.81 ms) | 1.1 ms (1.1 ms - 1.16 ms) | 3.41 | 117 us (117 us - 118 us) |
| rotated L=9 | 7.4 ms (7.22 ms - 76.8 ms) | 2.32 ms (2.29 ms - 2.34 ms) | 3.18 | 245 us (244 us - 263 us) |
| rotated L=11 | 14.7 ms (13.1 ms - 83.4 ms) | 4.17 ms (4.09 ms - 4.38 ms) | 3.52 | 443 us (442 us - 487 us) |
| rotated L=13 | 85.6 ms (21.7 ms - 92.3 ms) | 7.15 ms (7.12 ms - 7.21 ms) | 12 | 731 us (726 us - 762 us) |
| rotated L=15 | 100 ms (37.1 ms - 106 ms) | 12.1 ms (11.8 ms - 12.3 ms) | 8.31 | 1.14 ms (1.11 ms - 1.16 ms) |
| rotated L=17 | 131 ms (123 ms - 207 ms) | 16 ms (15.9 ms - 30.3 ms) | 8.2 | 1.64 ms (1.63 ms - 1.66 ms) |
| rotated L=21 | 264 ms (254 ms - 336 ms) | 30.3 ms (30 ms - 30.6 ms) | 8.72 | 3.08 ms (3.05 ms - 3.14 ms) |
| unrotated L=3 | 620 us (610 us - 891 us) | 169 us (160 us - 198 us) | 3.67 | 18.3 us (18.2 us - 18.8 us) |
| unrotated L=5 | 2.21 ms (2.19 ms - 2.38 ms) | 695 us (673 us - 723 us) | 3.18 | 73.9 us (73.8 us - 74.1 us) |
| unrotated L=7 | 8.76 ms (6.05 ms - 73 ms) | 1.9 ms (1.87 ms - 1.97 ms) | 4.61 | 203 us (202 us - 221 us) |
| unrotated L=9 | 13.7 ms (12.8 ms - 80.8 ms) | 4.11 ms (4.07 ms - 4.19 ms) | 3.33 | 438 us (437 us - 456 us) |
| unrotated L=11 | 86.8 ms (24.8 ms - 101 ms) | 8.21 ms (8.17 ms - 8.41 ms) | 10.6 | 843 us (809 us - 880 us) |
| unrotated L=13 | 110 ms (45.2 ms - 116 ms) | 13.4 ms (13 ms - 13.6 ms) | 8.19 | 1.58 ms (1.56 ms - 1.61 ms) |
| unrotated L=15 | 226 ms (162 ms - 251 ms) | 20.6 ms (20.4 ms - 35.6 ms) | 11 | 2.12 ms (2.08 ms - 2.13 ms) |
| unrotated L=17 | 252 ms (249 ms - 254 ms) | 30.3 ms (30.1 ms - 30.5 ms) | 8.33 | 3.12 ms (3.09 ms - 3.12 ms) |
| repetition L=3 | 231 us (224 us - 295 us) | 53.6 us (51.1 us - 54.9 us) | 4.3 | 5.54 us (5.48 us - 5.82 us) |
| repetition L=5 | 406 us (403 us - 419 us) | 167 us (109 us - 238 us) | 2.44 | 10.5 us (10.3 us - 11 us) |
| repetition L=9 | 995 us (985 us - 1.29 ms) | 257 us (251 us - 290 us) | 3.86 | 27.2 us (27 us - 27.7 us) |
| repetition L=17 | 2.75 ms (2.71 ms - 2.76 ms) | 816 us (790 us - 861 us) | 3.37 | 81.2 us (79.8 us - 114 us) |
| repetition L=33 | 8.9 ms (8.72 ms - 81.4 ms) | 2.62 ms (2.6 ms - 2.75 ms) | 3.4 | 261 us (260 us - 261 us) |
| repetition L=65 | 102 ms (99.6 ms - 105 ms) | 10 ms (9.97 ms - 25.1 ms) | 10.2 | 966 us (962 us - 1.02 ms) |
| repetition L=101 | 233 ms (159 ms - 247 ms) | 25.4 ms (25.1 ms - 25.7 ms) | 9.19 | 2.77 ms (2.71 ms - 2.85 ms) |

#### dem

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 1.93 ms (1.91 ms - 2.1 ms) | 453 us (437 us - 490 us) | 4.26 | 743 us (734 us - 771 us) |
| rotated L=5 | 7 ms (6.93 ms - 7.02 ms) | 3.75 ms (3.72 ms - 3.75 ms) | 1.87 | 5.48 ms (5.47 ms - 5.52 ms) |
| rotated L=7 | 18.7 ms (18.5 ms - 18.9 ms) | 13.1 ms (13.1 ms - 13.2 ms) | 1.43 | 18 ms (18 ms - 18 ms) |
| rotated L=9 | 39.5 ms (39.3 ms - 40.6 ms) | 31.4 ms (31.4 ms - 31.6 ms) | 1.25 | 42.2 ms (42.2 ms - 42.3 ms) |
| rotated L=11 | 74 ms (73.6 ms - 74.3 ms) | 61.7 ms (61.5 ms - 62.2 ms) | 1.2 | 83.6 ms (82.6 ms - 85 ms) |
| rotated L=13 | 126 ms (124 ms - 127 ms) | 110 ms (109 ms - 112 ms) | 1.15 | 151 ms (146 ms - 151 ms) |
| rotated L=15 | 195 ms (194 ms - 202 ms) | 180 ms (178 ms - 183 ms) | 1.08 | 233 ms (230 ms - 237 ms) |
| rotated L=17 | 292 ms (288 ms - 305 ms) | 271 ms (266 ms - 274 ms) | 1.08 | 358 ms (351 ms - 362 ms) |
| rotated L=21 | 546 ms (545 ms - 563 ms) | 547 ms (542 ms - 559 ms) | 0.999 | 729 ms (727 ms - 733 ms) |
| unrotated L=3 | 2.68 ms (2.58 ms - 6.31 ms) | 922 us (912 us - 945 us) | 2.9 | 1.41 ms (1.39 ms - 1.43 ms) |
| unrotated L=5 | 11.3 ms (11.3 ms - 11.4 ms) | 7.52 ms (7.48 ms - 7.52 ms) | 1.51 | 10.3 ms (10.3 ms - 10.6 ms) |
| unrotated L=7 | 32.9 ms (32.4 ms - 34.7 ms) | 25.8 ms (25.6 ms - 28.4 ms) | 1.27 | 35 ms (34.7 ms - 35.1 ms) |
| unrotated L=9 | 73.9 ms (73.5 ms - 79.2 ms) | 61.4 ms (61.3 ms - 62.3 ms) | 1.2 | 81.7 ms (81.2 ms - 83.3 ms) |
| unrotated L=11 | 142 ms (141 ms - 145 ms) | 127 ms (125 ms - 128 ms) | 1.12 | 165 ms (163 ms - 183 ms) |
| unrotated L=13 | 239 ms (238 ms - 241 ms) | 216 ms (213 ms - 219 ms) | 1.11 | 296 ms (292 ms - 297 ms) |
| unrotated L=15 | 387 ms (380 ms - 436 ms) | 367 ms (365 ms - 369 ms) | 1.05 | 484 ms (481 ms - 488 ms) |
| unrotated L=17 | 557 ms (554 ms - 561 ms) | 544 ms (534 ms - 566 ms) | 1.02 | 765 ms (753 ms - 784 ms) |
| repetition L=3 | 836 us (803 us - 875 us) | 42.5 us (41.8 us - 45.3 us) | 19.7 | 48.2 us (47.6 us - 49.2 us) |
| repetition L=5 | 1.57 ms (1.53 ms - 1.67 ms) | 169 us (161 us - 323 us) | 9.26 | 175 us (173 us - 209 us) |
| repetition L=9 | 3.87 ms (3.86 ms - 3.93 ms) | 773 us (761 us - 808 us) | 5.01 | 798 us (793 us - 850 us) |
| repetition L=17 | 12.2 ms (12.2 ms - 12.4 ms) | 3.46 ms (3.45 ms - 3.47 ms) | 3.53 | 3.54 ms (3.52 ms - 3.55 ms) |
| repetition L=33 | 45.7 ms (44.6 ms - 46.3 ms) | 16.3 ms (16.3 ms - 16.3 ms) | 2.8 | 16.6 ms (16.5 ms - 16.7 ms) |
| repetition L=65 | 176 ms (175 ms - 178 ms) | 77.8 ms (77.6 ms - 78 ms) | 2.26 | 75.7 ms (75.3 ms - 79.2 ms) |
| repetition L=101 | 436 ms (436 ms - 437 ms) | 195 ms (194 ms - 196 ms) | 2.24 | 197 ms (196 ms - 199 ms) |

#### frame_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 2.14 ms (2.08 ms - 2.16 ms) | 11 us (9.92 us - 13.9 us) | 194 |
| rotated L=5 | 7.43 ms (7.38 ms - 7.47 ms) | 19 us (18.6 us - 21.7 us) | 391 |
| rotated L=7 | 20 ms (19.9 ms - 20.3 ms) | 38.7 us (37.2 us - 40.9 us) | 517 |
| rotated L=9 | 41.3 ms (41 ms - 42.1 ms) | 71.8 us (70.3 us - 76.8 us) | 576 |
| rotated L=11 | 76.3 ms (75.7 ms - 77.5 ms) | 125 us (122 us - 159 us) | 612 |
| rotated L=13 | 128 ms (127 ms - 223 ms) | 197 us (192 us - 205 us) | 650 |
| rotated L=15 | 200 ms (198 ms - 310 ms) | 308 us (290 us - 334 us) | 649 |
| rotated L=17 | 314 ms (301 ms - 431 ms) | 428 us (426 us - 462 us) | 733 |
| rotated L=21 | 728 ms (588 ms - 733 ms) | 802 us (793 us - 824 us) | 909 |
| unrotated L=3 | 2.87 ms (2.84 ms - 2.9 ms) | 11.2 us (11.1 us - 13.5 us) | 256 |
| unrotated L=5 | 12.3 ms (12.2 ms - 12.6 ms) | 26.4 us (26 us - 29.2 us) | 467 |
| unrotated L=7 | 34.8 ms (34.5 ms - 116 ms) | 59.7 us (59.7 us - 65.2 us) | 583 |
| unrotated L=9 | 76.3 ms (76 ms - 76.3 ms) | 123 us (121 us - 126 us) | 619 |
| unrotated L=11 | 147 ms (146 ms - 249 ms) | 216 us (215 us - 218 us) | 680 |
| unrotated L=13 | 254 ms (253 ms - 363 ms) | 357 us (355 us - 389 us) | 711 |
| unrotated L=15 | 429 ms (426 ms - 555 ms) | 546 us (540 us - 570 us) | 785 |
| unrotated L=17 | 759 ms (626 ms - 769 ms) | 815 us (802 us - 864 us) | 932 |
| repetition L=3 | 950 us (903 us - 1.05 ms) | 7.53 us (7.16 us - 9.82 us) | 126 |
| repetition L=5 | 1.71 ms (1.62 ms - 1.77 ms) | 9.99 us (9.26 us - 12.8 us) | 171 |
| repetition L=9 | 4.09 ms (4.07 ms - 4.11 ms) | 16.7 us (14.2 us - 20.1 us) | 244 |
| repetition L=17 | 13.2 ms (13.1 ms - 13.3 ms) | 29.6 us (29.2 us - 33.4 us) | 445 |
| repetition L=33 | 49.1 ms (47.9 ms - 137 ms) | 87.1 us (86.7 us - 92.7 us) | 564 |
| repetition L=65 | 191 ms (188 ms - 294 ms) | 302 us (301 us - 308 us) | 631 |
| repetition L=101 | 590 ms (458 ms - 604 ms) | 724 us (710 us - 760 us) | 814 |

#### frame_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 181 ns (180 ns - 189 ns) | 83.8 ns (83.7 ns - 84.2 ns) | 2.16 | 61.8 ns (61.2 ns - 64.1 ns) | 2.92 |
| rotated L=5 | 906 ns (904 ns - 922 ns) | 413 ns (411 ns - 425 ns) | 2.2 | 506 ns (494 ns - 593 ns) | 2.2 |
| rotated L=7 | 2.59 us (2.54 us - 2.65 us) | 883 ns (882 ns - 884 ns) | 2.93 | 2.61 us (2.61 us - 2.63 us) | 2.93 |
| rotated L=9 | 5.81 us (5.69 us - 5.87 us) | 1.9 us (1.89 us - 1.92 us) | 3.06 | 3.6 us (3.31 us - 3.91 us) | 3.06 |
| rotated L=11 | 11.1 us (10.8 us - 11.8 us) | 3.45 us (3.45 us - 3.47 us) | 3.21 | 4.33 us (4.31 us - 4.39 us) | 3.21 |
| rotated L=13 | 20.3 us (20.2 us - 21.8 us) | 5.67 us (5.66 us - 5.68 us) | 3.59 | 6.34 us (6.27 us - 6.53 us) | 3.59 |
| rotated L=15 | 36.2 us (35.2 us - 39.4 us) | 11.5 us (11.4 us - 11.6 us) | 3.14 | 9.66 us (9.5 us - 9.68 us) | 3.75 |
| rotated L=17 | 63.3 us (62.1 us - 69 us) | 16.7 us (16.7 us - 16.8 us) | 3.78 | 13.8 us (13.7 us - 14 us) | 4.59 |
| rotated L=21 | 238 us (235 us - 270 us) | 33.6 us (33.5 us - 34 us) | 7.07 | 25.1 us (25 us - 25.2 us) | 9.46 |
| unrotated L=3 | 279 ns (278 ns - 284 ns) | 119 ns (118 ns - 124 ns) | 2.35 | 94 ns (93.6 ns - 94.2 ns) | 2.97 |
| unrotated L=5 | 1.57 us (1.56 us - 1.58 us) | 750 ns (747 ns - 755 ns) | 2.1 | 1.54 us (1.54 us - 1.55 us) | 2.1 |
| unrotated L=7 | 4.86 us (4.79 us - 4.95 us) | 1.59 us (1.59 us - 1.62 us) | 3.05 | 3.75 us (3.65 us - 3.82 us) | 3.05 |
| unrotated L=9 | 11.5 us (11.4 us - 12.3 us) | 3.44 us (3.39 us - 3.54 us) | 3.33 | 4 us (3.98 us - 4.23 us) | 3.33 |
| unrotated L=11 | 23.4 us (23.3 us - 25.6 us) | 6.91 us (6.78 us - 8.32 us) | 3.38 | 7.36 us (7.35 us - 7.5 us) | 3.38 |
| unrotated L=13 | 50.6 us (49.5 us - 56.2 us) | 16.2 us (16.1 us - 16.4 us) | 3.13 | 12.2 us (12 us - 12.3 us) | 4.15 |
| unrotated L=15 | 88.8 us (87.4 us - 96.2 us) | 23 us (22.9 us - 23.2 us) | 3.86 | 18.1 us (17.7 us - 18.9 us) | 4.91 |
| unrotated L=17 | 250 us (243 us - 282 us) | 34.4 us (34.4 us - 34.5 us) | 7.27 | 25.4 us (25.3 us - 25.7 us) | 9.85 |
| repetition L=3 | 33.3 ns (32.7 ns - 35.4 ns) | 30.2 ns (30.1 ns - 30.3 ns) | 1.1 | 23.7 ns (23.6 ns - 23.7 ns) | 1.41 |
| repetition L=5 | 92.9 ns (92.7 ns - 95.8 ns) | 82.2 ns (80.5 ns - 84.8 ns) | 1.13 | 58.5 ns (58.3 ns - 63.6 ns) | 1.59 |
| repetition L=9 | 314 ns (313 ns - 317 ns) | 232 ns (232 ns - 233 ns) | 1.35 | 223 ns (223 ns - 224 ns) | 1.41 |
| repetition L=17 | 1.16 us (1.14 us - 1.16 us) | 735 ns (731 ns - 747 ns) | 1.57 | 2.19 us (2.19 us - 2.21 us) | 1.57 |
| repetition L=33 | 4.67 us (4.65 us - 4.82 us) | 2.69 us (2.69 us - 2.7 us) | 1.74 | 3.39 us (3.28 us - 3.5 us) | 1.74 |
| repetition L=65 | 22.7 us (21.8 us - 24.4 us) | 13.9 us (13.9 us - 14 us) | 1.63 | 11.1 us (11.1 us - 11.1 us) | 2.04 |
| repetition L=101 | 123 us (108 us - 125 us) | 36.1 us (36 us - 37.2 us) | 3.41 | 27.8 us (27.7 us - 28 us) | 4.43 |

#### dem_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 366 us (344 us - 409 us) | 23 us (22.4 us - 24 us) | 15.9 |
| rotated L=5 | 1.03 ms (996 us - 1.06 ms) | 141 us (137 us - 157 us) | 7.34 |
| rotated L=7 | 2.62 ms (2.61 ms - 2.62 ms) | 460 us (453 us - 484 us) | 5.71 |
| rotated L=9 | 5.49 ms (5.45 ms - 5.54 ms) | 1.09 ms (1.08 ms - 1.11 ms) | 5.05 |
| rotated L=11 | 10.1 ms (10.1 ms - 10.2 ms) | 2.13 ms (2.11 ms - 2.14 ms) | 4.76 |
| rotated L=13 | 17 ms (16.9 ms - 17.3 ms) | 3.64 ms (3.62 ms - 3.7 ms) | 4.66 |
| rotated L=15 | 27.5 ms (26.7 ms - 27.9 ms) | 5.87 ms (5.84 ms - 5.92 ms) | 4.68 |
| rotated L=17 | 39.9 ms (39.5 ms - 40.5 ms) | 8.79 ms (8.73 ms - 8.93 ms) | 4.54 |
| rotated L=21 | 78.7 ms (77.7 ms - 79.6 ms) | 17.3 ms (17.2 ms - 17.4 ms) | 4.54 |
| unrotated L=3 | 428 us (411 us - 480 us) | 38.4 us (38 us - 41.4 us) | 11.2 |
| unrotated L=5 | 1.68 ms (1.59 ms - 1.73 ms) | 262 us (260 us - 315 us) | 6.4 |
| unrotated L=7 | 4.62 ms (4.59 ms - 4.66 ms) | 908 us (893 us - 944 us) | 5.09 |
| unrotated L=9 | 10.1 ms (10.1 ms - 10.2 ms) | 2.18 ms (2.12 ms - 2.23 ms) | 4.64 |
| unrotated L=11 | 19.4 ms (19.3 ms - 19.7 ms) | 4.27 ms (4.23 ms - 4.43 ms) | 4.56 |
| unrotated L=13 | 32.9 ms (32.8 ms - 33.1 ms) | 7.3 ms (7.26 ms - 7.35 ms) | 4.5 |
| unrotated L=15 | 53.1 ms (52.7 ms - 53.5 ms) | 11.7 ms (11.6 ms - 11.7 ms) | 4.54 |
| unrotated L=17 | 77.8 ms (77.3 ms - 78.6 ms) | 17.4 ms (17.4 ms - 17.5 ms) | 4.48 |
| repetition L=3 | 184 us (174 us - 295 us) | 6.78 us (6.22 us - 7.97 us) | 27.1 |
| repetition L=5 | 236 us (231 us - 261 us) | 10 us (9.3 us - 12.7 us) | 23.6 |
| repetition L=9 | 421 us (411 us - 441 us) | 21.5 us (20.4 us - 22.8 us) | 19.6 |
| repetition L=17 | 1.12 ms (1.09 ms - 1.17 ms) | 66.5 us (65 us - 102 us) | 16.8 |
| repetition L=33 | 3.64 ms (3.6 ms - 3.74 ms) | 234 us (233 us - 239 us) | 15.6 |
| repetition L=65 | 13.6 ms (13.6 ms - 13.9 ms) | 987 us (971 us - 1 ms) | 13.8 |
| repetition L=101 | 34.4 ms (34.1 ms - 37.9 ms) | 2.39 ms (2.33 ms - 2.47 ms) | 14.4 |

#### dem_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 23.3 ns (23 ns - 23.6 ns) | 77.6 ns (77.5 ns - 78.1 ns) | 0.3 | 55.6 ns (55.5 ns - 56.6 ns) | 0.419 |
| rotated L=5 | 135 ns (133 ns - 135 ns) | 408 ns (408 ns - 408 ns) | 0.33 | 495 ns (489 ns - 517 ns) | 0.33 |
| rotated L=7 | 347 ns (341 ns - 350 ns) | 883 ns (876 ns - 883 ns) | 0.393 | 2.64 us (2.62 us - 2.69 us) | 0.393 |
| rotated L=9 | 736 ns (724 ns - 746 ns) | 1.91 us (1.91 us - 1.92 us) | 0.385 | 3.77 us (3.47 us - 3.86 us) | 0.385 |
| rotated L=11 | 1.35 us (1.34 us - 1.36 us) | 3.51 us (3.51 us - 3.51 us) | 0.384 | 4.38 us (4.37 us - 4.41 us) | 0.384 |
| rotated L=13 | 2.26 us (2.24 us - 2.34 us) | 5.86 us (5.85 us - 5.87 us) | 0.385 | 6.79 us (6.53 us - 6.88 us) | 0.385 |
| rotated L=15 | 3.48 us (3.46 us - 3.53 us) | 13.7 us (13.5 us - 14.4 us) | 0.254 | 9.98 us (9.9 us - 10.3 us) | 0.349 |
| rotated L=17 | 5.2 us (5.1 us - 5.22 us) | 17.6 us (17.5 us - 17.8 us) | 0.296 | 14.3 us (14.3 us - 14.6 us) | 0.363 |
| rotated L=21 | 10 us (9.81 us - 10.3 us) | 35.2 us (34.9 us - 36.3 us) | 0.284 | 27.1 us (27 us - 27.1 us) | 0.369 |
| unrotated L=3 | 46.4 ns (46.2 ns - 46.9 ns) | 113 ns (113 ns - 113 ns) | 0.412 | 88.4 ns (88.4 ns - 88.6 ns) | 0.525 |
| unrotated L=5 | 212 ns (208 ns - 214 ns) | 748 ns (737 ns - 752 ns) | 0.283 | 1.54 us (1.53 us - 1.56 us) | 0.283 |
| unrotated L=7 | 617 ns (607 ns - 618 ns) | 1.61 us (1.6 us - 1.62 us) | 0.383 | 3.71 us (3.64 us - 3.83 us) | 0.383 |
| unrotated L=9 | 1.34 us (1.33 us - 1.37 us) | 3.46 us (3.46 us - 3.47 us) | 0.388 | 4.28 us (4.1 us - 4.36 us) | 0.388 |
| unrotated L=11 | 2.53 us (2.51 us - 2.55 us) | 6.84 us (6.78 us - 7.21 us) | 0.369 | 7.65 us (7.55 us - 7.88 us) | 0.369 |
| unrotated L=13 | 4.27 us (4.24 us - 4.29 us) | 16.8 us (16.8 us - 16.9 us) | 0.254 | 12.5 us (12.3 us - 12.8 us) | 0.342 |
| unrotated L=15 | 6.79 us (6.68 us - 7.36 us) | 23.8 us (23.7 us - 24.3 us) | 0.286 | 19.1 us (18.9 us - 19.5 us) | 0.355 |
| unrotated L=17 | 9.97 us (9.9 us - 10 us) | 35.4 us (35.3 us - 35.5 us) | 0.282 | 27.6 us (27.4 us - 27.7 us) | 0.361 |
| repetition L=3 | 9.44 ns (9.28 ns - 9.7 ns) | 25 ns (24.9 ns - 25.1 ns) | 0.377 | 19.5 ns (19.4 ns - 19.6 ns) | 0.484 |
| repetition L=5 | 16.7 ns (16.4 ns - 17.3 ns) | 74 ns (73.9 ns - 74.1 ns) | 0.225 | 52.2 ns (52.1 ns - 52.3 ns) | 0.319 |
| repetition L=9 | 73.7 ns (73.5 ns - 76.4 ns) | 795 ns (794 ns - 799 ns) | 0.0928 | 210 ns (209 ns - 210 ns) | 0.351 |
| repetition L=17 | 231 ns (228 ns - 234 ns) | 697 ns (694 ns - 701 ns) | 0.331 | 2.17 us (2.16 us - 2.19 us) | 0.331 |
| repetition L=33 | 832 ns (824 ns - 861 ns) | 2.59 us (2.58 us - 2.61 us) | 0.322 | 3.2 us (3.18 us - 3.27 us) | 0.322 |
| repetition L=65 | 3.21 us (3.18 us - 3.22 us) | 13.5 us (13.5 us - 13.5 us) | 0.239 | 10.7 us (10.6 us - 10.8 us) | 0.301 |
| repetition L=101 | 7.98 us (7.93 us - 8.07 us) | 35.1 us (34.9 us - 35.4 us) | 0.227 | 26.8 us (26.3 us - 27.1 us) | 0.298 |

#### decoder_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 2.33 ms (2.3 ms - 2.34 ms) | 226 us (217 us - 236 us) | 10.3 |
| rotated L=5 | 13.2 ms (13.1 ms - 13.4 ms) | 1.52 ms (1.51 ms - 1.53 ms) | 8.68 |
| rotated L=7 | 40.7 ms (40.7 ms - 125 ms) | 4.64 ms (4.61 ms - 4.68 ms) | 8.79 |
| rotated L=9 | 91.1 ms (90.5 ms - 181 ms) | 10.3 ms (10.3 ms - 10.4 ms) | 8.83 |
| rotated L=11 | 175 ms (172 ms - 277 ms) | 19.5 ms (19.4 ms - 19.5 ms) | 8.98 |
| rotated L=13 | 405 ms (296 ms - 410 ms) | 33 ms (33 ms - 33.1 ms) | 12.3 |
| rotated L=15 | 605 ms (462 ms - 607 ms) | 52.2 ms (51.8 ms - 68.7 ms) | 11.6 |
| rotated L=17 | 856 ms (852 ms - 865 ms) | 78.4 ms (78.1 ms - 78.8 ms) | 10.9 |
| rotated L=21 | 1.58 s (1.57 s - 1.59 s) | 148 ms (147 ms - 148 ms) | 10.7 |
| unrotated L=3 | 3.83 ms (3.82 ms - 3.89 ms) | 435 us (432 us - 463 us) | 8.8 |
| unrotated L=5 | 24.1 ms (24 ms - 24.3 ms) | 2.9 ms (2.87 ms - 2.97 ms) | 8.3 |
| unrotated L=7 | 76.1 ms (75 ms - 166 ms) | 8.82 ms (8.72 ms - 8.88 ms) | 8.63 |
| unrotated L=9 | 179 ms (176 ms - 287 ms) | 20.8 ms (20.7 ms - 21.7 ms) | 8.59 |
| unrotated L=11 | 451 ms (334 ms - 455 ms) | 38 ms (37.8 ms - 38.2 ms) | 11.9 |
| unrotated L=13 | 716 ms (711 ms - 728 ms) | 64.6 ms (64.3 ms - 66.8 ms) | 11.1 |
| unrotated L=15 | 1.1 s (1.08 s - 1.13 s) | 101 ms (100 ms - 108 ms) | 10.9 |
| unrotated L=17 | 1.6 s (1.6 s - 1.63 s) | 150 ms (150 ms - 151 ms) | 10.7 |
| repetition L=3 | 310 us (283 us - 384 us) | 21.4 us (20.9 us - 24.2 us) | 14.5 |
| repetition L=5 | 754 us (736 us - 894 us) | 54.1 us (53 us - 108 us) | 13.9 |
| repetition L=9 | 2.26 ms (2.12 ms - 2.28 ms) | 157 us (151 us - 220 us) | 14.4 |
| repetition L=17 | 7.34 ms (7.29 ms - 7.38 ms) | 530 us (523 us - 563 us) | 13.9 |
| repetition L=33 | 29.7 ms (29 ms - 123 ms) | 1.96 ms (1.9 ms - 1.99 ms) | 15.2 |
| repetition L=65 | 117 ms (116 ms - 224 ms) | 7.45 ms (7.4 ms - 7.5 ms) | 15.7 |
| repetition L=101 | 440 ms (311 ms - 460 ms) | 18 ms (17.9 ms - 18 ms) | 24.5 |

#### decode

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 620 ns (617 ns - 620 ns) | 49.1 ns (48.7 ns - 49.6 ns) | 12.6 |
| rotated L=5 | 2.77 us (2.75 us - 2.82 us) | 310 ns (307 ns - 318 ns) | 8.94 |
| rotated L=7 | 5.96 us (5.96 us - 5.99 us) | 1 us (999 ns - 1 us) | 5.95 |
| rotated L=9 | 9.96 us (9.9 us - 9.99 us) | 2.31 us (2.3 us - 2.32 us) | 4.32 |
| rotated L=11 | 15.9 us (15.8 us - 16.1 us) | 4.46 us (4.44 us - 4.53 us) | 3.57 |
| rotated L=13 | 25.5 us (25.3 us - 26.2 us) | 7.77 us (7.75 us - 7.77 us) | 3.28 |
| rotated L=15 | 38.3 us (38 us - 39.5 us) | 12.6 us (12.4 us - 12.6 us) | 3.04 |
| rotated L=17 | 58.5 us (58 us - 59.7 us) | 18.8 us (18.8 us - 19.1 us) | 3.11 |
| rotated L=21 | 123 us (123 us - 124 us) | 38.1 us (37.5 us - 38.5 us) | 3.23 |
| unrotated L=3 | 970 ns (969 ns - 972 ns) | 78 ns (77.2 ns - 78.4 ns) | 12.4 |
| unrotated L=5 | 4.35 us (4.29 us - 4.37 us) | 599 ns (597 ns - 604 ns) | 7.26 |
| unrotated L=7 | 9.12 us (9.06 us - 9.24 us) | 1.97 us (1.97 us - 1.99 us) | 4.62 |
| unrotated L=9 | 16.2 us (16 us - 16.3 us) | 4.59 us (4.58 us - 4.66 us) | 3.53 |
| unrotated L=11 | 29.3 us (28.9 us - 29.6 us) | 9.08 us (9.04 us - 9.09 us) | 3.23 |
| unrotated L=13 | 46.1 us (45.7 us - 50 us) | 15.9 us (15.8 us - 15.9 us) | 2.9 |
| unrotated L=15 | 76.9 us (76.1 us - 79.5 us) | 25.4 us (25.4 us - 25.4 us) | 3.03 |
| unrotated L=17 | 128 us (128 us - 130 us) | 38.1 us (37.3 us - 38.3 us) | 3.37 |
| repetition L=3 | 138 ns (137 ns - 139 ns) | 19.6 ns (19.3 ns - 20 ns) | 7.05 |
| repetition L=5 | 390 ns (388 ns - 398 ns) | 38.3 ns (37.5 ns - 38.6 ns) | 10.2 |
| repetition L=9 | 1.21 us (1.21 us - 1.23 us) | 98.2 ns (97.4 ns - 101 ns) | 12.3 |
| repetition L=17 | 3.7 us (3.68 us - 3.74 us) | 350 ns (346 ns - 377 ns) | 10.6 |
| repetition L=33 | 9.51 us (9.46 us - 9.66 us) | 1.37 us (1.37 us - 1.42 us) | 6.92 |
| repetition L=65 | 27.4 us (27.3 us - 28.1 us) | 5.72 us (5.7 us - 6.06 us) | 4.79 |
| repetition L=101 | 72.8 us (72.6 us - 73.2 us) | 15 us (15 us - 15 us) | 4.86 |

#### First call (compile or JIT included)

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 746 us | 96.9 ms | 43.8 ms | 2.07 ms | 7.39 ms | 34.9 us | 6.66 ms | 6.49 ms |
| rotated L=3 | stim | 220 us | 604 us | 178 us | 12.3 us | 83.7 us | 21.4 us | 344 us | 263 us |
| rotated L=5 | sdim | 1.94 ms | 100 ms | 55.9 ms | 7.33 ms | 8.02 ms | 55.7 us | 18.2 ms | 6.59 ms |
| rotated L=5 | stim | 652 us | 4.04 ms | 291 us | 21.9 us | 230 us | 97.3 us | 1.82 ms | 445 us |
| rotated L=7 | sdim | 4.76 ms | 116 ms | 69.2 ms | 19.6 ms | 9.71 ms | 82 us | 47 ms | 7.65 ms |
| rotated L=7 | stim | 1.33 ms | 13.5 ms | 317 us | 49.5 us | 574 us | 321 us | 4.89 ms | 744 us |
| rotated L=9 | sdim | 9.28 ms | 141 ms | 84.8 ms | 41 ms | 13 ms | 145 us | 98.7 ms | 8.75 ms |
| rotated L=9 | stim | 2.63 ms | 32.4 ms | 389 us | 79.6 us | 1.22 ms | 763 us | 10.9 ms | 1.31 ms |
| rotated L=11 | sdim | 15.9 ms | 181 ms | 121 ms | 74.8 ms | 18.1 ms | 282 us | 180 ms | 9.91 ms |
| rotated L=11 | stim | 4.75 ms | 63.4 ms | 426 us | 131 us | 3.57 ms | 1.5 ms | 19.9 ms | 2.25 ms |
| rotated L=13 | sdim | 26 ms | 227 ms | 182 ms | 127 ms | 25.6 ms | 423 us | 425 ms | 14.9 ms |
| rotated L=13 | stim | 7.78 ms | 115 ms | 527 us | 208 us | 3.88 ms | 2.53 ms | 33.6 ms | 3.78 ms |
| rotated L=15 | sdim | 110 ms | 306 ms | 350 ms | 302 ms | 35.6 ms | 585 us | 620 ms | 16.1 ms |
| rotated L=15 | stim | 13 ms | 188 ms | 695 us | 314 us | 6.17 ms | 4 ms | 54 ms | 6.06 ms |
| rotated L=17 | sdim | 139 ms | 406 ms | 467 ms | 317 ms | 50.7 ms | 835 us | 869 ms | 25.1 ms |
| rotated L=17 | stim | 17.4 ms | 275 ms | 800 us | 445 us | 8.99 ms | 5.96 ms | 78.5 ms | 9.68 ms |
| rotated L=21 | sdim | 340 ms | 672 ms | 779 ms | 585 ms | 88.7 ms | 1.58 ms | 1.65 s | 36.1 ms |
| rotated L=21 | stim | 32.3 ms | 560 ms | 1.22 ms | 829 us | 18.3 ms | 11.5 ms | 149 ms | 18.8 ms |
| unrotated L=3 | sdim | 833 us | 95.1 ms | 45 ms | 2.84 ms | 7.25 ms | 38.1 us | 8.14 ms | 6.32 ms |
| unrotated L=3 | stim | 226 us | 1.07 ms | 201 us | 14.7 us | 113 us | 29.8 us | 557 us | 305 us |
| unrotated L=5 | sdim | 3.2 ms | 106 ms | 62.1 ms | 12.2 ms | 8.8 ms | 64.2 us | 29.5 ms | 6.86 ms |
| unrotated L=5 | stim | 1.36 ms | 7.86 ms | 309 us | 40.1 us | 447 us | 181 us | 3.04 ms | 582 us |
| unrotated L=7 | sdim | 13.2 ms | 130 ms | 78.7 ms | 34.3 ms | 12 ms | 130 us | 171 ms | 8.5 ms |
| unrotated L=7 | stim | 2.3 ms | 26.5 ms | 350 us | 65.8 us | 1.06 ms | 658 us | 8.98 ms | 1.2 ms |
| unrotated L=9 | sdim | 16.1 ms | 174 ms | 123 ms | 76.1 ms | 18 ms | 229 us | 183 ms | 9.93 ms |
| unrotated L=9 | stim | 4.67 ms | 63.3 ms | 413 us | 150 us | 2.42 ms | 1.49 ms | 24.9 ms | 2.24 ms |
| unrotated L=11 | sdim | 28.9 ms | 245 ms | 291 ms | 145 ms | 27.7 ms | 462 us | 465 ms | 13.4 ms |
| unrotated L=11 | stim | 9.07 ms | 130 ms | 517 us | 254 us | 4.84 ms | 2.96 ms | 39.4 ms | 4.22 ms |
| unrotated L=13 | sdim | 121 ms | 348 ms | 426 ms | 252 ms | 41.5 ms | 708 us | 733 ms | 17.9 ms |
| unrotated L=13 | stim | 14.8 ms | 225 ms | 689 us | 376 us | 7.56 ms | 5.03 ms | 65.4 ms | 7.3 ms |
| unrotated L=15 | sdim | 252 ms | 495 ms | 579 ms | 528 ms | 61.4 ms | 1.11 ms | 1.14 s | 24.9 ms |
| unrotated L=15 | stim | 22.1 ms | 376 ms | 1.01 ms | 641 us | 12 ms | 7.82 ms | 101 ms | 11.7 ms |
| unrotated L=17 | sdim | 264 ms | 678 ms | 822 ms | 618 ms | 88.1 ms | 1.62 ms | 1.63 s | 46.8 ms |
| unrotated L=17 | stim | 32.8 ms | 552 ms | 1.2 ms | 829 us | 27.6 ms | 11.6 ms | 150 ms | 18.6 ms |
| repetition L=3 | sdim | 484 us | 95.5 ms | 42.7 ms | 984 us | 7.46 ms | 35.2 us | 8.02 ms | 5.97 ms |
| repetition L=3 | stim | 94.5 us | 88.7 us | 175 us | 8.94 us | 52.9 us | 7.39 us | 118 us | 216 us |
| repetition L=5 | sdim | 578 us | 94.4 ms | 42 ms | 1.62 ms | 7.35 ms | 31.6 us | 9.21 ms | 9.53 ms |
| repetition L=5 | stim | 242 us | 291 us | 234 us | 10.5 us | 65.9 us | 10.7 us | 153 us | 252 us |
| repetition L=9 | sdim | 1.27 ms | 96.5 ms | 46.1 ms | 4.04 ms | 7.51 ms | 41.7 us | 10.4 ms | 6.73 ms |
| repetition L=9 | stim | 402 us | 896 us | 195 us | 17 us | 82.9 us | 22.1 us | 249 us | 299 us |
| repetition L=17 | sdim | 3.64 ms | 106 ms | 55.2 ms | 95.3 ms | 8.15 ms | 57.4 us | 15.7 ms | 6.8 ms |
| repetition L=17 | stim | 1 ms | 3.62 ms | 300 us | 40.6 us | 141 us | 60.5 us | 622 us | 455 us |
| repetition L=33 | sdim | 11 ms | 148 ms | 92.6 ms | 47.9 ms | 11.7 ms | 123 us | 37.8 ms | 8.11 ms |
| repetition L=33 | stim | 3.12 ms | 16.4 ms | 363 us | 103 us | 330 us | 205 us | 2.13 ms | 1.05 ms |
| repetition L=65 | sdim | 109 ms | 281 ms | 332 ms | 288 ms | 22.8 ms | 401 us | 129 ms | 12.8 ms |
| repetition L=65 | stim | 11.5 ms | 77.8 ms | 606 us | 351 us | 1.13 ms | 873 us | 7.89 ms | 3.74 ms |
| repetition L=101 | sdim | 240 ms | 559 ms | 661 ms | 459 ms | 43.2 ms | 915 us | 450 ms | 27.4 ms |
| repetition L=101 | stim | 27.9 ms | 200 ms | 1.44 ms | 806 us | 2.79 ms | 2.37 ms | 18.3 ms | 10.1 ms |

#### Fitted exponents

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 3.42 (9 pts) | 2.87 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 2.94 (9 pts) | 3.61 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.97 (9 pts) | 2.29 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.53 (9 pts) | 3.05 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.82 (9 pts) | 3.40 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.08 (9 pts) | 3.13 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 3.41 (9 pts) | 3.30 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 2.60 (9 pts) | 3.40 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 3.72 (8 pts) | 3.02 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.11 (8 pts) | 3.65 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.18 (8 pts) | 2.53 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.75 (8 pts) | 3.25 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.03 (8 pts) | 3.52 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.11 (8 pts) | 3.29 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.52 (8 pts) | 3.34 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 2.71 (8 pts) | 3.54 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.01 (7 pts) | 1.71 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.81 (7 pts) | 2.39 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.84 (7 pts) | 1.31 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.25 (7 pts) | 2.00 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.53 (7 pts) | 1.72 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.95 (7 pts) | 1.96 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 2.03 (7 pts) | 1.92 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.73 (7 pts) | 1.92 (7 pts) |

#### Plots

![rotated per_shot](compare/results/stim_rotated_per_shot.png)
![rotated per_call](compare/results/stim_rotated_per_call.png)
![unrotated per_shot](compare/results/stim_unrotated_per_shot.png)
![unrotated per_call](compare/results/stim_unrotated_per_call.png)
![repetition per_shot](compare/results/stim_repetition_per_shot.png)
![repetition per_call](compare/results/stim_repetition_per_call.png)

### d > 2

stim simulates qubits only. At d > 2 its adapter reports the circuit itself (`build`) as "not supported", and every other step needs it. The sdim suite covers sdim at d > 2.

| circuit | step | stim | reason |
|---|---|---|---|
| rotated L=3 d=3 | build | not supported | stim simulates qubits only; this circuit has d = 3 |
| rotated L=3 d=5 | build | not supported | stim simulates qubits only; this circuit has d = 5 |
| rotated L=3 d=65537 | build | not supported | stim simulates qubits only; this circuit has d = 65537 |
| rotated L=3 d=2147483629 | build | not supported | stim simulates qubits only; this circuit has d = 2147483629 |
<!-- END suite:stim -->

## xtim at d = 2: per-Pauli and biased channels, DEM lines, speed

<!-- BEGIN suite:xtim -->
Run 2026-12-11T04:23:58 to 2026-12-11T04:35:21: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 3dfe6ec67585.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 3dfe6ec
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0, xtim_commit 112136dcacde

Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). `xtim twirl` is xtim's twirl record sampler, which draws each noise channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler (`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `dep` is stim-style circuit noise (DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.

Verdicts: 48 agree (of 48 comparisons).

| circuit | samplers | verdict | tests | max abs z | threshold | mean z^2 | shots | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 45 | 2.39 | 4.24 | 1.37 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 45 | 2.86 | 4.24 | 1.79 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 45 | 3.29 | 4.24 | 1.21 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.79 | 4.24 | 1.08 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 45 | 1.79 | 4.24 | 0.73 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 45 | 2.92 | 4.24 | 0.82 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 45 | 2.43 | 4.24 | 0.91 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.44 | 4.24 | 0.65 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.59 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 2.64 | 4.67 | 0.91 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.95 | 4.67 | 1.10 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.67 | 4.67 | 0.93 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 3.50 | 4.67 | 1.30 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.61 | 4.67 | 1.14 | 1,000,000 / 1,000,000 | 0.1095 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.10 | 4.67 | 1.06 | 1,000,000 / 1,000,000 | 0.1094 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 4.19 | 4.67 | 1.50 | 1,000,000 / 1,000,000 | 0.1096 | 4.4e-04 | 2.9e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 703 | 2.84 | 4.82 | 0.95 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 703 | 3.56 | 4.82 | 1.01 | 1,000,000 / 1,000,000 | 0.0648 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 703 | 2.97 | 4.82 | 0.97 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.24 | 4.82 | 1.07 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 703 | 3.70 | 4.82 | 1.06 | 1,000,000 / 1,000,000 | 0.1188 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 703 | 3.17 | 4.82 | 0.90 | 1,000,000 / 1,000,000 | 0.1189 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 703 | 2.93 | 4.82 | 0.97 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.31 | 4.82 | 0.89 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.64 | 4.67 | 0.90 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 2.85 | 4.67 | 0.87 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.76 | 4.67 | 0.95 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.88 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0464 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.98 | 4.67 | 1.17 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 2.93 | 4.67 | 0.95 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.32 | 4.67 | 0.98 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.99 | 4.67 | 1.02 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 4.71 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 3.66 | 5.27 | 1.04 | 1,000,000 / 1,000,000 | 0.0696 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 3.75 | 5.27 | 0.97 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 4.69 | 5.27 | 0.97 | 1,000,000 / 1,000,000 | 0.0694 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 3.64 | 5.27 | 0.91 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 3.47 | 5.27 | 0.96 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 3.80 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 3.65 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 3.73 | 5.45 | 0.96 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 3.96 | 5.45 | 0.99 | 1,000,000 / 1,000,000 | 0.0691 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.56 | 5.45 | 0.98 | 1,000,000 / 1,000,000 | 0.0689 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 3.99 | 5.45 | 0.95 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 4.16 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 4.02 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.95 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 4.29 | 5.45 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |

DEM lines. sdim's lines are `DetectorErrorModel.to_lines()` (each with the probability that it moves the outcome); xtim's are the `error(p)` lines of `detector_error_model_text()` (exact: no approximation of disjoint errors, no decomposition). The lines of each tool are grouped by symptom and the lines of a group combined as independent events (p + q - 2pq). `only` counts symptoms that one tool has and the other does not; the differences are over the common symptoms, relative to xtim's probability.

Verdicts: 12 equal (of 12 circuits).

| circuit | verdict | lines sdim / xtim | symptoms sdim / xtim | common | only sdim / only xtim | largest p only in sdim / xtim | max abs diff | max rel diff | sdim empty-symptom p |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 2.91e-16 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 / 159 | 159 / 159 | 159 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.11e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 / 221 | 221 / 221 | 221 | 0 / 0 | 0.00e+00 / 0.00e+00 | 4.16e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 / 283 | 283 / 283 | 283 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-16 | 1.27e-15 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 / 431 | 431 / 431 | 431 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 6.48e-16 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 2.91e-16 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 / 1075 | 1075 / 1075 | 1075 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.67e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 / 1679 | 1679 / 1679 | 1679 | 0 / 0 | 0.00e+00 / 0.00e+00 | 4.86e-17 | 9.10e-16 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 / 1995 | 1995 / 1995 | 1995 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-16 | 1.27e-15 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 / 3235 | 3235 / 3235 | 3235 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 6.54e-16 | 0.00e+00 |

Both DEMs are exact, so after merging by symptom the probabilities should agree to rounding. A mechanism that is uniform on a group of 2^k Paulis and fires with probability pi is exactly 2^k - 1 independent lines, one per non-identity element, each with probability q where (1 - 2q)^(2^(k-1)) = 1 - pi. stim's format, which xtim writes, splits DEPOLARIZE1, DEPOLARIZE2 and PAULI_CHANNEL_1 into such independent lines. sdim splits the biased channel into subgroup mechanisms by a Moebius inversion of the channel's Fourier transform (xtim also solves each channel exactly from its Fourier coefficients): here one uniform on {I, Z} and one uniform on the whole group, and none on {I, X}, whose rate is 0 because px = py. `to_lines` writes each as its independent lines.


xtim's decomposed DEM (`decompose_errors=True`, the form a matching decoder reads): each line's `^`-separated parts are XORed back into one symptom and compared with the plain DEM the same way.

| circuit | composed parts = plain DEM | lines | lines split by ^ | most parts | max rel diff |
|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 | 0 | 1 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 | 63 | 3 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 | 113 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 | 117 | 3 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 | 249 | 3 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 | 0 | 1 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 | 525 | 3 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 | 1101 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 | 993 | 3 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 | 2197 | 3 | 0.00e+00 |

Speed at p = 0.001, 1 thread per tool. Each cell is the median of the timed runs after a warm-up, with the minimum and maximum. `sdim / xtim` is the ratio of the medians: above 1 xtim is faster, below 1 sdim is faster. xtim's samplers return bit-packed bytes (stim's b8 order); sdim's return one byte per value. `xtim + unpack` adds the time of `numpy.unpackbits` to one byte per value. xtim's `build` is `xtim.Circuit(to_stim_text(ir))` (writing the text and parsing it); sdim's builds an `sdim.Circuit` from the IR. `dem` is xtim's `detector_error_model_text()` (the stim-format text) and sdim's `DetectorErrorModel.from_circuit`. xtim's frame sampler is its twirl record sampler (self-check off), sdim's its compiled `Program`; xtim's DEM sampler is `XdemSampler` with `status=False, compute_cspace=False`, sdim's `DetectorErrorModel.compile_sampler`. The compile steps include one sampled shot.

- `build`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.49 to 11.3.
- `dem`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.71 to 16.5.
- `frame_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.78 to 7.9.
- `frame_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.21 to 141.
- `dem_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.7 to 17.2.
- `dem_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.29 to 16.2.


#### build


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 330 us (323 us - 342 us) | 80.4 us (78.4 us - 86.8 us) | 4.1 |
| biased | repetition L=9 | 1.34 ms (1.3 ms - 1.44 ms) | 372 us (367 us - 942 us) | 3.6 |
| biased | repetition L=27 | 7.69 ms (7.59 ms - 72.4 ms) | 2.46 ms (2.35 ms - 2.47 ms) | 3.12 |
| biased | repetition L=81 | 210 ms (134 ms - 220 ms) | 19.7 ms (19.4 ms - 24.3 ms) | 10.6 |
| biased | rotated L=3 | 812 us (781 us - 1.04 ms) | 196 us (190 us - 203 us) | 4.15 |
| biased | rotated L=5 | 2.2 ms (2.01 ms - 2.21 ms) | 607 us (599 us - 663 us) | 3.61 |
| biased | rotated L=7 | 4.88 ms (4.7 ms - 68.8 ms) | 1.43 ms (1.42 ms - 1.51 ms) | 3.41 |
| biased | rotated L=9 | 9.32 ms (9.09 ms - 73 ms) | 3.01 ms (2.94 ms - 3.02 ms) | 3.1 |
| biased | rotated L=11 | 15.9 ms (15.8 ms - 94.9 ms) | 5.2 ms (5.09 ms - 5.51 ms) | 3.06 |
| biased | rotated L=13 | 91.8 ms (26.1 ms - 93.5 ms) | 8.72 ms (8.67 ms - 8.8 ms) | 10.5 |
| biased | rotated L=15 | 106 ms (38.8 ms - 117 ms) | 13.2 ms (13 ms - 18 ms) | 8 |
| biased | rotated L=17 | 132 ms (129 ms - 221 ms) | 19 ms (18.9 ms - 23.9 ms) | 6.95 |
| biased | rotated L=19 | 227 ms (155 ms - 234 ms) | 26.2 ms (26 ms - 26.3 ms) | 8.66 |
| biased | unrotated L=3 | 946 us (903 us - 1.17 ms) | 243 us (242 us - 258 us) | 3.9 |
| biased | unrotated L=5 | 3.03 ms (2.95 ms - 3.35 ms) | 934 us (900 us - 988 us) | 3.25 |
| biased | unrotated L=7 | 7.62 ms (7.4 ms - 72.6 ms) | 2.43 ms (2.37 ms - 2.51 ms) | 3.14 |
| biased | unrotated L=9 | 16.9 ms (16.3 ms - 84.4 ms) | 5.2 ms (5.12 ms - 5.57 ms) | 3.25 |
| biased | unrotated L=11 | 110 ms (28.7 ms - 113 ms) | 9.72 ms (9.47 ms - 9.89 ms) | 11.3 |
| biased | unrotated L=13 | 118 ms (46.4 ms - 124 ms) | 15.7 ms (15.4 ms - 20.6 ms) | 7.48 |
| dep | repetition L=3 | 234 us (219 us - 275 us) | 68.8 us (63.2 us - 70.8 us) | 3.39 |
| dep | repetition L=9 | 994 us (963 us - 1.25 ms) | 327 us (325 us - 948 us) | 3.04 |
| dep | repetition L=27 | 6.59 ms (6.12 ms - 72.3 ms) | 2.36 ms (2.22 ms - 2.51 ms) | 2.79 |
| dep | repetition L=81 | 129 ms (123 ms - 221 ms) | 19 ms (18.9 ms - 19.2 ms) | 6.77 |
| dep | rotated L=3 | 533 us (519 us - 738 us) | 166 us (163 us - 206 us) | 3.21 |
| dep | rotated L=5 | 1.63 ms (1.48 ms - 1.78 ms) | 555 us (542 us - 621 us) | 2.93 |
| dep | rotated L=7 | 3.7 ms (3.56 ms - 3.79 ms) | 1.39 ms (1.35 ms - 1.52 ms) | 2.67 |
| dep | rotated L=9 | 7.49 ms (7.41 ms - 74.8 ms) | 2.86 ms (2.82 ms - 2.9 ms) | 2.62 |
| dep | rotated L=11 | 13.6 ms (13 ms - 79.2 ms) | 5.03 ms (5.02 ms - 5.07 ms) | 2.71 |
| dep | rotated L=13 | 88.8 ms (21.6 ms - 91.6 ms) | 8.42 ms (8.34 ms - 8.58 ms) | 10.5 |
| dep | rotated L=15 | 103 ms (36.4 ms - 109 ms) | 12.8 ms (12.8 ms - 17.5 ms) | 8 |
| dep | rotated L=17 | 126 ms (122 ms - 196 ms) | 18.8 ms (18.6 ms - 23.8 ms) | 6.67 |
| dep | rotated L=19 | 221 ms (154 ms - 241 ms) | 26.1 ms (25.8 ms - 27 ms) | 8.44 |
| dep | unrotated L=3 | 634 us (615 us - 906 us) | 217 us (211 us - 250 us) | 2.92 |
| dep | unrotated L=5 | 2.23 ms (2.17 ms - 2.41 ms) | 895 us (848 us - 947 us) | 2.49 |
| dep | unrotated L=7 | 6.09 ms (6 ms - 73.1 ms) | 2.35 ms (2.28 ms - 2.39 ms) | 2.59 |
| dep | unrotated L=9 | 13.2 ms (13.2 ms - 78.3 ms) | 4.98 ms (4.97 ms - 5.04 ms) | 2.66 |
| dep | unrotated L=11 | 90.3 ms (25 ms - 98.6 ms) | 9.3 ms (9.25 ms - 9.46 ms) | 9.71 |
| dep | unrotated L=13 | 113 ms (45.5 ms - 121 ms) | 15.7 ms (15.4 ms - 20.4 ms) | 7.2 |

#### dem


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.3 ms (1.28 ms - 1.4 ms) | 78.9 us (75.9 us - 90.4 us) | 16.5 |
| biased | repetition L=9 | 5.66 ms (5.43 ms - 5.92 ms) | 423 us (397 us - 534 us) | 13.4 |
| biased | repetition L=27 | 37 ms (36.7 ms - 37.3 ms) | 3.72 ms (3.67 ms - 3.85 ms) | 9.93 |
| biased | repetition L=81 | 323 ms (322 ms - 324 ms) | 32 ms (30.8 ms - 34.5 ms) | 10.1 |
| biased | rotated L=3 | 3.22 ms (3.17 ms - 3.25 ms) | 304 us (296 us - 314 us) | 10.6 |
| biased | rotated L=5 | 10.7 ms (10.6 ms - 11.2 ms) | 1.47 ms (1.42 ms - 1.5 ms) | 7.28 |
| biased | rotated L=7 | 26.8 ms (26.5 ms - 27 ms) | 3.48 ms (3.42 ms - 3.62 ms) | 7.71 |
| biased | rotated L=9 | 55.1 ms (55 ms - 55.6 ms) | 8.83 ms (8.8 ms - 8.87 ms) | 6.24 |
| biased | rotated L=11 | 102 ms (101 ms - 109 ms) | 15.9 ms (15.6 ms - 16.9 ms) | 6.38 |
| biased | rotated L=13 | 175 ms (175 ms - 181 ms) | 28.3 ms (27.4 ms - 29.6 ms) | 6.19 |
| biased | rotated L=15 | 281 ms (276 ms - 289 ms) | 46.7 ms (45.9 ms - 47.4 ms) | 6.01 |
| biased | rotated L=17 | 405 ms (399 ms - 413 ms) | 62.9 ms (58.9 ms - 64.8 ms) | 6.44 |
| biased | rotated L=19 | 589 ms (577 ms - 591 ms) | 102 ms (102 ms - 103 ms) | 5.75 |
| biased | unrotated L=3 | 4.08 ms (4.05 ms - 4.17 ms) | 435 us (424 us - 485 us) | 9.37 |
| biased | unrotated L=5 | 16.6 ms (16.3 ms - 21.8 ms) | 2.51 ms (2.4 ms - 2.58 ms) | 6.59 |
| biased | unrotated L=7 | 45.1 ms (44.8 ms - 45.6 ms) | 6.84 ms (6.83 ms - 7.19 ms) | 6.59 |
| biased | unrotated L=9 | 106 ms (105 ms - 107 ms) | 17.1 ms (16.8 ms - 17.8 ms) | 6.17 |
| biased | unrotated L=11 | 200 ms (197 ms - 208 ms) | 31.8 ms (29.3 ms - 31.9 ms) | 6.3 |
| biased | unrotated L=13 | 341 ms (336 ms - 368 ms) | 57.9 ms (55.4 ms - 63.4 ms) | 5.88 |
| dep | repetition L=3 | 812 us (793 us - 912 us) | 82.5 us (78.7 us - 92.3 us) | 9.84 |
| dep | repetition L=9 | 3.86 ms (3.81 ms - 3.95 ms) | 426 us (413 us - 485 us) | 9.04 |
| dep | repetition L=27 | 30.9 ms (30.7 ms - 31 ms) | 4.15 ms (3.96 ms - 4.23 ms) | 7.46 |
| dep | repetition L=81 | 277 ms (276 ms - 277 ms) | 35.7 ms (32.4 ms - 38.5 ms) | 7.75 |
| dep | rotated L=3 | 1.89 ms (1.87 ms - 2.11 ms) | 372 us (346 us - 412 us) | 5.08 |
| dep | rotated L=5 | 6.99 ms (6.85 ms - 7.07 ms) | 1.86 ms (1.73 ms - 1.92 ms) | 3.77 |
| dep | rotated L=7 | 18.4 ms (18.2 ms - 18.7 ms) | 5.02 ms (4.69 ms - 5.16 ms) | 3.66 |
| dep | rotated L=9 | 39.7 ms (39 ms - 40.4 ms) | 12 ms (11.1 ms - 12.1 ms) | 3.3 |
| dep | rotated L=11 | 73.9 ms (73.5 ms - 73.9 ms) | 23.2 ms (22.7 ms - 23.3 ms) | 3.19 |
| dep | rotated L=13 | 126 ms (123 ms - 132 ms) | 41.3 ms (40.9 ms - 41.7 ms) | 3.06 |
| dep | rotated L=15 | 195 ms (195 ms - 202 ms) | 65 ms (59.8 ms - 68.8 ms) | 3 |
| dep | rotated L=17 | 290 ms (289 ms - 300 ms) | 96.1 ms (86.2 ms - 98.6 ms) | 3.01 |
| dep | rotated L=19 | 402 ms (401 ms - 411 ms) | 148 ms (135 ms - 152 ms) | 2.71 |
| dep | unrotated L=3 | 2.7 ms (2.56 ms - 6.7 ms) | 521 us (492 us - 587 us) | 5.18 |
| dep | unrotated L=5 | 11.4 ms (11.4 ms - 11.8 ms) | 3.21 ms (2.97 ms - 3.48 ms) | 3.56 |
| dep | unrotated L=7 | 32.2 ms (32.1 ms - 32.4 ms) | 9.87 ms (9.62 ms - 9.97 ms) | 3.26 |
| dep | unrotated L=9 | 74.9 ms (74.1 ms - 80 ms) | 23.1 ms (22.4 ms - 23.7 ms) | 3.24 |
| dep | unrotated L=11 | 142 ms (141 ms - 145 ms) | 45.7 ms (45.6 ms - 45.8 ms) | 3.1 |
| dep | unrotated L=13 | 241 ms (238 ms - 242 ms) | 84.1 ms (83.6 ms - 85.8 ms) | 2.87 |

#### frame_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.27 ms (1.23 ms - 1.32 ms) | 173 us (153 us - 245 us) | 7.35 |
| biased | repetition L=9 | 5.6 ms (5.53 ms - 5.8 ms) | 709 us (698 us - 792 us) | 7.9 |
| biased | repetition L=27 | 39.7 ms (39.6 ms - 39.9 ms) | 5.51 ms (5.43 ms - 5.53 ms) | 7.22 |
| biased | repetition L=81 | 471 ms (358 ms - 482 ms) | 60.4 ms (60.1 ms - 63.1 ms) | 7.81 |
| biased | rotated L=3 | 2.88 ms (2.79 ms - 2.93 ms) | 569 us (511 us - 692 us) | 5.05 |
| biased | rotated L=5 | 10.1 ms (9.85 ms - 10.4 ms) | 1.91 ms (1.84 ms - 2.25 ms) | 5.28 |
| biased | rotated L=7 | 24.7 ms (24.6 ms - 25 ms) | 5.04 ms (4.95 ms - 5.16 ms) | 4.91 |
| biased | rotated L=9 | 51.9 ms (51.5 ms - 151 ms) | 11 ms (10.9 ms - 11.1 ms) | 4.71 |
| biased | rotated L=11 | 95.3 ms (94.7 ms - 95.5 ms) | 21.8 ms (21.6 ms - 22.1 ms) | 4.37 |
| biased | rotated L=13 | 158 ms (157 ms - 259 ms) | 35.8 ms (35.2 ms - 36.4 ms) | 4.41 |
| biased | rotated L=15 | 250 ms (249 ms - 363 ms) | 62.7 ms (60.3 ms - 63.2 ms) | 3.99 |
| biased | rotated L=17 | 373 ms (362 ms - 495 ms) | 95.6 ms (95 ms - 100 ms) | 3.9 |
| biased | rotated L=19 | 536 ms (524 ms - 688 ms) | 149 ms (145 ms - 152 ms) | 3.61 |
| biased | unrotated L=3 | 3.77 ms (3.76 ms - 3.86 ms) | 749 us (695 us - 955 us) | 5.04 |
| biased | unrotated L=5 | 16.2 ms (15.7 ms - 107 ms) | 3.17 ms (3.12 ms - 3.41 ms) | 5.1 |
| biased | unrotated L=7 | 43.1 ms (43 ms - 43.3 ms) | 9.36 ms (8.89 ms - 10 ms) | 4.61 |
| biased | unrotated L=9 | 96.6 ms (95.7 ms - 193 ms) | 21.3 ms (21.1 ms - 22.1 ms) | 4.54 |
| biased | unrotated L=11 | 181 ms (180 ms - 292 ms) | 40.5 ms (40.3 ms - 40.8 ms) | 4.48 |
| biased | unrotated L=13 | 318 ms (315 ms - 441 ms) | 78.6 ms (76.9 ms - 80.4 ms) | 4.05 |
| dep | repetition L=3 | 926 us (907 us - 1.03 ms) | 182 us (171 us - 197 us) | 5.09 |
| dep | repetition L=9 | 4.07 ms (4.05 ms - 4.12 ms) | 972 us (934 us - 1.04 ms) | 4.19 |
| dep | repetition L=27 | 33.4 ms (32.9 ms - 121 ms) | 8.15 ms (7.99 ms - 8.58 ms) | 4.1 |
| dep | repetition L=81 | 401 ms (293 ms - 418 ms) | 106 ms (105 ms - 106 ms) | 3.78 |
| dep | rotated L=3 | 2.08 ms (2.05 ms - 2.18 ms) | 653 us (634 us - 707 us) | 3.19 |
| dep | rotated L=5 | 7.45 ms (7.34 ms - 7.49 ms) | 3.03 ms (2.93 ms - 3.08 ms) | 2.46 |
| dep | rotated L=7 | 19.4 ms (19.3 ms - 19.5 ms) | 7.09 ms (7.03 ms - 7.18 ms) | 2.74 |
| dep | rotated L=9 | 41.3 ms (40.8 ms - 41.5 ms) | 15.9 ms (15.7 ms - 17.9 ms) | 2.6 |
| dep | rotated L=11 | 77.8 ms (75.5 ms - 78.3 ms) | 31.1 ms (31 ms - 33 ms) | 2.5 |
| dep | rotated L=13 | 128 ms (128 ms - 227 ms) | 57.7 ms (56.4 ms - 59.6 ms) | 2.22 |
| dep | rotated L=15 | 201 ms (199 ms - 307 ms) | 95.6 ms (94.9 ms - 96.4 ms) | 2.1 |
| dep | rotated L=17 | 297 ms (294 ms - 418 ms) | 159 ms (158 ms - 162 ms) | 1.87 |
| dep | rotated L=19 | 431 ms (426 ms - 562 ms) | 242 ms (239 ms - 243 ms) | 1.78 |
| dep | unrotated L=3 | 2.92 ms (2.8 ms - 2.98 ms) | 959 us (928 us - 1.02 ms) | 3.04 |
| dep | unrotated L=5 | 12.5 ms (12.3 ms - 12.6 ms) | 4.4 ms (4.34 ms - 4.42 ms) | 2.83 |
| dep | unrotated L=7 | 34.8 ms (34.5 ms - 117 ms) | 13 ms (12.9 ms - 13.5 ms) | 2.67 |
| dep | unrotated L=9 | 76.9 ms (76.1 ms - 77.2 ms) | 35 ms (34.8 ms - 36.8 ms) | 2.2 |
| dep | unrotated L=11 | 149 ms (145 ms - 258 ms) | 65.7 ms (65.2 ms - 69.5 ms) | 2.27 |
| dep | unrotated L=13 | 259 ms (257 ms - 372 ms) | 128 ms (126 ms - 137 ms) | 2.02 |

#### frame_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 33.3 ns (33.2 ns - 35.2 ns) | 14.1 ns (14.1 ns - 14.4 ns) | 22.6 ns | 2.36 |
| biased | repetition L=9 | 329 ns (325 ns - 330 ns) | 18.8 ns (18.8 ns - 20.6 ns) | 30.8 ns | 17.5 |
| biased | repetition L=27 | 3.29 us (3.29 us - 3.55 us) | 52.4 ns (52.3 ns - 57.6 ns) | 150 ns | 62.8 |
| biased | repetition L=81 | 53.5 us (49.8 us - 56.4 us) | 381 ns (376 ns - 439 ns) | 1.23 us | 141 |
| biased | rotated L=3 | 190 ns (187 ns - 196 ns) | 20.6 ns (20.2 ns - 21.6 ns) | 29.8 ns | 9.24 |
| biased | rotated L=5 | 946 ns (931 ns - 963 ns) | 47.3 ns (46.5 ns - 49.3 ns) | 61.4 ns | 20 |
| biased | rotated L=7 | 2.71 us (2.69 us - 2.73 us) | 110 ns (109 ns - 113 ns) | 134 ns | 24.7 |
| biased | rotated L=9 | 6.13 us (5.94 us - 6.36 us) | 224 ns (224 ns - 235 ns) | 324 ns | 27.3 |
| biased | rotated L=11 | 12.2 us (12 us - 13.3 us) | 431 ns (424 ns - 493 ns) | 599 ns | 28.3 |
| biased | rotated L=13 | 22.6 us (22.4 us - 24.5 us) | 705 ns (704 ns - 727 ns) | 984 ns | 32.1 |
| biased | rotated L=15 | 39.7 us (39.1 us - 43.8 us) | 1.12 us (1.11 us - 1.19 us) | 1.56 us | 35.4 |
| biased | rotated L=17 | 68.8 us (66.7 us - 72.7 us) | 1.61 us (1.6 us - 1.66 us) | 2.24 us | 42.8 |
| biased | rotated L=19 | 136 us (135 us - 153 us) | 2.39 us (2.38 us - 2.46 us) | 3.26 us | 57.2 |
| biased | unrotated L=3 | 287 ns (287 ns - 289 ns) | 24.1 ns (23.9 ns - 25.1 ns) | 35.4 ns | 11.9 |
| biased | unrotated L=5 | 1.64 us (1.63 us - 1.65 us) | 70.5 ns (70.4 ns - 73.6 ns) | 88.9 ns | 23.3 |
| biased | unrotated L=7 | 5.1 us (4.97 us - 5.23 us) | 188 ns (188 ns - 199 ns) | 272 ns | 27.1 |
| biased | unrotated L=9 | 12.7 us (12.7 us - 13.8 us) | 415 ns (414 ns - 428 ns) | 578 ns | 30.6 |
| biased | unrotated L=11 | 26.3 us (25.9 us - 28.9 us) | 783 ns (780 ns - 811 ns) | 1.1 us | 33.6 |
| biased | unrotated L=13 | 55.1 us (54 us - 59.3 us) | 1.33 us (1.33 us - 1.38 us) | 1.86 us | 41.4 |
| dep | repetition L=3 | 32.2 ns (32.1 ns - 33.8 ns) | 14.5 ns (14.4 ns - 18 ns) | 23 ns | 2.21 |
| dep | repetition L=9 | 311 ns (311 ns - 311 ns) | 22.8 ns (22.8 ns - 24.8 ns) | 34.8 ns | 13.6 |
| dep | repetition L=27 | 3.22 us (3.19 us - 3.54 us) | 86.2 ns (84.5 ns - 93.8 ns) | 184 ns | 37.4 |
| dep | repetition L=81 | 43.1 us (42.2 us - 47.5 us) | 725 ns (720 ns - 798 ns) | 1.58 us | 59.4 |
| dep | rotated L=3 | 181 ns (180 ns - 187 ns) | 17.6 ns (17.5 ns - 18.7 ns) | 26.7 ns | 10.3 |
| dep | rotated L=5 | 894 ns (890 ns - 901 ns) | 36.3 ns (36.3 ns - 38.3 ns) | 50.4 ns | 24.6 |
| dep | rotated L=7 | 2.59 us (2.59 us - 2.63 us) | 80.4 ns (80.1 ns - 85 ns) | 105 ns | 32.3 |
| dep | rotated L=9 | 5.8 us (5.7 us - 5.97 us) | 165 ns (164 ns - 172 ns) | 257 ns | 35.3 |
| dep | rotated L=11 | 11.2 us (10.9 us - 12.1 us) | 312 ns (311 ns - 324 ns) | 489 ns | 36.1 |
| dep | rotated L=13 | 20.7 us (20.4 us - 22.1 us) | 527 ns (525 ns - 554 ns) | 809 ns | 39.2 |
| dep | rotated L=15 | 35.9 us (35.8 us - 39.7 us) | 832 ns (828 ns - 870 ns) | 1.27 us | 43.1 |
| dep | rotated L=17 | 62.8 us (61.9 us - 66.4 us) | 1.24 us (1.24 us - 1.34 us) | 1.88 us | 50.5 |
| dep | rotated L=19 | 137 us (134 us - 157 us) | 1.99 us (1.98 us - 2.16 us) | 2.87 us | 68.8 |
| dep | unrotated L=3 | 281 ns (279 ns - 298 ns) | 19.7 ns (19.7 ns - 21.1 ns) | 31 ns | 14.2 |
| dep | unrotated L=5 | 1.58 us (1.56 us - 1.61 us) | 52.4 ns (52 ns - 61.6 ns) | 70.3 ns | 30.2 |
| dep | unrotated L=7 | 4.78 us (4.72 us - 4.92 us) | 138 ns (138 ns - 145 ns) | 233 ns | 34.6 |
| dep | unrotated L=9 | 11.8 us (11.6 us - 13 us) | 326 ns (321 ns - 332 ns) | 498 ns | 36.1 |
| dep | unrotated L=11 | 23.7 us (23.3 us - 25.8 us) | 587 ns (584 ns - 621 ns) | 900 ns | 40.4 |
| dep | unrotated L=13 | 50.9 us (50.2 us - 56.5 us) | 1.01 us (1e+03 ns - 1.07 us) | 1.54 us | 50.3 |

#### dem_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 177 us (176 us - 247 us) | 11.1 us (10 us - 14 us) | 15.9 |
| biased | repetition L=9 | 313 us (308 us - 406 us) | 45.3 us (44.1 us - 51.9 us) | 6.9 |
| biased | repetition L=27 | 1.59 ms (1.45 ms - 1.76 ms) | 371 us (362 us - 418 us) | 4.28 |
| biased | repetition L=81 | 11.9 ms (11.7 ms - 12.2 ms) | 3.62 ms (3.6 ms - 3.63 ms) | 3.29 |
| biased | rotated L=3 | 328 us (308 us - 380 us) | 53.5 us (48.8 us - 61.6 us) | 6.12 |
| biased | rotated L=5 | 1.32 ms (1.04 ms - 1.65 ms) | 255 us (242 us - 284 us) | 5.18 |
| biased | rotated L=7 | 2.94 ms (2.87 ms - 3.04 ms) | 763 us (753 us - 823 us) | 3.86 |
| biased | rotated L=9 | 6.34 ms (6.29 ms - 6.4 ms) | 1.69 ms (1.66 ms - 1.77 ms) | 3.75 |
| biased | rotated L=11 | 12.3 ms (12.2 ms - 12.4 ms) | 3.21 ms (3.15 ms - 3.27 ms) | 3.82 |
| biased | rotated L=13 | 20.5 ms (20.4 ms - 20.6 ms) | 5.33 ms (5.33 ms - 5.45 ms) | 3.84 |
| biased | rotated L=15 | 33.4 ms (33.3 ms - 35.4 ms) | 8.41 ms (8.32 ms - 8.44 ms) | 3.97 |
| biased | rotated L=17 | 52.4 ms (51.1 ms - 52.5 ms) | 12.5 ms (12.3 ms - 12.8 ms) | 4.19 |
| biased | rotated L=19 | 75.9 ms (75.5 ms - 77.4 ms) | 18.7 ms (18.5 ms - 18.9 ms) | 4.06 |
| biased | unrotated L=3 | 432 us (408 us - 503 us) | 74.1 us (71.1 us - 87.2 us) | 5.83 |
| biased | unrotated L=5 | 1.8 ms (1.75 ms - 1.85 ms) | 443 us (441 us - 502 us) | 4.07 |
| biased | unrotated L=7 | 5.34 ms (5.26 ms - 5.41 ms) | 1.44 ms (1.44 ms - 1.51 ms) | 3.7 |
| biased | unrotated L=9 | 11.8 ms (11.8 ms - 11.9 ms) | 3.16 ms (3.12 ms - 3.25 ms) | 3.75 |
| biased | unrotated L=11 | 23.5 ms (23.1 ms - 24 ms) | 5.96 ms (5.92 ms - 5.99 ms) | 3.94 |
| biased | unrotated L=13 | 41.5 ms (41.4 ms - 42.4 ms) | 10.2 ms (10.2 ms - 10.2 ms) | 4.07 |
| dep | repetition L=3 | 189 us (183 us - 238 us) | 11 us (10.5 us - 14.6 us) | 17.2 |
| dep | repetition L=9 | 425 us (412 us - 499 us) | 46.3 us (45.7 us - 52 us) | 9.16 |
| dep | repetition L=27 | 2.55 ms (2.44 ms - 3.19 ms) | 372 us (361 us - 413 us) | 6.85 |
| dep | repetition L=81 | 21.3 ms (21.2 ms - 21.4 ms) | 3.71 ms (3.66 ms - 3.77 ms) | 5.75 |
| dep | rotated L=3 | 327 us (322 us - 418 us) | 65.6 us (61.6 us - 80.1 us) | 4.98 |
| dep | rotated L=5 | 1.02 ms (983 us - 1.16 ms) | 417 us (399 us - 454 us) | 2.44 |
| dep | rotated L=7 | 2.6 ms (2.57 ms - 2.65 ms) | 1.3 ms (1.28 ms - 1.35 ms) | 2 |
| dep | rotated L=9 | 6.09 ms (6.02 ms - 6.12 ms) | 2.92 ms (2.88 ms - 3.02 ms) | 2.09 |
| dep | rotated L=11 | 10.6 ms (10.5 ms - 10.7 ms) | 5.48 ms (5.43 ms - 5.5 ms) | 1.94 |
| dep | rotated L=13 | 17.2 ms (16.9 ms - 17.3 ms) | 9.37 ms (9.33 ms - 9.48 ms) | 1.83 |
| dep | rotated L=15 | 26.8 ms (26.4 ms - 27 ms) | 14.7 ms (14.7 ms - 14.8 ms) | 1.82 |
| dep | rotated L=17 | 39.7 ms (39.1 ms - 40.2 ms) | 22.4 ms (22.1 ms - 22.7 ms) | 1.77 |
| dep | rotated L=19 | 57.4 ms (56 ms - 58.5 ms) | 33.8 ms (33.7 ms - 34.1 ms) | 1.7 |
| dep | unrotated L=3 | 427 us (413 us - 505 us) | 111 us (107 us - 128 us) | 3.84 |
| dep | unrotated L=5 | 1.72 ms (1.6 ms - 1.79 ms) | 759 us (746 us - 858 us) | 2.26 |
| dep | unrotated L=7 | 4.62 ms (4.6 ms - 4.73 ms) | 2.41 ms (2.35 ms - 2.44 ms) | 1.91 |
| dep | unrotated L=9 | 10.7 ms (10.6 ms - 11 ms) | 5.5 ms (5.48 ms - 5.89 ms) | 1.94 |
| dep | unrotated L=11 | 19.5 ms (19.4 ms - 19.7 ms) | 10.6 ms (10.5 ms - 10.7 ms) | 1.84 |
| dep | unrotated L=13 | 33.2 ms (32.8 ms - 33.4 ms) | 18.3 ms (18.2 ms - 18.7 ms) | 1.81 |

#### dem_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 8.07 ns (8.01 ns - 8.71 ns) | 3.53 ns (3.52 ns - 3.55 ns) | 12 ns | 2.29 |
| biased | repetition L=9 | 64.1 ns (63.3 ns - 64.2 ns) | 5.67 ns (5.64 ns - 5.69 ns) | 17.6 ns | 11.3 |
| biased | repetition L=27 | 478 ns (468 ns - 482 ns) | 31.2 ns (31.1 ns - 31.3 ns) | 127 ns | 15.3 |
| biased | repetition L=81 | 4.1 us (4.05 us - 4.18 us) | 254 ns (252 ns - 256 ns) | 1.1 us | 16.2 |
| biased | rotated L=3 | 27.2 ns (26.5 ns - 29.8 ns) | 6.68 ns (6.55 ns - 6.76 ns) | 15.9 ns | 4.07 |
| biased | rotated L=5 | 148 ns (145 ns - 150 ns) | 19.1 ns (19 ns - 19.5 ns) | 33 ns | 7.76 |
| biased | rotated L=7 | 403 ns (397 ns - 404 ns) | 48.6 ns (48.6 ns - 48.7 ns) | 72.8 ns | 8.29 |
| biased | rotated L=9 | 894 ns (890 ns - 902 ns) | 101 ns (101 ns - 101 ns) | 196 ns | 8.86 |
| biased | rotated L=11 | 1.64 us (1.64 us - 1.69 us) | 190 ns (188 ns - 191 ns) | 358 ns | 8.66 |
| biased | rotated L=13 | 2.69 us (2.67 us - 2.72 us) | 319 ns (318 ns - 321 ns) | 597 ns | 8.45 |
| biased | rotated L=15 | 4.15 us (4.11 us - 4.17 us) | 513 ns (511 ns - 516 ns) | 940 ns | 8.09 |
| biased | rotated L=17 | 6.07 us (5.98 us - 6.09 us) | 759 ns (758 ns - 761 ns) | 1.4 us | 7.99 |
| biased | rotated L=19 | 8.3 us (8.2 us - 8.34 us) | 1.1 us (1.09 us - 1.11 us) | 1.97 us | 7.53 |
| biased | unrotated L=3 | 52.1 ns (51.8 ns - 52.3 ns) | 7.82 ns (7.75 ns - 7.85 ns) | 19 ns | 6.66 |
| biased | unrotated L=5 | 248 ns (245 ns - 253 ns) | 30.4 ns (30.4 ns - 30.5 ns) | 48.2 ns | 8.14 |
| biased | unrotated L=7 | 770 ns (762 ns - 772 ns) | 85.2 ns (84.3 ns - 98.9 ns) | 164 ns | 9.04 |
| biased | unrotated L=9 | 1.66 us (1.65 us - 1.66 us) | 185 ns (185 ns - 187 ns) | 354 ns | 8.96 |
| biased | unrotated L=11 | 3 us (3 us - 3.01 us) | 357 ns (356 ns - 361 ns) | 676 ns | 8.41 |
| biased | unrotated L=13 | 4.96 us (4.9 us - 5.05 us) | 611 ns (605 ns - 651 ns) | 1.14 us | 8.13 |
| dep | repetition L=3 | 9.2 ns (9.09 ns - 9.27 ns) | 3.71 ns (3.7 ns - 3.71 ns) | 12.2 ns | 2.48 |
| dep | repetition L=9 | 72.5 ns (71.8 ns - 72.7 ns) | 7.49 ns (7.48 ns - 7.51 ns) | 19.7 ns | 9.67 |
| dep | repetition L=27 | 577 ns (569 ns - 593 ns) | 49.4 ns (49.1 ns - 51.3 ns) | 149 ns | 11.7 |
| dep | repetition L=81 | 5.03 us (4.98 us - 5.08 us) | 413 ns (410 ns - 415 ns) | 1.27 us | 12.2 |
| dep | rotated L=3 | 23.1 ns (23.1 ns - 23.3 ns) | 6.45 ns (6.41 ns - 6.49 ns) | 15.6 ns | 3.58 |
| dep | rotated L=5 | 135 ns (133 ns - 137 ns) | 16.5 ns (16.5 ns - 16.9 ns) | 30.6 ns | 8.16 |
| dep | rotated L=7 | 349 ns (346 ns - 353 ns) | 38.8 ns (38.6 ns - 39.1 ns) | 63 ns | 9 |
| dep | rotated L=9 | 748 ns (734 ns - 751 ns) | 78.8 ns (78.5 ns - 79.1 ns) | 170 ns | 9.5 |
| dep | rotated L=11 | 1.37 us (1.36 us - 1.38 us) | 147 ns (146 ns - 149 ns) | 328 ns | 9.3 |
| dep | rotated L=13 | 2.3 us (2.28 us - 2.31 us) | 253 ns (252 ns - 256 ns) | 535 ns | 9.09 |
| dep | rotated L=15 | 3.5 us (3.49 us - 3.57 us) | 397 ns (396 ns - 400 ns) | 839 ns | 8.83 |
| dep | rotated L=17 | 5.2 us (5.14 us - 5.36 us) | 592 ns (588 ns - 601 ns) | 1.23 us | 8.79 |
| dep | rotated L=19 | 7.22 us (7.17 us - 7.49 us) | 904 ns (889 ns - 958 ns) | 1.78 us | 7.99 |
| dep | unrotated L=3 | 46.9 ns (46.4 ns - 47.6 ns) | 7.48 ns (7.47 ns - 7.5 ns) | 18.9 ns | 6.27 |
| dep | unrotated L=5 | 214 ns (210 ns - 214 ns) | 25.5 ns (25.3 ns - 26.5 ns) | 43.4 ns | 8.39 |
| dep | unrotated L=7 | 612 ns (603 ns - 639 ns) | 65.5 ns (65.4 ns - 66.3 ns) | 154 ns | 9.34 |
| dep | unrotated L=9 | 1.35 us (1.33 us - 1.37 us) | 151 ns (151 ns - 152 ns) | 320 ns | 8.95 |
| dep | unrotated L=11 | 2.5 us (2.49 us - 2.56 us) | 284 ns (284 ns - 285 ns) | 601 ns | 8.81 |
| dep | unrotated L=13 | 4.2 us (4.16 us - 4.23 us) | 502 ns (495 ns - 625 ns) | 1.03 us | 8.36 |

#### First calls

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.



frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 47.1 ms | 2.38 ms | 19.8 |
| biased | repetition L=9 | 42.6 ms | 2.94 ms | 14.5 |
| biased | repetition L=27 | 81.7 ms | 9.78 ms | 8.35 |
| biased | repetition L=81 | 486 ms | 77 ms | 6.32 |
| biased | rotated L=3 | 49.9 ms | 3.32 ms | 15 |
| biased | rotated L=5 | 53.9 ms | 4.23 ms | 12.7 |
| biased | rotated L=7 | 75.2 ms | 8.1 ms | 9.28 |
| biased | rotated L=9 | 99.1 ms | 16.5 ms | 6.01 |
| biased | rotated L=11 | 229 ms | 29.1 ms | 7.88 |
| biased | rotated L=13 | 301 ms | 46.4 ms | 6.49 |
| biased | rotated L=15 | 405 ms | 72.2 ms | 5.61 |
| biased | rotated L=17 | 529 ms | 110 ms | 4.82 |
| biased | rotated L=19 | 731 ms | 172 ms | 4.25 |
| biased | unrotated L=3 | 51.2 ms | 4.15 ms | 12.3 |
| biased | unrotated L=5 | 57.5 ms | 6.22 ms | 9.24 |
| biased | unrotated L=7 | 173 ms | 12.9 ms | 13.4 |
| biased | unrotated L=9 | 147 ms | 27.9 ms | 5.28 |
| biased | unrotated L=11 | 332 ms | 51.5 ms | 6.45 |
| biased | unrotated L=13 | 514 ms | 94.5 ms | 5.44 |
| dep | repetition L=3 | 41.1 ms | 2.35 ms | 17.5 |
| dep | repetition L=9 | 45.4 ms | 3.24 ms | 14 |
| dep | repetition L=27 | 78 ms | 14 ms | 5.57 |
| dep | repetition L=81 | 447 ms | 137 ms | 3.26 |
| dep | rotated L=3 | 44.6 ms | 3.39 ms | 13.1 |
| dep | rotated L=5 | 55.8 ms | 5.52 ms | 10.1 |
| dep | rotated L=7 | 68.1 ms | 11.5 ms | 5.93 |
| dep | rotated L=9 | 85.6 ms | 23.2 ms | 3.69 |
| dep | rotated L=11 | 123 ms | 44 ms | 2.8 |
| dep | rotated L=13 | 182 ms | 76.7 ms | 2.37 |
| dep | rotated L=15 | 355 ms | 127 ms | 2.79 |
| dep | rotated L=17 | 465 ms | 197 ms | 2.36 |
| dep | rotated L=19 | 609 ms | 304 ms | 2 |
| dep | unrotated L=3 | 47.9 ms | 3.78 ms | 12.7 |
| dep | unrotated L=5 | 61.3 ms | 7.94 ms | 7.72 |
| dep | unrotated L=7 | 77.3 ms | 20.8 ms | 3.72 |
| dep | unrotated L=9 | 124 ms | 45.8 ms | 2.7 |
| dep | unrotated L=11 | 291 ms | 97.1 ms | 2.99 |
| dep | unrotated L=13 | 427 ms | 164 ms | 2.61 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 6.93 ms | 147 us | 47.2 |
| biased | repetition L=9 | 7.29 ms | 205 us | 35.5 |
| biased | repetition L=27 | 8.8 ms | 566 us | 15.5 |
| biased | repetition L=81 | 19.6 ms | 4.03 ms | 4.86 |
| biased | rotated L=3 | 7.31 ms | 241 us | 30.3 |
| biased | rotated L=5 | 7.95 ms | 451 us | 17.6 |
| biased | rotated L=7 | 10.2 ms | 991 us | 10.3 |
| biased | rotated L=9 | 14.3 ms | 2.08 ms | 6.88 |
| biased | rotated L=11 | 19.9 ms | 3.63 ms | 5.5 |
| biased | rotated L=13 | 29.6 ms | 5.84 ms | 5.08 |
| biased | rotated L=15 | 44.2 ms | 8.92 ms | 4.96 |
| biased | rotated L=17 | 62.3 ms | 13.6 ms | 4.59 |
| biased | rotated L=19 | 87.8 ms | 19.3 ms | 4.56 |
| biased | unrotated L=3 | 7.29 ms | 243 us | 30 |
| biased | unrotated L=5 | 8.9 ms | 647 us | 13.8 |
| biased | unrotated L=7 | 13 ms | 1.7 ms | 7.63 |
| biased | unrotated L=9 | 19.9 ms | 3.6 ms | 5.52 |
| biased | unrotated L=11 | 31.8 ms | 6.47 ms | 4.92 |
| biased | unrotated L=13 | 49.8 ms | 11 ms | 4.53 |
| dep | repetition L=3 | 6.97 ms | 151 us | 46.2 |
| dep | repetition L=9 | 7.37 ms | 213 us | 34.6 |
| dep | repetition L=27 | 9.88 ms | 566 us | 17.5 |
| dep | repetition L=81 | 29.4 ms | 4.06 ms | 7.25 |
| dep | rotated L=3 | 7.23 ms | 241 us | 30 |
| dep | rotated L=5 | 8.04 ms | 601 us | 13.4 |
| dep | rotated L=7 | 9.64 ms | 1.53 ms | 6.3 |
| dep | rotated L=9 | 13.7 ms | 3.18 ms | 4.31 |
| dep | rotated L=11 | 18.5 ms | 5.95 ms | 3.11 |
| dep | rotated L=13 | 26 ms | 10.2 ms | 2.56 |
| dep | rotated L=15 | 34.6 ms | 15.4 ms | 2.24 |
| dep | rotated L=17 | 48.8 ms | 22.8 ms | 2.14 |
| dep | rotated L=19 | 66 ms | 34.2 ms | 1.93 |
| dep | unrotated L=3 | 7.47 ms | 292 us | 25.6 |
| dep | unrotated L=5 | 8.86 ms | 1.05 ms | 8.47 |
| dep | unrotated L=7 | 12 ms | 2.63 ms | 4.54 |
| dep | unrotated L=9 | 18.1 ms | 6.29 ms | 2.88 |
| dep | unrotated L=11 | 27.7 ms | 11.3 ms | 2.45 |
| dep | unrotated L=13 | 40.9 ms | 19.2 ms | 2.13 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.


| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 3.21 (9 pts) | 2.70 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 2.86 (9 pts) | 3.14 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 2.86 (9 pts) | 3.05 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 3.47 (9 pts) | 2.66 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 2.95 (9 pts) | 3.17 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 3.09 (9 pts) | 2.83 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 3.45 (6 pts) | 2.86 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 3.04 (6 pts) | 3.31 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 3.02 (6 pts) | 3.16 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.54 (6 pts) | 2.77 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.12 (6 pts) | 3.35 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 3.13 (6 pts) | 2.98 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 1.92 (4 pts) | 1.67 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.68 (4 pts) | 1.84 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 1.79 (4 pts) | 1.79 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 2.23 (4 pts) | 0.99 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.30 (4 pts) | 1.77 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.88 (4 pts) | 1.32 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 3.44 (9 pts) | 2.77 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 2.95 (9 pts) | 3.24 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.92 (9 pts) | 3.19 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.46 (9 pts) | 2.63 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.85 (9 pts) | 3.33 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.08 (9 pts) | 2.73 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 3.66 (6 pts) | 2.92 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.08 (6 pts) | 3.44 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.06 (6 pts) | 3.34 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.49 (6 pts) | 2.74 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 2.98 (6 pts) | 3.47 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.07 (6 pts) | 2.88 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.90 (4 pts) | 1.71 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.78 (4 pts) | 1.86 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.85 (4 pts) | 1.93 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.18 (4 pts) | 1.19 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.45 (4 pts) | 1.78 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.91 (4 pts) | 1.46 (4 pts) |

![rotated biased](compare/results/xtim_rotated_biased.png)
![rotated dep](compare/results/xtim_rotated_dep.png)
![repetition biased](compare/results/xtim_repetition_biased.png)
![repetition dep](compare/results/xtim_repetition_dep.png)

### Steps xtim has no equivalent of, and d > 2

| circuit | step | xtim | reason |
|---|---|---|---|
| rotated-L3-r3-d2-dep-p0.001 | measure_sample | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | stats_measure | not supported | xtim's sampler serves detectors and observables only (XtimTwirlRefusal: the twirl engine does not serve raw measurement records: it samples  |
| rotated-L3-r3-d2-dep-p0.001 | decoder_compile | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | decode | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d2-dep-p0.001 | ler | not supported | xtim has no decoder of its own: it exports the stim-format DEM for an external decoder (pymatching or ldpc, its optional `decode` extra) |
| rotated-L3-r3-d3-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d3-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 3 |
| rotated-L3-r3-d2147483629-dep-p0.001 | build | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | frame_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_compile | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | dem_sample | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |
| rotated-L3-r3-d2147483629-dep-p0.001 | stats_frame | not supported | xtim simulates qubits only (d = 2); this circuit has d = 2147483629 |

### T gates

Neither tool's T-gate route is timed here: xtim runs T gates on qubits and sdim runs them at odd
prime d >= 3, so no circuit runs in both, and a timing would not compare like with like. This
section states what each tool supports and how its extended DEM is built, from the two tools'
documentation and code (xtim `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/usage.md`;
sdim `sdim/magic.py`, `sdim/tableau/MAGIC.md`).

What each tool supports:

| | xtim | sdim |
|---|---|---|
| Dimension | qubits only | odd prime d >= 3 below 2^31; d = 2 and composite d are refused (`UNSUPPORTED_DIMENSION`) |
| Non-Clifford gates | `T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, and `TPP` / `TPP_DAG` (Pauli-product pi/8 rotations), on top of stim's gates | `T` and `T_INV` on top of sdim's qudit Clifford gates: T = diag(omega^(k^3/6)) for d >= 5 and diag(1, xi, xi^-1) with xi = e^(2 pi i/9) at d = 3 |
| Accepted circuits | the pi/8 rotations, folded back through the Cliffords, mutually commute ("generalized T-depth 1"); a same-axis pair that multiplies to a Clifford merges (`T; H; T; T` is accepted). Otherwise refused by class: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`, `LAW_LIMITATION_PROPAGATION` | the axes of all `T` / `T_INV` gates commute pairwise as written, with no merging (`T; H; T; T_INV` is refused), and every detector and observable is deterministic without noise. Otherwise `NONCOMMUTING_T_GATES` or `NONDETERMINISTIC_DETECTOR`, naming the gates or the detector |
| Circuit sampler | the twirl record sampler: the exact joint law of the records; its cost grows with chi = 2^(rank of the folded layer) | `sdim.magic.compile_sampler`: the exact law (offset plus coin space, `MAGIC.md` 6.4); the faults come from the walk of `sdim.dem`'s sampler |
| Extended DEM | `detector_error_model_text(format="xdem")`, sampled by `xtim.XdemSampler` | `sdim.magic.to_dem` (a `MagicDetectorErrorModel`), sampled by `compile_sampler`, with a text form that reads back to an equal object |
| Model for a decoder | the stim DEM, in which a fault before a T or CCZ gate that leaves a Clifford error (an S or CZ residue) is written as its own independent pattern lines `error[clifford:f<id>]` on at most `clifford_cutoff` detectors (2 by default, graphlike; `math.inf` keeps every pattern, exact, for v <= 12 coins), or with `erasure=True` as one `erasure[...]` line (a research option that no decoder reads) | `to_generator_lines(approximate=True)`: per mechanism, lines spanning the smallest subspace that holds all its outcomes (the first-order decoder model, `MAGIC.md` 6.6); it keeps the support of each mechanism, not its law |
| Decoder in the loop | `XdemSampler.score` / `infidelity` with the user's decoder and a correction (`r2b` by default, or `optimal`) | not implemented (corrections that depend on measured detectors are an open point of `MAGIC.md`) |

How the extended DEM is built. xtim defines the extended detector error model in `docs/xdem.md`
(sections 1 to 3); sdim's `MAGIC.md` gives its qudit version, after that definition and I. H. Kim,
"Extended detector error model" (arXiv 2612.09313). In both, the outcome of a set of fired faults
is uniform on an offset plus a span of coins, over GF(2) in xtim and over Z_d in sdim. The
objects:

| Object | xtim (xdem version 1) | sdim (`MagicDetectorErrorModel`) |
|---|---|---|
| Model register | n readout, r gauge and m hidden-syndrome qubits | one readout qudit per detector and observable and the gauge columns that the compression of the gauge rows keeps; no hidden qudits: they belong to the operator form of `MAGIC.md` 5.4, which `sdim.magic` does not build (its law needs only the rows tau) |
| One axis per T location | `axis Q<a> [sign -] img <D.. L..> gauge <g..> hidden <h..>` | `AXIS A<g> T|T_INV b img | kappa`: the gate's sign, a phase b_g in Z_d, the image over the targets and the gauge row |
| A fault | `error(p) <targets> x <Q..> rot <+-Q..> late <+-Q..>`: the flips, the axes its X part anticommutes with (tau), and its pi/4 rotations E in Z_4, folded to +-1, split at t_c | `ERROR(p)` (a subgroup of faults) or `ERROR[T<k>]` (a table of faults) with rows `D<j>=v A<g>=v`: the symptom f and the axis shifts tau, in Z_d |
| What a fault does to later T gates | it leaves a pi/4 rotation about each axis it shifts, and its X part negates every later rotation about the axes in `x`, so the lines act in file (time) order | it leaves a quadratic phase gate with exponent e = lambda sigma tau, linear in the fault, and a Pauli quadratic in the fault; an X part adds a Pauli instead of negating, so the composite depends only on the summed rows (F, T) and the order of the faults does not enter |
| Clifford circuit | the text is the stim DEM, byte for byte | the mechanisms are those of `sdim.dem` with no axis entries |

Cost per shot: xtim's DEM sampler composes the fired lines in file order; sdim's adds up the
fired rows and then draws one coin per gauge column of the rotated axes, in O(sum over rotated
axes of (|kappa_g| + |img_g|)), with nothing that depends on d (`MAGIC.md` section 11).
<!-- END suite:xtim -->

## sdim against QuickQudits at prime d

<!-- BEGIN suite:quickqudits -->
Run 2026-12-11T04:35:23 to 2026-12-11T05:15:59: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 3dfe6ec67585.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 3dfe6ec

Modelling differences, all forced by what QuickQudits 1.0.1 supports:

- Both tools run the `fresh_ancillas=True` circuits: every round has its own ancillas, every qudit starts
  in |0> with an R right before its first use and is never touched after its measurement. QuickQudits
  has no reset, so its circuit leaves out R (the qudit is in |0> there) and keeps the noise after it.
  sdim runs the circuit with its RESETs (each one a measurement and a correction in its tableau and
  frame sampler), except in `tableau_run`, where both run the same gate list without R; the last column
  of the tableau table below is sdim's one run with the R ops kept.
- QuickQudits' samplers measure every qudit once, at the end (an M gate is a placeholder they skip).
  Since no qudit is used after its M, this gives the same distribution; record k is the final value of
  qudit `record_qudit[k]`.
- Noise "dep" (DEP2 after two-qudit gates) has no QuickQudits equivalent, so both tools run "dep1"
  (DEP1 on each qudit of a two-qudit gate instead) and "biased" (PAULI1). DEP1(p) is QuickQudits'
  scalar `add_noise_channel(q, p)` (1 - p for the identity, p / (d^2 - 1) for each other Weyl
  operator), XERR and PAULI1 are (d, d) tables of the probability of X^a Z^b.
- QuickQudits stores every noise channel as a dense table of d^2 probabilities and samples it with
  `rng.choice(d * d, p=table)` at every noise location of every sampling call, so noisy circuits at
  q >= 65537 need tens of GB or more: those cells are "memory", decided before trying (the reason gives
  the estimate). Without noise QuickQudits runs at every prime d up to 2147483629.
- QuickQudits has no detectors: its detector values are computed from its records by
  `circuits.detector_values` (NumPy), which is inside the timed `frame_sample` and `frame_compile` calls.
  `measure_sample` is its sampler alone. It has no detector error model, so the DEM steps are sdim only.
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference
  (as each sdim call runs a reference shot), and returns int64 (shots, qudits) arrays; shots per call
  are capped so that a call stays within about 40% of the memory limit. For both tools the per-shot
  times therefore hold that reference run spread over the batch (at least `min_batch` = 4096 shots
  and 1 s per call), which is a large part of the per-shot time at the largest L.
- The QuickQudits circuit is built with its public API, creating each distinct noise model once with
  `add_noise_channel` and appending the same NoiseChannel gate elsewhere with `QuantumCircuit.append`;
  `add_noise_channel` at every location would rebuild and hash a d^2 table each time. The build step
  checks the translation op by op (gate, qudits, dagger flag, stored noise table) and checks the gate
  conventions on a small circuit at the job's d on QuickQudits' Python engine (the one its Pauli frame
  sampler uses); `tableau_run` checks them on its Numba engine after its timing.
- QuickQudits' `tableau_run` is `Tableau(n, d)`, `apply_circuit` (its Numba engine) and
  `measure_all`; sdim's is `Program(circuit).simulate(shots=1)` (its compiled tableau runner). Both
  include building the tableau.


### Correctness: noisy statistics

Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the same circuits, for detectors and the observable (`stats_frame`) and for the measurement records (`stats_measure`, record k is the k-th M of the circuit on both sides): every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | statistics | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition L=3 d=3 dep1 p=0.01 | detectors | agree | 135 | 3.19 | 4.48 | 0.71 | 300,000 | 0.0741 | 6.8e-04 | 4.4e-03 |
| repetition L=3 d=3 dep1 p=0.01 | measurements | agree | 135 | 1.95 | 4.48 | 0.50 | 300,000 | 0.0825 | 7.1e-04 | 4.6e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | detectors | agree | 135 | 3.44 | 4.48 | 2.61 | 300,000 | 0.0439 | 5.3e-04 | 3.4e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | measurements | agree | 135 | 3.19 | 4.48 | 1.86 | 300,000 | 0.0433 | 5.3e-04 | 3.4e-03 |
| rotated L=3 d=3 dep1 p=0.01 | detectors | agree | 975 | 3.44 | 4.89 | 0.85 | 300,000 | 0.1487 | 9.2e-04 | 6.3e-03 |
| rotated L=3 d=3 dep1 p=0.01 | measurements | agree | 1,683 | 3.24 | 4.99 | 1.09 | 300,000 | 0.6662 | 1.2e-03 | 8.5e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.73 | 4.89 | 1.14 | 300,000 | 0.0679 | 6.5e-04 | 4.4e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 1,683 | 3.52 | 4.99 | 0.96 | 300,000 | 0.6660 | 1.2e-03 | 8.5e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | detectors | agree | 2,109 | 2.68 | 5.04 | 0.65 | 300,000 | 0.1722 | 9.7e-04 | 6.8e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | measurements | agree | 3,675 | 4.04 | 5.14 | 1.02 | 300,000 | 0.6662 | 1.2e-03 | 8.6e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 2,109 | 2.88 | 5.04 | 0.85 | 300,000 | 0.0662 | 6.4e-04 | 4.5e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 3,675 | 3.46 | 5.14 | 1.15 | 300,000 | 0.6659 | 1.2e-03 | 8.6e-03 |
| repetition L=3 d=5 dep1 p=0.01 | detectors | agree | 225 | 2.63 | 4.59 | 1.19 | 100,000 | 0.0787 | 1.2e-03 | 7.9e-03 |
| repetition L=3 d=5 dep1 p=0.01 | measurements | agree | 225 | 2.16 | 4.59 | 0.64 | 100,000 | 0.0904 | 1.3e-03 | 8.4e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | detectors | agree | 225 | 2.90 | 4.59 | 1.43 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | measurements | agree | 225 | 2.86 | 4.59 | 1.17 | 100,000 | 0.0437 | 9.1e-04 | 6.0e-03 |
| rotated L=3 d=5 dep1 p=0.01 | detectors | agree | 1,625 | 3.08 | 4.99 | 0.70 | 100,000 | 0.1640 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=5 dep1 p=0.01 | measurements | agree | 2,805 | 3.34 | 5.09 | 1.02 | 100,000 | 0.7993 | 1.8e-03 | 1.3e-02 |
| rotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 1,625 | 3.87 | 4.99 | 0.94 | 100,000 | 0.0680 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 2,805 | 3.11 | 5.09 | 0.95 | 100,000 | 0.7997 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | detectors | agree | 3,515 | 3.57 | 5.13 | 0.83 | 100,000 | 0.1895 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | measurements | agree | 6,125 | 4.50 | 5.24 | 1.01 | 100,000 | 0.7994 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 3,515 | 3.23 | 5.13 | 0.85 | 100,000 | 0.0670 | 1.1e-03 | 7.9e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 6,125 | 3.59 | 5.24 | 0.96 | 100,000 | 0.8000 | 1.8e-03 | 1.3e-02 |
| repetition L=3 d=7 dep1 p=0.01 | detectors | agree | 315 | 2.43 | 4.66 | 1.11 | 100,000 | 0.0810 | 1.2e-03 | 8.1e-03 |
| repetition L=3 d=7 dep1 p=0.01 | measurements | agree | 315 | 2.21 | 4.66 | 0.52 | 100,000 | 0.0940 | 1.3e-03 | 8.6e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | detectors | agree | 315 | 3.25 | 4.66 | 1.48 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | measurements | agree | 315 | 2.89 | 4.66 | 1.13 | 100,000 | 0.0437 | 9.1e-04 | 6.1e-03 |
| rotated L=3 d=7 dep1 p=0.01 | detectors | agree | 2,275 | 3.06 | 5.05 | 0.68 | 100,000 | 0.1704 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=7 dep1 p=0.01 | measurements | agree | 3,927 | 3.23 | 5.15 | 0.99 | 100,000 | 0.8573 | 1.6e-03 | 1.1e-02 |
| rotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 2,275 | 4.00 | 5.05 | 0.94 | 100,000 | 0.0682 | 1.1e-03 | 7.9e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 3,927 | 3.95 | 5.15 | 0.90 | 100,000 | 0.8568 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | detectors | agree | 4,921 | 3.37 | 5.20 | 0.83 | 100,000 | 0.1983 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | measurements | agree | 8,575 | 4.34 | 5.30 | 1.17 | 100,000 | 0.8565 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 4,921 | 3.05 | 5.20 | 0.76 | 100,000 | 0.0672 | 1.1e-03 | 8.0e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 8,575 | 3.19 | 5.30 | 0.90 | 100,000 | 0.8564 | 1.6e-03 | 1.1e-02 |
| rotated L=5 d=3 dep1 p=0.01 | detectors | agree | 22,143 | 4.26 | 5.47 | 1.00 | 100,000 | 0.2099 | 1.8e-03 | 1.4e-02 |
| rotated L=5 d=3 dep1 p=0.01 | measurements | agree | 31,755 | 4.68 | 5.53 | 1.07 | 100,000 | 0.6658 | 2.1e-03 | 1.6e-02 |
| rotated L=5 d=5 biased(10) p=0.01 | detectors | agree | 36,905 | 4.08 | 5.56 | 1.40 | 100,000 | 0.0710 | 1.1e-03 | 8.6e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | measurements | agree | 52,925 | 4.13 | 5.62 | 1.24 | 100,000 | 0.7991 | 1.8e-03 | 1.4e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | detectors | agree | 142,107 | 4.81 | 5.79 | 1.07 | 100,000 | 0.2323 | 1.9e-03 | 1.5e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | measurements | agree | 204,127 | 4.32 | 5.85 | 1.01 | 100,000 | 0.8561 | 1.6e-03 | 1.2e-02 |
| repetition L=5 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.27 | 4.89 | 0.96 | 100,000 | 0.0466 | 9.4e-04 | 6.5e-03 |
| repetition L=5 d=3 biased(10) p=0.01 | measurements | agree | 975 | 2.87 | 4.89 | 0.83 | 100,000 | 0.0483 | 9.6e-04 | 6.6e-03 |
| rotated L=3 d=257 dep1 p=0.01 | detectors | agree | 1,225 | 3.45 | 4.93 | 0.77 | 100,000 | 0.1900 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=257 dep1 p=0.01 | measurements | agree | 2,145 | 3.71 | 5.04 | 0.98 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | measurements | agree | 2,145 | 3.30 | 5.04 | 0.82 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=1031 dep1 p=0.01 | detectors | agree | 1,225 | 4.06 | 4.93 | 0.94 | 100,000 | 0.1903 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=1031 dep1 p=0.01 | measurements | agree | 2,145 | 3.27 | 5.04 | 1.24 | 100,000 | 0.9990 | 1.4e-04 | 1.0e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | measurements | agree | 2,145 | 3.16 | 5.04 | 0.94 | 100,000 | 0.9989 | 1.5e-04 | 1.0e-03 |

### Correctness: noiseless determinism

Detectors and the observable of the noiseless circuits must all be 0. `tableau run` is one shot of `tableau_run` (also the noiseless tableau runs of the speed sweeps), `frame sampler` the shots of `stats_frame`.

| circuit | path | sdim | quickqudits |
|---|---|---|---|
| rotated L=3 d=3 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=3 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=11 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=17 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=25 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=5 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=7 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=11 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=13 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=31 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=127 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=257 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1031 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=65537 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1000003 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=2147483629 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |

Measurement records of the noiseless circuits (which outcomes are random, and their pairwise correlations and joint values; histograms for d <= 16), sdim against QuickQudits:

| circuit | verdict | tests | max abs z | threshold | shots each |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | agree | 693 | 2.81 | 4.82 | 20,000 |
| rotated L=3 d=65537 none | agree | 861 | 1.73 | 4.86 | 20,000 |
| rotated L=3 d=1000003 none | agree | 861 | 1.00 | 4.86 | 20,000 |
| rotated L=3 d=2147483629 none | agree | 861 | 0.00 | 4.86 | 20,000 |
| repetition L=3 d=65537 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=65537 none | agree | 1,891 | 1.73 | 5.02 | 20,000 |
| repetition L=3 d=1000003 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=1000003 none | agree | 1,891 | 1.00 | 5.02 | 20,000 |
| repetition L=3 d=2147483629 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=2147483629 none | agree | 1,891 | 0.00 | 5.02 | 20,000 |
| rotated L=7 d=65537 none | agree | 93,961 | 2.00 | 5.72 | 20,000 |
| rotated L=7 d=1000003 none | agree | 93,961 | 1.41 | 5.72 | 20,000 |
| rotated L=7 d=2147483629 none | agree | 93,961 | 0.00 | 5.72 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against L (d = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 587 us (568 us - 796 us) | 269 us (261 us - 319 us) | 0.458 |
| rotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.71 ms - 1.91 ms) | 1.11 ms (1.08 ms - 1.12 ms) | 0.639 |
| rotated L=7 d=3 dep1 p=0.001 | 4.25 ms (4.12 ms - 4.34 ms) | 3.33 ms (3.29 ms - 3.42 ms) | 0.785 |
| rotated L=9 d=3 dep1 p=0.001 | 9 ms (8.43 ms - 73.9 ms) | 7.58 ms (7.43 ms - 34.1 ms) | 0.842 |
| rotated L=11 d=3 dep1 p=0.001 | 16.9 ms (16.4 ms - 87.4 ms) | 33.4 ms (13.7 ms - 35 ms) | 1.97 |
| rotated L=13 d=3 dep1 p=0.001 | 92.1 ms (26.3 ms - 95 ms) | 43.1 ms (22.3 ms - 47.6 ms) | 0.468 |
| repetition L=3 d=3 dep1 p=0.001 | 236 us (227 us - 240 us) | 98 us (89.7 us - 105 us) | 0.415 |
| repetition L=5 d=3 dep1 p=0.001 | 429 us (418 us - 477 us) | 176 us (174 us - 202 us) | 0.411 |
| repetition L=9 d=3 dep1 p=0.001 | 1.03 ms (998 us - 1.26 ms) | 466 us (457 us - 517 us) | 0.45 |
| repetition L=13 d=3 dep1 p=0.001 | 1.9 ms (1.84 ms - 1.94 ms) | 921 us (893 us - 949 us) | 0.485 |
| repetition L=17 d=3 dep1 p=0.001 | 2.88 ms (2.79 ms - 2.96 ms) | 1.7 ms (1.69 ms - 1.83 ms) | 0.59 |
| repetition L=25 d=3 dep1 p=0.001 | 6.04 ms (5.83 ms - 70.2 ms) | 3.79 ms (3.57 ms - 3.84 ms) | 0.628 |
| unrotated L=3 d=3 dep1 p=0.001 | 723 us (687 us - 998 us) | 394 us (389 us - 432 us) | 0.545 |
| unrotated L=5 d=3 dep1 p=0.001 | 2.55 ms (2.43 ms - 2.69 ms) | 2.06 ms (2.02 ms - 2.08 ms) | 0.808 |
| unrotated L=7 d=3 dep1 p=0.001 | 7.17 ms (6.95 ms - 84.1 ms) | 6.18 ms (6.14 ms - 25.9 ms) | 0.862 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 391 us (369 us - 403 us) | 2.38 ms (2.37 ms - 2.57 ms) | 6.07 |
| rotated L=5 d=3 dep1 p=0.001 | 1.3 ms (1.27 ms - 1.35 ms) | 14.1 ms (14 ms - 14.1 ms) | 10.8 |
| rotated L=7 d=3 dep1 p=0.001 | 4.46 ms (4.43 ms - 4.49 ms) | 51.8 ms (51.7 ms - 52.3 ms) | 11.6 |
| rotated L=9 d=3 dep1 p=0.001 | 22.5 ms (22.4 ms - 103 ms) | 163 ms (163 ms - 166 ms) | 7.24 |
| rotated L=11 d=3 dep1 p=0.001 | 64.7 ms (64 ms - 65 ms) | 451 ms (449 ms - 453 ms) | 6.97 |
| rotated L=13 d=3 dep1 p=0.001 | 154 ms (153 ms - 155 ms) | 1.13 s (1.12 s - 1.13 s) | 7.29 |
| repetition L=3 d=3 dep1 p=0.001 | 136 us (128 us - 167 us) | 444 us (434 us - 468 us) | 3.26 |
| repetition L=5 d=3 dep1 p=0.001 | 250 us (235 us - 278 us) | 1.39 ms (1.38 ms - 1.5 ms) | 5.54 |
| repetition L=9 d=3 dep1 p=0.001 | 494 us (484 us - 544 us) | 4.82 ms (4.78 ms - 4.92 ms) | 9.74 |
| repetition L=13 d=3 dep1 p=0.001 | 985 us (929 us - 1.23 ms) | 11.4 ms (11.3 ms - 11.4 ms) | 11.5 |
| repetition L=17 d=3 dep1 p=0.001 | 1.62 ms (1.57 ms - 1.7 ms) | 22.5 ms (22.5 ms - 22.8 ms) | 13.9 |
| repetition L=25 d=3 dep1 p=0.001 | 13.4 ms (13.3 ms - 13.6 ms) | 65.7 ms (65.6 ms - 66 ms) | 4.89 |
| unrotated L=3 d=3 dep1 p=0.001 | 507 us (499 us - 531 us) | 3.94 ms (3.91 ms - 3.94 ms) | 7.77 |
| unrotated L=5 d=3 dep1 p=0.001 | 2.46 ms (2.44 ms - 2.49 ms) | 28 ms (27.9 ms - 28.1 ms) | 11.4 |
| unrotated L=7 d=3 dep1 p=0.001 | 22.9 ms (22.2 ms - 23.9 ms) | 129 ms (129 ms - 129 ms) | 5.63 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.34 ms (2.32 ms - 2.39 ms) | 7.41 ms (7.2 ms - 7.56 ms) | 3.16 |
| rotated L=5 d=3 dep1 p=0.001 | 8.93 ms (8.89 ms - 9.09 ms) | 40 ms (40 ms - 40.8 ms) | 4.49 |
| rotated L=7 d=3 dep1 p=0.001 | 25.4 ms (25.2 ms - 25.7 ms) | 129 ms (128 ms - 129 ms) | 5.06 |
| rotated L=9 d=3 dep1 p=0.001 | 60.4 ms (59.6 ms - 143 ms) | 347 ms (343 ms - 348 ms) | 5.75 |
| rotated L=11 d=3 dep1 p=0.001 | 134 ms (131 ms - 143 ms) | 824 ms (819 ms - 828 ms) | 6.17 |
| rotated L=13 d=3 dep1 p=0.001 | 296 ms (294 ms - 384 ms) | 1.92 s (1.79 s - 2.01 s) | 6.49 |
| repetition L=3 d=3 dep1 p=0.001 | 1e+03 us (940 us - 1.04 ms) | 1.44 ms (1.4 ms - 1.48 ms) | 1.44 |
| repetition L=5 d=3 dep1 p=0.001 | 1.82 ms (1.79 ms - 1.83 ms) | 4.37 ms (4.24 ms - 4.46 ms) | 2.41 |
| repetition L=9 d=3 dep1 p=0.001 | 4.57 ms (4.54 ms - 4.65 ms) | 14.2 ms (14.2 ms - 14.4 ms) | 3.11 |
| repetition L=13 d=3 dep1 p=0.001 | 9.35 ms (9.09 ms - 10 ms) | 32 ms (31.9 ms - 32.2 ms) | 3.42 |
| repetition L=17 d=3 dep1 p=0.001 | 15.3 ms (15.3 ms - 15.4 ms) | 59.5 ms (59.3 ms - 59.6 ms) | 3.89 |
| repetition L=25 d=3 dep1 p=0.001 | 35.2 ms (34.9 ms - 35.3 ms) | 155 ms (154 ms - 190 ms) | 4.4 |
| unrotated L=3 d=3 dep1 p=0.001 | 3.25 ms (3.19 ms - 3.27 ms) | 11.6 ms (11.5 ms - 11.6 ms) | 3.56 |
| unrotated L=5 d=3 dep1 p=0.001 | 15 ms (15 ms - 15.3 ms) | 72.4 ms (72.3 ms - 72.5 ms) | 4.82 |
| unrotated L=7 d=3 dep1 p=0.001 | 50.4 ms (49 ms - 52.6 ms) | 278 ms (277 ms - 279 ms) | 5.51 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 194 ns (191 ns - 195 ns) | 9.6 us (9.49 us - 9.7 us) | 49.6 |
| rotated L=5 d=3 dep1 p=0.001 | 1.02 us (1.01 us - 1.03 us) | 54.6 us (53.9 us - 55.9 us) | 53.8 |
| rotated L=7 d=3 dep1 p=0.001 | 3.17 us (3.08 us - 3.23 us) | 145 us (141 us - 147 us) | 45.7 |
| rotated L=9 d=3 dep1 p=0.001 | 7.87 us (7.85 us - 8.27 us) | 370 us (366 us - 374 us) | 47.1 |
| rotated L=11 d=3 dep1 p=0.001 | 15 us (14.6 us - 15.1 us) | 789 us (776 us - 815 us) | 52.4 |
| rotated L=13 d=3 dep1 p=0.001 | 30 us (29.4 us - 31.9 us) | 1.49 ms (1.47 ms - 1.53 ms) | 49.6 |
| repetition L=3 d=3 dep1 p=0.001 | 33.7 ns (33.2 ns - 35.9 ns) | 1.73 us (1.7 us - 1.74 us) | 51.4 |
| repetition L=5 d=3 dep1 p=0.001 | 96.6 ns (96.2 ns - 99.3 ns) | 7.61 us (7.58 us - 7.73 us) | 78.8 |
| repetition L=9 d=3 dep1 p=0.001 | 344 ns (343 ns - 347 ns) | 21.2 us (21 us - 21.6 us) | 61.6 |
| repetition L=13 d=3 dep1 p=0.001 | 743 ns (742 ns - 755 ns) | 42.1 us (41.1 us - 42.4 us) | 56.7 |
| repetition L=17 d=3 dep1 p=0.001 | 1.36 us (1.35 us - 1.36 us) | 67.9 us (67.1 us - 68.8 us) | 50.1 |
| repetition L=25 d=3 dep1 p=0.001 | 3.29 us (3.26 us - 3.36 us) | 154 us (153 us - 156 us) | 46.8 |
| unrotated L=3 d=3 dep1 p=0.001 | 296 ns (294 ns - 371 ns) | 15.8 us (15.7 us - 15.9 us) | 53.4 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.68 us (1.68 us - 1.69 us) | 94.3 us (93.2 us - 95.8 us) | 56 |
| unrotated L=7 d=3 dep1 p=0.001 | 6.43 us (6.41 us - 6.48 us) | 278 us (277 us - 280 us) | 43.2 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 230 ns (228 ns - 252 ns) | 11.4 us (11.4 us - 11.9 us) | 49.8 |
| rotated L=5 d=3 dep1 p=0.001 | 1.14 us (1.13 us - 1.15 us) | 52.6 us (52.1 us - 52.9 us) | 46.2 |
| rotated L=7 d=3 dep1 p=0.001 | 3.43 us (3.37 us - 3.53 us) | 146 us (145 us - 147 us) | 42.6 |
| rotated L=9 d=3 dep1 p=0.001 | 8.51 us (8.48 us - 8.9 us) | 362 us (349 us - 371 us) | 42.6 |
| rotated L=11 d=3 dep1 p=0.001 | 16 us (15.9 us - 16.7 us) | 773 us (764 us - 788 us) | 48.3 |
| rotated L=13 d=3 dep1 p=0.001 | 31.3 us (30.8 us - 33.4 us) | 1.46 ms (1.44 ms - 1.51 ms) | 46.6 |
| repetition L=3 d=3 dep1 p=0.001 | 40.4 ns (38.5 ns - 43.4 ns) | 1.69 us (1.66 us - 1.72 us) | 41.7 |
| repetition L=5 d=3 dep1 p=0.001 | 112 ns (112 ns - 115 ns) | 6.78 us (6.76 us - 6.86 us) | 60.4 |
| repetition L=9 d=3 dep1 p=0.001 | 388 ns (387 ns - 393 ns) | 17.8 us (17.7 us - 18.5 us) | 45.9 |
| repetition L=13 d=3 dep1 p=0.001 | 843 ns (830 ns - 871 ns) | 40.2 us (39.8 us - 41.4 us) | 47.7 |
| repetition L=17 d=3 dep1 p=0.001 | 1.52 us (1.49 us - 1.52 us) | 64.5 us (64 us - 64.9 us) | 42.6 |
| repetition L=25 d=3 dep1 p=0.001 | 3.68 us (3.58 us - 3.74 us) | 147 us (147 us - 150 us) | 40 |
| unrotated L=3 d=3 dep1 p=0.001 | 339 ns (338 ns - 341 ns) | 15.9 us (15.5 us - 16.1 us) | 47 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.88 us (1.87 us - 1.89 us) | 94.2 us (92.1 us - 96.1 us) | 50.2 |
| unrotated L=7 d=3 dep1 p=0.001 | 7.12 us (7.01 us - 7.38 us) | 296 us (294 us - 299 us) | 41.5 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.05 ms (1.96 ms - 2.12 ms) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 7.55 ms (7.51 ms - 7.68 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 20.5 ms (20.3 ms - 20.6 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 43.3 ms (43 ms - 47.6 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 82.2 ms (81.4 ms - 178 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 138 ms (137 ms - 139 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 837 us (810 us - 941 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 1.65 ms (1.59 ms - 1.7 ms) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 3.95 ms (3.94 ms - 3.97 ms) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 7.75 ms (7.65 ms - 7.9 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 12.7 ms (12.7 ms - 13 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 26.9 ms (26.9 ms - 27 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 2.78 ms (2.76 ms - 2.82 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 12.6 ms (12.5 ms - 12.8 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 35.8 ms (35.8 ms - 36 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 314 us (302 us - 389 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 1.03 ms (979 us - 1.23 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 2.65 ms (2.6 ms - 2.69 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 5.65 ms (5.62 ms - 5.69 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 10.5 ms (10.3 ms - 10.6 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 17.7 ms (17.6 ms - 18 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 195 us (166 us - 270 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 214 us (208 us - 293 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 327 us (302 us - 371 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 482 us (473 us - 546 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 711 us (681 us - 798 us) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.34 ms (1.3 ms - 1.36 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 431 us (412 us - 470 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.67 ms (1.64 ms - 1.69 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 4.71 ms (4.67 ms - 4.77 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 23.5 ns (23.3 ns - 24.3 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 142 ns (139 ns - 143 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 372 ns (363 ns - 376 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 795 ns (785 ns - 805 ns) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 1.48 us (1.47 us - 1.49 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 2.49 us (2.48 us - 2.5 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 9.25 ns (9.24 ns - 9.34 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 17 ns (16.7 ns - 18.5 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 72.8 ns (71.6 ns - 73.6 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 141 ns (137 ns - 142 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 238 ns (234 ns - 239 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 492 ns (486 ns - 500 ns) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 48.9 ns (48.3 ns - 49 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 227 ns (224 ns - 232 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 652 ns (641 ns - 653 ns) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.71 ms - 1.91 ms) | 1.11 ms (1.08 ms - 1.12 ms) | 0.639 |
| rotated L=5 d=5 dep1 p=0.001 | 1.8 ms (1.66 ms - 1.8 ms) | 1.09 ms (1.07 ms - 1.14 ms) | 0.608 |
| rotated L=5 d=7 dep1 p=0.001 | 1.8 ms (1.7 ms - 1.83 ms) | 1.11 ms (1.08 ms - 1.12 ms) | 0.617 |
| rotated L=5 d=11 dep1 p=0.001 | 1.77 ms (1.65 ms - 1.81 ms) | 1.1 ms (1.07 ms - 1.14 ms) | 0.623 |
| rotated L=5 d=13 dep1 p=0.001 | 1.78 ms (1.63 ms - 1.82 ms) | 1.12 ms (1.09 ms - 1.14 ms) | 0.63 |
| rotated L=5 d=31 dep1 p=0.001 | 1.81 ms (1.69 ms - 1.83 ms) | 1.21 ms (1.19 ms - 1.23 ms) | 0.666 |
| rotated L=5 d=127 dep1 p=0.001 | 1.79 ms (1.65 ms - 1.86 ms) | 2.57 ms (2.52 ms - 2.66 ms) | 1.44 |
| rotated L=5 d=257 dep1 p=0.001 | 1.78 ms (1.66 ms - 1.84 ms) | 8.52 ms (8.49 ms - 8.61 ms) | 4.8 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.75 ms (1.68 ms - 1.89 ms) | 141 ms (140 ms - 142 ms) | 81 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.79 ms (1.68 ms - 1.88 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.78 ms (1.61 ms - 1.82 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.82 ms (1.65 ms - 2.01 ms) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.3 ms (1.27 ms - 1.35 ms) | 14.1 ms (14 ms - 14.1 ms) | 10.8 |
| rotated L=5 d=5 dep1 p=0.001 | 1.28 ms (1.25 ms - 1.33 ms) | 14.6 ms (14.6 ms - 14.7 ms) | 11.4 |
| rotated L=5 d=7 dep1 p=0.001 | 1.3 ms (1.26 ms - 1.33 ms) | 15.4 ms (15.4 ms - 15.4 ms) | 11.8 |
| rotated L=5 d=11 dep1 p=0.001 | 1.29 ms (1.26 ms - 1.33 ms) | 16.1 ms (15.9 ms - 16.3 ms) | 12.5 |
| rotated L=5 d=13 dep1 p=0.001 | 1.29 ms (1.25 ms - 1.33 ms) | 16 ms (15.9 ms - 16.1 ms) | 12.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.31 ms (1.25 ms - 1.32 ms) | 18.5 ms (18.5 ms - 18.9 ms) | 14.2 |
| rotated L=5 d=127 dep1 p=0.001 | 1.29 ms (1.25 ms - 1.32 ms) | 21.5 ms (21.3 ms - 21.5 ms) | 16.6 |
| rotated L=5 d=257 dep1 p=0.001 | 1.3 ms (1.26 ms - 1.35 ms) | 20 ms (19.7 ms - 20.2 ms) | 15.4 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.35 ms (1.32 ms - 1.39 ms) | 22.4 ms (22.4 ms - 22.5 ms) | 16.6 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.35 ms (1.3 ms - 1.47 ms) | 23.9 ms (23.9 ms - 24.1 ms) | 17.7 |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.33 ms (1.29 ms - 1.37 ms) | 30.7 ms (30.6 ms - 30.9 ms) | 23 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.35 ms (1.32 ms - 1.46 ms) | 54.2 ms (53.9 ms - 54.7 ms) | 40.3 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 8.93 ms (8.89 ms - 9.09 ms) | 40 ms (40 ms - 40.8 ms) | 4.49 |
| rotated L=5 d=5 dep1 p=0.001 | 9.01 ms (8.92 ms - 9.14 ms) | 40.2 ms (40 ms - 40.3 ms) | 4.47 |
| rotated L=5 d=7 dep1 p=0.001 | 9.02 ms (8.97 ms - 9.03 ms) | 40.6 ms (40.5 ms - 41 ms) | 4.5 |
| rotated L=5 d=11 dep1 p=0.001 | 9.02 ms (8.95 ms - 9.07 ms) | 42.3 ms (42.2 ms - 42.3 ms) | 4.68 |
| rotated L=5 d=13 dep1 p=0.001 | 8.99 ms (8.98 ms - 9.05 ms) | 42.8 ms (42.8 ms - 43.3 ms) | 4.77 |
| rotated L=5 d=31 dep1 p=0.001 | 9.03 ms (8.94 ms - 9.93 ms) | 53.9 ms (53.7 ms - 54 ms) | 5.96 |
| rotated L=5 d=127 dep1 p=0.001 | 9.09 ms (8.98 ms - 9.15 ms) | 201 ms (200 ms - 211 ms) | 22.1 |
| rotated L=5 d=257 dep1 p=0.001 | 9.04 ms (9.03 ms - 9.14 ms) | 680 ms (676 ms - 703 ms) | 75.2 |
| rotated L=5 d=1031 dep1 p=0.001 | 9.37 ms (9.21 ms - 9.59 ms) | 10.2 s (10.1 s - 10.2 s) | 1.08e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 9.24 ms (9.06 ms - 9.28 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.01 ms (9 ms - 9.14 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.34 ms (9.22 ms - 9.36 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.02 us (1.01 us - 1.03 us) | 54.6 us (53.9 us - 55.9 us) | 53.8 |
| rotated L=5 d=5 dep1 p=0.001 | 1.01 us (1.01 us - 1.02 us) | 52.7 us (52.4 us - 54 us) | 52 |
| rotated L=5 d=7 dep1 p=0.001 | 1.05 us (1.03 us - 1.09 us) | 52.8 us (52.6 us - 53.4 us) | 50.2 |
| rotated L=5 d=11 dep1 p=0.001 | 1.04 us (1.02 us - 1.05 us) | 51.7 us (51.5 us - 51.9 us) | 49.7 |
| rotated L=5 d=13 dep1 p=0.001 | 1.02 us (1 us - 1.02 us) | 53.3 us (52.8 us - 53.8 us) | 52.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.05 us (1.02 us - 1.09 us) | 53.2 us (52.8 us - 55.1 us) | 50.9 |
| rotated L=5 d=127 dep1 p=0.001 | 1.01 us (1.01 us - 1.02 us) | 59.1 us (58.7 us - 59.6 us) | 58.5 |
| rotated L=5 d=257 dep1 p=0.001 | 1.03 us (1.02 us - 1.04 us) | 133 us (132 us - 135 us) | 129 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.03 us (1.03 us - 1.04 us) | 2.54 ms (2.53 ms - 2.56 ms) | 2.46e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.04 us (1.04 us - 1.05 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.06 us (1.05 us - 1.07 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.07 us (1.06 us - 1.08 us) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.14 us (1.13 us - 1.15 us) | 52.6 us (52.1 us - 52.9 us) | 46.2 |
| rotated L=5 d=5 dep1 p=0.001 | 1.12 us (1.11 us - 1.12 us) | 51.8 us (50.8 us - 52.9 us) | 46.3 |
| rotated L=5 d=7 dep1 p=0.001 | 1.14 us (1.13 us - 1.15 us) | 50.7 us (50.3 us - 51 us) | 44.3 |
| rotated L=5 d=11 dep1 p=0.001 | 1.16 us (1.15 us - 1.16 us) | 50.6 us (50.1 us - 51.5 us) | 43.8 |
| rotated L=5 d=13 dep1 p=0.001 | 1.15 us (1.12 us - 1.16 us) | 52 us (51.4 us - 52.2 us) | 45.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.13 us (1.13 us - 1.18 us) | 52.5 us (52.2 us - 52.9 us) | 46.6 |
| rotated L=5 d=127 dep1 p=0.001 | 1.16 us (1.12 us - 1.2 us) | 59.8 us (59 us - 60.4 us) | 51.5 |
| rotated L=5 d=257 dep1 p=0.001 | 1.16 us (1.14 us - 1.16 us) | 132 us (131 us - 132 us) | 114 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.15 us (1.14 us - 1.16 us) | 2.53 ms (2.52 ms - 2.56 ms) | 2.21e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.21 us (1.2 us - 1.23 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.2 us (1.2 us - 1.21 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.19 us (1.19 us - 1.22 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 7.55 ms (7.51 ms - 7.68 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 7.56 ms (7.45 ms - 7.62 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 7.59 ms (7.56 ms - 8.16 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 7.59 ms (7.55 ms - 7.65 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 7.54 ms (7.5 ms - 7.6 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 7.68 ms (7.52 ms - 7.71 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 7.58 ms (7.53 ms - 7.62 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 7.74 ms (7.73 ms - 7.85 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 7.74 ms (7.65 ms - 7.82 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 7.78 ms (7.69 ms - 8.12 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.69 ms (7.66 ms - 7.74 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 8.08 ms (7.99 ms - 8.42 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.03 ms (979 us - 1.23 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 993 us (976 us - 1.04 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 1.02 ms (986 us - 1.12 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 1 ms (983 us - 1.04 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 1.05 ms (975 us - 1.09 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 1 ms (970 us - 1.07 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 1.01 ms (979 us - 1.04 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 1.02 ms (981 us - 1.08 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 1.01 ms (977 us - 1.16 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 1.07 ms (999 us - 1.08 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1 ms (999 us - 1.24 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.06 ms (1 ms - 1.17 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 142 ns (139 ns - 143 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 135 ns (133 ns - 136 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 136 ns (135 ns - 137 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 133 ns (131 ns - 134 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 132 ns (129 ns - 132 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 132 ns (129 ns - 134 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 132 ns (130 ns - 134 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 184 ns (184 ns - 186 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 187 ns (185 ns - 190 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 292 ns (291 ns - 306 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 294 ns (292 ns - 295 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 295 ns (293 ns - 298 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 849 ns (838 ns - 854 ns) | 16.9 us (16.9 us - 17.1 us) | 20 |
| rotated L=5 d=257 none | 866 ns (852 ns - 874 ns) | 17.5 us (17.4 us - 17.5 us) | 20.2 |
| rotated L=5 d=65537 none | 869 ns (853 ns - 889 ns) | 17.3 us (17.3 us - 17.4 us) | 19.9 |
| rotated L=5 d=1000003 none | 895 ns (880 ns - 921 ns) | 17.4 us (17 us - 17.6 us) | 19.5 |
| rotated L=5 d=2147483629 none | 891 ns (883 ns - 893 ns) | 17.5 us (17.4 us - 17.5 us) | 19.6 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 953 ns (950 ns - 962 ns) | 15.4 us (15.3 us - 15.6 us) | 16.2 |
| rotated L=5 d=257 none | 987 ns (974 ns - 997 ns) | 16.3 us (16.1 us - 16.6 us) | 16.5 |
| rotated L=5 d=65537 none | 1.03 us (1.02 us - 1.03 us) | 16.5 us (16.1 us - 16.6 us) | 16.1 |
| rotated L=5 d=1000003 none | 1.03 us (1.01 us - 1.08 us) | 16.1 us (16 us - 16.4 us) | 15.6 |
| rotated L=5 d=2147483629 none | 1.06 us (1.03 us - 1.06 us) | 16 us (16 us - 16.2 us) | 15.2 |


### First calls

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 794 us | 87 ms |
| rotated L=5 d=3 dep1 p=0.001 | 2.52 ms | 87.2 ms |
| rotated L=7 d=3 dep1 p=0.001 | 6.86 ms | 90.3 ms |
| rotated L=9 d=3 dep1 p=0.001 | 10.6 ms | 106 ms |
| rotated L=11 d=3 dep1 p=0.001 | 18.6 ms | 105 ms |
| rotated L=13 d=3 dep1 p=0.001 | 29.7 ms | 112 ms |
| repetition L=3 d=3 dep1 p=0.001 | 464 us | 86.6 ms |
| repetition L=5 d=3 dep1 p=0.001 | 640 us | 90.6 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.31 ms | 86.7 ms |
| repetition L=13 d=3 dep1 p=0.001 | 2.82 ms | 86.5 ms |
| repetition L=17 d=3 dep1 p=0.001 | 3.86 ms | 89.1 ms |
| repetition L=25 d=3 dep1 p=0.001 | 7.5 ms | 89.2 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 915 us | 89.4 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 3.52 ms | 89.2 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 9.32 ms | 91.9 ms |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 118 ms | 107 ms |
| rotated L=5 d=3 dep1 p=0.001 | 198 ms | 118 ms |
| rotated L=7 d=3 dep1 p=0.001 | 131 ms | 180 ms |
| rotated L=9 d=3 dep1 p=0.001 | 142 ms | 268 ms |
| rotated L=11 d=3 dep1 p=0.001 | 267 ms | 554 ms |
| rotated L=13 d=3 dep1 p=0.001 | 367 ms | 1.29 s |
| repetition L=3 d=3 dep1 p=0.001 | 102 ms | 103 ms |
| repetition L=5 d=3 dep1 p=0.001 | 113 ms | 106 ms |
| repetition L=9 d=3 dep1 p=0.001 | 111 ms | 109 ms |
| repetition L=13 d=3 dep1 p=0.001 | 208 ms | 114 ms |
| repetition L=17 d=3 dep1 p=0.001 | 189 ms | 126 ms |
| repetition L=25 d=3 dep1 p=0.001 | 206 ms | 194 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 118 ms | 107 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 195 ms | 165 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 229 ms | 258 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 24.8 ms | 7.43 ms |
| rotated L=5 d=3 dep1 p=0.001 | 31.3 ms | 40.5 ms |
| rotated L=7 d=3 dep1 p=0.001 | 50 ms | 132 ms |
| rotated L=9 d=3 dep1 p=0.001 | 89 ms | 362 ms |
| rotated L=11 d=3 dep1 p=0.001 | 171 ms | 886 ms |
| rotated L=13 d=3 dep1 p=0.001 | 410 ms | 2.01 s |
| repetition L=3 d=3 dep1 p=0.001 | 41.8 ms | 1.64 ms |
| repetition L=5 d=3 dep1 p=0.001 | 24.1 ms | 4.37 ms |
| repetition L=9 d=3 dep1 p=0.001 | 107 ms | 14.6 ms |
| repetition L=13 d=3 dep1 p=0.001 | 39.1 ms | 32.7 ms |
| repetition L=17 d=3 dep1 p=0.001 | 38.4 ms | 61.8 ms |
| repetition L=25 d=3 dep1 p=0.001 | 67.3 ms | 159 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 25.4 ms | 11.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 38.1 ms | 73.9 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 83.8 ms | 321 ms |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.25 ms | 7.34 ms |
| rotated L=5 d=3 dep1 p=0.001 | 8.9 ms | 40.6 ms |
| rotated L=7 d=3 dep1 p=0.001 | 25.3 ms | 131 ms |
| rotated L=9 d=3 dep1 p=0.001 | 60.8 ms | 355 ms |
| rotated L=11 d=3 dep1 p=0.001 | 128 ms | 834 ms |
| rotated L=13 d=3 dep1 p=0.001 | 287 ms | 1.98 s |
| repetition L=3 d=3 dep1 p=0.001 | 1.09 ms | 1.51 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.78 ms | 4.24 ms |
| repetition L=9 d=3 dep1 p=0.001 | 4.5 ms | 14.8 ms |
| repetition L=13 d=3 dep1 p=0.001 | 9.85 ms | 32.5 ms |
| repetition L=17 d=3 dep1 p=0.001 | 15.1 ms | 60.1 ms |
| repetition L=25 d=3 dep1 p=0.001 | 35.2 ms | 156 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3.22 ms | 11.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 14.9 ms | 73.2 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 48 ms | 281 ms |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 4.97 ms | 7.35 ms |
| rotated L=5 d=3 dep1 p=0.001 | 11.4 ms | 39.6 ms |
| rotated L=7 d=3 dep1 p=0.001 | 27.5 ms | 131 ms |
| rotated L=9 d=3 dep1 p=0.001 | 62.4 ms | 343 ms |
| rotated L=11 d=3 dep1 p=0.001 | 137 ms | 811 ms |
| rotated L=13 d=3 dep1 p=0.001 | 290 ms | 2 s |
| repetition L=3 d=3 dep1 p=0.001 | 3.28 ms | 1.62 ms |
| repetition L=5 d=3 dep1 p=0.001 | 4.45 ms | 4.25 ms |
| repetition L=9 d=3 dep1 p=0.001 | 7.16 ms | 14.3 ms |
| repetition L=13 d=3 dep1 p=0.001 | 11.7 ms | 31.8 ms |
| repetition L=17 d=3 dep1 p=0.001 | 17.8 ms | 58.7 ms |
| repetition L=25 d=3 dep1 p=0.001 | 36.7 ms | 152 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 5.84 ms | 11.6 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 17.4 ms | 73.5 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 50.2 ms | 283 ms |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 7.92 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 13.7 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 119 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 51.5 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 97 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 149 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 6.41 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 7.63 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 9.91 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 14 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 19.3 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 34.5 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 8.78 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 19.6 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 43.4 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.99 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 8.2 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 9.7 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 14.1 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 17.6 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 24.8 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 6.49 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 6.83 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 6.79 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 6.95 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 7.46 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 7.86 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 6.99 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 8.73 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 11.6 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 36.8 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 53.5 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 89.6 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 159 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 276 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 481 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 35.6 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 35.8 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 36.5 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 47.5 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 60.2 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 83.6 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 42.4 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 82.5 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 135 us | not supported |

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 2.5 ms | 86.3 ms |
| rotated L=5 d=7 dep1 p=0.001 | 2.49 ms | 86.1 ms |
| rotated L=5 d=11 dep1 p=0.001 | 2.5 ms | 87.5 ms |
| rotated L=5 d=13 dep1 p=0.001 | 2.51 ms | 85.9 ms |
| rotated L=5 d=31 dep1 p=0.001 | 2.52 ms | 90 ms |
| rotated L=5 d=127 dep1 p=0.001 | 2.55 ms | 88.1 ms |
| rotated L=5 d=257 dep1 p=0.001 | 2.43 ms | 98.7 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 2.49 ms | 240 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 2.44 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 2.48 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 2.56 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 193 ms | 117 ms |
| rotated L=5 d=7 dep1 p=0.001 | 198 ms | 117 ms |
| rotated L=5 d=11 dep1 p=0.001 | 193 ms | 120 ms |
| rotated L=5 d=13 dep1 p=0.001 | 194 ms | 120 ms |
| rotated L=5 d=31 dep1 p=0.001 | 196 ms | 124 ms |
| rotated L=5 d=127 dep1 p=0.001 | 193 ms | 128 ms |
| rotated L=5 d=257 dep1 p=0.001 | 198 ms | 145 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 202 ms | 122 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 199 ms | 156 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 193 ms | 160 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 201 ms | 188 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 31.4 ms | 40.7 ms |
| rotated L=5 d=7 dep1 p=0.001 | 31.4 ms | 41.4 ms |
| rotated L=5 d=11 dep1 p=0.001 | 31.4 ms | 43.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 31.3 ms | 44 ms |
| rotated L=5 d=31 dep1 p=0.001 | 31.5 ms | 54.9 ms |
| rotated L=5 d=127 dep1 p=0.001 | 31.4 ms | 201 ms |
| rotated L=5 d=257 dep1 p=0.001 | 32.1 ms | 691 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 33.2 ms | 10.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 31.8 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 31.3 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 32.1 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 8.86 ms | 41 ms |
| rotated L=5 d=7 dep1 p=0.001 | 8.87 ms | 41.9 ms |
| rotated L=5 d=11 dep1 p=0.001 | 8.9 ms | 42.7 ms |
| rotated L=5 d=13 dep1 p=0.001 | 8.88 ms | 43.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 8.93 ms | 54.9 ms |
| rotated L=5 d=127 dep1 p=0.001 | 8.91 ms | 202 ms |
| rotated L=5 d=257 dep1 p=0.001 | 8.95 ms | 683 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 9.38 ms | 10.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 9.37 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.03 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.2 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 11.5 ms | 40.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 13.2 ms | 41.3 ms |
| rotated L=5 d=11 dep1 p=0.001 | 12 ms | 42.3 ms |
| rotated L=5 d=13 dep1 p=0.001 | 11.5 ms | 42.9 ms |
| rotated L=5 d=31 dep1 p=0.001 | 11.9 ms | 53.1 ms |
| rotated L=5 d=127 dep1 p=0.001 | 11.4 ms | 200 ms |
| rotated L=5 d=257 dep1 p=0.001 | 11.4 ms | 678 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 11.9 ms | 10.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 11.6 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 12 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 11.9 ms | memory |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 13.8 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 14.6 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 14.2 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 14.4 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 14.4 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 14.4 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 14.2 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 16.1 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 7.68 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 8.25 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 7.73 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 10.5 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 7.99 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 7.77 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 7.94 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 7.85 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 7.72 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.83 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 8.11 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 52.8 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 51.3 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 95.6 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 50.9 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 52.9 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 52.7 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 76.3 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 70.3 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 55.5 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 53.8 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 55.8 us | not supported |


### Tableau run in detail

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 109 us | 2.29 ms | 517 us |
| rotated L=3 d=65537 none | 33 | int64 | 121 us | 4.07 ms | 488 us |
| rotated L=3 d=1000003 none | 33 | int64 | 120 us | 4.92 ms | 487 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 125 us | 9.38 ms | 534 us |
| repetition L=3 d=65537 none | 9 | int64 | 19 us | 711 us | 210 us |
| unrotated L=3 d=65537 none | 49 | int64 | 217 us | 6.42 ms | 770 us |
| repetition L=3 d=1000003 none | 9 | int64 | 27.8 us | 986 us | 216 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 216 us | 8.41 ms | 781 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 26.4 us | 2.53 ms | 215 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 220 us | 15.8 ms | 761 us |
| rotated L=7 d=65537 none | 385 | int64 | 14 ms | 76.9 ms | 10.3 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 14.1 ms | 103 ms | 9.61 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 13.9 ms | 177 ms | 9.74 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 110 us | 2.32 ms | 494 us |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.31 ms | 12.8 ms | 2.52 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 9.17 ms | 42.7 ms | 8.82 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 43.7 ms | 121 ms | 24.9 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 164 ms | 304 ms | 153 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 497 ms | 640 ms | 162 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 16.9 us | 421 us | 204 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 49.7 us | 1.4 ms | 323 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 227 us | 4.6 ms | 759 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 851 us | 10.5 ms | 2.05 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.39 ms | 20 ms | 4.43 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 10.8 ms | 54.9 ms | 15.3 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 218 us | 3.71 ms | 672 us |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 3.63 ms | 24.4 ms | 4.32 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 28.8 ms | 99.7 ms | 24.5 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.3 ms | 13.3 ms | 2.55 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.29 ms | 14.1 ms | 2.53 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.27 ms | 14.8 ms | 2.52 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.3 ms | 14.8 ms | 2.53 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.3 ms | 17.9 ms | 2.52 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.29 ms | 20 ms | 2.52 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.35 ms | 18.3 ms | 2.54 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.35 ms | 21.1 ms | 2.55 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.51 ms | 22.3 ms | 2.66 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 1.46 ms | 29.1 ms | 2.63 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.55 ms | 53.2 ms | 2.69 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.


| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 3.14 (6 pts) | 3.58 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 4.19 (6 pts) | 4.18 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 3.26 (6 pts) | 3.75 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.42 (6 pts) | 3.41 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.34 (6 pts) | 3.30 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 2.88 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 2.77 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 3.15 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.53 (6 pts) | 1.74 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 1.93 (6 pts) | 2.32 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.68 (6 pts) | 2.18 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 2.16 (6 pts) | 2.04 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.12 (6 pts) | 2.05 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 1.63 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 0.90 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.94 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 2.69 (3 pts) | 3.25 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 4.38 (3 pts) | 4.10 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.21 (3 pts) | 3.74 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.61 (3 pts) | 3.39 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.57 (3 pts) | 3.45 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 3.01 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 2.81 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.05 (3 pts) | - |


| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | 0.00 (12 pts) | 0.73 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | 0.00 (12 pts) | 0.06 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | 0.00 (12 pts) | 0.89 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | 0.00 (12 pts) | 0.50 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | 0.00 (12 pts) | 0.51 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.05 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.00 (5 pts) | 0.00 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.01 (5 pts) | 0.00 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

![time against L](compare/results/quickqudits_L.png)

![time against q](compare/results/quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')
<!-- END suite:quickqudits -->
