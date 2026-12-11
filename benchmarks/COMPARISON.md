# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at d = 2. QuickQudits handles
prime d, so it is compared at prime d up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

**The timing tables are provisional. They were measured on a loaded machine and are to be re-run.**
The machine has 2 cores and was shared with other jobs during the runs (load average 3 to 8). That
load slows every tool and widens the spread of each cell. The correctness results do not depend
on it.

Every number below comes from one command, run from the repository root with the sdim
environment active:

```bash
export PYTHONPATH=$PWD:$PWD/shepherd/src
nice -n 10 python benchmarks/compare/run.py --timeout 600   # every suite, full size
nice -n 10 python benchmarks/compare/run.py --quick         # smoke run of every step, about 8 minutes
```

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

Where each tool is ahead, at the sizes run here (all timings provisional):

- **stim (d = 2) is faster than sdim at almost every step.** By step, sdim / stim:
  - building the circuit: 2.4 to 16 times
  - compiling the circuit sampler: 136 to 1810 times
  - sampling the circuit: 1.05 to 13 times
  - compiling the DEM sampler: 3.2 to 43 times
  - building the decoder: 4.8 to 31 times
  - decoding: 3.1 to 20 times

  sdim is ahead at two steps:
  - Sampling from the detector error model: sdim is 1.7 to 4.7 times faster in all 24 circuits,
    against stim's faster output form.
  - Building the DEM: sdim is faster in 5 of 24 circuits, the larger rotated and unrotated
    surface codes (L = 9 to 17), by 1.01 to 1.5 times. stim's DEM build grows faster with L
    (L^3.7 to L^3.9 against sdim's L^3.1 to L^3.2).
- **xtim (d = 2) is faster than sdim at every step it has**, in 37 or 38 of 38 circuits per step.
  By step, sdim / xtim:
  - building the circuit: 1.2 to 24 times
  - building the DEM: 1.8 to 98 times
  - compiling the circuit sampler: 1.1 to 37 times
  - sampling the circuit: 2.3 to 230 times
  - sampling the DEM: 1.8 to 14 times

  The circuit sampler gap grows with L: on the surface codes, sdim's sampling time grows as
  about L^4 and xtim's as about L^3. sdim's DEM build has the smaller exponent (L^2.8 to L^3.6
  against xtim's L^4.1 to L^4.5), so that gap shrinks as L grows.

  xtim has no raw measurement sampler and no decoder of its own. It runs T gates on qubits only,
  and sdim runs them at odd prime d only, so no T-gate circuit runs in both.
- **sdim is faster than QuickQudits at every step except building the circuit at small d.**
  - Building the circuit: QuickQudits is faster in 18 of the 20 speed-sweep cells up to d = 31,
    taking 0.18 to 0.65 times sdim's time. sdim is faster in the other two (rotated L = 11 and
    unrotated L = 7, by 1.2 and 1.1 times). Above d = 31 QuickQudits' build grows with d: at
    d = 1031 it takes 169 times sdim's time.
  - Sampling the circuit: QuickQudits is 33 to 59 times slower per shot at d = 3 (rotated code,
    L = 3 to 13), and 2230 times slower at d = 1031.
  - Sampling without noise: QuickQudits is 19 to 41 times slower per shot at every d up to
    2147483629.
  - Running the tableau once: QuickQudits takes 4 to 17 times sdim's time on the rotated code.
  - Scaling: sdim's time does not grow with d at any step (fitted exponents -0.04 to 0.04 in d).
    QuickQudits' noisy steps grow as d^0.4 to d^0.85.
  - Its noisy circuits at d >= 65537 do not fit in memory, because it stores a dense table of d^2
    probabilities per noise channel. A pre-check estimated over 550 GB, so these cells were not
    attempted; the tables list them as `memory`.
  - sdim's tableau run grows faster in L (L^4.5 against L^3.9 on the rotated code), so the gap
    narrows at large L.
  - QuickQudits has no detector error model, no detectors and no decoder interface. It also has
    no reset and no two-qudit noise, so this comparison uses circuits with fresh ancillas and
    one-qudit noise.
- **Only sdim** covers detector error models, DEM sampling and decoding at d > 2. None of the
  other tools has these at d > 2, so those steps are sdim-only in the QuickQudits tables.

## Correctness at a glance

The statistics checks are two-proportion z-tests of sdim against the other tool on:
- every detector's and observable's non-zero rate,
- every pair's joint non-zero rate,
- for d <= 16, every value of every detector.

Each comparison uses a Bonferroni threshold at a family-wise level of 1e-3 over its tests. The
columns are:
- `resolution`: the standard error of the difference between two rates, at the median rate.
- `detectable`: `threshold x resolution`, the difference one test is sure to detect.

| Check | Circuits | Verdict | Shots each side | Error bars |
|---|---|---|---|---|
| sdim circuit sampler vs sdim DEM sampler (suite `sdim`) | 54 circuits: repetition, rotated, unrotated at L = 3; d = 2, 3, 5, 7, 65537, 2147483629; noise dep, biased, dep1; p = 0.01 | 54 of 54 agree; largest \|z\| / threshold 0.97 (see below) | 10^6 | resolution 2.9e-4 to 5.9e-4 |
| sdim vs stim, statistics (3 pairs: frame/frame, DEM/DEM, sdim DEM/stim frame) | 18 circuits: 3 codes x 3 noises at L = 3 and 5, p = 0.01 | 54 of 54 agree; largest \|z\| 4.77 over 265,482 tests (global threshold 5.89) | 10^7 at L = 3, 10^6 at L = 5 | L = 3: resolution 0.9e-4 to 1.6e-4 (detectable 3.9e-4 to 7.8e-4); L = 5: 3.0e-4 to 5.5e-4 (detectable 1.4e-3 to 2.9e-3) |
| sdim DEM vs stim DEM, mechanism by mechanism | the same 18 circuits | 18 of 18 identical symptom sets | - | probabilities differ by at most 5.3e-16 absolute, 6.7e-14 relative |
| Logical error rate, both decoded with PyMatching 2.4.0 | 6 circuits (3 codes at L = 3 and 5) | 6 of 6 agree (\|z\| <= 3.14, threshold 3.76) | 10^6 | Wilson 95% half-widths 0.7e-4 to 3e-4 on rates 0.0014 to 0.024 |
| sdim vs xtim, statistics (4 pairs: xtim twirl vs sdim frame, xtim twirl vs sdim DEM, DEM vs DEM, xtim twirl vs xtim DEM) | 12 circuits: 3 codes x noise dep and biased at L = 3 and 5, p = 0.01 | 48 of 48 agree; largest \|z\| 4.95 (threshold 5.46) | 10^6 | resolution 2.9e-4 to 4.9e-4 |
| sdim DEM vs xtim DEM, mechanism by mechanism | the same 12 circuits | 12 of 12 identical symptom sets | - | at most 1.7e-16 absolute, 1.3e-15 relative |
| sdim vs QuickQudits, detector and measurement statistics | repetition, rotated, unrotated at L = 3 and 5; d = 3, 5, 7, 257, 1031; noise dep1 and biased | 52 of 52 noisy comparisons agree; largest \|z\| / threshold 0.88 | 3 x 10^5 at d = 3 (10^5 at L = 5); 10^5 otherwise | resolution 1.4e-4 to 2.1e-3 |
| Noiseless determinism, sdim and QuickQudits | every noiseless tableau run of the suite (3 codes, L = 3 to 25, d = 3 to 2147483629) and frame-sampler batches at d = 3, 65537, 1000003, 2147483629 | 104 of 104 all zero, 52 per tool (and the 26 noiseless statistics comparisons agree) | 1 shot per tableau run, 2 x 10^4 frame shots | exact |
| Translation of the circuit into QuickQudits, op by op | 49 builds | 49 of 49 equal (gates, qudits, noise tables) | - | exact |

**The closest sdim self-check.** The repetition L = 3, d = 2, biased circuit passed with
max |z| 4.15 against a threshold of 4.28, and its mean z^2 of 2.76 is unusually high. It was
re-run outside the suite, through the same adapter, at 4 x 10^6 shots each: with 10 new seeds
and with the original seed. All 11 runs agree, with max |z| 2.09 to 3.88 and mean z^2 0.62 to 1.90, and the worst test falls on a
different statistic each time. At 4 x 10^6 shots a difference as large as the first run's (about
1.2e-3 in one rate) would give |z| near 8. On the same circuit the stim suite compared each of
sdim's samplers with stim's at 10^7 shots, and both agree (max |z| 2.30 and 2.03). The first run
was therefore a fluctuation. Its 54 tests share 9 columns, so one column that deviates raises
many z values together.

**Where fewer than 10^7 shots were used.** The target was 10^7 shots per tool for the stim
marginals and correlations. This was reached at L = 3 for all 9 stim circuits. At L = 5, and for
xtim and QuickQudits, the shots were cut to what fits in minutes on this machine. At 10^6 shots
the resolution is about 3e-4 to 5e-4, so one test detects a difference in a detector rate of
about 2e-3 to 3e-3.

**What the stim logical error rate check found.** The stim logical error rate at rotated L = 3 is
the closest to the threshold, with z = +3.14. When both tools' samples are decoded by the same
decoder, z drops to +0.07, so the difference comes from the decoders and not from the samplers.
shepherd builds its matching graph by decomposing sdim's hyperedges itself, and stim decomposes
its own model. The two decoders differ by about 0.01% absolute on that circuit (McNemar z = 3.92).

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
  sdim's samplers rerun a reference shot on every call.
- **Limits per cell.** Each cell has a timeout of 300 s (600 s for the QuickQudits suite) and a
  memory limit of 2048 MB per adapter. The runner kills an adapter that goes past either limit
  and restarts it for the next step.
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
| Load average | stim suite 4.0 to 5.7, xtim suite 6.8 to 8.0, QuickQudits suite 3.0 to 6.1, sdim suite 2.6 to 4.1 (other jobs on the machine) |
| Duration of the full runs | stim 57 min, xtim 45 min, QuickQudits 54 min, sdim self-check 6 min; `--quick` for all four 7.2 min (every verdict agrees, no error or timeout) |

### Versions

| Tool | Version | Environment |
|---|---|---|
| sdim | 1.4.0, this checkout (see "Which sdim code" below) | `/root/sdim-venv`: numpy 2.5.5, numba 0.68.1, pymatching 2.4.0 (for shepherd's decoder) |
| stim | 1.16.0 from PyPI; the wheel loads `stim._stim_sse2` on this CPU | `/root/venv-stim`: pymatching 2.4.0, numpy 2.5.5 |
| xtim | 4.4.0 (engine `xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0` (PyPI has 4.3.0 only), MIT licence | `/root/venv-xtim`: numpy 2.5.5 |
| QuickQudits | 1.0.1, installed from commit `20094b0bb533ca8a32b0199ca92ac95e31a46415` with the `plot` extra (arXiv 2603.23641), Apache-2.0 licence | `/root/venv-qq`: numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2, sympy 1.14.0 |

`compare/README.md` gives the install commands of each environment.

### Which sdim code

The tables below come from full runs at commits 6c36dc8 (sdim self-check), daa50a0 (stim), 63d124b
(xtim) and 0b1879c (QuickQudits). The four commits have the same sdim and shepherd code, that of
branch `test` at 85ea26f; between them only files under `benchmarks/` changed. Each suite's
header below names its commit, and the summary in `compare/results/` records it as `sdim_commit`.
A run records the commit itself (the checkout's HEAD), and notes when `sdim/` or `shepherd/src`
have uncommitted changes.

The branch was then brought up to date with `test` at c1934a4, which changes 16 files of sdim
and shepherd. On the merged code (commit 316e544) `run.py --quick` ran every step of every suite
in 7.2 minutes, and every correctness check agreed: sdim self-check 18 of 18; stim 18 of 18
statistical comparisons, 6 of 6 DEMs, 3 of 3 logical error rates; xtim 12 of 12 statistical
comparisons, 3 of 3 DEM line sets and 3 of 3 decompositions; QuickQudits 10 of 10 statistical
comparisons, 16 of 16 determinism checks and 6 of 6 op-by-op translations. No cell had an error
or timeout. The full runs were not repeated on the merged code; that is left to the re-run on a
quiet machine.

## Deviations and limits

- **Timings are provisional.** All timings were taken on a loaded, shared 2-core machine. Some
  cells have a wide spread (a maximum several times the median), and a few close ratios could
  flip on a quiet machine. Examples are sdim's DEM build against stim's at rotated L = 15 and 17
  (1.03 and 1.01) and the one xtim `dem_compile` cell sdim won. On a quiet machine the full runs
  should take less than the times above. The runs on the loaded machine took longer than the
  30 to 45 minutes per suite aimed for.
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
- **The decoders differ.** In the stim logical-error-rate check and the `decode` timing, sdim
  uses shepherd's PyMatching decoder built from sdim's undecomposed DEM: shepherd decomposes the
  hyperedges itself and calls PyMatching once per shot. stim uses
  `pymatching.Matching.from_detector_error_model` on its decomposed DEM and `decode_batch`. Both
  use PyMatching 2.4.0. The `decode` rows therefore time shepherd's wrapper as well as matching.
  Making shepherd's matching graph the same as stim's decomposition is out of scope here.
- **Output formats differ.** stim's and xtim's samplers return bit-packed bytes, and sdim's return
  one byte per value. The stim tables also time stim's unpacked form and compare sdim with the
  faster of the two. The xtim tables add `numpy.unpackbits` in their own column.
- **T gates are not timed.** xtim runs T gates on qubits and sdim runs them at odd prime d, so no
  circuit runs in both. The xtim section compares what each supports and how each builds its
  extended DEM, from their documentation and code.

## Open points

These were seen in the results and not investigated:

- **sdim's lead in DEM sampling.** sdim's DEM sampler is 1.7 to 4.7 times faster than stim's in
  all 24 circuits. Whether part of this lead is a cache effect of how the cells are timed (the
  same compiled sampler and batch size on every call) was not checked.
- **sdim's tableau run grows as L^4.5** on the rotated code at d = 3 (QuickQudits: L^3.9),
  faster than sdim's other steps on the same circuits (L^2.4 to L^3.5).

## Results by suite

`benchmarks/compare/run.py` writes the four sections below from the summaries in
[`compare/results/`](compare/results/), one `<suite>.json` per suite. A summary holds the run's
header (machine, load average, threads, timeout, tool versions, sdim commit), the suite's analysis
(every verdict, rate and z value) and one row per cell (status, median, minimum, maximum, first
call). The plots are there too. A run's raw data (every timed repeat, the per-detector statistics
and the DEM lines) is not kept: the runner writes it to `compare/results/raw/`, which git ignores.
`run.py --report-only` remakes these sections, and a `.md` and `.csv` file per suite, from the
summaries alone.

## sdim: circuit sampler against DEM sampler

Every other comparison relies on sdim's two samplers agreeing, so this suite checks them against
each other on the same statistics, at d = 2 to 2147483629.

<!-- BEGIN suite:sdim -->
Run 2026-12-10T22:57:18 to 2026-12-10T23:02:57: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 2.6/2.8/3.5 at the start and 4.1/3.5/3.6 at the end; 1 thread(s) per tool; timeout 300.0 s per cell. Code (sdim and this harness) from commit 6c36dc89e59b. Timings provisional: measured on a loaded machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 6c36dc8

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-dep-p0.01 | agree | 45 | 2.42 | 4.24 | 1.00 | 1,000,000 | 0.0650 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | agree | 45 | 4.15 | 4.24 | 2.32 | 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep1-p0.01 | agree | 45 | 2.84 | 4.24 | 1.18 | 1,000,000 | 0.0687 | 3.6e-04 | 2.2e-03 |
| repetition-L3-r3-d3-dep-p0.01 | agree | 63 | 2.47 | 4.32 | 0.84 | 1,000,000 | 0.0715 | 3.6e-04 | 2.3e-03 |
| repetition-L3-r3-d3-biased10-p0.01 | agree | 63 | 2.88 | 4.32 | 1.26 | 1,000,000 | 0.0435 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d3-dep1-p0.01 | agree | 63 | 2.59 | 4.32 | 1.08 | 1,000,000 | 0.0736 | 3.7e-04 | 2.3e-03 |
| repetition-L3-r3-d5-dep-p0.01 | agree | 81 | 3.13 | 4.37 | 1.33 | 1,000,000 | 0.0772 | 3.8e-04 | 2.4e-03 |
| repetition-L3-r3-d5-biased10-p0.01 | agree | 81 | 2.69 | 4.37 | 1.07 | 1,000,000 | 0.0436 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d5-dep1-p0.01 | agree | 81 | 2.22 | 4.37 | 0.79 | 1,000,000 | 0.0780 | 3.8e-04 | 2.4e-03 |
| repetition-L3-r3-d7-dep-p0.01 | agree | 99 | 2.41 | 4.41 | 1.27 | 1,000,000 | 0.0797 | 3.8e-04 | 2.4e-03 |
| repetition-L3-r3-d7-biased10-p0.01 | agree | 99 | 2.76 | 4.41 | 0.88 | 1,000,000 | 0.0439 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d7-dep1-p0.01 | agree | 99 | 2.47 | 4.41 | 1.01 | 1,000,000 | 0.0803 | 3.8e-04 | 2.4e-03 |
| repetition-L3-r3-d65537-dep-p0.01 | agree | 45 | 2.26 | 4.24 | 0.81 | 1,000,000 | 0.0861 | 4.0e-04 | 2.5e-03 |
| repetition-L3-r3-d65537-biased10-p0.01 | agree | 45 | 2.25 | 4.24 | 1.11 | 1,000,000 | 0.0438 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d65537-dep1-p0.01 | agree | 45 | 1.50 | 4.24 | 0.50 | 1,000,000 | 0.0868 | 4.0e-04 | 2.5e-03 |
| repetition-L3-r3-d2147483629-dep-p0.01 | agree | 45 | 2.24 | 4.24 | 0.87 | 1,000,000 | 0.0861 | 4.0e-04 | 2.5e-03 |
| repetition-L3-r3-d2147483629-biased10-p0.01 | agree | 45 | 2.36 | 4.24 | 1.20 | 1,000,000 | 0.0438 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2147483629-dep1-p0.01 | agree | 45 | 1.62 | 4.24 | 0.50 | 1,000,000 | 0.0868 | 4.0e-04 | 2.5e-03 |
| rotated-L3-r3-d2-dep-p0.01 | agree | 325 | 2.65 | 4.67 | 1.01 | 1,000,000 | 0.1096 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | agree | 325 | 2.81 | 4.67 | 0.84 | 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep1-p0.01 | agree | 325 | 2.63 | 4.67 | 0.84 | 1,000,000 | 0.1329 | 4.8e-04 | 3.2e-03 |
| rotated-L3-r3-d3-dep-p0.01 | agree | 375 | 3.20 | 4.69 | 0.93 | 1,000,000 | 0.1260 | 4.7e-04 | 3.1e-03 |
| rotated-L3-r3-d3-biased10-p0.01 | agree | 375 | 3.51 | 4.69 | 0.84 | 1,000,000 | 0.0675 | 3.5e-04 | 2.4e-03 |
| rotated-L3-r3-d3-dep1-p0.01 | agree | 375 | 3.38 | 4.69 | 0.99 | 1,000,000 | 0.1489 | 5.0e-04 | 3.4e-03 |
| rotated-L3-r3-d5-dep-p0.01 | agree | 425 | 3.08 | 4.72 | 0.86 | 1,000,000 | 0.1409 | 4.9e-04 | 3.3e-03 |
| rotated-L3-r3-d5-biased10-p0.01 | agree | 425 | 3.94 | 4.72 | 0.89 | 1,000,000 | 0.0679 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d5-dep1-p0.01 | agree | 425 | 2.76 | 4.72 | 1.05 | 1,000,000 | 0.1633 | 5.2e-04 | 3.5e-03 |
| rotated-L3-r3-d7-dep-p0.01 | agree | 475 | 3.52 | 4.74 | 1.02 | 1,000,000 | 0.1474 | 5.0e-04 | 3.4e-03 |
| rotated-L3-r3-d7-biased10-p0.01 | agree | 475 | 3.31 | 4.74 | 0.99 | 1,000,000 | 0.0684 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d7-dep1-p0.01 | agree | 475 | 3.15 | 4.74 | 0.87 | 1,000,000 | 0.1702 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d65537-dep-p0.01 | agree | 325 | 3.99 | 4.67 | 1.41 | 1,000,000 | 0.1657 | 5.3e-04 | 3.5e-03 |
| rotated-L3-r3-d65537-biased10-p0.01 | agree | 325 | 2.50 | 4.67 | 0.86 | 1,000,000 | 0.0685 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d65537-dep1-p0.01 | agree | 325 | 3.32 | 4.67 | 1.10 | 1,000,000 | 0.1900 | 5.5e-04 | 3.7e-03 |
| rotated-L3-r3-d2147483629-dep-p0.01 | agree | 325 | 3.73 | 4.67 | 1.36 | 1,000,000 | 0.1655 | 5.3e-04 | 3.5e-03 |
| rotated-L3-r3-d2147483629-biased10-p0.01 | agree | 325 | 3.67 | 4.67 | 1.05 | 1,000,000 | 0.0685 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d2147483629-dep1-p0.01 | agree | 325 | 3.26 | 4.67 | 1.13 | 1,000,000 | 0.1901 | 5.5e-04 | 3.7e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | agree | 703 | 3.03 | 4.82 | 1.01 | 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | agree | 703 | 2.91 | 4.82 | 0.99 | 1,000,000 | 0.0648 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep1-p0.01 | agree | 703 | 2.99 | 4.82 | 1.01 | 1,000,000 | 0.1521 | 5.1e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-dep-p0.01 | agree | 777 | 2.60 | 4.84 | 0.78 | 1,000,000 | 0.1357 | 4.8e-04 | 3.3e-03 |
| unrotated-L3-r3-d3-biased10-p0.01 | agree | 777 | 3.09 | 4.84 | 1.04 | 1,000,000 | 0.0658 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d3-dep1-p0.01 | agree | 777 | 3.31 | 4.84 | 1.00 | 1,000,000 | 0.1719 | 5.3e-04 | 3.6e-03 |
| unrotated-L3-r3-d5-dep-p0.01 | agree | 851 | 3.06 | 4.86 | 1.01 | 1,000,000 | 0.1532 | 5.1e-04 | 3.5e-03 |
| unrotated-L3-r3-d5-biased10-p0.01 | agree | 851 | 3.39 | 4.86 | 0.99 | 1,000,000 | 0.0662 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d5-dep1-p0.01 | agree | 851 | 3.26 | 4.86 | 0.92 | 1,000,000 | 0.1891 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d7-dep-p0.01 | agree | 925 | 3.14 | 4.88 | 1.04 | 1,000,000 | 0.1613 | 5.2e-04 | 3.6e-03 |
| unrotated-L3-r3-d7-biased10-p0.01 | agree | 925 | 3.54 | 4.88 | 0.97 | 1,000,000 | 0.0666 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d7-dep1-p0.01 | agree | 925 | 3.18 | 4.88 | 1.00 | 1,000,000 | 0.1975 | 5.6e-04 | 3.8e-03 |
| unrotated-L3-r3-d65537-dep-p0.01 | agree | 703 | 2.87 | 4.82 | 0.82 | 1,000,000 | 0.1825 | 5.5e-04 | 3.7e-03 |
| unrotated-L3-r3-d65537-biased10-p0.01 | agree | 703 | 3.59 | 4.82 | 0.90 | 1,000,000 | 0.0668 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d65537-dep1-p0.01 | agree | 703 | 2.74 | 4.82 | 0.90 | 1,000,000 | 0.2221 | 5.9e-04 | 4.0e-03 |
| unrotated-L3-r3-d2147483629-dep-p0.01 | agree | 703 | 3.34 | 4.82 | 1.02 | 1,000,000 | 0.1826 | 5.5e-04 | 3.7e-03 |
| unrotated-L3-r3-d2147483629-biased10-p0.01 | agree | 703 | 3.05 | 4.82 | 0.99 | 1,000,000 | 0.0668 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2147483629-dep1-p0.01 | agree | 703 | 2.77 | 4.82 | 0.91 | 1,000,000 | 0.2221 | 5.9e-04 | 4.0e-03 |
<!-- END suite:sdim -->

## stim at d = 2: sdim against stim

<!-- BEGIN suite:stim -->
Run 2026-12-10T21:47:17 to 2026-12-10T22:44:20: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 5.7/4.9/5.1 at the start and 4.0/4.3/4.5 at the end; 1 thread(s) per tool; timeout 300.0 s per cell. Code (sdim and this harness) from commit daa50a02ee1b. Timings provisional: measured on a loaded machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit daa50a0
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 3.12 (0.98) | 3.61 (1.27) | 2.34 (0.89) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 2.72 (0.90) | 2.62 (0.84) | 3.32 (0.97) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 350 | 4.68 | 3.30 (0.81) | 2.79 (1.10) | 2.70 (0.72) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.75 (1.12) | 3.23 (0.95) | 2.71 (0.92) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.30 (1.01) | 3.34 (0.89) | 3.37 (1.22) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 740 | 4.83 | 3.19 (0.88) | 3.12 (0.97) | 3.50 (0.99) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.49 (0.73) | 1.59 (0.48) | 2.09 (0.82) | 0.0652 | 1.1e-04 | 6.9e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.92 (1.36) | 1.98 (0.67) | 2.01 (0.87) | 0.0688 | 1.1e-04 | 7.1e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 54 | 4.28 | 2.30 (0.92) | 3.04 (1.11) | 2.03 (0.81) | 0.0430 | 9.1e-05 | 5.7e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.04 (1.04) | 3.83 (0.99) | 3.84 (0.98) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.06 (1.12) | 3.83 (1.01) | 3.96 (1.08) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,502 | 5.27 | 4.04 (1.03) | 4.66 (0.99) | 4.72 (1.01) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 3.74 (1.00) | 3.84 (0.95) | 3.64 (0.93) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 4.74 (1.01) | 4.77 (1.06) | 3.94 (0.98) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,502 | 5.46 | 4.36 (1.00) | 3.73 (0.99) | 4.48 (1.01) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 2.87 (0.85) | 3.01 (0.94) | 3.18 (1.02) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 2.73 (0.75) | 3.42 (1.09) | 3.29 (0.88) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 350 | 4.68 | 3.70 (1.25) | 2.64 (0.76) | 3.54 (1.14) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 265,482 tests is 4.77; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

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

Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when the predicted observable differs from the sampled one. stim's shots: `pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, `decode_batch` on bit-packed shots. sdim's shots: shepherd's "pymatching" decoder compiled from sdim's DEM (`Decoder.create("pymatching").compile_decoder_for_dem`), which decomposes sdim's hyperedges into edges itself, so its matching graph is not stim's. The two matching graphs are built differently, so part of a difference in rate can be the decoders' rather than the samplers'. Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni threshold over the 6 comparisons at family-wise level 1e-3 (|z| <= 3.76).

| circuit | shots each | stim [95%] | sdim, shepherd's decoder [95%] | z | verdict |
|---|---|---|---|---|---|
| rotated L=3 dep p=0.005 | 1,000,000 | 0.01753 [0.01728, 0.01779] | 0.01812 [0.01786, 0.01838] | +3.14 | agree |
| unrotated L=3 dep p=0.005 | 1,000,000 | 0.02377 [0.02347, 0.02407] | 0.02347 [0.02318, 0.02377] | -1.38 | agree |
| repetition L=3 dep p=0.01 | 1,000,000 | 0.00707 [0.00691, 0.00724] | 0.00685 [0.00669, 0.00701] | -1.94 | agree |
| rotated L=5 dep p=0.005 | 1,000,000 | 0.01414 [0.01391, 0.01437] | 0.01417 [0.01394, 0.01440] | +0.17 | agree |
| unrotated L=5 dep p=0.005 | 1,000,000 | 0.01544 [0.01520, 0.01568] | 0.01531 [0.01507, 0.01555] | -0.75 | agree |
| repetition L=5 dep p=0.01 | 1,000,000 | 0.00146 [0.00139, 0.00154] | 0.00140 [0.00132, 0.00147] | -1.18 | agree |

### Speed


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's `decode_shots` (one PyMatching call per shot, then lifting) against `decode_batch` on bit-packed shots.

Timings measured on a loaded machine; to be re-run.

Who is faster, by step:

- build: stim faster in 24 of 24 circuits (sdim / stim from 2.41 at unrotated L=7 to 15.8 at rotated L=21).
- dem: stim faster in 19 of 24 circuits (sdim / stim from 0.657 at rotated L=9 to 19.8 at repetition L=3); sdim faster at rotated L=9 (1.52x), unrotated L=11 (1.22x), rotated L=11 (1.21x), rotated L=15 (1.03x), rotated L=17 (1.01x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 136 at repetition L=3 to 1.81e+03 at unrotated L=13).
- frame_sample (stim in its faster output form): stim faster in 24 of 24 circuits (sdim / stim from 1.05 at repetition L=9 to 13.4 at rotated L=21).
- dem_compile: stim faster in 24 of 24 circuits (sdim / stim from 3.24 at unrotated L=11 to 43.1 at repetition L=65).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.213 at repetition L=5 to 0.593 at unrotated L=17); sdim faster at repetition L=5 (4.7x), unrotated L=5 (4.06x), rotated L=11 (3.64x), rotated L=9 (3.54x), unrotated L=9 (3.19x), repetition L=17 (3.01x), rotated L=5 (2.78x), unrotated L=3 (2.66x), repetition L=9 (2.61x), unrotated L=7 (2.5x), rotated L=15 (2.45x), unrotated L=15 (2.41x), unrotated L=11 (2.37x), repetition L=3 (2.36x), rotated L=7 (2.3x), repetition L=65 (2.22x), repetition L=101 (2.2x), repetition L=33 (2.08x), rotated L=13 (2.05x), unrotated L=13 (1.9x), rotated L=3 (1.84x), rotated L=21 (1.71x), rotated L=17 (1.7x), unrotated L=17 (1.69x).
- decoder_compile: stim faster in 24 of 24 circuits (sdim / stim from 4.77 at unrotated L=5 to 30.7 at repetition L=17).
- decode: stim faster in 24 of 24 circuits (sdim / stim from 3.12 at unrotated L=11 to 19.6 at repetition L=9).

#### build

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 545 us (524 us - 4.69 ms) | 197 us (125 us - 2.04 ms) | 2.76 | 13.9 us (13.6 us - 44.9 us) |
| rotated L=5 | 5.63 ms (1.55 ms - 7.21 ms) | 443 us (431 us - 1.85 ms) | 12.7 | 46.5 us (46.2 us - 66.6 us) |
| rotated L=7 | 9.04 ms (8.22 ms - 16.1 ms) | 2.79 ms (1.1 ms - 3.78 ms) | 3.24 | 116 us (116 us - 117 us) |
| rotated L=9 | 16.3 ms (14.2 ms - 189 ms) | 6.49 ms (2.35 ms - 10.4 ms) | 2.51 | 244 us (243 us - 4.3 ms) |
| rotated L=11 | 46 ms (29.6 ms - 256 ms) | 12.3 ms (10 ms - 20.4 ms) | 3.74 | 441 us (440 us - 443 us) |
| rotated L=13 | 108 ms (27.3 ms - 230 ms) | 11.2 ms (7.34 ms - 19.5 ms) | 9.66 | 731 us (726 us - 2.14 ms) |
| rotated L=15 | 203 ms (79.9 ms - 264 ms) | 27 ms (23.1 ms - 27.4 ms) | 7.54 | 1.14 ms (1.11 ms - 5.16 ms) |
| rotated L=17 | 313 ms (195 ms - 484 ms) | 43.5 ms (31.9 ms - 83.5 ms) | 7.19 | 5.66 ms (1.62 ms - 6.14 ms) |
| rotated L=21 | 620 ms (396 ms - 658 ms) | 39.3 ms (30.3 ms - 60.4 ms) | 15.8 | 3.08 ms (3.05 ms - 3.12 ms) |
| unrotated L=3 | 630 us (603 us - 933 us) | 164 us (160 us - 170 us) | 3.84 | 18 us (17.6 us - 18.9 us) |
| unrotated L=5 | 3.97 ms (2.28 ms - 6.32 ms) | 701 us (674 us - 4.75 ms) | 5.67 | 73.3 us (73.1 us - 93.4 us) |
| unrotated L=7 | 14.5 ms (10.3 ms - 243 ms) | 6 ms (1.99 ms - 6.1 ms) | 2.41 | 205 us (204 us - 205 us) |
| unrotated L=9 | 30.7 ms (23.1 ms - 191 ms) | 4.13 ms (4.08 ms - 4.22 ms) | 7.44 | 439 us (437 us - 454 us) |
| unrotated L=11 | 182 ms (25.4 ms - 220 ms) | 16.4 ms (14.6 ms - 19.2 ms) | 11.1 | 814 us (810 us - 4.62 ms) |
| unrotated L=13 | 323 ms (118 ms - 378 ms) | 28.4 ms (25.5 ms - 31.5 ms) | 11.4 | 1.76 ms (1.61 ms - 5.66 ms) |
| unrotated L=15 | 498 ms (328 ms - 556 ms) | 41 ms (36.8 ms - 121 ms) | 12.1 | 2.11 ms (2.11 ms - 6.16 ms) |
| unrotated L=17 | 532 ms (527 ms - 632 ms) | 62.1 ms (31.3 ms - 69.5 ms) | 8.57 | 3.12 ms (3.09 ms - 3.13 ms) |
| repetition L=3 | 226 us (222 us - 237 us) | 51.2 us (49.7 us - 54.2 us) | 4.42 | 6.45 us (6.31 us - 6.54 us) |
| repetition L=5 | 417 us (413 us - 532 us) | 101 us (97.6 us - 104 us) | 4.15 | 10.7 us (10.4 us - 11.5 us) |
| repetition L=9 | 1.02 ms (985 us - 1.73 ms) | 260 us (255 us - 4.34 ms) | 3.93 | 26.9 us (26.7 us - 27.3 us) |
| repetition L=17 | 2.74 ms (2.66 ms - 2.87 ms) | 873 us (834 us - 45 ms) | 3.14 | 246 us (83.8 us - 1.16 ms) |
| repetition L=33 | 19.6 ms (16.6 ms - 214 ms) | 2.64 ms (2.63 ms - 2.87 ms) | 7.41 | 261 us (260 us - 285 us) |
| repetition L=65 | 169 ms (136 ms - 208 ms) | 25.3 ms (22.2 ms - 101 ms) | 6.69 | 971 us (962 us - 9.09 ms) |
| repetition L=101 | 422 ms (353 ms - 552 ms) | 38.1 ms (33.6 ms - 56.8 ms) | 11.1 | 6.84 ms (2.76 ms - 10.9 ms) |

#### dem

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 2.07 ms (1.96 ms - 6.17 ms) | 498 us (473 us - 2.51 ms) | 4.16 | 790 us (744 us - 5.58 ms) |
| rotated L=5 | 15.1 ms (11.2 ms - 19.3 ms) | 7.85 ms (3.75 ms - 10.9 ms) | 1.93 | 9.95 ms (9.32 ms - 21.6 ms) |
| rotated L=7 | 48.2 ms (44.4 ms - 50.2 ms) | 26.3 ms (25.5 ms - 30.9 ms) | 1.83 | 43.4 ms (24.7 ms - 45.9 ms) |
| rotated L=9 | 49.6 ms (41.1 ms - 87.8 ms) | 75.5 ms (33.6 ms - 162 ms) | 0.657 | 87.8 ms (84.5 ms - 94 ms) |
| rotated L=11 | 160 ms (156 ms - 236 ms) | 194 ms (149 ms - 204 ms) | 0.824 | 189 ms (180 ms - 205 ms) |
| rotated L=13 | 237 ms (153 ms - 266 ms) | 177 ms (111 ms - 216 ms) | 1.34 | 390 ms (269 ms - 419 ms) |
| rotated L=15 | 393 ms (315 ms - 462 ms) | 405 ms (382 ms - 420 ms) | 0.97 | 490 ms (479 ms - 544 ms) |
| rotated L=17 | 631 ms (615 ms - 674 ms) | 635 ms (610 ms - 643 ms) | 0.994 | 863 ms (720 ms - 972 ms) |
| rotated L=21 | 897 ms (814 ms - 1.12 s) | 600 ms (584 ms - 716 ms) | 1.49 | 1.02 s (802 ms - 1.12 s) |
| unrotated L=3 | 6.7 ms (2.69 ms - 16.5 ms) | 1.2 ms (1.14 ms - 5.23 ms) | 5.57 | 1.94 ms (1.88 ms - 5.92 ms) |
| unrotated L=5 | 12.1 ms (11.4 ms - 23.4 ms) | 7.52 ms (7.51 ms - 11.5 ms) | 1.61 | 10.3 ms (10.3 ms - 10.5 ms) |
| unrotated L=7 | 70.9 ms (65 ms - 72.2 ms) | 52.3 ms (50.5 ms - 57.2 ms) | 1.36 | 70.2 ms (69.7 ms - 74.3 ms) |
| unrotated L=9 | 132 ms (81.5 ms - 172 ms) | 93.7 ms (61.2 ms - 128 ms) | 1.4 | 168 ms (109 ms - 172 ms) |
| unrotated L=11 | 209 ms (198 ms - 306 ms) | 255 ms (250 ms - 255 ms) | 0.823 | 340 ms (226 ms - 375 ms) |
| unrotated L=13 | 676 ms (641 ms - 717 ms) | 454 ms (445 ms - 536 ms) | 1.49 | 745 ms (631 ms - 787 ms) |
| unrotated L=15 | 773 ms (662 ms - 811 ms) | 668 ms (626 ms - 835 ms) | 1.16 | 973 ms (899 ms - 1.06 s) |
| unrotated L=17 | 1.17 s (1.12 s - 1.24 s) | 886 ms (665 ms - 1.11 s) | 1.32 | 1.12 s (960 ms - 1.36 s) |
| repetition L=3 | 842 us (809 us - 909 us) | 42.5 us (41.8 us - 47.8 us) | 19.8 | 47.8 us (47.1 us - 49.1 us) |
| repetition L=5 | 1.68 ms (1.59 ms - 5.76 ms) | 165 us (162 us - 199 us) | 10.2 | 174 us (172 us - 177 us) |
| repetition L=9 | 5.18 ms (3.92 ms - 8 ms) | 789 us (769 us - 5.76 ms) | 6.57 | 806 us (800 us - 852 us) |
| repetition L=17 | 12.7 ms (12.4 ms - 18.3 ms) | 7.69 ms (3.54 ms - 11.5 ms) | 1.65 | 7.68 ms (3.61 ms - 11.6 ms) |
| repetition L=33 | 93.7 ms (88.2 ms - 103 ms) | 37.4 ms (33.6 ms - 39 ms) | 2.51 | 26.1 ms (20.8 ms - 41.1 ms) |
| repetition L=65 | 341 ms (213 ms - 401 ms) | 189 ms (180 ms - 255 ms) | 1.8 | 221 ms (178 ms - 259 ms) |
| repetition L=101 | 952 ms (935 ms - 1.05 s) | 303 ms (271 ms - 427 ms) | 3.14 | 309 ms (235 ms - 317 ms) |

#### frame_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 6.16 ms (2.09 ms - 6.27 ms) | 11.3 us (10.6 us - 53.1 us) | 543 |
| rotated L=5 | 15.8 ms (15.5 ms - 18.9 ms) | 23.5 us (20.7 us - 45.6 us) | 672 |
| rotated L=7 | 48.5 ms (44.7 ms - 53 ms) | 43.7 us (41.4 us - 71.5 us) | 1.11e+03 |
| rotated L=9 | 91.2 ms (86.9 ms - 112 ms) | 78.8 us (71.3 us - 111 us) | 1.16e+03 |
| rotated L=11 | 195 ms (173 ms - 266 ms) | 123 us (121 us - 158 us) | 1.58e+03 |
| rotated L=13 | 201 ms (174 ms - 471 ms) | 200 us (195 us - 340 us) | 1e+03 |
| rotated L=15 | 292 ms (264 ms - 681 ms) | 297 us (289 us - 320 us) | 982 |
| rotated L=17 | 752 ms (711 ms - 1.06 s) | 436 us (425 us - 4.47 ms) | 1.72e+03 |
| rotated L=21 | 1.24 s (1.11 s - 1.48 s) | 800 us (770 us - 820 us) | 1.56e+03 |
| unrotated L=3 | 6.92 ms (2.95 ms - 13.1 ms) | 12.9 us (12 us - 15.3 us) | 536 |
| unrotated L=5 | 12.7 ms (12.4 ms - 24.7 ms) | 29.1 us (27.2 us - 32.3 us) | 438 |
| unrotated L=7 | 72.3 ms (50.9 ms - 270 ms) | 60.9 us (60 us - 66.3 us) | 1.19e+03 |
| unrotated L=9 | 99.4 ms (77 ms - 169 ms) | 127 us (123 us - 134 us) | 780 |
| unrotated L=11 | 236 ms (178 ms - 492 ms) | 214 us (211 us - 257 us) | 1.1e+03 |
| unrotated L=13 | 660 ms (496 ms - 1.1 s) | 364 us (362 us - 379 us) | 1.81e+03 |
| unrotated L=15 | 878 ms (770 ms - 1.15 s) | 573 us (547 us - 4.59 ms) | 1.53e+03 |
| unrotated L=17 | 1.55 s (1.16 s - 1.68 s) | 1.39 ms (1.39 ms - 1.58 ms) | 1.11e+03 |
| repetition L=3 | 959 us (924 us - 5.05 ms) | 7.07 us (6.98 us - 9.71 us) | 136 |
| repetition L=5 | 1.69 ms (1.64 ms - 5.77 ms) | 10.5 us (9.67 us - 13.3 us) | 161 |
| repetition L=9 | 5.74 ms (4.18 ms - 13.1 ms) | 14.6 us (14.2 us - 21.2 us) | 394 |
| repetition L=17 | 18.2 ms (16 ms - 20 ms) | 32.3 us (31.4 us - 36 us) | 562 |
| repetition L=33 | 134 ms (120 ms - 369 ms) | 93.1 us (90.2 us - 98.3 us) | 1.44e+03 |
| repetition L=65 | 412 ms (262 ms - 542 ms) | 314 us (309 us - 319 us) | 1.31e+03 |
| repetition L=101 | 1.29 s (1.05 s - 1.47 s) | 732 us (732 us - 768 us) | 1.77e+03 |

#### frame_sample

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 409 ns (400 ns - 477 ns) | 189 ns (84.8 ns - 373 ns) | 2.17 | 143 ns (128 ns - 153 ns) | 2.87 |
| rotated L=5 | 2.05 us (1.94 us - 2.19 us) | 1.15 us (977 ns - 1.18 us) | 1.78 | 1.49 us (1.29 us - 1.74 us) | 1.78 |
| rotated L=7 | 6.52 us (5.79 us - 7.66 us) | 1.99 us (1.85 us - 2.63 us) | 3.28 | 5.54 us (5.22 us - 6.22 us) | 3.28 |
| rotated L=9 | 14.4 us (13.1 us - 16 us) | 3.96 us (3.44 us - 4.74 us) | 3.63 | 12.3 us (11.9 us - 14.5 us) | 3.63 |
| rotated L=11 | 28.3 us (26.4 us - 39.9 us) | 13 us (11.3 us - 15.3 us) | 2.18 | 13.9 us (12.5 us - 14.9 us) | 2.18 |
| rotated L=13 | 42.2 us (37.4 us - 61.4 us) | 15.4 us (13.7 us - 18.9 us) | 2.74 | 15.7 us (13.7 us - 17.4 us) | 2.74 |
| rotated L=15 | 77.8 us (57.9 us - 94.7 us) | 24.6 us (22.3 us - 26.1 us) | 3.16 | 28.1 us (25.1 us - 35.8 us) | 3.16 |
| rotated L=17 | 297 us (268 us - 340 us) | 41.4 us (39.5 us - 45.3 us) | 7.17 | 26.2 us (22.3 us - 32.1 us) | 11.3 |
| rotated L=21 | 451 us (347 us - 513 us) | 42.9 us (39.7 us - 48.4 us) | 10.5 | 33.6 us (31.2 us - 34.7 us) | 13.4 |
| unrotated L=3 | 367 ns (313 ns - 501 ns) | 167 ns (140 ns - 252 ns) | 2.2 | 201 ns (177 ns - 210 ns) | 2.2 |
| unrotated L=5 | 2.59 us (2.17 us - 3.29 us) | 1.54 us (1.5 us - 1.64 us) | 1.69 | 2.44 us (2.13 us - 2.78 us) | 1.69 |
| unrotated L=7 | 10.8 us (9.6 us - 12.4 us) | 3.19 us (3.17 us - 3.38 us) | 3.38 | 6.91 us (6.65 us - 7.79 us) | 3.38 |
| unrotated L=9 | 19.6 us (18.8 us - 23.5 us) | 5.83 us (5.1 us - 6.22 us) | 3.36 | 7.62 us (6.37 us - 8.8 us) | 3.36 |
| unrotated L=11 | 52.9 us (50.3 us - 56.3 us) | 24.6 us (23.9 us - 25 us) | 2.15 | 19.3 us (18.6 us - 21.2 us) | 2.75 |
| unrotated L=13 | 213 us (177 us - 235 us) | 36.3 us (33.4 us - 43.3 us) | 5.88 | 25.8 us (24 us - 26.2 us) | 8.26 |
| unrotated L=15 | 345 us (339 us - 420 us) | 43.9 us (43.6 us - 45.3 us) | 7.85 | 38.5 us (37.8 us - 41.3 us) | 8.96 |
| unrotated L=17 | 532 us (485 us - 582 us) | 45 us (43.1 us - 50.8 us) | 11.8 | 41.9 us (39.2 us - 45.2 us) | 12.7 |
| repetition L=3 | 54.5 ns (33 ns - 70 ns) | 59.3 ns (58.3 ns - 66.3 ns) | 0.919 | 44.6 ns (38.1 ns - 51 ns) | 1.22 |
| repetition L=5 | 174 ns (92.8 ns - 191 ns) | 119 ns (84.1 ns - 159 ns) | 1.47 | 74.7 ns (60.2 ns - 123 ns) | 2.33 |
| repetition L=9 | 408 ns (362 ns - 544 ns) | 387 ns (284 ns - 418 ns) | 1.05 | 455 ns (229 ns - 660 ns) | 1.05 |
| repetition L=17 | 2.16 us (1.97 us - 2.42 us) | 1.37 us (1.25 us - 1.48 us) | 1.58 | 2.66 us (2.58 us - 2.87 us) | 1.58 |
| repetition L=33 | 11.2 us (9.2 us - 12.1 us) | 3.31 us (3.15 us - 4.6 us) | 3.36 | 8 us (7.03 us - 8.59 us) | 3.36 |
| repetition L=65 | 73.1 us (58.1 us - 108 us) | 36.6 us (35.9 us - 37 us) | 2 | 30.9 us (25.2 us - 33 us) | 2.36 |
| repetition L=101 | 327 us (282 us - 422 us) | 65.9 us (54.3 us - 71.1 us) | 4.96 | 31.8 us (31.2 us - 35.9 us) | 10.3 |

#### dem_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 332 us (307 us - 346 us) | 23.2 us (22.6 us - 32.3 us) | 14.3 |
| rotated L=5 | 1.05 ms (998 us - 5.12 ms) | 137 us (136 us - 142 us) | 7.73 |
| rotated L=7 | 10.8 ms (2.62 ms - 17 ms) | 466 us (451 us - 569 us) | 23.2 |
| rotated L=9 | 12.2 ms (9.02 ms - 16.3 ms) | 1.11 ms (1.1 ms - 13.2 ms) | 10.9 |
| rotated L=11 | 21.7 ms (18.7 ms - 24.5 ms) | 3.96 ms (2.19 ms - 6.46 ms) | 5.49 |
| rotated L=13 | 52.8 ms (29.9 ms - 66.7 ms) | 7.67 ms (3.68 ms - 8.22 ms) | 6.88 |
| rotated L=15 | 55.9 ms (35.6 ms - 68.6 ms) | 11.8 ms (8.76 ms - 14.3 ms) | 4.75 |
| rotated L=17 | 88.5 ms (58.2 ms - 90.6 ms) | 21 ms (20.9 ms - 26.3 ms) | 4.21 |
| rotated L=21 | 124 ms (78.9 ms - 178 ms) | 17.5 ms (17.4 ms - 21.4 ms) | 7.08 |
| unrotated L=3 | 444 us (416 us - 534 us) | 39.4 us (38.7 us - 41.3 us) | 11.3 |
| unrotated L=5 | 1.69 ms (1.67 ms - 1.84 ms) | 271 us (265 us - 4.33 ms) | 6.24 |
| unrotated L=7 | 9.13 ms (8.7 ms - 25.6 ms) | 943 us (912 us - 4.98 ms) | 9.69 |
| unrotated L=9 | 24.1 ms (18.6 ms - 24.5 ms) | 6.38 ms (2.23 ms - 10.3 ms) | 3.78 |
| unrotated L=11 | 39.9 ms (39.2 ms - 56.6 ms) | 12.3 ms (11.9 ms - 12.3 ms) | 3.24 |
| unrotated L=13 | 106 ms (75.7 ms - 120 ms) | 15.6 ms (13.8 ms - 15.7 ms) | 6.79 |
| unrotated L=15 | 109 ms (105 ms - 114 ms) | 24 ms (22.1 ms - 24.1 ms) | 4.55 |
| unrotated L=17 | 174 ms (80 ms - 200 ms) | 41.6 ms (33 ms - 44.3 ms) | 4.19 |
| repetition L=3 | 205 us (173 us - 3.29 ms) | 8.1 us (7.69 us - 13.9 us) | 25.3 |
| repetition L=5 | 241 us (228 us - 306 us) | 10.7 us (10 us - 11.5 us) | 22.5 |
| repetition L=9 | 417 us (401 us - 477 us) | 21.2 us (20.4 us - 22.6 us) | 19.7 |
| repetition L=17 | 1.1 ms (1.07 ms - 5.14 ms) | 67.2 us (64.4 us - 127 us) | 16.4 |
| repetition L=33 | 3.73 ms (3.64 ms - 8.44 ms) | 234 us (233 us - 239 us) | 15.9 |
| repetition L=65 | 44.4 ms (39.3 ms - 57.2 ms) | 1.03 ms (957 us - 7.63 ms) | 43.1 |
| repetition L=101 | 35.8 ms (34.5 ms - 51 ms) | 2.46 ms (2.37 ms - 6.49 ms) | 14.6 |

#### dem_sample

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 49 ns (46.5 ns - 52.4 ns) | 212 ns (157 ns - 235 ns) | 0.231 | 90 ns (69.5 ns - 183 ns) | 0.545 |
| rotated L=5 | 327 ns (315 ns - 482 ns) | 909 ns (841 ns - 943 ns) | 0.359 | 1.63 us (1.5 us - 2.05 us) | 0.359 |
| rotated L=7 | 864 ns (751 ns - 946 ns) | 1.99 us (1.76 us - 2.42 us) | 0.434 | 5.07 us (4.78 us - 5.64 us) | 0.434 |
| rotated L=9 | 1.7 us (1.7 us - 1.89 us) | 7.07 us (6.62 us - 7.66 us) | 0.241 | 6.04 us (5.24 us - 6.61 us) | 0.282 |
| rotated L=11 | 3.26 us (3.01 us - 3.54 us) | 11.9 us (10.4 us - 12.7 us) | 0.275 | 12.9 us (9.51 us - 14.5 us) | 0.275 |
| rotated L=13 | 5.14 us (4.68 us - 5.63 us) | 10.5 us (9.39 us - 12.2 us) | 0.489 | 11.4 us (9.93 us - 14.1 us) | 0.489 |
| rotated L=15 | 8.42 us (7.69 us - 8.84 us) | 20.6 us (19.1 us - 21.4 us) | 0.408 | 28.6 us (26.9 us - 29.1 us) | 0.408 |
| rotated L=17 | 14.5 us (11.8 us - 17.4 us) | 35.8 us (32.2 us - 38.4 us) | 0.404 | 24.5 us (22 us - 29.2 us) | 0.59 |
| rotated L=21 | 20.1 us (16.5 us - 27.1 us) | 42.4 us (41.7 us - 49.4 us) | 0.474 | 34.3 us (30.6 us - 40.4 us) | 0.586 |
| unrotated L=3 | 63.1 ns (51.4 ns - 82.2 ns) | 168 ns (130 ns - 275 ns) | 0.376 | 177 ns (124 ns - 188 ns) | 0.376 |
| unrotated L=5 | 350 ns (251 ns - 439 ns) | 1.42 us (1.21 us - 1.47 us) | 0.247 | 3.49 us (3.12 us - 3.66 us) | 0.247 |
| unrotated L=7 | 1.29 us (1.18 us - 1.36 us) | 3.23 us (3.16 us - 3.37 us) | 0.399 | 4.66 us (4.06 us - 5.22 us) | 0.399 |
| unrotated L=9 | 2.04 us (1.98 us - 2.3 us) | 9.94 us (9.6 us - 10.1 us) | 0.205 | 6.51 us (5.7 us - 8.43 us) | 0.313 |
| unrotated L=11 | 5.4 us (5.15 us - 5.62 us) | 12.8 us (9.76 us - 14.3 us) | 0.423 | 20.3 us (18.1 us - 25.9 us) | 0.423 |
| unrotated L=13 | 12.8 us (8.83 us - 13.2 us) | 24.4 us (21.7 us - 29.8 us) | 0.525 | 26.3 us (25.2 us - 27.6 us) | 0.525 |
| unrotated L=15 | 15.9 us (15.5 us - 16.1 us) | 46.4 us (44.3 us - 50.8 us) | 0.343 | 38.4 us (35.3 us - 39.3 us) | 0.414 |
| unrotated L=17 | 23.1 us (18 us - 23.4 us) | 38.9 us (33.7 us - 47.2 us) | 0.593 | 46.6 us (33.4 us - 54.9 us) | 0.593 |
| repetition L=3 | 16.7 ns (9.57 ns - 19.1 ns) | 50.8 ns (50.3 ns - 54.8 ns) | 0.328 | 39.3 ns (19.7 ns - 41 ns) | 0.424 |
| repetition L=5 | 17.7 ns (16.6 ns - 33.7 ns) | 152 ns (146 ns - 154 ns) | 0.116 | 83.1 ns (52.4 ns - 109 ns) | 0.213 |
| repetition L=9 | 82.4 ns (78.6 ns - 84.2 ns) | 1.62 us (1.14 us - 2.25 us) | 0.0509 | 215 ns (212 ns - 391 ns) | 0.384 |
| repetition L=17 | 409 ns (366 ns - 521 ns) | 1.23 us (1.21 us - 1.42 us) | 0.332 | 2.78 us (2.54 us - 5.24 us) | 0.332 |
| repetition L=33 | 1.59 us (1.28 us - 1.82 us) | 3.31 us (3.05 us - 3.92 us) | 0.48 | 9.52 us (7.44 us - 14 us) | 0.48 |
| repetition L=65 | 8.82 us (8.16 us - 10.3 us) | 29.6 us (28.3 us - 32.6 us) | 0.298 | 19.6 us (15.3 us - 21.2 us) | 0.45 |
| repetition L=101 | 15.3 us (13.6 us - 15.8 us) | 43.4 us (42.8 us - 45.3 us) | 0.353 | 33.6 us (31.2 us - 51.1 us) | 0.455 |

#### decoder_compile

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 6.48 ms (2.39 ms - 10.6 ms) | 229 us (222 us - 240 us) | 28.4 |
| rotated L=5 | 30.5 ms (24.9 ms - 37.6 ms) | 1.52 ms (1.5 ms - 5.79 ms) | 20 |
| rotated L=7 | 110 ms (63.5 ms - 341 ms) | 12.8 ms (8 ms - 16.8 ms) | 8.57 |
| rotated L=9 | 211 ms (194 ms - 492 ms) | 31.8 ms (26.1 ms - 36.5 ms) | 6.62 |
| rotated L=11 | 373 ms (290 ms - 778 ms) | 56.7 ms (48.4 ms - 83.6 ms) | 6.58 |
| rotated L=13 | 766 ms (519 ms - 1.08 s) | 50.4 ms (33.4 ms - 67.6 ms) | 15.2 |
| rotated L=15 | 1.16 s (1.05 s - 1.57 s) | 65 ms (52.4 ms - 96.9 ms) | 17.8 |
| rotated L=17 | 1.82 s (1.66 s - 1.86 s) | 170 ms (155 ms - 183 ms) | 10.7 |
| rotated L=21 | 2.81 s (2.57 s - 2.95 s) | 178 ms (164 ms - 194 ms) | 15.8 |
| unrotated L=3 | 4.35 ms (3.94 ms - 7.96 ms) | 435 us (431 us - 439 us) | 10 |
| unrotated L=5 | 52.1 ms (45.8 ms - 54.8 ms) | 10.9 ms (2.86 ms - 14.9 ms) | 4.77 |
| unrotated L=7 | 158 ms (88.1 ms - 352 ms) | 17 ms (13.7 ms - 21.9 ms) | 9.28 |
| unrotated L=9 | 298 ms (242 ms - 544 ms) | 45.5 ms (40.2 ms - 64.1 ms) | 6.55 |
| unrotated L=11 | 932 ms (734 ms - 1.01 s) | 83.5 ms (75 ms - 114 ms) | 11.2 |
| unrotated L=13 | 1.5 s (1.44 s - 1.95 s) | 133 ms (126 ms - 154 ms) | 11.3 |
| unrotated L=15 | 2.32 s (2.24 s - 2.92 s) | 203 ms (201 ms - 206 ms) | 11.4 |
| unrotated L=17 | 4.15 s (3.66 s - 4.48 s) | 248 ms (162 ms - 277 ms) | 16.8 |
| repetition L=3 | 481 us (468 us - 552 us) | 24.4 us (22.9 us - 25.6 us) | 19.7 |
| repetition L=5 | 792 us (754 us - 4.83 ms) | 54.5 us (52.5 us - 54.6 us) | 14.5 |
| repetition L=9 | 2.18 ms (2.17 ms - 2.24 ms) | 154 us (151 us - 194 us) | 14.2 |
| repetition L=17 | 15.9 ms (15.9 ms - 20.1 ms) | 519 us (506 us - 543 us) | 30.7 |
| repetition L=33 | 70.5 ms (58.5 ms - 71.9 ms) | 5.97 ms (1.94 ms - 10.1 ms) | 11.8 |
| repetition L=65 | 317 ms (297 ms - 613 ms) | 19.8 ms (15.7 ms - 23.8 ms) | 16 |
| repetition L=101 | 733 ms (486 ms - 1.04 s) | 26.3 ms (18.7 ms - 38.6 ms) | 27.8 |

#### decode

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 1.66 us (1.49 us - 1.92 us) | 112 ns (110 ns - 117 ns) | 14.8 |
| rotated L=5 | 7.86 us (6.39 us - 9.4 us) | 935 ns (743 ns - 985 ns) | 8.41 |
| rotated L=7 | 17.5 us (15.3 us - 21.1 us) | 2.36 us (2.26 us - 2.55 us) | 7.41 |
| rotated L=9 | 28.4 us (27.1 us - 30.2 us) | 5.22 us (5.05 us - 5.45 us) | 5.43 |
| rotated L=11 | 56.7 us (43.3 us - 66.5 us) | 14.4 us (14 us - 16.4 us) | 3.93 |
| rotated L=13 | 78.8 us (71.7 us - 94.9 us) | 12.8 us (12.2 us - 15.3 us) | 6.16 |
| rotated L=15 | 108 us (103 us - 111 us) | 27.8 us (15.1 us - 36 us) | 3.9 |
| rotated L=17 | 185 us (175 us - 191 us) | 37.5 us (29.8 us - 39.2 us) | 4.92 |
| rotated L=21 | 278 us (263 us - 318 us) | 43.4 us (41.9 us - 53.7 us) | 6.41 |
| unrotated L=3 | 1.85 us (1.51 us - 2.28 us) | 171 ns (123 ns - 175 ns) | 10.8 |
| unrotated L=5 | 6.51 us (6.11 us - 11.1 us) | 1.32 us (1.22 us - 1.44 us) | 4.94 |
| unrotated L=7 | 19.9 us (19.4 us - 23.5 us) | 4.1 us (3.51 us - 4.25 us) | 4.85 |
| unrotated L=9 | 30.6 us (28.7 us - 44.2 us) | 9.67 us (9.48 us - 10.5 us) | 3.17 |
| unrotated L=11 | 76.4 us (74.4 us - 82.5 us) | 24.5 us (23.6 us - 25.3 us) | 3.12 |
| unrotated L=13 | 179 us (166 us - 206 us) | 36.7 us (31.1 us - 42.7 us) | 4.87 |
| unrotated L=15 | 203 us (200 us - 218 us) | 55.1 us (50 us - 58.6 us) | 3.68 |
| unrotated L=17 | 289 us (217 us - 368 us) | 64.1 us (59.3 us - 69.3 us) | 4.5 |
| repetition L=3 | 247 ns (162 ns - 274 ns) | 39.5 ns (37.2 ns - 43.3 ns) | 6.24 |
| repetition L=5 | 744 ns (623 ns - 943 ns) | 58.4 ns (38.7 ns - 76.7 ns) | 12.7 |
| repetition L=9 | 2 us (1.83 us - 2.33 us) | 102 ns (100 ns - 107 ns) | 19.6 |
| repetition L=17 | 8.16 us (8.06 us - 8.62 us) | 720 ns (499 ns - 904 ns) | 11.3 |
| repetition L=33 | 20.2 us (18 us - 21.1 us) | 3.25 us (3.2 us - 3.31 us) | 6.21 |
| repetition L=65 | 121 us (95.1 us - 132 us) | 14.8 us (13.8 us - 15.4 us) | 8.19 |
| repetition L=101 | 176 us (164 us - 208 us) | 16.7 us (16.1 us - 19.7 us) | 10.5 |

#### First call (compile or JIT included)

Timings measured on a loaded machine; to be re-run.

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 725 us | 290 ms | 117 ms | 6.25 ms | 12.1 ms | 67 us | 12.9 ms | 15.4 ms |
| rotated L=3 | stim | 187 us | 1.9 ms | 235 us | 10.9 us | 90.6 us | 19.4 us | 352 us | 261 us |
| rotated L=5 | sdim | 1.99 ms | 283 ms | 147 ms | 15.8 ms | 19.9 ms | 55.1 us | 38.1 ms | 10.8 ms |
| rotated L=5 | stim | 582 us | 4.19 ms | 278 us | 31.8 us | 231 us | 102 us | 1.76 ms | 419 us |
| rotated L=7 | sdim | 13.7 ms | 289 ms | 196 ms | 44.7 ms | 25.8 ms | 88.6 us | 126 ms | 20 ms |
| rotated L=7 | stim | 1.3 ms | 43.4 ms | 328 us | 51.3 us | 613 us | 382 us | 9.03 ms | 4.8 ms |
| rotated L=9 | sdim | 33.9 ms | 334 ms | 193 ms | 90.3 ms | 25.2 ms | 154 us | 221 ms | 16.4 ms |
| rotated L=9 | stim | 6.72 ms | 133 ms | 350 us | 75.9 us | 1.26 ms | 779 us | 29.3 ms | 1.28 ms |
| rotated L=11 | sdim | 34.3 ms | 425 ms | 219 ms | 169 ms | 35.3 ms | 255 us | 718 ms | 20.4 ms |
| rotated L=11 | stim | 8.93 ms | 176 ms | 428 us | 182 us | 2.32 ms | 1.54 ms | 61 ms | 10.6 ms |
| rotated L=13 | sdim | 62.5 ms | 309 ms | 409 ms | 217 ms | 26.9 ms | 405 us | 1.08 s | 12.7 ms |
| rotated L=13 | stim | 13.3 ms | 242 ms | 508 us | 233 us | 3.84 ms | 6.79 ms | 69.6 ms | 3.71 ms |
| rotated L=15 | sdim | 200 ms | 396 ms | 685 ms | 514 ms | 69.2 ms | 4.63 ms | 1.33 s | 17.3 ms |
| rotated L=15 | stim | 24.4 ms | 418 ms | 632 us | 316 us | 7.05 ms | 8.02 ms | 119 ms | 7.29 ms |
| rotated L=17 | sdim | 316 ms | 952 ms | 1.02 s | 707 ms | 72.1 ms | 5.99 ms | 2.15 s | 45 ms |
| rotated L=17 | stim | 36.8 ms | 709 ms | 755 us | 453 us | 17.1 ms | 22 ms | 193 ms | 23.6 ms |
| rotated L=21 | sdim | 633 ms | 1.14 s | 1.22 s | 961 ms | 184 ms | 1.69 ms | 2.93 s | 53.3 ms |
| rotated L=21 | stim | 32.4 ms | 625 ms | 1.18 ms | 834 us | 18.7 ms | 15.6 ms | 169 ms | 20.4 ms |
| unrotated L=3 | sdim | 2.54 ms | 204 ms | 92.4 ms | 6.87 ms | 7.22 ms | 38.3 us | 12.6 ms | 6.48 ms |
| unrotated L=3 | stim | 231 us | 1.06 ms | 316 us | 17.2 us | 108 us | 30.5 us | 558 us | 279 us |
| unrotated L=5 | sdim | 7.42 ms | 319 ms | 61.6 ms | 12.3 ms | 8.43 ms | 61.8 us | 45.6 ms | 7.86 ms |
| unrotated L=5 | stim | 5.37 ms | 15.9 ms | 301 us | 39.2 us | 370 us | 184 us | 2.97 ms | 548 us |
| unrotated L=7 | sdim | 16.1 ms | 278 ms | 82.7 ms | 34.7 ms | 25.9 ms | 164 us | 299 ms | 27.3 ms |
| unrotated L=7 | stim | 6.27 ms | 50.8 ms | 339 us | 65.5 us | 1.08 ms | 650 us | 17 ms | 1.14 ms |
| unrotated L=9 | sdim | 15.8 ms | 225 ms | 290 ms | 77.9 ms | 41.8 ms | 246 us | 259 ms | 21.3 ms |
| unrotated L=9 | stim | 4.69 ms | 128 ms | 432 us | 133 us | 2.43 ms | 1.53 ms | 44 ms | 2.62 ms |
| unrotated L=11 | sdim | 28.9 ms | 332 ms | 483 ms | 241 ms | 55 ms | 448 us | 975 ms | 34.2 ms |
| unrotated L=11 | stim | 15.5 ms | 258 ms | 537 us | 236 us | 7.25 ms | 10.9 ms | 75.6 ms | 12.5 ms |
| unrotated L=13 | sdim | 351 ms | 1.02 s | 1.3 s | 769 ms | 133 ms | 694 us | 1.92 s | 64.3 ms |
| unrotated L=13 | stim | 34.1 ms | 467 ms | 695 us | 378 us | 15.7 ms | 9.91 ms | 136 ms | 16.2 ms |
| unrotated L=15 | sdim | 520 ms | 1.03 s | 1.25 s | 1.11 s | 125 ms | 1.17 ms | 2.44 s | 50.4 ms |
| unrotated L=15 | stim | 46.5 ms | 637 ms | 914 us | 3.13 ms | 24.2 ms | 16.1 ms | 204 ms | 25.5 ms |
| unrotated L=17 | sdim | 548 ms | 1.21 s | 1.66 s | 1.5 s | 181 ms | 1.92 ms | 3.37 s | 107 ms |
| unrotated L=17 | stim | 33.3 ms | 765 ms | 1.84 ms | 1.5 ms | 32.8 ms | 26.1 ms | 188 ms | 40.6 ms |
| repetition L=3 | sdim | 504 us | 141 ms | 42.6 ms | 978 us | 7.1 ms | 27.6 us | 12.1 ms | 6.58 ms |
| repetition L=3 | stim | 99.5 us | 88 us | 206 us | 7.7 us | 58.3 us | 8.25 us | 121 us | 233 us |
| repetition L=5 | sdim | 592 us | 94.6 ms | 89.3 ms | 1.7 ms | 6.93 ms | 33.1 us | 16.7 ms | 14.5 ms |
| repetition L=5 | stim | 168 us | 241 us | 246 us | 18.4 us | 73.3 us | 10.7 us | 153 us | 244 us |
| repetition L=9 | sdim | 1.57 ms | 124 ms | 80.6 ms | 6.24 ms | 7.09 ms | 38.6 us | 16.4 ms | 6.85 ms |
| repetition L=9 | stim | 372 us | 865 us | 227 us | 16.8 us | 92.5 us | 20 us | 250 us | 334 us |
| repetition L=17 | sdim | 3.83 ms | 108 ms | 67.2 ms | 186 ms | 16.1 ms | 59.3 us | 37.3 ms | 11.4 ms |
| repetition L=17 | stim | 1 ms | 8.64 ms | 487 us | 45.2 us | 142 us | 63.8 us | 620 us | 475 us |
| repetition L=33 | sdim | 25.8 ms | 313 ms | 197 ms | 112 ms | 17.6 ms | 123 us | 84.9 ms | 22.2 ms |
| repetition L=33 | stim | 3.08 ms | 20.4 ms | 372 us | 104 us | 328 us | 209 us | 2.12 ms | 1.64 ms |
| repetition L=65 | sdim | 277 ms | 422 ms | 738 ms | 517 ms | 76.6 ms | 409 us | 746 ms | 51.2 ms |
| repetition L=65 | stim | 31.6 ms | 193 ms | 629 us | 365 us | 3.38 ms | 853 us | 23.9 ms | 12.5 ms |
| repetition L=101 | sdim | 447 ms | 1.52 s | 1.4 s | 755 ms | 70.6 ms | 10.1 ms | 485 ms | 71 ms |
| repetition L=101 | stim | 37.9 ms | 405 ms | 1.28 ms | 801 us | 6.87 ms | 2.09 ms | 18.5 ms | 11.7 ms |

#### Fitted exponents

Timings measured on a loaded machine; to be re-run.

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 3.57 (9 pts) | 3.02 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.11 (9 pts) | 3.71 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.74 (9 pts) | 2.22 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.59 (9 pts) | 2.92 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.18 (9 pts) | 3.76 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.10 (9 pts) | 2.82 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 3.19 (9 pts) | 3.47 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 2.60 (9 pts) | 3.12 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 4.17 (8 pts) | 3.46 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.19 (8 pts) | 3.92 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.27 (8 pts) | 2.60 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 4.26 (8 pts) | 3.34 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.60 (8 pts) | 4.12 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.46 (8 pts) | 3.21 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.84 (8 pts) | 3.47 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 3.01 (8 pts) | 3.49 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.22 (7 pts) | 1.96 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.04 (7 pts) | 2.63 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 2.11 (7 pts) | 1.33 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.44 (7 pts) | 2.04 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.67 (7 pts) | 1.69 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 2.12 (7 pts) | 1.85 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 2.21 (7 pts) | 2.16 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.90 (7 pts) | 1.94 (7 pts) |

#### Plots

Timings measured on a loaded machine; to be re-run.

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
Run 2026-12-10T20:30:17 to 2026-12-10T21:15:37: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 7.6/8.0/7.2 at the start and 6.8/7.5/7.6 at the end; 1 thread(s) per tool; timeout 300.0 s per cell. Code (sdim and this harness) from commit 63d124bb771b. Timings provisional: measured on a loaded machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 63d124b
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0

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

Timings measured on a loaded machine; to be re-run.

- `build`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.19 to 23.7.
- `dem`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.84 to 97.7.
- `frame_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.12 to 36.6.
- `frame_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.31 to 230.
- `dem_compile`: xtim faster on 37 of 38 circuits, sdim on 1; sdim / xtim from 0.636 to 51.4.
- `dem_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.76 to 13.8.


#### build

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 338 us (315 us - 8.52 ms) | 80.8 us (77.5 us - 84.1 us) | 4.18 |
| biased | repetition L=9 | 1.47 ms (1.32 ms - 13.5 ms) | 407 us (385 us - 12.5 ms) | 3.61 |
| biased | repetition L=27 | 32.2 ms (27.7 ms - 323 ms) | 4.39 ms (2.44 ms - 14.5 ms) | 7.34 |
| biased | repetition L=81 | 669 ms (386 ms - 765 ms) | 90.6 ms (78.4 ms - 105 ms) | 7.39 |
| biased | rotated L=3 | 818 us (765 us - 13 ms) | 199 us (192 us - 220 us) | 4.11 |
| biased | rotated L=5 | 14.5 ms (2.09 ms - 26.4 ms) | 615 us (601 us - 642 us) | 23.7 |
| biased | rotated L=7 | 33.3 ms (21.3 ms - 454 ms) | 3.37 ms (1.51 ms - 17.6 ms) | 9.88 |
| biased | rotated L=9 | 62.6 ms (43.1 ms - 455 ms) | 15.3 ms (3.14 ms - 19.2 ms) | 4.1 |
| biased | rotated L=11 | 89.4 ms (77.1 ms - 580 ms) | 17.5 ms (17.4 ms - 37.5 ms) | 5.12 |
| biased | rotated L=13 | 467 ms (125 ms - 483 ms) | 40.9 ms (40.8 ms - 56.9 ms) | 11.4 |
| biased | rotated L=15 | 610 ms (187 ms - 636 ms) | 67.1 ms (52.1 ms - 97.2 ms) | 9.1 |
| biased | rotated L=17 | 771 ms (634 ms - 932 ms) | 112 ms (82.9 ms - 163 ms) | 6.9 |
| biased | rotated L=19 | 1.35 s (942 ms - 1.36 s) | 127 ms (124 ms - 140 ms) | 10.6 |
| biased | unrotated L=3 | 983 us (932 us - 9.08 ms) | 249 us (244 us - 256 us) | 3.95 |
| biased | unrotated L=5 | 12.3 ms (3.18 ms - 18.3 ms) | 938 us (903 us - 4.97 ms) | 13.1 |
| biased | unrotated L=7 | 24.1 ms (18.3 ms - 242 ms) | 10.1 ms (2.47 ms - 14.6 ms) | 2.4 |
| biased | unrotated L=9 | 59 ms (37.8 ms - 305 ms) | 17.2 ms (13.2 ms - 21.4 ms) | 3.42 |
| biased | unrotated L=11 | 338 ms (94.9 ms - 348 ms) | 35.7 ms (25.9 ms - 46.1 ms) | 9.45 |
| biased | unrotated L=13 | 395 ms (131 ms - 415 ms) | 56 ms (44.1 ms - 78.7 ms) | 7.05 |
| dep | repetition L=3 | 256 us (235 us - 5.96 ms) | 64.5 us (62.8 us - 72 us) | 3.97 |
| dep | repetition L=9 | 1.16 ms (954 us - 13.5 ms) | 379 us (324 us - 24.5 ms) | 3.07 |
| dep | repetition L=27 | 32.2 ms (27.8 ms - 433 ms) | 18.5 ms (2.25 ms - 22.4 ms) | 1.74 |
| dep | repetition L=81 | 745 ms (728 ms - 1.27 s) | 79.7 ms (73.4 ms - 89.8 ms) | 9.35 |
| dep | rotated L=3 | 542 us (504 us - 7.13 ms) | 206 us (168 us - 8.09 ms) | 2.63 |
| dep | rotated L=5 | 1.57 ms (1.51 ms - 9.74 ms) | 563 us (547 us - 12.6 ms) | 2.78 |
| dep | rotated L=7 | 11.6 ms (10.2 ms - 11.8 ms) | 1.4 ms (1.39 ms - 13.5 ms) | 8.33 |
| dep | rotated L=9 | 22.5 ms (14.3 ms - 255 ms) | 19 ms (2.88 ms - 19.1 ms) | 1.19 |
| dep | rotated L=11 | 51.8 ms (13.6 ms - 185 ms) | 13.2 ms (12.4 ms - 21.5 ms) | 3.91 |
| dep | rotated L=13 | 491 ms (94.1 ms - 565 ms) | 59.2 ms (57 ms - 80.4 ms) | 8.29 |
| dep | rotated L=15 | 566 ms (189 ms - 591 ms) | 63.6 ms (59.6 ms - 108 ms) | 8.9 |
| dep | rotated L=17 | 668 ms (551 ms - 1.04 s) | 88.4 ms (88 ms - 98.9 ms) | 7.56 |
| dep | rotated L=19 | 1.2 s (691 ms - 1.29 s) | 145 ms (126 ms - 169 ms) | 8.31 |
| dep | unrotated L=3 | 709 us (601 us - 16.8 ms) | 218 us (211 us - 225 us) | 3.25 |
| dep | unrotated L=5 | 15.6 ms (2.23 ms - 18.4 ms) | 873 us (848 us - 21 ms) | 17.8 |
| dep | unrotated L=7 | 36.1 ms (22.7 ms - 424 ms) | 15.7 ms (2.37 ms - 25.8 ms) | 2.3 |
| dep | unrotated L=9 | 82 ms (39.5 ms - 426 ms) | 21.2 ms (17.8 ms - 36.9 ms) | 3.87 |
| dep | unrotated L=11 | 567 ms (134 ms - 645 ms) | 48.7 ms (37.9 ms - 58.7 ms) | 11.6 |
| dep | unrotated L=13 | 546 ms (202 ms - 652 ms) | 75.4 ms (67.8 ms - 117 ms) | 7.24 |

#### dem

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 7.98 ms (1.66 ms - 10.1 ms) | 81.7 us (78.1 us - 140 us) | 97.7 |
| biased | repetition L=9 | 21.9 ms (16.2 ms - 31.4 ms) | 398 us (391 us - 438 us) | 55 |
| biased | repetition L=27 | 156 ms (119 ms - 166 ms) | 12.6 ms (9.73 ms - 17.7 ms) | 12.4 |
| biased | repetition L=81 | 1.02 s (1 s - 1.14 s) | 144 ms (131 ms - 155 ms) | 7.09 |
| biased | rotated L=3 | 19.5 ms (3.32 ms - 19.6 ms) | 306 us (298 us - 342 us) | 63.6 |
| biased | rotated L=5 | 48.2 ms (39.1 ms - 53.1 ms) | 2.13 ms (1.7 ms - 17.9 ms) | 22.6 |
| biased | rotated L=7 | 113 ms (108 ms - 131 ms) | 16.2 ms (11.9 ms - 19.6 ms) | 6.99 |
| biased | rotated L=9 | 274 ms (240 ms - 339 ms) | 53.9 ms (37.9 ms - 61.7 ms) | 5.08 |
| biased | rotated L=11 | 552 ms (450 ms - 673 ms) | 69.9 ms (61.7 ms - 80.4 ms) | 7.9 |
| biased | rotated L=13 | 851 ms (786 ms - 983 ms) | 130 ms (124 ms - 250 ms) | 6.53 |
| biased | rotated L=15 | 1.3 s (1.2 s - 1.51 s) | 269 ms (249 ms - 285 ms) | 4.84 |
| biased | rotated L=17 | 1.8 s (1.64 s - 2.3 s) | 410 ms (355 ms - 462 ms) | 4.4 |
| biased | rotated L=19 | 3.3 s (2.99 s - 3.5 s) | 535 ms (104 ms - 573 ms) | 6.17 |
| biased | unrotated L=3 | 13 ms (12.4 ms - 16.3 ms) | 457 us (416 us - 4.52 ms) | 28.4 |
| biased | unrotated L=5 | 71.8 ms (67.9 ms - 131 ms) | 6.5 ms (2.47 ms - 8.7 ms) | 11.1 |
| biased | unrotated L=7 | 113 ms (50.2 ms - 151 ms) | 18.9 ms (15.2 ms - 29 ms) | 5.96 |
| biased | unrotated L=9 | 138 ms (106 ms - 235 ms) | 49.5 ms (48 ms - 58.9 ms) | 2.79 |
| biased | unrotated L=11 | 665 ms (607 ms - 719 ms) | 105 ms (98.5 ms - 152 ms) | 6.31 |
| biased | unrotated L=13 | 1.18 s (1.13 s - 1.43 s) | 235 ms (216 ms - 289 ms) | 5.01 |
| dep | repetition L=3 | 842 us (807 us - 11.2 ms) | 81.2 us (78.1 us - 95.4 us) | 10.4 |
| dep | repetition L=9 | 16.4 ms (16.1 ms - 20.4 ms) | 429 us (414 us - 476 us) | 38.3 |
| dep | repetition L=27 | 220 ms (166 ms - 253 ms) | 24.2 ms (8.12 ms - 48.4 ms) | 9.12 |
| dep | repetition L=81 | 1.03 s (869 ms - 1.23 s) | 165 ms (157 ms - 175 ms) | 6.25 |
| dep | rotated L=3 | 2 ms (1.92 ms - 10 ms) | 349 us (334 us - 364 us) | 5.72 |
| dep | rotated L=5 | 23.2 ms (19.1 ms - 30.6 ms) | 1.88 ms (1.72 ms - 14.7 ms) | 12.4 |
| dep | rotated L=7 | 63.1 ms (57.7 ms - 72.8 ms) | 13.3 ms (13 ms - 21.2 ms) | 4.75 |
| dep | rotated L=9 | 122 ms (108 ms - 136 ms) | 36.4 ms (32 ms - 39.5 ms) | 3.37 |
| dep | rotated L=11 | 235 ms (232 ms - 313 ms) | 77.3 ms (69.5 ms - 245 ms) | 3.05 |
| dep | rotated L=13 | 566 ms (540 ms - 601 ms) | 307 ms (234 ms - 317 ms) | 1.84 |
| dep | rotated L=15 | 924 ms (918 ms - 1.03 s) | 429 ms (390 ms - 587 ms) | 2.15 |
| dep | rotated L=17 | 1.4 s (1.29 s - 1.55 s) | 579 ms (449 ms - 637 ms) | 2.42 |
| dep | rotated L=19 | 1.96 s (1.61 s - 1.99 s) | 995 ms (817 ms - 1.1 s) | 1.97 |
| dep | unrotated L=3 | 18.9 ms (2.87 ms - 41.8 ms) | 507 us (504 us - 20.7 ms) | 37.3 |
| dep | unrotated L=5 | 72.3 ms (68.1 ms - 84.7 ms) | 23.5 ms (16.4 ms - 34.8 ms) | 3.08 |
| dep | unrotated L=7 | 176 ms (170 ms - 242 ms) | 50 ms (47.7 ms - 67.2 ms) | 3.52 |
| dep | unrotated L=9 | 433 ms (317 ms - 449 ms) | 114 ms (95.9 ms - 140 ms) | 3.79 |
| dep | unrotated L=11 | 790 ms (630 ms - 812 ms) | 273 ms (258 ms - 286 ms) | 2.89 |
| dep | unrotated L=13 | 1.35 s (1.21 s - 1.62 s) | 438 ms (410 ms - 474 ms) | 3.09 |

#### frame_compile

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.36 ms (1.25 ms - 13.4 ms) | 162 us (155 us - 182 us) | 8.42 |
| biased | repetition L=9 | 24.7 ms (14.5 ms - 45 ms) | 758 us (708 us - 12.8 ms) | 32.6 |
| biased | repetition L=27 | 178 ms (166 ms - 190 ms) | 21.6 ms (9.59 ms - 25.7 ms) | 8.24 |
| biased | repetition L=81 | 1.57 s (1.18 s - 1.64 s) | 246 ms (206 ms - 307 ms) | 6.4 |
| biased | rotated L=3 | 13.5 ms (11.1 ms - 15 ms) | 635 us (544 us - 16.7 ms) | 21.2 |
| biased | rotated L=5 | 46.5 ms (30.9 ms - 53.1 ms) | 7.96 ms (1.94 ms - 14.1 ms) | 5.85 |
| biased | rotated L=7 | 120 ms (95.7 ms - 126 ms) | 21.3 ms (13 ms - 30 ms) | 5.62 |
| biased | rotated L=9 | 243 ms (225 ms - 730 ms) | 62.5 ms (59.8 ms - 76.1 ms) | 3.89 |
| biased | rotated L=11 | 438 ms (416 ms - 598 ms) | 97.2 ms (82.6 ms - 145 ms) | 4.51 |
| biased | rotated L=13 | 718 ms (677 ms - 1.15 s) | 192 ms (169 ms - 216 ms) | 3.73 |
| biased | rotated L=15 | 1.15 s (741 ms - 1.72 s) | 334 ms (314 ms - 346 ms) | 3.45 |
| biased | rotated L=17 | 2.19 s (2.12 s - 2.97 s) | 495 ms (450 ms - 522 ms) | 4.43 |
| biased | rotated L=19 | 2.91 s (2.53 s - 3.6 s) | 747 ms (634 ms - 764 ms) | 3.9 |
| biased | unrotated L=3 | 12 ms (7.92 ms - 15.8 ms) | 735 us (717 us - 8.95 ms) | 16.4 |
| biased | unrotated L=5 | 63 ms (50.7 ms - 398 ms) | 6.11 ms (5.61 ms - 7.33 ms) | 10.3 |
| biased | unrotated L=7 | 112 ms (103 ms - 125 ms) | 29.1 ms (14.5 ms - 33.5 ms) | 3.85 |
| biased | unrotated L=9 | 204 ms (106 ms - 307 ms) | 47.3 ms (42.5 ms - 67.3 ms) | 4.31 |
| biased | unrotated L=11 | 587 ms (509 ms - 919 ms) | 146 ms (128 ms - 177 ms) | 4.02 |
| biased | unrotated L=13 | 1.06 s (930 ms - 1.5 s) | 335 ms (328 ms - 360 ms) | 3.17 |
| dep | repetition L=3 | 985 us (915 us - 13.1 ms) | 186 us (176 us - 273 us) | 5.3 |
| dep | repetition L=9 | 24.5 ms (6.44 ms - 30 ms) | 964 us (947 us - 21.1 ms) | 25.4 |
| dep | repetition L=27 | 210 ms (195 ms - 813 ms) | 52.6 ms (42.8 ms - 65.4 ms) | 3.99 |
| dep | repetition L=81 | 1.79 s (1.31 s - 2.31 s) | 449 ms (443 ms - 497 ms) | 3.99 |
| dep | rotated L=3 | 2.37 ms (2.21 ms - 21 ms) | 677 us (641 us - 16.8 ms) | 3.51 |
| dep | rotated L=5 | 23.6 ms (14.9 ms - 29.1 ms) | 14.7 ms (2.71 ms - 15.2 ms) | 1.6 |
| dep | rotated L=7 | 62.3 ms (60.2 ms - 63.9 ms) | 23.2 ms (15.3 ms - 27.1 ms) | 2.68 |
| dep | rotated L=9 | 135 ms (123 ms - 169 ms) | 47.4 ms (43.3 ms - 51 ms) | 2.84 |
| dep | rotated L=11 | 228 ms (184 ms - 254 ms) | 204 ms (138 ms - 355 ms) | 1.12 |
| dep | rotated L=13 | 563 ms (531 ms - 1.05 s) | 341 ms (266 ms - 363 ms) | 1.65 |
| dep | rotated L=15 | 1.33 s (1.07 s - 2 s) | 427 ms (423 ms - 483 ms) | 3.11 |
| dep | rotated L=17 | 1.6 s (1.42 s - 2.14 s) | 738 ms (703 ms - 857 ms) | 2.16 |
| dep | rotated L=19 | 2.01 s (1.89 s - 2.76 s) | 1.33 s (749 ms - 1.36 s) | 1.5 |
| dep | unrotated L=3 | 35.4 ms (7.96 ms - 39.7 ms) | 968 us (911 us - 17.1 ms) | 36.6 |
| dep | unrotated L=5 | 83.3 ms (79.6 ms - 91.4 ms) | 29 ms (24.4 ms - 44.6 ms) | 2.87 |
| dep | unrotated L=7 | 150 ms (124 ms - 590 ms) | 61.7 ms (53.9 ms - 81.4 ms) | 2.43 |
| dep | unrotated L=9 | 438 ms (89.5 ms - 538 ms) | 198 ms (185 ms - 243 ms) | 2.21 |
| dep | unrotated L=11 | 765 ms (694 ms - 1.52 s) | 407 ms (371 ms - 451 ms) | 1.88 |
| dep | unrotated L=13 | 1.4 s (1.23 s - 2.16 s) | 673 ms (598 ms - 761 ms) | 2.08 |

#### frame_sample

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 115 ns (96.8 ns - 146 ns) | 49.8 ns (43.4 ns - 60.1 ns) | 58.3 ns | 2.31 |
| biased | repetition L=9 | 1.35 us (1.28 us - 1.51 us) | 80.3 ns (68.5 ns - 95.5 ns) | 92.6 ns | 16.8 |
| biased | repetition L=27 | 16.5 us (15.7 us - 17.7 us) | 187 ns (174 ns - 203 ns) | 381 ns | 88 |
| biased | repetition L=81 | 517 us (404 us - 605 us) | 2.25 us (2.06 us - 2.5 us) | 5.82 us | 230 |
| biased | rotated L=3 | 955 ns (851 ns - 1.18 us) | 77.7 ns (61.4 ns - 82.9 ns) | 87 ns | 12.3 |
| biased | rotated L=5 | 4.56 us (4.51 us - 5.05 us) | 232 ns (210 ns - 237 ns) | 246 ns | 19.7 |
| biased | rotated L=7 | 15 us (11.3 us - 26.9 us) | 571 ns (402 ns - 616 ns) | 598 ns | 26.2 |
| biased | rotated L=9 | 51 us (49.5 us - 51.8 us) | 1.19 us (1.15 us - 1.22 us) | 1.54 us | 43 |
| biased | rotated L=11 | 184 us (140 us - 278 us) | 2.06 us (1.82 us - 2.11 us) | 2.96 us | 89.2 |
| biased | rotated L=13 | 336 us (283 us - 490 us) | 3.52 us (3.42 us - 3.96 us) | 4.96 us | 95.5 |
| biased | rotated L=15 | 508 us (418 us - 658 us) | 6.48 us (4.91 us - 6.76 us) | 8.41 us | 78.4 |
| biased | rotated L=17 | 1.06 ms (898 us - 1.2 ms) | 10 us (8.4 us - 12.3 us) | 13.1 us | 106 |
| biased | rotated L=19 | 1.13 ms (919 us - 1.22 ms) | 12.7 us (11.5 us - 13.2 us) | 15.4 us | 89.1 |
| biased | unrotated L=3 | 934 ns (826 ns - 1.04 us) | 78.2 ns (68.8 ns - 97.2 ns) | 89.5 ns | 12 |
| biased | unrotated L=5 | 6.07 us (5.68 us - 6.36 us) | 163 ns (157 ns - 405 ns) | 180 ns | 37.3 |
| biased | unrotated L=7 | 14 us (13.2 us - 15.6 us) | 614 ns (602 ns - 640 ns) | 827 ns | 22.8 |
| biased | unrotated L=9 | 35.2 us (31.8 us - 44.6 us) | 1.16 us (985 ns - 1.23 us) | 1.6 us | 30.4 |
| biased | unrotated L=11 | 127 us (112 us - 163 us) | 2.98 us (2.52 us - 3.16 us) | 3.89 us | 42.4 |
| biased | unrotated L=13 | 444 us (412 us - 604 us) | 5.38 us (5.24 us - 5.67 us) | 6.95 us | 82.5 |
| dep | repetition L=3 | 136 ns (119 ns - 160 ns) | 58.9 ns (41.9 ns - 72.3 ns) | 67.3 ns | 2.32 |
| dep | repetition L=9 | 1.31 us (1.17 us - 1.45 us) | 140 ns (114 ns - 158 ns) | 152 ns | 9.39 |
| dep | repetition L=27 | 30.3 us (26.2 us - 46.4 us) | 594 ns (579 ns - 610 ns) | 1.22 us | 50.9 |
| dep | repetition L=81 | 490 us (456 us - 662 us) | 4.16 us (3.87 us - 4.66 us) | 7.54 us | 118 |
| dep | rotated L=3 | 688 ns (652 ns - 767 ns) | 68.8 ns (59.7 ns - 77.8 ns) | 78 ns | 10 |
| dep | rotated L=5 | 3.35 us (3.23 us - 3.74 us) | 139 ns (121 ns - 143 ns) | 153 ns | 24.1 |
| dep | rotated L=7 | 9.44 us (8.38 us - 11 us) | 259 ns (239 ns - 292 ns) | 337 ns | 36.4 |
| dep | rotated L=9 | 18.8 us (17.8 us - 20.7 us) | 548 ns (527 ns - 572 ns) | 793 ns | 34.2 |
| dep | rotated L=11 | 42.3 us (37.5 us - 53.3 us) | 1.52 us (1.47 us - 1.79 us) | 2.53 us | 27.8 |
| dep | rotated L=13 | 255 us (224 us - 376 us) | 4 us (3.73 us - 4.47 us) | 4.84 us | 63.7 |
| dep | rotated L=15 | 396 us (361 us - 528 us) | 4.91 us (4.69 us - 5.09 us) | 6.74 us | 80.7 |
| dep | rotated L=17 | 624 us (521 us - 753 us) | 7.68 us (7.23 us - 11.2 us) | 10.2 us | 81.3 |
| dep | rotated L=19 | 1.06 ms (913 us - 1.2 ms) | 13.6 us (13.2 us - 14 us) | 18.1 us | 77.7 |
| dep | unrotated L=3 | 1.66 us (1.3 us - 1.76 us) | 116 ns (112 ns - 128 ns) | 127 ns | 14.4 |
| dep | unrotated L=5 | 8.84 us (8.09 us - 9.42 us) | 343 ns (262 ns - 397 ns) | 360 ns | 25.8 |
| dep | unrotated L=7 | 32 us (31.6 us - 45.9 us) | 807 ns (762 ns - 842 ns) | 1.35 us | 39.7 |
| dep | unrotated L=9 | 119 us (114 us - 139 us) | 1.95 us (1.81 us - 2.03 us) | 2.81 us | 61 |
| dep | unrotated L=11 | 298 us (246 us - 460 us) | 3.86 us (3.57 us - 4.6 us) | 4.77 us | 77.1 |
| dep | unrotated L=13 | 558 us (547 us - 708 us) | 7.24 us (6.84 us - 7.72 us) | 10.4 us | 77.1 |

#### dem_compile

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 197 us (173 us - 316 us) | 10.6 us (9.93 us - 14.2 us) | 18.6 |
| biased | repetition L=9 | 310 us (290 us - 334 us) | 45.9 us (43.9 us - 51.7 us) | 6.76 |
| biased | repetition L=27 | 1.55 ms (1.48 ms - 13.7 ms) | 384 us (375 us - 2.32 ms) | 4.04 |
| biased | repetition L=81 | 42.5 ms (36.7 ms - 59.1 ms) | 14.1 ms (11.6 ms - 26.2 ms) | 3.02 |
| biased | rotated L=3 | 337 us (317 us - 471 us) | 51.8 us (46.5 us - 60.5 us) | 6.52 |
| biased | rotated L=5 | 1.26 ms (1.04 ms - 13.4 ms) | 310 us (270 us - 3.77 ms) | 4.05 |
| biased | rotated L=7 | 15.6 ms (13.8 ms - 19.2 ms) | 806 us (772 us - 11 ms) | 19.4 |
| biased | rotated L=9 | 39.8 ms (27.7 ms - 47.9 ms) | 1.79 ms (1.72 ms - 22.1 ms) | 22.3 |
| biased | rotated L=11 | 69.2 ms (61.8 ms - 80.4 ms) | 14.5 ms (3.26 ms - 23.5 ms) | 4.78 |
| biased | rotated L=13 | 104 ms (98.5 ms - 117 ms) | 29.5 ms (13.4 ms - 37.6 ms) | 3.53 |
| biased | rotated L=15 | 162 ms (152 ms - 166 ms) | 35.1 ms (26.8 ms - 41 ms) | 4.62 |
| biased | rotated L=17 | 381 ms (321 ms - 392 ms) | 61 ms (52.6 ms - 81.1 ms) | 6.25 |
| biased | rotated L=19 | 397 ms (356 ms - 455 ms) | 55.1 ms (45.5 ms - 62.5 ms) | 7.2 |
| biased | unrotated L=3 | 531 us (411 us - 656 us) | 74.5 us (70.8 us - 85.3 us) | 7.13 |
| biased | unrotated L=5 | 1.84 ms (1.79 ms - 5.84 ms) | 452 us (443 us - 543 us) | 4.06 |
| biased | unrotated L=7 | 9.59 ms (8.27 ms - 13.4 ms) | 1.48 ms (1.42 ms - 9.53 ms) | 6.47 |
| biased | unrotated L=9 | 29.8 ms (26.2 ms - 38.6 ms) | 8.99 ms (5.14 ms - 15.2 ms) | 3.32 |
| biased | unrotated L=11 | 53.9 ms (48.9 ms - 70.9 ms) | 19.7 ms (18.4 ms - 40.4 ms) | 2.74 |
| biased | unrotated L=13 | 163 ms (132 ms - 167 ms) | 40.5 ms (27.1 ms - 43.4 ms) | 4.04 |
| dep | repetition L=3 | 210 us (179 us - 12.4 ms) | 12.7 us (10.9 us - 15.9 us) | 16.5 |
| dep | repetition L=9 | 456 us (420 us - 12.6 ms) | 45.7 us (44.3 us - 54 us) | 9.98 |
| dep | repetition L=27 | 18.8 ms (2.5 ms - 26.7 ms) | 366 us (361 us - 382 us) | 51.4 |
| dep | repetition L=81 | 91.1 ms (85.9 ms - 102 ms) | 15.7 ms (3.69 ms - 23.7 ms) | 5.8 |
| dep | rotated L=3 | 353 us (323 us - 12.5 ms) | 66.2 us (62.7 us - 81.6 us) | 5.33 |
| dep | rotated L=5 | 1.09 ms (989 us - 13.2 ms) | 421 us (409 us - 4.48 ms) | 2.59 |
| dep | rotated L=7 | 12.5 ms (2.66 ms - 18.7 ms) | 1.31 ms (1.3 ms - 5.46 ms) | 9.49 |
| dep | rotated L=9 | 13.7 ms (11.8 ms - 22.7 ms) | 11 ms (2.9 ms - 15 ms) | 1.24 |
| dep | rotated L=11 | 34.2 ms (25.3 ms - 38.2 ms) | 21.8 ms (17.8 ms - 46 ms) | 1.57 |
| dep | rotated L=13 | 90.3 ms (82.3 ms - 98.6 ms) | 42.1 ms (33.5 ms - 48.3 ms) | 2.15 |
| dep | rotated L=15 | 134 ms (117 ms - 144 ms) | 61.7 ms (37.3 ms - 84.1 ms) | 2.18 |
| dep | rotated L=17 | 195 ms (141 ms - 215 ms) | 104 ms (95.3 ms - 120 ms) | 1.87 |
| dep | rotated L=19 | 306 ms (298 ms - 334 ms) | 180 ms (166 ms - 196 ms) | 1.7 |
| dep | unrotated L=3 | 415 us (407 us - 527 us) | 119 us (111 us - 129 us) | 3.48 |
| dep | unrotated L=5 | 1.78 ms (1.68 ms - 17.9 ms) | 771 us (753 us - 24.9 ms) | 2.31 |
| dep | unrotated L=7 | 11.8 ms (4.7 ms - 20.8 ms) | 18.5 ms (2.41 ms - 26.7 ms) | 0.636 |
| dep | unrotated L=9 | 46.6 ms (37.8 ms - 63.7 ms) | 26.5 ms (21.6 ms - 36.1 ms) | 1.76 |
| dep | unrotated L=11 | 108 ms (102 ms - 127 ms) | 41.7 ms (36.9 ms - 53.4 ms) | 2.58 |
| dep | unrotated L=13 | 188 ms (173 ms - 209 ms) | 99.6 ms (90.4 ms - 123 ms) | 1.89 |

#### dem_sample

Timings measured on a loaded machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 26.8 ns (23.7 ns - 32.1 ns) | 15.2 ns (15.2 ns - 19.1 ns) | 24.1 ns | 1.76 |
| biased | repetition L=9 | 233 ns (203 ns - 271 ns) | 24.8 ns (17.3 ns - 29.4 ns) | 36.7 ns | 9.37 |
| biased | repetition L=27 | 1.59 us (1.49 us - 1.79 us) | 123 ns (109 ns - 169 ns) | 354 ns | 12.9 |
| biased | repetition L=81 | 17.2 us (14.7 us - 18.6 us) | 1.25 us (1.13 us - 1.29 us) | 3.66 us | 13.8 |
| biased | rotated L=3 | 111 ns (96.4 ns - 135 ns) | 23.9 ns (21.9 ns - 31.3 ns) | 32.9 ns | 4.66 |
| biased | rotated L=5 | 637 ns (608 ns - 790 ns) | 104 ns (76.2 ns - 211 ns) | 118 ns | 6.13 |
| biased | rotated L=7 | 2.02 us (1.87 us - 2.15 us) | 288 ns (222 ns - 315 ns) | 314 ns | 7.01 |
| biased | rotated L=9 | 5.17 us (4.96 us - 5.47 us) | 564 ns (419 ns - 597 ns) | 855 ns | 9.16 |
| biased | rotated L=11 | 8.86 us (7.24 us - 14.7 us) | 999 ns (932 ns - 1.04 us) | 1.68 us | 8.86 |
| biased | rotated L=13 | 14.4 us (12.1 us - 14.8 us) | 1.57 us (1.41 us - 1.7 us) | 2.76 us | 9.19 |
| biased | rotated L=15 | 19.7 us (18.3 us - 24.4 us) | 2.79 us (2.49 us - 3.29 us) | 4.89 us | 7.07 |
| biased | rotated L=17 | 39 us (33.4 us - 46.6 us) | 4.58 us (4.29 us - 4.87 us) | 7.1 us | 8.5 |
| biased | rotated L=19 | 48.1 us (42.2 us - 50 us) | 3.95 us (3.7 us - 4.1 us) | 6.14 us | 12.2 |
| biased | unrotated L=3 | 144 ns (126 ns - 160 ns) | 25.1 ns (23 ns - 34.5 ns) | 36.4 ns | 5.76 |
| biased | unrotated L=5 | 773 ns (585 ns - 906 ns) | 85.9 ns (61 ns - 91.1 ns) | 104 ns | 9.01 |
| biased | unrotated L=7 | 2.41 us (1.96 us - 2.96 us) | 272 ns (250 ns - 330 ns) | 496 ns | 8.84 |
| biased | unrotated L=9 | 4.18 us (3.99 us - 4.64 us) | 602 ns (576 ns - 671 ns) | 1.08 us | 6.95 |
| biased | unrotated L=11 | 10.1 us (9.21 us - 10.8 us) | 1.21 us (1.1 us - 1.3 us) | 2.02 us | 8.33 |
| biased | unrotated L=13 | 20.3 us (19.3 us - 21.5 us) | 2.57 us (2.05 us - 2.77 us) | 4.68 us | 7.89 |
| dep | repetition L=3 | 60.5 ns (38.6 ns - 77 ns) | 19.2 ns (11.6 ns - 22.9 ns) | 28.1 ns | 3.15 |
| dep | repetition L=9 | 418 ns (413 ns - 478 ns) | 33.3 ns (27.8 ns - 38.2 ns) | 45.2 ns | 12.6 |
| dep | repetition L=27 | 3.7 us (3.44 us - 3.72 us) | 340 ns (306 ns - 350 ns) | 688 ns | 10.9 |
| dep | repetition L=81 | 21.9 us (17.2 us - 22.7 us) | 1.87 us (1.7 us - 1.97 us) | 4.89 us | 11.7 |
| dep | rotated L=3 | 86.9 ns (67.2 ns - 120 ns) | 24.3 ns (14.3 ns - 32.9 ns) | 33.4 ns | 3.58 |
| dep | rotated L=5 | 530 ns (440 ns - 558 ns) | 62.3 ns (56.4 ns - 74.7 ns) | 76.4 ns | 8.5 |
| dep | rotated L=7 | 1.24 us (1.14 us - 1.28 us) | 114 ns (91.8 ns - 134 ns) | 139 ns | 10.9 |
| dep | rotated L=9 | 2.38 us (2.18 us - 2.55 us) | 271 ns (269 ns - 281 ns) | 495 ns | 8.79 |
| dep | rotated L=11 | 4.79 us (3.51 us - 5.83 us) | 811 ns (759 ns - 860 ns) | 1.5 us | 5.91 |
| dep | rotated L=13 | 11 us (8.81 us - 13.8 us) | 1.31 us (1.27 us - 1.41 us) | 2.44 us | 8.36 |
| dep | rotated L=15 | 19.5 us (17 us - 20.9 us) | 2.02 us (1.92 us - 2.45 us) | 3.98 us | 9.68 |
| dep | rotated L=17 | 28.1 us (27 us - 32.6 us) | 3.73 us (3.23 us - 4.25 us) | 6.21 us | 7.53 |
| dep | rotated L=19 | 49.8 us (45.2 us - 52.6 us) | 7.9 us (6.63 us - 9.46 us) | 12.4 us | 6.3 |
| dep | unrotated L=3 | 206 ns (185 ns - 237 ns) | 45.8 ns (38.1 ns - 51.4 ns) | 57 ns | 4.51 |
| dep | unrotated L=5 | 1.13 us (1.09 us - 1.33 us) | 132 ns (117 ns - 137 ns) | 149 ns | 8.59 |
| dep | unrotated L=7 | 3.32 us (3.2 us - 3.96 us) | 356 ns (318 ns - 414 ns) | 633 ns | 9.35 |
| dep | unrotated L=9 | 7.67 us (7.3 us - 8.39 us) | 872 ns (855 ns - 906 ns) | 1.73 us | 8.8 |
| dep | unrotated L=11 | 14.5 us (14.1 us - 16 us) | 1.76 us (1.38 us - 1.98 us) | 3.07 us | 8.25 |
| dep | unrotated L=13 | 26.3 us (23.3 us - 26.7 us) | 2.78 us (2.58 us - 3.06 us) | 4.89 us | 9.46 |

#### First calls

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.

Timings measured on a loaded machine; to be re-run.


frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 201 ms | 7.5 ms | 26.8 |
| biased | repetition L=9 | 195 ms | 3.24 ms | 60.2 |
| biased | repetition L=27 | 468 ms | 31 ms | 15.1 |
| biased | repetition L=81 | 1.86 s | 367 ms | 5.06 |
| biased | rotated L=3 | 265 ms | 8.03 ms | 33 |
| biased | rotated L=5 | 257 ms | 21 ms | 12.2 |
| biased | rotated L=7 | 366 ms | 26.9 ms | 13.6 |
| biased | rotated L=9 | 571 ms | 78.9 ms | 7.24 |
| biased | rotated L=11 | 1.39 s | 135 ms | 10.4 |
| biased | rotated L=13 | 1.72 s | 243 ms | 7.07 |
| biased | rotated L=15 | 1.93 s | 371 ms | 5.2 |
| biased | rotated L=17 | 2.92 s | 707 ms | 4.13 |
| biased | rotated L=19 | 3.96 s | 904 ms | 4.38 |
| biased | unrotated L=3 | 166 ms | 19.5 ms | 8.51 |
| biased | unrotated L=5 | 197 ms | 10.6 ms | 18.6 |
| biased | unrotated L=7 | 483 ms | 41.4 ms | 11.7 |
| biased | unrotated L=9 | 450 ms | 67.6 ms | 6.66 |
| biased | unrotated L=11 | 1.07 s | 157 ms | 6.82 |
| biased | unrotated L=13 | 1.52 s | 290 ms | 5.25 |
| dep | repetition L=3 | 206 ms | 2.41 ms | 85.3 |
| dep | repetition L=9 | 206 ms | 3.54 ms | 58.3 |
| dep | repetition L=27 | 554 ms | 121 ms | 4.59 |
| dep | repetition L=81 | 1.71 s | 546 ms | 3.13 |
| dep | rotated L=3 | 171 ms | 11.9 ms | 14.3 |
| dep | rotated L=5 | 236 ms | 17.8 ms | 13.3 |
| dep | rotated L=7 | 219 ms | 27.5 ms | 7.98 |
| dep | rotated L=9 | 223 ms | 82.5 ms | 2.7 |
| dep | rotated L=11 | 360 ms | 182 ms | 1.98 |
| dep | rotated L=13 | 956 ms | 467 ms | 2.05 |
| dep | rotated L=15 | 2.13 s | 541 ms | 3.93 |
| dep | rotated L=17 | 2.22 s | 886 ms | 2.51 |
| dep | rotated L=19 | 2.92 s | 1.43 s | 2.05 |
| dep | unrotated L=3 | 260 ms | 20.4 ms | 12.7 |
| dep | unrotated L=5 | 376 ms | 56.7 ms | 6.63 |
| dep | unrotated L=7 | 460 ms | 110 ms | 4.18 |
| dep | unrotated L=9 | 653 ms | 250 ms | 2.61 |
| dep | unrotated L=11 | 1.74 s | 420 ms | 4.14 |
| dep | unrotated L=13 | 2.34 s | 805 ms | 2.91 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 23.3 ms | 152 us | 153 |
| biased | repetition L=9 | 20.6 ms | 203 us | 102 |
| biased | repetition L=27 | 28.8 ms | 567 us | 50.8 |
| biased | repetition L=81 | 80.5 ms | 16 ms | 5.02 |
| biased | rotated L=3 | 23.4 ms | 221 us | 106 |
| biased | rotated L=5 | 45.5 ms | 473 us | 96 |
| biased | rotated L=7 | 34.6 ms | 3.86 ms | 8.98 |
| biased | rotated L=9 | 62.8 ms | 2.18 ms | 28.8 |
| biased | rotated L=11 | 93.4 ms | 15.8 ms | 5.91 |
| biased | rotated L=13 | 124 ms | 21.3 ms | 5.82 |
| biased | rotated L=15 | 329 ms | 27.1 ms | 12.1 |
| biased | rotated L=17 | 413 ms | 68.3 ms | 6.05 |
| biased | rotated L=19 | 462 ms | 74.9 ms | 6.17 |
| biased | unrotated L=3 | 23.7 ms | 249 us | 95.1 |
| biased | unrotated L=5 | 15.1 ms | 748 us | 20.2 |
| biased | unrotated L=7 | 38.5 ms | 1.69 ms | 22.8 |
| biased | unrotated L=9 | 50.7 ms | 11.5 ms | 4.39 |
| biased | unrotated L=11 | 91.6 ms | 14.6 ms | 6.25 |
| biased | unrotated L=13 | 171 ms | 40.4 ms | 4.23 |
| dep | repetition L=3 | 15.2 ms | 157 us | 97 |
| dep | repetition L=9 | 19.2 ms | 207 us | 92.9 |
| dep | repetition L=27 | 78.8 ms | 566 us | 139 |
| dep | repetition L=81 | 127 ms | 16 ms | 7.93 |
| dep | rotated L=3 | 18.5 ms | 239 us | 77.5 |
| dep | rotated L=5 | 36.6 ms | 615 us | 59.5 |
| dep | rotated L=7 | 29.8 ms | 1.51 ms | 19.7 |
| dep | rotated L=9 | 29.3 ms | 3.26 ms | 8.99 |
| dep | rotated L=11 | 46.8 ms | 18.1 ms | 2.58 |
| dep | rotated L=13 | 103 ms | 36 ms | 2.87 |
| dep | rotated L=15 | 158 ms | 57.2 ms | 2.77 |
| dep | rotated L=17 | 231 ms | 103 ms | 2.25 |
| dep | rotated L=19 | 305 ms | 171 ms | 1.78 |
| dep | unrotated L=3 | 8.42 ms | 303 us | 27.8 |
| dep | unrotated L=5 | 38.4 ms | 974 us | 39.4 |
| dep | unrotated L=7 | 109 ms | 2.65 ms | 41.3 |
| dep | unrotated L=9 | 132 ms | 22 ms | 6.01 |
| dep | unrotated L=11 | 137 ms | 35 ms | 3.92 |
| dep | unrotated L=13 | 228 ms | 104 ms | 2.2 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 3.83 (9 pts) | 3.74 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 2.82 (9 pts) | 4.10 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 2.93 (9 pts) | 3.70 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 4.10 (9 pts) | 2.84 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 4.00 (9 pts) | 4.15 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 3.28 (9 pts) | 2.89 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 4.08 (6 pts) | 3.90 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 2.87 (6 pts) | 4.11 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 2.93 (6 pts) | 4.07 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.97 (6 pts) | 2.97 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.92 (6 pts) | 4.41 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 3.29 (6 pts) | 3.14 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 2.35 (4 pts) | 2.13 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.50 (4 pts) | 2.36 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 2.11 (4 pts) | 2.31 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 2.52 (4 pts) | 1.12 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.61 (4 pts) | 2.16 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.94 (4 pts) | 1.35 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 4.51 (9 pts) | 3.84 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.63 (9 pts) | 4.48 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 3.65 (9 pts) | 3.88 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 4.11 (9 pts) | 3.02 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 3.79 (9 pts) | 4.42 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.37 (9 pts) | 3.15 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 4.54 (6 pts) | 4.23 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 2.93 (6 pts) | 4.38 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.53 (6 pts) | 4.32 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 4.06 (6 pts) | 2.83 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 4.40 (6 pts) | 4.71 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.29 (6 pts) | 2.88 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.48 (4 pts) | 2.30 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.18 (4 pts) | 2.45 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 2.25 (4 pts) | 2.49 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.52 (4 pts) | 1.29 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 2.00 (4 pts) | 2.13 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.81 (4 pts) | 1.46 (4 pts) |

Timings measured on a loaded machine; to be re-run.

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
Run 2026-12-10T22:00:13 to 2026-12-10T22:53:46: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 4.6/6.1/5.9 at the start and 3.3/3.0/3.7 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 0b1879cace02. Timings provisional: measured on a loaded machine, to be re-run.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 0b1879c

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
| repetition L=3 d=3 dep1 p=0.01 | detectors | agree | 63 | 3.19 | 4.32 | 1.12 | 300,000 | 0.0741 | 6.8e-04 | 4.2e-03 |
| repetition L=3 d=3 dep1 p=0.01 | measurements | agree | 63 | 1.82 | 4.32 | 0.49 | 300,000 | 0.0825 | 7.1e-04 | 4.5e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | detectors | agree | 63 | 2.99 | 4.32 | 1.48 | 300,000 | 0.0439 | 5.3e-04 | 3.3e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | measurements | agree | 63 | 2.90 | 4.32 | 2.38 | 300,000 | 0.0433 | 5.3e-04 | 3.3e-03 |
| rotated L=3 d=3 dep1 p=0.01 | detectors | agree | 375 | 3.08 | 4.69 | 0.80 | 300,000 | 0.1487 | 9.2e-04 | 6.1e-03 |
| rotated L=3 d=3 dep1 p=0.01 | measurements | agree | 627 | 3.24 | 4.80 | 1.16 | 300,000 | 0.6662 | 1.2e-03 | 8.2e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 375 | 3.73 | 4.69 | 1.09 | 300,000 | 0.0679 | 6.5e-04 | 4.3e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 627 | 3.52 | 4.80 | 0.93 | 300,000 | 0.6660 | 1.2e-03 | 8.2e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | detectors | agree | 777 | 2.68 | 4.84 | 0.73 | 300,000 | 0.1722 | 9.7e-04 | 6.6e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | measurements | agree | 1,323 | 3.57 | 4.95 | 0.97 | 300,000 | 0.6662 | 1.2e-03 | 8.4e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 777 | 2.88 | 4.84 | 0.91 | 300,000 | 0.0662 | 6.4e-04 | 4.4e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 1,323 | 3.22 | 4.95 | 1.15 | 300,000 | 0.6659 | 1.2e-03 | 8.4e-03 |
| repetition L=3 d=5 dep1 p=0.01 | detectors | agree | 81 | 2.63 | 4.37 | 0.95 | 100,000 | 0.0787 | 1.2e-03 | 7.6e-03 |
| repetition L=3 d=5 dep1 p=0.01 | measurements | agree | 81 | 2.16 | 4.37 | 0.91 | 100,000 | 0.0904 | 1.3e-03 | 8.1e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | detectors | agree | 81 | 2.84 | 4.37 | 1.36 | 100,000 | 0.0436 | 9.1e-04 | 5.8e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | measurements | agree | 81 | 2.86 | 4.37 | 1.48 | 100,000 | 0.0437 | 9.1e-04 | 5.8e-03 |
| rotated L=3 d=5 dep1 p=0.01 | detectors | agree | 425 | 3.08 | 4.72 | 0.90 | 100,000 | 0.1640 | 1.7e-03 | 1.1e-02 |
| rotated L=3 d=5 dep1 p=0.01 | measurements | agree | 693 | 2.83 | 4.82 | 0.88 | 100,000 | 0.7993 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 425 | 3.87 | 4.72 | 1.07 | 100,000 | 0.0680 | 1.1e-03 | 7.5e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 693 | 3.03 | 4.82 | 0.91 | 100,000 | 0.7997 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | detectors | agree | 851 | 3.57 | 4.86 | 0.94 | 100,000 | 0.1895 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | measurements | agree | 1,421 | 3.23 | 4.96 | 1.12 | 100,000 | 0.7994 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 851 | 3.16 | 4.86 | 0.93 | 100,000 | 0.0670 | 1.1e-03 | 7.6e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 1,421 | 3.10 | 4.96 | 0.87 | 100,000 | 0.8000 | 1.8e-03 | 1.2e-02 |
| repetition L=3 d=7 dep1 p=0.01 | detectors | agree | 99 | 2.36 | 4.41 | 0.98 | 100,000 | 0.0810 | 1.2e-03 | 7.8e-03 |
| repetition L=3 d=7 dep1 p=0.01 | measurements | agree | 99 | 2.21 | 4.41 | 0.89 | 100,000 | 0.0940 | 1.3e-03 | 8.3e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | detectors | agree | 99 | 3.25 | 4.41 | 1.37 | 100,000 | 0.0436 | 9.1e-04 | 5.8e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | measurements | agree | 99 | 2.89 | 4.41 | 1.40 | 100,000 | 0.0437 | 9.1e-04 | 5.8e-03 |
| rotated L=3 d=7 dep1 p=0.01 | detectors | agree | 475 | 3.06 | 4.74 | 0.91 | 100,000 | 0.1704 | 1.7e-03 | 1.1e-02 |
| rotated L=3 d=7 dep1 p=0.01 | measurements | agree | 759 | 2.77 | 4.84 | 0.92 | 100,000 | 0.8573 | 1.6e-03 | 1.1e-02 |
| rotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 475 | 4.00 | 4.74 | 1.09 | 100,000 | 0.0682 | 1.1e-03 | 7.6e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 759 | 2.64 | 4.84 | 0.98 | 100,000 | 0.8568 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | detectors | agree | 925 | 3.37 | 4.88 | 0.96 | 100,000 | 0.1983 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | measurements | agree | 1,519 | 3.34 | 4.97 | 1.19 | 100,000 | 0.8565 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 925 | 3.05 | 4.88 | 0.93 | 100,000 | 0.0672 | 1.1e-03 | 7.7e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 1,519 | 2.90 | 4.97 | 0.83 | 100,000 | 0.8564 | 1.6e-03 | 1.1e-02 |
| rotated L=5 d=3 dep1 p=0.01 | detectors | agree | 7,623 | 4.26 | 5.28 | 1.06 | 100,000 | 0.2099 | 1.8e-03 | 1.3e-02 |
| rotated L=5 d=3 dep1 p=0.01 | measurements | agree | 10,875 | 3.85 | 5.34 | 1.10 | 100,000 | 0.6658 | 2.1e-03 | 1.5e-02 |
| rotated L=5 d=5 biased(10) p=0.01 | detectors | agree | 7,865 | 3.86 | 5.28 | 1.13 | 100,000 | 0.0710 | 1.1e-03 | 8.3e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | measurements | agree | 11,165 | 3.93 | 5.35 | 1.25 | 100,000 | 0.7991 | 1.8e-03 | 1.3e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | detectors | agree | 21,507 | 4.81 | 5.46 | 1.05 | 100,000 | 0.2323 | 1.9e-03 | 1.4e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | measurements | agree | 30,607 | 3.69 | 5.53 | 1.04 | 100,000 | 0.8561 | 1.6e-03 | 1.2e-02 |
| repetition L=5 d=3 biased(10) p=0.01 | detectors | agree | 375 | 3.27 | 4.69 | 1.06 | 100,000 | 0.0466 | 9.4e-04 | 6.3e-03 |
| repetition L=5 d=3 biased(10) p=0.01 | measurements | agree | 375 | 2.15 | 4.69 | 0.70 | 100,000 | 0.0483 | 9.6e-04 | 6.4e-03 |
| rotated L=3 d=257 dep1 p=0.01 | detectors | agree | 325 | 3.45 | 4.67 | 1.01 | 100,000 | 0.1900 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=257 dep1 p=0.01 | measurements | agree | 561 | 2.51 | 4.78 | 1.10 | 100,000 | 0.9960 | 2.8e-04 | 1.9e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | detectors | agree | 325 | 3.77 | 4.67 | 0.96 | 100,000 | 0.0686 | 1.1e-03 | 7.5e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | measurements | agree | 561 | 2.05 | 4.78 | 0.78 | 100,000 | 0.9960 | 2.8e-04 | 1.9e-03 |
| rotated L=3 d=1031 dep1 p=0.01 | detectors | agree | 325 | 4.06 | 4.67 | 1.10 | 100,000 | 0.1903 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=1031 dep1 p=0.01 | measurements | agree | 561 | 3.20 | 4.78 | 1.24 | 100,000 | 0.9990 | 1.4e-04 | 9.6e-04 |
| rotated L=3 d=1031 biased(10) p=0.01 | detectors | agree | 325 | 3.77 | 4.67 | 0.96 | 100,000 | 0.0686 | 1.1e-03 | 7.5e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | measurements | agree | 561 | 2.62 | 4.78 | 0.97 | 100,000 | 0.9989 | 1.5e-04 | 9.8e-04 |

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
| rotated L=3 d=3 none | agree | 273 | 2.11 | 4.63 | 20,000 |
| rotated L=3 d=65537 none | agree | 231 | 1.73 | 4.59 | 20,000 |
| rotated L=3 d=1000003 none | agree | 231 | 0.00 | 4.59 | 20,000 |
| rotated L=3 d=2147483629 none | agree | 231 | 0.00 | 4.59 | 20,000 |
| repetition L=3 d=65537 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=65537 none | agree | 496 | 1.41 | 4.75 | 20,000 |
| repetition L=3 d=1000003 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=1000003 none | agree | 496 | 0.00 | 4.75 | 20,000 |
| repetition L=3 d=2147483629 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=2147483629 none | agree | 496 | 0.00 | 4.75 | 20,000 |
| rotated L=7 d=65537 none | agree | 23,653 | 1.41 | 5.48 | 20,000 |
| rotated L=7 d=1000003 none | agree | 23,653 | 1.41 | 5.48 | 20,000 |
| rotated L=7 d=2147483629 none | agree | 23,653 | 0.00 | 5.48 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against L (d = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 568 us (560 us - 4.99 ms) | 270 us (265 us - 8.34 ms) | 0.475 |
| rotated L=5 d=3 dep1 p=0.001 | 5.9 ms (1.64 ms - 8.92 ms) | 1.09 ms (1.05 ms - 5.1 ms) | 0.184 |
| rotated L=7 d=3 dep1 p=0.001 | 12.5 ms (11.9 ms - 18.3 ms) | 7.31 ms (3.4 ms - 7.87 ms) | 0.585 |
| rotated L=9 d=3 dep1 p=0.001 | 29.7 ms (16.7 ms - 232 ms) | 13.8 ms (7.83 ms - 71.2 ms) | 0.463 |
| rotated L=11 d=3 dep1 p=0.001 | 40.2 ms (36.3 ms - 319 ms) | 49.3 ms (20 ms - 138 ms) | 1.23 |
| rotated L=13 d=3 dep1 p=0.001 | 153 ms (84.1 ms - 274 ms) | 74.2 ms (30.4 ms - 106 ms) | 0.484 |
| repetition L=3 d=3 dep1 p=0.001 | 238 us (226 us - 262 us) | 95.9 us (93.9 us - 109 us) | 0.403 |
| repetition L=5 d=3 dep1 p=0.001 | 442 us (439 us - 4.56 ms) | 189 us (177 us - 4.7 ms) | 0.428 |
| repetition L=9 d=3 dep1 p=0.001 | 1.04 ms (1.04 ms - 1.3 ms) | 473 us (460 us - 486 us) | 0.454 |
| repetition L=13 d=3 dep1 p=0.001 | 1.84 ms (1.81 ms - 9.51 ms) | 911 us (898 us - 932 us) | 0.496 |
| repetition L=17 d=3 dep1 p=0.001 | 6.87 ms (2.86 ms - 6.94 ms) | 1.78 ms (1.66 ms - 5.7 ms) | 0.259 |
| repetition L=25 d=3 dep1 p=0.001 | 13.6 ms (9.87 ms - 148 ms) | 8.15 ms (7.84 ms - 10.7 ms) | 0.601 |
| unrotated L=3 d=3 dep1 p=0.001 | 728 us (697 us - 1.24 ms) | 420 us (384 us - 458 us) | 0.577 |
| unrotated L=5 d=3 dep1 p=0.001 | 10.5 ms (2.56 ms - 10.7 ms) | 6 ms (2.03 ms - 6.24 ms) | 0.57 |
| unrotated L=7 d=3 dep1 p=0.001 | 12.7 ms (11.1 ms - 152 ms) | 14.2 ms (10.2 ms - 66.7 ms) | 1.12 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 378 us (356 us - 496 us) | 6.58 ms (2.41 ms - 10.6 ms) | 17.4 |
| rotated L=5 d=3 dep1 p=0.001 | 3.46 ms (1.33 ms - 5.62 ms) | 34.5 ms (31.1 ms - 36.8 ms) | 9.97 |
| rotated L=7 d=3 dep1 p=0.001 | 16.9 ms (12.8 ms - 20.9 ms) | 74.5 ms (52 ms - 122 ms) | 4.42 |
| rotated L=9 d=3 dep1 p=0.001 | 50.4 ms (48.9 ms - 224 ms) | 225 ms (200 ms - 398 ms) | 4.46 |
| rotated L=11 d=3 dep1 p=0.001 | 150 ms (130 ms - 156 ms) | 1.29 s (1.04 s - 1.64 s) | 8.62 |
| rotated L=13 d=3 dep1 p=0.001 | 250 ms (212 ms - 292 ms) | 1.98 s (1.89 s - 2.09 s) | 7.9 |
| repetition L=3 d=3 dep1 p=0.001 | 132 us (122 us - 184 us) | 473 us (447 us - 4.62 ms) | 3.57 |
| repetition L=5 d=3 dep1 p=0.001 | 265 us (261 us - 303 us) | 1.39 ms (1.34 ms - 1.45 ms) | 5.24 |
| repetition L=9 d=3 dep1 p=0.001 | 491 us (478 us - 528 us) | 9.02 ms (8.99 ms - 13.1 ms) | 18.4 |
| repetition L=13 d=3 dep1 p=0.001 | 920 us (888 us - 4.94 ms) | 11.6 ms (11.4 ms - 22 ms) | 12.6 |
| repetition L=17 d=3 dep1 p=0.001 | 1.68 ms (1.62 ms - 5.72 ms) | 46.1 ms (43.7 ms - 47.6 ms) | 27.5 |
| repetition L=25 d=3 dep1 p=0.001 | 30.2 ms (25.8 ms - 42.1 ms) | 160 ms (156 ms - 209 ms) | 5.32 |
| unrotated L=3 d=3 dep1 p=0.001 | 558 us (513 us - 4.61 ms) | 8.03 ms (7.68 ms - 12.1 ms) | 14.4 |
| unrotated L=5 d=3 dep1 p=0.001 | 10.5 ms (2.55 ms - 10.6 ms) | 59.1 ms (53.2 ms - 62.9 ms) | 5.64 |
| unrotated L=7 d=3 dep1 p=0.001 | 43.7 ms (39.2 ms - 44.6 ms) | 266 ms (263 ms - 271 ms) | 6.1 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.76 ms (2.54 ms - 8.52 ms) | 23.5 ms (17.1 ms - 27 ms) | 3.49 |
| rotated L=5 d=3 dep1 p=0.001 | 21.4 ms (14.2 ms - 33.4 ms) | 96.4 ms (92.5 ms - 122 ms) | 4.5 |
| rotated L=7 d=3 dep1 p=0.001 | 79.2 ms (66.9 ms - 103 ms) | 288 ms (173 ms - 318 ms) | 3.63 |
| rotated L=9 d=3 dep1 p=0.001 | 138 ms (123 ms - 303 ms) | 560 ms (480 ms - 860 ms) | 4.06 |
| rotated L=11 d=3 dep1 p=0.001 | 296 ms (249 ms - 345 ms) | 1.86 s (1.81 s - 1.94 s) | 6.28 |
| rotated L=13 d=3 dep1 p=0.001 | 540 ms (322 ms - 715 ms) | 3.33 s (2.26 s - 3.85 s) | 6.17 |
| repetition L=3 d=3 dep1 p=0.001 | 1.04 ms (958 us - 5.85 ms) | 1.52 ms (1.43 ms - 5.53 ms) | 1.45 |
| repetition L=5 d=3 dep1 p=0.001 | 1.83 ms (1.81 ms - 1.91 ms) | 4.28 ms (4.22 ms - 11.2 ms) | 2.34 |
| repetition L=9 d=3 dep1 p=0.001 | 4.57 ms (4.53 ms - 4.68 ms) | 30.7 ms (25 ms - 34.6 ms) | 6.71 |
| repetition L=13 d=3 dep1 p=0.001 | 17.2 ms (14.8 ms - 21.1 ms) | 55.9 ms (32 ms - 69.9 ms) | 3.25 |
| repetition L=17 d=3 dep1 p=0.001 | 31.7 ms (28.2 ms - 32.6 ms) | 123 ms (121 ms - 125 ms) | 3.89 |
| repetition L=25 d=3 dep1 p=0.001 | 51.7 ms (34.6 ms - 70.3 ms) | 404 ms (381 ms - 599 ms) | 7.8 |
| unrotated L=3 d=3 dep1 p=0.001 | 7.45 ms (3.23 ms - 9.63 ms) | 23.7 ms (21.6 ms - 23.8 ms) | 3.18 |
| unrotated L=5 d=3 dep1 p=0.001 | 30.8 ms (26.7 ms - 33.9 ms) | 142 ms (73.5 ms - 202 ms) | 4.59 |
| unrotated L=7 d=3 dep1 p=0.001 | 97.7 ms (48.9 ms - 102 ms) | 580 ms (517 ms - 632 ms) | 5.94 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 460 ns (431 ns - 474 ns) | 27.1 us (20.5 us - 31 us) | 58.8 |
| rotated L=5 d=3 dep1 p=0.001 | 2.38 us (2.26 us - 2.77 us) | 122 us (111 us - 131 us) | 51.5 |
| rotated L=7 d=3 dep1 p=0.001 | 10.2 us (8.96 us - 11.6 us) | 341 us (238 us - 367 us) | 33.3 |
| rotated L=9 d=3 dep1 p=0.001 | 15.2 us (12.1 us - 16.4 us) | 669 us (575 us - 781 us) | 44.1 |
| rotated L=11 d=3 dep1 p=0.001 | 37.4 us (35.9 us - 46.3 us) | 1.96 ms (1.77 ms - 2.17 ms) | 52.3 |
| rotated L=13 d=3 dep1 p=0.001 | 62.9 us (52.1 us - 73.9 us) | 2.47 ms (1.96 ms - 2.79 ms) | 39.3 |
| repetition L=3 d=3 dep1 p=0.001 | 71.3 ns (66.5 ns - 74.5 ns) | 2.7 us (2.62 us - 3.14 us) | 37.8 |
| repetition L=5 d=3 dep1 p=0.001 | 190 ns (96.2 ns - 207 ns) | 10.7 us (10.1 us - 11.3 us) | 56.3 |
| repetition L=9 d=3 dep1 p=0.001 | 511 ns (461 ns - 555 ns) | 22.8 us (18.5 us - 37.8 us) | 44.7 |
| repetition L=13 d=3 dep1 p=0.001 | 1.53 us (1.47 us - 1.55 us) | 58.9 us (54.6 us - 61.7 us) | 38.4 |
| repetition L=17 d=3 dep1 p=0.001 | 2.92 us (2.74 us - 2.95 us) | 153 us (144 us - 185 us) | 52.3 |
| repetition L=25 d=3 dep1 p=0.001 | 8.67 us (6.77 us - 8.83 us) | 457 us (436 us - 492 us) | 52.7 |
| unrotated L=3 d=3 dep1 p=0.001 | 799 ns (760 ns - 932 ns) | 36.1 us (30.2 us - 37.2 us) | 45.2 |
| unrotated L=5 d=3 dep1 p=0.001 | 4.1 us (3.69 us - 4.59 us) | 191 us (188 us - 196 us) | 46.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 15.1 us (12.6 us - 15.2 us) | 682 us (625 us - 803 us) | 45.2 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 499 ns (462 ns - 568 ns) | 22.9 us (20.9 us - 28.1 us) | 45.8 |
| rotated L=5 d=3 dep1 p=0.001 | 3.32 us (2.67 us - 3.57 us) | 124 us (113 us - 150 us) | 37.4 |
| rotated L=7 d=3 dep1 p=0.001 | 6.23 us (5.5 us - 8.56 us) | 337 us (288 us - 451 us) | 54.1 |
| rotated L=9 d=3 dep1 p=0.001 | 18.1 us (14.1 us - 18.6 us) | 705 us (642 us - 804 us) | 38.9 |
| rotated L=11 d=3 dep1 p=0.001 | 36.7 us (28.1 us - 40 us) | 1.35 ms (1.23 ms - 1.46 ms) | 36.8 |
| rotated L=13 d=3 dep1 p=0.001 | 65.7 us (54.5 us - 72.3 us) | 3.3 ms (3.14 ms - 3.6 ms) | 50.2 |
| repetition L=3 d=3 dep1 p=0.001 | 77.2 ns (50.9 ns - 103 ns) | 2.6 us (2.46 us - 2.66 us) | 33.7 |
| repetition L=5 d=3 dep1 p=0.001 | 151 ns (117 ns - 197 ns) | 9.55 us (8.56 us - 10.9 us) | 63.4 |
| repetition L=9 d=3 dep1 p=0.001 | 619 ns (579 ns - 639 ns) | 25 us (22.3 us - 38.6 us) | 40.5 |
| repetition L=13 d=3 dep1 p=0.001 | 1.47 us (1.17 us - 1.75 us) | 76.1 us (71 us - 78.6 us) | 51.7 |
| repetition L=17 d=3 dep1 p=0.001 | 3.1 us (3.05 us - 3.21 us) | 178 us (168 us - 195 us) | 57.6 |
| repetition L=25 d=3 dep1 p=0.001 | 10.8 us (10.3 us - 12.2 us) | 381 us (337 us - 440 us) | 35.3 |
| unrotated L=3 d=3 dep1 p=0.001 | 841 ns (714 ns - 945 ns) | 38.5 us (36 us - 45.4 us) | 45.8 |
| unrotated L=5 d=3 dep1 p=0.001 | 3.93 us (3.79 us - 4.71 us) | 187 us (186 us - 203 us) | 47.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 14.8 us (14.2 us - 16.8 us) | 661 us (584 us - 692 us) | 44.6 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.04 ms (2.04 ms - 10.1 ms) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 23.9 ms (15.8 ms - 30.9 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 20.6 ms (20.4 ms - 44 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 45 ms (43.5 ms - 88.6 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 182 ms (85.6 ms - 193 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 237 ms (158 ms - 325 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 875 us (810 us - 4.91 ms) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 1.69 ms (1.64 ms - 5.72 ms) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 3.99 ms (3.97 ms - 4.09 ms) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 7.68 ms (7.6 ms - 15.8 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 26.9 ms (21.5 ms - 33.9 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 79.1 ms (68 ms - 107 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 5.99 ms (4.49 ms - 8.48 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 25 ms (16.3 ms - 29.9 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 75.1 ms (74.9 ms - 75.9 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 325 us (299 us - 365 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 996 us (980 us - 9.38 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 2.64 ms (2.6 ms - 6.71 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 17.9 ms (6.88 ms - 19.5 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 22.7 ms (14.6 ms - 24.9 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 18.4 ms (18 ms - 39.5 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 200 us (183 us - 4.26 ms) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 218 us (203 us - 240 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 327 us (305 us - 377 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 492 us (470 us - 10.6 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 800 us (736 us - 12.8 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.33 ms (1.32 ms - 5.38 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 514 us (432 us - 1.74 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.65 ms - 9.77 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 8.95 ms (6.94 ms - 12.8 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 58.1 ns (51.7 ns - 69.5 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 388 ns (356 ns - 432 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 654 ns (636 ns - 798 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 1.46 us (1.41 us - 1.59 us) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 2.16 us (1.82 us - 3.65 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 4.36 us (3.93 us - 4.52 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 18.5 ns (17.1 ns - 21.6 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 38.7 ns (35.1 ns - 40.5 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 90.7 ns (75.6 ns - 154 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 196 ns (159 ns - 230 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 497 ns (442 ns - 540 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.31 us (1.23 us - 1.42 us) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 104 ns (101 ns - 116 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 481 ns (471 ns - 510 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 1.32 us (1.26 us - 1.36 us) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 5.9 ms (1.64 ms - 8.92 ms) | 1.09 ms (1.05 ms - 5.1 ms) | 0.184 |
| rotated L=5 d=5 dep1 p=0.001 | 5.86 ms (1.71 ms - 6.91 ms) | 1.11 ms (1.08 ms - 5.11 ms) | 0.189 |
| rotated L=5 d=7 dep1 p=0.001 | 1.8 ms (1.8 ms - 5.75 ms) | 1.1 ms (1.09 ms - 5.15 ms) | 0.61 |
| rotated L=5 d=11 dep1 p=0.001 | 1.83 ms (1.65 ms - 9.89 ms) | 1.19 ms (1.09 ms - 9.13 ms) | 0.651 |
| rotated L=5 d=13 dep1 p=0.001 | 1.81 ms (1.79 ms - 9.79 ms) | 1.14 ms (1.1 ms - 5.13 ms) | 0.63 |
| rotated L=5 d=31 dep1 p=0.001 | 2.21 ms (1.68 ms - 5.85 ms) | 1.2 ms (1.15 ms - 1.27 ms) | 0.543 |
| rotated L=5 d=127 dep1 p=0.001 | 1.81 ms (1.69 ms - 1.88 ms) | 2.5 ms (2.47 ms - 2.63 ms) | 1.38 |
| rotated L=5 d=257 dep1 p=0.001 | 1.8 ms (1.67 ms - 1.91 ms) | 8.62 ms (8.41 ms - 9.01 ms) | 4.78 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.78 ms (1.66 ms - 1.91 ms) | 300 ms (184 ms - 338 ms) | 169 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.77 ms (1.65 ms - 1.84 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.75 ms (1.62 ms - 1.81 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.74 ms (1.63 ms - 1.87 ms) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 3.46 ms (1.33 ms - 5.62 ms) | 34.5 ms (31.1 ms - 36.8 ms) | 9.97 |
| rotated L=5 d=5 dep1 p=0.001 | 1.33 ms (1.27 ms - 6.06 ms) | 31.4 ms (27.3 ms - 34.4 ms) | 23.6 |
| rotated L=5 d=7 dep1 p=0.001 | 1.32 ms (1.28 ms - 5.36 ms) | 32.2 ms (31.7 ms - 36.9 ms) | 24.4 |
| rotated L=5 d=11 dep1 p=0.001 | 1.32 ms (1.26 ms - 1.59 ms) | 40.9 ms (30.8 ms - 51.4 ms) | 31.1 |
| rotated L=5 d=13 dep1 p=0.001 | 1.33 ms (1.26 ms - 3.97 ms) | 16 ms (16 ms - 16.1 ms) | 12.1 |
| rotated L=5 d=31 dep1 p=0.001 | 1.28 ms (1.23 ms - 5.32 ms) | 22.4 ms (18.3 ms - 40.6 ms) | 17.4 |
| rotated L=5 d=127 dep1 p=0.001 | 1.35 ms (1.28 ms - 5.41 ms) | 21.2 ms (21.1 ms - 21.5 ms) | 15.8 |
| rotated L=5 d=257 dep1 p=0.001 | 1.33 ms (1.29 ms - 3.17 ms) | 39 ms (19.9 ms - 49.2 ms) | 29.3 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.33 ms (1.29 ms - 5.29 ms) | 48.7 ms (46 ms - 60.6 ms) | 36.6 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.32 ms (1.29 ms - 1.4 ms) | 24.1 ms (23.9 ms - 24.6 ms) | 18.2 |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.32 ms (1.3 ms - 1.4 ms) | 45.1 ms (32.2 ms - 68.1 ms) | 34.1 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.37 ms (1.33 ms - 1.42 ms) | 53.5 ms (53.3 ms - 60.9 ms) | 39.1 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 21.4 ms (14.2 ms - 33.4 ms) | 96.4 ms (92.5 ms - 122 ms) | 4.5 |
| rotated L=5 d=5 dep1 p=0.001 | 17.2 ms (17.2 ms - 21.5 ms) | 83.2 ms (80.6 ms - 84.5 ms) | 4.84 |
| rotated L=5 d=7 dep1 p=0.001 | 17.1 ms (17.1 ms - 21 ms) | 61.2 ms (41.2 ms - 116 ms) | 3.57 |
| rotated L=5 d=11 dep1 p=0.001 | 17.3 ms (15.4 ms - 21.3 ms) | 107 ms (86.7 ms - 125 ms) | 6.22 |
| rotated L=5 d=13 dep1 p=0.001 | 18.8 ms (16.8 ms - 22.3 ms) | 59.1 ms (43.3 ms - 84.1 ms) | 3.15 |
| rotated L=5 d=31 dep1 p=0.001 | 9.2 ms (8.97 ms - 14.4 ms) | 105 ms (65.4 ms - 110 ms) | 11.5 |
| rotated L=5 d=127 dep1 p=0.001 | 9.14 ms (9.06 ms - 9.24 ms) | 263 ms (233 ms - 409 ms) | 28.7 |
| rotated L=5 d=257 dep1 p=0.001 | 20.5 ms (17.3 ms - 23.2 ms) | 1.19 s (1.14 s - 1.32 s) | 58.1 |
| rotated L=5 d=1031 dep1 p=0.001 | 9.54 ms (9.16 ms - 13.2 ms) | 18.8 s (17.1 s - 28.5 s) | 1.97e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 9.16 ms (9.14 ms - 9.3 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.15 ms (9.03 ms - 9.21 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.21 ms (9.07 ms - 17.2 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 2.38 us (2.26 us - 2.77 us) | 122 us (111 us - 131 us) | 51.5 |
| rotated L=5 d=5 dep1 p=0.001 | 2.14 us (2.14 us - 2.2 us) | 94.9 us (88.5 us - 98.2 us) | 44.3 |
| rotated L=5 d=7 dep1 p=0.001 | 2.14 us (1.87 us - 2.23 us) | 101 us (99.2 us - 109 us) | 47.3 |
| rotated L=5 d=11 dep1 p=0.001 | 2.14 us (2.07 us - 2.15 us) | 124 us (112 us - 143 us) | 58.1 |
| rotated L=5 d=13 dep1 p=0.001 | 1.63 us (1.37 us - 1.83 us) | 81.8 us (70.6 us - 87.1 us) | 50.2 |
| rotated L=5 d=31 dep1 p=0.001 | 1.44 us (1.32 us - 1.54 us) | 88.1 us (70.4 us - 98.9 us) | 61.4 |
| rotated L=5 d=127 dep1 p=0.001 | 1.21 us (1.13 us - 1.61 us) | 145 us (127 us - 237 us) | 120 |
| rotated L=5 d=257 dep1 p=0.001 | 1.8 us (1.63 us - 2.36 us) | 275 us (239 us - 415 us) | 152 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.35 us (1.26 us - 1.5 us) | 3.01 ms (2.79 ms - 4.41 ms) | 2.23e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.06 us (1.04 us - 1.24 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.07 us (1.05 us - 1.23 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.06 us (1.05 us - 1.07 us) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 3.32 us (2.67 us - 3.57 us) | 124 us (113 us - 150 us) | 37.4 |
| rotated L=5 d=5 dep1 p=0.001 | 2.46 us (2.42 us - 2.59 us) | 105 us (96.9 us - 109 us) | 42.5 |
| rotated L=5 d=7 dep1 p=0.001 | 2.3 us (2.28 us - 2.41 us) | 106 us (98.8 us - 116 us) | 46.1 |
| rotated L=5 d=11 dep1 p=0.001 | 2.31 us (2.27 us - 2.32 us) | 119 us (94.2 us - 132 us) | 51.6 |
| rotated L=5 d=13 dep1 p=0.001 | 1.77 us (1.71 us - 2.13 us) | 74.8 us (67.6 us - 78.7 us) | 42.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.92 us (1.61 us - 2.25 us) | 76.5 us (69.8 us - 94.3 us) | 39.8 |
| rotated L=5 d=127 dep1 p=0.001 | 1.86 us (1.31 us - 2.02 us) | 80 us (62.2 us - 112 us) | 43 |
| rotated L=5 d=257 dep1 p=0.001 | 1.88 us (1.83 us - 2.05 us) | 257 us (244 us - 277 us) | 137 |
| rotated L=5 d=1031 dep1 p=0.001 | 2.54 us (1.36 us - 2.77 us) | 2.87 ms (2.72 ms - 3.01 ms) | 1.13e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.22 us (1.19 us - 1.49 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.31 us (1.2 us - 1.34 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.24 us (1.24 us - 1.28 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 23.9 ms (15.8 ms - 30.9 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 15.8 ms (11.7 ms - 21.2 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 15.8 ms (13.9 ms - 16.7 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 15.7 ms (13.5 ms - 18.1 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 7.69 ms (7.6 ms - 7.74 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 15.7 ms (13.5 ms - 15.8 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 16 ms (15.4 ms - 20.4 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 11.8 ms (8.06 ms - 16.2 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 15.9 ms (14.2 ms - 21 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 7.81 ms (7.77 ms - 7.87 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.77 ms (7.67 ms - 7.89 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 8.05 ms (7.94 ms - 8.58 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 996 us (980 us - 9.38 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 1.01 ms (984 us - 5.09 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 1.04 ms (1.01 ms - 3.43 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 1.02 ms (977 us - 8.27 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 1.51 ms (1.45 ms - 1.62 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 1.02 ms (994 us - 5.08 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 993 us (975 us - 1.04 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 1.07 ms (991 us - 3.79 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 3.7 ms (1.01 ms - 5.5 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 1.04 ms (977 us - 1.08 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.02 ms (989 us - 1.07 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.01 ms (990 us - 1.2 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 388 ns (356 ns - 432 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 284 ns (279 ns - 300 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 277 ns (274 ns - 304 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 275 ns (271 ns - 317 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 159 ns (137 ns - 237 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 237 ns (151 ns - 264 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 224 ns (147 ns - 271 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 312 ns (235 ns - 348 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 379 ns (291 ns - 426 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 307 ns (306 ns - 310 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 304 ns (299 ns - 318 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 309 ns (306 ns - 432 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 841 ns (827 ns - 957 ns) | 17.4 us (17.3 us - 20.5 us) | 20.7 |
| rotated L=5 d=257 none | 892 ns (876 ns - 908 ns) | 17.7 us (17.5 us - 17.9 us) | 19.8 |
| rotated L=5 d=65537 none | 881 ns (875 ns - 905 ns) | 17.5 us (17.3 us - 17.6 us) | 19.8 |
| rotated L=5 d=1000003 none | 903 ns (871 ns - 958 ns) | 36.6 us (34.3 us - 39.3 us) | 40.5 |
| rotated L=5 d=2147483629 none | 1.97 us (1.87 us - 2.03 us) | 37.9 us (37.2 us - 76.6 us) | 19.2 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 1.47 us (988 ns - 1.72 us) | 15.4 us (15.4 us - 15.6 us) | 10.5 |
| rotated L=5 d=257 none | 1.01 us (997 ns - 1.07 us) | 16.5 us (16.3 us - 16.9 us) | 16.4 |
| rotated L=5 d=65537 none | 1.03 us (1.02 us - 1.03 us) | 15.1 us (15.1 us - 15.6 us) | 14.6 |
| rotated L=5 d=1000003 none | 2.39 us (1.6 us - 2.78 us) | 30.4 us (29 us - 35.9 us) | 12.7 |
| rotated L=5 d=2147483629 none | 2.49 us (2.03 us - 4.38 us) | 46.9 us (45.3 us - 50 us) | 18.9 |


### First calls

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 811 us | 352 ms |
| rotated L=5 d=3 dep1 p=0.001 | 2.47 ms | 241 ms |
| rotated L=7 d=3 dep1 p=0.001 | 17.4 ms | 188 ms |
| rotated L=9 d=3 dep1 p=0.001 | 36.8 ms | 151 ms |
| rotated L=11 d=3 dep1 p=0.001 | 23.5 ms | 225 ms |
| rotated L=13 d=3 dep1 p=0.001 | 78.5 ms | 135 ms |
| repetition L=3 d=3 dep1 p=0.001 | 521 us | 194 ms |
| repetition L=5 d=3 dep1 p=0.001 | 666 us | 176 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.39 ms | 214 ms |
| repetition L=13 d=3 dep1 p=0.001 | 2.72 ms | 86.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 8.04 ms | 146 ms |
| repetition L=25 d=3 dep1 p=0.001 | 15 ms | 291 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 986 us | 183 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 13.7 ms | 198 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 17.3 ms | 204 ms |

**tableau_run**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 274 ms | 345 ms |
| rotated L=5 d=3 dep1 p=0.001 | 545 ms | 312 ms |
| rotated L=7 d=3 dep1 p=0.001 | 446 ms | 298 ms |
| rotated L=9 d=3 dep1 p=0.001 | 335 ms | 566 ms |
| rotated L=11 d=3 dep1 p=0.001 | 631 ms | 1.57 s |
| rotated L=13 d=3 dep1 p=0.001 | 712 ms | 2.45 s |
| repetition L=3 d=3 dep1 p=0.001 | 215 ms | 251 ms |
| repetition L=5 d=3 dep1 p=0.001 | 172 ms | 172 ms |
| repetition L=9 d=3 dep1 p=0.001 | 183 ms | 226 ms |
| repetition L=13 d=3 dep1 p=0.001 | 393 ms | 175 ms |
| repetition L=17 d=3 dep1 p=0.001 | 334 ms | 210 ms |
| repetition L=25 d=3 dep1 p=0.001 | 435 ms | 663 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 250 ms | 258 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 436 ms | 366 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 431 ms | 573 ms |

**frame_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 53.8 ms | 21.3 ms |
| rotated L=5 d=3 dep1 p=0.001 | 74.7 ms | 92.4 ms |
| rotated L=7 d=3 dep1 p=0.001 | 167 ms | 291 ms |
| rotated L=9 d=3 dep1 p=0.001 | 187 ms | 514 ms |
| rotated L=11 d=3 dep1 p=0.001 | 434 ms | 2.47 s |
| rotated L=13 d=3 dep1 p=0.001 | 777 ms | 3.7 s |
| repetition L=3 d=3 dep1 p=0.001 | 84.1 ms | 1.65 ms |
| repetition L=5 d=3 dep1 p=0.001 | 23.7 ms | 4.46 ms |
| repetition L=9 d=3 dep1 p=0.001 | 116 ms | 31 ms |
| repetition L=13 d=3 dep1 p=0.001 | 64.5 ms | 56.5 ms |
| repetition L=17 d=3 dep1 p=0.001 | 80.1 ms | 125 ms |
| repetition L=25 d=3 dep1 p=0.001 | 133 ms | 456 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 54.6 ms | 23.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 79.5 ms | 152 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 167 ms | 676 ms |

**frame_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.45 ms | 23.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 18 ms | 94.2 ms |
| rotated L=7 d=3 dep1 p=0.001 | 90.1 ms | 312 ms |
| rotated L=9 d=3 dep1 p=0.001 | 126 ms | 627 ms |
| rotated L=11 d=3 dep1 p=0.001 | 276 ms | 1.98 s |
| rotated L=13 d=3 dep1 p=0.001 | 495 ms | 2.6 s |
| repetition L=3 d=3 dep1 p=0.001 | 1.03 ms | 1.51 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.9 ms | 8.45 ms |
| repetition L=9 d=3 dep1 p=0.001 | 4.56 ms | 27.4 ms |
| repetition L=13 d=3 dep1 p=0.001 | 16.5 ms | 40.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 29.3 ms | 122 ms |
| repetition L=25 d=3 dep1 p=0.001 | 43.9 ms | 431 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3.22 ms | 23.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 29.6 ms | 149 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 102 ms | 631 ms |

**measure_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 7.23 ms | 11.5 ms |
| rotated L=5 d=3 dep1 p=0.001 | 19.4 ms | 72.3 ms |
| rotated L=7 d=3 dep1 p=0.001 | 57.4 ms | 263 ms |
| rotated L=9 d=3 dep1 p=0.001 | 125 ms | 507 ms |
| rotated L=11 d=3 dep1 p=0.001 | 317 ms | 2.06 s |
| rotated L=13 d=3 dep1 p=0.001 | 590 ms | 3.08 s |
| repetition L=3 d=3 dep1 p=0.001 | 8.01 ms | 1.63 ms |
| repetition L=5 d=3 dep1 p=0.001 | 4.8 ms | 8.4 ms |
| repetition L=9 d=3 dep1 p=0.001 | 11.2 ms | 32.2 ms |
| repetition L=13 d=3 dep1 p=0.001 | 22.3 ms | 61.9 ms |
| repetition L=17 d=3 dep1 p=0.001 | 34.7 ms | 127 ms |
| repetition L=25 d=3 dep1 p=0.001 | 99.7 ms | 442 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 238 ms | 15.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 32.4 ms | 144 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 102 ms | 575 ms |

**dem**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 16 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 34.4 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 45 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 90.1 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 183 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 195 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 10.5 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 16.1 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 10 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 28.3 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 40.8 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 92.3 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 17.4 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 20.2 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 89.4 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 11 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 26.3 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 13.4 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 24.9 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 21.8 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 45.3 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 9.59 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 11.7 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 6.63 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 20.6 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 23.9 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 16.1 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 12.9 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 15.8 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 22.3 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 35.1 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 61.8 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 91.3 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 171 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 297 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 657 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 34.5 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 38.8 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 39.1 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 47.4 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 57.9 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 88.8 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 40.5 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 75.6 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 171 us | not supported |

**build**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 2.81 ms | 183 ms |
| rotated L=5 d=7 dep1 p=0.001 | 2.51 ms | 202 ms |
| rotated L=5 d=11 dep1 p=0.001 | 8.47 ms | 238 ms |
| rotated L=5 d=13 dep1 p=0.001 | 6.67 ms | 142 ms |
| rotated L=5 d=31 dep1 p=0.001 | 5.79 ms | 127 ms |
| rotated L=5 d=127 dep1 p=0.001 | 2.55 ms | 91.5 ms |
| rotated L=5 d=257 dep1 p=0.001 | 2.64 ms | 249 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 2.45 ms | 622 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 2.53 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 2.59 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 6.69 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 417 ms | 263 ms |
| rotated L=5 d=7 dep1 p=0.001 | 423 ms | 322 ms |
| rotated L=5 d=11 dep1 p=0.001 | 463 ms | 270 ms |
| rotated L=5 d=13 dep1 p=0.001 | 453 ms | 164 ms |
| rotated L=5 d=31 dep1 p=0.001 | 272 ms | 185 ms |
| rotated L=5 d=127 dep1 p=0.001 | 308 ms | 244 ms |
| rotated L=5 d=257 dep1 p=0.001 | 251 ms | 167 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 245 ms | 266 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 227 ms | 158 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 194 ms | 294 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 250 ms | 184 ms |

**frame_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 97.4 ms | 84.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 63.9 ms | 95.3 ms |
| rotated L=5 d=11 dep1 p=0.001 | 70.4 ms | 90.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 66.9 ms | 85.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 67.7 ms | 87.4 ms |
| rotated L=5 d=127 dep1 p=0.001 | 53.7 ms | 335 ms |
| rotated L=5 d=257 dep1 p=0.001 | 60.1 ms | 1.25 s |
| rotated L=5 d=1031 dep1 p=0.001 | 46 ms | 19.1 s |
| rotated L=5 d=65537 dep1 p=0.001 | 31.5 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 30.7 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 31.1 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 17 ms | 80.5 ms |
| rotated L=5 d=7 dep1 p=0.001 | 17 ms | 82.6 ms |
| rotated L=5 d=11 dep1 p=0.001 | 17.1 ms | 89.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 18.3 ms | 43.9 ms |
| rotated L=5 d=31 dep1 p=0.001 | 9.03 ms | 57.3 ms |
| rotated L=5 d=127 dep1 p=0.001 | 9.06 ms | 411 ms |
| rotated L=5 d=257 dep1 p=0.001 | 18.9 ms | 1.05 s |
| rotated L=5 d=1031 dep1 p=0.001 | 9.27 ms | 19.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 13.1 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 8.96 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 13.2 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 11.6 ms | 81.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 21.4 ms | 85.2 ms |
| rotated L=5 d=11 dep1 p=0.001 | 11.4 ms | 85.5 ms |
| rotated L=5 d=13 dep1 p=0.001 | 11.6 ms | 84.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 11.5 ms | 80.2 ms |
| rotated L=5 d=127 dep1 p=0.001 | 12 ms | 419 ms |
| rotated L=5 d=257 dep1 p=0.001 | 30.9 ms | 813 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 11.6 ms | 13.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 11.6 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 12.1 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 12 ms | memory |

**dem**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 26.1 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 26.2 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 27.6 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 21.9 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 26.1 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 27.6 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 20.2 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 29.1 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 14.3 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 14.7 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 15.2 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 16.3 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 12.1 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 11.9 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 8.76 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 15.8 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 11.8 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 18.8 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 10.6 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 7.64 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.73 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.97 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 53.3 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 57.2 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 53.8 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 67 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 55.7 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 53.2 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 61.8 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 54.6 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 54 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 54.8 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 54.2 us | not supported |


### Tableau run in detail

Timings measured on a loaded machine; to be re-run.

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 137 us | 6.44 ms | 464 us |
| rotated L=3 d=65537 none | 33 | int64 | 129 us | 12 ms | 530 us |
| rotated L=3 d=1000003 none | 33 | int64 | 139 us | 14.7 ms | 498 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 147 us | 18.8 ms | 514 us |
| repetition L=3 d=65537 none | 9 | int64 | 33.9 us | 758 us | 204 us |
| unrotated L=3 d=65537 none | 49 | int64 | 234 us | 12.2 ms | 4.84 ms |
| repetition L=3 d=1000003 none | 9 | int64 | 20.1 us | 6.94 ms | 252 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 244 us | 21 ms | 773 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 28.8 us | 6.66 ms | 255 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 251 us | 36.6 ms | 795 us |
| rotated L=7 d=65537 none | 385 | int64 | 25.7 ms | 157 ms | 24.2 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 29.8 ms | 225 ms | 22.1 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 18.1 ms | 398 ms | 18.9 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 112 us | 10.4 ms | 4.54 ms |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.32 ms | 28.9 ms | 6.98 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 17.7 ms | 97.1 ms | 29.4 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 55.8 ms | 167 ms | 56.5 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 383 ms | 681 ms | 398 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 1.13 s | 1.06 s | 308 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 18.2 us | 427 us | 195 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 50.7 us | 1.31 ms | 328 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 241 us | 8.75 ms | 827 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 4.87 ms | 18.7 ms | 5.91 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.49 ms | 42.2 ms | 12.6 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 39.9 ms | 125 ms | 46 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 203 us | 7.78 ms | 4.75 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 7.82 ms | 54.2 ms | 12 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 60.5 ms | 236 ms | 49.1 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.32 ms | 30.1 ms | 6.8 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.33 ms | 27.8 ms | 11.6 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.33 ms | 31.3 ms | 7.01 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.31 ms | 29.8 ms | 2.56 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.32 ms | 29.3 ms | 6.62 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.27 ms | 20.1 ms | 2.72 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.4 ms | 18.4 ms | 2.69 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.36 ms | 51.7 ms | 2.68 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.5 ms | 23.6 ms | 2.66 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 5.69 ms | 34.3 ms | 2.58 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.52 ms | 51.9 ms | 2.66 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 3.49 (6 pts) | 3.99 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 4.51 (6 pts) | 3.94 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 3.01 (6 pts) | 3.37 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.35 (6 pts) | 3.15 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.27 (6 pts) | 3.26 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 2.42 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 3.17 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 2.79 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.93 (6 pts) | 1.97 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 2.18 (6 pts) | 2.70 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.98 (6 pts) | 2.64 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 2.24 (6 pts) | 2.32 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.33 (6 pts) | 2.36 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 2.09 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 0.91 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.99 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 3.53 (3 pts) | 4.24 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 5.20 (3 pts) | 4.11 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.02 (3 pts) | 3.75 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.45 (3 pts) | 3.45 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.36 (3 pts) | 3.33 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 2.97 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 3.29 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.00 (3 pts) | - |

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | -0.03 (12 pts) | 0.81 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | -0.01 (12 pts) | 0.03 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | -0.04 (12 pts) | 0.85 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | -0.04 (12 pts) | 0.46 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | -0.04 (12 pts) | 0.41 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | -0.04 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | -0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.01 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.04 (5 pts) | 0.04 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.04 (5 pts) | 0.06 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

Timings measured on a loaded machine; to be re-run.

![time against L](compare/results/quickqudits_L.png)

![time against q](compare/results/quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')
<!-- END suite:quickqudits -->
