# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at d = 2. QuickQudits handles
prime d, so it is compared at prime d up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

**The timing tables are provisional. They were measured on a shared machine and are to be re-run.**
The machine has 2 cores and is shared with other sessions. During this run it was quiet: the load
average stayed between 0.9 and 1.05, which is the run itself. Other jobs could still have started
at any time, and an earlier run under a load of 3 to 8 gave ratios that differ from these by a
factor of 2 or more at some steps. The correctness results do not depend on the load.

Every number below comes from one command, run from the repository root with the sdim
environment active:

```bash
export PYTHONPATH=$PWD:$PWD/shepherd/src
# Each other tool's Python (these paths are this machine's; see compare/README.md)
export COMPARE_PYTHON_STIM=/root/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/root/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/root/venv-qq/bin/python
nice -n 10 python benchmarks/compare/run.py --timeout 600   # every suite, full size
nice -n 10 python benchmarks/compare/run.py --quick         # smoke run of every step, about 6 minutes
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

Where each tool is ahead, at the sizes run here (all timings provisional):

- **stim (d = 2) is faster than sdim at every step except DEM sampling.** By step, sdim / stim
  over the 24 circuits of the speed sweep:
  - building the circuit: 3.1 to 12 times
  - building the DEM: 1.01 to 20 times. The gap closes as L grows: on the surface codes stim's
    DEM build grows as L^3.6 and sdim's as L^2.9 to L^3.1, and at rotated L = 21 the two are
    within 1%.
  - compiling the circuit sampler: 133 to 924 times
  - sampling the circuit: 1.4 to 10 times, against stim's faster output form
  - compiling the DEM sampler: 4.4 to 25 times
  - building the decoder: 8.4 to 25 times
  - decoding: 3.0 to 12.5 times. This times shepherd's decoder (PyMatching called once per shot
    through shepherd's wrapper) against stim's DEM decoded by PyMatching's `decode_batch`.

  sdim is ahead at one step. Sampling from the detector error model, sdim is 1.9 to 3.4 times
  faster in all 24 circuits, against stim's faster output form.
- **xtim (d = 2) is faster than sdim at every step it has**, in all 38 circuits of the speed
  sweep. By step, sdim / xtim:
  - building the circuit: 2.6 to 11 times
  - building the DEM: 2.6 to 15.5 times
  - compiling the circuit sampler: 1.8 to 8.0 times
  - sampling the circuit: 2.3 to 110 times
  - compiling the DEM sampler: 1.65 to 16.6 times
  - sampling the DEM: 2.2 to 16.7 times

  The circuit sampler gap grows with L: on the surface codes sdim's sampling time grows as about
  L^3.4 to L^3.55 and xtim's as about L^2.65 to L^2.8, and on the repetition code as L^2.2
  against L^1.0 to L^1.2. sdim's DEM build and DEM sampler set-up have the smaller exponents on
  the surface codes (L^2.8 to L^3.1 against xtim's L^3.1 to L^3.4), so those gaps narrow as L
  grows.

  xtim has no raw measurement sampler and no decoder of its own. It runs T gates on qubits only,
  and sdim runs them at odd prime d only, so no T-gate circuit runs in both.
- **sdim is faster than QuickQudits at every step except building the circuit at small d.**
  QuickQudits' time divided by sdim's (above 1, sdim is faster):
  - Building the circuit: QuickQudits is faster in 14 of the 15 cells of the L sweep at d = 3
    (0.41 to 0.89 times sdim's time) and at d = 5 to 31 (0.60 to 0.68 times). sdim is faster at
    rotated L = 11 (2.1 times) and from d = 127 on, because QuickQudits' build grows with d: 1.4
    times at d = 127, 80 times at d = 1031.
  - Running the tableau once: QuickQudits takes 3.5 to 14 times sdim's time at d = 3, and 12 to
    39 times at L = 5 for d = 5 to 2147483629.
  - Compiling the circuit sampler: 1.5 to 7.1 times at d = 3, 1125 times at d = 1031.
  - Sampling the circuit: QuickQudits is 42 to 77 times slower per shot at d = 3 (L = 3 to 25),
    and 2400 times slower at d = 1031.
  - Sampling without noise: QuickQudits is 16 to 21 times slower per shot at every d up to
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
| Load average | 0.9 to 1.05 in every suite (the run itself; the machine is shared with other sessions) |
| Duration of the full runs | sdim self-check 4.4 min, stim 27 min, xtim 11.5 min, QuickQudits 40.6 min; `--quick` for all four 5.4 min (every verdict agrees, no error or timeout) |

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

Every table below comes from one full run, `run.py --timeout 600`, of all four suites at commit
ea24424. That commit has the sdim and shepherd code of `test` at 3f80dee. Each suite's header names the commit, and its summary in
`compare/results/` records it as `sdim_commit`. The runner reads it from the checkout's HEAD and
sets `sdim_dirty` when `sdim/`, `shepherd/src` or `benchmarks/compare` (outside `results/`) have
uncommitted changes. It was false for every suite of this run.

The commits named in this section are on the branch where the harness was developed, not in the
history of `test`. The harness committed with this report differs from the one at ea24424 only
in the wording of the provisional note and in `compare/README.md`.

Earlier versions of this report used full runs at commits 6c36dc8, daa50a0, 63d124b and 0b1879c,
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

- **Timings are provisional.** All timings were taken on a shared 2-core machine. It was quiet
  during this run, but other sessions could start at any time. Most cells are tight (the median
  cell's maximum is within about 3% of its median), but about 6% of the timing cells have a
  maximum more than 1.5 times their median, and close ratios can flip. An earlier run under a load of 3 to 8 showed this: there
  sdim's DEM build beat stim's in 5 of 24 circuits and one xtim `dem_compile` cell, and here it
  wins none of them.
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
    hyperedges itself and calls PyMatching once per shot;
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

- **sdim's lead in DEM sampling.** sdim's DEM sampler is 1.9 to 3.4 times faster than stim's in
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
Run 2026-12-11T01:35:34 to 2026-12-11T01:39:58: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 0.9/0.9/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit ea244249bd38. Timings provisional: measured on a shared machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit ea24424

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
Run 2026-12-11T01:39:58 to 2026-12-11T02:06:59: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit ea244249bd38. Timings provisional: measured on a shared machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit ea24424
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


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's `decode_shots` (one PyMatching call per shot, then lifting) against `decode_batch` on bit-packed shots.

Provisional timings: measured on a shared machine; to be re-run.

Who is faster, by step:

- build: stim faster in 24 of 24 circuits (sdim / stim from 3.11 at rotated L=9 to 12 at rotated L=13).
- dem: stim faster in 24 of 24 circuits (sdim / stim from 1.01 at rotated L=21 to 19.7 at repetition L=3).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 133 at repetition L=3 to 924 at rotated L=21).
- frame_sample (stim in its faster output form): stim faster in 24 of 24 circuits (sdim / stim from 1.37 at repetition L=3 to 10.4 at unrotated L=17).
- dem_compile: stim faster in 24 of 24 circuits (sdim / stim from 4.42 at unrotated L=13 to 24.6 at repetition L=3).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.291 at unrotated L=5 to 0.528 at unrotated L=3); sdim faster at unrotated L=5 (3.44x), repetition L=101 (3.27x), repetition L=65 (3.22x), repetition L=5 (3.12x), repetition L=33 (3.08x), rotated L=5 (2.95x), repetition L=17 (2.89x), repetition L=9 (2.86x), unrotated L=13 (2.83x), rotated L=17 (2.79x), unrotated L=11 (2.78x), rotated L=15 (2.75x), unrotated L=15 (2.72x), rotated L=21 (2.7x), unrotated L=7 (2.59x), unrotated L=9 (2.56x), rotated L=11 (2.56x), unrotated L=17 (2.55x), rotated L=13 (2.55x), rotated L=9 (2.5x), rotated L=7 (2.45x), rotated L=3 (2.43x), repetition L=3 (2.13x), unrotated L=3 (1.9x).
- decoder_compile: stim faster in 24 of 24 circuits (sdim / stim from 8.35 at unrotated L=5 to 25 at repetition L=101).
- decode: stim faster in 24 of 24 circuits (sdim / stim from 3.01 at unrotated L=13 to 12.5 at repetition L=9).

#### build

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 549 us (511 us - 735 us) | 124 us (122 us - 130 us) | 4.42 | 13.7 us (13.6 us - 14 us) |
| rotated L=5 | 1.5 ms (1.45 ms - 1.58 ms) | 436 us (427 us - 879 us) | 3.45 | 46.8 us (46.1 us - 72.3 us) |
| rotated L=7 | 3.8 ms (3.59 ms - 3.97 ms) | 1.14 ms (1.11 ms - 1.3 ms) | 3.34 | 116 us (116 us - 117 us) |
| rotated L=9 | 7.43 ms (7.36 ms - 71.5 ms) | 2.39 ms (2.32 ms - 2.46 ms) | 3.11 | 244 us (243 us - 288 us) |
| rotated L=11 | 13.6 ms (12.9 ms - 78 ms) | 4.17 ms (4.14 ms - 4.28 ms) | 3.26 | 444 us (444 us - 447 us) |
| rotated L=13 | 86.3 ms (21.7 ms - 93 ms) | 7.18 ms (7.13 ms - 7.29 ms) | 12 | 724 us (723 us - 745 us) |
| rotated L=15 | 101 ms (36.9 ms - 111 ms) | 12.2 ms (11.7 ms - 12.4 ms) | 8.33 | 1.11 ms (1.1 ms - 1.24 ms) |
| rotated L=17 | 125 ms (122 ms - 196 ms) | 16 ms (15.9 ms - 31.8 ms) | 7.83 | 1.63 ms (1.61 ms - 1.65 ms) |
| rotated L=21 | 265 ms (256 ms - 354 ms) | 30.1 ms (29.9 ms - 30.2 ms) | 8.81 | 3.06 ms (3.04 ms - 3.07 ms) |
| unrotated L=3 | 678 us (620 us - 974 us) | 167 us (164 us - 206 us) | 4.06 | 17.8 us (17.5 us - 18.1 us) |
| unrotated L=5 | 2.22 ms (2.15 ms - 2.31 ms) | 694 us (674 us - 716 us) | 3.2 | 73.5 us (73.4 us - 74.2 us) |
| unrotated L=7 | 6.01 ms (5.97 ms - 70 ms) | 1.9 ms (1.88 ms - 1.97 ms) | 3.16 | 202 us (202 us - 203 us) |
| unrotated L=9 | 13.3 ms (13 ms - 93.5 ms) | 4.1 ms (4.06 ms - 4.19 ms) | 3.24 | 438 us (437 us - 439 us) |
| unrotated L=11 | 89.4 ms (26.3 ms - 94.2 ms) | 7.91 ms (7.84 ms - 7.93 ms) | 11.3 | 809 us (808 us - 868 us) |
| unrotated L=13 | 112 ms (44.5 ms - 119 ms) | 13.3 ms (13.2 ms - 13.5 ms) | 8.39 | 1.35 ms (1.35 ms - 1.41 ms) |
| unrotated L=15 | 213 ms (141 ms - 225 ms) | 20.7 ms (20.6 ms - 35.3 ms) | 10.3 | 2.1 ms (2.09 ms - 2.13 ms) |
| unrotated L=17 | 256 ms (243 ms - 263 ms) | 30.4 ms (30.3 ms - 30.4 ms) | 8.42 | 3.12 ms (3.09 ms - 3.13 ms) |
| repetition L=3 | 230 us (221 us - 275 us) | 49.2 us (49 us - 54.7 us) | 4.67 | 5.41 us (5.39 us - 5.68 us) |
| repetition L=5 | 420 us (409 us - 433 us) | 104 us (98 us - 141 us) | 4.04 | 10.3 us (10.2 us - 10.5 us) |
| repetition L=9 | 1.01 ms (997 us - 1.37 ms) | 289 us (255 us - 433 us) | 3.5 | 26.4 us (26.3 us - 26.9 us) |
| repetition L=17 | 2.8 ms (2.7 ms - 2.84 ms) | 767 us (755 us - 834 us) | 3.65 | 77.9 us (77.3 us - 78.2 us) |
| repetition L=33 | 8.95 ms (8.76 ms - 73 ms) | 2.7 ms (2.62 ms - 2.81 ms) | 3.32 | 260 us (258 us - 279 us) |
| repetition L=65 | 107 ms (101 ms - 111 ms) | 10.1 ms (10.1 ms - 24.8 ms) | 10.6 | 977 us (956 us - 986 us) |
| repetition L=101 | 239 ms (163 ms - 240 ms) | 25 ms (24.8 ms - 25.3 ms) | 9.55 | 2.74 ms (2.73 ms - 2.77 ms) |

#### dem

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 2.02 ms (1.85 ms - 2.08 ms) | 453 us (436 us - 471 us) | 4.46 | 739 us (733 us - 757 us) |
| rotated L=5 | 7.02 ms (6.87 ms - 7.19 ms) | 3.75 ms (3.75 ms - 3.78 ms) | 1.87 | 5.49 ms (5.47 ms - 5.56 ms) |
| rotated L=7 | 18.5 ms (18.3 ms - 19.2 ms) | 13.1 ms (13.1 ms - 13.1 ms) | 1.41 | 18 ms (18 ms - 18.1 ms) |
| rotated L=9 | 39.3 ms (39 ms - 40.1 ms) | 31.6 ms (31.4 ms - 31.8 ms) | 1.24 | 42.1 ms (42 ms - 44.6 ms) |
| rotated L=11 | 73.2 ms (72.7 ms - 74.5 ms) | 62.4 ms (60.9 ms - 67.5 ms) | 1.17 | 84.4 ms (82.9 ms - 85 ms) |
| rotated L=13 | 125 ms (124 ms - 126 ms) | 110 ms (110 ms - 111 ms) | 1.13 | 155 ms (151 ms - 165 ms) |
| rotated L=15 | 195 ms (194 ms - 202 ms) | 178 ms (176 ms - 180 ms) | 1.1 | 229 ms (229 ms - 230 ms) |
| rotated L=17 | 289 ms (288 ms - 296 ms) | 272 ms (267 ms - 275 ms) | 1.06 | 353 ms (352 ms - 357 ms) |
| rotated L=21 | 551 ms (549 ms - 563 ms) | 544 ms (543 ms - 554 ms) | 1.01 | 750 ms (727 ms - 765 ms) |
| unrotated L=3 | 2.66 ms (2.55 ms - 6.47 ms) | 914 us (905 us - 955 us) | 2.91 | 1.4 ms (1.39 ms - 1.47 ms) |
| unrotated L=5 | 11.5 ms (11.3 ms - 11.9 ms) | 7.47 ms (7.45 ms - 7.48 ms) | 1.54 | 10.3 ms (10.2 ms - 10.4 ms) |
| unrotated L=7 | 32.5 ms (32.2 ms - 32.7 ms) | 25.5 ms (25.5 ms - 25.6 ms) | 1.27 | 34.7 ms (34.7 ms - 34.9 ms) |
| unrotated L=9 | 75.6 ms (73 ms - 80 ms) | 63 ms (61.2 ms - 64.2 ms) | 1.2 | 83.5 ms (82.7 ms - 84 ms) |
| unrotated L=11 | 152 ms (150 ms - 154 ms) | 123 ms (123 ms - 123 ms) | 1.24 | 163 ms (161 ms - 166 ms) |
| unrotated L=13 | 240 ms (240 ms - 242 ms) | 215 ms (214 ms - 218 ms) | 1.11 | 289 ms (287 ms - 299 ms) |
| unrotated L=15 | 377 ms (375 ms - 385 ms) | 360 ms (358 ms - 363 ms) | 1.05 | 478 ms (475 ms - 485 ms) |
| unrotated L=17 | 559 ms (554 ms - 561 ms) | 534 ms (532 ms - 544 ms) | 1.05 | 750 ms (744 ms - 781 ms) |
| repetition L=3 | 837 us (798 us - 906 us) | 42.4 us (41.9 us - 45.9 us) | 19.7 | 48.8 us (47.1 us - 49.5 us) |
| repetition L=5 | 1.59 ms (1.56 ms - 1.67 ms) | 163 us (160 us - 201 us) | 9.75 | 176 us (173 us - 180 us) |
| repetition L=9 | 3.87 ms (3.84 ms - 3.93 ms) | 791 us (766 us - 836 us) | 4.9 | 808 us (798 us - 955 us) |
| repetition L=17 | 12.3 ms (12.3 ms - 12.3 ms) | 3.46 ms (3.45 ms - 3.47 ms) | 3.55 | 3.55 ms (3.52 ms - 3.69 ms) |
| repetition L=33 | 44.9 ms (44.4 ms - 45.2 ms) | 16.3 ms (16.2 ms - 16.4 ms) | 2.75 | 16.7 ms (16.6 ms - 16.7 ms) |
| repetition L=65 | 177 ms (176 ms - 178 ms) | 74.9 ms (74.8 ms - 75.9 ms) | 2.36 | 75.4 ms (75.2 ms - 75.6 ms) |
| repetition L=101 | 434 ms (434 ms - 438 ms) | 194 ms (193 ms - 195 ms) | 2.24 | 196 ms (196 ms - 196 ms) |

#### frame_compile

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 2.17 ms (2.03 ms - 2.21 ms) | 10.6 us (9.97 us - 13.4 us) | 204 |
| rotated L=5 | 7.54 ms (7.41 ms - 7.7 ms) | 19.1 us (19 us - 22.4 us) | 394 |
| rotated L=7 | 19.6 ms (19.4 ms - 19.8 ms) | 38 us (37.9 us - 40.5 us) | 515 |
| rotated L=9 | 41 ms (40.9 ms - 41.3 ms) | 69.9 us (69.2 us - 73.5 us) | 587 |
| rotated L=11 | 75.9 ms (75.3 ms - 76.1 ms) | 123 us (121 us - 131 us) | 617 |
| rotated L=13 | 127 ms (127 ms - 223 ms) | 197 us (194 us - 217 us) | 647 |
| rotated L=15 | 202 ms (198 ms - 305 ms) | 297 us (291 us - 314 us) | 681 |
| rotated L=17 | 300 ms (297 ms - 423 ms) | 427 us (426 us - 455 us) | 704 |
| rotated L=21 | 737 ms (596 ms - 739 ms) | 798 us (796 us - 827 us) | 924 |
| unrotated L=3 | 2.92 ms (2.84 ms - 2.99 ms) | 10.8 us (10.2 us - 14 us) | 271 |
| unrotated L=5 | 12.5 ms (12.4 ms - 12.9 ms) | 29.8 us (29 us - 33.3 us) | 419 |
| unrotated L=7 | 34.8 ms (34.4 ms - 116 ms) | 61.6 us (60.2 us - 64.9 us) | 565 |
| unrotated L=9 | 77.5 ms (77.1 ms - 77.6 ms) | 125 us (123 us - 135 us) | 621 |
| unrotated L=11 | 155 ms (153 ms - 290 ms) | 216 us (216 us - 253 us) | 719 |
| unrotated L=13 | 257 ms (256 ms - 368 ms) | 361 us (359 us - 368 us) | 713 |
| unrotated L=15 | 424 ms (421 ms - 544 ms) | 575 us (550 us - 604 us) | 736 |
| unrotated L=17 | 754 ms (623 ms - 791 ms) | 823 us (792 us - 890 us) | 916 |
| repetition L=3 | 971 us (915 us - 1.01 ms) | 7.32 us (6.82 us - 9.58 us) | 133 |
| repetition L=5 | 1.7 ms (1.67 ms - 1.72 ms) | 9.08 us (8.65 us - 14.2 us) | 187 |
| repetition L=9 | 4.08 ms (4.08 ms - 4.16 ms) | 15 us (14.3 us - 17.9 us) | 272 |
| repetition L=17 | 13.4 ms (13.2 ms - 13.8 ms) | 31.1 us (29.7 us - 33.8 us) | 430 |
| repetition L=33 | 48.4 ms (47.7 ms - 133 ms) | 86.8 us (85.5 us - 92 us) | 558 |
| repetition L=65 | 190 ms (188 ms - 287 ms) | 313 us (302 us - 339 us) | 605 |
| repetition L=101 | 588 ms (462 ms - 596 ms) | 714 us (704 us - 775 us) | 823 |

#### frame_sample

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 182 ns (179 ns - 186 ns) | 83.8 ns (83.6 ns - 84.6 ns) | 2.17 | 62.7 ns (62.6 ns - 65.7 ns) | 2.91 |
| rotated L=5 | 911 ns (908 ns - 923 ns) | 417 ns (417 ns - 418 ns) | 2.19 | 512 ns (503 ns - 519 ns) | 2.19 |
| rotated L=7 | 2.61 us (2.55 us - 2.77 us) | 889 ns (887 ns - 892 ns) | 2.94 | 2.62 us (2.61 us - 2.64 us) | 2.94 |
| rotated L=9 | 5.84 us (5.72 us - 5.9 us) | 1.9 us (1.89 us - 1.91 us) | 3.08 | 3.16 us (3.08 us - 3.93 us) | 3.08 |
| rotated L=11 | 11.4 us (11 us - 12.1 us) | 3.44 us (3.43 us - 3.45 us) | 3.32 | 4.52 us (4.5 us - 4.57 us) | 3.32 |
| rotated L=13 | 20.4 us (20.3 us - 21.9 us) | 5.7 us (5.68 us - 5.71 us) | 3.57 | 6.68 us (6.57 us - 6.86 us) | 3.57 |
| rotated L=15 | 35.7 us (35.2 us - 39.7 us) | 11.7 us (11.6 us - 11.7 us) | 3.06 | 9.57 us (9.52 us - 9.64 us) | 3.73 |
| rotated L=17 | 61.8 us (60.5 us - 67.4 us) | 16.9 us (16.8 us - 17 us) | 3.65 | 13.6 us (13.4 us - 14.5 us) | 4.55 |
| rotated L=21 | 238 us (235 us - 277 us) | 34 us (33.8 us - 34.1 us) | 6.99 | 25.5 us (25.4 us - 26 us) | 9.31 |
| unrotated L=3 | 281 ns (280 ns - 282 ns) | 118 ns (118 ns - 125 ns) | 2.37 | 94.8 ns (94.2 ns - 102 ns) | 2.96 |
| unrotated L=5 | 1.57 us (1.56 us - 1.58 us) | 744 ns (743 ns - 752 ns) | 2.12 | 1.53 us (1.53 us - 1.53 us) | 2.12 |
| unrotated L=7 | 4.82 us (4.74 us - 4.85 us) | 1.57 us (1.57 us - 1.59 us) | 3.06 | 3.9 us (3.74 us - 4.08 us) | 3.06 |
| unrotated L=9 | 12.1 us (11.6 us - 12.8 us) | 3.38 us (3.37 us - 3.4 us) | 3.57 | 4.03 us (3.98 us - 4.07 us) | 3.57 |
| unrotated L=11 | 24.5 us (24.2 us - 26.9 us) | 6.84 us (6.79 us - 6.91 us) | 3.58 | 7.57 us (7.56 us - 8.16 us) | 3.58 |
| unrotated L=13 | 51.1 us (50.4 us - 56.9 us) | 16.2 us (16.1 us - 16.5 us) | 3.16 | 11.9 us (11.3 us - 12.2 us) | 4.3 |
| unrotated L=15 | 92.4 us (91 us - 100 us) | 22.4 us (22.1 us - 22.7 us) | 4.13 | 17.6 us (17.4 us - 17.9 us) | 5.27 |
| unrotated L=17 | 259 us (241 us - 279 us) | 34.9 us (34.7 us - 36.5 us) | 7.42 | 25 us (24.9 us - 25.1 us) | 10.4 |
| repetition L=3 | 32.3 ns (32.2 ns - 34.1 ns) | 30.3 ns (30.1 ns - 30.4 ns) | 1.06 | 23.6 ns (23.5 ns - 24.3 ns) | 1.37 |
| repetition L=5 | 96.2 ns (96.1 ns - 99.2 ns) | 80.3 ns (80.2 ns - 81.5 ns) | 1.2 | 58.7 ns (58.5 ns - 61.1 ns) | 1.64 |
| repetition L=9 | 313 ns (313 ns - 314 ns) | 233 ns (232 ns - 235 ns) | 1.35 | 224 ns (223 ns - 225 ns) | 1.4 |
| repetition L=17 | 1.16 us (1.15 us - 1.17 us) | 730 ns (729 ns - 735 ns) | 1.59 | 2.21 us (2.21 us - 2.22 us) | 1.59 |
| repetition L=33 | 4.77 us (4.72 us - 4.78 us) | 2.73 us (2.7 us - 2.74 us) | 1.75 | 3.33 us (3.3 us - 3.4 us) | 1.75 |
| repetition L=65 | 22.6 us (21.3 us - 23.1 us) | 14 us (14 us - 14.1 us) | 1.61 | 11.1 us (11.1 us - 11.4 us) | 2.03 |
| repetition L=101 | 125 us (109 us - 126 us) | 36.8 us (36.8 us - 37 us) | 3.39 | 28.1 us (27.7 us - 28.2 us) | 4.44 |

#### dem_compile

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 335 us (312 us - 412 us) | 22.6 us (22.1 us - 24 us) | 14.9 |
| rotated L=5 | 993 us (974 us - 1.12 ms) | 136 us (135 us - 140 us) | 7.28 |
| rotated L=7 | 2.63 ms (2.55 ms - 2.66 ms) | 471 us (452 us - 520 us) | 5.57 |
| rotated L=9 | 5.61 ms (5.58 ms - 5.97 ms) | 1.09 ms (1.08 ms - 1.14 ms) | 5.15 |
| rotated L=11 | 10.2 ms (10.1 ms - 10.2 ms) | 2.12 ms (2.1 ms - 2.16 ms) | 4.79 |
| rotated L=13 | 16.9 ms (16.7 ms - 17 ms) | 3.67 ms (3.65 ms - 3.69 ms) | 4.61 |
| rotated L=15 | 26.6 ms (26.2 ms - 27.1 ms) | 5.87 ms (5.8 ms - 5.98 ms) | 4.52 |
| rotated L=17 | 39.4 ms (39.3 ms - 39.7 ms) | 8.78 ms (8.74 ms - 8.8 ms) | 4.48 |
| rotated L=21 | 80.3 ms (80.1 ms - 81.9 ms) | 17.5 ms (17.4 ms - 17.5 ms) | 4.6 |
| unrotated L=3 | 511 us (417 us - 824 us) | 41 us (39.8 us - 91.9 us) | 12.5 |
| unrotated L=5 | 1.7 ms (1.58 ms - 1.78 ms) | 262 us (259 us - 297 us) | 6.48 |
| unrotated L=7 | 4.73 ms (4.58 ms - 4.75 ms) | 915 us (899 us - 931 us) | 5.17 |
| unrotated L=9 | 10.3 ms (10.3 ms - 10.4 ms) | 2.15 ms (2.12 ms - 2.16 ms) | 4.78 |
| unrotated L=11 | 19.8 ms (19.6 ms - 25.8 ms) | 4.17 ms (4.15 ms - 4.32 ms) | 4.74 |
| unrotated L=13 | 33.7 ms (33.3 ms - 34.9 ms) | 7.62 ms (7.5 ms - 7.7 ms) | 4.42 |
| unrotated L=15 | 53.1 ms (52.5 ms - 54.1 ms) | 11.6 ms (11.6 ms - 11.7 ms) | 4.57 |
| unrotated L=17 | 79 ms (78.8 ms - 80.5 ms) | 17.5 ms (17.5 ms - 18.1 ms) | 4.51 |
| repetition L=3 | 188 us (173 us - 209 us) | 7.67 us (7.62 us - 8.45 us) | 24.6 |
| repetition L=5 | 244 us (234 us - 265 us) | 11 us (10.4 us - 13.4 us) | 22.3 |
| repetition L=9 | 429 us (410 us - 509 us) | 21.8 us (21.4 us - 33 us) | 19.7 |
| repetition L=17 | 1.1 ms (1.07 ms - 1.15 ms) | 64.5 us (64 us - 66.5 us) | 17 |
| repetition L=33 | 3.65 ms (3.59 ms - 3.7 ms) | 236 us (232 us - 239 us) | 15.5 |
| repetition L=65 | 13.6 ms (13.4 ms - 13.7 ms) | 957 us (952 us - 1.05 ms) | 14.2 |
| repetition L=101 | 34.2 ms (33.7 ms - 35.2 ms) | 2.38 ms (2.35 ms - 2.39 ms) | 14.4 |

#### dem_sample

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 23.4 ns (23.2 ns - 24 ns) | 78.2 ns (77.3 ns - 78.6 ns) | 0.3 | 56.8 ns (56.4 ns - 57 ns) | 0.412 |
| rotated L=5 | 140 ns (138 ns - 142 ns) | 412 ns (408 ns - 423 ns) | 0.339 | 507 ns (496 ns - 516 ns) | 0.339 |
| rotated L=7 | 361 ns (359 ns - 362 ns) | 886 ns (885 ns - 890 ns) | 0.408 | 2.62 us (2.61 us - 2.64 us) | 0.408 |
| rotated L=9 | 766 ns (759 ns - 776 ns) | 1.92 us (1.91 us - 1.92 us) | 0.4 | 3.38 us (3.29 us - 3.5 us) | 0.4 |
| rotated L=11 | 1.38 us (1.37 us - 1.38 us) | 3.52 us (3.52 us - 3.53 us) | 0.39 | 4.51 us (4.4 us - 4.65 us) | 0.39 |
| rotated L=13 | 2.33 us (2.32 us - 2.33 us) | 5.92 us (5.9 us - 5.96 us) | 0.393 | 6.79 us (6.78 us - 6.99 us) | 0.393 |
| rotated L=15 | 3.67 us (3.61 us - 3.7 us) | 13.6 us (13.5 us - 13.7 us) | 0.271 | 10.1 us (9.84 us - 10.2 us) | 0.364 |
| rotated L=17 | 5.21 us (5.2 us - 5.38 us) | 17.7 us (17.7 us - 17.7 us) | 0.295 | 14.5 us (14.4 us - 14.8 us) | 0.359 |
| rotated L=21 | 10.3 us (10.2 us - 10.3 us) | 36.4 us (36.4 us - 36.5 us) | 0.282 | 27.8 us (27.4 us - 28.2 us) | 0.37 |
| unrotated L=3 | 47.3 ns (46.8 ns - 47.6 ns) | 114 ns (113 ns - 118 ns) | 0.416 | 89.6 ns (89 ns - 95 ns) | 0.528 |
| unrotated L=5 | 215 ns (215 ns - 216 ns) | 741 ns (740 ns - 749 ns) | 0.291 | 1.54 us (1.53 us - 1.58 us) | 0.291 |
| unrotated L=7 | 627 ns (625 ns - 638 ns) | 1.62 us (1.58 us - 1.64 us) | 0.386 | 3.8 us (3.75 us - 3.9 us) | 0.386 |
| unrotated L=9 | 1.36 us (1.36 us - 1.37 us) | 3.5 us (3.47 us - 3.55 us) | 0.39 | 4.06 us (3.99 us - 4.13 us) | 0.39 |
| unrotated L=11 | 2.6 us (2.59 us - 2.63 us) | 7.23 us (7.04 us - 7.3 us) | 0.36 | 7.59 us (7.57 us - 7.7 us) | 0.36 |
| unrotated L=13 | 4.4 us (4.38 us - 4.41 us) | 16.9 us (16.8 us - 17 us) | 0.26 | 12.4 us (12.1 us - 12.5 us) | 0.354 |
| unrotated L=15 | 7.01 us (6.98 us - 7.07 us) | 23.2 us (23.1 us - 23.5 us) | 0.303 | 19.1 us (19 us - 19.1 us) | 0.368 |
| unrotated L=17 | 10.6 us (10.5 us - 11.6 us) | 36.5 us (36.2 us - 36.8 us) | 0.291 | 27.1 us (27 us - 27.9 us) | 0.391 |
| repetition L=3 | 9.11 ns (9.04 ns - 9.18 ns) | 25.2 ns (25.1 ns - 25.5 ns) | 0.362 | 19.4 ns (19.4 ns - 20 ns) | 0.469 |
| repetition L=5 | 16.8 ns (16.7 ns - 18 ns) | 74.6 ns (74.1 ns - 74.9 ns) | 0.225 | 52.4 ns (52.4 ns - 52.7 ns) | 0.321 |
| repetition L=9 | 73.8 ns (73.5 ns - 74.5 ns) | 865 ns (864 ns - 867 ns) | 0.0853 | 211 ns (211 ns - 212 ns) | 0.349 |
| repetition L=17 | 240 ns (238 ns - 241 ns) | 694 ns (693 ns - 694 ns) | 0.346 | 2.17 us (2.16 us - 2.17 us) | 0.346 |
| repetition L=33 | 845 ns (842 ns - 850 ns) | 2.6 us (2.59 us - 2.67 us) | 0.325 | 3.29 us (3.07 us - 3.3 us) | 0.325 |
| repetition L=65 | 3.33 us (3.32 us - 3.4 us) | 13.6 us (13.6 us - 13.6 us) | 0.245 | 10.8 us (10.7 us - 10.9 us) | 0.31 |
| repetition L=101 | 8.14 us (8.11 us - 8.26 us) | 35.4 us (35.2 us - 35.5 us) | 0.23 | 26.6 us (26.6 us - 26.8 us) | 0.306 |

#### decoder_compile

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 2.43 ms (2.36 ms - 2.47 ms) | 226 us (222 us - 230 us) | 10.7 |
| rotated L=5 | 13.2 ms (13.2 ms - 13.6 ms) | 1.52 ms (1.49 ms - 1.59 ms) | 8.73 |
| rotated L=7 | 40.8 ms (40.6 ms - 129 ms) | 4.75 ms (4.65 ms - 4.76 ms) | 8.6 |
| rotated L=9 | 92.3 ms (91.6 ms - 185 ms) | 10.5 ms (10.5 ms - 10.6 ms) | 8.78 |
| rotated L=11 | 175 ms (174 ms - 277 ms) | 19.6 ms (19.6 ms - 19.9 ms) | 8.93 |
| rotated L=13 | 407 ms (298 ms - 409 ms) | 33.3 ms (33.2 ms - 33.6 ms) | 12.2 |
| rotated L=15 | 607 ms (471 ms - 611 ms) | 52 ms (51.7 ms - 52.5 ms) | 11.7 |
| rotated L=17 | 848 ms (848 ms - 854 ms) | 76.6 ms (76.5 ms - 78.6 ms) | 11.1 |
| rotated L=21 | 1.59 s (1.58 s - 1.61 s) | 150 ms (150 ms - 151 ms) | 10.5 |
| unrotated L=3 | 3.83 ms (3.81 ms - 3.91 ms) | 434 us (430 us - 482 us) | 8.83 |
| unrotated L=5 | 24.2 ms (23.8 ms - 24.4 ms) | 2.89 ms (2.82 ms - 3.1 ms) | 8.35 |
| unrotated L=7 | 77.2 ms (74.9 ms - 161 ms) | 8.86 ms (8.8 ms - 9.12 ms) | 8.72 |
| unrotated L=9 | 174 ms (172 ms - 280 ms) | 20.7 ms (20.4 ms - 20.9 ms) | 8.39 |
| unrotated L=11 | 476 ms (360 ms - 487 ms) | 37.9 ms (37.8 ms - 38 ms) | 12.5 |
| unrotated L=13 | 720 ms (717 ms - 721 ms) | 64.9 ms (64.6 ms - 65.3 ms) | 11.1 |
| unrotated L=15 | 1.09 s (1.08 s - 1.1 s) | 102 ms (102 ms - 103 ms) | 10.7 |
| unrotated L=17 | 1.62 s (1.61 s - 1.62 s) | 150 ms (150 ms - 150 ms) | 10.8 |
| repetition L=3 | 306 us (289 us - 371 us) | 22.6 us (21.7 us - 24.5 us) | 13.6 |
| repetition L=5 | 794 us (790 us - 1.03 ms) | 54.1 us (51.8 us - 88.4 us) | 14.7 |
| repetition L=9 | 2.13 ms (2.08 ms - 2.17 ms) | 154 us (153 us - 159 us) | 13.8 |
| repetition L=17 | 7.4 ms (7.38 ms - 7.46 ms) | 530 us (527 us - 565 us) | 14 |
| repetition L=33 | 28.9 ms (28.5 ms - 118 ms) | 1.95 ms (1.93 ms - 1.99 ms) | 14.8 |
| repetition L=65 | 121 ms (119 ms - 231 ms) | 7.48 ms (7.44 ms - 7.55 ms) | 16.1 |
| repetition L=101 | 450 ms (313 ms - 456 ms) | 18 ms (17.9 ms - 18 ms) | 25 |

#### decode

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 629 ns (622 ns - 630 ns) | 50.3 ns (49.3 ns - 51 ns) | 12.5 |
| rotated L=5 | 2.79 us (2.78 us - 2.81 us) | 309 ns (308 ns - 310 ns) | 9.04 |
| rotated L=7 | 5.96 us (5.95 us - 6.06 us) | 1.01 us (1.01 us - 1.03 us) | 5.89 |
| rotated L=9 | 10 us (10 us - 10.1 us) | 2.3 us (2.29 us - 2.3 us) | 4.36 |
| rotated L=11 | 16.2 us (16.1 us - 16.3 us) | 4.43 us (4.41 us - 4.44 us) | 3.66 |
| rotated L=13 | 25.4 us (25.1 us - 25.5 us) | 7.87 us (7.86 us - 7.95 us) | 3.22 |
| rotated L=15 | 38.5 us (38.3 us - 38.7 us) | 12.5 us (12.5 us - 12.6 us) | 3.09 |
| rotated L=17 | 61.5 us (57.3 us - 61.8 us) | 18.7 us (18.7 us - 18.8 us) | 3.29 |
| rotated L=21 | 130 us (127 us - 133 us) | 37.1 us (36.9 us - 37.1 us) | 3.5 |
| unrotated L=3 | 982 ns (975 ns - 1 us) | 79 ns (78.2 ns - 79.5 ns) | 12.4 |
| unrotated L=5 | 4.26 us (4.21 us - 4.29 us) | 598 ns (596 ns - 601 ns) | 7.12 |
| unrotated L=7 | 9.14 us (9.06 us - 9.28 us) | 1.97 us (1.95 us - 1.98 us) | 4.65 |
| unrotated L=9 | 16.6 us (16.4 us - 17 us) | 4.59 us (4.58 us - 4.66 us) | 3.61 |
| unrotated L=11 | 28.8 us (28.5 us - 29.5 us) | 9.06 us (9.04 us - 9.1 us) | 3.17 |
| unrotated L=13 | 47.5 us (47.3 us - 47.6 us) | 15.8 us (15.8 us - 16.3 us) | 3.01 |
| unrotated L=15 | 78.1 us (77.2 us - 79.2 us) | 25.5 us (25.4 us - 25.5 us) | 3.07 |
| unrotated L=17 | 128 us (127 us - 130 us) | 38.5 us (38.2 us - 39 us) | 3.32 |
| repetition L=3 | 134 ns (133 ns - 134 ns) | 19.9 ns (19.6 ns - 20 ns) | 6.73 |
| repetition L=5 | 378 ns (378 ns - 379 ns) | 38.4 ns (38.1 ns - 39 ns) | 9.85 |
| repetition L=9 | 1.23 us (1.22 us - 1.24 us) | 98.4 ns (97.4 ns - 98.6 ns) | 12.5 |
| repetition L=17 | 3.63 us (3.62 us - 3.68 us) | 351 ns (349 ns - 353 ns) | 10.3 |
| repetition L=33 | 9.36 us (9.33 us - 9.45 us) | 1.35 us (1.34 us - 1.36 us) | 6.93 |
| repetition L=65 | 27 us (26.8 us - 27.2 us) | 5.68 us (5.67 us - 5.71 us) | 4.75 |
| repetition L=101 | 74.8 us (74.4 us - 75.5 us) | 15 us (15 us - 15.1 us) | 4.99 |

#### First call (compile or JIT included)

Provisional timings: measured on a shared machine; to be re-run.

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 710 us | 96.3 ms | 44.8 ms | 2.09 ms | 7.14 ms | 33.9 us | 6.5 ms | 6.29 ms |
| rotated L=3 | stim | 188 us | 577 us | 177 us | 12.3 us | 105 us | 20.3 us | 348 us | 266 us |
| rotated L=5 | sdim | 1.98 ms | 103 ms | 56.2 ms | 7.77 ms | 8.02 ms | 49.7 us | 18.2 ms | 6.56 ms |
| rotated L=5 | stim | 702 us | 4.04 ms | 286 us | 22.1 us | 225 us | 97.2 us | 1.77 ms | 414 us |
| rotated L=7 | sdim | 4.79 ms | 114 ms | 69.6 ms | 19.6 ms | 9.57 ms | 82.1 us | 46.7 ms | 7.4 ms |
| rotated L=7 | stim | 1.32 ms | 13.6 ms | 326 us | 49.6 us | 568 us | 323 us | 4.9 ms | 801 us |
| rotated L=9 | sdim | 9.44 ms | 138 ms | 84.7 ms | 40.8 ms | 13.6 ms | 151 us | 99.9 ms | 9 ms |
| rotated L=9 | stim | 2.68 ms | 32.4 ms | 366 us | 77.5 us | 1.26 ms | 761 us | 11 ms | 1.31 ms |
| rotated L=11 | sdim | 16 ms | 176 ms | 123 ms | 75 ms | 17.9 ms | 237 us | 181 ms | 10.2 ms |
| rotated L=11 | stim | 4.79 ms | 63.6 ms | 447 us | 131 us | 3.54 ms | 1.47 ms | 20.2 ms | 2.24 ms |
| rotated L=13 | sdim | 25.7 ms | 229 ms | 181 ms | 127 ms | 25.2 ms | 381 us | 422 ms | 14.8 ms |
| rotated L=13 | stim | 7.81 ms | 115 ms | 502 us | 208 us | 3.91 ms | 2.55 ms | 34.4 ms | 3.88 ms |
| rotated L=15 | sdim | 112 ms | 307 ms | 350 ms | 300 ms | 35.4 ms | 589 us | 633 ms | 16.2 ms |
| rotated L=15 | stim | 12.6 ms | 183 ms | 627 us | 311 us | 6.16 ms | 4.03 ms | 52.4 ms | 6.96 ms |
| rotated L=17 | sdim | 131 ms | 405 ms | 468 ms | 296 ms | 48.3 ms | 803 us | 859 ms | 21 ms |
| rotated L=17 | stim | 17.4 ms | 274 ms | 869 us | 446 us | 9.26 ms | 5.94 ms | 77.8 ms | 8.82 ms |
| rotated L=21 | sdim | 344 ms | 678 ms | 909 ms | 585 ms | 88.4 ms | 1.66 ms | 1.63 s | 36.6 ms |
| rotated L=21 | stim | 32.8 ms | 573 ms | 1.22 ms | 822 us | 17.7 ms | 11.6 ms | 150 ms | 17.9 ms |
| unrotated L=3 | sdim | 914 us | 96.1 ms | 46.3 ms | 2.9 ms | 7.47 ms | 35.3 us | 8.22 ms | 6.35 ms |
| unrotated L=3 | stim | 230 us | 1.08 ms | 248 us | 13.1 us | 116 us | 30.7 us | 564 us | 285 us |
| unrotated L=5 | sdim | 3.4 ms | 130 ms | 62.5 ms | 12.1 ms | 8.82 ms | 66.3 us | 29.3 ms | 7.23 ms |
| unrotated L=5 | stim | 1.32 ms | 7.81 ms | 306 us | 39.4 us | 364 us | 208 us | 3.17 ms | 537 us |
| unrotated L=7 | sdim | 7.76 ms | 129 ms | 77.5 ms | 34.2 ms | 12.2 ms | 119 us | 173 ms | 8.59 ms |
| unrotated L=7 | stim | 2.24 ms | 26.3 ms | 339 us | 65.8 us | 1.15 ms | 631 us | 9.02 ms | 1.18 ms |
| unrotated L=9 | sdim | 15.8 ms | 174 ms | 125 ms | 76.8 ms | 18.5 ms | 275 us | 183 ms | 10.1 ms |
| unrotated L=9 | stim | 4.66 ms | 64.9 ms | 418 us | 135 us | 2.35 ms | 1.49 ms | 20.5 ms | 2.36 ms |
| unrotated L=11 | sdim | 30.1 ms | 256 ms | 313 ms | 152 ms | 28 ms | 436 us | 508 ms | 13.3 ms |
| unrotated L=11 | stim | 8.6 ms | 127 ms | 541 us | 230 us | 4.4 ms | 2.88 ms | 39.6 ms | 4.21 ms |
| unrotated L=13 | sdim | 122 ms | 355 ms | 421 ms | 253 ms | 42 ms | 702 us | 734 ms | 18.1 ms |
| unrotated L=13 | stim | 14.9 ms | 224 ms | 698 us | 370 us | 7.73 ms | 5.2 ms | 65.2 ms | 7.34 ms |
| unrotated L=15 | sdim | 224 ms | 497 ms | 577 ms | 534 ms | 61.1 ms | 1.06 ms | 1.12 s | 25.2 ms |
| unrotated L=15 | stim | 22.3 ms | 373 ms | 1.02 ms | 612 us | 12 ms | 7.86 ms | 102 ms | 13.2 ms |
| unrotated L=17 | sdim | 256 ms | 686 ms | 817 ms | 620 ms | 90.7 ms | 1.8 ms | 1.65 s | 49.6 ms |
| unrotated L=17 | stim | 32.3 ms | 548 ms | 1.26 ms | 835 us | 17.8 ms | 11.7 ms | 153 ms | 20.8 ms |
| repetition L=3 | sdim | 508 us | 93.6 ms | 42 ms | 905 us | 7.13 ms | 32.5 us | 7.88 ms | 6.09 ms |
| repetition L=3 | stim | 99.3 us | 116 us | 167 us | 10.1 us | 50.1 us | 7.98 us | 114 us | 219 us |
| repetition L=5 | sdim | 592 us | 94.8 ms | 41.9 ms | 1.6 ms | 7.38 ms | 35.1 us | 9.06 ms | 6.46 ms |
| repetition L=5 | stim | 160 us | 259 us | 189 us | 11.7 us | 70.6 us | 10.8 us | 153 us | 254 us |
| repetition L=9 | sdim | 1.26 ms | 97.7 ms | 45.6 ms | 4.05 ms | 7.44 ms | 43 us | 10.2 ms | 6.49 ms |
| repetition L=9 | stim | 631 us | 968 us | 201 us | 16.3 us | 103 us | 61.5 us | 285 us | 305 us |
| repetition L=17 | sdim | 3.65 ms | 106 ms | 55.6 ms | 93.7 ms | 8.17 ms | 58.8 us | 15.8 ms | 6.85 ms |
| repetition L=17 | stim | 964 us | 3.63 ms | 340 us | 40.9 us | 144 us | 63.4 us | 623 us | 449 us |
| repetition L=33 | sdim | 10.5 ms | 143 ms | 91.2 ms | 48.1 ms | 11.3 ms | 129 us | 38.1 ms | 8.1 ms |
| repetition L=33 | stim | 3.22 ms | 16.4 ms | 358 us | 100 us | 325 us | 237 us | 2.17 ms | 1.06 ms |
| repetition L=65 | sdim | 110 ms | 282 ms | 328 ms | 289 ms | 21.6 ms | 398 us | 134 ms | 13.3 ms |
| repetition L=65 | stim | 11.7 ms | 74.8 ms | 655 us | 348 us | 1.25 ms | 841 us | 7.63 ms | 3.65 ms |
| repetition L=101 | sdim | 237 ms | 565 ms | 633 ms | 459 ms | 42.6 ms | 990 us | 452 ms | 27.8 ms |
| repetition L=101 | stim | 27.2 ms | 195 ms | 1.41 ms | 816 us | 2.75 ms | 2.07 ms | 18.2 ms | 9.99 ms |

#### Fitted exponents

Provisional timings: measured on a shared machine; to be re-run.

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 3.40 (9 pts) | 2.87 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 2.93 (9 pts) | 3.61 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.96 (9 pts) | 2.30 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.52 (9 pts) | 3.06 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.86 (9 pts) | 3.42 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.08 (9 pts) | 3.14 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 3.39 (9 pts) | 3.30 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 2.62 (9 pts) | 3.38 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 3.71 (8 pts) | 3.03 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.12 (8 pts) | 3.64 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.17 (8 pts) | 2.53 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.77 (8 pts) | 3.25 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 2.96 (8 pts) | 3.49 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.13 (8 pts) | 3.29 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.52 (8 pts) | 3.35 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 2.72 (8 pts) | 3.53 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 2.01 (7 pts) | 1.77 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.81 (7 pts) | 2.39 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.83 (7 pts) | 1.33 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.26 (7 pts) | 2.01 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.52 (7 pts) | 1.68 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.97 (7 pts) | 1.95 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 2.03 (7 pts) | 1.91 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.74 (7 pts) | 1.92 (7 pts) |

#### Plots

Provisional timings: measured on a shared machine; to be re-run.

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
Run 2026-12-11T02:07:01 to 2026-12-11T02:18:33: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit ea244249bd38. Timings provisional: measured on a shared machine, to be re-run.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit ea24424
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

Provisional timings: measured on a shared machine; to be re-run.

- `build`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.58 to 11.2.
- `dem`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.61 to 15.5.
- `frame_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.77 to 8.03.
- `frame_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.26 to 110.
- `dem_compile`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 1.65 to 16.6.
- `dem_sample`: xtim faster on 38 of 38 circuits, sdim on 0; sdim / xtim from 2.21 to 16.7.


#### build

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 326 us (318 us - 387 us) | 78.9 us (76.6 us - 88.1 us) | 4.13 |
| biased | repetition L=9 | 1.38 ms (1.3 ms - 1.39 ms) | 376 us (368 us - 1.02 ms) | 3.66 |
| biased | repetition L=27 | 7.78 ms (7.69 ms - 73.4 ms) | 2.46 ms (2.43 ms - 2.54 ms) | 3.16 |
| biased | repetition L=81 | 207 ms (133 ms - 215 ms) | 19.5 ms (19.4 ms - 20.2 ms) | 10.6 |
| biased | rotated L=3 | 792 us (775 us - 1.04 ms) | 201 us (196 us - 204 us) | 3.94 |
| biased | rotated L=5 | 2.2 ms (2.09 ms - 2.32 ms) | 612 us (603 us - 642 us) | 3.6 |
| biased | rotated L=7 | 4.97 ms (4.84 ms - 69.7 ms) | 1.54 ms (1.49 ms - 1.6 ms) | 3.24 |
| biased | rotated L=9 | 9.41 ms (9.03 ms - 72.6 ms) | 3.04 ms (2.97 ms - 3.3 ms) | 3.1 |
| biased | rotated L=11 | 15.8 ms (15.6 ms - 79.7 ms) | 5.2 ms (5.19 ms - 5.72 ms) | 3.04 |
| biased | rotated L=13 | 95.7 ms (26.9 ms - 99.1 ms) | 8.55 ms (8.5 ms - 8.7 ms) | 11.2 |
| biased | rotated L=15 | 105 ms (40.5 ms - 115 ms) | 13.7 ms (13.2 ms - 17.9 ms) | 7.69 |
| biased | rotated L=17 | 133 ms (127 ms - 203 ms) | 18.8 ms (18.7 ms - 24.6 ms) | 7.1 |
| biased | rotated L=19 | 239 ms (162 ms - 251 ms) | 26.4 ms (26 ms - 28.3 ms) | 9.03 |
| biased | unrotated L=3 | 953 us (914 us - 1.22 ms) | 246 us (239 us - 250 us) | 3.88 |
| biased | unrotated L=5 | 2.97 ms (2.91 ms - 3.1 ms) | 913 us (909 us - 960 us) | 3.25 |
| biased | unrotated L=7 | 7.71 ms (7.45 ms - 73.3 ms) | 2.49 ms (2.41 ms - 2.56 ms) | 3.1 |
| biased | unrotated L=9 | 15.7 ms (15.5 ms - 79.5 ms) | 5.17 ms (5.09 ms - 5.2 ms) | 3.05 |
| biased | unrotated L=11 | 93.6 ms (28.1 ms - 97.8 ms) | 9.46 ms (9.35 ms - 9.57 ms) | 9.89 |
| biased | unrotated L=13 | 121 ms (46.8 ms - 138 ms) | 15.6 ms (15.5 ms - 20.9 ms) | 7.79 |
| dep | repetition L=3 | 231 us (223 us - 289 us) | 64.6 us (62.3 us - 75.2 us) | 3.57 |
| dep | repetition L=9 | 1.01 ms (979 us - 1.31 ms) | 329 us (324 us - 894 us) | 3.05 |
| dep | repetition L=27 | 6.33 ms (6.18 ms - 68.5 ms) | 2.27 ms (2.25 ms - 2.33 ms) | 2.78 |
| dep | repetition L=81 | 127 ms (121 ms - 194 ms) | 19.2 ms (19.1 ms - 20.6 ms) | 6.64 |
| dep | rotated L=3 | 521 us (516 us - 793 us) | 160 us (157 us - 166 us) | 3.25 |
| dep | rotated L=5 | 1.55 ms (1.51 ms - 1.66 ms) | 550 us (547 us - 574 us) | 2.81 |
| dep | rotated L=7 | 3.7 ms (3.58 ms - 4.23 ms) | 1.42 ms (1.34 ms - 1.49 ms) | 2.61 |
| dep | rotated L=9 | 7.4 ms (7.21 ms - 73.4 ms) | 2.87 ms (2.86 ms - 3.07 ms) | 2.58 |
| dep | rotated L=11 | 13.7 ms (13.2 ms - 81.3 ms) | 5.16 ms (5.12 ms - 5.19 ms) | 2.66 |
| dep | rotated L=13 | 91.8 ms (22.8 ms - 93.5 ms) | 8.37 ms (8.34 ms - 8.46 ms) | 11 |
| dep | rotated L=15 | 99.7 ms (36.4 ms - 109 ms) | 13.1 ms (12.9 ms - 18.3 ms) | 7.61 |
| dep | rotated L=17 | 128 ms (125 ms - 198 ms) | 18.7 ms (18.5 ms - 23.8 ms) | 6.85 |
| dep | rotated L=19 | 219 ms (149 ms - 235 ms) | 26.3 ms (26.2 ms - 26.6 ms) | 8.33 |
| dep | unrotated L=3 | 623 us (613 us - 856 us) | 214 us (212 us - 220 us) | 2.91 |
| dep | unrotated L=5 | 2.25 ms (2.16 ms - 2.29 ms) | 859 us (848 us - 888 us) | 2.62 |
| dep | unrotated L=7 | 6.1 ms (6.02 ms - 72.4 ms) | 2.37 ms (2.28 ms - 2.5 ms) | 2.58 |
| dep | unrotated L=9 | 13.6 ms (12.9 ms - 77.4 ms) | 5 ms (4.97 ms - 5.44 ms) | 2.72 |
| dep | unrotated L=11 | 87.2 ms (24.7 ms - 93.6 ms) | 9.28 ms (9.24 ms - 9.39 ms) | 9.39 |
| dep | unrotated L=13 | 111 ms (44.7 ms - 119 ms) | 15.5 ms (15.3 ms - 20.5 ms) | 7.17 |

#### dem

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.36 ms (1.34 ms - 1.41 ms) | 87.4 us (79.8 us - 136 us) | 15.5 |
| biased | repetition L=9 | 5.5 ms (5.39 ms - 5.52 ms) | 406 us (397 us - 454 us) | 13.6 |
| biased | repetition L=27 | 37.6 ms (37.1 ms - 38.3 ms) | 3.82 ms (3.65 ms - 3.87 ms) | 9.86 |
| biased | repetition L=81 | 321 ms (320 ms - 322 ms) | 35.4 ms (34.7 ms - 36.7 ms) | 9.07 |
| biased | rotated L=3 | 3.24 ms (3.19 ms - 3.29 ms) | 313 us (296 us - 368 us) | 10.4 |
| biased | rotated L=5 | 10.7 ms (10.4 ms - 11.1 ms) | 1.63 ms (1.6 ms - 1.66 ms) | 6.54 |
| biased | rotated L=7 | 27.3 ms (26.4 ms - 35.2 ms) | 3.72 ms (3.55 ms - 4.08 ms) | 7.34 |
| biased | rotated L=9 | 56.1 ms (55.7 ms - 56.5 ms) | 8.9 ms (8.84 ms - 8.94 ms) | 6.3 |
| biased | rotated L=11 | 104 ms (104 ms - 111 ms) | 16.1 ms (15.1 ms - 16.6 ms) | 6.49 |
| biased | rotated L=13 | 177 ms (175 ms - 204 ms) | 28.4 ms (27.1 ms - 28.7 ms) | 6.23 |
| biased | rotated L=15 | 280 ms (278 ms - 298 ms) | 46.5 ms (46 ms - 48 ms) | 6.02 |
| biased | rotated L=17 | 419 ms (414 ms - 426 ms) | 60.5 ms (58.3 ms - 63.9 ms) | 6.92 |
| biased | rotated L=19 | 599 ms (580 ms - 609 ms) | 102 ms (98.1 ms - 104 ms) | 5.87 |
| biased | unrotated L=3 | 4.11 ms (4.07 ms - 4.14 ms) | 439 us (414 us - 510 us) | 9.36 |
| biased | unrotated L=5 | 16.4 ms (16.2 ms - 21.5 ms) | 2.54 ms (2.42 ms - 2.57 ms) | 6.48 |
| biased | unrotated L=7 | 45.5 ms (45.5 ms - 45.6 ms) | 7.04 ms (6.77 ms - 7.27 ms) | 6.47 |
| biased | unrotated L=9 | 104 ms (103 ms - 104 ms) | 15.3 ms (14.8 ms - 15.7 ms) | 6.79 |
| biased | unrotated L=11 | 199 ms (195 ms - 207 ms) | 29.4 ms (29 ms - 32.2 ms) | 6.76 |
| biased | unrotated L=13 | 340 ms (339 ms - 347 ms) | 55.1 ms (54.1 ms - 58.2 ms) | 6.16 |
| dep | repetition L=3 | 836 us (801 us - 873 us) | 84.6 us (77 us - 137 us) | 9.88 |
| dep | repetition L=9 | 3.9 ms (3.86 ms - 7.39 ms) | 436 us (408 us - 453 us) | 8.95 |
| dep | repetition L=27 | 29.9 ms (29.8 ms - 30.1 ms) | 4.01 ms (3.84 ms - 4.05 ms) | 7.46 |
| dep | repetition L=81 | 276 ms (274 ms - 279 ms) | 39.3 ms (36 ms - 42.6 ms) | 7.02 |
| dep | rotated L=3 | 1.93 ms (1.9 ms - 2.02 ms) | 355 us (340 us - 402 us) | 5.43 |
| dep | rotated L=5 | 7.01 ms (6.97 ms - 7.05 ms) | 1.9 ms (1.88 ms - 1.92 ms) | 3.69 |
| dep | rotated L=7 | 18.4 ms (18.4 ms - 18.7 ms) | 5.06 ms (4.98 ms - 5.12 ms) | 3.64 |
| dep | rotated L=9 | 39.6 ms (39.2 ms - 40.4 ms) | 11.8 ms (11.1 ms - 12.5 ms) | 3.36 |
| dep | rotated L=11 | 75.3 ms (74.2 ms - 77.2 ms) | 23.7 ms (23.1 ms - 24.1 ms) | 3.18 |
| dep | rotated L=13 | 127 ms (124 ms - 129 ms) | 41.3 ms (40 ms - 41.7 ms) | 3.07 |
| dep | rotated L=15 | 197 ms (194 ms - 203 ms) | 64.1 ms (61 ms - 67.1 ms) | 3.07 |
| dep | rotated L=17 | 295 ms (292 ms - 301 ms) | 96.1 ms (86.7 ms - 98.2 ms) | 3.07 |
| dep | rotated L=19 | 403 ms (402 ms - 412 ms) | 155 ms (137 ms - 173 ms) | 2.61 |
| dep | unrotated L=3 | 2.66 ms (2.62 ms - 6.45 ms) | 514 us (501 us - 597 us) | 5.18 |
| dep | unrotated L=5 | 11.4 ms (11.4 ms - 11.5 ms) | 3.38 ms (3 ms - 3.43 ms) | 3.37 |
| dep | unrotated L=7 | 32.2 ms (32.1 ms - 32.6 ms) | 9.63 ms (9.42 ms - 9.8 ms) | 3.35 |
| dep | unrotated L=9 | 73.5 ms (72.9 ms - 79.4 ms) | 23.3 ms (23 ms - 23.7 ms) | 3.15 |
| dep | unrotated L=11 | 141 ms (141 ms - 141 ms) | 45.4 ms (44.3 ms - 45.9 ms) | 3.11 |
| dep | unrotated L=13 | 241 ms (239 ms - 244 ms) | 84.4 ms (81.1 ms - 85.7 ms) | 2.85 |

#### frame_compile

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 1.28 ms (1.25 ms - 1.33 ms) | 159 us (152 us - 177 us) | 8.03 |
| biased | repetition L=9 | 5.45 ms (5.41 ms - 5.49 ms) | 732 us (698 us - 793 us) | 7.45 |
| biased | repetition L=27 | 40.5 ms (40.3 ms - 41 ms) | 5.56 ms (5.51 ms - 5.59 ms) | 7.28 |
| biased | repetition L=81 | 459 ms (351 ms - 489 ms) | 61.3 ms (60.9 ms - 62.3 ms) | 7.48 |
| biased | rotated L=3 | 2.95 ms (2.82 ms - 3.21 ms) | 540 us (511 us - 561 us) | 5.47 |
| biased | rotated L=5 | 10 ms (9.84 ms - 10.2 ms) | 1.94 ms (1.87 ms - 1.97 ms) | 5.17 |
| biased | rotated L=7 | 24.9 ms (24.7 ms - 25.1 ms) | 5.09 ms (5.04 ms - 5.24 ms) | 4.89 |
| biased | rotated L=9 | 52.8 ms (52.5 ms - 139 ms) | 11 ms (10.9 ms - 11.1 ms) | 4.82 |
| biased | rotated L=11 | 95 ms (94.8 ms - 95.4 ms) | 21.2 ms (21.2 ms - 21.7 ms) | 4.47 |
| biased | rotated L=13 | 159 ms (158 ms - 263 ms) | 35.2 ms (35.1 ms - 35.4 ms) | 4.53 |
| biased | rotated L=15 | 251 ms (249 ms - 367 ms) | 59.1 ms (58.3 ms - 63 ms) | 4.25 |
| biased | rotated L=17 | 371 ms (367 ms - 497 ms) | 94.3 ms (93.9 ms - 98 ms) | 3.94 |
| biased | rotated L=19 | 530 ms (525 ms - 684 ms) | 145 ms (144 ms - 148 ms) | 3.64 |
| biased | unrotated L=3 | 3.84 ms (3.77 ms - 3.9 ms) | 710 us (704 us - 798 us) | 5.41 |
| biased | unrotated L=5 | 15.7 ms (15.6 ms - 97.8 ms) | 3.36 ms (3.07 ms - 3.42 ms) | 4.67 |
| biased | unrotated L=7 | 43.8 ms (43.4 ms - 43.9 ms) | 9.16 ms (9.01 ms - 10.1 ms) | 4.78 |
| biased | unrotated L=9 | 95.8 ms (95 ms - 188 ms) | 21.2 ms (20.9 ms - 24 ms) | 4.52 |
| biased | unrotated L=11 | 181 ms (180 ms - 286 ms) | 40.7 ms (40.6 ms - 40.7 ms) | 4.45 |
| biased | unrotated L=13 | 324 ms (323 ms - 445 ms) | 78.1 ms (76.7 ms - 78.3 ms) | 4.15 |
| dep | repetition L=3 | 938 us (904 us - 983 us) | 189 us (186 us - 237 us) | 4.97 |
| dep | repetition L=9 | 4.07 ms (4.07 ms - 4.11 ms) | 983 us (941 us - 1.05 ms) | 4.14 |
| dep | repetition L=27 | 32.3 ms (32.2 ms - 113 ms) | 8.01 ms (7.96 ms - 8.24 ms) | 4.03 |
| dep | repetition L=81 | 406 ms (293 ms - 409 ms) | 108 ms (107 ms - 109 ms) | 3.76 |
| dep | rotated L=3 | 2.11 ms (2.09 ms - 2.15 ms) | 648 us (637 us - 881 us) | 3.25 |
| dep | rotated L=5 | 7.42 ms (7.37 ms - 7.45 ms) | 2.71 ms (2.63 ms - 3.24 ms) | 2.74 |
| dep | rotated L=7 | 19.6 ms (19.5 ms - 19.6 ms) | 7.11 ms (7.01 ms - 7.18 ms) | 2.76 |
| dep | rotated L=9 | 41.2 ms (41 ms - 41.5 ms) | 15.8 ms (15.7 ms - 15.9 ms) | 2.6 |
| dep | rotated L=11 | 76.2 ms (75.9 ms - 78.6 ms) | 35.5 ms (35.3 ms - 36.7 ms) | 2.15 |
| dep | rotated L=13 | 128 ms (127 ms - 223 ms) | 55.8 ms (55.3 ms - 57.3 ms) | 2.29 |
| dep | rotated L=15 | 201 ms (199 ms - 307 ms) | 96.6 ms (95.3 ms - 109 ms) | 2.08 |
| dep | rotated L=17 | 299 ms (295 ms - 420 ms) | 158 ms (157 ms - 163 ms) | 1.89 |
| dep | rotated L=19 | 434 ms (432 ms - 564 ms) | 245 ms (243 ms - 245 ms) | 1.77 |
| dep | unrotated L=3 | 2.9 ms (2.86 ms - 2.91 ms) | 963 us (921 us - 1.02 ms) | 3.02 |
| dep | unrotated L=5 | 12.5 ms (12.3 ms - 12.6 ms) | 4.39 ms (4.35 ms - 4.47 ms) | 2.84 |
| dep | unrotated L=7 | 34.9 ms (34.5 ms - 118 ms) | 13.1 ms (13.1 ms - 13.9 ms) | 2.65 |
| dep | unrotated L=9 | 77.6 ms (77.2 ms - 78.1 ms) | 32.9 ms (31.2 ms - 35.1 ms) | 2.36 |
| dep | unrotated L=11 | 148 ms (147 ms - 248 ms) | 64.6 ms (64 ms - 64.7 ms) | 2.29 |
| dep | unrotated L=13 | 258 ms (254 ms - 381 ms) | 133 ms (131 ms - 137 ms) | 1.94 |

#### frame_sample

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 33.1 ns (33 ns - 34.8 ns) | 14.2 ns (14.2 ns - 14.2 ns) | 22.6 ns | 2.34 |
| biased | repetition L=9 | 328 ns (324 ns - 352 ns) | 18.9 ns (18.7 ns - 20.6 ns) | 30.8 ns | 17.4 |
| biased | repetition L=27 | 3.23 us (3.2 us - 3.38 us) | 54.7 ns (54.4 ns - 60.6 ns) | 157 ns | 59.1 |
| biased | repetition L=81 | 42.7 us (40.8 us - 44.2 us) | 389 ns (386 ns - 486 ns) | 1.3 us | 110 |
| biased | rotated L=3 | 187 ns (186 ns - 189 ns) | 19.8 ns (19.6 ns - 20.7 ns) | 29 ns | 9.43 |
| biased | rotated L=5 | 943 ns (937 ns - 951 ns) | 46.8 ns (46.7 ns - 49 ns) | 60.8 ns | 20.2 |
| biased | rotated L=7 | 2.66 us (2.65 us - 2.7 us) | 111 ns (110 ns - 116 ns) | 135 ns | 24.1 |
| biased | rotated L=9 | 6.17 us (6.13 us - 6.42 us) | 226 ns (225 ns - 234 ns) | 320 ns | 27.3 |
| biased | rotated L=11 | 12.2 us (12.1 us - 13.3 us) | 418 ns (417 ns - 434 ns) | 594 ns | 29.1 |
| biased | rotated L=13 | 22.9 us (22.4 us - 24 us) | 707 ns (706 ns - 737 ns) | 1 us | 32.4 |
| biased | rotated L=15 | 39.4 us (39.2 us - 43.8 us) | 1.11 us (1.1 us - 1.15 us) | 1.56 us | 35.6 |
| biased | rotated L=17 | 68.6 us (66.4 us - 73.8 us) | 1.62 us (1.61 us - 1.69 us) | 2.26 us | 42.4 |
| biased | rotated L=19 | 134 us (134 us - 152 us) | 2.42 us (2.41 us - 2.48 us) | 3.32 us | 55.3 |
| biased | unrotated L=3 | 296 ns (295 ns - 390 ns) | 23.2 ns (23.1 ns - 24.6 ns) | 34.3 ns | 12.8 |
| biased | unrotated L=5 | 1.64 us (1.63 us - 1.72 us) | 71.4 ns (70.7 ns - 73.5 ns) | 89 ns | 22.9 |
| biased | unrotated L=7 | 5.17 us (5.02 us - 5.45 us) | 189 ns (188 ns - 196 ns) | 279 ns | 27.4 |
| biased | unrotated L=9 | 12.7 us (12.6 us - 13.9 us) | 424 ns (420 ns - 443 ns) | 593 ns | 30 |
| biased | unrotated L=11 | 26.9 us (26.2 us - 28.6 us) | 777 ns (777 ns - 807 ns) | 1.1 us | 34.6 |
| biased | unrotated L=13 | 56.9 us (55.3 us - 61 us) | 1.32 us (1.31 us - 1.36 us) | 1.84 us | 43.1 |
| dep | repetition L=3 | 32.6 ns (32.5 ns - 34.2 ns) | 14.5 ns (14.4 ns - 14.6 ns) | 23 ns | 2.26 |
| dep | repetition L=9 | 312 ns (311 ns - 312 ns) | 22.3 ns (22.2 ns - 24.2 ns) | 34.2 ns | 14 |
| dep | repetition L=27 | 3.1 us (3.04 us - 3.31 us) | 84.3 ns (83.4 ns - 90.4 ns) | 181 ns | 36.7 |
| dep | repetition L=81 | 46.7 us (46.2 us - 49.1 us) | 731 ns (714 ns - 792 ns) | 1.6 us | 63.9 |
| dep | rotated L=3 | 181 ns (180 ns - 185 ns) | 17.6 ns (17.6 ns - 18.7 ns) | 26.9 ns | 10.3 |
| dep | rotated L=5 | 899 ns (893 ns - 914 ns) | 35.7 ns (35.6 ns - 39 ns) | 49.6 ns | 25.2 |
| dep | rotated L=7 | 2.62 us (2.58 us - 2.63 us) | 81.1 ns (80.3 ns - 89.2 ns) | 106 ns | 32.3 |
| dep | rotated L=9 | 5.87 us (5.8 us - 5.95 us) | 164 ns (163 ns - 173 ns) | 254 ns | 35.8 |
| dep | rotated L=11 | 11.3 us (11.2 us - 11.7 us) | 317 ns (315 ns - 334 ns) | 499 ns | 35.6 |
| dep | rotated L=13 | 20.1 us (19.9 us - 20.7 us) | 526 ns (524 ns - 550 ns) | 800 ns | 38.3 |
| dep | rotated L=15 | 35.5 us (35.3 us - 40.1 us) | 871 ns (856 ns - 963 ns) | 1.32 us | 40.8 |
| dep | rotated L=17 | 61.6 us (61.4 us - 67.8 us) | 1.25 us (1.24 us - 1.4 us) | 1.89 us | 49.4 |
| dep | rotated L=19 | 104 us (102 us - 115 us) | 2.06 us (2.03 us - 2.22 us) | 2.98 us | 50.3 |
| dep | unrotated L=3 | 281 ns (281 ns - 287 ns) | 22 ns (20.6 ns - 22.2 ns) | 33.2 ns | 12.8 |
| dep | unrotated L=5 | 1.57 us (1.55 us - 1.59 us) | 51.5 ns (51.5 ns - 54 ns) | 69.3 ns | 30.4 |
| dep | unrotated L=7 | 4.73 us (4.67 us - 4.75 us) | 139 ns (139 ns - 147 ns) | 218 ns | 33.9 |
| dep | unrotated L=9 | 11.8 us (11.6 us - 12.6 us) | 336 ns (321 ns - 357 ns) | 501 ns | 35 |
| dep | unrotated L=11 | 23.5 us (23.3 us - 25.3 us) | 591 ns (590 ns - 621 ns) | 903 ns | 39.7 |
| dep | unrotated L=13 | 50.8 us (50.2 us - 55.9 us) | 1.02 us (1.02 us - 1.09 us) | 1.55 us | 49.8 |

#### dem_compile

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 174 us (163 us - 199 us) | 11 us (10.4 us - 14.4 us) | 15.8 |
| biased | repetition L=9 | 324 us (308 us - 418 us) | 47.3 us (44.6 us - 50.3 us) | 6.86 |
| biased | repetition L=27 | 1.49 ms (1.48 ms - 1.51 ms) | 366 us (358 us - 443 us) | 4.07 |
| biased | repetition L=81 | 12 ms (11.8 ms - 12 ms) | 3.67 ms (3.63 ms - 3.76 ms) | 3.26 |
| biased | rotated L=3 | 330 us (310 us - 349 us) | 52.4 us (47.4 us - 61.9 us) | 6.29 |
| biased | rotated L=5 | 1.08 ms (1.03 ms - 1.12 ms) | 254 us (247 us - 322 us) | 4.24 |
| biased | rotated L=7 | 2.99 ms (2.91 ms - 3.01 ms) | 815 us (783 us - 844 us) | 3.67 |
| biased | rotated L=9 | 6.35 ms (6.3 ms - 6.4 ms) | 1.72 ms (1.71 ms - 1.74 ms) | 3.7 |
| biased | rotated L=11 | 11.9 ms (11.8 ms - 12 ms) | 3.2 ms (3.16 ms - 3.31 ms) | 3.71 |
| biased | rotated L=13 | 20.7 ms (20.6 ms - 21.5 ms) | 5.52 ms (5.37 ms - 5.62 ms) | 3.75 |
| biased | rotated L=15 | 32.8 ms (32.7 ms - 33 ms) | 8.39 ms (8.37 ms - 8.51 ms) | 3.91 |
| biased | rotated L=17 | 51.8 ms (51.5 ms - 52 ms) | 12.5 ms (12.2 ms - 12.5 ms) | 4.16 |
| biased | rotated L=19 | 81.7 ms (81.1 ms - 82.6 ms) | 18.6 ms (18.6 ms - 18.7 ms) | 4.39 |
| biased | unrotated L=3 | 462 us (425 us - 555 us) | 72.6 us (70.2 us - 83.5 us) | 6.36 |
| biased | unrotated L=5 | 1.84 ms (1.79 ms - 1.88 ms) | 451 us (430 us - 473 us) | 4.09 |
| biased | unrotated L=7 | 5.38 ms (5.36 ms - 5.56 ms) | 1.42 ms (1.38 ms - 1.45 ms) | 3.79 |
| biased | unrotated L=9 | 11.8 ms (11.8 ms - 11.9 ms) | 3.16 ms (3.13 ms - 3.19 ms) | 3.74 |
| biased | unrotated L=11 | 24 ms (23.7 ms - 24.3 ms) | 6.01 ms (5.95 ms - 6.05 ms) | 4 |
| biased | unrotated L=13 | 41.6 ms (41.3 ms - 41.9 ms) | 10.2 ms (10.2 ms - 10.3 ms) | 4.07 |
| dep | repetition L=3 | 186 us (168 us - 203 us) | 11.2 us (10.5 us - 15.8 us) | 16.6 |
| dep | repetition L=9 | 448 us (410 us - 536 us) | 47.2 us (44.3 us - 51.8 us) | 9.48 |
| dep | repetition L=27 | 2.51 ms (2.5 ms - 2.58 ms) | 375 us (368 us - 395 us) | 6.68 |
| dep | repetition L=81 | 21.8 ms (21.3 ms - 21.9 ms) | 3.73 ms (3.64 ms - 3.82 ms) | 5.84 |
| dep | rotated L=3 | 329 us (322 us - 369 us) | 65.3 us (63.8 us - 81.5 us) | 5.04 |
| dep | rotated L=5 | 1.1 ms (1.04 ms - 1.13 ms) | 413 us (407 us - 436 us) | 2.66 |
| dep | rotated L=7 | 2.64 ms (2.6 ms - 2.67 ms) | 1.35 ms (1.3 ms - 1.37 ms) | 1.96 |
| dep | rotated L=9 | 6.01 ms (5.78 ms - 6.08 ms) | 2.96 ms (2.88 ms - 3 ms) | 2.03 |
| dep | rotated L=11 | 10.3 ms (10.2 ms - 10.3 ms) | 5.58 ms (5.51 ms - 5.65 ms) | 1.84 |
| dep | rotated L=13 | 17 ms (16.8 ms - 17 ms) | 9.35 ms (9.31 ms - 9.38 ms) | 1.82 |
| dep | rotated L=15 | 26.7 ms (26.4 ms - 27.1 ms) | 14.9 ms (14.7 ms - 14.9 ms) | 1.8 |
| dep | rotated L=17 | 39.2 ms (39 ms - 39.7 ms) | 22.4 ms (22.2 ms - 22.8 ms) | 1.75 |
| dep | rotated L=19 | 56.4 ms (56.4 ms - 56.4 ms) | 34.3 ms (33.7 ms - 34.6 ms) | 1.65 |
| dep | unrotated L=3 | 425 us (408 us - 498 us) | 116 us (110 us - 134 us) | 3.66 |
| dep | unrotated L=5 | 1.64 ms (1.6 ms - 1.67 ms) | 763 us (735 us - 766 us) | 2.14 |
| dep | unrotated L=7 | 4.63 ms (4.56 ms - 4.83 ms) | 2.45 ms (2.43 ms - 2.46 ms) | 1.89 |
| dep | unrotated L=9 | 10.3 ms (10.2 ms - 11.8 ms) | 5.52 ms (5.48 ms - 5.57 ms) | 1.87 |
| dep | unrotated L=11 | 19.6 ms (19.3 ms - 20.2 ms) | 10.5 ms (10.5 ms - 10.6 ms) | 1.86 |
| dep | unrotated L=13 | 33.2 ms (33 ms - 34.7 ms) | 18.6 ms (18.5 ms - 19.1 ms) | 1.78 |

#### dem_sample

Provisional timings: measured on a shared machine; to be re-run.

| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 7.88 ns (7.83 ns - 7.97 ns) | 3.56 ns (3.54 ns - 3.58 ns) | 12 ns | 2.21 |
| biased | repetition L=9 | 64.1 ns (63.6 ns - 66.6 ns) | 5.67 ns (5.66 ns - 5.72 ns) | 17.6 ns | 11.3 |
| biased | repetition L=27 | 497 ns (496 ns - 500 ns) | 31.9 ns (31.6 ns - 32.1 ns) | 132 ns | 15.6 |
| biased | repetition L=81 | 4.31 us (4.28 us - 4.47 us) | 258 ns (255 ns - 261 ns) | 1.12 us | 16.7 |
| biased | rotated L=3 | 26.4 ns (26.3 ns - 26.4 ns) | 6.62 ns (6.56 ns - 6.63 ns) | 15.9 ns | 3.98 |
| biased | rotated L=5 | 151 ns (150 ns - 152 ns) | 19.2 ns (19.1 ns - 19.3 ns) | 33.2 ns | 7.9 |
| biased | rotated L=7 | 416 ns (414 ns - 418 ns) | 49.1 ns (49 ns - 49.2 ns) | 73.7 ns | 8.48 |
| biased | rotated L=9 | 907 ns (904 ns - 910 ns) | 102 ns (101 ns - 102 ns) | 194 ns | 8.92 |
| biased | rotated L=11 | 1.7 us (1.68 us - 1.72 us) | 188 ns (188 ns - 190 ns) | 368 ns | 9 |
| biased | rotated L=13 | 2.77 us (2.73 us - 2.96 us) | 322 ns (321 ns - 322 ns) | 614 ns | 8.6 |
| biased | rotated L=15 | 4.24 us (4.2 us - 4.32 us) | 503 ns (500 ns - 510 ns) | 936 ns | 8.43 |
| biased | rotated L=17 | 6.08 us (6.07 us - 6.21 us) | 760 ns (757 ns - 767 ns) | 1.41 us | 8 |
| biased | rotated L=19 | 8.32 us (8.27 us - 8.61 us) | 1.1 us (1.09 us - 1.1 us) | 1.99 us | 7.57 |
| biased | unrotated L=3 | 53.4 ns (52.8 ns - 55.6 ns) | 7.72 ns (7.69 ns - 7.8 ns) | 19.2 ns | 6.92 |
| biased | unrotated L=5 | 253 ns (251 ns - 256 ns) | 30.7 ns (30.7 ns - 30.8 ns) | 48.7 ns | 8.24 |
| biased | unrotated L=7 | 763 ns (757 ns - 779 ns) | 84 ns (83.8 ns - 84.2 ns) | 175 ns | 9.08 |
| biased | unrotated L=9 | 1.68 us (1.67 us - 1.81 us) | 187 ns (185 ns - 188 ns) | 356 ns | 8.96 |
| biased | unrotated L=11 | 3.05 us (3.04 us - 3.05 us) | 355 ns (354 ns - 356 ns) | 670 ns | 8.58 |
| biased | unrotated L=13 | 5.08 us (5.07 us - 5.08 us) | 610 ns (609 ns - 612 ns) | 1.14 us | 8.32 |
| dep | repetition L=3 | 9.1 ns (9.06 ns - 9.22 ns) | 3.71 ns (3.71 ns - 3.72 ns) | 12.2 ns | 2.45 |
| dep | repetition L=9 | 73.2 ns (73 ns - 74 ns) | 7.47 ns (7.45 ns - 7.48 ns) | 19.4 ns | 9.79 |
| dep | repetition L=27 | 584 ns (578 ns - 589 ns) | 48.5 ns (48.4 ns - 48.8 ns) | 147 ns | 12.1 |
| dep | repetition L=81 | 5.22 us (5.2 us - 5.25 us) | 418 ns (414 ns - 419 ns) | 1.28 us | 12.5 |
| dep | rotated L=3 | 23.1 ns (23.1 ns - 23.3 ns) | 6.44 ns (6.44 ns - 6.45 ns) | 15.6 ns | 3.59 |
| dep | rotated L=5 | 138 ns (137 ns - 139 ns) | 16.1 ns (16 ns - 16.1 ns) | 30.1 ns | 8.58 |
| dep | rotated L=7 | 361 ns (358 ns - 361 ns) | 38.8 ns (38.7 ns - 39 ns) | 63.1 ns | 9.3 |
| dep | rotated L=9 | 758 ns (747 ns - 770 ns) | 80 ns (79.8 ns - 81.4 ns) | 176 ns | 9.47 |
| dep | rotated L=11 | 1.4 us (1.39 us - 1.43 us) | 150 ns (150 ns - 151 ns) | 331 ns | 9.34 |
| dep | rotated L=13 | 2.29 us (2.29 us - 2.3 us) | 254 ns (253 ns - 254 ns) | 533 ns | 9.03 |
| dep | rotated L=15 | 3.65 us (3.62 us - 3.72 us) | 407 ns (400 ns - 408 ns) | 860 ns | 8.96 |
| dep | rotated L=17 | 5.26 us (5.25 us - 5.31 us) | 606 ns (592 ns - 618 ns) | 1.26 us | 8.68 |
| dep | rotated L=19 | 7.52 us (7.46 us - 7.58 us) | 884 ns (881 ns - 889 ns) | 1.79 us | 8.51 |
| dep | unrotated L=3 | 46.9 ns (46.7 ns - 47.3 ns) | 7.54 ns (7.53 ns - 7.61 ns) | 19 ns | 6.22 |
| dep | unrotated L=5 | 215 ns (214 ns - 215 ns) | 25.1 ns (25 ns - 25.1 ns) | 42.9 ns | 8.57 |
| dep | unrotated L=7 | 618 ns (615 ns - 620 ns) | 66.2 ns (65.9 ns - 66.5 ns) | 146 ns | 9.33 |
| dep | unrotated L=9 | 1.37 us (1.36 us - 1.46 us) | 150 ns (150 ns - 151 ns) | 319 ns | 9.14 |
| dep | unrotated L=11 | 2.57 us (2.57 us - 2.58 us) | 285 ns (282 ns - 286 ns) | 602 ns | 9.02 |
| dep | unrotated L=13 | 4.4 us (4.35 us - 4.45 us) | 492 ns (486 ns - 500 ns) | 1.02 us | 8.94 |

#### First calls

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.

Provisional timings: measured on a shared machine; to be re-run.


frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 42.1 ms | 2.23 ms | 18.9 |
| biased | repetition L=9 | 41.7 ms | 2.86 ms | 14.6 |
| biased | repetition L=27 | 85.3 ms | 10 ms | 8.53 |
| biased | repetition L=81 | 483 ms | 86.2 ms | 5.6 |
| biased | rotated L=3 | 54 ms | 3.23 ms | 16.7 |
| biased | rotated L=5 | 56.3 ms | 4.4 ms | 12.8 |
| biased | rotated L=7 | 72.9 ms | 8.19 ms | 8.9 |
| biased | rotated L=9 | 101 ms | 15.6 ms | 6.51 |
| biased | rotated L=11 | 242 ms | 28.9 ms | 8.37 |
| biased | rotated L=13 | 325 ms | 45.6 ms | 7.13 |
| biased | rotated L=15 | 407 ms | 73.5 ms | 5.53 |
| biased | rotated L=17 | 541 ms | 112 ms | 4.82 |
| biased | rotated L=19 | 756 ms | 167 ms | 4.54 |
| biased | unrotated L=3 | 51.5 ms | 3.73 ms | 13.8 |
| biased | unrotated L=5 | 58 ms | 6.09 ms | 9.54 |
| biased | unrotated L=7 | 178 ms | 13.5 ms | 13.2 |
| biased | unrotated L=9 | 148 ms | 27.7 ms | 5.32 |
| biased | unrotated L=11 | 331 ms | 53.7 ms | 6.17 |
| biased | unrotated L=13 | 487 ms | 92.3 ms | 5.28 |
| dep | repetition L=3 | 41.8 ms | 2.27 ms | 18.4 |
| dep | repetition L=9 | 45.3 ms | 3.17 ms | 14.3 |
| dep | repetition L=27 | 75.4 ms | 12.9 ms | 5.83 |
| dep | repetition L=81 | 441 ms | 137 ms | 3.21 |
| dep | rotated L=3 | 44.6 ms | 3.45 ms | 12.9 |
| dep | rotated L=5 | 55.9 ms | 5.45 ms | 10.3 |
| dep | rotated L=7 | 69.8 ms | 12.1 ms | 5.76 |
| dep | rotated L=9 | 84.6 ms | 23.3 ms | 3.63 |
| dep | rotated L=11 | 121 ms | 47 ms | 2.57 |
| dep | rotated L=13 | 181 ms | 76.2 ms | 2.37 |
| dep | rotated L=15 | 350 ms | 130 ms | 2.69 |
| dep | rotated L=17 | 465 ms | 197 ms | 2.36 |
| dep | rotated L=19 | 612 ms | 304 ms | 2.01 |
| dep | unrotated L=3 | 45.1 ms | 3.81 ms | 11.8 |
| dep | unrotated L=5 | 61.4 ms | 7.83 ms | 7.83 |
| dep | unrotated L=7 | 77.5 ms | 20.2 ms | 3.84 |
| dep | unrotated L=9 | 124 ms | 47.3 ms | 2.62 |
| dep | unrotated L=11 | 291 ms | 90.4 ms | 3.22 |
| dep | unrotated L=13 | 431 ms | 169 ms | 2.55 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 7 ms | 146 us | 47.8 |
| biased | repetition L=9 | 7.29 ms | 195 us | 37.3 |
| biased | repetition L=27 | 8.79 ms | 681 us | 12.9 |
| biased | repetition L=81 | 19.5 ms | 4.06 ms | 4.81 |
| biased | rotated L=3 | 7.24 ms | 213 us | 33.9 |
| biased | rotated L=5 | 8.03 ms | 491 us | 16.3 |
| biased | rotated L=7 | 10.4 ms | 1.09 ms | 9.58 |
| biased | rotated L=9 | 14.2 ms | 2.01 ms | 7.08 |
| biased | rotated L=11 | 20.8 ms | 3.64 ms | 5.72 |
| biased | rotated L=13 | 29.6 ms | 5.94 ms | 4.98 |
| biased | rotated L=15 | 40.8 ms | 8.94 ms | 4.57 |
| biased | rotated L=17 | 62.8 ms | 12.8 ms | 4.9 |
| biased | rotated L=19 | 89.7 ms | 19.3 ms | 4.65 |
| biased | unrotated L=3 | 7.6 ms | 270 us | 28.1 |
| biased | unrotated L=5 | 8.9 ms | 681 us | 13.1 |
| biased | unrotated L=7 | 13.6 ms | 1.68 ms | 8.1 |
| biased | unrotated L=9 | 19.9 ms | 3.61 ms | 5.52 |
| biased | unrotated L=11 | 32.4 ms | 6.52 ms | 4.96 |
| biased | unrotated L=13 | 49.3 ms | 10.8 ms | 4.57 |
| dep | repetition L=3 | 7.07 ms | 445 us | 15.9 |
| dep | repetition L=9 | 7.54 ms | 204 us | 36.9 |
| dep | repetition L=27 | 9.79 ms | 617 us | 15.9 |
| dep | repetition L=81 | 30.7 ms | 4.12 ms | 7.46 |
| dep | rotated L=3 | 7.29 ms | 240 us | 30.4 |
| dep | rotated L=5 | 8.08 ms | 630 us | 12.8 |
| dep | rotated L=7 | 10.3 ms | 1.62 ms | 6.35 |
| dep | rotated L=9 | 13.2 ms | 3.23 ms | 4.09 |
| dep | rotated L=11 | 18.7 ms | 6.12 ms | 3.06 |
| dep | rotated L=13 | 24.8 ms | 10.2 ms | 2.45 |
| dep | rotated L=15 | 34.8 ms | 15.7 ms | 2.21 |
| dep | rotated L=17 | 47.6 ms | 23.4 ms | 2.04 |
| dep | rotated L=19 | 64 ms | 34.6 ms | 1.85 |
| dep | unrotated L=3 | 7.3 ms | 291 us | 25.1 |
| dep | unrotated L=5 | 8.63 ms | 961 us | 8.98 |
| dep | unrotated L=7 | 12 ms | 2.82 ms | 4.25 |
| dep | unrotated L=9 | 18.2 ms | 6.14 ms | 2.96 |
| dep | unrotated L=11 | 27.7 ms | 11.3 ms | 2.46 |
| dep | unrotated L=13 | 43.6 ms | 19.3 ms | 2.26 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.

Provisional timings: measured on a shared machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 3.23 (9 pts) | 2.68 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 2.87 (9 pts) | 3.09 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 2.84 (9 pts) | 3.04 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 3.48 (9 pts) | 2.68 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 3.01 (9 pts) | 3.17 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 3.10 (9 pts) | 2.83 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 3.41 (6 pts) | 2.85 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 3.03 (6 pts) | 3.25 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 3.02 (6 pts) | 3.17 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.55 (6 pts) | 2.79 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.09 (6 pts) | 3.37 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 3.12 (6 pts) | 2.99 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 1.92 (4 pts) | 1.68 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.67 (4 pts) | 1.84 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 1.79 (4 pts) | 1.81 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 2.16 (4 pts) | 1.00 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.29 (4 pts) | 1.77 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.91 (4 pts) | 1.33 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 3.46 (9 pts) | 2.79 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 2.95 (9 pts) | 3.26 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 2.91 (9 pts) | 3.23 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 3.39 (9 pts) | 2.65 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.82 (9 pts) | 3.34 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 3.09 (9 pts) | 2.74 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 3.65 (6 pts) | 2.93 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.09 (6 pts) | 3.44 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 3.06 (6 pts) | 3.34 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.49 (6 pts) | 2.69 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.00 (6 pts) | 3.44 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.10 (6 pts) | 2.87 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.89 (4 pts) | 1.73 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 1.77 (4 pts) | 1.88 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 1.85 (4 pts) | 1.92 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 2.19 (4 pts) | 1.19 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.46 (4 pts) | 1.78 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.92 (4 pts) | 1.46 (4 pts) |

Provisional timings: measured on a shared machine; to be re-run.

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
Run 2026-12-11T02:18:35 to 2026-12-11T02:59:10: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 1.0/1.0/1.0 at the start and 1.0/1.0/1.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit ea244249bd38. Timings provisional: measured on a shared machine, to be re-run.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit ea24424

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

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 569 us (557 us - 851 us) | 267 us (258 us - 277 us) | 0.469 |
| rotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.63 ms - 1.92 ms) | 1.09 ms (1.06 ms - 1.16 ms) | 0.626 |
| rotated L=7 d=3 dep1 p=0.001 | 4.19 ms (4.08 ms - 4.28 ms) | 3.37 ms (3.26 ms - 3.45 ms) | 0.805 |
| rotated L=9 d=3 dep1 p=0.001 | 8.83 ms (8.27 ms - 71.1 ms) | 7.52 ms (7.44 ms - 29.2 ms) | 0.851 |
| rotated L=11 d=3 dep1 p=0.001 | 15.5 ms (15.2 ms - 79.7 ms) | 33.1 ms (13.6 ms - 34.2 ms) | 2.14 |
| rotated L=13 d=3 dep1 p=0.001 | 92.2 ms (25.7 ms - 94.9 ms) | 45.7 ms (22.8 ms - 48.4 ms) | 0.495 |
| repetition L=3 d=3 dep1 p=0.001 | 238 us (230 us - 244 us) | 96.9 us (90.9 us - 112 us) | 0.408 |
| repetition L=5 d=3 dep1 p=0.001 | 423 us (416 us - 532 us) | 189 us (180 us - 292 us) | 0.448 |
| repetition L=9 d=3 dep1 p=0.001 | 1.05 ms (997 us - 1.38 ms) | 476 us (456 us - 515 us) | 0.451 |
| repetition L=13 d=3 dep1 p=0.001 | 1.87 ms (1.8 ms - 1.98 ms) | 1 ms (955 us - 1.05 ms) | 0.536 |
| repetition L=17 d=3 dep1 p=0.001 | 2.89 ms (2.88 ms - 2.95 ms) | 1.68 ms (1.64 ms - 1.8 ms) | 0.582 |
| repetition L=25 d=3 dep1 p=0.001 | 6.01 ms (5.85 ms - 72.3 ms) | 3.91 ms (3.86 ms - 3.98 ms) | 0.65 |
| unrotated L=3 d=3 dep1 p=0.001 | 794 us (687 us - 1.01 ms) | 382 us (378 us - 394 us) | 0.482 |
| unrotated L=5 d=3 dep1 p=0.001 | 2.49 ms (2.39 ms - 2.68 ms) | 2.07 ms (1.97 ms - 2.9 ms) | 0.831 |
| unrotated L=7 d=3 dep1 p=0.001 | 7.01 ms (6.93 ms - 73.6 ms) | 6.2 ms (6.06 ms - 27.2 ms) | 0.885 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 401 us (380 us - 566 us) | 2.4 ms (2.37 ms - 2.43 ms) | 6 |
| rotated L=5 d=3 dep1 p=0.001 | 1.27 ms (1.23 ms - 1.3 ms) | 13.9 ms (13.9 ms - 13.9 ms) | 11 |
| rotated L=7 d=3 dep1 p=0.001 | 4.45 ms (4.42 ms - 4.5 ms) | 51.9 ms (51.9 ms - 52.3 ms) | 11.7 |
| rotated L=9 d=3 dep1 p=0.001 | 23.2 ms (23.1 ms - 105 ms) | 163 ms (162 ms - 165 ms) | 7.01 |
| rotated L=11 d=3 dep1 p=0.001 | 66.1 ms (65.7 ms - 66.2 ms) | 459 ms (458 ms - 461 ms) | 6.95 |
| rotated L=13 d=3 dep1 p=0.001 | 154 ms (154 ms - 155 ms) | 1.13 s (1.12 s - 1.13 s) | 7.31 |
| repetition L=3 d=3 dep1 p=0.001 | 127 us (121 us - 144 us) | 439 us (435 us - 546 us) | 3.46 |
| repetition L=5 d=3 dep1 p=0.001 | 258 us (241 us - 285 us) | 1.35 ms (1.34 ms - 1.41 ms) | 5.23 |
| repetition L=9 d=3 dep1 p=0.001 | 491 us (477 us - 599 us) | 4.95 ms (4.92 ms - 5.01 ms) | 10.1 |
| repetition L=13 d=3 dep1 p=0.001 | 861 us (857 us - 908 us) | 11.7 ms (11.5 ms - 13.1 ms) | 13.6 |
| repetition L=17 d=3 dep1 p=0.001 | 1.66 ms (1.6 ms - 1.69 ms) | 22.5 ms (22.4 ms - 23.2 ms) | 13.5 |
| repetition L=25 d=3 dep1 p=0.001 | 13.4 ms (13.3 ms - 13.7 ms) | 65 ms (64.8 ms - 65.4 ms) | 4.85 |
| unrotated L=3 d=3 dep1 p=0.001 | 599 us (498 us - 618 us) | 3.95 ms (3.93 ms - 4.01 ms) | 6.59 |
| unrotated L=5 d=3 dep1 p=0.001 | 2.43 ms (2.4 ms - 2.58 ms) | 28.4 ms (28.3 ms - 28.4 ms) | 11.7 |
| unrotated L=7 d=3 dep1 p=0.001 | 22 ms (21.7 ms - 22.4 ms) | 129 ms (129 ms - 129 ms) | 5.87 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.36 ms (2.3 ms - 2.39 ms) | 7.43 ms (7.26 ms - 7.51 ms) | 3.14 |
| rotated L=5 d=3 dep1 p=0.001 | 9.08 ms (9.02 ms - 9.2 ms) | 39.3 ms (39 ms - 41.4 ms) | 4.33 |
| rotated L=7 d=3 dep1 p=0.001 | 25.3 ms (24.9 ms - 25.4 ms) | 130 ms (129 ms - 136 ms) | 5.12 |
| rotated L=9 d=3 dep1 p=0.001 | 60 ms (59.7 ms - 142 ms) | 348 ms (345 ms - 352 ms) | 5.81 |
| rotated L=11 d=3 dep1 p=0.001 | 131 ms (130 ms - 131 ms) | 811 ms (807 ms - 815 ms) | 6.21 |
| rotated L=13 d=3 dep1 p=0.001 | 294 ms (292 ms - 384 ms) | 2.1 s (1.77 s - 2.21 s) | 7.15 |
| repetition L=3 d=3 dep1 p=0.001 | 1.03 ms (930 us - 1.19 ms) | 1.51 ms (1.41 ms - 1.76 ms) | 1.47 |
| repetition L=5 d=3 dep1 p=0.001 | 1.89 ms (1.77 ms - 1.91 ms) | 4.18 ms (4.17 ms - 4.33 ms) | 2.22 |
| repetition L=9 d=3 dep1 p=0.001 | 4.58 ms (4.53 ms - 4.64 ms) | 14.4 ms (14.4 ms - 14.5 ms) | 3.14 |
| repetition L=13 d=3 dep1 p=0.001 | 8.98 ms (8.96 ms - 9.28 ms) | 32 ms (31.7 ms - 32.8 ms) | 3.56 |
| repetition L=17 d=3 dep1 p=0.001 | 15.9 ms (15.5 ms - 16 ms) | 59.9 ms (59.8 ms - 60 ms) | 3.78 |
| repetition L=25 d=3 dep1 p=0.001 | 35.3 ms (35.1 ms - 36 ms) | 154 ms (153 ms - 188 ms) | 4.36 |
| unrotated L=3 d=3 dep1 p=0.001 | 3.24 ms (3.18 ms - 3.26 ms) | 11.6 ms (11.5 ms - 11.8 ms) | 3.58 |
| unrotated L=5 d=3 dep1 p=0.001 | 15.3 ms (15.2 ms - 19.9 ms) | 72.7 ms (72.6 ms - 72.8 ms) | 4.76 |
| unrotated L=7 d=3 dep1 p=0.001 | 48.9 ms (48.8 ms - 70.4 ms) | 277 ms (277 ms - 277 ms) | 5.66 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 193 ns (193 ns - 197 ns) | 12.1 us (12 us - 12.5 us) | 62.3 |
| rotated L=5 d=3 dep1 p=0.001 | 1.02 us (1.01 us - 1.03 us) | 54.3 us (54.1 us - 54.6 us) | 53.1 |
| rotated L=7 d=3 dep1 p=0.001 | 3.07 us (3.06 us - 3.1 us) | 143 us (142 us - 147 us) | 46.5 |
| rotated L=9 d=3 dep1 p=0.001 | 7.98 us (7.85 us - 8.53 us) | 376 us (367 us - 390 us) | 47.2 |
| rotated L=11 d=3 dep1 p=0.001 | 15.1 us (14.9 us - 15.4 us) | 793 us (787 us - 796 us) | 52.5 |
| rotated L=13 d=3 dep1 p=0.001 | 28.8 us (28.7 us - 31.3 us) | 1.49 ms (1.47 ms - 1.57 ms) | 51.7 |
| repetition L=3 d=3 dep1 p=0.001 | 34 ns (33.7 ns - 36.4 ns) | 1.76 us (1.74 us - 1.79 us) | 51.8 |
| repetition L=5 d=3 dep1 p=0.001 | 99.8 ns (97.9 ns - 100 ns) | 7.67 us (7.64 us - 7.83 us) | 76.9 |
| repetition L=9 d=3 dep1 p=0.001 | 341 ns (341 ns - 346 ns) | 21 us (20.9 us - 21.3 us) | 61.6 |
| repetition L=13 d=3 dep1 p=0.001 | 766 ns (749 ns - 771 ns) | 41 us (40.9 us - 41.5 us) | 53.6 |
| repetition L=17 d=3 dep1 p=0.001 | 1.37 us (1.35 us - 1.42 us) | 68.7 us (68.1 us - 69 us) | 50.3 |
| repetition L=25 d=3 dep1 p=0.001 | 3.13 us (3.13 us - 3.17 us) | 159 us (158 us - 165 us) | 50.8 |
| unrotated L=3 d=3 dep1 p=0.001 | 297 ns (294 ns - 376 ns) | 16.2 us (16 us - 16.9 us) | 54.7 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.75 us (1.72 us - 1.76 us) | 95.3 us (95 us - 95.6 us) | 54.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 6.54 us (6.53 us - 6.56 us) | 277 us (276 us - 277 us) | 42.3 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 225 ns (225 ns - 226 ns) | 11.5 us (11.4 us - 11.7 us) | 51.2 |
| rotated L=5 d=3 dep1 p=0.001 | 1.12 us (1.12 us - 1.13 us) | 53.4 us (52.8 us - 54.1 us) | 47.5 |
| rotated L=7 d=3 dep1 p=0.001 | 3.37 us (3.36 us - 3.38 us) | 146 us (145 us - 146 us) | 43.4 |
| rotated L=9 d=3 dep1 p=0.001 | 8.54 us (8.46 us - 8.99 us) | 364 us (361 us - 368 us) | 42.6 |
| rotated L=11 d=3 dep1 p=0.001 | 15.8 us (15.7 us - 16 us) | 779 us (770 us - 794 us) | 49.3 |
| rotated L=13 d=3 dep1 p=0.001 | 30.4 us (30.3 us - 32.9 us) | 1.48 ms (1.43 ms - 1.53 ms) | 48.6 |
| repetition L=3 d=3 dep1 p=0.001 | 38.9 ns (38.8 ns - 40.9 ns) | 1.7 us (1.69 us - 1.71 us) | 43.7 |
| repetition L=5 d=3 dep1 p=0.001 | 116 ns (116 ns - 116 ns) | 6.93 us (6.88 us - 7.08 us) | 59.8 |
| repetition L=9 d=3 dep1 p=0.001 | 387 ns (386 ns - 389 ns) | 17.7 us (17.7 us - 17.9 us) | 45.8 |
| repetition L=13 d=3 dep1 p=0.001 | 843 ns (835 ns - 857 ns) | 39.8 us (39.6 us - 41 us) | 47.2 |
| repetition L=17 d=3 dep1 p=0.001 | 1.5 us (1.49 us - 1.55 us) | 65.6 us (65.2 us - 65.8 us) | 43.7 |
| repetition L=25 d=3 dep1 p=0.001 | 3.59 us (3.56 us - 3.6 us) | 150 us (149 us - 154 us) | 41.8 |
| unrotated L=3 d=3 dep1 p=0.001 | 339 ns (338 ns - 339 ns) | 15.8 us (15.4 us - 15.8 us) | 46.6 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.89 us (1.89 us - 1.9 us) | 91.6 us (90.6 us - 93.5 us) | 48.4 |
| unrotated L=7 d=3 dep1 p=0.001 | 7.03 us (6.97 us - 7.32 us) | 295 us (295 us - 296 us) | 42 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.09 ms (1.97 ms - 2.21 ms) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 7.57 ms (7.52 ms - 7.58 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 20.5 ms (20.4 ms - 20.5 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 43.3 ms (43.2 ms - 44.8 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 81.4 ms (80.7 ms - 173 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 138 ms (137 ms - 139 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 838 us (814 us - 1.17 ms) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 1.7 ms (1.66 ms - 1.82 ms) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 3.95 ms (3.93 ms - 3.98 ms) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 7.78 ms (7.71 ms - 8.9 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 12.9 ms (12.7 ms - 14 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 27 ms (26.9 ms - 27.3 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 2.79 ms (2.73 ms - 2.86 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 12.5 ms (12.4 ms - 12.6 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 35.6 ms (35.6 ms - 35.9 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 324 us (304 us - 366 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 979 us (957 us - 1.1 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 2.7 ms (2.6 ms - 2.7 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 5.69 ms (5.62 ms - 6.07 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 10.4 ms (10.4 ms - 10.5 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 17.7 ms (17.5 ms - 18.1 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 198 us (165 us - 280 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 211 us (201 us - 233 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 326 us (313 us - 352 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 494 us (474 us - 562 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 1.16 ms (699 us - 3.83 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.28 ms (1.28 ms - 1.39 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 414 us (398 us - 433 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.61 ms (1.59 ms - 1.71 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 4.81 ms (4.69 ms - 4.94 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 27 ns (24.1 ns - 28.4 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 144 ns (141 ns - 146 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 379 ns (378 ns - 382 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 805 ns (802 ns - 809 ns) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 1.48 us (1.48 us - 1.48 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 2.48 us (2.46 us - 2.49 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 9.34 ns (9.18 ns - 9.38 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 17.5 ns (17.3 ns - 17.9 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 73.6 ns (73.1 ns - 74 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 144 ns (143 ns - 145 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 240 ns (239 ns - 247 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 506 ns (505 ns - 512 ns) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 49.3 ns (49.1 ns - 49.5 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 233 ns (232 ns - 234 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 667 ns (662 ns - 669 ns) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.63 ms - 1.92 ms) | 1.09 ms (1.06 ms - 1.16 ms) | 0.626 |
| rotated L=5 d=5 dep1 p=0.001 | 1.79 ms (1.65 ms - 1.81 ms) | 1.16 ms (1.09 ms - 1.24 ms) | 0.649 |
| rotated L=5 d=7 dep1 p=0.001 | 1.76 ms (1.61 ms - 1.9 ms) | 1.12 ms (1.1 ms - 1.18 ms) | 0.637 |
| rotated L=5 d=11 dep1 p=0.001 | 1.87 ms (1.63 ms - 1.9 ms) | 1.12 ms (1.1 ms - 1.19 ms) | 0.597 |
| rotated L=5 d=13 dep1 p=0.001 | 1.76 ms (1.67 ms - 1.83 ms) | 1.13 ms (1.1 ms - 1.43 ms) | 0.644 |
| rotated L=5 d=31 dep1 p=0.001 | 1.75 ms (1.64 ms - 1.82 ms) | 1.18 ms (1.17 ms - 1.2 ms) | 0.675 |
| rotated L=5 d=127 dep1 p=0.001 | 1.76 ms (1.65 ms - 1.85 ms) | 2.51 ms (2.48 ms - 2.6 ms) | 1.43 |
| rotated L=5 d=257 dep1 p=0.001 | 1.75 ms (1.69 ms - 1.78 ms) | 8.42 ms (8.39 ms - 8.47 ms) | 4.8 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.75 ms (1.67 ms - 1.83 ms) | 140 ms (139 ms - 141 ms) | 80.2 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.81 ms (1.66 ms - 1.85 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.79 ms (1.69 ms - 1.83 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.79 ms (1.72 ms - 1.88 ms) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.27 ms (1.23 ms - 1.3 ms) | 13.9 ms (13.9 ms - 13.9 ms) | 11 |
| rotated L=5 d=5 dep1 p=0.001 | 1.28 ms (1.24 ms - 1.3 ms) | 14.8 ms (14.7 ms - 14.9 ms) | 11.6 |
| rotated L=5 d=7 dep1 p=0.001 | 1.26 ms (1.23 ms - 1.37 ms) | 15.5 ms (15.5 ms - 15.6 ms) | 12.3 |
| rotated L=5 d=11 dep1 p=0.001 | 1.31 ms (1.25 ms - 1.4 ms) | 16.1 ms (16 ms - 16.2 ms) | 12.2 |
| rotated L=5 d=13 dep1 p=0.001 | 1.27 ms (1.25 ms - 1.37 ms) | 16.5 ms (16.3 ms - 16.6 ms) | 13 |
| rotated L=5 d=31 dep1 p=0.001 | 1.25 ms (1.24 ms - 1.33 ms) | 18.4 ms (18.3 ms - 18.5 ms) | 14.7 |
| rotated L=5 d=127 dep1 p=0.001 | 1.3 ms (1.23 ms - 1.33 ms) | 21.3 ms (21.1 ms - 21.6 ms) | 16.3 |
| rotated L=5 d=257 dep1 p=0.001 | 1.28 ms (1.25 ms - 1.33 ms) | 19.8 ms (19.7 ms - 19.9 ms) | 15.4 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.31 ms (1.25 ms - 1.34 ms) | 22.9 ms (22.8 ms - 23 ms) | 17.5 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.33 ms (1.28 ms - 1.43 ms) | 24.7 ms (24.4 ms - 25.1 ms) | 18.6 |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.36 ms (1.31 ms - 1.51 ms) | 31.2 ms (31.1 ms - 31.4 ms) | 22.9 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.38 ms (1.31 ms - 1.41 ms) | 53.4 ms (53.2 ms - 54 ms) | 38.6 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 9.08 ms (9.02 ms - 9.2 ms) | 39.3 ms (39 ms - 41.4 ms) | 4.33 |
| rotated L=5 d=5 dep1 p=0.001 | 8.95 ms (8.95 ms - 9.01 ms) | 40.7 ms (40.5 ms - 40.8 ms) | 4.54 |
| rotated L=5 d=7 dep1 p=0.001 | 9.05 ms (8.98 ms - 9.15 ms) | 41.4 ms (40.5 ms - 42.6 ms) | 4.57 |
| rotated L=5 d=11 dep1 p=0.001 | 9.05 ms (9.03 ms - 9.23 ms) | 42.2 ms (42.1 ms - 42.4 ms) | 4.66 |
| rotated L=5 d=13 dep1 p=0.001 | 9.03 ms (9.01 ms - 9.37 ms) | 43.9 ms (43.9 ms - 44.5 ms) | 4.86 |
| rotated L=5 d=31 dep1 p=0.001 | 8.94 ms (8.89 ms - 8.95 ms) | 53.4 ms (53 ms - 55.6 ms) | 5.98 |
| rotated L=5 d=127 dep1 p=0.001 | 9.02 ms (8.96 ms - 9.13 ms) | 199 ms (199 ms - 200 ms) | 22.1 |
| rotated L=5 d=257 dep1 p=0.001 | 9.02 ms (8.97 ms - 9.08 ms) | 677 ms (676 ms - 680 ms) | 75 |
| rotated L=5 d=1031 dep1 p=0.001 | 9.05 ms (8.95 ms - 9.1 ms) | 10.2 s (10.1 s - 10.2 s) | 1.13e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 9.16 ms (9 ms - 9.25 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.23 ms (9.15 ms - 9.41 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.16 ms (9.07 ms - 9.88 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.02 us (1.01 us - 1.03 us) | 54.3 us (54.1 us - 54.6 us) | 53.1 |
| rotated L=5 d=5 dep1 p=0.001 | 1.01 us (1 us - 1.01 us) | 52.8 us (52.1 us - 53 us) | 52.5 |
| rotated L=5 d=7 dep1 p=0.001 | 1.01 us (1 us - 1.03 us) | 51.9 us (51.9 us - 52.1 us) | 51.2 |
| rotated L=5 d=11 dep1 p=0.001 | 1.02 us (1.01 us - 1.02 us) | 52.9 us (52.4 us - 54.1 us) | 51.9 |
| rotated L=5 d=13 dep1 p=0.001 | 1.01 us (1 us - 1.04 us) | 53 us (52.2 us - 53.7 us) | 52.3 |
| rotated L=5 d=31 dep1 p=0.001 | 1.02 us (1.02 us - 1.02 us) | 54.6 us (54 us - 55.1 us) | 53.6 |
| rotated L=5 d=127 dep1 p=0.001 | 1.01 us (1.01 us - 1.03 us) | 60.4 us (59.2 us - 61.1 us) | 59.5 |
| rotated L=5 d=257 dep1 p=0.001 | 1.03 us (1.03 us - 1.04 us) | 133 us (133 us - 134 us) | 129 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.06 us (1.03 us - 1.07 us) | 2.53 ms (2.53 ms - 2.58 ms) | 2.4e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.06 us (1.05 us - 1.06 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.07 us (1.06 us - 1.08 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.06 us (1.06 us - 1.09 us) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 1.12 us (1.12 us - 1.13 us) | 53.4 us (52.8 us - 54.1 us) | 47.5 |
| rotated L=5 d=5 dep1 p=0.001 | 1.14 us (1.12 us - 1.14 us) | 51.5 us (51.4 us - 51.8 us) | 45.1 |
| rotated L=5 d=7 dep1 p=0.001 | 1.15 us (1.13 us - 1.17 us) | 50.9 us (50.6 us - 51.9 us) | 44.2 |
| rotated L=5 d=11 dep1 p=0.001 | 1.11 us (1.1 us - 1.14 us) | 46.5 us (45.1 us - 47 us) | 41.9 |
| rotated L=5 d=13 dep1 p=0.001 | 1.14 us (1.13 us - 1.15 us) | 51.5 us (51.2 us - 52.5 us) | 45.1 |
| rotated L=5 d=31 dep1 p=0.001 | 1.14 us (1.13 us - 1.14 us) | 52.6 us (52.4 us - 53.7 us) | 46.3 |
| rotated L=5 d=127 dep1 p=0.001 | 1.13 us (1.13 us - 1.15 us) | 59.2 us (58.3 us - 59.9 us) | 52.4 |
| rotated L=5 d=257 dep1 p=0.001 | 1.15 us (1.14 us - 1.16 us) | 135 us (131 us - 139 us) | 117 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.16 us (1.14 us - 1.18 us) | 2.54 ms (2.53 ms - 2.55 ms) | 2.18e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.19 us (1.18 us - 1.19 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.22 us (1.21 us - 1.23 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.19 us (1.18 us - 1.2 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 7.57 ms (7.52 ms - 7.58 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 7.62 ms (7.58 ms - 7.68 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 7.57 ms (7.55 ms - 7.62 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 7.52 ms (7.49 ms - 7.73 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 7.58 ms (7.53 ms - 7.71 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 7.64 ms (7.54 ms - 7.69 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 7.6 ms (7.57 ms - 7.77 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 7.58 ms (7.54 ms - 7.61 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 8.09 ms (7.61 ms - 8.38 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 7.81 ms (7.71 ms - 7.93 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.8 ms (7.77 ms - 7.97 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.89 ms (7.82 ms - 8.17 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 979 us (957 us - 1.1 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 979 us (972 us - 1.07 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 1.02 ms (963 us - 1.05 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 1.03 ms (979 us - 1.19 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 1e+03 us (971 us - 1.13 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 1.02 ms (973 us - 1.09 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 989 us (973 us - 1.08 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 1.03 ms (989 us - 1.07 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 1.01 ms (973 us - 1.22 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 1.07 ms (1.01 ms - 1.11 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.07 ms (1.01 ms - 1.2 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.02 ms (992 us - 1.09 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 144 ns (141 ns - 146 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 138 ns (137 ns - 139 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 137 ns (135 ns - 138 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 135 ns (134 ns - 135 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 135 ns (134 ns - 137 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 135 ns (133 ns - 136 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 134 ns (134 ns - 135 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 190 ns (188 ns - 190 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 193 ns (192 ns - 194 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 299 ns (295 ns - 302 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 300 ns (297 ns - 309 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 299 ns (299 ns - 300 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 851 ns (842 ns - 859 ns) | 17.2 us (17 us - 17.4 us) | 20.2 |
| rotated L=5 d=257 none | 858 ns (851 ns - 879 ns) | 17.7 us (17.6 us - 18.5 us) | 20.6 |
| rotated L=5 d=65537 none | 876 ns (863 ns - 905 ns) | 17.5 us (17.4 us - 17.7 us) | 20 |
| rotated L=5 d=1000003 none | 882 ns (857 ns - 888 ns) | 17.2 us (16.8 us - 17.5 us) | 19.5 |
| rotated L=5 d=2147483629 none | 884 ns (878 ns - 895 ns) | 17.4 us (17.2 us - 17.7 us) | 19.7 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 957 ns (952 ns - 968 ns) | 15.5 us (15.4 us - 16.1 us) | 16.2 |
| rotated L=5 d=257 none | 988 ns (973 ns - 1.01 us) | 17.1 us (16.2 us - 18.2 us) | 17.3 |
| rotated L=5 d=65537 none | 999 ns (994 ns - 1.03 us) | 16.4 us (16.2 us - 17.1 us) | 16.4 |
| rotated L=5 d=1000003 none | 1.02 us (1.01 us - 1.02 us) | 16.5 us (16.3 us - 16.6 us) | 16.1 |
| rotated L=5 d=2147483629 none | 1.03 us (1.02 us - 1.05 us) | 16.1 us (16.1 us - 16.3 us) | 15.7 |


### First calls

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 776 us | 88.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 2.62 ms | 89.3 ms |
| rotated L=7 d=3 dep1 p=0.001 | 5.53 ms | 89.9 ms |
| rotated L=9 d=3 dep1 p=0.001 | 10.6 ms | 96.4 ms |
| rotated L=11 d=3 dep1 p=0.001 | 18.5 ms | 100 ms |
| rotated L=13 d=3 dep1 p=0.001 | 30.3 ms | 110 ms |
| repetition L=3 d=3 dep1 p=0.001 | 530 us | 89.7 ms |
| repetition L=5 d=3 dep1 p=0.001 | 636 us | 86.6 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.31 ms | 87.4 ms |
| repetition L=13 d=3 dep1 p=0.001 | 2.72 ms | 88.8 ms |
| repetition L=17 d=3 dep1 p=0.001 | 3.89 ms | 87 ms |
| repetition L=25 d=3 dep1 p=0.001 | 7.38 ms | 88.8 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 937 us | 87.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 3.51 ms | 91.6 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 9.19 ms | 94.8 ms |

**tableau_run**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 122 ms | 110 ms |
| rotated L=5 d=3 dep1 p=0.001 | 195 ms | 116 ms |
| rotated L=7 d=3 dep1 p=0.001 | 129 ms | 183 ms |
| rotated L=9 d=3 dep1 p=0.001 | 142 ms | 264 ms |
| rotated L=11 d=3 dep1 p=0.001 | 255 ms | 580 ms |
| rotated L=13 d=3 dep1 p=0.001 | 363 ms | 1.31 s |
| repetition L=3 d=3 dep1 p=0.001 | 101 ms | 106 ms |
| repetition L=5 d=3 dep1 p=0.001 | 111 ms | 104 ms |
| repetition L=9 d=3 dep1 p=0.001 | 116 ms | 108 ms |
| repetition L=13 d=3 dep1 p=0.001 | 186 ms | 115 ms |
| repetition L=17 d=3 dep1 p=0.001 | 201 ms | 124 ms |
| repetition L=25 d=3 dep1 p=0.001 | 211 ms | 193 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 122 ms | 109 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 201 ms | 164 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 209 ms | 272 ms |

**frame_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 25.8 ms | 7.99 ms |
| rotated L=5 d=3 dep1 p=0.001 | 31.7 ms | 39.7 ms |
| rotated L=7 d=3 dep1 p=0.001 | 49.1 ms | 133 ms |
| rotated L=9 d=3 dep1 p=0.001 | 89.8 ms | 358 ms |
| rotated L=11 d=3 dep1 p=0.001 | 184 ms | 879 ms |
| rotated L=13 d=3 dep1 p=0.001 | 404 ms | 2.06 s |
| repetition L=3 d=3 dep1 p=0.001 | 41.3 ms | 1.62 ms |
| repetition L=5 d=3 dep1 p=0.001 | 25.9 ms | 4.38 ms |
| repetition L=9 d=3 dep1 p=0.001 | 124 ms | 14.8 ms |
| repetition L=13 d=3 dep1 p=0.001 | 30.9 ms | 32.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 39.6 ms | 61.4 ms |
| repetition L=25 d=3 dep1 p=0.001 | 66.7 ms | 159 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 25.7 ms | 11.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 38.8 ms | 74.5 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 83.4 ms | 322 ms |

**frame_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.29 ms | 7.58 ms |
| rotated L=5 d=3 dep1 p=0.001 | 8.87 ms | 39.9 ms |
| rotated L=7 d=3 dep1 p=0.001 | 25 ms | 132 ms |
| rotated L=9 d=3 dep1 p=0.001 | 59.4 ms | 349 ms |
| rotated L=11 d=3 dep1 p=0.001 | 127 ms | 831 ms |
| rotated L=13 d=3 dep1 p=0.001 | 284 ms | 1.79 s |
| repetition L=3 d=3 dep1 p=0.001 | 937 us | 1.56 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.85 ms | 4.28 ms |
| repetition L=9 d=3 dep1 p=0.001 | 4.5 ms | 14.7 ms |
| repetition L=13 d=3 dep1 p=0.001 | 9.28 ms | 32.2 ms |
| repetition L=17 d=3 dep1 p=0.001 | 15.5 ms | 60.8 ms |
| repetition L=25 d=3 dep1 p=0.001 | 34.9 ms | 155 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3.21 ms | 11.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 14.9 ms | 73.9 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 49 ms | 280 ms |

**measure_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 4.93 ms | 7.46 ms |
| rotated L=5 d=3 dep1 p=0.001 | 11.6 ms | 39 ms |
| rotated L=7 d=3 dep1 p=0.001 | 27.2 ms | 128 ms |
| rotated L=9 d=3 dep1 p=0.001 | 61.5 ms | 353 ms |
| rotated L=11 d=3 dep1 p=0.001 | 141 ms | 811 ms |
| rotated L=13 d=3 dep1 p=0.001 | 280 ms | 1.86 s |
| repetition L=3 d=3 dep1 p=0.001 | 3.2 ms | 1.71 ms |
| repetition L=5 d=3 dep1 p=0.001 | 4.3 ms | 4.3 ms |
| repetition L=9 d=3 dep1 p=0.001 | 7.01 ms | 14.3 ms |
| repetition L=13 d=3 dep1 p=0.001 | 12 ms | 31.3 ms |
| repetition L=17 d=3 dep1 p=0.001 | 17.8 ms | 59.6 ms |
| repetition L=25 d=3 dep1 p=0.001 | 37.1 ms | 155 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 5.69 ms | 11.6 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 19 ms | 72.5 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 50.4 ms | 277 ms |

**dem**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 7.82 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 109 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 51.5 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 90.5 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 148 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 6.4 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 7.53 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 9.99 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 14.1 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 19.4 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 34.4 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 8.8 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 19.3 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 43.8 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.81 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 7.72 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 9.62 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 12.7 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 17.7 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 24.8 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 6.33 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 6.66 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 6.61 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 7.06 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 7.6 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 7.85 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 6.91 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 8.55 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 11.6 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 33.3 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 52.2 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 97.6 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 164 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 265 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 423 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 29.8 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 31.7 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 37.7 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 45.2 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 61 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 91.6 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 39.1 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 68.1 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 134 us | not supported |

**build**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 2.46 ms | 87.7 ms |
| rotated L=5 d=7 dep1 p=0.001 | 2.45 ms | 93.8 ms |
| rotated L=5 d=11 dep1 p=0.001 | 2.64 ms | 86.4 ms |
| rotated L=5 d=13 dep1 p=0.001 | 2.65 ms | 89.2 ms |
| rotated L=5 d=31 dep1 p=0.001 | 2.55 ms | 87.8 ms |
| rotated L=5 d=127 dep1 p=0.001 | 2.54 ms | 93.5 ms |
| rotated L=5 d=257 dep1 p=0.001 | 2.49 ms | 95.9 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 2.5 ms | 241 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 2.57 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 2.6 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 2.61 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 193 ms | 118 ms |
| rotated L=5 d=7 dep1 p=0.001 | 196 ms | 118 ms |
| rotated L=5 d=11 dep1 p=0.001 | 197 ms | 122 ms |
| rotated L=5 d=13 dep1 p=0.001 | 195 ms | 122 ms |
| rotated L=5 d=31 dep1 p=0.001 | 194 ms | 122 ms |
| rotated L=5 d=127 dep1 p=0.001 | 196 ms | 124 ms |
| rotated L=5 d=257 dep1 p=0.001 | 204 ms | 121 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 195 ms | 126 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 193 ms | 160 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 199 ms | 163 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 201 ms | 185 ms |

**frame_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 31.3 ms | 40.8 ms |
| rotated L=5 d=7 dep1 p=0.001 | 31.8 ms | 41.4 ms |
| rotated L=5 d=11 dep1 p=0.001 | 32.1 ms | 43.1 ms |
| rotated L=5 d=13 dep1 p=0.001 | 31.7 ms | 45.2 ms |
| rotated L=5 d=31 dep1 p=0.001 | 31.3 ms | 54.2 ms |
| rotated L=5 d=127 dep1 p=0.001 | 31.5 ms | 202 ms |
| rotated L=5 d=257 dep1 p=0.001 | 31.4 ms | 676 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 31.3 ms | 10.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 31.4 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 32 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 32.8 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 8.89 ms | 40.4 ms |
| rotated L=5 d=7 dep1 p=0.001 | 9.09 ms | 43.2 ms |
| rotated L=5 d=11 dep1 p=0.001 | 9.14 ms | 42.7 ms |
| rotated L=5 d=13 dep1 p=0.001 | 8.95 ms | 44.5 ms |
| rotated L=5 d=31 dep1 p=0.001 | 8.86 ms | 53.7 ms |
| rotated L=5 d=127 dep1 p=0.001 | 8.92 ms | 200 ms |
| rotated L=5 d=257 dep1 p=0.001 | 8.92 ms | 678 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 9.18 ms | 10.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 9.03 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.03 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.39 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 11.5 ms | 39.9 ms |
| rotated L=5 d=7 dep1 p=0.001 | 12 ms | 40.8 ms |
| rotated L=5 d=11 dep1 p=0.001 | 11.6 ms | 42.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 11.3 ms | 43.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 11.5 ms | 54 ms |
| rotated L=5 d=127 dep1 p=0.001 | 11.5 ms | 200 ms |
| rotated L=5 d=257 dep1 p=0.001 | 11.4 ms | 678 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 11.5 ms | 10.3 s |
| rotated L=5 d=65537 dep1 p=0.001 | 12 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 15 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 11.5 ms | memory |

**dem**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 14 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 14.1 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 13.9 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 14.8 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 14 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 14.2 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 14 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 14.4 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 14.5 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 14.4 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 7.77 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 7.71 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 7.94 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 8.02 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 7.78 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 7.66 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 7.72 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 7.87 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 7.93 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.83 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.96 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 51 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 56.4 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 54.8 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 55.3 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 51.2 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 54.7 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 53.5 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 52.8 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 57.3 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 56.7 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 52.8 us | not supported |


### Tableau run in detail

Provisional timings: measured on a shared machine; to be re-run.

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 112 us | 2.33 ms | 456 us |
| rotated L=3 d=65537 none | 33 | int64 | 145 us | 3.73 ms | 489 us |
| rotated L=3 d=1000003 none | 33 | int64 | 123 us | 4.86 ms | 487 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 123 us | 9.33 ms | 502 us |
| repetition L=3 d=65537 none | 9 | int64 | 19.5 us | 764 us | 197 us |
| unrotated L=3 d=65537 none | 49 | int64 | 213 us | 6.36 ms | 732 us |
| repetition L=3 d=1000003 none | 9 | int64 | 19.1 us | 1.07 ms | 205 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 219 us | 8.49 ms | 811 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 21.8 us | 2.5 ms | 213 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 223 us | 15.7 ms | 736 us |
| rotated L=7 d=65537 none | 385 | int64 | 13.9 ms | 77.4 ms | 10.1 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 14 ms | 101 ms | 9.61 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 14.3 ms | 178 ms | 9.97 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 109 us | 2.39 ms | 755 us |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.28 ms | 12.6 ms | 2.62 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 9.33 ms | 42.9 ms | 9.25 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 43.1 ms | 122 ms | 25.3 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 165 ms | 293 ms | 150 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 494 ms | 635 ms | 165 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 16.7 us | 422 us | 250 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 47.5 us | 1.3 ms | 341 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 229 us | 4.7 ms | 861 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 835 us | 10.5 ms | 1.91 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.34 ms | 20.1 ms | 4.66 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 11.1 ms | 54.2 ms | 16.6 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 192 us | 3.77 ms | 660 us |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 3.65 ms | 24.6 ms | 4.51 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 28.8 ms | 100 ms | 24 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.34 ms | 13.4 ms | 2.6 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.27 ms | 14.2 ms | 2.62 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.26 ms | 14.9 ms | 2.65 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.26 ms | 15.3 ms | 2.51 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.33 ms | 17.1 ms | 2.57 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.26 ms | 20.2 ms | 2.55 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.31 ms | 18.4 ms | 2.61 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.34 ms | 21.7 ms | 2.61 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.56 ms | 23 ms | 2.66 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 1.52 ms | 29.8 ms | 2.66 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.52 ms | 52.5 ms | 2.73 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.

Provisional timings: measured on a shared machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 3.13 (6 pts) | 3.60 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 4.19 (6 pts) | 4.18 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 3.24 (6 pts) | 3.78 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.41 (6 pts) | 3.28 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.34 (6 pts) | 3.30 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 2.87 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 2.76 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 3.06 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.52 (6 pts) | 1.74 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 1.94 (6 pts) | 2.33 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.67 (6 pts) | 2.17 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 2.13 (6 pts) | 2.04 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.12 (6 pts) | 2.05 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 1.63 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 0.97 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.95 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 2.54 (3 pts) | 3.29 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 4.13 (3 pts) | 4.10 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.19 (3 pts) | 3.73 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.64 (3 pts) | 3.36 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.56 (3 pts) | 3.46 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 3.00 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 2.87 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.07 (3 pts) | - |

Provisional timings: measured on a shared machine; to be re-run.

| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | 0.00 (12 pts) | 0.72 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | 0.00 (12 pts) | 0.06 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | 0.00 (12 pts) | 0.89 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | 0.00 (12 pts) | 0.51 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | 0.00 (12 pts) | 0.51 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.05 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.00 (5 pts) | 0.00 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.00 (5 pts) | 0.00 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

Provisional timings: measured on a shared machine; to be re-run.

![time against L](compare/results/quickqudits_L.png)

![time against q](compare/results/quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')
<!-- END suite:quickqudits -->
