# sdim compared with stim, xtim and QuickQudits

This report runs the same circuits through sdim and three other simulators and compares the
results. stim and xtim are qubit simulators, so they are compared at q = 2. QuickQudits handles
prime q, so it is compared at prime q up to 2147483629. For each tool, the report checks that
it agrees with sdim statistically and times every step under the same rules.

On 2026-12-15 UTC we ran the full comparison on an exclusive Perlmutter CPU node.
Each adapter ran alone on logical CPU 0, one thread at a time. The four suite sections
use the unmodified runner and the installed b9 native wheel. From the extracted b9 archive,
with the source package moved **outside** the checkout so it cannot shadow the wheel:

```bash
export PATH=/tmp/sdim-bench-wp76/b9/bin:$PATH
export PYTHONPATH=$PWD:$PWD/shepherd/src
export COMPARE_PYTHON_STIM=/tmp/sdim-bench/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/tmp/sdim-bench/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/tmp/sdim-bench/venv-qq/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 TZ=UTC
python -P -c 'import sdim, sdim._native, sys; print(sdim.__file__); assert sdim.__file__.startswith(sys.prefix + "/lib/python3.12/site-packages/")'
flock /tmp/sdim-bench.lock taskset -c 0 python benchmarks/compare/run.py --quiet-machine --timeout 600
```

A tool whose Python is not given gets the status `unavailable` in every cell.

A full run rewrites the sections between the `BEGIN suite` and `END suite` markers below. The
rest of this file (summary, method, deviations) is written by hand. `--report-only
--update-report` rebuilds the tables from the summaries in `compare/results/` without running
anything. See
[`compare/README.md`](compare/README.md) for the harness, its options and how each tool's
environment is installed. The generated sections and the suite titles keep the harness's names, d
for the qudit dimension and L for the code distance; the hand-written parts write q and d.

## Summary

**Correctness.** Every comparison agrees:

- sdim agrees with stim and with xtim at q = 2 on detector and observable statistics and on its
  detector error models, mechanism by mechanism. It also agrees with stim on logical error rates
  with the same decoder (xtim has no decoder).
- sdim agrees with QuickQudits at q = 3, 5, 7, 257 and 1031 on detector and measurement
  statistics.
- Both sdim and QuickQudits give deterministic noiseless circuits up to q = 2147483629.

The table under "Correctness at a glance" gives the error bars.

**Speed.** Strict counts of comparable speed cells, not a claim of statistical
significance. Lower is better: all ratios here are sdim / other. We use the default API,
the faster warm Stim sampler format, and Stim's packed first call. A first call includes
startup work and uses 16 shots for sampling or decoding, not the warm batch size.

| Other | Step | Warm wins / compared | Warm ratio range | First-call losses |
|---|---|---:|---:|---:|
| stim | build | 24/24 | 0.454-0.908 | 10 |
| stim | dem | 24/24 | 0.086-0.569 | 2 |
| stim | frame_compile | 0/24 | 2.79-10.43 | 24 |
| stim | frame_sample | 24/24 | 0.073-0.524 | 24 |
| stim | dem_compile | 15/24 | 0.466-2.14 | 11 |
| stim | dem_sample | 24/24 | 0.056-0.139 | 1 |
| stim | decoder_compile | 22/24 | 0.155-1.62 | 11 |
| stim | decode | 19/24 | 0.475-1.29 | 20 |
| xtim | build | 38/38 | 0.575-0.970 | 8 |
| xtim | dem | 38/38 | 0.224-0.727 | 20 |
| xtim | frame_compile | 38/38 | 0.013-0.701 | 27 |
| xtim | frame_sample | 2/38 | 0.942-5.65 | 25 |
| xtim | dem_compile | 35/38 | 0.194-1.40 | 10 |
| xtim | dem_sample | 2/38 | 0.505-5.66 | 8 |
| QuickQudits | build | 23/23 | 0.0032-0.460 | 0 |
| QuickQudits | tableau_run | 26/26 | 0.011-0.139 | 0 |
| QuickQudits | frame_compile | 23/23 | 0.000022-0.039 | 4 |
| QuickQudits | frame_sample | 28/28 | 0.000071-0.011 | 5 |
| QuickQudits | measure_sample | 28/28 | 0.00050-0.082 | 0 |

Stim wins every circuit-sampler setup, but sdim wins every warm sampling comparison
against Stim. Against xtim the direction reverses: circuit setup is faster for sdim,
but each sampler loses 36 of 38 warm comparisons. QuickQudits wins no comparable warm
cell but does win nine first calls. Missing, unsupported and memory-limited cells are
not wins. The QuickQudits detail tables below use the **inverse** ratio.

The optional `fast=True` decoder is separate. It loses 2 of 24 warm builds and 9 of
24 warm decode cells to Stim + PyMatching (12 and 18 first calls respectively).
It can choose different corrections on minimum-weight ties.

### One noiseless tableau shot

Both sdim paths construct a Program on the same gate list, excluding unused initial
resets. `simulate(shots=1)` builds MeasurementResult objects; `sample_measurements(1,
method="tableau")` returns a NumPy array. The adapter times the latter on a freshly
translated circuit, not the object whose operations were read to check the default
results. The seeded M columns matched in all 26 speed jobs. The table uses medians of
five in microseconds, from `tableau_run` and its raw `extra.array_values_s`.

| Fresh ancillas, dep1 sweep (noise removed) | Dimension | Default | Array | QuickQudits |
|---|---:|---:|---:|---:|
| rotated d=3 | 3 | 136.27 | 125.27 | 4491.5 |
| rotated d=5 | 3 | 612.91 | 547.06 | 24098 |
| rotated d=7 | 3 | 5827.7 | 5626.3 | 84361 |
| rotated d=9 | 3 | 22820 | 19212 | 2.4824e+05 |
| rotated d=11 | 3 | 71841 | 70847 | 6.2779e+05 |
| rotated d=13 | 3 | 2.0768e+05 | 2.065e+05 | 1.4931e+06 |
| repetition d=3 | 3 | 80.927 | 80.074 | 864.19 |
| repetition d=5 | 3 | 95.084 | 84.804 | 2584 |
| repetition d=9 | 3 | 169.35 | 134.11 | 9036.3 |
| repetition d=13 | 3 | 373.11 | 299.21 | 21111 |
| repetition d=17 | 3 | 862.46 | 1529.6 | 37899 |
| repetition d=25 | 3 | 5836.1 | 5287 | 1.0323e+05 |
| unrotated d=3 | 3 | 179.45 | 165.62 | 7218.1 |
| unrotated d=5 | 3 | 1408.1 | 1306.8 | 48229 |
| unrotated d=7 | 3 | 17313 | 15475 | 2.0106e+05 |
| rotated d=5 | 5 | 615.28 | 551.88 | 25596 |
| rotated d=5 | 7 | 609.99 | 550.94 | 26784 |
| rotated d=5 | 11 | 613.61 | 548.37 | 28291 |
| rotated d=5 | 13 | 613.01 | 547.3 | 28620 |
| rotated d=5 | 31 | 616.04 | 649.52 | 32277 |
| rotated d=5 | 127 | 626.61 | 556.92 | 37254 |
| rotated d=5 | 257 | 641.84 | 574.49 | 33568 |
| rotated d=5 | 1031 | 644.36 | 580.45 | 39683 |
| rotated d=5 | 65537 | 671.34 | 598.1 | 34979 |
| rotated d=5 | 1000003 | 660.51 | 590.55 | 45585 |
| rotated d=5 | 2147483629 | 823.65 | 750.07 | 78352 |

## Correctness at a glance

The statistics checks are two-proportion z-tests of sdim against the other tool on:
- every detector's and observable's non-zero rate,
- every pair's joint non-zero rate,
- at 2 < q <= 16, every non-zero value of every detector,
- at q > 2, the joint values of every pair: the rate of D_i + c D_j != 0 (mod q), for every c in
  1..q-1 at q <= 16 and for c = 1, -1 and 2 at larger q. These catch a sign or joint-value error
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
| sdim circuit sampler vs sdim DEM sampler (suite `sdim`) | 54 circuits: repetition, rotated, unrotated at d = 3; q = 2, 3, 5, 7, 65537, 2147483629; noise dep, biased, dep1; p = 0.01 | 54 of 54 agree over 75,978 tests; largest \|z\| / threshold 0.87 (see below) | 10^6 | resolution 2.9e-4 to 5.9e-4 (detectable 1.8e-3 to 4.1e-3) |
| The same, rerun of the closest circuit (repetition d = 3, q = 2, biased) with 11 seeds | 1 circuit | 11 of 11 agree; largest \|z\| / threshold 0.75 | 4 x 10^6 | resolution 1.4e-4 (detectable 8.9e-4) |
| sdim vs stim, statistics (3 pairs: frame/frame, DEM/DEM, sdim DEM/stim frame) | 18 circuits: 3 codes x 3 noises at d = 3 and 5, p = 0.01 | 54 of 54 agree; largest \|z\| 4.74 over 261,720 tests (global threshold 5.89) | 10^7 at d = 3, 10^6 at d = 5 | d = 3: resolution 0.9e-4 to 1.6e-4 (detectable 5.6e-4 to 1.1e-3); d = 5: 3.0e-4 to 5.5e-4 (detectable 2.0e-3 to 4.0e-3) |
| sdim DEM vs stim DEM, mechanism by mechanism | the same 18 circuits | 18 of 18 identical symptom sets | - | probabilities differ by at most 4.5e-16 absolute, 6.7e-14 relative |
| Logical error rate, both tools' shots decoded by PyMatching 2.4.0 on stim's decomposed DEM | 6 circuits (3 codes at d = 3 and 5) | 6 of 6 agree (\|z\| <= 2.62, threshold 3.76) | 10^6 | Wilson 95% half-widths 0.7e-4 to 3.0e-4 on rates 0.0014 to 0.024 |
| sdim vs xtim, statistics (4 pairs: xtim twirl vs sdim frame, xtim twirl vs sdim DEM, DEM vs DEM, xtim twirl vs xtim DEM) | 12 circuits: 3 codes x noise dep and biased at d = 3 and 5, p = 0.01 | 48 of 48 agree; largest \|z\| 4.79 over 232,640 tests (global threshold 5.87) | 10^6 | resolution 2.9e-4 to 4.9e-4 (detectable 1.8e-3 to 3.6e-3) |
| sdim DEM vs xtim DEM, mechanism by mechanism | the same 12 circuits | 12 of 12 identical symptom sets | - | at most 1.2e-16 absolute, 1.3e-15 relative |
| sdim vs QuickQudits, detector and measurement statistics | repetition, rotated, unrotated at d = 3 and 5; q = 3, 5, 7, 257 and 1031; noise dep1 and biased | 52 of 52 noisy comparisons agree over 592,512 tests; largest \|z\| / threshold 0.86 | 3 x 10^5 at q = 3 (10^5 at d = 5); 10^5 otherwise | resolution 1.4e-4 to 2.1e-3 (detectable 1.0e-3 to 1.6e-2) |
| Noiseless determinism, sdim and QuickQudits | every noiseless tableau run of the suite (3 codes, d = 3 to 25, q = 3 to 2147483629) and frame-sampler batches at q = 3, 65537, 1000003, 2147483629 | 104 of 104 all zero, 52 per tool (and the 26 noiseless statistics comparisons agree) | 1 shot per tableau run, 2 x 10^4 frame shots | exact |
| Translation of the circuit into QuickQudits, op by op | 49 builds | 49 of 49 equal (gates, qudits, noise tables) | - | exact |

**Self-check.** The suite also reruns the closest case from the original study
(repetition d = 3, q = 2, biased) with eleven seeds. All eleven passed; this is
not a selection based on this run's statistics.

**Where fewer than 10^7 shots were used.** The target was 10^7 shots per tool for the stim
marginals and correlations. This was reached at d = 3 for all 9 stim circuits. At d = 5, and for
xtim and QuickQudits, the shots were cut to what fits in minutes on this machine. At 10^6 shots
the resolution is about 3e-4 to 5.5e-4, so one test detects a difference in a detector rate of
about 2e-3 to 4e-3 with probability about 97.5%.

**What the stim logical error rate check found.** The verdict decodes both tools' shots with
PyMatching on stim's decomposed DEM. All six agree, and the closest is rotated d = 3 with
z = +2.62 against a threshold of 3.76. sdim's shots are also decoded by shepherd's decoder, which
decomposes sdim's hyperedges itself; against stim this gives z from -1.94 to +3.14. On the same
sdim shots, McNemar's test of the two decoders shows that shepherd's decoder fails less often on
the unrotated and repetition codes at d = 3 (z = -10.9 and -12.7; 693 against 1164 and 151
against 467 shots where only one decoder fails), and a little more often on the rotated code
(z = +1.6 at d = 3, +2.6 at d = 5). These differences come from the decoders' matching graphs,
not from the samplers.

## Method

### Circuits

There is one tool-neutral description of each circuit: `benchmarks/compare/circuits.py`. Every
tool's circuit is written from it, so all tools run the same gates in the same order. The circuits
are:

- **Repetition code** memory, checks Z_i Z_{i+1}^-1.
- **Rotated surface code** memory, Z basis: d x d data qudits, d x d - 1 checks.
- **Unrotated surface code** memory, Z basis: d x d + (d - 1) x (d - 1) data qudits.

The surface codes' CX orders keep the circuit distance at d. Each memory runs d rounds, and each
round measures every check into an ancilla (SUM gates, and H / H_INV around the X checks). The
detectors are:
- the Z checks of round 0,
- the change of every check between consecutive rounds,
- the Z checks recomputed from the final data measurement, against their last outcome.

The one observable is the logical Z.

At q > 2 the X checks carry coefficients +1 and -1, arranged so that every overlap with a Z check
sums to 0 mod q, so the checks commute at every q. At q = 2 these are the usual circuits. The
tests in `compare/test_compare.py` need no external tool. They check:
- that the checks and the logical Z commute at q = 2, 3, 5, 7 and 65537 (d = 2 to 5),
- the detector counts and records,
- noiseless determinism in sdim at q = 2, 3, 5 and 65537,
- the sdim writer op by op, and the stim text.

When the harness was written, two more properties were checked once with stim: the circuit
distance is d at q = 2 (`shortest_graphlike_error`, d = 2 to 5), and the qubit and detector
counts equal those of `stim.Circuit.generated`.

The noise models are:

| Noise | Where it goes |
|---|---|
| `dep` | stim's generated-circuit noise: DEP1(p) on the data at the start of each round and after every H, DEP2(p) after every CX, X error p after every reset and before every measurement |
| `dep1` | the same with DEP1(p) on each qudit of a two-qudit gate instead of DEP2 (QuickQudits has no two-qudit noise) |
| `biased` | `dep` (or `dep1`) with every DEP1(p) replaced by a Pauli channel with p_Z = p eta / (1 + eta), p_X = p_Y = p / (2 (1 + eta)), eta = 10. At q > 2, p_X is spread over the X^a, p_Y over the X^a Z^b with a, b non-zero, and p_Z over the Z^b |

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
    q >= 65537: over 550 GB).
  - `error`, `timeout`, `crashed`.
  - `blocked`: an earlier step it needs failed.
  - `unavailable`: the tool's environment is missing.
- **Sweeps.** The suites sweep in d, and in q where a tool accepts q > 2, including q = 65537,
  1000003 and 2147483629.
- **Fitted exponents.** These are least-squares slopes of log time against log d (or log q) over
  the sizes that ran.

### Machine

| | |
|---|---|
| CPU | Perlmutter nid004963, two AMD EPYC 7763 sockets, 128 physical cores / 256 logical CPUs |
| Memory | 515140 MB as reported by the runner |
| OS / Python | Linux x86_64, Python 3.12.12 |
| Threads | 1 per tool, CPU 0, exclusive allocation |
| Load | 1-minute average 1.0-1.1 at suite boundaries; the longer averages include prior activity. No competing user workload at the start or finish. |
| UTC | 2026-12-15 01:52:16 to 02:56:10; sdim 3 min 13 s, stim 19 min 48 s, xtim 3 min 35 s, QuickQudits 37 min 11 s |

### Versions

| Tool | Version | Environment |
|---|---|---|
| sdim | 1.4.0, native b9 wheel (see "Which code" below) | `/tmp/sdim-bench-wp76/b9`: numpy 2.5.5, numba 0.68.1, pymatching 2.4.0 (for shepherd's decoder) |
| stim | 1.16.0 from PyPI; the wheel loads `stim._stim_sse2` on this CPU | `/tmp/sdim-bench/venv-stim`: pymatching 2.4.0, numpy 2.5.5 |
| xtim | 4.4.0 (engine `xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`, which the summaries record as `xtim_commit` (PyPI has 4.3.0 only), MIT licence | `/tmp/sdim-bench/venv-xtim`: numpy 2.5.5 |
| QuickQudits | 1.0.1, installed from commit `20094b0bb533ca8a32b0199ca92ac95e31a46415`, which the summaries record as `quickqudits_commit`, with the `numba` and `plot` extras (arXiv 2603.23641), Apache-2.0 licence | `/tmp/sdim-bench/venv-qq`: numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0, matplotlib 3.11.2, sympy 1.14.0 |

`compare/README.md` gives the install commands of each environment. The paths are this machine's;
the runner takes each tool's Python from `--python TOOL=PATH` or `COMPARE_PYTHON_<TOOL>`.

### Which code

The runner, Shepherd and installed native wheel are from b9
(`b7c4433ebb081e34a98482fafdc9fab459c1c7f0`, wheel SHA-256
`0e3ffd7bf0b263f6be7be46a5679d390908913d9a5300ef2cd578146f7765fae`).
The verified source archive has no Git metadata and the adapter falls back to the
project version. The summaries supply the wheel label and commit from the distribution
manifest in place of the fallback "(checkout)" and empty commit. No timing, verdict
or record was edited. No cell errored or timed out.

## Deviations and limits

- **One machine.** Ratios near one can change sign on repeat runs. First calls are
  individual observations, not five-call medians. JIT and filesystem caches can persist
  between processes.

- **Fewer than 10^7 shots** outside stim at d = 3. See "Correctness at a glance" for the
  resolution reached.
- **The QuickQudits circuits differ from the stim and xtim ones.** QuickQudits has no reset and no
  two-qudit noise, so its comparison runs the `fresh_ancillas=True` circuits with noise `dep1`,
  `biased` and none. Its noisy cells at q >= 65537 have the status `memory`. They are not
  attempted: a pre-check estimates its dense q^2 noise tables at 550 GB or more, and the reason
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
- **T gates are not timed.** xtim runs T gates on qubits and sdim runs them at odd prime q, so no
  circuit runs in both. The xtim section compares what each supports and how each builds its
  extended DEM, from their documentation and code.

## Open points

The frame setup comparisons include one shot. In particular, sdim's reference
sample is work that Stim's detector sampler does not require. The sampling tables
also include the cost of producing each API's output format. They do not isolate
the cost of each kernel or predict performance with different shot counts.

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
each other on the same statistics, at q = 2 to 2147483629.

<!-- BEGIN suite:sdim -->
Run 2026-12-15T01:52:16 to 2026-12-15T01:55:29: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/16.8/65.8 at the start and 1.0/9.4/53.8 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit b7c4433ebb08.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit b7c4433ebb081e34a98482fafdc9fab459c1c7f0

Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-dep-p0.01 | agree | 45 | 2.32 | 4.24 | 1.00 | 1,000,000 | 0.0652 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | agree | 45 | 2.18 | 4.24 | 1.23 | 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep1-p0.01 | agree | 45 | 2.95 | 4.24 | 1.24 | 1,000,000 | 0.0687 | 3.6e-04 | 2.2e-03 |
| repetition-L3-r3-d3-dep-p0.01 | agree | 135 | 2.57 | 4.48 | 0.89 | 1,000,000 | 0.0715 | 3.6e-04 | 2.3e-03 |
| repetition-L3-r3-d3-biased10-p0.01 | agree | 135 | 2.97 | 4.48 | 1.48 | 1,000,000 | 0.0436 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d3-dep1-p0.01 | agree | 135 | 2.39 | 4.48 | 0.66 | 1,000,000 | 0.0738 | 3.7e-04 | 2.4e-03 |
| repetition-L3-r3-d5-dep-p0.01 | agree | 225 | 3.50 | 4.59 | 1.37 | 1,000,000 | 0.0772 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d5-biased10-p0.01 | agree | 225 | 2.46 | 4.59 | 1.02 | 1,000,000 | 0.0439 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d5-dep1-p0.01 | agree | 225 | 2.33 | 4.59 | 0.74 | 1,000,000 | 0.0781 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-dep-p0.01 | agree | 315 | 2.54 | 4.66 | 0.78 | 1,000,000 | 0.0800 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d7-biased10-p0.01 | agree | 315 | 2.90 | 4.66 | 2.02 | 1,000,000 | 0.0438 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d7-dep1-p0.01 | agree | 315 | 2.54 | 4.66 | 0.60 | 1,000,000 | 0.0802 | 3.8e-04 | 2.5e-03 |
| repetition-L3-r3-d65537-dep-p0.01 | agree | 153 | 1.77 | 4.51 | 0.50 | 1,000,000 | 0.0865 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d65537-biased10-p0.01 | agree | 153 | 2.31 | 4.51 | 1.27 | 1,000,000 | 0.0441 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d65537-dep1-p0.01 | agree | 153 | 1.84 | 4.51 | 0.68 | 1,000,000 | 0.0867 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-dep-p0.01 | agree | 153 | 1.92 | 4.51 | 0.54 | 1,000,000 | 0.0865 | 4.0e-04 | 2.6e-03 |
| repetition-L3-r3-d2147483629-biased10-p0.01 | agree | 153 | 2.56 | 4.51 | 1.33 | 1,000,000 | 0.0441 | 2.9e-04 | 1.9e-03 |
| repetition-L3-r3-d2147483629-dep1-p0.01 | agree | 153 | 1.87 | 4.51 | 0.63 | 1,000,000 | 0.0867 | 4.0e-04 | 2.6e-03 |
| rotated-L3-r3-d2-dep-p0.01 | agree | 325 | 2.69 | 4.67 | 0.93 | 1,000,000 | 0.1097 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | agree | 325 | 3.18 | 4.67 | 0.90 | 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep1-p0.01 | agree | 325 | 2.96 | 4.67 | 0.92 | 1,000,000 | 0.1330 | 4.8e-04 | 3.2e-03 |
| rotated-L3-r3-d3-dep-p0.01 | agree | 975 | 4.04 | 4.89 | 0.92 | 1,000,000 | 0.1260 | 4.7e-04 | 3.2e-03 |
| rotated-L3-r3-d3-biased10-p0.01 | agree | 975 | 3.26 | 4.89 | 1.00 | 1,000,000 | 0.0677 | 3.6e-04 | 2.4e-03 |
| rotated-L3-r3-d3-dep1-p0.01 | agree | 975 | 3.20 | 4.89 | 0.61 | 1,000,000 | 0.1487 | 5.0e-04 | 3.4e-03 |
| rotated-L3-r3-d5-dep-p0.01 | agree | 1,625 | 3.75 | 4.99 | 1.29 | 1,000,000 | 0.1410 | 4.9e-04 | 3.4e-03 |
| rotated-L3-r3-d5-biased10-p0.01 | agree | 1,625 | 3.29 | 4.99 | 0.85 | 1,000,000 | 0.0681 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d5-dep1-p0.01 | agree | 1,625 | 3.02 | 4.99 | 0.87 | 1,000,000 | 0.1632 | 5.2e-04 | 3.6e-03 |
| rotated-L3-r3-d7-dep-p0.01 | agree | 2,275 | 3.57 | 5.05 | 1.34 | 1,000,000 | 0.1474 | 5.0e-04 | 3.5e-03 |
| rotated-L3-r3-d7-biased10-p0.01 | agree | 2,275 | 2.75 | 5.05 | 0.82 | 1,000,000 | 0.0683 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d7-dep1-p0.01 | agree | 2,275 | 3.61 | 5.05 | 0.85 | 1,000,000 | 0.1703 | 5.3e-04 | 3.7e-03 |
| rotated-L3-r3-d65537-dep-p0.01 | agree | 1,225 | 2.95 | 4.93 | 0.93 | 1,000,000 | 0.1653 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d65537-biased10-p0.01 | agree | 1,225 | 2.80 | 4.93 | 0.81 | 1,000,000 | 0.0688 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d65537-dep1-p0.01 | agree | 1,225 | 2.85 | 4.93 | 0.75 | 1,000,000 | 0.1903 | 5.6e-04 | 3.8e-03 |
| rotated-L3-r3-d2147483629-dep-p0.01 | agree | 1,225 | 3.82 | 4.93 | 1.57 | 1,000,000 | 0.1657 | 5.3e-04 | 3.6e-03 |
| rotated-L3-r3-d2147483629-biased10-p0.01 | agree | 1,225 | 2.59 | 4.93 | 0.61 | 1,000,000 | 0.0686 | 3.6e-04 | 2.5e-03 |
| rotated-L3-r3-d2147483629-dep1-p0.01 | agree | 1,225 | 2.88 | 4.93 | 0.93 | 1,000,000 | 0.1900 | 5.5e-04 | 3.8e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | agree | 703 | 4.19 | 4.82 | 1.25 | 1,000,000 | 0.1188 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | agree | 703 | 3.80 | 4.82 | 1.07 | 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep1-p0.01 | agree | 703 | 3.36 | 4.82 | 0.97 | 1,000,000 | 0.1520 | 5.1e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-dep-p0.01 | agree | 2,109 | 2.97 | 5.04 | 0.84 | 1,000,000 | 0.1357 | 4.8e-04 | 3.4e-03 |
| unrotated-L3-r3-d3-biased10-p0.01 | agree | 2,109 | 3.27 | 5.04 | 1.10 | 1,000,000 | 0.0660 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d3-dep1-p0.01 | agree | 2,109 | 3.46 | 5.04 | 1.05 | 1,000,000 | 0.1718 | 5.3e-04 | 3.7e-03 |
| unrotated-L3-r3-d5-dep-p0.01 | agree | 3,515 | 3.34 | 5.13 | 0.86 | 1,000,000 | 0.1535 | 5.1e-04 | 3.6e-03 |
| unrotated-L3-r3-d5-biased10-p0.01 | agree | 3,515 | 3.46 | 5.13 | 1.11 | 1,000,000 | 0.0663 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d5-dep1-p0.01 | agree | 3,515 | 3.49 | 5.13 | 0.74 | 1,000,000 | 0.1894 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d7-dep-p0.01 | agree | 4,921 | 3.86 | 5.20 | 1.61 | 1,000,000 | 0.1609 | 5.2e-04 | 3.7e-03 |
| unrotated-L3-r3-d7-biased10-p0.01 | agree | 4,921 | 4.07 | 5.20 | 0.78 | 1,000,000 | 0.0665 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d7-dep1-p0.01 | agree | 4,921 | 3.16 | 5.20 | 1.09 | 1,000,000 | 0.1976 | 5.6e-04 | 4.0e-03 |
| unrotated-L3-r3-d65537-dep-p0.01 | agree | 2,701 | 3.26 | 5.08 | 1.71 | 1,000,000 | 0.1828 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d65537-biased10-p0.01 | agree | 2,701 | 3.29 | 5.08 | 0.89 | 1,000,000 | 0.0668 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d65537-dep1-p0.01 | agree | 2,701 | 3.91 | 5.08 | 0.87 | 1,000,000 | 0.2220 | 5.9e-04 | 4.1e-03 |
| unrotated-L3-r3-d2147483629-dep-p0.01 | agree | 2,701 | 3.44 | 5.08 | 1.70 | 1,000,000 | 0.1829 | 5.5e-04 | 3.9e-03 |
| unrotated-L3-r3-d2147483629-biased10-p0.01 | agree | 2,701 | 3.66 | 5.08 | 1.00 | 1,000,000 | 0.0669 | 3.5e-04 | 2.5e-03 |
| unrotated-L3-r3-d2147483629-dep1-p0.01 | agree | 2,701 | 3.94 | 5.08 | 0.86 | 1,000,000 | 0.2220 | 5.9e-04 | 4.1e-03 |

The closest comparison of the first full run, repetition-L3-r3-d2-biased10-p0.01, run again with the default seed and 10 other seed(s) at 4,000,000 shots each (the seed is the base seed of both samplers): 11 of 11 agree.

| seed | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| 12345 | agree | 45 | 2.34 | 4.24 | 0.87 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 1 | agree | 45 | 2.37 | 4.24 | 0.81 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 2 | agree | 45 | 2.28 | 4.24 | 1.11 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 3 | agree | 45 | 2.04 | 4.24 | 0.62 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 4 | agree | 45 | 2.17 | 4.24 | 0.88 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 5 | agree | 45 | 2.71 | 4.24 | 1.02 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 6 | agree | 45 | 1.67 | 4.24 | 0.65 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 7 | agree | 45 | 3.18 | 4.24 | 1.14 | 4,000,000 | 0.0431 | 1.4e-04 | 8.9e-04 |
| 8 | agree | 45 | 2.56 | 4.24 | 1.42 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 9 | agree | 45 | 2.34 | 4.24 | 1.08 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
| 10 | agree | 45 | 2.34 | 4.24 | 0.87 | 4,000,000 | 0.0430 | 1.4e-04 | 8.9e-04 |
<!-- END suite:sdim -->

## stim at d = 2: sdim against stim

<!-- BEGIN suite:stim -->
Run 2026-12-15T01:55:29 to 2026-12-15T02:15:17: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/9.4/53.8 at the start and 1.0/1.2/15.7 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit b7c4433ebb08.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit b7c4433ebb081e34a98482fafdc9fab459c1c7f0
- stim: numpy 2.5.5, pymatching 2.4.0, stim 1.16.0, stim_module stim._stim_sse2

### Correctness


#### Detector and observable statistics

Two-proportion z-tests, sdim against stim, of every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the rates and the joint rate. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). frame is the circuit (Pauli frame) sampler, DEM the detector-error-model sampler.

| circuit | shots sdim / stim | tests | threshold | frame vs frame: max abs z (mean z^2) | DEM vs DEM: max abs z (mean z^2) | sdim DEM vs stim frame: max abs z (mean z^2) | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.12 (0.96) | 3.02 (0.96) | 3.02 (1.06) | 0.1095 | 1.4e-04 | 9.3e-04 |
| rotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 2.72 (0.92) | 3.27 (0.90) | 3.42 (1.01) | 0.1329 | 1.5e-04 | 1.0e-03 |
| rotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 325 | 4.67 | 3.30 (0.83) | 2.79 (0.80) | 2.92 (1.02) | 0.0666 | 1.1e-04 | 7.4e-04 |
| unrotated L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.75 (1.12) | 3.14 (1.01) | 2.82 (0.98) | 0.1188 | 1.4e-04 | 9.8e-04 |
| unrotated L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.30 (1.02) | 2.90 (0.89) | 2.96 (1.02) | 0.1521 | 1.6e-04 | 1.1e-03 |
| unrotated L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 703 | 4.82 | 3.19 (0.89) | 2.89 (0.76) | 2.87 (0.91) | 0.0649 | 1.1e-04 | 7.5e-04 |
| repetition L=3 dep p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.49 (0.75) | 1.42 (0.63) | 2.54 (1.06) | 0.0652 | 1.1e-04 | 6.8e-04 |
| repetition L=3 dep1 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.92 (1.27) | 1.65 (0.57) | 2.47 (1.06) | 0.0688 | 1.1e-04 | 7.0e-04 |
| repetition L=3 biased eta=10 p=0.01 | 10,000,000 / 10,000,000 | 45 | 4.24 | 2.30 (0.98) | 1.98 (0.75) | 2.30 (0.79) | 0.0430 | 9.1e-05 | 5.6e-04 |
| rotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.04) | 3.51 (0.98) | 4.09 (0.99) | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.06 (1.12) | 3.57 (1.01) | 4.02 (1.10) | 0.1833 | 5.5e-04 | 4.0e-03 |
| rotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 7,381 | 5.27 | 4.04 (1.03) | 3.90 (0.97) | 3.80 (1.00) | 0.0692 | 3.6e-04 | 2.6e-03 |
| unrotated L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 3.74 (1.00) | 4.07 (1.04) | 4.09 (1.00) | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.74 (1.02) | 3.82 (1.03) | 3.80 (0.95) | 0.1749 | 5.4e-04 | 4.0e-03 |
| unrotated L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 20,301 | 5.45 | 4.36 (1.00) | 3.76 (0.96) | 4.23 (1.00) | 0.0690 | 3.6e-04 | 2.7e-03 |
| repetition L=5 dep p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.87 (0.86) | 2.77 (0.92) | 3.00 (0.99) | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition L=5 dep1 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 2.73 (0.77) | 2.83 (0.87) | 3.29 (0.83) | 0.0913 | 4.1e-04 | 2.7e-03 |
| repetition L=5 biased eta=10 p=0.01 | 1,000,000 / 1,000,000 | 325 | 4.67 | 3.70 (1.24) | 2.67 (0.94) | 3.37 (1.21) | 0.0463 | 3.0e-04 | 2.0e-03 |

54 of 54 comparisons agree. The largest |z| over all 261,720 tests is 4.74; the Bonferroni threshold for all of them at family-wise level 1e-3 is 5.89.

#### Detector error models, mechanism by mechanism

sdim's model expanded into independent lines (`to_lines`) against stim's `detector_error_model()` without decomposition, flattened. Each side is grouped by symptom (the set of detectors and observables a mechanism flips), probabilities in a group combined as independent events (p + q - 2pq), and the groups matched. `only sdim` / `only stim` count symptoms that one model has and the other has not; the differences are over the matched symptoms. The verdict is "agree" when every symptom matches and the relative differences are below 1e-9.

| circuit | sdim lines | stim errors | symptoms matched | only sdim | only stim | largest p | max abs diff | max rel diff | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 dep p=0.01 | 221 | 221 | 221 | 0 | 0 | 0.0551 | 2.4e-16 | 6.4e-15 | agree |
| rotated L=3 dep1 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.0857 | 4.3e-16 | 8.2e-15 | agree |
| rotated L=3 biased eta=10 p=0.01 | 159 | 159 | 159 | 0 | 0 | 0.156 | 3.0e-16 | 6.7e-14 | agree |
| unrotated L=3 dep p=0.01 | 431 | 431 | 431 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=3 dep1 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=3 biased eta=10 p=0.01 | 283 | 283 | 283 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=3 dep p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=3 dep1 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
| repetition L=3 biased eta=10 p=0.01 | 21 | 21 | 21 | 0 | 0 | 0.0215 | 1.2e-16 | 6.6e-14 | agree |
| rotated L=5 dep p=0.01 | 1,679 | 1,679 | 1,679 | 0 | 0 | 0.0557 | 2.4e-16 | 6.7e-15 | agree |
| rotated L=5 dep1 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.0885 | 4.4e-16 | 8.2e-15 | agree |
| rotated L=5 biased eta=10 p=0.01 | 1,075 | 1,075 | 1,075 | 0 | 0 | 0.162 | 3.3e-16 | 6.7e-14 | agree |
| unrotated L=5 dep p=0.01 | 3,235 | 3,235 | 3,235 | 0 | 0 | 0.0503 | 1.8e-16 | 6.7e-15 | agree |
| unrotated L=5 dep1 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.0773 | 4.0e-16 | 8.2e-15 | agree |
| unrotated L=5 biased eta=10 p=0.01 | 1,995 | 1,995 | 1,995 | 0 | 0 | 0.137 | 2.2e-16 | 6.7e-14 | agree |
| repetition L=5 dep p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0249 | 7.5e-17 | 6.3e-15 | agree |
| repetition L=5 dep1 p=0.01 | 65 | 65 | 65 | 0 | 0 | 0.0325 | 1.1e-16 | 8.1e-15 | agree |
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


Noise dep at p = 0.001, L rounds at distance L, 1 thread(s) per tool. Each cell is the median of the timed calls after a warm-up, with the minimum and maximum in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim is faster by that factor. stim's samplers are timed with bit-packed output (`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, `dtype="auto"`); neither form is faster at every size, so `sdim / stim (faster form)` and the summary below compare sdim with the faster of the two. The unpacked cells are timed after every other step of the stim job, because freeing an unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed sampling in the same process ran 3 to 5 times slower. sdim's DEM step does not decompose errors, so stim's `dem` column is `detector_error_model()` without `decompose_errors`; the decomposed model that PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is `pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` decodes detection events of the DEM sampler: shepherd's default `decode_shots` and its opt-in `fast=True` setting against stim's `decode_batch` on bit-packed shots. The fast decoder may break minimum-weight ties differently; ratios and the summary use the default, not the faster of the two.

Who is faster, by step:

- build: stim faster in 0 of 24 circuits (sdim / stim from 0.454 at unrotated L=11 to 0.908 at repetition L=3); sdim faster at unrotated L=11 (2.2x), rotated L=13 (2.18x), unrotated L=9 (2.15x), rotated L=11 (2.14x), rotated L=9 (2.12x), unrotated L=5 (2.12x), rotated L=7 (2.11x), unrotated L=13 (2.11x), rotated L=15 (2.09x), unrotated L=7 (2.08x), unrotated L=17 (2.08x), unrotated L=15 (2.07x), rotated L=21 (2.05x), rotated L=17 (2.03x), rotated L=5 (1.88x), unrotated L=3 (1.67x), repetition L=33 (1.61x), repetition L=101 (1.61x), repetition L=65 (1.59x), repetition L=17 (1.47x), rotated L=3 (1.47x), repetition L=9 (1.39x), repetition L=5 (1.25x), repetition L=3 (1.1x).
- dem: stim faster in 0 of 24 circuits (sdim / stim from 0.0862 at rotated L=9 to 0.569 at repetition L=3); sdim faster at rotated L=9 (11.6x), unrotated L=7 (11.3x), rotated L=11 (10.2x), unrotated L=9 (10.2x), unrotated L=5 (9.92x), rotated L=7 (9.91x), rotated L=13 (9.53x), unrotated L=11 (8.94x), unrotated L=15 (8.67x), unrotated L=13 (8.63x), rotated L=21 (8.61x), rotated L=17 (8.54x), rotated L=15 (8.51x), rotated L=5 (8.45x), unrotated L=17 (8.37x), repetition L=33 (7.16x), repetition L=65 (6.47x), unrotated L=3 (6.4x), repetition L=101 (6.2x), repetition L=17 (5.51x), rotated L=3 (5.03x), repetition L=9 (4.58x), repetition L=5 (3x), repetition L=3 (1.76x).
- frame_compile: stim faster in 24 of 24 circuits (sdim / stim from 2.79 at repetition L=101 to 10.4 at unrotated L=13).
- frame_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.073 at unrotated L=5 to 0.524 at repetition L=3); sdim faster at unrotated L=5 (13.7x), repetition L=17 (9.99x), rotated L=5 (9.55x), repetition L=9 (9.42x), repetition L=33 (9.32x), repetition L=65 (9.27x), repetition L=101 (9.25x), rotated L=11 (6.36x), rotated L=15 (6.29x), rotated L=7 (6.12x), unrotated L=7 (6.07x), rotated L=9 (6.01x), unrotated L=11 (6.01x), unrotated L=17 (5.94x), rotated L=13 (5.89x), unrotated L=13 (5.82x), unrotated L=9 (5.82x), rotated L=21 (5.8x), unrotated L=15 (5.74x), rotated L=17 (5.58x), unrotated L=3 (4.52x), repetition L=5 (2.76x), rotated L=3 (2.53x), repetition L=3 (1.91x).
- dem_compile: stim faster in 9 of 24 circuits (sdim / stim from 0.466 at rotated L=13 to 2.14 at repetition L=5); sdim faster at rotated L=13 (2.15x), rotated L=11 (2.12x), rotated L=15 (2.12x), unrotated L=13 (2.1x), unrotated L=11 (2.08x), rotated L=17 (2.08x), rotated L=21 (2.08x), unrotated L=15 (2.06x), unrotated L=9 (2.05x), unrotated L=17 (2.03x), rotated L=9 (1.97x), unrotated L=7 (1.92x), rotated L=7 (1.84x), unrotated L=5 (1.74x), rotated L=5 (1.4x).
- dem_sample (stim in its faster output form): stim faster in 0 of 24 circuits (sdim / stim from 0.0557 at unrotated L=5 to 0.139 at rotated L=7); sdim faster at unrotated L=5 (18x), repetition L=9 (12.7x), rotated L=5 (12.7x), repetition L=101 (10.3x), repetition L=65 (9.82x), repetition L=17 (9.55x), repetition L=33 (9.27x), unrotated L=13 (9.08x), unrotated L=17 (8.98x), unrotated L=15 (8.76x), repetition L=5 (8.74x), rotated L=21 (8.59x), rotated L=15 (8.56x), unrotated L=11 (8.45x), unrotated L=9 (8.33x), rotated L=17 (8.23x), unrotated L=7 (8.22x), rotated L=11 (8.19x), repetition L=3 (8.02x), rotated L=9 (7.91x), rotated L=13 (7.88x), rotated L=3 (7.28x), unrotated L=3 (7.27x), rotated L=7 (7.18x).
- decoder_compile: stim faster in 2 of 24 circuits (sdim / stim from 0.155 at unrotated L=11 to 1.62 at repetition L=3); sdim faster at unrotated L=11 (6.46x), unrotated L=9 (6.35x), unrotated L=13 (6.32x), rotated L=13 (6.31x), rotated L=11 (6.19x), rotated L=15 (6.18x), rotated L=17 (6.17x), unrotated L=15 (6.17x), unrotated L=7 (6.09x), rotated L=9 (6.05x), rotated L=21 (5.54x), unrotated L=5 (5.54x), rotated L=7 (5.51x), unrotated L=17 (5.31x), rotated L=5 (5.06x), unrotated L=3 (3.66x), rotated L=3 (2.73x), repetition L=33 (1.94x), repetition L=65 (1.9x), repetition L=17 (1.79x), repetition L=101 (1.59x), repetition L=9 (1.41x).
- decode: stim faster in 5 of 24 circuits (sdim / stim from 0.475 at repetition L=101 to 1.29 at unrotated L=3); sdim faster at repetition L=101 (2.11x), repetition L=65 (2.09x), repetition L=33 (1.56x), unrotated L=9 (1.54x), rotated L=11 (1.47x), rotated L=13 (1.45x), unrotated L=11 (1.44x), rotated L=9 (1.41x), rotated L=15 (1.38x), unrotated L=7 (1.34x), unrotated L=13 (1.31x), rotated L=7 (1.3x), rotated L=17 (1.27x), unrotated L=5 (1.18x), unrotated L=15 (1.12x), unrotated L=17 (1.08x), repetition L=17 (1.06x), rotated L=21 (1.06x), rotated L=5 (1.04x).

#### build

| circuit | sdim | stim | sdim / stim | stim parse only |
|---|---|---|---|---|
| rotated L=3 | 175 us (164 us - 178 us) | 256 us (251 us - 282 us) | 0.681 | 16.9 us (16.8 us - 17.2 us) |
| rotated L=5 | 488 us (477 us - 689 us) | 916 us (910 us - 1.33 ms) | 0.533 | 58 us (58 us - 58.3 us) |
| rotated L=7 | 1.13 ms (1.13 ms - 1.14 ms) | 2.38 ms (2.35 ms - 2.42 ms) | 0.474 | 142 us (142 us - 143 us) |
| rotated L=9 | 2.33 ms (2.32 ms - 2.33 ms) | 4.93 ms (4.93 ms - 5.15 ms) | 0.472 | 297 us (297 us - 298 us) |
| rotated L=11 | 4.14 ms (4.14 ms - 4.16 ms) | 8.87 ms (8.85 ms - 8.92 ms) | 0.467 | 538 us (537 us - 544 us) |
| rotated L=13 | 6.96 ms (6.91 ms - 24.2 ms) | 15.1 ms (15.1 ms - 15.2 ms) | 0.459 | 884 us (882 us - 887 us) |
| rotated L=15 | 10.9 ms (10.5 ms - 11 ms) | 22.7 ms (22.7 ms - 22.8 ms) | 0.479 | 1.38 ms (1.34 ms - 1.53 ms) |
| rotated L=17 | 16.4 ms (16.2 ms - 16.5 ms) | 33.2 ms (33.1 ms - 44.3 ms) | 0.492 | 1.96 ms (1.95 ms - 1.96 ms) |
| rotated L=21 | 30.3 ms (30 ms - 45.5 ms) | 62.2 ms (62.1 ms - 62.5 ms) | 0.488 | 3.69 ms (3.68 ms - 3.69 ms) |
| unrotated L=3 | 205 us (202 us - 211 us) | 343 us (336 us - 358 us) | 0.599 | 22.3 us (22.2 us - 22.6 us) |
| unrotated L=5 | 709 us (703 us - 729 us) | 1.5 ms (1.5 ms - 1.53 ms) | 0.472 | 89.9 us (89.8 us - 90.9 us) |
| unrotated L=7 | 1.96 ms (1.95 ms - 1.97 ms) | 4.08 ms (4.06 ms - 4.1 ms) | 0.481 | 249 us (248 us - 250 us) |
| unrotated L=9 | 4.1 ms (4.07 ms - 4.17 ms) | 8.79 ms (8.71 ms - 8.86 ms) | 0.466 | 539 us (532 us - 573 us) |
| unrotated L=11 | 7.55 ms (7.5 ms - 23.4 ms) | 16.6 ms (16.5 ms - 16.6 ms) | 0.454 | 993 us (986 us - 1.02 ms) |
| unrotated L=13 | 13.3 ms (13.1 ms - 13.3 ms) | 28 ms (27.9 ms - 28.1 ms) | 0.474 | 1.87 ms (1.87 ms - 1.88 ms) |
| unrotated L=15 | 20.7 ms (20.5 ms - 35.1 ms) | 43 ms (42.9 ms - 53.9 ms) | 0.482 | 2.54 ms (2.53 ms - 2.56 ms) |
| unrotated L=17 | 30.4 ms (30.2 ms - 46.1 ms) | 63.1 ms (62.8 ms - 63.4 ms) | 0.482 | 3.73 ms (3.72 ms - 3.77 ms) |
| repetition L=3 | 89.9 us (87.3 us - 98.7 us) | 99.1 us (96.6 us - 110 us) | 0.908 | 7.3 us (7.17 us - 7.45 us) |
| repetition L=5 | 163 us (160 us - 171 us) | 204 us (201 us - 210 us) | 0.797 | 13.5 us (13.4 us - 13.8 us) |
| repetition L=9 | 380 us (362 us - 589 us) | 530 us (526 us - 736 us) | 0.717 | 32.8 us (32.5 us - 33.7 us) |
| repetition L=17 | 1.1 ms (1.09 ms - 1.33 ms) | 1.62 ms (1.61 ms - 1.64 ms) | 0.68 | 96.2 us (96 us - 96.4 us) |
| repetition L=33 | 3.51 ms (3.5 ms - 3.63 ms) | 5.67 ms (5.66 ms - 5.86 ms) | 0.62 | 322 us (320 us - 323 us) |
| repetition L=65 | 13.5 ms (13.4 ms - 13.6 ms) | 21.4 ms (21.4 ms - 32.5 ms) | 0.63 | 1.19 ms (1.18 ms - 1.19 ms) |
| repetition L=101 | 32.2 ms (32 ms - 48.3 ms) | 51.7 ms (51.4 ms - 51.9 ms) | 0.623 | 3.27 ms (3.26 ms - 3.27 ms) |

#### dem

| circuit | sdim | stim | sdim / stim | stim with decompose_errors=True |
|---|---|---|---|---|
| rotated L=3 | 104 us (98.5 us - 123 us) | 524 us (514 us - 551 us) | 0.199 | 810 us (805 us - 820 us) |
| rotated L=5 | 481 us (474 us - 491 us) | 4.07 ms (4.06 ms - 4.1 ms) | 0.118 | 5.97 ms (5.96 ms - 6.08 ms) |
| rotated L=7 | 1.43 ms (1.42 ms - 1.87 ms) | 14.2 ms (14.2 ms - 14.2 ms) | 0.101 | 19.6 ms (19.5 ms - 19.7 ms) |
| rotated L=9 | 2.93 ms (2.93 ms - 3.69 ms) | 34 ms (34 ms - 34.5 ms) | 0.0862 | 45.7 ms (45.7 ms - 46 ms) |
| rotated L=11 | 6.5 ms (6.46 ms - 8.19 ms) | 66.5 ms (66.3 ms - 66.7 ms) | 0.0976 | 89.2 ms (89.1 ms - 89.5 ms) |
| rotated L=13 | 12.3 ms (12.2 ms - 13.8 ms) | 117 ms (117 ms - 120 ms) | 0.105 | 156 ms (156 ms - 157 ms) |
| rotated L=15 | 21.9 ms (21.8 ms - 23.7 ms) | 186 ms (185 ms - 189 ms) | 0.118 | 244 ms (243 ms - 244 ms) |
| rotated L=17 | 32.9 ms (32.8 ms - 35.1 ms) | 281 ms (279 ms - 282 ms) | 0.117 | 372 ms (371 ms - 372 ms) |
| rotated L=21 | 65.5 ms (65.3 ms - 69.5 ms) | 564 ms (563 ms - 564 ms) | 0.116 | 758 ms (756 ms - 758 ms) |
| unrotated L=3 | 156 us (152 us - 167 us) | 999 us (994 us - 1.01 ms) | 0.156 | 1.52 ms (1.51 ms - 1.52 ms) |
| unrotated L=5 | 821 us (815 us - 923 us) | 8.14 ms (8.14 ms - 8.24 ms) | 0.101 | 11.2 ms (11.2 ms - 11.5 ms) |
| unrotated L=7 | 2.46 ms (2.45 ms - 2.7 ms) | 27.9 ms (27.8 ms - 28 ms) | 0.0884 | 38 ms (37.7 ms - 38.2 ms) |
| unrotated L=9 | 6.53 ms (6.5 ms - 7.85 ms) | 66.6 ms (66.4 ms - 66.7 ms) | 0.0981 | 89.2 ms (89 ms - 89.5 ms) |
| unrotated L=11 | 14.5 ms (14.4 ms - 16.2 ms) | 130 ms (130 ms - 130 ms) | 0.112 | 172 ms (171 ms - 173 ms) |
| unrotated L=13 | 26.5 ms (26.3 ms - 28.6 ms) | 229 ms (226 ms - 229 ms) | 0.116 | 306 ms (306 ms - 309 ms) |
| unrotated L=15 | 43.4 ms (43.3 ms - 46.9 ms) | 376 ms (375 ms - 377 ms) | 0.115 | 496 ms (495 ms - 496 ms) |
| unrotated L=17 | 66.7 ms (66 ms - 70.5 ms) | 559 ms (558 ms - 559 ms) | 0.119 | 765 ms (763 ms - 767 ms) |
| repetition L=3 | 27.7 us (25.4 us - 35.5 us) | 48.6 us (47.8 us - 51.5 us) | 0.569 | 55.3 us (54.4 us - 56.9 us) |
| repetition L=5 | 62.8 us (59 us - 72.7 us) | 188 us (186 us - 192 us) | 0.334 | 202 us (199 us - 205 us) |
| repetition L=9 | 191 us (186 us - 207 us) | 873 us (868 us - 995 us) | 0.218 | 910 us (907 us - 943 us) |
| repetition L=17 | 706 us (702 us - 751 us) | 3.89 ms (3.87 ms - 3.92 ms) | 0.181 | 4.01 ms (4 ms - 4.04 ms) |
| repetition L=33 | 2.53 ms (2.51 ms - 3.14 ms) | 18.1 ms (18.1 ms - 18.3 ms) | 0.14 | 18.4 ms (18.4 ms - 18.4 ms) |
| repetition L=65 | 12.6 ms (12.5 ms - 14.4 ms) | 81.6 ms (81.4 ms - 81.9 ms) | 0.154 | 82.6 ms (82.3 ms - 82.7 ms) |
| repetition L=101 | 34.2 ms (33.8 ms - 60.5 ms) | 212 ms (210 ms - 213 ms) | 0.161 | 214 ms (214 ms - 215 ms) |

#### frame_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 131 us (122 us - 175 us) | 14.2 us (13.2 us - 21.6 us) | 9.2 |
| rotated L=5 | 177 us (165 us - 220 us) | 24.8 us (23.6 us - 29.6 us) | 7.14 |
| rotated L=7 | 280 us (267 us - 341 us) | 45.7 us (44.4 us - 48.6 us) | 6.13 |
| rotated L=9 | 432 us (418 us - 493 us) | 83.2 us (82.2 us - 90.9 us) | 5.19 |
| rotated L=11 | 696 us (677 us - 1.05 ms) | 143 us (137 us - 266 us) | 4.85 |
| rotated L=13 | 1.03 ms (1.01 ms - 1.1 ms) | 220 us (217 us - 229 us) | 4.67 |
| rotated L=15 | 1.53 ms (1.5 ms - 1.63 ms) | 339 us (326 us - 493 us) | 4.53 |
| rotated L=17 | 2.19 ms (2.15 ms - 2.55 ms) | 466 us (465 us - 656 us) | 4.71 |
| rotated L=21 | 5.8 ms (5.71 ms - 6.9 ms) | 885 us (850 us - 1.11 ms) | 6.55 |
| unrotated L=3 | 139 us (129 us - 188 us) | 15.6 us (15.2 us - 17.9 us) | 8.92 |
| unrotated L=5 | 215 us (208 us - 265 us) | 32.2 us (31.5 us - 35.7 us) | 6.68 |
| unrotated L=7 | 405 us (392 us - 505 us) | 70.9 us (69 us - 74 us) | 5.71 |
| unrotated L=9 | 722 us (716 us - 774 us) | 142 us (136 us - 145 us) | 5.1 |
| unrotated L=11 | 1.22 ms (1.21 ms - 1.33 ms) | 244 us (243 us - 258 us) | 4.99 |
| unrotated L=13 | 4.34 ms (4.17 ms - 4.41 ms) | 416 us (415 us - 419 us) | 10.4 |
| unrotated L=15 | 4.87 ms (4.85 ms - 5.53 ms) | 628 us (608 us - 631 us) | 7.75 |
| unrotated L=17 | 6.49 ms (6.45 ms - 7.16 ms) | 905 us (879 us - 1.08 ms) | 7.18 |
| repetition L=3 | 102 us (94.8 us - 146 us) | 11.5 us (10.5 us - 13.5 us) | 8.87 |
| repetition L=5 | 113 us (105 us - 158 us) | 13.6 us (12.7 us - 16.5 us) | 8.33 |
| repetition L=9 | 123 us (115 us - 184 us) | 20.2 us (19 us - 26.3 us) | 6.11 |
| repetition L=17 | 168 us (162 us - 215 us) | 36.9 us (36.2 us - 40.6 us) | 4.56 |
| repetition L=33 | 375 us (338 us - 406 us) | 103 us (102 us - 109 us) | 3.65 |
| repetition L=65 | 987 us (980 us - 1.09 ms) | 346 us (346 us - 358 us) | 2.86 |
| repetition L=101 | 2.19 ms (2.17 ms - 2.3 ms) | 783 us (772 us - 824 us) | 2.79 |

#### frame_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 29.7 ns (29.6 ns - 31.7 ns) | 268 ns (268 ns - 270 ns) | 0.111 | 75 ns (74.4 ns - 76.8 ns) | 0.396 |
| rotated L=5 | 70.3 ns (70.2 ns - 70.6 ns) | 2.02 us (2.01 us - 2.02 us) | 0.0348 | 671 ns (671 ns - 672 ns) | 0.105 |
| rotated L=7 | 153 ns (153 ns - 154 ns) | 936 ns (935 ns - 937 ns) | 0.164 | 2.14 us (2.14 us - 2.14 us) | 0.164 |
| rotated L=9 | 332 ns (331 ns - 334 ns) | 2 us (2 us - 2.01 us) | 0.166 | 2.98 us (2.96 us - 3 us) | 0.166 |
| rotated L=11 | 580 ns (579 ns - 582 ns) | 3.69 us (3.67 us - 3.69 us) | 0.157 | 4.49 us (4.47 us - 4.51 us) | 0.157 |
| rotated L=13 | 1.02 us (1.02 us - 1.02 us) | 6 us (5.99 us - 6.02 us) | 0.17 | 7.17 us (7.16 us - 7.19 us) | 0.17 |
| rotated L=15 | 1.53 us (1.52 us - 1.53 us) | 9.62 us (9.61 us - 9.76 us) | 0.159 | 11.1 us (11 us - 11.1 us) | 0.159 |
| rotated L=17 | 2.42 us (2.41 us - 2.42 us) | 13.5 us (13.5 us - 13.6 us) | 0.179 | 16.1 us (16 us - 16.1 us) | 0.179 |
| rotated L=21 | 4.54 us (4.52 us - 4.61 us) | 26.3 us (26.3 us - 26.4 us) | 0.172 | 30.6 us (30.5 us - 31.1 us) | 0.172 |
| unrotated L=3 | 25.6 ns (25.6 ns - 26 ns) | 539 ns (535 ns - 546 ns) | 0.0476 | 116 ns (116 ns - 116 ns) | 0.221 |
| unrotated L=5 | 99.8 ns (99.7 ns - 100 ns) | 3.76 us (3.76 us - 3.76 us) | 0.0265 | 1.37 us (1.37 us - 1.37 us) | 0.073 |
| unrotated L=7 | 270 ns (270 ns - 272 ns) | 1.64 us (1.64 us - 1.65 us) | 0.165 | 3.06 us (3.05 us - 3.08 us) | 0.165 |
| unrotated L=9 | 621 ns (619 ns - 622 ns) | 3.62 us (3.61 us - 3.62 us) | 0.172 | 4.39 us (4.37 us - 4.4 us) | 0.172 |
| unrotated L=11 | 1.12 us (1.11 us - 1.12 us) | 6.7 us (6.7 us - 6.71 us) | 0.166 | 8.03 us (8.02 us - 8.04 us) | 0.166 |
| unrotated L=13 | 2.02 us (2.01 us - 2.03 us) | 11.8 us (11.7 us - 11.8 us) | 0.172 | 13.5 us (13.5 us - 13.5 us) | 0.172 |
| unrotated L=15 | 3.07 us (3.07 us - 3.11 us) | 17.6 us (17.6 us - 17.7 us) | 0.174 | 20.8 us (20.8 us - 21.2 us) | 0.174 |
| unrotated L=17 | 4.41 us (4.4 us - 4.42 us) | 26.2 us (26.2 us - 26.3 us) | 0.168 | 30.7 us (30.6 us - 31.4 us) | 0.168 |
| repetition L=3 | 14.7 ns (14.7 ns - 15.9 ns) | 36.1 ns (35.9 ns - 36.5 ns) | 0.408 | 28.1 ns (27.8 ns - 28.2 ns) | 0.524 |
| repetition L=5 | 26 ns (25.8 ns - 27.8 ns) | 307 ns (306 ns - 309 ns) | 0.0845 | 71.6 ns (70.5 ns - 73.8 ns) | 0.363 |
| repetition L=9 | 35.8 ns (35.8 ns - 36.2 ns) | 1.32 us (1.32 us - 1.33 us) | 0.0271 | 337 ns (336 ns - 341 ns) | 0.106 |
| repetition L=17 | 77.9 ns (77.7 ns - 78.2 ns) | 778 ns (778 ns - 814 ns) | 0.1 | 1.88 us (1.88 us - 1.88 us) | 0.1 |
| repetition L=33 | 304 ns (303 ns - 305 ns) | 2.83 us (2.83 us - 2.84 us) | 0.107 | 3.73 us (3.71 us - 3.74 us) | 0.107 |
| repetition L=65 | 1.19 us (1.19 us - 1.2 us) | 11 us (11 us - 11.1 us) | 0.108 | 13.5 us (13.5 us - 13.6 us) | 0.108 |
| repetition L=101 | 2.97 us (2.96 us - 2.98 us) | 27.5 us (27.4 us - 27.5 us) | 0.108 | 32.2 us (32.1 us - 32.2 us) | 0.108 |

#### dem_compile

| circuit | sdim | stim | sdim / stim |
|---|---|---|---|
| rotated L=3 | 37.7 us (36.2 us - 42.6 us) | 28.3 us (27.7 us - 32 us) | 1.33 |
| rotated L=5 | 126 us (120 us - 403 us) | 176 us (175 us - 184 us) | 0.714 |
| rotated L=7 | 308 us (303 us - 478 us) | 566 us (565 us - 572 us) | 0.544 |
| rotated L=9 | 666 us (662 us - 671 us) | 1.31 ms (1.31 ms - 1.32 ms) | 0.507 |
| rotated L=11 | 1.19 ms (1.18 ms - 1.38 ms) | 2.52 ms (2.52 ms - 2.53 ms) | 0.471 |
| rotated L=13 | 2.01 ms (2 ms - 2.01 ms) | 4.31 ms (4.3 ms - 4.32 ms) | 0.466 |
| rotated L=15 | 3.23 ms (3.2 ms - 3.28 ms) | 6.85 ms (6.8 ms - 6.87 ms) | 0.472 |
| rotated L=17 | 4.92 ms (4.87 ms - 5.01 ms) | 10.2 ms (10.2 ms - 10.4 ms) | 0.48 |
| rotated L=21 | 9.87 ms (9.85 ms - 9.96 ms) | 20.5 ms (20.5 ms - 20.8 ms) | 0.481 |
| unrotated L=3 | 53.3 us (50.9 us - 61.9 us) | 51.7 us (49.9 us - 192 us) | 1.03 |
| unrotated L=5 | 193 us (191 us - 199 us) | 336 us (334 us - 339 us) | 0.575 |
| unrotated L=7 | 570 us (567 us - 576 us) | 1.09 ms (1.09 ms - 1.23 ms) | 0.52 |
| unrotated L=9 | 1.25 ms (1.25 ms - 1.26 ms) | 2.55 ms (2.55 ms - 2.56 ms) | 0.489 |
| unrotated L=11 | 2.37 ms (2.36 ms - 2.45 ms) | 4.93 ms (4.92 ms - 4.93 ms) | 0.48 |
| unrotated L=13 | 4.07 ms (4.05 ms - 4.11 ms) | 8.54 ms (8.48 ms - 8.55 ms) | 0.477 |
| unrotated L=15 | 6.78 ms (6.67 ms - 6.94 ms) | 13.9 ms (13.9 ms - 14.1 ms) | 0.487 |
| unrotated L=17 | 10.3 ms (10.3 ms - 10.3 ms) | 20.9 ms (20.8 ms - 21.1 ms) | 0.494 |
| repetition L=3 | 20.7 us (19.1 us - 24.1 us) | 9.81 us (9.4 us - 10.3 us) | 2.11 |
| repetition L=5 | 29.2 us (28 us - 33.2 us) | 13.6 us (13.5 us - 14.5 us) | 2.14 |
| repetition L=9 | 59 us (57.1 us - 63 us) | 27.7 us (27.1 us - 28.4 us) | 2.13 |
| repetition L=17 | 156 us (154 us - 159 us) | 84.4 us (83 us - 87.3 us) | 1.85 |
| repetition L=33 | 557 us (553 us - 851 us) | 303 us (301 us - 311 us) | 1.84 |
| repetition L=65 | 2.17 ms (2.16 ms - 2.17 ms) | 1.17 ms (1.17 ms - 1.23 ms) | 1.85 |
| repetition L=101 | 5.16 ms (5.15 ms - 5.19 ms) | 2.82 ms (2.81 ms - 2.89 ms) | 1.83 |

#### dem_sample

| circuit | sdim | stim | sdim / stim | stim unpacked | sdim / stim (faster form) |
|---|---|---|---|---|---|
| rotated L=3 | 9.5 ns (9.46 ns - 9.54 ns) | 249 ns (248 ns - 250 ns) | 0.0382 | 69.2 ns (68.9 ns - 69.5 ns) | 0.137 |
| rotated L=5 | 53.1 ns (52.7 ns - 53.5 ns) | 2.1 us (2.1 us - 2.11 us) | 0.0253 | 673 ns (670 ns - 675 ns) | 0.079 |
| rotated L=7 | 133 ns (132 ns - 134 ns) | 953 ns (952 ns - 955 ns) | 0.139 | 2.16 us (2.16 us - 2.17 us) | 0.139 |
| rotated L=9 | 260 ns (260 ns - 261 ns) | 2.06 us (2.06 us - 2.06 us) | 0.126 | 3.14 us (3.13 us - 3.29 us) | 0.126 |
| rotated L=11 | 486 ns (484 ns - 492 ns) | 3.98 us (3.79 us - 3.99 us) | 0.122 | 4.55 us (4.53 us - 4.59 us) | 0.122 |
| rotated L=13 | 797 ns (796 ns - 811 ns) | 6.28 us (6.27 us - 6.28 us) | 0.127 | 7.51 us (7.5 us - 7.54 us) | 0.127 |
| rotated L=15 | 1.2 us (1.18 us - 1.21 us) | 10.3 us (10.2 us - 10.3 us) | 0.117 | 11.6 us (11.6 us - 11.6 us) | 0.117 |
| rotated L=17 | 1.75 us (1.75 us - 1.76 us) | 14.4 us (14.4 us - 14.4 us) | 0.122 | 16.9 us (16.9 us - 17.1 us) | 0.122 |
| rotated L=21 | 3.27 us (3.25 us - 3.33 us) | 28.1 us (28 us - 28.2 us) | 0.116 | 32.1 us (32.1 us - 33 us) | 0.116 |
| unrotated L=3 | 15.2 ns (15.1 ns - 15.2 ns) | 514 ns (511 ns - 515 ns) | 0.0295 | 110 ns (110 ns - 111 ns) | 0.137 |
| unrotated L=5 | 76.1 ns (76.1 ns - 76.2 ns) | 3.58 us (3.57 us - 3.59 us) | 0.0212 | 1.37 us (1.36 us - 1.37 us) | 0.0557 |
| unrotated L=7 | 205 ns (205 ns - 206 ns) | 1.69 us (1.68 us - 1.69 us) | 0.122 | 2.92 us (2.91 us - 2.95 us) | 0.122 |
| unrotated L=9 | 451 ns (451 ns - 463 ns) | 3.76 us (3.75 us - 3.77 us) | 0.12 | 4.6 us (4.59 us - 4.6 us) | 0.12 |
| unrotated L=11 | 832 ns (830 ns - 845 ns) | 7.03 us (7.03 us - 7.04 us) | 0.118 | 8.33 us (8.31 us - 8.51 us) | 0.118 |
| unrotated L=13 | 1.37 us (1.37 us - 1.37 us) | 12.4 us (12.4 us - 12.4 us) | 0.11 | 14.1 us (14.1 us - 14.2 us) | 0.11 |
| unrotated L=15 | 2.15 us (2.14 us - 2.15 us) | 18.8 us (18.8 us - 18.9 us) | 0.114 | 22 us (21.9 us - 22.5 us) | 0.114 |
| unrotated L=17 | 3.15 us (3.13 us - 3.21 us) | 28.3 us (28.2 us - 28.3 us) | 0.111 | 32.5 us (32.5 us - 32.6 us) | 0.111 |
| repetition L=3 | 3.04 ns (3.03 ns - 3.06 ns) | 30.4 ns (30.2 ns - 30.8 ns) | 0.0999 | 24.4 ns (23.8 ns - 24.9 ns) | 0.125 |
| repetition L=5 | 7.43 ns (7.41 ns - 7.5 ns) | 114 ns (114 ns - 114 ns) | 0.0653 | 64.9 ns (64.2 ns - 65.2 ns) | 0.114 |
| repetition L=9 | 25.4 ns (25.3 ns - 25.4 ns) | 1.08 us (1.08 us - 1.08 us) | 0.0235 | 322 ns (320 ns - 323 ns) | 0.079 |
| repetition L=17 | 78.6 ns (78.4 ns - 78.8 ns) | 750 ns (748 ns - 752 ns) | 0.105 | 1.83 us (1.83 us - 1.83 us) | 0.105 |
| repetition L=33 | 291 ns (291 ns - 294 ns) | 2.7 us (2.7 us - 2.7 us) | 0.108 | 3.72 us (3.7 us - 3.76 us) | 0.108 |
| repetition L=65 | 1.07 us (1.07 us - 1.08 us) | 10.5 us (10.5 us - 10.6 us) | 0.102 | 13.1 us (13 us - 13.1 us) | 0.102 |
| repetition L=101 | 2.57 us (2.53 us - 2.6 us) | 26.4 us (26.4 us - 26.4 us) | 0.0973 | 31 us (31 us - 31 us) | 0.0973 |

#### decoder_compile

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 102 us (93.9 us - 112 us) | 101 us (94.7 us - 112 us) | 278 us (269 us - 406 us) | 0.366 |
| rotated L=5 | 356 us (355 us - 374 us) | 358 us (353 us - 381 us) | 1.8 ms (1.79 ms - 1.81 ms) | 0.198 |
| rotated L=7 | 999 us (989 us - 1.01 ms) | 1.01 ms (991 us - 1.02 ms) | 5.5 ms (5.49 ms - 5.53 ms) | 0.182 |
| rotated L=9 | 2.04 ms (2.04 ms - 2.05 ms) | 2.1 ms (2.08 ms - 2.13 ms) | 12.3 ms (12.3 ms - 12.4 ms) | 0.165 |
| rotated L=11 | 3.77 ms (3.72 ms - 3.83 ms) | 4.57 ms (4.52 ms - 4.6 ms) | 23.4 ms (23.3 ms - 23.6 ms) | 0.162 |
| rotated L=13 | 6.27 ms (6.2 ms - 6.76 ms) | 7.66 ms (7.49 ms - 7.72 ms) | 39.6 ms (39.4 ms - 39.8 ms) | 0.159 |
| rotated L=15 | 10 ms (9.87 ms - 10.5 ms) | 13.3 ms (10.5 ms - 13.6 ms) | 61.8 ms (61.8 ms - 61.9 ms) | 0.162 |
| rotated L=17 | 14.8 ms (14.7 ms - 14.9 ms) | 18 ms (17.8 ms - 18.9 ms) | 91.4 ms (91.2 ms - 91.6 ms) | 0.162 |
| rotated L=21 | 31.9 ms (30.6 ms - 37.1 ms) | 35 ms (34.5 ms - 36.1 ms) | 177 ms (176 ms - 177 ms) | 0.18 |
| unrotated L=3 | 144 us (132 us - 155 us) | 140 us (130 us - 150 us) | 525 us (519 us - 535 us) | 0.273 |
| unrotated L=5 | 609 us (602 us - 622 us) | 611 us (598 us - 643 us) | 3.37 ms (3.37 ms - 3.38 ms) | 0.181 |
| unrotated L=7 | 1.72 ms (1.72 ms - 1.74 ms) | 1.79 ms (1.78 ms - 1.81 ms) | 10.5 ms (10.5 ms - 10.5 ms) | 0.164 |
| unrotated L=9 | 3.78 ms (3.71 ms - 3.86 ms) | 4.7 ms (4.66 ms - 4.72 ms) | 24 ms (23.8 ms - 24.2 ms) | 0.157 |
| unrotated L=11 | 7.04 ms (7.01 ms - 7.26 ms) | 8.97 ms (8.77 ms - 9.11 ms) | 45.5 ms (45.5 ms - 45.8 ms) | 0.155 |
| unrotated L=13 | 12.2 ms (12.2 ms - 12.4 ms) | 15.2 ms (12.3 ms - 16.1 ms) | 77.2 ms (77 ms - 77.5 ms) | 0.158 |
| unrotated L=15 | 19.7 ms (19.5 ms - 21.6 ms) | 20.9 ms (19.2 ms - 25 ms) | 121 ms (121 ms - 121 ms) | 0.162 |
| unrotated L=17 | 34 ms (30.3 ms - 36 ms) | 33.6 ms (33.4 ms - 34.6 ms) | 181 ms (181 ms - 182 ms) | 0.188 |
| repetition L=3 | 46 us (42.9 us - 50 us) | 52.3 us (47 us - 108 us) | 28.5 us (27.3 us - 31 us) | 1.62 |
| repetition L=5 | 71.2 us (69.1 us - 79.5 us) | 72.2 us (68.3 us - 73.3 us) | 66.1 us (65.7 us - 69.4 us) | 1.08 |
| repetition L=9 | 136 us (129 us - 149 us) | 133 us (128 us - 155 us) | 191 us (187 us - 193 us) | 0.71 |
| repetition L=17 | 365 us (360 us - 381 us) | 372 us (359 us - 383 us) | 654 us (653 us - 659 us) | 0.559 |
| repetition L=33 | 1.26 ms (1.25 ms - 1.28 ms) | 1.29 ms (1.29 ms - 1.32 ms) | 2.45 ms (2.4 ms - 2.48 ms) | 0.516 |
| repetition L=65 | 4.97 ms (4.95 ms - 5.08 ms) | 5.7 ms (5.67 ms - 5.75 ms) | 9.43 ms (9.38 ms - 9.49 ms) | 0.527 |
| repetition L=101 | 14.1 ms (14.1 ms - 14.5 ms) | 14.4 ms (14.3 ms - 14.4 ms) | 22.5 ms (22.4 ms - 22.5 ms) | 0.628 |

#### decode

| circuit | sdim | sdim fast | stim | sdim / stim |
|---|---|---|---|---|
| rotated L=3 | 69.8 ns (69.4 ns - 133 ns) | 53 ns (52.9 ns - 54.8 ns) | 60.2 ns (60 ns - 60.7 ns) | 1.16 |
| rotated L=5 | 348 ns (344 ns - 372 ns) | 353 ns (352 ns - 355 ns) | 362 ns (361 ns - 363 ns) | 0.963 |
| rotated L=7 | 876 ns (875 ns - 878 ns) | 1.11 us (1.11 us - 1.12 us) | 1.13 us (1.13 us - 1.13 us) | 0.772 |
| rotated L=9 | 1.84 us (1.83 us - 1.84 us) | 2.63 us (2.63 us - 2.64 us) | 2.6 us (2.59 us - 2.6 us) | 0.707 |
| rotated L=11 | 3.42 us (3.41 us - 3.42 us) | 5.07 us (5.06 us - 5.08 us) | 5.02 us (5.01 us - 5.03 us) | 0.681 |
| rotated L=13 | 6.06 us (6.05 us - 6.08 us) | 9.21 us (9.2 us - 9.22 us) | 8.77 us (8.75 us - 8.78 us) | 0.691 |
| rotated L=15 | 10 us (10 us - 10.1 us) | 13.7 us (13.7 us - 13.7 us) | 13.8 us (13.8 us - 13.9 us) | 0.725 |
| rotated L=17 | 16.2 us (16.2 us - 16.2 us) | 20.4 us (20.4 us - 20.4 us) | 20.6 us (20.6 us - 20.6 us) | 0.788 |
| rotated L=21 | 37.5 us (37.5 us - 37.5 us) | 39.8 us (39.8 us - 39.9 us) | 39.7 us (39.7 us - 39.8 us) | 0.945 |
| unrotated L=3 | 125 ns (125 ns - 191 ns) | 95.7 ns (95.4 ns - 97.2 ns) | 97 ns (96.6 ns - 97.2 ns) | 1.29 |
| unrotated L=5 | 578 ns (578 ns - 579 ns) | 688 ns (687 ns - 695 ns) | 684 ns (683 ns - 687 ns) | 0.846 |
| unrotated L=7 | 1.65 us (1.65 us - 1.65 us) | 2.21 us (2.21 us - 2.22 us) | 2.21 us (2.21 us - 2.22 us) | 0.744 |
| unrotated L=9 | 3.41 us (3.4 us - 3.42 us) | 5.27 us (5.27 us - 5.29 us) | 5.27 us (5.26 us - 5.27 us) | 0.648 |
| unrotated L=11 | 7.12 us (7.12 us - 7.13 us) | 10.2 us (10.2 us - 10.2 us) | 10.2 us (10.2 us - 10.2 us) | 0.695 |
| unrotated L=13 | 13.3 us (13.3 us - 13.3 us) | 17.5 us (17.5 us - 17.8 us) | 17.4 us (17.4 us - 17.5 us) | 0.762 |
| unrotated L=15 | 23.5 us (23.5 us - 23.5 us) | 28.1 us (28 us - 28.1 us) | 26.4 us (26.3 us - 26.5 us) | 0.889 |
| unrotated L=17 | 39 us (39 us - 39 us) | 40.3 us (40.3 us - 40.3 us) | 42.2 us (42 us - 42.3 us) | 0.924 |
| repetition L=3 | 27.9 ns (27.9 ns - 28.1 ns) | 20.5 ns (20.4 ns - 22.5 ns) | 23.2 ns (23.1 ns - 23.6 ns) | 1.2 |
| repetition L=5 | 48.3 ns (48 ns - 112 ns) | 40.1 ns (39.9 ns - 41.9 ns) | 43.5 ns (43.3 ns - 43.7 ns) | 1.11 |
| repetition L=9 | 135 ns (134 ns - 135 ns) | 117 ns (116 ns - 119 ns) | 122 ns (122 ns - 123 ns) | 1.1 |
| repetition L=17 | 381 ns (375 ns - 391 ns) | 390 ns (390 ns - 393 ns) | 404 ns (402 ns - 407 ns) | 0.942 |
| repetition L=33 | 967 ns (966 ns - 973 ns) | 1.5 us (1.5 us - 1.51 us) | 1.5 us (1.5 us - 1.51 us) | 0.643 |
| repetition L=65 | 3.13 us (3.12 us - 3.13 us) | 6.27 us (6.27 us - 6.29 us) | 6.52 us (6.51 us - 6.54 us) | 0.479 |
| repetition L=101 | 7.6 us (7.59 us - 13.9 us) | 16 us (16 us - 16.1 us) | 16 us (15.9 us - 16 us) | 0.475 |

#### First call (compile or JIT included)

Per-call steps: the first call alone. Per-shot steps: the first call of 16 shots, which holds any JIT compilation.

| circuit | tool | build | dem | frame_compile | frame_sample | dem_compile | dem_sample | decoder_compile | decode |
|---|---|---|---|---|---|---|---|---|---|
| rotated L=3 | sdim | 1.3 ms | 519 us | 34.5 ms | 10.8 ms | 220 us | 14 us | 7.49 ms | 168 us |
| rotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 6.89 ms | 163 us |
| rotated L=3 | stim | 314 us | 632 us | 197 us | 15.5 us | 66.6 us | 24.2 us | 372 us | 276 us |
| rotated L=5 | sdim | 1.68 ms | 1.73 ms | 36.2 ms | 11.8 ms | 350 us | 15.9 us | 8.26 ms | 523 us |
| rotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.26 ms | 436 us |
| rotated L=5 | stim | 1.06 ms | 4.49 ms | 322 us | 31.9 us | 242 us | 128 us | 1.91 ms | 424 us |
| rotated L=7 | sdim | 2.72 ms | 4.65 ms | 37.5 ms | 305 us | 579 us | 18.2 us | 8.55 ms | 1.09 ms |
| rotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 8.06 ms | 785 us |
| rotated L=7 | stim | 2.77 ms | 14.7 ms | 240 us | 53.8 us | 796 us | 409 us | 5.79 ms | 758 us |
| rotated L=9 | sdim | 4.42 ms | 9.62 ms | 59.5 ms | 496 us | 1.13 ms | 23.2 us | 9.62 ms | 2.18 ms |
| rotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 10.1 ms | 1.69 ms |
| rotated L=9 | stim | 5.26 ms | 35.1 ms | 299 us | 85.2 us | 1.61 ms | 931 us | 12.9 ms | 1.41 ms |
| rotated L=11 | sdim | 5.98 ms | 17.3 ms | 42.8 ms | 807 us | 2 ms | 26.9 us | 11.3 ms | 3.8 ms |
| rotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 11.9 ms | 3.01 ms |
| rotated L=11 | stim | 9.38 ms | 68.6 ms | 380 us | 143 us | 3.38 ms | 1.79 ms | 23.9 ms | 2.48 ms |
| rotated L=13 | sdim | 9.3 ms | 29.1 ms | 48.5 ms | 1.13 ms | 3.66 ms | 38.1 us | 14.2 ms | 6.45 ms |
| rotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 15.7 ms | 5.57 ms |
| rotated L=13 | stim | 15.6 ms | 121 ms | 506 us | 228 us | 4.85 ms | 3.15 ms | 40.5 ms | 4.49 ms |
| rotated L=15 | sdim | 13.5 ms | 44.5 ms | 58.4 ms | 1.67 ms | 5.65 ms | 48.7 us | 20.4 ms | 12.4 ms |
| rotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 20.5 ms | 7.39 ms |
| rotated L=15 | stim | 23.7 ms | 191 ms | 687 us | 339 us | 7.69 ms | 4.95 ms | 62.3 ms | 6.42 ms |
| rotated L=17 | sdim | 35 ms | 64.7 ms | 68.2 ms | 2.72 ms | 10.1 ms | 67.3 us | 22.7 ms | 14.5 ms |
| rotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 26.3 ms | 10.5 ms |
| rotated L=17 | stim | 34.7 ms | 288 ms | 836 us | 486 us | 11.3 ms | 7.18 ms | 92.4 ms | 9.38 ms |
| rotated L=21 | sdim | 34 ms | 124 ms | 93.7 ms | 6.31 ms | 14 ms | 109 us | 40.9 ms | 34.9 ms |
| rotated L=21 | sdim fast | not run | not run | not run | not run | not run | not run | 41.6 ms | 23.5 ms |
| rotated L=21 | stim | 64.5 ms | 579 ms | 1.28 ms | 976 us | 21.5 ms | 13.9 ms | 176 ms | 17.9 ms |
| unrotated L=3 | sdim | 1.37 ms | 700 us | 35 ms | 10.9 ms | 269 us | 14.5 us | 7.64 ms | 262 us |
| unrotated L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 7.22 ms | 233 us |
| unrotated L=3 | stim | 409 us | 1.41 ms | 195 us | 21.9 us | 102 us | 39.4 us | 752 us | 286 us |
| unrotated L=5 | sdim | 1.96 ms | 2.97 ms | 37.3 ms | 12.8 ms | 441 us | 16.9 us | 8.26 ms | 728 us |
| unrotated L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.63 ms | 551 us |
| unrotated L=5 | stim | 2.24 ms | 8.61 ms | 229 us | 40.1 us | 420 us | 247 us | 3.72 ms | 564 us |
| unrotated L=7 | sdim | 3.98 ms | 8.27 ms | 59 ms | 623 us | 1.12 ms | 20.2 us | 9.26 ms | 2.04 ms |
| unrotated L=7 | sdim fast | not run | not run | not run | not run | not run | not run | 9.07 ms | 1.48 ms |
| unrotated L=7 | stim | 4.6 ms | 28.7 ms | 272 us | 73.2 us | 1.24 ms | 775 us | 11 ms | 1.29 ms |
| unrotated L=9 | sdim | 5.94 ms | 17.9 ms | 45.1 ms | 776 us | 2.29 ms | 26.3 us | 12 ms | 3.99 ms |
| unrotated L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 11.7 ms | 3.04 ms |
| unrotated L=9 | stim | 9.27 ms | 68.5 ms | 367 us | 142 us | 2.85 ms | 1.91 ms | 24.3 ms | 2.68 ms |
| unrotated L=11 | sdim | 9.91 ms | 32.9 ms | 53.7 ms | 1.4 ms | 4.34 ms | 40.4 us | 15 ms | 8.18 ms |
| unrotated L=11 | sdim fast | not run | not run | not run | not run | not run | not run | 16 ms | 5.4 ms |
| unrotated L=11 | stim | 17.1 ms | 134 ms | 533 us | 251 us | 5.5 ms | 3.58 ms | 47.2 ms | 4.84 ms |
| unrotated L=13 | sdim | 32.4 ms | 55.3 ms | 65.5 ms | 4.67 ms | 7.1 ms | 55.8 us | 21.3 ms | 12.6 ms |
| unrotated L=13 | sdim fast | not run | not run | not run | not run | not run | not run | 23.5 ms | 9.01 ms |
| unrotated L=13 | stim | 29.5 ms | 234 ms | 950 us | 495 us | 9.33 ms | 6.05 ms | 77.5 ms | 8.69 ms |
| unrotated L=15 | sdim | 39.5 ms | 84.1 ms | 78.6 ms | 5.41 ms | 11 ms | 79.7 us | 67 ms | 19.7 ms |
| unrotated L=15 | sdim fast | not run | not run | not run | not run | not run | not run | 33.1 ms | 13 ms |
| unrotated L=15 | stim | 44.5 ms | 380 ms | 998 us | 622 us | 14.5 ms | 9.48 ms | 122 ms | 12 ms |
| unrotated L=17 | sdim | 34.3 ms | 124 ms | 99.7 ms | 7.08 ms | 14.5 ms | 105 us | 94.9 ms | 34.5 ms |
| unrotated L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 44.8 ms | 20.9 ms |
| unrotated L=17 | stim | 65.3 ms | 571 ms | 1.29 ms | 905 us | 21.7 ms | 14.1 ms | 180 ms | 19.3 ms |
| repetition L=3 | sdim | 1.13 ms | 275 us | 34.2 ms | 9.52 ms | 153 us | 13.1 us | 7.21 ms | 94.2 us |
| repetition L=3 | sdim fast | not run | not run | not run | not run | not run | not run | 6.93 ms | 94.1 us |
| repetition L=3 | stim | 146 us | 88 us | 203 us | 12.2 us | 38.8 us | 10.5 us | 116 us | 245 us |
| repetition L=5 | sdim | 1.29 ms | 437 us | 35.1 ms | 9.74 ms | 196 us | 14.6 us | 7.76 ms | 158 us |
| repetition L=5 | sdim fast | not run | not run | not run | not run | not run | not run | 7.01 ms | 145 us |
| repetition L=5 | stim | 261 us | 248 us | 219 us | 15.1 us | 47.2 us | 14.8 us | 153 us | 260 us |
| repetition L=9 | sdim | 1.56 ms | 739 us | 35.2 ms | 9.79 ms | 295 us | 15.1 us | 7.77 ms | 352 us |
| repetition L=9 | sdim fast | not run | not run | not run | not run | not run | not run | 7.04 ms | 301 us |
| repetition L=9 | stim | 646 us | 947 us | 207 us | 25.2 us | 73.5 us | 26.9 us | 279 us | 309 us |
| repetition L=17 | sdim | 2.37 ms | 2.31 ms | 36.1 ms | 208 us | 379 us | 16.3 us | 7.89 ms | 697 us |
| repetition L=17 | sdim fast | not run | not run | not run | not run | not run | not run | 7.3 ms | 579 us |
| repetition L=17 | stim | 2.04 ms | 4.17 ms | 235 us | 45.7 us | 151 us | 75.5 us | 962 us | 501 us |
| repetition L=33 | sdim | 5.34 ms | 7.83 ms | 39 ms | 422 us | 1 ms | 21.7 us | 8.74 ms | 2.05 ms |
| repetition L=33 | sdim fast | not run | not run | not run | not run | not run | not run | 8.48 ms | 1.96 ms |
| repetition L=33 | stim | 6.16 ms | 18.3 ms | 395 us | 112 us | 388 us | 265 us | 2.68 ms | 1.26 ms |
| repetition L=65 | sdim | 32.3 ms | 29.2 ms | 50.8 ms | 1.18 ms | 3.61 ms | 37.5 us | 12.5 ms | 7.52 ms |
| repetition L=65 | sdim fast | not run | not run | not run | not run | not run | not run | 13.7 ms | 6.78 ms |
| repetition L=65 | stim | 22.7 ms | 82.3 ms | 593 us | 377 us | 1.57 ms | 1.02 ms | 9.77 ms | 4.98 ms |
| repetition L=101 | sdim | 36.9 ms | 68.8 ms | 61.9 ms | 2.82 ms | 8.38 ms | 86.5 us | 22.8 ms | 28 ms |
| repetition L=101 | sdim fast | not run | not run | not run | not run | not run | not run | 23.1 ms | 17.1 ms |
| repetition L=101 | stim | 53.9 ms | 212 ms | 1.53 ms | 897 us | 3.4 ms | 2.44 ms | 22.8 ms | 11.6 ms |

#### Fitted exponents

Least-squares slope b of log(time) against log(L), over the circuits of one code (at least 3 points).

| circuits | step | sdim: b in t ~ L^b | stim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=dep | build | 2.70 (9 pts) | 2.85 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.36 (9 pts) | 3.56 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 1.90 (9 pts) | 2.19 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 2.66 (9 pts) | 2.16 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.88 (9 pts) | 3.37 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 2.96 (9 pts) | 2.23 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decoder_compile | 2.96 (9 pts) | 3.29 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | decode | 3.17 (9 pts) | 3.33 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 2.92 (8 pts) | 3.02 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.54 (8 pts) | 3.61 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.40 (8 pts) | 2.42 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 3.01 (8 pts) | 2.03 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.07 (8 pts) | 3.44 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.07 (8 pts) | 2.11 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decoder_compile | 3.12 (8 pts) | 3.35 (8 pts) |
| family=surface, rotated=False, d=2, noise=dep | decode | 3.29 (8 pts) | 3.46 (8 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.69 (7 pts) | 1.79 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.04 (7 pts) | 2.37 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 0.86 (7 pts) | 1.23 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 1.52 (7 pts) | 1.63 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.62 (7 pts) | 1.67 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.92 (7 pts) | 1.77 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decoder_compile | 1.65 (7 pts) | 1.91 (7 pts) |
| family=repetition, rotated=True, d=2, noise=dep | decode | 1.60 (7 pts) | 1.90 (7 pts) |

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
Run 2026-12-15T02:15:22 to 2026-12-15T02:18:57: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.0/1.2/15.6 at the start and 1.1/1.1/12.6 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit b7c4433ebb08.
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit b7c4433ebb081e34a98482fafdc9fab459c1c7f0
- xtim: engine xtim-engine-19, numpy 2.5.5, xtim 4.4.0, xtim_commit 112136dcacde

Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. At d = 2 only the rates and joint rates apply. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error). `xtim twirl` is xtim's twirl record sampler, which draws each noise channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler (`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `dep` is stim-style circuit noise (DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.

Verdicts: 48 agree (of 48 comparisons).

| circuit | samplers | verdict | tests | max abs z | threshold | mean z^2 | shots | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 45 | 2.39 | 4.24 | 1.37 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 45 | 2.71 | 4.24 | 1.39 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 45 | 3.29 | 4.24 | 0.98 | 1,000,000 / 1,000,000 | 0.0430 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.79 | 4.24 | 1.08 | 1,000,000 / 1,000,000 | 0.0431 | 2.9e-04 | 1.8e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 45 | 1.79 | 4.24 | 0.73 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 45 | 1.82 | 4.24 | 0.70 | 1,000,000 / 1,000,000 | 0.0653 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 45 | 2.03 | 4.24 | 0.62 | 1,000,000 / 1,000,000 | 0.0652 | 3.5e-04 | 2.2e-03 |
| repetition-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 45 | 2.44 | 4.24 | 0.65 | 1,000,000 / 1,000,000 | 0.0651 | 3.5e-04 | 2.2e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.59 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.91 | 4.67 | 1.04 | 1,000,000 / 1,000,000 | 0.0667 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.06 | 4.67 | 0.96 | 1,000,000 / 1,000,000 | 0.0665 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.67 | 4.67 | 0.93 | 1,000,000 / 1,000,000 | 0.0666 | 3.5e-04 | 2.3e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 3.50 | 4.67 | 1.30 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.35 | 4.67 | 1.35 | 1,000,000 / 1,000,000 | 0.1098 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 3.05 | 4.67 | 1.13 | 1,000,000 / 1,000,000 | 0.1095 | 4.4e-04 | 2.9e-03 |
| rotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 4.19 | 4.67 | 1.50 | 1,000,000 / 1,000,000 | 0.1096 | 4.4e-04 | 2.9e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 703 | 2.84 | 4.82 | 0.95 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 703 | 2.94 | 4.82 | 0.94 | 1,000,000 / 1,000,000 | 0.0650 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 703 | 3.08 | 4.82 | 0.97 | 1,000,000 / 1,000,000 | 0.0650 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.24 | 4.82 | 1.07 | 1,000,000 / 1,000,000 | 0.0649 | 3.5e-04 | 2.4e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 703 | 3.70 | 4.82 | 1.06 | 1,000,000 / 1,000,000 | 0.1188 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 703 | 2.85 | 4.82 | 1.02 | 1,000,000 / 1,000,000 | 0.1189 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 703 | 2.93 | 4.82 | 1.04 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| unrotated-L3-r3-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 703 | 3.31 | 4.82 | 0.89 | 1,000,000 / 1,000,000 | 0.1187 | 4.6e-04 | 3.1e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.64 | 4.67 | 0.90 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.09 | 4.67 | 1.01 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.72 | 4.67 | 0.98 | 1,000,000 / 1,000,000 | 0.0463 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.88 | 4.67 | 0.83 | 1,000,000 / 1,000,000 | 0.0464 | 3.0e-04 | 2.0e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 325 | 2.98 | 4.67 | 1.17 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 325 | 3.12 | 4.67 | 1.06 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 325 | 2.60 | 4.67 | 0.94 | 1,000,000 / 1,000,000 | 0.0745 | 3.7e-04 | 2.5e-03 |
| repetition-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 325 | 2.99 | 4.67 | 1.02 | 1,000,000 / 1,000,000 | 0.0744 | 3.7e-04 | 2.5e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 4.71 | 5.27 | 1.01 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 3.86 | 5.27 | 1.03 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 3.63 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.0695 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 4.69 | 5.27 | 0.97 | 1,000,000 / 1,000,000 | 0.0694 | 3.6e-04 | 2.6e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 7,381 | 3.64 | 5.27 | 0.91 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 7,381 | 4.13 | 5.27 | 0.93 | 1,000,000 / 1,000,000 | 0.1359 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 7,381 | 4.14 | 5.27 | 1.00 | 1,000,000 / 1,000,000 | 0.1359 | 4.8e-04 | 3.5e-03 |
| rotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 7,381 | 3.65 | 5.27 | 0.95 | 1,000,000 / 1,000,000 | 0.1358 | 4.8e-04 | 3.5e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 3.73 | 5.45 | 0.96 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 4.79 | 5.45 | 1.04 | 1,000,000 / 1,000,000 | 0.0692 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.04 | 5.45 | 0.99 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-biased10-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 3.99 | 5.45 | 0.95 | 1,000,000 / 1,000,000 | 0.0690 | 3.6e-04 | 2.7e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim frame | agree | 20,301 | 4.16 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / sdim DEM | agree | 20,301 | 4.30 | 5.45 | 1.00 | 1,000,000 / 1,000,000 | 0.1390 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim DEM / sdim DEM | agree | 20,301 | 4.25 | 5.45 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |
| unrotated-L5-r5-d2-dep-p0.01 | xtim twirl / xtim DEM | agree | 20,301 | 4.29 | 5.45 | 1.02 | 1,000,000 / 1,000,000 | 0.1389 | 4.9e-04 | 3.6e-03 |

DEM lines. sdim's lines are `DetectorErrorModel.to_lines()` (each with the probability that it moves the outcome); xtim's are the `error(p)` lines of `detector_error_model_text()` (exact: no approximation of disjoint errors, no decomposition). The lines of each tool are grouped by symptom and the lines of a group combined as independent events (p + q - 2pq). `only` counts symptoms that one tool has and the other does not; the differences are over the common symptoms, relative to xtim's probability.

Verdicts: 12 equal (of 12 circuits).

| circuit | verdict | lines sdim / xtim | symptoms sdim / xtim | common | only sdim / only xtim | largest p only in sdim / xtim | max abs diff | max rel diff | sdim empty-symptom p |
|---|---|---|---|---|---|---|---|---|---|
| repetition-L3-r3-d2-biased10-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.61e-16 | 0.00e+00 |
| repetition-L3-r3-d2-dep-p0.01 | equal | 21 / 21 | 21 / 21 | 21 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.45e-16 | 0.00e+00 |
| rotated-L3-r3-d2-biased10-p0.01 | equal | 159 / 159 | 159 / 159 | 159 | 0 / 0 | 0.00e+00 / 0.00e+00 | 5.55e-17 | 1.27e-15 | 0.00e+00 |
| rotated-L3-r3-d2-dep-p0.01 | equal | 221 / 221 | 221 / 221 | 221 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.39e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L3-r3-d2-biased10-p0.01 | equal | 283 / 283 | 283 / 283 | 283 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 1.27e-15 | 0.00e+00 |
| unrotated-L3-r3-d2-dep-p0.01 | equal | 431 / 431 | 431 / 431 | 431 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.08e-17 | 6.48e-16 | 0.00e+00 |
| repetition-L5-r5-d2-biased10-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.61e-16 | 0.00e+00 |
| repetition-L5-r5-d2-dep-p0.01 | equal | 65 / 65 | 65 / 65 | 65 | 0 / 0 | 0.00e+00 / 0.00e+00 | 3.47e-18 | 1.45e-16 | 0.00e+00 |
| rotated-L5-r5-d2-biased10-p0.01 | equal | 1075 / 1075 | 1075 / 1075 | 1075 | 0 / 0 | 0.00e+00 / 0.00e+00 | 1.11e-16 | 1.27e-15 | 0.00e+00 |
| rotated-L5-r5-d2-dep-p0.01 | equal | 1679 / 1679 | 1679 / 1679 | 1679 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.78e-17 | 8.11e-16 | 0.00e+00 |
| unrotated-L5-r5-d2-biased10-p0.01 | equal | 1995 / 1995 | 1995 / 1995 | 1995 | 0 / 0 | 0.00e+00 / 0.00e+00 | 5.55e-17 | 1.27e-15 | 0.00e+00 |
| unrotated-L5-r5-d2-dep-p0.01 | equal | 3235 / 3235 | 3235 / 3235 | 3235 | 0 / 0 | 0.00e+00 / 0.00e+00 | 2.08e-17 | 6.48e-16 | 0.00e+00 |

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

- `build`: xtim faster on 0 of 38 circuits, sdim on 38; sdim / xtim from 0.575 to 0.97.
- `dem`: xtim faster on 0 of 38 circuits, sdim on 38; sdim / xtim from 0.224 to 0.727.
- `frame_compile`: xtim faster on 0 of 38 circuits, sdim on 38; sdim / xtim from 0.0127 to 0.701.
- `frame_sample`: xtim faster on 36 of 38 circuits, sdim on 2; sdim / xtim from 0.942 to 5.65.
- `dem_compile`: xtim faster on 3 of 38 circuits, sdim on 35; sdim / xtim from 0.194 to 1.4.
- `dem_sample`: xtim faster on 36 of 38 circuits, sdim on 2; sdim / xtim from 0.505 to 5.66.


#### build


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 111 us (106 us - 131 us) | 114 us (111 us - 119 us) | 0.97 |
| biased | repetition L=9 | 432 us (413 us - 452 us) | 545 us (539 us - 1.03 ms) | 0.792 |
| biased | repetition L=27 | 2.62 ms (2.61 ms - 2.7 ms) | 3.43 ms (3.38 ms - 3.48 ms) | 0.763 |
| biased | repetition L=81 | 21.3 ms (21 ms - 34.5 ms) | 27.2 ms (27.1 ms - 27.4 ms) | 0.783 |
| biased | rotated L=3 | 212 us (206 us - 221 us) | 285 us (276 us - 349 us) | 0.742 |
| biased | rotated L=5 | 543 us (536 us - 557 us) | 857 us (847 us - 873 us) | 0.633 |
| biased | rotated L=7 | 1.28 ms (1.27 ms - 1.29 ms) | 2.08 ms (2.07 ms - 2.12 ms) | 0.616 |
| biased | rotated L=9 | 2.55 ms (2.48 ms - 2.86 ms) | 4.25 ms (4.21 ms - 4.33 ms) | 0.602 |
| biased | rotated L=11 | 4.29 ms (4.28 ms - 4.3 ms) | 7.24 ms (7.23 ms - 7.26 ms) | 0.592 |
| biased | rotated L=13 | 7.03 ms (6.96 ms - 21.8 ms) | 11.8 ms (11.7 ms - 11.9 ms) | 0.594 |
| biased | rotated L=15 | 10.7 ms (10.5 ms - 11 ms) | 18.1 ms (18.1 ms - 21.4 ms) | 0.592 |
| biased | rotated L=17 | 16 ms (15.6 ms - 16.1 ms) | 26.4 ms (26.1 ms - 30.2 ms) | 0.608 |
| biased | rotated L=19 | 22 ms (21.8 ms - 35.7 ms) | 36.7 ms (36.5 ms - 36.8 ms) | 0.599 |
| biased | unrotated L=3 | 247 us (241 us - 259 us) | 350 us (341 us - 361 us) | 0.706 |
| biased | unrotated L=5 | 766 us (762 us - 782 us) | 1.28 ms (1.27 ms - 1.3 ms) | 0.597 |
| biased | unrotated L=7 | 2.02 ms (2.01 ms - 2.03 ms) | 3.4 ms (3.38 ms - 3.43 ms) | 0.596 |
| biased | unrotated L=9 | 4.14 ms (4.13 ms - 4.16 ms) | 7.2 ms (7.18 ms - 7.24 ms) | 0.575 |
| biased | unrotated L=11 | 7.61 ms (7.59 ms - 23.6 ms) | 13.2 ms (13.1 ms - 13.2 ms) | 0.578 |
| biased | unrotated L=13 | 13.2 ms (13.1 ms - 13.4 ms) | 21.7 ms (21.7 ms - 25.5 ms) | 0.606 |
| dep | repetition L=3 | 91.1 us (86.2 us - 99.4 us) | 94.8 us (92.7 us - 100 us) | 0.961 |
| dep | repetition L=9 | 370 us (368 us - 376 us) | 472 us (458 us - 1.15 ms) | 0.783 |
| dep | repetition L=27 | 2.5 ms (2.48 ms - 2.55 ms) | 3.23 ms (3.21 ms - 3.25 ms) | 0.774 |
| dep | repetition L=81 | 20.9 ms (20.5 ms - 34.1 ms) | 26.8 ms (26.7 ms - 26.8 ms) | 0.779 |
| dep | rotated L=3 | 168 us (166 us - 181 us) | 231 us (223 us - 298 us) | 0.727 |
| dep | rotated L=5 | 489 us (485 us - 499 us) | 779 us (773 us - 972 us) | 0.628 |
| dep | rotated L=7 | 1.12 ms (1.11 ms - 1.13 ms) | 1.92 ms (1.91 ms - 1.95 ms) | 0.584 |
| dep | rotated L=9 | 2.36 ms (2.35 ms - 2.39 ms) | 4.05 ms (4.03 ms - 4.1 ms) | 0.583 |
| dep | rotated L=11 | 4.14 ms (4.12 ms - 4.15 ms) | 7.1 ms (7.09 ms - 7.12 ms) | 0.583 |
| dep | rotated L=13 | 6.99 ms (6.82 ms - 22.7 ms) | 11.7 ms (11.7 ms - 11.8 ms) | 0.595 |
| dep | rotated L=15 | 10.7 ms (10.4 ms - 11 ms) | 17.9 ms (17.7 ms - 21.2 ms) | 0.596 |
| dep | rotated L=17 | 16.3 ms (16.1 ms - 16.4 ms) | 25.6 ms (25.6 ms - 29.6 ms) | 0.635 |
| dep | rotated L=19 | 22.4 ms (22.2 ms - 35.9 ms) | 36.2 ms (35.9 ms - 36.5 ms) | 0.619 |
| dep | unrotated L=3 | 206 us (203 us - 212 us) | 297 us (292 us - 306 us) | 0.695 |
| dep | unrotated L=5 | 715 us (712 us - 729 us) | 1.24 ms (1.23 ms - 1.25 ms) | 0.577 |
| dep | unrotated L=7 | 1.94 ms (1.93 ms - 1.95 ms) | 3.29 ms (3.27 ms - 3.35 ms) | 0.588 |
| dep | unrotated L=9 | 4.09 ms (4.08 ms - 4.17 ms) | 7.02 ms (6.99 ms - 7.12 ms) | 0.583 |
| dep | unrotated L=11 | 7.51 ms (7.47 ms - 23.3 ms) | 13 ms (12.9 ms - 13.2 ms) | 0.577 |
| dep | unrotated L=13 | 13.3 ms (13.2 ms - 13.3 ms) | 21.5 ms (21.5 ms - 25 ms) | 0.619 |

#### dem


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 75.2 us (70.1 us - 97.6 us) | 111 us (102 us - 122 us) | 0.679 |
| biased | repetition L=9 | 346 us (342 us - 373 us) | 503 us (473 us - 607 us) | 0.687 |
| biased | repetition L=27 | 2.38 ms (2.38 ms - 2.68 ms) | 4.21 ms (4.17 ms - 4.23 ms) | 0.566 |
| biased | repetition L=81 | 20.1 ms (19.9 ms - 22.5 ms) | 35 ms (34.5 ms - 36.6 ms) | 0.572 |
| biased | rotated L=3 | 257 us (250 us - 281 us) | 359 us (346 us - 611 us) | 0.714 |
| biased | rotated L=5 | 1.01 ms (1 ms - 1.04 ms) | 1.58 ms (1.57 ms - 1.65 ms) | 0.639 |
| biased | rotated L=7 | 2.81 ms (2.78 ms - 2.83 ms) | 3.97 ms (3.85 ms - 4.02 ms) | 0.708 |
| biased | rotated L=9 | 5.85 ms (5.81 ms - 6.75 ms) | 9.79 ms (8.98 ms - 9.82 ms) | 0.597 |
| biased | rotated L=11 | 10.9 ms (10.8 ms - 13.3 ms) | 18.3 ms (17 ms - 19 ms) | 0.596 |
| biased | rotated L=13 | 18.5 ms (18.4 ms - 20.9 ms) | 29.7 ms (29.2 ms - 29.9 ms) | 0.625 |
| biased | rotated L=15 | 30.3 ms (30.2 ms - 33.8 ms) | 47.8 ms (46.7 ms - 50 ms) | 0.634 |
| biased | rotated L=17 | 48 ms (47.8 ms - 52.3 ms) | 66.1 ms (64.1 ms - 67.1 ms) | 0.727 |
| biased | rotated L=19 | 71.4 ms (71.3 ms - 77.4 ms) | 100 ms (97.8 ms - 101 ms) | 0.714 |
| biased | unrotated L=3 | 350 us (343 us - 377 us) | 493 us (475 us - 521 us) | 0.71 |
| biased | unrotated L=5 | 1.65 ms (1.63 ms - 1.69 ms) | 2.74 ms (2.67 ms - 2.88 ms) | 0.601 |
| biased | unrotated L=7 | 4.76 ms (4.74 ms - 5.57 ms) | 7.85 ms (7.5 ms - 8.11 ms) | 0.607 |
| biased | unrotated L=9 | 10.8 ms (10.7 ms - 11.9 ms) | 17.7 ms (16.8 ms - 18.5 ms) | 0.607 |
| biased | unrotated L=11 | 21.1 ms (21 ms - 23.7 ms) | 31.8 ms (31.1 ms - 32.1 ms) | 0.663 |
| biased | unrotated L=13 | 37.3 ms (36.8 ms - 40.9 ms) | 56.9 ms (56.3 ms - 58.2 ms) | 0.656 |
| dep | repetition L=3 | 27.1 us (24 us - 35.7 us) | 112 us (109 us - 125 us) | 0.242 |
| dep | repetition L=9 | 190 us (183 us - 205 us) | 501 us (491 us - 543 us) | 0.38 |
| dep | repetition L=27 | 1.69 ms (1.67 ms - 1.86 ms) | 4.36 ms (4.26 ms - 4.37 ms) | 0.387 |
| dep | repetition L=81 | 21.1 ms (20.7 ms - 23.5 ms) | 36.1 ms (34.4 ms - 37.1 ms) | 0.584 |
| dep | rotated L=3 | 102 us (97 us - 113 us) | 416 us (404 us - 653 us) | 0.245 |
| dep | rotated L=5 | 486 us (479 us - 492 us) | 2.11 ms (2.09 ms - 2.15 ms) | 0.231 |
| dep | rotated L=7 | 1.37 ms (1.35 ms - 1.39 ms) | 5.85 ms (5.79 ms - 5.94 ms) | 0.234 |
| dep | rotated L=9 | 2.99 ms (2.95 ms - 3.61 ms) | 12.7 ms (11.8 ms - 13.1 ms) | 0.236 |
| dep | rotated L=11 | 6.52 ms (6.43 ms - 8.41 ms) | 25.4 ms (24.9 ms - 25.7 ms) | 0.257 |
| dep | rotated L=13 | 12.4 ms (12.1 ms - 13.7 ms) | 40.6 ms (40 ms - 41.8 ms) | 0.306 |
| dep | rotated L=15 | 21.3 ms (21.3 ms - 23.2 ms) | 63.8 ms (61.4 ms - 65.3 ms) | 0.334 |
| dep | rotated L=17 | 32.4 ms (32.1 ms - 34.6 ms) | 95 ms (93.5 ms - 95.7 ms) | 0.341 |
| dep | rotated L=19 | 47.4 ms (47.3 ms - 51.4 ms) | 139 ms (136 ms - 139 ms) | 0.341 |
| dep | unrotated L=3 | 155 us (153 us - 165 us) | 586 us (569 us - 590 us) | 0.264 |
| dep | unrotated L=5 | 821 us (812 us - 917 us) | 3.49 ms (3.34 ms - 3.75 ms) | 0.235 |
| dep | unrotated L=7 | 2.43 ms (2.42 ms - 2.72 ms) | 10.9 ms (10.8 ms - 10.9 ms) | 0.224 |
| dep | unrotated L=9 | 6.69 ms (6.57 ms - 7.92 ms) | 25.3 ms (25.1 ms - 25.6 ms) | 0.265 |
| dep | unrotated L=11 | 14.6 ms (14.6 ms - 16.1 ms) | 45.7 ms (45.6 ms - 46.8 ms) | 0.32 |
| dep | unrotated L=13 | 26.8 ms (26.7 ms - 29.3 ms) | 82.2 ms (81.5 ms - 84 ms) | 0.326 |

#### frame_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 144 us (136 us - 185 us) | 205 us (189 us - 479 us) | 0.701 |
| biased | repetition L=9 | 253 us (243 us - 295 us) | 811 us (766 us - 842 us) | 0.312 |
| biased | repetition L=27 | 635 us (624 us - 683 us) | 6.07 ms (6.02 ms - 6.1 ms) | 0.105 |
| biased | repetition L=81 | 2.82 ms (2.8 ms - 3.1 ms) | 64.3 ms (64.2 ms - 64.5 ms) | 0.0438 |
| biased | rotated L=3 | 225 us (216 us - 275 us) | 564 us (555 us - 617 us) | 0.399 |
| biased | rotated L=5 | 340 us (326 us - 384 us) | 2.05 ms (2.04 ms - 2.15 ms) | 0.166 |
| biased | rotated L=7 | 529 us (513 us - 571 us) | 5.58 ms (5.39 ms - 5.88 ms) | 0.0948 |
| biased | rotated L=9 | 773 us (766 us - 842 us) | 11.9 ms (11.8 ms - 11.9 ms) | 0.065 |
| biased | rotated L=11 | 1.13 ms (1.12 ms - 1.19 ms) | 23.4 ms (23 ms - 24.2 ms) | 0.0483 |
| biased | rotated L=13 | 1.64 ms (1.62 ms - 1.69 ms) | 38 ms (37.8 ms - 38.1 ms) | 0.0431 |
| biased | rotated L=15 | 2.31 ms (2.3 ms - 2.45 ms) | 63.4 ms (62.6 ms - 64.7 ms) | 0.0365 |
| biased | rotated L=17 | 3.21 ms (3.14 ms - 3.55 ms) | 101 ms (101 ms - 101 ms) | 0.0319 |
| biased | rotated L=19 | 4.49 ms (4.42 ms - 7.56 ms) | 153 ms (153 ms - 154 ms) | 0.0294 |
| biased | unrotated L=3 | 233 us (226 us - 282 us) | 800 us (768 us - 829 us) | 0.291 |
| biased | unrotated L=5 | 384 us (379 us - 428 us) | 3.67 ms (3.48 ms - 3.79 ms) | 0.104 |
| biased | unrotated L=7 | 683 us (660 us - 721 us) | 10.1 ms (9.63 ms - 10.8 ms) | 0.0676 |
| biased | unrotated L=9 | 1.16 ms (1.14 ms - 1.21 ms) | 23 ms (22.7 ms - 23 ms) | 0.0506 |
| biased | unrotated L=11 | 1.79 ms (1.78 ms - 1.92 ms) | 44.1 ms (43.7 ms - 45.9 ms) | 0.0405 |
| biased | unrotated L=13 | 2.86 ms (2.85 ms - 3.44 ms) | 81.9 ms (81.5 ms - 82.1 ms) | 0.035 |
| dep | repetition L=3 | 102 us (91.7 us - 144 us) | 227 us (212 us - 505 us) | 0.447 |
| dep | repetition L=9 | 122 us (114 us - 167 us) | 1.1 ms (1.07 ms - 1.12 ms) | 0.111 |
| dep | repetition L=27 | 263 us (252 us - 310 us) | 8.76 ms (8.74 ms - 9.38 ms) | 0.03 |
| dep | repetition L=81 | 1.46 ms (1.45 ms - 1.64 ms) | 105 ms (104 ms - 105 ms) | 0.0139 |
| dep | rotated L=3 | 143 us (125 us - 177 us) | 730 us (726 us - 738 us) | 0.196 |
| dep | rotated L=5 | 174 us (163 us - 223 us) | 3.09 ms (2.97 ms - 3.35 ms) | 0.0563 |
| dep | rotated L=7 | 284 us (271 us - 335 us) | 7.81 ms (7.76 ms - 7.87 ms) | 0.0363 |
| dep | rotated L=9 | 465 us (433 us - 492 us) | 17.2 ms (17.1 ms - 17.2 ms) | 0.0271 |
| dep | rotated L=11 | 681 us (672 us - 845 us) | 36.3 ms (36.3 ms - 36.5 ms) | 0.0188 |
| dep | rotated L=13 | 1.04 ms (1.03 ms - 1.11 ms) | 59.4 ms (58.8 ms - 62.6 ms) | 0.0176 |
| dep | rotated L=15 | 1.57 ms (1.52 ms - 1.63 ms) | 97.8 ms (97.6 ms - 98.7 ms) | 0.0161 |
| dep | rotated L=17 | 2.17 ms (2.15 ms - 2.59 ms) | 160 ms (159 ms - 160 ms) | 0.0136 |
| dep | rotated L=19 | 3.05 ms (3.04 ms - 3.96 ms) | 240 ms (239 ms - 242 ms) | 0.0127 |
| dep | unrotated L=3 | 141 us (132 us - 187 us) | 1.04 ms (1.04 ms - 1.12 ms) | 0.135 |
| dep | unrotated L=5 | 217 us (211 us - 263 us) | 4.85 ms (4.82 ms - 5.03 ms) | 0.0448 |
| dep | unrotated L=7 | 417 us (397 us - 465 us) | 14.5 ms (14.2 ms - 16.4 ms) | 0.0288 |
| dep | unrotated L=9 | 717 us (703 us - 791 us) | 36 ms (35.9 ms - 36.3 ms) | 0.0199 |
| dep | unrotated L=11 | 1.22 ms (1.21 ms - 1.31 ms) | 67.2 ms (66.9 ms - 70.8 ms) | 0.0182 |
| dep | unrotated L=13 | 4.34 ms (4.15 ms - 4.4 ms) | 131 ms (129 ms - 137 ms) | 0.0332 |

#### frame_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 15.1 ns (15 ns - 16.4 ns) | 15.1 ns (15.1 ns - 15.2 ns) | 24.3 ns | 0.999 |
| biased | repetition L=9 | 39.6 ns (39.3 ns - 39.8 ns) | 20.5 ns (20.5 ns - 21.7 ns) | 33.1 ns | 1.93 |
| biased | repetition L=27 | 236 ns (236 ns - 237 ns) | 63.4 ns (63.3 ns - 68.3 ns) | 165 ns | 3.73 |
| biased | repetition L=81 | 2.37 us (2.36 us - 2.39 us) | 420 ns (418 ns - 492 ns) | 1.29 us | 5.65 |
| biased | rotated L=3 | 32.6 ns (32.4 ns - 34.8 ns) | 21.1 ns (21.1 ns - 22.3 ns) | 31.4 ns | 1.54 |
| biased | rotated L=5 | 85 ns (84.6 ns - 85.3 ns) | 51.8 ns (51.7 ns - 53.4 ns) | 66.5 ns | 1.64 |
| biased | rotated L=7 | 197 ns (196 ns - 197 ns) | 124 ns (124 ns - 128 ns) | 150 ns | 1.58 |
| biased | rotated L=9 | 420 ns (418 ns - 422 ns) | 256 ns (256 ns - 263 ns) | 365 ns | 1.64 |
| biased | rotated L=11 | 778 ns (776 ns - 779 ns) | 472 ns (470 ns - 481 ns) | 661 ns | 1.65 |
| biased | rotated L=13 | 1.34 us (1.33 us - 1.35 us) | 774 ns (772 ns - 793 ns) | 1.08 us | 1.73 |
| biased | rotated L=15 | 2.03 us (2.02 us - 2.05 us) | 1.22 us (1.22 us - 1.25 us) | 1.67 us | 1.66 |
| biased | rotated L=17 | 3.27 us (3.27 us - 3.29 us) | 1.77 us (1.76 us - 1.8 us) | 2.42 us | 1.85 |
| biased | rotated L=19 | 4.62 us (4.61 us - 4.63 us) | 2.62 us (2.61 us - 2.67 us) | 3.53 us | 1.76 |
| biased | unrotated L=3 | 29.7 ns (29.6 ns - 30.1 ns) | 25.6 ns (25.6 ns - 27 ns) | 37.6 ns | 1.16 |
| biased | unrotated L=5 | 121 ns (121 ns - 122 ns) | 78.8 ns (78.3 ns - 80.6 ns) | 97.7 ns | 1.54 |
| biased | unrotated L=7 | 346 ns (345 ns - 346 ns) | 214 ns (214 ns - 218 ns) | 306 ns | 1.61 |
| biased | unrotated L=9 | 805 ns (803 ns - 806 ns) | 467 ns (465 ns - 477 ns) | 655 ns | 1.72 |
| biased | unrotated L=11 | 1.49 us (1.48 us - 1.5 us) | 872 ns (870 ns - 894 ns) | 1.2 us | 1.7 |
| biased | unrotated L=13 | 2.68 us (2.68 us - 2.71 us) | 1.48 us (1.47 us - 1.51 us) | 2.02 us | 1.81 |
| dep | repetition L=3 | 14.7 ns (14.7 ns - 16.3 ns) | 15.6 ns (15.6 ns - 15.7 ns) | 25.8 ns | 0.942 |
| dep | repetition L=9 | 35.6 ns (35.6 ns - 35.7 ns) | 25 ns (24.9 ns - 26.7 ns) | 37.5 ns | 1.43 |
| dep | repetition L=27 | 195 ns (195 ns - 195 ns) | 98.9 ns (98.7 ns - 107 ns) | 199 ns | 1.97 |
| dep | repetition L=81 | 1.86 us (1.86 us - 1.88 us) | 785 ns (783 ns - 847 ns) | 1.65 us | 2.37 |
| dep | rotated L=3 | 29.7 ns (29.7 ns - 31.6 ns) | 19 ns (18.9 ns - 20.1 ns) | 28.8 ns | 1.56 |
| dep | rotated L=5 | 70.4 ns (70.3 ns - 70.5 ns) | 40.7 ns (40.7 ns - 42.4 ns) | 55.5 ns | 1.73 |
| dep | rotated L=7 | 154 ns (154 ns - 154 ns) | 90.7 ns (90.5 ns - 93.9 ns) | 116 ns | 1.7 |
| dep | rotated L=9 | 332 ns (332 ns - 333 ns) | 186 ns (186 ns - 193 ns) | 294 ns | 1.78 |
| dep | rotated L=11 | 583 ns (582 ns - 586 ns) | 350 ns (350 ns - 362 ns) | 539 ns | 1.66 |
| dep | rotated L=13 | 1.02 us (1.02 us - 1.02 us) | 568 ns (567 ns - 588 ns) | 870 ns | 1.79 |
| dep | rotated L=15 | 1.52 us (1.52 us - 1.53 us) | 893 ns (892 ns - 926 ns) | 1.35 us | 1.71 |
| dep | rotated L=17 | 2.41 us (2.4 us - 2.42 us) | 1.28 us (1.27 us - 1.34 us) | 1.94 us | 1.89 |
| dep | rotated L=19 | 3.28 us (3.26 us - 3.31 us) | 1.9 us (1.88 us - 2.01 us) | 2.79 us | 1.73 |
| dep | unrotated L=3 | 25.6 ns (25.5 ns - 25.9 ns) | 21.4 ns (21.3 ns - 22 ns) | 33.4 ns | 1.2 |
| dep | unrotated L=5 | 100 ns (100 ns - 101 ns) | 58.7 ns (58.7 ns - 61 ns) | 77.8 ns | 1.71 |
| dep | unrotated L=7 | 271 ns (271 ns - 273 ns) | 159 ns (159 ns - 165 ns) | 251 ns | 1.7 |
| dep | unrotated L=9 | 622 ns (618 ns - 623 ns) | 351 ns (349 ns - 361 ns) | 538 ns | 1.77 |
| dep | unrotated L=11 | 1.12 us (1.12 us - 1.12 us) | 636 ns (635 ns - 665 ns) | 964 ns | 1.76 |
| dep | unrotated L=13 | 2.03 us (2.02 us - 2.03 us) | 1.07 us (1.07 us - 1.12 us) | 1.61 us | 1.89 |

#### dem_compile


| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 18.7 us (16.9 us - 22.5 us) | 14.3 us (13.1 us - 17.8 us) | 1.31 |
| biased | repetition L=9 | 43.3 us (42.3 us - 47.4 us) | 52.1 us (50.8 us - 59.9 us) | 0.831 |
| biased | repetition L=27 | 249 us (248 us - 253 us) | 429 us (425 us - 443 us) | 0.581 |
| biased | repetition L=81 | 2.12 ms (2.12 ms - 2.13 ms) | 3.91 ms (3.9 ms - 3.93 ms) | 0.542 |
| biased | rotated L=3 | 38.1 us (36.4 us - 42.9 us) | 61 us (58.1 us - 67.8 us) | 0.625 |
| biased | rotated L=5 | 148 us (147 us - 152 us) | 304 us (302 us - 316 us) | 0.486 |
| biased | rotated L=7 | 426 us (422 us - 428 us) | 885 us (875 us - 1.04 ms) | 0.481 |
| biased | rotated L=9 | 925 us (922 us - 931 us) | 1.99 ms (1.97 ms - 2 ms) | 0.466 |
| biased | rotated L=11 | 1.76 ms (1.75 ms - 1.77 ms) | 3.57 ms (3.57 ms - 3.67 ms) | 0.494 |
| biased | rotated L=13 | 3.08 ms (3.07 ms - 3.12 ms) | 6.07 ms (6.06 ms - 6.09 ms) | 0.508 |
| biased | rotated L=15 | 4.74 ms (4.74 ms - 4.8 ms) | 9.13 ms (9.12 ms - 9.33 ms) | 0.519 |
| biased | rotated L=17 | 7.01 ms (6.94 ms - 7.12 ms) | 13.5 ms (13.5 ms - 13.5 ms) | 0.518 |
| biased | rotated L=19 | 10.1 ms (10 ms - 10.2 ms) | 20.4 ms (20.4 ms - 20.5 ms) | 0.493 |
| biased | unrotated L=3 | 56.3 us (53.9 us - 62.5 us) | 86.4 us (80.1 us - 95.6 us) | 0.651 |
| biased | unrotated L=5 | 277 us (272 us - 459 us) | 509 us (498 us - 667 us) | 0.544 |
| biased | unrotated L=7 | 778 us (775 us - 968 us) | 1.57 ms (1.56 ms - 1.58 ms) | 0.495 |
| biased | unrotated L=9 | 1.77 ms (1.76 ms - 1.8 ms) | 3.5 ms (3.49 ms - 3.51 ms) | 0.506 |
| biased | unrotated L=11 | 3.39 ms (3.37 ms - 3.4 ms) | 6.68 ms (6.65 ms - 6.74 ms) | 0.507 |
| biased | unrotated L=13 | 5.73 ms (5.69 ms - 5.81 ms) | 11.2 ms (11.2 ms - 11.2 ms) | 0.513 |
| dep | repetition L=3 | 20 us (19.1 us - 23.8 us) | 14.3 us (13.3 us - 18.9 us) | 1.4 |
| dep | repetition L=9 | 58.7 us (57.3 us - 62.6 us) | 54.3 us (51.8 us - 58.2 us) | 1.08 |
| dep | repetition L=27 | 377 us (374 us - 660 us) | 454 us (425 us - 641 us) | 0.832 |
| dep | repetition L=81 | 3.35 ms (3.35 ms - 3.4 ms) | 3.87 ms (3.87 ms - 3.89 ms) | 0.866 |
| dep | rotated L=3 | 37.3 us (35.2 us - 42.7 us) | 79.6 us (75.3 us - 94.2 us) | 0.469 |
| dep | rotated L=5 | 121 us (118 us - 124 us) | 470 us (462 us - 496 us) | 0.257 |
| dep | rotated L=7 | 304 us (300 us - 309 us) | 1.44 ms (1.44 ms - 1.45 ms) | 0.211 |
| dep | rotated L=9 | 655 us (652 us - 664 us) | 3.23 ms (3.2 ms - 3.27 ms) | 0.203 |
| dep | rotated L=11 | 1.17 ms (1.17 ms - 1.18 ms) | 6.05 ms (6.04 ms - 6.4 ms) | 0.194 |
| dep | rotated L=13 | 2.02 ms (2.01 ms - 2.18 ms) | 10.4 ms (10.4 ms - 10.4 ms) | 0.195 |
| dep | rotated L=15 | 3.23 ms (3.22 ms - 3.35 ms) | 16 ms (16 ms - 16.1 ms) | 0.202 |
| dep | rotated L=17 | 5.33 ms (5.29 ms - 5.46 ms) | 24.1 ms (24 ms - 24.2 ms) | 0.221 |
| dep | rotated L=19 | 7.25 ms (7.14 ms - 7.49 ms) | 37 ms (37 ms - 37.1 ms) | 0.196 |
| dep | unrotated L=3 | 50.6 us (48.8 us - 56.4 us) | 145 us (139 us - 255 us) | 0.349 |
| dep | unrotated L=5 | 199 us (197 us - 204 us) | 875 us (863 us - 883 us) | 0.227 |
| dep | unrotated L=7 | 539 us (534 us - 718 us) | 2.67 ms (2.66 ms - 2.7 ms) | 0.201 |
| dep | unrotated L=9 | 1.26 ms (1.25 ms - 1.27 ms) | 6.1 ms (6.1 ms - 6.14 ms) | 0.206 |
| dep | unrotated L=11 | 2.27 ms (2.26 ms - 2.28 ms) | 11.7 ms (11.6 ms - 11.8 ms) | 0.194 |
| dep | unrotated L=13 | 4.07 ms (4.03 ms - 4.13 ms) | 19.9 ms (19.9 ms - 19.9 ms) | 0.205 |

#### dem_sample


| noise | circuit | sdim | xtim | xtim + unpack | sdim / xtim |
|---|---|---|---|---|---|
| biased | repetition L=3 | 2.59 ns (2.58 ns - 2.74 ns) | 5.12 ns (5.11 ns - 5.67 ns) | 14.3 ns | 0.505 |
| biased | repetition L=9 | 16.9 ns (16.8 ns - 17.1 ns) | 6.56 ns (6.55 ns - 6.64 ns) | 19.1 ns | 2.58 |
| biased | repetition L=27 | 158 ns (157 ns - 158 ns) | 31.6 ns (31.5 ns - 31.7 ns) | 132 ns | 4.99 |
| biased | repetition L=81 | 1.24 us (1.23 us - 1.25 us) | 295 ns (291 ns - 305 ns) | 1.16 us | 4.21 |
| biased | rotated L=3 | 24 ns (23.9 ns - 24 ns) | 6.85 ns (6.84 ns - 7.04 ns) | 16.7 ns | 3.5 |
| biased | rotated L=5 | 102 ns (102 ns - 102 ns) | 20.5 ns (20.4 ns - 20.5 ns) | 35.1 ns | 4.98 |
| biased | rotated L=7 | 282 ns (281 ns - 283 ns) | 53.1 ns (53.1 ns - 53.6 ns) | 78.6 ns | 5.31 |
| biased | rotated L=9 | 597 ns (597 ns - 598 ns) | 111 ns (111 ns - 113 ns) | 220 ns | 5.37 |
| biased | rotated L=11 | 1.02 us (1.02 us - 1.02 us) | 208 ns (207 ns - 208 ns) | 397 ns | 4.93 |
| biased | rotated L=13 | 1.7 us (1.7 us - 1.71 us) | 358 ns (356 ns - 359 ns) | 660 ns | 4.76 |
| biased | rotated L=15 | 2.33 us (2.32 us - 2.33 us) | 576 ns (576 ns - 577 ns) | 1.03 us | 4.04 |
| biased | rotated L=17 | 2.97 us (2.96 us - 2.99 us) | 853 ns (851 ns - 857 ns) | 1.5 us | 3.48 |
| biased | rotated L=19 | 3.91 us (3.88 us - 3.97 us) | 1.21 us (1.21 us - 1.21 us) | 2.12 us | 3.23 |
| biased | unrotated L=3 | 39.6 ns (39.3 ns - 39.7 ns) | 8.46 ns (8.45 ns - 8.49 ns) | 20.5 ns | 4.68 |
| biased | unrotated L=5 | 182 ns (181 ns - 182 ns) | 33.6 ns (33.6 ns - 33.7 ns) | 52.5 ns | 5.41 |
| biased | unrotated L=7 | 517 ns (517 ns - 519 ns) | 91.4 ns (91.2 ns - 92.4 ns) | 184 ns | 5.66 |
| biased | unrotated L=9 | 1.15 us (1.15 us - 1.15 us) | 208 ns (207 ns - 209 ns) | 396 ns | 5.54 |
| biased | unrotated L=11 | 1.89 us (1.88 us - 1.9 us) | 407 ns (406 ns - 407 ns) | 734 ns | 4.64 |
| biased | unrotated L=13 | 2.6 us (2.6 us - 2.6 us) | 692 ns (692 ns - 697 ns) | 1.23 us | 3.76 |
| dep | repetition L=3 | 3.05 ns (3.04 ns - 3.05 ns) | 5.34 ns (5.33 ns - 5.36 ns) | 14.5 ns | 0.571 |
| dep | repetition L=9 | 25.4 ns (25.3 ns - 25.5 ns) | 8.43 ns (8.42 ns - 8.46 ns) | 21 ns | 3.01 |
| dep | repetition L=27 | 191 ns (191 ns - 192 ns) | 49.3 ns (49.3 ns - 49.5 ns) | 150 ns | 3.88 |
| dep | repetition L=81 | 1.64 us (1.64 us - 1.65 us) | 457 ns (455 ns - 483 ns) | 1.32 us | 3.59 |
| dep | rotated L=3 | 9.46 ns (9.41 ns - 9.51 ns) | 6.69 ns (6.69 ns - 6.7 ns) | 16.5 ns | 1.41 |
| dep | rotated L=5 | 52.6 ns (52.6 ns - 52.6 ns) | 17.6 ns (17.5 ns - 17.6 ns) | 32.2 ns | 3 |
| dep | rotated L=7 | 134 ns (134 ns - 134 ns) | 42.9 ns (42.8 ns - 43 ns) | 68.7 ns | 3.12 |
| dep | rotated L=9 | 260 ns (260 ns - 262 ns) | 94 ns (93.9 ns - 94.2 ns) | 203 ns | 2.77 |
| dep | rotated L=11 | 484 ns (483 ns - 490 ns) | 180 ns (180 ns - 181 ns) | 368 ns | 2.68 |
| dep | rotated L=13 | 795 ns (793 ns - 808 ns) | 303 ns (303 ns - 304 ns) | 605 ns | 2.62 |
| dep | rotated L=15 | 1.19 us (1.19 us - 1.2 us) | 485 ns (485 ns - 488 ns) | 936 ns | 2.45 |
| dep | rotated L=17 | 1.74 us (1.73 us - 1.74 us) | 705 ns (703 ns - 710 ns) | 1.37 us | 2.46 |
| dep | rotated L=19 | 2.42 us (2.4 us - 2.43 us) | 1.01 us (1.01 us - 1.01 us) | 1.91 us | 2.4 |
| dep | unrotated L=3 | 15.2 ns (15.2 ns - 15.4 ns) | 8.15 ns (8.14 ns - 8.23 ns) | 20.2 ns | 1.86 |
| dep | unrotated L=5 | 76.2 ns (76.1 ns - 76.4 ns) | 28.4 ns (28.3 ns - 28.4 ns) | 47.4 ns | 2.69 |
| dep | unrotated L=7 | 206 ns (205 ns - 209 ns) | 77.2 ns (77 ns - 77.3 ns) | 170 ns | 2.67 |
| dep | unrotated L=9 | 450 ns (447 ns - 456 ns) | 178 ns (177 ns - 179 ns) | 365 ns | 2.53 |
| dep | unrotated L=11 | 839 ns (837 ns - 855 ns) | 343 ns (342 ns - 351 ns) | 670 ns | 2.45 |
| dep | unrotated L=13 | 1.37 us (1.36 us - 1.38 us) | 584 ns (583 ns - 587 ns) | 1.12 us | 2.35 |

#### First calls

The first call of each set-up step, which holds sdim's JIT compilation (numba, cached on disk after the first process) and xtim's first parse.



frame_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 74.5 ms | 2.59 ms | 28.8 |
| biased | repetition L=9 | 75.6 ms | 3.34 ms | 22.6 |
| biased | repetition L=27 | 60.2 ms | 10.6 ms | 5.69 |
| biased | repetition L=81 | 122 ms | 79.3 ms | 1.54 |
| biased | rotated L=3 | 74.4 ms | 3.1 ms | 24 |
| biased | rotated L=5 | 75.9 ms | 4.82 ms | 15.8 |
| biased | rotated L=7 | 80.3 ms | 8.9 ms | 9.03 |
| biased | rotated L=9 | 84.4 ms | 17.7 ms | 4.76 |
| biased | rotated L=11 | 67.8 ms | 30.9 ms | 2.19 |
| biased | rotated L=13 | 78.1 ms | 48.7 ms | 1.61 |
| biased | rotated L=15 | 93.3 ms | 73.1 ms | 1.28 |
| biased | rotated L=17 | 104 ms | 110 ms | 0.95 |
| biased | rotated L=19 | 126 ms | 167 ms | 0.753 |
| biased | unrotated L=3 | 74.6 ms | 4.08 ms | 18.3 |
| biased | unrotated L=5 | 78.2 ms | 6.64 ms | 11.8 |
| biased | unrotated L=7 | 82.5 ms | 14.1 ms | 5.87 |
| biased | unrotated L=9 | 67.1 ms | 29.4 ms | 2.28 |
| biased | unrotated L=11 | 83.5 ms | 51.3 ms | 1.63 |
| biased | unrotated L=13 | 140 ms | 93.2 ms | 1.51 |
| dep | repetition L=3 | 34.3 ms | 2.63 ms | 13 |
| dep | repetition L=9 | 34.9 ms | 3.65 ms | 9.55 |
| dep | repetition L=27 | 37.2 ms | 14.1 ms | 2.64 |
| dep | repetition L=81 | 54.1 ms | 128 ms | 0.424 |
| dep | rotated L=3 | 34.5 ms | 3.32 ms | 10.4 |
| dep | rotated L=5 | 36.2 ms | 6.14 ms | 5.9 |
| dep | rotated L=7 | 37.7 ms | 12.9 ms | 2.91 |
| dep | rotated L=9 | 59.6 ms | 25.7 ms | 2.32 |
| dep | rotated L=11 | 42.7 ms | 48.2 ms | 0.885 |
| dep | rotated L=13 | 48.3 ms | 74.9 ms | 0.644 |
| dep | rotated L=15 | 59.6 ms | 118 ms | 0.504 |
| dep | rotated L=17 | 67.8 ms | 187 ms | 0.363 |
| dep | rotated L=19 | 69.3 ms | 266 ms | 0.26 |
| dep | unrotated L=3 | 34.8 ms | 4.22 ms | 8.23 |
| dep | unrotated L=5 | 37.7 ms | 8.86 ms | 4.25 |
| dep | unrotated L=7 | 58.9 ms | 21.9 ms | 2.69 |
| dep | unrotated L=9 | 45.5 ms | 48.2 ms | 0.945 |
| dep | unrotated L=11 | 53.9 ms | 85.2 ms | 0.633 |
| dep | unrotated L=13 | 65.6 ms | 151 ms | 0.434 |

dem_compile, first call:

| noise | circuit | sdim | xtim | sdim / xtim |
|---|---|---|---|---|
| biased | repetition L=3 | 144 us | 122 us | 1.18 |
| biased | repetition L=9 | 249 us | 169 us | 1.47 |
| biased | repetition L=27 | 499 us | 795 us | 0.628 |
| biased | repetition L=81 | 3.49 ms | 4.52 ms | 0.773 |
| biased | rotated L=3 | 241 us | 178 us | 1.35 |
| biased | rotated L=5 | 420 us | 447 us | 0.941 |
| biased | rotated L=7 | 787 us | 1.06 ms | 0.739 |
| biased | rotated L=9 | 1.82 ms | 2.22 ms | 0.819 |
| biased | rotated L=11 | 3.24 ms | 4.12 ms | 0.788 |
| biased | rotated L=13 | 5.29 ms | 6.64 ms | 0.797 |
| biased | rotated L=15 | 7.99 ms | 9.83 ms | 0.813 |
| biased | rotated L=17 | 11.2 ms | 14.4 ms | 0.779 |
| biased | rotated L=19 | 15.5 ms | 21.5 ms | 0.721 |
| biased | unrotated L=3 | 300 us | 212 us | 1.41 |
| biased | unrotated L=5 | 604 us | 668 us | 0.904 |
| biased | unrotated L=7 | 1.4 ms | 1.8 ms | 0.777 |
| biased | unrotated L=9 | 3.22 ms | 4 ms | 0.804 |
| biased | unrotated L=11 | 5.85 ms | 7.25 ms | 0.807 |
| biased | unrotated L=13 | 9.51 ms | 12 ms | 0.789 |
| dep | repetition L=3 | 159 us | 120 us | 1.32 |
| dep | repetition L=9 | 276 us | 167 us | 1.65 |
| dep | repetition L=27 | 643 us | 625 us | 1.03 |
| dep | repetition L=81 | 5.56 ms | 4.47 ms | 1.24 |
| dep | rotated L=3 | 213 us | 206 us | 1.03 |
| dep | rotated L=5 | 348 us | 619 us | 0.562 |
| dep | rotated L=7 | 827 us | 1.93 ms | 0.429 |
| dep | rotated L=9 | 1.64 ms | 3.83 ms | 0.428 |
| dep | rotated L=11 | 1.99 ms | 6.74 ms | 0.295 |
| dep | rotated L=13 | 3.55 ms | 11 ms | 0.322 |
| dep | rotated L=15 | 5.63 ms | 17.1 ms | 0.329 |
| dep | rotated L=17 | 8.72 ms | 25.2 ms | 0.347 |
| dep | rotated L=19 | 10.9 ms | 37.9 ms | 0.288 |
| dep | unrotated L=3 | 269 us | 263 us | 1.03 |
| dep | unrotated L=5 | 443 us | 1.21 ms | 0.367 |
| dep | unrotated L=7 | 901 us | 3.3 ms | 0.273 |
| dep | unrotated L=9 | 2.31 ms | 6.67 ms | 0.347 |
| dep | unrotated L=11 | 4.18 ms | 12.5 ms | 0.333 |
| dep | unrotated L=13 | 7.12 ms | 21.1 ms | 0.338 |

#### Fitted exponents

b in time ~ L^b, a least-squares fit over the distances of each family.


| circuits | step | sdim: b in t ~ L^b | xtim: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=2, noise=biased | build | 2.57 (9 pts) | 2.67 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem | 3.05 (9 pts) | 3.06 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_compile | 1.64 (9 pts) | 3.05 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | frame_sample | 2.75 (9 pts) | 2.68 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_compile | 3.06 (9 pts) | 3.12 (9 pts) |
| family=surface, rotated=True, d=2, noise=biased | dem_sample | 2.79 (9 pts) | 2.87 (9 pts) |
| family=surface, rotated=False, d=2, noise=biased | build | 2.72 (6 pts) | 2.83 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem | 3.18 (6 pts) | 3.22 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_compile | 1.71 (6 pts) | 3.14 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | frame_sample | 3.08 (6 pts) | 2.80 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_compile | 3.16 (6 pts) | 3.32 (6 pts) |
| family=surface, rotated=False, d=2, noise=biased | dem_sample | 2.92 (6 pts) | 3.02 (6 pts) |
| family=repetition, rotated=True, d=2, noise=biased | build | 1.60 (4 pts) | 1.66 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem | 1.70 (4 pts) | 1.77 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_compile | 0.90 (4 pts) | 1.75 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | frame_sample | 1.54 (4 pts) | 1.01 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_compile | 1.45 (4 pts) | 1.72 (4 pts) |
| family=repetition, rotated=True, d=2, noise=biased | dem_sample | 1.89 (4 pts) | 1.25 (4 pts) |
| family=surface, rotated=True, d=2, noise=dep | build | 2.70 (9 pts) | 2.77 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem | 3.37 (9 pts) | 3.13 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_compile | 1.74 (9 pts) | 3.15 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | frame_sample | 2.64 (9 pts) | 2.58 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_compile | 2.90 (9 pts) | 3.28 (9 pts) |
| family=surface, rotated=True, d=2, noise=dep | dem_sample | 2.96 (9 pts) | 2.81 (9 pts) |
| family=surface, rotated=False, d=2, noise=dep | build | 2.85 (6 pts) | 2.93 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem | 3.53 (6 pts) | 3.36 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_compile | 2.14 (6 pts) | 3.29 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | frame_sample | 2.98 (6 pts) | 2.72 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_compile | 3.00 (6 pts) | 3.35 (6 pts) |
| family=surface, rotated=False, d=2, noise=dep | dem_sample | 3.07 (6 pts) | 2.94 (6 pts) |
| family=repetition, rotated=True, d=2, noise=dep | build | 1.66 (4 pts) | 1.72 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem | 2.02 (4 pts) | 1.77 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_compile | 0.80 (4 pts) | 1.86 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | frame_sample | 1.48 (4 pts) | 1.19 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_compile | 1.57 (4 pts) | 1.72 (4 pts) |
| family=repetition, rotated=True, d=2, noise=dep | dem_sample | 1.90 (4 pts) | 1.38 (4 pts) |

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
Run 2026-12-15T02:18:59 to 2026-12-15T02:56:10: AMD EPYC 7763 64-Core Processor, 256 cores, 515140 MB, Python 3.12.12; load average 1.1/1.1/12.6 at the start and 1.0/1.0/2.0 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit b7c4433ebb08.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (native wheel), sdim_commit b7c4433ebb081e34a98482fafdc9fab459c1c7f0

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
| rotated L=3 d=3 dep1 p=0.001 | 175 us (171 us - 182 us) | 519 us (515 us - 528 us) | 2.96 |
| rotated L=5 d=3 dep1 p=0.001 | 496 us (489 us - 718 us) | 2.07 ms (2.05 ms - 2.09 ms) | 4.17 |
| rotated L=7 d=3 dep1 p=0.001 | 1.15 ms (1.14 ms - 1.16 ms) | 6.27 ms (6.16 ms - 6.33 ms) | 5.46 |
| rotated L=9 d=3 dep1 p=0.001 | 2.36 ms (2.35 ms - 2.37 ms) | 13.5 ms (13.4 ms - 27.8 ms) | 5.69 |
| rotated L=11 d=3 dep1 p=0.001 | 4.18 ms (4.17 ms - 4.22 ms) | 38.6 ms (25.1 ms - 39.7 ms) | 9.22 |
| rotated L=13 d=3 dep1 p=0.001 | 6.9 ms (6.83 ms - 22.2 ms) | 56.7 ms (42.6 ms - 57.4 ms) | 8.21 |
| repetition L=3 d=3 dep1 p=0.001 | 88 us (84.7 us - 95.6 us) | 194 us (193 us - 206 us) | 2.21 |
| repetition L=5 d=3 dep1 p=0.001 | 165 us (156 us - 170 us) | 359 us (355 us - 367 us) | 2.17 |
| repetition L=9 d=3 dep1 p=0.001 | 365 us (362 us - 371 us) | 897 us (892 us - 913 us) | 2.46 |
| repetition L=13 d=3 dep1 p=0.001 | 650 us (647 us - 855 us) | 2.26 ms (2.24 ms - 2.32 ms) | 3.48 |
| repetition L=17 d=3 dep1 p=0.001 | 1.09 ms (1.08 ms - 1.11 ms) | 3.09 ms (3.06 ms - 3.2 ms) | 2.83 |
| repetition L=25 d=3 dep1 p=0.001 | 2.12 ms (2.11 ms - 2.14 ms) | 6.8 ms (6.64 ms - 6.83 ms) | 3.21 |
| unrotated L=3 d=3 dep1 p=0.001 | 209 us (205 us - 217 us) | 736 us (727 us - 754 us) | 3.53 |
| unrotated L=5 d=3 dep1 p=0.001 | 728 us (726 us - 931 us) | 3.73 ms (3.73 ms - 3.74 ms) | 5.12 |
| unrotated L=7 d=3 dep1 p=0.001 | 1.97 ms (1.96 ms - 1.97 ms) | 11.3 ms (11 ms - 24.7 ms) | 5.7 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 136 us (129 us - 151 us) | 4.49 ms (4.47 ms - 4.52 ms) | 33 |
| rotated L=5 d=3 dep1 p=0.001 | 613 us (606 us - 627 us) | 24.1 ms (24 ms - 24.4 ms) | 39.3 |
| rotated L=7 d=3 dep1 p=0.001 | 5.83 ms (5.82 ms - 5.84 ms) | 84.4 ms (84.2 ms - 84.9 ms) | 14.5 |
| rotated L=9 d=3 dep1 p=0.001 | 22.8 ms (22.8 ms - 23 ms) | 248 ms (247 ms - 250 ms) | 10.9 |
| rotated L=11 d=3 dep1 p=0.001 | 71.8 ms (71.3 ms - 72.3 ms) | 628 ms (626 ms - 630 ms) | 8.74 |
| rotated L=13 d=3 dep1 p=0.001 | 208 ms (207 ms - 210 ms) | 1.49 s (1.49 s - 1.5 s) | 7.19 |
| repetition L=3 d=3 dep1 p=0.001 | 80.9 us (74.8 us - 92.9 us) | 864 us (860 us - 878 us) | 10.7 |
| repetition L=5 d=3 dep1 p=0.001 | 95.1 us (86.6 us - 108 us) | 2.58 ms (2.58 ms - 2.78 ms) | 27.2 |
| repetition L=9 d=3 dep1 p=0.001 | 169 us (162 us - 186 us) | 9.04 ms (9.01 ms - 9.05 ms) | 53.4 |
| repetition L=13 d=3 dep1 p=0.001 | 373 us (366 us - 401 us) | 21.1 ms (20.8 ms - 21.2 ms) | 56.6 |
| repetition L=17 d=3 dep1 p=0.001 | 862 us (856 us - 1.05 ms) | 37.9 ms (37.9 ms - 38.1 ms) | 43.9 |
| repetition L=25 d=3 dep1 p=0.001 | 5.84 ms (5.81 ms - 5.85 ms) | 103 ms (103 ms - 103 ms) | 17.7 |
| unrotated L=3 d=3 dep1 p=0.001 | 179 us (176 us - 200 us) | 7.22 ms (7.22 ms - 7.28 ms) | 40.2 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.41 ms (1.4 ms - 1.44 ms) | 48.2 ms (48.2 ms - 48.4 ms) | 34.3 |
| unrotated L=7 d=3 dep1 p=0.001 | 17.3 ms (17.3 ms - 17.7 ms) | 201 ms (200 ms - 201 ms) | 11.6 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 152 us (142 us - 197 us) | 14.6 ms (14.6 ms - 14.7 ms) | 96.2 |
| rotated L=5 d=3 dep1 p=0.001 | 233 us (224 us - 279 us) | 74.5 ms (74.2 ms - 74.7 ms) | 319 |
| rotated L=7 d=3 dep1 p=0.001 | 478 us (467 us - 548 us) | 238 ms (238 ms - 241 ms) | 498 |
| rotated L=9 d=3 dep1 p=0.001 | 1.28 ms (1.23 ms - 2.59 ms) | 594 ms (593 ms - 595 ms) | 464 |
| rotated L=11 d=3 dep1 p=0.001 | 6.35 ms (6.27 ms - 7.95 ms) | 1.32 s (1.32 s - 1.34 s) | 208 |
| rotated L=13 d=3 dep1 p=0.001 | 14.8 ms (14.7 ms - 15.1 ms) | 2.79 s (2.61 s - 2.86 s) | 189 |
| repetition L=3 d=3 dep1 p=0.001 | 112 us (105 us - 159 us) | 2.9 ms (2.88 ms - 3.05 ms) | 25.8 |
| repetition L=5 d=3 dep1 p=0.001 | 121 us (111 us - 159 us) | 8.38 ms (8.38 ms - 8.4 ms) | 69.1 |
| repetition L=9 d=3 dep1 p=0.001 | 139 us (137 us - 183 us) | 28.6 ms (28.6 ms - 29 ms) | 206 |
| repetition L=13 d=3 dep1 p=0.001 | 211 us (197 us - 283 us) | 63.3 ms (63.1 ms - 63.7 ms) | 300 |
| repetition L=17 d=3 dep1 p=0.001 | 306 us (296 us - 390 us) | 113 ms (113 ms - 114 ms) | 371 |
| repetition L=25 d=3 dep1 p=0.001 | 742 us (728 us - 1.46 ms) | 272 ms (271 ms - 299 ms) | 366 |
| unrotated L=3 d=3 dep1 p=0.001 | 155 us (142 us - 233 us) | 22.9 ms (22.8 ms - 22.9 ms) | 148 |
| unrotated L=5 d=3 dep1 p=0.001 | 314 us (306 us - 363 us) | 138 ms (137 ms - 139 ms) | 440 |
| unrotated L=7 d=3 dep1 p=0.001 | 956 us (934 us - 1.88 ms) | 490 ms (489 ms - 491 ms) | 512 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 39.9 ns (39.9 ns - 42.2 ns) | 10.7 us (10.7 us - 10.7 us) | 268 |
| rotated L=5 d=3 dep1 p=0.001 | 176 ns (175 ns - 176 ns) | 45.3 us (45 us - 45.5 us) | 258 |
| rotated L=7 d=3 dep1 p=0.001 | 487 ns (486 ns - 488 ns) | 141 us (141 us - 144 us) | 290 |
| rotated L=9 d=3 dep1 p=0.001 | 1.07 us (1.07 us - 1.07 us) | 413 us (412 us - 414 us) | 385 |
| rotated L=11 d=3 dep1 p=0.001 | 1.97 us (1.97 us - 1.98 us) | 863 us (862 us - 902 us) | 439 |
| rotated L=13 d=3 dep1 p=0.001 | 3.34 us (3.34 us - 3.34 us) | 1.64 ms (1.58 ms - 1.64 ms) | 490 |
| repetition L=3 d=3 dep1 p=0.001 | 7.52 ns (7.46 ns - 8.7 ns) | 1.96 us (1.96 us - 1.96 us) | 260 |
| repetition L=5 d=3 dep1 p=0.001 | 11.1 ns (11 ns - 13 ns) | 6.4 us (6.39 us - 6.42 us) | 579 |
| repetition L=9 d=3 dep1 p=0.001 | 36.3 ns (36.2 ns - 36.4 ns) | 18.5 us (18.5 us - 18.5 us) | 510 |
| repetition L=13 d=3 dep1 p=0.001 | 71.5 ns (71.5 ns - 71.9 ns) | 35.7 us (35.3 us - 35.8 us) | 499 |
| repetition L=17 d=3 dep1 p=0.001 | 119 ns (119 ns - 119 ns) | 62.1 us (61.9 us - 62.3 us) | 523 |
| repetition L=25 d=3 dep1 p=0.001 | 271 ns (271 ns - 273 ns) | 167 us (167 us - 168 us) | 617 |
| unrotated L=3 d=3 dep1 p=0.001 | 59.7 ns (59.4 ns - 60.2 ns) | 16 us (16 us - 16.1 us) | 269 |
| unrotated L=5 d=3 dep1 p=0.001 | 294 ns (294 ns - 295 ns) | 85.7 us (85.6 us - 86 us) | 291 |
| unrotated L=7 d=3 dep1 p=0.001 | 888 ns (887 ns - 889 ns) | 343 us (341 us - 345 us) | 387 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 181 ns (180 ns - 181 ns) | 10.1 us (10.1 us - 10.2 us) | 55.9 |
| rotated L=5 d=3 dep1 p=0.001 | 785 ns (785 ns - 785 ns) | 45.7 us (45.6 us - 45.8 us) | 58.3 |
| rotated L=7 d=3 dep1 p=0.001 | 2.19 us (2.19 us - 2.2 us) | 142 us (142 us - 142 us) | 64.7 |
| rotated L=9 d=3 dep1 p=0.001 | 4.92 us (4.91 us - 4.92 us) | 421 us (421 us - 422 us) | 85.7 |
| rotated L=11 d=3 dep1 p=0.001 | 9.09 us (9.09 us - 9.1 us) | 847 us (843 us - 849 us) | 93.2 |
| rotated L=13 d=3 dep1 p=0.001 | 15.1 us (15.1 us - 15.1 us) | 1.61 ms (1.59 ms - 1.61 ms) | 106 |
| repetition L=3 d=3 dep1 p=0.001 | 35.5 ns (35.5 ns - 37.5 ns) | 1.93 us (1.93 us - 1.94 us) | 54.4 |
| repetition L=5 d=3 dep1 p=0.001 | 94.5 ns (94.3 ns - 94.6 ns) | 6.01 us (6.01 us - 6.03 us) | 63.6 |
| repetition L=9 d=3 dep1 p=0.001 | 320 ns (320 ns - 321 ns) | 17.8 us (17.8 us - 17.9 us) | 55.8 |
| repetition L=13 d=3 dep1 p=0.001 | 670 ns (668 ns - 673 ns) | 34.1 us (33.9 us - 34.4 us) | 50.8 |
| repetition L=17 d=3 dep1 p=0.001 | 1.15 us (1.15 us - 1.15 us) | 59.1 us (58.9 us - 59.6 us) | 51.5 |
| repetition L=25 d=3 dep1 p=0.001 | 2.51 us (2.51 us - 2.51 us) | 157 us (157 us - 158 us) | 62.5 |
| unrotated L=3 d=3 dep1 p=0.001 | 261 ns (261 ns - 262 ns) | 15.8 us (15.8 us - 16 us) | 60.8 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.31 us (1.31 us - 1.32 us) | 84.6 us (84.2 us - 84.8 us) | 64.4 |
| unrotated L=7 d=3 dep1 p=0.001 | 4.11 us (4.11 us - 4.12 us) | 352 us (351 us - 352 us) | 85.5 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 115 us (112 us - 128 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 583 us (568 us - 665 us) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 1.62 ms (1.61 ms - 1.63 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 3.56 ms (3.54 ms - 3.96 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 7.67 ms (7.65 ms - 9.49 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 14.7 ms (14.6 ms - 16.5 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 26.9 us (24.9 us - 35 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 66.4 us (62.3 us - 75.4 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 201 us (198 us - 211 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 414 us (408 us - 437 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 715 us (707 us - 1.37 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.56 ms (1.55 ms - 1.73 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 190 us (179 us - 356 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 997 us (981 us - 1.01 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 2.98 ms (2.97 ms - 3.48 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 42 us (39 us - 45.6 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 132 us (130 us - 134 us) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 352 us (351 us - 359 us) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 764 us (759 us - 885 us) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 1.42 ms (1.41 ms - 1.56 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 2.46 ms (2.46 ms - 2.48 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 18.8 us (17.2 us - 22.2 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 24.6 us (22.8 us - 28.7 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 44.3 us (42.6 us - 48.2 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 74.2 us (71 us - 171 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 110 us (109 us - 115 us) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 219 us (214 us - 329 us) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 55.1 us (53.6 us - 59.9 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 218 us (218 us - 223 us) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 633 us (631 us - 637 us) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 21.5 ns (21.4 ns - 22.2 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 104 ns (104 ns - 104 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 260 ns (259 ns - 260 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 531 ns (531 ns - 532 ns) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 1.15 us (1.14 us - 1.15 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 1.84 us (1.84 us - 1.84 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 5.41 ns (5.38 ns - 5.46 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 10.6 ns (10.6 ns - 11.9 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 40 ns (39.8 ns - 40.1 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 79 ns (78.9 ns - 79.2 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 146 ns (145 ns - 146 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 285 ns (285 ns - 286 ns) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 30.8 ns (30.8 ns - 30.9 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 164 ns (164 ns - 164 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 466 ns (466 ns - 467 ns) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 496 us (489 us - 718 us) | 2.07 ms (2.05 ms - 2.09 ms) | 4.17 |
| rotated L=5 d=5 dep1 p=0.001 | 498 us (494 us - 508 us) | 2.08 ms (2.06 ms - 2.1 ms) | 4.17 |
| rotated L=5 d=7 dep1 p=0.001 | 500 us (495 us - 599 us) | 2.09 ms (2.07 ms - 2.12 ms) | 4.18 |
| rotated L=5 d=11 dep1 p=0.001 | 489 us (486 us - 525 us) | 2.08 ms (2.07 ms - 2.09 ms) | 4.25 |
| rotated L=5 d=13 dep1 p=0.001 | 501 us (493 us - 591 us) | 2.09 ms (2.08 ms - 2.1 ms) | 4.17 |
| rotated L=5 d=31 dep1 p=0.001 | 500 us (491 us - 588 us) | 2.23 ms (2.22 ms - 2.24 ms) | 4.46 |
| rotated L=5 d=127 dep1 p=0.001 | 491 us (487 us - 498 us) | 3.98 ms (3.97 ms - 3.99 ms) | 8.1 |
| rotated L=5 d=257 dep1 p=0.001 | 494 us (491 us - 520 us) | 11.3 ms (11.2 ms - 11.4 ms) | 22.9 |
| rotated L=5 d=1031 dep1 p=0.001 | 511 us (508 us - 525 us) | 161 ms (159 ms - 164 ms) | 314 |
| rotated L=5 d=65537 dep1 p=0.001 | 519 us (509 us - 623 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 503 us (502 us - 512 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 536 us (525 us - 623 us) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 613 us (606 us - 627 us) | 24.1 ms (24 ms - 24.4 ms) | 39.3 |
| rotated L=5 d=5 dep1 p=0.001 | 615 us (611 us - 632 us) | 25.6 ms (25.6 ms - 25.9 ms) | 41.6 |
| rotated L=5 d=7 dep1 p=0.001 | 610 us (602 us - 628 us) | 26.8 ms (26.7 ms - 26.8 ms) | 43.9 |
| rotated L=5 d=11 dep1 p=0.001 | 614 us (608 us - 626 us) | 28.3 ms (28.2 ms - 28.3 ms) | 46.1 |
| rotated L=5 d=13 dep1 p=0.001 | 613 us (603 us - 625 us) | 28.6 ms (28.5 ms - 28.7 ms) | 46.7 |
| rotated L=5 d=31 dep1 p=0.001 | 616 us (609 us - 629 us) | 32.3 ms (32.2 ms - 32.7 ms) | 52.4 |
| rotated L=5 d=127 dep1 p=0.001 | 627 us (610 us - 653 us) | 37.3 ms (37.2 ms - 37.6 ms) | 59.5 |
| rotated L=5 d=257 dep1 p=0.001 | 642 us (628 us - 647 us) | 33.6 ms (33.5 ms - 33.6 ms) | 52.3 |
| rotated L=5 d=1031 dep1 p=0.001 | 644 us (634 us - 658 us) | 39.7 ms (39.6 ms - 39.9 ms) | 61.6 |
| rotated L=5 d=65537 dep1 p=0.001 | 671 us (662 us - 707 us) | 35 ms (34.9 ms - 35 ms) | 52.1 |
| rotated L=5 d=1000003 dep1 p=0.001 | 661 us (652 us - 674 us) | 45.6 ms (45.5 ms - 45.7 ms) | 69 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 824 us (817 us - 835 us) | 78.4 ms (78.2 ms - 78.5 ms) | 95.1 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 233 us (224 us - 279 us) | 74.5 ms (74.2 ms - 74.7 ms) | 319 |
| rotated L=5 d=5 dep1 p=0.001 | 227 us (216 us - 276 us) | 77.5 ms (77 ms - 77.8 ms) | 342 |
| rotated L=5 d=7 dep1 p=0.001 | 201 us (193 us - 241 us) | 78 ms (77.7 ms - 78.4 ms) | 388 |
| rotated L=5 d=11 dep1 p=0.001 | 205 us (196 us - 245 us) | 81.3 ms (81 ms - 81.6 ms) | 396 |
| rotated L=5 d=13 dep1 p=0.001 | 202 us (192 us - 243 us) | 83 ms (82.1 ms - 83.4 ms) | 411 |
| rotated L=5 d=31 dep1 p=0.001 | 210 us (200 us - 250 us) | 94.5 ms (94.2 ms - 95.1 ms) | 451 |
| rotated L=5 d=127 dep1 p=0.001 | 206 us (200 us - 248 us) | 251 ms (251 ms - 252 ms) | 1.22e+03 |
| rotated L=5 d=257 dep1 p=0.001 | 241 us (229 us - 297 us) | 742 ms (742 ms - 743 ms) | 3.08e+03 |
| rotated L=5 d=1031 dep1 p=0.001 | 228 us (217 us - 280 us) | 10.5 s (10.5 s - 10.5 s) | 4.61e+04 |
| rotated L=5 d=65537 dep1 p=0.001 | 259 us (247 us - 320 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 220 us (208 us - 257 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 275 us (262 us - 315 us) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 176 ns (175 ns - 176 ns) | 45.3 us (45 us - 45.5 us) | 258 |
| rotated L=5 d=5 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 43.3 us (43.2 us - 43.6 us) | 246 |
| rotated L=5 d=7 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 43.4 us (43.3 us - 43.4 us) | 246 |
| rotated L=5 d=11 dep1 p=0.001 | 176 ns (176 ns - 177 ns) | 42.6 us (42.5 us - 42.9 us) | 242 |
| rotated L=5 d=13 dep1 p=0.001 | 176 ns (175 ns - 176 ns) | 43.2 us (43.1 us - 43.4 us) | 246 |
| rotated L=5 d=31 dep1 p=0.001 | 177 ns (177 ns - 178 ns) | 50.1 us (50.1 us - 50.2 us) | 284 |
| rotated L=5 d=127 dep1 p=0.001 | 177 ns (176 ns - 177 ns) | 57.1 us (57 us - 57.2 us) | 323 |
| rotated L=5 d=257 dep1 p=0.001 | 186 ns (186 ns - 187 ns) | 138 us (137 us - 138 us) | 740 |
| rotated L=5 d=1031 dep1 p=0.001 | 185 ns (185 ns - 185 ns) | 2.62 ms (2.62 ms - 2.62 ms) | 1.42e+04 |
| rotated L=5 d=65537 dep1 p=0.001 | 210 ns (209 ns - 210 ns) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 216 ns (216 ns - 217 ns) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 211 ns (210 ns - 211 ns) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 785 ns (785 ns - 785 ns) | 45.7 us (45.6 us - 45.8 us) | 58.3 |
| rotated L=5 d=5 dep1 p=0.001 | 1.28 us (1.28 us - 1.28 us) | 43.7 us (43.6 us - 43.9 us) | 34.2 |
| rotated L=5 d=7 dep1 p=0.001 | 1.28 us (1.28 us - 1.28 us) | 43.8 us (43.5 us - 44.2 us) | 34.2 |
| rotated L=5 d=11 dep1 p=0.001 | 1.31 us (1.29 us - 1.35 us) | 43.1 us (42.9 us - 43.3 us) | 32.8 |
| rotated L=5 d=13 dep1 p=0.001 | 1.27 us (1.27 us - 1.28 us) | 43.8 us (43.7 us - 44.1 us) | 34.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.27 us (1.27 us - 1.27 us) | 49.1 us (49.1 us - 49.2 us) | 38.7 |
| rotated L=5 d=127 dep1 p=0.001 | 1.25 us (1.25 us - 1.26 us) | 55.9 us (55.7 us - 56 us) | 44.5 |
| rotated L=5 d=257 dep1 p=0.001 | 1.29 us (1.29 us - 1.3 us) | 138 us (137 us - 138 us) | 106 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.31 us (1.31 us - 1.32 us) | 2.62 ms (2.62 ms - 2.62 ms) | 2e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.38 us (1.36 us - 1.44 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.31 us (1.31 us - 1.31 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.34 us (1.33 us - 1.34 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 583 us (568 us - 665 us) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 820 us (808 us - 830 us) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 585 us (570 us - 814 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 563 us (558 us - 634 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 575 us (567 us - 642 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 574 us (561 us - 665 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 578 us (569 us - 652 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 828 us (818 us - 833 us) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 612 us (603 us - 850 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 874 us (866 us - 885 us) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 605 us (598 us - 692 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 668 us (660 us - 748 us) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 132 us (130 us - 134 us) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 151 us (149 us - 154 us) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 135 us (131 us - 233 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 131 us (130 us - 135 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 132 us (130 us - 135 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 165 us (151 us - 302 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 132 us (130 us - 135 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 151 us (149 us - 154 us) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 134 us (131 us - 148 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 155 us (152 us - 160 us) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 133 us (131 us - 137 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 138 us (136 us - 144 us) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 104 ns (104 ns - 104 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 90 ns (89.8 ns - 90.3 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 88.8 ns (88.7 ns - 89.2 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 88.1 ns (88 ns - 88.7 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 88.3 ns (88.1 ns - 88.4 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 88.7 ns (88.6 ns - 88.8 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 88.4 ns (88.3 ns - 88.6 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 99.4 ns (99.2 ns - 99.8 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 99.7 ns (99.5 ns - 100 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 124 ns (124 ns - 124 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 124 ns (124 ns - 124 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 124 ns (124 ns - 125 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 112 ns (111 ns - 112 ns) | 15.1 us (15.1 us - 15.2 us) | 136 |
| rotated L=5 d=257 none | 125 ns (124 ns - 125 ns) | 14.5 us (14.5 us - 14.6 us) | 116 |
| rotated L=5 d=65537 none | 150 ns (149 ns - 150 ns) | 14.5 us (14.5 us - 14.5 us) | 96.9 |
| rotated L=5 d=1000003 none | 156 ns (156 ns - 156 ns) | 14.6 us (14.6 us - 14.7 us) | 93.7 |
| rotated L=5 d=2147483629 none | 150 ns (149 ns - 150 ns) | 15.6 us (15.6 us - 15.8 us) | 104 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)


| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 681 ns (681 ns - 682 ns) | 13.7 us (13.7 us - 13.7 us) | 20.2 |
| rotated L=5 d=257 none | 1.04 us (1.04 us - 1.04 us) | 13.3 us (13.3 us - 13.3 us) | 12.8 |
| rotated L=5 d=65537 none | 1.08 us (1.08 us - 1.08 us) | 13.3 us (13.2 us - 13.3 us) | 12.2 |
| rotated L=5 d=1000003 none | 1.09 us (1.09 us - 1.09 us) | 13.3 us (13.3 us - 13.3 us) | 12.2 |
| rotated L=5 d=2147483629 none | 1.09 us (1.09 us - 1.09 us) | 14.4 us (14.3 us - 14.4 us) | 13.2 |


### First calls

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 1.33 ms | 112 ms |
| rotated L=5 d=3 dep1 p=0.001 | 1.7 ms | 112 ms |
| rotated L=7 d=3 dep1 p=0.001 | 2.5 ms | 115 ms |
| rotated L=9 d=3 dep1 p=0.001 | 4.35 ms | 126 ms |
| rotated L=11 d=3 dep1 p=0.001 | 6 ms | 137 ms |
| rotated L=13 d=3 dep1 p=0.001 | 9.21 ms | 153 ms |
| repetition L=3 d=3 dep1 p=0.001 | 1.1 ms | 97.1 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.27 ms | 114 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.56 ms | 110 ms |
| repetition L=13 d=3 dep1 p=0.001 | 1.86 ms | 115 ms |
| repetition L=17 d=3 dep1 p=0.001 | 2.52 ms | 128 ms |
| repetition L=25 d=3 dep1 p=0.001 | 4.16 ms | 117 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 1.38 ms | 111 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 1.97 ms | 115 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 4.02 ms | 121 ms |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 49.3 ms | 157 ms |
| rotated L=5 d=3 dep1 p=0.001 | 50.5 ms | 176 ms |
| rotated L=7 d=3 dep1 p=0.001 | 74.2 ms | 257 ms |
| rotated L=9 d=3 dep1 p=0.001 | 92 ms | 417 ms |
| rotated L=11 d=3 dep1 p=0.001 | 126 ms | 782 ms |
| rotated L=13 d=3 dep1 p=0.001 | 261 ms | 1.64 s |
| repetition L=3 d=3 dep1 p=0.001 | 49.4 ms | 153 ms |
| repetition L=5 d=3 dep1 p=0.001 | 49.1 ms | 155 ms |
| repetition L=9 d=3 dep1 p=0.001 | 49.6 ms | 160 ms |
| repetition L=13 d=3 dep1 p=0.001 | 49.5 ms | 175 ms |
| repetition L=17 d=3 dep1 p=0.001 | 69 ms | 189 ms |
| repetition L=25 d=3 dep1 p=0.001 | 74.2 ms | 275 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49.1 ms | 159 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 51.8 ms | 223 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 86.1 ms | 374 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 21.9 ms | 14.8 ms |
| rotated L=5 d=3 dep1 p=0.001 | 16.6 ms | 74.8 ms |
| rotated L=7 d=3 dep1 p=0.001 | 20.5 ms | 242 ms |
| rotated L=9 d=3 dep1 p=0.001 | 42.7 ms | 609 ms |
| rotated L=11 d=3 dep1 p=0.001 | 100 ms | 1.35 s |
| rotated L=13 d=3 dep1 p=0.001 | 240 ms | 2.76 s |
| repetition L=3 d=3 dep1 p=0.001 | 39.7 ms | 3.3 ms |
| repetition L=5 d=3 dep1 p=0.001 | 21.4 ms | 8.75 ms |
| repetition L=9 d=3 dep1 p=0.001 | 15.1 ms | 29 ms |
| repetition L=13 d=3 dep1 p=0.001 | 15.4 ms | 63.7 ms |
| repetition L=17 d=3 dep1 p=0.001 | 16.7 ms | 115 ms |
| repetition L=25 d=3 dep1 p=0.001 | 25.6 ms | 277 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 22.4 ms | 23 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 18 ms | 140 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 32.2 ms | 528 ms |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 151 us | 14.9 ms |
| rotated L=5 d=3 dep1 p=0.001 | 9.72 ms | 75 ms |
| rotated L=7 d=3 dep1 p=0.001 | 10.1 ms | 240 ms |
| rotated L=9 d=3 dep1 p=0.001 | 12.5 ms | 608 ms |
| rotated L=11 d=3 dep1 p=0.001 | 6.81 ms | 1.33 s |
| rotated L=13 d=3 dep1 p=0.001 | 14.7 ms | 2.87 s |
| repetition L=3 d=3 dep1 p=0.001 | 117 us | 3.04 ms |
| repetition L=5 d=3 dep1 p=0.001 | 185 us | 8.57 ms |
| repetition L=9 d=3 dep1 p=0.001 | 9.17 ms | 29 ms |
| repetition L=13 d=3 dep1 p=0.001 | 9.31 ms | 63.2 ms |
| repetition L=17 d=3 dep1 p=0.001 | 9.6 ms | 114 ms |
| repetition L=25 d=3 dep1 p=0.001 | 10.8 ms | 274 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 155 us | 23 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 10 ms | 139 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 11.8 ms | 494 ms |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 7.82 ms | 14.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 6.93 ms | 74 ms |
| rotated L=7 d=3 dep1 p=0.001 | 14 ms | 238 ms |
| rotated L=9 d=3 dep1 p=0.001 | 43.3 ms | 594 ms |
| rotated L=11 d=3 dep1 p=0.001 | 146 ms | 1.32 s |
| rotated L=13 d=3 dep1 p=0.001 | 381 ms | 2.87 s |
| repetition L=3 d=3 dep1 p=0.001 | 2 ms | 3.2 ms |
| repetition L=5 d=3 dep1 p=0.001 | 2.38 ms | 8.55 ms |
| repetition L=9 d=3 dep1 p=0.001 | 270 us | 28.3 ms |
| repetition L=13 d=3 dep1 p=0.001 | 371 us | 62 ms |
| repetition L=17 d=3 dep1 p=0.001 | 513 us | 111 ms |
| repetition L=25 d=3 dep1 p=0.001 | 1.4 ms | 269 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 8.07 ms | 22.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 9.39 ms | 137 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 35 ms | 490 ms |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 586 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 1.95 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 4.45 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 8.93 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 16.1 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 29.8 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 266 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 426 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 919 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 1.28 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 2.26 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 3.91 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 787 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 2.85 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 7.88 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 202 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 285 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 632 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 945 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 1.59 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 4.3 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 142 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 174 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 200 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 233 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 258 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 370 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 211 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 474 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 920 us | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 15.3 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 16.9 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 21.6 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 28.7 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 38.5 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 48.6 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 13.5 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 14.3 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 14.8 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 16.6 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 17.4 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 21.6 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 15.5 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 18.2 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 24.7 us | not supported |

**build**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.69 ms | 111 ms |
| rotated L=5 d=7 dep1 p=0.001 | 1.69 ms | 114 ms |
| rotated L=5 d=11 dep1 p=0.001 | 1.68 ms | 113 ms |
| rotated L=5 d=13 dep1 p=0.001 | 1.7 ms | 117 ms |
| rotated L=5 d=31 dep1 p=0.001 | 1.7 ms | 136 ms |
| rotated L=5 d=127 dep1 p=0.001 | 1.68 ms | 139 ms |
| rotated L=5 d=257 dep1 p=0.001 | 1.68 ms | 153 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 1.71 ms | 284 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 1.68 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.69 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.73 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 50.5 ms | 176 ms |
| rotated L=5 d=7 dep1 p=0.001 | 50.4 ms | 179 ms |
| rotated L=5 d=11 dep1 p=0.001 | 50.2 ms | 5.63 s |
| rotated L=5 d=13 dep1 p=0.001 | 50.3 ms | 180 ms |
| rotated L=5 d=31 dep1 p=0.001 | 51 ms | 184 ms |
| rotated L=5 d=127 dep1 p=0.001 | 50 ms | 187 ms |
| rotated L=5 d=257 dep1 p=0.001 | 50.9 ms | 5.57 s |
| rotated L=5 d=1031 dep1 p=0.001 | 50.6 ms | 187 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 50.8 ms | 190 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 50.2 ms | 200 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 51.1 ms | 236 ms |

**frame_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 533 ms | 77.7 ms |
| rotated L=5 d=7 dep1 p=0.001 | 16.7 ms | 77.9 ms |
| rotated L=5 d=11 dep1 p=0.001 | 17 ms | 81.5 ms |
| rotated L=5 d=13 dep1 p=0.001 | 16.8 ms | 83.7 ms |
| rotated L=5 d=31 dep1 p=0.001 | 16.9 ms | 95.5 ms |
| rotated L=5 d=127 dep1 p=0.001 | 17 ms | 252 ms |
| rotated L=5 d=257 dep1 p=0.001 | 536 ms | 746 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 17.1 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 534 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 17 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 17.2 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 12 ms | 77.8 ms |
| rotated L=5 d=7 dep1 p=0.001 | 9.49 ms | 77.9 ms |
| rotated L=5 d=11 dep1 p=0.001 | 9.82 ms | 82 ms |
| rotated L=5 d=13 dep1 p=0.001 | 9.52 ms | 83.1 ms |
| rotated L=5 d=31 dep1 p=0.001 | 9.86 ms | 95.9 ms |
| rotated L=5 d=127 dep1 p=0.001 | 9.62 ms | 252 ms |
| rotated L=5 d=257 dep1 p=0.001 | 11.8 ms | 743 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 9.93 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 11.6 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.66 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.7 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 6.87 ms | 76.7 ms |
| rotated L=5 d=7 dep1 p=0.001 | 6.15 ms | 76.8 ms |
| rotated L=5 d=11 dep1 p=0.001 | 6.07 ms | 81.3 ms |
| rotated L=5 d=13 dep1 p=0.001 | 6.06 ms | 81.7 ms |
| rotated L=5 d=31 dep1 p=0.001 | 6.25 ms | 94.1 ms |
| rotated L=5 d=127 dep1 p=0.001 | 6.12 ms | 251 ms |
| rotated L=5 d=257 dep1 p=0.001 | 6.8 ms | 743 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 6.14 ms | 10.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 6.85 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 6.18 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.09 ms | memory |

**dem**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 2.11 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 1.75 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 1.77 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 1.91 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 1.78 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 2.01 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 2.46 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 1.83 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 2.23 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.86 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 2.44 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 353 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 291 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 288 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 282 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 303 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 292 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 339 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 292 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 356 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 292 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 292 us | not supported |

**dem_sample**, first call (1 thread(s) per tool)


| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 17.7 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 17.3 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 16.4 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 16.6 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 23.8 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 16.2 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 17 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 16.9 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 18 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 16.5 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 16.9 us | not supported |


### Tableau run in detail

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 138 us | 3.7 ms | 324 us |
| rotated L=3 d=65537 none | 33 | int64 | 147 us | 6.01 ms | 373 us |
| rotated L=3 d=1000003 none | 33 | int64 | 145 us | 7.66 ms | 367 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 149 us | 14.6 ms | 528 us |
| repetition L=3 d=65537 none | 9 | int64 | 28.9 us | 1.13 ms | 277 us |
| unrotated L=3 d=65537 none | 49 | int64 | 257 us | 9.94 ms | 472 us |
| repetition L=3 d=1000003 none | 9 | int64 | 29.2 us | 1.53 ms | 260 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 260 us | 13.2 ms | 457 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 29.7 us | 3.69 ms | 422 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 258 us | 24.2 ms | 621 us |
| rotated L=7 d=65537 none | 385 | int64 | 13.1 ms | 108 ms | 6.95 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 13.1 ms | 140 ms | 6.98 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 13.1 ms | 244 ms | 7.1 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 157 us | 4.31 ms | 324 us |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.55 ms | 22.4 ms | 19.2 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 10.5 ms | 73.9 ms | 6.92 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 51.8 ms | 196 ms | 25.6 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 184 ms | 444 ms | 75.5 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 574 ms | 916 ms | 239 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 32.6 us | 827 us | 228 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 72.3 us | 2.5 ms | 255 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 305 us | 8.76 ms | 891 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 1.08 ms | 19.7 ms | 1.24 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.63 ms | 35.3 ms | 2.46 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 12.9 ms | 90.1 ms | 7.62 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 265 us | 6.95 ms | 416 us |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 4.1 ms | 43.9 ms | 3.09 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 33.4 ms | 167 ms | 18.7 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.56 ms | 24.1 ms | 19.1 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.56 ms | 25.2 ms | 19.2 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.58 ms | 26.7 ms | 19.2 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.53 ms | 27.1 ms | 19.2 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.55 ms | 30.7 ms | 19.2 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.55 ms | 35.8 ms | 19.4 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.61 ms | 32 ms | 19.1 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.6 ms | 38.1 ms | 19.6 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.61 ms | 33.5 ms | 19.2 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 1.61 ms | 44.2 ms | 19.3 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.62 ms | 76.4 ms | 22.1 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.


| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 2.52 (6 pts) | 3.27 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 5.14 (6 pts) | 3.94 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 3.13 (6 pts) | 3.56 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.02 (6 pts) | 3.47 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.04 (6 pts) | 3.50 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 3.26 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 2.80 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 3.02 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.50 (6 pts) | 1.71 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 1.87 (6 pts) | 2.23 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 0.81 (6 pts) | 2.13 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 1.74 (6 pts) | 2.02 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.02 (6 pts) | 2.01 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 1.92 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 1.16 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.93 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 2.63 (3 pts) | 3.21 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 5.28 (3 pts) | 3.91 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 2.09 (3 pts) | 3.61 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.18 (3 pts) | 3.59 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.25 (3 pts) | 3.63 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 3.25 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 2.87 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.21 (3 pts) | - |


| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | 0.00 (12 pts) | 0.64 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | 0.01 (12 pts) | 0.05 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | 0.01 (12 pts) | 0.76 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | 0.01 (12 pts) | 0.55 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | 0.01 (12 pts) | 0.55 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | 0.01 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.02 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.02 (5 pts) | 0.00 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.02 (5 pts) | 0.00 (5 pts) |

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
