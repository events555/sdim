# Comparison with other simulators

This directory runs the same circuits through sdim and through other simulators (stim, xtim,
QuickQudits). It checks that they agree statistically and times every step under the same
rules. The write-up is in [`../COMPARISON.md`](../COMPARISON.md).

## One command

```bash
nice -n 10 python benchmarks/compare/run.py            # every suite, full size
nice -n 10 python benchmarks/compare/run.py --quick    # a smoke run of every suite, about 8 minutes
```

Run it from the repository root with the sdim environment active and the checkout on the path
(`export PYTHONPATH=$PWD:$PWD/shepherd/src`). Each other tool runs in its own virtual
environment, whose Python the runner takes from `--python TOOL=PATH` or the environment variable
`COMPARE_PYTHON_<TOOL>`. There are no defaults for competitors. These are example paths for the installs in "Environments" below; see [the comparison](../COMPARISON.md) for the recorded run:

```bash
export COMPARE_PYTHON_STIM=/root/venv-stim/bin/python
export COMPARE_PYTHON_XTIM=/root/venv-xtim/bin/python
export COMPARE_PYTHON_QUICKQUDITS=/root/venv-qq/bin/python
```

A tool with no Python given, or whose Python is missing, gets `unavailable` cells, and the
reason says how to set it.

### Sampling release check

Run [sampling_gate.py](review/sampling_gate.py) before integrating a sampler change.
Use clean checkouts on the same idle machine, one thread, and fresh output files.
Run [speed_grid.py](review/speed_grid.py) at both default noise rates with the
`--xtim` builds named `clang`, `gcc`, `lto`, in that order. Run once at the
default sizes and once with `--families rotated repetition --sizes 'rotated=21,23,25;repetition=121,161'`.
On both the candidate and the previous release head, also run it with
`--no-packed --steps frame_sample dem_sample measure_sample --q 2 3 5 7 65537 1000003 2147483629`
and `--sizes 'rotated=5,9;unrotated=5;repetition=9,27'` and `--memory-mb 4096`, without `--xtim`.
At 2048 MiB the default int64 measurement output of repetition d = 27 at q >= 65537 reaches
the limit at the largest batch, and the check refuses cells that did not finish.
This last comparison includes raw measurement sampling, which xtim does not expose.
Use the candidate's full `run.py --quiet-machine` summaries for all four suites.

```bash
python benchmarks/compare/review/sampling_gate.py "$(git rev-parse HEAD)" \
    grid.jsonl large.jsonl qudits.jsonl "$BASELINE_SHA" baseline-qudits.jsonl results-dir
```

Exit 2 means invalid evidence or a failed correctness check. Exit 1 lists warm
ties, losses or qudit regressions above 5%. Exit 0 requires faster default
and packed frame and DEM sampling than the fastest xtim build per cell, and
faster sampling on the comparable Stim and QuickQudits cells. The default
xtim comparison is byte output against packed output. QuickQudits pre-checks
that refuse large dense tables are exclusions, never wins. Repeat close
results to check timing noise. Check first calls with `speed_grid_report.py --first`,
and run the full native, Numba and cross-platform fingerprint checks separately.

Add `--all-steps` to the same command to require warm wins beyond sampling:

- xtim: build, DEM extraction, frame and DEM sampler setup against the fastest
  of the three builds on both grids. Keep all six steps in those grid runs.
- Stim: the same setup steps plus default decoder setup and decoding. The
  timing uses each tool's own graph; the shared-graph checks establish correctness.
- QuickQudits: build, noiseless tableau execution and frame setup where supported.
  A noisy table memory exclusion does not exempt noiseless tableau execution.

Setup uses fresh inputs, not the cached-object timings. The flag does not
change the sampling-only high-q baseline check or any timed call. First calls,
the separate Stim tableau supplement and non-Clifford comparisons are not
included in this check; report them separately.

### Fresh-process first calls

`python benchmarks/compare/first_process.py > first.jsonl` replays the comparable
default speed cells from the full run. Each side gets five fresh adapter processes,
alternating sdim and the competitor. Each process runs just that step. The timer
still excludes interpreter startup, imports before the step and preparation outside
the timed callable. Disk caches can persist. Sampling and decoding start with the
usual 16 shots; the script shortens and discards post-first work. It does not replace
the warm-process `first` columns of the full comparison.

The [b12a first-call medians](results/b12a_first_process.json) are a separate
snapshot at `4bdaa2e` (comparison harness `e1b0c3f`), not results for later wheels.
On 2026-12-15 UTC, nid004963 CPU 0, job 63198521 holding `/tmp/sdim-bench.lock`
(PID 660168), sdim was slower on 99/192 first calls against Stim, 94/228 against
xtim and 24/128 against QuickQudits. These compare the default sdim API to each
tool's native output, including packed samples for Stim and xtim.

### Separate packed and tableau runs

After the full run, `python benchmarks/compare/supplement.py` uses the same environments,
thread settings and adapters for each Stim and xtim speed circuit. It needs both competitors.
It runs each step in its own fresh process, matching sdim's packed batch to the packed
competitor's shot count. It separately times `sample_detectors(method="dem", bit_packed=True)`
against the circuit sampler; this opt-in stream is not the default frame sampler. Stim's
`tableau_run` is compared with both sdim APIs. The script writes `results/supplement.json`
only after all jobs succeed. Times are seconds per shot for warm samplers, seconds per call
for tableau and first calls. Neither this file nor the raw QuickQudits `array_values_s`
changes the default tables. For installed-wheel checks, move the **extracted copy** of
`sdim/` out of the runner's checkout before setting `PYTHONPATH`; verify `sdim.__file__`
is under the environment's site-packages.

Useful options:

- `--suites stim,quickqudits`: run only some suites.
- `--tools sdim`: run only one tool's jobs.
- `--filter rotated-L5`: run only circuits whose key contains this text.
- `--threads N`: threads per tool. The default is 1.
- `--timeout S`: seconds per cell. The default is 300.
- `--memory-mb M`: memory limit per adapter process. The default is 2048 MiB. The runner
  monitors resident memory through Linux `/proc`; it cannot enforce that limit on macOS or Windows.
- `--report-only`: rebuild the summaries, tables and plots from saved results without running
  anything: from `results/raw/` when it is there, from the summaries otherwise.
- `--list`: print the jobs and exit.
- `--quiet-machine`: the machine was otherwise idle. Without it, the summary's flag `provisional`
  is set and every timing table says that its timings are provisional, measured on a shared
  machine.

A run writes, per suite:

- `results/raw/<suite>.json`: everything the adapters returned, including every timed repeat,
  the per-detector statistics and the DEM lines. It can be tens of megabytes, so git ignores it.
- `results/<suite>.json`: the summary, which is kept in git. It holds the run's header (machine,
  load average, threads, timeout, the `provisional` flag, tool versions with the commit each tool
  was installed from where pip recorded it, the commit of the checkout that sdim and the harness
  ran from and whether `sdim/`, `shepherd/src` or the harness had uncommitted changes), the
  suite's analysis (every verdict, rate and z value), the circuits by key, and one row per cell:
  status, unit, shots, first call, median, minimum, maximum, resident memory, the job's seed,
  repeats and target, reason and the cell's small extras. Floats keep 10 significant digits.
  Peak resident memory is in MiB on Linux and macOS. The raw records use `null` for unavailable
  metrics, including load averages and peak resident memory on Windows.
- `results/raw/exchange/`: files that one job leaves for a later job of another tool (the stim
  job's decomposed DEM, which the sdim job decodes with). The adapters find it through the
  environment variable `COMPARE_EXCHANGE`.
- `results/<suite>.md` (the tables), `results/<suite>.csv` (one row per cell) and the plots.
  These are made from the summary, never from the raw data, so `--report-only` remakes them
  exactly from a summary alone. Git keeps the plots and ignores the `.md` and `.csv` files.

A full run also refreshes the marked sections of `benchmarks/COMPARISON.md`, and
`test_compare.py` checks that those sections are what the summaries give. With `--quick`, the
output goes to `results/quick/`, which git ignores. Adapter stderr goes to `results/logs/` (also
ignored), or to `results/quick/logs/` with `--quick`.

Run `python benchmarks/compare/review/recount.py` after a full run to refresh the
`BEGIN headline` table from the saved summaries; tests check the table verbatim.
Run `python benchmarks/compare/supplement.py` separately on the same idle machine
with the same environments and affinity. It writes `results/supplement.json`:
matched packed batches for the two qubit suites and separate default/array
tableau calls against Stim. The competitor sets the per-step batch size using
the ordinary harness growth rule; the sdim jobs use that batch for all repeats.
These supplemental jobs do not replace any default comparison.

## Files

| File | What it is |
|---|---|
| `circuits.py` | The single circuit description: `Spec` names a circuit and `build(spec)` produces it as a list of tool-neutral `Op`s. Also holds writers that need no tool: `to_stim_text`, `record_expression` and `detector_values`. Imports only the standard library, so every environment can use it. |
| `harness.py` | The protocol between the runner and the adapters, and the shared helpers for timing (`time_call`, `time_per_shot`), statistics (`StatsAccumulator`, `compare_stats`, `wilson`) and fits. |
| `run.py` | The runner. |
| `report.py` | Table, exponent-fit and plot helpers used by the suites. |
| `adapters/<tool>_adapter.py` | One per tool. Each translates the `Op` list into the tool's format and runs the steps. |
| `suite_<name>.py` | One per comparison: the jobs it runs, the verdicts it computes from the results (`analyse`) and its tables (`report`). `suite_sdim.py` documents the interface. |
| `test_compare.py` | Tests that need only sdim: code layouts, the sdim writer checked op by op, the stim text writer, noiseless determinism, the statistics helpers, the summaries, and the report sections made from them. Run them with `python -m pytest benchmarks/compare/test_compare.py`. |

## The circuits

The circuits are Z-basis memory experiments of the repetition code, the rotated surface code and
the unrotated surface code. They run for d rounds at distance d, at any prime q. At q = 2 they
match stim's generated `repetition_code:memory` and `surface_code:{rotated,unrotated}_memory_z`
circuits: same qubit counts, same detector counts, and a circuit distance of d. The
`circuits.py` docstring gives the details, including the signs that make the checks commute at
q > 2, the CX orders, and the four noise models:

- `dep`: stim's standard circuit noise.
- `dep1`: the same, with the two-qudit depolarizing channel replaced by one-qudit depolarizing on
  each qudit.
- `biased`: one-qudit Pauli channels with Z-bias eta.
- `none`: no noise.

`fresh_ancillas=True` gives each round its own ancillas. Then no qudit is used after it is
measured, which a tool without mid-circuit measurement or reset can run.

## Steps and cells

Every adapter reports every step it is asked to run. `harness.STEP_INFO` lists the steps:

- `build`
- `dem`
- `frame_compile`, `frame_sample`
- `measure_sample`
- `dem_compile`, `dem_sample`
- `decoder_compile`, `decode`
- `ler`
- `stats_frame`, `stats_dem`, `stats_measure`
- `dem_lines`

A timing cell shows the median of `repeats` (5) timed runs after a warm-up, with the minimum and
maximum in parentheses. For `dem`, `frame_compile`, `dem_compile` and `decoder_compile`,
sdim prepares a fresh circuit or DEM **outside** each timed interval. The separate
`extra.warm_cached` timing reuses a single input; it never determines the headline.
The first call is reported separately in a warm process: steps in a job share an
interpreter, and startup imports are not timed. Per-shot steps grow the batch until one call takes `target` seconds (default 1 s) and
holds at least `min_batch` shots (default 4096). A batch stops growing at `max_shots` (default
2^20), which is lowered to `max_values` (default 2^28) over the circuit's widest record
(measurements, or detectors plus observables) but not below `min_batch`. The cap is the same for
every tool and keeps a fast sampler on a large circuit inside the memory limit.

A cell that is not a number shows its status instead:

| Status | Meaning |
|---|---|
| `not supported` | The tool has no equivalent of this step, or cannot express this circuit (for example its noise channel, or a large q). The reason is listed under the table. |
| `refused` | The tool raised an error for one of its own documented limits. |
| `error` | The step raised an exception. The reason is in the JSON. |
| `timeout` | The step ran past `--timeout`. The runner killed it and continued with the next step in a new process. |
| `memory` | The adapter went over `--memory-mb`. |
| `crashed` | The adapter process died. |
| `blocked` | A step this one depends on did not succeed. |
| `unavailable` | The tool's environment was not found. |

## Adding a tool or a suite

An adapter calls `harness.serve(tool, versions, steps)`, where `steps` maps step names to
`harness.Step(run, needs)`. `run(ctx)` gets a `harness.Context` holding `ctx.spec`,
`ctx.settings`, `ctx.ir` (the built circuit) and a cache. It returns `time_call(...)` or
`time_per_shot(...)` results, or a dict with `extra`. To mark a cell, it raises
`harness.NotSupported` or `harness.Refused`. Add the tool to `run.TOOLS`; its Python comes from
`--python` or `COMPARE_PYTHON_<TOOL>`. A new suite is a new `suite_<name>.py`, which the runner
finds by itself.

## Environments

sdim runs from this checkout. Each other tool has its own section below, with its pinned
version, its install commands and a check command.

## stim

stim is a qubit-only stabilizer simulator, so it is compared with sdim at q = 2 only
(`suite_stim.py`, adapter `adapters/stim_adapter.py`). The runner starts it with
`COMPARE_PYTHON_STIM`, here `/root/venv-stim/bin/python`.

The decoder timing tables show sdim's default first, then the opt-in `fast=True` decoder.
The latter can choose a different correction on a minimum-weight tie. Both jobs use the same
circuit, shots and timing settings; the `sdim / stim` ratio always uses the default.

Pinned versions: stim 1.16.0, PyMatching 2.4.0, numpy 2.5.5, on Python 3.12.3. PyMatching has
the same version as in sdim's environment, so both tools decode with the same matcher.

```bash
python3 -m venv /root/venv-stim
/root/venv-stim/bin/pip install --no-cache-dir --upgrade pip
/root/venv-stim/bin/pip install --no-cache-dir stim==1.16.0 pymatching==2.4.0 numpy==2.5.5
```

pip also installs PyMatching's dependencies (scipy, networkx, matplotlib). The PyPI wheel of
stim 1.16.0 loads its SSE2 module (`stim._stim_sse2`) even on CPUs with AVX2, because its
`__init__.py` keeps the AVX2 module disabled (quantumlib/Stim issue 432). The adapter reports the
module it loaded as `stim_module` in the versions.

What the adapter calls, per step:

- `build`: `stim.Circuit(circuits.to_stim_text(ir))`; the time covers the text writer and the
  parser, and `extra` holds the parse-only time. Each built circuit is checked instruction by
  instruction against `circuits.stim_instructions(ir)` (names, targets, arguments, record
  lookbacks, observable indices); a mismatch is an `error`.
- `dem`: `circuit.detector_error_model()` with default options, like `from_circuit` in sdim,
  which decomposes nothing. `extra` holds the time with `decompose_errors=True`, the model
  PyMatching is built from.
- `frame_compile`, `frame_sample`: `compile_detector_sampler()` plus one shot, and
  `sample(n, separate_observables=True, bit_packed=True)`.
- `measure_sample`: `compile_sampler()` and `sample(n, bit_packed=True)`.
- `dem_compile`, `dem_sample`: `dem.compile_sampler()` plus one shot, and
  `sample(n, bit_packed=True)`.
- `frame_sample_unpacked`, `measure_sample_unpacked`, `dem_sample_unpacked` (steps of this
  adapter only): the same samplers with `bit_packed=False`, the form sdim returns. List them
  after every other step of a job: once an unpacked batch of about 10^6 shots is freed, glibc's
  dynamic mmap threshold is raised, and bit-packed sampling later in the same process ran 3 to 5
  times slower.
- `decoder_compile`, `decode`: `pymatching.Matching.from_detector_error_model` on the decomposed
  model, and `decode_batch` on bit-packed shots.
- `ler`, `stats_frame`, `stats_dem`, `dem_lines`: the samplers above, and the flattened model
  without decomposition (one line per error: probability, detectors, observables).
- In the suite's `ler` jobs the stim job runs first and writes its decomposed model to
  `results/raw/exchange/` (option `export_dem`). The sdim job (option `stim_graph`) then decodes
  each of its shots twice: with shepherd's decoder and with PyMatching built from stim's file.
  The verdict compares sdim's shots and stim's shots under that same decoder, and McNemar's test
  on sdim's shots compares the two decoders.

Check command (a few minutes) and full run:

```bash
nice -n 10 python benchmarks/compare/run.py --quick --suites stim
nice -n 10 python benchmarks/compare/run.py --suites stim
```

## QuickQudits

[QuickQudits](https://github.com/QUICK-JKU/QuickQudits) (Apache-2.0) is a stabilizer tableau and
Pauli frame simulator for prime q. The suite `quickqudits` (`suite_quickqudits.py`, adapter
`adapters/quickqudits_adapter.py`) compares it with sdim on the `fresh_ancillas=True` circuits with
noise `dep1`, `biased` and `none`. QuickQudits has no reset, no two-qudit noise, no detectors and no
detector error model.

Pinned versions: quickqudits 1.0.1 (commit 20094b0b), numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0,
matplotlib 3.11.2 (QuickQudits imports it when it adds a noise channel), sympy 1.14.0. The suite
runs under `COMPARE_PYTHON_QUICKQUDITS`, here `/root/venv-qq/bin/python`.

Install it from the clone through a git URL: pip builds from its own copy (nothing is written into
the clone) and records the commit, which the adapter reports as `quickqudits_commit`. The clone
must be a full clone, not a shallow one (pip's partial clone of a shallow repository can fetch
without end).

```bash
git clone https://github.com/QUICK-JKU/QuickQudits /workspaces/sdim/ext/QuickQudits
python3 -m venv /root/venv-qq
mkdir -p /root/pip-tmp
TMPDIR=/root/pip-tmp /root/venv-qq/bin/pip install --no-cache-dir \
    "git+file:///workspaces/sdim/ext/QuickQudits@20094b0bb533ca8a32b0199ca92ac95e31a46415#egg=quickqudits[numba,plot]"
rm -rf /root/pip-tmp
```

Check command (about 2 minutes of CPU):

```bash
nice -n 10 python benchmarks/compare/run.py --quick --suites quickqudits
```

The full suite is `nice -n 10 python benchmarks/compare/run.py --suites quickqudits` (about 25 minutes
of CPU). Its slowest cells, QuickQudits' samplers at q = 1031, take a few minutes each, so on a busy
machine add `--timeout 600`. QuickQudits
stores each noise channel as a dense table of q^2 probabilities, so its noisy circuits at
q >= 65537 are marked `memory` before they run (the reason gives the size). Like every suite, its
timing tables say "Provisional timings: measured on a shared machine" unless the run was made
with `--quiet-machine`.

## xtim

xtim (https://github.com/ikim-quantum/xtim, MIT licence) is version 4.4.0 (engine
`xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`.
PyPI has only 4.3.0, so it is built from a clone. It runs in its own virtual environment,
`/root/venv-xtim`, which the runner gets from `COMPARE_PYTHON_XTIM`. The build compiles about 80
C++ files with `-O3 -march=native`, in serial. That took 19 minutes on a loaded 2-core machine.
It needs a C++17 compiler and the Python headers. pip installs from a full clone through a git
URL, so that it records the commit, which the adapter reports as `xtim_commit`. Do not point it
at a shallow clone: pip's partial clone of a shallow repository can spawn fetches without end.

```bash
python3 -m venv /root/venv-xtim
/root/venv-xtim/bin/pip install --no-cache-dir numpy pybind11 setuptools wheel
git clone https://github.com/ikim-quantum/xtim /root/build-xtim
mkdir -p /root/pip-tmp
TMPDIR=/root/pip-tmp nice -n 10 /root/venv-xtim/bin/pip install --no-cache-dir --no-build-isolation \
    "git+file:///root/build-xtim@112136dcacde6f0d49e66dfce5e0a5c27a25f0f0#egg=xtim"
rm -rf /root/build-xtim /root/pip-tmp
/root/venv-xtim/bin/python -c "import xtim; print(xtim.__version__, xtim.ENGINE_VERSION)"
```

The installed environment takes about 100 MB. xtim's optional `decode` extra (stim, pymatching,
ldpc) is not installed: xtim has no decoder of its own, so its decoder steps are reported as not
supported.

Check, a smoke run of every step in a few minutes (results in `results/quick/`):

```bash
nice -n 10 python benchmarks/compare/run.py --quick --suites xtim
```

The suite `suite_xtim.py`, with the adapter `adapters/xtim_adapter.py`, compares the following:

- Correctness at p = 0.01, with a million shots per sampler. The detector and observable
  statistics of xtim's twirl sampler and `XdemSampler` are tested against sdim's circuit and DEM
  samplers, under biased (`PAULI_CHANNEL_1`) and depolarizing noise.
- The DEM lines, mechanism by mechanism after merging by symptom: sdim's
  `DetectorErrorModel.to_lines()` against xtim's `detector_error_model_text()`, and xtim's
  decomposed DEM against its plain one.
- Speed of the same steps against d.
- xtim's refusals: q > 2, raw measurement records, and decoding.
- A section on T gates. It covers what each tool supports and the structure of each extended DEM,
  without timings.

The full run, `nice -n 10 python benchmarks/compare/run.py --suites xtim`, writes the summary
`results/xtim.json`, the raw data `results/raw/xtim.json`, the tables `results/xtim.{md,csv}` and
the plots `results/xtim_*.png`.
