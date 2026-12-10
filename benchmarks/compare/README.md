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
(`export PYTHONPATH=$PWD:$PWD/shepherd/src`). The other tools run in their own virtual
environments, by default `/root/venv-stim`, `/root/venv-xtim` and `/root/venv-qq`. Use
`--python TOOL=PATH` or `COMPARE_PYTHON_<TOOL>=PATH` to point elsewhere. If a tool's Python is
missing, its cells say `unavailable`. See "Environments" below for how to install each tool.

Useful options:

- `--suites stim,quickqudits`: run only some suites.
- `--tools sdim`: run only one tool's jobs.
- `--filter rotated-L5`: run only circuits whose key contains this text.
- `--threads N`: threads per tool. The default is 1.
- `--timeout S`: seconds per cell. The default is 300.
- `--memory-mb M`: memory limit per adapter process. The default is 2048 MB.
- `--report-only`: rebuild the summaries, tables and plots from saved results without running
  anything: from `results/raw/` when it is there, from the summaries otherwise.
- `--list`: print the jobs and exit.

A run writes, per suite:

- `results/raw/<suite>.json`: everything the adapters returned, including every timed repeat,
  the per-detector statistics and the DEM lines. It can be tens of megabytes, so git ignores it.
- `results/<suite>.json`: the summary, which is kept in git. It holds the run's header (machine,
  load average, threads, timeout, tool versions, the sdim commit and whether `sdim/` or
  `shepherd/` had uncommitted changes), the suite's analysis (every verdict, rate and z value),
  the circuits by key, and one row per cell: status, unit, shots, first call, median, minimum,
  maximum, resident memory, reason and the cell's small extras. Floats keep 10 significant
  digits.
- `results/<suite>.md` (the tables), `results/<suite>.csv` (one row per cell) and the plots.
  These are made from the summary, never from the raw data, so `--report-only` remakes them
  exactly from a summary alone. Git keeps the plots and ignores the `.md` and `.csv` files.

A full run also refreshes the marked sections of `benchmarks/COMPARISON.md`, and
`test_compare.py` checks that those sections are what the summaries give. With `--quick`, the
output goes to `results/quick/`, which git ignores. Adapter stderr goes to `results/logs/` (also
ignored), or to `results/quick/logs/` with `--quick`.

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
the unrotated surface code. They run for L rounds at distance L, at any prime d. At d = 2 they
match stim's generated `repetition_code:memory` and `surface_code:{rotated,unrotated}_memory_z`
circuits: same qubit counts, same detector counts, and a circuit distance of L. The
`circuits.py` docstring gives the details, including the signs that make the checks commute at
d > 2, the CX orders, and the four noise models:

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
maximum in parentheses. The first call is reported separately, because it includes any compile or
JIT time. Per-shot steps grow the batch until one call takes `target` seconds (default 1 s) and
holds at least `min_batch` shots (default 4096).

A cell that is not a number shows its status instead:

| Status | Meaning |
|---|---|
| `not supported` | The tool has no equivalent of this step, or cannot express this circuit (for example its noise channel, or a large d). The reason is listed under the table. |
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
`harness.NotSupported` or `harness.Refused`. Register the tool's default Python in
`run.TOOLS`. A new suite is a new `suite_<name>.py`, which the runner finds by itself.

## Environments

sdim runs from this checkout. Each other tool has its own section below, with its pinned
version, its install commands and a check command.

## stim

stim is a qubit-only stabilizer simulator, so it is compared with sdim at d = 2 only
(`suite_stim.py`, adapter `adapters/stim_adapter.py`). The runner starts it with
`/root/venv-stim/bin/python`.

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

Check command (a few minutes) and full run:

```bash
nice -n 10 python benchmarks/compare/run.py --quick --suites stim
nice -n 10 python benchmarks/compare/run.py --suites stim
```

## QuickQudits

[QuickQudits](https://github.com/QUICK-JKU/QuickQudits) (Apache-2.0) is a stabilizer tableau and
Pauli frame simulator for prime d. The suite `quickqudits` (`suite_quickqudits.py`, adapter
`adapters/quickqudits_adapter.py`) compares it with sdim on the `fresh_ancillas=True` circuits with
noise `dep1`, `biased` and `none`. QuickQudits has no reset, no two-qudit noise, no detectors and no
detector error model.

Pinned versions: quickqudits 1.0.1 (commit 20094b0b), numpy 2.5.5, numba 0.68.1, llvmlite 0.50.0,
matplotlib 3.11.2 (QuickQudits imports it when it adds a noise channel), sympy 1.14.0. The suite
runs under `/root/venv-qq/bin/python`.

Install it from a copy of the source, so that pip writes no build files into the clone:

```bash
git clone https://github.com/QUICK-JKU/QuickQudits /workspaces/sdim/ext/QuickQudits
git -C /workspaces/sdim/ext/QuickQudits checkout 20094b0b
python3 -m venv /root/venv-qq
cp -r /workspaces/sdim/ext/QuickQudits /root/qq-src-copy && rm -rf /root/qq-src-copy/.git
mkdir -p /root/pip-tmp
TMPDIR=/root/pip-tmp /root/venv-qq/bin/pip install --no-cache-dir "/root/qq-src-copy[numba,plot]"
rm -rf /root/qq-src-copy /root/pip-tmp
```

Check command (about 2 minutes of CPU):

```bash
nice -n 10 python benchmarks/compare/run.py --quick --suites quickqudits
```

The full suite is `nice -n 10 python benchmarks/compare/run.py --suites quickqudits` (about 25 minutes
of CPU). Its slowest cells, QuickQudits' samplers at q = 1031, take a few minutes each, so on a busy
machine add `--timeout 600`. QuickQudits
stores each noise channel as a dense table of d^2 probabilities, so its noisy circuits at
q >= 65537 are marked `memory` before they run (the reason gives the size). `PROVISIONAL` in
`suite_quickqudits.py` puts a "Timings measured on a loaded machine" line above every timing table.
Set it to `False` after a re-run on a quiet machine.

## xtim

xtim (https://github.com/ikim-quantum/xtim, MIT licence) is version 4.4.0 (engine
`xtim-engine-19`), built from source at commit `112136dcacde6f0d49e66dfce5e0a5c27a25f0f0`.
PyPI has only 4.3.0, so it is built from a clone. It runs in its own virtual environment,
`/root/venv-xtim`, which `run.TOOLS["xtim"]` points to. The build compiles about 80 C++ files
with `-O3 -march=native`, in serial. That took 19 minutes on a loaded 2-core machine. It needs a
C++17 compiler and the Python headers.

```bash
python3 -m venv /root/venv-xtim
/root/venv-xtim/bin/pip install --no-cache-dir numpy pybind11 setuptools wheel
git clone https://github.com/ikim-quantum/xtim /root/build-xtim
git -C /root/build-xtim checkout 112136dcacde6f0d49e66dfce5e0a5c27a25f0f0
cd /root/build-xtim && TMPDIR=/root/build-tmp nice -n 10 \
    /root/venv-xtim/bin/pip install --no-cache-dir --no-build-isolation .
rm -rf /root/build-xtim /root/build-tmp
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
- Speed of the same steps against L.
- xtim's refusals: d > 2, raw measurement records, and decoding.
- A section on T gates. It covers what each tool supports and the structure of each extended DEM,
  without timings.

The full run, `nice -n 10 python benchmarks/compare/run.py --suites xtim`, writes the summary
`results/xtim.json`, the raw data `results/raw/xtim.json`, the tables `results/xtim.{md,csv}` and
the plots `results/xtim_*.png`.
