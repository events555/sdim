# Comparison with other simulators

This directory runs the same circuits through sdim and through other simulators (stim, xtim,
QuickQudits). It checks that they agree statistically and times every step under the same
rules. The write-up is in [`../COMPARISON.md`](../COMPARISON.md).

## One command

```bash
nice -n 10 python benchmarks/compare/run.py            # every suite, full size
nice -n 10 python benchmarks/compare/run.py --quick    # a smoke run of every suite, a few minutes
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
- `--report-only`: rebuild the tables from saved results without running anything.
- `--list`: print the jobs and exit.

A full run writes `results/<suite>.json` (every record, plus the tool versions, the machine and
the load average), `results/<suite>.csv` (one row per cell) and `results/<suite>.md` (the
tables). It also refreshes the marked sections of `benchmarks/COMPARISON.md`. With `--quick`,
the output goes to `results/quick/`, which git ignores. Adapter stderr goes to
`results/logs/` (also ignored), or to `results/quick/logs/` with `--quick`.

## Files

| File | What it is |
|---|---|
| `circuits.py` | The single circuit description: `Spec` names a circuit and `build(spec)` produces it as a list of tool-neutral `Op`s. Also holds writers that need no tool: `to_stim_text`, `record_expression` and `detector_values`. Imports only the standard library, so every environment can use it. |
| `harness.py` | The protocol between the runner and the adapters, and the shared helpers for timing (`time_call`, `time_per_shot`), statistics (`StatsAccumulator`, `compare_stats`, `wilson`) and fits. |
| `run.py` | The runner. |
| `report.py` | Table, exponent-fit and plot helpers used by the suites. |
| `adapters/<tool>_adapter.py` | One per tool. Each translates the `Op` list into the tool's format and runs the steps. |
| `suite_<name>.py` | One per comparison: the jobs it runs, the verdicts it computes from the results (`analyse`) and its tables (`report`). `suite_sdim.py` documents the interface. |
| `test_compare.py` | Tests that need only sdim: code layouts, the sdim writer checked op by op, the stim text writer, noiseless determinism, and the statistics helpers. Run them with `python -m pytest benchmarks/compare/test_compare.py`. |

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

The full run, `nice -n 10 python benchmarks/compare/run.py --suites xtim`, writes
`results/xtim.{json,csv,md}` and the plots `results/xtim_*.png`.
