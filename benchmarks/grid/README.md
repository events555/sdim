# The benchmark grid

One script times every step of sdim against Stim, PyMatching, xtim and QuickQudits, with the loop
of long circuits kept. `cells.py` says what is timed, `run.py` times it, and `wins.py` makes the
win table.

```bash
export GRID_PYTHON_STIM=/path/to/venv-stim/bin/python       # stim 1.16.0, pymatching 2.4.0
export GRID_PYTHON_XTIM=/path/to/venv-xtim/bin/python
export GRID_PYTHON_QUICKQUDITS=/path/to/venv-qq/bin/python
python benchmarks/grid/run.py --set quick --out quick.jsonl     # about a minute
python benchmarks/grid/run.py --set full --out warm.jsonl       # hours
python benchmarks/grid/run.py --set full --mode first --out first.jsonl
python benchmarks/grid/wins.py warm.jsonl first.jsonl > wins.md
```

The environments are the ones of [`../compare/README.md`](../compare/README.md). sdim runs in the
Python that runs `run.py`, or in `GRID_PYTHON_SDIM`, and is timed from `--sdim-repo` (this
checkout). That checkout needs its compiled part (`pip install -e .`), and the run refuses it
otherwise unless `SDIM_NO_NATIVE=1` is set. To time another commit, make a worktree of it, build
it there and pass `--sdim-repo`.

## Cells

A cell is (circuit, step, batch, output).

- Steps: `build` (operation list to circuit object), `read` and `loop_dem` (text that keeps
  `REPEAT`), `dem`, `frame_setup`, `frame_sample`, `measure_sample`, `dem_setup`, `dem_sample`,
  `decoder_setup`, `decode`, `one_shot` and `one_shot_again`.
- Batches of the shot steps: 1, 64, 1,024, 65,536 and 1,048,576 shots, or `--batches grown`, the
  batch of the first 2.1 measurements.
- Output: `default` is what a call returns when asked for nothing, `packed` is bit-packed.
- A call whose output is over `--max-gb` is "too large" for every tool alike.

## How a time is taken

- Every tool runs in its own process and Python, one circuit at a time, pinned to as many CPUs
  as `--threads`. Both orders of the tools run.
- Mode `warm`: one call is thrown away, then five samples. A sample of a fast call holds enough
  calls to last 20 ms. Times are seconds per call, or per shot for shot steps.
- Mode `first`: each sample is the only call of a new process, after its imports and the inputs of
  the step were made. Compiled numba code cached on disk stays between processes.
- sdim keeps work on its objects, so its setup, error model and one-shot cells build a new input
  before every call. The other tools keep nothing and reuse one input.
- A call slower than 30 s is sampled once.
- Peak memory is the resident peak of the process around a cell, on Linux only. Elsewhere it is
  not measured.
- `--threads 1,4` also times four threads. Each thread count is a run of its own, and Stim and
  PyMatching use one thread whatever it says.

## The win table

`wins.py` holds sdim against each tool, cell by cell. A row is won when sdim's median is at least
3 percent faster in both orders. Every other row is listed, and so is every sdim cell with no
time. sdim's default output is held against the other tool's fastest form. Peak memory has rows of
its own, from mode `first` only, where a process has run nothing else.

## The speed check

`speedcheck.py` times a few cells of sdim and of Stim (PyMatching for decoding) on the same
machine and compares the ratios with `speed_baseline.json`, so a slow machine does not fail it.
A cell is slow at 1.3 times its baseline ratio in both orders, and again when it is timed a
second time. A job of `canary.yml` runs it, and nothing waits for it. A planted slowdown of
1.5 times in the frame sampler turned both frame cells slow and no other.

The baseline was written on a Xeon, with sdim held to AVX2. Ratios shift with the CPU, so write
it again from a run on CI's runners (`--update`) before the check blocks anything.

## Adding a tool

Add one file, `tools/<name>.py`, as `api.py` describes. Nothing else changes.
