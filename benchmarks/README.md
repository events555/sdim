# Benchmarks

`bench_sampling.py` measures the time and peak memory of sdim's detector error model (DEM) build,
DEM sampler, tableau simulator and frame simulator, and of shepherd's decoders, on surface-code
memory circuits. It runs two sweeps and fits the exponent of each row against the swept variable:

| Sweep | Points |
|---|---|
| distance | q = 3, L = 5, 7, 11, 15, 21, 31 |
| dimension | L = 5, q = 3, 5, 17, 257, 65537, 1000003, 2147483629 |

The plan for this repository asks every change to work at asymptotically large q and code distance.
These sweeps show where each step stands, and later tasks add their rows here.

## Running

Run it from the repository root, with sdim and shepherd installed:

    pip install -e . && pip install -e "./shepherd[mwpm]"
    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --sweeps distance --distances 5 7 11 --rows dem_sampler frame

On a 4-core machine with 15 GB of memory the default run takes about 7 minutes and `--quick` about
45 s. Progress lines go to stderr and the tables to stdout, so
`python benchmarks/bench_sampling.py > tables.txt` keeps only the tables. `--json PATH` also writes
every cell, with its status, value, shots, seconds and peak memory, to a JSON file.

| Option | Default | Effect |
|---|---|---|
| `--sweeps NAME ...` | `distance dimension` | Sweeps to run. With `--pairs` and no `--sweeps`, none. |
| `--distances L ...` | `5 7 11 15 21 31`, with `--quick` `5 7 11` | Code sizes of the distance sweep. |
| `--distance-q Q` | 3 | Dimension of the distance sweep. |
| `--dimensions Q ...` | `3 5 17 257 65537 1000003 2147483629` | Dimensions of the dimension sweep. |
| `--dimension-L L` | 5 | Code size of the dimension sweep. |
| `--pairs Q,L ...` | none | Also print a table of these points, without a fit, such as `--pairs 3,7 3,11 5,11`. |
| `--quick` | off | Distances 5, 7 and 11, timed calls of 0.05 s, a 64 MB budget and 5 s per stage. |
| `--target SECONDS` | 0.5 | Time that one timed call should take. |
| `--repeats N` | 3 | Most timed calls per value. The table shows the fastest. |
| `--max-shots N` | 100,000 | Most shots per timed call. |
| `--budget MB` | 256 | Most output per timed call. |
| `--time-limit SECONDS` | 60 | Time a stage may take before it is stopped. |
| `--memory-limit GB` | half the physical memory, at most 8 | Address-space cap of each point's process. 0 sets none. |
| `--threads N` | numba's default | numba threads, which the DEM build and the DEM sampler use. |
| `--rows KEY ...` | all rows | Measure only these rows. |
| `--list-rows` | | Print the row keys and exit. |
| `--json PATH` | none | Also write the results to this JSON file. |

The options after `--quick` override its values.

## How a point is measured

Each (q, L) point runs in a new Python process, which the script starts with a hidden `--point`
option. The process caps its address space with `RLIMIT_AS` at `--memory-limit`, so a step that
would use more memory raises MemoryError instead of exhausting the machine. It then runs the rows in
order. Each row is a stage, as follows:

1. The process tells the parent that the stage starts.
2. The objects that exist so far (imports, the circuit, the DEM) move to the permanent garbage
   collector generation with `gc.freeze()`, and the peak RSS is reset through
   `/proc/self/clear_refs`.
3. The stage builds what it needs that earlier stages did not, warms up, and times its calls. A
   garbage collection runs before each timed call, outside the timing. The process tells the
   parent when it starts and finishes building a value that rows share, such as the circuit, the
   DEM or `dem.to_lines()`.
4. The process writes the cell to the parent: the value or the failure, the shots of each timed
   call, the stage's seconds and its peak RSS (`VmHWM`).

The parent enforces the time limit. When a stage runs past `--time-limit`, the parent reads the
process's peak RSS from /proc and kills the process. The stage gets the cell `timeout`, and the
shared values it was building are recorded as failed. The rows after it run in a new process that
gets this record, so a row that needs one of those values is `blocked` at once and does not repeat
the slow step. A process that ends on its own inside a stage is handled the same way, with the cell
`crashed`. Killing the process also stops a numba kernel, which nothing inside the process can stop
cleanly. An exception raised in the process while sdim's `dem.to_lines()` kernel runs at
q = 65537, by a signal handler or from another thread, crashes the process with a segmentation
fault (exit status 139). A Ctrl-C there does the same.

Rows that measure a cost per shot size their shot count per cell. The first call, with 8 shots,
is a warm-up. The count then grows until one call takes `--target` seconds, or until it reaches
`--max-shots` or the shots whose output fits `--budget`. The last of these calls has the final count
and is discarded as the full-size warm-up. Then up to `--repeats` timed calls run, and the value is
the fastest. They stop once they have taken repeats times target seconds, after at least two, and a
call that alone takes that long runs once. The "shots per timed call" table shows the count of each
cell.

A cell shows the value, or one of these:

| Cell | Meaning |
|---|---|
| `timeout` | The stage ran past `--time-limit`, and the parent stopped its process. |
| `MemoryError` | The stage ran out of memory under the address-space cap. |
| `refused` | The stage raised ValueError or NotImplementedError, as sdim does for an unsupported case. |
| `blocked` | The stage needs a value whose stage failed earlier in the same point, so it did not run. |
| `n/a` | The row has nothing to measure in this run, such as pymatching not installed. |
| `error` | The stage raised another exception. Its traceback goes to stderr. |
| `crashed` | The point's process ended on its own during this stage. |
| `not run` | The point's process failed to start or ended between stages, before this one. |

Every cell that is not a value has a note under its sweep's tables. The run exits with status 0
once the tables are printed.

The exponent column is the least-squares slope of log(value) against log(L) or log(q) over the
cells with a value. When some cells have none, it shows how many it used, such as `3.14 (4/6)`.

## Rows

| Key | Row | Unit | What it measures |
|---|---|---|---|
| `circuit` | circuit construction (shepherd) | s | One call of `surface_code(L, q)`, `LogicalErrorRate(q, rounds="d").build` and `NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply`. |
| `operations` | circuit operations | count | `len(circuit.operations)`. |
| `dem_build_first` | DEM build, first call in the process | s | The first `DetectorErrorModel.from_circuit(circuit)` of the point's process. It includes loading sdim's numba kernels from numba's cache, or compiling them when the cache is empty, as on the first run after an install. |
| `detectors` | detectors | count | `dem.num_detectors`. |
| `mechanisms` | DEM mechanisms | count | `len(dem.mechanisms)`. |
| `dem_build_warm` | DEM build, warm | s | `DetectorErrorModel.from_circuit(circuit)` after the first call. |
| `dem_sampler` | DEM sampler, compile_sampler (int64) | us/shot | `sampler.sample(shots)` for `sampler = dem.compile_sampler(seed=1)`. The output is int64, 8 bytes per detector and observable per shot, which the budget caps. |
| `tableau_shot` | tableau shot, simulate(shots=1) | s | `Program(circuit).simulate(shots=1)`, one shot on the tableau. The frame simulator runs the same tableau pass, without noise, as its reference shot. A call on the L = 3 circuit warms it up. |
| `frame` | frame simulator, simulate(shots), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).simulate(shots=n + 1, raw_detector_output=True)`, which runs one reference shot and n frame shots. Calls with n / 5 and n frame shots are timed, and the cost is their time difference over their shot difference. The shot count grows until the frame shots of a call take the target time and as long as the call's fixed cost. The budget caps it at about 150 bytes per measurement record per shot. When the frame shots that fit the budget cost too little next to the fixed cost, the cell is `n/a`. A failed `tableau_shot` blocks this row. |
| `to_lines` | dem.to_lines() | s | One call of `dem.to_lines()`, which expands every mechanism into its lines. Every shepherd decoder calls it when it compiles. |
| `union_find` | union-find decoder | us/shot | `decode_shots(detectors[:shots])` for `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`, on detector samples of `dem.sample(n, seed=1)` with n set by the budget. Compiling is outside the timing. A failed `to_lines` blocks this row. |
| `pymatching` | pymatching decoder | us/shot | The same for `MatchingDecoder()` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, with its default settings. |

The tableau simulator, the frame simulator and both decoders run on one thread. The DEM build
spreads its unit-fault pass over the numba threads when the circuit has at least 2,048 unit faults,
and the DEM sampler spreads large jobs over them.

## Measured scaling

RESULTS_PLACEHOLDER

## Adding a row

A row is one function that takes a `Case` and returns a number or a `Measured(value, shots)`,
registered with the `@row` decorator. The tables print the rows in the order the script defines
them, so put the function where its line belongs. No other row changes. For example, a row for the
uncompiled `DetectorErrorModel.sample`:

```python
@row("dem_sample", "DEM sampler, DetectorErrorModel.sample", "us/shot")
def dem_sample(case: Case) -> Measured:
    width = case.dem.num_detectors + case.dem.num_observables
    cap = shots_in_budget(case.settings, 8 * width)
    return time_per_shot(lambda shots: case.dem.sample(shots, seed=1), cap, case.settings)
```

The rules are as follows:

1. The key is the name for `--rows` and must be new. The label is the text in the tables. The unit
   is `"count"`, `"s"` or `"us/shot"`, which `format_value` formats for reading. Any other unit
   prints four significant digits. Report a cost, not a rate, so that the exponent is the cost's.
2. Import sdim, shepherd and numba inside the function. The parent process imports none of them.
3. Read the circuit, the DEM and the decoder samples from `case.circuit`, `case.dem` and
   `case.decoder_detectors`. A value that several rows need goes through
   `case.shared(name, build)`. A failure to build it is kept, and later rows that need it are
   `blocked` at once instead of failing again.
4. A row whose work repeats a step that may fail, as every decoder repeats `dem.to_lines()`, calls
   `case.check(name)` first.
5. For a cost per shot, size the shots with `shots_in_budget(case.settings, bytes_per_shot)` and
   time with `time_per_shot(run, cap, case.settings)`. It warms up and discards one full-size call.
   For a cost per call, warm up once and time with `best_time(call, case.settings)`.
6. Raise `Skip("reason")` when there is nothing to measure in this setup, for example when an
   optional package is missing.
7. A decoder row is two lines: `return decoder_cost(case, SomeDecoder(...))`.

`shepherd/tests/test_benchmarks.py` runs the script on small points of both sweeps and checks every
registered row, so a new row needs no new test there.
