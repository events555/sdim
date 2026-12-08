# Benchmarks

`bench_sampling.py` times sdim's detector error model (DEM) build, the DEM sampler and the frame
simulator, and shepherd's decoders, on surface-code memory circuits. It prints one table with a row
per measurement and a column per (q, L) pair.

## Running

Run it from the repository root, with sdim and shepherd installed:

    pip install -e . && pip install -e "./shepherd[mwpm]"
    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --pairs 3,7 --threads 1 --rows dem_sampler frame

On a 4-core machine the default run takes about 90 s and `--quick` about 20 s. Progress lines go to
stderr and the table to stdout, so `python benchmarks/bench_sampling.py > table.txt` keeps only the
table.

| Option | Default | Effect |
|---|---|---|
| `--pairs Q,L ...` | `3,7 3,11 5,11` | The (q, L) pairs, one column each. |
| `--quick` | off | DEM sampler 20,000 shots, frame simulator 1,000, decoders 200, one timed call per value. |
| `--sampler-shots N` | 200,000 | Shots per timed DEM sampler call. |
| `--frame-shots N` | 5,000 | Frame shots of the larger timed frame simulator call. The smaller call has N / 5. |
| `--decoder-shots N` | 1,000 | Shots per timed decoder call. |
| `--repeats N` | 3 | Timed calls per value. The table shows the fastest. |
| `--threads N` | numba's default | numba threads, which the DEM build and the DEM sampler use. numba's default is `NUMBA_NUM_THREADS` or the core count. |
| `--rows KEY ...` | all rows | Measure only these rows. |
| `--list-rows` | | Print the row keys and exit. |

The shot and repeat options override the values of `--quick`. The DEM sampler returns int64 arrays,
so 200,000 shots take 540 MB at L = 7 and 2.1 GB at L = 11.

The header gives the versions of sdim, shepherd, numba, numpy and Python, the machine's core count,
the numba thread count, the circuit and the shot counts. A cell reads `n/a` when the row cannot be
measured in this run, and the reason is printed under the table. That happens when pymatching is not
installed, or when `--frame-shots` is too small to separate the frame simulator's marginal cost from
its fixed cost. A cell reads `error` when the row raised an exception. The traceback goes to stderr
and the script exits with status 1.

## Circuit

For each pair the script builds

```python
from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel

circuit = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(
    LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))
```

This is the Z-basis memory of the L x L surface code over Z_q with L rounds of syndrome extraction.
Every operation is noisy at rate 0.003, and each SUM gate is followed by two-qudit depolarizing noise.

## Rows

| Key | Row | What it measures |
|---|---|---|
| `detectors` | detectors | `dem.num_detectors`. |
| `mechanisms` | DEM mechanisms | `len(dem.mechanisms)`. |
| `dem_build_first` | DEM build, first call in a new process | Seconds of the first `DetectorErrorModel.from_circuit(circuit)` in a new Python process, after the imports and the circuit build. This includes loading sdim's numba kernels from numba's cache. When the cache is empty, as on the first run after an install, it includes compiling them, which takes several seconds. The child process uses the same thread count. |
| `dem_build_warm` | DEM build, warm | Seconds of `DetectorErrorModel.from_circuit(circuit)` after one warm-up call in the same process. |
| `dem_sampler` | DEM sampler (compile_sampler, int64) | Shots per second of `sampler.sample(N)`, with `sampler = dem.compile_sampler(seed=1)` and N = `--sampler-shots`. The sampler is compiled outside the timing and draws 1,024 shots before the timed calls. |
| `frame` | frame simulator, marginal (simulate) | One over the marginal cost per shot of `Program(circuit).simulate(shots=n + 1, raw_detector_output=True)`. The call is timed at n = N / 5 and n = N frame shots, N = `--frame-shots`, and the marginal cost is the time difference over the shot difference. The extra shot is the reference shot, which has no frame output. A 100-shot call runs first as warm-up. |
| `frame_fixed` | frame simulator, fixed cost per call | The time of the smaller call minus N / 5 times the marginal cost. It is the time spent building the `Program` and running the reference shot, which does not grow with the shots. |
| `union_find` | union-find decoder | Shots per second of `decode_shots(detectors)` for `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`. `detectors` holds `--decoder-shots` rows of `dem.sample(shots, seed=1)`. Compiling the decoder is outside the timing, and the decoder decodes the first 100 shots once before the timed calls. |
| `pymatching` | pymatching decoder | The same for `MatchingDecoder()` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, with its default settings. |

The frame simulator and both decoders run on one thread. The DEM build spreads its unit-fault pass
over the numba threads when the circuit has at least 2,048 unit faults, and the DEM sampler spreads
large jobs over them.

## Baselines

The improvement plan measured these on the q = 3, L = 7 circuit with 4 cores. The right column is
the default run below, on a 4-core Linux container with Python 3.13, on `test` at 865bebb.

| Row | Plan baseline | This script, q = 3, L = 7 |
|---|---|---|
| DEM sampler, int64 | 0.67 us/shot, about 2,000,000 shots/s with 4 threads | 2.78M shots/s (0.36 us/shot) |
| DEM sampler, uint8 | 2.2x to 3.9x faster than int64, same values | no row yet, it needs the `dtype=` argument |
| frame simulator, `simulate(raw_detector_output=True)` | 165 us/shot, 98% in `_combine_frame_run` | 7.02k shots/s (142 us/shot) |
| pymatching decoder | 12,700 shots/s | 13.2k shots/s |
| union-find decoder | 900 shots/s | 932 shots/s |

The plan timed the DEM sampler with one call after a 1,000-shot warm-up. On this machine the first
large call after the warm-up gives 1.6M to 2.2M shots/s and later calls give 2.6M to 3.0M, and the
script reports the fastest of three calls.

Full output of that run:

```
sdim sampling benchmark
sdim 1.4.0, shepherd 0.1.0, numba 0.68.1, numpy 2.5.3, Python 3.13.18, Linux x86_64
cores 4, numba threads 4
circuit: surface_code(L, q), NoiseModel.circuit_level(q, 0.003, two_qudit="N2"), LogicalErrorRate(q, rounds="d")
shots: DEM sampler 200000, frame simulator 1000 and 5000, decoders 1000. Each value is the best of 3 timed calls.

row                                     unit     q=3 L=7  q=3 L=11  q=5 L=11
--------------------------------------  -------  -------  --------  --------
detectors                               count        336     1,320     1,320
DEM mechanisms                          count      2,066     8,482     8,482
DEM build, first call in a new process  s          0.131     0.178     0.161
DEM build, warm                         s         0.0161    0.0618    0.0601
DEM sampler (compile_sampler, int64)    shots/s    2.78M      703k      912k
frame simulator, marginal (simulate)    shots/s    7.02k     1.91k     1.82k
frame simulator, fixed cost per call    s         0.0302     0.236     0.151
union-find decoder                      shots/s      932       218       101
pymatching decoder                      shots/s    13.2k     2.50k     1.74k
```

## Adding a row

A row is one function that takes a `Case` and returns a number, registered with the `@row`
decorator. The table prints the rows in the order the script defines them, so put the function
where its line belongs. No other row changes. For example, a row for the uncompiled
`DetectorErrorModel.sample`:

```python
@row("dem_sample", "DEM sampler (DetectorErrorModel.sample)", "shots/s")
def dem_sample(case: Case) -> float:
    shots = case.settings.sampler_shots
    case.dem.sample(1024, seed=1)  # warm-up
    return shots / best_time(lambda: case.dem.sample(shots, seed=1), case.settings.repeats)
```

The rules are as follows:

1. The key is the name for `--rows` and must be new. The label is the text in the table. The unit
   is `"count"`, `"s"` or `"shots/s"`, which `format_value` formats for reading. Any other unit
   prints four significant digits.
2. Import sdim, shepherd and numba inside the function. The script imports none of them at the top,
   so `--threads` can set `NUMBA_NUM_THREADS` before numba loads.
3. Read the circuit, the DEM and the decoder samples from `case.circuit`, `case.dem` and
   `case.decoder_detectors`. A value that several rows need, such as the two timings behind the two
   frame simulator rows, goes into a new `cached_property` of `Case`.
4. Run the measured call once before timing it, so numba's compile or cache load stays out of the
   result. Then time it with `best_time(call, case.settings.repeats)`.
5. Raise `Skip("reason")` when the row cannot run in this setup, for example when an optional
   package is missing. Any other exception marks the cell as `error`.
6. A decoder row is two lines: `return decoder_rate(case, SomeDecoder(...))`.
7. A row that needs its own shot count gets a new field in `Settings`, values in `FULL` and `QUICK`,
   an option in `parse_args`, and its name in `settings_from`.

`shepherd/tests/test_benchmarks.py` runs the script in quick mode with a few shots and checks every
registered row, so a new row needs no new test there. Add the row's measured value to the table
above when it has a baseline to compare against.
