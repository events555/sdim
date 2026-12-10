# Benchmarks

`bench_sampling.py` measures the time and peak memory of sdim's detector error model (DEM) build,
DEM sampler, tableau simulator and frame simulator, and of shepherd's decoders, on surface-code
memory circuits. It runs two sweeps and fits the exponent of each row against the swept variable:

| Sweep | Points |
|---|---|
| distance | q = 3, L = 5, 7, 11, 15, 21, 31 |
| dimension | L = 5, q = 3, 5, 17, 257, 65537, 1000003, 2147483629 |

Every step should cost nothing in q and grow near-linearly with the circuit. These sweeps show
where each step stands.

## Which decoder at large q

The decoder rows time `compile_decoder_for_dem` and `decode_shots`. They do not measure how well a
decoder corrects, so a fast row does not make a good decoder.

Union-find is the decoder for large q. Its time per shot does not grow with q, and at L = 5 and
q = 65537 to 2147483629 it leaves under 10 logical errors in 40,000 shots at p = 0.003, where not
decoding leaves about 6,000. The binarized "pymatching" decoder also compiles and decodes at every
q, but at large q it is worse than not decoding from distance 7 on: 0.29 to 0.30 logical error rate
at distance 7 against 0.25 to 0.275 without decoding, and 0.69 to 0.77 at distance 11 against 0.49
to 0.54. The docstrings of `shepherd/src/shepherd/decoders/union_find.py` and
`pymatching_binarized_qudit_syndromes.py` hold these measurements. "pymatching_keppens" has one
matching node per detector and non-zero value, so its graph grows with q, and its caps refuse it
with a ValueError that names the decoders to use instead. In the dimension sweep it is `refused`
from q = 257 on.

## Running

Run it from the repository root, with sdim and shepherd installed:

    pip install -e . && pip install -e "./shepherd[mwpm]"
    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --sweeps distance --distances 5 7 11 --rows dem_sampler frame
    python benchmarks/bench_sampling.py --sweeps distance --above-threshold --rows union_find_above

On a 4-core machine with 15 GB of memory the default run takes about 5 minutes and `--quick` about
40 s. The first run after an install also compiles sdim's and shepherd's numba kernels into
numba's cache, and a stage that compiles can run past the 5 s stage limit of `--quick`. Run once
without `--quick` first, or give `--time-limit 300`. Progress lines go to stderr and the tables to stdout, so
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
| `--above-threshold [P]` | off | Also run the above-threshold rows, which decode the circuit at noise P, 0.05 when P is left out. |
| `--rows KEY ...` | the default rows | Measure only these rows. They may include rows that an option adds. |
| `--list-rows` | | Print the row keys and exit. Rows that an option adds name it. |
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
| `dem_sampler_auto` | DEM sampler, compile_sampler (dtype="auto") | us/shot | The same with `dem.compile_sampler(seed=1, dtype="auto")`, which stores each value in the narrowest of uint8, uint16 and uint32 that holds d - 1, so the budget holds more shots. |
| `tableau_shot` | tableau shot, simulate(shots=1) | s | `Program(circuit).simulate(shots=1)`, one shot on the tableau. The frame simulator runs the same tableau pass, without noise, as its reference shot. A call on the L = 3 circuit warms it up. |
| `frame` | frame simulator, simulate(shots), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).simulate(shots=n + 1, raw_detector_output=True)`, which runs one reference shot and n frame shots. Calls with n / 5 and n frame shots are timed, and the cost is their time difference over their shot difference. The shot count grows until the frame shots of a call take the target time and as long as the call's fixed cost. The budget caps it at about 150 bytes per measurement record per shot. When the frame shots that fit the budget cost too little next to the fixed cost, the cell is `n/a`. A failed `tableau_shot` blocks this row. |
| `to_lines` | dem.to_lines() | s | One call of `dem.to_lines()`, which expands every mechanism into its lines. The decoders compile from it where their `edges` setting resolves to "lines". |
| `to_generator_lines` | dem.to_generator_lines() | s | One call of `dem.to_generator_lines()`, one line per basis vector of each mechanism. The decoders compile from it where their `edges` setting resolves to "generators". |
| `union_find_compile` | union-find compile, compile_decoder_for_dem | s | `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`, the fastest of up to `--repeats` calls after a warm-up call on the L = 3 DEM. It includes the decoder's call of `dem.to_lines()` or `dem.to_generator_lines()`. The `union_find` row decodes with the decoder this row compiled. |
| `union_find` | union-find decoder | us/shot | `decode_shots(detectors[:shots])` for that compiled decoder, on detector samples of `dem.sample(n, seed=1)` with n set by the budget. Compiling is outside the timing. The decoder's default `edges="auto"` resolves to "lines" while no mechanism expands to more than 8 lines, which holds at q = 3 and 5 here, and to "generators" from q = 17 up. A failed `to_lines` or `to_generator_lines` row blocks the decoder that compiles from it. |
| `union_find_lines` | union-find decoder, edges="lines" | us/shot | The same for `QuditUnionFindDecoder(edges="lines")`, which compiles from `dem.to_lines()` at every q, so it is `blocked` where the `to_lines` row fails. Where the `union_find` row's default `edges` resolves to "lines" as well, this row repeats that row's value instead of measuring it again. |
| `union_find_above` | union-find decoder, above threshold | us/shot | Only with `--above-threshold`. The `union_find` measurement on the same circuit at p = 0.05 (or the P given), well above the threshold. There one cluster spans most of the model and goes through the decoder's sparse elimination. Building that circuit, its DEM and its samples is outside the timing. |
| `union_find_above_fill` | union-find sparse fill, above threshold | MB | Only with `--above-threshold`. The live bytes of the largest sparse elimination over the first 8 shots of those samples, from `last_sparse_fill`: 28 per node of the row-operation matrix E and 8 per entry of the reduced form R. The arrays that hold them can be up to twice that. `n/a` when no cluster of the 8 shots took the sparse path. |
| `pymatching_compile` | pymatching compile, compile_decoder_for_dem | s | `MatchingDecoder().compile_decoder_for_dem(dem)` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, timed like `union_find_compile`. |
| `pymatching` | pymatching decoder | us/shot | `decode_shots` for that compiled decoder, with its default settings, timed like `union_find`. |
| `pymatching_keppens` | pymatching_keppens decoder | us/shot | `decode_shots` for `KeppensMatchingDecoder().compile_decoder_for_dem(dem)`. Its caps refuse a graph above 2**20 nodes or 2**21 (line, power) pairs before it calls `dem.to_lines()`, so this row compiles before it checks the `to_lines` row, and a refusal reads `refused` and not `blocked`. |

The tableau simulator, the frame simulator and the decoders run on one thread. The DEM build
spreads its unit-fault pass over the numba threads when the circuit has at least 2,048 unit faults,
and the DEM sampler spreads large jobs over them.

## Measured scaling

The default run below ran at commit 10096f1, merged with `test`, on a 4-core Linux container with
15 GB of memory and Python 3.13. It took 287 s. These are its value tables. The run also prints
the peak RSS and the shots of each cell.

Distance sweep, q = 3:

```
row                                          unit         L=5      L=7    L=11    L=15     L=21     L=31  exponent in L
-------------------------------------------  -------  -------  -------  ------  ------  -------  -------  -------------
circuit construction (shepherd)              s        0.00942   0.0112  0.0315  0.0601    0.161    0.512           2.24
circuit operations                           count      1,748    5,078  20,738  53,838  150,468  491,198           3.09
DEM build, first call in the process         s          0.129    0.148   0.217   0.275    0.631     1.84           1.40
detectors                                    count        120      336   1,320   3,360    9,240   29,760           3.02
DEM mechanisms                               count        706    2,066   8,482  22,066   61,762  201,842           3.10
DEM build, warm                              s        0.00738   0.0189  0.0743   0.185    0.423     1.84           2.97
DEM sampler, compile_sampler (int64)         us/shot    0.160    0.353    1.76    4.26     16.2     76.0           3.39
DEM sampler, compile_sampler (dtype="auto")  us/shot   0.0531    0.214   0.622    1.49     6.13     24.1           3.25
tableau shot, simulate(shots=1)              s        0.00366  0.00940   0.142   0.901     7.18  timeout     5.43 (5/6)
frame simulator, simulate(shots), marginal   us/shot     57.1      165     776     646      n/a  blocked     2.40 (4/6)
dem.to_lines()                               s        0.00884   0.0167  0.0391   0.107    0.308     1.43           2.75
dem.to_generator_lines()                     s        0.00494   0.0148  0.0720   0.174    0.473     1.69           3.18
union-find decoder                           us/shot     6.98     21.3    96.0     292      953     3387           3.41
pymatching decoder                           us/shot     33.8     91.1     412    1720     6411    27268           3.74
```

Dimension sweep, L = 5:

```
row                                          unit         q=3      q=5     q=17    q=257      q=65537  q=1000003  q=2147483629  exponent in q
-------------------------------------------  -------  -------  -------  -------  -------  -----------  ---------  ------------  -------------
circuit construction (shepherd)              s         0.0108  0.00836  0.00894  0.00877       0.0113    0.00879        0.0122           0.01
circuit operations                           count      1,748    1,748    1,748    1,748        1,748      1,748         1,748           0.00
DEM build, first call in the process         s          0.141    0.124    0.135    0.126        0.119      0.128         0.130          -0.00
detectors                                    count        120      120      120      120          120        120           120           0.00
DEM mechanisms                               count        706      706      706      706          706        706           706           0.00
DEM build, warm                              s        0.00689  0.00679  0.00729  0.00697      0.00621    0.00707       0.00739           0.00
DEM sampler, compile_sampler (int64)         us/shot    0.173    0.151    0.166    0.171        0.138      0.165         0.192           0.00
DEM sampler, compile_sampler (dtype="auto")  us/shot   0.0539   0.0535   0.0568   0.0585        0.127      0.138         0.145           0.06
tableau shot, simulate(shots=1)              s        0.00365  0.00378  0.00371  0.00368      0.00300    0.00373       0.00387          -0.00
frame simulator, simulate(shots), marginal   us/shot     51.4     55.9     58.4     57.1         58.9       59.0          57.2           0.00
dem.to_lines()                               s        0.00825   0.0106   0.0173    0.175  MemoryError    refused       refused     0.69 (4/7)
dem.to_generator_lines()                     s        0.00388  0.00482  0.00490  0.00642      0.00576    0.00520       0.00559           0.01
union-find decoder                           us/shot     5.64     15.9     3.88     5.63         4.32       4.14          4.27          -0.03
pymatching decoder                           us/shot     33.1     39.6     53.7     45.1         62.2       61.6          68.0           0.03
```

The peak RSS of every stage stayed at or below 1.3 GB, except `dem.to_lines()` at q = 65537. That
stage grew to the 7.9 GB address-space cap, peaked at 6.3 GB of RSS and ended in MemoryError.

Next to the improvement plan's baselines for the same circuits:

| Step | Plan | This run |
|---|---|---|
| DEM sampler, int64 | 0.67 us/shot at L = 7, 17 at L = 21 | 0.353 at L = 7, 16.2 at L = 21 |
| DEM sampler, narrow dtype | 2.2x to 3.9x faster than int64 | 1.6x to 3.2x over the distance sweep. 3x at q up to 257 (uint8), 1.1x to 1.3x from q = 65537 (uint32) |
| frame simulator | 165 us/shot at L = 7 | 165 at L = 7 |
| tableau shot | 0.6 s at L = 15, 5.2 s at L = 21, about L^6.5 | 0.90 s at L = 15, 7.2 s at L = 21, exponent 5.4 over L = 5 to 21, over 60 s at L = 31 |
| circuit construction | 1.3 s at L = 21 | 0.16 s at L = 21, 0.51 s at L = 31, after task 1.5 |
| union-find decoder | 1.0 ms/shot at L = 7, 35 ms at L = 21, over 60 s per batch at q = 257 | 21 us at L = 7, 0.95 ms at L = 21, 5.6 us at q = 257, with the numba kernel and generator edges from `test` |
| pymatching decoder | 5.7 ms/shot at L = 21 | 6.4 ms at L = 21, flat in q with generator edges |

The frame simulator row is noisy from L = 15 up. There the frame shots that fit the 256 MB budget
add little time to a call next to its fixed cost, the reference tableau shot. In this run L = 15
reads 646 us/shot, below the 776 of L = 11, and L = 21 is `n/a`. Task 1.1's array output lifts
the memory limit on the shots, and task 1.4 works on the reference shot.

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
4. A row whose work repeats a step that may fail calls `case.check(name)` first. A decoder row, for
   example, checks the `dem.to_lines()` or `dem.to_generator_lines()` that its decoder compiles from.
5. For a cost per shot, size the shots with `shots_in_budget(case.settings, bytes_per_shot)` and
   time with `time_per_shot(run, cap, case.settings)`. It warms up and discards one full-size call.
   For a cost per call, warm up once and time with `best_time(call, case.settings)`.
6. Raise `Skip("reason")` when there is nothing to measure in this setup, for example when an
   optional package is missing.
7. A decoder row is two lines: `return decode_cost(case, "label", SomeDecoder(...))`. It compiles
   the decoder outside the timing through `compiled_decoder`, which shares the compiled decoder
   under the label and the settings as they resolve for the DEM. A compile row returns
   `compiled_decoder(case, "label", SomeDecoder(...))[1]`, the seconds of the fastest compile,
   and the decode row then reuses that decoder.
8. A row too slow for the default run takes `option="--name"` in `@row`, and `parse_args` and
   `main` add that option. Such a row runs only with the option or when `--rows` names it.

`shepherd/tests/test_benchmarks.py` runs the script on small points of both sweeps and checks every
registered row, so a new row needs no new test there.
