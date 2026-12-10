# Benchmarks

`bench_sampling.py` measures the time and peak memory of sdim's detector error model (DEM) build,
DEM sampler, tableau simulator and frame simulator, and of shepherd's decoders, on surface-code
memory circuits. It runs two sweeps and fits the exponent of each row against the swept variable:

| Sweep | Points |
|---|---|
| distance | q = 3, L = 5, 7, 11, 15, 21, 31 |
| dimension | L = 5, q = 3, 5, 17, 257, 65537, 1000003, 2147483629 |

Every step of sdim and shepherd should work at asymptotically large q and code distance. These
sweeps show where each step stands, and new features add their rows here.

## Running

Run it from the repository root, with sdim and shepherd installed:

    pip install -e . && pip install -e "./shepherd[mwpm]"
    python benchmarks/bench_sampling.py
    python benchmarks/bench_sampling.py --quick
    python benchmarks/bench_sampling.py --sweeps distance --distances 5 7 11 --rows dem_sampler frame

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
| `dem_sampler_auto` | DEM sampler, compile_sampler (dtype="auto") | us/shot | The same with `dem.compile_sampler(seed=1, dtype="auto")`, which stores each value in the narrowest of uint8, uint16 and uint32 that holds d - 1, so the budget holds more shots. |
| `dem_sampler_fired` | DEM sampler with fired lists, sample(return_fired=True) (int64) | us/shot | `sampler.sample(shots, return_fired=True)`: the same rows, plus the list of the mechanisms that fired in each shot and the coefficients they drew, sorted by mechanism index within a shot. |
| `fired_per_shot` | fired mechanisms per shot | per shot | Mean length of a shot's fired list, on one batch of at most 1024 shots. |
| `fired_bytes` | fired lists, bytes per shot | bytes/shot | Bytes of the four int64 arrays of that batch's `FiredMechanisms`, per shot: 8 per shot, 16 per fired mechanism and 8 per drawn coefficient. |
| `fired_replay` | replay of fired lists, dem.apply_fired | us/shot | `dem.apply_fired(fired)` on that batch, per shot. Each call reads the model once, and that pass is spread over the batch's shots. |
| `table_mechanisms` | table DEM mechanisms (pauli_probs on every noise gate) | count | Table mechanisms of the DEM of the same circuit with every `N1` and `N2` gate replaced by a general Pauli channel (`pauli_probs`) of the same total probability: four listed Paulis on `N1` (three at q = 2) and six on `N2`, the same number of rows at every q. The circuit and its DEM are built once per point, outside the timed rows. |
| `table_compile` | table DEM, compile_sampler | s | `dem.compile_sampler(seed=1)` on that DEM: the check and packing of the mechanisms and of the two tables with their alias tables. |
| `table_sampler` | table DEM sampler, compile_sampler (int64) | us/shot | `sampler.sample(shots)` on that DEM. Each firing table mechanism draws one row from its alias table and adds that row's combination of the generators. |
| `table_sampler_auto` | table DEM sampler, compile_sampler (dtype="auto") | us/shot | The same in the narrowest dtype that holds d - 1. |
| `tableau_shot` | tableau shot, simulate(shots=1) | s | `Program(circuit).simulate(shots=1)`, one shot on the tableau. The frame simulator runs the same tableau pass, without noise, as its reference shot. A call on the L = 3 circuit warms it up. |
| `frame` | frame simulator, simulate(shots), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).simulate(shots=n + 1, raw_detector_output=True)`, which runs one reference shot and n frame shots. Calls with n / 5 and n frame shots are timed, and the cost is their time difference over their shot difference. The shot count grows until the frame shots of a call take the target time and as long as the call's fixed cost. The budget caps it at about 150 bytes per measurement record per shot. When the frame shots that fit the budget cost too little next to the fixed cost, the cell is `n/a`. A failed `tableau_shot` blocks this row. |
| `sample_detectors` | frame simulator, sample_detectors (dtype="auto"), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).sample_detectors(n, dtype="auto")`, which runs the reference shot and n frame shots and returns the detector and observable values as arrays. Timed as the frame row is, apart from the reference shot. The budget caps n at its output, one to four bytes per detector and observable per shot. A failed `tableau_shot` blocks this row. |
| `sample_measurements` | frame simulator, sample_measurements (dtype="auto"), marginal | us/shot | The same for `Program(circuit).sample_measurements(n, dtype="auto")`, which returns every M, M_X and RESET record of the n frame shots as one array. |
| `to_lines` | dem.to_lines() | s | One call of `dem.to_lines()`, which expands every mechanism into its lines. The decoders compile from it where their `edges` setting resolves to "lines". |
| `to_generator_lines` | dem.to_generator_lines() | s | One call of `dem.to_generator_lines()`, one line per basis vector of each mechanism. The decoders compile from it where their `edges` setting resolves to "generators". |
| `union_find` | union-find decoder | us/shot | `decode_shots(detectors[:shots])` for `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`, on detector samples of `dem.sample(n, seed=1)` with n set by the budget. Compiling is outside the timing. The decoder's default `edges="auto"` resolves to "lines" while no mechanism expands to more than 8 lines, which holds at q = 3 and 5 here, and to "generators" from q = 17 up. A failed `to_lines` or `to_generator_lines` row blocks the decoder that compiles from it. |
| `pymatching` | pymatching decoder | us/shot | The same for `MatchingDecoder()` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, with its default settings. |

The tableau simulator, the frame simulator and both decoders run on one thread. The DEM build
spreads its unit-fault pass over the numba threads when the circuit has at least 2,048 unit faults,
and the DEM sampler spreads large jobs over them.

## Measured scaling

The default run below ran at commit 10096f1, before the `sample_detectors` and `sample_measurements`
rows, on a 4-core Linux container with 15 GB of memory and Python 3.13. It took 287 s. These are its value tables. The run also prints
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

Next to earlier measurements of the same circuits, taken before the faster circuit construction,
the numba union-find kernel, generator edges and the narrow-dtype sampler:

| Step | Earlier | This run |
|---|---|---|
| DEM sampler, int64 | 0.67 us/shot at L = 7, 17 at L = 21 | 0.353 at L = 7, 16.2 at L = 21 |
| DEM sampler, narrow dtype | 2.2x to 3.9x faster than int64 | 1.6x to 3.2x over the distance sweep. 3x at q up to 257 (uint8), 1.1x to 1.3x from q = 65537 (uint32) |
| frame simulator | 165 us/shot at L = 7 | 165 at L = 7 |
| tableau shot | 0.6 s at L = 15, 5.2 s at L = 21, about L^6.5 | 0.90 s at L = 15, 7.2 s at L = 21, exponent 5.4 over L = 5 to 21, over 60 s at L = 31 |
| circuit construction | 1.3 s at L = 21 | 0.16 s at L = 21, 0.51 s at L = 31, with the faster circuit construction |
| union-find decoder | 1.0 ms/shot at L = 7, 35 ms at L = 21, over 60 s per batch at q = 257 | 21 us at L = 7, 0.95 ms at L = 21, 5.6 us at q = 257, with the numba kernel and generator edges |
| pymatching decoder | 5.7 ms/shot at L = 21 | 6.4 ms at L = 21, flat in q with generator edges |

The frame simulator row is noisy from L = 15 up. There the frame shots that fit the 256 MB budget
add little time to a call next to its fixed cost, the reference tableau shot. In this run L = 15
reads 646 us/shot, below the 776 of L = 11, and L = 21 is `n/a`. In `--quick`, whose budget is
64 MB, the frame row can read `n/a` already at L = 11. The array output of the frame simulator,
which the `sample_detectors` and `sample_measurements` rows time, keeps a few bytes per detector or
record instead of a Python object per record, so the budget holds far more shots. The reference
tableau shot stays the fixed cost of every call.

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
7. A decoder row is two lines: `return decoder_cost(case, SomeDecoder(...))`.

`shepherd/tests/test_benchmarks.py` runs the script on small points of both sweeps and checks every
registered row, so a new row needs no new test there.

## Clifford+T analysis

`bench_magic_analysis.py` times `sdim.magic.analyze` on an X-basis repetition memory of distance L
with L rounds and one layer of T gadgets (T, X, T_INV, X_INV and a diagonal Clifford on every data
qudit) after half of the rounds. A detector compares each ancilla record with the round before.
Each point runs in its own process, and the memory column is the growth of the peak resident
memory during the call. The time is split into `Program._build_ir`, an existing step that compiles
the detector expressions, and the new code: the backward sweep, the column basis and the
determinism test. "new" is the whole call without `_build_ir`.

    python benchmarks/bench_magic_analysis.py --distances 21 41 81 161 321 641 --d 3 2147483629

Measured on a 4-core machine with 15 GB of memory, at d = 3:

| L | gates | T gates | detectors and observables | gauge columns | total | `_build_ir` | new | sweep | column basis | determinism | memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 2,773 | 42 | 421 | 21 | 0.018 s | 0.013 s | 0.0050 s | 0.0006 s | 0.0004 s | 0.0002 s | 1.4 MiB |
| 41 | 10,333 | 82 | 1,641 | 41 | 0.061 s | 0.049 s | 0.012 s | 0.0019 s | 0.0011 s | 0.0003 s | 5.7 MiB |
| 81 | 39,853 | 162 | 6,481 | 81 | 0.25 s | 0.20 s | 0.054 s | 0.0092 s | 0.0035 s | 0.0004 s | 21 MiB |
| 161 | 156,493 | 322 | 25,761 | 161 | 0.99 s | 0.79 s | 0.20 s | 0.032 s | 0.012 s | 0.0009 s | 82 MiB |
| 321 | 620,173 | 642 | 102,721 | 321 | 3.9 s | 3.2 s | 0.71 s | 0.11 s | 0.044 s | 0.0029 s | 322 MiB |
| 641 | 2,469,133 | 1,282 | 410,241 | 641 | 16.1 s | 13.4 s | 2.7 s | 0.44 s | 0.17 s | 0.011 s | 1273 MiB |
| exponent against gates | | | | | 1.01 | 1.02 | 0.94 | 0.97 | 0.88 | 0.57 | 1.00 |

At d = 2147483629 the same sweep gives 15.8 s in total at L = 641 (`_build_ir` 12.6 s, new 3.1 s,
sweep 0.53 s, column basis 0.37 s, determinism 0.006 s, 1293 MiB), with exponents 0.99 for the
total, 0.95 for the new code, 0.99 for the sweep and 1.00 for the memory. Over the last three
points the exponents of the new code are 0.96 at d = 3 and 1.04 at d = 2147483629.

With detectors that read a single round (`--single-round`), the sweep costs the (detector, gate)
pairs that meet, about L**3 for a memory, as the DEM build of `sdim.dem` does on such detectors.
At d = 3 the sweep then takes 1.12 s at L = 321 instead of 0.11 s, with an exponent of 1.34
against the gate count, and the memory stays linear (314 MiB).

A surface code memory with a layer of T gates about an X axis was measured in review with the
same code, up to L = 51 and 1.2 million gates, at d = 3 and d = 2147483629: exponent 1.01 for
`analyze`, 1.00 to 1.01 for the sweep and 1.00 for the memory, with gauge rows of at most one
entry. That family is not in the script.
