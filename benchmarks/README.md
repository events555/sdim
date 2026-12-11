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

`compare/` runs the same memory circuits through sdim, stim, xtim and QuickQudits, checks that
they agree statistically and times each step under the same rules. The results are in
[`COMPARISON.md`](COMPARISON.md), and the harness is described in
[`compare/README.md`](compare/README.md).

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

On a 4-core machine with 15 GB of memory the default run takes about 7 minutes and `--quick` about
a minute. `--above-threshold` adds about 2 minutes. The first run after an install also compiles sdim's and shepherd's numba kernels into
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
| `--rows KEY ...` | the default rows | Measure only these rows. They may include rows that an option adds. A row that needs the value of another row brings that row in too (`union_find_lines` brings `to_lines`). |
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
| `dem_sampler_postselect` | DEM sampler, every detector post-selected (dtype="auto") | us/shot | `sampler.sample(shots, postselect=mask)` with every detector in the mask, per attempted shot, for the sampler of `dem_sampler_auto`. A shot is dropped at its first non-zero detector and the kept rows move up in place, so the row costs at most one more read of the plain rows. |
| `dem_sparse` | DEM sampler, sample_sparse (dtype="auto") | us/shot | `sampler.sample_sparse(shots)`: the same shots as `dem_sampler_auto`, with each shot's non-zero detectors in CSR form. A shot costs its fired mechanisms and a sort of the detectors they touched, not the number of detectors. Both rows draw the same random numbers, so `dem_sampler_auto` (dense uint8 at q = 3) is faster when speed alone matters. The sparse form is for memory, which follows the non-zero count, and for decoders that take sparse syndromes. |
| `dem_sparse_postselect` | DEM sampler, sample_sparse, every detector post-selected (dtype="auto") | us/shot | `sampler.sample_sparse(shots, postselect=mask)` with every detector in the mask, per attempted shot. A shot is dropped at its first listed detector. |
| `dense_bytes` | DEM sampler output, dense int64, bytes per shot | bytes/shot | 8 bytes per detector and observable. |
| `dense_auto_bytes` | DEM sampler output, dense dtype="auto", bytes per shot | bytes/shot | One entry of the narrowest dtype that holds d - 1 per detector and observable. |
| `sparse_bytes` | DEM sampler output, sample_sparse (dtype="auto"), bytes per shot | bytes/shot | The CSR arrays and the dense observables of 1024 shots, per shot: 8 bytes per shot plus 8 bytes and one value per non-zero detector. |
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
| `union_find_compile` | union-find compile, compile_decoder_for_dem | s | `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`, the fastest of up to `--repeats` calls after a warm-up call on the L = 3 DEM. It includes the decoder's call of `dem.to_lines()` or `dem.to_generator_lines()`. The `union_find` row decodes with the decoder this row compiled. |
| `union_find` | union-find decoder | us/shot | `decode_shots(detectors[:shots])` for that compiled decoder, on detector samples of `dem.sample(n, seed=1)` with n set by the budget. Compiling is outside the timing. The decoder's default `edges="auto"` resolves to "generators" at every q. A failed `to_lines` or `to_generator_lines` row blocks the decoder that compiles from it. |
| `union_find_lines` | union-find decoder, edges="lines" | us/shot | The same for `QuditUnionFindDecoder(edges="lines")`, which compiles from `dem.to_lines()` at every q, so it is `blocked` where the `to_lines` row fails. A run with this row always runs the `to_lines` row before it, also when `--rows` leaves `to_lines` out. |
| `union_find_above` | union-find decoder, above threshold | us/shot | Only with `--above-threshold`. The `union_find` measurement on the same circuit at p = 0.05 (or the P given), well above the threshold. There one cluster spans most of the model and goes through the decoder's sparse elimination. Building that circuit, its DEM and its samples is outside the timing. |
| `union_find_above_fill` | union-find sparse fill, above threshold | MB | Only with `--above-threshold`. The live bytes of the largest sparse elimination over the first 8 shots of those samples, from `last_sparse_fill`: 28 per node of the row-operation matrix E and 8 per entry of the reduced form R. The arrays that hold them can be up to twice that. `n/a` when no cluster of the 8 shots took the sparse path. |
| `pymatching_compile` | pymatching compile, compile_decoder_for_dem | s | `MatchingDecoder().compile_decoder_for_dem(dem)` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, timed like `union_find_compile`. |
| `pymatching` | pymatching decoder | us/shot | `decode_shots` for that compiled decoder, with its default settings, timed like `union_find`. |
| `pymatching_keppens` | pymatching_keppens decoder | us/shot | `decode_shots` for `KeppensMatchingDecoder().compile_decoder_for_dem(dem)`. Its caps refuse a graph above 2**20 nodes or 2**21 (line, power) pairs before it calls `dem.to_lines()`, so this row compiles before it checks the `to_lines` row, and a refusal reads `refused` and not `blocked`. |

The tableau simulator, the frame simulator and the decoders run on one thread. The DEM build
spreads its unit-fault pass over the numba threads when the circuit has at least 2,048 unit faults,
and the DEM sampler spreads large jobs over them.

## Measured scaling

The default run below ran at commit ef47bf8 on a 4-core Linux container with 15 GB of memory and
Python 3.13. It took 440 s. These are its value tables. The run also prints the peak RSS and the
shots of each cell.

Distance sweep, q = 3:

```
row                                                            unit         L=5     L=7    L=11    L=15     L=21     L=31  exponent in L
-------------------------------------------------------------  -------  -------  ------  ------  ------  -------  -------  -------------
circuit construction (shepherd)                                s        0.00918  0.0153  0.0352  0.0718    0.203    0.711           2.37
circuit operations                                             count      1,748   5,078  20,738  53,838  150,468  491,198           3.09
DEM build, first call in the process                           s          0.154   0.149   0.218   0.382    0.717     2.16           1.44
detectors                                                      count        120     336   1,320   3,360    9,240   29,760           3.02
DEM mechanisms                                                 count        706   2,066   8,482  22,066   61,762  201,842           3.10
DEM build, warm                                                s        0.00708  0.0228  0.0730   0.180    0.528     1.91           3.01
DEM sampler, compile_sampler (int64)                           us/shot    0.216   0.466    1.88    5.84     20.9      103           3.40
DEM sampler, compile_sampler (dtype="auto")                    us/shot   0.0690   0.260   0.621    1.66     7.54     33.2           3.28
tableau shot, simulate(shots=1)                                s        0.00415  0.0129   0.151   0.843     9.13  timeout     5.38 (5/6)
frame simulator, simulate(shots), marginal                     us/shot     60.2     157     909    2967      n/a  blocked     3.59 (4/6)
frame simulator, sample_detectors (dtype="auto"), marginal     us/shot    0.806    2.61    13.0    35.4      n/a  blocked     3.46 (4/6)
frame simulator, sample_measurements (dtype="auto"), marginal  us/shot    0.986    3.26    14.3    50.1      n/a  blocked     3.53 (4/6)
dem.to_lines()                                                 s         0.0113  0.0234  0.0501   0.142    0.365     1.29           2.58
dem.to_generator_lines()                                       s        0.00765  0.0157  0.0652   0.176    0.501     1.61           3.00
union-find compile, compile_decoder_for_dem                    s        0.00577  0.0170  0.0811   0.237    0.732     2.40           3.34
union-find decoder                                             us/shot     6.78    20.4    90.3     291      946     3610           3.46
union-find decoder, edges="lines"                              us/shot     6.78    20.4    90.3     291      946     3610           3.46
pymatching compile, compile_decoder_for_dem                    s         0.0123  0.0210   0.119   0.364     1.04     4.09           3.29
pymatching decoder                                             us/shot     9.75    30.7     236    1020     4223    25451           4.37
pymatching_keppens decoder                                     us/shot     5.43    22.5     192     839     3512    19439           4.52
```

Dimension sweep, L = 5:

```
row                                                            unit         q=3      q=5     q=17    q=257      q=65537  q=1000003  q=2147483629  exponent in q
-------------------------------------------------------------  -------  -------  -------  -------  -------  -----------  ---------  ------------  -------------
circuit construction (shepherd)                                s        0.00862  0.00818  0.00939  0.00956      0.00915    0.00819       0.00869          -0.00
circuit operations                                             count      1,748    1,748    1,748    1,748        1,748      1,748         1,748           0.00
DEM build, first call in the process                           s          0.122    0.120    0.136    0.148        0.131      0.122         0.114          -0.00
detectors                                                      count        120      120      120      120          120        120           120           0.00
DEM mechanisms                                                 count        706      706      706      706          706        706           706           0.00
DEM build, warm                                                s        0.00666  0.00639  0.00702  0.00711      0.00746    0.00713       0.00606          -0.00
DEM sampler, compile_sampler (int64)                           us/shot    0.178    0.209    0.266    0.166        0.197      0.205         0.187          -0.00
DEM sampler, compile_sampler (dtype="auto")                    us/shot   0.0555   0.0597   0.0576   0.0625        0.135      0.155         0.191           0.07
tableau shot, simulate(shots=1)                                s        0.00307  0.00367  0.00362  0.00406      0.00315    0.00354       0.00390           0.00
frame simulator, simulate(shots), marginal                     us/shot     50.8     57.5     48.2     60.0         71.5       58.5          67.1           0.01
frame simulator, sample_detectors (dtype="auto"), marginal     us/shot    0.874    0.829    0.824    0.793        0.816      0.981         0.840           0.00
frame simulator, sample_measurements (dtype="auto"), marginal  us/shot    0.976    0.971    0.979    0.970         1.08       1.08          1.21           0.01
dem.to_lines()                                                 s        0.00924   0.0103   0.0171    0.149  MemoryError    refused       refused     0.64 (4/7)
dem.to_generator_lines()                                       s        0.00483  0.00506  0.00494  0.00434      0.00571    0.00805       0.00605           0.02
union-find compile, compile_decoder_for_dem                    s        0.00524  0.00879  0.00805  0.00676      0.00809    0.00935       0.00932           0.02
union-find decoder                                             us/shot     6.24     15.0     3.96     5.26         4.52       4.42          4.29          -0.03
union-find decoder, edges="lines"                              us/shot     6.24     15.0     49.9     1118      blocked    blocked       blocked     1.14 (4/7)
pymatching compile, compile_decoder_for_dem                    s        0.00825   0.0125  0.00695  0.00920      0.00867    0.00926       0.00897          -0.00
pymatching decoder                                             us/shot     8.50     11.1     15.5     18.6         16.1       17.3          15.9           0.02
pymatching_keppens decoder                                     us/shot     5.06     7.71     22.8  refused      refused    refused       refused     0.87 (3/7)
```

The peak RSS of every stage stayed at or below 1.4 GB, except `dem.to_lines()` at q = 65537. That
stage grew to the 7.9 GB address-space cap, peaked at 6.4 GB of RSS and ended in MemoryError. The
later stages of that point start from the 1 GB it left behind.

The decoder rows show the following:

1. Union-find compiles as L^3.3 and decodes as L^3.5 at q = 3, where the detector count grows as
   L^3.0, and neither grows with q (exponents 0.02 and -0.03). On lines its time per shot grows
   as q^1.1 from q = 3 to 257, 1.1 ms at q = 257 against 5.3 us on generators, and from
   q = 65537 it is `blocked` because `dem.to_lines()` fails. These numbers were measured when the
   default `edges` still resolved to lines at q = 3 and 5, so the union_find row at those q is the
   lines row. The default is now generators at every q.
2. pymatching compiles as L^3.3 and decodes as L^4.4, and is flat in q. Its speed says nothing of
   its corrections: at large q it is worse than not decoding from distance 7 on (see "Which
   decoder at large q").
3. pymatching_keppens decodes as L^4.5 at q = 3, and its caps refuse it from q = 257 at L = 5.

With `--above-threshold`, at p = 0.05 and commit 9a9cba1, which has the same rows, the two
above-threshold rows gave the following. The run took 117 s.

```
row                                      unit         L=5     L=7    L=11   L=15    L=21     L=31  exponent in L
---------------------------------------  -------  -------  ------  ------  -----  ------  -------  -------------
union-find decoder, above threshold      us/shot      374    1502   12717  50404  198934  1173914           4.43
union-find sparse fill, above threshold  MB       0.03261  0.1417  0.8598  3.302   12.87    75.93           4.21
```

```
row                                      unit         q=3      q=5     q=17    q=257  q=65537  q=1000003  q=2147483629  exponent in q
---------------------------------------  -------  -------  -------  -------  -------  -------  ---------  ------------  -------------
union-find decoder, above threshold      us/shot      345      846      574      682      695        663           713           0.01
union-find sparse fill, above threshold  MB       0.03261  0.05484  0.04173  0.04712  0.04118    0.04118       0.04118          -0.00
```

Above threshold one cluster spans most of the model and goes through the sparse elimination. Its
time per shot grows as L^4.43, the detector count to the power 1.47, and reaches 1.2 s at L = 31.
The live fill of the largest elimination grows as L^4.21 and reaches 76 MB at L = 31. The dense
matrix of the whole model there, 29,760 detectors by 257,611 edges, would take 31 GB. Neither
grows with q.

Next to earlier measurements of the same circuits, taken before the numba union-find kernel, the
generator edges and the faster circuit construction:

| Step | Earlier | This run |
|---|---|---|
| DEM sampler, int64 | 0.67 us/shot at L = 7, 17 at L = 21 | 0.466 at L = 7, 20.9 at L = 21 |
| DEM sampler, narrow dtype | 2.2x to 3.9x faster than int64 | 1.8x to 3.5x over the distance sweep. 2.7x to 4.6x at q up to 257 (uint8), 1.0x to 1.5x from q = 65537 (uint32) |
| frame simulator | 165 us/shot at L = 7 | 157 at L = 7 |
| tableau shot | 0.6 s at L = 15, 5.2 s at L = 21, about L^6.5 | 0.84 s at L = 15, 9.1 s at L = 21, exponent 5.4 over L = 5 to 21, over 60 s at L = 31 |
| circuit construction | 1.3 s at L = 21 | 0.20 s at L = 21, 0.71 s at L = 31 |
| union-find decoder | 1.0 ms/shot at L = 7, 35 ms at L = 21, over 60 s per batch at q = 257 | 20 us at L = 7, 0.95 ms at L = 21, 5.3 us at q = 257 |
| pymatching decoder | 5.7 ms/shot at L = 21 | 4.2 ms at L = 21, flat in q with generator edges |

The frame simulator row is noisy from L = 15 up. There the frame shots that fit the 256 MB budget
add little time to a call next to its fixed cost, the reference tableau shot. In this run L = 21
is `n/a`. In `--quick`, whose budget is 64 MB, the frame row can read `n/a` already at L = 11. The
array output of the frame simulator, which the `sample_detectors` and `sample_measurements` rows
time, keeps a few bytes per detector or record instead of a Python object per record, so the
budget holds far more shots. The reference tableau shot stays the fixed cost of every call.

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
   `case.check` only knows a failure that an earlier row recorded, so a row that always needs such a
   step names the row that builds it in `@row(..., needs=("to_lines",))`. Every run with the row
   then runs that row first, and a failure reads `blocked` in this row whichever rows are chosen.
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

## Clifford+T analysis

`bench_magic_analysis.py` times `sdim.magic.analyze` (and, with `--model`, `sdim.magic.model`) on an
X-basis repetition memory of distance L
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

With `--model` the circuit gets circuit-level noise (an N1 after every H, RESET, T and T_INV, an N2
after every CNOT and CNOT_INV, a Z-type N1 before every M_X) and the call is `sdim.magic.model`,
which also builds the fault table and the mechanisms. The sweep then reads the unit faults too.
The two extra stages are "noise", the parser of `sdim.dem` on the noise gates, and "table", the
test for gauge shifts, the merge of lines and the CSR arrays.

    python benchmarks/bench_magic_analysis.py --model --distances 21 41 81 161 321 641 --d 3 2147483629

Measured on the same machine, at d = 3:

| L | instructions | noise gates | mechanisms | rows | entries of f | total | `_build_ir` | new | sweep | noise | table | memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 4,957 | 2,184 | 1,304 | 2,166 | 4,246 | 0.017 s | 0.0087 s | 0.0084 s | 0.0011 s | 0.0018 s | 0.0021 s | 4.8 MiB |
| 41 | 18,697 | 8,364 | 5,004 | 8,326 | 16,486 | 0.064 s | 0.034 s | 0.030 s | 0.0042 s | 0.0074 s | 0.0076 s | 17 MiB |
| 81 | 72,577 | 32,724 | 19,604 | 32,646 | 64,966 | 0.26 s | 0.14 s | 0.12 s | 0.019 s | 0.030 s | 0.031 s | 62 MiB |
| 161 | 285,937 | 129,444 | 77,604 | 129,286 | 257,926 | 1.06 s | 0.55 s | 0.51 s | 0.083 s | 0.13 s | 0.14 s | 221 MiB |
| 321 | 1,135,057 | 514,884 | 308,804 | 514,566 | 1,027,846 | 4.4 s | 2.2 s | 2.1 s | 0.28 s | 0.56 s | 0.60 s | 824 MiB |
| 641 | 4,522,897 | 2,053,764 | 1,232,004 | 2,053,126 | 4,103,686 | 18.6 s | 9.0 s | 9.5 s | 1.33 s | 2.5 s | 3.0 s | 3222 MiB |
| exponent against instructions | | | | | | 1.03 | 1.02 | 1.04 | 1.04 | 1.06 | 1.07 | 0.95 |

At d = 2147483629 the same sweep gives 20.0 s in total at L = 641 (`_build_ir` 8.8 s, new 11.2 s,
sweep 1.32 s, noise 2.6 s, table 4.3 s, 3273 MiB), with exponents 1.03 for the total, 1.05 for the
new code, 1.05 for the sweep, 1.09 for the noise stage, 1.06 for the table and 0.95 for the
memory. The table stage is slower at a large d because scaling a line to a leading 1 takes one
modular power per line. The rest of "new" is the pass over the instructions that prepares the
sweep. L = 641 is the largest point that fits the 15 GB machine comfortably: the circuit object
and the IR of `_build_ir` hold most of the memory.

On this circuit a fault rotates few axes: the table has L entries of tau, from the X faults
between T and T_INV. An X fault on a data qudit before the T layer meets both axes of its qudit,
but the data start in an X eigenstate, so its row is a gauge column and the model leaves it out
(1,024,001 such rows at L = 641).

A surface code memory with a layer of T gates about an X axis was measured in review with the
same code, up to L = 51 and 1.2 million gates, at d = 3 and d = 2147483629: exponent 1.01 for
`analyze`, 1.00 to 1.01 for the sweep and 1.00 for the memory, with gauge rows of at most one
entry. That family is not in the script.

## Exact correction after decoding

`bench_magic_dem.py --correction` times `sdim.magic.ExactCorrector` behind shepherd's union-find
decoder on the surface memory with a T layer (its docstring describes the tables):

    python benchmarks/bench_magic_dem.py --correction --code surface --distances 7 --d 3 2147483629 \
        --rates 0.002 0.005 0.01 0.02 --shots 20000

Measured in CPU time on a 2-core machine shared with other jobs, L = 7 (336 detectors), times per
shot:

| d | p | rows per shot | decode | decode with lines | read | correct | overhead |
|---|---|---|---|---|---|---|---|
| 3 | 0.002 | 5.4 | 4.97 us | 5.07 us | 0.21 us | 0.90 us | 24.1% |
| 3 | 0.005 | 13.3 | 23.6 us | 23.6 us | 0.54 us | 1.77 us | 9.5% |
| 3 | 0.01 | 26.2 | 104 us | 104 us | 1.16 us | 2.94 us | 3.5% |
| 3 | 0.02 | 51.1 | 438 us | 436 us | 2.93 us | 5.08 us | 1.5% |
| 2147483629 | 0.002 | 6.8 | 4.49 us | 4.59 us | 0.27 us | 1.04 us | 31.2% |
| 2147483629 | 0.005 | 17.1 | 24.1 us | 24.2 us | 0.72 us | 2.06 us | 12.0% |
| 2147483629 | 0.01 | 35.3 | 149 us | 148 us | 1.59 us | 3.71 us | 2.9% |
| 2147483629 | 0.02 | 78.8 | 1003 us | 1004 us | 4.57 us | 6.99 us | 1.3% |

Every shot is determined (no lossy or outside shot). Against the rows of the hypothesis, the
correction costs 0.39 us + 0.090 us per row at d = 3 and 0.44 us + 0.085 us per row at
d = 2147483629 (exponent 0.68 overall, 0.80 from 12 rows on, rising towards 1 as the fixed cost
of reading the dense syndrome fades). On 64 copies of the magic state protocol, where the coins
survive and the elimination runs, it costs 0.75 us + 0.264 us per row at d = 3 and 0.83 us +
0.323 us per row at d = 2147483629 (exponent 0.85 to 0.86 from 8 rows on); a single fired row
already leaves 31% of the shots lossy, and 16 leave all of them lossy.

With `--ler`, the same decoders with and without the exact correction, on 100,000 exact samples
of the surface memory with its T layer at p = 0.005 (logical error rates):

    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 5 --p 0.005 --shots 100000
    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 5 --p 0.005 --shots 100000 \
        --decoder pymatching

| L | d | union-find | union-find, exact | matching | matching, exact |
|---|---|---|---|---|---|
| 3 | 3 | 0.00937 | 0.00937 | 0.01506 | 0.01506 |
| 3 | 5 | 0.00813 | 0.00813 | 0.02033 | 0.02033 |
| 3 | 7 | 0.00711 | 0.00711 | 0.02148 | 0.02148 |
| 5 | 3 | 0.00394 | 0.00394 | 0.02260 | 0.02260 |
| 5 | 5 | 0.00282 | 0.00282 | 0.03548 | 0.03548 |
| 5 | 7 | 0.00294 | 0.00294 | 0.04136 | 0.04136 |

The exact correction never changed a prediction here: no shot was lossy or outside, and the
predictions are those of first order on every shot. Every rotating row of this circuit has
A_i = 0 (its T gadget acts as the identity), so no line reads as it, and the hypotheses are the
Clifford faults the decoder named (section 14 of `sdim/tableau/MAGIC.md`). The correction can
change a prediction only where a fired line reads as a rotating row (A_i != 0), or where the
reading drops a part of a line that touches an observable.

Where rotating rows are read the result is the same. On one copy of the magic state protocol of
`--correction` at p = 0.01 (50,000 shots at d = 3, 5, 7), the hypothesis holds one rotating row
on 7.4%, 8.6% and 9.1% of the shots and never two, and both decoders still predict exactly as
first order, with no lossy or outside shot. One rotating fault has, on the circuits measured here,
an offset equal to its first-order shift on the detectors and observables, so here a change needs
two read faults on a common axis. This does not hold on every circuit: on some random circuits of
the tests one read fault has a determined law whose observable part is not its first-order shift
(section 14.4 of `sdim/tableau/MAGIC.md`). On the 458 syndromes of such pairs of the tests' protocol at d = 3 whose exact
prediction differs from first order, neither decoder names a rotating row (most get one line,
of a row that rotates nothing), so both keep their first-order prediction; the exact correction
of the true pair would change it on 218 (union-find) and 210 (matching) of them. Through shepherd (`Task(..., correction="exact")`, same seeded stream for both
corrections) the surface memory above gives the same error counts with and without it.
