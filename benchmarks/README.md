# Benchmarks

`bench_sampling.py` measures the time and peak memory of sdim's detector error model (DEM) build,
DEM sampler, tableau simulator and frame simulator, and of shepherd's decoders, on surface-code
memory circuits. It runs two sweeps and fits the exponent of each row against the swept variable:

| Sweep | Points |
|---|---|
| distance | q = 3, d = 5, 7, 11, 15, 21, 31 |
| dimension | d = 5, q = 3, 5, 17, 257, 65537, 1000003, 2147483629 |

Every step of sdim and shepherd should work at asymptotically large q and code distance. These
sweeps show where each step stands, and new features add their rows here. Here q is the qudit
dimension and d the code distance. Some scripts keep the old names in their options and
printed output: `--d` is the dimension in `bench_magic_*.py`, `bench_sampling.py` and
`bench_fault_count.py` print L for the distance, and the tables and suite titles that
`compare/run.py` writes into COMPARISON.md use d for the dimension and L for the distance.

`compare/` runs the same memory circuits through sdim, stim, xtim and QuickQudits, checks that
they agree statistically and times each step under the same rules. The results are in
[`COMPARISON.md`](COMPARISON.md), and the harness is described in
[`compare/README.md`](compare/README.md).

[`PROFILE.md`](PROFILE.md) splits sdim's time in each step of that comparison into Python set-up,
numba compile or cache load, and kernel time, and ranks candidate fixes by their measured payoff.
`python benchmarks/profile_run.py` reruns it.

## Comparing installed wheels

`bench_wheel_frames.py` runs the default `Program.sample_detectors(..., dtype="auto")` on
the same rotated surface memory in two isolated Python installations. It rejects editable
checkouts, a candidate without the native extension, different Python/NumPy/numba versions,
and any difference in output shapes, dtypes or seeded bytes across all timed batches.

```
python benchmarks/bench_wheel_frames.py /old/venv/bin/python /new/venv/bin/python --q 2 --distance 11 --min-speedup 2
python benchmarks/bench_wheel_frames.py /old/venv/bin/python /new/venv/bin/python --q 3 --sparse-width 32 --shots 131072 --repeats 21 --min-speedup 1.15
```

Provisional measurements on shared Linux x86-64, CPython 3.12.3, NumPy 2.5.5, numba 0.68.1:
baseline product tree `daa2041` versus the combined wheel built at `62bd247`, one thread,
three warm-ups and eleven batches of 8192 shots. Times are median [min, max], in us/shot.

| q | distance | Previous wheel | Combined wheel | Speedup |
|---|---:|---:|---:|---:|
| 2 | 5 | 1.248 [1.226, 1.538] | 0.459 [0.449, 0.676] | 2.72x |
| 2 | 11 | 15.537 [15.100, 17.632] | 4.297 [4.238, 4.972] | 3.62x |
| 3 | 5 | 1.224 [1.215, 1.669] | 0.685 [0.662, 0.935] | 1.79x |

These are whole-wheel comparisons, including the packed frame implementation, **not** gains
attributable to C++ alone. `--sparse-width` instead measures `SparseDetectors.to_dense`,
including output allocation and excluding sampling. At 131072 shots and 21 repeats the
C++ scatter was **1.41x** faster than the previous wheel's NumPy implementation for q=3
(32 detectors), and **1.27x** faster for q=65537 (96 detectors), with identical output.
`bench_sparse_rows.py` can also time one installed wheel with and without `SDIM_NO_NATIVE=1`.
Neither benchmark establishes a speedup for every circuit or CPU.

In a separate comparison at the `dcd4b54` checkpoint against Stim 1.16.0, each tool,
distance and output format ran in a fresh process, so a
previous format's allocations cannot affect the next. With one thread and `--target 0.1
--repeats 7`, medians [min, max] in us/shot on the shared machine were as follows. Compare
columns of the same output format; each tool chooses its own batch size.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for d in 5 11; do
  for step in frame_packed frame; do
    for tool in stim sdim; do
      /new/venv/bin/python -I benchmarks/bench_packed_sampling.py \
        --tool "$tool" --q 2 --d "$d" --steps "$step" --target 0.1 --repeats 7
    done
  done
done
```

| distance | sdim unpacked | Stim unpacked | sdim bit-packed | Stim bit-packed |
|---:|---:|---:|---:|---:|
| 5 | 0.329 [0.320, 0.579] | 0.891 [0.868, 0.910] | 0.305 [0.298, 0.318] | 0.414 [0.380, 0.660] |
| 11 | 4.124 [3.801, 8.087] | 6.073 [5.820, 6.321] | 3.508 [3.435, 4.284] | 6.175 [5.898, 6.438] |

## Set-up latency

`bench_compile_latency.py` times the set-up steps of the comparison (circuit build, DEM build,
frame-sampler compile, DEM-sampler compile, PyMatching decoder build) per call, on the repetition,
rotated and unrotated memory circuits at q = 2 and d = 3, 5, 11 and at q = 3, d = 5. Each
(tool, circuit) job runs in `--processes` fresh adapter processes; a cell is the median over the
processes of each one's median, in milliseconds.

```sh
python benchmarks/bench_compile_latency.py --python sdim=.venv/bin/python \
    --python stim=/path/to/stim/venv/bin/python --python xtim=/path/to/xtim/venv/bin/python --json latency.json
```

`bench_decoder_setup.py` times the decoder build of one comparison cell in a fresh process: the
first build, interleaved builds on fresh and reused models, and the first two decodes of 16 shots.
The comparison's sdim `decoder_compile` uses fresh models; `extra.warm_cached` reuses one. Run it once per
tool, cell and process, pinned to one idle core, and take medians over processes:

```sh
python benchmarks/bench_decoder_setup.py sdim unrotated 17 7
/path/to/stim/venv/bin/python benchmarks/bench_decoder_setup.py stim unrotated 17 7
```

`DetectorErrorModel.from_circuit` pauses cyclic garbage collection while building the model.
A pending collection can therefore fall inside the next decoder build on a fresh model.
Use `DECSETUP_GC=trace` to see which calls include collection.

`bench_decoder_stages.py` decodes the same shots with the default matching decoder and with PyMatching, in both
run orders, and splits sdim's time by stage. It needs sdim, shepherd, stim and pymatching in one environment:

```sh
taskset -c 1 python benchmarks/bench_decoder_stages.py d11 r1000 r5000 biased p01
```

`bench_union_find_kernels.py` times the union-find decoder with sdim's native kernel and with the numba kernel
it stands in for, in both run orders, and stops if a prediction differs. A cell is `q,d`:

```sh
taskset -c 1 python benchmarks/bench_union_find_kernels.py --cells 3,11 65537,11
```

`bench_window_decoding.py` measures a prototype that decodes a long memory in windows of rounds
(`shepherd/src/shepherd/decoders/_window.py`). `time` gives the time per round at several lengths, and `errors`
decodes the same shots in windows and at once and compares the logical error rates:

```sh
python benchmarks/bench_window_decoding.py time --rounds 1000 100000
python benchmarks/bench_window_decoding.py errors --distance 5 --rounds 1000 --shots 20000
```

## Native decoder kernels

`compat/decode_tables_native.py` runs sdim's C++ decoder kernels (`sdim._native.decode_tables`,
`decode_coboundary`, `decode_certify`, `decode_inverses` and `decode_presolve`) and shepherd's
numba kernels, which stay their fallback, on the same inputs and requires equal outputs, bit for
bit: the comparison's and the fingerprints' decoders at q = 2, degenerate and random graphs,
other dtypes and strided arrays, the exceptions for invalid input, and 342,000 `presolve` shots
fed the native tables. Run it with the installed wheel. The full run takes about 2 minutes on a
Perlmutter login node; `--quick` uses fewer seeds and shapes.

```sh
python benchmarks/compat/decode_tables_native.py [--quick] [--stages shapes,random,inverses,errors,presolve]
```

## Which decoder at large q

The decoder rows time `compile_decoder_for_dem` and `decode_shots`. They do not measure how well a
decoder corrects, so a fast row does not make a good decoder.

Union-find is the decoder for large q. Its time per shot does not grow with q, and at d = 5 and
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

On a 2-core machine with 7.6 GB of memory the default run takes about 7 minutes and `--quick` about
a minute. `--above-threshold` adds about 2 minutes. The first run after an install may also compile sdim's and shepherd's numba kernels into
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
| `--threads N` | numba's default | Sets `NUMBA_NUM_THREADS`, which also controls parallel DEM sampling. |
| `--above-threshold [P]` | off | Also run the above-threshold rows, which decode the circuit at noise P, 0.05 when P is left out. |
| `--rows KEY ...` | the default rows | Measure only these rows. They may include rows that an option adds. A row that needs the value of another row brings that row in too (`union_find_lines` brings `to_lines`). |
| `--list-rows` | | Print the row keys and exit. Rows that an option adds name it. |
| `--json PATH` | none | Also write the results to this JSON file. |

The options after `--quick` override its values.

## How a point is measured

Each (q, d) point runs in a new Python process, which the script starts with a hidden `--point`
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

The exponent column is the least-squares slope of log(value) against log(d) or log(q) over the
cells with a value. When some cells have none, it shows how many it used, such as `3.14 (4/6)`.

## Rows

| Key | Row | Unit | What it measures |
|---|---|---|---|
| `circuit` | circuit construction (shepherd) | s | One call of `surface_code(L, q)`, `LogicalErrorRate(q, rounds="d").build` and `NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply`. |
| `operations` | circuit operations | count | `len(circuit.operations)`. |
| `dem_build_first` | DEM build, first call in the process | s | The first `DetectorErrorModel.from_circuit(circuit)` of the point's process. For kernels run by numba, this includes cache loads or compilation on a cache miss. |
| `detectors` | detectors | count | `dem.num_detectors`. |
| `mechanisms` | DEM mechanisms | count | `len(dem.mechanisms)`. |
| `dem_build_warm` | DEM build, warm | s | `DetectorErrorModel.from_circuit(circuit)` after the first call. |
| `dem_sampler` | DEM sampler, compile_sampler (int64) | us/shot | `sampler.sample(shots)` for `sampler = dem.compile_sampler(seed=1)`. The output is int64, 8 bytes per detector and observable per shot, which the budget caps. |
| `dem_sampler_auto` | DEM sampler, compile_sampler (dtype="auto") | us/shot | The same with `dem.compile_sampler(seed=1, dtype="auto")`, which stores each value in the narrowest of uint8, uint16 and uint32 that holds q - 1, so the budget holds more shots. |
| `dem_sampler_postselect` | DEM sampler, every detector post-selected (dtype="auto") | us/shot | `sampler.sample(shots, postselect=mask)` with every detector in the mask, per attempted shot, for the sampler of `dem_sampler_auto`. A shot is dropped at its first non-zero detector and the kept rows move up in place, so the row costs at most one more read of the plain rows. |
| `dem_sparse` | DEM sampler, sample_sparse (dtype="auto") | us/shot | `sampler.sample_sparse(shots)`: the same shots as `dem_sampler_auto`, with each shot's non-zero detectors in CSR form. A shot costs its fired mechanisms and a sort of the detectors they touched, not the number of detectors. Both rows draw the same random numbers, so `dem_sampler_auto` (dense uint8 at q = 3) is faster when speed alone matters. The sparse form is for memory, which follows the non-zero count, and for decoders that take sparse syndromes. |
| `dem_sparse_postselect` | DEM sampler, sample_sparse, every detector post-selected (dtype="auto") | us/shot | `sampler.sample_sparse(shots, postselect=mask)` with every detector in the mask, per attempted shot. A shot is dropped at its first listed detector. |
| `dense_bytes` | DEM sampler output, dense int64, bytes per shot | bytes/shot | 8 bytes per detector and observable. |
| `dense_auto_bytes` | DEM sampler output, dense dtype="auto", bytes per shot | bytes/shot | One entry of the narrowest dtype that holds q - 1 per detector and observable. |
| `sparse_bytes` | DEM sampler output, sample_sparse (dtype="auto"), bytes per shot | bytes/shot | The CSR arrays and the dense observables of 1024 shots, per shot: 8 bytes per shot plus one final 8-byte offset per batch, 8 bytes and one value per non-zero detector, and one value per observable per shot. |
| `dem_sampler_fired` | DEM sampler with fired lists, sample(return_fired=True) (int64) | us/shot | `sampler.sample(shots, return_fired=True)`: the same rows, plus the list of the mechanisms that fired in each shot and the coefficients they drew, sorted by mechanism index within a shot. |
| `fired_per_shot` | fired mechanisms per shot | per shot | Mean length of a shot's fired list, on one batch of at most 1024 shots. |
| `fired_bytes` | fired lists, bytes per shot | bytes/shot | Bytes of the four int64 arrays of that batch's `FiredMechanisms`, per shot: 8 per shot, 16 per fired mechanism and 8 per drawn coefficient, plus two final 8-byte offsets per batch. |
| `fired_replay` | replay of fired lists, dem.apply_fired | us/shot | `dem.apply_fired(fired)` on that batch, per shot. Each call reads the model once, and that pass is spread over the batch's shots. |
| `table_mechanisms` | table DEM mechanisms (pauli_probs on every noise gate) | count | Table mechanisms of the DEM of the same circuit with every `N1` and `N2` gate replaced by a general Pauli channel (`pauli_probs`) of the same total probability: four listed Paulis on `N1` (three at q = 2) and six on `N2`, the same number of rows at every q. The circuit and its DEM are built once per point, outside the timed rows. |
| `table_compile` | table DEM, compile_sampler | s | `dem.compile_sampler(seed=1)` on that DEM: the check and packing of the mechanisms and of the two tables with their alias tables. |
| `table_sampler` | table DEM sampler, compile_sampler (int64) | us/shot | `sampler.sample(shots)` on that DEM. Each firing table mechanism draws one row from its alias table and adds that row's combination of the generators. |
| `table_sampler_auto` | table DEM sampler, compile_sampler (dtype="auto") | us/shot | The same in the narrowest dtype that holds q - 1. |
| `tableau_shot` | tableau shot, simulate(shots=1) | s | `Program(circuit).simulate(shots=1)`, one shot on the tableau. The frame simulator runs the same tableau pass, without noise, as its reference shot. A call on the d = 3 circuit warms it up. |
| `frame` | frame simulator, simulate(shots), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).simulate(shots=n + 1, raw_detector_output=True)`, which runs one reference shot and n frame shots. Calls with n / 5 and n frame shots are timed, and the cost is their time difference over their shot difference. The shot count grows until the frame shots of a call take the target time and as long as the call's fixed cost. The budget caps it at about 150 bytes per measurement record per shot. When the frame shots that fit the budget cost too little next to the fixed cost, the cell is `n/a`. A failed `tableau_shot` blocks this row. |
| `sample_detectors` | frame simulator, sample_detectors (dtype="auto"), marginal | us/shot | The marginal cost of a frame shot of `Program(circuit).sample_detectors(n, dtype="auto")`, which computes or reuses a reference, runs n frame shots and returns the detector and observable values as arrays. Timed as the frame row is, apart from the reference shot. The budget caps n at its output, one to four bytes per detector and observable per shot. A failed `tableau_shot` blocks this row. |
| `sample_measurements` | frame simulator, sample_measurements (dtype="auto"), marginal | us/shot | The same for `Program(circuit).sample_measurements(n, dtype="auto")`, which returns every M, M_X and RESET record of the n frame shots as one array. |
| `to_lines` | dem.to_lines() | s | One call of `dem.to_lines()`, which expands every mechanism into its lines. The decoders compile from it where their `edges` setting resolves to "lines". |
| `to_generator_lines` | dem.to_generator_lines() | s | One call of `dem.to_generator_lines()`, one line per basis vector of each mechanism. The decoders compile from it where their `edges` setting resolves to "generators". |
| `union_find_compile` | union-find compile, compile_decoder_for_dem | s | `QuditUnionFindDecoder().compile_decoder_for_dem(dem)`, the fastest of up to `--repeats` calls after a warm-up call on the d = 3 DEM. It includes the decoder's call of `dem.to_lines()` or `dem.to_generator_lines()`. The `union_find` row decodes with the decoder this row compiled. |
| `union_find` | union-find decoder | us/shot | `decode_shots(detectors[:shots])` for that compiled decoder, on detector samples of `dem.sample(n, seed=1)` with n set by the budget. Compiling is outside the timing. The decoder's default `edges="auto"` resolves to "generators" at every q. A failed `to_lines` or `to_generator_lines` row blocks the decoder that compiles from it. |
| `union_find_lines` | union-find decoder, edges="lines" | us/shot | The same for `QuditUnionFindDecoder(edges="lines")`, which compiles from `dem.to_lines()` at every q, so it is `blocked` where the `to_lines` row fails. A run with this row always runs the `to_lines` row before it, also when `--rows` leaves `to_lines` out. |
| `union_find_above` | union-find decoder, above threshold | us/shot | Only with `--above-threshold`. The `union_find` measurement on the same circuit at p = 0.05 (or the P given), well above the threshold. There one cluster spans most of the model and goes through the decoder's sparse elimination. Building that circuit, its DEM and its samples is outside the timing. |
| `union_find_above_fill` | union-find sparse fill, above threshold | MB | Only with `--above-threshold`. The live bytes of the largest sparse elimination over the first 8 shots of those samples, from `last_sparse_fill`: 28 per node of the row-operation matrix E and 8 per entry of the reduced form R. The arrays that hold them can be up to twice that. `n/a` when no cluster of the 8 shots took the sparse path. |
| `pymatching_compile` | pymatching compile, compile_decoder_for_dem | s | `MatchingDecoder().compile_decoder_for_dem(dem)` from `shepherd.decoders.pymatching_binarized_qudit_syndromes`, timed like `union_find_compile`. |
| `pymatching` | pymatching decoder | us/shot | `decode_shots` for that compiled decoder, with its default settings, timed like `union_find`. |
| `pymatching_keppens` | pymatching_keppens decoder | us/shot | `decode_shots` for `KeppensMatchingDecoder().compile_decoder_for_dem(dem)`. Its caps refuse a graph above 2**20 nodes or 2**21 (line, power) pairs before it calls `dem.to_lines()`, so this row compiles before it checks the `to_lines` row, and a refusal reads `refused` and not `blocked`. |

The default DEM build uses a backward sweep. The 2,048-unit-fault threshold for parallel
work applies only to the forward reference implementation. The DEM sampler can split large
jobs across threads according to numba's thread count.

## Measured scaling

The default run below ran at commit 137d58b on an otherwise idle 2-core Linux container (AMD EPYC
9V74, 2 numba threads) with 7.6 GB of memory, Python 3.12.3, numba 0.68.1 and numpy 2.5.5. It
took 417 s. These are its value tables. The run also prints the peak RSS and the shots of each
cell.

Distance sweep, q = 3:

```
row                                                                      unit            L=5      L=7       L=11       L=15       L=21       L=31  exponent in L
-----------------------------------------------------------------------  ----------  -------  -------  ---------  ---------  ---------  ---------  -------------
circuit construction (shepherd)                                          s           0.00818   0.0128     0.0322     0.0710      0.183      0.600           2.37
circuit operations                                                       count         1,748    5,078     20,738     53,838    150,468    491,198           3.09
DEM build, first call in the process                                     s            0.0996    0.112      0.170      0.288      0.643       1.92           1.61
detectors                                                                count           120      336      1,320      3,360      9,240     29,760           3.02
DEM mechanisms                                                           count           706    2,066      8,482     22,066     61,762    201,842           3.10
DEM build, warm                                                          s           0.00674   0.0178     0.0717      0.191      0.551       1.84           3.09
DEM sampler, compile_sampler (int64)                                     us/shot        1.46     5.30       21.7       53.6        143        364           3.02
DEM sampler, compile_sampler (dtype="auto")                              us/shot      0.0725    0.776       3.55       9.61       30.0        100           3.78
DEM sampler, every detector post-selected (dtype="auto")                 us/shot       0.122    0.817       3.63       9.96       29.7       97.6           3.56
DEM sampler, sample_sparse (dtype="auto")                                us/shot       0.115    0.287       1.03       3.14       9.94       36.6           3.18
DEM sampler, sample_sparse, every detector post-selected (dtype="auto")  us/shot       0.132    0.299       1.04       3.16       9.86       38.0           3.13
DEM sampler output, dense int64, bytes per shot                          bytes/shot      968     2696  1.057e+04  2.689e+04  7.393e+04  2.381e+05           3.02
DEM sampler output, dense dtype="auto", bytes per shot                   bytes/shot      121      337       1321       3361       9241  2.976e+04           3.02
DEM sampler output, sample_sparse (dtype="auto"), bytes per shot         bytes/shot    44.43    119.3      475.8       1229       3435  1.129e+04           3.04
DEM sampler with fired lists, sample(return_fired=True) (int64)          us/shot        1.81     5.53       22.6       54.9        155        387           2.96
fired mechanisms per shot                                                per shot      2.699    8.176      33.84      88.03      245.2      801.9           3.11
fired lists, bytes per shot                                              bytes/shot     81.3    230.6      933.4       2416       6728  2.201e+04           3.07
replay of fired lists, dem.apply_fired                                   us/shot       0.629     1.70       7.24       23.0       95.1        485           3.64
table DEM mechanisms (pauli_probs on every noise gate)                   count           786    2,318      9,582     25,006     70,162    229,742           3.11
table DEM, compile_sampler                                               s           0.00145  0.00384     0.0154     0.0415      0.125      0.414           3.12
table DEM sampler, compile_sampler (int64)                               us/shot        1.54     4.81       21.4       49.7        150        385           3.05
table DEM sampler, compile_sampler (dtype="auto")                        us/shot       0.102    0.985       3.96       10.5       30.0        112           3.63
tableau shot, simulate(shots=1)                                          s           0.00307  0.00854     0.0367      0.112      0.396       1.60           3.45
frame simulator, simulate(shots), marginal                               us/shot        58.7      168        653       1728       5420        n/a     3.13 (5/6)
frame simulator, sample_detectors (dtype="auto"), marginal               us/shot       0.663     1.88       8.78       23.9       76.6        260           3.30
frame simulator, sample_measurements (dtype="auto"), marginal            us/shot       0.662     2.07       9.20       25.7       79.4        243           3.26
dem.to_lines()                                                           s           0.00740   0.0128     0.0400      0.106      0.329       1.16           2.82
dem.to_generator_lines()                                                 s           0.00483   0.0144     0.0603      0.165      0.476       1.60           3.18
union-find compile, compile_decoder_for_dem                              s           0.00818   0.0245      0.107      0.287      0.870       3.01           3.24
union-find decoder                                                       us/shot        2.56     7.04       29.4       79.6        233        851           3.18
union-find decoder, edges="lines"                                        us/shot        5.40     17.1       78.6        225        679       3016           3.44
pymatching compile, compile_decoder_for_dem                              s           0.00846   0.0246      0.109      0.321       1.08       3.76           3.37
pymatching decoder                                                       us/shot        7.21     21.0        148        606       2499      15858           4.26
pymatching_keppens decoder                                               us/shot        3.79     16.0        119        485       2074      12066           4.43
```

Dimension sweep, d = 5:

```
row                                                                      unit            q=3      q=5     q=17    q=257      q=65537  q=1000003  q=2147483629  exponent in q
-----------------------------------------------------------------------  ----------  -------  -------  -------  -------  -----------  ---------  ------------  -------------
circuit construction (shepherd)                                          s           0.00848  0.00820  0.00834  0.00817      0.00821    0.00863       0.00834           0.00
circuit operations                                                       count         1,748    1,748    1,748    1,748        1,748      1,748         1,748           0.00
DEM build, first call in the process                                     s             0.104    0.100    0.101    0.103       0.0995     0.0997        0.0991          -0.00
detectors                                                                count           120      120      120      120          120        120           120           0.00
DEM mechanisms                                                           count           706      706      706      706          706        706           706           0.00
DEM build, warm                                                          s           0.00683  0.00670  0.00678  0.00686      0.00697    0.00690       0.00713           0.00
DEM sampler, compile_sampler (int64)                                     us/shot        1.61     1.94     1.68     1.72         1.66       1.63          1.66          -0.00
DEM sampler, compile_sampler (dtype="auto")                              us/shot      0.0787   0.0812   0.0700   0.0841        0.874      0.929         0.896           0.15
DEM sampler, every detector post-selected (dtype="auto")                 us/shot       0.125    0.122   0.0903    0.151         1.06      0.923         0.917           0.13
DEM sampler, sample_sparse (dtype="auto")                                us/shot       0.117    0.114    0.105    0.120        0.119      0.107         0.110          -0.00
DEM sampler, sample_sparse, every detector post-selected (dtype="auto")  us/shot       0.134    0.135    0.121    0.136        0.139      0.126         0.125          -0.00
DEM sampler output, dense int64, bytes per shot                          bytes/shot      968      968      968      968          968        968           968           0.00
DEM sampler output, dense dtype="auto", bytes per shot                   bytes/shot      121      121      121      242          484        484           484           0.08
DEM sampler output, sample_sparse (dtype="auto"), bytes per shot         bytes/shot    44.43    48.47    54.38    62.74        73.99      73.95         73.94           0.02
DEM sampler with fired lists, sample(return_fired=True) (int64)          us/shot        2.05     2.00     1.89     1.98         1.78       1.79          1.74          -0.01
fired mechanisms per shot                                                per shot      2.699    2.512    2.387    2.338        2.285      2.292         2.283          -0.01
fired lists, bytes per shot                                              bytes/shot     81.3    76.86    73.68    72.55        71.11      71.36         71.18          -0.00
replay of fired lists, dem.apply_fired                                   us/shot       0.629    0.615    0.622    0.610        0.611      0.633         0.614          -0.00
table DEM mechanisms (pauli_probs on every noise gate)                   count           786      786      786      786          786        786           786           0.00
table DEM, compile_sampler                                               s           0.00163  0.00143  0.00143  0.00148      0.00145    0.00147       0.00145          -0.00
table DEM sampler, compile_sampler (int64)                               us/shot        2.07     2.02     2.03     1.99         1.96       1.99          1.71          -0.01
table DEM sampler, compile_sampler (dtype="auto")                        us/shot       0.101    0.100    0.105    0.127         1.04       1.06         0.911           0.14
tableau shot, simulate(shots=1)                                          s           0.00300  0.00309  0.00306  0.00303      0.00306    0.00321       0.00317           0.00
frame simulator, simulate(shots), marginal                               us/shot        57.6     60.9     59.3     57.9         59.9       60.1          64.3           0.00
frame simulator, sample_detectors (dtype="auto"), marginal               us/shot       0.643    0.636    0.634    0.640        0.684      0.701         0.708           0.01
frame simulator, sample_measurements (dtype="auto"), marginal            us/shot       0.667    0.663    0.672    0.713        0.759      0.772         0.789           0.01
dem.to_lines()                                                           s           0.00745  0.00868   0.0147    0.160  MemoryError    refused       refused     0.71 (4/7)
dem.to_generator_lines()                                                 s           0.00488  0.00485  0.00488  0.00510      0.00538    0.00527       0.00599           0.01
union-find compile, compile_decoder_for_dem                              s           0.00811  0.00823  0.00832  0.00846      0.00856    0.00879       0.00955           0.01
union-find decoder                                                       us/shot        2.55     3.35     3.26     4.49         3.49       3.45          3.58           0.01
union-find decoder, edges="lines"                                        us/shot        5.37     12.5     47.3      706      blocked    blocked       blocked     1.07 (4/7)
pymatching compile, compile_decoder_for_dem                              s           0.00827   0.0157  0.00860  0.00867      0.00895    0.00896       0.00993          -0.00
pymatching decoder                                                       us/shot        7.28     9.45     12.8     14.1         14.1       14.0          14.3           0.02
pymatching_keppens decoder                                               us/shot        3.70     5.75     20.8  refused      refused    refused       refused     1.00 (3/7)
```

The peak RSS of every stage stayed at or below 1.7 GB, except `dem.to_lines()` at q = 65537. That
stage grew to the 3.7 GB address-space cap, peaked at 3.0 GB of RSS and ended in MemoryError.

On this machine the int64 DEM sampler takes several times longer per shot than on the 4-core
machine of earlier runs (1.5 us against 0.22 at d = 5), and commit 0700dd2, the commit of those
runs, measures the same here, so the difference is the machine and not the code. The narrow
dtypes, which write an eighth of the bytes, are hit far less.

The decoder rows show the following:

1. Union-find compiles as d^3.2 and decodes as d^3.2 at q = 3, where the detector count grows as
   d^3.0, and neither grows with q (exponents 0.01 and 0.01). With the default generator edges it
   decodes in 7.0 us per shot at d = 7 and 0.85 ms at d = 31. On lines it takes 2.1 to 3.5 times
   longer at q = 3, its time per shot grows as q^1.1 from q = 3 to 257, 0.71 ms at q = 257
   against 4.5 us on generators, and from q = 65537 it is `blocked` because `dem.to_lines()`
   fails.
2. pymatching compiles as d^3.4 and decodes as d^4.3, and is flat in q. Its speed says nothing of
   its corrections: at large q it is worse than not decoding from distance 7 on (see "Which
   decoder at large q").
3. pymatching_keppens decodes as d^4.4 at q = 3, and its caps refuse it from q = 257 at d = 5.

With `--above-threshold --rows union_find_above union_find_above_fill`, at p = 0.05 and the same
commit and machine, the two above-threshold rows gave the following. The run took 100 s.

```
row                                      unit         L=5     L=7   L=11   L=15    L=21    L=31  exponent in L
---------------------------------------  -------  -------  ------  -----  -----  ------  ------  -------------
union-find decoder, above threshold      us/shot      206     946   7534  32373  129550  700110           4.47
union-find sparse fill, above threshold  MB       0.03611  0.1498  1.044  4.233   18.34   92.09           4.32
```

```
row                                      unit         q=3      q=5     q=17    q=257  q=65537  q=1000003  q=2147483629  exponent in q
---------------------------------------  -------  -------  -------  -------  -------  -------  ---------  ------------  -------------
union-find decoder, above threshold      us/shot      206      280      391      459      493        462           470           0.03
union-find sparse fill, above threshold  MB       0.03611  0.03728  0.04173  0.04712  0.04118    0.04118       0.04118           0.00
```

Above threshold one cluster spans most of the model and goes through the sparse elimination. Its
time per shot grows as d^4.47, the detector count to the power 1.48, and reaches 0.70 s at d = 31.
The live fill of the largest elimination grows as d^4.32 and reaches 92 MB at d = 31. The dense
matrix of the whole model there, 29,760 detectors by 144,151 generator edges, would take 17 GB.
Neither grows with q.

Next to earlier measurements of the same circuits, taken before the numba union-find kernel, the
generator edges and the faster circuit construction:

| Step | Earlier | This run |
|---|---|---|
| DEM sampler, int64 | 0.67 us/shot at d = 7, 17 at d = 21 | 5.30 at d = 7, 143 at d = 21, on a machine where int64 output is slow (see above) |
| DEM sampler, narrow dtype | 2.2x to 3.9x faster than int64 | 3.6x to 20x over the distance sweep. 20x to 24x at q up to 257 (uint8 through 17, uint16 at 257), 1.8x to 1.9x from q = 65537 (uint32) |
| frame simulator | 165 us/shot at d = 7 | 168 at d = 7 |
| tableau shot | 0.6 s at d = 15, 5.2 s at d = 21, about d^6.5 | 0.11 s at d = 15, 0.40 s at d = 21, 1.6 s at d = 31, exponent 3.5 over d = 5 to 31 |
| circuit construction | 1.3 s at d = 21 | 0.18 s at d = 21, 0.60 s at d = 31 |
| union-find decoder | 1.0 ms/shot at d = 7, 35 ms at d = 21, over 60 s per batch at q = 257 | 7.0 us at d = 7, 0.23 ms at d = 21, 4.5 us at q = 257 |
| pymatching decoder | 5.7 ms/shot at d = 21 | 2.5 ms at d = 21, flat in q with generator edges |

The frame simulator row is noisy from d = 15 up. There the frame shots that fit the 256 MB budget
add little time to a call next to its fixed cost, the reference tableau shot. In this run d = 31
is `n/a`. In `--quick`, whose budget is 64 MB, the frame row can read `n/a` already at d = 11. The
array output of the frame simulator, which the `sample_detectors` and `sample_measurements` rows
time, keeps a few bytes per detector or record instead of a Python object per record, so the
budget holds far more shots. With current array samplers, repeated calls on the same circuit can reuse a cached reference.

## Adding a row

A row is one function that takes a `Case` and returns a number or a `Measured(value, shots)`,
registered with the `@row` decorator. The tables print the rows in the order the script defines
them, so put the function where its line belongs. No other row changes. For example, a row for the
uncompiled `DetectorErrorModel.sample`. Run it from `benchmarks/` (omit the import when adding the row to `bench_sampling.py`):

```python
from bench_sampling import Case, Measured, row, shots_in_budget, time_per_shot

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
X-basis repetition memory of distance d
with d rounds and one layer of T gadgets (T, X, T_INV, X_INV and a diagonal Clifford on every data
qudit) after half of the rounds. A detector compares each ancilla record with the round before.
Each point runs in its own process, and the memory column is the growth of the peak resident
memory during the call. The time is split into `Program._build_ir`, an existing step that compiles
the detector expressions, and the new code: the backward sweep, the column basis and the
determinism test. "new" is the whole call without `_build_ir`.

    python benchmarks/bench_magic_analysis.py --distances 21 41 81 161 321 641 --d 3 2147483629

Measured on a 4-core machine with 15 GB of memory, at q = 3:

| d | gates | T gates | detectors and observables | gauge columns | total | `_build_ir` | new | sweep | column basis | determinism | memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 2,773 | 42 | 421 | 21 | 0.018 s | 0.013 s | 0.0050 s | 0.0006 s | 0.0004 s | 0.0002 s | 1.4 MiB |
| 41 | 10,333 | 82 | 1,641 | 41 | 0.061 s | 0.049 s | 0.012 s | 0.0019 s | 0.0011 s | 0.0003 s | 5.7 MiB |
| 81 | 39,853 | 162 | 6,481 | 81 | 0.25 s | 0.20 s | 0.054 s | 0.0092 s | 0.0035 s | 0.0004 s | 21 MiB |
| 161 | 156,493 | 322 | 25,761 | 161 | 0.99 s | 0.79 s | 0.20 s | 0.032 s | 0.012 s | 0.0009 s | 82 MiB |
| 321 | 620,173 | 642 | 102,721 | 321 | 3.9 s | 3.2 s | 0.71 s | 0.11 s | 0.044 s | 0.0029 s | 322 MiB |
| 641 | 2,469,133 | 1,282 | 410,241 | 641 | 16.1 s | 13.4 s | 2.7 s | 0.44 s | 0.17 s | 0.011 s | 1273 MiB |
| exponent against gates | | | | | 1.01 | 1.02 | 0.94 | 0.97 | 0.88 | 0.57 | 1.00 |

At q = 2147483629 the same sweep gives 15.8 s in total at d = 641 (`_build_ir` 12.6 s, new 3.1 s,
sweep 0.53 s, column basis 0.37 s, determinism 0.006 s, 1293 MiB), with exponents 0.99 for the
total, 0.95 for the new code, 0.99 for the sweep and 1.00 for the memory. Over the last three
points the exponents of the new code are 0.96 at q = 3 and 1.04 at q = 2147483629.

With detectors that read a single round (`--single-round`), the sweep costs the (detector, gate)
pairs that meet, about d**3 for a memory, as the DEM build of `sdim.dem` does on such detectors.
At q = 3 the sweep then takes 1.12 s at d = 321 instead of 0.11 s, with an exponent of 1.34
against the gate count, and the memory stays linear (314 MiB).

With `--model` the circuit gets circuit-level noise (an N1 after every H, RESET, T and T_INV, an N2
after every CNOT and CNOT_INV, a Z-type N1 before every M_X) and the call is `sdim.magic.model`,
which also builds the fault table and the mechanisms. The sweep then reads the unit faults too.
The two extra stages are "noise", the parser of `sdim.dem` on the noise gates, and "table", the
test for gauge shifts, the merge of lines and the CSR arrays.

    python benchmarks/bench_magic_analysis.py --model --distances 21 41 81 161 321 641 --d 3 2147483629

Measured on the same machine, at q = 3:

| d | instructions | noise gates | mechanisms | rows | entries of f | total | `_build_ir` | new | sweep | noise | table | memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 4,957 | 2,184 | 1,304 | 2,166 | 4,246 | 0.017 s | 0.0087 s | 0.0084 s | 0.0011 s | 0.0018 s | 0.0021 s | 4.8 MiB |
| 41 | 18,697 | 8,364 | 5,004 | 8,326 | 16,486 | 0.064 s | 0.034 s | 0.030 s | 0.0042 s | 0.0074 s | 0.0076 s | 17 MiB |
| 81 | 72,577 | 32,724 | 19,604 | 32,646 | 64,966 | 0.26 s | 0.14 s | 0.12 s | 0.019 s | 0.030 s | 0.031 s | 62 MiB |
| 161 | 285,937 | 129,444 | 77,604 | 129,286 | 257,926 | 1.06 s | 0.55 s | 0.51 s | 0.083 s | 0.13 s | 0.14 s | 221 MiB |
| 321 | 1,135,057 | 514,884 | 308,804 | 514,566 | 1,027,846 | 4.4 s | 2.2 s | 2.1 s | 0.28 s | 0.56 s | 0.60 s | 824 MiB |
| 641 | 4,522,897 | 2,053,764 | 1,232,004 | 2,053,126 | 4,103,686 | 18.6 s | 9.0 s | 9.5 s | 1.33 s | 2.5 s | 3.0 s | 3222 MiB |
| exponent against instructions | | | | | | 1.03 | 1.02 | 1.04 | 1.04 | 1.06 | 1.07 | 0.95 |

At q = 2147483629 the same sweep gives 20.0 s in total at d = 641 (`_build_ir` 8.8 s, new 11.2 s,
sweep 1.32 s, noise 2.6 s, table 4.3 s, 3273 MiB), with exponents 1.03 for the total, 1.05 for the
new code, 1.05 for the sweep, 1.09 for the noise stage, 1.06 for the table and 0.95 for the
memory. The table stage is slower at a large q because scaling a line to a leading 1 takes one
modular power per line. The rest of "new" is the pass over the instructions that prepares the
sweep. d = 641 is the largest point that fits the 15 GB machine comfortably: the circuit object
and the IR of `_build_ir` hold most of the memory.

On this circuit a fault rotates few axes: the table has d entries of tau, from the X faults
between T and T_INV. An X fault on a data qudit before the T layer meets both axes of its qudit,
but the data start in an X eigenstate, so its row is a gauge column and the model leaves it out
(1,024,001 such rows at d = 641).

A surface code memory with a layer of T gates about an X axis was measured in review with the
same code, up to d = 51 and 1.2 million gates, at q = 3 and q = 2147483629: exponent 1.01 for
`analyze`, 1.00 to 1.01 for the sweep and 1.00 for the memory, with gauge rows of at most one
entry. That family is not in the script.

## Rounds of T gates on one qudit

`bench_magic_rounds.py` measures `sdim.magic` on the verification circuit of
`examples/magic_state_verification.ipynb`: a qudit in T|+> checked `rounds` times, with a `T_INV`
before and a `T` after each check, at p = 0.001. Its columns are the stored entries of the fault
table and of the gauge rows (`tau_value` and `kappa_value`), the time of `sdim.magic.model`, the
time per attempted shot of `MagicSampler.sample` with post-selection, the build of an
`ExactCorrector` with its lines, and the time per shot of `correct` on union-find hypotheses and on
hypotheses drawn from the model (which hold the rotating faults), all in CPU time:

    python benchmarks/bench_magic_rounds.py --rounds 16 32 64 128 256 512 1024 --d 3 2147483629
    python benchmarks/bench_magic_rounds.py --copies 1 4 16 64 256 --d 3 2147483629

Measured on a 4-core machine, 100,000 shots, q = 3 (q = 2147483629 gives the same entries and
times within 15%):

| rounds | entries | model s | sample us | build s | correct us | drawn us |
|---|---|---|---|---|---|---|
| 128 | 259 | 0.008 | 0.903 | 0.010 | 0.675 | 0.409 |
| 256 | 515 | 0.014 | 1.302 | 0.022 | 1.125 | 0.578 |
| 512 | 1027 | 0.026 | 1.846 | 0.044 | 1.988 | 1.008 |
| 1024 | 2051 | 0.054 | 3.145 | 0.089 | 3.626 | 1.786 |

Fitted exponents in the rounds over these four sizes: entries 1.00, model 0.89, sample 0.59, build
1.03, correct 0.81, drawn 0.72 at q = 3, and 1.00, 0.88, 0.61, 1.03, 0.80, 0.72 at q = 2147483629.
Before the chain form of section 15 of `sdim/tableau/MAGIC.md` the same circuit at 512 rounds had
526,852 entries, and took 16.2 s to model, 219 us per attempted shot and 48.8 s to build the
corrector, with exponents 1.98 (entries), 3.0 (model), 2.5 (sample) and 2.9 (build). The sweep in
copies (independent states of 2 rounds) is linear before and after: exponents 1.00 (entries), 0.6
(model), 1.0 (sample), 0.9 (build) and 0.4 to 0.7 (correct) from 4 to 256 copies. On the surface code
memory with a T layer of `bench_magic_sampler.py` (d = 15, q = 3, p = 0.003, about 29 rotated axes
per shot) the sampler takes 17 to 18 us per shot in both forms.

## Exact correction after decoding

`bench_magic_dem.py --correction` times `sdim.magic.ExactCorrector` behind shepherd's union-find
decoder on the surface memory with a T layer (its docstring describes the tables):

    python benchmarks/bench_magic_dem.py --correction --code surface --distances 7 --d 3 2147483629 \
        --rates 0.002 0.005 0.01 0.02 --shots 20000

Measured in CPU time on a 2-core machine shared with other jobs, d = 7 (336 detectors), times per
shot:

| q | p | rows per shot | decode | decode with lines | read | correct | overhead |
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
correction costs 0.39 us + 0.090 us per row at q = 3 and 0.44 us + 0.085 us per row at
q = 2147483629 (exponent 0.68 overall, 0.80 from 12 rows on, rising towards 1 as the fixed cost
of reading the dense syndrome fades). On 64 copies of the magic state protocol, where the coins
survive and the elimination runs, it costs 0.75 us + 0.264 us per row at q = 3 and 0.83 us +
0.323 us per row at q = 2147483629 (exponent 0.85 to 0.86 from 8 rows on); a single fired row
already leaves 31% of the shots lossy, and 16 leave all of them lossy.

With `--ler`, the same decoders with and without the exact correction, on 100,000 exact samples
of the surface memory with its T layer at p = 0.005 (logical error rates):

    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 5 --p 0.005 --shots 100000
    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 5 --p 0.005 --shots 100000 \
        --decoder pymatching

| d | q | union-find | union-find, exact | matching | matching, exact |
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
`--correction` at p = 0.01 (50,000 shots at q = 3, 5, 7), the hypothesis holds one rotating row
on 7.4%, 8.6% and 9.1% of the shots and never two, and both decoders still predict exactly as
first order, with no lossy or outside shot. One rotating fault has, on the circuits measured here,
an offset equal to its first-order shift on the detectors and observables, so here a change needs
two read faults on a common axis. This does not hold on every circuit: on some random circuits of
the tests one read fault has a determined law whose observable part is not its first-order shift
(section 14.4 of `sdim/tableau/MAGIC.md`). On the 458 syndromes of such pairs of the tests' protocol at q = 3 whose exact
prediction differs from first order, neither decoder names a rotating row (most get one line,
of a row that rotates nothing), so both keep their first-order prediction; the exact correction
of the true pair would change it on 218 (union-find) and 210 (matching) of them. Through shepherd (`Task(..., correction="exact")`, same seeded stream for both
corrections) the surface memory above gives the same error counts with and without it.
