# Where sdim spends its time in the comparison

This profile splits every step of the comparison (`compare/`, written up in
[`COMPARISON.md`](COMPARISON.md)) into Python set-up, numba compile or cache load, and numba
kernel time, for the steps where sdim loses to stim, xtim or QuickQudits. It changes no product
code. Here q is the qudit dimension and d the code distance. (The tables and suite titles that
`compare/run.py` writes into COMPARISON.md use d for the dimension and L for the distance.)

## Scoreboard of COMPARISON.md

Every timing cell of the comparison where sdim and another tool both ran, from
`compare/results/<suite>.json` (`profile_scoreboard.py`). A cell is one tool, circuit and step,
either the warm call (the median of the timed calls) or the first call (which holds any JIT
compilation or cache load). The factor is sdim's time over the other tool's: sdim has **won**
below 0.9, **lost** above 1.1 and **tied** in between (a quiet rerun of the comparison matched
the previous one within 10% in 98% of its cells). For stim's samplers the warm call is compared
with the faster of stim's bit-packed and unpacked output, as in COMPARISON.md. Only the speed
groups are counted. Circuits are named by q and d as in this file. Every cell is listed at the
end of the appendix.

<!-- BEGIN profile:scoreboard -->
1276 cells: 246 won, 12 tied, 838 lost, 180 where only sdim has a number (the other tool has no such step or refused the circuit).

| against | step | call | cells | won | tied | lost | lost: sdim / other | won: sdim / other |
|---|---|---|---|---|---|---|---|---|
| stim | build | warm | 24 | 0 | 0 | 24 | 2.44 (repetition q=2 d=5) to 12 (rotated q=2 d=13) |  |
| stim | build | first | 24 | 0 | 0 | 24 | 2.35 (unrotated q=2 d=5) to 11.4 (unrotated q=2 d=15) |  |
| stim | dem | warm | 24 | 0 | 5 | 19 | 1.11 (unrotated q=2 d=13) to 19.7 (repetition q=2 d=3) |  |
| stim | dem | first | 24 | 0 | 0 | 24 | 1.2 (rotated q=2 d=21) to 1.08e+03 (repetition q=2 d=3) |  |
| stim | frame_compile | warm | 24 | 0 | 0 | 24 | 126 (repetition q=2 d=3) to 932 (unrotated q=2 d=17) |  |
| stim | frame_compile | first | 24 | 0 | 0 | 24 | 180 (repetition q=2 d=5) to 685 (unrotated q=2 d=17) |  |
| stim | frame_sample | warm | 24 | 0 | 0 | 24 | 1.41 (repetition q=2 d=3) to 9.85 (unrotated q=2 d=17) |  |
| stim | frame_sample | first | 24 | 0 | 0 | 24 | 110 (repetition q=2 d=3) to 2.34e+03 (repetition q=2 d=17) |  |
| stim | dem_compile | warm | 24 | 0 | 0 | 24 | 4.48 (unrotated q=2 d=17) to 27.1 (repetition q=2 d=3) |  |
| stim | dem_compile | first | 24 | 0 | 0 | 24 | 3.19 (unrotated q=2 d=17) to 141 (repetition q=2 d=3) |  |
| stim | dem_sample | warm | 24 | 24 | 0 | 0 |  | 0.283 (unrotated q=2 d=5) to 0.525 (unrotated q=2 d=3) |
| stim | dem_sample | first | 24 | 18 | 1 | 5 | 1.28 (unrotated q=2 d=3) to 4.77 (repetition q=2 d=3) | 0.137 (rotated q=2 d=21) to 0.599 (repetition q=2 d=33) |
| stim | decoder_compile | warm | 24 | 0 | 0 | 24 | 8.3 (unrotated q=2 d=5) to 24.5 (repetition q=2 d=101) |  |
| stim | decoder_compile | first | 24 | 0 | 0 | 24 | 7.36 (unrotated q=2 d=9) to 67.8 (repetition q=2 d=3) |  |
| stim | decode | warm | 24 | 0 | 0 | 24 | 2.9 (unrotated q=2 d=13) to 12.6 (rotated q=2 d=3) |  |
| stim | decode | first | 24 | 0 | 0 | 24 | 1.92 (rotated q=2 d=21) to 37.9 (repetition q=2 d=5) |  |
| xtim | build | warm | 38 | 0 | 0 | 38 | 2.49 (unrotated q=2 d=5) to 11.3 (unrotated q=2 d=11) |  |
| xtim | build | first | 38 | 0 | 0 | 38 | 2.16 (unrotated q=2 d=9) to 6.63 (rotated q=2 d=15) |  |
| xtim | dem | warm | 38 | 0 | 0 | 38 | 2.71 (rotated q=2 d=19) to 16.5 (repetition q=2 d=3) |  |
| xtim | dem | first | 38 | 0 | 0 | 38 | 3.18 (rotated q=2 d=19) to 234 (repetition q=2 d=3) |  |
| xtim | frame_compile | warm | 38 | 0 | 0 | 38 | 1.78 (rotated q=2 d=19) to 7.9 (repetition q=2 d=9) |  |
| xtim | frame_compile | first | 38 | 0 | 0 | 38 | 2 (rotated q=2 d=19) to 19.8 (repetition q=2 d=3) |  |
| xtim | frame_sample | warm | 38 | 0 | 0 | 38 | 2.21 (repetition q=2 d=3) to 141 (repetition q=2 d=81) |  |
| xtim | frame_sample | first | 38 | 0 | 0 | 38 | 26.8 (rotated q=2 d=3) to 251 (repetition q=2 d=27) |  |
| xtim | dem_compile | warm | 38 | 0 | 0 | 38 | 1.7 (rotated q=2 d=19) to 17.2 (repetition q=2 d=3) |  |
| xtim | dem_compile | first | 38 | 0 | 0 | 38 | 1.93 (rotated q=2 d=19) to 47.2 (repetition q=2 d=3) |  |
| xtim | dem_sample | warm | 38 | 0 | 0 | 38 | 2.29 (repetition q=2 d=3) to 16.2 (repetition q=2 d=81) |  |
| xtim | dem_sample | first | 38 | 1 | 0 | 37 | 1.98 (rotated q=2 d=13) to 5.35 (repetition q=2 d=3) | 0.384 (unrotated q=2 d=5) to 0.384 (unrotated q=2 d=5) |
| quickqudits | build | warm | 26 (3 sdim only) | 4 | 0 | 19 | 1.16 (unrotated q=3 d=7) to 2.43 (repetition q=3 d=5) | 0.0123 (rotated q=1031 d=5) to 0.694 (rotated q=127 d=5) |
| quickqudits | build | first | 26 (3 sdim only) | 23 | 0 | 0 |  | 0.00536 (repetition q=3 d=3) to 0.265 (rotated q=3 d=13) |
| quickqudits | tableau_run | warm | 26 | 26 | 0 | 0 |  | 0.0248 (rotated q=2147483629 d=5) to 0.307 (repetition q=3 d=3) |
| quickqudits | tableau_run | first | 26 | 5 | 5 | 16 | 1.1 (rotated q=3 d=3) to 1.83 (repetition q=3 d=13) | 0.285 (rotated q=3 d=13) to 0.885 (unrotated q=3 d=7) |
| quickqudits | dem | warm | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
| quickqudits | dem | first | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
| quickqudits | frame_compile | warm | 26 (3 sdim only) | 23 | 0 | 0 |  | 0.000922 (rotated q=1031 d=5) to 0.694 (repetition q=3 d=3) |
| quickqudits | frame_compile | first | 26 (3 sdim only) | 17 | 0 | 6 | 1.19 (repetition q=3 d=13) to 25.4 (repetition q=3 d=3) | 0.00325 (rotated q=1031 d=5) to 0.772 (rotated q=3 d=5) |
| quickqudits | frame_sample | warm | 31 (3 sdim only) | 28 | 0 | 0 |  | 0.000407 (rotated q=1031 d=5) to 0.0513 (rotated q=1000003 d=5) |
| quickqudits | frame_sample | first | 31 (3 sdim only) | 23 | 0 | 5 | 2.4 (rotated q=2147483629 d=5) to 7.63 (rotated q=3 d=5) | 0.000923 (rotated q=1031 d=5) to 0.725 (repetition q=3 d=3) |
| quickqudits | measure_sample | warm | 31 (3 sdim only) | 28 | 0 | 0 |  | 0.000453 (rotated q=1031 d=5) to 0.0659 (rotated q=2147483629 d=5) |
| quickqudits | measure_sample | first | 31 (3 sdim only) | 26 | 1 | 1 | 2.03 (repetition q=3 d=3) to 2.03 (repetition q=3 d=3) | 0.00117 (rotated q=1031 d=5) to 0.676 (rotated q=3 d=3) |
| quickqudits | dem_compile | warm | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
| quickqudits | dem_compile | first | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
| quickqudits | dem_sample | warm | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
| quickqudits | dem_sample | first | 26 (26 sdim only) | 0 | 0 | 0 |  |  |
<!-- END profile:scoreboard -->

In short: sdim loses every step to stim and xtim except the DEM sampler against stim (24 of 24
warm cells won, by 1.9 to 3.5 times). Against QuickQudits it wins almost every warm cell and
loses only circuit building at small q (19 cells, 1.16 to 2.43 times) and some first calls
(tableau run, frame compile and frame sample). The steps profiled below are therefore build,
dem, frame_compile, frame_sample, dem_compile, decoder_compile and decode, plus dem_sample
against xtim.

## How it was measured

- Circuits: the rotated surface code memory of `compare/circuits.py`, d rounds at distance d,
  at q = 2 and q = 3, d = 5, 11 and 21. Noise is dep with p = 0.001, the circuit of the stim
  suite and of xtim's dep rows. The xtim suite also runs a biased circuit (eta = 10) at q = 2,
  which this profile measures at d = 5, 11 and 19 (xtim's largest). The QuickQudits suite's
  circuit (noise dep1, fresh ancillas every round) is not used at q = 3: it stops at d = 13 in
  the comparison, and at d = 21 its frame_compile passed 2.5 GiB of resident memory within 3 s
  and was stopped.
- Calls: `profile_steps.py` calls sdim exactly as `compare/adapters/sdim_adapter.py` does, in
  the harness order, in one process per configuration, with `NUMBA_NUM_THREADS=1` and the other
  thread variables of the harness set to 1.
- Warm calls: one untimed call, then the median of 7 calls with the minimum and maximum. The
  per-shot steps use a batch of about 0.5 s, at least 1024 shots.
- Kernel time: every numba dispatcher that sdim and shepherd hold as a module attribute is
  replaced by a Python wrapper named `JIT:<kernel>`, and cProfile then separates the kernel
  calls from the Python around them. "Python and libraries" is the warm median less the kernel
  time. It includes NumPy, PyMatching and the interpreter. The kernel time comes from 7
  profiled calls and the warm median from 7 calls without the profiler, so the kernel share is
  capped at 100%. A step that is all kernel, such as dem_sample, shows 100% even where the two
  medians differ by a few percent.
- Batches: frame_sample and dem_sample grow their batch as the harness does (up to about 0.5 s
  here, 1 s in the harness), and the d = 21 frame_sample batch is 1024 shots here against the
  harness's 4096. decode draws a pool of 2^14 shots from the DEM sampler, where the adapter
  draws about 200 MB divided by the detector count (21,000 shots at d = 21, 1.6 million at
  d = 5), so the decode rows use smaller batches than the comparison.
- Spread: each min - max range is within one run on one machine. A review rerun on another
  container came out 10 to 25% faster, so compare factors within this file, not raw times
  across machines.
- First calls: 5 fresh processes per configuration with a filled numba cache (what the
  comparison's first-call cells measured, since the cache was filled by earlier runs), and 5
  with an empty `NUMBA_CACHE_DIR` (a fresh install, or the first run after a source change).
  Every outermost `Dispatcher.compile` call is timed. That covers numba's compile and its load
  from the on-disk cache.
- `profile_frame_slope.py` fits the frame sampler's time per call as a fixed part plus a part
  per shot. `profile_build_gc.py` times circuit building with a `gc.callbacks` hook, under
  Python 3.12.3 (the comparison's Python) and 3.13.
- `profile_reference.py stim` runs the stim adapter's own steps on this machine (table at the
  end of the appendix). Factors quoted "in COMPARISON.md" are from that file's machine. On this
  machine stim's samplers and decoder are 3 to 4 times slower at d = 5 and 11 than in
  COMPARISON.md (frame_sample 12.4 us against 3.45 us at d = 11), while sdim's times are close
  to it, and at d = 21 both agree. The cause was not found, so the ranked list gives both
  factors where they differ.
- Machine: Intel Xeon at 2.1 GHz with AVX-512, 4 cores visible, Python 3.13.18, numba 0.68.1,
  NumPy 2.5.3. One profile ran at a time, with a load average of 1 to 2.

The raw output is in `profile_results/`, and `profile_report.py profile_results` prints the
tables in the appendix from it. `python benchmarks/profile_run.py` reruns every script above in
fresh processes and rewrites this file's tables and scoreboard, in about 25 minutes on 2 cores.
`--quick` runs d = 5 only, once each, into `profile_results_quick/`, and `--report-only` only
rewrites the tables. `profile_imports.py` writes `profile_results/imports.json` and is run by
hand.

## What the profile shows

### The q-dependence is nil

At q = 3 every step splits like q = 2 within the noise of the measurement. The one exception
is decode, where the binarized matching takes more passes at q = 3 (127 us against 26 us per
shot at d = 11). No candidate fix below has a cost in q.

### build

Building the circuit is pure Python: `Circuit.add_gates` (circuit.py:310) takes 30 to 68% of
the own time, then `add_gate`, the `dict.copy` of every gate's arguments and object creation.
sdim makes one operation object per target, 146,414 of them at d = 21, about 293,000 objects
that the garbage collector tracks.

Those objects explain why the median sits far above the minimum in COMPARISON.md (for example
85.6 ms median against 21.7 ms minimum at d = 13). Python's full collection (generation 2)
walks every tracked object, about 218,000 left by `import sdim` (cirq, sympy, numba) plus the
circuits alive at that moment. A build allocates enough to trigger one in most calls, so each
such call pays the whole heap. Under Python 3.12.3:

| d | median | min - max | calls with a full collection | full collection (median) | gc disabled |
|---|---|---|---|---|---|
| 5 | 1.79 ms | 1.23 ms - 2.14 ms | 0 of 15 | - | 1.22 ms |
| 11 | 14.2 ms | 11.7 ms - 131 ms | 6 of 15 | 77.1 ms | 11.8 ms |
| 13 | 96.5 ms | 23.4 ms - 133 ms | 9 of 15 | 77.9 ms | 18.1 ms |
| 21 | 340 ms | 274 ms - 456 ms | 15 of 15 | 228 ms | 62.1 ms |

An earlier run of the same probe, during the sweep, gave the same pattern with longer
collections (d = 13: median 174 ms, 9 of 15 calls with a full collection of 142 ms, 28 ms with
the collector off). How long a collection takes depends on what else is alive, so the median
moves between runs while the minimum does not.

Python 3.13 raises the young-generation threshold from 700 to 2000, so fewer calls pay (4 of
15 at d = 13 in a probe run that is not saved), but at d = 21 the warm median is still 354 ms
against 68 ms with the collector off (`warm-q2-d21-dep.json`: 14 full collections in 3.2 s
over the timed calls). In a one-off check under 3.12, `gc.freeze()` after the import cut the
d = 21 build from 384 ms to 187 ms. The rest is the circuit's own objects.

### The biased circuits of the xtim suite

The biased circuits (eta = 10, d = 5, 11, 19) split like the dep ones, with two additions: the
frame set-up spends 9 to 16% in `_pauli_table_noise` (program.py:3297), which builds the
per-Pauli tables, and the DEM build 6 to 8% in `_noise_rows` (dem.py:5104). The decoder compile
adds `_decompose` (15 to 18%), and its first call with an empty cache compiles `_expand_lines`
(1.1 s). At d = 19, frame_sample takes 751 us per shot in a 1024-shot batch, of which the
kernels are 200 us. Against xtim (COMPARISON.md: 2.39 us at d = 19) no change of the frame
kernel alone is enough, as the frame_sample section explains.

### dem

`DetectorErrorModel.from_circuit` is 96% Python. The kernel (`_backward_kernel`) is 4%. The
largest parts are the `eval` of one detector expression per detector (17%, the same
`_compile_detector` that the frame sampler calls), `generators` (dem.py:5380, 10%), `_compile`
(dem.py:5425, 8%) and `_build_ir` (program.py:3187, 7%). sdim ties stim at d = 21 and loses at
small d: 8.1 ms against 3.75 ms in COMPARISON.md at d = 5.

### frame_compile and frame_sample

`Program(c).sample_detectors(1)` is 80 to 93% Python: `_build_ir` 20 to 25%, the detector
`eval` 12 to 16%, `_run_tableau` 17% (the reference shot), list appends and
`_event_probability_mode`. The kernels are 6 to 20%, and at d = 21 most of that is
`_run_kernel`, the reference shot on the tableau (144 ms).

`program.sample_detectors(n)` repeats the reference shot and the IR build in every call. With
time = fixed + slope * shots fitted over four batch sizes at q = 2:

| d | detectors | fixed per call | per shot | per detector-shot |
|---|---|---|---|---|
| 5 | 120 | small (the fit gives 29 ms, with batches of up to a million shots) | 1.29 us | 10.7 ns |
| 11 | 1320 | 83 ms | 14.9 us | 11.3 ns |
| 21 | 9240 | 785 ms | 141 us | 15.2 ns |

The harness caps a batch at 2^28 values, which is 4096 shots at d = 21. The fixed part is then
about 190 us of every shot, more than half of the 238 us in COMPARISON.md. At d = 5 and 11 the
batch is large, so there the cost is the kernel: `_frame_ops` 47 to 70% and `_linear_targets`
(the detector sums) 16 to 32%.

Per shot, sdim keeps an int64 X and Z entry per qudit and an int32 record per measurement, and
each gate does a modular add per entry over a block of 64 to 4096 shots. stim keeps one bit per
shot in 256-bit words and does one XOR per word, which is 3.6 ns per detector-shot against
sdim's 11 to 15 ns at d = 21. xtim's frame sampler works differently: it draws each noise
channel as one mechanism and XORs a precomputed, bit-packed detector mask, so its cost follows
the faults that fire, not gates times shots. That gives 36 to 47 ns per shot at d = 5 in
COMPARISON.md, below stim's 413 ns and below sdim's own DEM sampler (104 to 148 ns). A packed
frame kernel can approach stim. Reaching xtim needs fault-to-detector sampling, which draws
different random numbers and so has to be opt-in.

### dem_compile

`dem.compile_sampler(seed).sample(1)` is 97% Python: `_flatten` (dem.py:1487) and the generator
expressions and `np.fromiter` calls over the mechanism dicts at dem.py:1514 and 1519. The
`_sample_chunks` kernel is 3%.

### dem_sample

sdim wins against stim here. The kernel is 99 to 100% of the time, at 0.9 to 1.4 ns per
detector-shot with one byte per detector. xtim's bit-packed sampler is 7.8 to 16 times faster in
COMPARISON.md.

### decoder_compile

`Decoder.create("pymatching").compile_decoder_for_dem(dem)` is 98 to 100% Python:
`to_generator_lines` (dem.py:1372) with `_generator_lines`, `_reduced_basis` and
`_insert_reduced`, then `_canonical` and `_decompose` in
`shepherd/decoders/pymatching_binarized_qudit_syndromes.py`, then PyMatching's `add_edge`. It
takes 1.84 s at d = 21 here, against 207 ms for stim's `detector_error_model` plus
PyMatching's `from_detector_error_model` on this machine (COMPARISON.md: 1.58 s against
148 ms).

### decode

`decoder.decode_shots(dets)` loops in Python over the shots: one `decode_to_edges_array` call
per shot, whose wrapper reads PyMatching's `num_detectors` property twice (37% of the time at
d = 5), plus `np.array` and `nonzero` per shot. The `_fired_rows` and `_lift_pass` kernels are 12
to 27% at q = 2. The stim side calls `decode_batch` once with bit-packed shots.

### decode with many fired detectors

`bench_decoder_stages.py` splits the default matching decoder's time at q = 2 and decodes the same shots with
PyMatching on bit-packed rows. One core of a 4-core Xeon at 2.1 GHz, sdim 2.0.0, PyMatching 2.4.0, rotated
surface code, p = 0.001 and r = d unless the name says otherwise. Times are in us per shot.

| Cell | Fired, mean / most | sdim | PyMatching | Ratio | Solved by sdim | Solver | PyMatching's graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| d = 11 | 22.5 / 61 | 2.89 | 5.38 | 0.54 | 95% | 2.26 | 0.55 |
| d = 21 | 167 / 255 | 41.5 | 55.7 | 0.74 | 75% | 24.6 | 19.1 |
| d = 5, r = 1,000 | 378 / 502 | 194 | 168 | 1.16 | 0% | 17.8 | 174 |
| d = 3, r = 5,000 | 552 / 680 | 297 | 239 | 1.24 | 0% | 37.3 | 260 |
| d = 11, biased noise | 24.8 / 60 | 7.97 | 6.76 | 1.18 | 0% | 0.62 | 6.87 |
| d = 11, p = 0.01 | 193 / 262 | 134 | 130 | 1.04 | 0% | 2.09 | 132 |

sdim wins where its own solver (`_certify.presolve`) proves the prediction of a shot, and that solver gets
nothing in the four lost cells. Every shot then goes to PyMatching, so the best possible result is a tie, and
the time before and after that call makes it a loss. The solver fails for three different reasons:

1. Long circuits. It takes shots of at most 256 fired detectors. Its 18 and 37 us there only pack the
   detector bytes to bits, which PyMatching's input already is. The shot itself is easy, since far
   apart faults do not interact.
2. Biased noise. The observables are no longer the difference of a mask per detector, and the solver then
   takes only shots that it matches wholly to the boundary. Almost every shot has a pair.
3. p = 0.01. The fired detectors form large clusters. Above 8 events the solver guesses a matching
   greedily and looks for shares without blossoms, which almost never proves a cluster of this size.

It also asks for more than it needs. It leaves a shot with two best corrections to PyMatching even when both
move the observables in the same way.

`sdim._native.decode_match` replaces it. It solves the matching exactly, with blossoms and for any number of
fired detectors, and leaves to PyMatching only the shots where corrections of the same least weight move the
observables differently. On the same machine and shots:

| Cell | sdim before | sdim | PyMatching | Ratio | Solved by sdim |
|---|---:|---:|---:|---:|---:|
| repetition, d = 9 | 0.059 | 0.033 | 0.131 | 0.25 | 100% |
| d = 3 | 0.029 | 0.019 | 0.061 | 0.31 | 100% |
| d = 5 | 0.19 | 0.148 | 0.410 | 0.36 | 100% |
| d = 11 | 2.89 | 2.28 | 5.27 | 0.43 | 100% |
| d = 21 | 41.5 | 20.0 | 53.2 | 0.38 | 100% |
| d = 5, r = 1,000 | 194 | 41.5 | 150 | 0.28 | 100% |
| d = 3, r = 5,000 | 297 | 51.8 | 240 | 0.22 | 100% |
| d = 11, biased noise | 7.97 | 2.70 | 6.53 | 0.41 | 100% |
| d = 11, p = 0.01 | 134 | 51.7 | 129 | 0.40 | 99.98% |

### union find at q > 2

`bench_union_find_kernels.py` decodes the same shots with the numba kernel and with sdim's native kernel
(`sdim._native.decode_growth`), in both run orders. The decoder is `union_find` in every row. One core of a 4-core
Xeon at 2.1 GHz, rotated surface code, p = 0.001 and r = d, median of 5 runs, us per shot:

| q | d | Fired, mean | numba | native | Logical error rate |
|---:|---:|---:|---:|---:|---:|
| 2 | 11 | 22.6 | 18.1 | 5.32 | 0 of 6,966 |
| 3 | 3 | 0.3 | 0.35 | 0.11 | 0.00093 |
| 3 | 5 | 2.1 | 2.16 | 0.66 | 0.00021 |
| 3 | 11 | 26.6 | 23.4 | 6.96 | 0 of 7,417 |
| 3 | 21 | 196.9 | 215 | 64.9 | 0 of 664 |
| 5 | 11 | 30.2 | 28.2 | 9.17 | 0 of 6,033 |
| 7 | 11 | 31.8 | 34.4 | 10.1 | 0 of 4,965 |
| 65537 | 11 | 35.7 | 32.8 | 10.9 | 0 of 4,411 |
| 2147483629 | 11 | 36.2 | 31.8 | 10.5 | 0 of 4,012 |

At q = 3 and d = 11 the numba kernel spends about 4 us on the validity tests, 5 on the last elimination of each
cluster and 7 on the choice among its solutions, and 3 more go to the scan for fired detectors. These are the
differences when a stage runs twice, so they are rough. The first three work on a dense matrix, although an edge
on two detectors has two entries in its column. The native kernel keeps one factor per detector instead. A
cluster is then valid when a weighted sum of its values is 0, and a solution is read off a spanning tree.

At higher noise most shots have a cluster above `max_cluster_cells`, which the numba kernel eliminates in sparse
form and the native kernel treats like any other. d = 11, same machine:

| q | p | Fired, mean | numba | native | Logical error rate |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.005 | 123.8 | 370 | 78.2 | 0.0097 (411 shots) |
| 5 | 0.005 | 141.3 | 529 | 110 | 0.017 (287 shots) |
| 3 | 0.01 | 231.0 | 1,920 | 318 | 0.37 (200 shots) |
| 5 | 0.01 | 262.1 | 2,890 | 504 | 0.47 (200 shots) |

At p = 0.001 a larger q costs more mostly because more detectors fire: the native time per fired detector is 0.26 us at q = 3 and
0.29 to 0.32 us from q = 5 on.

### First calls and imports

`profile_imports.py` times each import alone in 5 fresh processes (median, min - max) and
reads the slowest packages under `import sdim` from `python -X importtime`. Its output is
`profile_results/imports.json`.

| import | time |
|---|---|
| `import sdim` | 1.44 s (1.33 s - 3.82 s). `-X importtime`: `sdim.circuit_io` 1.45 s, of which `sdim.unitary` and cirq 0.98 s |
| `import cirq` alone | 1.28 s |
| `import matplotlib.pyplot` alone | 0.35 s |
| `import sympy` alone | 0.24 s |
| `import numba` alone | 0.23 s |
| `import shepherd.decoder` alone | 86 ms (1 ms after sdim, inside `profile_steps.py first`) |
| `import stim` | 6.8 ms |
| `import pymatching` | 0.33 s |

With a filled cache, loading the kernels costs about 0.17 s per process: `_backward_kernel`
106 ms in dem, 11 to 12 kernels in 43 ms in frame_compile, 8 ms in decode, 4.5 ms in
dem_compile and 3 ms in decoder_compile. The rest of each first call is the warm call plus
first-touch costs. frame_sample's first call is a reference shot on a new `Program`
(0.68 s at d = 21).

With an empty cache the first process compiles for about 21 s: frame_compile 14.5 to 15.4 s
(`_run_kernel` 8.2 to 10.9 s, `_frame_ops` 2.8 to 3.7 s), dem 1.7 to 1.9 s, dem_compile 1.6 to
2.5 s, decode 1.1 to 1.2 s and decoder_compile 0.22 to 0.28 s. None of this depends on q or d.

## Ranked candidate fixes

Payoff is the measured time the fix removes, at q = 2 and d = 21 unless noted, on this machine.
Factors are sdim / stim before and after (estimated from the removed time), and each names its
source: "here" is this machine, otherwise COMPARISON.md at the same d. The xtim and QuickQudits
factors follow the same causes.

| rank | step | candidate fix | payoff | factor before -> after | group |
|---|---|---|---|---|---|
| 1 | decoder_compile | Build PyMatching's edges and the line lift in numba (or straight from the mechanisms at q = 2), not in Python loops over generator lines | about 1.6 s at d = 21 (0.18 s at d = 11, 12 ms at d = 5). Derived as sdim's warm time less stim's on this machine (1.84 s - 0.21 s), which assumes the edges can be built as fast as PyMatching builds them from stim's DEM | at d = 21: 8.9 here, 10.7 in COMPARISON.md, -> about 1 if the assumption holds | compile and set-up |
| 2 | frame_sample | Keep the reference shot and the frame IR on the `Program` between `sample_detectors` calls | 785 ms per call, about 190 us per shot at the 4096-shot batch (83 ms per call at d = 11) | at d = 21 in COMPARISON.md: 9.46 against stim's faster form (unpacked, 25.1 us), 7.07 against bit-packed (33.6 us). Taking off the fixed share measured here (58% at a 4096-shot batch) leaves about 100 us, so about 4 and about 3 | compile and set-up |
| 3 | frame_sample | Packed shots: bit-sliced frames with XOR over machine words at q = 2, bit planes at small odd q | about 110 us per shot at d = 21, 12 us at d = 11, 1 us at d = 5 | against stim's faster form after rank 2: 2.2 at d = 5, 3.21 at d = 11 (COMPARISON.md), about 4 at d = 21 (above), -> about 1. Here: 3.3, 1.3 and 4.0 (141 us against 35.2 us). Against xtim (COMPARISON.md, 20 to 69) not enough | packed sampling |
| 4 | frame_compile | Build the frame IR and detector programs in numba or C++, without `eval` per detector | about 0.6 s of 0.77 s at d = 21 (Python share 81%) | at d = 21: 725 here (0.77 s against 1.06 ms), 909 in COMPARISON.md (932 is its worst cell) -> about 160 here, since the reference-shot kernel (144 ms) remains | compile and set-up |
| 5 | frame_compile | A faster reference shot (native, or the frame simulator without the tableau for circuits that start in a basis state) | about 0.14 s | needed with rank 4 to come near stim's 0.8 ms | compile and set-up, native |
| 6 | build | No per-target Python objects (batch append into arrays), so the full collection has nothing to walk, or `gc.freeze()` after import as a stop-gap | 228 to 290 ms (gc) at d = 21, 78 to 142 ms at d = 13 under Python 3.12 | at d = 21: 13.2 here (354 ms against 26.8 ms) -> about 2.5 (68 ms with gc off). COMPARISON.md: 8.72 at d = 21, 12 at d = 13 (its worst cell) | circuit construction |
| 7 | build | Batch append with array storage on top of rank 6 | the remaining 40 to 50 ms of Python per-op work at d = 21 | 2.3 -> below 1 | circuit construction |
| 8 | decode | `decode_batch` on the whole batch at q = 2, and a bulk lift at q > 2 | about 150 us per shot at d = 21, 2.8 us at d = 5 | 3.23 at d = 21 and 8.94 at d = 5 in COMPARISON.md (3.7 and 8.28 here) -> about 1 (same PyMatching) | batch decoding |
| 9 | first call, all steps | Import cirq, sympy and matplotlib lazily | about 1.2 s per process | sdim's import 1.44 s against stim's 6.8 ms, both here | first-call cost |
| 10 | first call, all steps | Ahead-of-time compiled kernels, or native kernels (no numba compile or cache load) | about 21 s in a process with an empty cache, 0.17 s with a filled one | dem's first call loses its cache load, 105 to 118 ms at every size here (`_backward_kernel` 106 ms at q2-d21-dep), and frame_compile's first call loses 43 ms | first-call cost |
| 11 | dem_compile | Flatten the mechanisms from arrays (or in numba), not from per-mechanism dicts | about 90 ms of 97 ms at d = 21 | at d = 21: 4.32 here, 4.54 in COMPARISON.md -> below 1 | compile and set-up |
| 12 | dem | The set-up of `from_circuit` in numba, with the detector parse shared with frame_compile | about 0.4 s at d = 21, 5 ms at d = 5 | at d = 5: 1.69 here, 1.87 in COMPARISON.md -> below 1 | compile and set-up |
| 13 | dem_sample | The same packing for the DEM sampler | about 130 ns of 148 ns per shot at d = 5 (biased), 1.4 us of 1.6 us at d = 11, from xtim's times | already wins against stim, 7.8 to 16 -> about 1 against xtim | packed sampling |

Order by total payoff in seconds: compile and set-up (ranks 1, 2, 4, 5, 11, 12), then packed
sampling (ranks 3 and 13, the largest factor left once set-up is fixed), circuit construction
(ranks 6 and 7), batch decoding (rank 8), and first-call cost (ranks 9 and 10).

Where the cell stays lost after these fixes, measured from this profile:

- frame_compile: stim's whole compile is 0.8 ms at d = 21. sdim's reference shot on the tableau
  alone is 144 ms, so the cell needs a native or tableau-free reference shot.
- frame_sample against xtim: xtim samples faults, not gate layers (above). A packed frame kernel
  ties stim at best.
- decode: both sides call PyMatching, so a tie is the honest best unless sdim's decoder is
  faster at equal accuracy.

This profile changes no product code. Seeded outputs are unchanged.

## Appendix: tables

The tables below are the output of `python benchmarks/profile_report.py benchmarks/profile_results`.
Tags name q, d and the noise model.

<!-- BEGIN profile:tables -->
#### q2-d11-biased

Warm calls, 1320 detectors, 13306 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 22.3 ms (18.1 ms - 198 ms) | 0 ns | 22.3 ms | 0% | `add_gates` circuit.py:310 32%, `add_gate` circuit.py:153 9%, `<method 'copy' of 'dict' objects>` builtin 8% |
| dem | 118 ms (111 ms - 141 ms) | 4.15 ms | 114 ms | 4% | `<built-in method builtins.eval>` builtin 11%, `_noise_rows` dem.py:5104 7%, `generators` dem.py:5380 7% |
| frame_compile | 124 ms (112 ms - 272 ms) | 8.28 ms | 116 ms | 7% | `_build_ir` program.py:3187 16%, `_pauli_table_noise` program.py:3297 12%, `<built-in method builtins.eval>` builtin 11% |
| frame_sample | 19 us (15 us - 21.6 us) | 15.3 us | 3.74 us | 80% | `JIT:_frame_ops` <numba>:1 46%, `JIT:_linear_targets` <numba>:1 13%, `_build_ir` program.py:3187 6% |
| dem_compile | 10.5 ms (10.3 ms - 12.3 ms) | 416 us | 10.1 ms | 4% | `<built-in method numpy.fromiter>` builtin 20%, `_flatten` dem.py:1487 18%, `<genexpr>` dem.py:1514 13% |
| dem_sample | 1.57 us (1.56 us - 1.91 us) | 1.57 us | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:298 0%, `sample` dem.py:2828 0% |
| decoder_compile | 211 ms (196 ms - 349 ms) | 3.79 ms | 207 ms | 2% | `_canonical` pymatching_binarized_qudit_syndromes.py:95 26%, `_decompose` pymatching_binarized_qudit_syndromes.py:763 15%, `add_edge` matching.py:668 8% |
| decode | 23.4 us (22.5 us - 24.5 us) | 6.38 us | 17 us | 27% | `JIT:_fired_rows` <numba>:1 29%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 20%, `<built-in method numpy.array>` builtin 17% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.19 s (1.05 s - 1.21 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 22.7 ms (20.4 ms - 34.2 ms) | 0 ns | 22.7 ms | 0 (0) |  |
| dem | 250 ms (242 ms - 287 ms) | 114 ms | 137 ms | 1 (1) | `_backward_kernel` 114 ms |
| frame_compile | 305 ms (283 ms - 341 ms) | 45.6 ms | 259 ms | 11 (11) | `_run_kernel` 12.4 ms, `_frame_ops` 8.15 ms |
| frame_sample | 109 ms (97.2 ms - 139 ms) | 0 ns | 109 ms | 0 (0) |  |
| dem_compile | 25.4 ms (21.3 ms - 26.7 ms) | 5.46 ms | 19.9 ms | 1 (1) | `_sample_chunks` 5.46 ms |
| dem_sample | 536 us (507 us - 637 us) | 0 ns | 536 us | 0 (0) |  |
| decoder_compile | 231 ms (214 ms - 251 ms) | 7.71 ms | 223 ms | 2 (2) | `_expand_lines` 4.62 ms, `_inverses` 2.95 ms |
| decode | 14.9 ms (14.6 ms - 18.3 ms) | 8.02 ms | 6.84 ms | 2 (2) | `_lift_pass` 4.8 ms, `_fired_rows` 3.31 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.22 s (1.15 s - 1.25 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 24.5 ms (21 ms - 25.5 ms) | 0 ns | 24.5 ms | 0 (0) |  |
| dem | 1.99 s (1.89 s - 2.13 s) | 1.77 s | 213 ms | 1 (0) | `_backward_kernel` 1.77 s |
| frame_compile | 15.25 s (14.79 s - 15.45 s) | 15.12 s | 123 ms | 11 (0) | `_run_kernel` 8.53 s, `_frame_ops` 3.08 s |
| frame_sample | 108 ms (104 ms - 118 ms) | 0 ns | 108 ms | 0 (0) |  |
| dem_compile | 1.70 s (1.48 s - 1.77 s) | 1.67 s | 32.4 ms | 1 (0) | `_sample_chunks` 1.67 s |
| dem_sample | 573 us (494 us - 653 us) | 0 ns | 573 us | 0 (0) |  |
| decoder_compile | 1.88 s (1.64 s - 2.03 s) | 1.38 s | 498 ms | 2 (0) | `_expand_lines` 1.27 s, `_inverses` 116 ms |
| decode | 1.06 s (1.04 s - 1.17 s) | 1.05 s | 7.4 ms | 2 (0) | `_lift_pass` 807 ms, `_fired_rows` 255 ms |

#### q2-d11-dep

Warm calls, 1320 detectors, 7592 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 13.9 ms (10.9 ms - 186 ms) | 0 ns | 13.9 ms | 0% | `add_gates` circuit.py:310 36%, `add_gate` circuit.py:153 11%, `<method 'copy' of 'dict' objects>` builtin 8% |
| dem | 84.8 ms (80.7 ms - 103 ms) | 3.38 ms | 81.4 ms | 4% | `<built-in method builtins.eval>` builtin 14%, `generators` dem.py:5380 13%, `_compile` dem.py:5425 8% |
| frame_compile | 90.1 ms (83.2 ms - 213 ms) | 8.39 ms | 81.7 ms | 9% | `_build_ir` program.py:3187 25%, `<built-in method builtins.eval>` builtin 16%, `<method 'append' of 'list' objects>` builtin 9% |
| frame_sample | 16.7 us (15.4 us - 18.3 us) | 13.8 us | 2.9 us | 83% | `JIT:_frame_ops` <numba>:1 47%, `_build_ir` program.py:3187 21%, `JIT:_linear_targets` <numba>:1 16% |
| dem_compile | 12.1 ms (11.1 ms - 14.4 ms) | 376 us | 11.7 ms | 3% | `<built-in method numpy.fromiter>` builtin 21%, `_flatten` dem.py:1487 19%, `<genexpr>` dem.py:1519 14% |
| dem_sample | 1.2 us (1.16 us - 1.71 us) | 1.2 us | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:297 0%, `sample` dem.py:2828 0% |
| decoder_compile | 205 ms (162 ms - 373 ms) | 100 us | 204 ms | 0% | `to_generator_lines` dem.py:1372 21%, `_reduced_basis` dem.py:7376 9%, `_generator_lines` dem.py:7481 9% |
| decode | 25.8 us (23.4 us - 26.4 us) | 6.39 us | 19.4 us | 25% | `JIT:_fired_rows` <numba>:1 29%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 21%, `<built-in method numpy.array>` builtin 17% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.17 s (1.16 s - 1.26 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 19.4 ms (18.3 ms - 20.6 ms) | 0 ns | 19.4 ms | 0 (0) |  |
| dem | 221 ms (208 ms - 251 ms) | 108 ms | 112 ms | 1 (1) | `_backward_kernel` 108 ms |
| frame_compile | 266 ms (260 ms - 300 ms) | 43.7 ms | 223 ms | 11 (11) | `_run_kernel` 12.4 ms, `_frame_ops` 7.82 ms |
| frame_sample | 83.8 ms (82.7 ms - 89.7 ms) | 0 ns | 83.8 ms | 0 (0) |  |
| dem_compile | 23.2 ms (20.7 ms - 25.8 ms) | 4.59 ms | 18.6 ms | 1 (1) | `_sample_chunks` 4.59 ms |
| dem_sample | 471 us (469 us - 572 us) | 0 ns | 471 us | 0 (0) |  |
| decoder_compile | 203 ms (193 ms - 217 ms) | 3.09 ms | 200 ms | 1 (1) | `_inverses` 3.09 ms |
| decode | 16.3 ms (13.1 ms - 22.6 ms) | 7.73 ms | 8.6 ms | 2 (2) | `_lift_pass` 4.44 ms, `_fired_rows` 3.24 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.24 s (1.19 s - 1.36 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 20.7 ms (17.1 ms - 26.3 ms) | 0 ns | 20.7 ms | 0 (0) |  |
| dem | 1.92 s (1.90 s - 2.04 s) | 1.76 s | 158 ms | 1 (0) | `_backward_kernel` 1.76 s |
| frame_compile | 14.90 s (14.30 s - 15.11 s) | 14.80 s | 102 ms | 11 (0) | `_run_kernel` 8.50 s, `_frame_ops` 3.04 s |
| frame_sample | 89.8 ms (80.5 ms - 98.2 ms) | 0 ns | 89.8 ms | 0 (0) |  |
| dem_compile | 1.63 s (1.52 s - 1.72 s) | 1.61 s | 15.8 ms | 1 (0) | `_sample_chunks` 1.61 s |
| dem_sample | 486 us (409 us - 592 us) | 0 ns | 486 us | 0 (0) |  |
| decoder_compile | 715 ms (699 ms - 799 ms) | 224 ms | 491 ms | 1 (0) | `_inverses` 224 ms |
| decode | 1.19 s (1.17 s - 1.21 s) | 1.18 s | 8.38 ms | 2 (0) | `_lift_pass` 908 ms, `_fired_rows` 279 ms |

#### q2-d19-biased

Warm calls, 6840 detectors, 72842 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 340 ms (95.3 ms - 370 ms) | 0 ns | 340 ms | 0% | `add_gates` circuit.py:310 69%, `<method 'copy' of 'dict' objects>` builtin 5%, `add_gate` circuit.py:153 4% |
| dem | 721 ms (709 ms - 731 ms) | 23.6 ms | 698 ms | 3% | `<built-in method builtins.eval>` builtin 9%, `_noise_rows` dem.py:5104 8%, `generators` dem.py:5380 7% |
| frame_compile | 659 ms (625 ms - 892 ms) | 90.9 ms | 569 ms | 14% | `_run_tableau` program.py:2759 16%, `_build_ir` program.py:3187 13%, `_pauli_table_noise` program.py:3297 10% |
| frame_sample | 751 us (611 us - 930 us) | 200 us | 551 us | 27% | `_run_tableau` program.py:2759 16%, `_build_ir` program.py:3187 12%, `_pauli_table_noise` program.py:3297 9% |
| dem_compile | 77.8 ms (75.5 ms - 81.1 ms) | 2.49 ms | 75.3 ms | 3% | `<built-in method numpy.fromiter>` builtin 21%, `_flatten` dem.py:1487 19%, `<genexpr>` dem.py:1519 13% |
| dem_sample | 10.8 us (9.37 us - 13.6 us) | 10.8 us | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 100%, `once` profile_steps.py:298 0%, `sample` dem.py:2828 0% |
| decoder_compile | 1.57 s (1.49 s - 1.75 s) | 21.4 ms | 1.55 s | 1% | `_decompose` pymatching_binarized_qudit_syndromes.py:763 18%, `_canonical` pymatching_binarized_qudit_syndromes.py:95 14%, `add_edge` matching.py:668 11% |
| decode | 156 us (145 us - 158 us) | 42.4 us | 113 us | 27% | `JIT:_fired_rows` <numba>:1 35%, `JIT:_lift_pass` <numba>:1 23%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 19% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.22 s (1.17 s - 1.33 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 244 ms (212 ms - 253 ms) | 0 ns | 244 ms | 0 (0) |  |
| dem | 849 ms (796 ms - 880 ms) | 112 ms | 737 ms | 1 (1) | `_backward_kernel` 112 ms |
| frame_compile | 882 ms (829 ms - 930 ms) | 44.8 ms | 838 ms | 11 (11) | `_run_kernel` 12.1 ms, `_frame_ops` 7.52 ms |
| frame_sample | 590 ms (533 ms - 646 ms) | 0 ns | 590 ms | 0 (0) |  |
| dem_compile | 85.1 ms (75.4 ms - 105 ms) | 4.6 ms | 80.5 ms | 1 (1) | `_sample_chunks` 4.6 ms |
| dem_sample | 2.6 ms (2.11 ms - 3.72 ms) | 0 ns | 2.6 ms | 0 (0) |  |
| decoder_compile | 1.48 s (1.34 s - 1.64 s) | 7.71 ms | 1.47 s | 2 (2) | `_expand_lines` 4.84 ms, `_inverses` 2.95 ms |
| decode | 48.6 ms (44.3 ms - 67.3 ms) | 8.37 ms | 40.3 ms | 2 (2) | `_lift_pass` 4.92 ms, `_fired_rows` 3.42 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.25 s (1.17 s - 1.35 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 240 ms (203 ms - 258 ms) | 0 ns | 240 ms | 0 (0) |  |
| dem | 2.65 s (2.51 s - 2.80 s) | 1.86 s | 789 ms | 1 (0) | `_backward_kernel` 1.86 s |
| frame_compile | 15.46 s (15.11 s - 15.75 s) | 14.76 s | 705 ms | 11 (0) | `_run_kernel` 8.43 s, `_frame_ops` 3.08 s |
| frame_sample | 600 ms (570 ms - 631 ms) | 0 ns | 600 ms | 0 (0) |  |
| dem_compile | 1.96 s (1.79 s - 2.10 s) | 1.88 s | 83.6 ms | 1 (0) | `_sample_chunks` 1.88 s |
| dem_sample | 2.46 ms (2.39 ms - 5.49 ms) | 0 ns | 2.46 ms | 0 (0) |  |
| decoder_compile | 3.12 s (2.90 s - 3.16 s) | 1.26 s | 1.86 s | 2 (0) | `_expand_lines` 1.15 s, `_inverses` 116 ms |
| decode | 1.14 s (1.10 s - 1.23 s) | 1.09 s | 45.5 ms | 2 (0) | `_lift_pass` 832 ms, `_fired_rows` 270 ms |

#### q2-d21-dep

Warm calls, 9240 detectors, 54182 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 354 ms (100 ms - 393 ms) | 0 ns | 354 ms | 0% | `add_gates` circuit.py:310 39%, `<method 'copy' of 'dict' objects>` builtin 10%, `add_gate` circuit.py:153 9% |
| dem | 633 ms (585 ms - 680 ms) | 25.9 ms | 607 ms | 4% | `<built-in method builtins.eval>` builtin 17%, `generators` dem.py:5380 10%, `_compile` dem.py:5425 8% |
| frame_compile | 769 ms (742 ms - 969 ms) | 144 ms | 625 ms | 19% | `_build_ir` program.py:3187 20%, `_run_tableau` program.py:2759 17%, `<built-in method builtins.eval>` builtin 12% |
| frame_sample | 977 us (796 us - 1.05 ms) | 273 us | 704 us | 28% | `_build_ir` program.py:3187 21%, `<built-in method builtins.eval>` builtin 13%, `JIT:_run_kernel` <numba>:1 9% |
| dem_compile | 97.2 ms (83.5 ms - 103 ms) | 2.65 ms | 94.5 ms | 3% | `<built-in method numpy.fromiter>` builtin 24%, `<genexpr>` dem.py:1519 18%, `_flatten` dem.py:1487 16% |
| dem_sample | 13 us (11.9 us - 14.7 us) | 13 us | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:297 0%, `sample` dem.py:2828 0% |
| decoder_compile | 1.84 s (1.70 s - 2.00 s) | 655 us | 1.84 s | 0% | `_reduced_basis` dem.py:7376 11%, `_canonical` pymatching_binarized_qudit_syndromes.py:95 11%, `_generator_lines` dem.py:7481 9% |
| decode | 204 us (199 us - 215 us) | 53 us | 151 us | 26% | `JIT:_fired_rows` <numba>:1 35%, `JIT:_lift_pass` <numba>:1 23%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 21% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.19 s (1.15 s - 1.25 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 255 ms (250 ms - 267 ms) | 0 ns | 255 ms | 0 (0) |  |
| dem | 781 ms (733 ms - 804 ms) | 106 ms | 675 ms | 1 (1) | `_backward_kernel` 106 ms |
| frame_compile | 938 ms (795 ms - 985 ms) | 43.1 ms | 895 ms | 11 (11) | `_run_kernel` 11.8 ms, `_frame_ops` 7.28 ms |
| frame_sample | 679 ms (595 ms - 763 ms) | 0 ns | 679 ms | 0 (0) |  |
| dem_compile | 104 ms (93.7 ms - 119 ms) | 4.74 ms | 98.8 ms | 1 (1) | `_sample_chunks` 4.74 ms |
| dem_sample | 3.38 ms (2.69 ms - 3.67 ms) | 0 ns | 3.38 ms | 0 (0) |  |
| decoder_compile | 1.75 s (1.60 s - 1.83 s) | 3.08 ms | 1.74 s | 1 (1) | `_inverses` 3.08 ms |
| decode | 64.5 ms (57.8 ms - 67.1 ms) | 7.9 ms | 56.6 ms | 2 (2) | `_lift_pass` 4.55 ms, `_fired_rows` 3.35 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.22 s (1.17 s - 1.29 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 247 ms (220 ms - 277 ms) | 0 ns | 247 ms | 0 (0) |  |
| dem | 2.59 s (2.55 s - 2.61 s) | 1.81 s | 777 ms | 1 (0) | `_backward_kernel` 1.81 s |
| frame_compile | 15.40 s (15.12 s - 15.79 s) | 14.69 s | 701 ms | 11 (0) | `_run_kernel` 8.58 s, `_frame_ops` 3.02 s |
| frame_sample | 718 ms (667 ms - 737 ms) | 0 ns | 718 ms | 0 (0) |  |
| dem_compile | 2.01 s (1.96 s - 2.07 s) | 1.91 s | 98.3 ms | 1 (0) | `_sample_chunks` 1.91 s |
| dem_sample | 3.27 ms (2.92 ms - 3.6 ms) | 0 ns | 3.27 ms | 0 (0) |  |
| decoder_compile | 2.09 s (2.03 s - 2.16 s) | 218 ms | 1.87 s | 1 (0) | `_inverses` 218 ms |
| decode | 1.19 s (1.11 s - 1.21 s) | 1.13 s | 54.1 ms | 2 (0) | `_lift_pass` 881 ms, `_fired_rows` 248 ms |

#### q2-d5-biased

Warm calls, 120 detectors, 1036 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 2.28 ms (2.21 ms - 2.67 ms) | 0 ns | 2.28 ms | 0% | `add_gates` circuit.py:310 24%, `add_gate` circuit.py:153 10%, `<method 'copy' of 'dict' objects>` builtin 4% |
| dem | 11.6 ms (11.5 ms - 12.5 ms) | 390 us | 11.2 ms | 3% | `<built-in method builtins.eval>` builtin 11%, `_noise_rows` dem.py:5104 6%, `_compile` dem.py:5425 5% |
| frame_compile | 10.4 ms (10.2 ms - 12.4 ms) | 511 us | 9.92 ms | 5% | `_pauli_table_noise` program.py:3297 16%, `_build_ir` program.py:3187 12%, `<built-in method builtins.eval>` builtin 9% |
| frame_sample | 1.39 us (1.32 us - 1.53 us) | 1.31 us | 80 ns | 94% | `JIT:_frame_ops` <numba>:1 71%, `JIT:_linear_targets` <numba>:1 23%, `take` program.py:2200 1% |
| dem_compile | 1.19 ms (1.16 ms - 2.13 ms) | 40.4 us | 1.15 ms | 3% | `<built-in method numpy.fromiter>` builtin 18%, `_flatten` dem.py:1487 17%, `<method 'values' of 'dict' objects>` builtin 11% |
| dem_sample | 133 ns (131 ns - 152 ns) | 133 ns | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:298 0%, `_block_states` dem.py:6366 0% |
| decoder_compile | 13.8 ms (13.2 ms - 15.2 ms) | 310 us | 13.5 ms | 2% | `_decompose` pymatching_binarized_qudit_syndromes.py:763 18%, `add_edge` matching.py:668 10%, `_merge_groups` dem.py:4877 6% |
| decode | 4.44 us (3.62 us - 5.42 us) | 548 ns | 3.9 us | 12% | `num_detectors` matching.py:1827 38%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 13%, `JIT:_fired_rows` <numba>:1 13% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.24 s (1.14 s - 1.26 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 3.17 ms (2.9 ms - 3.84 ms) | 0 ns | 3.17 ms | 0 (0) |  |
| dem | 148 ms (130 ms - 185 ms) | 111 ms | 36.9 ms | 1 (1) | `_backward_kernel` 111 ms |
| frame_compile | 57.6 ms (50 ms - 89.5 ms) | 41 ms | 16.7 ms | 11 (11) | `_reduce_kernel` 13 ms, `_run_kernel` 12.3 ms |
| frame_sample | 10.9 ms (9.06 ms - 11.7 ms) | 0 ns | 10.9 ms | 0 (0) |  |
| dem_compile | 8.63 ms (7.13 ms - 10.1 ms) | 4.06 ms | 4.57 ms | 1 (1) | `_sample_chunks` 4.06 ms |
| dem_sample | 83.9 us (75.3 us - 89.4 us) | 0 ns | 83.9 us | 0 (0) |  |
| decoder_compile | 25.6 ms (19.6 ms - 27.2 ms) | 6.67 ms | 19 ms | 2 (2) | `_expand_lines` 4.3 ms, `_inverses` 2.33 ms |
| decode | 10.1 ms (6.77 ms - 12.3 ms) | 8.32 ms | 1.78 ms | 2 (2) | `_lift_pass` 4.75 ms, `_fired_rows` 2.94 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.17 s (1.10 s - 1.26 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 3.08 ms (2.96 ms - 4.88 ms) | 0 ns | 3.08 ms | 0 (0) |  |
| dem | 1.89 s (1.75 s - 2.00 s) | 1.80 s | 86.8 ms | 1 (0) | `_backward_kernel` 1.80 s |
| frame_compile | 14.63 s (14.36 s - 14.85 s) | 14.61 s | 20 ms | 11 (0) | `_run_kernel` 8.77 s, `_frame_ops` 3.11 s |
| frame_sample | 12.5 ms (10.1 ms - 12.7 ms) | 0 ns | 12.5 ms | 0 (0) |  |
| dem_compile | 1.80 s (1.62 s - 2.02 s) | 1.80 s | 6.84 ms | 1 (0) | `_sample_chunks` 1.80 s |
| dem_sample | 111 us (101 us - 171 us) | 0 ns | 111 us | 0 (0) |  |
| decoder_compile | 1.44 s (1.34 s - 1.50 s) | 1.36 s | 80.1 ms | 2 (0) | `_expand_lines` 1.22 s, `_inverses` 126 ms |
| decode | 1.12 s (1.01 s - 1.21 s) | 1.12 s | 1.52 ms | 2 (0) | `_lift_pass` 862 ms, `_fired_rows` 257 ms |

#### q2-d5-dep

Warm calls, 120 detectors, 662 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 1.15 ms (1.12 ms - 1.78 ms) | 0 ns | 1.15 ms | 0% | `add_gates` circuit.py:310 29%, `add_gate` circuit.py:153 15%, `to_sdim` sdim_adapter.py:24 5% |
| dem | 8.11 ms (7 ms - 143 ms) | 293 us | 7.82 ms | 4% | `<built-in method builtins.eval>` builtin 17%, `_compile` dem.py:5425 9%, `generators` dem.py:5380 7% |
| frame_compile | 7.51 ms (6.57 ms - 9.8 ms) | 491 us | 7.02 ms | 7% | `_build_ir` program.py:3187 23%, `<built-in method builtins.eval>` builtin 14%, `<method 'append' of 'list' objects>` builtin 8% |
| frame_sample | 1.33 us (1.25 us - 1.42 us) | 1.26 us | 64.3 ns | 95% | `JIT:_frame_ops` <numba>:1 63%, `JIT:_linear_targets` <numba>:1 32%, `take` program.py:2200 1% |
| dem_compile | 1.25 ms (1.06 ms - 2.08 ms) | 37.7 us | 1.21 ms | 3% | `_flatten` dem.py:1487 17%, `<built-in method numpy.fromiter>` builtin 17%, `<genexpr>` dem.py:1519 13% |
| dem_sample | 119 ns (116 ns - 238 ns) | 119 ns | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:297 0%, `<built-in method numpy.zeros>` builtin 0% |
| decoder_compile | 13.8 ms (13.7 ms - 16.3 ms) | 25.3 us | 13.7 ms | 0% | `_reduced_basis` dem.py:7376 11%, `_insert_reduced` dem.py:7337 10%, `_generator_lines` dem.py:7481 10% |
| decode | 3.32 us (3.22 us - 3.75 us) | 539 ns | 2.79 us | 16% | `num_detectors` matching.py:1827 37%, `JIT:_fired_rows` <numba>:1 14%, `<built-in method numpy.array>` builtin 13% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.24 s (1.11 s - 1.30 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 3.17 ms (2.04 ms - 3.98 ms) | 0 ns | 3.17 ms | 0 (0) |  |
| dem | 144 ms (121 ms - 161 ms) | 118 ms | 26.1 ms | 1 (1) | `_backward_kernel` 118 ms |
| frame_compile | 70.3 ms (66.3 ms - 74.2 ms) | 42.4 ms | 27.9 ms | 11 (11) | `_run_kernel` 12.9 ms, `_frame_ops` 8 ms |
| frame_sample | 8.21 ms (7.03 ms - 9.16 ms) | 0 ns | 8.21 ms | 0 (0) |  |
| dem_compile | 8.44 ms (7.57 ms - 9.04 ms) | 4.19 ms | 4.25 ms | 1 (1) | `_sample_chunks` 4.19 ms |
| dem_sample | 90.1 us (80.4 us - 94.8 us) | 0 ns | 90.1 us | 0 (0) |  |
| decoder_compile | 21.2 ms (19.5 ms - 24.1 ms) | 2.53 ms | 18.7 ms | 1 (1) | `_inverses` 2.53 ms |
| decode | 7.91 ms (7.15 ms - 8.36 ms) | 6.51 ms | 1.4 ms | 2 (2) | `_lift_pass` 3.79 ms, `_fired_rows` 2.74 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.33 s (1.17 s - 1.72 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 2.25 ms (1.93 ms - 4.33 ms) | 0 ns | 2.25 ms | 0 (0) |  |
| dem | 1.99 s (1.75 s - 2.81 s) | 1.92 s | 74.9 ms | 1 (0) | `_backward_kernel` 1.92 s |
| frame_compile | 15.08 s (14.43 s - 17.36 s) | 15.06 s | 20.5 ms | 11 (0) | `_run_kernel` 8.83 s, `_frame_ops` 3.14 s |
| frame_sample | 14.9 ms (9.65 ms - 15.6 ms) | 0 ns | 14.9 ms | 0 (0) |  |
| dem_compile | 2.45 s (1.96 s - 2.86 s) | 2.45 s | 5.02 ms | 1 (0) | `_sample_chunks` 2.45 s |
| dem_sample | 113 us (90.5 us - 167 us) | 0 ns | 113 us | 0 (0) |  |
| decoder_compile | 305 ms (232 ms - 370 ms) | 282 ms | 23.4 ms | 1 (0) | `_inverses` 282 ms |
| decode | 1.14 s (1.04 s - 1.72 s) | 1.14 s | 1.45 ms | 2 (0) | `_lift_pass` 893 ms, `_fired_rows` 286 ms |

#### q3-d11-dep

Warm calls, 1320 detectors, 7592 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 13.9 ms (12.8 ms - 144 ms) | 0 ns | 13.9 ms | 0% | `add_gates` circuit.py:310 37%, `add_gate` circuit.py:153 11%, `<method 'copy' of 'dict' objects>` builtin 8% |
| dem | 81.6 ms (74.6 ms - 106 ms) | 3.45 ms | 78.1 ms | 4% | `<built-in method builtins.eval>` builtin 17%, `_compile` dem.py:5425 9%, `generators` dem.py:5380 8% |
| frame_compile | 80.9 ms (68.5 ms - 204 ms) | 8.88 ms | 72 ms | 11% | `_build_ir` program.py:3187 25%, `<built-in method builtins.eval>` builtin 15%, `<method 'append' of 'list' objects>` builtin 9% |
| frame_sample | 15.8 us (14.3 us - 18.5 us) | 13.2 us | 2.6 us | 84% | `JIT:_frame_ops` <numba>:1 52%, `_build_ir` program.py:3187 18%, `JIT:_linear_targets` <numba>:1 16% |
| dem_compile | 15.7 ms (13.8 ms - 20.1 ms) | 294 us | 15.4 ms | 2% | `<built-in method numpy.fromiter>` builtin 21%, `_flatten` dem.py:1487 19%, `<genexpr>` dem.py:1519 14% |
| dem_sample | 1.17 us (1.03 us - 1.39 us) | 1.09 us | 82 ns | 93% | `JIT:_sample_chunks` <numba>:1 100%, `once` profile_steps.py:297 0%, `sample` dem.py:2828 0% |
| decoder_compile | 208 ms (191 ms - 356 ms) | 144 us | 208 ms | 0% | `to_generator_lines` dem.py:1372 17%, `_reduced_basis` dem.py:7376 10%, `_insert_reduced` dem.py:7337 9% |
| decode | 127 us (113 us - 140 us) | 10 us | 117 us | 8% | `JIT:_fired_rows` <numba>:1 25%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 22%, `num_detectors` matching.py:1827 16% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.18 s (1.11 s - 1.20 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 19.5 ms (16.8 ms - 27.1 ms) | 0 ns | 19.5 ms | 0 (0) |  |
| dem | 212 ms (190 ms - 235 ms) | 111 ms | 101 ms | 1 (1) | `_backward_kernel` 111 ms |
| frame_compile | 268 ms (236 ms - 287 ms) | 47.2 ms | 221 ms | 12 (12) | `_run_kernel` 12.7 ms, `_frame_ops` 8.03 ms |
| frame_sample | 83.1 ms (78.1 ms - 89.7 ms) | 0 ns | 83.1 ms | 0 (0) |  |
| dem_compile | 20.6 ms (20.1 ms - 21.7 ms) | 4.5 ms | 16.1 ms | 1 (1) | `_sample_chunks` 4.5 ms |
| dem_sample | 401 us (361 us - 455 us) | 0 ns | 401 us | 0 (0) |  |
| decoder_compile | 208 ms (200 ms - 228 ms) | 2.95 ms | 205 ms | 1 (1) | `_inverses` 2.95 ms |
| decode | 16.6 ms (13.7 ms - 20 ms) | 7.34 ms | 9.27 ms | 2 (2) | `_lift_pass` 4.08 ms, `_fired_rows` 3.26 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.16 s (1.15 s - 1.18 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 19.5 ms (18.9 ms - 19.6 ms) | 0 ns | 19.5 ms | 0 (0) |  |
| dem | 1.89 s (1.88 s - 1.99 s) | 1.74 s | 156 ms | 1 (0) | `_backward_kernel` 1.74 s |
| frame_compile | 15.17 s (13.91 s - 15.71 s) | 15.06 s | 108 ms | 12 (0) | `_run_kernel` 8.66 s, `_frame_ops` 2.92 s |
| frame_sample | 93.6 ms (86.1 ms - 98.8 ms) | 0 ns | 93.6 ms | 0 (0) |  |
| dem_compile | 1.67 s (1.62 s - 1.71 s) | 1.65 s | 17.4 ms | 1 (0) | `_sample_chunks` 1.65 s |
| dem_sample | 422 us (365 us - 1.25 ms) | 0 ns | 422 us | 0 (0) |  |
| decoder_compile | 685 ms (653 ms - 747 ms) | 224 ms | 461 ms | 1 (0) | `_inverses` 224 ms |
| decode | 1.12 s (901 ms - 1.20 s) | 1.11 s | 10.9 ms | 2 (0) | `_lift_pass` 843 ms, `_fired_rows` 253 ms |

#### q3-d21-dep

Warm calls, 9240 detectors, 54182 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 323 ms (111 ms - 358 ms) | 0 ns | 323 ms | 0% | `add_gates` circuit.py:310 68%, `<method 'copy' of 'dict' objects>` builtin 5%, `add_gate` circuit.py:153 5% |
| dem | 644 ms (570 ms - 745 ms) | 24.4 ms | 619 ms | 4% | `<built-in method builtins.eval>` builtin 17%, `generators` dem.py:5380 10%, `_compile` dem.py:5425 8% |
| frame_compile | 843 ms (637 ms - 928 ms) | 173 ms | 670 ms | 20% | `_build_ir` program.py:3187 19%, `_run_tableau` program.py:2759 17%, `<built-in method builtins.eval>` builtin 12% |
| frame_sample | 1.04 ms (829 us - 1.12 ms) | 305 us | 731 us | 29% | `_build_ir` program.py:3187 20%, `<built-in method builtins.eval>` builtin 13%, `JIT:_run_kernel` <numba>:1 11% |
| dem_compile | 89.2 ms (75.3 ms - 107 ms) | 2.81 ms | 86.4 ms | 3% | `<built-in method numpy.fromiter>` builtin 20%, `_flatten` dem.py:1487 19%, `<method 'values' of 'dict' objects>` builtin 14% |
| dem_sample | 11.6 us (10.2 us - 13.3 us) | 11.6 us | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 100%, `once` profile_steps.py:297 0%, `sample` dem.py:2828 0% |
| decoder_compile | 1.81 s (1.56 s - 1.94 s) | 800 us | 1.81 s | 0% | `_canonical` pymatching_binarized_qudit_syndromes.py:95 11%, `_reduced_basis` dem.py:7376 10%, `_generator_lines` dem.py:7481 9% |
| decode | 3.05 ms (2.96 ms - 3.24 ms) | 118 us | 2.94 ms | 4% | `JIT:_fired_rows` <numba>:1 26%, `<method 'nonzero' of 'numpy.ndarray' objects>` builtin 24%, `JIT:_lift_pass` <numba>:1 20% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.22 s (1.16 s - 1.27 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 258 ms (229 ms - 293 ms) | 0 ns | 258 ms | 0 (0) |  |
| dem | 766 ms (611 ms - 837 ms) | 105 ms | 661 ms | 1 (1) | `_backward_kernel` 105 ms |
| frame_compile | 1.00 s (917 ms - 1.03 s) | 47.6 ms | 954 ms | 12 (12) | `_run_kernel` 12 ms, `_frame_ops` 7.29 ms |
| frame_sample | 713 ms (600 ms - 737 ms) | 0 ns | 713 ms | 0 (0) |  |
| dem_compile | 100 ms (97.5 ms - 106 ms) | 4.96 ms | 95.5 ms | 1 (1) | `_sample_chunks` 4.96 ms |
| dem_sample | 3.25 ms (3.11 ms - 4.38 ms) | 0 ns | 3.25 ms | 0 (0) |  |
| decoder_compile | 1.80 s (1.69 s - 1.84 s) | 3.15 ms | 1.79 s | 1 (1) | `_inverses` 3.15 ms |
| decode | 114 ms (103 ms - 130 ms) | 8.09 ms | 106 ms | 2 (2) | `_lift_pass` 4.63 ms, `_fired_rows` 3.46 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.19 s (1.15 s - 1.30 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 231 ms (221 ms - 302 ms) | 0 ns | 231 ms | 0 (0) |  |
| dem | 2.46 s (2.33 s - 2.63 s) | 1.72 s | 740 ms | 1 (0) | `_backward_kernel` 1.72 s |
| frame_compile | 15.24 s (15.02 s - 15.78 s) | 14.45 s | 792 ms | 12 (0) | `_run_kernel` 8.34 s, `_frame_ops` 2.89 s |
| frame_sample | 993 ms (989 ms - 1.05 s) | 0 ns | 993 ms | 0 (0) |  |
| dem_compile | 1.99 s (1.86 s - 2.04 s) | 1.88 s | 110 ms | 1 (0) | `_sample_chunks` 1.88 s |
| dem_sample | 2.68 ms (2.62 ms - 3.09 ms) | 0 ns | 2.68 ms | 0 (0) |  |
| decoder_compile | 2.12 s (2.07 s - 2.24 s) | 219 ms | 1.90 s | 1 (0) | `_inverses` 219 ms |
| decode | 1.20 s (1.15 s - 1.42 s) | 1.09 s | 111 ms | 2 (0) | `_lift_pass` 847 ms, `_fired_rows` 247 ms |

#### q3-d5-dep

Warm calls, 120 detectors, 662 mechanisms (median of 7 with min - max, per-shot steps per shot).

| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |
|---|---|---|---|---|---|
| build | 1.63 ms (1.52 ms - 2.04 ms) | 0 ns | 1.63 ms | 0% | `add_gates` circuit.py:310 29%, `add_gate` circuit.py:153 15%, `to_sdim` sdim_adapter.py:24 6% |
| dem | 9.27 ms (8.29 ms - 120 ms) | 278 us | 8.99 ms | 3% | `<built-in method builtins.eval>` builtin 16%, `_compile` dem.py:5425 9%, `generators` dem.py:5380 7% |
| frame_compile | 8.28 ms (7.99 ms - 12 ms) | 499 us | 7.78 ms | 6% | `_build_ir` program.py:3187 22%, `<built-in method builtins.eval>` builtin 14%, `<method 'append' of 'list' objects>` builtin 8% |
| frame_sample | 1.3 us (1.22 us - 1.39 us) | 1.19 us | 111 ns | 91% | `JIT:_frame_ops` <numba>:1 70%, `JIT:_linear_targets` <numba>:1 25%, `take` program.py:2200 1% |
| dem_compile | 1.23 ms (1.1 ms - 2.51 ms) | 34.4 us | 1.19 ms | 3% | `_flatten` dem.py:1487 19%, `<built-in method numpy.fromiter>` builtin 17%, `<genexpr>` dem.py:1514 12% |
| dem_sample | 104 ns (103 ns - 113 ns) | 104 ns | 0 ns | 100% | `JIT:_sample_chunks` <numba>:1 99%, `once` profile_steps.py:297 0%, `<built-in method numpy.zeros>` builtin 0% |
| decoder_compile | 14 ms (13.5 ms - 15.7 ms) | 27.7 us | 14 ms | 0% | `_reduced_basis` dem.py:7376 12%, `_generator_lines` dem.py:7481 12%, `_insert_reduced` dem.py:7337 11% |
| decode | 5.26 us (4.63 us - 6.03 us) | 618 ns | 4.65 us | 12% | `num_detectors` matching.py:1827 38%, `JIT:_fired_rows` <numba>:1 14%, `<built-in method numpy.array>` builtin 13% |

First calls in 5 fresh processes, filled numba cache. `import sdim`: 1.22 s (1.10 s - 1.47 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 2.21 ms (2.08 ms - 3.54 ms) | 0 ns | 2.21 ms | 0 (0) |  |
| dem | 133 ms (116 ms - 173 ms) | 106 ms | 27.4 ms | 1 (1) | `_backward_kernel` 106 ms |
| frame_compile | 83.1 ms (62.5 ms - 100 ms) | 53.6 ms | 29.5 ms | 12 (12) | `_run_kernel` 15.3 ms, `_frame_ops` 8.17 ms |
| frame_sample | 11.8 ms (7.95 ms - 12.8 ms) | 0 ns | 11.8 ms | 0 (0) |  |
| dem_compile | 10.6 ms (8.38 ms - 12 ms) | 5.14 ms | 5.49 ms | 1 (1) | `_sample_chunks` 5.14 ms |
| dem_sample | 81.3 us (73.5 us - 106 us) | 0 ns | 81.3 us | 0 (0) |  |
| decoder_compile | 23.9 ms (19.7 ms - 32.6 ms) | 3.36 ms | 20.5 ms | 1 (1) | `_inverses` 3.36 ms |
| decode | 8.04 ms (7.84 ms - 11.6 ms) | 6.69 ms | 1.35 ms | 2 (2) | `_lift_pass` 4.07 ms, `_fired_rows` 2.9 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.21 s (1.11 s - 1.28 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |
|---|---|---|---|---|---|
| build | 2.13 ms (2.03 ms - 2.47 ms) | 0 ns | 2.13 ms | 0 (0) |  |
| dem | 1.93 s (1.73 s - 2.01 s) | 1.86 s | 70.4 ms | 1 (0) | `_backward_kernel` 1.86 s |
| frame_compile | 14.47 s (13.63 s - 15.89 s) | 14.45 s | 20.5 ms | 12 (0) | `_run_kernel` 8.52 s, `_frame_ops` 2.92 s |
| frame_sample | 11.4 ms (9.55 ms - 16.6 ms) | 0 ns | 11.4 ms | 0 (0) |  |
| dem_compile | 1.88 s (1.77 s - 2.03 s) | 1.88 s | 4.71 ms | 1 (0) | `_sample_chunks` 1.88 s |
| dem_sample | 104 us (96.7 us - 162 us) | 0 ns | 104 us | 0 (0) |  |
| decoder_compile | 238 ms (222 ms - 272 ms) | 217 ms | 20.3 ms | 1 (0) | `_inverses` 217 ms |
| decode | 1.17 s (1.07 s - 1.24 s) | 1.17 s | 1.76 ms | 2 (0) | `_lift_pass` 869 ms, `_fired_rows` 283 ms |

#### stim on the same machine

| d | step | sdim warm | stim warm | sdim / stim | sdim first | stim first |
|---|---|---|---|---|---|---|
| 5 | build | 1.15 ms | 349 us | 3.29 | 3.17 ms | 3.45 ms |
| 5 | dem | 8.11 ms | 4.81 ms | 1.69 | 144 ms | 5.06 ms |
| 5 | frame_compile | 7.51 ms | 21.2 us | 354 | 70.3 ms | 45.6 ms |
| 5 | frame_sample | 1.33 us | 399 ns | 3.33 | 8.21 ms | 26.6 us |
| 5 | dem_compile | 1.25 ms | 170 us | 7.35 | 8.44 ms | 338 us |
| 5 | dem_sample | 119 ns | 426 ns | 0.279 | 90.1 us | 116 us |
| 5 | decoder_compile | 13.8 ms | 1.96 ms | 7.04 | 21.2 ms | 2.23 ms |
| 5 | decode | 3.32 us | 401 ns | 8.28 | 7.91 ms | 667 us |
| 11 | build | 13.9 ms | 3.64 ms | 3.82 | 19.4 ms | 4.22 ms |
| 11 | dem | 84.8 ms | 78.3 ms | 1.08 | 221 ms | 79.4 ms |
| 11 | frame_compile | 90.1 ms | 123 us | 734 | 266 ms | 42.9 ms |
| 11 | frame_sample | 16.7 us | 12.4 us | 1.34 | 83.8 ms | 123 us |
| 11 | dem_compile | 12.1 ms | 2.8 ms | 4.31 | 23.2 ms | 3.24 ms |
| 11 | dem_sample | 1.2 us | 12.9 us | 0.0937 | 471 us | 1.79 ms |
| 11 | decoder_compile | 205 ms | 27.4 ms | 7.45 | 203 ms | 27.8 ms |
| 11 | decode | 25.8 us | 5.87 us | 4.4 | 16.3 ms | 3.94 ms |
| 21 | build | 354 ms | 26.8 ms | 13.2 | 255 ms | 26.6 ms |
| 21 | dem | 633 ms | 652 ms | 0.971 | 781 ms | 679 ms |
| 21 | frame_compile | 769 ms | 1.06 ms | 725 | 938 ms | 39 ms |
| 21 | frame_sample | 977 us | 35.2 us | 27.8 | 679 ms | 880 us |
| 21 | dem_compile | 97.2 ms | 22.5 ms | 4.32 | 104 ms | 37.3 ms |
| 21 | dem_sample | 13 us | 39.8 us | 0.326 | 3.38 ms | 16.1 ms |
| 21 | decoder_compile | 1.84 s | 207 ms | 8.87 | 1.75 s | 211 ms |
| 21 | decode | 204 us | 55.2 us | 3.7 | 64.5 ms | 32.1 ms |
<!-- END profile:tables -->

### Every cell of the scoreboard

<!-- BEGIN profile:scoreboard-full -->
| against | step | circuit | noise | call | sdim | other | sdim / other | verdict |
|---|---|---|---|---|---|---|---|---|
| stim | build | repetition q=2 d=3 | dep | warm | 231 us | 53.6 us | 4.3 | lost |
| stim | build | repetition q=2 d=3 | dep | first | 484 us | 94.5 us | 5.12 | lost |
| stim | build | repetition q=2 d=5 | dep | warm | 406 us | 167 us | 2.44 | lost |
| stim | build | repetition q=2 d=5 | dep | first | 578 us | 242 us | 2.39 | lost |
| stim | build | repetition q=2 d=9 | dep | warm | 995 us | 257 us | 3.86 | lost |
| stim | build | repetition q=2 d=9 | dep | first | 1.27 ms | 402 us | 3.17 | lost |
| stim | build | repetition q=2 d=17 | dep | warm | 2.75 ms | 816 us | 3.37 | lost |
| stim | build | repetition q=2 d=17 | dep | first | 3.64 ms | 1 ms | 3.63 | lost |
| stim | build | repetition q=2 d=33 | dep | warm | 8.9 ms | 2.62 ms | 3.4 | lost |
| stim | build | repetition q=2 d=33 | dep | first | 11 ms | 3.12 ms | 3.54 | lost |
| stim | build | repetition q=2 d=65 | dep | warm | 102 ms | 10 ms | 10.2 | lost |
| stim | build | repetition q=2 d=65 | dep | first | 109 ms | 11.5 ms | 9.45 | lost |
| stim | build | repetition q=2 d=101 | dep | warm | 233 ms | 25.4 ms | 9.19 | lost |
| stim | build | repetition q=2 d=101 | dep | first | 240 ms | 27.9 ms | 8.61 | lost |
| stim | build | rotated q=2 d=3 | dep | warm | 537 us | 124 us | 4.35 | lost |
| stim | build | rotated q=2 d=3 | dep | first | 746 us | 220 us | 3.38 | lost |
| stim | build | rotated q=2 d=5 | dep | warm | 1.51 ms | 448 us | 3.38 | lost |
| stim | build | rotated q=2 d=5 | dep | first | 1.94 ms | 652 us | 2.97 | lost |
| stim | build | rotated q=2 d=7 | dep | warm | 3.75 ms | 1.1 ms | 3.41 | lost |
| stim | build | rotated q=2 d=7 | dep | first | 4.76 ms | 1.33 ms | 3.59 | lost |
| stim | build | rotated q=2 d=9 | dep | warm | 7.4 ms | 2.32 ms | 3.18 | lost |
| stim | build | rotated q=2 d=9 | dep | first | 9.28 ms | 2.63 ms | 3.52 | lost |
| stim | build | rotated q=2 d=11 | dep | warm | 14.7 ms | 4.17 ms | 3.52 | lost |
| stim | build | rotated q=2 d=11 | dep | first | 15.9 ms | 4.75 ms | 3.36 | lost |
| stim | build | rotated q=2 d=13 | dep | warm | 85.6 ms | 7.15 ms | 12 | lost |
| stim | build | rotated q=2 d=13 | dep | first | 26 ms | 7.78 ms | 3.34 | lost |
| stim | build | rotated q=2 d=15 | dep | warm | 100 ms | 12.1 ms | 8.31 | lost |
| stim | build | rotated q=2 d=15 | dep | first | 110 ms | 13 ms | 8.47 | lost |
| stim | build | rotated q=2 d=17 | dep | warm | 131 ms | 16 ms | 8.2 | lost |
| stim | build | rotated q=2 d=17 | dep | first | 139 ms | 17.4 ms | 7.99 | lost |
| stim | build | rotated q=2 d=21 | dep | warm | 264 ms | 30.3 ms | 8.72 | lost |
| stim | build | rotated q=2 d=21 | dep | first | 340 ms | 32.3 ms | 10.6 | lost |
| stim | build | unrotated q=2 d=3 | dep | warm | 620 us | 169 us | 3.67 | lost |
| stim | build | unrotated q=2 d=3 | dep | first | 833 us | 226 us | 3.68 | lost |
| stim | build | unrotated q=2 d=5 | dep | warm | 2.21 ms | 695 us | 3.18 | lost |
| stim | build | unrotated q=2 d=5 | dep | first | 3.2 ms | 1.36 ms | 2.35 | lost |
| stim | build | unrotated q=2 d=7 | dep | warm | 8.76 ms | 1.9 ms | 4.61 | lost |
| stim | build | unrotated q=2 d=7 | dep | first | 13.2 ms | 2.3 ms | 5.73 | lost |
| stim | build | unrotated q=2 d=9 | dep | warm | 13.7 ms | 4.11 ms | 3.33 | lost |
| stim | build | unrotated q=2 d=9 | dep | first | 16.1 ms | 4.67 ms | 3.44 | lost |
| stim | build | unrotated q=2 d=11 | dep | warm | 86.8 ms | 8.21 ms | 10.6 | lost |
| stim | build | unrotated q=2 d=11 | dep | first | 28.9 ms | 9.07 ms | 3.18 | lost |
| stim | build | unrotated q=2 d=13 | dep | warm | 110 ms | 13.4 ms | 8.19 | lost |
| stim | build | unrotated q=2 d=13 | dep | first | 121 ms | 14.8 ms | 8.17 | lost |
| stim | build | unrotated q=2 d=15 | dep | warm | 226 ms | 20.6 ms | 11 | lost |
| stim | build | unrotated q=2 d=15 | dep | first | 252 ms | 22.1 ms | 11.4 | lost |
| stim | build | unrotated q=2 d=17 | dep | warm | 252 ms | 30.3 ms | 8.33 | lost |
| stim | build | unrotated q=2 d=17 | dep | first | 264 ms | 32.8 ms | 8.04 | lost |
| stim | dem | repetition q=2 d=3 | dep | warm | 836 us | 42.5 us | 19.7 | lost |
| stim | dem | repetition q=2 d=3 | dep | first | 95.5 ms | 88.7 us | 1.08e+03 | lost |
| stim | dem | repetition q=2 d=5 | dep | warm | 1.57 ms | 169 us | 9.26 | lost |
| stim | dem | repetition q=2 d=5 | dep | first | 94.4 ms | 291 us | 325 | lost |
| stim | dem | repetition q=2 d=9 | dep | warm | 3.87 ms | 773 us | 5.01 | lost |
| stim | dem | repetition q=2 d=9 | dep | first | 96.5 ms | 896 us | 108 | lost |
| stim | dem | repetition q=2 d=17 | dep | warm | 12.2 ms | 3.46 ms | 3.53 | lost |
| stim | dem | repetition q=2 d=17 | dep | first | 106 ms | 3.62 ms | 29.3 | lost |
| stim | dem | repetition q=2 d=33 | dep | warm | 45.7 ms | 16.3 ms | 2.8 | lost |
| stim | dem | repetition q=2 d=33 | dep | first | 148 ms | 16.4 ms | 9.02 | lost |
| stim | dem | repetition q=2 d=65 | dep | warm | 176 ms | 77.8 ms | 2.26 | lost |
| stim | dem | repetition q=2 d=65 | dep | first | 281 ms | 77.8 ms | 3.61 | lost |
| stim | dem | repetition q=2 d=101 | dep | warm | 436 ms | 195 ms | 2.24 | lost |
| stim | dem | repetition q=2 d=101 | dep | first | 559 ms | 200 ms | 2.79 | lost |
| stim | dem | rotated q=2 d=3 | dep | warm | 1.93 ms | 453 us | 4.26 | lost |
| stim | dem | rotated q=2 d=3 | dep | first | 96.9 ms | 604 us | 161 | lost |
| stim | dem | rotated q=2 d=5 | dep | warm | 7 ms | 3.75 ms | 1.87 | lost |
| stim | dem | rotated q=2 d=5 | dep | first | 100 ms | 4.04 ms | 24.8 | lost |
| stim | dem | rotated q=2 d=7 | dep | warm | 18.7 ms | 13.1 ms | 1.43 | lost |
| stim | dem | rotated q=2 d=7 | dep | first | 116 ms | 13.5 ms | 8.56 | lost |
| stim | dem | rotated q=2 d=9 | dep | warm | 39.5 ms | 31.4 ms | 1.25 | lost |
| stim | dem | rotated q=2 d=9 | dep | first | 141 ms | 32.4 ms | 4.37 | lost |
| stim | dem | rotated q=2 d=11 | dep | warm | 74 ms | 61.7 ms | 1.2 | lost |
| stim | dem | rotated q=2 d=11 | dep | first | 181 ms | 63.4 ms | 2.85 | lost |
| stim | dem | rotated q=2 d=13 | dep | warm | 126 ms | 110 ms | 1.15 | lost |
| stim | dem | rotated q=2 d=13 | dep | first | 227 ms | 115 ms | 1.98 | lost |
| stim | dem | rotated q=2 d=15 | dep | warm | 195 ms | 180 ms | 1.08 | tied |
| stim | dem | rotated q=2 d=15 | dep | first | 306 ms | 188 ms | 1.63 | lost |
| stim | dem | rotated q=2 d=17 | dep | warm | 292 ms | 271 ms | 1.08 | tied |
| stim | dem | rotated q=2 d=17 | dep | first | 406 ms | 275 ms | 1.47 | lost |
| stim | dem | rotated q=2 d=21 | dep | warm | 546 ms | 547 ms | 0.999 | tied |
| stim | dem | rotated q=2 d=21 | dep | first | 672 ms | 560 ms | 1.2 | lost |
| stim | dem | unrotated q=2 d=3 | dep | warm | 2.68 ms | 922 us | 2.9 | lost |
| stim | dem | unrotated q=2 d=3 | dep | first | 95.1 ms | 1.07 ms | 89.3 | lost |
| stim | dem | unrotated q=2 d=5 | dep | warm | 11.3 ms | 7.52 ms | 1.51 | lost |
| stim | dem | unrotated q=2 d=5 | dep | first | 106 ms | 7.86 ms | 13.4 | lost |
| stim | dem | unrotated q=2 d=7 | dep | warm | 32.9 ms | 25.8 ms | 1.27 | lost |
| stim | dem | unrotated q=2 d=7 | dep | first | 130 ms | 26.5 ms | 4.9 | lost |
| stim | dem | unrotated q=2 d=9 | dep | warm | 73.9 ms | 61.4 ms | 1.2 | lost |
| stim | dem | unrotated q=2 d=9 | dep | first | 174 ms | 63.3 ms | 2.75 | lost |
| stim | dem | unrotated q=2 d=11 | dep | warm | 142 ms | 127 ms | 1.12 | lost |
| stim | dem | unrotated q=2 d=11 | dep | first | 245 ms | 130 ms | 1.88 | lost |
| stim | dem | unrotated q=2 d=13 | dep | warm | 239 ms | 216 ms | 1.11 | lost |
| stim | dem | unrotated q=2 d=13 | dep | first | 348 ms | 225 ms | 1.55 | lost |
| stim | dem | unrotated q=2 d=15 | dep | warm | 387 ms | 367 ms | 1.05 | tied |
| stim | dem | unrotated q=2 d=15 | dep | first | 495 ms | 376 ms | 1.32 | lost |
| stim | dem | unrotated q=2 d=17 | dep | warm | 557 ms | 544 ms | 1.02 | tied |
| stim | dem | unrotated q=2 d=17 | dep | first | 678 ms | 552 ms | 1.23 | lost |
| stim | frame_compile | repetition q=2 d=3 | dep | warm | 950 us | 7.53 us | 126 | lost |
| stim | frame_compile | repetition q=2 d=3 | dep | first | 42.7 ms | 175 us | 244 | lost |
| stim | frame_compile | repetition q=2 d=5 | dep | warm | 1.71 ms | 9.99 us | 171 | lost |
| stim | frame_compile | repetition q=2 d=5 | dep | first | 42 ms | 234 us | 180 | lost |
| stim | frame_compile | repetition q=2 d=9 | dep | warm | 4.09 ms | 16.7 us | 244 | lost |
| stim | frame_compile | repetition q=2 d=9 | dep | first | 46.1 ms | 195 us | 237 | lost |
| stim | frame_compile | repetition q=2 d=17 | dep | warm | 13.2 ms | 29.6 us | 445 | lost |
| stim | frame_compile | repetition q=2 d=17 | dep | first | 55.2 ms | 300 us | 184 | lost |
| stim | frame_compile | repetition q=2 d=33 | dep | warm | 49.1 ms | 87.1 us | 564 | lost |
| stim | frame_compile | repetition q=2 d=33 | dep | first | 92.6 ms | 363 us | 255 | lost |
| stim | frame_compile | repetition q=2 d=65 | dep | warm | 191 ms | 302 us | 631 | lost |
| stim | frame_compile | repetition q=2 d=65 | dep | first | 332 ms | 606 us | 547 | lost |
| stim | frame_compile | repetition q=2 d=101 | dep | warm | 590 ms | 724 us | 814 | lost |
| stim | frame_compile | repetition q=2 d=101 | dep | first | 661 ms | 1.44 ms | 460 | lost |
| stim | frame_compile | rotated q=2 d=3 | dep | warm | 2.14 ms | 11 us | 194 | lost |
| stim | frame_compile | rotated q=2 d=3 | dep | first | 43.8 ms | 178 us | 246 | lost |
| stim | frame_compile | rotated q=2 d=5 | dep | warm | 7.43 ms | 19 us | 391 | lost |
| stim | frame_compile | rotated q=2 d=5 | dep | first | 55.9 ms | 291 us | 192 | lost |
| stim | frame_compile | rotated q=2 d=7 | dep | warm | 20 ms | 38.7 us | 517 | lost |
| stim | frame_compile | rotated q=2 d=7 | dep | first | 69.2 ms | 317 us | 218 | lost |
| stim | frame_compile | rotated q=2 d=9 | dep | warm | 41.3 ms | 71.8 us | 576 | lost |
| stim | frame_compile | rotated q=2 d=9 | dep | first | 84.8 ms | 389 us | 218 | lost |
| stim | frame_compile | rotated q=2 d=11 | dep | warm | 76.3 ms | 125 us | 612 | lost |
| stim | frame_compile | rotated q=2 d=11 | dep | first | 121 ms | 426 us | 284 | lost |
| stim | frame_compile | rotated q=2 d=13 | dep | warm | 128 ms | 197 us | 650 | lost |
| stim | frame_compile | rotated q=2 d=13 | dep | first | 182 ms | 527 us | 345 | lost |
| stim | frame_compile | rotated q=2 d=15 | dep | warm | 200 ms | 308 us | 649 | lost |
| stim | frame_compile | rotated q=2 d=15 | dep | first | 350 ms | 695 us | 504 | lost |
| stim | frame_compile | rotated q=2 d=17 | dep | warm | 314 ms | 428 us | 733 | lost |
| stim | frame_compile | rotated q=2 d=17 | dep | first | 467 ms | 800 us | 584 | lost |
| stim | frame_compile | rotated q=2 d=21 | dep | warm | 728 ms | 802 us | 909 | lost |
| stim | frame_compile | rotated q=2 d=21 | dep | first | 779 ms | 1.22 ms | 637 | lost |
| stim | frame_compile | unrotated q=2 d=3 | dep | warm | 2.87 ms | 11.2 us | 256 | lost |
| stim | frame_compile | unrotated q=2 d=3 | dep | first | 45 ms | 201 us | 224 | lost |
| stim | frame_compile | unrotated q=2 d=5 | dep | warm | 12.3 ms | 26.4 us | 467 | lost |
| stim | frame_compile | unrotated q=2 d=5 | dep | first | 62.1 ms | 309 us | 201 | lost |
| stim | frame_compile | unrotated q=2 d=7 | dep | warm | 34.8 ms | 59.7 us | 583 | lost |
| stim | frame_compile | unrotated q=2 d=7 | dep | first | 78.7 ms | 350 us | 225 | lost |
| stim | frame_compile | unrotated q=2 d=9 | dep | warm | 76.3 ms | 123 us | 619 | lost |
| stim | frame_compile | unrotated q=2 d=9 | dep | first | 123 ms | 413 us | 296 | lost |
| stim | frame_compile | unrotated q=2 d=11 | dep | warm | 147 ms | 216 us | 680 | lost |
| stim | frame_compile | unrotated q=2 d=11 | dep | first | 291 ms | 517 us | 564 | lost |
| stim | frame_compile | unrotated q=2 d=13 | dep | warm | 254 ms | 357 us | 711 | lost |
| stim | frame_compile | unrotated q=2 d=13 | dep | first | 426 ms | 689 us | 618 | lost |
| stim | frame_compile | unrotated q=2 d=15 | dep | warm | 429 ms | 546 us | 785 | lost |
| stim | frame_compile | unrotated q=2 d=15 | dep | first | 579 ms | 1.01 ms | 571 | lost |
| stim | frame_compile | unrotated q=2 d=17 | dep | warm | 759 ms | 815 us | 932 | lost |
| stim | frame_compile | unrotated q=2 d=17 | dep | first | 822 ms | 1.2 ms | 685 | lost |
| stim | frame_sample | repetition q=2 d=3 | dep | warm | 33.3 ns/shot | 23.7 ns/shot | 1.41 | lost |
| stim | frame_sample | repetition q=2 d=3 | dep | first | 984 us/shot | 8.94 us/shot | 110 | lost |
| stim | frame_sample | repetition q=2 d=5 | dep | warm | 92.9 ns/shot | 58.5 ns/shot | 1.59 | lost |
| stim | frame_sample | repetition q=2 d=5 | dep | first | 1.62 ms/shot | 10.5 us/shot | 155 | lost |
| stim | frame_sample | repetition q=2 d=9 | dep | warm | 314 ns/shot | 223 ns/shot | 1.41 | lost |
| stim | frame_sample | repetition q=2 d=9 | dep | first | 4.04 ms/shot | 17 us/shot | 238 | lost |
| stim | frame_sample | repetition q=2 d=17 | dep | warm | 1.16 us/shot | 735 ns/shot | 1.57 | lost |
| stim | frame_sample | repetition q=2 d=17 | dep | first | 95.3 ms/shot | 40.6 us/shot | 2.34e+03 | lost |
| stim | frame_sample | repetition q=2 d=33 | dep | warm | 4.67 us/shot | 2.69 us/shot | 1.74 | lost |
| stim | frame_sample | repetition q=2 d=33 | dep | first | 47.9 ms/shot | 103 us/shot | 466 | lost |
| stim | frame_sample | repetition q=2 d=65 | dep | warm | 22.7 us/shot | 11.1 us/shot | 2.04 | lost |
| stim | frame_sample | repetition q=2 d=65 | dep | first | 288 ms/shot | 351 us/shot | 822 | lost |
| stim | frame_sample | repetition q=2 d=101 | dep | warm | 123 us/shot | 27.8 us/shot | 4.43 | lost |
| stim | frame_sample | repetition q=2 d=101 | dep | first | 459 ms/shot | 806 us/shot | 569 | lost |
| stim | frame_sample | rotated q=2 d=3 | dep | warm | 181 ns/shot | 61.8 ns/shot | 2.92 | lost |
| stim | frame_sample | rotated q=2 d=3 | dep | first | 2.07 ms/shot | 12.3 us/shot | 167 | lost |
| stim | frame_sample | rotated q=2 d=5 | dep | warm | 906 ns/shot | 413 ns/shot | 2.2 | lost |
| stim | frame_sample | rotated q=2 d=5 | dep | first | 7.33 ms/shot | 21.9 us/shot | 335 | lost |
| stim | frame_sample | rotated q=2 d=7 | dep | warm | 2.59 us/shot | 883 ns/shot | 2.93 | lost |
| stim | frame_sample | rotated q=2 d=7 | dep | first | 19.6 ms/shot | 49.5 us/shot | 397 | lost |
| stim | frame_sample | rotated q=2 d=9 | dep | warm | 5.81 us/shot | 1.9 us/shot | 3.06 | lost |
| stim | frame_sample | rotated q=2 d=9 | dep | first | 41 ms/shot | 79.6 us/shot | 515 | lost |
| stim | frame_sample | rotated q=2 d=11 | dep | warm | 11.1 us/shot | 3.45 us/shot | 3.21 | lost |
| stim | frame_sample | rotated q=2 d=11 | dep | first | 74.8 ms/shot | 131 us/shot | 570 | lost |
| stim | frame_sample | rotated q=2 d=13 | dep | warm | 20.3 us/shot | 5.67 us/shot | 3.59 | lost |
| stim | frame_sample | rotated q=2 d=13 | dep | first | 127 ms/shot | 208 us/shot | 611 | lost |
| stim | frame_sample | rotated q=2 d=15 | dep | warm | 36.2 us/shot | 9.66 us/shot | 3.75 | lost |
| stim | frame_sample | rotated q=2 d=15 | dep | first | 302 ms/shot | 314 us/shot | 960 | lost |
| stim | frame_sample | rotated q=2 d=17 | dep | warm | 63.3 us/shot | 13.8 us/shot | 4.59 | lost |
| stim | frame_sample | rotated q=2 d=17 | dep | first | 317 ms/shot | 445 us/shot | 712 | lost |
| stim | frame_sample | rotated q=2 d=21 | dep | warm | 238 us/shot | 25.1 us/shot | 9.46 | lost |
| stim | frame_sample | rotated q=2 d=21 | dep | first | 585 ms/shot | 829 us/shot | 706 | lost |
| stim | frame_sample | unrotated q=2 d=3 | dep | warm | 279 ns/shot | 94 ns/shot | 2.97 | lost |
| stim | frame_sample | unrotated q=2 d=3 | dep | first | 2.84 ms/shot | 14.7 us/shot | 193 | lost |
| stim | frame_sample | unrotated q=2 d=5 | dep | warm | 1.57 us/shot | 750 ns/shot | 2.1 | lost |
| stim | frame_sample | unrotated q=2 d=5 | dep | first | 12.2 ms/shot | 40.1 us/shot | 304 | lost |
| stim | frame_sample | unrotated q=2 d=7 | dep | warm | 4.86 us/shot | 1.59 us/shot | 3.05 | lost |
| stim | frame_sample | unrotated q=2 d=7 | dep | first | 34.3 ms/shot | 65.8 us/shot | 521 | lost |
| stim | frame_sample | unrotated q=2 d=9 | dep | warm | 11.5 us/shot | 3.44 us/shot | 3.33 | lost |
| stim | frame_sample | unrotated q=2 d=9 | dep | first | 76.1 ms/shot | 150 us/shot | 508 | lost |
| stim | frame_sample | unrotated q=2 d=11 | dep | warm | 23.4 us/shot | 6.91 us/shot | 3.38 | lost |
| stim | frame_sample | unrotated q=2 d=11 | dep | first | 145 ms/shot | 254 us/shot | 571 | lost |
| stim | frame_sample | unrotated q=2 d=13 | dep | warm | 50.6 us/shot | 12.2 us/shot | 4.15 | lost |
| stim | frame_sample | unrotated q=2 d=13 | dep | first | 252 ms/shot | 376 us/shot | 669 | lost |
| stim | frame_sample | unrotated q=2 d=15 | dep | warm | 88.8 us/shot | 18.1 us/shot | 4.91 | lost |
| stim | frame_sample | unrotated q=2 d=15 | dep | first | 528 ms/shot | 641 us/shot | 823 | lost |
| stim | frame_sample | unrotated q=2 d=17 | dep | warm | 250 us/shot | 25.4 us/shot | 9.85 | lost |
| stim | frame_sample | unrotated q=2 d=17 | dep | first | 618 ms/shot | 829 us/shot | 746 | lost |
| stim | dem_compile | repetition q=2 d=3 | dep | warm | 184 us | 6.78 us | 27.1 | lost |
| stim | dem_compile | repetition q=2 d=3 | dep | first | 7.46 ms | 52.9 us | 141 | lost |
| stim | dem_compile | repetition q=2 d=5 | dep | warm | 236 us | 10 us | 23.6 | lost |
| stim | dem_compile | repetition q=2 d=5 | dep | first | 7.35 ms | 65.9 us | 112 | lost |
| stim | dem_compile | repetition q=2 d=9 | dep | warm | 421 us | 21.5 us | 19.6 | lost |
| stim | dem_compile | repetition q=2 d=9 | dep | first | 7.51 ms | 82.9 us | 90.6 | lost |
| stim | dem_compile | repetition q=2 d=17 | dep | warm | 1.12 ms | 66.5 us | 16.8 | lost |
| stim | dem_compile | repetition q=2 d=17 | dep | first | 8.15 ms | 141 us | 57.8 | lost |
| stim | dem_compile | repetition q=2 d=33 | dep | warm | 3.64 ms | 234 us | 15.6 | lost |
| stim | dem_compile | repetition q=2 d=33 | dep | first | 11.7 ms | 330 us | 35.4 | lost |
| stim | dem_compile | repetition q=2 d=65 | dep | warm | 13.6 ms | 987 us | 13.8 | lost |
| stim | dem_compile | repetition q=2 d=65 | dep | first | 22.8 ms | 1.13 ms | 20.2 | lost |
| stim | dem_compile | repetition q=2 d=101 | dep | warm | 34.4 ms | 2.39 ms | 14.4 | lost |
| stim | dem_compile | repetition q=2 d=101 | dep | first | 43.2 ms | 2.79 ms | 15.5 | lost |
| stim | dem_compile | rotated q=2 d=3 | dep | warm | 366 us | 23 us | 15.9 | lost |
| stim | dem_compile | rotated q=2 d=3 | dep | first | 7.39 ms | 83.7 us | 88.3 | lost |
| stim | dem_compile | rotated q=2 d=5 | dep | warm | 1.03 ms | 141 us | 7.34 | lost |
| stim | dem_compile | rotated q=2 d=5 | dep | first | 8.02 ms | 230 us | 34.8 | lost |
| stim | dem_compile | rotated q=2 d=7 | dep | warm | 2.62 ms | 460 us | 5.71 | lost |
| stim | dem_compile | rotated q=2 d=7 | dep | first | 9.71 ms | 574 us | 16.9 | lost |
| stim | dem_compile | rotated q=2 d=9 | dep | warm | 5.49 ms | 1.09 ms | 5.05 | lost |
| stim | dem_compile | rotated q=2 d=9 | dep | first | 13 ms | 1.22 ms | 10.7 | lost |
| stim | dem_compile | rotated q=2 d=11 | dep | warm | 10.1 ms | 2.13 ms | 4.76 | lost |
| stim | dem_compile | rotated q=2 d=11 | dep | first | 18.1 ms | 3.57 ms | 5.07 | lost |
| stim | dem_compile | rotated q=2 d=13 | dep | warm | 17 ms | 3.64 ms | 4.66 | lost |
| stim | dem_compile | rotated q=2 d=13 | dep | first | 25.6 ms | 3.88 ms | 6.6 | lost |
| stim | dem_compile | rotated q=2 d=15 | dep | warm | 27.5 ms | 5.87 ms | 4.68 | lost |
| stim | dem_compile | rotated q=2 d=15 | dep | first | 35.6 ms | 6.17 ms | 5.77 | lost |
| stim | dem_compile | rotated q=2 d=17 | dep | warm | 39.9 ms | 8.79 ms | 4.54 | lost |
| stim | dem_compile | rotated q=2 d=17 | dep | first | 50.7 ms | 8.99 ms | 5.64 | lost |
| stim | dem_compile | rotated q=2 d=21 | dep | warm | 78.7 ms | 17.3 ms | 4.54 | lost |
| stim | dem_compile | rotated q=2 d=21 | dep | first | 88.7 ms | 18.3 ms | 4.85 | lost |
| stim | dem_compile | unrotated q=2 d=3 | dep | warm | 428 us | 38.4 us | 11.2 | lost |
| stim | dem_compile | unrotated q=2 d=3 | dep | first | 7.25 ms | 113 us | 64.2 | lost |
| stim | dem_compile | unrotated q=2 d=5 | dep | warm | 1.68 ms | 262 us | 6.4 | lost |
| stim | dem_compile | unrotated q=2 d=5 | dep | first | 8.8 ms | 447 us | 19.7 | lost |
| stim | dem_compile | unrotated q=2 d=7 | dep | warm | 4.62 ms | 908 us | 5.09 | lost |
| stim | dem_compile | unrotated q=2 d=7 | dep | first | 12 ms | 1.06 ms | 11.3 | lost |
| stim | dem_compile | unrotated q=2 d=9 | dep | warm | 10.1 ms | 2.18 ms | 4.64 | lost |
| stim | dem_compile | unrotated q=2 d=9 | dep | first | 18 ms | 2.42 ms | 7.43 | lost |
| stim | dem_compile | unrotated q=2 d=11 | dep | warm | 19.4 ms | 4.27 ms | 4.56 | lost |
| stim | dem_compile | unrotated q=2 d=11 | dep | first | 27.7 ms | 4.84 ms | 5.74 | lost |
| stim | dem_compile | unrotated q=2 d=13 | dep | warm | 32.9 ms | 7.3 ms | 4.5 | lost |
| stim | dem_compile | unrotated q=2 d=13 | dep | first | 41.5 ms | 7.56 ms | 5.49 | lost |
| stim | dem_compile | unrotated q=2 d=15 | dep | warm | 53.1 ms | 11.7 ms | 4.54 | lost |
| stim | dem_compile | unrotated q=2 d=15 | dep | first | 61.4 ms | 12 ms | 5.11 | lost |
| stim | dem_compile | unrotated q=2 d=17 | dep | warm | 77.8 ms | 17.4 ms | 4.48 | lost |
| stim | dem_compile | unrotated q=2 d=17 | dep | first | 88.1 ms | 27.6 ms | 3.19 | lost |
| stim | dem_sample | repetition q=2 d=3 | dep | warm | 9.44 ns/shot | 19.5 ns/shot | 0.484 | won |
| stim | dem_sample | repetition q=2 d=3 | dep | first | 35.2 us/shot | 7.39 us/shot | 4.77 | lost |
| stim | dem_sample | repetition q=2 d=5 | dep | warm | 16.7 ns/shot | 52.2 ns/shot | 0.319 | won |
| stim | dem_sample | repetition q=2 d=5 | dep | first | 31.6 us/shot | 10.7 us/shot | 2.95 | lost |
| stim | dem_sample | repetition q=2 d=9 | dep | warm | 73.7 ns/shot | 210 ns/shot | 0.351 | won |
| stim | dem_sample | repetition q=2 d=9 | dep | first | 41.7 us/shot | 22.1 us/shot | 1.89 | lost |
| stim | dem_sample | repetition q=2 d=17 | dep | warm | 231 ns/shot | 697 ns/shot | 0.331 | won |
| stim | dem_sample | repetition q=2 d=17 | dep | first | 57.4 us/shot | 60.5 us/shot | 0.949 | tied |
| stim | dem_sample | repetition q=2 d=33 | dep | warm | 832 ns/shot | 2.59 us/shot | 0.322 | won |
| stim | dem_sample | repetition q=2 d=33 | dep | first | 123 us/shot | 205 us/shot | 0.599 | won |
| stim | dem_sample | repetition q=2 d=65 | dep | warm | 3.21 us/shot | 10.7 us/shot | 0.301 | won |
| stim | dem_sample | repetition q=2 d=65 | dep | first | 401 us/shot | 873 us/shot | 0.46 | won |
| stim | dem_sample | repetition q=2 d=101 | dep | warm | 7.98 us/shot | 26.8 us/shot | 0.298 | won |
| stim | dem_sample | repetition q=2 d=101 | dep | first | 915 us/shot | 2.37 ms/shot | 0.386 | won |
| stim | dem_sample | rotated q=2 d=3 | dep | warm | 23.3 ns/shot | 55.6 ns/shot | 0.419 | won |
| stim | dem_sample | rotated q=2 d=3 | dep | first | 34.9 us/shot | 21.4 us/shot | 1.63 | lost |
| stim | dem_sample | rotated q=2 d=5 | dep | warm | 135 ns/shot | 408 ns/shot | 0.33 | won |
| stim | dem_sample | rotated q=2 d=5 | dep | first | 55.7 us/shot | 97.3 us/shot | 0.572 | won |
| stim | dem_sample | rotated q=2 d=7 | dep | warm | 347 ns/shot | 883 ns/shot | 0.393 | won |
| stim | dem_sample | rotated q=2 d=7 | dep | first | 82 us/shot | 321 us/shot | 0.256 | won |
| stim | dem_sample | rotated q=2 d=9 | dep | warm | 736 ns/shot | 1.91 us/shot | 0.385 | won |
| stim | dem_sample | rotated q=2 d=9 | dep | first | 145 us/shot | 763 us/shot | 0.19 | won |
| stim | dem_sample | rotated q=2 d=11 | dep | warm | 1.35 us/shot | 3.51 us/shot | 0.384 | won |
| stim | dem_sample | rotated q=2 d=11 | dep | first | 282 us/shot | 1.5 ms/shot | 0.188 | won |
| stim | dem_sample | rotated q=2 d=13 | dep | warm | 2.26 us/shot | 5.86 us/shot | 0.385 | won |
| stim | dem_sample | rotated q=2 d=13 | dep | first | 423 us/shot | 2.53 ms/shot | 0.167 | won |
| stim | dem_sample | rotated q=2 d=15 | dep | warm | 3.48 us/shot | 9.98 us/shot | 0.349 | won |
| stim | dem_sample | rotated q=2 d=15 | dep | first | 585 us/shot | 4 ms/shot | 0.146 | won |
| stim | dem_sample | rotated q=2 d=17 | dep | warm | 5.2 us/shot | 14.3 us/shot | 0.363 | won |
| stim | dem_sample | rotated q=2 d=17 | dep | first | 835 us/shot | 5.96 ms/shot | 0.14 | won |
| stim | dem_sample | rotated q=2 d=21 | dep | warm | 10 us/shot | 27.1 us/shot | 0.369 | won |
| stim | dem_sample | rotated q=2 d=21 | dep | first | 1.58 ms/shot | 11.5 ms/shot | 0.137 | won |
| stim | dem_sample | unrotated q=2 d=3 | dep | warm | 46.4 ns/shot | 88.4 ns/shot | 0.525 | won |
| stim | dem_sample | unrotated q=2 d=3 | dep | first | 38.1 us/shot | 29.8 us/shot | 1.28 | lost |
| stim | dem_sample | unrotated q=2 d=5 | dep | warm | 212 ns/shot | 748 ns/shot | 0.283 | won |
| stim | dem_sample | unrotated q=2 d=5 | dep | first | 64.2 us/shot | 181 us/shot | 0.354 | won |
| stim | dem_sample | unrotated q=2 d=7 | dep | warm | 617 ns/shot | 1.61 us/shot | 0.383 | won |
| stim | dem_sample | unrotated q=2 d=7 | dep | first | 130 us/shot | 658 us/shot | 0.197 | won |
| stim | dem_sample | unrotated q=2 d=9 | dep | warm | 1.34 us/shot | 3.46 us/shot | 0.388 | won |
| stim | dem_sample | unrotated q=2 d=9 | dep | first | 229 us/shot | 1.49 ms/shot | 0.154 | won |
| stim | dem_sample | unrotated q=2 d=11 | dep | warm | 2.53 us/shot | 6.84 us/shot | 0.369 | won |
| stim | dem_sample | unrotated q=2 d=11 | dep | first | 462 us/shot | 2.96 ms/shot | 0.156 | won |
| stim | dem_sample | unrotated q=2 d=13 | dep | warm | 4.27 us/shot | 12.5 us/shot | 0.342 | won |
| stim | dem_sample | unrotated q=2 d=13 | dep | first | 708 us/shot | 5.03 ms/shot | 0.141 | won |
| stim | dem_sample | unrotated q=2 d=15 | dep | warm | 6.79 us/shot | 19.1 us/shot | 0.355 | won |
| stim | dem_sample | unrotated q=2 d=15 | dep | first | 1.11 ms/shot | 7.82 ms/shot | 0.142 | won |
| stim | dem_sample | unrotated q=2 d=17 | dep | warm | 9.97 us/shot | 27.6 us/shot | 0.361 | won |
| stim | dem_sample | unrotated q=2 d=17 | dep | first | 1.62 ms/shot | 11.6 ms/shot | 0.139 | won |
| stim | decoder_compile | repetition q=2 d=3 | dep | warm | 310 us | 21.4 us | 14.5 | lost |
| stim | decoder_compile | repetition q=2 d=3 | dep | first | 8.02 ms | 118 us | 67.8 | lost |
| stim | decoder_compile | repetition q=2 d=5 | dep | warm | 754 us | 54.1 us | 13.9 | lost |
| stim | decoder_compile | repetition q=2 d=5 | dep | first | 9.21 ms | 153 us | 60.3 | lost |
| stim | decoder_compile | repetition q=2 d=9 | dep | warm | 2.26 ms | 157 us | 14.4 | lost |
| stim | decoder_compile | repetition q=2 d=9 | dep | first | 10.4 ms | 249 us | 41.8 | lost |
| stim | decoder_compile | repetition q=2 d=17 | dep | warm | 7.34 ms | 530 us | 13.9 | lost |
| stim | decoder_compile | repetition q=2 d=17 | dep | first | 15.7 ms | 622 us | 25.2 | lost |
| stim | decoder_compile | repetition q=2 d=33 | dep | warm | 29.7 ms | 1.96 ms | 15.2 | lost |
| stim | decoder_compile | repetition q=2 d=33 | dep | first | 37.8 ms | 2.13 ms | 17.8 | lost |
| stim | decoder_compile | repetition q=2 d=65 | dep | warm | 117 ms | 7.45 ms | 15.7 | lost |
| stim | decoder_compile | repetition q=2 d=65 | dep | first | 129 ms | 7.89 ms | 16.3 | lost |
| stim | decoder_compile | repetition q=2 d=101 | dep | warm | 440 ms | 18 ms | 24.5 | lost |
| stim | decoder_compile | repetition q=2 d=101 | dep | first | 450 ms | 18.3 ms | 24.5 | lost |
| stim | decoder_compile | rotated q=2 d=3 | dep | warm | 2.33 ms | 226 us | 10.3 | lost |
| stim | decoder_compile | rotated q=2 d=3 | dep | first | 6.66 ms | 344 us | 19.3 | lost |
| stim | decoder_compile | rotated q=2 d=5 | dep | warm | 13.2 ms | 1.52 ms | 8.68 | lost |
| stim | decoder_compile | rotated q=2 d=5 | dep | first | 18.2 ms | 1.82 ms | 10 | lost |
| stim | decoder_compile | rotated q=2 d=7 | dep | warm | 40.7 ms | 4.64 ms | 8.79 | lost |
| stim | decoder_compile | rotated q=2 d=7 | dep | first | 47 ms | 4.89 ms | 9.63 | lost |
| stim | decoder_compile | rotated q=2 d=9 | dep | warm | 91.1 ms | 10.3 ms | 8.83 | lost |
| stim | decoder_compile | rotated q=2 d=9 | dep | first | 98.7 ms | 10.9 ms | 9.07 | lost |
| stim | decoder_compile | rotated q=2 d=11 | dep | warm | 175 ms | 19.5 ms | 8.98 | lost |
| stim | decoder_compile | rotated q=2 d=11 | dep | first | 180 ms | 19.9 ms | 9.06 | lost |
| stim | decoder_compile | rotated q=2 d=13 | dep | warm | 405 ms | 33 ms | 12.3 | lost |
| stim | decoder_compile | rotated q=2 d=13 | dep | first | 425 ms | 33.6 ms | 12.7 | lost |
| stim | decoder_compile | rotated q=2 d=15 | dep | warm | 605 ms | 52.2 ms | 11.6 | lost |
| stim | decoder_compile | rotated q=2 d=15 | dep | first | 620 ms | 54 ms | 11.5 | lost |
| stim | decoder_compile | rotated q=2 d=17 | dep | warm | 856 ms | 78.4 ms | 10.9 | lost |
| stim | decoder_compile | rotated q=2 d=17 | dep | first | 869 ms | 78.5 ms | 11.1 | lost |
| stim | decoder_compile | rotated q=2 d=21 | dep | warm | 1.58 s | 148 ms | 10.7 | lost |
| stim | decoder_compile | rotated q=2 d=21 | dep | first | 1.65 s | 149 ms | 11.1 | lost |
| stim | decoder_compile | unrotated q=2 d=3 | dep | warm | 3.83 ms | 435 us | 8.8 | lost |
| stim | decoder_compile | unrotated q=2 d=3 | dep | first | 8.14 ms | 557 us | 14.6 | lost |
| stim | decoder_compile | unrotated q=2 d=5 | dep | warm | 24.1 ms | 2.9 ms | 8.3 | lost |
| stim | decoder_compile | unrotated q=2 d=5 | dep | first | 29.5 ms | 3.04 ms | 9.69 | lost |
| stim | decoder_compile | unrotated q=2 d=7 | dep | warm | 76.1 ms | 8.82 ms | 8.63 | lost |
| stim | decoder_compile | unrotated q=2 d=7 | dep | first | 171 ms | 8.98 ms | 19 | lost |
| stim | decoder_compile | unrotated q=2 d=9 | dep | warm | 179 ms | 20.8 ms | 8.59 | lost |
| stim | decoder_compile | unrotated q=2 d=9 | dep | first | 183 ms | 24.9 ms | 7.36 | lost |
| stim | decoder_compile | unrotated q=2 d=11 | dep | warm | 451 ms | 38 ms | 11.9 | lost |
| stim | decoder_compile | unrotated q=2 d=11 | dep | first | 465 ms | 39.4 ms | 11.8 | lost |
| stim | decoder_compile | unrotated q=2 d=13 | dep | warm | 716 ms | 64.6 ms | 11.1 | lost |
| stim | decoder_compile | unrotated q=2 d=13 | dep | first | 733 ms | 65.4 ms | 11.2 | lost |
| stim | decoder_compile | unrotated q=2 d=15 | dep | warm | 1.1 s | 101 ms | 10.9 | lost |
| stim | decoder_compile | unrotated q=2 d=15 | dep | first | 1.14 s | 101 ms | 11.3 | lost |
| stim | decoder_compile | unrotated q=2 d=17 | dep | warm | 1.6 s | 150 ms | 10.7 | lost |
| stim | decoder_compile | unrotated q=2 d=17 | dep | first | 1.63 s | 150 ms | 10.9 | lost |
| stim | decode | repetition q=2 d=3 | dep | warm | 138 ns/shot | 19.6 ns/shot | 7.05 | lost |
| stim | decode | repetition q=2 d=3 | dep | first | 5.97 ms/shot | 216 us/shot | 27.6 | lost |
| stim | decode | repetition q=2 d=5 | dep | warm | 390 ns/shot | 38.3 ns/shot | 10.2 | lost |
| stim | decode | repetition q=2 d=5 | dep | first | 9.53 ms/shot | 252 us/shot | 37.9 | lost |
| stim | decode | repetition q=2 d=9 | dep | warm | 1.21 us/shot | 98.2 ns/shot | 12.3 | lost |
| stim | decode | repetition q=2 d=9 | dep | first | 6.73 ms/shot | 299 us/shot | 22.5 | lost |
| stim | decode | repetition q=2 d=17 | dep | warm | 3.7 us/shot | 350 ns/shot | 10.6 | lost |
| stim | decode | repetition q=2 d=17 | dep | first | 6.8 ms/shot | 455 us/shot | 15 | lost |
| stim | decode | repetition q=2 d=33 | dep | warm | 9.51 us/shot | 1.37 us/shot | 6.92 | lost |
| stim | decode | repetition q=2 d=33 | dep | first | 8.11 ms/shot | 1.05 ms/shot | 7.7 | lost |
| stim | decode | repetition q=2 d=65 | dep | warm | 27.4 us/shot | 5.72 us/shot | 4.79 | lost |
| stim | decode | repetition q=2 d=65 | dep | first | 12.8 ms/shot | 3.74 ms/shot | 3.42 | lost |
| stim | decode | repetition q=2 d=101 | dep | warm | 72.8 us/shot | 15 us/shot | 4.86 | lost |
| stim | decode | repetition q=2 d=101 | dep | first | 27.4 ms/shot | 10.1 ms/shot | 2.73 | lost |
| stim | decode | rotated q=2 d=3 | dep | warm | 620 ns/shot | 49.1 ns/shot | 12.6 | lost |
| stim | decode | rotated q=2 d=3 | dep | first | 6.49 ms/shot | 263 us/shot | 24.6 | lost |
| stim | decode | rotated q=2 d=5 | dep | warm | 2.77 us/shot | 310 ns/shot | 8.94 | lost |
| stim | decode | rotated q=2 d=5 | dep | first | 6.59 ms/shot | 445 us/shot | 14.8 | lost |
| stim | decode | rotated q=2 d=7 | dep | warm | 5.96 us/shot | 1 us/shot | 5.95 | lost |
| stim | decode | rotated q=2 d=7 | dep | first | 7.65 ms/shot | 744 us/shot | 10.3 | lost |
| stim | decode | rotated q=2 d=9 | dep | warm | 9.96 us/shot | 2.31 us/shot | 4.32 | lost |
| stim | decode | rotated q=2 d=9 | dep | first | 8.75 ms/shot | 1.31 ms/shot | 6.7 | lost |
| stim | decode | rotated q=2 d=11 | dep | warm | 15.9 us/shot | 4.46 us/shot | 3.57 | lost |
| stim | decode | rotated q=2 d=11 | dep | first | 9.91 ms/shot | 2.25 ms/shot | 4.41 | lost |
| stim | decode | rotated q=2 d=13 | dep | warm | 25.5 us/shot | 7.77 us/shot | 3.28 | lost |
| stim | decode | rotated q=2 d=13 | dep | first | 14.9 ms/shot | 3.78 ms/shot | 3.95 | lost |
| stim | decode | rotated q=2 d=15 | dep | warm | 38.3 us/shot | 12.6 us/shot | 3.04 | lost |
| stim | decode | rotated q=2 d=15 | dep | first | 16.1 ms/shot | 6.06 ms/shot | 2.66 | lost |
| stim | decode | rotated q=2 d=17 | dep | warm | 58.5 us/shot | 18.8 us/shot | 3.11 | lost |
| stim | decode | rotated q=2 d=17 | dep | first | 25.1 ms/shot | 9.68 ms/shot | 2.6 | lost |
| stim | decode | rotated q=2 d=21 | dep | warm | 123 us/shot | 38.1 us/shot | 3.23 | lost |
| stim | decode | rotated q=2 d=21 | dep | first | 36.1 ms/shot | 18.8 ms/shot | 1.92 | lost |
| stim | decode | unrotated q=2 d=3 | dep | warm | 970 ns/shot | 78 ns/shot | 12.4 | lost |
| stim | decode | unrotated q=2 d=3 | dep | first | 6.32 ms/shot | 305 us/shot | 20.7 | lost |
| stim | decode | unrotated q=2 d=5 | dep | warm | 4.35 us/shot | 599 ns/shot | 7.26 | lost |
| stim | decode | unrotated q=2 d=5 | dep | first | 6.86 ms/shot | 582 us/shot | 11.8 | lost |
| stim | decode | unrotated q=2 d=7 | dep | warm | 9.12 us/shot | 1.97 us/shot | 4.62 | lost |
| stim | decode | unrotated q=2 d=7 | dep | first | 8.5 ms/shot | 1.2 ms/shot | 7.09 | lost |
| stim | decode | unrotated q=2 d=9 | dep | warm | 16.2 us/shot | 4.59 us/shot | 3.53 | lost |
| stim | decode | unrotated q=2 d=9 | dep | first | 9.93 ms/shot | 2.24 ms/shot | 4.43 | lost |
| stim | decode | unrotated q=2 d=11 | dep | warm | 29.3 us/shot | 9.08 us/shot | 3.23 | lost |
| stim | decode | unrotated q=2 d=11 | dep | first | 13.4 ms/shot | 4.22 ms/shot | 3.18 | lost |
| stim | decode | unrotated q=2 d=13 | dep | warm | 46.1 us/shot | 15.9 us/shot | 2.9 | lost |
| stim | decode | unrotated q=2 d=13 | dep | first | 17.9 ms/shot | 7.3 ms/shot | 2.45 | lost |
| stim | decode | unrotated q=2 d=15 | dep | warm | 76.9 us/shot | 25.4 us/shot | 3.03 | lost |
| stim | decode | unrotated q=2 d=15 | dep | first | 24.9 ms/shot | 11.7 ms/shot | 2.13 | lost |
| stim | decode | unrotated q=2 d=17 | dep | warm | 128 us/shot | 38.1 us/shot | 3.37 | lost |
| stim | decode | unrotated q=2 d=17 | dep | first | 46.8 ms/shot | 18.6 ms/shot | 2.51 | lost |
| xtim | build | repetition q=2 d=3 | biased | warm | 330 us | 80.4 us | 4.1 | lost |
| xtim | build | repetition q=2 d=3 | biased | first | 648 us | 174 us | 3.73 | lost |
| xtim | build | repetition q=2 d=9 | biased | warm | 1.34 ms | 372 us | 3.6 | lost |
| xtim | build | repetition q=2 d=9 | biased | first | 1.69 ms | 525 us | 3.23 | lost |
| xtim | build | repetition q=2 d=27 | biased | warm | 7.69 ms | 2.46 ms | 3.12 | lost |
| xtim | build | repetition q=2 d=27 | biased | first | 9.25 ms | 3.16 ms | 2.93 | lost |
| xtim | build | repetition q=2 d=81 | biased | warm | 210 ms | 19.7 ms | 10.6 | lost |
| xtim | build | repetition q=2 d=81 | biased | first | 137 ms | 30.5 ms | 4.5 | lost |
| xtim | build | repetition q=2 d=3 | dep | warm | 234 us | 68.8 us | 3.39 | lost |
| xtim | build | repetition q=2 d=3 | dep | first | 462 us | 166 us | 2.79 | lost |
| xtim | build | repetition q=2 d=9 | dep | warm | 994 us | 327 us | 3.04 | lost |
| xtim | build | repetition q=2 d=9 | dep | first | 1.33 ms | 489 us | 2.73 | lost |
| xtim | build | repetition q=2 d=27 | dep | warm | 6.59 ms | 2.36 ms | 2.79 | lost |
| xtim | build | repetition q=2 d=27 | dep | first | 8.14 ms | 3.14 ms | 2.59 | lost |
| xtim | build | repetition q=2 d=81 | dep | warm | 129 ms | 19 ms | 6.77 | lost |
| xtim | build | repetition q=2 d=81 | dep | first | 142 ms | 29.6 ms | 4.79 | lost |
| xtim | build | rotated q=2 d=3 | biased | warm | 812 us | 196 us | 4.15 | lost |
| xtim | build | rotated q=2 d=3 | biased | first | 1.19 ms | 312 us | 3.82 | lost |
| xtim | build | rotated q=2 d=5 | biased | warm | 2.2 ms | 607 us | 3.61 | lost |
| xtim | build | rotated q=2 d=5 | biased | first | 3.06 ms | 862 us | 3.55 | lost |
| xtim | build | rotated q=2 d=7 | biased | warm | 4.88 ms | 1.43 ms | 3.41 | lost |
| xtim | build | rotated q=2 d=7 | biased | first | 6.15 ms | 2.07 ms | 2.97 | lost |
| xtim | build | rotated q=2 d=9 | biased | warm | 9.32 ms | 3.01 ms | 3.1 | lost |
| xtim | build | rotated q=2 d=9 | biased | first | 11.4 ms | 4.07 ms | 2.8 | lost |
| xtim | build | rotated q=2 d=11 | biased | warm | 15.9 ms | 5.2 ms | 3.06 | lost |
| xtim | build | rotated q=2 d=11 | biased | first | 19.6 ms | 7.44 ms | 2.63 | lost |
| xtim | build | rotated q=2 d=13 | biased | warm | 91.8 ms | 8.72 ms | 10.5 | lost |
| xtim | build | rotated q=2 d=13 | biased | first | 31.1 ms | 11.9 ms | 2.62 | lost |
| xtim | build | rotated q=2 d=15 | biased | warm | 106 ms | 13.2 ms | 8 | lost |
| xtim | build | rotated q=2 d=15 | biased | first | 118 ms | 17.8 ms | 6.63 | lost |
| xtim | build | rotated q=2 d=17 | biased | warm | 132 ms | 19 ms | 6.95 | lost |
| xtim | build | rotated q=2 d=17 | biased | first | 152 ms | 25.3 ms | 6.03 | lost |
| xtim | build | rotated q=2 d=19 | biased | warm | 227 ms | 26.2 ms | 8.66 | lost |
| xtim | build | rotated q=2 d=19 | biased | first | 248 ms | 39.2 ms | 6.32 | lost |
| xtim | build | rotated q=2 d=3 | dep | warm | 533 us | 166 us | 3.21 | lost |
| xtim | build | rotated q=2 d=3 | dep | first | 718 us | 280 us | 2.56 | lost |
| xtim | build | rotated q=2 d=5 | dep | warm | 1.63 ms | 555 us | 2.93 | lost |
| xtim | build | rotated q=2 d=5 | dep | first | 1.88 ms | 825 us | 2.28 | lost |
| xtim | build | rotated q=2 d=7 | dep | warm | 3.7 ms | 1.39 ms | 2.67 | lost |
| xtim | build | rotated q=2 d=7 | dep | first | 4.65 ms | 1.93 ms | 2.42 | lost |
| xtim | build | rotated q=2 d=9 | dep | warm | 7.49 ms | 2.86 ms | 2.62 | lost |
| xtim | build | rotated q=2 d=9 | dep | first | 9.29 ms | 4 ms | 2.32 | lost |
| xtim | build | rotated q=2 d=11 | dep | warm | 13.6 ms | 5.03 ms | 2.71 | lost |
| xtim | build | rotated q=2 d=11 | dep | first | 15.8 ms | 6.92 ms | 2.28 | lost |
| xtim | build | rotated q=2 d=13 | dep | warm | 88.8 ms | 8.42 ms | 10.5 | lost |
| xtim | build | rotated q=2 d=13 | dep | first | 26.3 ms | 11.4 ms | 2.3 | lost |
| xtim | build | rotated q=2 d=15 | dep | warm | 103 ms | 12.8 ms | 8 | lost |
| xtim | build | rotated q=2 d=15 | dep | first | 113 ms | 17.1 ms | 6.63 | lost |
| xtim | build | rotated q=2 d=17 | dep | warm | 126 ms | 18.8 ms | 6.67 | lost |
| xtim | build | rotated q=2 d=17 | dep | first | 129 ms | 24.9 ms | 5.19 | lost |
| xtim | build | rotated q=2 d=19 | dep | warm | 221 ms | 26.1 ms | 8.44 | lost |
| xtim | build | rotated q=2 d=19 | dep | first | 230 ms | 39 ms | 5.89 | lost |
| xtim | build | unrotated q=2 d=3 | biased | warm | 946 us | 243 us | 3.9 | lost |
| xtim | build | unrotated q=2 d=3 | biased | first | 1.2 ms | 419 us | 2.85 | lost |
| xtim | build | unrotated q=2 d=5 | biased | warm | 3.03 ms | 934 us | 3.25 | lost |
| xtim | build | unrotated q=2 d=5 | biased | first | 4.07 ms | 1.33 ms | 3.06 | lost |
| xtim | build | unrotated q=2 d=7 | biased | warm | 7.62 ms | 2.43 ms | 3.14 | lost |
| xtim | build | unrotated q=2 d=7 | biased | first | 9.59 ms | 3.42 ms | 2.81 | lost |
| xtim | build | unrotated q=2 d=9 | biased | warm | 16.9 ms | 5.2 ms | 3.25 | lost |
| xtim | build | unrotated q=2 d=9 | biased | first | 19.2 ms | 8.85 ms | 2.16 | lost |
| xtim | build | unrotated q=2 d=11 | biased | warm | 110 ms | 9.72 ms | 11.3 | lost |
| xtim | build | unrotated q=2 d=11 | biased | first | 34.5 ms | 12.7 ms | 2.71 | lost |
| xtim | build | unrotated q=2 d=13 | biased | warm | 118 ms | 15.7 ms | 7.48 | lost |
| xtim | build | unrotated q=2 d=13 | biased | first | 138 ms | 20.9 ms | 6.57 | lost |
| xtim | build | unrotated q=2 d=3 | dep | warm | 634 us | 217 us | 2.92 | lost |
| xtim | build | unrotated q=2 d=3 | dep | first | 849 us | 329 us | 2.58 | lost |
| xtim | build | unrotated q=2 d=5 | dep | warm | 2.23 ms | 895 us | 2.49 | lost |
| xtim | build | unrotated q=2 d=5 | dep | first | 3.43 ms | 1.31 ms | 2.61 | lost |
| xtim | build | unrotated q=2 d=7 | dep | warm | 6.09 ms | 2.35 ms | 2.59 | lost |
| xtim | build | unrotated q=2 d=7 | dep | first | 7.71 ms | 3.32 ms | 2.32 | lost |
| xtim | build | unrotated q=2 d=9 | dep | warm | 13.2 ms | 4.98 ms | 2.66 | lost |
| xtim | build | unrotated q=2 d=9 | dep | first | 15.7 ms | 7.02 ms | 2.24 | lost |
| xtim | build | unrotated q=2 d=11 | dep | warm | 90.3 ms | 9.3 ms | 9.71 | lost |
| xtim | build | unrotated q=2 d=11 | dep | first | 28.8 ms | 12.7 ms | 2.27 | lost |
| xtim | build | unrotated q=2 d=13 | dep | warm | 113 ms | 15.7 ms | 7.2 | lost |
| xtim | build | unrotated q=2 d=13 | dep | first | 122 ms | 20.9 ms | 5.82 | lost |
| xtim | dem | repetition q=2 d=3 | biased | warm | 1.3 ms | 78.9 us | 16.5 | lost |
| xtim | dem | repetition q=2 d=3 | biased | first | 94.9 ms | 442 us | 215 | lost |
| xtim | dem | repetition q=2 d=9 | biased | warm | 5.66 ms | 423 us | 13.4 | lost |
| xtim | dem | repetition q=2 d=9 | biased | first | 100 ms | 812 us | 123 | lost |
| xtim | dem | repetition q=2 d=27 | biased | warm | 37 ms | 3.72 ms | 9.93 | lost |
| xtim | dem | repetition q=2 d=27 | biased | first | 132 ms | 4.68 ms | 28.3 | lost |
| xtim | dem | repetition q=2 d=81 | biased | warm | 323 ms | 32 ms | 10.1 | lost |
| xtim | dem | repetition q=2 d=81 | biased | first | 440 ms | 39.6 ms | 11.1 | lost |
| xtim | dem | repetition q=2 d=3 | dep | warm | 812 us | 82.5 us | 9.84 | lost |
| xtim | dem | repetition q=2 d=3 | dep | first | 91.7 ms | 392 us | 234 | lost |
| xtim | dem | repetition q=2 d=9 | dep | warm | 3.86 ms | 426 us | 9.04 | lost |
| xtim | dem | repetition q=2 d=9 | dep | first | 97 ms | 844 us | 115 | lost |
| xtim | dem | repetition q=2 d=27 | dep | warm | 30.9 ms | 4.15 ms | 7.46 | lost |
| xtim | dem | repetition q=2 d=27 | dep | first | 131 ms | 5.12 ms | 25.5 | lost |
| xtim | dem | repetition q=2 d=81 | dep | warm | 277 ms | 35.7 ms | 7.75 | lost |
| xtim | dem | repetition q=2 d=81 | dep | first | 389 ms | 40.9 ms | 9.53 | lost |
| xtim | dem | rotated q=2 d=3 | biased | warm | 3.22 ms | 304 us | 10.6 | lost |
| xtim | dem | rotated q=2 d=3 | biased | first | 94.9 ms | 923 us | 103 | lost |
| xtim | dem | rotated q=2 d=5 | biased | warm | 10.7 ms | 1.47 ms | 7.28 | lost |
| xtim | dem | rotated q=2 d=5 | biased | first | 110 ms | 2.2 ms | 49.9 | lost |
| xtim | dem | rotated q=2 d=7 | biased | warm | 26.8 ms | 3.48 ms | 7.71 | lost |
| xtim | dem | rotated q=2 d=7 | biased | first | 124 ms | 5.03 ms | 24.7 | lost |
| xtim | dem | rotated q=2 d=9 | biased | warm | 55.1 ms | 8.83 ms | 6.24 | lost |
| xtim | dem | rotated q=2 d=9 | biased | first | 154 ms | 10.6 ms | 14.6 | lost |
| xtim | dem | rotated q=2 d=11 | biased | warm | 102 ms | 15.9 ms | 6.38 | lost |
| xtim | dem | rotated q=2 d=11 | biased | first | 206 ms | 20.2 ms | 10.2 | lost |
| xtim | dem | rotated q=2 d=13 | biased | warm | 175 ms | 28.3 ms | 6.19 | lost |
| xtim | dem | rotated q=2 d=13 | biased | first | 286 ms | 34.5 ms | 8.29 | lost |
| xtim | dem | rotated q=2 d=15 | biased | warm | 281 ms | 46.7 ms | 6.01 | lost |
| xtim | dem | rotated q=2 d=15 | biased | first | 395 ms | 54.4 ms | 7.26 | lost |
| xtim | dem | rotated q=2 d=17 | biased | warm | 405 ms | 62.9 ms | 6.44 | lost |
| xtim | dem | rotated q=2 d=17 | biased | first | 528 ms | 78 ms | 6.77 | lost |
| xtim | dem | rotated q=2 d=19 | biased | warm | 589 ms | 102 ms | 5.75 | lost |
| xtim | dem | rotated q=2 d=19 | biased | first | 707 ms | 118 ms | 6 | lost |
| xtim | dem | rotated q=2 d=3 | dep | warm | 1.89 ms | 372 us | 5.08 | lost |
| xtim | dem | rotated q=2 d=3 | dep | first | 94.2 ms | 898 us | 105 | lost |
| xtim | dem | rotated q=2 d=5 | dep | warm | 6.99 ms | 1.86 ms | 3.77 | lost |
| xtim | dem | rotated q=2 d=5 | dep | first | 101 ms | 2.57 ms | 39.1 | lost |
| xtim | dem | rotated q=2 d=7 | dep | warm | 18.4 ms | 5.02 ms | 3.66 | lost |
| xtim | dem | rotated q=2 d=7 | dep | first | 115 ms | 6.27 ms | 18.3 | lost |
| xtim | dem | rotated q=2 d=9 | dep | warm | 39.7 ms | 12 ms | 3.3 | lost |
| xtim | dem | rotated q=2 d=9 | dep | first | 140 ms | 13.8 ms | 10.1 | lost |
| xtim | dem | rotated q=2 d=11 | dep | warm | 73.9 ms | 23.2 ms | 3.19 | lost |
| xtim | dem | rotated q=2 d=11 | dep | first | 174 ms | 25.6 ms | 6.79 | lost |
| xtim | dem | rotated q=2 d=13 | dep | warm | 126 ms | 41.3 ms | 3.06 | lost |
| xtim | dem | rotated q=2 d=13 | dep | first | 229 ms | 45.9 ms | 4.99 | lost |
| xtim | dem | rotated q=2 d=15 | dep | warm | 195 ms | 65 ms | 3 | lost |
| xtim | dem | rotated q=2 d=15 | dep | first | 305 ms | 71.6 ms | 4.26 | lost |
| xtim | dem | rotated q=2 d=17 | dep | warm | 290 ms | 96.1 ms | 3.01 | lost |
| xtim | dem | rotated q=2 d=17 | dep | first | 404 ms | 104 ms | 3.87 | lost |
| xtim | dem | rotated q=2 d=19 | dep | warm | 402 ms | 148 ms | 2.71 | lost |
| xtim | dem | rotated q=2 d=19 | dep | first | 521 ms | 164 ms | 3.18 | lost |
| xtim | dem | unrotated q=2 d=3 | biased | warm | 4.08 ms | 435 us | 9.37 | lost |
| xtim | dem | unrotated q=2 d=3 | biased | first | 96.5 ms | 1.04 ms | 93.2 | lost |
| xtim | dem | unrotated q=2 d=5 | biased | warm | 16.6 ms | 2.51 ms | 6.59 | lost |
| xtim | dem | unrotated q=2 d=5 | biased | first | 113 ms | 3.4 ms | 33.3 | lost |
| xtim | dem | unrotated q=2 d=7 | biased | warm | 45.1 ms | 6.84 ms | 6.59 | lost |
| xtim | dem | unrotated q=2 d=7 | biased | first | 144 ms | 9.2 ms | 15.6 | lost |
| xtim | dem | unrotated q=2 d=9 | biased | warm | 106 ms | 17.1 ms | 6.17 | lost |
| xtim | dem | unrotated q=2 d=9 | biased | first | 231 ms | 20.1 ms | 11.5 | lost |
| xtim | dem | unrotated q=2 d=11 | biased | warm | 200 ms | 31.8 ms | 6.3 | lost |
| xtim | dem | unrotated q=2 d=11 | biased | first | 316 ms | 37.5 ms | 8.42 | lost |
| xtim | dem | unrotated q=2 d=13 | biased | warm | 341 ms | 57.9 ms | 5.88 | lost |
| xtim | dem | unrotated q=2 d=13 | biased | first | 455 ms | 67.4 ms | 6.76 | lost |
| xtim | dem | unrotated q=2 d=3 | dep | warm | 2.7 ms | 521 us | 5.18 | lost |
| xtim | dem | unrotated q=2 d=3 | dep | first | 98.8 ms | 1.13 ms | 87.2 | lost |
| xtim | dem | unrotated q=2 d=5 | dep | warm | 11.4 ms | 3.21 ms | 3.56 | lost |
| xtim | dem | unrotated q=2 d=5 | dep | first | 111 ms | 4.29 ms | 25.8 | lost |
| xtim | dem | unrotated q=2 d=7 | dep | warm | 32.2 ms | 9.87 ms | 3.26 | lost |
| xtim | dem | unrotated q=2 d=7 | dep | first | 129 ms | 11.4 ms | 11.4 | lost |
| xtim | dem | unrotated q=2 d=9 | dep | warm | 74.9 ms | 23.1 ms | 3.24 | lost |
| xtim | dem | unrotated q=2 d=9 | dep | first | 174 ms | 25.7 ms | 6.79 | lost |
| xtim | dem | unrotated q=2 d=11 | dep | warm | 142 ms | 45.7 ms | 3.1 | lost |
| xtim | dem | unrotated q=2 d=11 | dep | first | 254 ms | 49.3 ms | 5.14 | lost |
| xtim | dem | unrotated q=2 d=13 | dep | warm | 241 ms | 84.1 ms | 2.87 | lost |
| xtim | dem | unrotated q=2 d=13 | dep | first | 352 ms | 92.8 ms | 3.8 | lost |
| xtim | frame_compile | repetition q=2 d=3 | biased | warm | 1.27 ms | 173 us | 7.35 | lost |
| xtim | frame_compile | repetition q=2 d=3 | biased | first | 47.1 ms | 2.38 ms | 19.8 | lost |
| xtim | frame_compile | repetition q=2 d=9 | biased | warm | 5.6 ms | 709 us | 7.9 | lost |
| xtim | frame_compile | repetition q=2 d=9 | biased | first | 42.6 ms | 2.94 ms | 14.5 | lost |
| xtim | frame_compile | repetition q=2 d=27 | biased | warm | 39.7 ms | 5.51 ms | 7.22 | lost |
| xtim | frame_compile | repetition q=2 d=27 | biased | first | 81.7 ms | 9.78 ms | 8.35 | lost |
| xtim | frame_compile | repetition q=2 d=81 | biased | warm | 471 ms | 60.4 ms | 7.81 | lost |
| xtim | frame_compile | repetition q=2 d=81 | biased | first | 486 ms | 77 ms | 6.32 | lost |
| xtim | frame_compile | repetition q=2 d=3 | dep | warm | 926 us | 182 us | 5.09 | lost |
| xtim | frame_compile | repetition q=2 d=3 | dep | first | 41.1 ms | 2.35 ms | 17.5 | lost |
| xtim | frame_compile | repetition q=2 d=9 | dep | warm | 4.07 ms | 972 us | 4.19 | lost |
| xtim | frame_compile | repetition q=2 d=9 | dep | first | 45.4 ms | 3.24 ms | 14 | lost |
| xtim | frame_compile | repetition q=2 d=27 | dep | warm | 33.4 ms | 8.15 ms | 4.1 | lost |
| xtim | frame_compile | repetition q=2 d=27 | dep | first | 78 ms | 14 ms | 5.57 | lost |
| xtim | frame_compile | repetition q=2 d=81 | dep | warm | 401 ms | 106 ms | 3.78 | lost |
| xtim | frame_compile | repetition q=2 d=81 | dep | first | 447 ms | 137 ms | 3.26 | lost |
| xtim | frame_compile | rotated q=2 d=3 | biased | warm | 2.88 ms | 569 us | 5.05 | lost |
| xtim | frame_compile | rotated q=2 d=3 | biased | first | 49.9 ms | 3.32 ms | 15 | lost |
| xtim | frame_compile | rotated q=2 d=5 | biased | warm | 10.1 ms | 1.91 ms | 5.28 | lost |
| xtim | frame_compile | rotated q=2 d=5 | biased | first | 53.9 ms | 4.23 ms | 12.7 | lost |
| xtim | frame_compile | rotated q=2 d=7 | biased | warm | 24.7 ms | 5.04 ms | 4.91 | lost |
| xtim | frame_compile | rotated q=2 d=7 | biased | first | 75.2 ms | 8.1 ms | 9.28 | lost |
| xtim | frame_compile | rotated q=2 d=9 | biased | warm | 51.9 ms | 11 ms | 4.71 | lost |
| xtim | frame_compile | rotated q=2 d=9 | biased | first | 99.1 ms | 16.5 ms | 6.01 | lost |
| xtim | frame_compile | rotated q=2 d=11 | biased | warm | 95.3 ms | 21.8 ms | 4.37 | lost |
| xtim | frame_compile | rotated q=2 d=11 | biased | first | 229 ms | 29.1 ms | 7.88 | lost |
| xtim | frame_compile | rotated q=2 d=13 | biased | warm | 158 ms | 35.8 ms | 4.41 | lost |
| xtim | frame_compile | rotated q=2 d=13 | biased | first | 301 ms | 46.4 ms | 6.49 | lost |
| xtim | frame_compile | rotated q=2 d=15 | biased | warm | 250 ms | 62.7 ms | 3.99 | lost |
| xtim | frame_compile | rotated q=2 d=15 | biased | first | 405 ms | 72.2 ms | 5.61 | lost |
| xtim | frame_compile | rotated q=2 d=17 | biased | warm | 373 ms | 95.6 ms | 3.9 | lost |
| xtim | frame_compile | rotated q=2 d=17 | biased | first | 529 ms | 110 ms | 4.82 | lost |
| xtim | frame_compile | rotated q=2 d=19 | biased | warm | 536 ms | 149 ms | 3.61 | lost |
| xtim | frame_compile | rotated q=2 d=19 | biased | first | 731 ms | 172 ms | 4.25 | lost |
| xtim | frame_compile | rotated q=2 d=3 | dep | warm | 2.08 ms | 653 us | 3.19 | lost |
| xtim | frame_compile | rotated q=2 d=3 | dep | first | 44.6 ms | 3.39 ms | 13.1 | lost |
| xtim | frame_compile | rotated q=2 d=5 | dep | warm | 7.45 ms | 3.03 ms | 2.46 | lost |
| xtim | frame_compile | rotated q=2 d=5 | dep | first | 55.8 ms | 5.52 ms | 10.1 | lost |
| xtim | frame_compile | rotated q=2 d=7 | dep | warm | 19.4 ms | 7.09 ms | 2.74 | lost |
| xtim | frame_compile | rotated q=2 d=7 | dep | first | 68.1 ms | 11.5 ms | 5.93 | lost |
| xtim | frame_compile | rotated q=2 d=9 | dep | warm | 41.3 ms | 15.9 ms | 2.6 | lost |
| xtim | frame_compile | rotated q=2 d=9 | dep | first | 85.6 ms | 23.2 ms | 3.69 | lost |
| xtim | frame_compile | rotated q=2 d=11 | dep | warm | 77.8 ms | 31.1 ms | 2.5 | lost |
| xtim | frame_compile | rotated q=2 d=11 | dep | first | 123 ms | 44 ms | 2.8 | lost |
| xtim | frame_compile | rotated q=2 d=13 | dep | warm | 128 ms | 57.7 ms | 2.22 | lost |
| xtim | frame_compile | rotated q=2 d=13 | dep | first | 182 ms | 76.7 ms | 2.37 | lost |
| xtim | frame_compile | rotated q=2 d=15 | dep | warm | 201 ms | 95.6 ms | 2.1 | lost |
| xtim | frame_compile | rotated q=2 d=15 | dep | first | 355 ms | 127 ms | 2.79 | lost |
| xtim | frame_compile | rotated q=2 d=17 | dep | warm | 297 ms | 159 ms | 1.87 | lost |
| xtim | frame_compile | rotated q=2 d=17 | dep | first | 465 ms | 197 ms | 2.36 | lost |
| xtim | frame_compile | rotated q=2 d=19 | dep | warm | 431 ms | 242 ms | 1.78 | lost |
| xtim | frame_compile | rotated q=2 d=19 | dep | first | 609 ms | 304 ms | 2 | lost |
| xtim | frame_compile | unrotated q=2 d=3 | biased | warm | 3.77 ms | 749 us | 5.04 | lost |
| xtim | frame_compile | unrotated q=2 d=3 | biased | first | 51.2 ms | 4.15 ms | 12.3 | lost |
| xtim | frame_compile | unrotated q=2 d=5 | biased | warm | 16.2 ms | 3.17 ms | 5.1 | lost |
| xtim | frame_compile | unrotated q=2 d=5 | biased | first | 57.5 ms | 6.22 ms | 9.24 | lost |
| xtim | frame_compile | unrotated q=2 d=7 | biased | warm | 43.1 ms | 9.36 ms | 4.61 | lost |
| xtim | frame_compile | unrotated q=2 d=7 | biased | first | 173 ms | 12.9 ms | 13.4 | lost |
| xtim | frame_compile | unrotated q=2 d=9 | biased | warm | 96.6 ms | 21.3 ms | 4.54 | lost |
| xtim | frame_compile | unrotated q=2 d=9 | biased | first | 147 ms | 27.9 ms | 5.28 | lost |
| xtim | frame_compile | unrotated q=2 d=11 | biased | warm | 181 ms | 40.5 ms | 4.48 | lost |
| xtim | frame_compile | unrotated q=2 d=11 | biased | first | 332 ms | 51.5 ms | 6.45 | lost |
| xtim | frame_compile | unrotated q=2 d=13 | biased | warm | 318 ms | 78.6 ms | 4.05 | lost |
| xtim | frame_compile | unrotated q=2 d=13 | biased | first | 514 ms | 94.5 ms | 5.44 | lost |
| xtim | frame_compile | unrotated q=2 d=3 | dep | warm | 2.92 ms | 959 us | 3.04 | lost |
| xtim | frame_compile | unrotated q=2 d=3 | dep | first | 47.9 ms | 3.78 ms | 12.7 | lost |
| xtim | frame_compile | unrotated q=2 d=5 | dep | warm | 12.5 ms | 4.4 ms | 2.83 | lost |
| xtim | frame_compile | unrotated q=2 d=5 | dep | first | 61.3 ms | 7.94 ms | 7.72 | lost |
| xtim | frame_compile | unrotated q=2 d=7 | dep | warm | 34.8 ms | 13 ms | 2.67 | lost |
| xtim | frame_compile | unrotated q=2 d=7 | dep | first | 77.3 ms | 20.8 ms | 3.72 | lost |
| xtim | frame_compile | unrotated q=2 d=9 | dep | warm | 76.9 ms | 35 ms | 2.2 | lost |
| xtim | frame_compile | unrotated q=2 d=9 | dep | first | 124 ms | 45.8 ms | 2.7 | lost |
| xtim | frame_compile | unrotated q=2 d=11 | dep | warm | 149 ms | 65.7 ms | 2.27 | lost |
| xtim | frame_compile | unrotated q=2 d=11 | dep | first | 291 ms | 97.1 ms | 2.99 | lost |
| xtim | frame_compile | unrotated q=2 d=13 | dep | warm | 259 ms | 128 ms | 2.02 | lost |
| xtim | frame_compile | unrotated q=2 d=13 | dep | first | 427 ms | 164 ms | 2.61 | lost |
| xtim | frame_sample | repetition q=2 d=3 | biased | warm | 33.3 ns/shot | 14.1 ns/shot | 2.36 | lost |
| xtim | frame_sample | repetition q=2 d=3 | biased | first | 1.23 ms/shot | 15.2 us/shot | 80.8 | lost |
| xtim | frame_sample | repetition q=2 d=9 | biased | warm | 329 ns/shot | 18.8 ns/shot | 17.5 | lost |
| xtim | frame_sample | repetition q=2 d=9 | biased | first | 5.5 ms/shot | 46.8 us/shot | 117 | lost |
| xtim | frame_sample | repetition q=2 d=27 | biased | warm | 3.29 us/shot | 52.4 ns/shot | 62.8 | lost |
| xtim | frame_sample | repetition q=2 d=27 | biased | first | 39.5 ms/shot | 158 us/shot | 251 | lost |
| xtim | frame_sample | repetition q=2 d=81 | biased | warm | 53.5 us/shot | 381 ns/shot | 141 | lost |
| xtim | frame_sample | repetition q=2 d=81 | biased | first | 351 ms/shot | 1.74 ms/shot | 202 | lost |
| xtim | frame_sample | repetition q=2 d=3 | dep | warm | 32.2 ns/shot | 14.5 ns/shot | 2.21 | lost |
| xtim | frame_sample | repetition q=2 d=3 | dep | first | 893 us/shot | 15.7 us/shot | 56.7 | lost |
| xtim | frame_sample | repetition q=2 d=9 | dep | warm | 311 ns/shot | 22.8 ns/shot | 13.6 | lost |
| xtim | frame_sample | repetition q=2 d=9 | dep | first | 4.02 ms/shot | 55.1 us/shot | 73.1 | lost |
| xtim | frame_sample | repetition q=2 d=27 | dep | warm | 3.22 us/shot | 86.2 ns/shot | 37.4 | lost |
| xtim | frame_sample | repetition q=2 d=27 | dep | first | 42 ms/shot | 221 us/shot | 190 | lost |
| xtim | frame_sample | repetition q=2 d=81 | dep | warm | 43.1 us/shot | 725 ns/shot | 59.4 | lost |
| xtim | frame_sample | repetition q=2 d=81 | dep | first | 294 ms/shot | 2.28 ms/shot | 129 | lost |
| xtim | frame_sample | rotated q=2 d=3 | biased | warm | 190 ns/shot | 20.6 ns/shot | 9.24 | lost |
| xtim | frame_sample | rotated q=2 d=3 | biased | first | 2.73 ms/shot | 50.8 us/shot | 53.8 | lost |
| xtim | frame_sample | rotated q=2 d=5 | biased | warm | 946 ns/shot | 47.3 ns/shot | 20 | lost |
| xtim | frame_sample | rotated q=2 d=5 | biased | first | 9.84 ms/shot | 143 us/shot | 69 | lost |
| xtim | frame_sample | rotated q=2 d=7 | biased | warm | 2.71 us/shot | 110 ns/shot | 24.7 | lost |
| xtim | frame_sample | rotated q=2 d=7 | biased | first | 24.5 ms/shot | 372 us/shot | 65.9 | lost |
| xtim | frame_sample | rotated q=2 d=9 | biased | warm | 6.13 us/shot | 224 ns/shot | 27.3 | lost |
| xtim | frame_sample | rotated q=2 d=9 | biased | first | 51.6 ms/shot | 782 us/shot | 66 | lost |
| xtim | frame_sample | rotated q=2 d=11 | biased | warm | 12.2 us/shot | 431 ns/shot | 28.3 | lost |
| xtim | frame_sample | rotated q=2 d=11 | biased | first | 95.5 ms/shot | 1.4 ms/shot | 68.1 | lost |
| xtim | frame_sample | rotated q=2 d=13 | biased | warm | 22.6 us/shot | 705 ns/shot | 32.1 | lost |
| xtim | frame_sample | rotated q=2 d=13 | biased | first | 158 ms/shot | 2.51 ms/shot | 62.8 | lost |
| xtim | frame_sample | rotated q=2 d=15 | biased | warm | 39.7 us/shot | 1.12 us/shot | 35.4 | lost |
| xtim | frame_sample | rotated q=2 d=15 | biased | first | 248 ms/shot | 3.96 ms/shot | 62.5 | lost |
| xtim | frame_sample | rotated q=2 d=17 | biased | warm | 68.8 us/shot | 1.61 us/shot | 42.8 | lost |
| xtim | frame_sample | rotated q=2 d=17 | biased | first | 371 ms/shot | 5.76 ms/shot | 64.4 | lost |
| xtim | frame_sample | rotated q=2 d=19 | biased | warm | 136 us/shot | 2.39 us/shot | 57.2 | lost |
| xtim | frame_sample | rotated q=2 d=19 | biased | first | 523 ms/shot | 8.65 ms/shot | 60.4 | lost |
| xtim | frame_sample | rotated q=2 d=3 | dep | warm | 181 ns/shot | 17.6 ns/shot | 10.3 | lost |
| xtim | frame_sample | rotated q=2 d=3 | dep | first | 2.13 ms/shot | 79.4 us/shot | 26.8 | lost |
| xtim | frame_sample | rotated q=2 d=5 | dep | warm | 894 ns/shot | 36.3 ns/shot | 24.6 | lost |
| xtim | frame_sample | rotated q=2 d=5 | dep | first | 7.34 ms/shot | 89.8 us/shot | 81.7 | lost |
| xtim | frame_sample | rotated q=2 d=7 | dep | warm | 2.59 us/shot | 80.4 ns/shot | 32.3 | lost |
| xtim | frame_sample | rotated q=2 d=7 | dep | first | 19.3 ms/shot | 196 us/shot | 98.7 | lost |
| xtim | frame_sample | rotated q=2 d=9 | dep | warm | 5.8 us/shot | 165 ns/shot | 35.3 | lost |
| xtim | frame_sample | rotated q=2 d=9 | dep | first | 40.7 ms/shot | 373 us/shot | 109 | lost |
| xtim | frame_sample | rotated q=2 d=11 | dep | warm | 11.2 us/shot | 312 ns/shot | 36.1 | lost |
| xtim | frame_sample | rotated q=2 d=11 | dep | first | 78.1 ms/shot | 715 us/shot | 109 | lost |
| xtim | frame_sample | rotated q=2 d=13 | dep | warm | 20.7 us/shot | 527 ns/shot | 39.2 | lost |
| xtim | frame_sample | rotated q=2 d=13 | dep | first | 127 ms/shot | 1.26 ms/shot | 100 | lost |
| xtim | frame_sample | rotated q=2 d=15 | dep | warm | 35.9 us/shot | 832 ns/shot | 43.1 | lost |
| xtim | frame_sample | rotated q=2 d=15 | dep | first | 318 ms/shot | 2.1 ms/shot | 151 | lost |
| xtim | frame_sample | rotated q=2 d=17 | dep | warm | 62.8 us/shot | 1.24 us/shot | 50.5 | lost |
| xtim | frame_sample | rotated q=2 d=17 | dep | first | 294 ms/shot | 3.06 ms/shot | 96.2 | lost |
| xtim | frame_sample | rotated q=2 d=19 | dep | warm | 137 us/shot | 1.99 us/shot | 68.8 | lost |
| xtim | frame_sample | rotated q=2 d=19 | dep | first | 546 ms/shot | 4.17 ms/shot | 131 | lost |
| xtim | frame_sample | unrotated q=2 d=3 | biased | warm | 287 ns/shot | 24.1 ns/shot | 11.9 | lost |
| xtim | frame_sample | unrotated q=2 d=3 | biased | first | 3.73 ms/shot | 64.7 us/shot | 57.6 | lost |
| xtim | frame_sample | unrotated q=2 d=5 | biased | warm | 1.64 us/shot | 70.5 ns/shot | 23.3 | lost |
| xtim | frame_sample | unrotated q=2 d=5 | biased | first | 15.6 ms/shot | 233 us/shot | 67.1 | lost |
| xtim | frame_sample | unrotated q=2 d=7 | biased | warm | 5.1 us/shot | 188 ns/shot | 27.1 | lost |
| xtim | frame_sample | unrotated q=2 d=7 | biased | first | 42.9 ms/shot | 754 us/shot | 56.9 | lost |
| xtim | frame_sample | unrotated q=2 d=9 | biased | warm | 12.7 us/shot | 415 ns/shot | 30.6 | lost |
| xtim | frame_sample | unrotated q=2 d=9 | biased | first | 94.2 ms/shot | 1.46 ms/shot | 64.3 | lost |
| xtim | frame_sample | unrotated q=2 d=11 | biased | warm | 26.3 us/shot | 783 ns/shot | 33.6 | lost |
| xtim | frame_sample | unrotated q=2 d=11 | biased | first | 181 ms/shot | 2.8 ms/shot | 64.4 | lost |
| xtim | frame_sample | unrotated q=2 d=13 | biased | warm | 55.1 us/shot | 1.33 us/shot | 41.4 | lost |
| xtim | frame_sample | unrotated q=2 d=13 | biased | first | 433 ms/shot | 4.92 ms/shot | 88 | lost |
| xtim | frame_sample | unrotated q=2 d=3 | dep | warm | 281 ns/shot | 19.7 ns/shot | 14.2 | lost |
| xtim | frame_sample | unrotated q=2 d=3 | dep | first | 2.96 ms/shot | 56.4 us/shot | 52.5 | lost |
| xtim | frame_sample | unrotated q=2 d=5 | dep | warm | 1.58 us/shot | 52.4 ns/shot | 30.2 | lost |
| xtim | frame_sample | unrotated q=2 d=5 | dep | first | 12.4 ms/shot | 132 us/shot | 93.8 | lost |
| xtim | frame_sample | unrotated q=2 d=7 | dep | warm | 4.78 us/shot | 138 ns/shot | 34.6 | lost |
| xtim | frame_sample | unrotated q=2 d=7 | dep | first | 34.5 ms/shot | 362 us/shot | 95.3 | lost |
| xtim | frame_sample | unrotated q=2 d=9 | dep | warm | 11.8 us/shot | 326 ns/shot | 36.1 | lost |
| xtim | frame_sample | unrotated q=2 d=9 | dep | first | 76.7 ms/shot | 719 us/shot | 107 | lost |
| xtim | frame_sample | unrotated q=2 d=11 | dep | warm | 23.7 us/shot | 587 ns/shot | 40.4 | lost |
| xtim | frame_sample | unrotated q=2 d=11 | dep | first | 147 ms/shot | 1.42 ms/shot | 104 | lost |
| xtim | frame_sample | unrotated q=2 d=13 | dep | warm | 50.9 us/shot | 1.01 us/shot | 50.3 | lost |
| xtim | frame_sample | unrotated q=2 d=13 | dep | first | 256 ms/shot | 2.53 ms/shot | 101 | lost |
| xtim | dem_compile | repetition q=2 d=3 | biased | warm | 177 us | 11.1 us | 15.9 | lost |
| xtim | dem_compile | repetition q=2 d=3 | biased | first | 6.93 ms | 147 us | 47.2 | lost |
| xtim | dem_compile | repetition q=2 d=9 | biased | warm | 313 us | 45.3 us | 6.9 | lost |
| xtim | dem_compile | repetition q=2 d=9 | biased | first | 7.29 ms | 205 us | 35.5 | lost |
| xtim | dem_compile | repetition q=2 d=27 | biased | warm | 1.59 ms | 371 us | 4.28 | lost |
| xtim | dem_compile | repetition q=2 d=27 | biased | first | 8.8 ms | 566 us | 15.5 | lost |
| xtim | dem_compile | repetition q=2 d=81 | biased | warm | 11.9 ms | 3.62 ms | 3.29 | lost |
| xtim | dem_compile | repetition q=2 d=81 | biased | first | 19.6 ms | 4.03 ms | 4.86 | lost |
| xtim | dem_compile | repetition q=2 d=3 | dep | warm | 189 us | 11 us | 17.2 | lost |
| xtim | dem_compile | repetition q=2 d=3 | dep | first | 6.97 ms | 151 us | 46.2 | lost |
| xtim | dem_compile | repetition q=2 d=9 | dep | warm | 425 us | 46.3 us | 9.16 | lost |
| xtim | dem_compile | repetition q=2 d=9 | dep | first | 7.37 ms | 213 us | 34.6 | lost |
| xtim | dem_compile | repetition q=2 d=27 | dep | warm | 2.55 ms | 372 us | 6.85 | lost |
| xtim | dem_compile | repetition q=2 d=27 | dep | first | 9.88 ms | 566 us | 17.5 | lost |
| xtim | dem_compile | repetition q=2 d=81 | dep | warm | 21.3 ms | 3.71 ms | 5.75 | lost |
| xtim | dem_compile | repetition q=2 d=81 | dep | first | 29.4 ms | 4.06 ms | 7.25 | lost |
| xtim | dem_compile | rotated q=2 d=3 | biased | warm | 328 us | 53.5 us | 6.12 | lost |
| xtim | dem_compile | rotated q=2 d=3 | biased | first | 7.31 ms | 241 us | 30.3 | lost |
| xtim | dem_compile | rotated q=2 d=5 | biased | warm | 1.32 ms | 255 us | 5.18 | lost |
| xtim | dem_compile | rotated q=2 d=5 | biased | first | 7.95 ms | 451 us | 17.6 | lost |
| xtim | dem_compile | rotated q=2 d=7 | biased | warm | 2.94 ms | 763 us | 3.86 | lost |
| xtim | dem_compile | rotated q=2 d=7 | biased | first | 10.2 ms | 991 us | 10.3 | lost |
| xtim | dem_compile | rotated q=2 d=9 | biased | warm | 6.34 ms | 1.69 ms | 3.75 | lost |
| xtim | dem_compile | rotated q=2 d=9 | biased | first | 14.3 ms | 2.08 ms | 6.88 | lost |
| xtim | dem_compile | rotated q=2 d=11 | biased | warm | 12.3 ms | 3.21 ms | 3.82 | lost |
| xtim | dem_compile | rotated q=2 d=11 | biased | first | 19.9 ms | 3.63 ms | 5.5 | lost |
| xtim | dem_compile | rotated q=2 d=13 | biased | warm | 20.5 ms | 5.33 ms | 3.84 | lost |
| xtim | dem_compile | rotated q=2 d=13 | biased | first | 29.6 ms | 5.84 ms | 5.08 | lost |
| xtim | dem_compile | rotated q=2 d=15 | biased | warm | 33.4 ms | 8.41 ms | 3.97 | lost |
| xtim | dem_compile | rotated q=2 d=15 | biased | first | 44.2 ms | 8.92 ms | 4.96 | lost |
| xtim | dem_compile | rotated q=2 d=17 | biased | warm | 52.4 ms | 12.5 ms | 4.19 | lost |
| xtim | dem_compile | rotated q=2 d=17 | biased | first | 62.3 ms | 13.6 ms | 4.59 | lost |
| xtim | dem_compile | rotated q=2 d=19 | biased | warm | 75.9 ms | 18.7 ms | 4.06 | lost |
| xtim | dem_compile | rotated q=2 d=19 | biased | first | 87.8 ms | 19.3 ms | 4.56 | lost |
| xtim | dem_compile | rotated q=2 d=3 | dep | warm | 327 us | 65.6 us | 4.98 | lost |
| xtim | dem_compile | rotated q=2 d=3 | dep | first | 7.23 ms | 241 us | 30 | lost |
| xtim | dem_compile | rotated q=2 d=5 | dep | warm | 1.02 ms | 417 us | 2.44 | lost |
| xtim | dem_compile | rotated q=2 d=5 | dep | first | 8.04 ms | 601 us | 13.4 | lost |
| xtim | dem_compile | rotated q=2 d=7 | dep | warm | 2.6 ms | 1.3 ms | 2 | lost |
| xtim | dem_compile | rotated q=2 d=7 | dep | first | 9.64 ms | 1.53 ms | 6.3 | lost |
| xtim | dem_compile | rotated q=2 d=9 | dep | warm | 6.09 ms | 2.92 ms | 2.09 | lost |
| xtim | dem_compile | rotated q=2 d=9 | dep | first | 13.7 ms | 3.18 ms | 4.31 | lost |
| xtim | dem_compile | rotated q=2 d=11 | dep | warm | 10.6 ms | 5.48 ms | 1.94 | lost |
| xtim | dem_compile | rotated q=2 d=11 | dep | first | 18.5 ms | 5.95 ms | 3.11 | lost |
| xtim | dem_compile | rotated q=2 d=13 | dep | warm | 17.2 ms | 9.37 ms | 1.83 | lost |
| xtim | dem_compile | rotated q=2 d=13 | dep | first | 26 ms | 10.2 ms | 2.56 | lost |
| xtim | dem_compile | rotated q=2 d=15 | dep | warm | 26.8 ms | 14.7 ms | 1.82 | lost |
| xtim | dem_compile | rotated q=2 d=15 | dep | first | 34.6 ms | 15.4 ms | 2.24 | lost |
| xtim | dem_compile | rotated q=2 d=17 | dep | warm | 39.7 ms | 22.4 ms | 1.77 | lost |
| xtim | dem_compile | rotated q=2 d=17 | dep | first | 48.8 ms | 22.8 ms | 2.14 | lost |
| xtim | dem_compile | rotated q=2 d=19 | dep | warm | 57.4 ms | 33.8 ms | 1.7 | lost |
| xtim | dem_compile | rotated q=2 d=19 | dep | first | 66 ms | 34.2 ms | 1.93 | lost |
| xtim | dem_compile | unrotated q=2 d=3 | biased | warm | 432 us | 74.1 us | 5.83 | lost |
| xtim | dem_compile | unrotated q=2 d=3 | biased | first | 7.29 ms | 243 us | 30 | lost |
| xtim | dem_compile | unrotated q=2 d=5 | biased | warm | 1.8 ms | 443 us | 4.07 | lost |
| xtim | dem_compile | unrotated q=2 d=5 | biased | first | 8.9 ms | 647 us | 13.8 | lost |
| xtim | dem_compile | unrotated q=2 d=7 | biased | warm | 5.34 ms | 1.44 ms | 3.7 | lost |
| xtim | dem_compile | unrotated q=2 d=7 | biased | first | 13 ms | 1.7 ms | 7.63 | lost |
| xtim | dem_compile | unrotated q=2 d=9 | biased | warm | 11.8 ms | 3.16 ms | 3.75 | lost |
| xtim | dem_compile | unrotated q=2 d=9 | biased | first | 19.9 ms | 3.6 ms | 5.52 | lost |
| xtim | dem_compile | unrotated q=2 d=11 | biased | warm | 23.5 ms | 5.96 ms | 3.94 | lost |
| xtim | dem_compile | unrotated q=2 d=11 | biased | first | 31.8 ms | 6.47 ms | 4.92 | lost |
| xtim | dem_compile | unrotated q=2 d=13 | biased | warm | 41.5 ms | 10.2 ms | 4.07 | lost |
| xtim | dem_compile | unrotated q=2 d=13 | biased | first | 49.8 ms | 11 ms | 4.53 | lost |
| xtim | dem_compile | unrotated q=2 d=3 | dep | warm | 427 us | 111 us | 3.84 | lost |
| xtim | dem_compile | unrotated q=2 d=3 | dep | first | 7.47 ms | 292 us | 25.6 | lost |
| xtim | dem_compile | unrotated q=2 d=5 | dep | warm | 1.72 ms | 759 us | 2.26 | lost |
| xtim | dem_compile | unrotated q=2 d=5 | dep | first | 8.86 ms | 1.05 ms | 8.47 | lost |
| xtim | dem_compile | unrotated q=2 d=7 | dep | warm | 4.62 ms | 2.41 ms | 1.91 | lost |
| xtim | dem_compile | unrotated q=2 d=7 | dep | first | 12 ms | 2.63 ms | 4.54 | lost |
| xtim | dem_compile | unrotated q=2 d=9 | dep | warm | 10.7 ms | 5.5 ms | 1.94 | lost |
| xtim | dem_compile | unrotated q=2 d=9 | dep | first | 18.1 ms | 6.29 ms | 2.88 | lost |
| xtim | dem_compile | unrotated q=2 d=11 | dep | warm | 19.5 ms | 10.6 ms | 1.84 | lost |
| xtim | dem_compile | unrotated q=2 d=11 | dep | first | 27.7 ms | 11.3 ms | 2.45 | lost |
| xtim | dem_compile | unrotated q=2 d=13 | dep | warm | 33.2 ms | 18.3 ms | 1.81 | lost |
| xtim | dem_compile | unrotated q=2 d=13 | dep | first | 40.9 ms | 19.2 ms | 2.13 | lost |
| xtim | dem_sample | repetition q=2 d=3 | biased | warm | 8.07 ns/shot | 3.53 ns/shot | 2.29 | lost |
| xtim | dem_sample | repetition q=2 d=3 | biased | first | 28.7 us/shot | 5.44 us/shot | 5.28 | lost |
| xtim | dem_sample | repetition q=2 d=9 | biased | warm | 64.1 ns/shot | 5.67 ns/shot | 11.3 | lost |
| xtim | dem_sample | repetition q=2 d=9 | biased | first | 35.6 us/shot | 7.24 us/shot | 4.92 | lost |
| xtim | dem_sample | repetition q=2 d=27 | biased | warm | 478 ns/shot | 31.2 ns/shot | 15.3 | lost |
| xtim | dem_sample | repetition q=2 d=27 | biased | first | 73.2 us/shot | 21.2 us/shot | 3.46 | lost |
| xtim | dem_sample | repetition q=2 d=81 | biased | warm | 4.1 us/shot | 254 ns/shot | 16.2 | lost |
| xtim | dem_sample | repetition q=2 d=81 | biased | first | 454 us/shot | 147 us/shot | 3.09 | lost |
| xtim | dem_sample | repetition q=2 d=3 | dep | warm | 9.2 ns/shot | 3.71 ns/shot | 2.48 | lost |
| xtim | dem_sample | repetition q=2 d=3 | dep | first | 30.2 us/shot | 5.65 us/shot | 5.35 | lost |
| xtim | dem_sample | repetition q=2 d=9 | dep | warm | 72.5 ns/shot | 7.49 ns/shot | 9.67 | lost |
| xtim | dem_sample | repetition q=2 d=9 | dep | first | 37.6 us/shot | 8.73 us/shot | 4.31 | lost |
| xtim | dem_sample | repetition q=2 d=27 | dep | warm | 577 ns/shot | 49.4 ns/shot | 11.7 | lost |
| xtim | dem_sample | repetition q=2 d=27 | dep | first | 98.7 us/shot | 33.5 us/shot | 2.95 | lost |
| xtim | dem_sample | repetition q=2 d=81 | dep | warm | 5.03 us/shot | 413 ns/shot | 12.2 | lost |
| xtim | dem_sample | repetition q=2 d=81 | dep | first | 599 us/shot | 260 us/shot | 2.3 | lost |
| xtim | dem_sample | rotated q=2 d=3 | biased | warm | 27.2 ns/shot | 6.68 ns/shot | 4.07 | lost |
| xtim | dem_sample | rotated q=2 d=3 | biased | first | 34.7 us/shot | 10 us/shot | 3.46 | lost |
| xtim | dem_sample | rotated q=2 d=5 | biased | warm | 148 ns/shot | 19.1 ns/shot | 7.76 | lost |
| xtim | dem_sample | rotated q=2 d=5 | biased | first | 55.7 us/shot | 18.5 us/shot | 3.01 | lost |
| xtim | dem_sample | rotated q=2 d=7 | biased | warm | 403 ns/shot | 48.6 ns/shot | 8.29 | lost |
| xtim | dem_sample | rotated q=2 d=7 | biased | first | 106 us/shot | 36 us/shot | 2.96 | lost |
| xtim | dem_sample | rotated q=2 d=9 | biased | warm | 894 ns/shot | 101 ns/shot | 8.86 | lost |
| xtim | dem_sample | rotated q=2 d=9 | biased | first | 181 us/shot | 71.8 us/shot | 2.53 | lost |
| xtim | dem_sample | rotated q=2 d=11 | biased | warm | 1.64 us/shot | 190 ns/shot | 8.66 | lost |
| xtim | dem_sample | rotated q=2 d=11 | biased | first | 321 us/shot | 124 us/shot | 2.59 | lost |
| xtim | dem_sample | rotated q=2 d=13 | biased | warm | 2.69 us/shot | 319 ns/shot | 8.45 | lost |
| xtim | dem_sample | rotated q=2 d=13 | biased | first | 483 us/shot | 244 us/shot | 1.98 | lost |
| xtim | dem_sample | rotated q=2 d=15 | biased | warm | 4.15 us/shot | 513 ns/shot | 8.09 | lost |
| xtim | dem_sample | rotated q=2 d=15 | biased | first | 732 us/shot | 304 us/shot | 2.41 | lost |
| xtim | dem_sample | rotated q=2 d=17 | biased | warm | 6.07 us/shot | 759 ns/shot | 7.99 | lost |
| xtim | dem_sample | rotated q=2 d=17 | biased | first | 1.03 ms/shot | 439 us/shot | 2.35 | lost |
| xtim | dem_sample | rotated q=2 d=19 | biased | warm | 8.3 us/shot | 1.1 us/shot | 7.53 | lost |
| xtim | dem_sample | rotated q=2 d=19 | biased | first | 1.39 ms/shot | 619 us/shot | 2.24 | lost |
| xtim | dem_sample | rotated q=2 d=3 | dep | warm | 23.1 ns/shot | 6.45 ns/shot | 3.58 | lost |
| xtim | dem_sample | rotated q=2 d=3 | dep | first | 34.8 us/shot | 10.2 us/shot | 3.43 | lost |
| xtim | dem_sample | rotated q=2 d=5 | dep | warm | 135 ns/shot | 16.5 ns/shot | 8.16 | lost |
| xtim | dem_sample | rotated q=2 d=5 | dep | first | 48.6 us/shot | 16.3 us/shot | 2.98 | lost |
| xtim | dem_sample | rotated q=2 d=7 | dep | warm | 349 ns/shot | 38.8 ns/shot | 9 | lost |
| xtim | dem_sample | rotated q=2 d=7 | dep | first | 86 us/shot | 32.7 us/shot | 2.63 | lost |
| xtim | dem_sample | rotated q=2 d=9 | dep | warm | 748 ns/shot | 78.8 ns/shot | 9.5 | lost |
| xtim | dem_sample | rotated q=2 d=9 | dep | first | 159 us/shot | 54.2 us/shot | 2.93 | lost |
| xtim | dem_sample | rotated q=2 d=11 | dep | warm | 1.37 us/shot | 147 ns/shot | 9.3 | lost |
| xtim | dem_sample | rotated q=2 d=11 | dep | first | 241 us/shot | 93.6 us/shot | 2.58 | lost |
| xtim | dem_sample | rotated q=2 d=13 | dep | warm | 2.3 us/shot | 253 ns/shot | 9.09 | lost |
| xtim | dem_sample | rotated q=2 d=13 | dep | first | 387 us/shot | 157 us/shot | 2.47 | lost |
| xtim | dem_sample | rotated q=2 d=15 | dep | warm | 3.5 us/shot | 397 ns/shot | 8.83 | lost |
| xtim | dem_sample | rotated q=2 d=15 | dep | first | 600 us/shot | 233 us/shot | 2.58 | lost |
| xtim | dem_sample | rotated q=2 d=17 | dep | warm | 5.2 us/shot | 592 ns/shot | 8.79 | lost |
| xtim | dem_sample | rotated q=2 d=17 | dep | first | 835 us/shot | 356 us/shot | 2.35 | lost |
| xtim | dem_sample | rotated q=2 d=19 | dep | warm | 7.22 us/shot | 904 ns/shot | 7.99 | lost |
| xtim | dem_sample | rotated q=2 d=19 | dep | first | 1.18 ms/shot | 463 us/shot | 2.56 | lost |
| xtim | dem_sample | unrotated q=2 d=3 | biased | warm | 52.1 ns/shot | 7.82 ns/shot | 6.66 | lost |
| xtim | dem_sample | unrotated q=2 d=3 | biased | first | 39.6 us/shot | 10.9 us/shot | 3.64 | lost |
| xtim | dem_sample | unrotated q=2 d=5 | biased | warm | 248 ns/shot | 30.4 ns/shot | 8.14 | lost |
| xtim | dem_sample | unrotated q=2 d=5 | biased | first | 70.5 us/shot | 24.8 us/shot | 2.84 | lost |
| xtim | dem_sample | unrotated q=2 d=7 | biased | warm | 770 ns/shot | 85.2 ns/shot | 9.04 | lost |
| xtim | dem_sample | unrotated q=2 d=7 | biased | first | 162 us/shot | 60.1 us/shot | 2.7 | lost |
| xtim | dem_sample | unrotated q=2 d=9 | biased | warm | 1.66 us/shot | 185 ns/shot | 8.96 | lost |
| xtim | dem_sample | unrotated q=2 d=9 | biased | first | 320 us/shot | 125 us/shot | 2.56 | lost |
| xtim | dem_sample | unrotated q=2 d=11 | biased | warm | 3 us/shot | 357 ns/shot | 8.41 | lost |
| xtim | dem_sample | unrotated q=2 d=11 | biased | first | 556 us/shot | 223 us/shot | 2.5 | lost |
| xtim | dem_sample | unrotated q=2 d=13 | biased | warm | 4.96 us/shot | 611 ns/shot | 8.13 | lost |
| xtim | dem_sample | unrotated q=2 d=13 | biased | first | 880 us/shot | 368 us/shot | 2.39 | lost |
| xtim | dem_sample | unrotated q=2 d=3 | dep | warm | 46.9 ns/shot | 7.48 ns/shot | 6.27 | lost |
| xtim | dem_sample | unrotated q=2 d=3 | dep | first | 36.6 us/shot | 11.1 us/shot | 3.3 | lost |
| xtim | dem_sample | unrotated q=2 d=5 | dep | warm | 214 ns/shot | 25.5 ns/shot | 8.39 | lost |
| xtim | dem_sample | unrotated q=2 d=5 | dep | first | 67.5 us/shot | 176 us/shot | 0.384 | won |
| xtim | dem_sample | unrotated q=2 d=7 | dep | warm | 612 ns/shot | 65.5 ns/shot | 9.34 | lost |
| xtim | dem_sample | unrotated q=2 d=7 | dep | first | 120 us/shot | 49.1 us/shot | 2.45 | lost |
| xtim | dem_sample | unrotated q=2 d=9 | dep | warm | 1.35 us/shot | 151 ns/shot | 8.95 | lost |
| xtim | dem_sample | unrotated q=2 d=9 | dep | first | 235 us/shot | 97 us/shot | 2.43 | lost |
| xtim | dem_sample | unrotated q=2 d=11 | dep | warm | 2.5 us/shot | 284 ns/shot | 8.81 | lost |
| xtim | dem_sample | unrotated q=2 d=11 | dep | first | 445 us/shot | 165 us/shot | 2.7 | lost |
| xtim | dem_sample | unrotated q=2 d=13 | dep | warm | 4.2 us/shot | 502 ns/shot | 8.36 | lost |
| xtim | dem_sample | unrotated q=2 d=13 | dep | first | 699 us/shot | 282 us/shot | 2.48 | lost |
| quickqudits | build | repetition q=3 d=3 | dep1 | warm | 236 us | 98 us | 2.41 | lost |
| quickqudits | build | repetition q=3 d=3 | dep1 | first | 464 us | 86.6 ms | 0.00536 | won |
| quickqudits | build | repetition q=3 d=5 | dep1 | warm | 429 us | 176 us | 2.43 | lost |
| quickqudits | build | repetition q=3 d=5 | dep1 | first | 640 us | 90.6 ms | 0.00706 | won |
| quickqudits | build | repetition q=3 d=9 | dep1 | warm | 1.03 ms | 466 us | 2.22 | lost |
| quickqudits | build | repetition q=3 d=9 | dep1 | first | 1.31 ms | 86.7 ms | 0.0151 | won |
| quickqudits | build | repetition q=3 d=13 | dep1 | warm | 1.9 ms | 921 us | 2.06 | lost |
| quickqudits | build | repetition q=3 d=13 | dep1 | first | 2.82 ms | 86.5 ms | 0.0326 | won |
| quickqudits | build | repetition q=3 d=17 | dep1 | warm | 2.88 ms | 1.7 ms | 1.69 | lost |
| quickqudits | build | repetition q=3 d=17 | dep1 | first | 3.86 ms | 89.1 ms | 0.0433 | won |
| quickqudits | build | repetition q=3 d=25 | dep1 | warm | 6.04 ms | 3.79 ms | 1.59 | lost |
| quickqudits | build | repetition q=3 d=25 | dep1 | first | 7.5 ms | 89.2 ms | 0.084 | won |
| quickqudits | build | rotated q=3 d=3 | dep1 | warm | 587 us | 269 us | 2.18 | lost |
| quickqudits | build | rotated q=3 d=3 | dep1 | first | 794 us | 87 ms | 0.00913 | won |
| quickqudits | build | rotated q=3 d=5 | dep1 | warm | 1.74 ms | 1.11 ms | 1.57 | lost |
| quickqudits | build | rotated q=3 d=5 | dep1 | first | 2.52 ms | 87.2 ms | 0.0289 | won |
| quickqudits | build | rotated q=3 d=7 | dep1 | warm | 4.25 ms | 3.33 ms | 1.27 | lost |
| quickqudits | build | rotated q=3 d=7 | dep1 | first | 6.86 ms | 90.3 ms | 0.0759 | won |
| quickqudits | build | rotated q=3 d=9 | dep1 | warm | 9 ms | 7.58 ms | 1.19 | lost |
| quickqudits | build | rotated q=3 d=9 | dep1 | first | 10.6 ms | 106 ms | 0.0997 | won |
| quickqudits | build | rotated q=3 d=11 | dep1 | warm | 16.9 ms | 33.4 ms | 0.506 | won |
| quickqudits | build | rotated q=3 d=11 | dep1 | first | 18.6 ms | 105 ms | 0.178 | won |
| quickqudits | build | rotated q=3 d=13 | dep1 | warm | 92.1 ms | 43.1 ms | 2.14 | lost |
| quickqudits | build | rotated q=3 d=13 | dep1 | first | 29.7 ms | 112 ms | 0.265 | won |
| quickqudits | build | rotated q=5 d=5 | dep1 | warm | 1.8 ms | 1.09 ms | 1.64 | lost |
| quickqudits | build | rotated q=5 d=5 | dep1 | first | 2.5 ms | 86.3 ms | 0.029 | won |
| quickqudits | build | rotated q=7 d=5 | dep1 | warm | 1.8 ms | 1.11 ms | 1.62 | lost |
| quickqudits | build | rotated q=7 d=5 | dep1 | first | 2.49 ms | 86.1 ms | 0.029 | won |
| quickqudits | build | rotated q=11 d=5 | dep1 | warm | 1.77 ms | 1.1 ms | 1.61 | lost |
| quickqudits | build | rotated q=11 d=5 | dep1 | first | 2.5 ms | 87.5 ms | 0.0286 | won |
| quickqudits | build | rotated q=13 d=5 | dep1 | warm | 1.78 ms | 1.12 ms | 1.59 | lost |
| quickqudits | build | rotated q=13 d=5 | dep1 | first | 2.51 ms | 85.9 ms | 0.0292 | won |
| quickqudits | build | rotated q=31 d=5 | dep1 | warm | 1.81 ms | 1.21 ms | 1.5 | lost |
| quickqudits | build | rotated q=31 d=5 | dep1 | first | 2.52 ms | 90 ms | 0.0279 | won |
| quickqudits | build | rotated q=127 d=5 | dep1 | warm | 1.79 ms | 2.57 ms | 0.694 | won |
| quickqudits | build | rotated q=127 d=5 | dep1 | first | 2.55 ms | 88.1 ms | 0.029 | won |
| quickqudits | build | rotated q=257 d=5 | dep1 | warm | 1.78 ms | 8.52 ms | 0.208 | won |
| quickqudits | build | rotated q=257 d=5 | dep1 | first | 2.43 ms | 98.7 ms | 0.0246 | won |
| quickqudits | build | rotated q=1031 d=5 | dep1 | warm | 1.75 ms | 141 ms | 0.0123 | won |
| quickqudits | build | rotated q=1031 d=5 | dep1 | first | 2.49 ms | 240 ms | 0.0103 | won |
| quickqudits | build | rotated q=65537 d=5 | dep1 | warm | 1.79 ms | - | - | sdim only |
| quickqudits | build | rotated q=65537 d=5 | dep1 | first | 2.44 ms | - | - | sdim only |
| quickqudits | build | rotated q=1000003 d=5 | dep1 | warm | 1.78 ms | - | - | sdim only |
| quickqudits | build | rotated q=1000003 d=5 | dep1 | first | 2.48 ms | - | - | sdim only |
| quickqudits | build | rotated q=2147483629 d=5 | dep1 | warm | 1.82 ms | - | - | sdim only |
| quickqudits | build | rotated q=2147483629 d=5 | dep1 | first | 2.56 ms | - | - | sdim only |
| quickqudits | build | unrotated q=3 d=3 | dep1 | warm | 723 us | 394 us | 1.84 | lost |
| quickqudits | build | unrotated q=3 d=3 | dep1 | first | 915 us | 89.4 ms | 0.0102 | won |
| quickqudits | build | unrotated q=3 d=5 | dep1 | warm | 2.55 ms | 2.06 ms | 1.24 | lost |
| quickqudits | build | unrotated q=3 d=5 | dep1 | first | 3.52 ms | 89.2 ms | 0.0394 | won |
| quickqudits | build | unrotated q=3 d=7 | dep1 | warm | 7.17 ms | 6.18 ms | 1.16 | lost |
| quickqudits | build | unrotated q=3 d=7 | dep1 | first | 9.32 ms | 91.9 ms | 0.101 | won |
| quickqudits | tableau_run | repetition q=3 d=3 | dep1 | warm | 136 us | 444 us | 0.307 | won |
| quickqudits | tableau_run | repetition q=3 d=3 | dep1 | first | 102 ms | 103 ms | 0.988 | tied |
| quickqudits | tableau_run | repetition q=3 d=5 | dep1 | warm | 250 us | 1.39 ms | 0.18 | won |
| quickqudits | tableau_run | repetition q=3 d=5 | dep1 | first | 113 ms | 106 ms | 1.06 | tied |
| quickqudits | tableau_run | repetition q=3 d=9 | dep1 | warm | 494 us | 4.82 ms | 0.103 | won |
| quickqudits | tableau_run | repetition q=3 d=9 | dep1 | first | 111 ms | 109 ms | 1.02 | tied |
| quickqudits | tableau_run | repetition q=3 d=13 | dep1 | warm | 985 us | 11.4 ms | 0.0867 | won |
| quickqudits | tableau_run | repetition q=3 d=13 | dep1 | first | 208 ms | 114 ms | 1.83 | lost |
| quickqudits | tableau_run | repetition q=3 d=17 | dep1 | warm | 1.62 ms | 22.5 ms | 0.0719 | won |
| quickqudits | tableau_run | repetition q=3 d=17 | dep1 | first | 189 ms | 126 ms | 1.5 | lost |
| quickqudits | tableau_run | repetition q=3 d=25 | dep1 | warm | 13.4 ms | 65.7 ms | 0.205 | won |
| quickqudits | tableau_run | repetition q=3 d=25 | dep1 | first | 206 ms | 194 ms | 1.06 | tied |
| quickqudits | tableau_run | rotated q=3 d=3 | dep1 | warm | 391 us | 2.38 ms | 0.165 | won |
| quickqudits | tableau_run | rotated q=3 d=3 | dep1 | first | 118 ms | 107 ms | 1.1 | lost |
| quickqudits | tableau_run | rotated q=3 d=5 | dep1 | warm | 1.3 ms | 14.1 ms | 0.0925 | won |
| quickqudits | tableau_run | rotated q=3 d=5 | dep1 | first | 198 ms | 118 ms | 1.67 | lost |
| quickqudits | tableau_run | rotated q=3 d=7 | dep1 | warm | 4.46 ms | 51.8 ms | 0.0861 | won |
| quickqudits | tableau_run | rotated q=3 d=7 | dep1 | first | 131 ms | 180 ms | 0.723 | won |
| quickqudits | tableau_run | rotated q=3 d=9 | dep1 | warm | 22.5 ms | 163 ms | 0.138 | won |
| quickqudits | tableau_run | rotated q=3 d=9 | dep1 | first | 142 ms | 268 ms | 0.532 | won |
| quickqudits | tableau_run | rotated q=3 d=11 | dep1 | warm | 64.7 ms | 451 ms | 0.144 | won |
| quickqudits | tableau_run | rotated q=3 d=11 | dep1 | first | 267 ms | 554 ms | 0.483 | won |
| quickqudits | tableau_run | rotated q=3 d=13 | dep1 | warm | 154 ms | 1.13 s | 0.137 | won |
| quickqudits | tableau_run | rotated q=3 d=13 | dep1 | first | 367 ms | 1.29 s | 0.285 | won |
| quickqudits | tableau_run | rotated q=5 d=5 | dep1 | warm | 1.28 ms | 14.6 ms | 0.0874 | won |
| quickqudits | tableau_run | rotated q=5 d=5 | dep1 | first | 193 ms | 117 ms | 1.65 | lost |
| quickqudits | tableau_run | rotated q=7 d=5 | dep1 | warm | 1.3 ms | 15.4 ms | 0.0847 | won |
| quickqudits | tableau_run | rotated q=7 d=5 | dep1 | first | 198 ms | 117 ms | 1.69 | lost |
| quickqudits | tableau_run | rotated q=11 d=5 | dep1 | warm | 1.29 ms | 16.1 ms | 0.0803 | won |
| quickqudits | tableau_run | rotated q=11 d=5 | dep1 | first | 193 ms | 120 ms | 1.61 | lost |
| quickqudits | tableau_run | rotated q=13 d=5 | dep1 | warm | 1.29 ms | 16 ms | 0.0807 | won |
| quickqudits | tableau_run | rotated q=13 d=5 | dep1 | first | 194 ms | 120 ms | 1.61 | lost |
| quickqudits | tableau_run | rotated q=31 d=5 | dep1 | warm | 1.31 ms | 18.5 ms | 0.0705 | won |
| quickqudits | tableau_run | rotated q=31 d=5 | dep1 | first | 196 ms | 124 ms | 1.59 | lost |
| quickqudits | tableau_run | rotated q=127 d=5 | dep1 | warm | 1.29 ms | 21.5 ms | 0.0602 | won |
| quickqudits | tableau_run | rotated q=127 d=5 | dep1 | first | 193 ms | 128 ms | 1.5 | lost |
| quickqudits | tableau_run | rotated q=257 d=5 | dep1 | warm | 1.3 ms | 20 ms | 0.0651 | won |
| quickqudits | tableau_run | rotated q=257 d=5 | dep1 | first | 198 ms | 145 ms | 1.37 | lost |
| quickqudits | tableau_run | rotated q=1031 d=5 | dep1 | warm | 1.35 ms | 22.4 ms | 0.0602 | won |
| quickqudits | tableau_run | rotated q=1031 d=5 | dep1 | first | 202 ms | 122 ms | 1.66 | lost |
| quickqudits | tableau_run | rotated q=65537 d=5 | dep1 | warm | 1.35 ms | 23.9 ms | 0.0565 | won |
| quickqudits | tableau_run | rotated q=65537 d=5 | dep1 | first | 199 ms | 156 ms | 1.28 | lost |
| quickqudits | tableau_run | rotated q=1000003 d=5 | dep1 | warm | 1.33 ms | 30.7 ms | 0.0434 | won |
| quickqudits | tableau_run | rotated q=1000003 d=5 | dep1 | first | 193 ms | 160 ms | 1.21 | lost |
| quickqudits | tableau_run | rotated q=2147483629 d=5 | dep1 | warm | 1.35 ms | 54.2 ms | 0.0248 | won |
| quickqudits | tableau_run | rotated q=2147483629 d=5 | dep1 | first | 201 ms | 188 ms | 1.07 | tied |
| quickqudits | tableau_run | unrotated q=3 d=3 | dep1 | warm | 507 us | 3.94 ms | 0.129 | won |
| quickqudits | tableau_run | unrotated q=3 d=3 | dep1 | first | 118 ms | 107 ms | 1.11 | lost |
| quickqudits | tableau_run | unrotated q=3 d=5 | dep1 | warm | 2.46 ms | 28 ms | 0.0876 | won |
| quickqudits | tableau_run | unrotated q=3 d=5 | dep1 | first | 195 ms | 165 ms | 1.18 | lost |
| quickqudits | tableau_run | unrotated q=3 d=7 | dep1 | warm | 22.9 ms | 129 ms | 0.178 | won |
| quickqudits | tableau_run | unrotated q=3 d=7 | dep1 | first | 229 ms | 258 ms | 0.885 | won |
| quickqudits | dem | repetition q=3 d=3 | dep1 | warm | 837 us | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=3 | dep1 | first | 6.41 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=5 | dep1 | warm | 1.65 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=5 | dep1 | first | 7.63 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=9 | dep1 | warm | 3.95 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=9 | dep1 | first | 9.91 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=13 | dep1 | warm | 7.75 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=13 | dep1 | first | 14 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=17 | dep1 | warm | 12.7 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=17 | dep1 | first | 19.3 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=25 | dep1 | warm | 26.9 ms | - | - | sdim only |
| quickqudits | dem | repetition q=3 d=25 | dep1 | first | 34.5 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=3 | dep1 | warm | 2.05 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=3 | dep1 | first | 7.92 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=5 | dep1 | warm | 7.55 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=5 | dep1 | first | 13.7 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=7 | dep1 | warm | 20.5 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=7 | dep1 | first | 119 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=9 | dep1 | warm | 43.3 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=9 | dep1 | first | 51.5 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=11 | dep1 | warm | 82.2 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=11 | dep1 | first | 97 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=13 | dep1 | warm | 138 ms | - | - | sdim only |
| quickqudits | dem | rotated q=3 d=13 | dep1 | first | 149 ms | - | - | sdim only |
| quickqudits | dem | rotated q=5 d=5 | dep1 | warm | 7.56 ms | - | - | sdim only |
| quickqudits | dem | rotated q=5 d=5 | dep1 | first | 13.8 ms | - | - | sdim only |
| quickqudits | dem | rotated q=7 d=5 | dep1 | warm | 7.59 ms | - | - | sdim only |
| quickqudits | dem | rotated q=7 d=5 | dep1 | first | 14.6 ms | - | - | sdim only |
| quickqudits | dem | rotated q=11 d=5 | dep1 | warm | 7.59 ms | - | - | sdim only |
| quickqudits | dem | rotated q=11 d=5 | dep1 | first | 13.9 ms | - | - | sdim only |
| quickqudits | dem | rotated q=13 d=5 | dep1 | warm | 7.54 ms | - | - | sdim only |
| quickqudits | dem | rotated q=13 d=5 | dep1 | first | 13.9 ms | - | - | sdim only |
| quickqudits | dem | rotated q=31 d=5 | dep1 | warm | 7.68 ms | - | - | sdim only |
| quickqudits | dem | rotated q=31 d=5 | dep1 | first | 13.9 ms | - | - | sdim only |
| quickqudits | dem | rotated q=127 d=5 | dep1 | warm | 7.58 ms | - | - | sdim only |
| quickqudits | dem | rotated q=127 d=5 | dep1 | first | 14.2 ms | - | - | sdim only |
| quickqudits | dem | rotated q=257 d=5 | dep1 | warm | 7.74 ms | - | - | sdim only |
| quickqudits | dem | rotated q=257 d=5 | dep1 | first | 14.4 ms | - | - | sdim only |
| quickqudits | dem | rotated q=1031 d=5 | dep1 | warm | 7.74 ms | - | - | sdim only |
| quickqudits | dem | rotated q=1031 d=5 | dep1 | first | 14.4 ms | - | - | sdim only |
| quickqudits | dem | rotated q=65537 d=5 | dep1 | warm | 7.78 ms | - | - | sdim only |
| quickqudits | dem | rotated q=65537 d=5 | dep1 | first | 14.4 ms | - | - | sdim only |
| quickqudits | dem | rotated q=1000003 d=5 | dep1 | warm | 7.69 ms | - | - | sdim only |
| quickqudits | dem | rotated q=1000003 d=5 | dep1 | first | 14.2 ms | - | - | sdim only |
| quickqudits | dem | rotated q=2147483629 d=5 | dep1 | warm | 8.08 ms | - | - | sdim only |
| quickqudits | dem | rotated q=2147483629 d=5 | dep1 | first | 16.1 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=3 | dep1 | warm | 2.78 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=3 | dep1 | first | 8.78 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=5 | dep1 | warm | 12.6 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=5 | dep1 | first | 19.6 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=7 | dep1 | warm | 35.8 ms | - | - | sdim only |
| quickqudits | dem | unrotated q=3 d=7 | dep1 | first | 43.4 ms | - | - | sdim only |
| quickqudits | frame_compile | repetition q=3 d=3 | dep1 | warm | 1e+03 us | 1.44 ms | 0.694 | won |
| quickqudits | frame_compile | repetition q=3 d=3 | dep1 | first | 41.8 ms | 1.64 ms | 25.4 | lost |
| quickqudits | frame_compile | repetition q=3 d=5 | dep1 | warm | 1.82 ms | 4.37 ms | 0.415 | won |
| quickqudits | frame_compile | repetition q=3 d=5 | dep1 | first | 24.1 ms | 4.37 ms | 5.51 | lost |
| quickqudits | frame_compile | repetition q=3 d=9 | dep1 | warm | 4.57 ms | 14.2 ms | 0.322 | won |
| quickqudits | frame_compile | repetition q=3 d=9 | dep1 | first | 107 ms | 14.6 ms | 7.31 | lost |
| quickqudits | frame_compile | repetition q=3 d=13 | dep1 | warm | 9.35 ms | 32 ms | 0.292 | won |
| quickqudits | frame_compile | repetition q=3 d=13 | dep1 | first | 39.1 ms | 32.7 ms | 1.19 | lost |
| quickqudits | frame_compile | repetition q=3 d=17 | dep1 | warm | 15.3 ms | 59.5 ms | 0.257 | won |
| quickqudits | frame_compile | repetition q=3 d=17 | dep1 | first | 38.4 ms | 61.8 ms | 0.621 | won |
| quickqudits | frame_compile | repetition q=3 d=25 | dep1 | warm | 35.2 ms | 155 ms | 0.227 | won |
| quickqudits | frame_compile | repetition q=3 d=25 | dep1 | first | 67.3 ms | 159 ms | 0.422 | won |
| quickqudits | frame_compile | rotated q=3 d=3 | dep1 | warm | 2.34 ms | 7.41 ms | 0.316 | won |
| quickqudits | frame_compile | rotated q=3 d=3 | dep1 | first | 24.8 ms | 7.43 ms | 3.33 | lost |
| quickqudits | frame_compile | rotated q=3 d=5 | dep1 | warm | 8.93 ms | 40 ms | 0.223 | won |
| quickqudits | frame_compile | rotated q=3 d=5 | dep1 | first | 31.3 ms | 40.5 ms | 0.772 | won |
| quickqudits | frame_compile | rotated q=3 d=7 | dep1 | warm | 25.4 ms | 129 ms | 0.198 | won |
| quickqudits | frame_compile | rotated q=3 d=7 | dep1 | first | 50 ms | 132 ms | 0.38 | won |
| quickqudits | frame_compile | rotated q=3 d=9 | dep1 | warm | 60.4 ms | 347 ms | 0.174 | won |
| quickqudits | frame_compile | rotated q=3 d=9 | dep1 | first | 89 ms | 362 ms | 0.246 | won |
| quickqudits | frame_compile | rotated q=3 d=11 | dep1 | warm | 134 ms | 824 ms | 0.162 | won |
| quickqudits | frame_compile | rotated q=3 d=11 | dep1 | first | 171 ms | 886 ms | 0.193 | won |
| quickqudits | frame_compile | rotated q=3 d=13 | dep1 | warm | 296 ms | 1.92 s | 0.154 | won |
| quickqudits | frame_compile | rotated q=3 d=13 | dep1 | first | 410 ms | 2.01 s | 0.205 | won |
| quickqudits | frame_compile | rotated q=5 d=5 | dep1 | warm | 9.01 ms | 40.2 ms | 0.224 | won |
| quickqudits | frame_compile | rotated q=5 d=5 | dep1 | first | 31.4 ms | 40.7 ms | 0.772 | won |
| quickqudits | frame_compile | rotated q=7 d=5 | dep1 | warm | 9.02 ms | 40.6 ms | 0.222 | won |
| quickqudits | frame_compile | rotated q=7 d=5 | dep1 | first | 31.4 ms | 41.4 ms | 0.758 | won |
| quickqudits | frame_compile | rotated q=11 d=5 | dep1 | warm | 9.02 ms | 42.3 ms | 0.214 | won |
| quickqudits | frame_compile | rotated q=11 d=5 | dep1 | first | 31.4 ms | 43.6 ms | 0.72 | won |
| quickqudits | frame_compile | rotated q=13 d=5 | dep1 | warm | 8.99 ms | 42.8 ms | 0.21 | won |
| quickqudits | frame_compile | rotated q=13 d=5 | dep1 | first | 31.3 ms | 44 ms | 0.711 | won |
| quickqudits | frame_compile | rotated q=31 d=5 | dep1 | warm | 9.03 ms | 53.9 ms | 0.168 | won |
| quickqudits | frame_compile | rotated q=31 d=5 | dep1 | first | 31.5 ms | 54.9 ms | 0.574 | won |
| quickqudits | frame_compile | rotated q=127 d=5 | dep1 | warm | 9.09 ms | 201 ms | 0.0452 | won |
| quickqudits | frame_compile | rotated q=127 d=5 | dep1 | first | 31.4 ms | 201 ms | 0.157 | won |
| quickqudits | frame_compile | rotated q=257 d=5 | dep1 | warm | 9.04 ms | 680 ms | 0.0133 | won |
| quickqudits | frame_compile | rotated q=257 d=5 | dep1 | first | 32.1 ms | 691 ms | 0.0465 | won |
| quickqudits | frame_compile | rotated q=1031 d=5 | dep1 | warm | 9.37 ms | 10.2 s | 0.000922 | won |
| quickqudits | frame_compile | rotated q=1031 d=5 | dep1 | first | 33.2 ms | 10.2 s | 0.00325 | won |
| quickqudits | frame_compile | rotated q=65537 d=5 | dep1 | warm | 9.24 ms | - | - | sdim only |
| quickqudits | frame_compile | rotated q=65537 d=5 | dep1 | first | 31.8 ms | - | - | sdim only |
| quickqudits | frame_compile | rotated q=1000003 d=5 | dep1 | warm | 9.01 ms | - | - | sdim only |
| quickqudits | frame_compile | rotated q=1000003 d=5 | dep1 | first | 31.3 ms | - | - | sdim only |
| quickqudits | frame_compile | rotated q=2147483629 d=5 | dep1 | warm | 9.34 ms | - | - | sdim only |
| quickqudits | frame_compile | rotated q=2147483629 d=5 | dep1 | first | 32.1 ms | - | - | sdim only |
| quickqudits | frame_compile | unrotated q=3 d=3 | dep1 | warm | 3.25 ms | 11.6 ms | 0.281 | won |
| quickqudits | frame_compile | unrotated q=3 d=3 | dep1 | first | 25.4 ms | 11.8 ms | 2.15 | lost |
| quickqudits | frame_compile | unrotated q=3 d=5 | dep1 | warm | 15 ms | 72.4 ms | 0.208 | won |
| quickqudits | frame_compile | unrotated q=3 d=5 | dep1 | first | 38.1 ms | 73.9 ms | 0.516 | won |
| quickqudits | frame_compile | unrotated q=3 d=7 | dep1 | warm | 50.4 ms | 278 ms | 0.182 | won |
| quickqudits | frame_compile | unrotated q=3 d=7 | dep1 | first | 83.8 ms | 321 ms | 0.261 | won |
| quickqudits | frame_sample | repetition q=3 d=3 | dep1 | warm | 33.7 ns/shot | 1.73 us/shot | 0.0195 | won |
| quickqudits | frame_sample | repetition q=3 d=3 | dep1 | first | 1.09 ms/shot | 1.51 ms/shot | 0.725 | won |
| quickqudits | frame_sample | repetition q=3 d=5 | dep1 | warm | 96.6 ns/shot | 7.61 us/shot | 0.0127 | won |
| quickqudits | frame_sample | repetition q=3 d=5 | dep1 | first | 1.78 ms/shot | 4.24 ms/shot | 0.42 | won |
| quickqudits | frame_sample | repetition q=3 d=9 | dep1 | warm | 344 ns/shot | 21.2 us/shot | 0.0162 | won |
| quickqudits | frame_sample | repetition q=3 d=9 | dep1 | first | 4.5 ms/shot | 14.8 ms/shot | 0.304 | won |
| quickqudits | frame_sample | repetition q=3 d=13 | dep1 | warm | 743 ns/shot | 42.1 us/shot | 0.0176 | won |
| quickqudits | frame_sample | repetition q=3 d=13 | dep1 | first | 9.85 ms/shot | 32.5 ms/shot | 0.303 | won |
| quickqudits | frame_sample | repetition q=3 d=17 | dep1 | warm | 1.36 us/shot | 67.9 us/shot | 0.02 | won |
| quickqudits | frame_sample | repetition q=3 d=17 | dep1 | first | 15.1 ms/shot | 60.1 ms/shot | 0.251 | won |
| quickqudits | frame_sample | repetition q=3 d=25 | dep1 | warm | 3.29 us/shot | 154 us/shot | 0.0214 | won |
| quickqudits | frame_sample | repetition q=3 d=25 | dep1 | first | 35.2 ms/shot | 156 ms/shot | 0.225 | won |
| quickqudits | frame_sample | rotated q=3 d=3 | dep1 | warm | 194 ns/shot | 9.6 us/shot | 0.0202 | won |
| quickqudits | frame_sample | rotated q=3 d=3 | dep1 | first | 2.25 ms/shot | 7.34 ms/shot | 0.307 | won |
| quickqudits | frame_sample | rotated q=3 d=5 | dep1 | warm | 1.02 us/shot | 54.6 us/shot | 0.0186 | won |
| quickqudits | frame_sample | rotated q=3 d=5 | dep1 | first | 8.9 ms/shot | 40.6 ms/shot | 0.219 | won |
| quickqudits | frame_sample | rotated q=3 d=7 | dep1 | warm | 3.17 us/shot | 145 us/shot | 0.0219 | won |
| quickqudits | frame_sample | rotated q=3 d=7 | dep1 | first | 25.3 ms/shot | 131 ms/shot | 0.194 | won |
| quickqudits | frame_sample | rotated q=3 d=9 | dep1 | warm | 7.87 us/shot | 370 us/shot | 0.0213 | won |
| quickqudits | frame_sample | rotated q=3 d=9 | dep1 | first | 60.8 ms/shot | 355 ms/shot | 0.171 | won |
| quickqudits | frame_sample | rotated q=3 d=11 | dep1 | warm | 15 us/shot | 789 us/shot | 0.0191 | won |
| quickqudits | frame_sample | rotated q=3 d=11 | dep1 | first | 128 ms/shot | 834 ms/shot | 0.153 | won |
| quickqudits | frame_sample | rotated q=3 d=13 | dep1 | warm | 30 us/shot | 1.49 ms/shot | 0.0202 | won |
| quickqudits | frame_sample | rotated q=3 d=13 | dep1 | first | 287 ms/shot | 1.98 s/shot | 0.145 | won |
| quickqudits | frame_sample | rotated q=5 d=5 | dep1 | warm | 1.01 us/shot | 52.7 us/shot | 0.0192 | won |
| quickqudits | frame_sample | rotated q=5 d=5 | dep1 | first | 8.86 ms/shot | 41 ms/shot | 0.216 | won |
| quickqudits | frame_sample | rotated q=7 d=5 | dep1 | warm | 1.05 us/shot | 52.8 us/shot | 0.0199 | won |
| quickqudits | frame_sample | rotated q=7 d=5 | dep1 | first | 8.87 ms/shot | 41.9 ms/shot | 0.212 | won |
| quickqudits | frame_sample | rotated q=11 d=5 | dep1 | warm | 1.04 us/shot | 51.7 us/shot | 0.0201 | won |
| quickqudits | frame_sample | rotated q=11 d=5 | dep1 | first | 8.9 ms/shot | 42.7 ms/shot | 0.208 | won |
| quickqudits | frame_sample | rotated q=13 d=5 | dep1 | warm | 1.02 us/shot | 53.3 us/shot | 0.0191 | won |
| quickqudits | frame_sample | rotated q=13 d=5 | dep1 | first | 8.88 ms/shot | 43.4 ms/shot | 0.205 | won |
| quickqudits | frame_sample | rotated q=31 d=5 | dep1 | warm | 1.05 us/shot | 53.2 us/shot | 0.0196 | won |
| quickqudits | frame_sample | rotated q=31 d=5 | dep1 | first | 8.93 ms/shot | 54.9 ms/shot | 0.163 | won |
| quickqudits | frame_sample | rotated q=127 d=5 | dep1 | warm | 1.01 us/shot | 59.1 us/shot | 0.0171 | won |
| quickqudits | frame_sample | rotated q=127 d=5 | dep1 | first | 8.91 ms/shot | 202 ms/shot | 0.0442 | won |
| quickqudits | frame_sample | rotated q=257 d=5 | dep1 | warm | 1.03 us/shot | 133 us/shot | 0.00776 | won |
| quickqudits | frame_sample | rotated q=257 d=5 | dep1 | first | 8.95 ms/shot | 683 ms/shot | 0.0131 | won |
| quickqudits | frame_sample | rotated q=1031 d=5 | dep1 | warm | 1.03 us/shot | 2.54 ms/shot | 0.000407 | won |
| quickqudits | frame_sample | rotated q=1031 d=5 | dep1 | first | 9.38 ms/shot | 10.2 s/shot | 0.000923 | won |
| quickqudits | frame_sample | rotated q=65537 d=5 | dep1 | warm | 1.04 us/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=65537 d=5 | dep1 | first | 9.37 ms/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=1000003 d=5 | dep1 | warm | 1.06 us/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=1000003 d=5 | dep1 | first | 9.03 ms/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=2147483629 d=5 | dep1 | warm | 1.07 us/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=2147483629 d=5 | dep1 | first | 9.2 ms/shot | -/shot | - | sdim only |
| quickqudits | frame_sample | rotated q=3 d=5 | none | warm | 849 ns/shot | 16.9 us/shot | 0.0501 | won |
| quickqudits | frame_sample | rotated q=3 d=5 | none | first | 152 ms/shot | 19.9 ms/shot | 7.63 | lost |
| quickqudits | frame_sample | rotated q=257 d=5 | none | warm | 866 ns/shot | 17.5 us/shot | 0.0495 | won |
| quickqudits | frame_sample | rotated q=257 d=5 | none | first | 150 ms/shot | 26.1 ms/shot | 5.73 | lost |
| quickqudits | frame_sample | rotated q=65537 d=5 | none | warm | 869 ns/shot | 17.3 us/shot | 0.0501 | won |
| quickqudits | frame_sample | rotated q=65537 d=5 | none | first | 146 ms/shot | 31.7 ms/shot | 4.61 | lost |
| quickqudits | frame_sample | rotated q=1000003 d=5 | none | warm | 895 ns/shot | 17.4 us/shot | 0.0513 | won |
| quickqudits | frame_sample | rotated q=1000003 d=5 | none | first | 146 ms/shot | 38.9 ms/shot | 3.75 | lost |
| quickqudits | frame_sample | rotated q=2147483629 d=5 | none | warm | 891 ns/shot | 17.5 us/shot | 0.051 | won |
| quickqudits | frame_sample | rotated q=2147483629 d=5 | none | first | 145 ms/shot | 60.6 ms/shot | 2.4 | lost |
| quickqudits | frame_sample | unrotated q=3 d=3 | dep1 | warm | 296 ns/shot | 15.8 us/shot | 0.0187 | won |
| quickqudits | frame_sample | unrotated q=3 d=3 | dep1 | first | 3.22 ms/shot | 11.8 ms/shot | 0.273 | won |
| quickqudits | frame_sample | unrotated q=3 d=5 | dep1 | warm | 1.68 us/shot | 94.3 us/shot | 0.0179 | won |
| quickqudits | frame_sample | unrotated q=3 d=5 | dep1 | first | 14.9 ms/shot | 73.2 ms/shot | 0.203 | won |
| quickqudits | frame_sample | unrotated q=3 d=7 | dep1 | warm | 6.43 us/shot | 278 us/shot | 0.0232 | won |
| quickqudits | frame_sample | unrotated q=3 d=7 | dep1 | first | 48 ms/shot | 281 ms/shot | 0.171 | won |
| quickqudits | measure_sample | repetition q=3 d=3 | dep1 | warm | 40.4 ns/shot | 1.69 us/shot | 0.024 | won |
| quickqudits | measure_sample | repetition q=3 d=3 | dep1 | first | 3.28 ms/shot | 1.62 ms/shot | 2.03 | lost |
| quickqudits | measure_sample | repetition q=3 d=5 | dep1 | warm | 112 ns/shot | 6.78 us/shot | 0.0166 | won |
| quickqudits | measure_sample | repetition q=3 d=5 | dep1 | first | 4.45 ms/shot | 4.25 ms/shot | 1.05 | tied |
| quickqudits | measure_sample | repetition q=3 d=9 | dep1 | warm | 388 ns/shot | 17.8 us/shot | 0.0218 | won |
| quickqudits | measure_sample | repetition q=3 d=9 | dep1 | first | 7.16 ms/shot | 14.3 ms/shot | 0.5 | won |
| quickqudits | measure_sample | repetition q=3 d=13 | dep1 | warm | 843 ns/shot | 40.2 us/shot | 0.021 | won |
| quickqudits | measure_sample | repetition q=3 d=13 | dep1 | first | 11.7 ms/shot | 31.8 ms/shot | 0.368 | won |
| quickqudits | measure_sample | repetition q=3 d=17 | dep1 | warm | 1.52 us/shot | 64.5 us/shot | 0.0235 | won |
| quickqudits | measure_sample | repetition q=3 d=17 | dep1 | first | 17.8 ms/shot | 58.7 ms/shot | 0.303 | won |
| quickqudits | measure_sample | repetition q=3 d=25 | dep1 | warm | 3.68 us/shot | 147 us/shot | 0.025 | won |
| quickqudits | measure_sample | repetition q=3 d=25 | dep1 | first | 36.7 ms/shot | 152 ms/shot | 0.242 | won |
| quickqudits | measure_sample | rotated q=3 d=3 | dep1 | warm | 230 ns/shot | 11.4 us/shot | 0.0201 | won |
| quickqudits | measure_sample | rotated q=3 d=3 | dep1 | first | 4.97 ms/shot | 7.35 ms/shot | 0.676 | won |
| quickqudits | measure_sample | rotated q=3 d=5 | dep1 | warm | 1.14 us/shot | 52.6 us/shot | 0.0217 | won |
| quickqudits | measure_sample | rotated q=3 d=5 | dep1 | first | 11.4 ms/shot | 39.6 ms/shot | 0.287 | won |
| quickqudits | measure_sample | rotated q=3 d=7 | dep1 | warm | 3.43 us/shot | 146 us/shot | 0.0235 | won |
| quickqudits | measure_sample | rotated q=3 d=7 | dep1 | first | 27.5 ms/shot | 131 ms/shot | 0.211 | won |
| quickqudits | measure_sample | rotated q=3 d=9 | dep1 | warm | 8.51 us/shot | 362 us/shot | 0.0235 | won |
| quickqudits | measure_sample | rotated q=3 d=9 | dep1 | first | 62.4 ms/shot | 343 ms/shot | 0.182 | won |
| quickqudits | measure_sample | rotated q=3 d=11 | dep1 | warm | 16 us/shot | 773 us/shot | 0.0207 | won |
| quickqudits | measure_sample | rotated q=3 d=11 | dep1 | first | 137 ms/shot | 811 ms/shot | 0.169 | won |
| quickqudits | measure_sample | rotated q=3 d=13 | dep1 | warm | 31.3 us/shot | 1.46 ms/shot | 0.0214 | won |
| quickqudits | measure_sample | rotated q=3 d=13 | dep1 | first | 290 ms/shot | 2 s/shot | 0.145 | won |
| quickqudits | measure_sample | rotated q=5 d=5 | dep1 | warm | 1.12 us/shot | 51.8 us/shot | 0.0216 | won |
| quickqudits | measure_sample | rotated q=5 d=5 | dep1 | first | 11.5 ms/shot | 40.2 ms/shot | 0.286 | won |
| quickqudits | measure_sample | rotated q=7 d=5 | dep1 | warm | 1.14 us/shot | 50.7 us/shot | 0.0226 | won |
| quickqudits | measure_sample | rotated q=7 d=5 | dep1 | first | 13.2 ms/shot | 41.3 ms/shot | 0.32 | won |
| quickqudits | measure_sample | rotated q=11 d=5 | dep1 | warm | 1.16 us/shot | 50.6 us/shot | 0.0228 | won |
| quickqudits | measure_sample | rotated q=11 d=5 | dep1 | first | 12 ms/shot | 42.3 ms/shot | 0.284 | won |
| quickqudits | measure_sample | rotated q=13 d=5 | dep1 | warm | 1.15 us/shot | 52 us/shot | 0.022 | won |
| quickqudits | measure_sample | rotated q=13 d=5 | dep1 | first | 11.5 ms/shot | 42.9 ms/shot | 0.269 | won |
| quickqudits | measure_sample | rotated q=31 d=5 | dep1 | warm | 1.13 us/shot | 52.5 us/shot | 0.0215 | won |
| quickqudits | measure_sample | rotated q=31 d=5 | dep1 | first | 11.9 ms/shot | 53.1 ms/shot | 0.224 | won |
| quickqudits | measure_sample | rotated q=127 d=5 | dep1 | warm | 1.16 us/shot | 59.8 us/shot | 0.0194 | won |
| quickqudits | measure_sample | rotated q=127 d=5 | dep1 | first | 11.4 ms/shot | 200 ms/shot | 0.0568 | won |
| quickqudits | measure_sample | rotated q=257 d=5 | dep1 | warm | 1.16 us/shot | 132 us/shot | 0.00875 | won |
| quickqudits | measure_sample | rotated q=257 d=5 | dep1 | first | 11.4 ms/shot | 678 ms/shot | 0.0169 | won |
| quickqudits | measure_sample | rotated q=1031 d=5 | dep1 | warm | 1.15 us/shot | 2.53 ms/shot | 0.000453 | won |
| quickqudits | measure_sample | rotated q=1031 d=5 | dep1 | first | 11.9 ms/shot | 10.2 s/shot | 0.00117 | won |
| quickqudits | measure_sample | rotated q=65537 d=5 | dep1 | warm | 1.21 us/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=65537 d=5 | dep1 | first | 11.6 ms/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=1000003 d=5 | dep1 | warm | 1.2 us/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=1000003 d=5 | dep1 | first | 12 ms/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=2147483629 d=5 | dep1 | warm | 1.19 us/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=2147483629 d=5 | dep1 | first | 11.9 ms/shot | -/shot | - | sdim only |
| quickqudits | measure_sample | rotated q=3 d=5 | none | warm | 953 ns/shot | 15.4 us/shot | 0.0617 | won |
| quickqudits | measure_sample | rotated q=3 d=5 | none | first | 8.34 ms/shot | 19.3 ms/shot | 0.431 | won |
| quickqudits | measure_sample | rotated q=257 d=5 | none | warm | 987 ns/shot | 16.3 us/shot | 0.0606 | won |
| quickqudits | measure_sample | rotated q=257 d=5 | none | first | 8.17 ms/shot | 24.7 ms/shot | 0.33 | won |
| quickqudits | measure_sample | rotated q=65537 d=5 | none | warm | 1.03 us/shot | 16.5 us/shot | 0.0621 | won |
| quickqudits | measure_sample | rotated q=65537 d=5 | none | first | 8.63 ms/shot | 30.2 ms/shot | 0.286 | won |
| quickqudits | measure_sample | rotated q=1000003 d=5 | none | warm | 1.03 us/shot | 16.1 us/shot | 0.0643 | won |
| quickqudits | measure_sample | rotated q=1000003 d=5 | none | first | 8.21 ms/shot | 36.1 ms/shot | 0.228 | won |
| quickqudits | measure_sample | rotated q=2147483629 d=5 | none | warm | 1.06 us/shot | 16 us/shot | 0.0659 | won |
| quickqudits | measure_sample | rotated q=2147483629 d=5 | none | first | 8.3 ms/shot | 58 ms/shot | 0.143 | won |
| quickqudits | measure_sample | unrotated q=3 d=3 | dep1 | warm | 339 ns/shot | 15.9 us/shot | 0.0213 | won |
| quickqudits | measure_sample | unrotated q=3 d=3 | dep1 | first | 5.84 ms/shot | 11.6 ms/shot | 0.504 | won |
| quickqudits | measure_sample | unrotated q=3 d=5 | dep1 | warm | 1.88 us/shot | 94.2 us/shot | 0.0199 | won |
| quickqudits | measure_sample | unrotated q=3 d=5 | dep1 | first | 17.4 ms/shot | 73.5 ms/shot | 0.237 | won |
| quickqudits | measure_sample | unrotated q=3 d=7 | dep1 | warm | 7.12 us/shot | 296 us/shot | 0.0241 | won |
| quickqudits | measure_sample | unrotated q=3 d=7 | dep1 | first | 50.2 ms/shot | 283 ms/shot | 0.177 | won |
| quickqudits | dem_compile | repetition q=3 d=3 | dep1 | warm | 195 us | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=3 | dep1 | first | 6.49 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=5 | dep1 | warm | 214 us | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=5 | dep1 | first | 6.83 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=9 | dep1 | warm | 327 us | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=9 | dep1 | first | 6.79 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=13 | dep1 | warm | 482 us | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=13 | dep1 | first | 6.95 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=17 | dep1 | warm | 711 us | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=17 | dep1 | first | 7.46 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=25 | dep1 | warm | 1.34 ms | - | - | sdim only |
| quickqudits | dem_compile | repetition q=3 d=25 | dep1 | first | 7.86 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=3 | dep1 | warm | 314 us | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=3 | dep1 | first | 6.99 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=5 | dep1 | warm | 1.03 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=5 | dep1 | first | 8.2 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=7 | dep1 | warm | 2.65 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=7 | dep1 | first | 9.7 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=9 | dep1 | warm | 5.65 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=9 | dep1 | first | 14.1 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=11 | dep1 | warm | 10.5 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=11 | dep1 | first | 17.6 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=13 | dep1 | warm | 17.7 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=3 d=13 | dep1 | first | 24.8 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=5 d=5 | dep1 | warm | 993 us | - | - | sdim only |
| quickqudits | dem_compile | rotated q=5 d=5 | dep1 | first | 7.68 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=7 d=5 | dep1 | warm | 1.02 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=7 d=5 | dep1 | first | 8.25 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=11 d=5 | dep1 | warm | 1 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=11 d=5 | dep1 | first | 7.73 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=13 d=5 | dep1 | warm | 1.05 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=13 d=5 | dep1 | first | 10.5 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=31 d=5 | dep1 | warm | 1 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=31 d=5 | dep1 | first | 7.99 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=127 d=5 | dep1 | warm | 1.01 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=127 d=5 | dep1 | first | 7.77 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=257 d=5 | dep1 | warm | 1.02 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=257 d=5 | dep1 | first | 7.94 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=1031 d=5 | dep1 | warm | 1.01 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=1031 d=5 | dep1 | first | 7.85 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=65537 d=5 | dep1 | warm | 1.07 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=65537 d=5 | dep1 | first | 7.72 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=1000003 d=5 | dep1 | warm | 1 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=1000003 d=5 | dep1 | first | 7.83 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=2147483629 d=5 | dep1 | warm | 1.06 ms | - | - | sdim only |
| quickqudits | dem_compile | rotated q=2147483629 d=5 | dep1 | first | 8.11 ms | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=3 | dep1 | warm | 431 us | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=3 | dep1 | first | 6.99 ms | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=5 | dep1 | warm | 1.67 ms | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=5 | dep1 | first | 8.73 ms | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=7 | dep1 | warm | 4.71 ms | - | - | sdim only |
| quickqudits | dem_compile | unrotated q=3 d=7 | dep1 | first | 11.6 ms | - | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=3 | dep1 | warm | 9.25 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=3 | dep1 | first | 35.6 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=5 | dep1 | warm | 17 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=5 | dep1 | first | 35.8 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=9 | dep1 | warm | 72.8 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=9 | dep1 | first | 36.5 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=13 | dep1 | warm | 141 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=13 | dep1 | first | 47.5 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=17 | dep1 | warm | 238 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=17 | dep1 | first | 60.2 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=25 | dep1 | warm | 492 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | repetition q=3 d=25 | dep1 | first | 83.6 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=3 | dep1 | warm | 23.5 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=3 | dep1 | first | 36.8 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=5 | dep1 | warm | 142 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=5 | dep1 | first | 53.5 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=7 | dep1 | warm | 372 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=7 | dep1 | first | 89.6 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=9 | dep1 | warm | 795 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=9 | dep1 | first | 159 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=11 | dep1 | warm | 1.48 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=11 | dep1 | first | 276 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=13 | dep1 | warm | 2.49 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=3 d=13 | dep1 | first | 481 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=5 d=5 | dep1 | warm | 135 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=5 d=5 | dep1 | first | 52.8 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=7 d=5 | dep1 | warm | 136 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=7 d=5 | dep1 | first | 51.3 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=11 d=5 | dep1 | warm | 133 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=11 d=5 | dep1 | first | 95.6 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=13 d=5 | dep1 | warm | 132 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=13 d=5 | dep1 | first | 50.9 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=31 d=5 | dep1 | warm | 132 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=31 d=5 | dep1 | first | 52.9 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=127 d=5 | dep1 | warm | 132 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=127 d=5 | dep1 | first | 52.7 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=257 d=5 | dep1 | warm | 184 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=257 d=5 | dep1 | first | 76.3 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=1031 d=5 | dep1 | warm | 187 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=1031 d=5 | dep1 | first | 70.3 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=65537 d=5 | dep1 | warm | 292 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=65537 d=5 | dep1 | first | 55.5 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=1000003 d=5 | dep1 | warm | 294 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=1000003 d=5 | dep1 | first | 53.8 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=2147483629 d=5 | dep1 | warm | 295 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | rotated q=2147483629 d=5 | dep1 | first | 55.8 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=3 | dep1 | warm | 48.9 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=3 | dep1 | first | 42.4 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=5 | dep1 | warm | 227 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=5 | dep1 | first | 82.5 us/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=7 | dep1 | warm | 652 ns/shot | -/shot | - | sdim only |
| quickqudits | dem_sample | unrotated q=3 d=7 | dep1 | first | 135 us/shot | -/shot | - | sdim only |
<!-- END profile:scoreboard-full -->
