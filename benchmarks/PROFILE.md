# Where sdim spends its time in the comparison

This profile splits every step of the comparison (`compare/`, written up in
[`COMPARISON.md`](COMPARISON.md)) into Python set-up, numba compile or cache load, and numba
kernel time, for the steps where sdim loses to stim, xtim or QuickQudits. It changes no product
code. Here q is the qudit dimension and d the code distance. (COMPARISON.md writes d for the
dimension and L for the distance.)

## How it was measured

- Circuits: the rotated surface code memory of `compare/circuits.py`, d rounds at distance d,
  at q = 2 and q = 3, d = 5, 11 and 21. Noise is dep with p = 0.001, the circuit of the stim
  suite and of xtim's dep rows. The xtim suite also runs a biased circuit (eta = 10) at q = 2,
  which this profile measures at d = 5, 11 and 19 (xtim's largest).
- Calls: `profile_steps.py` calls sdim exactly as `compare/adapters/sdim_adapter.py` does, in
  the harness order, in one process per configuration, with `NUMBA_NUM_THREADS=1` and the other
  thread variables of the harness set to 1.
- Warm calls: one untimed call, then the median of 7 calls with the minimum and maximum. The
  per-shot steps use a batch of about 0.5 s, at least 1024 shots.
- Kernel time: every numba dispatcher that sdim and shepherd hold as a module attribute is
  replaced by a Python wrapper named `JIT:<kernel>`, and cProfile then separates the kernel
  calls from the Python around them. "Python and libraries" is the warm median less the kernel
  time. It includes NumPy, PyMatching and the interpreter.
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
tables in the appendix from it.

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
takes 1.84 s at d = 21 against 148 ms for stim plus PyMatching.

### decode

`decoder.decode_shots(dets)` loops in Python over the shots: one `decode_to_edges_array` call
per shot, whose wrapper reads PyMatching's `num_detectors` property twice (37% of the time at
d = 5), plus `np.array` and `nonzero` per shot. The `_fired_rows` and `_lift_pass` kernels are 12
to 27% at q = 2. The stim side calls `decode_batch` once with bit-packed shots.

### First calls and imports

| | time |
|---|---|
| `import sdim` | 1.5 s (cirq 1.1 s through `sdim.unitary` and `sdim.circuit_io`, matplotlib.pyplot 0.33 s, numba 0.28 s, sympy 0.25 s) |
| `import shepherd.decoder` after sdim | 1 ms (0.11 s alone) |
| `import stim` | 7 ms |
| `import pymatching` | 0.40 s |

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
Factors are sdim / stim before and after (estimated from the removed time). The xtim and
QuickQudits factors follow the same causes.

| rank | step | candidate fix | payoff | factor before -> after | group |
|---|---|---|---|---|---|
| 1 | decoder_compile | Build PyMatching's edges and the line lift in numba (or straight from the mechanisms at q = 2), not in Python loops over generator lines | about 1.6 s (0.19 s at d = 11, 12 ms at d = 5) | 10.7 -> about 1.2 | compile and set-up |
| 2 | frame_sample | Keep the reference shot and the frame IR on the `Program` between `sample_detectors` calls | 785 ms per call, about 190 us per shot at the 4096-shot batch (83 ms per call at d = 11) | 7.1 -> about 3 (COMPARISON.md 238 us against 33.6 us, 27.8 here with a 1024-shot batch) | compile and set-up |
| 3 | frame_sample | Packed shots: bit-sliced frames with XOR over machine words at q = 2, bit planes at small odd q | about 110 us per shot at d = 21, 12 us at d = 11, 1 us at d = 5 | 2.2 to 4 -> about 1 against stim (1.3 to 3.3 here), not enough against xtim (20 to 69) | packed sampling |
| 4 | frame_compile | Build the frame IR and detector programs in numba or C++, without `eval` per detector | about 0.6 s of 0.77 s | 930 -> about 180, the reference-shot kernel (144 ms) remains | compile and set-up |
| 5 | frame_compile | A faster reference shot (native, or the frame simulator without the tableau for circuits that start in a basis state) | about 0.14 s | needed with rank 4 to come near stim's 0.8 ms | compile and set-up, native |
| 6 | build | No per-target Python objects (batch append into arrays), so the full collection has nothing to walk, or `gc.freeze()` after import as a stop-gap | 228 to 290 ms (gc) at d = 21, 78 to 142 ms at d = 13 under Python 3.12 | 12 -> about 2.3 | circuit construction |
| 7 | build | Batch append with array storage on top of rank 6 | the remaining 40 to 50 ms of Python per-op work at d = 21 | 2.3 -> below 1 | circuit construction |
| 8 | decode | `decode_batch` on the whole batch at q = 2, and a bulk lift at q > 2 | about 150 us per shot at d = 21, 2.8 us at d = 5 | 3.2 to 8.9 -> about 1 (same PyMatching) | batch decoding |
| 9 | first call, all steps | Import cirq, sympy and matplotlib lazily | about 1.2 s per process | sdim's import 1.5 s against stim's 7 ms | first-call cost |
| 10 | first call, all steps | Ahead-of-time compiled kernels, or native kernels (no numba compile or cache load) | about 21 s in a process with an empty cache, 0.17 s with a filled one | dem first call 97 ms -> about 0, frame_compile first call minus 43 ms | first-call cost |
| 11 | dem_compile | Flatten the mechanisms from arrays (or in numba), not from per-mechanism dicts | about 90 ms of 97 ms | 4.5 -> below 1 | compile and set-up |
| 12 | dem | The set-up of `from_circuit` in numba, with the detector parse shared with frame_compile | about 0.4 s at d = 21, 5 ms at d = 5 | 1.9 at d = 5 -> below 1 | compile and set-up |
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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 22.7 ms (20.4 ms - 34.2 ms) | 0 ns | 22.7 ms | 0 (0) |  |
| dem | 250 ms (242 ms - 287 ms) | 114 ms | 137 ms | 1 (1) | `_backward_kernel` 106 ms |
| frame_compile | 305 ms (283 ms - 341 ms) | 45.6 ms | 259 ms | 11 (11) | `_run_kernel` 12 ms, `_frame_ops` 8.15 ms |
| frame_sample | 109 ms (97.2 ms - 139 ms) | 0 ns | 109 ms | 0 (0) |  |
| dem_compile | 25.4 ms (21.3 ms - 26.7 ms) | 5.46 ms | 19.9 ms | 1 (1) | `_sample_chunks` 5.74 ms |
| dem_sample | 536 us (507 us - 637 us) | 0 ns | 536 us | 0 (0) |  |
| decoder_compile | 231 ms (214 ms - 251 ms) | 7.71 ms | 223 ms | 2 (2) | `_expand_lines` 4.77 ms, `_inverses` 2.94 ms |
| decode | 14.9 ms (14.6 ms - 18.3 ms) | 8.02 ms | 6.84 ms | 2 (2) | `_lift_pass` 4.8 ms, `_fired_rows` 3.22 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.22 s (1.15 s - 1.25 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 24.5 ms (21 ms - 25.5 ms) | 0 ns | 24.5 ms | 0 (0) |  |
| dem | 1.99 s (1.89 s - 2.13 s) | 1.77 s | 213 ms | 1 (0) | `_backward_kernel` 1.90 s |
| frame_compile | 15.25 s (14.79 s - 15.45 s) | 15.12 s | 123 ms | 11 (0) | `_run_kernel` 8.88 s, `_frame_ops` 3.15 s |
| frame_sample | 108 ms (104 ms - 118 ms) | 0 ns | 108 ms | 0 (0) |  |
| dem_compile | 1.70 s (1.48 s - 1.77 s) | 1.67 s | 32.4 ms | 1 (0) | `_sample_chunks` 1.73 s |
| dem_sample | 573 us (494 us - 653 us) | 0 ns | 573 us | 0 (0) |  |
| decoder_compile | 1.88 s (1.64 s - 2.03 s) | 1.38 s | 498 ms | 2 (0) | `_expand_lines` 1.30 s, `_inverses` 119 ms |
| decode | 1.06 s (1.04 s - 1.17 s) | 1.05 s | 7.4 ms | 2 (0) | `_lift_pass` 781 ms, `_fired_rows` 255 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 19.4 ms (18.3 ms - 20.6 ms) | 0 ns | 19.4 ms | 0 (0) |  |
| dem | 221 ms (208 ms - 251 ms) | 108 ms | 112 ms | 1 (1) | `_backward_kernel` 106 ms |
| frame_compile | 266 ms (260 ms - 300 ms) | 43.7 ms | 223 ms | 11 (11) | `_run_kernel` 12.4 ms, `_frame_ops` 7.81 ms |
| frame_sample | 83.8 ms (82.7 ms - 89.7 ms) | 0 ns | 83.8 ms | 0 (0) |  |
| dem_compile | 23.2 ms (20.7 ms - 25.8 ms) | 4.59 ms | 18.6 ms | 1 (1) | `_sample_chunks` 6.52 ms |
| dem_sample | 471 us (469 us - 572 us) | 0 ns | 471 us | 0 (0) |  |
| decoder_compile | 203 ms (193 ms - 217 ms) | 3.09 ms | 200 ms | 1 (1) | `_inverses` 3.04 ms |
| decode | 16.3 ms (13.1 ms - 22.6 ms) | 7.73 ms | 8.6 ms | 2 (2) | `_lift_pass` 4.99 ms, `_fired_rows` 4.29 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.24 s (1.19 s - 1.36 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 20.7 ms (17.1 ms - 26.3 ms) | 0 ns | 20.7 ms | 0 (0) |  |
| dem | 1.92 s (1.90 s - 2.04 s) | 1.76 s | 158 ms | 1 (0) | `_backward_kernel` 1.74 s |
| frame_compile | 14.90 s (14.30 s - 15.11 s) | 14.80 s | 102 ms | 11 (0) | `_run_kernel` 8.49 s, `_frame_ops` 2.83 s |
| frame_sample | 89.8 ms (80.5 ms - 98.2 ms) | 0 ns | 89.8 ms | 0 (0) |  |
| dem_compile | 1.63 s (1.52 s - 1.72 s) | 1.61 s | 15.8 ms | 1 (0) | `_sample_chunks` 1.69 s |
| dem_sample | 486 us (409 us - 592 us) | 0 ns | 486 us | 0 (0) |  |
| decoder_compile | 715 ms (699 ms - 799 ms) | 224 ms | 491 ms | 1 (0) | `_inverses` 252 ms |
| decode | 1.19 s (1.17 s - 1.21 s) | 1.18 s | 8.38 ms | 2 (0) | `_lift_pass` 910 ms, `_fired_rows` 283 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 244 ms (212 ms - 253 ms) | 0 ns | 244 ms | 0 (0) |  |
| dem | 849 ms (796 ms - 880 ms) | 112 ms | 737 ms | 1 (1) | `_backward_kernel` 108 ms |
| frame_compile | 882 ms (829 ms - 930 ms) | 44.8 ms | 838 ms | 11 (11) | `_run_kernel` 11.6 ms, `_frame_ops` 7.51 ms |
| frame_sample | 590 ms (533 ms - 646 ms) | 0 ns | 590 ms | 0 (0) |  |
| dem_compile | 85.1 ms (75.4 ms - 105 ms) | 4.6 ms | 80.5 ms | 1 (1) | `_sample_chunks` 4.6 ms |
| dem_sample | 2.6 ms (2.11 ms - 3.72 ms) | 0 ns | 2.6 ms | 0 (0) |  |
| decoder_compile | 1.48 s (1.34 s - 1.64 s) | 7.71 ms | 1.47 s | 2 (2) | `_expand_lines` 4.76 ms, `_inverses` 2.91 ms |
| decode | 48.6 ms (44.3 ms - 67.3 ms) | 8.37 ms | 40.3 ms | 2 (2) | `_lift_pass` 4.83 ms, `_fired_rows` 3.42 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.25 s (1.17 s - 1.35 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 240 ms (203 ms - 258 ms) | 0 ns | 240 ms | 0 (0) |  |
| dem | 2.65 s (2.51 s - 2.80 s) | 1.86 s | 789 ms | 1 (0) | `_backward_kernel` 1.96 s |
| frame_compile | 15.46 s (15.11 s - 15.75 s) | 14.76 s | 705 ms | 11 (0) | `_run_kernel` 8.83 s, `_frame_ops` 3.21 s |
| frame_sample | 600 ms (570 ms - 631 ms) | 0 ns | 600 ms | 0 (0) |  |
| dem_compile | 1.96 s (1.79 s - 2.10 s) | 1.88 s | 83.6 ms | 1 (0) | `_sample_chunks` 2.00 s |
| dem_sample | 2.46 ms (2.39 ms - 5.49 ms) | 0 ns | 2.46 ms | 0 (0) |  |
| decoder_compile | 3.12 s (2.90 s - 3.16 s) | 1.26 s | 1.86 s | 2 (0) | `_expand_lines` 1.11 s, `_inverses` 130 ms |
| decode | 1.14 s (1.10 s - 1.23 s) | 1.09 s | 45.5 ms | 2 (0) | `_lift_pass` 803 ms, `_fired_rows` 259 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 255 ms (250 ms - 267 ms) | 0 ns | 255 ms | 0 (0) |  |
| dem | 781 ms (733 ms - 804 ms) | 106 ms | 675 ms | 1 (1) | `_backward_kernel` 106 ms |
| frame_compile | 938 ms (795 ms - 985 ms) | 43.1 ms | 895 ms | 11 (11) | `_run_kernel` 12 ms, `_frame_ops` 7.68 ms |
| frame_sample | 679 ms (595 ms - 763 ms) | 0 ns | 679 ms | 0 (0) |  |
| dem_compile | 104 ms (93.7 ms - 119 ms) | 4.74 ms | 98.8 ms | 1 (1) | `_sample_chunks` 4.35 ms |
| dem_sample | 3.38 ms (2.69 ms - 3.67 ms) | 0 ns | 3.38 ms | 0 (0) |  |
| decoder_compile | 1.75 s (1.60 s - 1.83 s) | 3.08 ms | 1.74 s | 1 (1) | `_inverses` 3.24 ms |
| decode | 64.5 ms (57.8 ms - 67.1 ms) | 7.9 ms | 56.6 ms | 2 (2) | `_lift_pass` 4.56 ms, `_fired_rows` 3.54 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.22 s (1.17 s - 1.29 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 247 ms (220 ms - 277 ms) | 0 ns | 247 ms | 0 (0) |  |
| dem | 2.59 s (2.55 s - 2.61 s) | 1.81 s | 777 ms | 1 (0) | `_backward_kernel` 1.82 s |
| frame_compile | 15.40 s (15.12 s - 15.79 s) | 14.69 s | 701 ms | 11 (0) | `_run_kernel` 8.62 s, `_frame_ops` 2.87 s |
| frame_sample | 718 ms (667 ms - 737 ms) | 0 ns | 718 ms | 0 (0) |  |
| dem_compile | 2.01 s (1.96 s - 2.07 s) | 1.91 s | 98.3 ms | 1 (0) | `_sample_chunks` 1.91 s |
| dem_sample | 3.27 ms (2.92 ms - 3.6 ms) | 0 ns | 3.27 ms | 0 (0) |  |
| decoder_compile | 2.09 s (2.03 s - 2.16 s) | 218 ms | 1.87 s | 1 (0) | `_inverses` 200 ms |
| decode | 1.19 s (1.11 s - 1.21 s) | 1.13 s | 54.1 ms | 2 (0) | `_lift_pass` 899 ms, `_fired_rows` 248 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 3.17 ms (2.9 ms - 3.84 ms) | 0 ns | 3.17 ms | 0 (0) |  |
| dem | 148 ms (130 ms - 185 ms) | 111 ms | 36.9 ms | 1 (1) | `_backward_kernel` 120 ms |
| frame_compile | 57.6 ms (50 ms - 89.5 ms) | 41 ms | 16.7 ms | 11 (11) | `_run_kernel` 12.1 ms, `_frame_ops` 6.47 ms |
| frame_sample | 10.9 ms (9.06 ms - 11.7 ms) | 0 ns | 10.9 ms | 0 (0) |  |
| dem_compile | 8.63 ms (7.13 ms - 10.1 ms) | 4.06 ms | 4.57 ms | 1 (1) | `_sample_chunks` 3.32 ms |
| dem_sample | 83.9 us (75.3 us - 89.4 us) | 0 ns | 83.9 us | 0 (0) |  |
| decoder_compile | 25.6 ms (19.6 ms - 27.2 ms) | 6.67 ms | 19 ms | 2 (2) | `_expand_lines` 3.72 ms, `_inverses` 1.92 ms |
| decode | 10.1 ms (6.77 ms - 12.3 ms) | 8.32 ms | 1.78 ms | 2 (2) | `_lift_pass` 3.66 ms, `_fired_rows` 2.1 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.17 s (1.10 s - 1.26 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 3.08 ms (2.96 ms - 4.88 ms) | 0 ns | 3.08 ms | 0 (0) |  |
| dem | 1.89 s (1.75 s - 2.00 s) | 1.80 s | 86.8 ms | 1 (0) | `_backward_kernel` 1.80 s |
| frame_compile | 14.63 s (14.36 s - 14.85 s) | 14.61 s | 20 ms | 11 (0) | `_run_kernel` 8.77 s, `_frame_ops` 2.86 s |
| frame_sample | 12.5 ms (10.1 ms - 12.7 ms) | 0 ns | 12.5 ms | 0 (0) |  |
| dem_compile | 1.80 s (1.62 s - 2.02 s) | 1.80 s | 6.84 ms | 1 (0) | `_sample_chunks` 1.62 s |
| dem_sample | 111 us (101 us - 171 us) | 0 ns | 111 us | 0 (0) |  |
| decoder_compile | 1.44 s (1.34 s - 1.50 s) | 1.36 s | 80.1 ms | 2 (0) | `_expand_lines` 1.15 s, `_inverses` 115 ms |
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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 3.17 ms (2.04 ms - 3.98 ms) | 0 ns | 3.17 ms | 0 (0) |  |
| dem | 144 ms (121 ms - 161 ms) | 118 ms | 26.1 ms | 1 (1) | `_backward_kernel` 118 ms |
| frame_compile | 70.3 ms (66.3 ms - 74.2 ms) | 42.4 ms | 27.9 ms | 11 (11) | `_run_kernel` 13.1 ms, `_frame_ops` 8 ms |
| frame_sample | 8.21 ms (7.03 ms - 9.16 ms) | 0 ns | 8.21 ms | 0 (0) |  |
| dem_compile | 8.44 ms (7.57 ms - 9.04 ms) | 4.19 ms | 4.25 ms | 1 (1) | `_sample_chunks` 4.28 ms |
| dem_sample | 90.1 us (80.4 us - 94.8 us) | 0 ns | 90.1 us | 0 (0) |  |
| decoder_compile | 21.2 ms (19.5 ms - 24.1 ms) | 2.53 ms | 18.7 ms | 1 (1) | `_inverses` 2.53 ms |
| decode | 7.91 ms (7.15 ms - 8.36 ms) | 6.51 ms | 1.4 ms | 2 (2) | `_lift_pass` 3.99 ms, `_fired_rows` 2.81 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.33 s (1.17 s - 1.72 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 2.25 ms (1.93 ms - 4.33 ms) | 0 ns | 2.25 ms | 0 (0) |  |
| dem | 1.99 s (1.75 s - 2.81 s) | 1.92 s | 74.9 ms | 1 (0) | `_backward_kernel` 1.67 s |
| frame_compile | 15.08 s (14.43 s - 17.36 s) | 15.06 s | 20.5 ms | 11 (0) | `_run_kernel` 10.89 s, `_frame_ops` 3.72 s |
| frame_sample | 14.9 ms (9.65 ms - 15.6 ms) | 0 ns | 14.9 ms | 0 (0) |  |
| dem_compile | 2.45 s (1.96 s - 2.86 s) | 2.45 s | 5.02 ms | 1 (0) | `_sample_chunks` 2.45 s |
| dem_sample | 113 us (90.5 us - 167 us) | 0 ns | 113 us | 0 (0) |  |
| decoder_compile | 305 ms (232 ms - 370 ms) | 282 ms | 23.4 ms | 1 (0) | `_inverses` 282 ms |
| decode | 1.14 s (1.04 s - 1.72 s) | 1.14 s | 1.45 ms | 2 (0) | `_lift_pass` 936 ms, `_fired_rows` 396 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 19.5 ms (16.8 ms - 27.1 ms) | 0 ns | 19.5 ms | 0 (0) |  |
| dem | 212 ms (190 ms - 235 ms) | 111 ms | 101 ms | 1 (1) | `_backward_kernel` 123 ms |
| frame_compile | 268 ms (236 ms - 287 ms) | 47.2 ms | 221 ms | 12 (12) | `_run_kernel` 15.5 ms, `_frame_ops` 8.07 ms |
| frame_sample | 83.1 ms (78.1 ms - 89.7 ms) | 0 ns | 83.1 ms | 0 (0) |  |
| dem_compile | 20.6 ms (20.1 ms - 21.7 ms) | 4.5 ms | 16.1 ms | 1 (1) | `_sample_chunks` 4.65 ms |
| dem_sample | 401 us (361 us - 455 us) | 0 ns | 401 us | 0 (0) |  |
| decoder_compile | 208 ms (200 ms - 228 ms) | 2.95 ms | 205 ms | 1 (1) | `_inverses` 2.95 ms |
| decode | 16.6 ms (13.7 ms - 20 ms) | 7.34 ms | 9.27 ms | 2 (2) | `_lift_pass` 4.49 ms, `_fired_rows` 3.38 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.16 s (1.15 s - 1.18 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 19.5 ms (18.9 ms - 19.6 ms) | 0 ns | 19.5 ms | 0 (0) |  |
| dem | 1.89 s (1.88 s - 1.99 s) | 1.74 s | 156 ms | 1 (0) | `_backward_kernel` 1.74 s |
| frame_compile | 15.17 s (13.91 s - 15.71 s) | 15.06 s | 108 ms | 12 (0) | `_run_kernel` 8.03 s, `_frame_ops` 2.55 s |
| frame_sample | 93.6 ms (86.1 ms - 98.8 ms) | 0 ns | 93.6 ms | 0 (0) |  |
| dem_compile | 1.67 s (1.62 s - 1.71 s) | 1.65 s | 17.4 ms | 1 (0) | `_sample_chunks` 1.69 s |
| dem_sample | 422 us (365 us - 1.25 ms) | 0 ns | 422 us | 0 (0) |  |
| decoder_compile | 685 ms (653 ms - 747 ms) | 224 ms | 461 ms | 1 (0) | `_inverses` 224 ms |
| decode | 1.12 s (901 ms - 1.20 s) | 1.11 s | 10.9 ms | 2 (0) | `_lift_pass` 925 ms, `_fired_rows` 257 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 258 ms (229 ms - 293 ms) | 0 ns | 258 ms | 0 (0) |  |
| dem | 766 ms (611 ms - 837 ms) | 105 ms | 661 ms | 1 (1) | `_backward_kernel` 112 ms |
| frame_compile | 1.00 s (917 ms - 1.03 s) | 47.6 ms | 954 ms | 12 (12) | `_run_kernel` 12 ms, `_frame_ops` 7.72 ms |
| frame_sample | 713 ms (600 ms - 737 ms) | 0 ns | 713 ms | 0 (0) |  |
| dem_compile | 100 ms (97.5 ms - 106 ms) | 4.96 ms | 95.5 ms | 1 (1) | `_sample_chunks` 4.53 ms |
| dem_sample | 3.25 ms (3.11 ms - 4.38 ms) | 0 ns | 3.25 ms | 0 (0) |  |
| decoder_compile | 1.80 s (1.69 s - 1.84 s) | 3.15 ms | 1.79 s | 1 (1) | `_inverses` 2.94 ms |
| decode | 114 ms (103 ms - 130 ms) | 8.09 ms | 106 ms | 2 (2) | `_lift_pass` 4.23 ms, `_fired_rows` 3.31 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.19 s (1.15 s - 1.30 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 231 ms (221 ms - 302 ms) | 0 ns | 231 ms | 0 (0) |  |
| dem | 2.46 s (2.33 s - 2.63 s) | 1.72 s | 740 ms | 1 (0) | `_backward_kernel` 1.67 s |
| frame_compile | 15.24 s (15.02 s - 15.78 s) | 14.45 s | 792 ms | 12 (0) | `_run_kernel` 8.24 s, `_frame_ops` 2.77 s |
| frame_sample | 993 ms (989 ms - 1.05 s) | 0 ns | 993 ms | 0 (0) |  |
| dem_compile | 1.99 s (1.86 s - 2.04 s) | 1.88 s | 110 ms | 1 (0) | `_sample_chunks` 1.94 s |
| dem_sample | 2.68 ms (2.62 ms - 3.09 ms) | 0 ns | 2.68 ms | 0 (0) |  |
| decoder_compile | 2.12 s (2.07 s - 2.24 s) | 219 ms | 1.90 s | 1 (0) | `_inverses` 219 ms |
| decode | 1.20 s (1.15 s - 1.42 s) | 1.09 s | 111 ms | 2 (0) | `_lift_pass` 972 ms, `_fired_rows` 307 ms |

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

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 2.21 ms (2.08 ms - 3.54 ms) | 0 ns | 2.21 ms | 0 (0) |  |
| dem | 133 ms (116 ms - 173 ms) | 106 ms | 27.4 ms | 1 (1) | `_backward_kernel` 119 ms |
| frame_compile | 83.1 ms (62.5 ms - 100 ms) | 53.6 ms | 29.5 ms | 12 (12) | `_run_kernel` 15.3 ms, `_frame_ops` 8.02 ms |
| frame_sample | 11.8 ms (7.95 ms - 12.8 ms) | 0 ns | 11.8 ms | 0 (0) |  |
| dem_compile | 10.6 ms (8.38 ms - 12 ms) | 5.14 ms | 5.49 ms | 1 (1) | `_sample_chunks` 5.14 ms |
| dem_sample | 81.3 us (73.5 us - 106 us) | 0 ns | 81.3 us | 0 (0) |  |
| decoder_compile | 23.9 ms (19.7 ms - 32.6 ms) | 3.36 ms | 20.5 ms | 1 (1) | `_inverses` 2.26 ms |
| decode | 8.04 ms (7.84 ms - 11.6 ms) | 6.69 ms | 1.35 ms | 2 (2) | `_lift_pass` 4.07 ms, `_fired_rows` 2.61 ms |

First calls in 5 fresh processes, empty numba cache. `import sdim`: 1.21 s (1.11 s - 1.28 s).

| step | first call | numba compile or load | rest | kernels (from cache) | largest |
|---|---|---|---|---|---|
| build | 2.13 ms (2.03 ms - 2.47 ms) | 0 ns | 2.13 ms | 0 (0) |  |
| dem | 1.93 s (1.73 s - 2.01 s) | 1.86 s | 70.4 ms | 1 (0) | `_backward_kernel` 1.65 s |
| frame_compile | 14.47 s (13.63 s - 15.89 s) | 14.45 s | 20.5 ms | 12 (0) | `_run_kernel` 9.17 s, `_frame_ops` 3.35 s |
| frame_sample | 11.4 ms (9.55 ms - 16.6 ms) | 0 ns | 11.4 ms | 0 (0) |  |
| dem_compile | 1.88 s (1.77 s - 2.03 s) | 1.88 s | 4.71 ms | 1 (0) | `_sample_chunks` 1.93 s |
| dem_sample | 104 us (96.7 us - 162 us) | 0 ns | 104 us | 0 (0) |  |
| decoder_compile | 238 ms (222 ms - 272 ms) | 217 ms | 20.3 ms | 1 (0) | `_inverses` 244 ms |
| decode | 1.17 s (1.07 s - 1.24 s) | 1.17 s | 1.76 ms | 2 (0) | `_lift_pass` 869 ms, `_fired_rows` 302 ms |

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
