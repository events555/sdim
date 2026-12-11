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
- `profile_reference.py stim` runs the stim adapter's own steps on this machine for the
  factors in the ranked list. Factors quoted "in COMPARISON.md" are from that file's machine.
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

| d | median | min - max | calls with a full collection | full collection | gc disabled |
|---|---|---|---|---|---|
| 9 | 14.5 ms | 13.0 ms - 162 ms | 4 of 15 | 134 ms | 11.5 ms |
| 13 | 174 ms | 37.7 ms - 193 ms | 9 of 15 | 142 ms | 28.3 ms |
| 15 | 212 ms | 60.4 ms - 224 ms | 13 of 15 | 149 ms | 49.1 ms |
| 21 | 384 ms | 292 ms - 636 ms | 15 of 15 | 283 ms | 78.4 ms |

Python 3.13 raises the young-generation threshold from 700 to 2000, so fewer calls pay
(4 of 15 at d = 13), but at d = 21 the warm median is still 354 ms against 68 ms with the
collector off. `gc.freeze()` after the import halves the d = 21 time (384 ms to 187 ms under
3.12). The rest is the circuit's own objects.

### dem

`DetectorErrorModel.from_circuit` is 96% Python. The kernel (`_backward_kernel`) is 4%. The
largest parts are the `eval` of one detector expression per detector (17%; the same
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
| 5 | 120 | small (the fit gives 29 ms; the d = 5 batch is a million shots) | 1.29 us | 10.7 ns |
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
| 2 | frame_sample | Keep the reference shot and the frame IR on the `Program` between `sample_detectors` calls | 785 ms per call, about 190 us per shot at the 4096-shot batch (83 ms per call at d = 11) | 7.1 -> about 3 (COMPARISON.md 238 us against 33.6 us) | compile and set-up |
| 3 | frame_sample | Packed shots: bit-sliced frames with XOR over machine words at q = 2, bit planes at small odd q | about 110 us per shot at d = 21, 12 us at d = 11, 1 us at d = 5 | 3.2 to 4 -> about 1 against stim; not enough against xtim | packed sampling |
| 4 | frame_compile | Build the frame IR and detector programs in numba or C++, without `eval` per detector | about 0.6 s of 0.77 s | 930 -> about 180; the reference-shot kernel (144 ms) remains | compile and set-up |
| 5 | frame_compile | A faster reference shot (native, or the frame simulator without the tableau for circuits that start in a basis state) | about 0.14 s | needed with rank 4 to come near stim's 0.8 ms | compile and set-up, native |
| 6 | build | No per-target Python objects (batch append into arrays), so the full collection has nothing to walk; `gc.freeze()` after import as a stop-gap | 250 to 290 ms (gc) at d = 21, 145 ms at d = 13 under Python 3.12 | 12 -> about 2.3 | circuit construction |
| 7 | build | Batch append with array storage on top of rank 6 | the remaining 40 to 50 ms of Python per-op work at d = 21 | 2.3 -> below 1 | circuit construction |
| 8 | decode | `decode_batch` on the whole batch at q = 2, and a bulk lift at q > 2 | about 150 us per shot at d = 21, 2.8 us at d = 5 | 3.2 to 8.9 -> about 1 (same PyMatching) | batch decoding |
| 9 | first call, all steps | Import cirq, sympy and matplotlib lazily | about 1.2 s per process | sdim's import 1.5 s against stim's 7 ms | first-call cost |
| 10 | first call, all steps | Ahead-of-time compiled kernels, or native kernels (no numba compile or cache load) | about 21 s in a process with an empty cache, 0.17 s with a filled one | dem first call 97 ms -> about 0, frame_compile first call minus 43 ms | first-call cost |
| 11 | dem_compile | Flatten the mechanisms from arrays (or in numba), not from per-mechanism dicts | about 90 ms of 97 ms | 4.5 -> below 1 | compile and set-up |
| 12 | dem | The set-up of `from_circuit` in numba, with the detector parse shared with frame_compile | about 0.4 s at d = 21, 5 ms at d = 5 | 1.9 at d = 5 -> below 1 | compile and set-up |
| 13 | dem_sample | The same packing for the DEM sampler | about 130 ns of 148 ns per shot at d = 5 (biased), 1.4 us of 1.6 us at d = 11, from xtim's times | already wins against stim; 7.8 to 16 -> about 1 against xtim | packed sampling |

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
