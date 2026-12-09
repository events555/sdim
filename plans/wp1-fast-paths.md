# WP1. Fast paths

Lead: model A. Read `plans/README.md` first.

## Task 1.1 Array output from the frame simulator (model A)

Problem: `Program._combine_frame_run` (`sdim/program.py`, near line 2004) builds one
`MeasurementResult` per measurement per shot. On the baseline circuit that is 13.5 million objects
for 20,000 shots and 98% of the 5.4 s run. `_run_frame` plus `_evaluate_detectors` take under 0.2 s.

Do:
- Add `Program.sample_detectors(shots, ...)` returning `(detectors, observables)` as arrays of shape
  `(shots, n)`, the layout of `DetectorErrorModel.sample`. It runs the reference tableau shot and
  `_run_frame`, and never calls `_combine_frame_run`.
- Add `Program.sample_measurements(shots)` returning the measurement records as one array (closes the
  `TODO.md` item "Write MeasurementResults as a NumPy array"). Document the record order.
- Leave `simulate` and its return values exactly as they are.
- Both methods take `chunk_size=` and have an iterator form, so memory follows the chunk and not
  the shot count. Both take the `dtype=` rule of task 1.2.

Tests: both new methods agree value for value with what `simulate(raw_detector_output=True)` returns
for the same program, including a program with RESET and M_X. Target: at least 15x on
`plans/prototypes/bench_frame.py`.

## Task 1.2 Narrow output dtype for the DEM sampler (model A)

`_sample_chunks` (`sdim/dem.py`, near line 3449) already works on uint8 arrays unchanged and gives the
same values (`plans/prototypes/bench_dtype.py`).

Do:
- Add `dtype=` to `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler`. Default
  stays int64. Reject a dtype that cannot hold d - 1. `dtype="auto"` picks the narrowest of uint8,
  uint16, uint32 that holds d - 1, for every prime d below 2**31.
- In shepherd, `worker.py` asks for the narrowest dtype for the task's dimension. Check each decoder
  still gets int64 where it needs it.

Tests: for a fixed seed every dtype returns the same values as int64. Target: at least 2x.

## Task 1.3 Benchmark script (model A)

Add `benchmarks/bench_sampling.py` and `benchmarks/README.md`. It prints DEM build time, DEM sampler,
frame simulator and decoder throughput for a few (q, L). Later work packages add rows to it.

It has two sweeps, each with a fitted exponent in the output: distance L = 5, 7, 11, 15, 21, 31 at
q = 3, and q = 3, 5, 17, 257, 65537, 1000003, 2147483629 at L = 5. A `--quick` flag keeps the run
under a minute. A stage that refuses or runs out of time prints that, and the sweep goes on.

## Task 1.4 Reference shot at large distance (model A)

`Program.simulate` runs one tableau reference shot. It costs about L**6.5: 0.6 s at L = 15 and 5.2 s
at L = 21 (`plans/prototypes/scale_sim.py`), so it would take about half an hour at L = 51, while
`DetectorErrorModel.from_circuit` builds the same circuit's DEM in 7 s. Profile it. Find the
contained change that brings it close to the gate count times the qudit count, for example row
updates restricted to the rows that hold the measured qudit, or packed residues for small d. The
measurement record must stay value for value identical for a fixed seed. Target: at least 10x at
L = 21 and a lower exponent. If no contained change exists, report the profile and stop.

## Task 1.5 Circuit construction at large distance (model B)

Building the L = 51 surface code memory circuit takes 272 s, and its DEM 7 s
(`plans/prototypes/prof_circ.py`). The time goes to dense linear algebra over GF(q) in
`shepherd/src/shepherd/gf_q.py` (`quotient_basis`, called from `CSS.logical_matrices` in
`codes/css.py`, cubic in the qudit count), to `CSS.__init__`, and to per-gate overhead in
`sdim/circuit.py` (`add_gate`, `__post_init__`, `gatedata.get_gate_name`).

Do:
- Logical operators and the checks of `CSS.__init__` through sparse elimination, or through the
  product structure for hypergraph product codes. The matrices returned stay the same.
- A bulk path for adding many gates of one kind to a `Circuit`, used by `LogicalErrorRate.build` and
  `NoiseModel.apply`. The circuit produced is identical, operation for operation.
Target: the L = 51 circuit in under 20 s, and time linear in the gate count from L = 21 to L = 51.

## Task 1.6 Check coefficients without O(q) gates (model B), after 1.5

Found by task 1.5. `LogicalErrorRate.build` (`shepherd/src/shepherd/benchmarking/ler.py`, near line
145) emits |s| SUM or SUM_INV gates for a check coefficient whose signed representative is s. A code
with coefficients far from 0 mod q gives a circuit with O(q) gates. The surface, repetition and
LaCross families use only 1 and -1, so today's studies do not hit it.

Do:
- An option `coefficient_layout="repeat" | "multiply"` on the experiment. `"repeat"` is the default
  and is today's layout, so every existing circuit stays identical, operation for operation.
- `"multiply"` uses one SUM between a `MUL` by the coefficient and a `MUL` by its inverse on the
  data qudit (sdim has the `MUL` gate). The gate count does not depend on q. Check the direction
  and the inverse against the tableau: the detectors stay deterministic and the logical observable
  is unchanged without noise, for random coefficients at q = 5, 7, 65537 and 1000003.
- `"repeat"` refuses with a named `ValueError` when a coefficient would need more than a stated
  number of gates, and the message names `coefficient_layout="multiply"`.
- Say in the docs that the two layouts are different circuits under circuit-level noise: the
  multiply layout has one two-qudit gate per coefficient, and noise on its `MUL` gates follows the
  noise model's single-qudit rule.
