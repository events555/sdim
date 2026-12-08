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

Tests: both new methods agree value for value with what `simulate(raw_detector_output=True)` returns
for the same program, including a program with RESET and M_X. Target: at least 15x on
`plans/prototypes/bench_frame.py`.

## Task 1.2 Narrow output dtype for the DEM sampler (model A)

`_sample_chunks` (`sdim/dem.py`, near line 3449) already works on uint8 arrays unchanged and gives the
same values (`plans/prototypes/bench_dtype.py`).

Do:
- Add `dtype=` to `DetectorErrorModel.sample`, `compile_sampler` and `CompiledDemSampler`. Default
  stays int64. Reject a dtype that cannot hold d - 1.
- In shepherd, `worker.py` asks for the narrowest dtype for the task's dimension. Check each decoder
  still gets int64 where it needs it.

Tests: for a fixed seed every dtype returns the same values as int64. Target: at least 2x.

## Task 1.3 Benchmark script (model A)

Add `benchmarks/bench_sampling.py` and `benchmarks/README.md`. It prints DEM build time, DEM sampler,
frame simulator and decoder throughput for a few (q, L). Later work packages add rows to it.
