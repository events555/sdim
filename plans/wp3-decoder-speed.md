# WP3. Decoder speed

Lead: model A. Read `plans/README.md` first. Decoding, not sampling, limits a shepherd study
(900 and 12,700 shots/s against 2,000,000 sampled).

## Task 3.1 Union-find in numba (model B)

`shepherd/src/shepherd/decoders/union_find.py`. `decode_correction` (near line 148) builds dicts and
sets per shot and calls `gf_q.solve` after every growth step.

Do:
- Keep the Python decoder as the reference implementation.
- Add a numba kernel over flat arrays: CSR detector-to-edges and edge-to-(detectors, coefficients),
  an array union-find with epoch-stamped scratch buffers so no shot allocates, cluster validity and
  the final solve by Gaussian elimination mod q in preallocated buffers, and the same
  `min_weight_solution` rule with the same tie-breaking.
- `decode_shots` runs the kernel over the whole batch. Bump `version`.

Tests: identical predictions to the reference on 100,000 random syndromes for each of a repetition
code, a surface code and a LaCross code at q = 2, 3, 5, including syndromes with invalid clusters.
Target: at least 20x. Report the measured number whatever it is.

## Task 3.2 Matching lift (model A)

`pymatching_binarized_qudit_syndromes.py` and `pymatching_keppens.py` loop over shots in Python and
peel in `_lift`. Port `_lift` to numba, keep predictions identical, and measure. If PyMatching's
per-shot call dominates after that, say so in the report and stop.

## Task 3.3 Benchmarks (model A)

Add decoder rows to `benchmarks/bench_sampling.py` (from WP1 task 1.3).
