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
- No loop over q anywhere. The greedy branch of `min_weight_solution` scans `for a in range(1, q)`
  today. Only the values a = -x_i / k_i for i in the support of k can lower the weight, so scan
  those in increasing order. That returns the same vector. Make this change in the Python reference
  first, prove it equal to the old loop on random inputs at q = 3, 5, 7, 17, and then the reference
  is a usable oracle at large q.
- The kernel's native input is sparse: per shot, the list of non-zero detectors and their values. The
  dense entry point converts. Per-shot work follows the number of defects, not the detector count.
- `decode_shots` runs the kernel over the whole batch. Bump `version`.

Tests: identical predictions to the reference on 100,000 random syndromes for each of a repetition
code, a surface code and a LaCross code at q = 2, 3, 5, including syndromes with invalid clusters.
Identical predictions on 2,000 syndromes at q = 257 and q = 1000003 with the edges of task 3.4 (or a
hand-built edge list until 3.4 lands). A distance sweep to L = 21 with the fitted exponent.
Target: at least 20x. Report the measured number whatever it is.

## Task 3.2 Matching lift (model A)

`pymatching_binarized_qudit_syndromes.py` (decoder name `pymatching`) loops over shots in Python and
peels in `_lift`. Port `_lift` and that loop to numba, keep predictions identical, and measure. If
PyMatching's per-shot call dominates after that, say so in the report and stop.
`pymatching_keppens.py` has no `_lift` and decodes a batch in one call. It loops per shot only in
the fallback after PyMatching raises. Measure both paths, and change it only if predictions stay
identical and the gain is measured.

## Task 3.3 Benchmarks (model A)

Add decoder rows to `benchmarks/bench_sampling.py` (from WP1 task 1.3).

## Task 3.4 Decoder input that does not cost q (model B)

Every decoder starts from `dem.to_lines()`. A rank r subgroup mechanism has (q**r - 1)/(q - 1) lines,
so a circuit-level surface code DEM (about half of its mechanisms have rank 2) fails with a
MemoryError at q = 65537 and is refused at q = 1000003 (`plans/prototypes/scale_q.py`). No decoder
runs at large q today.

Do:
- `DetectorErrorModel.to_generator_lines()` in `sdim/dem.py`: for each subgroup mechanism, a reduced
  basis of its subgroup with small supports (prefer vectors that touch at most two detectors when
  the subgroup has them), one line per basis vector, and a first-order probability per line. Derive
  the probability rule and write it in the docstring. The result is marked approximate. Its size
  does not depend on q.
- A decoder option `edges="lines" | "generators" | "auto"` on union-find and `pymatching`. `"auto"`
  keeps `"lines"`, and with it today's predictions, while the line count is under a cap, and uses
  `"generators"` above it. The choice is recorded in the results.
- For union-find, generators lose nothing in cluster validity: every line of a subgroup is a
  combination of its basis over GF(q). Say in the docs what changes in growth and in the solution
  chosen.
Tests: at q = 3, 5, 7, 17 the logical error rates with `"generators"` and with `"lines"` on a surface
code, both in the report. Compile and decode at q = 65537, 1000003 and 2147483629 in seconds.

## Task 3.5 Clusters that span the model (model B), after 3.1

Found by task 3.1. Cluster validity and the final solve use a dense elimination over the detectors
and the grown edges of one cluster. Below threshold clusters are small and the cost is near linear.
A cluster that spans the model needs up to detectors x edges cells, 5.8 GB at L = 21, and cubic
time. The Python reference does the same. Threshold studies sample above threshold on purpose, so
large distances reach this.

Task 3.1 merges with a budget `max_cluster_cells` (default about 1 GiB of cells) and a named
`ValueError` above it that names the parameter. Inside the budget the predictions stay identical to
the reference. This task replaces that error:
- A sparse elimination mod q for a cluster above the budget, with memory that follows the cluster's
  non-zeros plus fill-in, and a stated cost. Above the budget the reference cannot run, so the
  solution chosen may differ from the dense rule. Say so in the docs and record in the results how
  many shots took the sparse path.
- Inside the budget nothing changes.
Tests: on clusters small enough for both paths, the sparse path returns a valid correction (it
reproduces the syndrome) and the same observable prediction as the dense path in at least the
cases where the kernel is trivial. At L = 21 and p = 0.02 and 0.05 a batch decodes within the
machine's memory. Report peak memory and time against L at fixed p above threshold.

## Scaling requirements for this work package (added 2026-12-08)

Read "Scaling requirement" in `plans/README.md`. For this work package it means:

- Task 3.1 has no loop over q and no table indexed by a residue (see the items added to it).
- Task 3.2: `_lift` in numba with `pow`-style inverses and no residue loops. `pymatching_keppens`
  has one node per (detector, value), which is O(q) by design. It refuses above a node cap with a
  named `ValueError` that points to `pymatching` and union-find. Say so in its docstring.
- Task 3.3: decoder rows in both sweeps of the benchmark script (distance and q).
- `shepherd/src/shepherd/gf_q.py` is dense. Work package 1 task 1.5 owns the code-construction
  side. Decoders call it only on clusters, which stay small.
