# WP4. Fired mechanisms, rare-event sampling, post-selection

Lead: model A. Read `plans/README.md` first.
Sources: xtim `XdemSampler.sample(fired=True)`, `docs/xdem.md` section 3.1 (law of a line set),
`docs/xtim_forced_faults.md`.

## Task 4.1 Fired output (model B), after WP2 task 2.4 is merged
`CompiledDemSampler.sample(shots, return_fired=True)` also returns a CSR
`(offsets, mechanism_index, coefficients)`: for each shot the mechanisms that fired, and for each
its drawn coefficients (or the chosen alternative for a table mechanism). The default path and its
random stream do not change. Tests: replaying the fired list reproduces the shot's detectors and
observables exactly.

## Task 4.2 Fault-count sampling (model B), can start now on a pure-Python reference
- `dem.fault_count_distribution(kmax)`: P(K = k) for k <= kmax and the tail P(K > kmax), exact, by the
  elementary-symmetric-polynomial recursion on the odds pi_i / (1 - pi_i). Mechanisms with pi = 1
  always fire and are handled apart.
- `sampler.sample_with_fault_count(k, shots)`: exactly k mechanisms fire, drawn from the exact
  conditional law. For small k: draw k mechanisms independently with weights pi_i / (1 - pi_i) by
  alias table and reject the draw if two coincide; the accepted sets have probability proportional
  to the product of the weights. Then draw coefficients as usual. For large k see the scaling
  section below.
- An estimator: LER = sum_k P(K = k) f_k with f_0 = 0, plus the tail bound.
Tests: the conditional sampler against brute force on a 10-mechanism model; stratified against
direct estimates where both are feasible.

## Task 4.3 shepherd integration (model A), after 4.1 and 4.2
A `fault_count` collection strategy in `collect.py` with per-k statistics in the results file, a
genie decoder for testing decoders, and a debug helper that lists the fired mechanisms and their
`source` for a failed shot.

## Task 4.4 Post-selection in the sampler (model A), after 4.1
`sample(shots, postselect=mask)` returns the kept shots and the number discarded. shepherd's
`run_batch` uses it.

## Task 4.5 Sparse detector output and streaming (model B), after 4.1

The dense sampler output is the cost at large distance: 494 us and 1 MB per shot at L = 51, with 4%
of the entries non-zero (`plans/prototypes/scale_L.py`).

Do:
- `CompiledDemSampler.sample_sparse(shots)` returns a CSR `(offsets, detector_index, value)` for the
  non-zero detectors of each shot, plus the observables. The kernel accumulates each shot in a
  scratch row with a touch list and epoch stamps, so the per-shot cost follows the fired mechanisms
  and no dense row is written. Same random stream as `sample`, so the two agree shot for shot.
- An iterator form of `sample` and `sample_sparse` with `chunk_size=`.
- shepherd's worker uses the sparse path when the decoder accepts sparse syndromes (union-find from
  work package 3 task 3.1 does).
Tests: `sample_sparse` equals the non-zeros of `sample` for the same seed, at d = 3 and d = 1000003.
Target: at L = 31, at least 10x faster than dense int64 output, and memory that follows the
non-zero count.
Revised 2026-12-10: the 10x speed target was set before the random stream was frozen. Output
that keeps the frozen stream is capped near 3x over int64, because the draws dominate. Measured
on the branch: 2.4x over int64 at L = 31, 4.0x at L = 41, memory down 21x (11.3 kB/shot against
238 kB), time following the fired count. These numbers are accepted. Dense uint8 stays the
faster choice for speed alone, and the docs say so. A faster draw with its own stream is not
planned.

## Scaling requirements for this work package (added 2026-12-08)

Read "Scaling requirement" in `plans/README.md`. For this work package it means:

- Task 4.2 at large distance. The mean fault count grows with the circuit: about 5,700 at L = 51.
  So `fault_count_distribution` takes a window `(kmin, kmax)`, not only a cap, and returns both
  tails. Group the mechanisms of exactly equal probability: each group is a binomial, and the groups
  are convolved. That costs groups times window, not mechanisms times window. Do not use the
  sampler's own bins for this. A sampler bin mixes probabilities within a factor 9/8, so its count
  is not binomial. A circuit DEM has few distinct probabilities. A model read from a file can have
  one group per mechanism, which stays exact and is only slower. The docstring says so.
- The reject-on-duplicate sampler dies at large k. With k draws among n mechanisms the acceptance
  is about exp(-k**2 / (2 n)), which is exp(-16) at L = 51. Keep it for small k, where it is
  simplest. For large k draw, group by group, how many mechanisms of the group fire, from the
  exact conditional law given by the convolution table, then choose that many in the group
  uniformly without replacement (Floyd's algorithm). Both branches sample the same law. Test them against
  each other and against brute force.
- Task 4.1: the fired list is CSR and its size follows the fired count. Nothing in it costs q.
- Task 4.4: post-selection reads the touched detectors of the sparse form when it is available, and
  stops a shot at the first violated detector.
- Tests at d = 65537, 1000003 and 2147483629 for 4.1, 4.2 and 4.5.
