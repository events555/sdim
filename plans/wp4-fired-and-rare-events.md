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
  conditional law. Draw k mechanisms independently with weights pi_i / (1 - pi_i) by alias table and
  reject the draw if two coincide; the accepted sets have probability proportional to the product
  of the weights. Then draw coefficients as usual.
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
