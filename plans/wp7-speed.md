# WP7: speed against stim, xtim and QuickQudits (added 2026-12-11, user)

Starts after task 5.10 is merged into `test`, before the PR to `main`. Source of the gaps:
`benchmarks/COMPARISON.md` on `test`. Notation: d is the qudit dimension (shepherd's q), L the
code distance.

Rules, in addition to plans/README.md:
- Scaling requirement holds: no cost in d anywhere, near-linear in circuit size.
- Existing seeded outputs, DEM text, decoder predictions and shepherd ids stay byte-identical,
  proven with fingerprints at d = 2, 3, 5, 7, 65537, 1000003, 2147483629. A new fast path is
  chosen automatically only where it gives the same bytes; otherwise it is opt-in.
- Every claim is a measurement against `benchmarks/compare` with the WP6 fairness rules, single
  thread, median of at least 5 runs with spread.
- The report states plainly where stim, xtim or QuickQudits stay faster.
- Lead at high. One active task session at a time. Every task gets a fresh review.

## 7.1 Profile (medium)
Profile every step where sdim loses (circuit build, frame compile, frame sample, DEM build, DEM
compile, decoder compile, decode) at d = 2 and d = 3, L = 5, 11, 21. Split each into Python
setup, numba compile, and kernel time. Write the split to benchmarks/PROFILE.md. No code change.
The lead orders 7.2 to 7.5 by the measured payoff.

## 7.2 Circuit construction (high)
Remove per-gate Python overhead in circuit building (a batch append, or a faster add_gate path)
so sdim builds circuits faster than QuickQudits at every d and L of the WP6 sweep. Output
identical.

## 7.3 Compile and set-up (high)
Cut set-up in the frame sampler compile, DEM compile and decoder compile: numba cache=True or
ahead-of-time compilation where it is safe, and moving Python set-up loops into numba. Report
first call and warm call separately. Target: within a small factor of stim at d = 2.

## 7.4 Batch decoding (medium)
At d = 2, shepherd's pymatching path calls decode_batch on the whole batch instead of once per
shot, and lifts in bulk at every d where the decoder allows it. Predictions identical.

## 7.5 Packed sampling (xhigh, review xhigh)
A frame sampler path that packs shots into machine words: 64 shots per uint64 with XOR at d = 2,
and bit-sliced residues for small odd d (for example 2 bit planes at d = 3), chosen only where it
pays and only where it gives the same bytes as the existing sampler or is opt-in with its own
fingerprint. Large d keeps the current path. Measure against stim (packed and unpacked output)
and xtim at d = 2, and against the current path at d = 3, 5, 7.

## 7.6 Rerun the comparison (medium)
Rerun benchmarks/compare in full with --quiet-machine and update COMPARISON.md, keeping its
format and honesty rules.
