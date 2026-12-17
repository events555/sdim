## sdim against QuickQudits at prime d

Run 2026-12-17T07:24:28 to 2026-12-17T08:00:40: Intel(R) Xeon(R) Processor, 4 cores, 16087 MB, Python 3.13.18; load average 0.0/0.0/0.0 at the start and 1.0/1.0/0.9 at the end; 1 thread(s) per tool; timeout 600.0 s per cell. Code (sdim and this harness) from commit 32e5c9ef27fc with uncommitted changes. Timings provisional: measured on a shared machine, to be re-run.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1, quickqudits_commit 20094b0bb533
- sdim: numba 0.68.1, numpy 2.5.3, pymatching 2.4.0, sdim 2.0.0, sdim_commit 32e5c9e

**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm adapter process, not a fresh interpreter. Reused inputs are shown separately below.

Modelling differences, all forced by what QuickQudits 1.0.1 supports:

- Both tools run the `fresh_ancillas=True` circuits: every round has its own ancillas, every qudit starts
  in |0> with an R right before its first use and is never touched after its measurement. QuickQudits
  has no reset, so its circuit leaves out R (the qudit is in |0> there) and keeps the noise after it.
  sdim runs the circuit with its RESETs (each one a measurement and a correction in its tableau and
  frame sampler), except in `tableau_run`, where both run the same gate list without R; the last column
  of the tableau table below is sdim's one run with the R ops kept.
- QuickQudits' samplers measure every qudit once, at the end (an M gate is a placeholder they skip).
  Since no qudit is used after its M, this gives the same distribution; record k is the final value of
  qudit `record_qudit[k]`.
- Noise "dep" (DEP2 after two-qudit gates) has no QuickQudits equivalent, so both tools run "dep1"
  (DEP1 on each qudit of a two-qudit gate instead) and "biased" (PAULI1). DEP1(p) is QuickQudits'
  scalar `add_noise_channel(q, p)` (1 - p for the identity, p / (d^2 - 1) for each other Weyl
  operator), XERR and PAULI1 are (d, d) tables of the probability of X^a Z^b.
- QuickQudits stores every noise channel as a dense table of d^2 probabilities and samples it with
  `rng.choice(d * d, p=table)` at every noise location of every sampling call, so noisy circuits at
  q >= 65537 need tens of GB or more: those cells are "memory", decided before trying (the reason gives
  the estimate). Without noise QuickQudits runs at every prime d up to 2147483629.
- QuickQudits has no detectors: its detector values are computed from its records by
  `circuits.detector_values` (NumPy), which is inside the timed `frame_sample` and `frame_compile` calls.
  `measure_sample` is its sampler alone. It has no detector error model, so the DEM steps are sdim only.
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference,
  and returns int64 (shots, qudits) arrays; shots per call are capped so that a call stays within about
  40% of the memory limit. sdim's frame sampler must preserve reference-shot semantics, but repeated
  calls on an unchanged program can replay the random draws and defer the tableau work. The per-shot
  timings spread each tool's actual per-call work over its batch.
- The QuickQudits circuit is built with its public API, creating each distinct noise model once with
  `add_noise_channel` and appending the same NoiseChannel gate elsewhere with `QuantumCircuit.append`;
  `add_noise_channel` at every location would rebuild and hash a d^2 table each time. The build step
  checks the translation op by op (gate, qudits, dagger flag, stored noise table) and checks the gate
  conventions on a small circuit at the job's d on QuickQudits' Python engine (the one its Pauli frame
  sampler uses); `tableau_run` checks them on its Numba engine after its timing.
- QuickQudits' `tableau_run` is `Tableau(n, d)`, `apply_circuit` (its Numba engine) and
  `measure_all`; sdim's is `Program(circuit).simulate(shots=1)` (its compiled tableau runner). Both
  include building the tableau.


### Correctness: noisy statistics

Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the same circuits, for detectors and the observable (`stats_frame`) and for the measurement records (`stats_measure`, record k is the k-th M of the circuit on both sides): every column's non-zero rate, every pair's joint non-zero rate, for 2 < d <= 16 every non-zero value of every column, and for d > 2 the joint values: the rate of D_i + c D_j != 0 (mod d) for every pair that is non-zero together on either side, with every c in 1..d-1 at d <= 16 and c = 1, -1, 2 at larger d. Columns and pairs that are zero on both sides are not tested. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of two rates at the median rate of the tested columns, and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that median that its own test detects with probability about 97.5% (a rate further from 1/2 has a smaller standard error).

| circuit | statistics | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution | detectable |
|---|---|---|---|---|---|---|---|---|---|---|
| repetition L=3 d=3 dep1 p=0.01 | detectors | agree | 135 | 3.19 | 4.48 | 0.71 | 300,000 | 0.0741 | 6.8e-04 | 4.4e-03 |
| repetition L=3 d=3 dep1 p=0.01 | measurements | agree | 135 | 1.95 | 4.48 | 0.50 | 300,000 | 0.0825 | 7.1e-04 | 4.6e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | detectors | agree | 135 | 3.44 | 4.48 | 2.61 | 300,000 | 0.0439 | 5.3e-04 | 3.4e-03 |
| repetition L=3 d=3 biased(10) p=0.01 | measurements | agree | 135 | 3.19 | 4.48 | 1.86 | 300,000 | 0.0433 | 5.3e-04 | 3.4e-03 |
| rotated L=3 d=3 dep1 p=0.01 | detectors | agree | 975 | 3.44 | 4.89 | 0.85 | 300,000 | 0.1487 | 9.2e-04 | 6.3e-03 |
| rotated L=3 d=3 dep1 p=0.01 | measurements | agree | 1,683 | 3.24 | 4.99 | 1.09 | 300,000 | 0.6662 | 1.2e-03 | 8.5e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.73 | 4.89 | 1.14 | 300,000 | 0.0679 | 6.5e-04 | 4.4e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 1,683 | 3.52 | 4.99 | 0.96 | 300,000 | 0.6660 | 1.2e-03 | 8.5e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | detectors | agree | 2,109 | 2.68 | 5.04 | 0.65 | 300,000 | 0.1722 | 9.7e-04 | 6.8e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | measurements | agree | 3,675 | 4.04 | 5.14 | 1.02 | 300,000 | 0.6662 | 1.2e-03 | 8.6e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 2,109 | 2.88 | 5.04 | 0.85 | 300,000 | 0.0662 | 6.4e-04 | 4.5e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 3,675 | 3.46 | 5.14 | 1.15 | 300,000 | 0.6659 | 1.2e-03 | 8.6e-03 |
| repetition L=3 d=5 dep1 p=0.01 | detectors | agree | 225 | 2.63 | 4.59 | 1.19 | 100,000 | 0.0787 | 1.2e-03 | 7.9e-03 |
| repetition L=3 d=5 dep1 p=0.01 | measurements | agree | 225 | 2.16 | 4.59 | 0.64 | 100,000 | 0.0904 | 1.3e-03 | 8.4e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | detectors | agree | 225 | 2.90 | 4.59 | 1.43 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | measurements | agree | 225 | 2.86 | 4.59 | 1.17 | 100,000 | 0.0437 | 9.1e-04 | 6.0e-03 |
| rotated L=3 d=5 dep1 p=0.01 | detectors | agree | 1,625 | 3.08 | 4.99 | 0.70 | 100,000 | 0.1640 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=5 dep1 p=0.01 | measurements | agree | 2,805 | 3.34 | 5.09 | 1.02 | 100,000 | 0.7993 | 1.8e-03 | 1.3e-02 |
| rotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 1,625 | 3.87 | 4.99 | 0.94 | 100,000 | 0.0680 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 2,805 | 3.11 | 5.09 | 0.95 | 100,000 | 0.7997 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | detectors | agree | 3,515 | 3.57 | 5.13 | 0.83 | 100,000 | 0.1895 | 1.8e-03 | 1.2e-02 |
| unrotated L=3 d=5 dep1 p=0.01 | measurements | agree | 6,125 | 4.50 | 5.24 | 1.01 | 100,000 | 0.7994 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 3,515 | 3.23 | 5.13 | 0.85 | 100,000 | 0.0670 | 1.1e-03 | 7.9e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 6,125 | 3.59 | 5.24 | 0.96 | 100,000 | 0.8000 | 1.8e-03 | 1.3e-02 |
| repetition L=3 d=7 dep1 p=0.01 | detectors | agree | 315 | 2.43 | 4.66 | 1.11 | 100,000 | 0.0810 | 1.2e-03 | 8.1e-03 |
| repetition L=3 d=7 dep1 p=0.01 | measurements | agree | 315 | 2.21 | 4.66 | 0.52 | 100,000 | 0.0940 | 1.3e-03 | 8.6e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | detectors | agree | 315 | 3.25 | 4.66 | 1.48 | 100,000 | 0.0436 | 9.1e-04 | 6.0e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | measurements | agree | 315 | 2.89 | 4.66 | 1.13 | 100,000 | 0.0437 | 9.1e-04 | 6.1e-03 |
| rotated L=3 d=7 dep1 p=0.01 | detectors | agree | 2,275 | 3.06 | 5.05 | 0.68 | 100,000 | 0.1704 | 1.7e-03 | 1.2e-02 |
| rotated L=3 d=7 dep1 p=0.01 | measurements | agree | 3,927 | 3.23 | 5.15 | 0.99 | 100,000 | 0.8573 | 1.6e-03 | 1.1e-02 |
| rotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 2,275 | 4.00 | 5.05 | 0.94 | 100,000 | 0.0682 | 1.1e-03 | 7.9e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 3,927 | 3.95 | 5.15 | 0.90 | 100,000 | 0.8568 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | detectors | agree | 4,921 | 3.37 | 5.20 | 0.83 | 100,000 | 0.1983 | 1.8e-03 | 1.3e-02 |
| unrotated L=3 d=7 dep1 p=0.01 | measurements | agree | 8,575 | 4.34 | 5.30 | 1.17 | 100,000 | 0.8565 | 1.6e-03 | 1.1e-02 |
| unrotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 4,921 | 3.05 | 5.20 | 0.76 | 100,000 | 0.0672 | 1.1e-03 | 8.0e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 8,575 | 3.19 | 5.30 | 0.90 | 100,000 | 0.8564 | 1.6e-03 | 1.1e-02 |
| rotated L=5 d=3 dep1 p=0.01 | detectors | agree | 22,143 | 4.26 | 5.47 | 1.00 | 100,000 | 0.2099 | 1.8e-03 | 1.4e-02 |
| rotated L=5 d=3 dep1 p=0.01 | measurements | agree | 31,755 | 4.68 | 5.53 | 1.07 | 100,000 | 0.6658 | 2.1e-03 | 1.6e-02 |
| rotated L=5 d=5 biased(10) p=0.01 | detectors | agree | 36,905 | 4.08 | 5.56 | 1.40 | 100,000 | 0.0710 | 1.1e-03 | 8.6e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | measurements | agree | 52,925 | 4.13 | 5.62 | 1.24 | 100,000 | 0.7991 | 1.8e-03 | 1.4e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | detectors | agree | 142,107 | 4.81 | 5.79 | 1.07 | 100,000 | 0.2323 | 1.9e-03 | 1.5e-02 |
| unrotated L=5 d=7 dep1 p=0.01 | measurements | agree | 204,127 | 4.32 | 5.85 | 1.01 | 100,000 | 0.8561 | 1.6e-03 | 1.2e-02 |
| repetition L=5 d=3 biased(10) p=0.01 | detectors | agree | 975 | 3.27 | 4.89 | 0.96 | 100,000 | 0.0466 | 9.4e-04 | 6.5e-03 |
| repetition L=5 d=3 biased(10) p=0.01 | measurements | agree | 975 | 2.87 | 4.89 | 0.83 | 100,000 | 0.0483 | 9.6e-04 | 6.6e-03 |
| rotated L=3 d=257 dep1 p=0.01 | detectors | agree | 1,225 | 3.45 | 4.93 | 0.77 | 100,000 | 0.1900 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=257 dep1 p=0.01 | measurements | agree | 2,145 | 3.71 | 5.04 | 0.98 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | measurements | agree | 2,145 | 3.30 | 5.04 | 0.82 | 100,000 | 0.9960 | 2.8e-04 | 2.0e-03 |
| rotated L=3 d=1031 dep1 p=0.01 | detectors | agree | 1,225 | 4.06 | 4.93 | 0.94 | 100,000 | 0.1903 | 1.8e-03 | 1.2e-02 |
| rotated L=3 d=1031 dep1 p=0.01 | measurements | agree | 2,145 | 3.27 | 5.04 | 1.24 | 100,000 | 0.9990 | 1.4e-04 | 1.0e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | detectors | agree | 1,225 | 3.77 | 4.93 | 0.87 | 100,000 | 0.0686 | 1.1e-03 | 7.8e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | measurements | agree | 2,145 | 3.16 | 5.04 | 0.94 | 100,000 | 0.9989 | 1.5e-04 | 1.0e-03 |

### Correctness: noiseless determinism

Detectors and the observable of the noiseless circuits must all be 0. `tableau run` is one shot of `tableau_run` (also the noiseless tableau runs of the speed sweeps), `frame sampler` the shots of `stats_frame`.

| circuit | path | sdim | quickqudits |
|---|---|---|---|
| rotated L=3 d=3 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=3 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| repetition L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| unrotated L=3 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=65537 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=65537 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=1000003 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=1000003 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=7 d=2147483629 none | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=2147483629 none | frame sampler | all 0 (20,000 shots) | all 0 (20,000 shots) |
| rotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=11 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=9 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=13 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=17 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| repetition L=25 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=3 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=5 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| unrotated L=7 d=3 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=5 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=7 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=11 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=13 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=31 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=127 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=257 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1031 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=65537 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=1000003 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |
| rotated L=5 d=2147483629 dep1 p=0.001 | tableau run | all 0 (1 shot) | all 0 (1 shot) |

Measurement records of the noiseless circuits (which outcomes are random, and their pairwise correlations and joint values; histograms for d <= 16), sdim against QuickQudits:

| circuit | verdict | tests | max abs z | threshold | shots each |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | agree | 693 | 2.81 | 4.82 | 20,000 |
| rotated L=3 d=65537 none | agree | 861 | 1.73 | 4.86 | 20,000 |
| rotated L=3 d=1000003 none | agree | 861 | 1.00 | 4.86 | 20,000 |
| rotated L=3 d=2147483629 none | agree | 861 | 0.00 | 4.86 | 20,000 |
| repetition L=3 d=65537 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=65537 none | agree | 1,891 | 1.73 | 5.02 | 20,000 |
| repetition L=3 d=1000003 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=1000003 none | agree | 1,891 | 1.00 | 5.02 | 20,000 |
| repetition L=3 d=2147483629 none | agree | 0 | 0.00 | 3.29 | 20,000 |
| unrotated L=3 d=2147483629 none | agree | 1,891 | 0.00 | 5.02 | 20,000 |
| rotated L=7 d=65537 none | agree | 93,961 | 2.00 | 5.72 | 20,000 |
| rotated L=7 d=1000003 none | agree | 93,961 | 1.41 | 5.72 | 20,000 |
| rotated L=7 d=2147483629 none | agree | 93,961 | 0.00 | 5.72 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against L (d = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 73.7 us (69.3 us - 79.5 us) | 234 us (228 us - 255 us) | 3.17 |
| rotated L=5 d=3 dep1 p=0.001 | 209 us (201 us - 233 us) | 906 us (870 us - 913 us) | 4.34 |
| rotated L=7 d=3 dep1 p=0.001 | 517 us (477 us - 523 us) | 2.72 ms (2.65 ms - 2.78 ms) | 5.26 |
| rotated L=9 d=3 dep1 p=0.001 | 1.01 ms (995 us - 1.01 ms) | 6.11 ms (5.96 ms - 33.3 ms) | 6.07 |
| rotated L=11 d=3 dep1 p=0.001 | 1.78 ms (1.74 ms - 1.82 ms) | 10.9 ms (10.8 ms - 11.1 ms) | 6.15 |
| rotated L=13 d=3 dep1 p=0.001 | 3.11 ms (3.06 ms - 3.28 ms) | 19.1 ms (18.8 ms - 59.8 ms) | 6.15 |
| repetition L=3 d=3 dep1 p=0.001 | 39.9 us (36.3 us - 44.5 us) | 88.8 us (85.6 us - 99.4 us) | 2.23 |
| repetition L=5 d=3 dep1 p=0.001 | 76.6 us (69.2 us - 108 us) | 169 us (157 us - 203 us) | 2.21 |
| repetition L=9 d=3 dep1 p=0.001 | 168 us (161 us - 190 us) | 411 us (410 us - 430 us) | 2.45 |
| repetition L=13 d=3 dep1 p=0.001 | 285 us (271 us - 307 us) | 768 us (751 us - 786 us) | 2.7 |
| repetition L=17 d=3 dep1 p=0.001 | 422 us (416 us - 460 us) | 1.28 ms (1.26 ms - 1.29 ms) | 3.04 |
| repetition L=25 d=3 dep1 p=0.001 | 872 us (855 us - 889 us) | 3.11 ms (2.97 ms - 4.57 ms) | 3.57 |
| unrotated L=3 d=3 dep1 p=0.001 | 97.4 us (95.5 us - 106 us) | 324 us (318 us - 382 us) | 3.32 |
| unrotated L=5 d=3 dep1 p=0.001 | 307 us (296 us - 363 us) | 1.76 ms (1.68 ms - 2.74 ms) | 5.74 |
| unrotated L=7 d=3 dep1 p=0.001 | 823 us (807 us - 840 us) | 5.11 ms (4.87 ms - 45.1 ms) | 6.21 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 44.9 us (38.7 us - 54.7 us) | 2.12 ms (2.09 ms - 2.19 ms) | 47.2 |
| rotated L=5 d=3 dep1 p=0.001 | 367 us (355 us - 432 us) | 12.1 ms (12.1 ms - 12.2 ms) | 33.1 |
| rotated L=7 d=3 dep1 p=0.001 | 2.63 ms (2.58 ms - 2.66 ms) | 45.9 ms (45.8 ms - 46.1 ms) | 17.5 |
| rotated L=9 d=3 dep1 p=0.001 | 15.5 ms (14.9 ms - 16.1 ms) | 145 ms (145 ms - 146 ms) | 9.35 |
| rotated L=11 d=3 dep1 p=0.001 | 80.9 ms (78.5 ms - 87.2 ms) | 422 ms (418 ms - 437 ms) | 5.22 |
| rotated L=13 d=3 dep1 p=0.001 | 238 ms (217 ms - 264 ms) | 1.12 s (1.12 s - 1.14 s) | 4.72 |
| repetition L=3 d=3 dep1 p=0.001 | 21.4 us (15.9 us - 34.7 us) | 390 us (385 us - 432 us) | 18.2 |
| repetition L=5 d=3 dep1 p=0.001 | 33.3 us (23.3 us - 84.2 us) | 1.18 ms (1.17 ms - 1.23 ms) | 35.5 |
| repetition L=9 d=3 dep1 p=0.001 | 68.8 us (65.1 us - 86.9 us) | 4.29 ms (4.28 ms - 4.32 ms) | 62.3 |
| repetition L=13 d=3 dep1 p=0.001 | 185 us (179 us - 209 us) | 10.3 ms (10.2 ms - 10.4 ms) | 55.5 |
| repetition L=17 d=3 dep1 p=0.001 | 629 us (564 us - 673 us) | 19.6 ms (19.5 ms - 19.9 ms) | 31.1 |
| repetition L=25 d=3 dep1 p=0.001 | 2.52 ms (2.49 ms - 3.08 ms) | 58.8 ms (58.5 ms - 59.1 ms) | 23.3 |
| unrotated L=3 d=3 dep1 p=0.001 | 72.1 us (67.2 us - 115 us) | 3.48 ms (3.42 ms - 3.55 ms) | 48.3 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.02 ms (1.01 ms - 1.07 ms) | 25.3 ms (25.3 ms - 25.7 ms) | 24.8 |
| unrotated L=7 d=3 dep1 p=0.001 | 9.83 ms (9.7 ms - 9.96 ms) | 115 ms (115 ms - 115 ms) | 11.7 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 429 us (394 us - 490 us) | 6.2 ms (6.18 ms - 6.22 ms) | 14.5 |
| rotated L=5 d=3 dep1 p=0.001 | 837 us (812 us - 888 us) | 34 ms (33.8 ms - 34.5 ms) | 40.6 |
| rotated L=7 d=3 dep1 p=0.001 | 4.14 ms (4.09 ms - 4.6 ms) | 112 ms (109 ms - 114 ms) | 27 |
| rotated L=9 d=3 dep1 p=0.001 | 21.3 ms (20.7 ms - 21.6 ms) | 295 ms (295 ms - 296 ms) | 13.9 |
| rotated L=11 d=3 dep1 p=0.001 | 117 ms (115 ms - 122 ms) | 749 ms (738 ms - 768 ms) | 6.43 |
| rotated L=13 d=3 dep1 p=0.001 | 303 ms (294 ms - 313 ms) | 2.59 s (2.04 s - 2.61 s) | 8.57 |
| repetition L=3 d=3 dep1 p=0.001 | 290 us (252 us - 337 us) | 1.22 ms (1.2 ms - 1.25 ms) | 4.2 |
| repetition L=5 d=3 dep1 p=0.001 | 360 us (313 us - 363 us) | 3.55 ms (3.54 ms - 3.59 ms) | 9.85 |
| repetition L=9 d=3 dep1 p=0.001 | 339 us (331 us - 442 us) | 12.3 ms (12.3 ms - 12.3 ms) | 36.3 |
| repetition L=13 d=3 dep1 p=0.001 | 801 us (741 us - 867 us) | 27.5 ms (27.4 ms - 27.6 ms) | 34.4 |
| repetition L=17 d=3 dep1 p=0.001 | 1.77 ms (1.75 ms - 1.83 ms) | 50.6 ms (50.4 ms - 50.7 ms) | 28.5 |
| repetition L=25 d=3 dep1 p=0.001 | 5.63 ms (5.55 ms - 5.81 ms) | 133 ms (132 ms - 134 ms) | 23.6 |
| unrotated L=3 d=3 dep1 p=0.001 | 541 us (493 us - 561 us) | 9.82 ms (9.76 ms - 9.89 ms) | 18.2 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.98 ms (1.78 ms - 3.45 ms) | 62.2 ms (61.9 ms - 72.3 ms) | 31.4 |
| unrotated L=7 d=3 dep1 p=0.001 | 13.8 ms (13.7 ms - 13.9 ms) | 239 ms (239 ms - 241 ms) | 17.4 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 26.4 ns (26.2 ns - 29.5 ns) | 16.3 us (15.2 us - 17.7 us) | 617 |
| rotated L=5 d=3 dep1 p=0.001 | 127 ns (127 ns - 128 ns) | 64.2 us (62.2 us - 66.8 us) | 506 |
| rotated L=7 d=3 dep1 p=0.001 | 350 ns (350 ns - 364 ns) | 200 us (195 us - 201 us) | 572 |
| rotated L=9 d=3 dep1 p=0.001 | 782 ns (778 ns - 796 ns) | 398 us (395 us - 405 us) | 509 |
| rotated L=11 d=3 dep1 p=0.001 | 1.7 us (1.7 us - 1.74 us) | 820 us (806 us - 831 us) | 482 |
| rotated L=13 d=3 dep1 p=0.001 | 3.16 us (3.13 us - 3.29 us) | 1.73 ms (1.58 ms - 1.75 ms) | 548 |
| repetition L=3 d=3 dep1 p=0.001 | 4.42 ns (4.34 ns - 6.12 ns) | 2.64 us (2.38 us - 2.85 us) | 597 |
| repetition L=5 d=3 dep1 p=0.001 | 8.21 ns (7.9 ns - 11.1 ns) | 9.71 us (9.56 us - 10.1 us) | 1.18e+03 |
| repetition L=9 d=3 dep1 p=0.001 | 35.8 ns (35.6 ns - 35.9 ns) | 31.1 us (30.9 us - 31.5 us) | 869 |
| repetition L=13 d=3 dep1 p=0.001 | 68.4 ns (67.9 ns - 69.1 ns) | 54.8 us (54.7 us - 55.7 us) | 801 |
| repetition L=17 d=3 dep1 p=0.001 | 117 ns (117 ns - 137 ns) | 92.5 us (91.8 us - 93.3 us) | 791 |
| repetition L=25 d=3 dep1 p=0.001 | 259 ns (259 ns - 264 ns) | 192 us (189 us - 193 us) | 739 |
| unrotated L=3 d=3 dep1 p=0.001 | 42.9 ns (42.8 ns - 44.5 ns) | 22.4 us (21.9 us - 23.1 us) | 521 |
| unrotated L=5 d=3 dep1 p=0.001 | 215 ns (213 ns - 221 ns) | 111 us (108 us - 111 us) | 516 |
| unrotated L=7 d=3 dep1 p=0.001 | 647 ns (644 ns - 664 ns) | 358 us (351 us - 373 us) | 554 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 183 ns (182 ns - 184 ns) | 14.5 us (14.4 us - 15.4 us) | 79.6 |
| rotated L=5 d=3 dep1 p=0.001 | 822 ns (817 ns - 842 ns) | 57.3 us (56.6 us - 58.2 us) | 69.7 |
| rotated L=7 d=3 dep1 p=0.001 | 2.25 us (2.23 us - 2.31 us) | 166 us (163 us - 169 us) | 73.7 |
| rotated L=9 d=3 dep1 p=0.001 | 5 us (4.94 us - 5.05 us) | 424 us (419 us - 432 us) | 85 |
| rotated L=11 d=3 dep1 p=0.001 | 9.3 us (9.22 us - 9.32 us) | 828 us (796 us - 849 us) | 89 |
| rotated L=13 d=3 dep1 p=0.001 | 16.2 us (16.2 us - 16.7 us) | 1.52 ms (1.52 ms - 1.53 ms) | 93.7 |
| repetition L=3 d=3 dep1 p=0.001 | 35.7 ns (35.5 ns - 39.3 ns) | 2.63 us (2.44 us - 2.89 us) | 73.8 |
| repetition L=5 d=3 dep1 p=0.001 | 105 ns (104 ns - 105 ns) | 9.3 us (8.96 us - 9.61 us) | 88.5 |
| repetition L=9 d=3 dep1 p=0.001 | 339 ns (338 ns - 341 ns) | 29.4 us (29 us - 30.1 us) | 86.9 |
| repetition L=13 d=3 dep1 p=0.001 | 705 ns (702 ns - 736 ns) | 53.8 us (52.3 us - 55.2 us) | 76.4 |
| repetition L=17 d=3 dep1 p=0.001 | 1.28 us (1.27 us - 1.29 us) | 86.3 us (85.9 us - 89.9 us) | 67.7 |
| repetition L=25 d=3 dep1 p=0.001 | 2.75 us (2.67 us - 2.77 us) | 166 us (165 us - 168 us) | 60.5 |
| unrotated L=3 d=3 dep1 p=0.001 | 274 ns (271 ns - 277 ns) | 22 us (21.5 us - 22.1 us) | 80.4 |
| unrotated L=5 d=3 dep1 p=0.001 | 1.39 us (1.38 us - 1.41 us) | 110 us (108 us - 114 us) | 78.8 |
| unrotated L=7 d=3 dep1 p=0.001 | 4.25 us (4.16 us - 4.32 us) | 351 us (348 us - 353 us) | 82.4 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 147 us (141 us - 159 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 678 us (652 us - 700 us) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 1.93 ms (1.83 ms - 1.97 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 4.09 ms (3.98 ms - 4.17 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 7.49 ms (7.37 ms - 8.32 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 17.8 ms (17.1 ms - 18.1 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 50.5 us (48.9 us - 62.8 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 96.9 us (93.3 us - 107 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 271 us (264 us - 295 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 607 us (596 us - 646 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 1.04 ms (1.03 ms - 1.06 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 2.18 ms (2.15 ms - 2.27 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 226 us (211 us - 248 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.13 ms (1.09 ms - 1.14 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 3.68 ms (3.58 ms - 3.92 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 30.7 us (25.5 us - 31.9 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 175 us (164 us - 1.96 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 543 us (487 us - 1.41 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 1.23 ms (1.18 ms - 1.34 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 2.39 ms (2.3 ms - 5.96 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 5.97 ms (5.55 ms - 6.3 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 12 us (11.2 us - 13.3 us) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 16.8 us (15.2 us - 30.2 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 43.6 us (39.2 us - 45.2 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 62.5 us (59.9 us - 73.7 us) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 172 us (164 us - 212 us) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 361 us (309 us - 2.04 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 44.8 us (42.2 us - 47 us) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 267 us (261 us - 274 us) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 1.33 ms (1.14 ms - 4.95 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 15.9 ns (15.7 ns - 16.8 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 82 ns (81.4 ns - 86.8 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 216 ns (214 ns - 224 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 427 ns (426 ns - 431 ns) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 741 ns (733 ns - 814 ns) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 1.45 us (1.44 us - 1.55 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 3.36 ns (3.32 ns - 3.75 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 9.13 ns (8.85 ns - 9.84 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 32.3 ns (32 ns - 32.7 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 68.4 ns (67.8 ns - 68.7 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 118 ns (118 ns - 121 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 251 ns (250 ns - 253 ns) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 25.6 ns (25.5 ns - 25.8 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 136 ns (136 ns - 137 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 381 ns (380 ns - 411 ns) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 209 us (201 us - 233 us) | 906 us (870 us - 913 us) | 4.34 |
| rotated L=5 d=5 dep1 p=0.001 | 209 us (200 us - 227 us) | 919 us (880 us - 1.04 ms) | 4.4 |
| rotated L=5 d=7 dep1 p=0.001 | 220 us (206 us - 256 us) | 912 us (898 us - 948 us) | 4.14 |
| rotated L=5 d=11 dep1 p=0.001 | 208 us (203 us - 234 us) | 906 us (885 us - 934 us) | 4.34 |
| rotated L=5 d=13 dep1 p=0.001 | 207 us (203 us - 473 us) | 905 us (889 us - 942 us) | 4.37 |
| rotated L=5 d=31 dep1 p=0.001 | 210 us (201 us - 274 us) | 970 us (950 us - 997 us) | 4.61 |
| rotated L=5 d=127 dep1 p=0.001 | 231 us (226 us - 257 us) | 2.16 ms (2.14 ms - 2.2 ms) | 9.35 |
| rotated L=5 d=257 dep1 p=0.001 | 211 us (204 us - 227 us) | 6.21 ms (6.07 ms - 6.35 ms) | 29.4 |
| rotated L=5 d=1031 dep1 p=0.001 | 216 us (211 us - 256 us) | 119 ms (118 ms - 122 ms) | 553 |
| rotated L=5 d=65537 dep1 p=0.001 | 215 us (209 us - 237 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 212 us (205 us - 263 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 223 us (212 us - 312 us) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 367 us (355 us - 432 us) | 12.1 ms (12.1 ms - 12.2 ms) | 33.1 |
| rotated L=5 d=5 dep1 p=0.001 | 372 us (357 us - 417 us) | 12.8 ms (12.7 ms - 13 ms) | 34.4 |
| rotated L=5 d=7 dep1 p=0.001 | 386 us (380 us - 420 us) | 13.6 ms (13.4 ms - 13.7 ms) | 35.1 |
| rotated L=5 d=11 dep1 p=0.001 | 364 us (356 us - 414 us) | 14.1 ms (14.1 ms - 14.4 ms) | 38.8 |
| rotated L=5 d=13 dep1 p=0.001 | 365 us (361 us - 398 us) | 14.2 ms (14.1 ms - 14.2 ms) | 38.8 |
| rotated L=5 d=31 dep1 p=0.001 | 363 us (360 us - 380 us) | 16.1 ms (16 ms - 16.3 ms) | 44.3 |
| rotated L=5 d=127 dep1 p=0.001 | 379 us (362 us - 384 us) | 18.6 ms (18.5 ms - 19.4 ms) | 49.1 |
| rotated L=5 d=257 dep1 p=0.001 | 385 us (373 us - 393 us) | 16.9 ms (16.8 ms - 17.1 ms) | 43.9 |
| rotated L=5 d=1031 dep1 p=0.001 | 384 us (363 us - 783 us) | 20.2 ms (20.2 ms - 20.5 ms) | 52.6 |
| rotated L=5 d=65537 dep1 p=0.001 | 400 us (389 us - 414 us) | 21.8 ms (21.7 ms - 22 ms) | 54.4 |
| rotated L=5 d=1000003 dep1 p=0.001 | 406 us (375 us - 410 us) | 28.3 ms (28.1 ms - 30.1 ms) | 69.7 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 465 us (436 us - 489 us) | 48.7 ms (48.5 ms - 50.9 ms) | 105 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 837 us (812 us - 888 us) | 34 ms (33.8 ms - 34.5 ms) | 40.6 |
| rotated L=5 d=5 dep1 p=0.001 | 958 us (911 us - 1.02 ms) | 33.9 ms (33.7 ms - 35 ms) | 35.4 |
| rotated L=5 d=7 dep1 p=0.001 | 907 us (814 us - 919 us) | 34.3 ms (34.2 ms - 34.5 ms) | 37.9 |
| rotated L=5 d=11 dep1 p=0.001 | 759 us (741 us - 848 us) | 35.6 ms (35.4 ms - 36 ms) | 46.9 |
| rotated L=5 d=13 dep1 p=0.001 | 791 us (738 us - 813 us) | 36.6 ms (36.5 ms - 37.4 ms) | 46.2 |
| rotated L=5 d=31 dep1 p=0.001 | 750 us (729 us - 815 us) | 44.5 ms (44.3 ms - 44.6 ms) | 59.3 |
| rotated L=5 d=127 dep1 p=0.001 | 799 us (785 us - 837 us) | 151 ms (150 ms - 155 ms) | 189 |
| rotated L=5 d=257 dep1 p=0.001 | 798 us (783 us - 866 us) | 499 ms (498 ms - 500 ms) | 626 |
| rotated L=5 d=1031 dep1 p=0.001 | 822 us (804 us - 862 us) | 7.93 s (7.92 s - 7.93 s) | 9.65e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 859 us (816 us - 901 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 831 us (811 us - 872 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 885 us (866 us - 954 us) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 127 ns (127 ns - 128 ns) | 64.2 us (62.2 us - 66.8 us) | 506 |
| rotated L=5 d=5 dep1 p=0.001 | 129 ns (129 ns - 130 ns) | 84.9 us (84.1 us - 85.6 us) | 656 |
| rotated L=5 d=7 dep1 p=0.001 | 129 ns (129 ns - 130 ns) | 60.9 us (58.6 us - 61.1 us) | 471 |
| rotated L=5 d=11 dep1 p=0.001 | 126 ns (125 ns - 129 ns) | 62.5 us (61.6 us - 63.5 us) | 497 |
| rotated L=5 d=13 dep1 p=0.001 | 123 ns (123 ns - 124 ns) | 62.3 us (62 us - 63.6 us) | 506 |
| rotated L=5 d=31 dep1 p=0.001 | 122 ns (122 ns - 122 ns) | 68.3 us (66.8 us - 68.8 us) | 560 |
| rotated L=5 d=127 dep1 p=0.001 | 123 ns (123 ns - 124 ns) | 69.1 us (68.8 us - 70 us) | 562 |
| rotated L=5 d=257 dep1 p=0.001 | 145 ns (143 ns - 157 ns) | 124 us (123 us - 126 us) | 854 |
| rotated L=5 d=1031 dep1 p=0.001 | 143 ns (143 ns - 145 ns) | 2.01 ms (2.01 ms - 2.01 ms) | 1.41e+04 |
| rotated L=5 d=65537 dep1 p=0.001 | 181 ns (179 ns - 186 ns) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 190 ns (189 ns - 204 ns) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 186 ns (182 ns - 196 ns) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 822 ns (817 ns - 842 ns) | 57.3 us (56.6 us - 58.2 us) | 69.7 |
| rotated L=5 d=5 dep1 p=0.001 | 1.36 us (1.34 us - 1.4 us) | 66.8 us (65.7 us - 67.6 us) | 49 |
| rotated L=5 d=7 dep1 p=0.001 | 1.26 us (1.2 us - 1.34 us) | 54.9 us (54.8 us - 58.2 us) | 43.5 |
| rotated L=5 d=11 dep1 p=0.001 | 1.19 us (1.17 us - 1.2 us) | 53.4 us (52.8 us - 54.9 us) | 44.7 |
| rotated L=5 d=13 dep1 p=0.001 | 1.18 us (1.18 us - 1.2 us) | 60.9 us (60.4 us - 61 us) | 51.5 |
| rotated L=5 d=31 dep1 p=0.001 | 1.17 us (1.17 us - 1.2 us) | 67.3 us (66.3 us - 69.8 us) | 57.3 |
| rotated L=5 d=127 dep1 p=0.001 | 1.17 us (1.17 us - 1.2 us) | 67.9 us (67.2 us - 69.6 us) | 58.1 |
| rotated L=5 d=257 dep1 p=0.001 | 1.21 us (1.18 us - 1.22 us) | 91.2 us (90.1 us - 93.3 us) | 75.1 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.24 us (1.21 us - 1.28 us) | 1.98 ms (1.96 ms - 1.99 ms) | 1.59e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.29 us (1.28 us - 1.32 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.28 us (1.28 us - 1.31 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.29 us (1.27 us - 1.3 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 678 us (652 us - 700 us) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 739 us (720 us - 888 us) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 679 us (658 us - 716 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 687 us (669 us - 821 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 682 us (634 us - 713 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 638 us (632 us - 764 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 796 us (705 us - 990 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 677 us (669 us - 712 us) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 701 us (688 us - 762 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 690 us (661 us - 714 us) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 729 us (719 us - 759 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 774 us (768 us - 803 us) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 175 us (164 us - 1.96 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 174 us (165 us - 212 us) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 161 us (153 us - 201 us) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 157 us (151 us - 193 us) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 155 us (152 us - 167 us) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 176 us (169 us - 463 us) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 227 us (176 us - 595 us) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 157 us (153 us - 202 us) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 156 us (154 us - 200 us) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 162 us (157 us - 202 us) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 198 us (171 us - 209 us) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 288 us (213 us - 668 us) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 82 ns (81.4 ns - 86.8 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 81.6 ns (81.2 ns - 84.2 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 76.5 ns (75.9 ns - 77 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 74.7 ns (73.5 ns - 76.3 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 74.5 ns (74.2 ns - 74.9 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 75.2 ns (74.5 ns - 75.5 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 74.9 ns (74.7 ns - 75 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 93.8 ns (92.7 ns - 94.4 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 90.3 ns (87.8 ns - 90.5 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 123 ns (123 ns - 124 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 123 ns (121 ns - 123 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 125 ns (124 ns - 126 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 77.6 ns (77 ns - 77.7 ns) | 23.2 us (22.6 us - 23.3 us) | 299 |
| rotated L=5 d=257 none | 96.1 ns (95.3 ns - 108 ns) | 20.1 us (18.9 us - 21.1 us) | 209 |
| rotated L=5 d=65537 none | 127 ns (127 ns - 130 ns) | 19.6 us (19.3 us - 20 us) | 154 |
| rotated L=5 d=1000003 none | 134 ns (133 ns - 156 ns) | 22.6 us (21.9 us - 23.4 us) | 169 |
| rotated L=5 d=2147483629 none | 144 ns (141 ns - 145 ns) | 28.1 us (28 us - 30.1 us) | 195 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool; `quickqudits / sdim` above 1 means sdim is faster)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 700 ns (692 ns - 712 ns) | 21 us (20 us - 22.9 us) | 30 |
| rotated L=5 d=257 none | 940 ns (938 ns - 961 ns) | 19.3 us (18.7 us - 20 us) | 20.5 |
| rotated L=5 d=65537 none | 1.03 us (1.02 us - 1.04 us) | 18.1 us (17.7 us - 19.6 us) | 17.7 |
| rotated L=5 d=1000003 none | 1.05 us (1.03 us - 1.06 us) | 21.5 us (20.9 us - 27.7 us) | 20.5 |
| rotated L=5 d=2147483629 none | 1.16 us (1.14 us - 1.21 us) | 26.2 us (25.8 us - 27.8 us) | 22.5 |


### First calls in a warm process

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 4.96 ms | 63.9 ms |
| rotated L=5 d=3 dep1 p=0.001 | 4.74 ms | 62 ms |
| rotated L=7 d=3 dep1 p=0.001 | 5.22 ms | 64.5 ms |
| rotated L=9 d=3 dep1 p=0.001 | 6.53 ms | 65.9 ms |
| rotated L=11 d=3 dep1 p=0.001 | 8.05 ms | 73.1 ms |
| rotated L=13 d=3 dep1 p=0.001 | 11 ms | 130 ms |
| repetition L=3 d=3 dep1 p=0.001 | 5.27 ms | 65.7 ms |
| repetition L=5 d=3 dep1 p=0.001 | 5.32 ms | 67.9 ms |
| repetition L=9 d=3 dep1 p=0.001 | 4.78 ms | 67.3 ms |
| repetition L=13 d=3 dep1 p=0.001 | 5.32 ms | 67.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 5.68 ms | 68 ms |
| repetition L=25 d=3 dep1 p=0.001 | 5.99 ms | 69.5 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 4.96 ms | 64 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 5.22 ms | 62.2 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 5.83 ms | 74.5 ms |

**tableau_run**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 856 us | 142 ms |
| rotated L=5 d=3 dep1 p=0.001 | 1.38 ms | 155 ms |
| rotated L=7 d=3 dep1 p=0.001 | 6.13 ms | 139 ms |
| rotated L=9 d=3 dep1 p=0.001 | 27.3 ms | 236 ms |
| rotated L=11 d=3 dep1 p=0.001 | 88.7 ms | 513 ms |
| rotated L=13 d=3 dep1 p=0.001 | 245 ms | 1.22 s |
| repetition L=3 d=3 dep1 p=0.001 | 834 us | 153 ms |
| repetition L=5 d=3 dep1 p=0.001 | 808 us | 154 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.21 ms | 166 ms |
| repetition L=13 d=3 dep1 p=0.001 | 1.45 ms | 165 ms |
| repetition L=17 d=3 dep1 p=0.001 | 2.98 ms | 172 ms |
| repetition L=25 d=3 dep1 p=0.001 | 8.49 ms | 164 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 999 us | 145 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 3.01 ms | 155 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 17.9 ms | 220 ms |

**frame_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 3.2 ms | 6.53 ms |
| rotated L=5 d=3 dep1 p=0.001 | 42.7 ms | 33.9 ms |
| rotated L=7 d=3 dep1 p=0.001 | 46.9 ms | 112 ms |
| rotated L=9 d=3 dep1 p=0.001 | 72.1 ms | 306 ms |
| rotated L=11 d=3 dep1 p=0.001 | 166 ms | 844 ms |
| rotated L=13 d=3 dep1 p=0.001 | 355 ms | 1.78 s |
| repetition L=3 d=3 dep1 p=0.001 | 2.78 ms | 1.49 ms |
| repetition L=5 d=3 dep1 p=0.001 | 3.17 ms | 3.87 ms |
| repetition L=9 d=3 dep1 p=0.001 | 45.6 ms | 12.7 ms |
| repetition L=13 d=3 dep1 p=0.001 | 46.1 ms | 28.3 ms |
| repetition L=17 d=3 dep1 p=0.001 | 47.3 ms | 51.7 ms |
| repetition L=25 d=3 dep1 p=0.001 | 55.4 ms | 136 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3.37 ms | 10 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 46 ms | 63.1 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 64.8 ms | 246 ms |

**frame_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 533 us | 6.75 ms |
| rotated L=5 d=3 dep1 p=0.001 | 1.93 ms | 35.6 ms |
| rotated L=7 d=3 dep1 p=0.001 | 6.03 ms | 114 ms |
| rotated L=9 d=3 dep1 p=0.001 | 23 ms | 304 ms |
| rotated L=11 d=3 dep1 p=0.001 | 112 ms | 768 ms |
| rotated L=13 d=3 dep1 p=0.001 | 310 ms | 2.65 s |
| repetition L=3 d=3 dep1 p=0.001 | 447 us | 1.4 ms |
| repetition L=5 d=3 dep1 p=0.001 | 532 us | 3.97 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.29 ms | 13 ms |
| repetition L=13 d=3 dep1 p=0.001 | 1.79 ms | 28.7 ms |
| repetition L=17 d=3 dep1 p=0.001 | 2.99 ms | 52.2 ms |
| repetition L=25 d=3 dep1 p=0.001 | 8.24 ms | 137 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 631 us | 10.5 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 3.26 ms | 64.4 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 15.1 ms | 246 ms |

**measure_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 46.7 ms | 6.94 ms |
| rotated L=5 d=3 dep1 p=0.001 | 7.64 ms | 37 ms |
| rotated L=7 d=3 dep1 p=0.001 | 10.5 ms | 112 ms |
| rotated L=9 d=3 dep1 p=0.001 | 695 us | 302 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1.02 ms | 775 ms |
| rotated L=13 d=3 dep1 p=0.001 | 1.75 ms | 1.73 s |
| repetition L=3 d=3 dep1 p=0.001 | 42.9 ms | 1.6 ms |
| repetition L=5 d=3 dep1 p=0.001 | 43.4 ms | 4.13 ms |
| repetition L=9 d=3 dep1 p=0.001 | 446 us | 12.9 ms |
| repetition L=13 d=3 dep1 p=0.001 | 532 us | 28.3 ms |
| repetition L=17 d=3 dep1 p=0.001 | 571 us | 51.6 ms |
| repetition L=25 d=3 dep1 p=0.001 | 599 us | 135 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 46.8 ms | 10.6 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 9.03 ms | 64.6 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 748 us | 249 ms |

**dem**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 824 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 1.39 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 3.36 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 6.88 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 12.5 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 22.4 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 334 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 497 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 842 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 1.3 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 1.85 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 3.53 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 697 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 2.21 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 6.56 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 1.04 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 361 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 863 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 1.89 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 3.2 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 6.34 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 147 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 178 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 240 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 220 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 354 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 696 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 192 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 548 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 1.85 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 9.31 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 14 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 22.5 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 29.6 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 33.4 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 51.7 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 7.38 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 9.33 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 14.5 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 11.7 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 16 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 24.5 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 13.9 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 15.2 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 37.1 us | not supported |

**build**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 5.38 ms | 72.4 ms |
| rotated L=5 d=7 dep1 p=0.001 | 5.39 ms | 62.8 ms |
| rotated L=5 d=11 dep1 p=0.001 | 4.82 ms | 60.7 ms |
| rotated L=5 d=13 dep1 p=0.001 | 4.52 ms | 59.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 4.75 ms | 60.7 ms |
| rotated L=5 d=127 dep1 p=0.001 | 4.95 ms | 63 ms |
| rotated L=5 d=257 dep1 p=0.001 | 5.06 ms | 69.8 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 5.46 ms | 206 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 4.81 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 4.75 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 5.9 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.58 ms | 172 ms |
| rotated L=5 d=7 dep1 p=0.001 | 1.55 ms | 153 ms |
| rotated L=5 d=11 dep1 p=0.001 | 1.44 ms | 3.93 s |
| rotated L=5 d=13 dep1 p=0.001 | 1.35 ms | 143 ms |
| rotated L=5 d=31 dep1 p=0.001 | 1.42 ms | 146 ms |
| rotated L=5 d=127 dep1 p=0.001 | 1.46 ms | 149 ms |
| rotated L=5 d=257 dep1 p=0.001 | 1.47 ms | 3.97 s |
| rotated L=5 d=1031 dep1 p=0.001 | 1.95 ms | 154 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 1.46 ms | 122 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.47 ms | 129 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.53 ms | 152 ms |

**frame_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 476 ms | 34.6 ms |
| rotated L=5 d=7 dep1 p=0.001 | 33 ms | 34.9 ms |
| rotated L=5 d=11 dep1 p=0.001 | 29.8 ms | 36 ms |
| rotated L=5 d=13 dep1 p=0.001 | 28.1 ms | 37.6 ms |
| rotated L=5 d=31 dep1 p=0.001 | 28.7 ms | 45.1 ms |
| rotated L=5 d=127 dep1 p=0.001 | 29.2 ms | 152 ms |
| rotated L=5 d=257 dep1 p=0.001 | 447 ms | 498 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 29.1 ms | 8.01 s |
| rotated L=5 d=65537 dep1 p=0.001 | 439 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 29.8 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 29.3 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.94 ms | 35.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 2.21 ms | 35.8 ms |
| rotated L=5 d=11 dep1 p=0.001 | 2 ms | 37.4 ms |
| rotated L=5 d=13 dep1 p=0.001 | 1.85 ms | 38 ms |
| rotated L=5 d=31 dep1 p=0.001 | 1.89 ms | 46 ms |
| rotated L=5 d=127 dep1 p=0.001 | 1.99 ms | 154 ms |
| rotated L=5 d=257 dep1 p=0.001 | 1.81 ms | 503 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 1.9 ms | 7.94 s |
| rotated L=5 d=65537 dep1 p=0.001 | 1.79 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 2.04 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.98 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 10.8 ms | 35 ms |
| rotated L=5 d=7 dep1 p=0.001 | 7.79 ms | 35.5 ms |
| rotated L=5 d=11 dep1 p=0.001 | 7.02 ms | 38.3 ms |
| rotated L=5 d=13 dep1 p=0.001 | 6.93 ms | 38.3 ms |
| rotated L=5 d=31 dep1 p=0.001 | 6.82 ms | 46.2 ms |
| rotated L=5 d=127 dep1 p=0.001 | 7.01 ms | 155 ms |
| rotated L=5 d=257 dep1 p=0.001 | 7.55 ms | 501 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 6.94 ms | 7.93 s |
| rotated L=5 d=65537 dep1 p=0.001 | 7.76 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.09 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 8.93 ms | memory |

**dem**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 1.46 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 1.41 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 1.47 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 1.38 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 1.42 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 1.39 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 1.46 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 1.4 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 1.48 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.5 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.44 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 371 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 382 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 357 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 357 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 478 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 456 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 380 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 335 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 324 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 375 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 555 us | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Provisional timings: measured on a shared machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 15.8 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 11.2 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 12.5 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 13.7 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 14.7 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 15 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 11.4 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 11.5 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 13.5 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 12.2 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 19 us | not supported |


### Tableau run in detail

Provisional timings: measured on a shared machine; to be re-run.

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 91.6 us | 2.08 ms | 183 us |
| rotated L=3 d=65537 none | 33 | int64 | 98.4 us | 3.32 ms | 208 us |
| rotated L=3 d=1000003 none | 33 | int64 | 108 us | 4.32 ms | 187 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 102 us | 8.04 ms | 246 us |
| repetition L=3 d=65537 none | 9 | int64 | 19.9 us | 638 us | 127 us |
| unrotated L=3 d=65537 none | 49 | int64 | 179 us | 5.73 ms | 285 us |
| repetition L=3 d=1000003 none | 9 | int64 | 21 us | 828 us | 136 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 196 us | 8.97 ms | 306 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 22 us | 2.09 ms | 229 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 205 us | 13.8 ms | 375 us |
| rotated L=7 d=65537 none | 385 | int64 | 14.1 ms | 78.2 ms | 5.85 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 14.4 ms | 101 ms | 5.66 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 14.1 ms | 176 ms | 5.75 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 105 us | 2.06 ms | 201 us |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.09 ms | 11 ms | 820 us |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 8.9 ms | 37.2 ms | 5.62 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 40 ms | 104 ms | 26.4 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 165 ms | 259 ms | 90.1 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 537 ms | 581 ms | 287 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 18.2 us | 389 us | 98.8 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 42.2 us | 1.16 ms | 143 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 224 us | 4.18 ms | 367 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 698 us | 9.5 ms | 849 us |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.13 ms | 17.6 ms | 1.89 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 10.6 ms | 47.9 ms | 8.73 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 164 us | 3.31 ms | 226 us |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 3.83 ms | 21.4 ms | 2.02 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 27.6 ms | 87.2 ms | 17.8 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.09 ms | 12.6 ms | 910 us |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.11 ms | 12.6 ms | 846 us |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.1 ms | 13 ms | 850 us |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.09 ms | 13.2 ms | 800 us |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.13 ms | 15 ms | 760 us |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.12 ms | 17.5 ms | 828 us |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.14 ms | 15.7 ms | 861 us |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.14 ms | 20 ms | 836 us |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.35 ms | 21.3 ms | 854 us |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 1.38 ms | 26.7 ms | 912 us |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.47 ms | 48 ms | 915 us |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.

Provisional timings: measured on a shared machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 2.55 (6 pts) | 3.03 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 5.96 (6 pts) | 4.24 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 4.67 (6 pts) | 3.96 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.24 (6 pts) | 3.14 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.05 (6 pts) | 3.20 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 3.17 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 3.49 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 3.00 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.43 (6 pts) | 1.65 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 2.21 (6 pts) | 2.34 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.31 (6 pts) | 2.19 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 1.98 (6 pts) | 1.98 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.04 (6 pts) | 1.93 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 1.81 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 1.62 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 2.05 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 2.50 (3 pts) | 3.26 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 5.75 (3 pts) | 4.10 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.72 (3 pts) | 3.76 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.20 (3 pts) | 3.26 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.23 (3 pts) | 3.26 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 3.28 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 3.96 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.19 (3 pts) | - |

Provisional timings: measured on a shared machine; to be re-run.

| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | 0.00 (12 pts) | 0.72 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | 0.01 (12 pts) | 0.06 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | 0.00 (12 pts) | 0.87 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | 0.03 (12 pts) | 0.43 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | 0.01 (12 pts) | 0.43 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | 0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | 0.02 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.03 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.03 (5 pts) | 0.01 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.02 (5 pts) | 0.01 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

Provisional timings: measured on a shared machine; to be re-run.

![time against L](quickqudits_L.png)

![time against q](quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')

### sdim setup by input lifetime

| circuit | step | cold input (first call in warm process) | fresh object (headline) | warm-cached (same object) |
|---|---|---|---|---|
| rotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 3.2 ms | 429 us (394 us - 490 us) | 77.8 us (63.4 us - 421 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem | 824 us | 147 us (141 us - 159 us) | 71.2 us (65.6 us - 94.5 us) |
| rotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 1.04 ms | 30.7 us (25.5 us - 31.9 us) | 19.5 us (19.4 us - 20.6 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 42.7 ms | 837 us (812 us - 888 us) | 105 us (92.7 us - 449 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem | 1.39 ms | 678 us (652 us - 700 us) | 361 us (347 us - 402 us) |
| rotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 361 us | 175 us (164 us - 1.96 ms) | 96.7 us (94.5 us - 134 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 46.9 ms | 4.14 ms (4.09 ms - 4.6 ms) | 205 us (149 us - 466 us) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem | 3.36 ms | 1.93 ms (1.83 ms - 1.97 ms) | 1.1 ms (1.08 ms - 1.1 ms) |
| rotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 863 us | 543 us (487 us - 1.41 ms) | 317 us (311 us - 390 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 72.1 ms | 21.3 ms (20.7 ms - 21.6 ms) | 264 us (243 us - 664 us) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem | 6.88 ms | 4.09 ms (3.98 ms - 4.17 ms) | 2.34 ms (2.31 ms - 2.75 ms) |
| rotated-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 1.89 ms | 1.23 ms (1.18 ms - 1.34 ms) | 735 us (699 us - 761 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | frame_compile | 166 ms | 117 ms (115 ms - 122 ms) | 517 us (477 us - 894 us) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem | 12.5 ms | 7.49 ms (7.37 ms - 8.32 ms) | 4.27 ms (4.06 ms - 5.09 ms) |
| rotated-L11-r11-d3-dep1-p0.001-fresh | dem_compile | 3.2 ms | 2.39 ms (2.3 ms - 5.96 ms) | 1.21 ms (1.18 ms - 1.25 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 355 ms | 303 ms (294 ms - 313 ms) | 763 us (729 us - 1.23 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem | 22.4 ms | 17.8 ms (17.1 ms - 18.1 ms) | 10 ms (9.88 ms - 11.8 ms) |
| rotated-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 6.34 ms | 5.97 ms (5.55 ms - 6.3 ms) | 2.9 ms (2.8 ms - 2.94 ms) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 2.78 ms | 290 us (252 us - 337 us) | 61.9 us (51.8 us - 415 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem | 334 us | 50.5 us (48.9 us - 62.8 us) | 18.2 us (16.5 us - 51.9 us) |
| repetition-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 147 us | 12 us (11.2 us - 13.3 us) | 7.72 us (7.4 us - 8.36 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 3.17 ms | 360 us (313 us - 363 us) | 73.2 us (54.5 us - 421 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem | 497 us | 96.9 us (93.3 us - 107 us) | 42.7 us (40.9 us - 50.5 us) |
| repetition-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 178 us | 16.8 us (15.2 us - 30.2 us) | 12.5 us (12.4 us - 13.1 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | frame_compile | 45.6 ms | 339 us (331 us - 442 us) | 76.5 us (65.9 us - 530 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem | 842 us | 271 us (264 us - 295 us) | 140 us (135 us - 163 us) |
| repetition-L9-r9-d3-dep1-p0.001-fresh | dem_compile | 240 us | 43.6 us (39.2 us - 45.2 us) | 25.6 us (24.8 us - 26 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | frame_compile | 46.1 ms | 801 us (741 us - 867 us) | 121 us (74.5 us - 395 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem | 1.3 ms | 607 us (596 us - 646 us) | 270 us (264 us - 309 us) |
| repetition-L13-r13-d3-dep1-p0.001-fresh | dem_compile | 220 us | 62.5 us (59.9 us - 73.7 us) | 35.1 us (34.2 us - 36.1 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | frame_compile | 47.3 ms | 1.77 ms (1.75 ms - 1.83 ms) | 105 us (91.2 us - 476 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem | 1.85 ms | 1.04 ms (1.03 ms - 1.06 ms) | 536 us (488 us - 945 us) |
| repetition-L17-r17-d3-dep1-p0.001-fresh | dem_compile | 354 us | 172 us (164 us - 212 us) | 71 us (70.6 us - 71.2 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | frame_compile | 55.4 ms | 5.63 ms (5.55 ms - 5.81 ms) | 181 us (154 us - 489 us) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem | 3.53 ms | 2.18 ms (2.15 ms - 2.27 ms) | 1.17 ms (1.14 ms - 1.5 ms) |
| repetition-L25-r25-d3-dep1-p0.001-fresh | dem_compile | 696 us | 361 us (309 us - 2.04 ms) | 135 us (119 us - 168 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | frame_compile | 3.37 ms | 541 us (493 us - 561 us) | 79.2 us (66.7 us - 437 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem | 697 us | 226 us (211 us - 248 us) | 110 us (107 us - 148 us) |
| unrotated-L3-r3-d3-dep1-p0.001-fresh | dem_compile | 192 us | 44.8 us (42.2 us - 47 us) | 34 us (33.2 us - 34.8 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | frame_compile | 46 ms | 1.98 ms (1.78 ms - 3.45 ms) | 132 us (117 us - 499 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem | 2.21 ms | 1.13 ms (1.09 ms - 1.14 ms) | 650 us (592 us - 841 us) |
| unrotated-L5-r5-d3-dep1-p0.001-fresh | dem_compile | 548 us | 267 us (261 us - 274 us) | 133 us (132 us - 181 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | frame_compile | 64.8 ms | 13.8 ms (13.7 ms - 13.9 ms) | 229 us (217 us - 595 us) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem | 6.56 ms | 3.68 ms (3.58 ms - 3.92 ms) | 2.12 ms (2.01 ms - 2.43 ms) |
| unrotated-L7-r7-d3-dep1-p0.001-fresh | dem_compile | 1.85 ms | 1.33 ms (1.14 ms - 4.95 ms) | 730 us (674 us - 778 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | frame_compile | 476 ms | 958 us (911 us - 1.02 ms) | 127 us (101 us - 439 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem | 1.46 ms | 739 us (720 us - 888 us) | 350 us (323 us - 402 us) |
| rotated-L5-r5-d5-dep1-p0.001-fresh | dem_compile | 371 us | 174 us (165 us - 212 us) | 78.7 us (78.3 us - 134 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | frame_compile | 33 ms | 907 us (814 us - 919 us) | 104 us (92.9 us - 401 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem | 1.41 ms | 679 us (658 us - 716 us) | 356 us (326 us - 427 us) |
| rotated-L5-r5-d7-dep1-p0.001-fresh | dem_compile | 382 us | 161 us (153 us - 201 us) | 79.6 us (78.1 us - 112 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | frame_compile | 29.8 ms | 759 us (741 us - 848 us) | 106 us (94.8 us - 408 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem | 1.47 ms | 687 us (669 us - 821 us) | 372 us (332 us - 449 us) |
| rotated-L5-r5-d11-dep1-p0.001-fresh | dem_compile | 357 us | 157 us (151 us - 193 us) | 78.9 us (78.1 us - 83.2 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | frame_compile | 28.1 ms | 791 us (738 us - 813 us) | 107 us (94.3 us - 441 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem | 1.38 ms | 682 us (634 us - 713 us) | 369 us (330 us - 394 us) |
| rotated-L5-r5-d13-dep1-p0.001-fresh | dem_compile | 357 us | 155 us (152 us - 167 us) | 81.1 us (79.6 us - 121 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | frame_compile | 28.7 ms | 750 us (729 us - 815 us) | 107 us (92.9 us - 435 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem | 1.42 ms | 638 us (632 us - 764 us) | 495 us (351 us - 604 us) |
| rotated-L5-r5-d31-dep1-p0.001-fresh | dem_compile | 478 us | 176 us (169 us - 463 us) | 79.7 us (77.6 us - 123 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | frame_compile | 29.2 ms | 799 us (785 us - 837 us) | 127 us (98.5 us - 407 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem | 1.39 ms | 796 us (705 us - 990 us) | 819 us (440 us - 941 us) |
| rotated-L5-r5-d127-dep1-p0.001-fresh | dem_compile | 456 us | 227 us (176 us - 595 us) | 124 us (97.7 us - 270 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | frame_compile | 447 ms | 798 us (783 us - 866 us) | 130 us (113 us - 417 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem | 1.46 ms | 677 us (669 us - 712 us) | 335 us (330 us - 360 us) |
| rotated-L5-r5-d257-dep1-p0.001-fresh | dem_compile | 380 us | 157 us (153 us - 202 us) | 77.5 us (76.7 us - 124 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | frame_compile | 29.1 ms | 822 us (804 us - 862 us) | 148 us (103 us - 413 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem | 1.4 ms | 701 us (688 us - 762 us) | 370 us (347 us - 394 us) |
| rotated-L5-r5-d1031-dep1-p0.001-fresh | dem_compile | 335 us | 156 us (154 us - 200 us) | 77.6 us (76.6 us - 118 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | frame_compile | 439 ms | 859 us (816 us - 901 us) | 124 us (108 us - 445 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem | 1.48 ms | 690 us (661 us - 714 us) | 371 us (359 us - 418 us) |
| rotated-L5-r5-d65537-dep1-p0.001-fresh | dem_compile | 324 us | 162 us (157 us - 202 us) | 76.4 us (75.5 us - 113 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | frame_compile | 29.8 ms | 831 us (811 us - 872 us) | 115 us (101 us - 456 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem | 1.5 ms | 729 us (719 us - 759 us) | 393 us (370 us - 420 us) |
| rotated-L5-r5-d1000003-dep1-p0.001-fresh | dem_compile | 375 us | 198 us (171 us - 209 us) | 95.7 us (94.4 us - 136 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | frame_compile | 29.3 ms | 885 us (866 us - 954 us) | 149 us (132 us - 490 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem | 1.44 ms | 774 us (768 us - 803 us) | 440 us (416 us - 477 us) |
| rotated-L5-r5-d2147483629-dep1-p0.001-fresh | dem_compile | 555 us | 288 us (213 us - 668 us) | 125 us (109 us - 155 us) |
