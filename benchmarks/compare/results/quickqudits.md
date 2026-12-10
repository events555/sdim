## sdim against QuickQudits at prime d

Run 2026-12-10T22:00:13 to 2026-12-10T22:53:46: AMD EPYC 9V74 80-Core Processor, 2 cores, 7641 MB, Python 3.12.3; load average 4.6/6.1/5.9 at the start and 3.3/3.0/3.7 at the end; 1 thread(s) per tool; timeout 600.0 s per cell.
- quickqudits: llvmlite 0.50.0, matplotlib 3.11.2, numba 0.68.1, numpy 2.5.5, quickqudits 1.0.1
- sdim: numba 0.68.1, numpy 2.5.5, pymatching 2.4.0, sdim 1.4.0 (checkout), sdim_commit 0b1879c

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
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference
  (as each sdim call runs a reference shot), and returns int64 (shots, qudits) arrays; shots per call
  are capped so that a call stays within about 40% of the memory limit. For both tools the per-shot
  times therefore hold that reference run spread over the batch (at least `min_batch` = 4096 shots
  and 1 s per call), which is a large part of the per-shot time at the largest L.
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

Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the same circuits: for detectors and the observable (`stats_frame`) and for the measurement records (`stats_measure`, record k is the k-th M of the circuit on both sides), every column's non-zero rate, every pair's joint non-zero rate and, for d <= 16, every non-zero value of every column. `threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over all `tests`; `mean z^2` is near 1 when the two agree (it is lower when many tests are on rates near 0 or 1). `resolution` is the standard error of the difference of a rate at the median rate, so a difference of about threshold x resolution would be detected.

| circuit | statistics | verdict | tests | max abs z | threshold | mean z^2 | shots each | median rate | resolution |
|---|---|---|---|---|---|---|---|---|---|
| repetition L=3 d=3 dep1 p=0.01 | detectors | agree | 63 | 3.19 | 4.32 | 1.12 | 300,000 | 0.0741 | 6.8e-04 |
| repetition L=3 d=3 dep1 p=0.01 | measurements | agree | 63 | 1.82 | 4.32 | 0.49 | 300,000 | 0.0825 | 7.1e-04 |
| repetition L=3 d=3 biased(10) p=0.01 | detectors | agree | 63 | 2.99 | 4.32 | 1.48 | 300,000 | 0.0439 | 5.3e-04 |
| repetition L=3 d=3 biased(10) p=0.01 | measurements | agree | 63 | 2.90 | 4.32 | 2.38 | 300,000 | 0.0433 | 5.3e-04 |
| rotated L=3 d=3 dep1 p=0.01 | detectors | agree | 375 | 3.08 | 4.69 | 0.80 | 300,000 | 0.1487 | 9.2e-04 |
| rotated L=3 d=3 dep1 p=0.01 | measurements | agree | 627 | 3.24 | 4.80 | 1.16 | 300,000 | 0.6662 | 1.2e-03 |
| rotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 375 | 3.73 | 4.69 | 1.09 | 300,000 | 0.0679 | 6.5e-04 |
| rotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 627 | 3.52 | 4.80 | 0.93 | 300,000 | 0.6660 | 1.2e-03 |
| unrotated L=3 d=3 dep1 p=0.01 | detectors | agree | 777 | 2.68 | 4.84 | 0.73 | 300,000 | 0.1722 | 9.7e-04 |
| unrotated L=3 d=3 dep1 p=0.01 | measurements | agree | 1,323 | 3.57 | 4.95 | 0.97 | 300,000 | 0.6662 | 1.2e-03 |
| unrotated L=3 d=3 biased(10) p=0.01 | detectors | agree | 777 | 2.88 | 4.84 | 0.91 | 300,000 | 0.0662 | 6.4e-04 |
| unrotated L=3 d=3 biased(10) p=0.01 | measurements | agree | 1,323 | 3.22 | 4.95 | 1.15 | 300,000 | 0.6659 | 1.2e-03 |
| repetition L=3 d=5 dep1 p=0.01 | detectors | agree | 81 | 2.63 | 4.37 | 0.95 | 100,000 | 0.0787 | 1.2e-03 |
| repetition L=3 d=5 dep1 p=0.01 | measurements | agree | 81 | 2.16 | 4.37 | 0.91 | 100,000 | 0.0904 | 1.3e-03 |
| repetition L=3 d=5 biased(10) p=0.01 | detectors | agree | 81 | 2.84 | 4.37 | 1.36 | 100,000 | 0.0436 | 9.1e-04 |
| repetition L=3 d=5 biased(10) p=0.01 | measurements | agree | 81 | 2.86 | 4.37 | 1.48 | 100,000 | 0.0437 | 9.1e-04 |
| rotated L=3 d=5 dep1 p=0.01 | detectors | agree | 425 | 3.08 | 4.72 | 0.90 | 100,000 | 0.1640 | 1.7e-03 |
| rotated L=3 d=5 dep1 p=0.01 | measurements | agree | 693 | 2.83 | 4.82 | 0.88 | 100,000 | 0.7993 | 1.8e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 425 | 3.87 | 4.72 | 1.07 | 100,000 | 0.0680 | 1.1e-03 |
| rotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 693 | 3.03 | 4.82 | 0.91 | 100,000 | 0.7997 | 1.8e-03 |
| unrotated L=3 d=5 dep1 p=0.01 | detectors | agree | 851 | 3.57 | 4.86 | 0.94 | 100,000 | 0.1895 | 1.8e-03 |
| unrotated L=3 d=5 dep1 p=0.01 | measurements | agree | 1,421 | 3.23 | 4.96 | 1.12 | 100,000 | 0.7994 | 1.8e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | detectors | agree | 851 | 3.16 | 4.86 | 0.93 | 100,000 | 0.0670 | 1.1e-03 |
| unrotated L=3 d=5 biased(10) p=0.01 | measurements | agree | 1,421 | 3.10 | 4.96 | 0.87 | 100,000 | 0.8000 | 1.8e-03 |
| repetition L=3 d=7 dep1 p=0.01 | detectors | agree | 99 | 2.36 | 4.41 | 0.98 | 100,000 | 0.0810 | 1.2e-03 |
| repetition L=3 d=7 dep1 p=0.01 | measurements | agree | 99 | 2.21 | 4.41 | 0.89 | 100,000 | 0.0940 | 1.3e-03 |
| repetition L=3 d=7 biased(10) p=0.01 | detectors | agree | 99 | 3.25 | 4.41 | 1.37 | 100,000 | 0.0436 | 9.1e-04 |
| repetition L=3 d=7 biased(10) p=0.01 | measurements | agree | 99 | 2.89 | 4.41 | 1.40 | 100,000 | 0.0437 | 9.1e-04 |
| rotated L=3 d=7 dep1 p=0.01 | detectors | agree | 475 | 3.06 | 4.74 | 0.91 | 100,000 | 0.1704 | 1.7e-03 |
| rotated L=3 d=7 dep1 p=0.01 | measurements | agree | 759 | 2.77 | 4.84 | 0.92 | 100,000 | 0.8573 | 1.6e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 475 | 4.00 | 4.74 | 1.09 | 100,000 | 0.0682 | 1.1e-03 |
| rotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 759 | 2.64 | 4.84 | 0.98 | 100,000 | 0.8568 | 1.6e-03 |
| unrotated L=3 d=7 dep1 p=0.01 | detectors | agree | 925 | 3.37 | 4.88 | 0.96 | 100,000 | 0.1983 | 1.8e-03 |
| unrotated L=3 d=7 dep1 p=0.01 | measurements | agree | 1,519 | 3.34 | 4.97 | 1.19 | 100,000 | 0.8565 | 1.6e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | detectors | agree | 925 | 3.05 | 4.88 | 0.93 | 100,000 | 0.0672 | 1.1e-03 |
| unrotated L=3 d=7 biased(10) p=0.01 | measurements | agree | 1,519 | 2.90 | 4.97 | 0.83 | 100,000 | 0.8564 | 1.6e-03 |
| rotated L=5 d=3 dep1 p=0.01 | detectors | agree | 7,623 | 4.26 | 5.28 | 1.06 | 100,000 | 0.2099 | 1.8e-03 |
| rotated L=5 d=3 dep1 p=0.01 | measurements | agree | 10,875 | 3.85 | 5.34 | 1.10 | 100,000 | 0.6658 | 2.1e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | detectors | agree | 7,865 | 3.86 | 5.28 | 1.13 | 100,000 | 0.0710 | 1.1e-03 |
| rotated L=5 d=5 biased(10) p=0.01 | measurements | agree | 11,165 | 3.93 | 5.35 | 1.25 | 100,000 | 0.7991 | 1.8e-03 |
| unrotated L=5 d=7 dep1 p=0.01 | detectors | agree | 21,507 | 4.81 | 5.46 | 1.05 | 100,000 | 0.2323 | 1.9e-03 |
| unrotated L=5 d=7 dep1 p=0.01 | measurements | agree | 30,607 | 3.69 | 5.53 | 1.04 | 100,000 | 0.8561 | 1.6e-03 |
| repetition L=5 d=3 biased(10) p=0.01 | detectors | agree | 375 | 3.27 | 4.69 | 1.06 | 100,000 | 0.0466 | 9.4e-04 |
| repetition L=5 d=3 biased(10) p=0.01 | measurements | agree | 375 | 2.15 | 4.69 | 0.70 | 100,000 | 0.0483 | 9.6e-04 |
| rotated L=3 d=257 dep1 p=0.01 | detectors | agree | 325 | 3.45 | 4.67 | 1.01 | 100,000 | 0.1900 | 1.8e-03 |
| rotated L=3 d=257 dep1 p=0.01 | measurements | agree | 561 | 2.51 | 4.78 | 1.10 | 100,000 | 0.9960 | 2.8e-04 |
| rotated L=3 d=257 biased(10) p=0.01 | detectors | agree | 325 | 3.77 | 4.67 | 0.96 | 100,000 | 0.0686 | 1.1e-03 |
| rotated L=3 d=257 biased(10) p=0.01 | measurements | agree | 561 | 2.05 | 4.78 | 0.78 | 100,000 | 0.9960 | 2.8e-04 |
| rotated L=3 d=1031 dep1 p=0.01 | detectors | agree | 325 | 4.06 | 4.67 | 1.10 | 100,000 | 0.1903 | 1.8e-03 |
| rotated L=3 d=1031 dep1 p=0.01 | measurements | agree | 561 | 3.20 | 4.78 | 1.24 | 100,000 | 0.9990 | 1.4e-04 |
| rotated L=3 d=1031 biased(10) p=0.01 | detectors | agree | 325 | 3.77 | 4.67 | 0.96 | 100,000 | 0.0686 | 1.1e-03 |
| rotated L=3 d=1031 biased(10) p=0.01 | measurements | agree | 561 | 2.62 | 4.78 | 0.97 | 100,000 | 0.9989 | 1.5e-04 |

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

Measurement records of the noiseless circuits (which outcomes are random, and their pairwise correlations; histograms for d <= 16), sdim against QuickQudits:

| circuit | verdict | tests | max abs z | threshold | shots each |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | agree | 285 | 2.11 | 4.64 | 20,000 |
| rotated L=3 d=65537 none | agree | 243 | 1.73 | 4.61 | 20,000 |
| rotated L=3 d=1000003 none | agree | 243 | 0.00 | 4.61 | 20,000 |
| rotated L=3 d=2147483629 none | agree | 243 | 0.00 | 4.61 | 20,000 |
| repetition L=3 d=65537 none | agree | 9 | 0.00 | 3.86 | 20,000 |
| unrotated L=3 d=65537 none | agree | 514 | 1.41 | 4.76 | 20,000 |
| repetition L=3 d=1000003 none | agree | 9 | 0.00 | 3.86 | 20,000 |
| unrotated L=3 d=1000003 none | agree | 514 | 0.00 | 4.76 | 20,000 |
| repetition L=3 d=2147483629 none | agree | 9 | 0.00 | 3.86 | 20,000 |
| unrotated L=3 d=2147483629 none | agree | 514 | 0.00 | 4.76 | 20,000 |
| rotated L=7 d=65537 none | agree | 23,821 | 1.41 | 5.48 | 20,000 |
| rotated L=7 d=1000003 none | agree | 23,821 | 1.41 | 5.48 | 20,000 |
| rotated L=7 d=2147483629 none | agree | 23,821 | 0.00 | 5.48 | 20,000 |

The QuickQudits build step checked the translation op by op and the gate conventions in 49 of 49 circuits it built.

### Speed against L (d = 3, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 568 us (560 us - 4.99 ms) | 270 us (265 us - 8.34 ms) | 0.475 |
| rotated L=5 d=3 dep1 p=0.001 | 5.9 ms (1.64 ms - 8.92 ms) | 1.09 ms (1.05 ms - 5.1 ms) | 0.184 |
| rotated L=7 d=3 dep1 p=0.001 | 12.5 ms (11.9 ms - 18.3 ms) | 7.31 ms (3.4 ms - 7.87 ms) | 0.585 |
| rotated L=9 d=3 dep1 p=0.001 | 29.7 ms (16.7 ms - 232 ms) | 13.8 ms (7.83 ms - 71.2 ms) | 0.463 |
| rotated L=11 d=3 dep1 p=0.001 | 40.2 ms (36.3 ms - 319 ms) | 49.3 ms (20 ms - 138 ms) | 1.23 |
| rotated L=13 d=3 dep1 p=0.001 | 153 ms (84.1 ms - 274 ms) | 74.2 ms (30.4 ms - 106 ms) | 0.484 |
| repetition L=3 d=3 dep1 p=0.001 | 238 us (226 us - 262 us) | 95.9 us (93.9 us - 109 us) | 0.403 |
| repetition L=5 d=3 dep1 p=0.001 | 442 us (439 us - 4.56 ms) | 189 us (177 us - 4.7 ms) | 0.428 |
| repetition L=9 d=3 dep1 p=0.001 | 1.04 ms (1.04 ms - 1.3 ms) | 473 us (460 us - 486 us) | 0.454 |
| repetition L=13 d=3 dep1 p=0.001 | 1.84 ms (1.81 ms - 9.51 ms) | 911 us (898 us - 932 us) | 0.496 |
| repetition L=17 d=3 dep1 p=0.001 | 6.87 ms (2.86 ms - 6.94 ms) | 1.78 ms (1.66 ms - 5.7 ms) | 0.259 |
| repetition L=25 d=3 dep1 p=0.001 | 13.6 ms (9.87 ms - 148 ms) | 8.15 ms (7.84 ms - 10.7 ms) | 0.601 |
| unrotated L=3 d=3 dep1 p=0.001 | 728 us (697 us - 1.24 ms) | 420 us (384 us - 458 us) | 0.577 |
| unrotated L=5 d=3 dep1 p=0.001 | 10.5 ms (2.56 ms - 10.7 ms) | 6 ms (2.03 ms - 6.24 ms) | 0.57 |
| unrotated L=7 d=3 dep1 p=0.001 | 12.7 ms (11.1 ms - 152 ms) | 14.2 ms (10.2 ms - 66.7 ms) | 1.12 |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 378 us (356 us - 496 us) | 6.58 ms (2.41 ms - 10.6 ms) | 17.4 |
| rotated L=5 d=3 dep1 p=0.001 | 3.46 ms (1.33 ms - 5.62 ms) | 34.5 ms (31.1 ms - 36.8 ms) | 9.97 |
| rotated L=7 d=3 dep1 p=0.001 | 16.9 ms (12.8 ms - 20.9 ms) | 74.5 ms (52 ms - 122 ms) | 4.42 |
| rotated L=9 d=3 dep1 p=0.001 | 50.4 ms (48.9 ms - 224 ms) | 225 ms (200 ms - 398 ms) | 4.46 |
| rotated L=11 d=3 dep1 p=0.001 | 150 ms (130 ms - 156 ms) | 1.29 s (1.04 s - 1.64 s) | 8.62 |
| rotated L=13 d=3 dep1 p=0.001 | 250 ms (212 ms - 292 ms) | 1.98 s (1.89 s - 2.09 s) | 7.9 |
| repetition L=3 d=3 dep1 p=0.001 | 132 us (122 us - 184 us) | 473 us (447 us - 4.62 ms) | 3.57 |
| repetition L=5 d=3 dep1 p=0.001 | 265 us (261 us - 303 us) | 1.39 ms (1.34 ms - 1.45 ms) | 5.24 |
| repetition L=9 d=3 dep1 p=0.001 | 491 us (478 us - 528 us) | 9.02 ms (8.99 ms - 13.1 ms) | 18.4 |
| repetition L=13 d=3 dep1 p=0.001 | 920 us (888 us - 4.94 ms) | 11.6 ms (11.4 ms - 22 ms) | 12.6 |
| repetition L=17 d=3 dep1 p=0.001 | 1.68 ms (1.62 ms - 5.72 ms) | 46.1 ms (43.7 ms - 47.6 ms) | 27.5 |
| repetition L=25 d=3 dep1 p=0.001 | 30.2 ms (25.8 ms - 42.1 ms) | 160 ms (156 ms - 209 ms) | 5.32 |
| unrotated L=3 d=3 dep1 p=0.001 | 558 us (513 us - 4.61 ms) | 8.03 ms (7.68 ms - 12.1 ms) | 14.4 |
| unrotated L=5 d=3 dep1 p=0.001 | 10.5 ms (2.55 ms - 10.6 ms) | 59.1 ms (53.2 ms - 62.9 ms) | 5.64 |
| unrotated L=7 d=3 dep1 p=0.001 | 43.7 ms (39.2 ms - 44.6 ms) | 266 ms (263 ms - 271 ms) | 6.1 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.76 ms (2.54 ms - 8.52 ms) | 23.5 ms (17.1 ms - 27 ms) | 3.49 |
| rotated L=5 d=3 dep1 p=0.001 | 21.4 ms (14.2 ms - 33.4 ms) | 96.4 ms (92.5 ms - 122 ms) | 4.5 |
| rotated L=7 d=3 dep1 p=0.001 | 79.2 ms (66.9 ms - 103 ms) | 288 ms (173 ms - 318 ms) | 3.63 |
| rotated L=9 d=3 dep1 p=0.001 | 138 ms (123 ms - 303 ms) | 560 ms (480 ms - 860 ms) | 4.06 |
| rotated L=11 d=3 dep1 p=0.001 | 296 ms (249 ms - 345 ms) | 1.86 s (1.81 s - 1.94 s) | 6.28 |
| rotated L=13 d=3 dep1 p=0.001 | 540 ms (322 ms - 715 ms) | 3.33 s (2.26 s - 3.85 s) | 6.17 |
| repetition L=3 d=3 dep1 p=0.001 | 1.04 ms (958 us - 5.85 ms) | 1.52 ms (1.43 ms - 5.53 ms) | 1.45 |
| repetition L=5 d=3 dep1 p=0.001 | 1.83 ms (1.81 ms - 1.91 ms) | 4.28 ms (4.22 ms - 11.2 ms) | 2.34 |
| repetition L=9 d=3 dep1 p=0.001 | 4.57 ms (4.53 ms - 4.68 ms) | 30.7 ms (25 ms - 34.6 ms) | 6.71 |
| repetition L=13 d=3 dep1 p=0.001 | 17.2 ms (14.8 ms - 21.1 ms) | 55.9 ms (32 ms - 69.9 ms) | 3.25 |
| repetition L=17 d=3 dep1 p=0.001 | 31.7 ms (28.2 ms - 32.6 ms) | 123 ms (121 ms - 125 ms) | 3.89 |
| repetition L=25 d=3 dep1 p=0.001 | 51.7 ms (34.6 ms - 70.3 ms) | 404 ms (381 ms - 599 ms) | 7.8 |
| unrotated L=3 d=3 dep1 p=0.001 | 7.45 ms (3.23 ms - 9.63 ms) | 23.7 ms (21.6 ms - 23.8 ms) | 3.18 |
| unrotated L=5 d=3 dep1 p=0.001 | 30.8 ms (26.7 ms - 33.9 ms) | 142 ms (73.5 ms - 202 ms) | 4.59 |
| unrotated L=7 d=3 dep1 p=0.001 | 97.7 ms (48.9 ms - 102 ms) | 580 ms (517 ms - 632 ms) | 5.94 |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 460 ns (431 ns - 474 ns) | 27.1 us (20.5 us - 31 us) | 58.8 |
| rotated L=5 d=3 dep1 p=0.001 | 2.38 us (2.26 us - 2.77 us) | 122 us (111 us - 131 us) | 51.5 |
| rotated L=7 d=3 dep1 p=0.001 | 10.2 us (8.96 us - 11.6 us) | 341 us (238 us - 367 us) | 33.3 |
| rotated L=9 d=3 dep1 p=0.001 | 15.2 us (12.1 us - 16.4 us) | 669 us (575 us - 781 us) | 44.1 |
| rotated L=11 d=3 dep1 p=0.001 | 37.4 us (35.9 us - 46.3 us) | 1.96 ms (1.77 ms - 2.17 ms) | 52.3 |
| rotated L=13 d=3 dep1 p=0.001 | 62.9 us (52.1 us - 73.9 us) | 2.47 ms (1.96 ms - 2.79 ms) | 39.3 |
| repetition L=3 d=3 dep1 p=0.001 | 71.3 ns (66.5 ns - 74.5 ns) | 2.7 us (2.62 us - 3.14 us) | 37.8 |
| repetition L=5 d=3 dep1 p=0.001 | 190 ns (96.2 ns - 207 ns) | 10.7 us (10.1 us - 11.3 us) | 56.3 |
| repetition L=9 d=3 dep1 p=0.001 | 511 ns (461 ns - 555 ns) | 22.8 us (18.5 us - 37.8 us) | 44.7 |
| repetition L=13 d=3 dep1 p=0.001 | 1.53 us (1.47 us - 1.55 us) | 58.9 us (54.6 us - 61.7 us) | 38.4 |
| repetition L=17 d=3 dep1 p=0.001 | 2.92 us (2.74 us - 2.95 us) | 153 us (144 us - 185 us) | 52.3 |
| repetition L=25 d=3 dep1 p=0.001 | 8.67 us (6.77 us - 8.83 us) | 457 us (436 us - 492 us) | 52.7 |
| unrotated L=3 d=3 dep1 p=0.001 | 799 ns (760 ns - 932 ns) | 36.1 us (30.2 us - 37.2 us) | 45.2 |
| unrotated L=5 d=3 dep1 p=0.001 | 4.1 us (3.69 us - 4.59 us) | 191 us (188 us - 196 us) | 46.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 15.1 us (12.6 us - 15.2 us) | 682 us (625 us - 803 us) | 45.2 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 499 ns (462 ns - 568 ns) | 22.9 us (20.9 us - 28.1 us) | 45.8 |
| rotated L=5 d=3 dep1 p=0.001 | 3.32 us (2.67 us - 3.57 us) | 124 us (113 us - 150 us) | 37.4 |
| rotated L=7 d=3 dep1 p=0.001 | 6.23 us (5.5 us - 8.56 us) | 337 us (288 us - 451 us) | 54.1 |
| rotated L=9 d=3 dep1 p=0.001 | 18.1 us (14.1 us - 18.6 us) | 705 us (642 us - 804 us) | 38.9 |
| rotated L=11 d=3 dep1 p=0.001 | 36.7 us (28.1 us - 40 us) | 1.35 ms (1.23 ms - 1.46 ms) | 36.8 |
| rotated L=13 d=3 dep1 p=0.001 | 65.7 us (54.5 us - 72.3 us) | 3.3 ms (3.14 ms - 3.6 ms) | 50.2 |
| repetition L=3 d=3 dep1 p=0.001 | 77.2 ns (50.9 ns - 103 ns) | 2.6 us (2.46 us - 2.66 us) | 33.7 |
| repetition L=5 d=3 dep1 p=0.001 | 151 ns (117 ns - 197 ns) | 9.55 us (8.56 us - 10.9 us) | 63.4 |
| repetition L=9 d=3 dep1 p=0.001 | 619 ns (579 ns - 639 ns) | 25 us (22.3 us - 38.6 us) | 40.5 |
| repetition L=13 d=3 dep1 p=0.001 | 1.47 us (1.17 us - 1.75 us) | 76.1 us (71 us - 78.6 us) | 51.7 |
| repetition L=17 d=3 dep1 p=0.001 | 3.1 us (3.05 us - 3.21 us) | 178 us (168 us - 195 us) | 57.6 |
| repetition L=25 d=3 dep1 p=0.001 | 10.8 us (10.3 us - 12.2 us) | 381 us (337 us - 440 us) | 35.3 |
| unrotated L=3 d=3 dep1 p=0.001 | 841 ns (714 ns - 945 ns) | 38.5 us (36 us - 45.4 us) | 45.8 |
| unrotated L=5 d=3 dep1 p=0.001 | 3.93 us (3.79 us - 4.71 us) | 187 us (186 us - 203 us) | 47.5 |
| unrotated L=7 d=3 dep1 p=0.001 | 14.8 us (14.2 us - 16.8 us) | 661 us (584 us - 692 us) | 44.6 |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 6.04 ms (2.04 ms - 10.1 ms) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 23.9 ms (15.8 ms - 30.9 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 20.6 ms (20.4 ms - 44 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 45 ms (43.5 ms - 88.6 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 182 ms (85.6 ms - 193 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 237 ms (158 ms - 325 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 875 us (810 us - 4.91 ms) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 1.69 ms (1.64 ms - 5.72 ms) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 3.99 ms (3.97 ms - 4.09 ms) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 7.68 ms (7.6 ms - 15.8 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 26.9 ms (21.5 ms - 33.9 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 79.1 ms (68 ms - 107 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 5.99 ms (4.49 ms - 8.48 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 25 ms (16.3 ms - 29.9 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 75.1 ms (74.9 ms - 75.9 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 325 us (299 us - 365 us) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 996 us (980 us - 9.38 ms) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 2.64 ms (2.6 ms - 6.71 ms) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 17.9 ms (6.88 ms - 19.5 ms) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 22.7 ms (14.6 ms - 24.9 ms) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 18.4 ms (18 ms - 39.5 ms) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 200 us (183 us - 4.26 ms) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 218 us (203 us - 240 us) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 327 us (305 us - 377 us) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 492 us (470 us - 10.6 ms) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 800 us (736 us - 12.8 ms) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.33 ms (1.32 ms - 5.38 ms) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 514 us (432 us - 1.74 ms) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 1.74 ms (1.65 ms - 9.77 ms) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 8.95 ms (6.94 ms - 12.8 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 58.1 ns (51.7 ns - 69.5 ns) | not supported | - |
| rotated L=5 d=3 dep1 p=0.001 | 388 ns (356 ns - 432 ns) | not supported | - |
| rotated L=7 d=3 dep1 p=0.001 | 654 ns (636 ns - 798 ns) | not supported | - |
| rotated L=9 d=3 dep1 p=0.001 | 1.46 us (1.41 us - 1.59 us) | not supported | - |
| rotated L=11 d=3 dep1 p=0.001 | 2.16 us (1.82 us - 3.65 us) | not supported | - |
| rotated L=13 d=3 dep1 p=0.001 | 4.36 us (3.93 us - 4.52 us) | not supported | - |
| repetition L=3 d=3 dep1 p=0.001 | 18.5 ns (17.1 ns - 21.6 ns) | not supported | - |
| repetition L=5 d=3 dep1 p=0.001 | 38.7 ns (35.1 ns - 40.5 ns) | not supported | - |
| repetition L=9 d=3 dep1 p=0.001 | 90.7 ns (75.6 ns - 154 ns) | not supported | - |
| repetition L=13 d=3 dep1 p=0.001 | 196 ns (159 ns - 230 ns) | not supported | - |
| repetition L=17 d=3 dep1 p=0.001 | 497 ns (442 ns - 540 ns) | not supported | - |
| repetition L=25 d=3 dep1 p=0.001 | 1.31 us (1.23 us - 1.42 us) | not supported | - |
| unrotated L=3 d=3 dep1 p=0.001 | 104 ns (101 ns - 116 ns) | not supported | - |
| unrotated L=5 d=3 dep1 p=0.001 | 481 ns (471 ns - 510 ns) | not supported | - |
| unrotated L=7 d=3 dep1 p=0.001 | 1.32 us (1.26 us - 1.36 us) | not supported | - |


### Speed against q (rotated surface code, L = 5, noise dep1, p = 0.001)

**build** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 5.9 ms (1.64 ms - 8.92 ms) | 1.09 ms (1.05 ms - 5.1 ms) | 0.184 |
| rotated L=5 d=5 dep1 p=0.001 | 5.86 ms (1.71 ms - 6.91 ms) | 1.11 ms (1.08 ms - 5.11 ms) | 0.189 |
| rotated L=5 d=7 dep1 p=0.001 | 1.8 ms (1.8 ms - 5.75 ms) | 1.1 ms (1.09 ms - 5.15 ms) | 0.61 |
| rotated L=5 d=11 dep1 p=0.001 | 1.83 ms (1.65 ms - 9.89 ms) | 1.19 ms (1.09 ms - 9.13 ms) | 0.651 |
| rotated L=5 d=13 dep1 p=0.001 | 1.81 ms (1.79 ms - 9.79 ms) | 1.14 ms (1.1 ms - 5.13 ms) | 0.63 |
| rotated L=5 d=31 dep1 p=0.001 | 2.21 ms (1.68 ms - 5.85 ms) | 1.2 ms (1.15 ms - 1.27 ms) | 0.543 |
| rotated L=5 d=127 dep1 p=0.001 | 1.81 ms (1.69 ms - 1.88 ms) | 2.5 ms (2.47 ms - 2.63 ms) | 1.38 |
| rotated L=5 d=257 dep1 p=0.001 | 1.8 ms (1.67 ms - 1.91 ms) | 8.62 ms (8.41 ms - 9.01 ms) | 4.78 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.78 ms (1.66 ms - 1.91 ms) | 300 ms (184 ms - 338 ms) | 169 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.77 ms (1.65 ms - 1.84 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.75 ms (1.62 ms - 1.81 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.74 ms (1.63 ms - 1.87 ms) | memory | - |

**tableau_run** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 3.46 ms (1.33 ms - 5.62 ms) | 34.5 ms (31.1 ms - 36.8 ms) | 9.97 |
| rotated L=5 d=5 dep1 p=0.001 | 1.33 ms (1.27 ms - 6.06 ms) | 31.4 ms (27.3 ms - 34.4 ms) | 23.6 |
| rotated L=5 d=7 dep1 p=0.001 | 1.32 ms (1.28 ms - 5.36 ms) | 32.2 ms (31.7 ms - 36.9 ms) | 24.4 |
| rotated L=5 d=11 dep1 p=0.001 | 1.32 ms (1.26 ms - 1.59 ms) | 40.9 ms (30.8 ms - 51.4 ms) | 31.1 |
| rotated L=5 d=13 dep1 p=0.001 | 1.33 ms (1.26 ms - 3.97 ms) | 16 ms (16 ms - 16.1 ms) | 12.1 |
| rotated L=5 d=31 dep1 p=0.001 | 1.28 ms (1.23 ms - 5.32 ms) | 22.4 ms (18.3 ms - 40.6 ms) | 17.4 |
| rotated L=5 d=127 dep1 p=0.001 | 1.35 ms (1.28 ms - 5.41 ms) | 21.2 ms (21.1 ms - 21.5 ms) | 15.8 |
| rotated L=5 d=257 dep1 p=0.001 | 1.33 ms (1.29 ms - 3.17 ms) | 39 ms (19.9 ms - 49.2 ms) | 29.3 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.33 ms (1.29 ms - 5.29 ms) | 48.7 ms (46 ms - 60.6 ms) | 36.6 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.32 ms (1.29 ms - 1.4 ms) | 24.1 ms (23.9 ms - 24.6 ms) | 18.2 |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.32 ms (1.3 ms - 1.4 ms) | 45.1 ms (32.2 ms - 68.1 ms) | 34.1 |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.37 ms (1.33 ms - 1.42 ms) | 53.5 ms (53.3 ms - 60.9 ms) | 39.1 |

**frame_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 21.4 ms (14.2 ms - 33.4 ms) | 96.4 ms (92.5 ms - 122 ms) | 4.5 |
| rotated L=5 d=5 dep1 p=0.001 | 17.2 ms (17.2 ms - 21.5 ms) | 83.2 ms (80.6 ms - 84.5 ms) | 4.84 |
| rotated L=5 d=7 dep1 p=0.001 | 17.1 ms (17.1 ms - 21 ms) | 61.2 ms (41.2 ms - 116 ms) | 3.57 |
| rotated L=5 d=11 dep1 p=0.001 | 17.3 ms (15.4 ms - 21.3 ms) | 107 ms (86.7 ms - 125 ms) | 6.22 |
| rotated L=5 d=13 dep1 p=0.001 | 18.8 ms (16.8 ms - 22.3 ms) | 59.1 ms (43.3 ms - 84.1 ms) | 3.15 |
| rotated L=5 d=31 dep1 p=0.001 | 9.2 ms (8.97 ms - 14.4 ms) | 105 ms (65.4 ms - 110 ms) | 11.5 |
| rotated L=5 d=127 dep1 p=0.001 | 9.14 ms (9.06 ms - 9.24 ms) | 263 ms (233 ms - 409 ms) | 28.7 |
| rotated L=5 d=257 dep1 p=0.001 | 20.5 ms (17.3 ms - 23.2 ms) | 1.19 s (1.14 s - 1.32 s) | 58.1 |
| rotated L=5 d=1031 dep1 p=0.001 | 9.54 ms (9.16 ms - 13.2 ms) | 18.8 s (17.1 s - 28.5 s) | 1.97e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 9.16 ms (9.14 ms - 9.3 ms) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 9.15 ms (9.03 ms - 9.21 ms) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 9.21 ms (9.07 ms - 17.2 ms) | memory | - |

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 2.38 us (2.26 us - 2.77 us) | 122 us (111 us - 131 us) | 51.5 |
| rotated L=5 d=5 dep1 p=0.001 | 2.14 us (2.14 us - 2.2 us) | 94.9 us (88.5 us - 98.2 us) | 44.3 |
| rotated L=5 d=7 dep1 p=0.001 | 2.14 us (1.87 us - 2.23 us) | 101 us (99.2 us - 109 us) | 47.3 |
| rotated L=5 d=11 dep1 p=0.001 | 2.14 us (2.07 us - 2.15 us) | 124 us (112 us - 143 us) | 58.1 |
| rotated L=5 d=13 dep1 p=0.001 | 1.63 us (1.37 us - 1.83 us) | 81.8 us (70.6 us - 87.1 us) | 50.2 |
| rotated L=5 d=31 dep1 p=0.001 | 1.44 us (1.32 us - 1.54 us) | 88.1 us (70.4 us - 98.9 us) | 61.4 |
| rotated L=5 d=127 dep1 p=0.001 | 1.21 us (1.13 us - 1.61 us) | 145 us (127 us - 237 us) | 120 |
| rotated L=5 d=257 dep1 p=0.001 | 1.8 us (1.63 us - 2.36 us) | 275 us (239 us - 415 us) | 152 |
| rotated L=5 d=1031 dep1 p=0.001 | 1.35 us (1.26 us - 1.5 us) | 3.01 ms (2.79 ms - 4.41 ms) | 2.23e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.06 us (1.04 us - 1.24 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.07 us (1.05 us - 1.23 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.06 us (1.05 us - 1.07 us) | memory | - |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 3.32 us (2.67 us - 3.57 us) | 124 us (113 us - 150 us) | 37.4 |
| rotated L=5 d=5 dep1 p=0.001 | 2.46 us (2.42 us - 2.59 us) | 105 us (96.9 us - 109 us) | 42.5 |
| rotated L=5 d=7 dep1 p=0.001 | 2.3 us (2.28 us - 2.41 us) | 106 us (98.8 us - 116 us) | 46.1 |
| rotated L=5 d=11 dep1 p=0.001 | 2.31 us (2.27 us - 2.32 us) | 119 us (94.2 us - 132 us) | 51.6 |
| rotated L=5 d=13 dep1 p=0.001 | 1.77 us (1.71 us - 2.13 us) | 74.8 us (67.6 us - 78.7 us) | 42.4 |
| rotated L=5 d=31 dep1 p=0.001 | 1.92 us (1.61 us - 2.25 us) | 76.5 us (69.8 us - 94.3 us) | 39.8 |
| rotated L=5 d=127 dep1 p=0.001 | 1.86 us (1.31 us - 2.02 us) | 80 us (62.2 us - 112 us) | 43 |
| rotated L=5 d=257 dep1 p=0.001 | 1.88 us (1.83 us - 2.05 us) | 257 us (244 us - 277 us) | 137 |
| rotated L=5 d=1031 dep1 p=0.001 | 2.54 us (1.36 us - 2.77 us) | 2.87 ms (2.72 ms - 3.01 ms) | 1.13e+03 |
| rotated L=5 d=65537 dep1 p=0.001 | 1.22 us (1.19 us - 1.49 us) | memory | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.31 us (1.2 us - 1.34 us) | memory | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.24 us (1.24 us - 1.28 us) | memory | - |

**dem** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 23.9 ms (15.8 ms - 30.9 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 15.8 ms (11.7 ms - 21.2 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 15.8 ms (13.9 ms - 16.7 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 15.7 ms (13.5 ms - 18.1 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 7.69 ms (7.6 ms - 7.74 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 15.7 ms (13.5 ms - 15.8 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 16 ms (15.4 ms - 20.4 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 11.8 ms (8.06 ms - 16.2 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 15.9 ms (14.2 ms - 21 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 7.81 ms (7.77 ms - 7.87 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.77 ms (7.67 ms - 7.89 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 8.05 ms (7.94 ms - 8.58 ms) | not supported | - |

**dem_compile** (per call; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 996 us (980 us - 9.38 ms) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 1.01 ms (984 us - 5.09 ms) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 1.04 ms (1.01 ms - 3.43 ms) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 1.02 ms (977 us - 8.27 ms) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 1.51 ms (1.45 ms - 1.62 ms) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 1.02 ms (994 us - 5.08 ms) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 993 us (975 us - 1.04 ms) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 1.07 ms (991 us - 3.79 ms) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 3.7 ms (1.01 ms - 5.5 ms) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 1.04 ms (977 us - 1.08 ms) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 1.02 ms (989 us - 1.07 ms) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 1.01 ms (990 us - 1.2 ms) | not supported | - |

**dem_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 dep1 p=0.001 | 388 ns (356 ns - 432 ns) | not supported | - |
| rotated L=5 d=5 dep1 p=0.001 | 284 ns (279 ns - 300 ns) | not supported | - |
| rotated L=5 d=7 dep1 p=0.001 | 277 ns (274 ns - 304 ns) | not supported | - |
| rotated L=5 d=11 dep1 p=0.001 | 275 ns (271 ns - 317 ns) | not supported | - |
| rotated L=5 d=13 dep1 p=0.001 | 159 ns (137 ns - 237 ns) | not supported | - |
| rotated L=5 d=31 dep1 p=0.001 | 237 ns (151 ns - 264 ns) | not supported | - |
| rotated L=5 d=127 dep1 p=0.001 | 224 ns (147 ns - 271 ns) | not supported | - |
| rotated L=5 d=257 dep1 p=0.001 | 312 ns (235 ns - 348 ns) | not supported | - |
| rotated L=5 d=1031 dep1 p=0.001 | 379 ns (291 ns - 426 ns) | not supported | - |
| rotated L=5 d=65537 dep1 p=0.001 | 307 ns (306 ns - 310 ns) | not supported | - |
| rotated L=5 d=1000003 dep1 p=0.001 | 304 ns (299 ns - 318 ns) | not supported | - |
| rotated L=5 d=2147483629 dep1 p=0.001 | 309 ns (306 ns - 432 ns) | not supported | - |


### Sampling against q without noise (rotated, L = 5)

**frame_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 841 ns (827 ns - 957 ns) | 17.4 us (17.3 us - 20.5 us) | 20.7 |
| rotated L=5 d=257 none | 892 ns (876 ns - 908 ns) | 17.7 us (17.5 us - 17.9 us) | 19.8 |
| rotated L=5 d=65537 none | 881 ns (875 ns - 905 ns) | 17.5 us (17.3 us - 17.6 us) | 19.8 |
| rotated L=5 d=1000003 none | 903 ns (871 ns - 958 ns) | 36.6 us (34.3 us - 39.3 us) | 40.5 |
| rotated L=5 d=2147483629 none | 1.97 us (1.87 us - 2.03 us) | 37.9 us (37.2 us - 76.6 us) | 19.2 |

**measure_sample** (per shot; median (min - max) of the repeats; 1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits | quickqudits / sdim |
|---|---|---|---|
| rotated L=5 d=3 none | 1.47 us (988 ns - 1.72 us) | 15.4 us (15.4 us - 15.6 us) | 10.5 |
| rotated L=5 d=257 none | 1.01 us (997 ns - 1.07 us) | 16.5 us (16.3 us - 16.9 us) | 16.4 |
| rotated L=5 d=65537 none | 1.03 us (1.02 us - 1.03 us) | 15.1 us (15.1 us - 15.6 us) | 14.6 |
| rotated L=5 d=1000003 none | 2.39 us (1.6 us - 2.78 us) | 30.4 us (29 us - 35.9 us) | 12.7 |
| rotated L=5 d=2147483629 none | 2.49 us (2.03 us - 4.38 us) | 46.9 us (45.3 us - 50 us) | 18.9 |


### First calls

The first call of each step, timed alone: it holds Numba compilation (or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its first `add_noise_channel`) and first-touch allocation.

**build**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 811 us | 352 ms |
| rotated L=5 d=3 dep1 p=0.001 | 2.47 ms | 241 ms |
| rotated L=7 d=3 dep1 p=0.001 | 17.4 ms | 188 ms |
| rotated L=9 d=3 dep1 p=0.001 | 36.8 ms | 151 ms |
| rotated L=11 d=3 dep1 p=0.001 | 23.5 ms | 225 ms |
| rotated L=13 d=3 dep1 p=0.001 | 78.5 ms | 135 ms |
| repetition L=3 d=3 dep1 p=0.001 | 521 us | 194 ms |
| repetition L=5 d=3 dep1 p=0.001 | 666 us | 176 ms |
| repetition L=9 d=3 dep1 p=0.001 | 1.39 ms | 214 ms |
| repetition L=13 d=3 dep1 p=0.001 | 2.72 ms | 86.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 8.04 ms | 146 ms |
| repetition L=25 d=3 dep1 p=0.001 | 15 ms | 291 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 986 us | 183 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 13.7 ms | 198 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 17.3 ms | 204 ms |

**tableau_run**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 274 ms | 345 ms |
| rotated L=5 d=3 dep1 p=0.001 | 545 ms | 312 ms |
| rotated L=7 d=3 dep1 p=0.001 | 446 ms | 298 ms |
| rotated L=9 d=3 dep1 p=0.001 | 335 ms | 566 ms |
| rotated L=11 d=3 dep1 p=0.001 | 631 ms | 1.57 s |
| rotated L=13 d=3 dep1 p=0.001 | 712 ms | 2.45 s |
| repetition L=3 d=3 dep1 p=0.001 | 215 ms | 251 ms |
| repetition L=5 d=3 dep1 p=0.001 | 172 ms | 172 ms |
| repetition L=9 d=3 dep1 p=0.001 | 183 ms | 226 ms |
| repetition L=13 d=3 dep1 p=0.001 | 393 ms | 175 ms |
| repetition L=17 d=3 dep1 p=0.001 | 334 ms | 210 ms |
| repetition L=25 d=3 dep1 p=0.001 | 435 ms | 663 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 250 ms | 258 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 436 ms | 366 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 431 ms | 573 ms |

**frame_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 53.8 ms | 21.3 ms |
| rotated L=5 d=3 dep1 p=0.001 | 74.7 ms | 92.4 ms |
| rotated L=7 d=3 dep1 p=0.001 | 167 ms | 291 ms |
| rotated L=9 d=3 dep1 p=0.001 | 187 ms | 514 ms |
| rotated L=11 d=3 dep1 p=0.001 | 434 ms | 2.47 s |
| rotated L=13 d=3 dep1 p=0.001 | 777 ms | 3.7 s |
| repetition L=3 d=3 dep1 p=0.001 | 84.1 ms | 1.65 ms |
| repetition L=5 d=3 dep1 p=0.001 | 23.7 ms | 4.46 ms |
| repetition L=9 d=3 dep1 p=0.001 | 116 ms | 31 ms |
| repetition L=13 d=3 dep1 p=0.001 | 64.5 ms | 56.5 ms |
| repetition L=17 d=3 dep1 p=0.001 | 80.1 ms | 125 ms |
| repetition L=25 d=3 dep1 p=0.001 | 133 ms | 456 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 54.6 ms | 23.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 79.5 ms | 152 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 167 ms | 676 ms |

**frame_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 2.45 ms | 23.6 ms |
| rotated L=5 d=3 dep1 p=0.001 | 18 ms | 94.2 ms |
| rotated L=7 d=3 dep1 p=0.001 | 90.1 ms | 312 ms |
| rotated L=9 d=3 dep1 p=0.001 | 126 ms | 627 ms |
| rotated L=11 d=3 dep1 p=0.001 | 276 ms | 1.98 s |
| rotated L=13 d=3 dep1 p=0.001 | 495 ms | 2.6 s |
| repetition L=3 d=3 dep1 p=0.001 | 1.03 ms | 1.51 ms |
| repetition L=5 d=3 dep1 p=0.001 | 1.9 ms | 8.45 ms |
| repetition L=9 d=3 dep1 p=0.001 | 4.56 ms | 27.4 ms |
| repetition L=13 d=3 dep1 p=0.001 | 16.5 ms | 40.4 ms |
| repetition L=17 d=3 dep1 p=0.001 | 29.3 ms | 122 ms |
| repetition L=25 d=3 dep1 p=0.001 | 43.9 ms | 431 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 3.22 ms | 23.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 29.6 ms | 149 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 102 ms | 631 ms |

**measure_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 7.23 ms | 11.5 ms |
| rotated L=5 d=3 dep1 p=0.001 | 19.4 ms | 72.3 ms |
| rotated L=7 d=3 dep1 p=0.001 | 57.4 ms | 263 ms |
| rotated L=9 d=3 dep1 p=0.001 | 125 ms | 507 ms |
| rotated L=11 d=3 dep1 p=0.001 | 317 ms | 2.06 s |
| rotated L=13 d=3 dep1 p=0.001 | 590 ms | 3.08 s |
| repetition L=3 d=3 dep1 p=0.001 | 8.01 ms | 1.63 ms |
| repetition L=5 d=3 dep1 p=0.001 | 4.8 ms | 8.4 ms |
| repetition L=9 d=3 dep1 p=0.001 | 11.2 ms | 32.2 ms |
| repetition L=13 d=3 dep1 p=0.001 | 22.3 ms | 61.9 ms |
| repetition L=17 d=3 dep1 p=0.001 | 34.7 ms | 127 ms |
| repetition L=25 d=3 dep1 p=0.001 | 99.7 ms | 442 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 238 ms | 15.8 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 32.4 ms | 144 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 102 ms | 575 ms |

**dem**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 16 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 34.4 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 45 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 90.1 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 183 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 195 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 10.5 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 16.1 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 10 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 28.3 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 40.8 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 92.3 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 17.4 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 20.2 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 89.4 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 11 ms | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 26.3 ms | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 13.4 ms | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 24.9 ms | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 21.8 ms | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 45.3 ms | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 9.59 ms | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 11.7 ms | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 6.63 ms | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 20.6 ms | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 23.9 ms | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 16.1 ms | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 12.9 ms | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 15.8 ms | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 22.3 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=3 d=3 dep1 p=0.001 | 35.1 us | not supported |
| rotated L=5 d=3 dep1 p=0.001 | 61.8 us | not supported |
| rotated L=7 d=3 dep1 p=0.001 | 91.3 us | not supported |
| rotated L=9 d=3 dep1 p=0.001 | 171 us | not supported |
| rotated L=11 d=3 dep1 p=0.001 | 297 us | not supported |
| rotated L=13 d=3 dep1 p=0.001 | 657 us | not supported |
| repetition L=3 d=3 dep1 p=0.001 | 34.5 us | not supported |
| repetition L=5 d=3 dep1 p=0.001 | 38.8 us | not supported |
| repetition L=9 d=3 dep1 p=0.001 | 39.1 us | not supported |
| repetition L=13 d=3 dep1 p=0.001 | 47.4 us | not supported |
| repetition L=17 d=3 dep1 p=0.001 | 57.9 us | not supported |
| repetition L=25 d=3 dep1 p=0.001 | 88.8 us | not supported |
| unrotated L=3 d=3 dep1 p=0.001 | 40.5 us | not supported |
| unrotated L=5 d=3 dep1 p=0.001 | 75.6 us | not supported |
| unrotated L=7 d=3 dep1 p=0.001 | 171 us | not supported |

**build**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 2.81 ms | 183 ms |
| rotated L=5 d=7 dep1 p=0.001 | 2.51 ms | 202 ms |
| rotated L=5 d=11 dep1 p=0.001 | 8.47 ms | 238 ms |
| rotated L=5 d=13 dep1 p=0.001 | 6.67 ms | 142 ms |
| rotated L=5 d=31 dep1 p=0.001 | 5.79 ms | 127 ms |
| rotated L=5 d=127 dep1 p=0.001 | 2.55 ms | 91.5 ms |
| rotated L=5 d=257 dep1 p=0.001 | 2.64 ms | 249 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 2.45 ms | 622 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 2.53 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 2.59 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 6.69 ms | memory |

**tableau_run**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 417 ms | 263 ms |
| rotated L=5 d=7 dep1 p=0.001 | 423 ms | 322 ms |
| rotated L=5 d=11 dep1 p=0.001 | 463 ms | 270 ms |
| rotated L=5 d=13 dep1 p=0.001 | 453 ms | 164 ms |
| rotated L=5 d=31 dep1 p=0.001 | 272 ms | 185 ms |
| rotated L=5 d=127 dep1 p=0.001 | 308 ms | 244 ms |
| rotated L=5 d=257 dep1 p=0.001 | 251 ms | 167 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 245 ms | 266 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 227 ms | 158 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 194 ms | 294 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 250 ms | 184 ms |

**frame_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 97.4 ms | 84.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 63.9 ms | 95.3 ms |
| rotated L=5 d=11 dep1 p=0.001 | 70.4 ms | 90.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 66.9 ms | 85.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 67.7 ms | 87.4 ms |
| rotated L=5 d=127 dep1 p=0.001 | 53.7 ms | 335 ms |
| rotated L=5 d=257 dep1 p=0.001 | 60.1 ms | 1.25 s |
| rotated L=5 d=1031 dep1 p=0.001 | 46 ms | 19.1 s |
| rotated L=5 d=65537 dep1 p=0.001 | 31.5 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 30.7 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 31.1 ms | memory |

**frame_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 17 ms | 80.5 ms |
| rotated L=5 d=7 dep1 p=0.001 | 17 ms | 82.6 ms |
| rotated L=5 d=11 dep1 p=0.001 | 17.1 ms | 89.6 ms |
| rotated L=5 d=13 dep1 p=0.001 | 18.3 ms | 43.9 ms |
| rotated L=5 d=31 dep1 p=0.001 | 9.03 ms | 57.3 ms |
| rotated L=5 d=127 dep1 p=0.001 | 9.06 ms | 411 ms |
| rotated L=5 d=257 dep1 p=0.001 | 18.9 ms | 1.05 s |
| rotated L=5 d=1031 dep1 p=0.001 | 9.27 ms | 19.5 s |
| rotated L=5 d=65537 dep1 p=0.001 | 13.1 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 8.96 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 13.2 ms | memory |

**measure_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 11.6 ms | 81.2 ms |
| rotated L=5 d=7 dep1 p=0.001 | 21.4 ms | 85.2 ms |
| rotated L=5 d=11 dep1 p=0.001 | 11.4 ms | 85.5 ms |
| rotated L=5 d=13 dep1 p=0.001 | 11.6 ms | 84.4 ms |
| rotated L=5 d=31 dep1 p=0.001 | 11.5 ms | 80.2 ms |
| rotated L=5 d=127 dep1 p=0.001 | 12 ms | 419 ms |
| rotated L=5 d=257 dep1 p=0.001 | 30.9 ms | 813 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 11.6 ms | 13.2 s |
| rotated L=5 d=65537 dep1 p=0.001 | 11.6 ms | memory |
| rotated L=5 d=1000003 dep1 p=0.001 | 12.1 ms | memory |
| rotated L=5 d=2147483629 dep1 p=0.001 | 12 ms | memory |

**dem**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 26.1 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 26.2 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 27.6 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 21.9 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 26.1 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 27.6 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 20.2 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 29.1 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 14.3 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 14.7 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 15.2 ms | not supported |

**dem_compile**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 16.3 ms | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 12.1 ms | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 11.9 ms | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 8.76 ms | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 15.8 ms | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 11.8 ms | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 18.8 ms | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 10.6 ms | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 7.64 ms | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 7.73 ms | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 7.97 ms | not supported |

**dem_sample**, first call (1 thread(s) per tool)

Timings measured on a loaded machine; to be re-run.

| circuit | sdim | quickqudits |
|---|---|---|
| rotated L=5 d=5 dep1 p=0.001 | 53.3 us | not supported |
| rotated L=5 d=7 dep1 p=0.001 | 57.2 us | not supported |
| rotated L=5 d=11 dep1 p=0.001 | 53.8 us | not supported |
| rotated L=5 d=13 dep1 p=0.001 | 67 us | not supported |
| rotated L=5 d=31 dep1 p=0.001 | 55.7 us | not supported |
| rotated L=5 d=127 dep1 p=0.001 | 53.2 us | not supported |
| rotated L=5 d=257 dep1 p=0.001 | 61.8 us | not supported |
| rotated L=5 d=1031 dep1 p=0.001 | 54.6 us | not supported |
| rotated L=5 d=65537 dep1 p=0.001 | 54 us | not supported |
| rotated L=5 d=1000003 dep1 p=0.001 | 54.8 us | not supported |
| rotated L=5 d=2147483629 dep1 p=0.001 | 54.2 us | not supported |


### Tableau run in detail

Timings measured on a loaded machine; to be re-run.

| circuit | qudits | QuickQudits tableau dtype | QuickQudits apply_circuit | QuickQudits measure_all | sdim with the R ops kept |
|---|---|---|---|---|---|
| rotated L=3 d=3 none | 33 | int8 | 137 us | 6.44 ms | 464 us |
| rotated L=3 d=65537 none | 33 | int64 | 129 us | 12 ms | 530 us |
| rotated L=3 d=1000003 none | 33 | int64 | 139 us | 14.7 ms | 498 us |
| rotated L=3 d=2147483629 none | 33 | int64 | 147 us | 18.8 ms | 514 us |
| repetition L=3 d=65537 none | 9 | int64 | 33.9 us | 758 us | 204 us |
| unrotated L=3 d=65537 none | 49 | int64 | 234 us | 12.2 ms | 4.84 ms |
| repetition L=3 d=1000003 none | 9 | int64 | 20.1 us | 6.94 ms | 252 us |
| unrotated L=3 d=1000003 none | 49 | int64 | 244 us | 21 ms | 773 us |
| repetition L=3 d=2147483629 none | 9 | int64 | 28.8 us | 6.66 ms | 255 us |
| unrotated L=3 d=2147483629 none | 49 | int64 | 251 us | 36.6 ms | 795 us |
| rotated L=7 d=65537 none | 385 | int64 | 25.7 ms | 157 ms | 24.2 ms |
| rotated L=7 d=1000003 none | 385 | int64 | 29.8 ms | 225 ms | 22.1 ms |
| rotated L=7 d=2147483629 none | 385 | int64 | 18.1 ms | 398 ms | 18.9 ms |
| rotated L=3 d=3 dep1 p=0.001 | 33 | int8 | 112 us | 10.4 ms | 4.54 ms |
| rotated L=5 d=3 dep1 p=0.001 | 145 | int8 | 1.32 ms | 28.9 ms | 6.98 ms |
| rotated L=7 d=3 dep1 p=0.001 | 385 | int8 | 17.7 ms | 97.1 ms | 29.4 ms |
| rotated L=9 d=3 dep1 p=0.001 | 801 | int8 | 55.8 ms | 167 ms | 56.5 ms |
| rotated L=11 d=3 dep1 p=0.001 | 1,441 | int8 | 383 ms | 681 ms | 398 ms |
| rotated L=13 d=3 dep1 p=0.001 | 2,353 | int8 | 1.13 s | 1.06 s | 308 ms |
| repetition L=3 d=3 dep1 p=0.001 | 9 | int8 | 18.2 us | 427 us | 195 us |
| repetition L=5 d=3 dep1 p=0.001 | 25 | int8 | 50.7 us | 1.31 ms | 328 us |
| repetition L=9 d=3 dep1 p=0.001 | 81 | int8 | 241 us | 8.75 ms | 827 us |
| repetition L=13 d=3 dep1 p=0.001 | 169 | int8 | 4.87 ms | 18.7 ms | 5.91 ms |
| repetition L=17 d=3 dep1 p=0.001 | 289 | int8 | 2.49 ms | 42.2 ms | 12.6 ms |
| repetition L=25 d=3 dep1 p=0.001 | 625 | int8 | 39.9 ms | 125 ms | 46 ms |
| unrotated L=3 d=3 dep1 p=0.001 | 49 | int8 | 203 us | 7.78 ms | 4.75 ms |
| unrotated L=5 d=3 dep1 p=0.001 | 241 | int8 | 7.82 ms | 54.2 ms | 12 ms |
| unrotated L=7 d=3 dep1 p=0.001 | 673 | int8 | 60.5 ms | 236 ms | 49.1 ms |
| rotated L=5 d=5 dep1 p=0.001 | 145 | int8 | 1.32 ms | 30.1 ms | 6.8 ms |
| rotated L=5 d=7 dep1 p=0.001 | 145 | int8 | 1.33 ms | 27.8 ms | 11.6 ms |
| rotated L=5 d=11 dep1 p=0.001 | 145 | int16 | 1.33 ms | 31.3 ms | 7.01 ms |
| rotated L=5 d=13 dep1 p=0.001 | 145 | int16 | 1.31 ms | 29.8 ms | 2.56 ms |
| rotated L=5 d=31 dep1 p=0.001 | 145 | int16 | 1.32 ms | 29.3 ms | 6.62 ms |
| rotated L=5 d=127 dep1 p=0.001 | 145 | int16 | 1.27 ms | 20.1 ms | 2.72 ms |
| rotated L=5 d=257 dep1 p=0.001 | 145 | int32 | 1.4 ms | 18.4 ms | 2.69 ms |
| rotated L=5 d=1031 dep1 p=0.001 | 145 | int32 | 1.36 ms | 51.7 ms | 2.68 ms |
| rotated L=5 d=65537 dep1 p=0.001 | 145 | int64 | 1.5 ms | 23.6 ms | 2.66 ms |
| rotated L=5 d=1000003 dep1 p=0.001 | 145 | int64 | 5.69 ms | 34.3 ms | 2.58 ms |
| rotated L=5 d=2147483629 dep1 p=0.001 | 145 | int64 | 1.52 ms | 51.9 ms | 2.66 ms |

### Fitted exponents

Least-squares b in median time ~ x^b over the sizes that ran.

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ L^b | quickqudits: b in t ~ L^b |
|---|---|---|---|
| family=surface, rotated=True, d=3, noise=dep1 | build | 3.49 (6 pts) | 3.99 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | tableau_run | 4.51 (6 pts) | 3.94 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_compile | 3.01 (6 pts) | 3.37 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | frame_sample | 3.35 (6 pts) | 3.15 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | measure_sample | 3.27 (6 pts) | 3.26 (6 pts) |
| family=surface, rotated=True, d=3, noise=dep1 | dem | 2.42 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_compile | 3.17 (6 pts) | - |
| family=surface, rotated=True, d=3, noise=dep1 | dem_sample | 2.79 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | build | 1.93 (6 pts) | 1.97 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | tableau_run | 2.18 (6 pts) | 2.70 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_compile | 1.98 (6 pts) | 2.64 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | frame_sample | 2.24 (6 pts) | 2.32 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | measure_sample | 2.33 (6 pts) | 2.36 (6 pts) |
| family=repetition, rotated=True, d=3, noise=dep1 | dem | 2.09 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_compile | 0.91 (6 pts) | - |
| family=repetition, rotated=True, d=3, noise=dep1 | dem_sample | 1.99 (6 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | build | 3.53 (3 pts) | 4.24 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | tableau_run | 5.20 (3 pts) | 4.11 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_compile | 3.02 (3 pts) | 3.75 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | frame_sample | 3.45 (3 pts) | 3.45 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | measure_sample | 3.36 (3 pts) | 3.33 (3 pts) |
| family=surface, rotated=False, d=3, noise=dep1 | dem | 2.97 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_compile | 3.29 (3 pts) | - |
| family=surface, rotated=False, d=3, noise=dep1 | dem_sample | 3.00 (3 pts) | - |

Timings measured on a loaded machine; to be re-run.

| circuits | step | sdim: b in t ~ d^b | quickqudits: b in t ~ d^b |
|---|---|---|---|
| family=surface, rotated=True, L=5, noise=dep1 | build | -0.03 (12 pts) | 0.81 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | tableau_run | -0.01 (12 pts) | 0.03 (12 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_compile | -0.04 (12 pts) | 0.85 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | frame_sample | -0.04 (12 pts) | 0.46 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | measure_sample | -0.04 (12 pts) | 0.41 (9 pts) |
| family=surface, rotated=True, L=5, noise=dep1 | dem | -0.04 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_compile | -0.00 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=dep1 | dem_sample | 0.01 (12 pts) | - |
| family=surface, rotated=True, L=5, noise=none | frame_sample | 0.04 (5 pts) | 0.04 (5 pts) |
| family=surface, rotated=True, L=5, noise=none | measure_sample | 0.04 (5 pts) | 0.06 (5 pts) |

QuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in memory.

### Plots

Timings measured on a loaded machine; to be re-run.

![time against L](quickqudits_L.png)

![time against q](quickqudits_q.png)

### Cells that are not numbers

- quickqudits, not supported (dem, dem_compile, dem_sample): QuickQudits 1.0.1 has no detector error model, no detectors and no decoder interface (it samples measurement outcomes only)
- quickqudits, memory (build, frame_compile): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 550 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.3e+09 Weyl probabilities; 2 noise models need about 551 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 1e+12 Weyl probabilities; 2 noise models need about 1.28e+05 GB, over 75% of the 2048 MB limit')
- quickqudits, memory (build, frame_compile, frame_sample, measure_sample): MemoryError('not attempted: QuickQudits keeps every noise channel as a dense table of d^2 = 4.61e+18 Weyl probabilities; 2 noise models need about 5.9e+11 GB, over 75% of the 2048 MB limit')
