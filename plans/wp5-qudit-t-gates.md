# WP5. Qudit T gates, from d = 3 up

Lead: model B. Read `plans/README.md` first, then the paper (arXiv 2612.09313, sections 3, 4 and
appendix A) and xtim's `docs/xdem.md` sections 1 to 3 and `docs/xtim_simulable_class.md`.

Goal: sample detectors and observables of noisy qudit Clifford+T circuits exactly, for every prime
d >= 3, when the T-type rotations commute and every detector and observable is deterministic without
noise. The user requires d = 3 from the first stage. d = 2 is out of scope (xtim does it).

## What is already checked

`plans/prototypes/qudit_xdem_check.py` (statevector, no sdim):
- T (X^a Z^b) T^dag is Clifford for all a, b at d = 3, 5, 7. CCZ X_1 CCZ^dag is Clifford at d = 5.
- On a two-qudit magic state with a (T X T^dag)^2 check, a Z check and an observable, the joint law
  was uniform on a coset of a subgroup of Z_d^3 for 592 fault sets at d = 3 and 726 at d = 5.
- With non-commuting rotations the law failed to be uniform on a coset in 25 and 31 fault sets.

`plans/prototypes/wigner_check.py`: for odd d a phase-space point per shot samples Clifford circuits
exactly; sign-weighted sampling of clean T states costs 2.5x (d = 3), 3.6x (d = 5), 5.1x (d = 7) in
shots per T state. Use it as a second oracle on small circuits. It is not a feature.

## Gate definitions

- d = 3: T = diag(1, xi, xi^-1), xi = exp(2 pi i / 9). Then T X T^dag = xi X diag(1, w^-1, 1) with
  w = exp(2 pi i / 3), and diag(1, w^-1, 1) = w^(k^2 + k) is Clifford.
- d >= 5: T = diag(w^(k^3 / 6)), 1/6 taken mod d.
- State the convention in the docs, and how it relates to other qutrit T gates in the literature.

## Known differences from the qubit paper

- The rotation left behind by a fault has an exponent in Z_d, linear in the fault coefficient c.
- The Pauli left behind is quadratic in c: T X^c T^dag is X^c times Z^(c^2 / 2) times a quadratic
  phase gate, up to convention. sdim's current mechanisms are linear in their coefficients, so
  magic mechanisms need a quadratic term.
- For odd d an X part does not negate later rotation exponents. It adds a Pauli. So the composite of
  the fired faults is: exponents add mod d, plus a Pauli correction. (The 5.2 review showed that the
  correction does not depend on the order of the faults: it is a function of the summed fault
  coefficients and the summed exponents only. The first version of this plan said it did.)
- At d = 3 the T phases live in Z_9. Check every formula at d = 3 separately.
All four statements are to be derived and tested in task 5.2 before any product code depends on them.

## Tasks

### 5.1 Gates and statevector oracle (model A)
`T`, `T_INV` in `sdim/gatedata.py` and `sdim/unitary.py` for prime d >= 3. The tableau simulator, the
frame simulator and `sdim.dem` raise a named error on them that points to `sdim.magic`.
`tests/_statevector.py`: a dense simulator for small qudit circuits (all sdim gates, T, mid-circuit
M / M_X / RESET, forced Pauli faults at any location) that returns the exact joint law of the
circuit's detectors and observables. Port `Sim` from the prototype.

### 5.2 Theory note with numerical proof (model B), blocks 5.3 to 5.6
Write `sdim/tableau/MAGIC.md` (same spirit as `COMPOSITE.md`): the qudit version of the paper's
equations (5), (6), (9), (10), (11), Theorem 1 and appendix A, for d = 3 and for d >= 5. It must give,
as formulas an implementer can code: the pushed-through fault, the composite of an ordered fault
set, the model state (readout, gauge, hidden qudits), the law of a composite (offset and coin
space over F_d), and the determinism test. Every formula is checked against the statevector oracle
in a test file at d = 3, 5, 7. If a statement fails at d = 3, stop and report to the lead.

### 5.3 Analysis (model B), after 5.1 and 5.2
`sdim/magic.py`:
- normalize: every RESET gives its qudit a fresh index so each measurement is terminal; refuse a
  measured qudit that is gated again without RESET;
- run the existing prime tableau on the circuit without its T gates;
- push each T gate's Z forward through the later gates with the frame rules to get its axis Q_g;
- refuse by name when two axes do not commute (wording as in `xtim_simulable_class.md`);
- the determinism test of 5.2 on the real circuit; refuse by name with the offending detector.
Tests: accepted and refused circuits, each confirmed by the statevector oracle.

### 5.4 Fault table (model B), after 5.3
Extend the unit-fault machinery (`_probe_kernel` / `_backward_kernel` in `sdim/dem.py`, or a separate
pass if that is cleaner) to give, per unit fault: its linear detector response (as today), the
exponent it leaves on each later axis, and the quadratic Pauli term. Build the model of 5.2.

### 5.5 Exact sampler (model B), after 5.4
`MagicSampler.sample(shots, seed)`. Per shot: draw the fired faults with the existing binned
geometric walk; add up responses and exponents; if every exponent is zero the shot is a plain
shift; otherwise compute the coset law over F_d and draw the coins. Per-block seeding as
`CompiledDemSampler`.
Tests: for every single fault and for random multi-fault sets, the sampler's law equals the
statevector law (exact comparison of the computed law, then chi-square on samples), at d = 3, 5, 7.

### 5.6 First-order DEM for decoders (model A), after 5.4
Changed on 2026-12-10. A rotating fault's law is an offset quadratic in its coefficients plus a
uniform element of a coin space (MAGIC.md (6.3)), so it is not one offset-plus-subgroup mechanism,
and one mechanism per coefficient value would cost O(d) or more.

1. `magic.to_dem()` exports the MagicModel mechanisms exactly, in residue form: probability, rows
   (f_i, tau_i), and per rotated axis img, kappa and lam sigma_g. A text form round-trips.
   `ErrorMechanism` is unchanged.
2. The decoder view is a linearization costing O(r + rotated axes) per mechanism, never O(d):
   `to_generator_lines()` gives the span of the rows f_i and the coin-space generators
   eta_g kappa_g img_g, with the mechanism's probability. The quadratic offset is dropped there, and
   the docs call it a first-order decoder model. Sampling always uses the exact form.
3. Tests: exact agreement of the lines with the exact law on every mechanism with no rotated axis
   (tau = 0), at d = 3, 5, 7 and the three large primes. The quadratic term does not vanish at d = 3
   (c^2 = 1 there, so the offset is c A + B). For rotating mechanisms, check that the exact law's
   support lies in the line set shifted by the quadratic offset. Report the decoder's logical error
   rate on exact samples against the Clifford-only model on one small circuit at d = 3, 5, 7.

### 5.7 Showcase (model A), after 5.5 and WP4 task 4.4
A qudit magic-state distillation or verification circuit at d = 3 and d = 5 under circuit-level
noise, run with post-selection through shepherd: acceptance and output error against p. An example
notebook in `examples/`.

### 5.9 Exact correction after decoding, after 5.6 and 5.7, before 5.8 (added 2026-12-10, user)
xtim decodes in two steps (arXiv 2612.09313 Sec. 4.1, xtim `docs/xdem.md` Sec. 4): a decoder
names the fired mechanisms from the syndrome, then the exact model gives one correction for that
hypothesis, which can be a Clifford, not only a Pauli. Its default rule ("r2b") is truncated, and an
opt-in "optimal" rule is exact. sdim's first-order decoder view (5.6) is the decoder's input. This
task adds the second step, exact, with no cost in d.

1. Theory first, in `sdim/tableau/MAGIC.md` (new section): given a hypothesis, a set of fired
   mechanisms with coefficients c (the coefficients the decoder's lines imply), derive the exact
   law of the observables conditioned on the hypothesis and the syndrome: the offset
   sum_i (c_i A_i + c_i^2 B_i) plus the cross terms of multi-row mechanisms, and the coin space.
   State when the readout is determined (the observable is not in the coin span) and when it is
   lossy (xtim's word), and what the best correction is then: the value of largest conditional
   probability, with ties stated. Prove it, and check it numerically against `tests/_statevector.py`
   at d = 3, 5, 7.
2. API: a function in `sdim.magic` that takes the exact export (5.6), a syndrome and a hypothesis,
   and returns the predicted observables and a lossy flag. It also gives the hypothesis's
   coefficients from what shepherd's decoders return, so union_find and pymatching on the 5.6 view
   plug in unchanged. If a decoder returns only an observable prediction and no mechanisms, extend
   it to return the mechanisms behind its correction, with every existing output frozen (prove with
   fingerprints).
3. shepherd: an option on the T-gate decoding path, correction="first_order"|"exact", default
   "first_order" so every existing id is unchanged; "exact" gets its own fingerprint.
4. Cost: O(r + rotated axes) per fired mechanism and O(nnz) per shot, never O(d). Modular
   arithmetic only, no enumeration of F_d, no residue tables. Batch over shots in numba. Measure
   the time per shot against the number of fired mechanisms at d = 3 and 2147483629 with fitted
   exponents, and the overhead against first-order decoding alone.
5. Tests: exact agreement of the conditional law with the statevector oracle on every small
   circuit of the 5.6 tests at d = 3, 5, 7; the same predictions at all six d (3, 5, 7, 65537,
   1000003, 2147483629) on circuits where the readout is determined; a T-free circuit gives the
   first-order prediction exactly.
6. Measurement to report, not a gate: logical error rate and lossy fraction, exact versus first
   order, on the surface memory with a T layer at d = 3, 5, 7, with union_find and pymatching.
   If the exact step does not beat first order anywhere, say so plainly.

Refuse by name what the theory does not cover. If MAGIC.md or the 5.6 export cannot support this,
the session stops and reports the smallest circuit. Effort: xhigh, review xhigh.

### 5.8 Docs (model A), last
README section, CHANGELOG, the class of circuits accepted and every refusal, and the exact
correction (5.9).

## Later, not in this plan
CS and CCZ (they need 1/6 mod d, so d >= 5), classically controlled Paulis. (Clifford corrections moved into 5.9.)

## Scaling requirements for this work package (added 2026-12-08)

Read "Scaling requirement" in `plans/README.md`. For this work package it means:

- Large q. Phases are integers mod d (mod 9 at d = 3), never complex numbers, outside the test
  oracle. No d x d matrix is built in `sdim/magic.py`. `sdim/unitary.py` builds matrices for cirq
  and stays a small-d tool. The law of a composite is an offset and a basis over F_d, found by
  elimination with modular inverses. Nothing enumerates F_d or d**k outcomes. The sampler runs at
  d = 65537, 1000003 and 2147483629 with tests that need no statevector: zero-exponent shots equal
  the Clifford sampler shot for shot, and single-fault laws equal the closed form of the theory
  note.
- Large distance. Task 5.3 as first written gives every RESET a fresh qudit index and runs the
  dense tableau. A distance L memory circuit then has about L**3 qudits, the tableau needs L**6
  memory, and the tableau reference shot already costs L**6.5 on L**2 qudits (5.2 s at L = 21).
  That does not scale. Task 5.2 must give a formulation built from sparse objects: detectors and
  observables propagated backward, as `_backward_kernel` in `sdim/dem.py` does it, T axes as sparse
  Paulis, and commutation between them. State the cost of every object in the note. The target is
  an analysis that is near-linear in the gate count plus the pairs (axis, fault) that meet, and a
  per-shot cost that is polynomial in the number of fired rotating faults and independent of the
  circuit size. If the dense tableau is needed for a first version, say why in the note, keep it
  behind one function, and report the largest L it reaches.
- The fault table of task 5.4 is sparse (CSR): a fault lists only the axes it rotates.
- The showcase of task 5.7 includes one run at a large prime d and a sweep in circuit size.

### 5.10 Linear cost in rounds of T gates (added 2026-12-11, user), after 5.9
The review of 2026-12-11 measured the magic model, sampler and exact correction as quadratic in
rounds of T gates on one qudit (table entries exponent 1.97, time per shot 1.6 to 1.96, 33,412
entries at 128 rounds, reproducer examples/magic_state_verification.ipynb cell 20). Each X fault
carries a tau row over every later T and T_INV, and each axis a kappa row of about R/2. This
breaks the scaling requirement in distance. Fix it: theory first in sdim/tableau/MAGIC.md (open
point 4 of section 13, merging the T that ends a check with the T_INV that starts the next, and
the rule for faults between merged gates, or another construction if that one fails), checked
against tests/_statevector.py at d = 3, 5, 7. Then code. Seeded outputs and ids frozen where the
model does not change, or the change proven law-equal. Gate: model size, sampling and exact
correction linear in rounds at d = 3 and 2147483629, with fitted exponents. Effort xhigh, review
xhigh.
