"""
Cases from the independent review of section 19 of sdim/tableau/MAGIC.md (T gates at q = 2), at de86979 and bd26b61.

1. `test_line_readings_do_not_depend_on_the_form` and `test_a_line_reads_as_the_same_row_in_both_forms`:
   the chain form and the per-axis form read some lines as different rows of the fault table when
   `sdim._magic_qubit.batched_support_parts` takes A_i = offset(e_i) without reducing it modulo the
   coins of e_i, since the sign function b (so the offset) depends on the form. A_i is now the
   canonical offset (section 19.9).
2. `test_first_order_lines_are_polynomial_in_the_rows_of_a_mechanism`: the first-order lines read the
   laws of the faults with one or two rows of a mechanism (Proposition 19.3), not all 2**r.
   `test_lines_of_a_large_mechanism_hold_every_outcome` checks that they keep every outcome.

Each of the other tests fails on a change of the code that the other q = 2 tests let through:

3. `test_values_of_detectors_that_read_an_x_record`: dropping the M_X record phase in
   `sdim._magic_qubit._qubit_kernel` (phase -= c z). `test_signs_of_the_axes_enter_the_law`: setting
   every sign btilde to 0 in `sdim._magic_qubit.signs`.
4. The reference code tests/_magic_qubit.py. `test_reference_values_with_y_components`: dropping the
   term 2 |zrow & y| of `product_phase`, taking b_g from mu_g alone, or dropping the phase x z of an axis
   at a preparation. `test_reference_laws_where_the_cocycle_matters`: dropping the term 2 |zrow & y|, or
   the phase x z of an axis at a preparation.
   `test_reference_value_with_a_lifted_x_of_two_at_a_record`: dropping the M record phase of a detector.

5. Section 19.13. `test_record_controlled_paulis_read_at_an_x_record`: dropping the phase -z_f z_nu
   with which the slot of a record is read at an M_X record (the M_X branch of the slot read in
   `sdim._magic_qubit._qubit_kernel`, which tests/test_magic_qubit.py does not reach, since its
   feedback ops all follow an M). `test_diag_ops_keep_the_law_of_phase_axis`: the op P^a Z^b with
   z <- z + a x in place of z <- z - a x, which the circuits of `test_diag_ops_are_the_gates_they_lift`
   do not tell apart.

The statevector test of CS, CCZ, CH and TPP runs at q = 2 in tests/test_magic_gates.py.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from sdim import magic
from sdim.magic import MagicDetectorErrorModel

from . import _magic_circuits as mc
from . import _magic_qubit as mq
from . import _statevector as sv
from ._magic_reference import Circuit, to_sdim


def _coset(law) -> tuple:
    """A CosetLaw of q = 2 as (offset, RREF basis) of frozensets, the form of `mq.law`."""
    basis = mq.rref_bits([set(row) for row in law.basis])
    return frozenset(mq.reduce_bits({j for j in law.offset}, basis)), tuple(frozenset(b) for b in basis)


# ------------------------------------------------------------------------------ 1. readings and the form
def test_line_readings_do_not_depend_on_the_form():
    """The test of the odd primes, at q = 2: lines, readings and corrections of the chain and per-axis forms."""
    from .test_magic_chains import test_lines_and_corrections_do_not_depend_on_the_form
    test_lines_and_corrections_do_not_depend_on_the_form(2)


def test_a_line_reads_as_the_same_row_in_both_forms():
    """
    In production_cases(2)[1], mechanism 7 has an X row whose law is uniform on span{D0 + D3} and a Z row
    that shifts by D0 + D3. The line D0 + D3 reads as the Z row in the chain form and as the X row in
    the per-axis form, because A of the X row is 0 in one form and D0 + D3, a coin vector, in the other.
    """
    from .test_magic_chains import per_axis_model, production_cases
    circuit = production_cases(2)[1]
    chain, plain = magic.model(circuit).to_dem(), per_axis_model(circuit).to_dem()
    a, b = magic.compile_corrector(chain), magic.compile_corrector(plain)
    differ = {i: (a.line_rows(i), b.line_rows(i)) for i in range(len(a.lines.mechanisms))
              if a.line_rows(i) != b.line_rows(i)}
    assert differ == {}


# ------------------------------------------------------------------------------ 2. lines of a large mechanism
def _model_with_one_large_mechanism(r: int) -> MagicDetectorErrorModel:
    """The model of mid_measure(2) with noise everywhere, plus one mechanism made of r rotating rows of it."""
    from .test_magic_model import noisy
    circuit, _ = noisy(mc.mid_measure(2), everywhere=True)
    lines = str(magic.to_dem(circuit)).splitlines()
    rows = []
    for line in lines:
        if line.startswith("ERROR(") and " A" in line:
            rows += [part.strip() for part in line.split(")", 1)[1].split("#")[0].strip().split("|")]
    assert len(rows) >= r
    return MagicDetectorErrorModel.from_text("\n".join(lines + ["ERROR(0.001) " + " | ".join(rows[:r])]))


def test_first_order_lines_are_polynomial_in_the_rows_of_a_mechanism():
    """
    At odd q the lines of a mechanism read r + r (r + 1) / 2 + r K vectors. At q = 2 they read the 2**r
    laws of its faults: 18 rows took 54 s at de86979. J . offset(c) is of degree at most 2 in c for J
    orthogonal to the coin rows, so the faults with at most two rows span the same lines.
    """
    _model_with_one_large_mechanism(4).to_generator_lines(approximate=True)     # compile
    times = {}
    for r in (12, 16, 18):
        dem = _model_with_one_large_mechanism(r)
        start = time.perf_counter()
        dem.to_generator_lines(approximate=True)
        times[r] = time.perf_counter() - start
        assert times[r] < 2.0, times


def test_lines_of_a_large_mechanism_hold_every_outcome():
    """Every outcome of every fault of a mechanism with 8 rotating rows lies in the span of its lines."""
    r = 8
    dem = _model_with_one_large_mechanism(r)
    m = dem.num_mechanisms - 1
    lines = dem.to_generator_lines(approximate=True)
    span = mq.rref_bits([{j for j, v in lines.mechanisms[i].generators[0].items() if v % 2}
                         for i in range(len(lines.mechanisms)) if int(lines.line_mechanism[i]) == m])
    rotating = 0
    for c in itertools.product((0, 1), repeat=r):
        if not any(c):
            continue
        law = dem.law([(m, list(c))])
        rotating += len(law.basis) > 0
        for vector in [set(law.offset)] + [set(law.offset) ^ set(row) for row in law.basis]:
            assert not mq.reduce_bits(vector, span), (c, vector)
    assert rotating


# ------------------------------------------------------------------------------ 3. the fast path
# Two circuits of tests.test_magic_qubit_theory._random_circuits with weights (1, 7), seeds 124 and 115.
X_RECORD_CASES = [
    (2, [("H", 0), ("CZ", 1, 0), ("CNOT", 0, 1), ("T_INV", 0), ("CNOT", 1, 0), ("P", 0), ("M_X", 0), ("T", 1),
         ("CNOT", 1, 0), ("M", 0), ("CZ", 0, 1), ("T", 0), ("P_INV", 0), ("M", 0), ("M_X", 1)],
     [{0: 1, 2: 1, 3: 1}, {1: 1, 2: 1}, {0: 1, 3: 1}]),
    (3, [("H", 0), ("H", 1), ("H", 2), ("CZ", 0, 1), ("T_INV", 0), ("T_INV", 2), ("T", 0), ("CNOT", 2, 1),
         ("M_X", 0), ("M", 0), ("T_INV", 1), ("CNOT", 0, 1), ("H", 0), ("CZ", 2, 1), ("M_X", 0), ("M", 1), ("M", 2)],
     [{0: 1, 2: 1, 3: 1, 4: 1}, {1: 1, 2: 1}, {3: 1, 4: 1}]),
]


@pytest.mark.parametrize("n, ops, detectors", X_RECORD_CASES)
def test_values_of_detectors_that_read_an_x_record(n, ops, detectors):
    """The noiseless values of sdim.magic against the statevector, where an M_X record changes the phase."""
    circuit = to_sdim(Circuit(2, n, ops, detectors, name="x_record"))
    result = magic._analyze(circuit, True, check=False)
    law = sv.detector_law(circuit, with_noise=False, reference="zero")
    deterministic = []
    for j in range(len(detectors)):
        marginal = law.sum(axis=tuple(i for i in range(law.ndim) if i != j))
        if marginal.max() > 1 - 1e-9:
            deterministic.append(j)
            assert int(result.reference[j]) == int(marginal.argmax()), j
    assert 0 in deterministic


def test_signs_of_the_axes_enter_the_law():
    """phase_axis(2) has a chain target with sign 1. Every single fault's law against the statevector."""
    circ = mc.phase_axis(2)
    ref = mq.analyze(circ)
    reference = mq.reference(ref)
    an = magic.analyze(to_sdim(circ))
    assert tuple(an.reference.tolist()) == reference
    for fault in mq.single_faults(circ):
        F, T = mq.totals(ref, [fault])
        got = _coset(an.law({j: 1 for j in F}, {g: 1 for g in T}))
        assert got == mq.oracle_coset(circ, [fault], reference), fault


# ------------------------------------------------------------------------------ 4. the reference code
def _dense_verdicts(circ) -> list:
    law = mq.dense_law(circ)
    out = []
    for j in range(len(circ.detectors)):
        marginal = {}
        for k, v in law.items():
            marginal[k[j]] = marginal.get(k[j], 0.0) + v
        best = max(marginal, key=marginal.get)
        out.append((True, best) if marginal[best] > 1 - 1e-9 else (False, None))
    return out


def test_reference_values_with_y_components():
    """A circuit of _random_circuits(117, 3, (1, 7, 1, 7, 3, 5, 2, 6)): detector 2 is deterministic with value 1."""
    ops = [("H", 0), ("H", 1), ("M", 1), ("M_X", 1), ("M_X", 0), ("P", 1), ("M_X", 0), ("H", 1), ("CNOT", 1, 0),
           ("X", 0), ("H", 1), ("P", 1), ("T_POW", 1, 2), ("T_INV", 0), ("T_POW", 0, 5), ("M_X", 0), ("M", 1)]
    circ = Circuit(2, 2, ops, [{2: 1}, {3: 1}, {4: 1}, {0: 1, 2: 1, 3: 1}], name="y_components")
    an = mq.analyze(circ)
    verdicts = _dense_verdicts(circ)
    assert verdicts[2] == (True, 1)
    assert [mq.determinism(an, j) for j in range(len(circ.detectors))] == verdicts


def test_reference_laws_where_the_cocycle_matters():
    """
    The axes pull back to Y_0 and Y_0 Z_1 (twice each), and the product of two of them is Z_1, a
    stabilizer with sign +1 that the cocycle 2 sum_(s < t) zrow_t . kappa_s of (19.7) gets right.
    """
    ops = [("P_INV", 0), ("H", 0), ("T", 0), ("CNOT", 1, 0), ("T", 0), ("T_INV", 0), ("CNOT", 1, 0), ("T_INV", 0),
           ("H", 0), ("P", 0), ("M", 0), ("M", 1)]
    circ = Circuit(2, 2, ops, [{0: 1}, {1: 1}], name="cocycle")
    an = mq.analyze(circ)
    reference = mq.reference(an)
    assert reference == (0, 0)
    for s in mq.nullspace_combos(an.kappa):
        assert 2 * mq.sign_of_axes(an, s) == mq.query_phase(circ, s)
    singles = mq.single_faults(circ)
    for faults in [[f] for f in singles] + [list(p) for p in itertools.combinations(singles, 2)]:
        assert mq.law(an, faults) == mq.oracle_coset(circ, faults, reference), faults


def test_reference_value_with_a_lifted_x_of_two_at_a_record():
    """A Clifford circuit where the detector's lifted X part is 2 mod 4 at its first record, so the phase -x matters."""
    ops = [("H", 1), ("M", 0), ("CNOT", 1, 0), ("H", 0), ("M", 0), ("H", 1), ("H", 1), ("H", 1), ("M", 1)]
    circ = Circuit(2, 2, ops, [{0: 1, 1: 1, 2: 1}], name="record_phase")
    assert _dense_verdicts(circ) == [(True, 0)]
    assert mq.determinism(mq.analyze(circ), 0) == (True, 0)



# ------------------------------------------------------------------------------ 5. section 19.13
class _XRecordFeedbackSweep(magic._Sweep):
    """
    `sdim.magic._Sweep` in which M_X a; H a; CNOT (or CZ) a b; H a becomes M_X a, with a record slot of
    its own, then X^m (`_FEEDBACK_X`) or Z^m (`_FEEDBACK_Z`) on b controlled by that record. The two H
    become identities (op 0). After M_X the qubit a is the X eigenstate of value m, H turns it into
    |m>, the CNOT (CZ) applies X^m (Z^m) to b, and H turns a back.
    """

    replaced = 0

    def __init__(self, circuit, **options):
        super().__init__(circuit, **options)
        gid, qa, qb = self.gid.copy(), self.qa.copy(), self.qb.copy()
        slot = 0
        for i in range(len(gid) - 3):
            if (gid[i] == 15 and gid[i + 1] == 5 and gid[i + 2] in (9, 11) and gid[i + 3] == 5
                    and qa[i] == qa[i + 1] == qa[i + 2] == qa[i + 3]):
                assert qb[i] < 0
                gid[i + 1] = gid[i + 3] = 0
                gid[i + 2] = magic._FEEDBACK_X if gid[i + 2] == 9 else magic._FEEDBACK_Z
                qa[i + 2], qb[i + 2], qb[i] = qb[i + 2], slot, slot
                slot += 1
        self.gid, self.qa, self.qb = gid, qa, qb
        _XRecordFeedbackSweep.replaced += slot


def _x_record_feedback_circuits(seed: int, count: int, gate: str) -> list:
    """Random circuits with M_X a; H a; `gate` a b; H a inserted, with their deterministic parities as detectors."""
    from .test_magic_qubit_theory import _deterministic_parities, _random_ops
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.integers(2, 4))
        ops = _random_ops(rng, n, int(rng.integers(5, 12)))
        a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
        at = int(rng.integers(1, len(ops) - n + 1))
        ops = ops[:at] + [("M_X", a), ("H", a), (gate, a, b), ("H", a)] + ops[at:]
        records = sum(1 for op in ops if op[0] in ("M", "M_X"))
        if records > 8:
            continue
        probe = Circuit(2, n, ops, [{r: 1} for r in range(records)], name="probe")
        if mq.analyze(probe).clashes:
            continue
        basis = _deterministic_parities(mq.dense_law(probe), records)
        if basis:
            out.append(Circuit(2, n, ops, [{r: 1 for r in s} for s in basis],
                               name=f"x_record_feedback({gate}, {seed}, {len(out)})"))
    return out


@pytest.mark.parametrize("gate, seed", [("CNOT", 7), ("CNOT", 9), ("CZ", 24), ("CZ", 31)])
def test_record_controlled_paulis_read_at_an_x_record(gate, seed, monkeypatch):
    """
    The slot of a record read at an M_X record (section 19.13): the noiseless values and the law of
    every unit fault and of random sets of faults against the statevector of the circuit as written.
    A fault on qubit a between the M_X and the second H tells the two forms apart and is left out.
    Each parameter set has a circuit whose value is wrong without the phase -z_f z_nu.
    """
    from .test_magic_model import fault_totals, noisy, oracle_points, points, unit_rows
    from .test_magic_qubit import _xor
    monkeypatch.setattr(magic, "_Sweep", _XRecordFeedbackSweep)
    rng = np.random.default_rng(seed)
    for circ in _x_record_feedback_circuits(seed, 6, gate):
        window = {(i + k, op[1]) for i, op in enumerate(circ.ops[:-3]) for k in range(3)
                  if op[0] == "M_X" and circ.ops[i + 1] == ("H", op[1]) and circ.ops[i + 3] == ("H", op[1])
                  and circ.ops[i + 2][0] in ("CNOT", "CZ") and circ.ops[i + 2][1] == op[1]}
        circuit, place = noisy(circ, everywhere=True)
        before = _XRecordFeedbackSweep.replaced
        model = magic.model(circuit, merge=False)
        assert _XRecordFeedbackSweep.replaced > before
        law = sv.detector_law(circuit, with_noise=False, reference="zero")
        values = [int(np.argmax(law.sum(axis=tuple(i for i in range(law.ndim) if i != j))))
                  for j in range(len(circ.detectors))]
        assert model.analysis.reference.tolist() == values, circ.name
        rows = unit_rows(model)
        an = model.analysis
        singles = [[(g, ((int(model.noise_qudits[g, 0]), x, z),))] for g in range(len(model.noise_code))
                   for x, z in ((1, 0), (0, 1), (1, 1)) if (place[g], int(model.noise_qudits[g, 0])) not in window]
        sets = singles + [[singles[i][0] for i in rng.choice(len(singles), size=k, replace=False)]
                          for k in (2, 3) for _ in range(6)]
        for faults in sets:
            F, T = {}, {}
            for g, pauli in faults:
                f, t = fault_totals(model, rows, g, pauli)
                F, T = _xor(F, f), _xor(T, t)
            assert points(model, an.law(F, T)) == oracle_points(circuit, model, faults), (circ.name, faults)


def test_diag_ops_keep_the_law_of_phase_axis(monkeypatch):
    """
    `test_diag_ops_are_the_gates_they_lift` on phase_axis(2), whose P and P_INV gates meet targets with
    an odd X part, so the sign of a in z <- z - a x matters: every P, P_INV and Z written as P^a Z^b
    keeps the noiseless values and the law of every unit fault and of random pairs.
    """
    from .test_magic_model import fault_totals, noisy, points, unit_rows
    from .test_magic_qubit import _DiagSweep, _xor
    monkeypatch.setattr(_DiagSweep, "rng", np.random.default_rng(0))
    circuit, _ = noisy(mc.phase_axis(2), everywhere=True)
    plain = magic.model(circuit, merge=False)
    monkeypatch.setattr(magic, "_Sweep", _DiagSweep)
    model = magic.model(circuit, merge=False)
    assert model.analysis.reference.tolist() == plain.analysis.reference.tolist()
    rows, plain_rows = unit_rows(model), unit_rows(plain)
    singles = [[(g, ((int(model.noise_qudits[g, 0]), x, z),))] for g in range(len(model.noise_code))
               for x, z in ((1, 0), (0, 1), (1, 1))]
    rng = np.random.default_rng(1)
    sets = singles + [[singles[i][0] for i in rng.choice(len(singles), size=2, replace=False)] for _ in range(20)]
    for faults in sets:
        laws = []
        for m, r in ((model, rows), (plain, plain_rows)):
            F, T = {}, {}
            for g, pauli in faults:
                f, t = fault_totals(m, r, g, pauli)
                F, T = _xor(F, f), _xor(T, t)
            laws.append(points(m, m.analysis.law(F, T)))
        assert laws[0] == laws[1], faults
