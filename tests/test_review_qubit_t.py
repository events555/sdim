"""
Cases from the independent review of section 19 of sdim/tableau/MAGIC.md (T gates at q = 2), at de86979 and bd26b61.

Two tests fail on the branch as reviewed:

1. `test_line_readings_do_not_depend_on_the_form` and `test_a_line_reads_as_the_same_row_in_both_forms`:
   the chain form and the per-axis form read some lines as different rows of the fault table, because
   `sdim._magic_qubit.batched_support_parts` takes A_i = offset(e_i) without reducing it modulo the
   coins of e_i, and the sign function b (so the offset) depends on the form.
2. `test_first_order_lines_are_polynomial_in_the_rows_of_a_mechanism`: the first-order lines enumerate
   the 2**r faults of a mechanism with r rows. `test_lines_of_a_large_mechanism_hold_every_outcome`
   passes and checks that a faster construction keeps every outcome in the lines.

The other tests pass on the branch. Each fails on a change of the code that the q = 2 tests of the
branch let through:

3. `test_values_of_detectors_that_read_an_x_record`: dropping the M_X record phase in
   `sdim._magic_qubit._qubit_kernel` (phase -= c z). `test_signs_of_the_axes_enter_the_law`: setting
   every sign btilde to 0 in `sdim._magic_qubit.signs`.
4. The reference code tests/_magic_qubit.py. `test_reference_values_with_y_components`: dropping the
   term 2 |zrow & y| of `product_phase`, taking b_g from mu_g alone, or dropping the phase x z of an axis
   at a preparation. `test_reference_laws_where_the_cocycle_matters`: dropping the term 2 |zrow & y|, or
   the phase x z of an axis at a preparation.
   `test_reference_value_with_a_lifted_x_of_two_at_a_record`: dropping the M record phase of a detector.
5. `test_magic_laws_of_the_new_gates_at_q_2`: the statevector test of CS, CCZ, CH and TPP at q = 2.
"""
from __future__ import annotations

import itertools
import time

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


# ------------------------------------------------------------------------------ 5. the new gates at q = 2
def test_magic_laws_of_the_new_gates_at_q_2():
    """tests/test_magic_gates.py runs this at q = 3, 5 and 7 only. It passes at q = 2 as well."""
    from .test_magic_gates import test_magic_laws_of_the_new_gates_match_the_statevector
    test_magic_laws_of_the_new_gates_match_the_statevector(2)
