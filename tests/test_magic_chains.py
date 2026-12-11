"""
Tests of the chain form of section 15 of sdim/tableau/MAGIC.md, with the reference code of
tests/_magic_chains.py.

The chain form computes the law of a fault set from rows whose size does not grow with the number
of rounds of T gates on one qudit: chain rows (differences of consecutive axes of a qudit), runs of
equal axes, pieces of constant total and a change of gauge coordinates at private columns. These
tests check it against the dense statevector tests/_statevector.py at d = 3, 5, 7 on circuits with
several rounds of T and T_INV on one qudit and faults between paired gates, against the per-axis law
of `sdim.magic` on the circuits of the other tests at small and large d, and check that its size is
linear in the rounds.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import sdim
from sdim import magic

from . import _magic_chains as chains
from . import _magic_reference as ref
from . import _statevector as sv
from .test_magic_analysis import fixed_circuits
from .test_magic_model import noisy, points, unit_rows

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


def verification(d, rounds, gates=1, extra=(), noise=True):
    """
    A qudit magic state checked `rounds` times, with an N1 after every gate.

    Each check is `gates` T_INV on the data, CNOT from a fresh ancilla in |+>, `gates` T, M_X of
    the ancilla and RESET. The T that ends check r and the T_INV that starts check r + 1 have
    equal axes, and the noise after the T falls between them. `extra` lists gates put on the data
    right after each check's T gates, before the next T_INV (Z-preserving gates keep the run).
    Detector r compares checks r and r - 1, and the observable reads the data after an ideal
    T_INV and M_X.
    """
    c = sdim.Circuit(2, d)

    def op(name, *qudits):
        c.add_gate(name, *qudits)
        if noise:
            for q in qudits:
                c.add_gate("N1", q, prob=0.01)

    op("H", 0)
    for _ in range(gates):
        op("T", 0)
    for r in range(rounds):
        op("H", 1)
        for _ in range(gates):
            op("T_INV", 0)
        op("CNOT", 1, 0)
        for _ in range(gates):
            op("T", 0)
        for name in extra:
            op(name, 0)
        op("M_X", 1)
        op("RESET", 1)
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if r else "rec[-1]")
    for _ in range(gates):
        c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


class _Law:
    def __init__(self, law):
        self.offset, self.basis = law


def pauli_faults(model, rows, gate, pauli):
    """The rows and coefficients of the Pauli ((qudit, x, z), ...) right after noise gate `gate`."""
    out = []
    for q, x, z in pauli:
        for kind, c in ((0, x), (1, z)):
            r = rows.get((gate, q, kind))
            if r is not None and c:
                out.append((r, c))
    return out


def oracle(circuit, model, faults):
    """The support of the statevector law with the Paulis [(gate, ((qudit, x, z), ...))] forced."""
    forced = sorted((sv.Fault(int(model.noise_instruction[g]), q, x, z) for g, pauli in faults for q, x, z in pauli),
                    key=lambda fault: fault.after)
    support, flat = ref.law_support(sv.detector_law(circuit, forced, with_noise=False, reference="zero"))
    assert flat, faults
    return support


def oracle_cases(d):
    rounds = 3 if d == 3 else 2
    return [verification(d, rounds), verification(d, 2, gates=2), verification(d, 2, extra=("Z", "P", "P_INV")),
            verification(d, rounds, extra=("Z",))]


@pytest.mark.parametrize("d", SMALL)
def test_chain_form_law_matches_the_statevector(d):
    """
    Every Pauli at every noise place, and random sets of two and three, on circuits with rounds of
    T and T_INV on one qudit: the law of the chain form is the statevector law.
    """
    rng = np.random.default_rng(d)
    for circuit in oracle_cases(d):
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        rows = unit_rows(model)
        assert len(form.runs) < model.analysis.num_axes
        places = [(g, int(model.noise_qudits[g, 0])) for g in range(len(model.noise_instruction))]
        between = 0
        for g, q in places:
            for x, z in itertools.product(range(d), repeat=2):
                if not (x or z):
                    continue
                pauli = ((q, x, z),)
                law = form.law(pauli_faults(model, rows, g, pauli))
                assert points(model, _Law(law)) == oracle(circuit, model, [(g, pauli)]), (g, pauli)
                between += bool(form.chain_totals(pauli_faults(model, rows, g, pauli))[1])
        assert between > 0
        for size in (2, 3):
            for _ in range(12):
                picks = rng.choice(len(places), size=size, replace=False)
                faults = []
                for i in picks.tolist():
                    g, q = places[i]
                    x, z = (int(v) for v in rng.integers(d, size=2))
                    faults.append((g, ((q, x or 1, z),)))
                chosen = [f for g, pauli in faults for f in pauli_faults(model, rows, g, pauli)]
                assert points(model, _Law(form.law(chosen))) == oracle(circuit, model, faults), faults


@pytest.mark.parametrize("d", SMALL)
def test_sampling_formula_in_the_new_coordinates(d):
    """Equation (6.4) on the terms of the chain form, with the coins in the new coordinates, over every coin value."""
    rng = np.random.default_rng(10 + d)
    for circuit in oracle_cases(d)[:2]:
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        for _ in range(20):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=3, replace=False)]
            offset, basis = form.law(faults)
            columns = sorted({k for g, _, _ in form.terms(form.chain_totals(faults)[1]) for k in form.kappa_new[g]})
            counts: dict = {}
            for values in itertools.product(range(d), repeat=len(columns)):
                x = form.sample(faults, dict(zip(columns, values)))
                key = tuple(x.get(j, 0) for j in range(form.n))
                counts[key] = counts.get(key, 0) + 1
            span = ref.span_points([[row.get(j, 0) for j in range(form.n)] for row in basis], d, form.n)
            expect = {tuple((offset.get(j, 0) + c[j]) % d for j in range(form.n)) for c in span}
            assert set(counts) == expect
            assert len(set(counts.values())) == 1


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_chain_form_law_matches_the_per_axis_law(d):
    """On the circuits of the other tests, with noise at every place, the two forms give equal laws."""
    rng = np.random.default_rng(d % 1000)
    for circ in fixed_circuits(d):
        circuit, _ = noisy(circ, everywhere=True)
        try:
            model = magic.model(circuit, merge=False)
        except magic.MagicCircuitError:
            continue
        form = chains.from_model(model, circuit)
        for r in range(model.num_rows):
            c = int(rng.integers(1, d))
            assert form.law([(r, c)]) == _per_axis(model, [(r, c)]), circ.name
        for _ in range(30):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=min(4, model.num_rows),
                                                                             replace=False)]
            assert form.law(faults) == _per_axis(model, faults), circ.name


def _per_axis(model, faults):
    """The law of unit-fault rows [(row, coefficient)] by the per-axis formulas (6.1), (6.2)."""
    d = model.dimension
    F, T = {}, {}
    for r, c in faults:
        for source, target in ((model.f(r), F), (model.tau(r), T)):
            for k, v in source.items():
                y = (target.get(k, 0) + c * v) % d
                if y:
                    target[k] = y
                else:
                    target.pop(k, None)
    law = model.analysis.law(F, T)
    return law.offset, law.basis


@pytest.mark.parametrize("d", (3, 2147483629))
def test_chain_form_is_linear_in_rounds(d):
    """The chain rows, the new gauge rows and the terms of one fault do not grow with the rounds."""
    sizes = {}
    for rounds in (8, 16, 32):
        circuit = verification(d, rounds)
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        sizes[rounds] = form.sizes()
        per_axis = sum(len(model.tau(r)) for r in range(model.num_rows))
        assert per_axis > rounds * rounds // 2
        assert all(len(form.terms(form.chain_totals([(r, 1)])[1])) <= 2 for r in range(model.num_rows))
        assert max(map(len, form.kappa_new)) == 1
    for key in ("rho", "kappa_chain", "kappa_new"):
        assert sizes[32][key] <= 2 * sizes[16][key] + 4 and sizes[16][key] <= 2 * sizes[8][key] + 4, (key, sizes)


@pytest.mark.parametrize("d", SMALL)
def test_merging_gates_does_not_relax_the_commutation_test(d):
    """
    T; H; T; T_INV on one qudit, undone by H_INV; T_INV; H_INV: the last two gates multiply to the
    identity, but a fault between them rotates their axis, which does not commute with the axis of
    the first gate, and its law is not uniform on a coset. sdim.magic refuses the circuit.
    """
    c = sdim.Circuit(1, d)
    for name in ("H", "T", "H", "T", "T_INV", "H_INV", "T_INV", "H_INV"):
        c.add_gate(name, 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    assert sv.detector_law(c, [], with_noise=False, reference="zero")[0] == pytest.approx(1.0)
    not_coset = sum(not sv.flat_on_coset(sv.detector_law(c, [sv.Fault(3, 0, x, z)], with_noise=False,
                                                         reference="zero"), d)[0]
                    for x, z in itertools.product(range(d), repeat=2) if x)
    assert not_coset > 0
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(c)
    assert caught.value.code == "NONCOMMUTING_T_GATES"


def long_lived_control(d, rounds):
    """
    Qudit A in T|+> and qudit B in |+>, then `rounds` times T_INV A; CNOT B A; T A, a controlled
    T X T^dag that T|+> does not see, then T_INV A and M_X of both. An N1 follows every gate.
    """
    c = sdim.Circuit(2, d)

    def op(name, *qudits):
        c.add_gate(name, *qudits)
        for q in qudits:
            c.add_gate("N1", q, prob=0.01)

    op("H", 0)
    op("H", 1)
    op("T", 0)
    for _ in range(rounds):
        op("T_INV", 0)
        op("CNOT", 1, 0)
        op("T", 0)
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("d", (3, 2147483629))
def test_chain_rows_stay_quadratic_for_a_long_lived_control(d):
    """
    Consecutive axes of A differ by a Z on B, which lives back to the start of B, so the chain
    rows of the X faults on B grow with the rounds after them: the chain form stays quadratic
    there, smaller than the per-axis form, and exact.
    """
    rng = np.random.default_rng(5)
    sizes = {}
    for rounds in (8, 16, 32):
        circuit = long_lived_control(d, rounds)
        model = magic.model(circuit, merge=False)
        form = chains.from_model(model, circuit)
        per_axis = sum(len(model.tau(r)) for r in range(model.num_rows))
        sizes[rounds] = form.sizes()["rho"]
        assert sizes[rounds] < per_axis
        for _ in range(20):
            faults = [(int(r), int(rng.integers(1, d))) for r in rng.choice(model.num_rows, size=3, replace=False)]
            assert form.law(faults) == _per_axis(model, faults)
    assert sizes[16] > 3 * sizes[8] and sizes[32] > 3 * sizes[16], sizes
