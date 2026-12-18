"""
Tests of the operator model with hidden qudits (section 5.4 of `sdim/tableau/MAGIC.md`), `sdim.magic.operator_model`.

References:

- the dense reference of `tests/_magic_reference.py` at q = 3, 5, 7: the strict tau of every unit
  fault ([v_g, p] for every gate, the earlier ones too), the pivot axes, kappa', b', the hidden
  pivots and varsigma of the reduced model;
- a dense simulation of the reduced model itself, fault by fault in time order: its readout law
  is the law of `sdim.magic` for the same faults;
- at the three large primes, closed forms: chi solves its system on every axis, the later part
  of the strict tau is the row tau of the model, and the reduced law is the law of the model.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from sdim import magic
from sdim._magic_correct import _Data, composite, law
from sdim._magic_operator import check_operator_model

from . import _magic_circuits as circuits
from . import _magic_reference as reference
from . import test_magic_feedback as feedback
from .test_magic_model import LARGE, SMALL, noisy


def with_observable(circ, rng=None):
    """The noisy sdim circuit of a test circuit whose last detector is an observable, with noise after every op."""
    d = circ.d
    circuit, _ = noisy(dataclasses.replace(circ, detectors=circ.detectors[:-1]), rng, everywhere=rng is None)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"{c % d}*rec[{r}]" for r, c in circ.detectors[-1].items()))
    return circuit


def place_of(circuit, model, r) -> int:
    """The position in the test circuit's op list right after which the unit fault of row r acts."""
    instr = int(model.noise_instruction[int(model.fault_gate[r])])
    return sum(1 for op in circuit.operations[:instr] if op.gate_id not in (17, 18, 19, 20, 21))


def fixed_and_random(d):
    return circuits.accepted_circuits(d) + [circuits.compute_uncompute(d, s) for s in range(3)]


@pytest.mark.parametrize("d", SMALL)
def test_strict_tau_and_reduced_model_match_the_dense_reference(d):
    for circ in fixed_and_random(d):
        an = reference.analyze(circ)
        circuit = with_observable(circ)
        op = magic.operator_model(circuit, merge=False)
        check_operator_model(op)
        model = op.model
        for r in range(model.num_rows):
            k = int(model.fault_kind[r])
            p = reference.push_to_end(circ, reference.Pauli.single(d, circ.n, int(model.fault_qudit[r]),
                                                                   1 - k, k), place_of(circuit, model, r))
            want = {g: reference.sym(v, p) % d for g, v in enumerate(an.axes) if reference.sym(v, p) % d}
            assert op.strict_tau(r) == want, (circ.name, r)
        assert op.pivots.tolist() == an.pivots, circ.name
        assert op.hidden_pivots.tolist() == an.hidden_pivots, circ.name
        for g in range(an.N):
            assert op.kappa(g) == {t: int(y) for t, y in enumerate(an.kappa[g]) if y}, (circ.name, g)
            assert op.hidden(g) == {t: int(y) for t, y in enumerate(an.sigma_h[g]) if y}, (circ.name, g)
            assert int(op.phase[g]) == int(an.b[g]) % d, (circ.name, g)


def dense_model_law(data, faults) -> np.ndarray:
    """The readout law of the reduced model with the faults applied as operators (5.2) in time order."""
    d, n, r, m = data.d, data.n, data.r, data.m
    tot = n + r + m
    inv2 = pow(2, -1, d)
    w = np.exp(2j * np.pi / d)
    grids = np.meshgrid(*[np.arange(d)] * tot, indexing="ij")
    psi = np.ones((d,) * tot, dtype=complex) / np.sqrt(d ** (n + r))
    for t in range(m):
        psi = psi * (grids[n + r + t] == 0)
    value = [(data.phase[g] + sum(y * grids[c] for c, y in data.phi[g].items())) % d for g in range(data.n_axes)]
    for rows in faults:
        comp = composite(data, rows)
        ph = np.zeros((d,) * tot, dtype=np.int64)
        for g, t in comp.T.items():
            e = data.lam * data.sign[g] * t % d
            ph = ph + e * inv2 * value[g] ** 2 + e * t * inv2 * value[g]
        for j, y in comp.F.items():
            ph = ph + y * grids[j]
        psi = psi * w ** (ph % d)
        for c, y in comp.chi.items():
            psi = np.roll(psi, y, axis=c)
    hd = reference.matrices(d)["H"].conj().T
    for j in range(n):
        psi = np.moveaxis(np.tensordot(hd, psi, axes=([1], [j])), 0, j)
    p = np.abs(psi) ** 2
    return p.sum(axis=tuple(range(n, tot))) if tot > n else p


def law_points(d, n, lw) -> set:
    span = [np.zeros(n, dtype=np.int64)]
    for row in lw.basis:
        v = np.zeros(n, dtype=np.int64)
        for t, y in row.items():
            v[t] = y
        span = [(s + a * v) % d for s in span for a in range(d)]
    off = np.zeros(n, dtype=np.int64)
    for t, y in lw.offset.items():
        off[t] = y
    return {tuple(int(x) for x in (off + s) % d) for s in span}


@pytest.mark.parametrize("d", (3, 5))
def test_dense_reduced_model_has_the_law_of_the_model(d):
    rng = np.random.default_rng(d)
    for circ in circuits.accepted_circuits(d)[:4]:
        op = magic.operator_model(with_observable(circ), merge=False)
        data = _Data(op)
        if data.n + data.r + data.m > (11 if d == 3 else 7):
            continue
        model = op.model
        rows_of: dict = {}
        for i, g in enumerate(model.fault_gate.tolist()):
            rows_of.setdefault(g, []).append(i)
        gates = sorted(rows_of)
        for _ in range(12):
            chosen = sorted(rng.choice(gates, size=int(rng.integers(1, 4)), replace=False).tolist())
            faults = [{i: int(rng.integers(0, d)) for i in rows_of[g]} for g in chosen]
            p = dense_model_law(data, faults)
            support = {tuple(int(x) for x in idx) for idx in zip(*np.nonzero(p > 1e-9))}
            total: dict = {}
            for f in faults:
                for i, c in f.items():
                    total[i] = (total.get(i, 0) + c) % d
            mine = law(data, composite(data, total))
            assert support == law_points(d, data.n, mine), circ.name
            assert np.allclose([p[x] for x in support], 1 / len(support))
            pairs = [(m, [total.get(i, 0) for i in model.rows(m)]) for m in range(model.num_mechanisms)
                     if any(total.get(i, 0) for i in model.rows(m))]
            want = model.law(pairs)
            assert law_points(d, data.n, want) == support, circ.name


@pytest.mark.parametrize("d", LARGE)
def test_large_primes_closed_forms(d):
    rng = np.random.default_rng(1)
    for circ in [circuits.magic_protocol(5), circuits.hidden(5), circuits.phase_axis(5),
                 circuits.compute_uncompute(5, 1)]:
        circ = dataclasses.replace(circ, d=d)
        if circ.name.startswith("phase_axis"):
            circ = circuits.phase_axis(d)
        op = magic.operator_model(with_observable(circ), merge=False)
        check_operator_model(op)
        model = op.model
        for r in range(model.num_rows):
            strict = op.strict_tau(r)
            later = model.tau(r)
            for g, y in later.items():
                assert strict.get(g) == y
        data = _Data(op)
        for _ in range(20):
            rows = {int(i): int(rng.integers(1, d)) for i in rng.choice(model.num_rows, size=3, replace=False)}
            mine = law(data, composite(data, rows))
            pairs = [(m, [rows.get(i, 0) for i in model.rows(m)]) for m in range(model.num_mechanisms)
                     if any(rows.get(i, 0) for i in model.rows(m))]
            want = model.law(pairs)
            assert (mine.offset, mine.basis) == (want.offset, want.basis)


@pytest.mark.parametrize("d", SMALL)
def test_merged_model_matches_unmerged_rows(d):
    """With merge the lines of equal (f, tau, strict tau) are one mechanism; each row still has an X string."""
    for circ in circuits.accepted_circuits(d):
        circuit = with_observable(circ)
        op = magic.operator_model(circuit)
        check_operator_model(op)
        plain = magic.model(circuit)
        # A row that the plain model drops has no f and no tau, only an X part an earlier axis sees.
        assert op.model.num_mechanisms >= plain.num_mechanisms
        for r in range(op.model.num_rows):
            if not op.model.f(r) and not op.model.tau(r):
                assert op.strict_tau(r)


def test_t_c_and_late_axes():
    d = 5
    circ = circuits.magic_protocol(d)
    circuit = with_observable(circ)
    op = magic.operator_model(circuit)
    an = op.model.analysis
    # Records: M_X 2 (detector 0), M 3 (detector 1), M_X 0 and M_X 1 (the observable). t_c is right after M 3.
    m3 = [i for i, gate in enumerate(circuit.operations) if gate.name == "M" and gate.qudit_index == 3]
    assert op.tc == m3[0]
    late = op.late_axes
    assert late == [g for g in range(an.num_axes) if an.axis_instruction[g] > op.tc]
    assert late == [6, 7]
    # Noise between t_c and the last T gate makes the circuit non-canonical and r2b unavailable.
    assert op.canonical[0] is False
    ok, reason = op.r2b_available
    assert not ok and reason


@pytest.mark.parametrize("d", (2, 3, 2147483629))
def test_annotations_change_nothing(d):
    """OUTPUT_QUBITS and DECISION act on no qudit: the operator model is that of the circuit without them."""
    import sdim

    plain = with_observable(dataclasses.replace(circuits.magic_protocol(5), d=d))
    annotated = sdim.Circuit(plain.num_qudits, d)
    for k, op in enumerate(plain.operations):
        annotated.add_gate(op.name, *[q for q in (op.qudit_index, op.target_index) if q is not None], **dict(op.params))
        if k == 3:
            annotated.add_gate("OUTPUT_QUBITS", name="data", qudits=[0, 1])
        if op.name == "M":
            annotated.add_gate("DECISION", index=0, rec=-1)
    a, b = magic.operator_model(plain), magic.operator_model(annotated)
    assert len(annotated.operations) == len(plain.operations) + 2
    assert (a.num_axes, a.num_gauge, a.num_hidden, a.late_axes, a.r2b_available[0], a.canonical[0]) == (
        b.num_axes, b.num_gauge, b.num_hidden, b.late_axes, b.r2b_available[0], b.canonical[0])
    for r in range(a.model.num_rows):
        assert a.strict_tau(r) == b.strict_tau(r) and a.chi(r) == b.chi(r)


def _gate_circuit(d, gate):
    """H on three qudits, a gate between noise and its inverse (CCZ and CH: the gate d - 1 times), and X readouts."""
    import sdim

    args = {"CH": (0, 1), "CS": (0, 1), "CCZ": ([0, 1, 2],), "TPP": ("X0*Z1",), "SPP": ("X0*Z1",)}[gate]
    inverse = {"CH": "CH", "CS": "CS_INV", "CCZ": "CCZ", "TPP": "TPP_INV", "SPP": "SPP_INV"}[gate]
    c = sdim.Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.01)
    c.add_gate(gate, *args)
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.01)
    for _ in range(d - 1 if gate in ("CCZ", "CH") else 1):
        c.add_gate(inverse, *args)
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.01)
    c.add_gate("M_X", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("gate", ["CH", "CS", "CCZ", "TPP", "SPP"])
@pytest.mark.parametrize("d", (2, 3, 5))
def test_decomposed_gates_in_the_operator_model(d, gate):
    """The gates that sdim.magic decomposes: the law of the operator model's rows is the law of the model."""
    from sdim import _magic_correct as mc

    op = magic.operator_model(_gate_circuit(d, gate), merge=False)
    data = mc._Data(op)
    model = op.model
    rng = np.random.default_rng(d)
    for _ in range(30):
        rows = {int(i): int(rng.integers(1, d)) for i in rng.choice(model.num_rows, size=int(rng.integers(1, 4)),
                                                                   replace=False)}
        mine = mc.law(data, mc.composite(data, rows))
        pairs = [(m, [rows.get(i, 0) for i in model.rows(m)]) for m in range(model.num_mechanisms)
                 if any(rows.get(i, 0) for i in model.rows(m))]
        want = model.law(pairs)
        assert (mine.offset, mine.basis) == (dict(want.offset), [dict(r) for r in want.basis]), (gate, rows)


@pytest.mark.parametrize("d", (5, 7, 65537, 2147483629))
def test_the_reversed_sweep_inverts_the_clifford_of_a_merged_run(d):
    """
    At q >= 5 the merge pass turns the run T; X; T_INV about Z and w^-1 Z into P^-1 Z^-1 before the X
    (one DIAG op of the sweep, see tests/test_magic_merge.py). The reversed sweep of the operator model
    inverts it. The same circuit with the run written as P_INV; Z_INV; X needs no merge and has no
    DIAG op, and the two operator models agree row by row, with the strict tau of the earlier axes.
    """
    from ._magic_circuits import lam
    from .test_magic_merge import build

    tail = [("X_INV", 0)] + [("Z", 0)] * lam(d) + [("P", 0)] * lam(d) + [("H_INV", 0), ("T_INV", 0), ("H_INV", 0),
                                                                         ("M", 0)]
    merged = [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("X", 0), ("T_INV", 0)] + tail
    written = [("H", 0), ("T", 0), ("H", 0), ("P_INV", 0), ("Z_INV", 0), ("X", 0)] + tail
    circuits_ = [build(d, 1, ops, [{0: 1}], set(range(-1, len(ops))) - {3, 4}) for ops in (merged, written)]
    assert [magic._DIAG in magic.analyze(c)._sweep.gid.tolist() for c in circuits_] == [True, False]
    a, b = (magic.operator_model(c, merge=False) for c in circuits_)
    assert a.model.num_rows == b.model.num_rows
    early = 0
    for r in range(a.model.num_rows):
        assert a.strict_tau(r) == b.strict_tau(r) and a.chi(r) == b.chi(r), r
        early += sum(1 for g in a.strict_tau(r) if g not in a.model.tau(r))
    assert early > 0
    assert (a.num_gauge, a.num_hidden, a.late_axes, a.r2b_available[0]) == (
        b.num_gauge, b.num_hidden, b.late_axes, b.r2b_available[0])


def teleport_by_mx(d, noise=True):
    """`teleport` of `test_magic_feedback` with M_X of qudit 0 in place of H and M, so that a feedback reads an M_X record."""
    p = feedback.Pair(d, 3, 2)
    p.gate("H", 0)
    p.gate("T", 0)
    p.gate("H", 1)
    p.gate("CNOT", 1, 2)
    if noise:
        p.noisy([0, 1, 2])
    p.gate("CNOT_INV", 0, 1)
    if noise:
        p.noisy([0, 1])
    p.measure("M_X", 0, copy=True)
    p.measure("M", 1, copy=True)
    p.feedback("X", 1, 2, power=d - 1)
    if noise:
        p.noisy([2])
    p.feedback("Z", 0, 2, power=1)
    if noise:
        p.noisy([2])
    p.gate("T_INV", 2)
    p.measure("M_X", 2)
    p.detector("rec[2]")
    return p


_OPERATOR_FIELDS = ("strict_ptr", "strict_axis", "strict_value", "pivots", "kappa_ptr", "kappa_column", "kappa_value",
                    "phase", "hidden_pivots", "hidden_ptr", "hidden_column", "hidden_value", "chi_ptr", "chi_column",
                    "chi_value", "late_axis", "late_mechanism")


@pytest.mark.parametrize("d", (2,) + tuple(SMALL) + tuple(LARGE))
@pytest.mark.parametrize("build", [feedback.active_reset, feedback.teleport, teleport_by_mx])
def test_operator_model_with_feedback_is_that_of_the_coherent_circuit(d, build):
    """
    Section 18 in the operator model: with Paulis controlled by records, the strict tau, the pivots,
    kappa', b', the hidden qudits and chi equal those of the coherent version (18.1), whose records
    are qudits and whose feedback is CNOT and CZ gates. In the teleportations the X part of the first
    T gate's axis reaches the measured qudit and the feedback moves it to qudit 2. In the active reset
    the first T gate's axis is Z on the record qudit, which gives a hidden qudit.
    """
    p = build(d)
    a = magic.operator_model(p.circuit, merge=False)
    b = magic.operator_model(p.coherent, merge=False)
    check_operator_model(a)
    for field in _OPERATOR_FIELDS:
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    assert len(a.strict_axis) > 0
    assert (a.num_hidden == 1) if build is feedback.active_reset else (a.num_gauge == 1)
