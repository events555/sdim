"""
Tests of Paulis controlled by measurement records in sdim.magic, section 18 of sdim/tableau/MAGIC.md.

A record-controlled Pauli applies X^(c m), Z^(c m) or both to a qudit, with m the value of an
earlier record (`CNOT rec[-1] q` and the like). The references are the statevector of the circuit
itself, which runs the feedback shot by shot, and the statevector of its coherent version, in which
each record that feedback reads is copied to a fresh qudit by a CNOT before it is measured and each
feedback is the coherent CNOT^c or CZ^c from that qudit. The coherent version is the normal form of
section 1.4. The tests check verdicts, noiseless values and the law of every
Pauli at every noise place at q = 3, 5, 7, on Clifford circuits and on circuits whose feedback
reaches T gates, at q = 2, 3, 5, 7, and the sweep at the three large primes.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import sdim
from sdim import _magic_feedback as fb
from sdim import magic

from . import _magic_sparse as sparse
from . import _statevector as sv
from .test_magic_model import fault_totals, points, unit_rows

SMALL = (2, 3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


class Pair:
    """
    A circuit with feedback and its coherent version, built op by op in step.

    The coherent version has one extra qudit per record that feedback reads: the measured qudit is
    copied to it by a CNOT and the copy is measured, so the record and the collapse are the same.
    Noise gates go on the same qudits in both, and `noise` maps the instruction index of each noise
    gate of the circuit to that of the coherent version.
    """

    def __init__(self, d, n, copies):
        self.d, self.n = d, n
        self.circuit = sdim.Circuit(n, d)
        self.coherent = sdim.Circuit(n + copies, d)
        self.copy_of = {}           # record -> qudit of the coherent version holding it
        self.records = 0
        self.free = n
        self.noise = {}

    def gate(self, name, *qudits, **params):
        self.circuit.add_gate(name, *qudits, **params)
        self.coherent.add_gate(name, *qudits, **params)

    def measure(self, name, q, copy=False):
        self.circuit.add_gate(name, q)
        if copy:
            e = self.free
            self.free += 1
            if name == "M_X":
                self.coherent.add_gate("H_INV", q)
            self.coherent.add_gate("CNOT", q, e)
            self.coherent.add_gate("M", e)
            if name == "M_X":
                self.coherent.add_gate("H", q)
            self.copy_of[self.records] = e
        else:
            self.coherent.add_gate(name, q)
        self.records += 1

    def feedback(self, kind, record, q, power=1):
        """Feedback X^(power m), Z^(power m) or Y^m from the absolute record `record`, power 1 or -1."""
        power %= self.d
        name = {"X": "CNOT", "Z": "CZ", "Y": "CY"}[kind] + ("_INV" if power == self.d - 1 and kind != "Y" else "")
        # Half the circuits name the record by its offset, half by its index.
        written = f"rec[{record - self.records}]" if record % 2 else f"rec[{record}]"
        self.circuit.add_gate(name, written, q)
        e = self.copy_of[record]
        # Power -1 is one inverse gate, at every q. Other powers repeat the gate (small q only).
        count, suffix = (1, "_INV") if power == self.d - 1 else (power, "")
        for _ in range(count):
            if kind in ("X", "Y"):
                self.coherent.add_gate("CNOT" + suffix, e, q)
            if kind in ("Z", "Y"):
                self.coherent.add_gate("CZ" + suffix, e, q)

    def noisy(self, qudits):
        # add_gate writes one N1 instruction per qudit.
        first, first_coherent = len(self.circuit.operations), len(self.coherent.operations)
        self.gate("N1", list(qudits), prob=0.01)
        for k in range(len(self.circuit.operations) - first):
            self.noise[first + k] = first_coherent + k

    def detector(self, expr):
        self.gate("DETECTOR", expr=expr)


def law_check(pair, rng, sets=6):
    """Every Pauli at every noise place, and random sets of 2: the model law is the law of the coherent version."""
    d = pair.d
    model = magic.model(pair.circuit, merge=False)
    rows = unit_rows(model)
    an = model.analysis
    places = [(g, int(q)) for g in range(len(model.noise_instruction)) for q in model.noise_qudits[g] if q >= 0]

    def both(faults):
        F, T = {}, {}
        for g, pauli in faults:
            f, t = fault_totals(model, rows, g, pauli)
            sparse.dict_add(F, f, 1, d)
            sparse.dict_add(T, t, 1, d)
        forced = sorted((sv.Fault(pair.noise[int(model.noise_instruction[g])], q, x, z)
                         for g, pauli in faults for q, x, z in pauli), key=lambda f: f.after)
        law = sv.detector_law(pair.coherent, forced, with_noise=False, reference="zero")
        support = {tuple(int(v) for v in idx) for idx in zip(*np.nonzero(law > 1e-9))}
        values = law[law > 1e-9]
        assert np.allclose(values, 1 / len(values)), faults
        # The oracle runs the feedback itself too, and agrees with the coherent version.
        direct = sorted((sv.Fault(int(model.noise_instruction[g]), q, x, z) for g, pauli in faults
                         for q, x, z in pauli), key=lambda f: f.after)
        assert np.allclose(sv.detector_law(pair.circuit, direct, with_noise=False, reference="zero"), law), faults
        return points(model, an.law(F, T)), support

    count = 0
    for g, q in places:
        for x, z in itertools.product(range(d), repeat=2):
            if x or z:
                got, expect = both([(g, ((q, x, z),))])
                assert got == expect, (g, q, x, z)
                count += 1
    for _ in range(sets):
        picks = rng.choice(len(places), size=min(2, len(places)), replace=False)
        faults = [(places[i][0], ((places[i][1], int(rng.integers(1, d)), int(rng.integers(d))),)) for i in picks]
        got, expect = both(faults)
        assert got == expect, faults
        count += 1
    return count


def verdicts(circuit):
    law = sv.detector_law(circuit, [], with_noise=False, reference="zero")
    out = []
    for j in range(law.ndim):
        marginal = law.sum(axis=tuple(k for k in range(law.ndim) if k != j))
        out.append((bool(marginal.max() > 1 - 1e-9), int(marginal.argmax())))
    return out


# ------------------------------------------------------------------------------ circuits
def active_reset(d, noise=True):
    """
    H 0; H 1; M 0; X^-m0 on 0 (a reset by feedback); T 0; H 0; M 1; T 0; Z^m1 on 0; T_INV 0; M_X 0.

    The X feedback reaches the first T gate, whose axis then reads record 0. The second T and the
    T_INV have the axis Z_0 and do not commute with the first, so they merge (section 17), with the
    Z feedback between them. Qudit 0 ends in Z^m1 |+>, so M_X 0 reads m1: the detector
    rec[2] - rec[1] is deterministic.
    """
    p = Pair(d, 2, 2)
    p.gate("H", 0)
    p.gate("H", 1)
    if noise:
        p.noisy([0, 1])
    p.measure("M", 0, copy=True)
    p.feedback("X", 0, 0, power=d - 1)
    if noise:
        p.noisy([0])
    p.gate("T", 0)
    if noise:
        p.noisy([0])
    p.gate("H", 0)
    if noise:
        p.noisy([0, 1])
    p.measure("M", 1, copy=True)
    p.gate("T", 0)
    p.feedback("Z", 1, 0)
    p.gate("T_INV", 0)
    if noise:
        p.noisy([0])
    p.measure("M_X", 0)
    p.detector(f"rec[2] + {d - 1}*rec[1]")
    return p


def teleport(d, noise=True, powers=None):
    """
    Qudit 0 holds T|+> and is teleported to qudit 2 with X and Z feedback. After CNOT_INV 0 1, H 0
    and the measurements m of qudit 0 and n of qudit 1, qudit 2 holds X^n Z^m T|+>, and the
    feedback X^-n, Z^-m restores T|+>. Then T_INV on qudit 2 and M_X: deterministic. The X feedback
    reaches the T_INV gate. `teleport_powers` checks the powers on the coherent version.
    """
    px, pz = powers if powers is not None else (d - 1, d - 1)
    p = Pair(d, 3, 2)
    p.gate("H", 0)
    p.gate("T", 0)
    p.gate("H", 1)
    p.gate("CNOT", 1, 2)
    if noise:
        p.noisy([0, 1, 2])
    p.gate("CNOT_INV", 0, 1)
    p.gate("H", 0)
    if noise:
        p.noisy([0, 1])
    p.measure("M", 0, copy=True)
    p.measure("M", 1, copy=True)
    p.feedback("X", 1, 2, power=px)
    if noise:
        p.noisy([2])
    p.feedback("Z", 0, 2, power=pz)
    if noise:
        p.noisy([2])
    p.gate("T_INV", 2)
    p.measure("M_X", 2)
    p.detector("rec[2]")
    return p


def teleport_powers(d):
    """The powers 1 or -1 of the X and Z corrections of `teleport` that make it deterministic, on the coherent version."""
    return [(px, pz) for px, pz in itertools.product(sorted({1, d - 1}), repeat=2)
            if verdicts(teleport(d, noise=False, powers=(px, pz)).coherent)[0][0]]


# ------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("d", SMALL)
def test_teleport_corrections(d):
    """X^-n Z^-m undoes the teleportation of `teleport`, and no other pair of powers 1 and -1 does."""
    assert teleport_powers(d) == [(d - 1, d - 1)]


def test_read_and_splice():
    """The ops of each Pauli, the record offsets and indices, and the refusals of a bad record or qudit."""
    d = 5
    c = sdim.Circuit(2, d)
    for _ in range(3):
        c.add_gate("M", 0)
    for name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "CY"):
        c.add_gate(name, "rec[-1]", 1)
    c.add_gate("CNOT", "rec[0]", 1)
    ops = [fb.read(instr, 3, 2, d) for instr in c.operations[3:]]
    X, Z = magic._FEEDBACK_X, magic._FEEDBACK_Z
    assert ops == [[(X, 2, 1, 1)], [(X, 2, 1, 4)], [(Z, 2, 1, 1)], [(Z, 2, 1, 4)], [(X, 2, 1, 1), (Z, 2, 1, 1)],
                   [(X, 0, 1, 1)]]
    with pytest.raises(ValueError, match="no measurement"):
        fb.read(c.operations[3], 0, 2, d)
    bad = sdim.Circuit(2, d)
    bad.add_gate("M", 0)
    bad.add_gate("CNOT", "rec[-1]", 1)
    bad.add_gate("CNOT", "rec[1]", 1)
    bad.add_gate("M", 1)
    bad.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError, match="rec\\[1\\]"):
        magic.analyze(bad)


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("build", [active_reset, teleport])
def test_feedback_laws_match_the_coherent_circuit(d, build):
    """
    Verdicts, values and the law of every Pauli at every noise place, against the coherent
    version. The coherent teleportation has five qudits, so at q = 7 only its verdict is checked.
    """
    p = build(d)
    expect = verdicts(p.coherent)
    an = magic.analyze(p.circuit)
    assert all(ok for ok, _ in expect), expect
    assert an.reference.tolist() == [v for _, v in expect]
    assert an.num_axes >= 1
    if build is teleport and d == 7:
        return
    assert law_check(p, np.random.default_rng(d)) > 0


@pytest.mark.parametrize("d", SMALL + LARGE)
@pytest.mark.parametrize("build", [active_reset, teleport])
def test_feedback_equals_the_coherent_circuit_in_the_sweep(d, build):
    """
    The analysis of the circuit with feedback has the axes, rows and noiseless values of the
    analysis of its coherent version, at every q, the three large primes included.
    """
    p = build(d)
    a = magic.analyze(p.circuit)
    b = magic.analyze(p.coherent)
    assert a.reference.tolist() == b.reference.tolist()
    assert a.num_axes == b.num_axes and a.axis_sign.tolist() == b.axis_sign.tolist()
    assert [a.img(g) for g in range(a.num_axes)] == [b.img(g) for g in range(b.num_axes)]
    assert a.axis_phase.tolist() == b.axis_phase.tolist()
    ma, mb = magic.model(p.circuit, merge=False), magic.model(p.coherent, merge=False)
    assert ma.num_rows == mb.num_rows
    for r in range(ma.num_rows):
        assert ma.f(r) == mb.f(r) and ma.tau(r) == mb.tau(r)


def noisy_law(circuit):
    """
    The exact law of the detectors and observables of a noisy circuit from sdim.magic: the coset law of the
    model for every combination of the Paulis of its noise gates (N1 with channel d, f or p), weighted by
    their probabilities. Small circuits only.
    """
    d = circuit.dimension
    model = magic.model(circuit, merge=False)
    rows = unit_rows(model)
    an = model.analysis
    options = []
    for g in range(len(model.noise_instruction)):
        params = circuit.operations[int(model.noise_instruction[g])].params
        q = int(model.noise_qudits[g, 0])
        p, channel = params["prob"], params.get("noise_channel", "d")
        paulis = {"d": [(x, z) for x in range(d) for z in range(d) if x or z], "f": [(x, 0) for x in range(1, d)],
                  "p": [(0, z) for z in range(1, d)]}[channel]
        options.append([(1 - p, None)] + [(p / len(paulis), (g, ((q, x, z),))) for x, z in paulis])
    law: dict = {}
    for choice in itertools.product(*options):
        weight = float(np.prod([w for w, _ in choice]))
        F, T = {}, {}
        for _, fault in choice:
            if fault is not None:
                f, t = fault_totals(model, rows, *fault)
                sparse.dict_add(F, f, 1, d)
                sparse.dict_add(T, t, 1, d)
        support = points(model, an.law(F, T))
        for outcome in support:
            law[outcome] = law.get(outcome, 0.0) + weight / len(support)
    return law


def test_feedback_law_matches_xtim_at_q2():
    """
    The stored circuit with `CX rec[-1] 1` of tests/testdata/xtim/gate_laws.json (made by make_gate_laws.py):
    the exact noisy law of sdim.magic at q = 2 equals the law that xtim computed, to 1e-12.
    """
    import json
    import pathlib

    from sdim.stim_io import from_stim
    entry = json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "gate_laws.json")
                       .read_text("utf-8"))["circuits"]["feedback"]
    law = noisy_law(from_stim(entry["stim"]))
    ours = {"".join(str(v) for v in outcome): p for outcome, p in law.items() if p > 1e-15}
    assert set(ours) == set(entry["law"])
    assert max(abs(ours[k] - entry["law"][k]) for k in ours) < 1e-12


def _xtim_feedback_laws():
    import json
    import pathlib
    return json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "feedback_laws.json")
                      .read_text("utf-8"))["circuits"]


@pytest.mark.parametrize("name", ["active_reset", "teleport"])
def test_feedback_that_reaches_t_gates_matches_xtim_at_q2(name):
    """
    Qubit circuits whose feedback reaches T gates (tests/testdata/xtim/make_feedback_laws.py): the exact
    noisy law of sdim.magic equals the law that xtim computed, which makes such feedback coherent, to 1e-12.
    """
    from sdim.stim_io import from_stim
    entry = _xtim_feedback_laws()[name]
    circuit = from_stim(entry["stim"])
    assert magic.analyze(circuit).num_axes >= 1
    law = noisy_law(circuit)
    ours = {"".join(str(v) for v in outcome): p for outcome, p in law.items() if p > 1e-15}
    assert set(ours) == set(entry["law"])
    assert max(abs(ours[k] - entry["law"][k]) for k in ours) < 1e-12
    exported = magic.read_xdem(magic.detector_error_model_text(circuit, format="xdem"))
    expected = {int(bits[::-1], 2): p for bits, p in entry["law"].items()}
    assert exported.exact_law() == pytest.approx(expected, rel=0, abs=1e-12)
