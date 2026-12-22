"""
Tests of the merging of T gates about one axis, section 17 of sdim/tableau/MAGIC.md.

`sdim.magic` merges a run of gates about one axis whose net weight is Clifford, when no gate and no
fault between them fails to commute with that axis, and only for a circuit whose gates as written
fail the commutation test. The tests check the laws of merged circuits against the dense statevector
tests/_statevector.py at q = 2, 3, 5, 7 for every Pauli at every noise place and for random sets of
several, the refusals that stay (a fault between merged gates, axes that do not commute after
merging) with the statevector showing why, the closed form of the Clifford a run leaves, at q = 2,
3, 5, 7 against dense matrices and at the three large primes, and that a circuit accepted without
merging is not merged.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import sdim
from sdim import Circuit, _magic_merge as mm
from sdim import magic

from . import _magic_circuits as circuits
from . import _magic_reference as ref
from . import _magic_sparse as sparse
from . import _statevector as sv
from .test_magic_model import fault_totals, oracle_points, points, unit_rows

SMALL = (2, 3, 5, 7)
LARGE = (65537, 1000003, 2147483629)
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "T": "T_INV", "T_INV": "T", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
           "CZ_INV": "CZ", "SWAP": "SWAP"}


def lam(d):
    return 2 if d == 3 else 1


def build(d, n, ops, detectors, noise_after=(), channel="d"):
    """An sdim circuit from ops, with an N1 of `channel` on the qudits of op i for every i in noise_after (-1: start)."""
    c = sdim.Circuit(n, d)
    place = {}
    if -1 in noise_after:
        c.add_gate("N1", list(range(n)), prob=0.01, noise_channel=channel)
    for i, op in enumerate(ops):
        c.add_gate(op[0], *op[1:])
        if i in noise_after and op[0] not in ("M", "M_X"):
            place[i] = len(c.operations)
            c.add_gate("N1", list(op[1:]), prob=0.01, noise_channel=channel)
    for det in detectors:
        c.add_gate("DETECTOR", expr=" + ".join(f"{v}*rec[{r}]" for r, v in det.items()))
    return c


def instr(circuit, op):
    """The instruction index of op `op` of `build`, counting only the gates that are not noise or detectors."""
    gates = [i for i, g in enumerate(circuit.operations) if g.name not in ("N1", "N2", "DETECTOR")]
    return gates[op]


def mirrored(rng, qudits, length):
    """A random Clifford+T block on `qudits` with at least one T after an H, and its inverse."""
    block = []
    while not (any(op[0] in ("T", "T_INV") for op in block) and any(op[0] == "H" for op in block)):
        block = []
        for _ in range(length):
            r = rng.random()
            if r < 0.15 and len(qudits) > 1:
                a, b = (int(x) for x in rng.choice(qudits, 2, replace=False))
                block.append((str(rng.choice(["CNOT", "CZ", "SWAP"])), a, b))
            else:
                q = int(rng.choice(qudits))
                block.append((str(rng.choice(["H", "H", "T", "T_INV", "P", "X", "Z"])), q))
    inverse = [(INVERSE[op[0]],) + op[1:] for op in reversed(block)]
    return block + inverse


def merged_cases(d, count=3):
    """
    Accepted circuits of the theory tests with a random block W W^-1 inserted on qudits that hold
    no measurement yet. The circuit is the same unitary, its T gates fail the commutation test as
    written, and merging the block from its middle outwards removes it.
    """
    rng = np.random.default_rng(1000 + d)
    out = [circuits.magic_protocol(d, commuting=False)]
    bases = [circuits.worked_example(d), circuits.magic_protocol(d), circuits.phase_axis(d)]
    while len(out) < count + 1:
        base = bases[len(out) % len(bases)]
        first_meas = min((i for i, op in enumerate(base.ops) if op[0] in ("M", "M_X")), default=len(base.ops))
        at = int(rng.integers(1, first_meas + 1))
        qudits = sorted({op[1] for op in base.ops if op[0] not in ("M", "M_X")})[:2]
        ops = base.ops[:at] + mirrored(rng, qudits, 4) + base.ops[at:]
        circ = ref.Circuit(d, base.n, ops, base.detectors, name=f"{base.name} + block at {at}")
        if magic.analyze(ref.to_sdim(circ))._sweep.merge_report is not None:
            out.append(circ)
    return out


def noisy_merged(circ):
    """
    The sdim circuit of `circ` with a depolarizing N1 after every op, except the noise gates that
    split a merge: each one that `sdim.magic` names in a FAULT_BETWEEN_MERGED_GATES refusal is left
    out, one at a time.
    """
    keep = set(range(-1, len(circ.ops)))
    while True:
        c = build(circ.d, circ.n, circ.ops, circ.detectors, keep)
        try:
            magic.analyze(c)
            return c
        except magic.MagicCircuitError as error:
            assert error.code == "FAULT_BETWEEN_MERGED_GATES", (circ.name, str(error))
            instr = error.noise_gates[0]
            # The op that the named noise gate follows.
            op = sum(1 for g in c.operations[:instr] if g.name != "N1") - 1
            keep.discard(op)


def check_laws(circuit, rng, singles=True, sets=8):
    """Every Pauli at every noise place, and random sets of 2 and 3: the law of the model is the statevector law."""
    d = circuit.dimension
    model = magic.model(circuit, merge=False)
    rows = unit_rows(model)
    an = model.analysis
    places = []
    for g in range(len(model.noise_instruction)):
        qs = [int(q) for q in model.noise_qudits[g] if q >= 0]
        # The Paulis the channel can apply: any (code 0), X only (code 1), Z only (code 2), or the
        # Paulis of its table (code 4).
        code = int(model.noise_code[g])
        for q in qs:
            places.append((g, q, code))
    tables = {g: [tuple(int(v) % d for v in key) for key in
                  circuit.operations[int(model.noise_instruction[g])].params["pauli_probs"]]
              for g in range(len(model.noise_instruction)) if int(model.noise_code[g]) in (4, 5)}
    # A two-qudit table applies its Paulis on both qudits at once: one place per gate.
    pairs = [(g, tuple(int(q) for q in model.noise_qudits[g])) for g in tables if int(model.noise_code[g]) == 5]
    places = [place for place in places if place[2] != 5]
    checked = 0

    def law_points(faults):
        F, T = {}, {}
        for g, pauli in faults:
            f, t = fault_totals(model, rows, g, pauli)
            sparse.dict_add(F, f, 1, d)
            sparse.dict_add(T, t, 1, d)
        return points(model, an.law(F, T))

    for g, (q0, q1) in pairs:
        for x0, z0, x1, z1 in tables[g]:
            faults = [(g, ((q0, x0, z0), (q1, x1, z1)))]
            assert law_points(faults) == oracle_points(circuit, model, faults), faults
            checked += 1
    if singles:
        for g, q, code in places:
            for x, z in tables.get(g) or itertools.product(range(d), repeat=2):
                if (x or z) and not (code == 1 and z) and not (code == 2 and x):
                    faults = [(g, ((q, x, z),))]
                    assert law_points(faults) == oracle_points(circuit, model, faults), faults
                    checked += 1
    for size in (2, 3):
        for _ in range(sets):
            picks = rng.choice(len(places), size=min(size, len(places)), replace=False)
            faults = []
            for i in picks.tolist():
                g, q, code = places[i]
                x, z = (int(v) for v in rng.integers(d, size=2))
                x, z = (x or 1, z) if code != 2 else (0, z or 1)
                if g in tables:
                    x, z = tables[g][int(rng.integers(len(tables[g])))]
                faults.append((g, ((q, x, 0 if code == 1 else z),)))
            assert law_points(faults) == oracle_points(circuit, model, faults), faults
            checked += 1
    return checked


def verdicts(circuit):
    """(deterministic, value) of each detector and observable without noise, from the statevector."""
    law = sv.detector_law(circuit, [], with_noise=False, reference="zero")
    out = []
    for j in range(law.ndim):
        marginal = law.sum(axis=tuple(k for k in range(law.ndim) if k != j))
        out.append((bool(marginal.max() > 1 - 1e-9), int(marginal.argmax())))
    return out


# ------------------------------------------------------------------------------ the fold of a run
@pytest.mark.parametrize("d", SMALL)
def test_fold_is_the_product_of_the_gates(d):
    """
    The diagonal of a run, prod_m t(a_m k + c_m)^(w_m), is P^a Z^b up to a global phase exactly when
    `fold` returns (a, b), for every run of up to three gates, every phase and the powers 1, 2 and
    -1, at q = 2, 3, 5, 7.
    """
    omega = np.exp(2j * np.pi / d)
    k = np.arange(d)
    if d == 2:
        t, p = np.exp(1j * np.pi / 4 * k), 1j ** k            # xtim's T, and P = S at q = 2
    elif d == 3:
        t, p = np.exp(2j * np.pi / 9 * k ** 3), omega ** (k * (k - 1) // 2)
    else:
        t, p = omega ** (k ** 3 * pow(6, -1, d) % d), omega ** (k * (k - 1) // 2)
    z = omega ** k
    modulus = mm.weight_modulus(d)
    for size in (1, 2, 3):
        for weights in itertools.product((1, modulus - 1) + ((2,) if d > 2 else ()), repeat=size):
            # Every phase, and the powers 1, 2 and -1 (every power at q <= 3).
            for phases, powers in itertools.product(itertools.product(range(d), repeat=size - 1),
                                                    itertools.product(sorted({1, 2 % d or 1, d - 1}),
                                                                      repeat=size - 1)):
                phases, powers = (0,) + phases, (1,) + powers
                diag = np.ones(d, dtype=complex)
                for w, c, a in zip(weights, phases, powers):
                    diag = diag * t[(a * k + c) % d] ** w
                result = mm.fold(d, list(weights), list(phases), list(powers))
                ratio = diag / diag[0]
                if result is None:
                    # Not a Clifford: no P^a Z^b matches it.
                    assert not any(np.allclose(ratio, (p ** a * z ** b) / (p[0] ** a * z[0] ** b))
                                   for a in range(4 if d == 2 else d) for b in range(d))
                else:
                    a, b = result
                    clifford = p ** a * z ** b
                    assert np.allclose(ratio, clifford / clifford[0]), (weights, phases, result)


@pytest.mark.parametrize("d", LARGE)
def test_fold_closed_form_at_large_q(d):
    """T about Q and T_INV about w^c Q leave P^-c Z^(-(c^2 + c)/2), at any q >= 5."""
    inv2 = (d + 1) // 2
    for c in (0, 1, 2, d - 1, 123456 % d, d // 2):
        a, b = mm.fold(d, [1, d - 1], [0, c])
        assert a == -c % d and b == -(c * c + c) * inv2 % d
    assert mm.fold(d, [1, 1], [0, 0]) is None
    assert mm.fold(d, [1] * 3 + [d - 3], [0, 5, 7, 9]) is not None


# ------------------------------------------------------------------------------ accepted after merging
@pytest.mark.parametrize("d", SMALL)
def test_merged_circuits_match_the_statevector(d):
    """
    Circuits that need merging, with noise after every op where it does not split a merge: their
    verdicts and values without noise, and the law of every Pauli at every noise place and of random
    sets of 2 and 3, are those of the statevector. Faults before a merged run meet it as one
    Clifford gate, the case that xtim refuses as LAW_LIMITATION_PROPAGATION.
    """
    rng = np.random.default_rng(d)
    merged = 0
    for k, circ in enumerate(merged_cases(d, count=2 if d == 7 else 3)):
        circuit = noisy_merged(circ)
        an = magic.analyze(circuit)
        assert an._sweep.merge_report is not None and an._sweep.merge_report.folded
        merged += len(an._sweep.merge_report.folded)
        expect = verdicts(circuit)
        assert all(ok for ok, _ in expect), circ.name
        assert an.reference.tolist() == [v for _, v in expect], circ.name
        # At q = 7 every single fault on the first circuit, random sets on the others.
        check_laws(circuit, rng, singles=d < 7 or k == 0)
    assert merged >= 3


@pytest.mark.parametrize("d", SMALL)
def test_the_section_15_circuit_is_accepted_without_a_fault_between(d):
    """
    H; T; H; T; T_INV; H_INV; T_INV; H_INV; M (section 15.3): the middle pair merges, and the circuit
    is accepted with noise everywhere except between them, also with a Z-only channel there. A
    depolarizing or an X-only channel between them is refused as FAULT_BETWEEN_MERGED_GATES, and the
    statevector shows why: a fault with an X part there gives a law that is not uniform on a coset.
    """
    ops = [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("T_INV", 0), ("H_INV", 0), ("T_INV", 0), ("H_INV", 0),
           ("M", 0)]
    everywhere = set(range(-1, 8)) - {3}
    accepted = build(d, 1, ops, [{0: 1}], everywhere)
    an = magic.analyze(accepted)
    assert an._sweep.merge_report.folded == ((instr(accepted, 3), instr(accepted, 4)),)
    assert an.num_axes == 2 and an.reference.tolist() == [0]
    check_laws(accepted, np.random.default_rng(d))
    # A Z-only channel between the merged gates commutes with their axis.
    c = build(d, 1, ops, [{0: 1}], everywhere)
    z_only = sdim.Circuit(1, d)
    z_only.add_gate("N1", 0, prob=0.02, noise_channel="p")
    c.operations.insert(instr(c, 4), z_only.operations[0])
    assert magic.analyze(c)._sweep.merge_report.folded
    check_laws(c, np.random.default_rng(d + 1), singles=True, sets=4)
    for channel in ("d", "f"):
        bad = build(d, 1, ops, [{0: 1}], {3}, channel=channel)
        with pytest.raises(magic.MagicCircuitError) as caught:
            magic.model(bad)
        error = caught.value
        assert error.code == "FAULT_BETWEEN_MERGED_GATES" and error.twirl_class == "NONCOMMUTING_MAGIC"
        assert error.gates == (3, 5) and error.noise_gates == (4,)
        assert str(error).startswith("FAULT_BETWEEN_MERGED_GATES: T at instruction 3 and T_INV at instruction 5")
    clean = build(d, 1, ops, [{0: 1}])
    not_coset = sum(not sv.flat_on_coset(sv.detector_law(clean, [sv.Fault(3, 0, x, z)], with_noise=False,
                                                         reference="zero"), d)[0]
                    for x, z in itertools.product(range(d), repeat=2) if x)
    assert not_coset > 0


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_a_run_with_a_phase_leaves_a_diagonal_clifford(d):
    """
    H; T; H; T; X; T_INV; K; H_INV; T_INV; H_INV; M with K = X_INV, Z^lam, P^lam: the run T; X; T_INV
    is about Z and w^-1 Z and leaves P^-1 Z^-1 at q >= 5 (one DIAG op of the sweep), and K undoes
    T^-1 X T, so the circuit is the identity. It is accepted with the noiseless value 0, at every q.
    """
    L = lam(d)
    ops = ([("H", 0), ("T", 0), ("H", 0), ("T", 0), ("X", 0), ("T_INV", 0), ("X_INV", 0)] + [("Z", 0)] * L
           + [("P", 0)] * L + [("H_INV", 0), ("T_INV", 0), ("H_INV", 0), ("M", 0)])
    circuit = build(d, 1, ops, [{0: 1}])
    an = magic.analyze(circuit)
    assert an._sweep.merge_report.folded == ((3, 5),)
    assert an.reference.tolist() == [0] and an.num_axes == 2
    if d > 3:
        assert magic._DIAG in an._sweep.gid.tolist()
    if d in SMALL:
        assert verdicts(circuit) == [(True, 0)]
        noisy = build(d, 1, ops, [{0: 1}], set(range(-1, len(ops))) - {3, 4})
        check_laws(noisy, np.random.default_rng(d), singles=d < 7)


@pytest.mark.parametrize("d", (3,))
def test_three_t_gates_merge_into_z_at_q3(d):
    """At q = 3, T^3 = Z: H; T; H; T; T; T; Z_INV; H_INV; T_INV; H_INV; M is accepted, at q = 5 refused."""
    ops = [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("T", 0), ("T", 0), ("Z_INV", 0), ("H_INV", 0), ("T_INV", 0),
           ("H_INV", 0), ("M", 0)]
    circuit = build(d, 1, ops, [{0: 1}])
    an = magic.analyze(circuit)
    assert an._sweep.merge_report.folded == ((3, 4, 5),)
    assert verdicts(circuit) == [(True, 0)] and an.reference.tolist() == [0]
    noisy = build(d, 1, ops, [{0: 1}], set(range(-1, len(ops))) - {3, 4})
    check_laws(noisy, np.random.default_rng(3))
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(build(5, 1, ops, [{0: 1}]))
    assert caught.value.code == "NONCOMMUTING_T_GATES" and caught.value.twirl_class == "OUTSIDE_T_DEPTH_1"


@pytest.mark.parametrize("d", SMALL)
def test_equal_axes_on_different_qudits_merge(d):
    """
    T 0; SWAP 0 1; T_INV 1 are about one axis, Z_1, on two qudits, and the block H; T; H_INV; H;
    T_INV; H_INV on qudit 1 after them has an axis that does not commute with Z_1. Both pairs merge.
    """
    ops = [("T", 0), ("SWAP", 0, 1), ("T_INV", 1), ("H", 1), ("T", 1), ("H_INV", 1), ("H", 1), ("T_INV", 1),
           ("H_INV", 1), ("M", 1), ("M", 0)]
    circ = ref.Circuit(d, 2, ops, [{0: 1}, {1: 1}], name="swap pair")
    circuit = noisy_merged(circ)
    an = magic.analyze(circuit)
    # After that fold the two other gates are about one axis and commute, so the pass stops.
    assert an._sweep.merge_report.folded == ((instr(circuit, 0), instr(circuit, 2)),)
    assert an.num_axes == 2
    assert verdicts(circuit) == [(True, 0), (True, 0)] and an.reference.tolist() == [0, 0]
    check_laws(circuit, np.random.default_rng(d))


# ------------------------------------------------------------------------------ what stays refused
@pytest.mark.parametrize("d", SMALL + LARGE)
def test_noncommuting_after_merging_is_refused_by_name(d):
    """
    T; H; T on one qudit has nothing to merge, and T; H; T; T is refused at q >= 3, where T^2 is not a
    Clifford gate. At q = 2, T T = P and the circuit merges, as xtim's T; H; T; T does.
    """
    for tail in (["T"], ["T", "T"]) if d > 2 else (["T"],):
        ops = [("T", 0), ("H", 0)] + [(name, 0) for name in tail] + [("M", 0)]
        with pytest.raises(magic.MagicCircuitError) as caught:
            magic.analyze(build(d, 1, ops, [{0: 1}]))
        error = caught.value
        assert error.code == "NONCOMMUTING_T_GATES" and error.twirl_class == "OUTSIDE_T_DEPTH_1"
        assert error.gates == (0, 2)


@pytest.mark.parametrize("d", SMALL)
def test_accepted_circuits_are_not_merged(d):
    """A circuit whose gates commute as written takes the path it took before merging existed."""
    for circ in circuits.accepted_circuits(d) + [circuits.worked_example(d)]:
        an = magic.analyze(ref.to_sdim(circ))
        assert an._sweep.merge_report is None


@pytest.mark.parametrize("d,weight", [(3, "T"), (5, "T^3"), (7, "T^4")])
def test_refusals_name_the_rotation_of_a_decomposed_gate(d, weight):
    """A rotation of a decomposed gate is named as xtim names it: its own name, its gate and its place."""
    c = sdim.Circuit(2, d)
    for op in (("H", 0), ("T", 0), ("H", 0), ("CS", 0, 1), ("M", 0)):
        c.add_gate(*op)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(c)
    assert str(caught.value).startswith(f"NONCOMMUTING_T_GATES: T at instruction 1 (qudit 0) and {weight} (CS, "
                                        "rotation 1/3) at instruction 3 (qudit 1) have axes that do not commute")


# ------------------------------------------------------------------------------ xtim at q = 2
XTIM_DATA = Path(__file__).resolve().parent / "testdata" / "xtim" / "merge_verdicts.json"


def sdim_verdict(text):
    """sdim's verdict on Stim text at q = 2, as xtim's class: None for a circuit sdim runs, or skip."""
    from sdim.stim_io import from_stim
    try:
        magic.model(from_stim(text))
    except magic.MagicCircuitError as error:
        if error.code == "UNSUPPORTED_DIMENSION":
            pytest.skip("sdim.magic does not run q = 2 yet")
        if error.code == "NONDETERMINISTIC_DETECTOR":
            # xtim samples such a detector as a gauge detector, sdim refuses it: not a verdict on merging.
            return None
        return error.twirl_class
    return None


def xtim_class(verdict):
    """xtim's verdict as the class sdim maps it to: refusals by merging, None for a circuit sdim runs."""
    return None if verdict in ("accept", "LAW_LIMITATION_PROPAGATION") else verdict


def test_merge_verdicts_agree_with_xtim_at_q2():
    """
    On 200 small qubit circuits, sdim accepts what xtim's merge rule accepts, LAW_LIMITATION_PROPAGATION
    included, and refuses the others under the matching class (section 17.7 of the note). The verdicts
    of xtim are stored by tests/testdata/xtim/make_merge_verdicts.py.
    """
    data = json.loads(XTIM_DATA.read_text())
    kinds = {xtim_class(c["verdict"]) for c in data["circuits"]}
    assert kinds == {None, "OUTSIDE_T_DEPTH_1", "NONCOMMUTING_MAGIC"}
    for c in data["circuits"]:
        assert sdim_verdict(c["text"]) == xtim_class(c["verdict"]), c


def test_merge_verdicts_agree_with_live_xtim_at_q2():
    """The same comparison on fresh circuits, run through xtim itself (needs SDIM_XTIM_PYTHON)."""
    from ._xtim import require_xtim
    require_xtim()
    sdim_verdict("H 0\nM 0\nDETECTOR rec[-1]\n")
    sys.path.insert(0, str(XTIM_DATA.parent))
    try:
        import make_merge_verdicts as make
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(2024)
    texts = [make.circuit(rng, kind) for kind in ["mirror", "tail", "random"] * 10]
    for text, verdict in zip(texts, make.verdicts(texts)):
        assert sdim_verdict(text) == xtim_class(verdict), text


def checked_qudit(d, rounds):
    """
    A qudit in T|+> checked `rounds` times (T_INV, CNOT from an ancilla in |+>, T, M_X and RESET of the
    ancilla), with the block H; T; H_INV; H; T_INV; H_INV on the qudit at the start of every check and
    depolarizing noise after the block and after the CNOT. The qubit version is refused by xtim as
    LAW_LIMITATION_PROPAGATION (xtim 4.4.0 at 64 and 256 rounds): its propagation table meets the
    faults of an earlier round before the gates of a block merge.
    """
    c = sdim.Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    for r in range(rounds):
        c.add_gate("T_INV", 0)
        for g in ("H", "T", "H_INV", "H", "T_INV", "H_INV"):
            c.add_gate(g, 0)
        c.add_gate("N1", 0, prob=0.01)
        c.add_gate("H", 1)
        c.add_gate("CNOT", 1, 0)
        c.add_gate("T", 0)
        c.add_gate("N1", [0, 1], prob=0.01)
        c.add_gate("M_X", 1)
        c.add_gate("RESET", 1)
        c.add_gate("DETECTOR", expr=f"rec[{r}]")
    c.add_gate("T_INV", 0)
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr=f"rec[{rounds}]")
    return c


@pytest.mark.parametrize("d", SMALL)
def test_a_circuit_that_xtim_refuses_as_propagation_limited_is_exact(d):
    """The law of every Pauli at every noise place of `checked_qudit` with two rounds is the statevector law."""
    circuit = checked_qudit(d, 2)
    an = magic.analyze(circuit)
    assert len(an.merged_gates) >= 2
    assert verdicts(circuit) == [(True, v) for v in an.reference.tolist()]
    check_laws(circuit, np.random.default_rng(d), sets=6)


@pytest.mark.parametrize("d", (3, 2147483629))
def test_merging_keeps_the_model_size_of_the_circuit_without_the_blocks(d):
    """The merged `checked_qudit` has the axes of the circuit without the blocks, up to one pair, at 64 rounds."""
    model = magic.model(checked_qudit(d, 64))
    assert len(model.analysis.merged_gates) >= 64
    assert model.analysis.num_axes <= 2 * 64 + 2


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_decomposed_gates_merge_with_their_weights(d):
    """
    CS; CS_INV between T and T_INV on an axis X: the weighted rotations of the two gates cancel
    run by run, and the circuit is the identity. At q = 3, 5, 7 the law of every Pauli at every
    noise place outside the runs is the statevector law.
    """
    ops = [("H", 0), ("H", 1), ("T", 0), ("H", 0), ("CS", 0, 1), ("CS_INV", 0, 1), ("H_INV", 0), ("T_INV", 0),
           ("H_INV", 0), ("H_INV", 1), ("M", 0), ("M", 1)]
    circ = ref.Circuit(d, 2, ops, [{0: 1}, {1: 1}], name="cs pair") if d in SMALL else None
    circuit = noisy_merged(circ) if d in SMALL else build(d, 2, ops, [{0: 1}, {1: 1}])
    an = magic.analyze(circuit)
    assert an.merged_gates and an.reference.tolist() == [0, 0]
    assert any(len(set(run)) == 2 for run in an.merged_gates)     # a run with rotations of CS and CS_INV
    if d in SMALL:
        assert verdicts(circuit) == [(True, 0), (True, 0)]
        check_laws(circuit, np.random.default_rng(d), singles=d < 7)



@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("mid", ["M_X", "RESET"])
def test_a_record_or_reset_between_gates_keeps_them_apart(d, mid):
    """
    A record or a RESET of another qudit that an axis reaches makes its label differ (section 17.6,
    item 1): these circuits have random detectors and are refused, although every gate on qudit 1
    and the gates on qudit 0 would otherwise merge.
    """
    c = sdim.Circuit(2, d)
    for g in ("H", "T", "H", "T", "T_INV", "H_INV", "T_INV", "H_INV"):
        c.add_gate(g, 1)
    if mid == "M_X":
        tail, det = ["H", "T", "M_X", "T_INV", "M_X"], f"rec[0] + {d - 1}*rec[1]"
    else:
        tail, det = ["RESET", "H", "T", "H_INV", "RESET", "H", "T_INV", "H_INV", "M"], "rec[0]"
    for g in tail:
        c.add_gate(g, 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr=det)
    assert sv.detector_law(c, [], with_noise=False, reference="zero").max() < 1 - 1e-9
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(c)
    assert caught.value.code == "NONDETERMINISTIC_DETECTOR"


@pytest.mark.parametrize("d", SMALL)
def test_a_table_channel_is_tested_by_its_paulis(d):
    """
    Two gates about an axis of the type XZ with a table channel of one Pauli between them (section
    17.5): a Pauli that commutes with the axis lets them merge, and the law of every fault is the
    statevector law. One that does not keeps them apart, and the statevector law of that fault
    between them is not uniform on a coset. The unit faults X and Z of the table both fail to
    commute with the axis, so a test on them alone would refuse every case.
    """
    head = [("H", 0), ("T", 0), ("H", 0), ("P_INV", 0), ("H_INV", 0), ("T", 0), ("H", 0), ("P", 0)]
    tail = [("P_INV", 0), ("H_INV", 0), ("T_INV", 0), ("H", 0), ("P", 0), ("H_INV", 0), ("T_INV", 0), ("H_INV", 0),
            ("M", 0)]
    seen = set()
    for pauli in ((1, 1), (1, d - 1), (1, 0), (0, 1)):
        c = sdim.Circuit(1, d)
        for op in head:
            c.add_gate(*op)
        c.add_gate("N1", 0, pauli_probs={pauli: 0.05})
        for op in tail:
            c.add_gate(*op)
        c.add_gate("DETECTOR", expr="rec[0]")
        try:
            an = magic.analyze(c)
        except magic.MagicCircuitError as error:
            assert error.code == "FAULT_BETWEEN_MERGED_GATES", (pauli, str(error))
            law = sv.detector_law(c, [sv.Fault(8, 0, *pauli)], with_noise=False, reference="zero")
            assert not sv.flat_on_coset(law, d)[0], pauli
            seen.add("refused")
            continue
        assert an.merged_gates and an.reference.tolist() == [0]
        check_laws(c, np.random.default_rng(d), sets=2)
        seen.add("accepted")
    assert seen == {"accepted", "refused"}


def test_xtims_y_only_fixture_is_not_kept_apart():
    """
    xtim's ch_pair_pc1_y_only (tests/test_jb1_noncommuting.py of xtim): a Y-only channel between
    two CH gates about one axis does not keep them apart. xtim accepts the circuit, and samples its
    random detectors as gauge detectors. sdim refuses it for those detectors only.
    """
    from sdim.stim_io import from_stim
    tail = "R 15\nX_ERROR(0.1) 15\nM 15\nDETECTOR rec[-1]\n"
    text = ("H 5\nT 5\nCH 5 1\nH 0\nCH 1 0\nPAULI_CHANNEL_1(0,0.1,0) 0\nCH 1 0\nMX 0 5\nDETECTOR rec[-2]\n"
            "DETECTOR rec[-1]\n" + tail)
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.model(from_stim(text))
    assert caught.value.code == "NONDETERMINISTIC_DETECTOR"
    assert sdim_verdict(text) is None and xtim_class("accept") is None


@pytest.mark.parametrize("d", (3, 5, 7) + LARGE)
def test_gates_about_q_and_its_inverse_merge(d):
    """
    H; T; H; T; H; H; T; H_INV; H_INV; H_INV; T_INV; H_INV; M is the identity. Its gates 3 and 6 are
    about Q and Q^-1 up to a phase, and T about Q^a is a rotation about Q of weight a^3 (section
    17.2), so they cancel and the circuit is accepted. At q = 2 every power is 1 and H_INV is H, so
    the circuit is another one.
    """
    ops = [("H", 0), ("T", 0), ("H", 0), ("T", 0), ("H", 0), ("H", 0), ("T", 0), ("H_INV", 0), ("H_INV", 0),
           ("H_INV", 0), ("T_INV", 0), ("H_INV", 0), ("M", 0)]
    circuit = build(d, 1, ops, [{0: 1}])
    an = magic.analyze(circuit)
    assert an.merged_gates == ((3, 6),) and an.reference.tolist() == [0]
    if d in SMALL:
        assert verdicts(circuit) == [(True, 0)]
        noisy = build(d, 1, ops, [{0: 1}], set(range(-1, len(ops))) - {3, 4, 5})
        check_laws(noisy, np.random.default_rng(d), singles=d < 7)


@pytest.mark.parametrize("d", (3, 5))
def test_the_named_blocked_pair_is_the_one_that_matters(d):
    """
    T 0; N1 0; T_INV 0 commute with every gate, and the circuit of section 15.3 on qudit 1 has an N1
    between its middle gates. The refusal names the pair on qudit 1, whose merge the circuit needs.
    """
    c = sdim.Circuit(2, d)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("T_INV", 0)
    for g in ("H", "T", "H", "T"):
        c.add_gate(g, 1)
    c.add_gate("N1", 1, prob=0.01)
    for g in ("T_INV", "H_INV", "T_INV", "H_INV"):
        c.add_gate(g, 1)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.analyze(c)
    assert caught.value.code == "FAULT_BETWEEN_MERGED_GATES"
    assert caught.value.gates == (6, 8) and caught.value.noise_gates == (7,)



def class_key_circuits(d, channel):
    """
    Two gates about one axis, kept apart or not by the channel between them (section 17.5).

    With channel "N1" the axis at the noise place is Y and the channel is the uniform class-key
    channel {X*, Z*, X*Z*}: one subgroup mechanism over X and Z, which holds X and Z. With channel
    "N2" the axis is Z_0 Z_1 and the channel is {X*,I; I,X*; X*,X*}, the subgroup of X_0 and X_1. With
    "table" it is the one Pauli X_0 X_1^-1, which commutes with Z_0 Z_1.
    """
    if channel == "N1":
        c = sdim.Circuit(1, d)
        for g in ("H", "T", "H", "T", "H", "P"):
            c.add_gate(g, 0)
        c.add_gate("N1", 0, pauli_probs={"X*": 0.05, "Z*": 0.05, "X*Z*": 0.05})
        for g in ("P_INV", "H_INV", "T_INV", "H", "T_INV", "H_INV", "M"):
            c.add_gate(g, 0)
        c.add_gate("DETECTOR", expr="rec[0]")
        return c
    c = sdim.Circuit(2, d)
    for g in ("H", "T", "H", "T"):
        c.add_gate(g, 0)
    c.add_gate("CNOT_INV", 1, 0)
    if channel == "N2":
        c.add_gate("N2", 0, 1, pauli_probs={"X*,I": 0.02, "I,X*": 0.02, "X*,X*": 0.02})
    else:
        c.add_gate("N2", 0, 1, pauli_probs={(1, 0, d - 1, 0): 0.02})
    c.add_gate("CNOT", 1, 0)
    for g in ("T_INV", "H_INV", "T_INV", "H_INV", "M"):
        c.add_gate(g, 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    return c


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("channel", ["N1", "N2"])
def test_a_class_key_mechanism_keeps_gates_apart_by_its_subgroup(d, channel):
    """
    A mechanism of a channel of class keys applies every element of the group that its unit faults
    span, so it keeps two gates apart when one of its unit faults fails to commute with their axis,
    at q = 2 as at odd q, although the product of its unit faults commutes with that axis at
    q = 2. The statevector shows a fault of the mechanism between the gates whose law is not uniform
    on a coset.
    """
    if channel == "N1" and d > 2:
        pytest.skip("the axis Y of the circuit is a qubit axis")
    c = class_key_circuits(d, channel)
    assert verdicts(c) == [(True, 0)] * len(verdicts(c))
    with pytest.raises(magic.MagicCircuitError) as caught:
        magic.model(c)
    assert caught.value.code == "FAULT_BETWEEN_MERGED_GATES"
    noise = caught.value.noise_gates[0]
    qudits = (0,) if channel == "N1" else (0, 1)
    flat = [sv.flat_on_coset(sv.detector_law(c, [sv.Fault(noise, q, 1, 0)], with_noise=False,
                                             reference="zero"), d)[0] for q in qudits]
    assert not all(flat)


@pytest.mark.parametrize("d", SMALL)
def test_a_two_qudit_table_that_commutes_with_the_axis_keeps_nothing_apart(d):
    """The one Pauli X_0 X_1^-1 between two gates about Z_0 Z_1: the gates merge, and the law is exact."""
    c = class_key_circuits(d, "table")
    an = magic.analyze(c)
    assert an.merged_gates and an.reference.tolist() == [0, 0]
    check_laws(c, np.random.default_rng(d), sets=0)


@pytest.mark.parametrize("d", (3, 7) + LARGE)
def test_a_table_fault_between_merged_gates_is_tested_exactly(d):
    """
    A two-qudit Pauli between two gates about one axis splits their merge exactly when it does not commute with the
    axis. Its four products of residues near q sum past 2**63 at large q, which used to wrap around: a fault that does
    not commute could pass, and one that commutes could refuse the circuit.
    """
    rng = np.random.default_rng(d % 1000)
    signs = np.array(list(np.ndindex(2, 2, 2, 2))) * (d - 2) + 1                   # each exponent is 1 or q - 1
    commuting = split = 0
    for axis in signs.tolist():
        # The commutator of X^a Z^b X^c Z^e with the axis is a z0 - b x0 + c z1 - e x1.
        weights = [axis[1], -axis[0], axis[3], -axis[2]]
        for step in (0, 0, 1, 1444 % d):
            fault = [int(d - 1 - rng.integers(min(d - 1, 1500))) if w % d == d - 1 else int(rng.integers(1, min(d, 1500)))
                     for w in weights]
            rest = sum(w * f for w, f in zip(weights[:3], fault))
            fault[3] = (step - rest) * pow(weights[3], -1, d) % d
            product = sum(w * f for w, f in zip(weights, fault)) % d
            assert product == step
            c = Circuit(2, d)
            x0, z0, x1, z1 = axis
            pauli = f"X0^{x0}*Z0^{z0}*X1^{x1}*Z1^{z1}"
            c.add_gate("T", 0)
            c.add_gate("TPP", pauli=pauli)
            c.add_gate("N2", 0, 1, pauli_probs={tuple(fault): 0.1})
            c.add_gate("TPP_INV", pauli=pauli)
            c.add_gate("T_INV", 0)
            c.add_gate("M", 0)
            c.add_gate("DETECTOR", expr="rec[0]")
            if product:
                with pytest.raises(magic.MagicCircuitError) as info:
                    magic.analyze(c)
                assert info.value.code == "FAULT_BETWEEN_MERGED_GATES", (axis, fault)
                split += 1
            else:
                assert magic.analyze(c)._sweep.merge_report.folded, (axis, fault)
                commuting += 1
    assert commuting >= 32 and split >= 16


def nested(d, depth, noise=False):
    """
    The mirror (T H)^k (H^-1 T^-1)^k of depth k on qudit 0 of two: each round of the pass removes the
    innermost pair. With `noise`, a Z channel on qudit 0 and a depolarizing one on qudit 1 after every
    gate, so that removing a pair brings two fault positions together.
    """
    c = sdim.Circuit(2, d)
    c.add_gate("H", 0)
    gates = [("T", "H")] * depth + [("H_INV", "T_INV")] * depth
    for pair in gates:
        for g in pair:
            c.add_gate(g, 0)
            if noise:
                c.add_gate("N1", 0, pauli_probs={(0, 1): 0.01})
                c.add_gate("N1", 1, prob=0.01)
    c.add_gate("H_INV", 0)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    return c


def merge_rounds(circuit, monkeypatch, restrict):
    """
    The rounds of the pass on `circuit` that find anticommuting axes, as the data that the runs are
    read from, and the number of sweeps. Without `restrict` every round is a sweep.
    """
    rounds, sweeps = [], [0]
    runs, sweep_round = mm._runs, mm._sweep_round

    def record(rnd, block):
        _, first, inverse = np.unique(rnd.group, return_index=True, return_inverse=True)
        rounds.append((rnd.axis_op.tolist(), first[inverse.reshape(-1)].tolist(), rnd.lead.tolist(),
                       rnd.phase.tolist(), rnd.last_anti.tolist(), rnd.last_noise_op.tolist(),
                       rnd.last_noise_gate.tolist(), block))
        return runs(rnd, block)

    def count(*args):
        sweeps[0] += 1
        return sweep_round(*args)

    with monkeypatch.context() as patch:
        patch.setattr(mm, "_runs", record)
        patch.setattr(mm, "_sweep_round", count)
        if not restrict:
            patch.setattr(mm, "_restrict", lambda *args: None)
        try:
            outcome = magic.analyze(circuit).reference.tolist()
        except magic.MagicCircuitError as error:
            outcome = (error.code, str(error))
    return rounds, sweeps[0], outcome


@pytest.mark.parametrize("d", SMALL + LARGE[:1])
def test_a_round_read_from_the_round_before_is_the_round_of_a_sweep(d, monkeypatch):
    """
    After a round whose runs all fold to the identity, the next round is read from it (section 17.6):
    on nested mirrors, with and without faults, and on random merged circuits with noise, every round
    is the round that a sweep gives, and the outcome is the same. The mirror of depth 40 needs a few
    sweeps instead of 40, and `checked_qudit`, with its faults, one instead of two.
    """
    rng = np.random.default_rng(d)
    cases = [nested(d, 40), nested(d, 12, noise=True), checked_qudit(d, 6)]
    for _ in range(6):
        block = mirrored(rng, [0, 1], 6)
        ops = [("H", 0)] + block + [("H_INV", 0), ("M", 0), ("M", 1)]
        cases.append(build(d, 2, ops, [{0: 1}, {1: 1}], noise_after=set(rng.choice(len(ops), 4).tolist())))
    for c in cases:
        read, sweeps, outcome = merge_rounds(c, monkeypatch, restrict=True)
        swept, every, swept_outcome = merge_rounds(c, monkeypatch, restrict=False)
        assert read == swept and outcome == swept_outcome
        assert sweeps <= every
    _, sweeps, _ = merge_rounds(cases[0], monkeypatch, restrict=True)
    _, every, _ = merge_rounds(cases[0], monkeypatch, restrict=False)
    assert every >= 39 and sweeps <= 3
    _, sweeps, _ = merge_rounds(cases[2], monkeypatch, restrict=True)
    _, every, _ = merge_rounds(cases[2], monkeypatch, restrict=False)
    assert (sweeps, every) == (1, 2)


@pytest.mark.parametrize("d", (2, 3, 7))
def test_a_probe_class_stores_the_latest_ops_of_each_target(d):
    """
    A probe of class c (flag c + 2) stores a target only at the class_limit largest ops at which probes
    of its class hold it, with every probe at such an op, and a check probe ends the sweep at the first
    target at or above stop_target: against the same sweep without classes on `checked_qudit`.
    """
    sweep = magic._Sweep(checked_qudit(d, 5))
    gid = sweep.gid
    probe_op = np.concatenate((sweep.axis_op, np.flatnonzero(gid == magic._RESET)))
    probe_qudit = np.concatenate((sweep.axis_qudit, sweep.qa[gid == magic._RESET]))
    rng = np.random.default_rng(d)
    probe_kind = rng.integers(0, 2, len(probe_op))

    def run(*args, **kwargs):
        return magic._magic_qubit.run_sweep(sweep, *args, **kwargs) if d == 2 else sweep.run(*args, **kwargs)

    full = run(probe_op, probe_qudit, probe_kind)
    n_real = sweep.num_detectors + sweep.num_observables
    for limit in (1, 2, 3):
        flags = rng.integers(2, 4, len(probe_op))
        if d == 2:
            ptr, tgt, _, _, _ = magic._magic_qubit._qubit_kernel(
                sweep.gid, sweep.qa, sweep.qb, sweep.mul_a, sweep.mul_inv, sweep.rec_of_op, sweep.rptr, sweep.rtgt,
                sweep.rcoef, np.argsort(-probe_op, kind="stable"), probe_op, probe_qudit, probe_kind, flags,
                sweep.num_qudits, n_real + sweep.num_axes, 0, 0, limit)
        else:
            ptr, tgt, _, _, _ = magic._magic_kernel(
                sweep.gid, sweep.qa, sweep.qb, sweep.mul_a, sweep.mul_inv, sweep.rec_of_op, sweep.rptr, sweep.rtgt,
                sweep.rcoef, np.argsort(-probe_op, kind="stable"), probe_op, probe_qudit, probe_kind, flags, d,
                sweep.num_qudits, n_real + sweep.num_axes, 0, 0, limit)
        for c in (2, 3):
            held: dict = {}
            for k in np.flatnonzero(flags == c).tolist():
                for t in full[1][full[0][k]:full[0][k + 1]].tolist():
                    held.setdefault(t, set()).add(int(probe_op[k]))
            for k in np.flatnonzero(flags == c).tolist():
                expect = [t for t in full[1][full[0][k]:full[0][k + 1]].tolist()
                          if int(probe_op[k]) in sorted(held[t], reverse=True)[:limit]]
                assert tgt[ptr[k]:ptr[k + 1]].tolist() == expect
    # The checks: the axis probes, with a stop at the first axis that one of them holds.
    n_axes = sweep.num_axes
    stopped = run(probe_op, probe_qudit, np.ones(len(probe_op), dtype=np.int64), stop_probes=n_axes,
                  stop_target=n_real)
    unstopped = run(probe_op, probe_qudit, np.ones(len(probe_op), dtype=np.int64))
    clash = [k for k in range(n_axes) if (unstopped[1][unstopped[0][k]:unstopped[0][k + 1]] >= n_real).any()]
    assert clash, "checked_qudit as written has axes that do not commute"
    last = max(clash)
    read = [k for k in range(len(probe_op)) if probe_op[k] >= probe_op[last]]
    for k in range(len(probe_op)):
        mine = stopped[1][stopped[0][k]:stopped[0][k + 1]].tolist()
        assert mine == (unstopped[1][unstopped[0][k]:unstopped[0][k + 1]].tolist() if k in read else [])
