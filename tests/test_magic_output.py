"""
Exact output fidelity and the output-state helpers of sdim.magic (section 22 of `sdim/tableau/MAGIC.md`).

Laws are compared exactly with the dense statevector of `tests/_statevector.py`: for every fault at
the noise places of small random circuits, and for every outcome of the detectors and observables,
the fidelity of the output register with its noiseless state. The reference code of
`tests/_magic_output_reference.py` checks the version of section 22.6 that conditions on every
record. The three large primes are checked on closed forms.
"""

import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_output import (OutputShots, OutputState, RecordFidelity, _product_mod, compile_fidelity,
                                correction_from_observables, extract_frame, output_candidates, output_is_deterministic,
                                output_state)
from sdim.magic import Hypothesis, MagicCircuitError
from sdim.stim_io import from_stim

from . import _magic_output_reference as ref
from . import _statevector as sv

ONE = ["H", "H_INV", "P", "P_INV", "X", "Z"]
TWO = ["CNOT", "CZ", "SWAP", "CNOT_INV"]
LARGE = (65537, 1000003, 2147483629)


# ----------------------------------------------------------------------------------- helpers
def _random_circuit(rng, d, n, out, length):
    c = Circuit(n, d)
    for q in range(n):
        if rng.random() < 0.6:
            c.add_gate("H", q)
    for _ in range(length):
        r = rng.random()
        if r < 0.3:
            c.add_gate(rng.choice(["T", "T_INV"]), rng.randrange(n))
        elif r < 0.55:
            c.add_gate(rng.choice(ONE), rng.randrange(n))
        elif r < 0.8:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        else:
            rest = [q for q in range(n) if q not in out]
            if rest:
                c.add_gate(rng.choice(["M", "M_X", "RESET", "M"]), rng.choice(rest))
    return c


def _strict(c, out):
    try:
        ref._analyze(c, compress=False, check=False, chains=False)
    except MagicCircuitError:
        return False
    try:
        return ref.noiseless_output(c, out) is not None
    except ValueError:
        return False


def _deterministic_parities(c):
    """A basis of the record parities that are deterministic without noise (small circuits only)."""
    d = c.dimension
    records = [rec for _, rec, _ in sv.branches(c, with_noise=False)]
    n = len(records[0])
    found, rows = [], []
    for coeffs in itertools.product(range(d), repeat=n):
        if not any(coeffs):
            continue
        if len({sum(a * r for a, r in zip(coeffs, rec)) % d for rec in records}) != 1:
            continue
        row = {i: a for i, a in enumerate(coeffs) if a}
        if len(ref.rref(rows + [row], d)) > len(rows):
            rows.append(row)
            found.append(coeffs)
    return found


def _noisy(c, places, parities, n_obs):
    """c with an N1 gate after each place (instruction, qudit), and the parities as observables, then detectors."""
    d = c.dimension
    new = Circuit(c.num_qudits, d)
    after = {}
    for t, q in places:
        after.setdefault(t, []).append(q)
    for q in after.get(-1, []):
        new.add_gate("N1", q, prob=0.01)
    for i, op in enumerate(c.operations):
        if op.target_index is not None:
            new.add_gate(op.name, op.qudit_index, op.target_index)
        else:
            new.add_gate(op.name, op.qudit_index)
        for q in after.get(i, []):
            new.add_gate("N1", q, prob=0.01)
    for k, coeffs in enumerate(parities):
        expr = " + ".join(f"{a}*rec[{i}]" for i, a in enumerate(coeffs) if a)
        new.add_gate("LOGICAL_OBSERVABLE" if k < n_obs else "DETECTOR", expr=expr)
    return new


def _rows_of(fid, gate, x, z):
    """The rows and coefficients of the fault X^x Z^z of noise gate `gate` (an unmerged model)."""
    model = fid._magic_model
    rows, coefs = [], []
    for r in range(fid.num_fault_rows):
        if int(model.fault_gate[r]) == gate:
            rows.append(r)
            coefs.append(x if int(model.fault_kind[r]) == 0 else z)
    return rows, coefs


def _pauli_dense(d, xs, zs):
    p = np.ones((1, 1))
    for x, z in zip(xs, zs):
        p = np.kron(p, sv.pauli_matrix(d, x, z))
    return p


def _statevector_fidelities(c, out, phi, faults, correction):
    """{(detector values, observable values): F}, the fidelity given each outcome, by the statevector."""
    d, n = c.dimension, c.num_qudits
    dets, obss = sv.detectors(c)
    reference = sv.reference_record(c)
    p_c = None if correction is None else _pauli_dense(d, correction[0], correction[1])
    groups = {}
    for w, rec, psi in sv.branches(c, faults=faults, with_noise=False):
        key = (tuple((f(rec) - f(reference)) % d for f in dets), tuple((f(rec) - f(reference)) % d for f in obss))
        rho = ref.partial_trace_keep(psi, out, n, d)
        if p_c is not None:
            rho = p_c @ rho @ p_c.conj().T
        f = float(np.real(np.vdot(phi, rho @ phi)))
        p, fw = groups.get(key, (0.0, 0.0))
        groups[key] = (p + w, fw + w * f)
    return {k: fw / p for k, (p, fw) in groups.items() if p > 1e-12}


def _check_fidelity_against_statevector(c, out, rng, pairs):
    d = c.dimension
    parities = _deterministic_parities(c)
    n_obs = 1 if len(parities) > 1 and rng.random() < 0.5 else 0
    places = sorted(rng.sample([(t, q) for t in range(-1, len(c.operations)) for q in range(c.num_qudits)], 2))
    noisy = _noisy(c, places, parities, n_obs)
    fid = compile_fidelity(noisy, output=out, merge=False)
    model = fid._magic_model
    phi = ref.noiseless_output(noisy, out)
    # The noise gates of the circuit (at q = 2 the model also has the correction channels after it).
    gates = [g for g in range(len(model.noise_instruction)) if model.noise_instruction[g] < len(noisy.operations)]
    singles = [((g, x, z),) for g in gates for x in range(d) for z in range(d) if x or z]
    sets = singles
    if pairs:
        sets = singles + [a + b for a, b in itertools.combinations(singles[::max(1, len(singles) // 6)], 2)]
    checked = 0
    for faults in sets:
        rows, coefs, sv_faults = [], [], []
        for g, x, z in faults:
            r, cf = _rows_of(fid, g, x, z)
            rows += r
            coefs += cf
            sv_faults.append(sv.Fault(int(model.noise_instruction[g]), int(model.noise_qudits[g][0]), x, z))
        correction = None
        if rng.random() < 0.5:
            correction = ([rng.randrange(d) for _ in out], [rng.randrange(d) for _ in out])
        expected = _statevector_fidelities(noisy, out, phi, sv_faults, correction)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows, dtype=np.int64), np.array(coefs, dtype=np.int64))
        for (det, obs), f in expected.items():
            shots = OutputShots(np.array([det], dtype=np.int64).reshape(1, -1),
                                np.array([obs], dtype=np.int64).reshape(1, -1), hyp)
            corr = None if correction is None else np.array([correction])
            got = fid.evaluate(shots, 0, correction=corr)
            assert abs(got - f) < 1e-9, (faults, det, obs, correction, got, f)
            checked += 1
    return checked


def _strict_circuits(d, seed, count, max_records=4):
    rng = random.Random(seed)
    found = tries = 0
    while found < count and tries < 30000:
        tries += 1
        n = rng.choice([2, 3])
        out = sorted(rng.sample(range(n), rng.choice([1, 1, 2]) if n == 3 else 1))
        c = _random_circuit(rng, d, n, out, rng.randrange(5, 10))
        if not any(op.name in ("T", "T_INV") for op in c.operations):
            continue
        if any(op.name in ("M", "M_X") and op.qudit_index in out for op in c.operations):
            continue
        if sum(op.name in ("M", "M_X") for op in c.operations) > max_records:
            continue
        if not _strict(c, out):
            continue
        found += 1
        yield c, out, rng
    assert found == count


# -------------------------------------------------------------------------- Theorem 22.3
@pytest.mark.parametrize("d,seed,count", [(2, 24, 25), (3, 23, 8), (5, 21, 8), (7, 22, 4)])
def test_fidelity_matches_the_statevector_for_every_single_fault(d, seed, count):
    for c, out, rng in _strict_circuits(d, seed, count):
        assert _check_fidelity_against_statevector(c, out, rng, pairs=False) > 0


@pytest.mark.parametrize("d,seed,count", [(2, 33, 10), (3, 31, 3), (5, 32, 3)])
def test_fidelity_matches_the_statevector_for_pairs_of_faults(d, seed, count):
    for c, out, rng in _strict_circuits(d, seed, count, max_records=3):
        assert _check_fidelity_against_statevector(c, out, rng, pairs=True) > 0


@pytest.mark.parametrize("d,circuit_route", [(2, True), (3, True), (3, False)])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_output_corrections_stay_separate_from_physical_flips(monkeypatch, d, circuit_route, merge, count):
    from sdim import _magic_output

    monkeypatch.setattr(_magic_output, "_CIRCUIT_ROUTE", circuit_route)
    c = Circuit(2, d)
    c.add_gate("I", 0)
    for _ in range(count):
        c.add_gate("N1", 1, noise_channel="f", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    fid = compile_fidelity(c, output=[1], merge=merge)
    model = fid._magic_model
    n = min(count, 1) if merge else count
    assert fid.num_fault_rows == n
    np.testing.assert_array_equal(fid._correction_rows, [[n, -1 if circuit_route else n + 1]])
    np.testing.assert_array_equal(model.source_gate, np.arange(count + int(circuit_route)))
    np.testing.assert_array_equal(model.source_ptr[:n + 1], [0, count] if n == 1 else np.arange(n + 1))
    if circuit_route:
        assert model.source_ptr[-1] == count + 1
        assert model.fault_gate[n] == count
        assert model.noise_instruction[count] == len(c.operations)

    # A uniform subgroup parameter pi gives mass pi/d to each nonzero X power.
    pi = 0.25 * d / (d - 1)
    expected = 1 - (1 - pi) ** count if merge else pi
    np.testing.assert_allclose(fid.model.probability, [expected] * n + [0.])
    for powers in itertools.product(range(d), repeat=n):
        hyp = Hypothesis(np.array([0, n]), np.arange(n), np.array(powers, dtype=np.int64))
        shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 1), dtype=np.int64), hyp)
        for x in range(d):
            correction = np.array([[[x], [0]]])
            assert fid.evaluate(shots, 0, correction=correction) == float((sum(powers) + x) % d == 0)


def test_rank_one_correction_follows_physical_bell_pair_noise():
    c = Circuit(3, 2)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 0, prob=0.125)
    fid = compile_fidelity(c, output=[0, 1, 2])
    # The idle output's X probe must not sort ahead of the two physical generators.
    assert fid.num_fault_rows == 2
    np.testing.assert_array_equal(fid._magic_model.fault_gate, [0, 0, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(fid._correction_rows, [[2, 3], [4, 5], [6, -1]])
    np.testing.assert_allclose(fid.model.probability, [1 / 6, 0, 0, 0])


def test_a_correction_undoes_a_pauli_on_a_magic_output():
    d = 5
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.1)
    fid = compile_fidelity(c, output=[0], merge=False)
    for x, z in [(0, 2), (3, 0), (1, 4)]:
        rows, coefs = _rows_of(fid, 0, x, z)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
        shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
        plain = fid.evaluate(shots, 0)
        undone = fid.evaluate(shots, 0, correction=np.array([[[(-x) % d], [(-z) % d]]]))
        # X^-x Z^-z X^x Z^z is a phase, so the correction restores the state.
        assert undone == 1.0
        assert plain == (1.0 / d if x else 0.0)


# ------------------------------------------------------------------------------ Proposition 22.4
def test_reference_t_state_with_faults_before_and_after_the_gate():
    d = 5
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    rows = ref.Rows(c, [0], [])
    undo = ref.localize2(rows)
    ok, gens, why = ref.verify(rows, undo)
    assert ok, why
    _compare_reference(c, [0], [(0, 0), (1, 0)], undo, gens, d)


def _compare_reference(c, out, locs, undo, gens, d, multiset=False):
    rows = ref.Rows(c, out, locs)
    model = ref.Model(rows, undo, gens)
    phi = ref.noiseless_output(c, out)
    for loc in range(len(locs)):
        for x in range(d):
            for z in range(d):
                if not (x or z):
                    continue
                mine, _ = model.law([(loc, x, z)])
                got = ref.sv_law(c, out, phi, [sv.Fault(locs[loc][0], locs[loc][1], x, z)])
                if multiset:
                    def collect(law):
                        acc = {}
                        for p, f in law.values():
                            acc[round(f, 9)] = acc.get(round(f, 9), 0.0) + p
                        return {k: round(v, 9) for k, v in acc.items() if v > 1e-12}
                    assert collect(mine) == collect(got)
                    continue
                for k in set(got) | set(mine):
                    p1, f1 = mine.get(k, (0.0, None))
                    p2, f2 = got.get(k, (0.0, None))
                    assert abs(p1 - p2) < 1e-9, (k, p1, p2)
                    if p2 > 1e-12:
                        assert abs(f1 - f2) < 1e-9, (k, f1, f2)


@pytest.mark.parametrize("d,seed,count", [(5, 2, 4), (7, 3, 2), (3, 4, 4)])
def test_reference_conditioned_on_every_record_matches_the_statevector(d, seed, count):
    rng = random.Random(seed)
    found = tries = 0
    while found < count and tries < 20000:
        tries += 1
        n = rng.choice([2, 3])
        out = sorted(rng.sample(range(n), rng.choice([1, 1, 2]) if n == 3 else 1))
        c = _random_circuit(rng, d, n, out, rng.randrange(5, 11))
        if not any(op.name in ("T", "T_INV") for op in c.operations):
            continue
        if not any(op.name in ("M", "M_X") for op in c.operations):
            continue
        if not _strict(c, out):
            continue
        rows = ref.Rows(c, out, [])
        undo = ref.localize2(rows)
        ok, gens, _ = ref.verify(rows, undo)
        if not ok:
            continue
        found += 1
        locs = sorted(rng.sample([(t, q) for t in range(-1, len(c.operations)) for q in range(n)], 2))
        # At q = 3 the constant of a random record lives mod 9, so the reference compares the law of F only.
        _compare_reference(c, out, locs, undo, gens, d, multiset=(d == 3))
    assert found == count


# ---------------------------------------------------------------------------- the helpers
def _weyl_dense(d, label, n):
    """W(x, z) = w^(x z / 2) X^x Z^z on each of n qudits (i^(x z) X^x Z^z at q = 2), label {position: (x, z)}."""
    mat = np.ones((1, 1))
    phase = 0
    for i in range(n):
        x, z = label.get(i, (0, 0))
        mat = np.kron(mat, sv.pauli_matrix(d, x, z))
        phase += x * z
    if d == 2:
        return 1j ** (phase % 4) * mat
    return np.exp(2j * np.pi * (phase * pow(2, -1, d) % d) / d) * mat


def _label_of(text, qudits, d):
    from sdim.gatedata import parse_pauli_product
    pos = {q: i for i, q in enumerate(qudits)}
    return {pos[q]: (x, z) for q, x, z in parse_pauli_product(text, d).factors}


def _state_from(state, d):
    """The dense |phi> = R |S> of an OutputState."""
    qudits = list(state.qudits)
    n = len(qudits)
    proj = np.eye(d ** n, dtype=complex)
    for text, value in state.pauli_stabilizers + state.clifford_paulis:
        w = _weyl_dense(d, _label_of(text, qudits, d), n)
        p = sum(np.exp(-2j * np.pi * e * value / d) * np.linalg.matrix_power(w, e) for e in range(d)) / d
        proj = p @ proj
    vals, vecs = np.linalg.eigh((proj + proj.conj().T) / 2)
    assert vals[-1] > 1 - 1e-9 and (n == 0 or vals[-2] < 1e-9)
    s = vecs[:, -1]
    t = np.diag(sv.t_matrix(d))
    for text, weight in state.rotations:
        w = _weyl_dense(d, _label_of(text, qudits, d), n)
        evals, evecs = np.linalg.eig(w)
        js = np.rint(np.angle(evals) / (2 * np.pi / d)).astype(int) % d
        rot = evecs @ np.diag(t[js] ** weight) @ np.linalg.inv(evecs)
        s = rot @ s
    return s


def _truth(c, out):
    """(pure and fixed, the output state or None) by the statevector."""
    try:
        phi = ref.noiseless_output(c, out)
    except ValueError:
        return None, None
    return phi is not None, phi


@pytest.mark.parametrize("d,seed", [(2, 44), (3, 41), (5, 42), (7, 43)])
def test_helpers_match_the_statevector(d, seed):
    rng = random.Random(seed)
    seen = {True: 0, False: 0, None: 0}
    tries = 0
    while min(seen[True], seen[False]) < 4 and tries < 400:
        tries += 1
        n = rng.choice([2, 3])
        out = sorted(rng.sample(range(n), rng.choice([1, 2])))
        c = _random_circuit(rng, d, n, out, rng.randrange(4, 9))
        try:
            ref._analyze(c, compress=False, check=False, chains=False)
        except MagicCircuitError:
            continue
        if any(op.name in ("M", "M_X") and op.qudit_index in out for op in c.operations):
            continue
        truth, phi = _truth(c, out)
        try:
            verdict = output_is_deterministic(c, out)
        except MagicCircuitError as e:
            assert e.code == "RF_OUTPUT_UNDECIDED"
            seen[None] += 1
            continue
        assert verdict == truth, ([(o.name, o.qudit_index, o.target_index) for o in c.operations], out)
        seen[verdict] += 1
        if verdict:
            state = output_state(c, out[::-1])
            assert state.qudits == tuple(out[::-1])
            reordered = output_state(c, out)
            assert reordered[1:] == state[1:]
            built = _state_from(reordered, d)
            assert abs(abs(np.vdot(built, phi)) - 1) < 1e-9
            assert set(output_candidates(c)) >= {q for q in out if any(
                q in (op.qudit_index, op.target_index) for op in c.operations)}
    assert seen[True] >= 4 and seen[False] >= 4


@pytest.mark.parametrize("d,seed", [(2, 53), (3, 51), (5, 52)])
def test_extract_frame_matches_the_statevector(d, seed):
    rng = random.Random(seed)
    checked = refused = 0
    tries = 0
    while checked < 6 and tries < 400:
        tries += 1
        n = rng.choice([2, 3])
        c = _random_circuit(rng, d, n, [], rng.randrange(4, 9))
        if not any(op.name in ("M", "M_X") for op in c.operations):
            continue
        try:
            ref._analyze(c, compress=False, check=False, chains=False)
        except MagicCircuitError:
            continue
        q = rng.randrange(n)
        x, z = rng.choice([(1, 0), (0, 1), (1, 1)] + ([(2, 1)] if d > 2 else []))
        if d == 2:
            text = {(1, 0): f"X{q}", (0, 1): f"Z{q}", (1, 1): f"Y{q}"}[(x, z)]       # Y = W(1, 1)
        else:
            text = f"X{q}^{x}*Z{q}^{z}" if x and z else (f"X{q}^{x}" if x else f"Z{q}^{z}")
        n_rec = sum(op.name in ("M", "M_X") for op in c.operations)
        w = _weyl_dense(d, {0: (x % d, z % d)}, 1)
        values = []
        try:
            frame = extract_frame(c, text)
        except MagicCircuitError as e:
            assert e.code == "RF_NO_FRAME"
            frame = None
        for _, rec, psi in sv.branches(c, with_noise=False):
            rho = ref.partial_trace_keep(psi, [q], n, d)
            ev = np.trace(rho @ w)
            if frame is None:
                values.append(abs(abs(ev) - 1) < 1e-9 and None)
                continue
            assert abs(abs(ev) - 1) < 1e-9
            r = int(round(np.angle(ev) / (2 * np.pi / d))) % d
            values.append((r - sum(a * rec[n_rec - k] for k, a in frame)) % d)
        if frame is None:
            assert not all(values)
            refused += 1
        else:
            assert len(set(values)) == 1
            checked += 1
    assert checked >= 6


# ------------------------------------------------------------------------------- refusals
def _magic_state(d):
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01)
    return c


def test_every_named_refusal():
    d = 5
    c = _magic_state(d)
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(c)
    assert e.value.code == "RF_NO_OUTPUT"
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(c, output=[])
    assert e.value.code == "RF_NO_OUTPUT"
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    c.add_gate("OUTPUT_QUBITS", name="other", qudits=[1])
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(c)
    assert e.value.code == "RF_NO_OUTPUT" and "name=" in str(e.value)
    assert compile_fidelity(c, name="out").output == [0]
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(c, name="missing")
    assert e.value.code == "RF_NO_OUTPUT"
    with pytest.raises(ValueError):
        compile_fidelity(c, output=[0, 0])
    with pytest.raises(ValueError):
        compile_fidelity(c, output=[7])

    measured = _magic_state(d)
    measured.add_gate("M", 1)
    measured.add_gate("H", 1)
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(measured, output=[1])
    assert e.value.code == "RF_RECORD_ON_OUTPUT"

    bell = Circuit(2, d)
    bell.add_gate("H", 0)
    bell.add_gate("CNOT", 0, 1)
    bell.add_gate("N1", 0, prob=0.01)
    with pytest.raises(MagicCircuitError) as e:
        compile_fidelity(bell, output=[0])
    assert e.value.code == "RF_OUTPUT_NOT_STRICT"
    with pytest.raises(MagicCircuitError) as e:
        output_state(bell, [0])
    assert e.value.code == "RF_OUTPUT_NOT_DETERMINISTIC"

    late = Circuit(1, d)
    late.add_gate("H", 0)
    late.add_gate("M", 0)
    with pytest.raises(MagicCircuitError) as e:
        output_is_deterministic(late, [0])
    assert e.value.code == "RF_OUTPUT_MEASURED"

    coupled = Circuit(2, d)
    coupled.add_gate("H", 0)
    coupled.add_gate("H", 1)
    coupled.add_gate("T", 1)
    coupled.add_gate("CNOT", 0, 1)
    with pytest.raises(MagicCircuitError) as e:
        output_is_deterministic(coupled, [0])
    assert e.value.code == "RF_OUTPUT_UNDECIDED"

    fid = compile_fidelity(_magic_state(d), output=[0])
    shots = fid.sample(3, seed=1)
    with pytest.raises(MagicCircuitError) as e:
        fid.evaluate(shots, correction=np.zeros((3, 2, 2)))
    assert e.value.code == "RF_CORRECTION_OFF_OUTPUT"

    frame = Circuit(2, d)
    frame.add_gate("H", 0)
    frame.add_gate("CNOT", 0, 1)
    frame.add_gate("M", 0)
    with pytest.raises(MagicCircuitError) as e:
        extract_frame(frame, "X1")
    assert e.value.code == "RF_NO_FRAME"
    assert extract_frame(frame, "Z1") == [(1, 1)]
    assert extract_frame(frame, "Z0*Z1^4") == []
    with pytest.raises(ValueError):
        output_is_deterministic(frame, [])
    verdict, why = output_is_deterministic(frame, [1], explain=True)
    assert not verdict and "fixed by the measurements [0]" in why


# ------------------------------------------------------------------------------- large q
@pytest.mark.parametrize("d", LARGE)
def test_closed_forms_at_large_q(d):
    """
    T|+> with a fault X^a Z^b after the T gate has F = 1/q when a != 0 and F = 0 when a = 0 and
    b != 0. The same fault before the T gate gives F = 1 for a pure X (X|+> = |+>) and 0 for b != 0.
    """
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    start = time.perf_counter()
    fid = compile_fidelity(c, merge=False)
    state = fid.output_state()
    assert state.rotations == (("Z0", 1),) and state.pauli_stabilizers == ()
    rng = random.Random(d)
    for gate, expect in ((1, lambda a, b: 1.0 / d if a else 0.0), (0, lambda a, b: 0.0 if b else 1.0)):
        for _ in range(4):
            a, b = rng.randrange(d), rng.randrange(d)
            if not (a or b):
                continue
            rows, coefs = _rows_of(fid, gate, a, b)
            hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
            shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
            assert fid.evaluate(shots, 0) == expect(a, b)
    assert time.perf_counter() - start < 30


@pytest.mark.parametrize("d", LARGE)
def test_a_checked_magic_state_at_large_q(d):
    """
    T|+>, a noise place, T_INV, a check of X with an ancilla, a noise place and T: the output is
    T|+> and the check is deterministic. A fault X^a (a != 0) at the first place leaves the check
    uniform, and the output is T|x> for the X eigenstate |x> that the check finds, so F = 1 when
    the check reads 0 and F = 0 otherwise. At the second place X^a is invisible (F = 1) and Z^b
    leaves F = 0 with the check at 0.
    """
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("T_INV", 0)
    c.add_gate("H", 1)
    c.add_gate("CNOT", 1, 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("T", 0)
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    assert output_is_deterministic(c, [0])
    fid = compile_fidelity(c, merge=False)
    rng = random.Random(d)

    def fidelity(gate, x, z, check):
        rows, coefs = _rows_of(fid, gate, x, z)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
        shots = OutputShots(np.array([[check]], dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
        return fid.evaluate(shots, 0)

    a = rng.randrange(1, d)
    assert fidelity(0, a, 0, 0) == 1.0
    assert fidelity(0, a, 0, rng.randrange(1, d)) == 0.0
    assert fidelity(1, a, 0, 0) == 1.0
    assert fidelity(1, 0, rng.randrange(1, d), 0) == 0.0


# ------------------------------------------------------------------------------- the rest
def test_correction_from_observables_and_the_xtim_names():
    d = 5
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.2)
    c.add_gate("M", 1)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    c.add_gate("OUTPUT_QUBITS", name="out", qudits=[0])
    fid = compile_fidelity(c)
    duals = np.array([[[2], [3]]])
    pred = np.array([[0], [1], [4]])
    corr = correction_from_observables(fid, pred, duals)
    assert corr.shape == (3, 2, 1)
    assert corr[:, 0, 0].tolist() == [0, 2, 3] and corr[:, 1, 0].tolist() == [0, 3, 2]
    with pytest.raises(ValueError):
        correction_from_observables(fid, np.zeros((3, 2)), duals)
    with pytest.raises(ValueError):
        correction_from_observables(fid, pred, np.zeros((1, 2, 2)))
    shots = fid.sample(200, seed=3)
    f = fid.evaluate(shots)
    assert np.allclose(RecordFidelity(fid).evaluate(shots), f)
    assert set(np.round(f, 12).tolist()) <= {0.0, 0.2, 1.0}
    assert fid.evaluate(shots, 5) == f[5]
    assert np.allclose(fid.evaluate(shots, [1, 2]), f[[1, 2]])


# ------------------------------------------------------------------------- Theorem 22.8 (records)
def _dense_rotation(d, text, weight, qudits):
    n = len(qudits)
    w = _weyl_dense(d, _label_of(text, qudits, d), n)
    evals, evecs = np.linalg.eig(w)
    js = np.rint(np.angle(evals) / (2 * np.pi / d)).astype(int) % d
    return evecs @ np.diag(np.diag(sv.t_matrix(d))[js] ** weight) @ np.linalg.inv(evecs)


def _check_records_against_statevector(noisy, out, rng):
    """RecordFidelity against the statevector, per record outcome and per value of the shifts of the V_k."""
    d, n = noisy.dimension, noisy.num_qudits
    fid = compile_fidelity(noisy, output=out, merge=False)
    rf = RecordFidelity(fid)
    o = fid._out
    qudits = list(out)
    undo = np.eye(d ** len(out), dtype=complex)
    for label, w in o.undo:
        undo = _dense_rotation(d, o.text(o.rows.coefficients(label)), -w, qudits) @ undo
    vs = [(_weyl_dense(d, _label_of(o.text(c), qudits, d), len(out)), int(r))
          for c, r in zip(o.generators, o.generator_values)]
    phi = ref.noiseless_output(noisy, out)
    model = fid._magic_model
    gates = [g for g in range(len(model.noise_instruction)) if model.noise_instruction[g] < len(noisy.operations)]
    singles = [((g, x, z),) for g in gates for x in range(d) for z in range(d) if x or z]
    checked = 0
    for faults in [()] + singles:
        rows, coefs, sv_faults = [], [], []
        for g, x, z in faults:
            r, cf = _rows_of(fid, g, x, z)
            rows += r
            coefs += cf
            sv_faults.append(sv.Fault(int(model.noise_instruction[g]), int(model.noise_qudits[g][0]), x, z))
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows, dtype=np.int64), np.array(coefs, dtype=np.int64))
        for w, rec, psi in sv.branches(noisy, faults=sv_faults, with_noise=False):
            rho = ref.partial_trace_keep(psi, out, n, d)
            f_sv = float(np.real(np.vdot(phi, rho @ phi)))
            undone = undo @ rho @ undo.conj().T
            for v in itertools.product(range(d), repeat=len(vs)):
                proj = np.eye(d ** len(out), dtype=complex)
                for (op, r), x in zip(vs, v):
                    proj = proj @ sum(np.exp(-2j * np.pi * e * (r + x) / d) * np.linalg.matrix_power(op, e)
                                      for e in range(d)) / d
                if np.real(np.trace(proj @ undone)) < 1e-9:
                    continue
                shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp,
                                    np.array([v], dtype=np.int64))
                got = rf.evaluate(shots, 0)
                assert abs(got - f_sv) < 1e-9, (faults, rec, v, got, f_sv)
                checked += 1
    return checked


@pytest.mark.parametrize("d,seed,count", [(2, 71, 12), (3, 72, 6), (5, 73, 4)])
def test_record_fidelity_matches_the_statevector_given_every_record(d, seed, count):
    checked = born = random_records = 0
    for c, out, rng in _strict_circuits(d, seed, count):
        parities = _deterministic_parities(c)
        n_rec = sum(op.name in ("M", "M_X") for op in c.operations)
        random_records += n_rec > len(parities)
        places = sorted(rng.sample([(t, q) for t in range(-1, len(c.operations)) for q in range(c.num_qudits)], 2))
        noisy = _noisy(c, places, parities, 0)
        try:
            checked += _check_records_against_statevector(noisy, out, rng)
        except MagicCircuitError as e:
            assert e.code == "RF_BORN_RECORD"
            born += 1
    assert checked > 50 and random_records >= 2 and born < count


@pytest.mark.parametrize("d", [2, 3, 5])
def test_a_record_that_tells_about_the_output(d):
    # T and T_INV about Z0 Z1 (CNOT; T 1; CNOT_INV) with a fault on the output between them: the fault leaves a
    # rotation about Z0 Z1, which ties the output |+> to the random record of M_X 1. Given the detectors F is
    # 1/q, given the record it is 0 or 1 (Theorem 22.8), with the same mean (Proposition 22.5).
    gates = [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 1), ("CNOT_INV", 0, 1), ("N1", 0),
             ("CNOT", 0, 1), ("T_INV", 1), ("CNOT_INV", 0, 1), ("M_X", 1)]
    c = _gates(d, 2, gates)
    assert _check_records_against_statevector(c, [0], random.Random(d)) > 0
    for op in c.operations:
        if op.name == "N1":
            op.params["prob"] = 0.3
    fid = compile_fidelity(c, output=[0])
    shots = fid.sample(4000, seed=1)
    given_detectors, given_records = fid.evaluate(shots), RecordFidelity(fid).evaluate(shots)
    assert (given_detectors != given_records).any()
    assert set(np.unique(given_records).tolist()) == {0.0, 1.0}
    assert abs(given_detectors.mean() - given_records.mean()) < 5 * math.sqrt(given_records.var() / 4000)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_a_correction_that_rotates_the_undo_is_replayed_with_the_coins(d):
    # No records: the fidelity given every record is the fidelity given the detectors and observables, shot by
    # shot, also when the correction (X^a Z^b on a T state) rotates the axis of the undo.
    c = _gates(d, 1, [("H", 0), ("T", 0)])
    c.add_gate("N1", 0, prob=0.3)
    fid = compile_fidelity(c, output=[0])
    shots = fid.sample(2000, seed=1)
    corr = np.random.default_rng(2).integers(0, d, size=(2000, 2, 1))
    assert np.array_equal(RecordFidelity(fid).evaluate(shots, correction=corr, seed=3),
                          fid.evaluate(shots, correction=corr))
    bare = OutputShots(shots.detectors, shots.observables, shots.faults, shots.outputs)
    with pytest.raises(MagicCircuitError) as e:
        RecordFidelity(fid).evaluate(bare, correction=corr)
    assert e.value.code == "RF_CORRECTION_ROTATES_OUTPUT"


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("readout", ["DETECTOR", "OBSERVABLE_INCLUDE(0)"])
def test_rotating_correction_preserves_the_measured_syndrome(merge, readout):
    axes = ["Z0", "Z0*Z2", "Z1*Z2*Z3", "Z1*Z3*Z4", "Z1*Z4"]
    text = ("H 0 1 2 3 4\n" + "".join(f"TPP {a}*Z5\n" for a in axes)
            + "X_ERROR(0.25) 5\n" + "".join(f"TPP_DAG {a}*Z5\n" for a in reversed(axes))
            + f"T 1\nMX 0\n{readout} rec[-1]\nOUTPUT_QUBITS out 1\n")
    fid = compile_fidelity(from_stim(text), merge=merge)
    shots = fid.sample(512, seed=17)
    fired = np.flatnonzero(np.diff(shots.faults[0]))
    measured = np.concatenate((shots.detectors, shots.observables), axis=1)[fired, 0]
    assert set(measured) == {0, 1}
    correction = np.zeros((512, 2, 1), dtype=np.int64)
    correction[:, 0, 0] = 1
    # The only measured record determines the corrected output. An X on
    # the output leaves V = 1 XOR MX; an additional Z reverses that shift.
    for z in (0, 1):
        correction[:, 1, 0] = z
        for evaluator in (fid, RecordFidelity(fid)):
            np.testing.assert_array_equal(evaluator.evaluate(shots, fired, correction=correction), measured ^ z)


def test_separate_rotating_corrections_respect_the_same_hidden_records():
    def block(start):
        a, b, c, d, e, sensor = range(start, start + 6)
        axes = ["*".join(f"Z{k}" for k in (*support, sensor))
                for support in [(a,), (a, c), (b, c, d), (b, d, e), (b, e)]]
        return (f"H {a} {b} {c} {d} {e}\n" + "".join(f"TPP {s}\n" for s in axes)
                + f"X_ERROR(0.25) {sensor}\n" + "".join(f"TPP_DAG {s}\n" for s in reversed(axes))
                + f"T {b}\nMX {a}\n")

    text = "".join(block(start) for start in (0, 6, 12))
    fid = compile_fidelity(from_stim(text + "DETECTOR rec[-1] rec[-2] rec[-3]\nOUTPUT_QUBITS out 1 7 13\n"),
                           merge=False)
    shots = fid.sample(4096, seed=17)
    fired = np.flatnonzero(np.diff(shots.faults[0]) == 3)
    assert len(fired) > 0
    rf = RecordFidelity(fid)
    hidden = []
    for i in range(3):
        corr = np.zeros((4096, 2, 3), dtype=np.int64)
        corr[:, 0, i] = 1
        # Each untouched block contributes 1/2. The corrected block contributes
        # its MX bit, so the three queries must reconstruct the stored parity.
        hidden.append(4 * rf.evaluate(shots, fired, correction=corr, seed=22))
    assert set(np.unique(hidden)) == {0, 1}
    np.testing.assert_array_equal(np.sum(hidden, axis=0) % 2, shots.detectors[fired, 0])


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("random_mx", [False, True])
def test_rotating_corrections_condition_on_one_unreported_mx(merge, random_mx):
    axes = ["Z0*Z3", "Z1*Z3", "Z2*Z3", "Z0"]
    if not random_mx:
        axes.append("Z3")
    text = ("H 0 1 2 3\n" + "".join(f"TPP {a}*Z4\n" for a in axes)
            + "X_ERROR(0.25) 4\n" + "".join(f"TPP_DAG {a}*Z4\n" for a in reversed(axes))
            + "T 0 1\nTPP Z0*Z1\nTPP Z1*Z2\n" + ("S_DAG 3\n" if random_mx else "")
            + "MX 3\nOUTPUT_QUBITS out 0 1 2\n")
    fid = compile_fidelity(from_stim(text), merge=merge)
    shots = fid.sample(256, seed=17)
    fired = np.flatnonzero(np.diff(shots.faults[0]))
    rf = RecordFidelity(fid)
    correction = np.zeros((256, 2, 3), dtype=np.int64)
    correction[:, 0, 1] = 1
    first = rf.evaluate(shots, fired, correction=correction, seed=22)
    assert set(first) == {0, 0.25}
    # Conditional on MX3, exactly one of X1 and X0 X1 gives overlap 1/4.
    # A fresh, independently correct marginal for each query would not suffice.
    correction[:, 0, 0] = 1
    second = rf.evaluate(shots, correction=correction, seed=22)
    np.testing.assert_array_equal(first + second[fired], np.full(len(fired), 0.25))
    selected = np.r_[fired[::-1], fired[:2], -1, -256]
    np.testing.assert_array_equal(rf.evaluate(shots, selected, correction=correction, seed=22), second[selected])
    assert fid.evaluate(shots, -1, correction=correction) == fid.evaluate(shots, 255, correction=correction)
    with pytest.raises(IndexError):
        rf.evaluate(shots, -257, correction=correction, seed=22)


@pytest.mark.parametrize("d,seed", [(2, 91), (3, 92)])
def test_the_two_fidelities_have_one_mean_under_a_fixed_correction(d, seed):
    # Proposition 22.5 with records that the detectors do not hold, and a fixed correction that rotates the undo.
    found = 0
    for c, out, rng in _strict_circuits(d, seed, 40):
        parities = _deterministic_parities(c)
        if sum(op.name in ("M", "M_X") for op in c.operations) <= len(parities):
            continue
        places = sorted(rng.sample([(t, q) for t in range(-1, len(c.operations)) for q in range(c.num_qudits)], 2))
        noisy = _noisy(c, places, parities, 0)
        for op in noisy.operations:
            if op.name == "N1":
                op.params["prob"] = 0.3
        fid = compile_fidelity(noisy, output=out)
        try:
            rf = RecordFidelity(fid)
            shots = fid.sample(4000, seed=seed)
            corr = np.zeros((4000, 2, len(out)), dtype=np.int64)
            corr[:, 0, 0] = 1
            a, b = fid.evaluate(shots, correction=corr), rf.evaluate(shots, correction=corr, seed=seed)
        except MagicCircuitError as e:
            assert e.code == "RF_BORN_RECORD"
            continue
        sigma = math.sqrt((a.var() + b.var()) / 4000) + 1e-12
        assert abs(a.mean() - b.mean()) < 5 * sigma + 1e-12, (a.mean(), b.mean())
        found += 1
        if found == 4:
            break
    assert found == 4


@pytest.mark.parametrize("d,seed,count", [(3, 25, 4), (5, 26, 3)])
def test_the_extended_model_built_from_a_circuit_at_odd_q(d, seed, count, monkeypatch):
    # The extended circuit with the undo as TPP gates and the V_k measured by ancillas (MUL-scaled CNOT and CZ,
    # and P powers for the quadratic phase), which the decision sampler reads, against the statevector.
    from sdim import _magic_output
    monkeypatch.setattr(_magic_output, "_CIRCUIT_ROUTE", True)
    checked = 0
    for c, out, rng in _strict_circuits(d, seed, count):
        checked += _check_fidelity_against_statevector(c, out, rng, False)
    assert checked > 0
    for q in LARGE:
        fid = compile_fidelity(_magic_state(q), output=[0], merge=False)
        rows, coefs = _rows_of(fid, 0, 1, 0)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
        shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
        assert fid.evaluate(shots, 0) == 1.0 / q


def test_fidelity_decisions_replay_after_an_empty_sample():
    c = Circuit(2, 2)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    c.add_gate("DECISION", index=0, rec=-1)
    fid = compile_fidelity(c, output=[1])
    seed = np.random.SeedSequence(7)
    fid.sample(0, seed=seed)
    got = fid.sample(256, seed=seed)
    np.testing.assert_array_equal(got.decisions, fid.sample(256, seed=7).decisions)
    assert seed.n_children_spawned == 0


@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("weighted", [False, True])
def test_decisions_are_drawn_with_the_output(d, weighted):
    # The decision model of the extended circuit draws the detectors, the V_k and the DECISION records together
    # (section 24 of MAGIC.md). The decision here is the only random record, so the fidelity given every record
    # is a function of the faults and the decision, and for one unit fault it is the statevector's.
    pytest.importorskip("sdim._magic_decisions")
    gates = [("H", 0), ("H", 1), ("CNOT", 0, 1), ("T", 1), ("CNOT_INV", 0, 1), ("N1", 0),
             ("CNOT", 0, 1), ("T_INV", 1), ("CNOT_INV", 0, 1), ("M_X", 1)]
    if weighted:
        # The undo of T T is one axis of weight -2 (a Clifford gate at q = 2).
        gates = [("H", 0), ("T", 0), ("N1", 0), ("T", 0), ("H", 1), ("M", 1)]
    c = _gates(d, 2, gates)
    c.add_gate("DECISION", index=0, rec=-1)
    for op in c.operations:
        if op.name == "N1":
            op.params["prob"] = 0.3
    phi = ref.noiseless_output(c, [0])
    fid = compile_fidelity(c, output=[0])
    shots = fid.sample(6000, seed=1)
    assert shots.decisions.shape == (6000, 1) and fid.num_decisions == 1
    given_records = RecordFidelity(fid).evaluate(shots)
    given_detectors = fid.evaluate(shots)
    assert abs(given_detectors.mean() - given_records.mean()) < 5 * math.sqrt(given_records.var() / 6000) + 1e-12
    model = fid._magic_model
    ptr, row, coef = (np.asarray(a) for a in shots.faults)
    seen: dict = {}
    for s in range(6000):
        key = (tuple(row[ptr[s]:ptr[s + 1]].tolist()), tuple(coef[ptr[s]:ptr[s + 1]].tolist()), int(shots.decisions[s, 0]))
        assert seen.setdefault(key, given_records[s]) == given_records[s]
    checked = 0
    for (rows, coefs, decision), f in seen.items():
        places: dict = {}
        for r, v in zip(rows, coefs):
            if v % d:
                place = (int(model.noise_instruction[int(model.fault_gate[r])]), int(model.fault_qudit[r]))
                x, z = places.get(place, (0, 0))
                places[place] = (v, z) if int(model.fault_kind[r]) == 0 else (x, v)
        if len(places) != 1:
            continue
        faults = [sv.Fault(i, q, x, z) for (i, q), (x, z) in places.items()]
        for w, rec, psi in sv.branches(c, faults=faults, with_noise=False):
            if rec[0] == decision:
                rho = ref.partial_trace_keep(psi, [0], 2, d)
                assert abs(float(np.real(np.vdot(phi, rho @ phi))) - f) < 1e-9, (rows, coefs, decision)
                checked += 1
    assert checked >= 2


@pytest.mark.parametrize("q", (2, 3) + LARGE)
def test_products_of_residues_do_not_wrap(q):
    """Three or more products of residues near 2**31 pass 2**63, so a plain int64 matrix product is wrong."""
    rng = np.random.default_rng(3)
    for rows, inner, cols in ((5, 6, 3), (4, 1, 1), (3, 0, 2), (0, 4, 2), (2, 9, 0)):
        a, b = (q - 1 - rng.integers(min(q, 50), size=shape) for shape in ((rows, inner), (inner, cols)))
        got = _product_mod(a, b, q)
        want = [[sum(int(a[i, k]) * int(b[k, j]) for k in range(inner)) % q for j in range(cols)] for i in range(rows)]
        assert got.shape == (rows, cols) and got.tolist() == want


@pytest.mark.parametrize("q", [3, 5, 7, 65537, 1000003, 2147483629])
def test_a_weighted_undo_with_decisions_is_one_axis(q):
    # CS leaves the output with rotations of weight +-1/2 mod q. The undo of the model that a circuit with a
    # DECISION uses is one gate per rotation, so its size does not grow with q, and its axes are those of the
    # record law.
    c = _gates(q, 3, [("H", 0), ("H", 1), ("CS", 0, 1), ("N1", 0), ("H", 2), ("M", 2)])
    plain = compile_fidelity(c, output=[0, 1])
    c.add_gate("DECISION", index=0, rec=-1)
    fid = compile_fidelity(c, output=[0, 1])
    assert len(fid.model.axis_sign) == len(plain.model.axis_sign) <= 6
    assert sorted(fid.model.axis_weight.tolist()) == sorted(plain.model.axis_weight.tolist())
    shots = fid.sample(500, seed=1)
    given_records = RecordFidelity(fid).evaluate(shots)
    # The only record is a coin that the output does not depend on.
    np.testing.assert_allclose(given_records, fid.evaluate(shots), atol=1e-12)


# ----------------------------------------------------------------------------------- regressions
def _gates(d, n, gates):
    c = Circuit(n, d)
    for g in gates:
        c.add_gate(*g)
    return c


def test_the_value_with_a_ninth_root_term_at_q_3():
    # The cubic term of the value at q = 3 is a ninth root of unity whose sign matters (section 9).
    c = _gates(3, 3, [("H", 1), ("X", 1), ("T_INV", 0), ("T", 2), ("CZ", 1, 2), ("T_INV", 1), ("M", 2),
                      ("P_INV", 1), ("T_INV", 1), ("T_INV", 1)])
    state = output_state(c, [0, 1])
    assert state.pauli_stabilizers == (("X1*Z1^2", 2), ("Z0", 0))
    truth, phi = _truth(c, [0, 1])
    assert truth and abs(abs(np.vdot(_state_from(state, 3), phi)) - 1) < 1e-9


def test_an_undo_label_reproduces_the_gauge_row_of_its_axis():
    # T_INV T_INV about Z1 at q = 3. X0^2 has the same gauge row as the axis after the projection along
    # N_C but not before it, and it does not undo the rotation. Z1 does.
    c = _gates(3, 2, [("H", 0), ("H", 1), ("CNOT_INV", 0, 1), ("P_INV", 0), ("T_INV", 1), ("T_INV", 1),
                      ("CZ", 1, 0)])
    assert output_is_deterministic(c, [0, 1])
    truth, phi = _truth(c, [0, 1])
    assert truth and abs(abs(np.vdot(_state_from(output_state(c, [0, 1]), 3), phi)) - 1) < 1e-9


def test_a_t_inv_state_at_q_2():
    c = _gates(2, 1, [("H", 0), ("T_INV", 0)])
    assert output_state(c, [0]) == OutputState((0,), (("Z0", -1),), (), (("X0", 0),))
    c.add_gate("N1", 0, prob=0.1)
    fid = compile_fidelity(c, output=[0], merge=False)
    for (x, z), expected in {(1, 0): 0.5, (0, 1): 0.0, (1, 1): 0.5}.items():
        rows, coefs = _rows_of(fid, 0, x, z)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
        shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
        assert fid.evaluate(shots, 0) == expected
        assert fid.evaluate(shots, 0, correction=np.array([[[x], [z]]])) == 1.0
    # No records: the fidelity given every record is the fidelity given the detectors and observables, for
    # each shift of the V_k that the shot can draw.
    f = RecordFidelity(fid)
    for v in range(2):
        drawn = OutputShots(shots.detectors, shots.observables, shots.faults, np.array([[v]]))
        assert f.evaluate(drawn, 0, threads="auto") == fid.evaluate(shots, 0)
    with pytest.raises(ValueError, match="threads"):
        f.evaluate(drawn, 0, threads=0)
    with pytest.raises(ValueError, match="outputs"):
        f.evaluate(shots, 0)


def test_a_frame_that_reads_a_record_after_a_t_gate():
    # Z0 equals the record on every branch (xtim's extract_frame gives [] here).
    c = _gates(2, 2, [("H", 0), ("T", 0), ("CNOT", 0, 1), ("M", 1)])
    assert extract_frame(c, "Z0") == [(1, 1)]
    with pytest.raises(MagicCircuitError) as e:
        extract_frame(c, "X0")
    assert e.value.code == "RF_NO_FRAME"


@pytest.mark.parametrize("d", [3, 5])
def test_a_t_state_teleported_with_pauli_feedback(d):
    # Without feedback the output depends on the outcomes. The record-controlled Paulis close the frame.
    c = _gates(d, 3, [("H", 0), ("T", 0), ("H", 1), ("CNOT", 1, 2), ("CNOT", 0, 1), ("H", 0), ("M", 1), ("M", 0)])
    verdict, why = output_is_deterministic(c, [2], explain=True)
    assert not verdict and "Pauli feedback" in why
    c.add_gate("CNOT_INV", "rec[-2]", 2)
    c.add_gate("CZ", "rec[-1]", 2)
    truth, phi = _truth(c, [2])
    assert truth and output_is_deterministic(c, [2])
    assert abs(abs(np.vdot(_state_from(output_state(c, [2]), d), phi)) - 1) < 1e-9
    # A Z fault on the input before the teleportation reaches the output as a Z: F = 0. An X fault before
    # the T gate leaves |+> unchanged: F = 1.
    noisy = _gates(d, 3, [("H", 0), ("N1", 0), ("T", 0), ("N1", 0), ("H", 1), ("CNOT", 1, 2), ("CNOT", 0, 1),
                          ("H", 0), ("M", 1), ("M", 0)])
    noisy.add_gate("CNOT_INV", "rec[-2]", 2)
    noisy.add_gate("CZ", "rec[-1]", 2)
    fid = compile_fidelity(noisy, output=[2], merge=False)
    for gate, x, z, expected in [(0, 1, 0, 1.0), (1, 0, 1, 0.0), (1, 1, 0, 1.0 / d)]:
        rows, coefs = _rows_of(fid, gate, x, z)
        hyp = Hypothesis(np.array([0, len(rows)]), np.array(rows), np.array(coefs))
        shots = OutputShots(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64), hyp)
        assert abs(fid.evaluate(shots, 0) - expected) < 1e-12, (gate, x, z)


# --------------------------------------------------------------------------------- xtim at q = 2
XTIM_DATA = Path(__file__).parent / "testdata" / "xtim" / "output_states.json"
XTIM_EXAMPLES = ["cultivation_d3_faithful", "cultivation_d3_rate", "ch_cultivation", "miniature_oracle",
                 "distillation_15_1_3", "cube_ccz", "code_switching_faithful", "code_switching_rate",
                 "cultivation_d5", "color5_cultivation"]
# The examples where sdim writes xtim's rotations and Clifford Paulis as they are. On the others the
# undo differs by Cliffords and stabilizers of the state, and the state is the same.
XTIM_SAME_FORM = {"cultivation_d3_rate", "ch_cultivation", "miniature_oracle", "code_switching_rate"}
# The examples with xtim's RecordFidelity statistics, and the shots sdim draws for each.
XTIM_NOISY = {"cultivation_d3_faithful": 100_000, "miniature_oracle": 100_000, "distillation_15_1_3": 100_000,
              "code_switching_faithful": 50_000, "code_switching_rate": 50_000, "cultivation_d5": 10_000,
              "color5_cultivation": 10_000}


def _xtim_entry(name):
    data = json.loads(XTIM_DATA.read_text(encoding="utf-8"))
    return next(e for e in data["circuits"] if e["name"] == name)


def _xtim_state(qudits, st):
    """xtim's output state as an OutputState: a sign s becomes the value (1 - s) / 2, and xtim's rotation
    exp(-i pi w P / 8) is T_P**w up to a global phase (section 22.9 of MAGIC.md)."""
    return OutputState(tuple(qudits), tuple((t, int(w)) for t, w in st["rotations"]),
                       tuple((t, (1 - int(s)) // 2) for t, s in st["pauli_stabilizers"]),
                       tuple((t, (1 - int(s)) // 2) for t, s in st["clifford_paulis"]))


def _apply_pauli(text, qudits, v):
    """A qubit Pauli product (X, Y, Z) applied to a state held as an array of shape (2,) * n."""
    from sdim.gatedata import parse_pauli_product
    pos = {q: i for i, q in enumerate(qudits)}
    phase = 0
    for q, x, z in parse_pauli_product(text, 2).factors:
        i = pos[q]
        if z:
            v = v.copy()
            v[(slice(None),) * i + (1,)] *= -1
        if x:
            v = np.flip(v, axis=i)
        phase += x * z
    return 1j ** (phase % 4) * v


def _qubit_state(state):
    """The vector |phi> = R |S> of an OutputState at q = 2, built with Paulis only, so 19 qubits are cheap."""
    qudits = list(state.qudits)
    n = len(qudits)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(2,) * n) + 1j * rng.normal(size=(2,) * n)
    for text, value in state.pauli_stabilizers + state.clifford_paulis:
        v = (v + (-1) ** value * _apply_pauli(text, qudits, v)) / 2
    v /= np.linalg.norm(v)
    t = np.diag(sv.t_matrix(2))
    for text, weight in state.rotations:
        # T_P**w is t(0)**w on the eigenspace +1 of P and t(1)**w on the eigenspace -1.
        a, b = t[0] ** weight, t[1] ** weight
        v = (a + b) / 2 * v + (a - b) / 2 * _apply_pauli(text, qudits, v)
    return v.ravel()


def test_the_qubit_state_builder_matches_the_dense_one():
    c = Circuit(3, 2)
    for gate, q in [("H", 0), ("H", 1), ("T", 0), ("CNOT", (0, 2)), ("T_INV", 1), ("H", 2), ("T", 2), ("S", 0)]:
        c.add_gate(gate, *q) if isinstance(q, tuple) else c.add_gate(gate, q)
    st = output_state(c, [0, 1, 2])
    assert st.rotations and abs(abs(np.vdot(_qubit_state(st), _state_from(st, 2))) - 1) < 1e-9


def _compare_with_xtim(c, qudits, st):
    mine = output_state(c, qudits)
    theirs = _xtim_state(qudits, st)
    # The Pauli stabilizer group of the state is canonical: the same generators in reduced echelon form with
    # the same signs.
    assert mine.pauli_stabilizers == theirs.pauli_stabilizers
    # R |S> is not unique: a rotation can trade a Clifford with |S>. The state is.
    assert abs(abs(np.vdot(_qubit_state(mine), _qubit_state(theirs))) - 1) < 1e-9
    return mine, theirs


@pytest.mark.parametrize("name", XTIM_EXAMPLES)
def test_output_state_matches_xtim_on_its_examples(name):
    entry = _xtim_entry(name)
    c = from_stim(entry["text"])
    assert output_is_deterministic(c, entry["output"])
    mine, theirs = _compare_with_xtim(c, entry["output"], entry["output_state"])
    if name == "cultivation_d3_faithful":
        # sdim undoes T**3 about Z21*Z22*Z24 where xtim undoes T about Z21*Z23*Z26. The two axes are equal on
        # the state (their product is the stabilizer Z22*Z23*Z24*Z26), and T**3 = T S, so the Clifford Paulis
        # differ.
        assert [w for _, w in mine.rotations] == [3] and [w for _, w in theirs.rotations] == [1]
    elif name == "cube_ccz":
        # sdim undoes the eight T gates of the transversal CCZ, written on Z0 to Z3 with the Z stabilizers of
        # the code. xtim undoes seven rotations, the phase polynomial of CCZ on the logical qubits.
        assert len(mine.rotations) == 8 and len(theirs.rotations) == 7
    if name in XTIM_SAME_FORM:
        assert mine == theirs


@pytest.mark.parametrize("name", sorted(XTIM_NOISY))
def test_mean_output_infidelity_matches_xtim(name):
    # Proposition 22.5: conditioning on the detectors and observables, or on every record as xtim's
    # RecordFidelity does, gives the same mean. xtim's numbers are from 10**6 shots (2 * 10**5 at d = 5).
    entry = _xtim_entry(name)
    stats = entry["record_fidelity"]
    fid = compile_fidelity(from_stim(entry["noisy_text"]))
    shots = fid.sample(XTIM_NOISY[name], seed=3)
    f = fid.evaluate(shots)
    n, nx = len(f), stats["shots"]
    mean, mean_x = float((1 - f).mean()), stats["sum_1mF"] / nx
    var, var_x = float(((1 - f) ** 2).mean()) - mean ** 2, stats["sumsq_1mF"] / nx - mean_x ** 2
    assert abs(mean - mean_x) < 5 * math.sqrt(var / n + var_x / nx), (mean, mean_x)
    accepted, accepted_x = float((~shots.detectors.any(axis=1)).mean()), stats["accepted"] / nx
    assert abs(accepted - accepted_x) < 5 * math.sqrt(accepted_x * (1 - accepted_x) * (1 / n + 1 / nx))
    assert set(np.unique(f).tolist()) <= {0.0, 0.5, 1.0}
    # Theorem 22.8: given every record, as xtim's RecordFidelity. The fraction of shots with each value of F.
    g = RecordFidelity(fid).evaluate(shots)
    assert abs(float(g.mean()) - float(f.mean())) < 5 * math.sqrt(var / n)
    for value, count in stats["histogram"]:
        p, p_x = float((np.abs(g - value) < 1e-9).mean()), count / nx
        assert abs(p - p_x) < 5 * math.sqrt(max(p_x * (1 - p_x), 1 / nx) * (1 / n + 1 / nx)), (value, p, p_x)


def test_a_random_observable_is_refused_by_name():
    # The code switching examples measure the old block in Z after the transversal CNOT, and their
    # observable is the parity of those records, which is random without noise (xtim samples it as a fair
    # coin). compile_fidelity refuses it, and the comparison above runs without it.
    for name in ("code_switching_faithful", "code_switching_rate"):
        entry = _xtim_entry(name)
        assert entry["dropped"] == "OBSERVABLE_INCLUDE"
        assert output_is_deterministic(from_stim(entry["text"]), entry["output"])
        with pytest.raises(MagicCircuitError) as err:
            compile_fidelity(from_stim(entry["text"]))
        assert err.value.code == "NONDETERMINISTIC_DETECTOR"


@pytest.mark.parametrize("name", ["code_switching_faithful", "code_switching_rate"])
def test_full_switching_fidelity_with_an_independent_logical_bit(name):
    circuit = from_stim(_xtim_entry(name)["text"])
    fid = compile_fidelity(circuit, allow_independent_observables=True)
    assert fid.independent_observables == (0,)
    seed = np.random.SeedSequence(113, spawn_key=(7,))
    before = seed.state
    shots = fid.sample(1024, seed=seed)
    assert seed.state == before
    again = fid.sample(1024, seed=seed)
    assert shots.detectors.shape == (1024, 26)
    assert shots.observables.shape == (1024, 1)
    assert 440 < shots.observables.sum() < 584
    for field in ("observables", "detectors", "outputs"):
        np.testing.assert_array_equal(getattr(shots, field), getattr(again, field))
    flipped = shots._replace(observables=shots.observables ^ 1)
    for evaluator in (fid, RecordFidelity(fid)):
        values = evaluator.evaluate(shots)
        assert ((0 <= values) & (values <= 1)).all()
        np.testing.assert_array_equal(values, evaluator.evaluate(flipped))


def test_fidelity_free_bit_keeps_the_other_observables_and_rejects_correlations():
    text = ("H 0 1\nT 1\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
            "X_ERROR(1) 2\nM 2\nOBSERVABLE_INCLUDE(1) rec[-1]\nOUTPUT_QUBITS out 1\n")
    fid = compile_fidelity(from_stim(text), allow_independent_observables=True)
    shots = fid.sample(257, seed=2)
    assert set(shots.observables[:, 0]) == {0, 1}
    assert shots.observables[:, 1].all()
    assert np.all(fid.evaluate(shots) == 1)
    assert np.all(RecordFidelity(fid).evaluate(shots) == 1)
    for extra in ("OBSERVABLE_INCLUDE(2) rec[-2]", "DETECTOR rec[-2]", "DECISION(0) rec[-2]"):
        with pytest.raises(MagicCircuitError) as err:
            compile_fidelity(from_stim(text + extra + "\n"), allow_independent_observables=True)
        assert err.value.code == "NONDETERMINISTIC_DETECTOR"


def test_independent_logical_bits_with_a_rotating_output_correction():
    text = ("H 0 1 2\nT 1\nM 0 2\nOBSERVABLE_INCLUDE(0) rec[-2]\n"
            "OBSERVABLE_INCLUDE(1) rec[-1]\nOUTPUT_QUBITS out 1\n")
    fid = compile_fidelity(from_stim(text), allow_independent_observables=True)
    assert fid.independent_observables == (0, 1)
    assert fid.sample(0, seed=31).observables.shape == (0, 2)
    shots = fid.sample(1024, seed=31)
    assert set(map(tuple, shots.observables)) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    # Condition the correction on L0. T|+> has unit fidelity without the
    # correction and squared overlap 1/2 with its X image.
    correction = np.zeros((1024, 2, 1), dtype=np.int64)
    correction[:, 0, 0] = shots.observables[:, 0]
    for evaluator in (fid, RecordFidelity(fid)):
        np.testing.assert_array_equal(evaluator.evaluate(shots, correction=correction),
                                      1 - 0.5 * shots.observables[:, 0])
    with pytest.raises(MagicCircuitError) as err:
        compile_fidelity(from_stim(text.replace("M 0 2", "T 0\nMX 0\nM 2")),
                         allow_independent_observables=True)
    assert err.value.code == "NONDETERMINISTIC_DETECTOR"


@pytest.mark.parametrize("d", (2, 3, 5))
def test_record_fidelity_when_gates_merge_only_with_each_other(d):
    """
    The CS pair must merge before the axes commute. The record law then merged T with its undo too, across
    the correction channels of the model, and at q = 2 it raised a RuntimeError.
    """
    c = Circuit(2, d)
    for gate in (("H", 0), ("CS_INV", 1, 0), ("CS", 1, 0), ("N1", 0), ("M_X", 1), ("CNOT_INV", "rec[-1]", 0), ("T", 0),
                 ("M", 1)):
        c.add_gate(*gate, **({"prob": 0.3} if gate[0] == "N1" else {}))
    fid = compile_fidelity(c, [0])
    shots = fid.sample(400, seed=1)
    given, records = fid.evaluate(shots), RecordFidelity(fid).evaluate(shots, seed=1)
    assert 0.5 < given.mean() < 1
    # Given more, a fidelity is certain wherever it was, and it has the same mean.
    assert np.allclose(records[np.isclose(given, 1)], 1) and np.allclose(records[np.isclose(given, 0)], 0)
    assert abs(records.mean() - given.mean()) < 0.1
    correction = np.zeros((400, 2, 1), dtype=np.int64)
    correction[:, 0, 0] = 1
    assert RecordFidelity(fid).evaluate(shots, correction=correction, seed=1).mean() < records.mean()


def test_a_noiseless_ccz_state_has_fidelity_one():
    entry = _xtim_entry("cube_ccz")
    fid = compile_fidelity(from_stim(entry["text"]))
    assert np.all(fid.evaluate(fid.sample(100, seed=1)) == 1.0)


def test_output_state_matches_live_xtim():
    from ._xtim import require_xtim, run_xtim
    require_xtim()
    for name in XTIM_EXAMPLES:
        entry = _xtim_entry(name)
        st = run_xtim("""
            st = xtim.output_state(xtim.Circuit(_args['text']), _args['qubits'])
            _out({'rotations': [list(r) for r in st.rotations],
                  'pauli_stabilizers': [list(s) for s in st.pauli_stabilizers],
                  'clifford_paulis': [list(s) for s in st.clifford_paulis]})
        """, text=entry["text"], qubits=entry["output"])
        assert st == entry["output_state"]
        _compare_with_xtim(from_stim(entry["text"]), entry["output"], st)
