"""
Pauli expectation columns of `sdim._magic_expectations`: section 24.6 of sdim/tableau/MAGIC.md.

The exact expectation of a fault set (equation (24.9), a quadratic Gauss sum) is checked against the
statevector oracle at q = 3, 5, 7 for deterministic, gauge and Born declarations, with frames and
Paulis with a Y part. The Gauss sum routine is checked against brute force at small q and for
invariance under a change of variables at the three large primes.
"""
from __future__ import annotations

import cmath
import itertools
import math

import numpy as np
import pytest

from sdim import Circuit
from sdim._magic_expectations import _gauss_average, _square_phase, expectation_model, parse_pauli
from sdim.magic import MagicCircuitError, _analyze, _expand

from . import _statevector as sv

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


def _circuit(d, n, ops):
    c = Circuit(n, d)
    for op in ops:
        if op[0] == "N1":
            c.add_gate("N1", op[1], prob=0.01)
        elif op[0] in ("DETECTOR", "LOGICAL_OBSERVABLE"):
            c.add_gate(op[0], expr=op[1])
        else:
            c.add_gate(op[0], *op[1:])
    return c


def magic_pair(d):
    """T|+> on qudit 0 (X0 is a Born declaration), a Bell pair on 1, 2 read through a frame, and a check."""
    return _circuit(d, 4, [("H", 0), ("N1", 0), ("T", 0), ("N1", 0), ("H", 1), ("CNOT", 1, 2), ("N1", 2),
                           ("H", 3), ("CNOT", 3, 1), ("CNOT", 3, 2), ("N1", 1), ("M", 2), ("M_X", 3), ("DETECTOR", "rec[1]")])


DECLARATIONS = {
    3: ["X0", "Z0", ("Z1", "2*rec[0]"), "X1*X2", "Y0*Z1", "X0*Y0^2"],
    5: ["X0", ("Z1", "4*rec[0]"), "X1*X2", "Y0", "Z3"],
    7: ["X0^3", ("Z1^2", "5*rec[0]"), "Y0^2*Z1"],
}


def _weyl(d, pauli, n):
    m = np.ones((1, 1))
    for q in range(n):
        m = np.kron(m, sv.weyl(d, *pauli.get(q, (0, 0))))
    return m


def _frame_fn(frame, d):
    if not frame:
        return lambda rec: 0
    fn = eval("lambda rec: (" + frame + ")", {})
    return lambda rec: int(fn(rec)) % d


def _statevector_value(c, d, pauli, frame, faults):
    w = cmath.exp(2j * math.pi / d)
    W = _weyl(d, pauli, c.num_qudits)
    fn = _frame_fn(frame, d)
    total = 0j
    for weight, rec, psi in sv.branches(c, faults, with_noise=False):
        v = psi.reshape(-1)
        total += weight * np.vdot(v, W @ v) * w ** fn(rec)
    return total


@pytest.mark.parametrize("d", SMALL)
def test_values_match_the_statevector(d):
    c = magic_pair(d)
    em = expectation_model(c, DECLARATIONS[d])
    assert set(em.classes) >= {"born", "deterministic"}
    places = [(i, op.qudit_index) for i, op in enumerate(c.operations) if op.name == "N1"]
    for k in range(em.num_expectations):
        gi, j = em._where[k]
        grp = em._groups[gi]
        an, (_, rp, rt, rv, _) = _analyze(grp.circuit, True, check=False, noise=True)
        n_t = an.num_targets
        sets = [()] + [((pi, x, z),) for pi in range(len(places)) for x in range(d) for z in range(d) if x or z]
        for fs in sets[::7 if d == 7 else 1]:
            F, chain = {}, {}
            for pi, x, z in fs:
                for kind, coef in ((0, x), (1, z)):
                    r = 2 * pi + kind
                    for e in range(rp[r], rp[r + 1]):
                        t, v = int(rt[e]), int(rv[e])
                        if t < n_t:
                            F[t] = (F.get(t, 0) + coef * v) % d
                        else:
                            chain[t - n_t] = (chain.get(t - n_t, 0) + coef * v) % d
            mine = em._value(grp, j, F.get(j, 0), _expand(an, chain), 0)
            truth = _statevector_value(c, d, em.paulis[k], em.frames[k],
                                       [sv.Fault(places[pi][0], places[pi][1], x, z) for pi, x, z in fs])
            assert abs(mine.value - truth) < 1e-9, (k, fs)
            if em.classes[k] == "deterministic" and not fs:
                assert abs(abs(truth) - 1) < 1e-9


def _weighted_circuit(d, seed, n=2):
    """CS, CS_INV and repeated T gates: axes with weights other than +1 and -1."""
    rng = np.random.default_rng(seed)
    ops = [("H", q) for q in range(n)]
    names = ["CS", "CS_INV", "T", "T_INV", "CNOT", "CZ", "H", "X", "M"]
    weights = np.array([.25, .15, .2, .1, .1, .08, .05, .05, .02])
    for _ in range(6):
        k = str(rng.choice(names, p=weights / weights.sum()))
        if k in ("CS", "CS_INV", "CNOT", "CZ"):
            a, b = rng.choice(n, 2, replace=False)
            ops.append((k, int(a), int(b)))
        elif k in ("T", "T_INV"):
            ops += [(k, int(rng.integers(n)))] * int(rng.integers(1, 4))
        else:
            ops.append((k, int(rng.integers(n))))
        if rng.random() < 0.4:
            ops.append(("N1", int(rng.integers(n))))
    return _circuit(d, n, ops)


@pytest.mark.parametrize("d", SMALL)
def test_weighted_axes_match_the_statevector(d):
    """The expectation and its class read the weight of every axis, not only its sign."""
    checked = weighted = 0
    classes = set()
    for seed in range({3: 40, 5: 20, 7: 8}[d]):
        c = _weighted_circuit(d, seed)
        places = [(i, op.qudit_index) for i, op in enumerate(c.operations) if op.name == "N1"]
        try:
            em = expectation_model(c, ["X0", "X1", "X0*Z1", "Y1", "X0^2*X1"])
        except MagicCircuitError:
            continue
        rng = np.random.default_rng(seed)
        sets = [()] + [((int(rng.integers(len(places))), int(rng.integers(d)), int(rng.integers(d))),)
                       for _ in range(4 if places else 0)]
        for k in range(em.num_expectations):
            gi, j = em._where[k]
            grp = em._groups[gi]
            an, (_, rp, rt, rv, _) = _analyze(grp.circuit, True, check=False, noise=True)
            n_t = an.num_targets
            for fs in sets:
                F, chain = {}, {}
                for pi, x, z in fs:
                    for kind, coef in ((0, x), (1, z)):
                        r = 2 * pi + kind
                        for e in range(rp[r], rp[r + 1]):
                            t, v = int(rt[e]), int(rv[e])
                            if t < n_t:
                                F[t] = (F.get(t, 0) + coef * v) % d
                            else:
                                chain[t - n_t] = (chain.get(t - n_t, 0) + coef * v) % d
                mine = em._value(grp, j, F.get(j, 0), _expand(an, chain), 0)
                truth = _statevector_value(c, d, em.paulis[k], em.frames[k],
                                           [sv.Fault(places[pi][0], places[pi][1], x, z) for pi, x, z in fs])
                assert abs(mine.value - truth) < 1e-9, (seed, k, fs)
                checked += 1
                weighted += any(abs(int(an.axis_sign[g])) != 1 for g, _ in grp.entries[j])
            classes.add(em.classes[k])
            if em.classes[k] == "deterministic":
                assert abs(abs(_statevector_value(c, d, em.paulis[k], em.frames[k], [])) - 1) < 1e-9
    assert checked > 100 and weighted > 50 and "born" in classes


@pytest.mark.parametrize("d", SMALL)
def test_classes_and_the_born_magnitude(d):
    c = _circuit(d, 2, [("H", 0), ("T", 0), ("H", 1), ("M", 1)])
    em = expectation_model(c, ["X0", "Z0", "Z1", ("Z1", f"{d - 1}*rec[0]"), "X1"])
    assert em.classes == ["born", "gauge", "gauge", "deterministic", "gauge"]
    v = em.value(0)
    assert not v.zero and v.rank == 1 and abs(abs(v.value) - d ** -0.5) < 1e-12


def _brute(A, lin, d):
    n = 1 + max([max(k) for k in A] + list(lin) + [0])
    w = cmath.exp(2j * math.pi / d)
    total = 0j
    for u in itertools.product(range(d), repeat=n):
        e = sum(v * u[i] * u[j] for (i, j), v in A.items()) + sum(v * u[i] for i, v in lin.items())
        total += w ** (e % d)
    return total / d ** n


def _value(res, d):
    zero, om, sign, ip, rank = res
    if zero:
        return 0j
    return cmath.exp(2j * math.pi * om / d) * sign * 1j ** ip * d ** (-rank / 2)


@pytest.mark.parametrize("d", SMALL)
def test_gauss_average_against_brute_force(d):
    rng = np.random.default_rng(d)
    for _ in range(60):
        n = int(rng.integers(1, 4))
        A = {}
        for i in range(n):
            for j in range(i, n):
                if rng.random() < 0.5:
                    A[(i, j)] = int(rng.integers(d))
        lin = {i: int(rng.integers(d)) for i in range(n) if rng.random() < 0.6}
        if rng.random() < 0.3:
            lin = {}
        assert abs(_value(_gauss_average(A, lin, d), d) - _brute(A, lin, d)) < 1e-9


@pytest.mark.parametrize("d", LARGE)
def test_gauss_average_is_invariant_under_a_change_of_variables(d):
    """u = S v with S invertible leaves the average unchanged: an exact check at large q."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 3
        M = [[int(rng.integers(d)) for _ in range(n)] for _ in range(n)]
        M = [[(M[i][j] + M[j][i]) % d for j in range(n)] for i in range(n)]      # symmetric, rank up to 3
        if rng.random() < 0.5:
            M[2] = [0, 0, 0]
            for i in range(n):
                M[i][2] = 0
        lin = [int(rng.integers(d)) for _ in range(n)]
        if M[2][2] == 0 and all(M[i][2] == 0 for i in range(n)):
            lin[2] = 0
        S = [[1, int(rng.integers(d)), int(rng.integers(d))], [0, 1, int(rng.integers(d))], [0, 0, 1]]

        def form(Mx, lx):
            A = {}
            for i in range(n):
                for j in range(i, n):
                    v = Mx[i][j] if i == j else 2 * Mx[i][j]
                    if v % d:
                        A[(i, j)] = v % d
            return A, {i: v % d for i, v in enumerate(lx) if v % d}

        MS = [[sum(S[a][i] * M[a][b] * S[b][j] for a in range(n) for b in range(n)) % d for j in range(n)]
              for i in range(n)]
        lS = [sum(lin[a] * S[a][i] for a in range(n)) % d for i in range(n)]
        assert _gauss_average(*form(M, lin), d) == _gauss_average(*form(MS, lS), d)


@pytest.mark.parametrize("d", SMALL)
def test_square_phase_gadget(d):
    for coef in range(d):
        c = Circuit(1, d)
        c.add_gate("H", 0)
        _square_phase(c, 0, coef, d)
        psi = next(sv.branches(c))[2].reshape(-1)
        w = cmath.exp(2j * math.pi / d)
        want = np.array([w ** (coef * k * k * ((d + 1) // 2) % d) for k in range(d)]) / math.sqrt(d)
        assert abs(abs(np.vdot(want, psi)) - 1) < 1e-9


@pytest.mark.parametrize("d", LARGE)
def test_gadget_size_does_not_grow_with_q(d):
    for coef in (1, 2, 3, d - 1, 12345 % d, d // 3):
        c = Circuit(1, d)
        _square_phase(c, 0, coef, d)
        assert len(c.operations) <= 9


@pytest.mark.parametrize("d", (3, 5) + LARGE)
def test_dem_columns(d):
    c = magic_pair(d)
    em = expectation_model(c, [("Z1", f"{d - 1}*rec[0]"), "Z0", "Z1*Z2^-1"])
    assert em.classes == ["deterministic", "gauge", "deterministic"]
    dem, columns = em.to_dem()
    assert columns == [0, None, 1]
    assert dem.num_observables == 2
    with pytest.raises(MagicCircuitError) as info:
        em.to_dem(drop_gauge=False)
    assert info.value.code == "GAUGE_EXPECTATION"
    em = expectation_model(c, ["X0"])
    with pytest.raises(MagicCircuitError) as info:
        em.to_dem()
    assert info.value.code == "BORN_EXPECTATION"


@pytest.mark.parametrize("d", (5,) + LARGE)
def test_born_value_at_large_q(d):
    """<X> on T|+> is a Gauss sum of modulus q^(-1/2), and an X fault before T keeps that modulus."""
    c = _circuit(d, 1, [("H", 0), ("N1", 0), ("T", 0)])
    em = expectation_model(c, ["X0"])
    v = em.value(0)
    assert em.classes == ["born"] and v.rank == 1 and not v.zero
    m = em.mechanisms()
    for coefs in ([1, 0], [0, 1], [2, d - 1]):
        rows = list(m.rows(0))
        if len(rows) == 2:
            assert em.value(0, [(0, coefs)]).rank == 1


def test_parse_pauli():
    assert parse_pauli("X0*Z1^2*Y3^-1", 5) == {0: (1, 0), 1: (0, 2), 3: (4, 4)}
    assert parse_pauli("X0*Z0", 3) == {0: (1, 1)}
    with pytest.raises(ValueError):
        parse_pauli("Q0", 3)
    with pytest.raises(ValueError):
        parse_pauli("X5", 3, num_qudits=2)


def test_qubit_values_match_the_statevector():
    """q = 2: deterministic and gauge declarations, every Pauli at every noise place; rotated ones are refused."""
    d = 2
    c = magic_pair(d)
    em = expectation_model(c, [("Z1", "rec[0]"), "Z0", "Z1*Z2", "X1*X2", "Y0*Z1", "X0", "Z3"])
    assert em.classes == ["deterministic", "gauge", "deterministic", "gauge", "rotated", "rotated", "gauge"]
    places = [(i, op.qudit_index) for i, op in enumerate(c.operations) if op.name == "N1"]
    for k in range(em.num_expectations):
        gi, j = em._where[k]
        grp = em._groups[gi]
        an, (_, rp, rt, rv, _) = _analyze(grp.circuit, True, check=False, noise=True)
        n_t = an.num_targets
        for fs in [()] + [((pi, x, z),) for pi in range(len(places)) for x in range(2) for z in range(2) if x or z]:
            F, chain = {}, {}
            for pi, x, z in fs:
                for kind, coef in ((0, x), (1, z)):
                    r = 2 * pi + kind
                    for e in range(rp[r], rp[r + 1]):
                        t, v = int(rt[e]), int(rv[e])
                        if t < n_t:
                            F[t] = (F.get(t, 0) + coef * v) % d
                        else:
                            chain[t - n_t] = (chain.get(t - n_t, 0) + coef * v) % d
            if em.classes[k] == "rotated":
                with pytest.raises(MagicCircuitError) as info:
                    em._value_qubit(grp, j, k, F, chain)
                assert info.value.code == "QUBIT_ROTATED_EXPECTATION"
                continue
            truth = _statevector_value(c, d, em.paulis[k], em.frames[k],
                                       [sv.Fault(places[pi][0], places[pi][1], x, z) for pi, x, z in fs])
            assert abs(em._value_qubit(grp, j, k, F, chain).value - truth) < 1e-9


def test_qubit_dem_column_against_xtim():
    """The stored xtim DEM of `PAULI_EXPECTATION(0) Z0 rec[-1]` and a gauge `X0`: error(0.1) L0, L1 without errors."""
    import json
    from pathlib import Path

    from sdim.stim_io import from_stim
    entry = json.loads((Path(__file__).parent / "testdata" / "xtim" / "columns.json").read_text())
    entry = entry["circuits"]["expectations"]
    assert entry["dem"] == "error(0.10000000000000001) L0\nlogical_observable L1\n"
    text = "".join(line + "\n" for line in entry["text"].splitlines() if not line.startswith("PAULI_EXPECTATION"))
    c = from_stim(text, 2)
    em = expectation_model(c, [("Z0", "rec[-1]"), "X0"])
    assert em.classes == ["deterministic", "gauge"]
    dem, columns = em.to_dem()
    assert columns == [0, None]
    # A subgroup mechanism of probability p draws a uniform coefficient, so it flips L0 with p / 2.
    assert all(dem.table(m) is None for m in range(dem.num_mechanisms))
    flips = sum(float(dem.probability[m]) / 2 for m in range(dem.num_mechanisms)
                if any(dem.f(r).get(dem.num_detectors + 0) for r in dem.rows(m)))
    assert abs(flips - 0.1) < 1e-12


@pytest.mark.parametrize("d", (2, 3, 5) + LARGE)
def test_declarations_that_do_not_commute_share_one_fault_numbering(d):
    """
    X0 and Z0 are read in separate copies of the circuit. Each copy used to number the faults that it sees itself, so
    mechanism 0 was the fault on qudit 1 for Z1 and the fault on qudit 0 for Z0.
    """
    c = Circuit(2, d)
    c.add_gate("N1", 1, pauli_probs={(1, 0): 0.1})
    c.add_gate("N1", 0, pauli_probs={(1, 0): 0.1})
    em = expectation_model(c, ["Z1", "X0", "Z0"])
    m = em.mechanisms()
    assert m.num_mechanisms == 2
    assert m.noise_instruction[m.fault_gate].tolist() == [0, 0, 1, 1]
    w = cmath.exp(2j * math.pi / d)
    for faults, on_1, on_0 in (((), 0, 0), (((0, (1, 0)),), 1, 0), (((1, (1, 0)),), 0, 1),
                               (((0, (1, 0)), (1, (d - 1, 0))), 1, -1)):
        assert abs(em.value(0, faults).value - w ** on_1) < 1e-9
        assert em.value(1, faults).zero
        assert abs(em.value(2, faults).value - w ** on_0) < 1e-9


@pytest.mark.parametrize("d", (2,) + SMALL)
def test_values_of_the_listed_mechanisms_match_the_statevector(d):
    """
    `value` on faults named by `mechanisms()` is the statevector's, for circuits whose declarations fall into several
    commuting groups, and a noise gate that is not listed changes no declaration.
    """
    rng = np.random.default_rng(d)
    checked = several = unlisted = 0
    for seed in range({2: 40, 3: 24, 5: 12, 7: 4}[d]):
        c = _weighted_circuit(d, 100 + seed)
        c.add_gate("N1", 0, prob=0.01, noise_channel="fdp"[seed % 3])
        try:
            em = expectation_model(c, ["Z1", "X0", "Z0", "X1", "Y0*Z1"])
        except MagicCircuitError:
            continue
        m = em.mechanisms()
        several += len(em._groups) > 1
        listed = {int(m.noise_instruction[g]) for g in m.fault_gate}
        sets = [()]
        for _ in range({2: 6, 3: 6, 5: 3, 7: 2}[d] if m.num_mechanisms else 0):
            chosen = rng.choice(m.num_mechanisms, size=min(m.num_mechanisms, int(rng.integers(1, 4))), replace=False)
            sets.append(tuple((int(i), tuple(int(v) for v in rng.integers(d, size=len(m.rows(int(i)))))) for i in chosen))
        for k in range(em.num_expectations):
            if em.classes[k] == "rotated":
                continue
            for fs in sets:
                faults = [sv.Fault(int(m.noise_instruction[m.fault_gate[r]]), int(m.fault_qudit[r]),
                                   v * (int(m.fault_kind[r]) == 0), v * (int(m.fault_kind[r]) == 1))
                          for i, coefs in fs for r, v in zip(m.rows(i), coefs)]
                truth = _statevector_value(c, d, em.paulis[k], em.frames[k], faults)
                assert abs(em.value(k, fs).value - truth) < 1e-9, (seed, k, fs)
                checked += 1
            quiet = _statevector_value(c, d, em.paulis[k], em.frames[k], [])
            for i, op in enumerate(c.operations):
                if op.name == "N1" and i not in listed:
                    kinds = {"f": [(1, 0)], "p": [(0, 1)]}.get((op.params or {}).get("noise_channel"), [(1, 0), (0, 1)])
                    for x, z in kinds:
                        fault = [sv.Fault(i, op.qudit_index, x, z)]
                        assert abs(_statevector_value(c, d, em.paulis[k], em.frames[k], fault) - quiet) < 1e-9
                        unlisted += 1
    assert checked >= 50 and several >= 3
