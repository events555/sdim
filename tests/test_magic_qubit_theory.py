"""
Tests of section 19 of sdim/tableau/MAGIC.md (T gates at q = 2) against a dense qubit statevector.

The reference code is tests/_magic_qubit.py. Its dense oracle has its own gate matrices, so these
tests do not depend on sdim's T gate. Laws are compared exactly, as cosets of F_2^n, not by
sampling.
"""
from __future__ import annotations

import numpy as np
import pytest

from . import _magic_circuits as mc
from . import _magic_qubit as mq
from ._magic_reference import Circuit

FIXED = [mc.magic_protocol, mc.shared_gauge, mc.hidden, mc.mid_measure, mc.reset_reuse, mc.worked_example]


def _marginal_determinism(law: dict, j: int):
    marg = {}
    for k, v in law.items():
        marg[k[j]] = marg.get(k[j], 0.0) + v
    det = max(marg.values()) > 1 - 1e-9
    return det, (max(marg, key=marg.get) if det else None)


def _random_ops(rng, n, length, weights=(1, 7)):
    ops = [("H", q) for q in range(n) if rng.random() < 0.7]
    for _ in range(length):
        r = rng.random()
        if r < 0.3:
            w = int(rng.choice(weights))
            q = int(rng.integers(n))
            ops.append(("T", q) if w == 1 else ("T_INV", q) if w == 7 else ("T_POW", q, w))
        elif r < 0.42:
            ops.append((str(rng.choice(["M", "M_X", "RESET", "M", "M_X"])), int(rng.integers(n))))
        else:
            kind = str(rng.choice(["H", "P", "P_INV", "X", "Z", "CNOT", "CZ", "SWAP", "CNOT", "CZ"]))
            if kind in ("CNOT", "CZ", "SWAP"):
                a, b = rng.choice(n, size=2, replace=False)
                ops.append((kind, int(a), int(b)))
            else:
                ops.append((kind, int(rng.integers(n))))
    ops += [(str(rng.choice(["M", "M_X"])), q) for q in range(n)]
    return ops


def _deterministic_parities(law: dict, n_records: int) -> list:
    found = []
    for J in range(1, 2 ** n_records):
        bits = [i for i in range(n_records) if J >> i & 1]
        e = sum(v * (-1) ** (sum(k[i] for i in bits) % 2) for k, v in law.items())
        if abs(abs(e) - 1) < 1e-9:
            found.append(set(bits))
    return mq.rref_bits(found)


def _random_circuits(seed: int, count: int, weights=(1, 7)):
    """Random commuting circuits with detectors = a basis of their deterministic parities, plus a random one."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.integers(2, 4))
        ops = _random_ops(rng, n, int(rng.integers(6, 14)), weights)
        records = sum(1 for op in ops if op[0] in ("M", "M_X"))
        if records > 8:
            continue
        probe = Circuit(2, n, ops, [{r: 1} for r in range(records)], name="probe")
        if mq.analyze(probe).clashes:
            continue
        basis = _deterministic_parities(mq.dense_law(probe), records)
        extra = {i for i in range(records) if rng.random() < 0.4} or {0}
        dets = [{r: 1 for r in s} for s in basis] + [{r: 1 for r in extra}]
        out.append((Circuit(2, n, ops, dets, name=f"random({seed}, {len(out)})"), len(basis)))
    return out


def test_s19_lifted_rules_are_exact():
    rng = np.random.default_rng(1)
    names = ["H", "H_INV", "P", "P_INV", "X", "Z", "CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
    for _ in range(300):
        p = mq.Pauli4(int(rng.integers(4)), {q: (int(rng.integers(4)), int(rng.integers(4))) for q in range(2)})
        name = str(rng.choice(names))
        op = (name, 0, 1) if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP") else (name, int(rng.integers(2)))
        U = np.zeros((4, 4), dtype=complex)
        for k in range(4):
            v = np.zeros((2, 2), dtype=complex)
            v[k // 2, k % 2] = 1
            w = mq._apply2(v, name, 0, 1) if len(op) == 3 else mq._apply1(v, mq.gate_matrix(op), op[1])
            U[:, k] = w.reshape(-1)
        back = mq.Pauli4(p.c, p.xz)
        back.conjugate_back(op)
        assert np.allclose(U.conj().T @ mq.dense_pauli4(2, p) @ U, mq.dense_pauli4(2, back))


def test_s19_single_gate_identity():
    X = mq.pauli(1, 0)
    for w in range(8):
        T = np.diag([1, mq.ZETA ** w])
        S = np.diag([1, 1j ** (-w)])
        assert np.allclose(T @ X @ T.conj().T, mq.ZETA ** w * X @ S)


@pytest.mark.parametrize("build", FIXED)
def test_s19_fixed_circuits_law(build):
    circ = build(2)
    an = mq.analyze(circ)
    assert not an.clashes
    ref = mq.reference(an)
    assert ref is not None
    noiseless = mq.dense_law(circ)
    assert noiseless.keys() == {ref}
    rng = np.random.default_rng(3)
    sets = [[f] for f in mq.single_faults(circ)] + mq.random_fault_sets(circ, rng, 30, 2)
    sets += mq.random_fault_sets(circ, rng, 20, 3)
    for faults in sets:
        assert mq.law(an, faults) == mq.oracle_coset(circ, faults, ref), faults
        assert mq.eta_of(an, mq.totals(an, faults)[1]) == mq.eta_ordered(an, faults)


@pytest.mark.parametrize("weights", [(1, 7), (1, 7, 3, 5, 2, 6)])
def test_s19_random_circuits(weights):
    rng = np.random.default_rng(7)
    for circ, n_det in _random_circuits(len(weights), 40, weights):
        an = mq.analyze(circ)
        law = mq.dense_law(circ)
        for j in range(len(circ.detectors)):
            assert mq.determinism(an, j) == _marginal_determinism(law, j), (circ.ops, circ.detectors[j])
        if not n_det:
            continue
        sub = Circuit(2, circ.n, circ.ops, circ.detectors[:n_det], name=circ.name)
        an = mq.analyze(sub)
        ref = mq.reference(an)
        sets = [[f] for f in mq.single_faults(sub)] + mq.random_fault_sets(sub, rng, 10, 2)
        for faults in sets:
            assert mq.law(an, faults) == mq.oracle_coset(sub, faults, ref), (sub.ops, faults)


def test_s19_chain_form_and_query_signs():
    for circ, n_det in _random_circuits(11, 40, (1, 7, 1, 7, 3, 5, 2, 6)):
        an = mq.analyze(circ)
        for s in mq.nullspace_combos(an.kappa):
            assert 2 * mq.sign_of_axes(an, s) == mq.query_phase(circ, s)
        cf = mq.QubitChainForm(circ, an, mq.chain_parents(circ))
        law = mq.dense_law(circ)
        for j in range(len(circ.detectors)):
            assert cf.determinism(j) == _marginal_determinism(law, j)
        if not n_det:
            continue
        sub = Circuit(2, circ.n, circ.ops, circ.detectors[:n_det], name=circ.name)
        an = mq.analyze(sub)
        cf = mq.QubitChainForm(sub, an, mq.chain_parents(sub))
        ref = mq.reference(an)
        for faults in [[f] for f in mq.single_faults(sub)]:
            assert cf.law(faults) == mq.oracle_coset(sub, faults, ref)
