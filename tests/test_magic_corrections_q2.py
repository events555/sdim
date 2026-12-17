"""
The law of the Clifford corrections at q = 2 (Proposition 20.3 of `sdim/tableau/MAGIC.md`).

The checks:
  * without a correction, `_magic_correct.law` on the operator model is the law of section 19 that
    `MagicModel.law` computes, for random fault sets of the test circuits read at q = 2,
  * with a correction K = Z[frame] D_Gamma, the law is the readout law of a dense simulation of the
    reduced model: the readout and gauge qubits in |+>, the hidden qubits in |0>, each fault's rotations
    and flips applied in order, then K, then the readouts measured in X.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from sdim import _magic_correct as mc
from sdim import magic

from . import _magic_circuits as circuits
from .test_magic_operator import law_points, with_observable


def qubit_circuits() -> list:
    """
    The test circuits of `_magic_circuits` read at q = 2, with an observable and noise after every op,
    and their operator models. A circuit whose observable is random without noise at q = 2 has no model
    and is left out.
    """
    out = []
    for circ in circuits.accepted_circuits(3)[:5] + [circuits.compute_uncompute(3, s) for s in range(3)]:
        try:
            out.append((circ.name, magic.operator_model(with_observable(dataclasses.replace(circ, d=2)),
                                                        merge=False)))
        except magic.MagicCircuitError:
            continue
    assert len(out) >= 4
    return out


def test_law_without_a_correction_is_the_law_of_section_19():
    rng = np.random.default_rng(5)
    checked = 0
    for name, op in qubit_circuits():
        data = mc._Data(op)
        model = op.model
        for _ in range(25):
            rows = {int(i): 1 for i in rng.choice(model.num_rows, size=int(rng.integers(1, 4)), replace=False)}
            mine = mc.law(data, mc.composite(data, rows))
            pairs = [(m, [rows.get(i, 0) for i in model.rows(m)]) for m in range(model.num_mechanisms)
                     if any(rows.get(i, 0) for i in model.rows(m))]
            want = model.law(pairs)
            assert (mine.offset, mine.basis) == (dict(want.offset), [dict(r) for r in want.basis]), (name, rows)
            checked += 1
    assert checked >= 150


def dense_law(data, faults: list, K) -> np.ndarray:
    """
    The readout law of the reduced model at q = 2 by a dense simulation, as an array over the readouts.

    The state is a vector over the readout, gauge and hidden qubits. Each fault {row: coefficient}
    applies i^(-w_g (T_g mod 2) (b'_g + phi_g . y)) for its own per-axis totals T, the sign (-1)^(F . y)
    and the flip X[chi], in the order given. K applies i^(Gamma_aa y_a) (-1)^(Gamma_ab y_a y_b) for a < b
    and (-1)^(frame . y). The readouts are then measured in X.
    """
    n, r, m = data.n, data.r, data.m
    tot = n + r + m
    grids = np.meshgrid(*[np.arange(2)] * tot, indexing="ij")
    psi = np.ones((2,) * tot, dtype=complex) / np.sqrt(2 ** (n + r))
    for t in range(m):
        psi = psi * (grids[n + r + t] == 0)

    def bit(g):
        return (data.phase[g] + sum(y * grids[c] for c, y in data.phi[g].items())) % 2

    for rows in faults:
        comp = mc.composite(data, rows)
        ph = np.zeros((2,) * tot, dtype=np.int64)
        for g, t in comp.T.items():
            if t % 2:
                ph = ph + (-data.sign[g] % 4) * bit(g)
        for j, y in comp.F.items():
            ph = ph + 2 * y * grids[j]
        psi = psi * (1j) ** (ph % 4)
        for c, y in comp.chi.items():
            if y % 2:
                psi = np.flip(psi, axis=c)
    ph = np.zeros((2,) * tot, dtype=np.int64)
    for a, row in K.gamma.items():
        for c, y in row.items():
            if y % 2 == 0:
                continue
            if c == a:
                ph = ph + grids[a]
            elif a < c:
                ph = ph + 2 * grids[a] * grids[c]
    for j, y in K.frame.items():
        ph = ph + 2 * y * grids[j]
    psi = psi * (1j) ** (ph % 4)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for j in range(n):
        psi = np.moveaxis(np.tensordot(h, psi, axes=([1], [j])), 0, j)
    p = np.abs(psi) ** 2
    return p.sum(axis=tuple(range(n, tot))) if tot > n else p


def test_law_with_a_correction_matches_a_dense_qubit_model():
    rng = np.random.default_rng(2)
    checked = 0
    for name, op in qubit_circuits():
        data = mc._Data(op)
        if data.n + data.r + data.m > 14:
            continue
        model = op.model
        rows_of: dict = {}
        for i, g in enumerate(model.fault_gate.tolist()):
            rows_of.setdefault(g, []).append(i)
        gates = sorted(rows_of)
        for trial in range(20):
            chosen = sorted(rng.choice(gates, size=int(rng.integers(1, 4)), replace=False).tolist())
            faults = [{i: int(rng.integers(0, 2)) for i in rows_of[g]} for g in chosen]
            gamma: dict = {}
            if trial % 2:
                for a in range(data.n_det, data.n):
                    for c in list(range(data.n_det, data.n)) + list(range(data.n, data.n + data.r + data.m)):
                        if rng.random() < 0.5 and (c == a or c not in gamma.get(a, {})):
                            gamma.setdefault(a, {})[c] = 1
                            gamma.setdefault(c, {})[a] = 1
            K = mc.Correction(gamma, {data.n_det: int(rng.integers(0, 2))} if trial % 3 else {})
            p = dense_law(data, faults, K)
            support = {tuple(int(x) for x in idx) for idx in zip(*np.nonzero(p > 1e-9))}
            total: dict = {}
            for f in faults:
                for i, c in f.items():
                    total[i] = (total.get(i, 0) + c) % 2
            law = mc.law(data, mc.composite(data, total), K)
            assert support == law_points(2, data.n, law), (name, faults, K)
            assert np.allclose([p[x] for x in support], 1 / len(support))
            checked += 1
    assert checked >= 100
