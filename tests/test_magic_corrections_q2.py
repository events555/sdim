"""
The law of the Clifford corrections at q = 2 (Proposition 20.3 of `sdim/tableau/MAGIC.md`).

The checks:
  * without a correction, `_magic_correct.law` on the operator model is the law of section 19 that
    `MagicModel.law` computes, for random fault sets of the test circuits read at q = 2,
  * with a correction K = Z[frame] D_Gamma, the law is the readout law of a dense simulation of the
    reduced model: the readout and gauge qubits in |+>, the hidden qubits in |0>, each fault's rotations
    and flips applied in order, then K, then the readouts measured in X,
  * the phase c_k that `"optimal"` exports at q = 2 (section 20.4): measuring O_L prod_g Q_g^(e_g) on the
    statevector of the circuit gives i^a with a = 2 (x_L + r_L) - c_k, and with the true hypothesis
    a = 2 r_L - c_k - 2 frame_k,
  * the export on xtim's files is xtim's (tests/testdata/xtim/correction_export.json, made by
    make_correction_export.py), and on one qubit the state shows the sign of i that the phase carries.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib

import numpy as np
import pytest

from sdim import _magic_correct as mc
from sdim import magic
from sdim import stim_io

from . import _magic_circuits as circuits
from ._magic_qubit import _apply1, _apply2, gate_matrix, pauli
from .test_magic_operator import law_points, with_observable

EXPORT = json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "correction_export.json").read_text())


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


_TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)


def _unitary(n: int, ops: list) -> np.ndarray:
    """The matrix of a list of ops on n qubits, faults ("FAULT", qubit, a, b) = X^a Z^b included."""
    psi = np.eye(2 ** n, dtype=complex).reshape((2,) * n + (2 ** n,))
    for op in ops:
        if op[0] == "FAULT":
            psi = _apply1(psi, pauli(op[2], op[3]), op[1])
        elif op[0] in _TWO:
            psi = _apply2(psi, op[0], op[1], op[2])
        else:
            psi = _apply1(psi, gate_matrix(op), op[1])
    return psi.reshape(2 ** n, 2 ** n)


def _on(n: int, qubit: int, u: np.ndarray) -> np.ndarray:
    out = np.eye(1, dtype=complex)
    for k in range(n):
        out = np.kron(out, u if k == qubit else np.eye(2))
    return out


def _eigen_projector(U: np.ndarray, m: int) -> np.ndarray:
    """The projector of a unitary with eigenvalues in {1, i, -1, -i} onto the eigenvalue i^m."""
    out, Uk = np.zeros_like(U), np.eye(len(U), dtype=complex)
    for k in range(4):
        out += (1j) ** (-m * k) * Uk
        Uk = Uk @ U
    return out / 4


@pytest.mark.parametrize("name", ["magic_protocol", "hidden", "worked_example", "shifted", "signed"])
def test_optimal_phase_at_q2_is_the_measurement_of_the_corrected_observable(name):
    """
    Measurements are deferred to the end, so the readouts are Paulis of the final state, and faults after
    the measurement of their qubit are left out. Q_g is Z on the qubit of T gate g, carried to the end by
    the gates after it. "shifted" has a Z before the readout of the observable, so that r_L = 1. "signed"
    has X T_INV X (T up to a global phase) for the first T, whose axis is then minus the axis of a later
    gate, so that some b'_g are 1.
    """
    rng = np.random.default_rng(3)
    circ = getattr(circuits, name if name not in ("shifted", "signed") else "magic_protocol")(3)
    if name == "shifted":
        last = max(i for i, o in enumerate(circ.ops) if o[0] == "M_X")
        circ = dataclasses.replace(circ, ops=circ.ops[:last] + [("Z", circ.ops[last][1])] + circ.ops[last:])
    if name == "signed":
        assert circ.ops[3] == ("T", 0)
        circ = dataclasses.replace(circ, ops=circ.ops[:3] + [("X", 0), ("T_INV", 0), ("X", 0)] + circ.ops[4:])
    circ = dataclasses.replace(circ, d=2)
    n = circ.n
    circuit = with_observable(circ)
    op = magic.operator_model(circuit, merge=False)
    data = mc._Data(op)
    model = op.model

    def place(r):
        instr = int(model.noise_instruction[int(model.fault_gate[r])])
        return sum(1 for o in circuit.operations[:instr] if o.gate_id not in (17, 18, 19, 20, 21))

    measured = {o[1]: i for i, o in enumerate(circ.ops) if o[0] in ("M", "M_X")}
    rows = [i for i in range(model.num_rows) if place(i) <= measured[int(model.fault_qudit[i])]]
    ops = [o for o in circ.ops if o[0] not in ("M", "M_X")]
    strip = np.cumsum([0] + [o[0] not in ("M", "M_X") for o in circ.ops]).tolist()
    records = [o for o in circ.ops if o[0] in ("M", "M_X")]
    readouts = []
    for entry in circ.detectors:
        R = np.eye(2 ** n, dtype=complex)
        for r, c in entry.items():
            if c % 2:
                R = R @ _on(n, records[r][1], _Z if records[r][0] == "M" else _X)
        readouts.append(R)
    nd = len(readouts) - 1
    Q = [None] * data.n_axes
    for g, p in enumerate(i for i, o in enumerate(ops) if o[0] in ("T", "T_INV", "T_POW")):
        U = _unitary(n, ops[p + 1:])
        Q[g] = U @ _on(n, ops[p][1], _Z) @ U.conj().T
    final = _unitary(n, ops)[:, 0]
    ref = [int(np.vdot(final, R @ final).real < 0) for R in readouts]
    assert ref[-1] == (name == "shifted")
    L = nd
    checked = odd = signed = 0
    for _ in range(25):
        H = {int(r): 1 for r in rng.choice(rows, size=int(rng.integers(1, 3)), replace=False)}
        hyp = mc.composite(data, H)
        corr = mc.optimal(data, hyp, [0] * nd)
        if corr.lossy[0]:
            assert corr.phase[0] is None
            continue
        c = corr.phase[0]
        U = readouts[-1]
        for g, e in corr.axes[0].items():
            U = U @ Q[g] if e % 2 else U
        odd += c % 2
        signed += sum(data.phase[g] * e for g, e in corr.axes[0].items()) % 2
        K = mc.Correction(corr.K.gamma, {})
        for E in [H] + [{int(r): 1 for r in rng.choice(rows, size=int(rng.integers(1, 3)), replace=False)}
                        for _ in range(2)]:
            faults = sorted(((strip[place(i)], int(model.fault_qudit[i]), c_ * (1 - int(model.fault_kind[i])),
                              c_ * int(model.fault_kind[i])) for i, c_ in E.items()), key=lambda f: -f[0])
            seq = list(ops)
            for f in faults:
                seq.insert(f[0], ("FAULT",) + f[1:])
            psi = _unitary(n, seq)[:, 0]
            phys: dict = {}
            for s in itertools.product((0, 1), repeat=nd):
                v = psi
                for j in range(nd):
                    v = (v + (-1) ** ((s[j] + ref[j]) % 2) * (readouts[j] @ v)) / 2
                for m in range(4):
                    w = _eigen_projector(U, m) @ v
                    pr = float(np.vdot(w, w).real)
                    if pr > 1e-9:
                        assert (m + c) % 2 == 0, (name, H, c, m)
                        phys[s + (((m + c) % 4 // 2 - ref[-1]) % 2,)] = round(pr, 6)
                        if E is H:
                            nu = mc.optimal(data, hyp, list(s)).K.frame.get(L, 0) % 2
                            assert m == (2 * ref[-1] - c - 2 * nu) % 4, (name, H, s)
            points = law_points(2, data.n, mc.law(data, mc.composite(data, E), K))
            joint: dict = {}
            for x in points:
                key = tuple(x[:nd]) + (x[nd],)
                joint[key] = joint.get(key, 0) + 1 / len(points)
            assert phys == {k: round(v, 6) for k, v in joint.items()}, (name, H, E)
            checked += 1
    assert checked >= 40 and odd >= 1
    assert signed >= 3 if name == "signed" else not any(data.phase)


@pytest.mark.parametrize("name", sorted(EXPORT["files"]))
def test_optimal_export_at_q2_is_xtims_on_its_files(name):
    """
    Per shot and observable, with the fired lines as the hypothesis: sdim's lossy flags, its odd axes (the
    file axes of the gates with an odd exponent), the diagonal entry of Gamma and its frame equal xtim's
    lossy, S_k, y and frame, and the phase is c_k = 2 (sum of the signs of S_k) - y mod 4.
    """
    stored = EXPORT["files"][name]
    text = (pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem" / f"{name}.xdem").read_text()
    xm = magic.read_xdem(text)
    data = mc._Data(magic.operator_model(xm))
    gate_axis = xm.virtual_gates()[0]
    nd = data.n_det
    odd_y = 0
    for k, s in enumerate(stored["dets"]):
        corr = mc.optimal(data, mc.composite(data, {j: 1 for j in stored["fired"][k]}), s)
        for o in range(data.n_obs):
            assert bool(corr.lossy[o]) == bool(stored["lossy"][k][o])
            assert corr.K.frame.get(nd + o, 0) % 2 == stored["frame"][k][o], (name, k, o)
            if corr.lossy[o]:
                continue
            odd: dict = {}
            for g, e in corr.axes[o].items():
                odd[gate_axis[g]] = odd.get(gate_axis[g], 0) ^ (e % 2)
            axes = sorted(a for a, v in odd.items() if v)
            y = corr.K.gamma.get(nd + o, {}).get(nd + o, 0) % 2
            assert (axes, y) == (stored["axes"][k][o], stored["y"][k][o]), (name, k, o)
            sign = sum(xm.axes[a].sign for a in axes) % 2
            assert corr.phase[o] == (2 * sign - y) % 4
            odd_y += y
    assert odd_y == sum(map(sum, stored["y"])) and (odd_y >= 50 or name == "ex422_obs")


@pytest.mark.parametrize("name", sorted(EXPORT["circuits"]))
def test_the_phase_of_the_corrected_readout_on_one_qubit(name):
    """
    One X fault between T and T_DAG (or T_DAG and T) on |+>, read out in X. sdim reads the Stim text and
    exports what xtim exports: S = the second gate's axis, y = 1 and the same frame. The output state is
    an eigenstate of Y, and the readout i^c X Z of sdim's phase c = 3, with the frame, reads +1 on it.
    xtim states that it measures (-1)^frame i X Z, which reads -1 there (section 20.6).
    """
    stored = EXPORT["circuits"][name]
    shot = stored["shot"]
    op = magic.operator_model(stim_io.from_stim(stored["stim"]), merge=False)
    data = mc._Data(op)
    (row,) = [r for r in range(op.model.num_rows) if op.model.fault_kind[r] == 0]
    corr = mc.optimal(data, mc.composite(data, {row: 1}), [])
    frame = corr.K.frame.get(0, 0) % 2
    assert corr.axes == [{1: 1}] and corr.phase == [3]
    assert (shot["axes"], shot["y"], shot["frame"], shot["lossy"]) == ([[0]], [1], [frame], [0])
    first, second = stored["stim"].splitlines()[1].split()[0], stored["stim"].splitlines()[3].split()[0]
    T = {"T": np.diag([1, np.exp(1j * np.pi / 4)]), "T_DAG": np.diag([1, np.exp(-1j * np.pi / 4)])}
    state = T[second] @ _X @ T[first] @ np.array([1, 1]) / np.sqrt(2)

    def value(readout):
        return np.vdot(state, readout @ state).real

    assert np.isclose(value((-1) ** frame * (1j) ** corr.phase[0] * _X @ _Z), 1)
    assert np.isclose(value((-1) ** shot["frame"][0] * 1j * _X @ _Z), -1)
