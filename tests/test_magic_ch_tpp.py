"""
CH, TPP, TPP_INV, SPP and SPP_INV in sdim.magic (sections 16.4 to 16.6 of `sdim/tableau/MAGIC.md`).

- The definitions and the decompositions of the note against the statevector oracle at q = 2, 3,
  5 and 7: the controlled power form of CH, the short gate list (16.4.2), the two forms (16.4.3),
  the Clifford error of a fault that crosses a CH, and the lowered ops of `sdim._magic_gates`.
- The shifts (16.4.4) of the two rotations of a CH, and [u, p] for a TPP, in the model at every q.
- Exact laws of small noisy circuits over every fault set, against the statevector at q = 2, 3, 5
  and 7: the model's mixture over every combination of the Paulis of its noise gates equals the
  oracle's law of the noisy circuit, probability for probability.
- Closed forms at q = 65537, 1000003 and 2147483629, where no statevector exists.
- The refusals that name a CH or a TPP.
- xtim at q = 2, from `tests/testdata/xtim/ch_tpp.json` (made by `make_ch_tpp.py` there): xtim's
  exact laws against the statevector and against sdim.magic on the same Stim text, xtim's samples
  against sdim's, and live when `SDIM_XTIM_PYTHON` is set.

The tests of sdim.magic at q = 2 skip while sdim.magic refuses q = 2 (`Q2` below).
"""
import functools
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit, magic
from sdim.magic import MagicCircuitError
from sdim.unitary import generate_ch_matrix, generate_pauli_rotation_matrix
from tests import _magic_sparse as sparse
from tests import _statevector as sv
from tests._statevector import gate_matrix, p_phases, rotation_matrix, t_phases
from tests.test_magic_model import fault_totals, oracle_points, points, unit_rows

XTIM_DATA = Path(__file__).parent / "testdata" / "xtim" / "ch_tpp.json"


def _qubit_magic() -> bool:
    """Whether sdim.magic analyzes circuits at q = 2 (it does once the qubit work is merged)."""
    c = Circuit(1, 2)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    try:
        magic.analyze(c)
    except MagicCircuitError as err:
        if err.code == "UNSUPPORTED_DIMENSION":
            return False
        raise
    return True


QUBIT_MAGIC = _qubit_magic()
needs_qubit_magic = pytest.mark.skipif(not QUBIT_MAGIC, reason="sdim.magic at q = 2 comes with the qubit work")
Q2 = pytest.param(2, marks=needs_qubit_magic)
SMALL = (2, 3, 5, 7)
ODD = (3, 5, 7)
MAGIC_SMALL = (Q2,) + ODD
LARGE = (65537, 1000003, 2147483629)


# --------------------------------------------------------------------------
# Dense helpers


def _embed(m, qudits, d, n):
    """The q^k x q^k matrix m on the given qudits of n, as a q^n x q^n matrix (qudit 0 first)."""
    k = len(qudits)
    t = m.reshape((d,) * (2 * k))
    eye = np.eye(d ** n, dtype=complex).reshape((d,) * n + (d ** n,))
    out = np.moveaxis(np.tensordot(t, eye, axes=(list(range(k, 2 * k)), list(qudits))), list(range(k)),
                      list(qudits))
    return out.reshape(d ** n, d ** n)


def _ops_matrix(ops, d, n):
    """The unitary of ops of `sdim._magic_gates`, from the oracle's own gate matrices."""
    u = np.eye(d ** n, dtype=complex)
    for op in ops:
        if op[0] == "T":
            g = _embed(np.diag(t_phases(d) ** op[2]), [op[1]], d, n)
        elif op[2] is None:
            g = _embed(gate_matrix(op[0], d, op[3]), [op[1]], d, n)
        else:
            g = _embed(gate_matrix(op[0], d), [op[1], op[2]], d, n)
        u = g @ u
    return u


def _gates_matrix(gates, d, n):
    """The unitary of a time-ordered list of (name, qudits, params) from the oracle's gate matrices."""
    u = np.eye(d ** n, dtype=complex)
    for name, qudits, params in gates:
        u = _embed(gate_matrix(name, d, params), list(qudits), d, n) @ u
    return u


def _proportional(a, b, tol=1e-9):
    i = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(a[i]) < tol:
        return False
    return np.allclose(a, a[i] / b[i] * b, atol=tol) and abs(abs(a[i] / b[i]) - 1) < tol


def _weyl(d, factors, n):
    return rotation_matrix(d, factors, n, [np.exp(2j * np.pi * j / d) for j in range(d)])


def _s_z1_gates(d, qudit, inverse=False):
    """S_Z(1) = diag(w^(k^2 / 2)) as sdim gates: P at q = 2, P Z^(1/2) at odd q (16.4.2)."""
    p = [("P_INV" if inverse else "P", (qudit,), None)]
    if d == 2:
        return p
    z = "Z_INV" if inverse else "Z"
    return p + [("MUL", (qudit,), {"a": (d + 1) // 2}), (z, (qudit,), None), ("MUL", (qudit,), {"a": 2})]


def _short_ch(d, c, t):
    """The gate list (16.4.2) of MAGIC.md."""
    return (_s_z1_gates(d, t, inverse=True) + [("H", (t,), None), ("T_INV", (t,), None), ("H_INV", (t,), None),
                                               ("CZ", (c, t), None), ("H", (t,), None), ("T", (t,), None),
                                               ("H_INV", (t,), None)] + _s_z1_gates(d, t))


def _rotation(d, factors, n, inverse=False, phases=None):
    phases = t_phases(d) if phases is None else phases
    u = rotation_matrix(d, factors, n, phases)
    return u.conj().T if inverse else u


# --------------------------------------------------------------------------
# Circuits


def _add(circuit, gates):
    for name, qudits, params in gates:
        if name == "MUL":
            circuit.add_gate("MUL", qudits[0], a=params["a"])
        else:
            circuit.add_gate(name, *qudits)


def _prep_ty(circuit, qudit):
    """T_Y |0> = V T H |0> with V = S_Z(1) H^dag: an eigenstate of the U of CH (16.4.5)."""
    d = circuit.dimension
    _add(circuit, [("H", (qudit,), None), ("T", (qudit,), None), ("H_INV", (qudit,), None)])
    _add(circuit, _s_z1_gates(d, qudit))


def _unprep_ty(circuit, qudit):
    """T_Y^dag = V T^dag V^dag, which takes T_Y |0> back to |0>."""
    d = circuit.dimension
    _add(circuit, _s_z1_gates(d, qudit, inverse=True))
    _add(circuit, [("H", (qudit,), None), ("T_INV", (qudit,), None), ("H_INV", (qudit,), None)])
    _add(circuit, _s_z1_gates(d, qudit))


def hadamard_test(d, rounds=1, *, entangled=False, between=False, p=0.01):
    """
    The qudit form of xtim's ch_cultivation: the target 0 in T_Y |0>, then `rounds` checks, each a
    CH from a fresh control in |+> measured with M_X, then T_Y^dag and M on the target. N1 on the
    target and on the control right before each CH. With `entangled` the control is first copied
    onto a last qudit by a CNOT (undone after the CH and measured), so that X on the control is
    not a gauge shift. With `between`, one more N1 on the target after each CH.
    """
    n = 1 + rounds + int(entangled)
    c = Circuit(n, d)
    _prep_ty(c, 0)
    records = 0
    for r in range(rounds):
        a = 1 + r
        c.add_gate("H", a)
        if entangled:
            c.add_gate("CNOT", a, n - 1)
        c.add_gate("N1", 0, prob=p)
        c.add_gate("N1", a, prob=p)
        c.add_gate("CH", a, 0)
        if between:
            c.add_gate("N1", 0, prob=p)
        if entangled:
            c.add_gate("CNOT_INV", a, n - 1)
            c.add_gate("M", n - 1)
            c.add_gate("DETECTOR", expr=f"rec[{records}]")
            records += 1
        c.add_gate("M_X", a)
        c.add_gate("DETECTOR", expr=f"rec[{records}]")
        records += 1
    _unprep_ty(c, 0)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr=f"rec[{records}]")
    return c


def tpp_sandwich(d, text, noisy=(0,), p=0.01, observable=True):
    """|0...0>, TPP Q, N1 on the qudits `noisy`, TPP_INV Q, M on every qudit of Q (deterministic)."""
    qudits = sorted({f[0] for f in sv.pauli_product(text, d)[0]})
    c = Circuit(max(qudits) + 1, d)
    c.add_gate("TPP", text)
    for q in noisy:
        c.add_gate("N1", q, prob=p)
    c.add_gate("TPP_INV", text)
    for q in qudits:
        c.add_gate("M", q)
    for k in range(len(qudits)):
        c.add_gate("LOGICAL_OBSERVABLE" if observable and k == len(qudits) - 1 else "DETECTOR", expr=f"rec[{k}]")
    return c


def tpp_and_spp(d, p=0.01):
    """
    A TPP pair about a general product around an SPP pair, with noise inside both pairs:
    |+> on qudit 0 and |0> on 1 and 2, TPP Q, N1, SPP R, N1, SPP_INV R, TPP_INV Q, H_INV on 0, M.
    """
    q_text = "X0*Z1^2*Y2" if d > 2 else "X0*Z1*Y2"
    r_text = "X0^2*Z0*X2" if d > 2 else "X0*Z2"
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("TPP", q_text)
    c.add_gate("N1", 1, prob=p)
    c.add_gate("SPP", r_text)
    c.add_gate("N1", 2, prob=p)
    c.add_gate("SPP_INV", r_text)
    c.add_gate("TPP_INV", q_text)
    c.add_gate("H_INV", 0)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")
    return c


def ch_with_tpp_prep(d, p=0.01):
    """`TPP Y0` prepares T_Y |0> directly. Then noise, CH 1 0, noise, M_X 1, TPP_INV Y0, M 0."""
    c = Circuit(2, d)
    c.add_gate("H", 1)
    c.add_gate("TPP", "Y0")
    c.add_gate("N1", 1, prob=p)
    c.add_gate("CH", 1, 0)
    c.add_gate("N1", 0, prob=p)
    c.add_gate("M_X", 1)
    c.add_gate("TPP_INV", "Y0")
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    return c


# --------------------------------------------------------------------------
# Definitions and decompositions (statevector, q = 2, 3, 5, 7)


@pytest.mark.parametrize("d", SMALL)
def test_ch_is_the_short_gate_list_and_both_rotation_forms(d):
    """(16.4.1), (16.4.2) with no global phase, and the two forms of (16.4.3)."""
    ch = generate_ch_matrix(d)
    assert np.allclose(_gates_matrix(_short_ch(d, 0, 1), d, 2), ch, atol=1e-10)
    assert np.allclose(_gates_matrix(_short_ch(d, 1, 0), d, 2), _embed(ch, [1, 0], d, 2), atol=1e-10)
    cz = gate_matrix("CZ", d)
    y_t = [(1, 1, 1)]
    zc_yt = [(0, 0, 1), (1, 1, 1)]
    zc_inv_yt = [(0, 0, d - 1), (1, 1, 1)]
    after = _rotation(d, y_t, 2) @ _rotation(d, zc_yt, 2, inverse=True) @ cz
    before = cz @ _rotation(d, zc_inv_yt, 2) @ _rotation(d, y_t, 2, inverse=True)
    assert np.allclose(after, ch, atol=1e-10) and np.allclose(before, ch, atol=1e-10)
    if d == 2:   # xtim's (W T W^dag) CZ (W T^dag W^dag) with W = S H, and the controlled Hadamard
        w = gate_matrix("P", 2) @ gate_matrix("H", 2)
        t = np.diag(t_phases(2))
        xtim_ch = _embed(w @ t @ w.conj().T, [1], 2, 2) @ cz @ _embed(w @ t.conj().T @ w.conj().T, [1], 2, 2)
        assert np.allclose(xtim_ch, ch, atol=1e-12)
        assert np.allclose(ch[2:, 2:], gate_matrix("H", 2), atol=1e-12)


@pytest.mark.parametrize("d", SMALL)
def test_u_of_ch_is_a_clifford_of_order_q_in_closed_form(d):
    """Proposition 16.4.1: U = V (T X^-1 T^dag) V^dag, U^q = 1, CH X_c CH^dag = X_c U_t (Corollary 16.4.4)."""
    ch = generate_ch_matrix(d)
    u = ch[d:2 * d, d:2 * d]                      # the block of control value 1
    assert np.allclose(np.linalg.matrix_power(u, d), np.eye(d), atol=1e-9)
    for j in range(d):
        assert np.allclose(ch[j * d:(j + 1) * d, j * d:(j + 1) * d], np.linalg.matrix_power(u, j), atol=1e-9)
    v = _gates_matrix(_s_z1_gates(d, 0), d, 1) @ gate_matrix("H_INV", d)
    x, z, t = gate_matrix("X", d), gate_matrix("Z", d), np.diag(t_phases(d))
    assert np.allclose(v @ z @ v.conj().T, _weyl(d, [(0, 1, 1)], 1), atol=1e-10)
    inner = t @ x.conj().T @ t.conj().T
    assert np.allclose(u, v @ inner @ v.conj().T, atol=1e-10)
    p_inv = gate_matrix("P_INV", d)
    if d >= 5:
        assert np.allclose(inner, np.exp(-2j * np.pi * pow(6, -1, d) / d) * x.conj().T @ p_inv, atol=1e-10)
    elif d == 3:
        assert np.allclose(inner, np.exp(-2j * np.pi / 9) * x.conj().T @ p_inv @ p_inv, atol=1e-10)
    else:
        assert np.allclose(inner, (x + _weyl(2, [(0, 1, 1)], 1)) / math.sqrt(2), atol=1e-12)
        assert np.allclose(u, gate_matrix("H", 2), atol=1e-12)
    x_c = _embed(x, [0], d, 2)
    assert np.allclose(ch @ x_c @ ch.conj().T, x_c @ _embed(u, [1], d, 2), atol=1e-9)


@pytest.mark.parametrize("d", ODD)
def test_fault_crossing_a_ch_leaves_the_clifford_of_the_note(d):
    """For every Pauli before a CH, CH W CH^dag is the error of section 16.4 with the shifts (16.4.4)."""
    lam, half = (2 if d == 3 else 1), (d + 1) // 2
    ch, cz = generate_ch_matrix(d), gate_matrix("CZ", d)
    y_t, zc_yt = _weyl(d, [(1, 1, 1)], 2), _weyl(d, [(0, 0, 1), (1, 1, 1)], 2)

    def s_q(q, e):
        return sum(np.exp(2j * np.pi * (e * j * j * half % d) / d) * pj
                   for j, pj in enumerate(sv_projectors(q, d)))

    for xc, zc, xt, zt in itertools.product(range(d), repeat=4):
        w = np.kron(sv.pauli_matrix(d, xc, zc), sv.pauli_matrix(d, xt, zt))
        tau1, tau2 = (xt - zt) % d, (xt - zt - xc) % d
        e1, e2 = -lam * tau1 % d, lam * tau2 % d
        error = (cz @ w @ cz.conj().T @ np.linalg.matrix_power(zc_yt, e1 * tau1 * half % d) @ s_q(zc_yt, e1)
                 @ np.linalg.matrix_power(y_t, e2 * tau2 * half % d) @ s_q(y_t, e2))
        crossed = ch @ w @ ch.conj().T
        assert _proportional(crossed, error), (xc, zc, xt, zt)
        is_pauli = tau1 == 0 and tau2 == 0
        assert is_pauli == (xc == 0 and xt == zt)


def test_fault_crossing_a_ch_at_q2():
    """At q = 2 the error is W(p') S_{Z_c Y_t}(tau_1) S_{Y_t}(-tau_2), with S_Q(e) = sum_j i^(e j) Pi_j (section 19)."""
    ch, cz = generate_ch_matrix(2), gate_matrix("CZ", 2)
    y_t, zc_yt = _weyl(2, [(1, 1, 1)], 2), _weyl(2, [(0, 0, 1), (1, 1, 1)], 2)

    def s_q(q, e):
        return sum(1j ** (e * j % 4) * pj for j, pj in enumerate(sv_projectors(q, 2)))

    for xc, zc, xt, zt in itertools.product(range(2), repeat=4):
        w = np.kron(sv.pauli_matrix(2, xc, zc), sv.pauli_matrix(2, xt, zt))
        tau1, tau2 = (xt + zt) % 2, (xt + zt + xc) % 2
        error = cz @ w @ cz.conj().T @ s_q(zc_yt, tau1) @ s_q(y_t, -tau2)
        assert _proportional(ch @ w @ ch.conj().T, error), (xc, zc, xt, zt)


def sv_projectors(q, d):
    powers = [np.eye(q.shape[0], dtype=complex)]
    for _ in range(d - 1):
        powers.append(powers[-1] @ q)
    return [sum(np.exp(-2j * np.pi * j * m / d) * powers[m] for m in range(d)) / d for j in range(d)]


@pytest.mark.parametrize("d", SMALL)
def test_lowered_ops_have_the_rotations_of_the_note(d):
    """
    The ops of `sdim._magic_gates` are the gates: CH has two T ops on its target, weights -1 then
    +1 (rotations 1 and 2), TPP one T op on the first factor's qudit, SPP none.
    """
    from sdim._magic_gates import decompose
    ops = decompose("CH", (2, 0), {}, d)
    assert _proportional(_ops_matrix(ops, d, 3), _embed(generate_ch_matrix(d), [2, 0], d, 3))
    rotations = [op for op in ops if op[0] == "T"]
    assert [(op[1], op[2]) for op in rotations] == [(0, -1), (0, 1)]
    rng = np.random.default_rng(100 + d)
    for _ in range(12 if d < 7 else 5):
        k = int(rng.integers(1, 4))
        order = [int(v) for v in rng.permutation(3)[:k]]
        factors = []
        for q in order:
            x, z = 0, 0
            while (x, z) == (0, 0):
                x, z = int(rng.integers(d)), int(rng.integers(d))
            factors.append((q, x, z))
        negated = bool(rng.integers(2)) if d == 2 else False
        text = ("!" if negated else "") + "*".join(_factor_text(q, x, z) for q, x, z in factors)
        for name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
            ops = decompose(name, (), {"pauli": text}, d)
            want = generate_pauli_rotation_matrix(d, text, 3, name)
            assert _proportional(_ops_matrix(ops, d, 3), want), (name, text)
            rotations = [op for op in ops if op[0] == "T"]
            if name.startswith("TPP"):
                assert len(rotations) == 1 and rotations[0][1] == order[0]
                assert abs(rotations[0][2]) == 1
            else:
                assert not rotations


@pytest.mark.parametrize("d", SMALL + LARGE)
def test_ch_ops_are_the_short_list_of_the_note(d):
    """`sdim._magic_gates.ch` emits (16.4.2): 9 ops at q = 2, 11 at q = 3 and 15 at q >= 5."""
    from sdim._magic_gates import decompose
    t, c, h = 1, 4, (d + 1) // 2

    def one(name, a=None):
        return ("MUL", t, None, {"a": a}) if name == "MUL" else (name, t, None, None)

    # S_Z(1) = P Z^(1/2): P alone at q = 2, P Z_INV at q = 3, P and MUL h, Z, MUL 2 at q >= 5.
    z_half = [] if d == 2 else [one("Z_INV")] if d == 3 else [one("MUL", h), one("Z"), one("MUL", 2)]
    z_half_inv = [] if d == 2 else [one("Z")] if d == 3 else [one("MUL", h), one("Z_INV"), one("MUL", 2)]
    h_inv = one("H" if d == 2 else "H_INV")
    want = (z_half_inv + [one("P_INV"), one("H"), ("T", t, -1), h_inv, ("CZ", c, t, None), one("H"), ("T", t, 1),
                          h_inv, one("P")] + z_half)
    assert decompose("CH", (c, t), {}, d) == want
    assert len(want) == {2: 9, 3: 11}.get(d, 15)


def test_tpp_at_q2_is_xtims_ladder():
    """At q = 2 `TPP X0*Y1*Z2` is xtim's ladder gate for gate (H_INV is H and CNOT_INV is CNOT at q = 2)."""
    from sdim._magic_gates import decompose
    same = {"H_INV": "H", "CNOT_INV": "CNOT"}
    names = {"P": "S", "P_INV": "S_DAG", "CNOT": "CX", "H": "H"}
    for gate, middle in (("TPP", "T"), ("TPP_INV", "T_DAG"), ("SPP", "S"), ("SPP_INV", "S_DAG")):
        ops = decompose(gate, (), {"pauli": "X0*Y1*Z2"}, 2)
        text = []
        for op in ops:
            if op[0] == "T":
                text.append(f"{'T' if op[2] == 1 else 'T_DAG'} {op[1]}")
            else:
                name = names[same.get(op[0], op[0])]
                text.append(f"{name} {op[1]}" + ("" if op[2] is None else f" {op[2]}"))
        ladder = ["H 0", "S_DAG 1", "H 1", "CX 1 0", "CX 2 0", f"{middle} 0", "CX 2 0", "CX 1 0", "H 1", "S 1", "H 0"]
        assert text == ladder, gate
        # A negated factor flips the middle gate, as xtim's TPP and Stim's SPP do (up to a global phase).
        flipped = {"T": "T_DAG", "T_DAG": "T", "S": "S_DAG", "S_DAG": "S"}[middle]
        ops = decompose(gate, (), {"pauli": "X0*!Y1*Z2"}, 2)
        middle_op = ops[len(ops) // 2]
        got = ("T" if middle_op[2] == 1 else "T_DAG") if middle_op[0] == "T" else names[middle_op[0]]
        assert got == flipped and len(ops) == len(ladder), gate


def test_the_q2_shear_leaves_cs_and_ccz_unchanged():
    """The op lists of CS, CS_INV and CCZ at q = 3, 5, 7, frozen before shear() took P_INV for k = 1 = -1 at q = 2."""
    from sdim._magic_gates import decompose
    with open(Path(__file__).parent / "testdata" / "magic_cs_ccz_ops.json") as handle:
        frozen = json.load(handle)
    assert len(frozen) == 9
    for key, ops in frozen.items():
        name, d = key.split()
        qudits = {"CS": (0, 1), "CS_INV": (1, 0), "CCZ": (0, 1, 2)}[name]
        assert [list(op) for op in decompose(name, qudits, {}, int(d))] == ops, key


@pytest.mark.parametrize("d", SMALL)
def test_tpp_and_spp_reduce_to_t_and_p_and_to_xtim_at_q2(d):
    """Properties 1 to 4 of 16.5 and the definition of 16.6."""
    assert np.allclose(generate_pauli_rotation_matrix(d, "Z0", 1, "TPP"), np.diag(t_phases(d)))
    assert np.allclose(generate_pauli_rotation_matrix(d, "Z0", 1, "SPP"), np.diag(p_phases(d)))
    for e in range(1, d):    # TPP of Y^e is the T gate about Y with weight e^3
        lhs = generate_pauli_rotation_matrix(d, f"Y0^{e}", 1, "TPP")
        assert np.allclose(lhs, _rotation(d, [(0, 1, 1)], 1, phases=t_phases(d) ** (e ** 3)))
    if d == 2:
        for text in ("X0*Y1", "Y0*Z1*X2"):
            n = len(text.split("*"))
            t = generate_pauli_rotation_matrix(2, text, n, "TPP")
            assert np.allclose(t @ t, generate_pauli_rotation_matrix(2, text, n, "SPP"))
            neg = generate_pauli_rotation_matrix(2, "!" + text, n, "TPP")
            assert np.allclose(neg, np.exp(1j * np.pi / 4) * t.conj().T)
            sneg = generate_pauli_rotation_matrix(2, "!" + text, n, "SPP")
            assert np.allclose(sneg, 1j * generate_pauli_rotation_matrix(2, text, n, "SPP_INV"))


# --------------------------------------------------------------------------
# Shifts of the axes in the model, at every q


def _factor_text(q, x, z):
    """The text of one factor (qudit, x, z): Y^x when x = z, X^x, Z^z, or X^x*Z^z (odd q only)."""
    if x == z:
        return f"Y{q}^{x}"
    if z == 0:
        return f"X{q}^{x}"
    if x == 0:
        return f"Z{q}^{z}"
    return f"X{q}^{x}*Z{q}^{z}"


def _rows_by_place(model):
    return {(int(g), int(q), int(k)): r for (g, q, k), r in unit_rows(model).items()}


@pytest.mark.parametrize("d", MAGIC_SMALL + LARGE)
def test_shifts_of_the_two_rotations_of_a_ch(d):
    """(16.4.4): tau_1 = x_t - z_t and tau_2 = x_t - z_t - x_c, read from the model's rows."""
    model = magic.model(hadamard_test(d, entangled=True), merge=False)
    an = model.analysis
    assert an.num_axes == 4 and an.axis_sign.tolist() == [1, -1, 1, -1]
    rows = _rows_by_place(model)
    # noise gate 0 is on the target, 1 on the control; axes 1 and 2 are the rotations of the CH,
    # axis 3 the T_INV of the readout, which has the axis of rotation 2 (a run of net sign 0).
    expect = {(0, 0, 0): {1: 1, 2: 1, 3: 1}, (0, 0, 1): {1: d - 1, 2: d - 1, 3: d - 1},
              (1, 1, 0): {2: d - 1, 3: d - 1}, (1, 1, 1): {}}
    for place, tau in expect.items():
        assert model.tau(rows[place]) == tau, place


@pytest.mark.parametrize("d", MAGIC_SMALL + LARGE)
def test_shift_of_a_tpp_is_the_symplectic_product(d):
    """A fault right before TPP Q shifts its axis by [u, p], and the TPP_INV after it by the same."""
    a, b, g, h = (2, 3, 4, 5) if d > 5 else (1, 2, 1, 1) if d > 2 else (1, 1, 1, 0)
    text = _factor_text(0, a, b) + "*" + _factor_text(1, g, h)
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)              # no single-qudit Pauli is a gauge shift on this state
    c.add_gate("N1", [0, 1], prob=0.01)
    c.add_gate("TPP", text)
    c.add_gate("TPP_INV", text)
    c.add_gate("CNOT_INV", 0, 1)
    c.add_gate("H_INV", 0)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    model = magic.model(c, merge=False)
    rows = _rows_by_place(model)
    assert len(rows) == 4
    for (gate, qudit, kind), r in rows.items():
        x, z = (1, 0) if kind == 0 else (0, 1)
        ux, uz = (a, b) if qudit == 0 else (g, h)
        shift = (uz * x - ux * z) % d
        assert model.tau(r) == ({0: shift, 1: shift} if shift else {}), (gate, qudit, kind)


# --------------------------------------------------------------------------
# Exact laws over every fault set (statevector, q = 3, 5, 7)


def _model_mixture(circuit, model, relative=False):
    """
    The law of the noisy circuit from the model: the sum over every combination of the Paulis of
    its noise gates (with the oracle's channel probabilities) of the probability of the
    combination times the coset law of its totals (F, T), uniform on its points. The outcomes are
    absolute, or shifts from the noiseless values with `relative`.
    """
    d = model.dimension
    an = model.analysis
    rows = unit_rows(model)
    choices = []
    for g, index in enumerate(model.noise_instruction.tolist()):
        instruction = circuit.operations[index]
        qudits = [int(q) for q in model.noise_qudits[g]]
        terms = []
        for probability, paulis in sv._noise_terms(instruction, d):
            terms.append((probability, g, tuple((qudits[pos], x, z) for pos, x, z in paulis)))
        choices.append(terms)
    law = np.zeros((d,) * an.num_targets)
    for combination in itertools.product(*choices):
        probability = math.prod(term[0] for term in combination)
        F, T = {}, {}
        for _, g, pauli in combination:
            f, tau = fault_totals(model, rows, g, pauli)
            sparse.dict_add(F, f, 1, d)
            sparse.dict_add(T, tau, 1, d)
        support = points(model, an.law(F, T))
        for point in support:
            if relative:
                point = tuple((v - int(r)) % d for v, r in zip(point, an.reference))
            law[point] += probability / len(support)
    return law


def _law_cases(d):
    cases = [("hadamard_test", hadamard_test(d, between=False)),
             ("tpp_and_spp", tpp_and_spp(d)),
             ("ch_with_tpp_prep", ch_with_tpp_prep(d))]
    return cases


@pytest.mark.parametrize("d", MAGIC_SMALL)
def test_laws_over_every_fault_set_match_the_statevector(d):
    for name, circuit in _law_cases(d):
        model = magic.model(circuit, merge=False)
        expect = sv.detector_law(circuit, with_noise=True, reference="zero")
        got = _model_mixture(circuit, model)
        assert np.allclose(got, expect, atol=1e-12), name
        assert any(model.tau(r) for r in range(model.num_rows)), name


@pytest.mark.parametrize("d", MAGIC_SMALL)
def test_ch_rounds_with_noise_between_have_the_statevector_law(d):
    """
    Three CH checks of one target (16.4.5, rounds), noise before and after each CH: every single
    fault, and random pairs and triples, against the statevector.
    """
    circuit = hadamard_test(d, rounds=3, between=True)
    model = magic.model(circuit, merge=False)
    rows = unit_rows(model)
    an = model.analysis
    assert an.axis_sign.tolist() == [1, -1, 1, -1, 1, -1, 1, -1]
    places = [(g, int(model.noise_qudits[g, 0])) for g in range(len(model.noise_instruction))]
    rng = np.random.default_rng(7 * d)
    singles = [(g, ((q, x, z),)) for g, q in places for x in range(d) for z in range(d) if x or z]
    if d == 7:
        singles = [singles[i] for i in rng.choice(len(singles), 80, replace=False)]
    for g, pauli in singles:
        assert points(model, an.law(*fault_totals(model, rows, g, pauli))) == \
            oracle_points(circuit, model, [(g, pauli)]), (g, pauli)
    for _ in range(25 if d < 7 else 10):
        picks = rng.choice(len(places), size=int(rng.integers(2, 4)), replace=False)
        faults = [(places[i][0], ((places[i][1], int(rng.integers(d)), int(rng.integers(1, d))),))
                  for i in picks.tolist()]
        F, T = {}, {}
        for g, pauli in faults:
            f, tau = fault_totals(model, rows, g, pauli)
            sparse.dict_add(F, f, 1, d)
            sparse.dict_add(T, tau, 1, d)
        assert points(model, an.law(F, T)) == oracle_points(circuit, model, faults), faults


@pytest.mark.parametrize("d", (Q2, 3, 2147483629))
def test_ch_rounds_are_linear_in_rounds(d):
    """16.4.5: the chain rows of the target stay short, so the stored rows grow linearly in the rounds."""
    sizes = []
    for rounds in (4, 8, 16):
        model = magic.model(hadamard_test(d, rounds=rounds, between=True), merge=False)
        sizes.append(len(model.tau_axis))
    assert sizes[2] - sizes[1] == 2 * (sizes[1] - sizes[0])


# --------------------------------------------------------------------------
# Closed forms at large q


def _canonical(law, d):
    """(offset reduced by the basis, basis in reduced row echelon form) of a CosetLaw."""
    basis = sparse_row_reduce([dict(row) for row in law.basis], d)
    offset = dict(law.offset)
    for row in basis:
        pivot = min(row)
        c = offset.get(pivot, 0)
        if c:
            sparse.dict_add(offset, row, d - c, d)
    return {k: v for k, v in offset.items() if v}, basis


def sparse_row_reduce(rows, d):
    out = []
    for row in rows:
        row = {k: v % d for k, v in row.items() if v % d}
        for other in out:
            p = min(other)
            if row.get(p):
                sparse.dict_add(row, other, d - row[p], d)
        if row:
            p = min(row)
            inv = pow(row[p], -1, d)
            row = {k: v * inv % d for k, v in row.items()}
            for i, other in enumerate(out):
                if other.get(p):
                    sparse.dict_add(other, row, d - other[p], d)
                    out[i] = other
            out.append(row)
    return sorted(out, key=min)


def hadamard_closed_form(d, xt, zt, xc, zc):
    """
    The law of X_t^xt Z_t^zt X_c^xc Z_c^zc right before the CH of the one-round Hadamard test,
    detectors (M_X of the control, M of the target after T_Y^dag): uniform on (zc + k, k) when
    xt != zt, the plain shift (zc + xt, xt) when xt == zt. The X part on the control acts on |+>.
    """
    if (xt - zt) % d:
        return _canonical_of({0: zc % d}, [{0: 1, 1: 1}], d)
    return _canonical_of({0: (zc + xt) % d, 1: xt % d}, [], d)


def _canonical_of(offset, basis, d):
    law = magic.CosetLaw({k: v for k, v in offset.items() if v}, basis)
    return _canonical(law, d)


@pytest.mark.parametrize("d", MAGIC_SMALL + LARGE)
def test_hadamard_test_single_faults_in_closed_form(d):
    model = magic.model(hadamard_test(d), merge=False)
    rows = unit_rows(model)
    rng = np.random.default_rng(d % 1000)
    values = [0, 1, d - 1] + [int(v) for v in rng.integers(0, d, size=4)]
    for xt, zt, xc, zc in itertools.product(values[:4], repeat=4):
        F, T = {}, {}
        for g, q, x, z in ((0, 0, xt, zt), (1, 1, xc, zc)):
            f, tau = fault_totals(model, rows, g, ((q, x, z),))
            sparse.dict_add(F, f, 1, d)
            sparse.dict_add(T, tau, 1, d)
        assert _canonical(model.analysis.law(F, T), d) == hadamard_closed_form(d, xt, zt, xc, zc), (xt, zt, xc, zc)
    if d < 6:   # the closed form against the statevector itself
        circuit = hadamard_test(d)
        for xt, zt, xc, zc in itertools.product(range(d), repeat=4):
            if (xt + zt + xc + zc) % 2:
                continue
            faults = [sv.Fault(int(model.noise_instruction[0]), 0, xt, zt),
                      sv.Fault(int(model.noise_instruction[1]), 1, xc, zc)]
            law = sv.detector_law(circuit, faults, with_noise=False)
            offset, basis = hadamard_closed_form(d, xt, zt, xc, zc)
            support = {tuple(v) for v in np.argwhere(law > 1e-9)}
            want = {((offset.get(0, 0) + k * (1 if basis else 0)) % d, (offset.get(1, 0) + k * (1 if basis else 0)) % d)
                    for k in range(d)}
            assert support == want, (xt, zt, xc, zc)


def tpp_closed_form(d, alpha, beta, gamma, x, z):
    """
    The law of W(x, z) on qudit 0 between TPP Q and TPP_INV Q, Q = W(alpha, beta)_0 W(gamma, delta)_1,
    on |00> read with M: uniform on (x, 0) + F_q (alpha, gamma) when beta x - alpha z != 0, else the
    plain shift (x, 0).
    """
    if (beta * x - alpha * z) % d and (alpha or gamma):
        return _canonical_of({0: x % d}, [{k: v for k, v in ((0, alpha % d), (1, gamma % d)) if v}], d)
    return _canonical_of({0: x % d}, [], d)


@pytest.mark.parametrize("d", MAGIC_SMALL + LARGE)
def test_tpp_sandwich_single_faults_in_closed_form(d):
    rng = np.random.default_rng(d % 997)
    products = [(1, 1, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1)] if d == 2 else \
        [tuple(int(v) for v in rng.integers(1, d, size=4)) for _ in range(3)]
    for alpha, beta, gamma, delta in products:
        text = _factor_text(0, alpha, beta) + "*" + _factor_text(1, gamma, delta)
        model = magic.model(tpp_sandwich(d, text), merge=False)
        rows = unit_rows(model)
        values = [0, 1, d - 1, int(rng.integers(d)), (beta * pow(alpha, -1, d)) % d]
        for x, z in itertools.product(values, repeat=2):
            law = model.analysis.law(*fault_totals(model, rows, 0, ((0, x, z),)))
            assert _canonical(law, d) == tpp_closed_form(d, alpha, beta, gamma, x, z), (text, x, z)


# --------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize("d", (Q2, 3, 5, 2147483629))
def test_a_t_before_a_ch_on_its_target_is_refused_naming_the_ch(d):
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("H", 1)
    c.add_gate("CH", 1, 0)
    c.add_gate("M_X", 1)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(MagicCircuitError) as info:
        magic.analyze(c)
    assert info.value.code == "NONCOMMUTING_T_GATES"
    assert 3 in info.value.gates and 1 in info.value.gates
    assert "CH" in str(info.value)


@pytest.mark.parametrize("d", (Q2, 3, 5, 2147483629))
def test_a_tpp_that_does_not_commute_with_a_t_is_refused_naming_the_tpp(d):
    c = Circuit(1, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("TPP", "X0")
    c.add_gate("M_X", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(MagicCircuitError) as info:
        magic.analyze(c)
    assert info.value.code == "NONCOMMUTING_T_GATES" and info.value.gates == (1, 2)
    assert "TPP" in str(info.value)


@pytest.mark.parametrize("d", MAGIC_SMALL + LARGE)
def test_aligned_preps_and_ch_rounds_are_accepted(d):
    for circuit in (hadamard_test(d, rounds=3, between=True), ch_with_tpp_prep(d)):
        an = magic.analyze(circuit)
        assert not an.reference.any()


# --------------------------------------------------------------------------
# xtim at q = 2


@functools.lru_cache(maxsize=1)
def _xtim_data():
    with open(XTIM_DATA) as handle:
        return json.load(handle)


def _sdim_circuit(name, text):
    """The sdim circuit of a stored xtim circuit at q = 2: CH through `from_stim`, TPP and SPP as sdim's own gates."""
    from sdim.stim_io import from_stim
    lines = text.splitlines()
    rotations = [i for i, line in enumerate(lines) if line.split()[0] in ("TPP", "TPP_DAG", "SPP", "SPP_DAG")]
    if not rotations:
        return from_stim(text)
    names = {"TPP": "TPP", "TPP_DAG": "TPP_INV", "SPP": "SPP", "SPP_DAG": "SPP_INV"}
    circuit, start = None, 0
    for i in rotations + [len(lines)]:
        part = from_stim("\n".join(lines[start:i]) + "\n") if i > start else None
        if part is not None:
            circuit = part if circuit is None else circuit + part
        if i < len(lines):
            gate, product = lines[i].split(maxsplit=1)
            n = max(int(f.lstrip("!XYZ")) for f in product.split("*")) + 1
            if circuit is None or circuit.num_qudits < n:
                grown = Circuit(n, 2)
                if circuit is not None:
                    grown.operations = list(circuit.operations)
                circuit = grown
            circuit.add_gate(names[gate], product)
        start = i + 1
    return circuit


def _law_from_data(entry):
    n = entry["num_detectors"] + entry["num_observables"]
    law = np.zeros((2,) * n)
    for key, probability in entry["law"]:
        law[tuple((key >> i) & 1 for i in range(n))] += probability
    return law


@pytest.mark.parametrize("name", sorted(json.load(open(XTIM_DATA))["circuits"]) if XTIM_DATA.exists() else [])
def test_xtim_laws_match_the_statevector_at_q2(name):
    """xtim's exact law (stored) against sdim's statevector oracle on the same circuit: the q = 2 definitions agree."""
    entry = _xtim_data()["circuits"][name]
    circuit = _sdim_circuit(name, entry["text"])
    law = sv.detector_law(circuit, with_noise=True)
    assert law.shape == (2,) * (entry["num_detectors"] + entry["num_observables"])
    assert np.allclose(law, _law_from_data(entry), atol=1e-12), name


@needs_qubit_magic
@pytest.mark.parametrize("name", sorted(json.load(open(XTIM_DATA))["circuits"]) if XTIM_DATA.exists() else [])
def test_xtim_laws_match_sdim_magic_at_q2(name):
    """xtim's exact law (stored) against sdim.magic's law over every fault set of the same circuit."""
    entry = _xtim_data()["circuits"][name]
    circuit = _sdim_circuit(name, entry["text"])
    model = magic.model(circuit, merge=False)
    assert np.allclose(_model_mixture(circuit, model, relative=True), _law_from_data(entry), atol=1e-12), name


def _two_sample_chi_square(a, b):
    """The p-value of a chi-square test that two count vectors come from one law (cells with a pooled count of 10 or more)."""
    from tests._law import chi_square_survival
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = (a + b) >= 10
    na, nb = a.sum(), b.sum()
    pooled = (a[keep] + b[keep]) / (na + nb)
    statistic = float((((a[keep] - na * pooled) ** 2) / (na * pooled)).sum()
                      + (((b[keep] - nb * pooled) ** 2) / (nb * pooled)).sum())
    return chi_square_survival(statistic, max(int(keep.sum()) - 1, 1))


@needs_qubit_magic
def test_sdim_samples_match_xtim_samples_at_q2():
    """
    sdim's exact sampler against xtim's stored samples of the H cultivation circuits, the same number
    of shots: a two-sample chi-square test at significance 1e-6 per circuit, so a false alarm has
    probability below 2e-6 for the two circuits.
    """
    data = _xtim_data()
    for name, entry in data["circuits"].items():
        if "counts" not in entry:
            continue
        circuit = _sdim_circuit(name, entry["text"])
        dets, obs = magic.compile_sampler(circuit, seed=20261217).sample(data["shots"])
        bits = np.concatenate((np.asarray(dets), np.asarray(obs)), axis=1).astype(np.int64)
        keys = bits @ (1 << np.arange(bits.shape[1], dtype=np.int64))
        size = 1 << bits.shape[1]
        ours = np.bincount(keys, minlength=size)
        theirs = np.zeros(size)
        for key, number in entry["counts"]:
            theirs[key] += number
        assert _two_sample_chi_square(ours, theirs) > 1e-6, name


def test_xtim_samples_follow_the_exact_law_at_q2():
    """
    xtim's stored samples of the H cultivation circuits against the statevector law: a chi-square
    test per circuit at significance 1e-6 (so a false alarm has probability below 2e-6).
    """
    from tests._law import chi_square_survival
    data = _xtim_data()
    for name, entry in data["circuits"].items():
        if "counts" not in entry:
            continue
        law = sv.detector_law(_sdim_circuit(name, entry["text"]), with_noise=True).reshape(-1, order="F")
        counts = np.zeros(law.size)
        for key, number in entry["counts"]:
            counts[key] += number
        shots = counts.sum()
        assert shots == data["shots"]
        assert counts[law < 1e-15].sum() == 0
        expected = shots * law
        keep = expected > 5
        statistic = float(((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum())
        assert chi_square_survival(statistic, int(keep.sum()) - 1) > 1e-6, (name, statistic)


def test_xtim_live():
    """
    With SDIM_XTIM_PYTHON set: xtim computes the law of every stored circuit again, with the code of
    `make_ch_tpp.py`, and it must equal the statevector law of sdim's circuit and the stored law.
    """
    from tests._xtim import run_xtim
    script = str(XTIM_DATA.parent / "make_ch_tpp.py")
    for name, entry in _xtim_data()["circuits"].items():
        live = run_xtim("""
            import runpy
            ns = runpy.run_path(_args['script'])
            xdem = xtim.Circuit(_args['text']).detector_error_model_text(format='xdem')
            law, n_det, n_obs = ns['xdem_law'](xdem)
            _out({'law': sorted([k, v] for k, v in law.items() if v > 0.0), 'num_detectors': n_det,
                  'num_observables': n_obs})
        """, script=script, text=entry["text"])
        law = _law_from_data(live)
        assert np.allclose(law, _law_from_data(entry), atol=1e-12), name
        circuit = _sdim_circuit(name, entry["text"])
        assert np.allclose(law, sv.detector_law(circuit, with_noise=True), atol=1e-12), name
