"""
Test circuits for tests/test_magic_theory.py. Test support, not part of the sdim package.

Every builder returns a `Circuit` of tests/_magic_reference.py for a prime d >= 3. The circuits
are in the normal form of sdim/tableau/MAGIC.md: each measurement is the last operation on its
qudit. `lam(d)` is 2 at d = 3 and 1 otherwise, see the note.
"""
from __future__ import annotations

import numpy as np

from ._magic_reference import Circuit, lam


def prototype(d: int, commuting: bool = True) -> Circuit:
    """
    The protocol of the WP5 feasibility prototype.

    Qudits 0 and 1 hold the magic state (T x T) sum_k |kk>. Ancilla 2 measures (T X T^dag) x
    (T X T^dag) and is read in X in the middle of the circuit. Ancilla 3 measures Z_0 Z_1^-1. The
    observable is X_0 X_1 after the ideal inverse of the logical T. With `commuting=False` an
    H-conjugated T and its inverse are inserted, which gives an axis X_0 next to the axes Z_0.
    """
    ops = [("H", 0), ("CNOT", 0, 1), ("H", 2), ("T", 0), ("T", 1)]
    if not commuting:
        ops += [("H", 0), ("T", 0), ("H_INV", 0), ("H", 0), ("T_INV", 0), ("H_INV", 0)]
    ops += [("T_INV", 0), ("T_INV", 1), ("CNOT", 2, 0), ("CNOT", 2, 1), ("M_X", 2),
            ("T", 0), ("T", 1), ("CNOT", 0, 3), ("CNOT_INV", 1, 3), ("M", 3),
            ("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]
    # records: 0 = ancilla 2 (X), 1 = ancilla 3 (Z), 2 and 3 = data in X
    return Circuit(d, 4, ops, [{0: 1}, {1: 1}, {2: 1, 3: 1}],
                   name=f"prototype(d={d}, commuting={commuting})")


def shared_gauge(d: int) -> Circuit:
    """
    T and T_INV on the axes Z_0, Z_1 and Z_0 Z_1, which share two gauge qudits.

    The first half applies T_Z0 T_Z1 T^-1_(Z0 Z1) to |++>, which is not a Clifford. The second half
    undoes it, so both X measurements are deterministic. A third qudit is entangled by CZ and read
    in X as well.
    """
    ops = [("H", 0), ("H", 1), ("H", 2), ("CZ", 1, 2),
           ("T", 0), ("T", 1), ("CNOT", 0, 1), ("T_INV", 1), ("CNOT_INV", 0, 1),
           ("CNOT", 0, 1), ("T", 1), ("CNOT_INV", 0, 1), ("T_INV", 1), ("T_INV", 0),
           ("CZ_INV", 1, 2), ("M_X", 0), ("M_X", 1), ("M_X", 2)]
    return Circuit(d, 3, ops, [{0: 1}, {1: 1}, {2: 1}, {0: 1, 1: 2}], name=f"shared_gauge(d={d})")


def hidden(d: int) -> Circuit:
    """
    A circuit with a hidden qudit.

    On sum_k |kk> the product Q_1 Q_2^-1 = Z_0 Z_1^-1 of the first two axes is a stabilizer. A
    fault can flip it, and the later rotations about these axes then act differently.
    """
    ops = [("H", 0), ("CNOT", 0, 1),
           ("T", 0), ("T_INV", 1), ("T", 0), ("T_INV", 1),
           ("T_INV", 0), ("T", 1), ("T_INV", 0), ("T", 1),
           ("CNOT", 0, 2), ("CNOT_INV", 1, 2), ("M", 2), ("M_X", 0), ("M_X", 1)]
    return Circuit(d, 3, ops, [{0: 1}, {1: 1, 2: 1}], name=f"hidden(d={d})")


def mid_measure(d: int) -> Circuit:
    """
    Two rounds of the (T X T^dag) x (T X T^dag) check, each read in the middle of the circuit.

    Ancillas 2 and 3 are measured in X before the later T gates act on the data. The second
    detector compares the two rounds.
    """
    ops = [("H", 0), ("CNOT", 0, 1), ("T", 0), ("T", 1)]
    for anc in (2, 3):
        ops += [("H", anc), ("T_INV", 0), ("T_INV", 1), ("CNOT", anc, 0), ("CNOT", anc, 1),
                ("M_X", anc), ("T", 0), ("T", 1)]
    ops += [("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]
    return Circuit(d, 4, ops, [{0: 1}, {0: -1, 1: 1}, {2: 1, 3: 1}], name=f"mid_measure(d={d})")


def reset_reuse(d: int) -> Circuit:
    """
    `mid_measure` with one ancilla that is reset and used again.

    M_X followed by RESET reads the ancilla in X and prepares |0> again. This circuit is not in
    normal form. `normalize` gives its normal form with one more qudit.
    """
    ops = [("H", 0), ("CNOT", 0, 1), ("T", 0), ("T", 1)]
    for _ in range(2):
        ops += [("H", 2), ("T_INV", 0), ("T_INV", 1), ("CNOT", 2, 0), ("CNOT", 2, 1),
                ("M_X", 2), ("RESET", 2), ("T", 0), ("T", 1)]
    ops += [("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]
    return Circuit(d, 3, ops, [{0: 1}, {0: -1, 1: 1}, {2: 1, 3: 1}], name=f"reset_reuse(d={d})")


def worked_example(d: int) -> Circuit:
    """The two-qudit circuit of the worked example of the note (section 10)."""
    ops = [("H", 0), ("H", 1), ("T", 0), ("T_INV", 0), ("CNOT", 1, 0), ("T", 0), ("M_X", 1),
           ("T_INV", 0), ("M_X", 0)]
    return Circuit(d, 2, ops, [{0: 1}, {1: 1}], name=f"worked_example(d={d})")


def phase_axis(d: int) -> Circuit:
    """
    A circuit whose axes carry phases b_g != 0.

    An X gate sits between T and T_INV on qudit 0, so the two axes are w^-1 Z_0 and Z_0. The
    Clifford X^-1, P^lam, Z^lam, X after them undoes the diagonal Clifford that T^-1 X T leaves,
    so the whole circuit acts on sum_k |kk> as X_0. The same block with Z gates around it is
    applied to qudit 1.
    """
    L = lam(d)
    fix = [("X_INV", 0)] + [("P", 0)] * L + [("Z", 0)] * L + [("X", 0)]
    ops = [("H", 0), ("CNOT", 0, 1), ("T", 0), ("X", 0), ("T_INV", 0)] + fix
    ops += [("T", 1), ("Z", 1), ("T", 0), ("T_INV", 1), ("T_INV", 0), ("Z_INV", 1)]
    ops += [("CNOT", 0, 2), ("CNOT_INV", 1, 2), ("M", 2), ("M_X", 0), ("M_X", 1)]
    return Circuit(d, 3, ops, [{0: 1}, {1: 1, 2: 1}], name=f"phase_axis(d={d})")


def compute_uncompute(d: int, seed: int, n: int = 3, n_clifford: int = 6, n_diag: int = 7) -> Circuit:
    """
    A random accepted circuit: a random Clifford V, a random diagonal Clifford+T circuit D, then
    D^-1, V^-1 and a Z measurement of every qudit. Detector q reads qudit q, which is 0 without
    noise. All axes are Z strings at the time of D, so they commute.
    """
    rng = np.random.default_rng(seed)
    inverse = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "CNOT": "CNOT_INV",
               "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "T": "T_INV", "T_INV": "T"}

    def pair():
        a, b = rng.choice(n, size=2, replace=False)
        return int(a), int(b)

    V = []
    for _ in range(n_clifford):
        kind = rng.choice(["H", "H_INV", "P", "CNOT", "CZ"])
        V.append((str(kind), *pair()) if kind in ("CNOT", "CZ") else (str(kind), int(rng.integers(n))))
    D = []
    for _ in range(n_diag):
        kind = rng.choice(["T", "T_INV", "T", "CNOT", "CNOT_INV", "CZ", "P"])
        D.append((str(kind), *pair()) if kind in ("CNOT", "CNOT_INV", "CZ") else (str(kind), int(rng.integers(n))))
    ops = [("H", q) for q in range(n)] + V + D
    ops += [(inverse[op[0]],) + op[1:] for op in reversed(D)]
    ops += [(inverse[op[0]],) + op[1:] for op in reversed(V)]
    ops += [("H_INV", q) for q in range(n)] + [("M", q) for q in range(n)]
    return Circuit(d, n, ops, [{q: 1} for q in range(n)], name=f"compute_uncompute(d={d}, seed={seed})")


def measure_reuse(d: int, seed: int, n: int = 2) -> Circuit:
    """
    A random accepted circuit that keeps using measured qudits without a RESET.

    Every qudit is read in Z (a random outcome), turned by H into the X^-1 eigenstate of that
    outcome, and read in X after each of two random blocks D, D^-1 of Clifford and T gates. The
    detectors compare consecutive records of a qudit. The T axes do not commute with the earlier
    measurements, so the records are gauge columns.
    """
    rng = np.random.default_rng(seed)
    inverse = {"P": "P_INV", "P_INV": "P", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
               "CZ_INV": "CZ", "T": "T_INV", "T_INV": "T"}
    ops = []
    for q in range(n):
        ops += [("H", q), ("M", q), ("H", q)]
    for _ in range(2):
        D = []
        for _ in range(int(rng.integers(3, 6))):
            kind = str(rng.choice(["T", "T_INV", "T", "CNOT", "CZ", "P"]))
            if kind in ("CNOT", "CZ"):
                a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
                D.append((kind, a, b))
            else:
                D.append((kind, int(rng.integers(n))))
        ops += D + [(inverse[op[0]],) + op[1:] for op in reversed(D)]
        ops += [("M_X", q) for q in range(n)]
    dets = [{q: -1, n + q: 1} for q in range(n)] + [{n + q: -1, 2 * n + q: 1} for q in range(n)]
    return Circuit(d, n, ops, dets, name=f"measure_reuse(d={d}, seed={seed})")


def x_repetition(d: int, rounds: int, length: int = 3) -> Circuit:
    """
    An X-basis repetition memory with a T layer in the middle.

    `length` data qudits start in |+>. Each round measures X_i X_(i+1)^-1 with an ancilla that is
    read in X and reset. A T gate acts on every data qudit after half of the rounds. The backward
    cone of each axis crosses one ancilla reset and one record per earlier round.
    """
    data = list(range(length))
    anc = list(range(length, 2 * length - 1))
    ops = [("H", q) for q in data]
    for r in range(rounds):
        for i, a in enumerate(anc):
            ops += [("H", a), ("CNOT", a, i), ("CNOT_INV", a, i + 1), ("M_X", a), ("RESET", a)]
        if r == rounds // 2 - 1:
            ops += [("T", q) for q in data]
    ops += [("M_X", q) for q in data]
    n_rec = rounds * len(anc)
    dets = [{r: 1} for r in range(n_rec)]
    return Circuit(d, 2 * length - 1, ops, dets, name=f"x_repetition(d={d}, rounds={rounds})")


def accepted_circuits(d: int) -> list:
    """The fixed accepted circuits used by the law tests."""
    return [prototype(d), shared_gauge(d), hidden(d), mid_measure(d), phase_axis(d)]
