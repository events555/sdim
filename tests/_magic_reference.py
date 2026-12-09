"""
Reference code for sdim/tableau/MAGIC.md, the theory note for qudit T gates.

This module is test support. It is not part of the sdim package. It holds two independent things.

1. A dense oracle. `Sim` is a statevector simulator (ported from the feasibility prototype of work
   package 5) and `oracle_law` returns the exact joint law of the detectors and observables of a
   small circuit with Pauli faults forced at chosen places. `dense_unitary` returns the unitary of a
   measurement-free circuit. The oracle knows nothing about Paulis being pushed anywhere.

2. Plain reference code for every formula of the note: the Pauli conjugation rules, the axes Q_g,
   the fault table (f, tau, E), the composite of an ordered fault set, the gauge and hidden qudits,
   the law of a composite, the determinism test and the operator model. Everything here is exact
   integer arithmetic mod d (and mod 9 for the qutrit T phases).

Circuits are lists of ops:
    ("H", q) ("H_INV", q) ("P", q) ("P_INV", q) ("X", q) ("X_INV", q) ("Z", q) ("Z_INV", q)
    ("MUL", q, a) ("CNOT", c, t) ("CNOT_INV", c, t) ("CZ", c, t) ("CZ_INV", c, t) ("SWAP", a, b)
    ("T", q) ("T_INV", q) ("M", q) ("M_X", q)
Every measurement is terminal for its qudit (the normal form of the note, section 1.4). A fault is
`(pos, q, a, b)`: the Pauli X^a Z^b on qudit q, applied just before `ops[pos]` (`pos == len(ops)`
is the end of the circuit). Faults at the same position are applied in list order.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

CLIFFORD_1 = ("I", "H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV", "MUL")
CLIFFORD_2 = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
MAGIC = ("T", "T_INV")
MEASURE = ("M", "M_X")


# ----------------------------------------------------------------------------- gate matrices
def t_phase_exponents(d: int) -> tuple[list[int], int]:
    """
    The T gate as integer exponents: T = diag(root ** e_k) with root = exp(2 pi i / modulus).

    For d >= 5 the modulus is d and e_k = k^3 / 6 mod d. For d = 3 the modulus is 9 and
    e_k = k^3 mod 9, which is (0, 1, 8), so T = diag(1, xi, xi^-1) with xi = exp(2 pi i / 9).
    """
    if d == 3:
        return [0, 1, 8], 9
    inv6 = pow(6, -1, d)
    return [k ** 3 * inv6 % d for k in range(d)], d


def lam(d: int) -> int:
    """The constant lambda of the note: 6 times the cubic coefficient of T. 2 at d = 3, else 1."""
    return 2 if d == 3 else 1


def matrices(d: int) -> dict:
    """Dense matrices of the one-qudit gates, in sdim's conventions (see the note, section 1)."""
    w = np.exp(2j * np.pi / d)
    X = np.roll(np.eye(d), 1, axis=0)                                  # X|k> = |k+1>
    Z = np.diag(w ** np.arange(d))                                     # Z|k> = w^k |k>
    H = np.array([[w ** (j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)
    P = np.diag([w ** (k * (k - 1) // 2) for k in range(d)])
    e, modulus = t_phase_exponents(d)
    T = np.diag(np.exp(2j * np.pi * np.array(e) / modulus))
    return {"w": w, "X": X, "Z": Z, "H": H, "P": P, "T": T, "I": np.eye(d)}


def mul_matrix(d: int, a: int) -> np.ndarray:
    M = np.zeros((d, d))
    for q in range(d):
        M[a * q % d, q] = 1
    return M


def one_qudit_matrix(d: int, op: tuple) -> np.ndarray:
    m = matrices(d)
    name = op[0]
    if name == "I":
        return m["I"]
    if name == "H":
        return m["H"]
    if name == "H_INV":
        return m["H"].conj().T
    if name == "P":
        return m["P"]
    if name == "P_INV":
        return m["P"].conj().T
    if name == "X":
        return m["X"]
    if name == "X_INV":
        return m["X"].conj().T
    if name == "Z":
        return m["Z"]
    if name == "Z_INV":
        return m["Z"].conj().T
    if name == "MUL":
        return mul_matrix(d, op[2])
    if name == "T":
        return m["T"]
    if name == "T_INV":
        return m["T"].conj().T
    raise ValueError(f"not a one-qudit gate: {name}")


# ----------------------------------------------------------------------------- the dense oracle
class Sim:
    """Dense statevector for n qudits of dimension d. Ported from the WP5 feasibility prototype."""

    def __init__(self, d: int, n: int):
        self.d, self.n = d, n
        self.m = matrices(d)
        self.psi = np.zeros((d,) * n, dtype=complex)
        self.psi[(0,) * n] = 1

    def one(self, U, q):
        self.psi = np.moveaxis(np.tensordot(U, self.psi, axes=([1], [q])), 0, q)

    def cnot(self, c, t, inv=False):
        d = self.d
        psi = np.moveaxis(self.psi, (c, t), (0, 1))
        res = np.empty_like(psi)
        for j in range(d):
            res[j] = np.roll(psi[j], (-j if inv else j), axis=0)       # |j, k> -> |j, k +- j>
        self.psi = np.moveaxis(res, (0, 1), (c, t))

    def cz(self, c, t, inv=False):
        d = self.d
        psi = np.moveaxis(self.psi, (c, t), (0, 1)).copy()
        j = np.arange(d)
        ph = self.m["w"] ** ((-1 if inv else 1) * np.outer(j, j))       # |j, k> -> w^(jk) |j, k>
        psi *= ph.reshape((d, d) + (1,) * (self.n - 2))
        self.psi = np.moveaxis(psi, (0, 1), (c, t))

    def swap(self, a, b):
        self.psi = np.swapaxes(self.psi, a, b)

    def pauli(self, q, a, b):
        X, Z = self.m["X"], self.m["Z"]
        self.one(np.linalg.matrix_power(X, a % self.d) @ np.linalg.matrix_power(Z, b % self.d), q)

    def apply(self, op):
        name = op[0]
        if name in CLIFFORD_1 or name in MAGIC:
            self.one(one_qudit_matrix(self.d, op), op[1])
        elif name == "CNOT":
            self.cnot(op[1], op[2])
        elif name == "CNOT_INV":
            self.cnot(op[1], op[2], inv=True)
        elif name == "CZ":
            self.cz(op[1], op[2])
        elif name == "CZ_INV":
            self.cz(op[1], op[2], inv=True)
        elif name == "SWAP":
            self.swap(op[1], op[2])
        else:
            raise ValueError(f"unknown gate {name}")


@dataclass
class Circuit:
    """
    A small test circuit.

    `detectors` lists the detectors and then the observables. Each is a dict {record: coefficient}
    over the measurement records, numbered in circuit order. Its value is the sum mod d.
    """
    d: int
    n: int
    ops: list
    detectors: list
    name: str = ""

    def measured(self) -> list:
        """(op index, qudit, basis) of each measurement record, in order."""
        return [(i, op[1], op[0]) for i, op in enumerate(self.ops) if op[0] in MEASURE]

    def check_normal_form(self):
        done = set()
        for op in self.ops:
            qs = [op[1]] if op[0] in CLIFFORD_1 + MAGIC + MEASURE else [op[1], op[2]]
            for q in qs:
                if q in done:
                    raise ValueError(f"{self.name}: qudit {q} is used after its measurement")
            if op[0] in MEASURE:
                done.add(op[1])

    def terminal(self, i: int) -> bool:
        """Whether the measurement ops[i] is the last use of its qudit before a RESET or the end."""
        q = self.ops[i][1]
        for op in self.ops[i + 1:]:
            if q in op[1:3] and not (op[0] == "MUL" and op[1] != q):
                return op[0] == "RESET"
        return True

    def fault_sites(self) -> list:
        """
        Every (pos, q) where a fault can act. A qudit is skipped between a terminal measurement and
        its RESET (or the end), where a fault has no effect.
        """
        sites, done = [], set()
        for pos in range(len(self.ops) + 1):
            sites += [(pos, q) for q in range(self.n) if q not in done]
            if pos < len(self.ops) and self.ops[pos][0] in MEASURE and self.terminal(pos):
                done.add(self.ops[pos][1])
            if pos < len(self.ops) and self.ops[pos][0] == "RESET":
                done.discard(self.ops[pos][1])
        return sites


def normalize(circ: Circuit):
    """
    The normal form of a circuit (section 1.4 of the note), in which every measurement is the last
    operation on its qudit.

    A RESET discards the qudit and prepares |0>, as in sdim, where it is not a measurement
    record. The qudit continues on a fresh index. A measurement whose qudit is used again without
    a RESET is copied to a fresh qudit by a CNOT and read there (M_X between H_INV and H, as sdim
    applies it). Returns the new circuit and a function that maps faults of the old circuit to
    faults of the new one.
    """
    cur = list(range(circ.n))
    nxt = circ.n
    ops, at, start = [], [], []
    for i, op in enumerate(circ.ops):
        at.append(list(cur))
        start.append(len(ops))
        q = op[1]
        if op[0] == "RESET":
            cur[q] = nxt
            nxt += 1
            ops.append(("I", cur[q]))
        elif op[0] in MEASURE and not circ.terminal(i):
            if op[0] == "M_X":
                ops.append(("H_INV", cur[q]))
            ops += [("CNOT", cur[q], nxt), ("M", nxt)]
            if op[0] == "M_X":
                ops.append(("H", cur[q]))
            nxt += 1
        elif op[0] in CLIFFORD_2:
            ops.append((op[0], cur[q], cur[op[2]]))
        else:
            ops.append((op[0], cur[q]) + tuple(op[2:]))
    at.append(list(cur))
    start.append(len(ops))
    out = Circuit(circ.d, nxt, ops, circ.detectors, circ.name + " normalized")
    return out, lambda faults: [(start[pos], at[pos][q], a, b) for (pos, q, a, b) in faults]


def sort_faults(faults) -> list:
    """Time order. Faults at the same position keep their list order."""
    return sorted(faults, key=lambda f: f[0])


def oracle_law(circ: Circuit, faults=()) -> np.ndarray:
    """
    Exact joint law of the detectors and observables, as an array of shape (d,) * len(detectors).

    The values are absolute outcomes, not shifts from a reference. A measurement is deferred to the
    end. That is exact here because no gate and no fault acts on a qudit after its measurement.
    M reads the Z basis. M_X is H_INV followed by M, as in sdim, so outcome k means X^-1 = w^k.
    """
    circ.check_normal_form()
    d = circ.d
    s = Sim(d, circ.n)
    faults = sort_faults(faults)
    Hd = s.m["H"].conj().T
    k = 0
    for pos in range(len(circ.ops) + 1):
        while k < len(faults) and faults[k][0] == pos:
            _, q, a, b = faults[k]
            s.pauli(q, a, b)
            k += 1
        if pos == len(circ.ops):
            break
        op = circ.ops[pos]
        if op[0] == "M":
            continue
        if op[0] == "M_X":
            s.one(Hd, op[1])
            continue
        s.apply(op)
    assert k == len(faults), "a fault position is out of range"
    meas = [q for (_, q, _) in circ.measured()]
    p = np.abs(s.psi) ** 2
    other = tuple(q for q in range(circ.n) if q not in meas)
    p = p.sum(axis=other) if other else p
    order = sorted(meas)                                                # axes left after the sum
    p = np.transpose(p, [order.index(q) for q in meas])                 # axis r is record r
    nd = len(circ.detectors)
    out = np.zeros((d,) * nd)
    for rec in zip(*np.nonzero(p > 1e-13)):
        val = tuple(sum(c * rec[r] for r, c in det.items()) % d for det in circ.detectors)
        out[val] += p[rec]
    return out


def law_support(p: np.ndarray, tol: float = 1e-9) -> tuple[set, bool]:
    """(support of a law, whether the law is uniform on that support)."""
    pts = [tuple(int(v) for v in idx) for idx in zip(*np.nonzero(p > tol))]
    vals = np.array([p[i] for i in pts])
    flat = bool(abs(vals.sum() - 1) < 1e-7 and np.all(np.abs(vals - 1 / len(pts)) < 1e-7))
    return set(pts), flat


def is_coset(points: set, d: int) -> bool:
    """Whether a set of points of Z_d^n is a coset of a subgroup."""
    pts = [np.array(x) for x in points]
    s0 = pts[0]
    S = {tuple((x - s0) % d) for x in pts}
    return all(tuple((np.array(x) + np.array(y)) % d) in S for x in S for y in S)


def dense_op(d: int, n: int, op: tuple) -> np.ndarray:
    """The d^n by d^n matrix of one gate. Qudit 0 is the most significant digit."""
    if op[0] in CLIFFORD_1 or op[0] in MAGIC:
        mats = [np.eye(d)] * n
        mats[op[1]] = one_qudit_matrix(d, op)
        out = np.eye(1)
        for m in mats:
            out = np.kron(out, m)
        return out
    dim = d ** n
    U = np.zeros((dim, dim), dtype=complex)
    w = np.exp(2j * np.pi / d)
    for idx in itertools.product(range(d), repeat=n):
        k = list(idx)
        a, b = op[1], op[2]
        ph = 1
        if op[0] == "CNOT":
            k[b] = (k[b] + k[a]) % d
        elif op[0] == "CNOT_INV":
            k[b] = (k[b] - k[a]) % d
        elif op[0] == "CZ":
            ph = w ** (k[a] * k[b])
        elif op[0] == "CZ_INV":
            ph = w ** (-k[a] * k[b])
        elif op[0] == "SWAP":
            k[a], k[b] = k[b], k[a]
        else:
            raise ValueError(op[0])
        U[np.ravel_multi_index(k, (d,) * n), np.ravel_multi_index(idx, (d,) * n)] = ph
    return U


def dense_pauli(d: int, n: int, x, z, phase=0, modulus=None) -> np.ndarray:
    """root^phase * tensor_q X^x_q Z^z_q, with root = exp(2 pi i / modulus) (modulus d by default)."""
    m = matrices(d)
    out = np.eye(1)
    for q in range(n):
        out = np.kron(out, np.linalg.matrix_power(m["X"], int(x[q]) % d)
                      @ np.linalg.matrix_power(m["Z"], int(z[q]) % d))
    return np.exp(2j * np.pi * phase / (modulus or d)) * out


def dense_unitary(d: int, n: int, ops, faults=()) -> np.ndarray:
    """Unitary of a measurement-free circuit with forced faults. Later ops multiply on the left."""
    faults = sort_faults(faults)
    U = np.eye(d ** n, dtype=complex)
    k = 0
    for pos in range(len(ops) + 1):
        while k < len(faults) and faults[k][0] == pos:
            _, q, a, b = faults[k]
            x = [0] * n
            z = [0] * n
            x[q], z[q] = a, b
            U = dense_pauli(d, n, x, z) @ U
            k += 1
        if pos < len(ops):
            U = dense_op(d, n, ops[pos]) @ U
    return U


# ----------------------------------------------------------------------------- Paulis with phases
@dataclass(frozen=True)
class Pauli:
    """w^phase * tensor_q X^x_q Z^z_q. The order inside a qudit is X then Z, as in sdim's tableau."""
    d: int
    x: tuple
    z: tuple
    phase: int = 0

    @staticmethod
    def identity(d, n):
        return Pauli(d, (0,) * n, (0,) * n, 0)

    @staticmethod
    def single(d, n, q, a, b, phase=0):
        x = [0] * n
        z = [0] * n
        x[q], z[q] = a % d, b % d
        return Pauli(d, tuple(x), tuple(z), phase % d)

    @property
    def label(self) -> tuple:
        return self.x + self.z

    def __mul__(self, other: "Pauli") -> "Pauli":
        d = self.d
        ph = (self.phase + other.phase + sum(a * b for a, b in zip(self.z, other.x))) % d
        return Pauli(d, tuple((a + b) % d for a, b in zip(self.x, other.x)),
                     tuple((a + b) % d for a, b in zip(self.z, other.z)), ph)

    def power(self, e: int) -> "Pauli":
        out = Pauli.identity(self.d, len(self.x))
        for _ in range(e % self.d):
            out = out * self
        return out

    def dense(self) -> np.ndarray:
        return dense_pauli(self.d, len(self.x), self.x, self.z, self.phase)


def sym(u: Pauli, v: Pauli) -> int:
    """
    The symplectic form [u, v] = z_u . x_v - x_u . z_v mod d.

    W(u) W(v) = w^[u, v] W(v) W(u). A fault with label p shifts the measured value of the Pauli
    with label o by [o, p].
    """
    d = u.d
    return (sum(a * b for a, b in zip(u.z, v.x)) - sum(a * b for a, b in zip(u.x, v.z))) % d


def conjugate(p: Pauli, op: tuple) -> Pauli:
    """U p U^dagger for a Clifford gate U. These are the rules of sdim's prime tableau."""
    d = p.d
    x, z, ph = list(p.x), list(p.z), p.phase
    name = op[0]
    q = op[1]
    if name == "I":
        return p
    if name == "H":                     # X -> Z, Z -> X^-1
        x[q], z[q] = (-z[q]) % d, x[q]
        ph += x[q] * z[q]
    elif name == "H_INV":               # X -> Z^-1, Z -> X
        x[q], z[q] = z[q], (-x[q]) % d
        ph += x[q] * z[q]
    elif name == "P":                   # X -> X Z
        ph += x[q] * (x[q] - 1) // 2
        z[q] = (z[q] + x[q]) % d
    elif name == "P_INV":               # X -> X Z^-1
        ph -= x[q] * (x[q] - 1) // 2
        z[q] = (z[q] - x[q]) % d
    elif name in ("X", "X_INV", "Z", "Z_INV"):
        a, b = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1)}[name]
        ph += b * x[q] - a * z[q]
    elif name == "MUL":                 # X -> X^a, Z -> Z^(1/a)
        a = op[2] % d
        x[q] = x[q] * a % d
        z[q] = z[q] * pow(a, -1, d) % d
    elif name == "CNOT":                # X_c -> X_c X_t, Z_t -> Z_c^-1 Z_t
        t = op[2]
        x[t] = (x[t] + x[q]) % d
        z[q] = (z[q] - z[t]) % d
    elif name == "CNOT_INV":
        t = op[2]
        x[t] = (x[t] - x[q]) % d
        z[q] = (z[q] + z[t]) % d
    elif name == "CZ":                  # X_c -> X_c Z_t, X_t -> Z_c X_t
        t = op[2]
        ph += x[q] * x[t]
        z[t], z[q] = (z[t] + x[q]) % d, (z[q] + x[t]) % d
    elif name == "CZ_INV":
        t = op[2]
        ph -= x[q] * x[t]
        z[t], z[q] = (z[t] - x[q]) % d, (z[q] - x[t]) % d
    elif name == "SWAP":
        t = op[2]
        x[q], x[t] = x[t], x[q]
        z[q], z[t] = z[t], z[q]
    else:
        raise ValueError(f"not a Clifford gate: {name}")
    return Pauli(d, tuple(x), tuple(z), ph % d)


# ----------------------------------------------------------------------------- linear algebra mod d
def rref(rows, d):
    """Reduced row echelon form over F_d. Returns (matrix, pivot columns)."""
    A = np.array(rows, dtype=np.int64).reshape(len(rows), -1) % d
    pivots = []
    r = 0
    for c in range(A.shape[1]):
        if r == A.shape[0]:
            break
        hit = [i for i in range(r, A.shape[0]) if A[i, c]]
        if not hit:
            continue
        A[[r, hit[0]]] = A[[hit[0], r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, d) % d
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % d
        pivots.append(c)
        r += 1
    return A, pivots


def solve(A, y, d):
    """One solution x of x @ A = y over F_d (A has one row per unknown), or None."""
    A = np.array(A, dtype=np.int64).reshape(len(A), -1) % d
    n_unknown, n_eq = A.shape
    aug = np.concatenate([A.T, np.array(y, dtype=np.int64).reshape(n_eq, 1) % d], axis=1)
    R, piv = rref(aug, d)
    if n_unknown in piv:
        return None
    x = np.zeros(n_unknown, dtype=np.int64)
    for i, c in enumerate(piv):
        x[c] = R[i, -1]
    return x


def span_points(gens, d, n) -> set:
    """All points of the span of `gens` in Z_d^n."""
    R, piv = rref(gens, d) if len(gens) else (np.zeros((0, n), dtype=np.int64), [])
    basis = [R[i] for i in range(len(piv))]
    pts = set()
    for coef in itertools.product(range(d), repeat=len(basis)):
        v = np.zeros(n, dtype=np.int64)
        for c, b in zip(coef, basis):
            v = (v + c * b) % d
        pts.add(tuple(int(t) for t in v))
    return pts


# ----------------------------------------------------------------------------- analysis (sections 2 to 6)
@dataclass
class Analysis:
    circ: Circuit
    axes: list = field(default_factory=list)        # Q_g as Pauli (label v_g, phase c_g)
    axis_pos: list = field(default_factory=list)    # op index of gate g
    axis_sign: list = field(default_factory=list)   # sigma_g: +1 for T, -1 for T_INV
    stab: list = field(default_factory=list)        # generators of the stabilizer group of C|0>
    det: list = field(default_factory=list)         # O_j as Pauli, phase 0
    img: np.ndarray = None                          # img[g, j] = [o_j, v_g]
    commuting: bool = True
    clash: tuple = None                             # first pair of axes that do not commute
    pivots: list = field(default_factory=list)      # gauge pivot axes, r of them
    kappa: np.ndarray = None                        # kappa[g] in Z_d^r
    b: np.ndarray = None                            # b[g] in Z_d
    hidden_pivots: list = field(default_factory=list)
    sigma_h: np.ndarray = None                      # sigma_h[g] in Z_d^m

    @property
    def d(self):
        return self.circ.d

    @property
    def N(self):
        return len(self.axes)

    @property
    def r(self):
        return len(self.pivots)

    @property
    def m(self):
        return len(self.hidden_pivots)


def push_to_end(circ: Circuit, p: Pauli, pos: int) -> Pauli:
    """Conjugates p by the Clifford gates ops[pos:]. T gates and measurements are skipped."""
    for op in circ.ops[pos:]:
        if op[0] in MAGIC or op[0] in MEASURE:
            continue
        p = conjugate(p, op)
    return p


def stabilizer_phase(an: Analysis, p: Pauli):
    """
    For a Pauli p whose label is in the stabilizer label space, the beta with p = w^beta * s for
    s in the stabilizer group of C|0>. None when the label is not in that space.
    """
    d = an.d
    coef = solve([s.label for s in an.stab], p.label, d)
    if coef is None:
        return None
    s = Pauli.identity(d, an.circ.n)
    for c, g in zip(coef, an.stab):
        s = s * g.power(int(c))
    assert s.label == p.label
    return (p.phase - s.phase) % d


def axis_product(an: Analysis, e) -> Pauli:
    """prod_g Q_g^e_g. The Q_g commute, so the order does not matter."""
    out = Pauli.identity(an.d, an.circ.n)
    for g, c in enumerate(e):
        out = out * an.axes[g].power(int(c))
    return out


def analyze(circ: Circuit) -> Analysis:
    """Sections 2, 4 and 5 of the note: axes, detector Paulis, gauge and hidden qudits, b."""
    circ.check_normal_form()
    d, n = circ.d, circ.n
    an = Analysis(circ)
    # Axes: Z of each T gate pushed through the later Clifford gates.
    for i, op in enumerate(circ.ops):
        if op[0] in MAGIC:
            an.axes.append(push_to_end(circ, Pauli.single(d, n, op[1], 0, 1), i + 1))
            an.axis_pos.append(i)
            an.axis_sign.append(1 if op[0] == "T" else -1)
    # Stabilizers of C|0...0>.
    an.stab = [push_to_end(circ, Pauli.single(d, n, q, 0, 1), 0) for q in range(n)]
    # Detector Paulis: M measures Z, M_X measures X^-1. Each record has its own qudit.
    recs = [Pauli.single(d, n, q, 0, 1) if basis == "M" else Pauli.single(d, n, q, -1, 0)
            for (_, q, basis) in circ.measured()]
    for det in circ.detectors:
        o = Pauli.identity(d, n)
        for r, c in det.items():
            o = o * recs[r].power(c)
        assert o.phase == 0
        an.det.append(o)
    N = an.N
    an.img = np.array([[sym(o, v) for o in an.det] for v in an.axes], dtype=np.int64).reshape(N, len(an.det))
    for g in range(N):
        for h in range(g):
            if sym(an.axes[g], an.axes[h]) and an.commuting:
                an.commuting, an.clash = False, (h, g)
    if not an.commuting:
        return an
    # Gauge qudits: the pivot axes of the syndrome rows ([v_g, stab_k])_k, in time order.
    syn = np.array([[sym(v, s) for s in an.stab] for v in an.axes], dtype=np.int64).reshape(N, n)
    kappa = []
    basis_rows = []
    for g in range(N):
        coef = solve(basis_rows, syn[g], d) if basis_rows else (np.zeros(0, dtype=np.int64) if not syn[g].any() else None)
        if coef is None:
            an.pivots.append(g)
            basis_rows.append(syn[g])
            coef = np.zeros(len(basis_rows), dtype=np.int64)
            coef[-1] = 1
        kappa.append(coef)
    r = len(an.pivots)
    an.kappa = np.zeros((N, r), dtype=np.int64)
    for g, coef in enumerate(kappa):
        an.kappa[g, :len(coef)] = coef
    # b and the hidden qudits, from the relation of each non-pivot axis.
    an.b = np.zeros(N, dtype=np.int64)
    w_rows, sig = [], []
    for g in range(N):
        if g in an.pivots:
            sig.append(np.zeros(0, dtype=np.int64))
            continue
        e = np.zeros(N, dtype=np.int64)
        e[g] = 1
        for t, piv in enumerate(an.pivots):
            e[piv] = (e[piv] - an.kappa[g, t]) % d
        rel = axis_product(an, e)                       # label in the stabilizer label space
        beta = stabilizer_phase(an, rel)
        assert beta is not None
        an.b[g] = beta
        coef = solve(w_rows, rel.label, d) if w_rows else (np.zeros(0, dtype=np.int64) if not any(rel.label) else None)
        if coef is None:
            an.hidden_pivots.append(g)
            w_rows.append(rel.label)
            coef = np.zeros(len(w_rows), dtype=np.int64)
            coef[-1] = 1
        sig.append(coef)
    an.sigma_h = np.zeros((N, an.m), dtype=np.int64)
    for g, coef in enumerate(sig):
        an.sigma_h[g, :len(coef)] = coef
    return an


# ----------------------------------------------------------------------------- faults (section 3)
@dataclass
class FaultData:
    p: Pauli              # the fault pushed to the end through the Clifford gates
    f: np.ndarray         # linear response, f_j = [o_j, p]
    tau: np.ndarray       # tau_g = [v_g, p], the shift of axis g
    E: np.ndarray         # E_g = lambda sigma_g tau_g for the gates after the fault, else 0


def unit_fault_table(an: Analysis) -> dict:
    """(f, tau) of the unit faults X and Z at every site: table[(pos, q)] = ((f_X, tau_X), (f_Z, tau_Z))."""
    d, n = an.d, an.circ.n
    table = {}
    for (pos, q) in an.circ.fault_sites():
        rows = []
        for (a, b) in ((1, 0), (0, 1)):
            p = push_to_end(an.circ, Pauli.single(d, n, q, a, b), pos)
            rows.append((np.array([sym(o, p) for o in an.det], dtype=np.int64),
                         np.array([sym(v, p) for v in an.axes], dtype=np.int64)))
        table[(pos, q)] = tuple(rows)
    return table


def fault_data(an: Analysis, fault, table=None) -> FaultData:
    """
    The mechanism data of the fault X^a Z^b at (pos, q).

    f and tau are linear in (a, b): they are a f_X + b f_Z and a tau_X + b tau_Z from the unit
    fault table. E is lambda sigma_g tau_g on the gates that come after the fault.
    """
    d, n = an.d, an.circ.n
    pos, q, a, b = fault
    p = push_to_end(an.circ, Pauli.single(d, n, q, a, b), pos)
    if table is None:
        f = np.array([sym(o, p) for o in an.det], dtype=np.int64)
        tau = np.array([sym(v, p) for v in an.axes], dtype=np.int64)
    else:
        (fx, tx), (fz, tz) = table[(pos, q)]
        f = (a * fx + b * fz) % d
        tau = (a * tx + b * tz) % d
    E = np.array([lam(d) * an.axis_sign[g] * tau[g] % d if an.axis_pos[g] >= pos else 0
                  for g in range(an.N)], dtype=np.int64)
    return FaultData(p, f, tau, E)


def composite(an: Analysis, faults, table=None):
    """
    Section 4: the composite of an ordered fault set.

    Returns (F, eta, M, P): the sum F of the linear responses, the exponent vector
    eta_g = sum_i E_ig, the Pauli correction M_g = sum_i E_ig (sum_{i' < i} tau_i'g + tau_ig / 2),
    and the label of the Pauli part, sum_i p_i + sum_g M_g v_g (as a Pauli with an arbitrary phase).
    """
    d = an.d
    inv2 = pow(2, -1, d)
    F = np.zeros(len(an.det), dtype=np.int64)
    eta = np.zeros(an.N, dtype=np.int64)
    M = np.zeros(an.N, dtype=np.int64)
    before = np.zeros(an.N, dtype=np.int64)             # sum of tau over the earlier faults
    P = Pauli.identity(d, an.circ.n)
    for fault in sort_faults(faults):
        fd = fault_data(an, fault, table)
        F = (F + fd.f) % d
        eta = (eta + fd.E) % d
        M = (M + fd.E * (before + inv2 * fd.tau)) % d
        before = (before + fd.tau) % d
        P = fd.p * P
    P = P * axis_product(an, M)
    return F, eta, M, P


def predicted_law(an: Analysis, faults, table=None):
    """
    Section 6: the law of a composite, as (offset, coin generators).

    The outcome shift is uniform on offset + span(coins) with
        offset = F + sum_g (M_g + eta_g b_g) img_g,
        coins  = the rows of sum_g kappa_g^T (eta_g img_g), one row per gauge qudit.
    """
    d = an.d
    F, eta, M, _ = composite(an, faults, table)
    offset = (F + ((M + eta * an.b) % d) @ an.img) % d
    coins = (an.kappa.T @ ((eta[:, None] * an.img) % d)) % d            # r rows
    return offset, coins


def predicted_points(an: Analysis, faults, reference, table=None) -> set:
    """The support of the predicted law, as absolute outcomes: reference + offset + coin space."""
    d = an.d
    offset, coins = predicted_law(an, faults, table)
    base = (np.array(reference, dtype=np.int64) + offset) % d
    return {tuple(int(t) for t in (base + np.array(c)) % d) for c in span_points(list(coins), d, len(an.det))}


def is_plain_shift(an: Analysis, faults) -> bool:
    """Whether the composite has no coin: sum_g kappa_g^T eta_g img_g = 0."""
    _, coins = predicted_law(an, faults)
    return not coins.any()


# ----------------------------------------------------------------------------- determinism (section 7)
def determinism(an: Analysis, j: int):
    """
    The determinism test of the note for detector or observable j, on the real circuit.

    Returns (deterministic, value, reason). `value` is the noiseless outcome when deterministic.
    `reason` is "no stabilizer" when no product of axes completes O_j to a stabilizer of C|0>
    (the outcome is then uniform on Z_d), "phase" when the phase polynomial is not constant.
    """
    d, N = an.d, an.N
    inv2 = pow(2, -1, d)
    L = lam(d)
    o = an.det[j]
    s = (-an.img[:, j]) % d                                              # s_g = [v_g, o_j]
    syn = np.array([[sym(v, st) for st in an.stab] for v in an.axes], dtype=np.int64).reshape(N, len(an.stab))
    rhs = np.array([(-sym(o, st)) % d for st in an.stab], dtype=np.int64)
    if N:
        e0 = solve(syn, rhs, d)
    else:
        e0 = np.zeros(0, dtype=np.int64) if not rhs.any() else None
    if e0 is None:
        return False, None, "no stabilizer"
    c0 = stabilizer_phase(an, o * axis_product(an, e0))
    assert c0 is not None
    sg = np.array(an.axis_sign, dtype=np.int64)
    quad = np.zeros((an.r, an.r), dtype=np.int64)
    lin = np.zeros(an.r, dtype=np.int64)
    const = c0
    for g in range(N):
        k = an.kappa[g]
        quad = (quad - sg[g] * L * inv2 * s[g] * np.outer(k, k)) % d
        lin = (lin + (-e0[g] - sg[g] * L * s[g] * an.b[g] - sg[g] * L * inv2 * s[g] ** 2) * k) % d
        const = (const - e0[g] * an.b[g] - sg[g] * L * inv2 * (s[g] * an.b[g] ** 2 + s[g] ** 2 * an.b[g])) % d
    if quad.any() or lin.any():
        return False, None, "phase"
    if d == 3:
        n9 = sum(int(sg[g]) * (int(s[g]) ** 3 % 9) for g in range(N)) % 9
        assert n9 % 3 == 0, "the Z_9 part of a deterministic outcome must be a multiple of 3"
        const = (const - n9 // 3) % d
    else:
        inv6 = pow(6, -1, d)
        const = (const - sum(int(sg[g]) * int(s[g]) ** 3 for g in range(N)) * inv6) % d
    return True, int(const), "deterministic"


def accepted(an: Analysis) -> tuple[bool, str]:
    """The class of Theorem 1: commuting axes and every detector and observable deterministic."""
    if not an.commuting:
        return False, f"axes {an.clash[0]} and {an.clash[1]} do not commute"
    for j in range(len(an.det)):
        ok, _, reason = determinism(an, j)
        if not ok:
            return False, f"detector {j} is not deterministic ({reason})"
    return True, "accepted"


def reference_outcome(an: Analysis) -> tuple:
    """The noiseless outcome of every detector and observable, from the determinism test."""
    return tuple(determinism(an, j)[1] for j in range(len(an.det)))


# ----------------------------------------------------------------------------- the operator model (section 5)
def solve_chi(an: Analysis, tau) -> np.ndarray:
    """An X string chi on the gauge and hidden qudits with (kappa_g | sigma_g) . chi = tau_g for all g."""
    d = an.d
    chi = np.zeros(an.r + an.m, dtype=np.int64)
    for t, g in enumerate(an.pivots):
        chi[t] = tau[g]
    for t, g in enumerate(an.hidden_pivots):
        chi[an.r + t] = (tau[g] - an.kappa[g] @ chi[:an.r] - an.sigma_h[g, :t] @ chi[an.r:an.r + t]) % d
    full = (an.kappa @ chi[:an.r] + an.sigma_h @ chi[an.r:]) % d
    assert np.array_equal(full, np.array(tau) % d), "tau is not in the image of (kappa | sigma)"
    return chi


def model_law(an: Analysis, faults) -> np.ndarray:
    """
    Law of the extended detector error model, by a dense simulation of the model itself.

    The model has n readout and r gauge qudits in |+> and m hidden qudits in |0>. Axis g is
    w^b_g Z[img_g | kappa_g | sigma_g]. A fault acts as
        X[chi] Z[f] prod_g Zhat_g^(E_g tau_g / 2) S_Zhat_g(E_g),
    the quadratic phase gates first. Then X^-1 is measured on every readout qudit. The result is
    the law of the outcome shifts, an array of shape (d,) * n.
    """
    d = an.d
    n, r, m = len(an.det), an.r, an.m
    tot = n + r + m
    inv2 = pow(2, -1, d)
    w = np.exp(2j * np.pi / d)
    grids = np.meshgrid(*[np.arange(d)] * tot, indexing="ij") if tot else []
    psi = np.ones((d,) * tot, dtype=complex) / np.sqrt(d ** (n + r))
    for t in range(m):                                                   # hidden qudits in |0>
        psi = psi * (grids[n + r + t] == 0)
    rows = np.concatenate([an.img, an.kappa, an.sigma_h], axis=1) if an.N else np.zeros((0, tot), dtype=np.int64)
    value = [(an.b[g] + sum(int(rows[g, c]) * grids[c] for c in range(tot))) % d for g in range(an.N)]
    for fault in sort_faults(faults):
        fd = fault_data(an, fault)
        ph = np.zeros((d,) * tot, dtype=np.int64)
        for g in range(an.N):
            if fd.E[g]:
                ph = ph + fd.E[g] * inv2 * value[g] ** 2 + fd.E[g] * fd.tau[g] * inv2 * value[g]
        for jj in range(n):
            ph = ph + fd.f[jj] * grids[jj]
        psi = psi * w ** (ph % d)
        chi = solve_chi(an, fd.tau)
        for t in range(r + m):
            psi = np.roll(psi, int(chi[t]), axis=n + t)
    Hd = matrices(d)["H"].conj().T
    for jj in range(n):
        psi = np.moveaxis(np.tensordot(Hd, psi, axes=([1], [jj])), 0, jj)
    p = np.abs(psi) ** 2
    return p.sum(axis=tuple(range(n, tot))) if tot > n else p


# ----------------------------------------------------------------------------- dense forms of the formulas
def spectral_function(Q: np.ndarray, d: int, values) -> np.ndarray:
    """sum_j values[j] Pi_j for a Pauli matrix Q with Q^d = 1, Pi_j the projector on Q = w^j."""
    w = np.exp(2j * np.pi / d)
    powers = [np.linalg.matrix_power(Q, k) for k in range(d)]
    out = np.zeros_like(Q, dtype=complex)
    for j in range(d):
        proj = sum(w ** (-j * k) * powers[k] for k in range(d)) / d
        out = out + values[j] * proj
    return out


def dense_quadratic(Q: np.ndarray, d: int, e: int) -> np.ndarray:
    """The quadratic phase gate S_Q(e) = sum_j w^(e j^2 / 2) Pi_j."""
    w = np.exp(2j * np.pi / d)
    inv2 = pow(2, -1, d)
    return spectral_function(Q, d, [w ** (e * inv2 * j * j % d) for j in range(d)])


def dense_t_about(Q: np.ndarray, d: int, sign: int) -> np.ndarray:
    """T_Q^sign = sum_j t(j)^sign Pi_j, the T gate about the axis Q."""
    e, modulus = t_phase_exponents(d)
    return spectral_function(Q, d, [np.exp(sign * 2j * np.pi * e[j] / modulus) for j in range(d)])


def dense_error_formula(an: Analysis, faults) -> np.ndarray:
    """W(P) prod_g S_Q_g(eta_g) for the composite of `faults`, as a matrix (phase arbitrary)."""
    d = an.d
    _, eta, _, P = composite(an, faults)
    out = P.dense()
    for g in range(an.N):
        if eta[g]:
            out = out @ dense_quadratic(an.axes[g].dense(), d, int(eta[g]))
    return out


def fault_phase(an: Analysis, fd: FaultData) -> complex:
    """
    The scalar that a fault collects from the T gates it crosses: prod_g t(tau_g)^sigma_g over the
    gates after the fault. It is w^(sigma_g tau_g^3 / 6) per gate for d >= 5 and
    xi^(sigma_g tau_g^3) per gate at d = 3, a ninth root of unity.
    """
    e, modulus = t_phase_exponents(an.d)
    total = sum(an.axis_sign[g] * e[int(fd.tau[g])] for g in range(an.N) if fd.E[g])
    return np.exp(2j * np.pi * total / modulus)


def dense_single_fault_formula(an: Analysis, fault) -> np.ndarray:
    """
    Section 3 for one fault, with its exact scalar:
        phase * W(p) * prod_g Q_g^(E_g tau_g / 2) S_Q_g(E_g).
    """
    d = an.d
    inv2 = pow(2, -1, d)
    fd = fault_data(an, fault)
    out = fault_phase(an, fd) * fd.p.dense()
    for g in range(an.N):
        if fd.E[g]:
            Q = an.axes[g].dense()
            out = out @ np.linalg.matrix_power(Q, int(fd.E[g] * fd.tau[g] * inv2 % d)) @ dense_quadratic(Q, d, int(fd.E[g]))
    return out


def equal_up_to_phase(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> bool:
    i = np.unravel_index(np.argmax(np.abs(B)), B.shape)
    if abs(B[i]) < tol:
        return False
    ph = A[i] / B[i]
    return bool(abs(abs(ph) - 1) < tol and np.allclose(A, ph * B, atol=tol))
