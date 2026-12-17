"""
Reference code for section 19 of sdim/tableau/MAGIC.md: T gates at q = 2. Test support, not part
of the sdim package.

The module holds two independent things.

1. A dense oracle for qubit circuits with T gates (`dense_law`), written out with its own gate
   matrices. It applies the gates to a statevector, branches at every measurement and RESET, and
   returns the exact joint law of the detectors and observables, with Pauli faults forced at chosen
   places. It knows nothing about axes or Paulis being pushed anywhere.

2. Plain sparse reference code for every formula of section 19: the backward sweep over labels
   lifted to Z_4 with phases in units of i, the gauge rows, the signs b of the axes, the Clifford
   values c' of the detectors, the determinism test, the noiseless values, the composite of a fault
   set and its law, with the per-shot solve of the offset. Everything is exact integer arithmetic
   mod 2, mod 4 or mod 8. No stabilizer tableau, no matrix.

Circuits are `Circuit` objects of tests/_magic_reference.py at d = 2, with the ops of that module
plus `("T_POW", q, w)`, the gate T^w = diag(1, exp(i pi w / 4)) for a weight w mod 8. `T` has
weight 1 and `T_INV` weight -1 = 7. A fault is `(pos, q, a, b)`: X^a Z^b on qubit q just before
ops[pos].
"""
from __future__ import annotations

import cmath
from bisect import bisect_left
import itertools
from dataclasses import dataclass, field

import numpy as np

from ._magic_reference import Circuit

ZETA = cmath.exp(1j * cmath.pi / 4)
MAGIC = ("T", "T_INV", "T_POW")


def weight(op: tuple) -> int:
    """The weight w mod 8 of a T gate: T^w = diag(1, zeta^w)."""
    if op[0] == "T":
        return 1
    if op[0] == "T_INV":
        return 7
    return op[2] % 8


# ----------------------------------------------------------------------------- dense oracle
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_ONE = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
    "H": _H,
    "P": np.diag([1, 1j]),
    "P_INV": np.diag([1, -1j]),
}
_ONE["X_INV"], _ONE["Z_INV"], _ONE["H_INV"] = _ONE["X"], _ONE["Z"], _ONE["H"]


def gate_matrix(op: tuple) -> np.ndarray:
    """The 2 x 2 matrix of a one-qubit gate, T gates included."""
    if op[0] in MAGIC:
        return np.diag([1, ZETA ** weight(op)])
    if op[0] == "MUL":
        return _ONE["I"]
    return _ONE[op[0]]


def pauli(a: int, b: int) -> np.ndarray:
    """X^a Z^b (Z acts first)."""
    return np.linalg.matrix_power(_ONE["X"], a % 2) @ np.linalg.matrix_power(_ONE["Z"], b % 2)


def _apply1(psi: np.ndarray, u: np.ndarray, q: int) -> np.ndarray:
    return np.moveaxis(np.tensordot(u, psi, axes=([1], [q])), 0, q)


def _apply2(psi: np.ndarray, name: str, a: int, b: int) -> np.ndarray:
    psi = psi.copy()
    if name in ("CNOT", "CNOT_INV"):
        idx = [slice(None)] * psi.ndim
        idx[a] = 1
        sub = psi[tuple(idx)]
        t = b if b < a else b - 1
        psi[tuple(idx)] = np.flip(sub, axis=t)
    elif name in ("CZ", "CZ_INV"):
        idx = [slice(None)] * psi.ndim
        idx[a] = 1
        idx[b] = 1
        psi[tuple(idx)] *= -1
    elif name == "SWAP":
        psi = np.swapaxes(psi, a, b).copy()
    else:
        raise ValueError(name)
    return psi


def _project(psi: np.ndarray, q: int, k: int) -> np.ndarray:
    out = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[q] = 1 - k
    out[tuple(idx)] = 0
    return out


def dense_law(circ: Circuit, faults=(), tol: float = 1e-12) -> dict:
    """
    The exact joint law of the detectors and observables of a qubit circuit, as {outcome: probability}
    with absolute outcomes (tuples of bits). Faults are applied in time order, and faults at one
    position in list order.
    """
    n = circ.n
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1
    branches = [(psi, ())]
    by_pos = {}
    for f in faults:
        by_pos.setdefault(f[0], []).append(f)
    for pos in range(len(circ.ops) + 1):
        for (_, q, a, b) in by_pos.get(pos, ()):
            u = pauli(a, b)
            branches = [(_apply1(p, u, q), r) for p, r in branches]
        if pos == len(circ.ops):
            break
        op = circ.ops[pos]
        name = op[0]
        new = []
        for p, r in branches:
            if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
                new.append((_apply2(p, name, op[1], op[2]), r))
            elif name in ("M", "M_X", "RESET"):
                q = op[1]
                if name == "M_X":
                    p = _apply1(p, _H, q)
                for k in (0, 1):
                    pk = _project(p, q, k)
                    if np.vdot(pk, pk).real < tol:
                        continue
                    if name == "RESET":
                        if k:
                            pk = _apply1(pk, _ONE["X"], q)
                        new.append((pk, r))
                    else:
                        if name == "M_X":
                            pk = _apply1(pk, _H, q)
                        new.append((pk, r + (k,)))
            else:
                new.append((_apply1(p, gate_matrix(op), op[1]), r))
        branches = new
    law = {}
    for p, r in branches:
        prob = np.vdot(p, p).real
        if prob < tol:
            continue
        out = tuple(sum(c * r[i] for i, c in det.items()) % 2 for det in circ.detectors)
        law[out] = law.get(out, 0.0) + prob
    return law


def law_shifts(law: dict, reference: tuple) -> dict:
    """A law of absolute outcomes as a law of shifts from `reference`."""
    return {tuple((a - b) % 2 for a, b in zip(k, reference)): v for k, v in law.items()}


def coset_of(law: dict, tol: float = 1e-9):
    """(offset, sorted RREF basis) if the law is uniform on a coset of F_2^n, else None."""
    pts = [k for k, v in law.items() if v > tol]
    if not pts:
        return None
    p0 = pts[0]
    vecs = [tuple((a - b) % 2 for a, b in zip(p, p0)) for p in pts]
    basis = rref_bits([set(i for i, v in enumerate(vec) if v) for vec in vecs])
    if 2 ** len(basis) != len(pts):
        return None
    if any(abs(law[p] - 1 / len(pts)) > 1e-7 for p in pts):
        return None
    off = set(i for i, v in enumerate(p0) if v)
    off = reduce_bits(off, basis)
    return frozenset(off), tuple(frozenset(b) for b in basis)


# ----------------------------------------------------------------------------- F_2 linear algebra on sets
def rref_bits(rows) -> list:
    """Reduced row echelon basis of rows given as sets of indices, sorted by pivot (the least index)."""
    basis = {}
    for row in rows:
        row = set(row)
        for piv in sorted(basis):
            if piv in row:
                row ^= basis[piv]
        if not row:
            continue
        piv = min(row)
        for p2 in list(basis):
            if piv in basis[p2]:
                basis[p2] ^= row
        basis[piv] = row
    return [basis[p] for p in sorted(basis)]


def reduce_bits(vec: set, basis: list) -> set:
    vec = set(vec)
    for row in basis:
        if min(row) in vec:
            vec ^= row
    return vec


def nullspace_combos(rows: list) -> list:
    """
    A basis of the combinations s (sets of row indices) with XOR_{i in s} rows[i] = 0, from an
    elimination that tracks the combinations.
    """
    basis = {}                                        # pivot -> (row, combo)
    out = []
    for i, row in enumerate(rows):
        row, combo = set(row), {i}
        for piv in sorted(basis):
            if piv in row:
                row ^= basis[piv][0]
                combo ^= basis[piv][1]
        if not row:
            out.append(combo)
            continue
        piv = min(row)
        for p2 in list(basis):
            if piv in basis[p2][0]:
                basis[p2] = (basis[p2][0] ^ row, basis[p2][1] ^ combo)
        basis[piv] = (row, combo)
    return out


# ----------------------------------------------------------------------------- Paulis over Z_4
class Pauli4:
    """
    i^c * W(x, z) with W(x, z) = i^(x.z) X^x Z^z and labels lifted to Z_4 (section 19.2 of the note).

    W(u) W(v) = i^[u, v] W(u + v) exactly with the integer symplectic form [u, v] = z_u.x_v - x_u.z_v,
    and W(u + 4 w) = W(u). Every W(u) is Hermitian.
    """
    __slots__ = ("c", "xz")

    def __init__(self, c=0, xz=None):
        self.c = c % 4
        self.xz = dict(xz or {})

    def get(self, q):
        return self.xz.get(q, (0, 0))

    def put(self, q, x, z):
        x, z = x % 4, z % 4
        if x or z:
            self.xz[q] = (x, z)
        else:
            self.xz.pop(q, None)

    def conjugate_back(self, op):
        """self <- U^dagger self U for a Clifford gate U, with the lifted rules of section 19.2."""
        name, q = op[0], op[1]
        if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            t = op[2]
            if q not in self.xz and t not in self.xz:
                return
            (xc, zc), (xt, zt) = self.get(q), self.get(t)
            if name in ("CNOT", "CNOT_INV"):
                xt, zc = xt - xc, zc + zt
            elif name in ("CZ", "CZ_INV"):
                zt, zc = zt - xc, zc - xt
            else:
                xc, zc, xt, zt = xt, zt, xc, zc
            self.put(q, xc, zc)
            self.put(t, xt, zt)
            return
        if q not in self.xz or name in ("I", "MUL"):
            return
        x, z = self.xz[q]
        if name in ("H", "H_INV"):
            x, z = z, -x
        elif name == "P":
            z = z - x
        elif name == "P_INV":
            z = z + x
        elif name in ("X", "X_INV"):
            self.c = (self.c + 2 * z) % 4
        elif name in ("Z", "Z_INV"):
            self.c = (self.c + 2 * x) % 4
        else:
            raise ValueError(f"not a Clifford gate: {name}")
        self.put(q, x, z)


def dense_pauli4(n: int, p: Pauli4) -> np.ndarray:
    """The 2^n x 2^n matrix of i^c W(x, z), for checks of the lifted rules."""
    out = np.eye(1, dtype=complex)
    ph = p.c
    for q in range(n):
        x, z = p.get(q)
        ph += x * z
        out = np.kron(out, pauli(x, z))
    return (1j) ** (ph % 4) * out


# ----------------------------------------------------------------------------- the sweep
@dataclass
class QubitAnalysis:
    n_det: int
    axis_pos: list = field(default_factory=list)     # op index of gate g, in circuit order
    axis_qubit: list = field(default_factory=list)
    w: list = field(default_factory=list)            # weight w_g mod 8
    img: list = field(default_factory=list)          # img[g] = set of detectors j with [o_j, v_g] = 1
    kappa: list = field(default_factory=list)        # raw gauge row of axis g: set of gauge events
    zrow: list = field(default_factory=list)         # Z parts of axis g at the preparations
    mu: list = field(default_factory=list)           # mu_g in Z_4: B_g = i^mu X^kappa Z^zrow
    zeta: list = field(default_factory=list)         # raw gauge row of detector j
    mu_det: list = field(default_factory=list)       # mu_j in Z_4
    clashes: list = field(default_factory=list)
    det_at: dict = field(default_factory=dict)       # (pos, q) -> {j: (x, z) lifted}
    axis_at: dict = field(default_factory=dict)      # (pos, q) -> {g: (x, z) lifted}
    b: list = None                                   # signs b_g in F_2 (section 19.4)
    pivot: list = None                               # whether axis g is a pivot of the gauge rows
    cprime: list = None                              # Clifford values c'_j (None: no completion)

    @property
    def N(self):
        return len(self.axis_pos)


def analyze(circ: Circuit) -> QubitAnalysis:
    """
    The backward sweep of section 19.2, then the signs of section 19.4.

    Detector j starts at its records, axis g at its gate as Z on its qubit. Both are conjugated
    backward with the lifted rules. At a record every operator that does not commute with the
    measured Pauli writes a raw gauge entry; a detector that reads the record gains the Z (or X) of
    the record and the phase -c x (or -c z), the phase of the fresh qubit of the normal form. At a
    preparation the operator writes its X part to the gauge row and its Z part to the Z row, adds
    x z to its phase and drops the component.
    """
    assert circ.d == 2
    ops, n = circ.ops, circ.n
    records = [i for i, op in enumerate(ops) if op[0] in ("M", "M_X")]
    rec_of_op = {i: r for r, i in enumerate(records)}
    by_record = {}
    for j, det in enumerate(circ.detectors):
        for r, c in det.items():
            if c % 2:
                by_record.setdefault(r, []).append(j)
    an = QubitAnalysis(len(circ.detectors))
    dets = [Pauli4() for _ in circ.detectors]
    zeta = [set() for _ in circ.detectors]
    axes = {}
    rev = []                                          # per gate (counted from the end): dict of data

    def snapshot(pos):
        for j, o in enumerate(dets):
            for q, comp in o.xz.items():
                an.det_at.setdefault((pos, q), {})[j] = comp
        for g, a in axes.items():
            for q, comp in a.xz.items():
                an.axis_at.setdefault((pos, q), {})[g] = comp

    def initialize(q, event):
        for j, o in enumerate(dets):
            if q in o.xz:
                x, z = o.xz.pop(q)
                if x % 2:
                    zeta[j] ^= {event}
                o.c = (o.c + x * z) % 4
        for g, a in axes.items():
            if q in a.xz:
                x, z = a.xz.pop(q)
                if x % 2:
                    rev[g]["kappa"] ^= {event}
                if z % 2:
                    rev[g]["zrow"] ^= {event}
                a.c = (a.c + x * z) % 4

    snapshot(len(ops))
    for i in range(len(ops) - 1, -1, -1):
        op = ops[i]
        name, q = op[0], op[1]
        if name in MAGIC:
            g = len(rev)
            for h, a in axes.items():
                if a.get(q)[0] % 2:
                    an.clashes.append((g, h))
            img = {j for j, o in enumerate(dets) if o.get(q)[0] % 2}
            rev.append({"pos": i, "q": q, "w": weight(op), "img": img, "kappa": set(), "zrow": set()})
            axes[g] = Pauli4(0, {q: (0, 1)})
        elif name == "RESET":
            initialize(q, ("reset", i))
        elif name in ("M", "M_X"):
            event = ("record", i)
            k = 0 if name == "M" else 1
            for j, o in enumerate(dets):
                if o.get(q)[k] % 2:
                    zeta[j] ^= {event}
            for g, a in axes.items():
                if a.get(q)[k] % 2:
                    rev[g]["kappa"] ^= {event}
            for j in by_record.get(rec_of_op[i], ()):
                o = dets[j]
                x, z = o.get(q)
                if name == "M":
                    o.c = (o.c - x) % 4
                    o.put(q, x, z + 1)
                else:
                    o.c = (o.c - z) % 4
                    o.put(q, x - 1, z)
        else:
            for o in dets:
                o.conjugate_back(op)
            for a in axes.values():
                a.conjugate_back(op)
        snapshot(i)
    for q in range(n):
        initialize(q, ("start", q))
    N = len(rev)
    flip = lambda g: N - 1 - g
    for g in range(N - 1, -1, -1):
        r = rev[g]
        an.axis_pos.append(r["pos"])
        an.axis_qubit.append(r["q"])
        an.w.append(r["w"])
        an.img.append(r["img"])
        an.kappa.append(r["kappa"])
        an.zrow.append(r["zrow"])
        an.mu.append(axes[g].c)
    an.zeta = zeta
    an.mu_det = [o.c for o in dets]
    an.clashes = sorted((flip(g), flip(h)) for g, h in an.clashes)
    an.axis_at = {site: {flip(g): comp for g, comp in row.items()} for site, row in an.axis_at.items()}
    if not an.clashes:
        signs(an)
    return an


# ----------------------------------------------------------------------------- signs (section 19.4)
def product_phase(steps) -> int:
    """
    The phase of B_m ... B_1 |0> for operators B_t = i^mu_t X^kappa_t Z^z_t applied in the order of
    `steps` = [(mu, kappa, zrow)], as a residue mod 4, when the product maps |0> to itself (the X
    parts add up to 0). B_t |y> = i^mu_t (-1)^(z_t . y) |y + kappa_t>.
    """
    phase, y = 0, set()
    for mu, kappa, zrow in steps:
        phase += mu + 2 * len(zrow & y)
        y ^= kappa
    assert not y
    return phase % 4


def sign_of_axes(an: QubitAnalysis, B) -> int:
    """sigma(B): the sign of the stabilizer prod_{g in B} Q_g of the skeleton state (kappa_B = 0)."""
    ph = product_phase([(an.mu[g], an.kappa[g], an.zrow[g]) for g in sorted(B)])
    assert ph % 2 == 0
    return ph // 2


def signs(an: QubitAnalysis) -> None:
    """
    b_g = 0 on the pivots of the gauge rows (in circuit order) and sigma({g} + P_g) on the others,
    where kappa_g = sum of kappa over the pivots P_g. Then c'_j for every detector whose gauge row is
    in the span of the axes' rows.
    """
    basis = {}                                        # pivot event -> (row, combo of axes)
    an.b, an.pivot = [], []
    order = sorted(set().union(*an.kappa, *an.zeta), key=repr) if (an.kappa or an.zeta) else []
    rank = {e: i for i, e in enumerate(order)}

    def reduce(row):
        row, combo = set(row), set()
        while row:
            piv = min(row, key=rank.get)
            if piv not in basis:
                return row, combo
            row ^= basis[piv][0]
            combo ^= basis[piv][1]
        return row, combo

    for g in range(an.N):
        row, combo = reduce(an.kappa[g])
        if row:
            basis[min(row, key=rank.get)] = (row, combo | {g})
            an.b.append(0)
            an.pivot.append(True)
        else:
            an.b.append(sign_of_axes(an, combo | {g}))
            an.pivot.append(False)
    an.cprime = []
    for j in range(an.n_det):
        row, combo = reduce(an.zeta[j])
        if row:
            an.cprime.append(None)
            continue
        an.cprime.append(clifford_value(an, j, combo))


def clifford_value(an: QubitAnalysis, j: int, E0) -> int:
    """
    c'_j = t_0 + 2 b_(E0) mod 4 for a set E0 of axes with kappa_E0 = zeta_j, where O_j Q^E0 = i^t_0
    times a stabilizer of the skeleton state. O_j can anticommute with Q^E0, so t_0 is a residue
    mod 4 and so is c'_j.
    """
    steps = [(an.mu_det[j], an.zeta[j], set())] + [(an.mu[g], an.kappa[g], an.zrow[g]) for g in sorted(E0)]
    ph = product_phase(steps)                         # Q^E0 O_j = i^ph times a stabilizer
    eps = sum(1 for g in E0 if j in an.img[g])        # O_j Q^E0 = (-1)^eps Q^E0 O_j
    return (ph + 2 * eps + 2 * sum(an.b[g] for g in E0)) % 4


# ----------------------------------------------------------------------------- determinism (section 19.6)
def determinism(an: QubitAnalysis, j: int):
    """
    (deterministic, noiseless value) of detector j. With A_j the axes it does not commute with,
    A_odd those of odd weight and A_2 those of weight 2 mod 4:

        (D1)  sum_{g in A_odd} kappa_g kappa_g^T = 0 over F_2,
        (D2)  zeta_j = sum_{A_2} kappa_g + sum_{A_odd} b_g kappa_g + (sum_{A_odd} w_g kappa_g) / 2,

    where the last sum is taken over the integers and is even by (D1). The value is
    r_j = (2 c'_j + sum_{A_j} w_g (2 b_g - 1)) / 4 mod 2, the sum taken mod 8.
    """
    A = [g for g in range(an.N) if j in an.img[g]]
    odd = [g for g in A if an.w[g] % 2]
    two = [g for g in A if an.w[g] % 4 == 2]
    quad = {}
    for g in odd:
        items = sorted(an.kappa[g], key=repr)
        for a, k1 in enumerate(items):
            for k2 in items[a:]:
                quad[(k1, k2)] = quad.get((k1, k2), 0) ^ 1
    if any(quad.values()):
        return False, None
    lin = set()
    for g in two:
        lin ^= an.kappa[g]
    for g in odd:
        if an.b[g]:
            lin ^= an.kappa[g]
    half = {}
    for g in odd:
        wg = an.w[g] % 4                              # 1 or 3; only w mod 4 enters
        wg = wg if wg == 1 else -1
        for k in an.kappa[g]:
            half[k] = half.get(k, 0) + wg
    for k, v in half.items():
        assert v % 2 == 0
        if (v // 2) % 2:
            lin ^= {k}
    if lin != an.zeta[j]:
        return False, None
    cp = an.cprime[j]
    assert cp is not None
    total = (2 * cp + sum(an.w[g] * (2 * an.b[g] - 1) for g in A)) % 8
    assert total % 4 == 0
    return True, total // 4


def reference(an: QubitAnalysis):
    """The noiseless values, or None if some detector is not deterministic."""
    out = []
    for j in range(an.n_det):
        ok, v = determinism(an, j)
        if not ok:
            return None
        out.append(v)
    return tuple(out)


# ----------------------------------------------------------------------------- faults and the composite
def unit_rows(an: QubitAnalysis, pos: int, q: int):
    """((f_X, tau_X), (f_Z, tau_Z)) of the unit faults at (pos, q), as sets."""
    dets = an.det_at.get((pos, q), {})
    axes = an.axis_at.get((pos, q), {})
    fx = {j for j, (x, z) in dets.items() if z % 2}
    fz = {j for j, (x, z) in dets.items() if x % 2}
    tx = {g for g, (x, z) in axes.items() if z % 2}
    tz = {g for g, (x, z) in axes.items() if x % 2}
    return (fx, tx), (fz, tz)


def fault_rows(an: QubitAnalysis, fault):
    pos, q, a, b = fault
    (fx, tx), (fz, tz) = unit_rows(an, pos, q)
    f, tau = set(), set()
    if a % 2:
        f ^= fx
        tau ^= tx
    if b % 2:
        f ^= fz
        tau ^= tz
    return f, tau


def totals(an: QubitAnalysis, faults):
    """(F, T): the sums mod 2 of the rows f and tau of the faults. The order does not enter."""
    F, T = set(), set()
    for fault in faults:
        f, tau = fault_rows(an, fault)
        F ^= f
        T ^= tau
    return F, T


def eta_of(an: QubitAnalysis, T: set) -> dict:
    """eta_g = -w_g (T_g mod 2) mod 4 (section 19.3)."""
    return {g: (-an.w[g]) % 4 for g in T if (-an.w[g]) % 4}


def eta_ordered(an: QubitAnalysis, faults) -> dict:
    """
    eta from the ordered product, as xtim composes lines: each fault rotates the later axes it does
    not commute with by e = -w tau, and every earlier fault that does not commute with an axis
    negates the later exponents about it.
    """
    eta, before = {}, set()
    for fault in sorted(faults, key=lambda f: f[0]):
        f, tau = fault_rows(an, fault)
        for g in tau:
            e = (-an.w[g]) % 4
            if g in before:
                e = (-e) % 4
            eta[g] = (eta.get(g, 0) + e) % 4
        before ^= tau
    return {g: e for g, e in eta.items() if e}


# ----------------------------------------------------------------------------- the law (section 19.5)
def law_from_eta(an: QubitAnalysis, F: set, eta: dict, terms=None):
    """
    The law of a composite W(P) prod_g S_(Q_g)(eta_g) as (offset, RREF basis of the coins), with sets.

        x = F + sum_{eta_g = 2} img_g + sum_{g odd} (h_g + b_g + y_g + kappa_g . u) img_g,

    with eta_g = 1 + 2 h_g on the odd axes and y in F_2^Od solving y . s = |s| / 2 on the radical of
    L = {s : kappa_s = 0} (section 19.5). `terms` overrides the per-axis data with a list of
    (eta, img, kappa, b) tuples, as the chain form uses.
    """
    if terms is None:
        terms = [(e, an.img[g], an.kappa[g], an.b[g]) for g, e in sorted(eta.items())]
    x0 = set(F)
    odd = []
    for e, img, kappa, b in terms:
        if e % 4 == 2:
            x0 ^= img
        elif e % 2:
            if not img:
                continue
            odd.append((e, img, kappa, b))
            if (e % 4 == 3) ^ b:
                x0 ^= img
    y = half_weight_solution([t[2] for t in odd])
    for i in y:
        x0 ^= odd[i][1]
    coins = {}
    for e, img, kappa, b in odd:
        for k in kappa:
            coins.setdefault(k, set())
            coins[k] ^= img
    basis = rref_bits([row for row in coins.values() if row])
    return frozenset(reduce_bits(x0, basis)), tuple(frozenset(r) for r in basis)


def half_weight_solution(kappas: list) -> set:
    """
    A set y of indices with |y & s| = |s| / 2 mod 2 for every s in the radical of
    L = {s : XOR_{i in s} kappas[i] = 0}. The radical is even and self-orthogonal, so |s| / 2 is
    linear on it, and y is read off a reduced basis: y holds the pivot of each basis vector of odd
    half weight.
    """
    L = nullspace_combos(kappas)
    if not L:
        return set()
    # the radical: combinations of L orthogonal to all of L
    m = len(L)
    gram = [{b for b in range(m) if len(L[a] & L[b]) % 2} for a in range(m)]
    rad_coeffs = nullspace_combos(gram)
    rad = []
    for coeffs in rad_coeffs:
        s = set()
        for a in coeffs:
            s ^= L[a]
        rad.append(s)
    rad = rref_bits(rad)
    y = set()
    for s in rad:
        assert len(s) % 2 == 0
        if (len(s) // 2) % 2:
            y.add(min(s))
    return y


def law(an: QubitAnalysis, faults):
    F, T = totals(an, faults)
    return law_from_eta(an, F, eta_of(an, T))


def oracle_coset(circ: Circuit, faults, reference):
    """The coset of the dense law of a fault set, as shifts from the reference."""
    return coset_of(law_shifts(dense_law(circ, faults), reference))


def fault_sites(circ: Circuit) -> list:
    return circ.fault_sites()


def all_paulis():
    return [(1, 0), (0, 1), (1, 1)]


def single_faults(circ: Circuit) -> list:
    return [(pos, q, a, b) for (pos, q) in circ.fault_sites() for (a, b) in all_paulis()]


def random_fault_sets(circ: Circuit, rng, count: int, size: int) -> list:
    singles = single_faults(circ)
    out = []
    for _ in range(count):
        idx = rng.choice(len(singles), size=size, replace=False)
        out.append([singles[i] for i in idx])
    return out


def itertools_pairs(seq):
    return itertools.combinations(seq, 2)


# ----------------------------------------------------------------------------- signs by a query sweep
def query_phase(circ: Circuit, gates, det=None) -> int:
    """
    The phase t of a product T = O_j Q_(g_1) ... Q_(g_m), of a detector (or none) and axes, with
    T = i^t times a stabilizer of the skeleton state, from one backward sweep of T alone
    (section 19.4). Going backward, the record Z (or X) of the detector and the Z of each gate are
    multiplied into T on the right: T <- T Z_nu = i^(-x_nu) W(u + (0, 1)_nu). A product of commuting
    Paulis that is a stabilizer up to a phase has an even X part at every preparation, where it adds
    x z to its phase.
    """
    ops = circ.ops
    records = [i for i, op in enumerate(ops) if op[0] in ("M", "M_X")]
    rec_of_op = {i: r for r, i in enumerate(records)}
    reads = {r for r, c in circ.detectors[det].items() if c % 2} if det is not None else set()
    gates = set(gates)
    pos_of_gate = [i for i, op in enumerate(ops) if op[0] in MAGIC]
    gate_ops = {pos_of_gate[g] for g in gates}
    T = Pauli4()

    def initialize(q):
        if q in T.xz:
            x, z = T.xz.pop(q)
            assert x % 2 == 0, "the product is not a stabilizer"
            T.c = (T.c + x * z) % 4

    for i in range(len(ops) - 1, -1, -1):
        op = ops[i]
        name, q = op[0], op[1]
        if name in MAGIC:
            if i in gate_ops:
                x, z = T.get(q)
                T.c = (T.c - x) % 4
                T.put(q, x, z + 1)
        elif name == "RESET":
            initialize(q)
        elif name in ("M", "M_X"):
            x, z = T.get(q)
            assert (x if name == "M" else z) % 2 == 0, "the product is not a stabilizer"
            if rec_of_op[i] in reads:
                if name == "M":
                    T.c = (T.c - x) % 4
                    T.put(q, x, z + 1)
                else:
                    T.c = (T.c - z) % 4
                    T.put(q, x - 1, z)
        else:
            T.conjugate_back(op)
    for q in range(circ.n):
        initialize(q)
    return T.c


# ----------------------------------------------------------------------------- the chain form (section 19.8)
class QubitChainForm:
    """
    The chain form of section 19.8 at q = 2, built from a per-axis `QubitAnalysis`.

    The chain targets are Q~_h = Q_h Q_parent(h) (Q_h for the first gate of a chain), commuting
    Hermitian Paulis with Q_g = prod_{h <= g on the chain of g} Q~_h. The signs b~ are chosen on the
    chain targets: 0 on the pivots of their gauge rows in circuit order, and the sign of the
    product with its pivots for the others, read with `query_phase`. b_g is then the prefix sum of
    b~ along the chain, a valid sign function for the axes. Runs are maximal stretches of a chain
    with equal img, kappa and b. Terms are read from the summed chain rows R~ mod 2 as at odd q,
    with eta = -W mod 4 for the weight W of the gates of a run inside a piece of odd total.
    """

    def __init__(self, circ: Circuit, an: QubitAnalysis, parent: list):
        self.circ, self.an = circ, an
        N = an.N
        self.parent = list(parent)
        child = [-1] * N
        for g, p in enumerate(parent):
            if p >= 0:
                child[p] = g
        self.child = child
        self.chains, self.chain_of, self.pos = [], [0] * N, [0] * N
        for g in range(N):
            if parent[g] < 0:
                chain, h = [], g
                while h >= 0:
                    self.chain_of[h], self.pos[h] = len(self.chains), len(chain)
                    chain.append(h)
                    h = child[h]
                self.chains.append(chain)
        self.kappa_chain = [an.kappa[g] ^ (an.kappa[parent[g]] if parent[g] >= 0 else set()) for g in range(N)]
        # b~ on the chain targets, then b by prefix sums.
        self.btilde, self.pivot = self._chain_signs()
        self.b = [0] * N
        for chain in self.chains:
            acc = 0
            for g in chain:
                acc ^= self.btilde[g]
                self.b[g] = acc
        # c' of every detector, completed by chain targets.
        self.cprime = [self._clifford_value(j) for j in range(an.n_det)]
        # runs
        self.run_of, self.runs = [0] * N, []
        for c, chain in enumerate(self.chains):
            start = 0
            for i in range(1, len(chain) + 1):
                if i == len(chain) or self._key(chain[i]) != self._key(chain[i - 1]):
                    for h in chain[start:i]:
                        self.run_of[h] = len(self.runs)
                    self.runs.append((c, start, i))
                    start = i
        self.wsum = []
        for chain in self.chains:
            acc, out = 0, [0]
            for g in chain:
                acc += an.w[g]
                out.append(acc)
            self.wsum.append(out)
        self.net_runs = [[] for _ in self.chains]
        for r, (c, a, e) in enumerate(self.runs):
            if (self.wsum[c][e] - self.wsum[c][a]) % 4 and an.img[self.chains[c][a]]:
                self.net_runs[c].append(a)
        # private columns and the rows kappa' (15.4)
        holders = {}
        for g, row in enumerate(self.kappa_chain):
            for k in row:
                holders.setdefault(k, []).append(g)
        private = {}
        for k in sorted(holders, key=repr):
            if len(holders[k]) == 1:
                private.setdefault(holders[k][0], ("new", k))
        self.kappa_new = [None] * N
        for chain in self.chains:
            acc = set()
            for g in chain:
                acc = {private[g]} if g in private else acc ^ self.kappa_chain[g]
                self.kappa_new[g] = set(acc)

    def _key(self, g):
        return (frozenset(self.an.img[g]), frozenset(self.an.kappa[g]), self.b[g])

    def _gates_of(self, targets) -> set:
        """The gates whose Z a product of chain targets reads: the symmetric difference of {h, parent(h)}."""
        out = set()
        for h in targets:
            out ^= {h}
            if self.parent[h] >= 0:
                out ^= {self.parent[h]}
        return out

    def _chain_signs(self):
        an = self.an
        events = sorted(set().union(*self.kappa_chain, *an.zeta) if (self.kappa_chain or an.zeta) else set(), key=repr)
        rank = {e: i for i, e in enumerate(events)}
        self._basis = {}
        btilde, pivot = [], []
        for h in range(an.N):
            row, combo = self._reduce(self.kappa_chain[h], rank)
            if row:
                self._basis[min(row, key=rank.get)] = (row, combo | {h})
                btilde.append(0)
                pivot.append(True)
            else:
                ph = query_phase(self.circ, self._gates_of(combo | {h}))
                assert ph % 2 == 0
                btilde.append(ph // 2)
                pivot.append(False)
        self._rank = rank
        return btilde, pivot

    def _reduce(self, row, rank):
        row, combo = set(row), set()
        while row:
            piv = min(row, key=rank.get)
            if piv not in self._basis:
                return row, combo
            row ^= self._basis[piv][0]
            combo ^= self._basis[piv][1]
        return row, combo

    def _clifford_value(self, j):
        row, combo = self._reduce(self.an.zeta[j], self._rank)
        if row:
            return None
        # O_j Q~^P = i^t0 stabilizer, and b~ = 0 on the pivots.
        return query_phase(self.circ, self._gates_of(combo), det=j) % 4

    # ---------------------------------------------------------------- per shot
    def rho(self, fault) -> set:
        """The chain row of a fault: tau_g XOR tau_parent(g), as the set of gates where it is 1."""
        _, tau = fault_rows(self.an, fault)
        out = set()
        for g in tau:
            out ^= {g}
            if self.child[g] >= 0:
                out ^= {self.child[g]}
        return out

    def terms(self, faults) -> list:
        """The terms (representative gate, eta) of a fault set (section 19.8)."""
        an = self.an
        R = set()
        for f in faults:
            R ^= self.rho(f)
        by_chain = {}
        for g in R:
            by_chain.setdefault(self.chain_of[g], []).append(self.pos[g])
        out = []
        for c, positions in by_chain.items():
            positions.sort()
            chain, sums = self.chains[c], self.wsum[c]
            total = 0
            for i, a in enumerate(positions):
                total ^= 1
                end = positions[i + 1] if i + 1 < len(positions) else len(chain)
                if not total or a == end:
                    continue
                first_run, last_run = self.run_of[chain[a]], self.run_of[chain[end - 1]]
                if first_run == last_run:
                    out.append((chain[a], sums[end] - sums[a]))
                    continue
                _, _, run_end = self.runs[first_run]
                out.append((chain[a], sums[run_end] - sums[a]))
                _, last_start, _ = self.runs[last_run]
                net = self.net_runs[c]
                for start in net[bisect_left(net, run_end):bisect_left(net, last_start)]:
                    _, s, e = self.runs[self.run_of[chain[start]]]
                    out.append((chain[s], sums[e] - sums[s]))
                out.append((chain[last_start], sums[end] - sums[last_start]))
        return [(g, (-W) % 4) for g, W in out if W % 4 and an.img[g]]

    def law(self, faults):
        an = self.an
        F = set()
        for f in faults:
            F ^= fault_rows(an, f)[0]
        terms = [(eta, an.img[g], self.kappa_new[g], self.b[g]) for g, eta in self.terms(faults)]
        return law_from_eta(an, F, {}, terms=terms)

    def determinism(self, j: int):
        """(D1), (D2) and r_j with the signs b and values c' of the chain form."""
        return determinism(_CloneForDeterminism(self.an, self.b, self.cprime), j)


class _CloneForDeterminism:
    """A view of a `QubitAnalysis` with other signs b and values c', for `determinism`."""

    def __init__(self, an, b, cprime):
        self.__dict__.update(an.__dict__)
        self.b = list(b)
        self.cprime = list(cprime)

    @property
    def N(self):
        return len(self.axis_pos)


def chain_parents(circ: Circuit) -> list:
    """The parent of each T gate: the previous T gate of its qubit with no RESET of it in between."""
    last, parent = {}, []
    for op in circ.ops:
        if op[0] == "RESET":
            last.pop(op[1], None)
        elif op[0] in MAGIC:
            parent.append(last.get(op[1], -1))
            last[op[1]] = len(parent) - 1
    return parent
