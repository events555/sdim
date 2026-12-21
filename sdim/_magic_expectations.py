"""
Pauli expectation columns of noisy Clifford+T circuits at odd prime q (section 24.6 of
`sdim/tableau/MAGIC.md`).

xtim's `PAULI_EXPECTATION(k) P rec[...]` declares a Pauli product P, read on the state at the end of
the circuit, times the frame of the listed records. Its detector error model gets one column per
declaration: the shift of the expectation that each fault causes. sdim gives the qudit version.

Definition. For a Pauli P = X^x Z^z in Weyl form, W(x, z) = w^(x.z/2) X^x Z^z (section 1.3 of the
note), and records m_i with coefficients a_i, the expectation of a fault set is

    E = E[ w^(y + sum_i a_i m_i) ],   y the exponent of the eigenvalue w^y of W(x, z),

averaged over the measurement outcomes, with y read at the end of the circuit. At q = 2 the
expectation of a deterministic P is xtim's +-1 with the frame sign applied.

How it works. Each declared Pauli is measured at the end of a copy of the circuit by a noiseless
ancilla gadget (H, controlled X^x and Z^z by MUL-scaled CNOT and CZ, M_X): the ancilla's record is
y - x.z/2, and the target `rec[a] + frame` is one more observable of the copy. The sweep of
`sdim.magic` gives its rows img, zeta and c. Pairwise non-commuting declarations go to separate
copies, since one measurement would disturb the other.

- A declaration whose noiseless value is deterministic (it passes (D1) and (D2)) gives an ordinary
  column of the extended detector error model: `to_dem` exports it as an observable.
- One that passes (D1) only has expectation 0 without noise. It is a gauge column, and `to_dem`
  drops it (`drop_gauge=True`, xtim's `drop_gauge_observables`) or refuses it.
- One that fails (D1) reads a T-rotated axis. Its expectation is a quadratic Gauss sum over the
  gauge columns, of modulus q**(-rank / 2), and `value` computes it in closed form. It has no
  column in the coset model, so `to_dem` refuses it (`BORN_EXPECTATION`).

`value(faults)` gives the exact expectation of every declaration for a fault set, in all three
cases, by equation (24.9) of the note: a symmetric elimination over the gauge columns that the
rotated axes of the declaration touch, one Legendre symbol per pivot by Euler's criterion, and no
loop over residues.
"""

from __future__ import annotations

import cmath
import math
import operator
import re
from typing import NamedTuple

import numpy as np

from .circuit import Circuit, _own_operations
from .dem import _gc_paused
from ._magic_decisions import _random_targets
from .magic import (MagicCircuitError, _analyze, _build_model, _expand, _law_chain, _seen_rows, _target_name,
                    _true_kappa, to_dem)

__all__ = ["ExpectationModel", "ExpectationValue", "expectation_model", "parse_pauli"]

_FACTOR = re.compile(r"^\s*([XYZ])\s*(\d+)\s*(?:\^\s*([+-]?\d+))?\s*$")


def parse_pauli(text: str, d: int, num_qudits: int | None = None) -> dict:
    """
    Reads a Pauli product such as "X0*Z1^2*Y3^-1" into {qudit: (x, z)} mod q.

    Y^a on a qudit is the Weyl operator W(a, a) (Y = w^(1/2) X Z, `i X Z` at q = 2), so
    "X0*Z0" is W(1, 1) as well. Powers may be negative.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"a Pauli product must be a non-empty string such as 'X0*Z1^2', not {text!r}")
    out: dict = {}
    for part in text.split("*"):
        m = _FACTOR.match(part)
        if not m:
            raise ValueError(f"cannot read the Pauli factor {part!r} of {text!r}: write X0, Z3^2 or Y1^-1")
        kind, q, power = m.group(1), int(m.group(2)), int(m.group(3) or 1)
        if num_qudits is not None and q >= num_qudits:
            raise ValueError(f"the Pauli {text!r} acts on qudit {q}, but the circuit has {num_qudits} qudits")
        x, z = out.get(q, (0, 0))
        if kind in "XY":
            x += power
        if kind in "ZY":
            z += power
        out[q] = (x % d, z % d)
    return {q: v for q, v in sorted(out.items()) if v != (0, 0)}


def _commute(p: dict, r: dict, d: int) -> bool:
    return sum(p[q][1] * r[q][0] - p[q][0] * r[q][1] for q in p if q in r) % d == 0


class ExpectationValue(NamedTuple):
    """
    An exact expectation: w**omega * xi**ninth * sign * i**i_power * q**(-rank / 2), or 0.

    xi = exp(2 pi i / 9) enters at q = 3 only. `value` is the complex number.
    """

    zero: bool
    omega: int
    ninth: int
    sign: int
    i_power: int
    rank: int
    dimension: int

    @property
    def value(self) -> complex:
        if self.zero:
            return 0j
        d = self.dimension
        phase = cmath.exp(2j * math.pi * (self.omega / d + self.ninth / 9))
        return phase * self.sign * (1j ** self.i_power) * d ** (-self.rank / 2)

    @property
    def magnitude(self) -> float:
        return 0.0 if self.zero else self.dimension ** (-self.rank / 2)


def _legendre(a: int, d: int) -> int:
    return 1 if pow(a % d, (d - 1) // 2, d) == 1 else -1


def _gauss_average(A: dict, lin: dict, d: int) -> tuple:
    """
    E_u w^(u^T A u + lin . u) over u uniform on F_q^n, q an odd prime, as (zero, omega, sign, i_power, rank).

    A is a symmetric form {(i, j): value} with i <= j standing for A_ij u_i u_j (the off-diagonal
    value is the full coefficient of u_i u_j). Symmetric elimination: a variable with a non-zero
    diagonal is completed to a square and summed by the Gauss sum
    sum_v w^(a v^2 + b v) = w^(-b^2 / (4a)) (a / q) eps sqrt(q), eps = 1 for q = 1 mod 4 and i
    for q = 3 mod 4. A form with only off-diagonal entries first gets u_i -> u_i + u_j, which
    puts the coefficient A_ij of u_i u_j on the diagonal of u_i. Variables left without a quadratic term give 0
    unless their linear coefficient is 0.
    """
    Q: dict = {}
    for (i, j), v in A.items():
        v %= d
        if not v:
            continue
        Q.setdefault(i, {})
        Q.setdefault(j, {})
        if i == j:
            Q[i][i] = (Q[i].get(i, 0) + v) % d
        else:
            Q[i][j] = (Q[i].get(j, 0) + v) % d
            Q[j][i] = Q[i][j]
    L = {k: v % d for k, v in lin.items() if v % d}
    inv2 = (d + 1) // 2
    inv4 = inv2 * inv2 % d
    omega, sign, rank = 0, 1, 0
    while True:
        Q = {i: {j: v for j, v in row.items() if v} for i, row in Q.items()}
        Q = {i: row for i, row in Q.items() if row}
        if not Q:
            break
        pivot = next((i for i in sorted(Q) if Q[i].get(i, 0)), None)
        if pivot is None:
            i = min(Q)
            j = min(k for k in Q[i] if k != i)
            _substitute(Q, L, j, i, d)
            pivot = i
        a = Q[pivot][pivot]
        inv_a = pow(a, -1, d)
        # a u_p^2 + 2 sum_j (A_pj / 2)... with Q[p][j] the full coefficient c_j of u_p u_j:
        # a (u_p + sum_j c_j / (2a) u_j)^2 - sum c_j c_k / (4a) u_j u_k.
        cross = {j: v for j, v in Q[pivot].items() if j != pivot}
        b = L.pop(pivot, 0)
        # Linear term b u_p = b v - b sum_j c_j / (2a) u_j.
        for j, c in cross.items():
            L[j] = (L.get(j, 0) - b * c % d * inv2 % d * inv_a) % d
        for j, cj in cross.items():
            for k, ck in cross.items():
                if j > k:
                    continue
                if j == k:
                    delta = cj * cj % d * inv4 % d * inv_a % d
                    Q.setdefault(j, {})
                    Q[j][j] = (Q[j].get(j, 0) - delta) % d
                else:
                    delta = cj * ck % d * inv2 % d * inv_a % d
                    Q.setdefault(j, {})
                    Q.setdefault(k, {})
                    Q[j][k] = (Q[j].get(k, 0) - delta) % d
                    Q[k][j] = Q[j][k]
        for j in cross:
            Q[j].pop(pivot, None)
        del Q[pivot]
        omega = (omega - b * b % d * inv4 % d * inv_a) % d
        sign *= _legendre(a, d)
        rank += 1
        L = {k: v for k, v in L.items() if v}
    if any(L.values()):
        return True, 0, 1, 0, 0
    i_power = rank if d % 4 == 3 else 0
    return False, omega, sign, i_power % 4, rank


def _substitute(Q: dict, L: dict, j: int, i: int, d: int) -> None:
    """Replaces u_j by u_j + u_i in the quadratic form Q and the linear form L, in place."""
    # Terms with u_j: c_jk u_j u_k (k != j), a_jj u_j^2, l_j u_j.
    row_j = dict(Q.get(j, {}))
    Q.setdefault(i, {})
    for k, c in row_j.items():
        if k == j:
            # a (u_j + u_i)^2 = a u_j^2 + 2 a u_i u_j + a u_i^2.
            Q[i][i] = (Q[i].get(i, 0) + c) % d
            Q[i][j] = (Q[i].get(j, 0) + 2 * c) % d
            Q[j][i] = Q[i][j]
        elif k == i:
            # c u_j u_i -> c u_j u_i + c u_i^2.
            Q[i][i] = (Q[i].get(i, 0) + c) % d
        else:
            # c u_j u_k -> c u_j u_k + c u_i u_k.
            Q[i][k] = (Q[i].get(k, 0) + c) % d
            Q.setdefault(k, {})
            Q[k][i] = Q[i][k]
    if L.get(j, 0):
        L[i] = (L.get(i, 0) + L[j]) % d


class _Declaration(NamedTuple):
    pauli: dict
    frame: str
    shift: int        # 0: the gadget reads the Weyl exponent itself.


def _gadget(c: Circuit, anc: int, pauli: dict, d: int) -> None:
    """
    Measures the Weyl operator W(x, z) with ancilla `anc`: H, controlled Z^z then X^x, a phase, M_X.

    The controlled gates give sum_k |k> X^(kx) Z^(kz) = sum_k w^(-k^2 c / 2) |k> W(x, z)^k with
    c = x . z, so the ancilla gets the phase w^(k^2 c / 2) before M_X. The ancilla then reads the
    exponent of the eigenvalue of W(x, z).
    """
    c.add_gate("H", anc)
    if d == 2:
        # At q = 2, W(x, z) = i^(x . z) X^x Z^z with x . z the number of Y factors (section 19.1),
        # and the ancilla's phase is i^(k c) = S^c for k in {0, 1}.
        for q, (x, z) in pauli.items():
            if z:
                c.add_gate("CZ", anc, q)
        for q, (x, z) in pauli.items():
            if x:
                c.add_gate("CNOT", anc, q)
        for _ in range(sum(x * z for x, z in pauli.values()) % 4):
            c.add_gate("P", anc)
        c.add_gate("M_X", anc)
        return
    for q, (x, z) in pauli.items():
        if z:
            _scaled(c, "CZ", anc, q, z, d)
    for q, (x, z) in pauli.items():
        if x:
            _scaled(c, "CNOT", anc, q, x, d)
    _square_phase(c, anc, sum(x * z for x, z in pauli.values()) % d, d)
    c.add_gate("M_X", anc)


def _mul(c: Circuit, q: int, a: int, d: int) -> None:
    if a % d != 1:
        c.add_gate("MUL", q, a=a % d)


def _scaled(c: Circuit, gate: str, anc: int, q: int, power: int, d: int) -> None:
    """gate(anc, q) raised to `power`: MUL(power) on the control, the gate, MUL(1 / power)."""
    _mul(c, anc, power, d)
    c.add_gate(gate, anc, q)
    _mul(c, anc, pow(power, -1, d), d)


def _sqrt_mod(t: int, d: int) -> int:
    """A square root of a quadratic residue t mod the odd prime d (Tonelli and Shanks)."""
    t %= d
    if t == 0:
        return 0
    if d % 4 == 3:
        return pow(t, (d + 1) // 4, d)
    s, e = d - 1, 0
    while s % 2 == 0:
        s //= 2
        e += 1
    n = 2
    while pow(n, (d - 1) // 2, d) != d - 1:
        n += 1
    x, b, g, r = pow(t, (s + 1) // 2, d), pow(t, s, d), pow(n, s, d), e
    while b != 1:
        m, bb = 0, b
        while bb != 1:
            bb = bb * bb % d
            m += 1
        gs = pow(g, 1 << (r - m - 1), d)
        x, g, r = x * gs % d, gs * gs % d, m
        b = b * g % d
    return x


def _square_phase(c: Circuit, anc: int, coef: int, d: int) -> None:
    """
    The diagonal gate |k> -> w^(coef k^2 / 2) |k> in a number of gates that does not grow with q.

    MUL(a), P, MUL(1/a) gives w^(a^2 k^2 / 2 - a k / 2), so coef = a^2 + b^2 (every residue is a
    sum of two squares mod an odd prime: the first a with coef - a^2 a residue, then a square root)
    takes two such blocks and a Z^((a + b) / 2), which is MUL(e), Z, MUL(1/e).
    """
    if not coef:
        return
    a = 0
    while True:
        t = (coef - a * a) % d
        if t == 0 or pow(t, (d - 1) // 2, d) == 1:
            break
        a += 1
    b = _sqrt_mod(t, d)
    for v in (a, b):
        if v:
            _mul(c, anc, v, d)
            c.add_gate("P", anc)
            _mul(c, anc, pow(v, -1, d), d)
    e = (a + b) * ((d + 1) // 2) % d
    if e:
        _mul(c, anc, e, d)
        c.add_gate("Z", anc)
        _mul(c, anc, pow(e, -1, d), d)


class _Group:
    """The copy of the circuit that measures one set of pairwise commuting declarations."""

    def __init__(self, circuit: Circuit, members: list, declarations: list):
        d = circuit.dimension
        n = circuit.num_qudits
        copy = Circuit(n + len(members), d)
        copy.operations.extend(_own_operations(circuit))
        n_rec = sum(op.name in ("M", "M_X") for op in circuit.operations)
        for i, k in enumerate(members):
            _gadget(copy, n + i, declarations[k].pauli, d)
        for i, k in enumerate(members):
            frame = declarations[k].frame
            copy.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{n_rec + i}]" + (f" + {frame}" if frame else ""))
        self.members = members
        self.circuit = copy
        an, faults = _analyze(copy, True, check=False, noise=True)
        self.analysis = an
        self.faults = faults
        self.model = None                   # set by number_mechanisms
        self.n_real = an.num_targets - len(members)
        random = _random_targets(an)
        reference = an.reference
        self.random = random
        self.reference = reference
        # Per target of the group: the axes it does not commute with, as (axis, img value).
        self.entries = {j: [] for j in range(self.n_real, an.num_targets)}
        ip, it, iv = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
        for g in range(len(an.axis_sign)):
            for e in range(ip[g], ip[g + 1]):
                if it[e] >= self.n_real:
                    self.entries[it[e]].append((g, iv[e]))
        self._kappa: dict = {}

    def number_mechanisms(self, seen: np.ndarray) -> None:
        """Builds the model on the unit faults `seen`, the same for every group of a circuit."""
        self.model = _build_model(self.analysis, self.faults, False, seen=seen)
        self.faults = None

    def kappa(self, g: int) -> dict:
        found = self._kappa.get(g)
        if found is None:
            found = self._kappa[g] = _true_kappa(self.analysis, g)
        return found


class ExpectationModel:
    """
    Pauli expectations of a noisy Clifford+T circuit (section 24.6 of `MAGIC.md`), made by `expectation_model`.

    Attributes:
        dimension (int): The qudit dimension q.
        num_expectations (int): The number of declarations.
        paulis (list[dict]): {qudit: (x, z)} of each declaration.
        frames (list[str]): The record expression of each frame ("" for none).
        classes (list[str]): Per declaration, "deterministic" (expectation of modulus 1 without
            noise), "gauge" (expectation 0 without noise, a coin) or "born" (it reads a rotated
            axis, modulus q**(-rank/2) or 0). At q = 2 a random declaration that reads an axis is
            "rotated", and `value` and `to_dem` refuse it.
        num_detectors (int), num_observables (int): The targets of the circuit itself.
    """

    def __init__(self, circuit: Circuit, declarations: list):
        d = circuit.dimension
        self.dimension = d
        self.paulis = [dc.pauli for dc in declarations]
        self.frames = [dc.frame for dc in declarations]
        self._decl = declarations
        self._circuit = circuit
        # Greedy groups of pairwise commuting declarations.
        groups: list = []
        for k, dc in enumerate(declarations):
            for g in groups:
                if all(_commute(dc.pauli, declarations[o].pauli, d) for o in g):
                    g.append(k)
                    break
            else:
                groups.append([k])
        self._groups = [_Group(circuit, g, declarations) for g in groups] if groups else []
        if self._groups:
            # A fault that one group does not see can change another one, so the groups share one
            # numbering: the faults that some group sees.
            seen = np.logical_or.reduce([_seen_rows(grp.faults) for grp in self._groups])
            for grp in self._groups:
                grp.number_mechanisms(seen)
        self._where = {}
        for gi, grp in enumerate(self._groups):
            for i, k in enumerate(grp.members):
                self._where[k] = (gi, grp.n_real + i)
        first = self._groups[0] if self._groups else None
        if first is not None:
            an = first.analysis
            self.num_detectors = an.num_detectors
            self.num_observables = an.num_observables - len(first.members)
            bad = np.flatnonzero(first.random[:first.n_real]).tolist()
            if bad:
                names = [_target_name(j, an.num_detectors) for j in bad]
                raise MagicCircuitError(
                    "NONDETERMINISTIC_DETECTOR",
                    "These detectors / observables are random without noise, so the circuit has no extended detector "
                    f"error model: {', '.join(names[:20])}", targets=tuple(names))
        else:
            self.num_detectors = self.num_observables = 0
        self.classes = [self._class(k) for k in range(len(declarations))]

    @property
    def num_expectations(self) -> int:
        return len(self._decl)

    def _class(self, k: int) -> str:
        gi, j = self._where[k]
        grp = self._groups[gi]
        if not grp.random[j]:
            return "deterministic"
        if self.dimension == 2:
            return "rotated" if grp.entries[j] else "gauge"
        return "born" if self._quadratic(grp, j) else "gauge"

    def _quadratic(self, grp: _Group, j: int) -> dict:
        """The form sum_g w_g s_g kappa_g kappa_g^T of target j, over the gauge columns: (D1)."""
        d = self.dimension
        an = grp.analysis
        A: dict = {}
        for g, v in grp.entries[j]:
            s = (d - v) % d
            w = int(an.axis_sign[g]) * s % d
            items = sorted(grp.kappa(g).items())
            for x, (c1, y1) in enumerate(items):
                for c2, y2 in items[x:]:
                    coef = w * y1 % d * y2 % d
                    if c1 != c2:
                        coef = 2 * coef % d
                    A[(c1, c2)] = (A.get((c1, c2), 0) + coef) % d
        return {key: v for key, v in A.items() if v}

    def value(self, k: int, faults=()) -> ExpectationValue:
        """
        The exact expectation of declaration k when exactly these faults fire (equation (24.9)).

        Args:
            k (int): The declaration.
            faults: Pairs (mechanism, coefficients), as `MagicModel.fault` takes them, with the
                mechanisms and the rows of `mechanisms()`.

        Returns:
            ExpectationValue: The value in exact form; `.value` is the complex number.
        """
        k = operator.index(k)
        if not 0 <= k < self.num_expectations:
            raise IndexError(f"declaration {k} is out of range: there are {self.num_expectations}")
        gi, j = self._where[k]
        grp = self._groups[gi]
        F, chain = grp.model._totals_chain(faults)
        if self.dimension == 2:
            return self._value_qubit(grp, j, k, F, chain)
        T = _expand(grp.analysis, chain)
        return self._value(grp, j, F.get(j, 0), T, self._decl[k].shift)

    def _value_qubit(self, grp: _Group, j: int, k: int, F: dict, chain: dict) -> ExpectationValue:
        """
        At q = 2 (section 24.9): (-1)^(r_j + offset_j) for a deterministic declaration when no coin row of
        the law of section 19.5 touches it, and 0 otherwise. A gauge declaration that reads no axis keeps
        its coin under every fault set, so its value is 0. A random declaration that reads an axis is refused.
        """
        cls = self.classes[k]
        if cls == "rotated":
            raise MagicCircuitError(
                "QUBIT_ROTATED_EXPECTATION",
                f"Pauli expectation {k} is random without noise and reads a T axis at q = 2. Its value is a Z_4 Gauss "
                "sum, which sdim does not evaluate at q = 2 yet (section 24.9 of MAGIC.md); deterministic declarations "
                "and those that read no T axis are supported.", targets=(f"E{k}",))
        if cls == "gauge":
            return ExpectationValue(True, 0, 0, 1, 0, 0, 2)
        law = _law_chain(grp.analysis, F, chain)
        if any(row.get(j) for row in law.basis):
            return ExpectationValue(True, 0, 0, 1, 0, 0, 2)
        bit = (int(grp.reference[j]) + law.offset.get(j, 0)) % 2
        return ExpectationValue(False, bit, 0, 1, 0, 0, 2)

    def _value(self, grp: _Group, j: int, f: int, T: dict, shift: int) -> ExpectationValue:
        d = self.dimension
        an = grp.analysis
        lam = int(an.lam)
        inv2 = (d + 1) // 2
        # (24.9): w^(f + c_j + shift) * cubic * E_u w^(zeta_j . u - lam/2 sum_g w_g s_g (b_g + T_g + kappa_g . u)^2).
        omega = (f + int(an.target_phase[j]) + shift) % d
        lin = {c: v for c, v in an.zeta(j).items()}
        A: dict = {}
        ninth = 0
        inv24 = pow(24, -1, d) if d > 3 else 0
        for g, v in grp.entries[j]:
            s = (d - v) % d
            w = int(an.axis_sign[g])                         # the weight of the axis, mod 9 at q = 3
            alpha = (-lam * w * s % d) * inv2 % d            # -lam w s / 2
            mu0 = (int(an.axis_phase[g]) + T.get(g, 0)) % d
            kap = grp.kappa(g)
            omega = (omega + alpha * (mu0 * mu0 % d)) % d
            for c, y in kap.items():
                lin[c] = (lin.get(c, 0) + 2 * alpha * mu0 % d * y) % d
            items = sorted(kap.items())
            for x, (c1, y1) in enumerate(items):
                for c2, y2 in items[x:]:
                    coef = alpha * y1 % d * y2 % d
                    if c1 != c2:
                        coef = 2 * coef % d
                    A[(c1, c2)] = (A.get((c1, c2), 0) + coef) % d
            if d > 3:
                omega = (omega - lam * w * (s * s % d * s % d) % d * inv24) % d
            else:
                h = 2 * s % 3
                ninth -= 2 * w * h ** 3
        zero, om, sign, ip, rank = _gauss_average(A, lin, d)
        return ExpectationValue(zero, (omega + om) % d, ninth % 9, sign, ip, rank, d)

    def to_dem(self, *, drop_gauge: bool = True, merge: bool = True):
        """
        The extended detector error model with one observable column per deterministic declaration.

        The columns come after the circuit's observables, in declaration order, as shifts of the
        exponent from its noiseless value: the phase by which a fault multiplies the expectation.

        Args:
            drop_gauge (bool): Leave out the declarations whose expectation is 0 without noise
                (xtim's `drop_gauge_observables`). With False they are refused. Defaults to True.
            merge (bool): As for `sdim.magic.to_dem`.

        Returns:
            tuple: (MagicDetectorErrorModel, columns): the model, and for each declaration its
                observable index in it, or None for a dropped gauge declaration.

        Raises:
            MagicCircuitError: `BORN_EXPECTATION` for a declaration that reads a rotated axis
                (its expectation is not a phase times a coset law), `GAUGE_EXPECTATION` for a
                gauge declaration with drop_gauge=False.
        """
        born = [k for k, cl in enumerate(self.classes) if cl in ("born", "rotated")]
        if born:
            raise MagicCircuitError(
                "BORN_EXPECTATION",
                f"Pauli expectations {born} read a T-rotated axis: their value is a Gauss sum of modulus below 1, "
                "not a phase, so they have no column in the extended detector error model. Use value() for their "
                "exact expectation per fault set.", targets=tuple(f"E{k}" for k in born))
        gauge = [k for k, cl in enumerate(self.classes) if cl == "gauge"]
        if gauge and not drop_gauge:
            raise MagicCircuitError(
                "GAUGE_EXPECTATION",
                f"Pauli expectations {gauge} are 0 without noise (gauge columns). Pass drop_gauge=True to leave them "
                "out.", targets=tuple(f"E{k}" for k in gauge))
        keep = [k for k, cl in enumerate(self.classes) if cl == "deterministic"]
        d = self.dimension
        base = self._circuit
        n = base.num_qudits
        copy = Circuit(n + len(keep), d)
        copy.operations.extend(_own_operations(base))
        n_rec = sum(op.name in ("M", "M_X") for op in base.operations)
        for i, k in enumerate(keep):
            _gadget(copy, n + i, self._decl[k].pauli, d)
        for i, k in enumerate(keep):
            frame = self._decl[k].frame
            copy.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{n_rec + i}]" + (f" + {frame}" if frame else ""))
        columns = [None] * self.num_expectations
        for i, k in enumerate(keep):
            columns[k] = self.num_observables + i
        return to_dem(copy, merge=merge), columns

    def mechanisms(self):
        """
        The `MagicModel` whose mechanisms and rows number the faults that `value` takes.

        It has one mechanism, without merging, for each noise gate that can change a detector, an
        observable or a declaration, in circuit order (`sdim.magic.model` leaves out the gates that
        change a declaration only). Its rows hold the shifts of the detectors, the observables and
        the first declarations that commute with each other. A row that changes only another
        declaration is empty.

        Returns:
            MagicModel: The model, or None without declarations.
        """
        return self._groups[0].model if self._groups else None


def _declarations(circuit: Circuit, expectations) -> tuple:
    d = circuit.dimension
    plain = circuit
    out = []
    total = sum(op.name in ("M", "M_X") for op in circuit.operations)
    items = []
    if any(op.name == "PAULI_EXPECTATION" for op in circuit.operations):
        plain = Circuit(circuit.num_qudits, d)
        seen = 0
        for op in circuit.operations:
            if op.name == "PAULI_EXPECTATION":
                params = op.params or {}
                items.append((params.get("pauli"), params.get("expr", ""), seen))
                continue
            if op.name in ("M", "M_X"):
                seen += 1
            plain.operations.append(op)
    for item in expectations or ():
        if isinstance(item, str):
            items.append((item, "", total))
        else:
            pauli, frame = item
            items.append((pauli, frame or "", total))
    from ._magic_decisions import _absolute
    for pauli, frame, seen in items:
        p = parse_pauli(pauli, d, circuit.num_qudits)
        if not p:
            raise ValueError(f"the Pauli {pauli!r} is the identity")
        frame = _absolute(str(frame), seen, f"PAULI_EXPECTATION {pauli!r}") if frame else ""
        shift = 0
        out.append(_Declaration(p, frame, shift))
    return plain, out


def expectation_model(circuit: Circuit, expectations=None) -> ExpectationModel:
    """
    The Pauli expectation columns of a noisy Clifford+T circuit at an odd prime dimension.

    Args:
        circuit (Circuit): The circuit. `PAULI_EXPECTATION` instructions in it (with pauli= and an
            optional frame expr=) come first.
        expectations (optional): More declarations: Pauli products such as "X0*Z1^2", or pairs
            (pauli, frame) with frame a record expression such as "rec[-1]" (counted back from the
            end of the circuit).

    Returns:
        ExpectationModel: The model.

    Raises:
        MagicCircuitError: As `sdim.magic.model`.
        ValueError: If a Pauli product cannot be read or names a qudit the circuit does not have.
    """
    if not isinstance(circuit, Circuit):
        raise TypeError(f"expectation_model takes an sdim Circuit, not {type(circuit).__name__}")
    with _gc_paused():
        plain, decl = _declarations(circuit, expectations)
        return ExpectationModel(plain, decl)
