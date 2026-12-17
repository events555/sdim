"""
Sparse reference code for sdim/tableau/MAGIC.md. Test support, not part of the sdim package.

This is the formulation of the note that scales: no stabilizer tableau, no q x q matrix, no loop
over residues. Everything is a Python integer mod q (mod 9 for one sum at q = 3), so it runs
unchanged at q = 2147483629. The objects are those of section 5 of the note:

- every detector, observable and T axis is a sparse Pauli that is propagated backward through the
  circuit, in Weyl form, with its phase;
- a gauge event is the start of a qudit, a RESET or a measurement record. What a backward
  propagated Pauli writes at the gauge events is its gauge row, which is then restricted to a
  column basis;
- a fault lists its linear response f and the shifts tau of the axes of the later T gates only.

Circuits use the op list of tests/_magic_reference.py plus `("RESET", q)`, which discards the qudit
and prepares |0>. As in sdim, a RESET is not a measurement record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MAGIC = ("T", "T_INV")
INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X",
           "Z": "Z_INV", "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
           "CZ_INV": "CZ", "SWAP": "SWAP", "MUL": "MUL", "I": "I"}


def lam(d: int) -> int:
    """6 times the cubic coefficient of T: 2 at q = 3 and 1 for q >= 5."""
    return 2 if d == 3 else 1


class SparsePauli:
    """
    w^c * prod_q What(x_q, z_q) with What(x, z) = w^(x z / 2) X^x Z^z, the Weyl form.

    In this form What(u)^e = What(e u), commuting operators multiply without a phase, and the
    Clifford gates H, CNOT, CZ, MUL and SWAP change no phase at all.
    """
    __slots__ = ("d", "c", "xz")

    def __init__(self, d, c=0, xz=None):
        self.d, self.c, self.xz = d, c % d, dict(xz or {})

    def copy(self):
        return SparsePauli(self.d, self.c, self.xz)

    def get(self, q):
        return self.xz.get(q, (0, 0))

    def put(self, q, x, z):
        d = self.d
        x, z = x % d, z % d
        if x or z:
            self.xz[q] = (x, z)
        else:
            self.xz.pop(q, None)

    def times_single(self, q, x, z):
        """Multiplies by What(x, z) on qudit q, for a factor that commutes with the component there."""
        x0, z0 = self.get(q)
        assert (z0 * x - x0 * z) % self.d == 0
        self.put(q, x0 + x, z0 + z)

    def conjugate(self, op):
        """self <- U self U^dagger for the Clifford gate `op`, in Weyl form."""
        d = self.d
        name, q = op[0], op[1]
        if name in ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"):
            t = op[2]
            if q not in self.xz and t not in self.xz:
                return
            (xc, zc), (xt, zt) = self.get(q), self.get(t)
            if name == "CNOT":
                xt, zc = xt + xc, zc - zt
            elif name == "CNOT_INV":
                xt, zc = xt - xc, zc + zt
            elif name == "CZ":
                zt, zc = zt + xc, zc + xt
            elif name == "CZ_INV":
                zt, zc = zt - xc, zc - xt
            else:
                xc, zc, xt, zt = xt, zt, xc, zc
            self.put(q, xc, zc)
            self.put(t, xt, zt)
            return
        if q not in self.xz or name == "I":
            return
        x, z = self.xz[q]
        inv2 = (d + 1) // 2
        if name == "H":
            x, z = -z, x
        elif name == "H_INV":
            x, z = z, -x
        elif name == "P":
            self.c = (self.c - x * inv2) % d
            z = z + x
        elif name == "P_INV":
            self.c = (self.c + x * inv2) % d
            z = z - x
        elif name in ("X", "X_INV", "Z", "Z_INV"):
            a, b = {"X": (1, 0), "X_INV": (-1, 0), "Z": (0, 1), "Z_INV": (0, -1)}[name]
            self.c = (self.c + b * x - a * z) % d
        elif name == "MUL":
            a = op[2] % d
            x, z = x * a, z * pow(a, -1, d)
        else:
            raise ValueError(f"not a Clifford gate: {name}")
        self.put(q, x, z)

    def conjugate_back(self, op):
        """self <- U^dagger self U."""
        inv = (INVERSE[op[0]],) + tuple(op[1:])
        if op[0] == "MUL":
            inv = ("MUL", op[1], pow(op[2], -1, self.d))
        self.conjugate(inv)


def dict_add(target: dict, source: dict, scale: int, d: int):
    """target += scale * source over F_q, dropping zeros."""
    for k, v in source.items():
        t = (target.get(k, 0) + scale * v) % d
        if t:
            target[k] = t
        else:
            target.pop(k, None)


@dataclass
class SparseAnalysis:
    d: int
    n_det: int
    axis_pos: list = field(default_factory=list)     # op index of gate g, in circuit order
    axis_sign: list = field(default_factory=list)    # +1 for T, -1 for T_INV, w for a weighted ("T", q, w)
    img: list = field(default_factory=list)          # img[g] = {detector: [o_j, v_g]}
    kappa: list = field(default_factory=list)        # kappa[g] = {init event: gauge entry}
    b: list = field(default_factory=list)            # b[g]: Weyl phase of the back-propagated axis
    zeta: list = field(default_factory=list)         # zeta[j] = {init event: response to Z there}
    c_det: list = field(default_factory=list)        # Weyl phase of back-propagated detector j
    clashes: list = field(default_factory=list)      # pairs (g, h) of axes that do not commute
    det_at: dict = field(default_factory=dict)       # (pos, q) -> {j: (x, z)} of detector j there
    axis_at: dict = field(default_factory=dict)      # (pos, q) -> {g: (x, z)} of the later axes there

    @property
    def N(self):
        return len(self.axis_pos)

    @property
    def commuting(self):
        return not self.clashes


def analyze(d: int, n: int, ops: list, detectors: list, compress: bool = True) -> SparseAnalysis:
    """
    One backward sweep over the circuit (section 5 of the note).

    Detector j is switched on at its measurement records. Axis g is switched on at its T gate as Z
    on that qudit. Both are conjugated backward by every Clifford gate. At a RESET and at the start
    of the circuit the X part on the qudit is written to the gauge row and the component is
    dropped. At a measurement the non-commuting part is written to the gauge row and the
    component is kept. With `compress` the gauge rows are then restricted to a column basis
    (section 5.5 of the note).

    This reference has no cost in q, but it is quadratic in the circuit size by design: every gate
    loops over all detectors and all live axes, and `det_at` and `axis_at` store every component
    at every position. A product implementation keeps per-qudit operator lists, as
    `_backward_kernel` in sdim/dem.py does, and reads each row once at its noise gate.
    """
    records = [i for i, op in enumerate(ops) if op[0] in ("M", "M_X")]
    rec_of_op = {i: r for r, i in enumerate(records)}
    by_record = {}
    for j, det in enumerate(detectors):
        for r, c in det.items():
            by_record.setdefault(r, []).append((j, c % d))
    an = SparseAnalysis(d, len(detectors))
    dets = [SparsePauli(d) for _ in detectors]
    an.zeta = [dict() for _ in detectors]
    axes = {}                                         # live axes: gate id (counted from the end) -> Pauli
    rev_pos, rev_sign, rev_img, rev_kappa, rev_b = [], [], [], [], []

    def snapshot(pos):
        for j, o in enumerate(dets):
            for q, comp in o.xz.items():
                an.det_at.setdefault((pos, q), {})[j] = comp
        for g, a in axes.items():
            for q, comp in a.xz.items():
                an.axis_at.setdefault((pos, q), {})[g] = comp

    def initialize(q, event):
        """The qudit q is fresh |0> here: write gauge rows and drop the components on q."""
        for j, o in enumerate(dets):
            if q in o.xz:
                x = o.xz.pop(q)[0]
                if x:
                    an.zeta[j][event] = (-x) % d
        for g, a in axes.items():
            if q in a.xz:
                x = a.xz.pop(q)[0]
                if x:
                    rev_kappa[g][event] = (-x) % d

    snapshot(len(ops))
    for i in range(len(ops) - 1, -1, -1):
        op = ops[i]
        name, q = op[0], op[1]
        if name in MAGIC:
            g = len(rev_pos)
            for h, a in axes.items():                 # [v_g, v_h] = x component of the later axis h on q
                if a.get(q)[0]:
                    an.clashes.append((g, h))
            rev_img.append({j: (-o.get(q)[0]) % d for j, o in enumerate(dets) if o.get(q)[0]})
            rev_pos.append(i)
            # ("T", q, w) is the weighted rotation T^w of a decomposed gate (section 16 of the note).
            rev_sign.append(op[2] if name == "T" and len(op) > 2 else 1 if name == "T" else -1)
            rev_kappa.append({})
            rev_b.append(0)
            axes[g] = SparsePauli(d, 0, {q: (0, 1)})
        elif name == "RESET":
            initialize(q, ("reset", i))
        elif name in ("M", "M_X"):
            # The record is a gauge event of its own: an operator that does not commute
            # with the measured Pauli writes its X component (M) or Z component (M_X) to its gauge
            # row and keeps the component. This is the M rule of sdim's _backward_kernel.
            event = ("record", i)
            for j, o in enumerate(dets):
                v = o.get(q)[0 if name == "M" else 1]
                if v:
                    an.zeta[j][event] = v
            for g, a in axes.items():
                v = a.get(q)[0 if name == "M" else 1]
                if v:
                    rev_kappa[g][event] = v
            for j, c in by_record.get(rec_of_op[i], ()):
                if name == "M_X":
                    dets[j].times_single(q, -c, 0)    # M_X measures X^-1
                else:
                    dets[j].times_single(q, 0, c)     # M measures Z
        else:
            for o in dets:
                o.conjugate_back(op)
            for a in axes.values():
                a.conjugate_back(op)
        snapshot(i)
    for q in range(n):
        initialize(q, ("start", q))
    for j, o in enumerate(dets):
        assert not o.xz
        an.c_det.append(o.c)
    for g, a in axes.items():
        rev_b[g] = a.c
    # Gate ids were counted from the end. Renumber them in circuit order.
    N = len(rev_pos)
    flip = lambda g: N - 1 - g
    an.axis_pos = rev_pos[::-1]
    an.axis_sign = rev_sign[::-1]
    an.img = rev_img[::-1]
    an.kappa = rev_kappa[::-1]
    an.b = rev_b[::-1]
    an.clashes = sorted((flip(g), flip(h)) for (g, h) in an.clashes)
    an.axis_at = {site: {flip(g): comp for g, comp in row.items()} for site, row in an.axis_at.items()}
    if compress:
        compress_gauge(an)
    return an


def compress_gauge(an: SparseAnalysis):
    """
    Section 5.5: restricts every gauge row kappa_g and zeta_j to a column basis of the stacked
    matrix [kappa; zeta] (rows are axes and detectors, columns are gauge events).

    Columns that equal an earlier column up to a scalar are dropped first, with one hash per
    column. The remaining columns are kept when they are independent of the ones kept before,
    by elimination with modular inverses. The law and the determinism test do not change.
    """
    d = an.d
    columns = {}
    for g, row in enumerate(an.kappa):
        for k, v in row.items():
            columns.setdefault(k, {})[("axis", g)] = v
    for j, row in enumerate(an.zeta):
        for k, v in row.items():
            columns.setdefault(k, {})[("det", j)] = v
    seen, basis, kept = set(), {}, []
    for k in sorted(columns, key=repr):
        col = columns[k]
        lead = min(col)
        scale = pow(col[lead], -1, d)
        key = tuple(sorted((r, v * scale % d) for r, v in col.items()))
        if key in seen:
            continue
        seen.add(key)
        rest = dict(col)
        for piv in sorted(basis):
            if rest.get(piv):
                dict_add(rest, basis[piv], -rest[piv], d)
        if not rest:
            continue
        piv = min(rest)
        scale = pow(rest[piv], -1, d)
        rest = {r: v * scale % d for r, v in rest.items()}
        for p2 in basis:
            if basis[p2].get(piv):
                dict_add(basis[p2], rest, -basis[p2][piv], d)
        basis[piv] = rest
        kept.append(k)
    keep = set(kept)
    an.kappa = [{k: v for k, v in row.items() if k in keep} for row in an.kappa]
    an.zeta = [{k: v for k, v in row.items() if k in keep} for row in an.zeta]


# ----------------------------------------------------------------------------- faults and composites
def unit_rows(an: SparseAnalysis, pos: int, q: int):
    """
    The fault table rows of the unit faults X and Z at (pos, q): ((f_X, tau_X), (f_Z, tau_Z)).

    f is {detector: response}. tau is {axis: shift} and lists only the axes of the T gates after
    the fault that the fault does not commute with.
    """
    d = an.d
    rows = []
    for (a, b) in ((1, 0), (0, 1)):
        f = {j: (z * a - x * b) % d for j, (x, z) in an.det_at.get((pos, q), {}).items()}
        tau = {g: (z * a - x * b) % d for g, (x, z) in an.axis_at.get((pos, q), {}).items()}
        rows.append(({j: v for j, v in f.items() if v}, {g: v for g, v in tau.items() if v}))
    return rows


def fault_rows(an: SparseAnalysis, fault):
    """(f, tau) of the fault X^a Z^b at (pos, q): a times the X row plus b times the Z row."""
    pos, q, a, b = fault
    (fx, tx), (fz, tz) = unit_rows(an, pos, q)
    f, tau = {}, {}
    dict_add(f, fx, a, an.d)
    dict_add(f, fz, b, an.d)
    dict_add(tau, tx, a, an.d)
    dict_add(tau, tz, b, an.d)
    return f, tau


def composite(an: SparseAnalysis, faults):
    """
    Section 4: (F, eta, M) of a fault set from the ordered product, as sparse dicts. The result
    equals eta_g = lam sigma_g T_g and M_g = eta_g T_g / 2 with T = sum_i tau_i.

        E_ig  = lam sigma_g tau_ig
        eta_g = sum_i E_ig
        M_g   = sum_i E_ig (sum_{i' < i} tau_i'g + tau_ig / 2)
    """
    d = an.d
    L, inv2 = lam(d), (d + 1) // 2
    F, eta, M, before = {}, {}, {}, {}
    for fault in sorted(faults, key=lambda f: f[0]):
        f, tau = fault_rows(an, fault)
        dict_add(F, f, 1, d)
        for g, t in tau.items():
            E = L * an.axis_sign[g] * t % d
            dict_add(eta, {g: E}, 1, d)
            dict_add(M, {g: E * ((before.get(g, 0) + inv2 * t) % d) % d}, 1, d)
        dict_add(before, tau, 1, d)
    return F, eta, M


def row_reduce(rows: list, d: int) -> list:
    """Reduced row echelon basis of sparse rows over F_q, by elimination with modular inverses."""
    basis = {}                                         # pivot column -> row with a 1 there
    for row in rows:
        row = dict(row)
        for piv in sorted(basis):
            if row.get(piv):
                dict_add(row, basis[piv], -row[piv], d)
        if not row:
            continue
        piv = min(row)
        scale = pow(row[piv], -1, d)
        row = {k: v * scale % d for k, v in row.items()}
        for p2 in basis:
            if basis[p2].get(piv):
                dict_add(basis[p2], row, -basis[p2][piv], d)
        basis[piv] = row
    return [basis[p] for p in sorted(basis)]


def totals(an: SparseAnalysis, faults):
    """(F, T) of a fault set: the sums of the rows f_i and tau_i. The order of the faults does not enter."""
    F, T = {}, {}
    for fault in faults:
        f, tau = fault_rows(an, fault)
        dict_add(F, f, 1, an.d)
        dict_add(T, tau, 1, an.d)
    return F, T


def law_from_totals(an: SparseAnalysis, F: dict, T: dict):
    """
    Section 6: the law of a fault set from its totals, as (offset, basis of the coin space) in
    canonical form.

        offset  = F + lam sum_g sigma_g T_g (T_g / 2 + b_g) img_g
        coin_k  = sum_g sigma_g T_g kappa_gk img_g       for every gauge column k

    The basis is the reduced row echelon form of the coin rows and the offset is reduced modulo
    it, so two equal laws give equal results. The sums run over the rotated axes only.
    """
    d = an.d
    L, inv2 = lam(d), (d + 1) // 2
    offset = dict(F)
    coin = {}
    for g, t in T.items():
        sg = an.axis_sign[g]
        dict_add(offset, an.img[g], L * sg * t * (t * inv2 + an.b[g]) % d, d)
        for k, kap in an.kappa[g].items():
            dict_add(coin.setdefault(k, {}), an.img[g], sg * t * kap % d, d)
    basis = row_reduce([row for row in coin.values() if row], d)
    for row in basis:
        piv = min(row)
        if offset.get(piv):
            dict_add(offset, row, -offset[piv], d)
    return offset, basis


def law(an: SparseAnalysis, faults):
    """The law of a fault set: `law_from_totals` at (sum of f, sum of tau)."""
    return law_from_totals(an, *totals(an, faults))


def law_ordered(an: SparseAnalysis, faults):
    """
    The same law from the ordered product of section 4 (the proof of the composite formula):
    offset = F + sum_g (M_g + eta_g b_g) img_g and coin_k = sum_g eta_g kappa_gk img_g with
    (F, eta, M) of `composite`.
    """
    d = an.d
    F, eta, M = composite(an, faults)
    offset = dict(F)
    coin = {}
    for g in set(eta) | set(M):
        dict_add(offset, an.img[g], (M.get(g, 0) + eta.get(g, 0) * an.b[g]) % d, d)
    for g, e in eta.items():
        for k, kap in an.kappa[g].items():
            dict_add(coin.setdefault(k, {}), an.img[g], e * kap % d, d)
    basis = row_reduce([row for row in coin.values() if row], d)
    for row in basis:
        piv = min(row)
        if offset.get(piv):
            dict_add(offset, row, -offset[piv], d)
    return offset, basis


def sample_shift(an: SparseAnalysis, faults, u) -> dict:
    """
    One sample of the outcome shifts, given a gauge value u(k) in Z_q for each gauge column:
    F + lam sum_g sigma_g T_g (T_g / 2 + b_g + kappa_g . u) img_g. With u uniform this samples the law.
    """
    d = an.d
    L, inv2 = lam(d), (d + 1) // 2
    F, T = totals(an, faults)
    out = dict(F)
    for g, t in T.items():
        value = (an.b[g] + sum(kap * u(k) for k, kap in an.kappa[g].items())) % d
        dict_add(out, an.img[g], L * an.axis_sign[g] * t * (t * inv2 + value) % d, d)
    return out


# ----------------------------------------------------------------------------- determinism
def determinism(an: SparseAnalysis, j: int):
    """
    Section 7: (deterministic, value) of detector or observable j on the real circuit.

    With s_g = -img_gj over the axes g that the detector does not commute with:
        (D1)  sum_g sigma_g s_g kappa_g kappa_g^T = 0,
        (D2)  zeta_j = lam sum_g sigma_g s_g (b_g + s_g / 2) kappa_g.
    The value is c_j + sum_g sigma_g (s_g^3 / 12 - s_g b_g^2 / 2) for q >= 5, and
    c_j - sum_g sigma_g s_g (1 + b_g^2) - (sum_g sigma_g s_g^3 mod 9) / 3 at q = 3.
    """
    d = an.d
    L, inv2 = lam(d), (d + 1) // 2
    seen = [(g, (-an.img[g][j]) % d) for g in range(an.N) if an.img[g].get(j)]
    quad, lin = {}, {}
    for g, s in seen:
        sg = an.axis_sign[g]
        items = list(an.kappa[g].items())
        for a, (k1, v1) in enumerate(items):
            for (k2, v2) in items[a:]:
                dict_add(quad, {(k1, k2): sg * s * v1 * v2 % d}, 1, d)
        dict_add(lin, an.kappa[g], L * sg * s * (an.b[g] + s * inv2) % d, d)
    if quad or lin != an.zeta[j]:
        return False, None
    if d == 3:
        n9 = sum(an.axis_sign[g] * (s ** 3 % 9) for g, s in seen) % 9
        assert n9 % 3 == 0
        value = an.c_det[j] - sum(an.axis_sign[g] * s * (1 + an.b[g] ** 2) for g, s in seen) - n9 // 3
    else:
        inv12 = pow(12, -1, d)
        value = an.c_det[j] + sum(an.axis_sign[g] * (s ** 3 * inv12 - s * an.b[g] ** 2 * inv2) for g, s in seen)
    return True, value % d


def accepted(an: SparseAnalysis):
    if not an.commuting:
        g, h = an.clashes[0]
        return False, f"axes {g} and {h} do not commute"
    for j in range(an.n_det):
        if not determinism(an, j)[0]:
            return False, f"detector {j} is not deterministic"
    return True, "accepted"


def single_fault_law(an: SparseAnalysis, pos: int, q: int, a: int, b: int):
    """
    Section 6.2: the law of the single fault X^a Z^b at (pos, q), written out from the unit rows:
    f = a f_X + b f_Z and tau = a tau_X + b tau_Z inserted in the closed form.
    """
    d = an.d
    (fx, tx), (fz, tz) = unit_rows(an, pos, q)
    f, tau = {}, {}
    dict_add(f, fx, a, d)
    dict_add(f, fz, b, d)
    dict_add(tau, tx, a, d)
    dict_add(tau, tz, b, d)
    return law_from_totals(an, f, tau)
