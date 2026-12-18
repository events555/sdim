"""
Clifford corrections before the readout for `sdim.magic` (section 20 of `sdim/tableau/MAGIC.md`).

The rules are xtim's (`docs/xdem.md`, section 4), written for qudits:

- "frame" (xtim's "none"): the Pauli frame prediction of the hypothesis' law, `ExactCorrector`.
- "r2b": the hypothesis' rotation of the late axes undone by one Pauli at t_c, the point after the
  last detector record, with xtim's guard.
- "optimal": a diagonal Clifford K on the observable readouts and the gauge and hidden qudits of
  the model, with a Pauli frame, that undoes the hypothesis' rotation of every observable readout
  that the detectors allow to fix.

This module holds the per-shot computations in plain Python on sparse dicts. They are the
definitions of section 20 term by term, and the tests compare them with a dense simulation of the
model at q = 3, 5, 7.

Notation. The model qudits are numbered as follows: readout j (detector j, or observable
j - num_detectors) is j, gauge qudit t is n + t and hidden qudit t is n + r + t, with n the
number of detectors and observables. Axis g is w^b'_g Z[phi_g] with phi_g = (img_g | kappa'_g |
varsigma_g) over these numbers.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._magic_operator import MagicOperatorModel, _add

__all__ = []


class _Data:
    """
    The rows of an operator model as dicts, for the Python code of this module.

    Attributes:
        d, lam, n_det, n_obs, n, r, m (int): Sizes.
        sign, phase (list): sigma_g and b'_g of every axis.
        img (list): img_g of every axis, {readout: value}.
        phi (list): phi_g of every axis over the model qudits.
        f, tau, chi (list): Per row of the fault table: f over the readouts, the per-axis tau of the
            later axes, and chi over the model qudits n .. n + r + m - 1.
        strict (list): Per row, the strict tau over every axis.
    """

    def __init__(self, op: MagicOperatorModel):
        from .magic import _expand
        model = op.model
        an = model._axes
        d = int(an.dimension)
        self.op = op
        self.d = d
        self.lam = int(an.lam)
        self.inv2 = (d + 1) // 2
        self.n_det = int(an.num_detectors)
        self.n_obs = int(an.num_observables)
        self.n = self.n_det + self.n_obs
        self.r = op.num_gauge
        self.m = op.num_hidden
        n, r = self.n, self.r
        n_axes = an.num_axes
        self.n_axes = n_axes
        self.sign = [int(s) for s in an.axis_sign.tolist()]
        self.phase = [int(b) for b in op.phase.tolist()]
        self.img = [an.img(g) for g in range(n_axes)]
        self.phi = []
        for g in range(n_axes):
            row = dict(self.img[g])
            for t, y in op.kappa(g).items():
                row[n + t] = y
            for t, y in op.hidden(g).items():
                row[n + r + t] = y
            self.phi.append(row)
        self.f = [model.f(i) for i in range(model.num_rows)]
        self.tau = [_expand(an, model._chain_row(i)) for i in range(model.num_rows)]
        self.chi = [{n + c: y for c, y in op.chi(i).items()} for i in range(model.num_rows)]
        self.strict = [op.strict_tau(i) for i in range(model.num_rows)]


class Composite(NamedTuple):
    """
    The composite of a fault set in the operator model (section 4 of `MAGIC.md`, with chi).

    Attributes:
        F (dict): {readout: value}, the sum of f.
        T (dict): {axis: value}, the per-axis total of the shifts tau of the later axes.
        chi (dict): {model qudit: value}, the sum of the X strings, on gauge and hidden qudits.
    """

    F: dict
    T: dict
    chi: dict


def composite(data: _Data, rows: dict) -> Composite:
    """The composite of the rows {row: coefficient}."""
    d = data.d
    F, T, chi = {}, {}, {}
    for i, c in rows.items():
        c %= d
        if not c:
            continue
        _add(F, data.f[i], c, d)
        _add(T, data.tau[i], c, d)
        _add(chi, data.chi[i], c, d)
    return Composite(F, T, chi)


def eta(data: _Data, comp: Composite) -> dict:
    """
    The exponents of the composite: eta_g = lam w_g T_g at odd q, and eta_g = -w_g (T_g mod 2) mod 4 at q = 2 (19.5).

    w_g is the weight of the gate (+1 for `T`, -1 for `T_INV`). At q = 2 the exponent lives in Z_4.
    """
    d = data.d
    out = {}
    if d == 2:
        for g, t in comp.T.items():
            if t % 2:
                y = -data.sign[g] % 4
                if y:
                    out[g] = y
        return out
    for g, t in comp.T.items():
        y = data.lam * data.sign[g] * t % d
        if y:
            out[g] = y
    return out


class Correction(NamedTuple):
    """
    A Clifford K = Z[frame] D_Gamma on the model qudits, applied after every line.

    D_Gamma |y> = w^(y . Gamma y / 2) |y>, with Gamma symmetric. `gamma` holds every entry
    Gamma[a][b] with a and b in the model numbering, both orders, and `frame` the exponents of Z
    on the readouts.
    """

    gamma: dict
    frame: dict


_NO_CORRECTION = Correction({}, {})


class Law(NamedTuple):
    """The readout law: uniform on offset + span(basis), basis in reduced row echelon form, pivots smallest."""

    offset: dict
    basis: list


def _row_reduce(rows, d: int) -> list:
    from .magic import _row_reduce as reduce
    return reduce(rows, d)


def law(data: _Data, comp: Composite, K: Correction = _NO_CORRECTION) -> Law:
    """
    The law of the readouts of K E |init>, E the composite (section 20 of `MAGIC.md`).

    The state is a quadratic phase on the computational basis of the readout and gauge qudits
    (the hidden qudits are 0 before X[chi]), and the readout law is uniform on the linear part on
    the readouts plus the column space of the quadratic form's block (readouts, readouts and
    gauge qudits).
    """
    d, n, r = data.d, data.n, data.r
    if d == 2:
        return _law_q2(data, comp, K)
    et = eta(data, comp)
    offset = dict(comp.F)
    columns: dict = {}
    for g, e in et.items():
        t = comp.T[g]
        M = e * t % d * data.inv2 % d
        img = data.img[g]
        _add(offset, img, M + e * data.phase[g], d)
        for c, y in data.phi[g].items():
            if c < n + r:
                _add(columns.setdefault(c, {}), img, e * y, d)
    for a, row in K.gamma.items():
        if a >= n:
            continue
        for c, y in row.items():
            if c < n + r:
                _add(columns.setdefault(c, {}), {a: y}, 1, d)
            if c >= n:
                x = comp.chi.get(c, 0)
                if x:
                    _add(offset, {a: y}, x, d)
    _add(offset, K.frame, 1, d)
    basis = _row_reduce(list(columns.values()), d)
    for row in basis:
        p = min(row)
        if p in offset:
            _add(offset, row, -offset[p], d)
    return Law(dict(sorted(offset.items())), basis)


def _coin_columns(data: _Data, et: dict, K: Correction) -> dict:
    """The columns of A_(R, R and G) of Proposition 20.1 that are not zero, {column: {readout: value}}, mod q."""
    d, n, r = data.d, data.n, data.r
    columns: dict = {}
    for g, e in et.items():
        img = data.img[g]
        for c, y in data.phi[g].items():
            if c < n + r:
                _add(columns.setdefault(c, {}), img, e * y, d)
    for a, row in K.gamma.items():
        if a >= n:
            continue
        for c, y in row.items():
            if c < n + r:
                _add(columns.setdefault(c, {}), {a: y}, 1, d)
    return {c: v for c, v in columns.items() if v}


def _law_q2(data: _Data, comp: Composite, K: Correction) -> Law:
    """
    The readout law of K E |init> at q = 2 (section 20.6 of `MAGIC.md`).

    The state is sum_y i^Phi(y) |y> on the readout and gauge qubits, with Phi a Z_4-valued
    function whose quadratic part is 2 sum_(k<l) M_kl y_k y_l and whose linear coefficients are
    M_kk mod 2, M = sum_g (eta_g mod 2) phi_g phi_g^T + the S and CZ gates of K. A parity J of the
    readouts is fixed exactly when M (J, 0) = 0, and then its value is (Phi(J, 0) - Phi(0)) / 2.
    So the coins are the column space of M on the readouts, as at odd q, and a point of the law
    takes on each readout that is no pivot of the coins the value of the parity that it and the
    pivots form. Phi is evaluated term by term, with the bits of the axes b'_g + phi_g . y.
    """
    n, r = data.n, data.r
    et = eta(data, comp)
    chi = comp.chi
    basis = _row_reduce(list(_coin_columns(data, et, K).values()), 2)
    pivots = {min(row): row for row in basis}

    def phi(readouts: dict) -> int:
        """Phi(J, 0) - Phi(0) mod 4 for the readout bits `readouts` (gauge bits 0)."""
        total = 0
        for g, e in et.items():
            bit = sum(y for c, y in data.phi[g].items() if c in readouts) % 2
            if bit:
                b = data.phase[g] % 2
                total += e * ((b ^ 1) - b)
        for j, y in comp.F.items():
            if j in readouts and y % 2:
                total += 2
        for j, y in K.frame.items():
            if j in readouts and y % 2:
                total += 2
        for a, row in K.gamma.items():
            if a >= n:
                continue
            for c, y in row.items():
                if not y % 2:
                    continue
                if c == a:
                    if a in readouts:
                        total += 1
                elif c < n:
                    if a < c and a in readouts and c in readouts:
                        total += 2
                elif a in readouts and chi.get(c, 0) % 2:
                    total += 2
        return total % 4

    touched = set(comp.F) | set(K.frame)
    for g in et:
        touched.update(data.img[g])
    for a in K.gamma:
        if a < n:
            touched.add(a)
    offset: dict = {}
    for f in sorted(touched):
        if f in pivots:
            continue
        J = {f: 1}
        for p, row in pivots.items():
            if row.get(f, 0):
                J[p] = 1
        v = phi(J)
        if v % 2:
            raise AssertionError("a parity of the readouts with M J = 0 has an odd phase")
        if v // 2:
            offset[f] = 1
    return Law(dict(sorted(offset.items())), basis)


class Given(NamedTuple):
    """
    The observables given the detectors (Proposition 14.1 of `MAGIC.md`).

    Attributes:
        outside (bool): The syndrome has probability 0.
        point (list): One observable vector of the support (empty when outside).
        basis (list): The reduced basis of the observable values the law leaves open, dicts over
            observable indices, pivot smallest.
    """

    outside: bool
    point: list
    basis: list

    @property
    def rank(self) -> int:
        return len(self.basis)


def given(data: _Data, law_: Law, syndrome) -> Given:
    """Conditions a law on the detector values `syndrome` (a sequence of residues, shifts)."""
    d, nd, no = data.d, data.n_det, data.n_obs
    z = {j: (int(syndrome[j]) - law_.offset.get(j, 0)) % d for j in range(nd)}
    k: dict = {}
    for row in law_.basis:
        p = min(row)
        if p < nd and z[p]:
            _add(k, row, z[p], d)
    open_rows = [{t - nd: y for t, y in row.items()} for row in law_.basis if min(row) >= nd]
    if any((k.get(j, 0) - z[j]) % d for j in range(nd)):
        return Given(True, [], open_rows)
    point = [(law_.offset.get(nd + j, 0) + k.get(nd + j, 0)) % d for j in range(no)]
    return Given(False, point, open_rows)


def lex_point(data: _Data, g: Given, reference, coords=None) -> list:
    """
    The support point whose difference from `reference` is lexicographically least (section 14.3).

    With `coords` (a sorted list of observables), the rule reads those observables only, in their
    order, and the result is a point there.
    """
    d = data.d
    diff = [(a - b) % d for a, b in zip(g.point, reference)]
    for row in g.basis:
        p = min(row)
        f = diff[p]
        if f:
            for t, y in row.items():
                diff[t] = (diff[t] - f * y) % d
    out = [(a + b) % d for a, b in zip(reference, diff)]
    return out if coords is None else [out[j] for j in coords]


def passes(data: _Data, g: Given, c) -> float:
    """Pr(observables = c | detectors) for a conditioned law: q**-rank on the support, else 0."""
    if g.outside:
        return float("nan")
    d = data.d
    diff = {j: (int(c[j]) - g.point[j]) % d for j in range(data.n_obs)}
    diff = {j: y for j, y in diff.items() if y}
    for row in g.basis:
        p = min(row)
        if p in diff:
            _add(diff, row, -diff[p], d)
    return 0.0 if diff else float(d) ** -g.rank


# ------------------------------------------------------------------------------ the rules
class Optimal(NamedTuple):
    """
    The "optimal" correction of a hypothesis and a syndrome.

    Attributes:
        K (Correction): The Clifford and its frame.
        lossy (list): Per observable, whether no detector combination fixes its rotated readout.
        pivots (list): The pivot detectors of Omega, in detector order.
        weights (list): Per observable, P_k as {detector: coefficient}, or None when lossy.
        axes (list): Per observable, the exponents {axis: e} of the axes in the corrected readout
            X_L prod_g Zhat_g^(-e_g) ... (see `MAGIC.md` section 20), or None when lossy.
        phase (list): Per observable, the phase c_k of the corrected readout that K reads, or None
            when lossy (section 20.4). At odd q the readout is w^(c_k) X_L^-1 prod_g Zhat_g^(-e_g)
            with c_k = sum_g b'_g e_g - Gamma_kk / 2 mod q. At q = 2 it is i^(c_k) X_L prod_g
            Zhat_g^(e_g) with c_k = 2 sum_g b'_g e_g - Gamma_kk mod 4.
    """

    K: Correction
    lossy: list
    pivots: list
    weights: list
    axes: list
    phase: list = None


class _Columns:
    """Greedy pivot columns of a matrix in column order, and coordinates in them."""

    def __init__(self, d: int):
        self.d = d
        self.basis: dict = {}
        self.pivots: list = []

    def insert(self, column: int, vector: dict) -> bool:
        d = self.d
        vector = {k: y % d for k, y in vector.items() if y % d}
        coords: dict = {}
        while vector:
            p = min(vector)
            found = self.basis.get(p)
            if found is None:
                inverse = pow(vector[p], -1, d)
                own = {column: 1}
                _add(own, coords, -1, d)
                self.basis[p] = ({k: y * inverse % d for k, y in vector.items()},
                                 {k: y * inverse % d for k, y in own.items()})
                self.pivots.append(column)
                return True
            s = vector[p]
            _add(vector, found[0], -s, d)
            _add(coords, found[1], s, d)
        return False

    def solve(self, vector: dict):
        """Coefficients {column: a} with sum a_j column_j = vector, or None."""
        d = self.d
        vector = {k: y % d for k, y in vector.items() if y % d}
        coords: dict = {}
        while vector:
            p = min(vector)
            found = self.basis.get(p)
            if found is None:
                return None
            s = vector[p]
            _add(vector, found[0], -s, d)
            _add(coords, found[1], s, d)
        return coords


def optimal(data: _Data, hyp: Composite, syndrome) -> Optimal:
    """
    The "optimal" correction K of a hypothesis for a syndrome (section 20 of `MAGIC.md`).

    Omega = sum_g eta_g iota_g iota_g^T over the detectors, iota_g the detector part of img_g. Its
    pivot columns are taken greedily in detector order. Observable k is lossy when
    -beta_k = -sum_g eta_g img_g(L_k) iota_g is not in their span. Otherwise P_k solves
    Omega P_k = -beta_k on the pivots, J_k = e_(L_k) + P_k, and Gamma has the row
    -sum_g eta_g (img_g . J_k) phi_g at L_k, which is zero on the detectors. The frame makes the
    predicted value of every observable 0.
    """
    d, nd, no, n = data.d, data.n_det, data.n_obs, data.n
    et = eta(data, hyp)
    iota = {g: {j: y for j, y in data.img[g].items() if j < nd} for g in et}
    cols: dict = {}
    for g, e in et.items():
        for j, y in iota[g].items():
            _add(cols.setdefault(j, {}), iota[g], e * y, d)
    piv = _Columns(d)
    for j in sorted(cols):
        piv.insert(j, cols[j])
    gamma: dict = {}
    lossy, weights, axes = [], [], []
    rows: dict = {}
    for k in range(no):
        L = nd + k
        beta: dict = {}
        for g, e in et.items():
            y = data.img[g].get(L, 0)
            if y:
                _add(beta, iota[g], -e * y, d)
        P = piv.solve(beta)
        if P is None:
            lossy.append(True)
            weights.append(None)
            axes.append(None)
            continue
        lossy.append(False)
        weights.append(dict(sorted(P.items())))
        row: dict = {}
        exps = {}
        for g, e in et.items():
            img = data.img[g]
            w = img.get(L, 0) + sum(c * img.get(j, 0) for j, c in P.items())
            w %= d
            if w:
                exps[g] = e * w % d
                _add(row, data.phi[g], -e * w, d)
        assert not any(j < nd for j in row), "the corrected readout has a Z on a detector"
        axes.append(dict(sorted(exps.items())))
        rows[L] = row
    for L, row in rows.items():
        for c, y in row.items():
            gamma.setdefault(L, {})[c] = y
            gamma.setdefault(c, {})[L] = y
    K = Correction(gamma, {})
    # The frame of each observable that is not lossy: J_k . x is fixed, and x_L = J_k . x - P_k . s.
    base = law(data, hyp, K)
    frame: dict = {}
    for k in range(no):
        if lossy[k]:
            continue
        L = nd + k
        value = base.offset.get(L, 0)
        for j, c in weights[k].items():
            value += c * (base.offset.get(j, 0) - int(syndrome[j]))
        value %= d
        if value:
            frame[L] = -value % d
    lossy_obs = [k for k in range(no) if lossy[k]]
    if lossy_obs:
        g = given(data, law(data, hyp, Correction(gamma, frame)), syndrome)
        if not g.outside:
            ref = [hyp.F.get(nd + k, 0) for k in range(no)]
            point = lex_point(data, g, ref)
            for k in lossy_obs:
                if point[k]:
                    frame[nd + k] = -point[k] % d
    phase = [None] * no
    for k in range(no):
        if axes[k] is not None:
            diag = gamma.get(nd + k, {}).get(nd + k, 0)
            signs = sum(data.phase[g] * e for g, e in axes[k].items())
            # At q = 2 the phase is in units of i (section 20.4): S^dag X S = -i X Z gives -Gamma_kk,
            # and each sign b'_g of an odd axis gives 2.
            phase[k] = (2 * (signs % 2) - diag) % 4 if d == 2 else (signs - diag * data.inv2) % d
    return Optimal(Correction(gamma, frame), lossy, list(piv.pivots), weights, axes, phase)


class R2b(NamedTuple):
    """
    The "r2b" correction of a hypothesis for a syndrome.

    Attributes:
        late (dict): {late axis: shift}, the shifts of the late axes by the Pauli at t_c (minus the
            hypothesis' totals on them).
        applied (bool): Whether the Pauli is applied: the hypothesis rotates the late axes and the
            guard lets it.
        prediction (list): The predicted observable values.
        withheld (bool): Whether the hypothesis rotates the late axes but the guard holds the
            Pauli back. A shot whose hypothesis has no late rotation is neither applied nor
            withheld (xtim's action "none").
    """

    late: dict
    applied: bool
    prediction: list
    withheld: bool = False


def late_rotation(data: _Data, hyp: Composite, late_axes) -> bool:
    """
    Whether the hypothesis rotates the late axes: the exponents eta_g of its late axes, summed
    over the late axes with the same operator (the same phi_g and b'_g), are not all 0 (mod q,
    and mod 4 at q = 2). Late axes with the same operator are one axis of xtim, so a `T` and a
    `T_INV` after t_c that undo each other rotate nothing.
    """
    mod = 4 if data.d == 2 else data.d
    groups: dict = {}
    late = {g: t for g, t in hyp.T.items() if g in late_axes}
    for g, e in eta(data, Composite({}, late, {})).items():
        key = (tuple(sorted(data.phi[g].items())), data.phase[g])
        groups[key] = (groups.get(key, 0) + e) % mod
    return any(groups.values())


def r2b(data: _Data, hyp: Composite, syndrome, late_axes) -> R2b:
    """
    The "r2b" correction (section 20 of `MAGIC.md`): the Pauli at t_c that undoes the late rotation.

    The hypothesis' totals T_g on the late axes are cancelled by a Pauli at t_c with the shifts
    -T_g there. The Pauli acts when the hypothesis rotates the late axes (`late_rotation`), and
    it is then applied when it does not raise the rank of the observables given the detectors
    (xtim's guard) and withheld otherwise. The prediction is xtim's: the value of the observables
    that the chosen law fixes given the detectors, or the hypothesis' observable flips when it
    fixes none.
    """
    d, nd, no = data.d, data.n_det, data.n_obs
    late = {g: -t % d for g, t in hyp.T.items() if g in late_axes}
    g0 = given(data, law(data, hyp), syndrome)
    applied = withheld = False
    chosen = g0
    if late_rotation(data, hyp, late_axes):
        T1 = dict(hyp.T)
        for g, t in late.items():
            _add(T1, {g: t}, 1, d)
        g1 = given(data, law(data, Composite(hyp.F, T1, hyp.chi)), syndrome)
        if g1.rank <= g0.rank:
            applied = True
            chosen = g1
        else:
            withheld = True
    # xtim's rule: the value of the observables that the chosen law fixes given s, else the
    # hypothesis' observable flips.
    ref = [hyp.F.get(nd + k, 0) for k in range(no)]
    prediction = list(chosen.point) if not chosen.outside and chosen.rank == 0 else ref
    return R2b(late, applied, prediction, withheld)


def score(data: _Data, true: Composite, syndrome, rule: str, hyp: Composite, late_axes=None,
          first_order=None) -> float:
    """
    Pr(observables = prediction | detectors, true faults, correction) for one shot.

    rule is "frame", "r2b" or "optimal".
    """
    d, nd, no = data.d, data.n_det, data.n_obs
    if rule == "frame":
        g = given(data, law(data, hyp), syndrome)
        ref = first_order if first_order is not None else [hyp.F.get(nd + k, 0) for k in range(no)]
        c = list(ref) if g.outside else lex_point(data, g, ref)
        return passes(data, given(data, law(data, true), syndrome), c)
    if rule == "r2b":
        corr = r2b(data, hyp, syndrome, late_axes)
        T = dict(true.T)
        if corr.applied:
            for g, t in corr.late.items():
                _add(T, {g: t}, 1, d)
        return passes(data, given(data, law(data, Composite(true.F, T, true.chi)), syndrome), corr.prediction)
    if rule == "optimal":
        corr = optimal(data, hyp, syndrome)
        return passes(data, given(data, law(data, true, corr.K), syndrome), [0] * no)
    raise ValueError(f"unknown correction rule {rule!r}")


del np
