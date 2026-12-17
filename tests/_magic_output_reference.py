"""
Reference code for exact output fidelity (section 22 of `sdim/tableau/MAGIC.md`). Test support only.

Dict-based and small: every Pauli on the output register is enumerated, and the per-shot law is
evaluated by enumerating the gauge values. It builds the rows of the output Paulis and of every raw
record from two extended circuits (an `M` or an `M_X` on each output qudit at the end), finds an
undo of the output's rotations (rotations about output Paulis that commute with every axis), checks
that the output Paulis deterministic after the undo have full rank and that the record combinations
in the span of the gauge rows of the axes pass (D1), and computes the fidelity of each record
outcome by conditioning the joint law of the records and the undone output stabilizers. The tests
compare it with the dense statevector of `tests/_statevector.py`.
"""
import copy
import itertools

import numpy as np

from sdim.magic import _analyze

from . import _statevector as sv


def lam_of(d):
    return 2 if d == 3 else 1


def inv(a, d):
    return pow(int(a) % d, -1, d)


def num_records(circuit):
    return sum(1 for op in circuit.operations if op.name in ("M", "M_X"))


def extended(circuit, output, kind):
    c = copy.deepcopy(circuit)
    m = num_records(circuit)
    for v in output:
        c.add_gate("M" if kind == "Z" else "M_X", v)
    for i in range(m + len(output)):
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{i}]")
    return c


def addto(a, b, s, d):
    for k, v in b.items():
        a[k] = (a.get(k, 0) + s * v) % d
        if a[k] == 0:
            del a[k]
    return a


def lin(terms, d):
    out = {}
    for s, row in terms:
        addto(out, row, s, d)
    return out


class Rows:
    """Rows of the circuit: axes, record targets, output generator targets, fault probes."""

    def __init__(self, circuit, output, faults_at):
        self.d = d = circuit.dimension
        self.lam = lam_of(d)
        self.output = list(output)
        self.n_rec = num_records(circuit)
        an = {}
        sw = {}
        for kind in "ZX":
            ext = extended(circuit, output, kind)
            a = _analyze(ext, compress=False, check=False, chains=False)
            an[kind] = a
            sw[kind] = a._sweep
        self.an = an
        a = an["Z"]
        self.n_det = a.num_detectors
        n_obs_orig = a.num_observables - self.n_rec - len(output)
        self.first_rec = self.n_det + n_obs_orig
        self.first_out = self.first_rec + self.n_rec
        self.n_axes = a.num_axes
        self.sign = [int(s) for s in a.axis_sign]
        self.b = [int(x) for x in a.axis_phase]
        self.axis_instruction = [int(x) for x in a.axis_instruction]

        def key(an_, k):
            return an_.gauge_event(k)

        self.kappa = [{key(a, k): v for k, v in a.kappa(g).items()} for g in range(self.n_axes)]
        # img over named targets
        self.img = []
        for g in range(self.n_axes):
            row = {}
            for kind in "ZX":
                aa = an[kind]
                for j, v in aa.img(g).items():
                    name = self.name(j, kind)
                    if name is not None:
                        row[name] = v
            self.img.append(row)
        self.zeta = {}
        self.phase = {}
        for kind in "ZX":
            aa = an[kind]
            for j in range(aa.num_targets):
                name = self.name(j, kind)
                if name is None or name in self.zeta:
                    continue
                self.zeta[name] = {key(aa, k): v for k, v in aa.zeta(j).items()}
                self.phase[name] = int(aa.target_phase[j])
        # fault probes: faults_at = list of (after_instruction, qudit)
        self.faults_at = list(faults_at)
        self.unit = {}
        for kind in "ZX":
            s = sw[kind]
            ops = np.searchsorted(s.instruction, [t for t, _ in faults_at], side="right") - 1
            probe_op = np.repeat(ops, 2)
            probe_q = np.repeat([q for _, q in faults_at], 2)
            probe_k = np.tile([0, 1], len(faults_at))
            ptr, tgt, val, _, _ = s.run(probe_op, probe_q, probe_k)
            n_real = an[kind].num_targets
            for p in range(len(probe_op)):
                loc, pk = divmod(p, 2)
                tgts = {}
                for e in range(ptr[p], ptr[p + 1]):
                    t, v = int(tgt[e]), int(val[e])
                    if t >= n_real:
                        tgts[("axis", t - n_real)] = v
                    else:
                        name = self.name(t, kind)
                        if name is not None:
                            tgts[name] = v
                cur = self.unit.setdefault((loc, pk), {})
                cur.update(tgts)

    def name(self, j, kind):
        if j < self.n_det:
            return ("det", j)
        if j < self.first_rec:
            return ("obs", j - self.n_det)
        if j < self.first_out:
            return ("rec", j - self.first_rec)
        return (kind, self.output[j - self.first_out])

    # O-Pauli w given as {qudit: (x, z)} -> combination of output generator targets
    def out_terms(self, w):
        d = self.d
        terms = []
        for v, (x, z) in w.items():
            if z % d:
                terms.append((z % d, ("Z", v)))
            if x % d:
                terms.append(((-x) % d, ("X", v)))
        return terms

    def fault_row(self, faults):
        """faults: list of (loc index, x, z). Returns dict over names (targets and ("axis", g))."""
        d = self.d
        out = {}
        for loc, x, z in faults:
            addto(out, self.unit.get((loc, 0), {}), x, d)
            addto(out, self.unit.get((loc, 1), {}), z, d)
        return out


def symp(w1, w2, d):
    """[w1, w2] = z1.x2 - x1.z2 for O-Paulis as {q: (x, z)}."""
    s = 0
    for q, (x1, z1) in w1.items():
        x2, z2 = w2.get(q, (0, 0))
        s += z1 * x2 - x1 * z2
    return s % d


class Target:
    """A Pauli target: zeta, phase, img over axes (list or dict g->value), fault response."""

    def __init__(self, zeta, phase, img):
        self.zeta, self.phase, self.img = zeta, phase, img


def out_target(R, w, undo):
    """The O-Pauli target w: zeta, phase, img over circuit axes and undo axes."""
    d = R.d
    terms = R.out_terms(w)
    zeta = lin([(c, R.zeta[n]) for c, n in terms], d)
    phase = sum(c * R.phase[n] for c, n in terms) % d
    img = {}
    for g in range(R.n_axes):
        v = sum(c * R.img[g].get(n, 0) for c, n in terms) % d
        if v:
            img[("c", g)] = v
    for k, (wk, sk) in enumerate(undo):
        v = symp(w, wk, d)  # [o, v_k]
        if v:
            img[("u", k)] = v
    return Target(zeta, phase, img)


def axes_list(R, undo):
    """All axes: circuit axes and undo axes, as dict name -> (sigma, b, kappa)."""
    d = R.d
    ax = {}
    for g in range(R.n_axes):
        ax[("c", g)] = (R.sign[g], R.b[g], R.kappa[g])
    for k, (wk, sk) in enumerate(undo):
        t = out_target(R, wk, [])
        ax[("u", k)] = (-sk, t.phase, t.zeta)
    return ax


def outer_add(M, row, s, d):
    for a, va in row.items():
        for b, vb in row.items():
            M[(a, b)] = (M.get((a, b), 0) + s * va * vb) % d
            if M[(a, b)] == 0:
                del M[(a, b)]


def determinism(R, ax, tgt):
    """(deterministic, value) for a target, section 7 of MAGIC.md."""
    d, lam = R.d, R.lam
    s = {h: (-v) % d for h, v in tgt.img.items()}
    D1 = {}
    rhs = {}
    for h, sh in s.items():
        sig, b, kap = ax[h]
        outer_add(D1, kap, sig * sh, d)
        coef = lam * sig * sh * ((b + sh * inv(2, d)) % d)
        addto(rhs, kap, coef, d)
    if D1:
        return False, None
    if lin([(1, tgt.zeta), (-1, rhs)], d):
        return False, None
    if d >= 5:
        r = tgt.phase
        for h, sh in s.items():
            sig, b, _ = ax[h]
            r += sig * (sh ** 3 * inv(12, d) - sh * b * b * inv(2, d))
        return True, r % d
    r = tgt.phase
    cube = 0
    for h, sh in s.items():
        sig, b, _ = ax[h]
        r -= sig * sh * (1 + b * b)
        cube += sig * sh ** 3
    cube %= 9
    assert cube % 3 == 0
    return True, (r - cube // 3) % 3


def all_paulis(output, d):
    for xs in itertools.product(range(d), repeat=2 * len(output)):
        yield {v: (xs[2 * i], xs[2 * i + 1]) for i, v in enumerate(output)}


def is_identity(w, d):
    return all(x % d == 0 and z % d == 0 for x, z in w.values())


def rref(rows, d, order=None):
    """Row-reduce dict rows; returns list of (pivot, row) with pivot entries 1."""
    basis = []
    for row in rows:
        r = dict(row)
        for p, br in basis:
            if p in r:
                addto(r, br, -r[p], d)
        if not r:
            continue
        keys = sorted(r, key=order) if order else sorted(r)
        p = keys[0]
        c = inv(r[p], d)
        r = {k: v * c % d for k, v in r.items()}
        for i, (p2, br) in enumerate(basis):
            if p in br:
                basis[i] = (p2, addto(dict(br), r, -br[p], d))
        basis.append((p, r))
    return basis


def reduce(row, basis, d):
    r = dict(row)
    for p, br in basis:
        if p in r:
            addto(r, br, -r[p], d)
    return r


def localize(R, verbose=False):
    """Undo axes: list of (O-Pauli w, sign) such that the cubic form of the circuit equals the one of the undo."""
    d = R.d
    n = R.n_axes
    cols = sorted({k for g in range(n) for k in R.kappa[g]}, key=str)
    idx = {k: i for i, k in enumerate(cols)}
    K = len(cols)
    # N_C: n with sum_g sigma_g (kappa_g.n) kappa_g kappa_g^T = 0. Linear map n -> symmetric matrix.
    eqs = {}
    for g in range(n):
        kap = R.kappa[g]
        for a, va in kap.items():
            for b, vb in kap.items():
                row = eqs.setdefault((a, b), {})
                for c, vc in kap.items():
                    addto(row, {idx[c]: 1}, R.sign[g] * va * vb * vc, d)
    # null space of the equations over Z_d^K
    basis = rref(list(eqs.values()), d)
    pivots = {p for p, _ in basis}
    free = [i for i in range(K) if i not in pivots]
    null = []
    for f in free:
        vec = {f: 1}
        for p, br in basis:
            if f in br:
                vec[p] = (-br[f]) % d
        null.append(vec)
    # output-seen columns
    seen = set()
    for w in [{v: (1, 0)} for v in R.output] + [{v: (0, 1)} for v in R.output]:
        seen |= set(out_target(R, w, []).zeta)
    # directions in N_C that some kappa sees: reduce with pivots preferring unseen columns
    order = lambda i: (cols[i] in seen, i)  # noqa: E731
    nb = rref(null, d, order=order)
    proj = []
    for g in range(n):
        kv = {idx[k]: v for k, v in R.kappa[g].items()}
        # kappa o P: kappa - sum_i (kappa.n_i) e_{p_i}
        out = dict(kv)
        for p, vec in nb:
            dot = sum(kv.get(i, 0) * vec[i] for i in vec) % d
            if dot:
                addto(out, {p: 1}, -dot, d)
        proj.append({cols[i]: v for i, v in out.items()})
    # merge equal functionals
    merged = {}
    for g in range(n):
        if not proj[g]:
            continue
        keyf = tuple(sorted(proj[g].items(), key=str))
        merged[keyf] = (merged.get(keyf, 0) + R.sign[g])
    undo = []
    comm = [w for w in all_paulis(R.output, d)
            if not is_identity(w, d) and not out_target(R, w, []).img]
    for keyf, W in merged.items():
        if W % d == 0 and d != 3:
            continue
        target = dict(keyf)
        found = None
        for w in comm:
            if out_target(R, w, []).zeta == target:
                found = w
                break
        if found is None:
            if verbose:
                print("no O-Pauli for functional", target)
            return None
        undo.append((found, W))
    return undo


def output_stabilizers(R, undo):
    d = R.d
    ax = axes_list(R, undo)
    stabs = []
    for w in all_paulis(R.output, d):
        if is_identity(w, d):
            continue
        ok, val = determinism(R, ax, out_target(R, w, undo))
        if ok:
            stabs.append((w, val))
    return stabs


def gen_basis(stabs, output, d):
    """Pick independent generators (as label vectors) from the list of stabilizers."""
    rows = []
    chosen = []
    for w, val in stabs:
        vec = {}
        for i, v in enumerate(output):
            x, z = w[v]
            if x:
                vec[2 * i] = x
            if z:
                vec[2 * i + 1] = z
        r = reduce(vec, rref(rows, d), d)
        if r:
            rows.append(vec)
            chosen.append((w, val))
    return chosen


# ----------------------------------------------------------------------------- per shot
def kernel_basis(rows, ncols, d):
    """Basis of {delta in Z_d^ncols : row . delta = 0 for every row}; rows are dicts over column indices."""
    basis = rref(rows, d)
    pivots = {p for p, _ in basis}
    out = []
    for f in range(ncols):
        if f in pivots:
            continue
        vec = {f: 1}
        for p, br in basis:
            if f in br:
                vec[p] = (-br[f]) % d
        out.append(vec)
    return out


def dot(a, b, d):
    return sum(v * b.get(k, 0) for k, v in a.items()) % d


class Model:
    def __init__(self, R, undo, gens):
        self.R, self.undo, self.gens = R, undo, gens
        d = R.d
        self.ax = axes_list(R, undo)
        self.V = [out_target(R, w, undo) for w, _ in gens]
        self.rV = [val for _, val in gens]
        self.recs = []
        for i in range(R.n_rec):
            name = ("rec", i)
            img = {("c", g): R.img[g][name] for g in range(R.n_axes) if R.img[g].get(name)}
            self.recs.append(Target(R.zeta[name], R.phase[name], img))
        self.cols = sorted({k for h in self.ax for k in self.ax[h][2]}
                           | {k for t in self.V + self.recs for k in t.zeta}, key=str)
        self.d = d

    def totals(self, faults):
        R, d = self.R, self.d
        row = R.fault_row(faults)
        T = {}
        for g in range(R.n_axes):
            v = row.get(("axis", g), 0) % d
            if v:
                T[("c", g)] = v
        for k, (wk, _) in enumerate(self.undo):
            v = sum(c * row.get(n, 0) for c, n in R.out_terms(wk)) % d
            if v:
                T[("u", k)] = v
        FV = [sum(c * row.get(n, 0) for c, n in R.out_terms(w)) % d for w, _ in self.gens]
        Frec = [row.get(("rec", i), 0) % d for i in range(R.n_rec)]
        return T, FV, Frec

    def linear(self, tgt, T):
        """M_j = zeta'_j + lam sum_h sigma_h T_h img_hj kappa_h, as dict over columns."""
        d, lam = self.d, self.R.lam
        out = dict(tgt.zeta)
        for h, v in tgt.img.items():
            sig, b, kap = self.ax[h]
            addto(out, kap, lam * sig * v * (b + T.get(h, 0)), d)
        return out

    def offset(self, tgt, r, F, T):
        d, lam = self.d, self.R.lam
        x = r + F
        for h, v in tgt.img.items():
            sig, b, _ = self.ax[h]
            t = T.get(h, 0)
            x += lam * sig * t * (t * inv(2, d) + b) * v
        return x % d

    def random_value(self, tgt):
        """Noiseless value at u = 0 of a random target, q >= 5."""
        d = self.d
        r = tgt.phase
        for h, v in tgt.img.items():
            sig, b, _ = self.ax[h]
            s = (-v) % d
            r -= sig * s * b * b * inv(2, d)
        return r % d

    def law(self, faults, correction=None):
        """{records tuple: F} by enumerating the gauge u (small only), plus the probability of each record."""
        d = self.d
        T, FV, Frec = self.totals(faults)
        cidx = {k: i for i, k in enumerate(self.cols)}
        MV = [{cidx[k]: v for k, v in self.linear(t, T).items()} for t in self.V]
        Mr = [{cidx[k]: v for k, v in self.linear(t, T).items()} for t in self.recs]
        ker = kernel_basis(Mr, len(self.cols), d)
        GY = rref([{a: dot(MV[a], kv, d) for a in range(len(MV)) if dot(MV[a], kv, d)} for kv in ker], d)
        rho = len(GY)
        x0V = [self.offset(t, 0, FV[a], T) for a, t in enumerate(self.V)]
        x0r = [self.offset(t, self.random_value(t), Frec[i], T) for i, t in enumerate(self.recs)]
        shift = [0] * len(self.V)
        if correction is not None:
            shift = [symp(w, correction, d) for w, _ in self.gens]  # [V, c]
        out = {}
        K = len(self.cols)
        for u in itertools.product(range(d), repeat=K):
            ud = {i: x for i, x in enumerate(u) if x}
            V = [(x0V[a] + dot(MV[a], ud, d)) % d for a in range(len(MV))]
            need = {a: (-V[a] - shift[a]) % d for a in range(len(MV)) if (-V[a] - shift[a]) % d}
            F = d ** -rho if not reduce(need, GY, d) else 0.0
            rec = tuple((x0r[i] + dot(Mr[i], ud, d)) % d for i in range(len(Mr)))
            p, f = out.get(rec, (0.0, None))
            if f is not None and abs(f - F) > 1e-12:
                raise AssertionError(f"F not constant on a record class: {f} vs {F}")
            out[rec] = (p + d ** -K, F)
        return out, rho


# ----------------------------------------------------------------------------- statevector
def partial_trace_keep(psi, keep, n, d):
    t = np.moveaxis(psi, keep, list(range(len(keep))))
    m = t.reshape(d ** len(keep), -1)
    return m @ m.conj().T


def noiseless_output(circuit, output):
    d, n = circuit.dimension, circuit.num_qudits
    phis = []
    for w, rec, psi in sv.branches(circuit, with_noise=False):
        rho = partial_trace_keep(psi, list(output), n, d)
        vals, vecs = np.linalg.eigh(rho)
        if vals[-1] < 1 - 1e-9:
            return None
        phis.append(vecs[:, -1])
    phi = phis[0]
    for p in phis[1:]:
        if abs(abs(np.vdot(phi, p)) - 1) > 1e-9:
            return None
    return phi


def sv_law(circuit, output, phi, faults, correction=None):
    d, n = circuit.dimension, circuit.num_qudits
    acc = {}
    for w, rec, psi in sv.branches(circuit, faults=faults, with_noise=False):
        rho = partial_trace_keep(psi, list(output), n, d)
        if correction is not None:
            P = np.ones((1, 1))
            for v in output:
                x, z = correction.get(v, (0, 0))
                P = np.kron(P, sv.pauli_matrix(d, x, z))
            rho = P @ rho @ P.conj().T
        f = float(np.real(np.vdot(phi, rho @ phi)))
        p, fw = acc.get(rec, (0.0, 0.0))
        acc[rec] = (p + w, fw + w * f)
    return {rec: (p, fw / p) for rec, (p, fw) in acc.items()}


def localize2(R, compare_projected=True):
    """Undo axes: projected functionals merged; a group is undone when an O-Pauli commuting with every axis has that gauge row."""
    d = R.d
    n = R.n_axes
    cols = sorted({k for g in range(n) for k in R.kappa[g]}, key=str)
    idx = {k: i for i, k in enumerate(cols)}
    K = len(cols)
    eqs = {}
    for g in range(n):
        kap = R.kappa[g]
        for a, va in kap.items():
            for b, vb in kap.items():
                row = eqs.setdefault((a, b), {})
                for c, vc in kap.items():
                    addto(row, {idx[c]: 1}, R.sign[g] * va * vb * vc, d)
    basis = rref(list(eqs.values()), d)
    pivots = {p for p, _ in basis}
    null = []
    for f in range(K):
        if f in pivots:
            continue
        vec = {f: 1}
        for p, br in basis:
            if f in br:
                vec[p] = (-br[f]) % d
        null.append(vec)
    seen = set()
    for w in [{v: (1, 0)} for v in R.output] + [{v: (0, 1)} for v in R.output]:
        seen |= set(out_target(R, w, []).zeta)
    order = lambda i: (cols[i] in seen, i)  # noqa: E731
    nb = rref(null, d, order=order)

    def project(row):
        kv = {idx[k]: v for k, v in row.items() if k in idx}
        extra = {k: v for k, v in row.items() if k not in idx}
        out = dict(kv)
        for p, vec in nb:
            dt = sum(kv.get(i, 0) * vec[i] for i in vec) % d
            if dt:
                addto(out, {p: 1}, -dt, d)
        res = {cols[i]: v for i, v in out.items()}
        res.update(extra)
        return res

    merged = {}
    for g in range(n):
        pg = project(R.kappa[g])
        if not pg:
            continue
        keyf = tuple(sorted(pg.items(), key=str))
        merged[keyf] = merged.get(keyf, 0) + R.sign[g]
    comm = [w for w in all_paulis(R.output, d) if not is_identity(w, d) and not out_target(R, w, []).img]
    undo = []
    for keyf, W in merged.items():
        if (d != 3 and W % d == 0) or (d == 3 and W % 3 == 0):
            continue
        target = dict(keyf)
        for w in comm:
            z = out_target(R, w, []).zeta
            if (project(z) if compare_projected else z) == target:
                undo.append((w, W))
                break
    return undo


def verify(R, undo):
    """(ok, gens, reason): n_O deterministic O-Paulis after the undo, and D1 for every record."""
    d = R.d
    gens = gen_basis(output_stabilizers(R, undo), R.output, d)
    if len(gens) < len(R.output):
        return False, gens, "output"
    ax = axes_list(R, undo)
    span = rref([ax[h][2] for h in ax], d)
    # records reduced modulo the span of the axes' gauge rows, with their combination tracked
    rows = []
    for i in range(R.n_rec):
        z = reduce(R.zeta[("rec", i)], span, d)
        rows.append(addto(dict(z), {("J", i): 1}, 1, d))
    basis = rref(rows, d, order=lambda k: (k[0] == "J", str(k)))
    J1 = [{k[1]: v for k, v in r.items()} for p, r in basis if p[0] == "J"]
    for J in J1:
        D1 = {}
        for g in range(R.n_axes):
            v = sum(c * R.img[g].get(("rec", i), 0) for i, c in J.items()) % d
            if v:
                sig, b, kap = ax[("c", g)]
                outer_add(D1, kap, sig * (-v), d)
        if D1:
            return False, gens, "record"
    return True, gens, ""
