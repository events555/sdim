"""
The output register of a Clifford+T circuit and the exact fidelity of its state (section 22 of
`sdim/tableau/MAGIC.md`).

An output register is a list of qudits that the circuit leaves unmeasured: the state that the
circuit prepares. `compile_fidelity` takes a circuit with noise and its output register and returns
an `OutputFidelity`, whose `evaluate` gives, for every shot, the fidelity of the output with the
noiseless output, exactly. The fidelity of a shot is `q**-rho` or 0 (Theorem 22.3 of the note):
after the rotations of the output are undone, a noisy shot leaves a Clifford error on a stabilizer
state. The helpers `output_candidates`, `output_is_deterministic` and `output_state` describe the
noiseless output, and `correction_from_observables` turns a decoder's predicted observable flips
into a Pauli correction on the output.

The names follow xtim's (`OUTPUT_QUBITS`, `RecordFidelity`, `output_state`, ...) where they fit, and
every refusal is a `MagicCircuitError` whose code is xtim's name (`RF_NO_OUTPUT`,
`RF_RECORD_ON_OUTPUT`, `RF_OUTPUT_NOT_STRICT`, `RF_OUTPUT_MEASURED`, `RF_OUTPUT_UNDECIDED`,
`RF_OUTPUT_NOT_DETERMINISTIC`, `RF_CORRECTION_OFF_OUTPUT`).

How it works. Two backward sweeps of `sdim.magic` read the Paulis Z and X**-1 of every output qudit
at the end of the circuit as extra targets, in two copies of the circuit with an `M` or an `M_X`
of each output qudit appended. Every Pauli on the output is a combination of these targets, so its
rows (its shift of every axis, its gauge row, its phase and its response to every unit fault) are
combinations of theirs. The Pauli stabilizers of the output are the kernel of the linear map
(22.1) of the note. When they do not fix the output, rotations about output Paulis that commute
with every axis undo its magic (section 22.3), and the Paulis that the undone output fixes are its
stabilizers V_k. The circuit followed by the undo is the extended circuit, and its model, with the
detectors and observables of the circuit as detectors and the V_k as observables, gives the
fidelity of a shot by Proposition 14.1: `ExactCorrector` with the faults of the shot as the
hypothesis and the reference prediction 0.

Cost. The sweeps cost what the sweep of `sdim.magic` costs, with 2 n_O more targets. The kernel and
the undo are eliminations over 2 n_O unknowns and the gauge columns of the axes that the output
sees. A shot costs what `ExactCorrector.correct` costs for its faults. Nothing depends on q: every
number is a residue below q < 2**31 and every inverse is a modular inverse.
"""

from __future__ import annotations

import copy
import operator
from typing import NamedTuple

import numpy as np

from .circuit import Circuit
from .gatedata import parse_pauli_product

_M_GATES = ("M", "M_X")
_ANNOTATIONS = ("DETECTOR", "LOGICAL_OBSERVABLE", "TICK", "OUTPUT_QUBITS", "DECISION", "I")


def _magic():
    from . import magic
    return magic


def _error(code: str, message: str):
    return _magic().MagicCircuitError(code, message)


# ------------------------------------------------------------------------------------- sparse rows
def _add(target: dict, source: dict, scale: int, d: int) -> dict:
    """target += scale * source, mod d, in place. Returns target."""
    if scale % d == 0:
        return target
    for k, v in source.items():
        y = (target.get(k, 0) + scale * v) % d
        if y:
            target[k] = y
        else:
            target.pop(k, None)
    return target


def _combine(rows: list, coefficients, d: int) -> dict:
    out: dict = {}
    for c, row in zip(coefficients, rows):
        _add(out, row, int(c), d)
    return out


def _csr_row(ptr, idx, val, i) -> dict:
    a, b = int(ptr[i]), int(ptr[i + 1])
    return dict(zip(idx[a:b].tolist(), val[a:b].tolist()))


class _Echelon:
    """
    An echelon basis of sparse rows over F_q, with the combination of the inserted rows that makes
    each basis row. Rows are dicts {key: value}. `order` maps a key to a sort key: the pivot of a
    row is its smallest key by that order.
    """

    def __init__(self, d: int, order=None):
        self.d = d
        self.order = order or (lambda k: k)
        self.rows: dict = {}
        self.combos: dict = {}

    def reduce(self, row: dict, combo: dict | None = None) -> tuple:
        """The row reduced by the basis (and the combination, with the basis combinations subtracted)."""
        d = self.d
        r = dict(row)
        c = dict(combo) if combo is not None else None
        while r:
            hits = [k for k in r if k in self.rows]
            if not hits:
                break
            p = min(hits, key=self.order)
            f = r[p]
            _add(r, self.rows[p], -f, d)
            if c is not None:
                _add(c, self.combos[p], -f, d)
        return r, c

    def insert(self, row: dict, combo: dict | None = None):
        """Inserts a row. Returns (pivot, None) when it was independent, else (None, combination giving 0)."""
        d = self.d
        r, c = self.reduce(row, combo if combo is not None else {})
        if not r:
            return None, c
        p = min(r, key=self.order)
        inv = pow(r[p], -1, d)
        r = {k: v * inv % d for k, v in r.items()}
        c = {k: v * inv % d for k, v in c.items()}
        self.rows[p] = r
        self.combos[p] = c
        return p, None


def _kernel(columns: list, d: int) -> list:
    """A basis of {c : sum_a c_a columns[a] = 0}, as dicts {a: c_a}."""
    ech = _Echelon(d, order=repr)
    out = []
    for a, col in enumerate(columns):
        p, dep = ech.insert(col, {a: 1})
        if p is None:
            out.append(dep)
    return out


def _solve(columns: list, rhs: dict, d: int):
    """One c with sum_a c_a columns[a] = rhs, as a dict, or None."""
    ech = _Echelon(d, order=repr)
    for a, col in enumerate(columns):
        ech.insert(col, {a: 1})
    r, c = ech.reduce(rhs, {})
    if r:
        return None
    return {a: (-v) % d for a, v in c.items()}


def _symplectic(u: dict, v: dict, d: int) -> int:
    """[u, v] = z_u . x_v - x_u . z_v for labels {qudit: (x, z)}."""
    s = 0
    for q, (x1, z1) in u.items():
        x2, z2 = v.get(q, (0, 0))
        s += z1 * x2 - x1 * z2
    return s % d


# --------------------------------------------------------------------------------------- the circuit
def _num_records(circuit: Circuit) -> int:
    return sum(1 for op in circuit.operations if op.name in _M_GATES)


def _registers(circuit: Circuit) -> dict:
    out = {}
    for op in circuit.operations:
        if op.name == "OUTPUT_QUBITS":
            params = op.params or {}
            out[params.get("name", "")] = [int(q) for q in params.get("qudits", ())]
    return out


def _output_qudits(circuit: Circuit, output, name) -> list:
    """The output register: the list given, or the circuit's declared register."""
    n = circuit.num_qudits
    if output is None:
        regs = _registers(circuit)
        if name is not None:
            if name not in regs:
                raise _error("RF_NO_OUTPUT", f"the circuit declares no OUTPUT_QUBITS register named {name!r}"
                             + (f"; it declares {sorted(regs)}" if regs else ""))
            output = regs[name]
        elif len(regs) == 1:
            output = next(iter(regs.values()))
        elif not regs:
            raise _error("RF_NO_OUTPUT", "the circuit declares no output register: add OUTPUT_QUBITS name q... or "
                         "pass output=[...]")
        else:
            raise _error("RF_NO_OUTPUT", f"the circuit declares {len(regs)} output registers ({sorted(regs)}); "
                         "choose one with name=")
    qudits = []
    for q in output:
        if isinstance(q, bool) or not hasattr(q, "__index__"):
            raise TypeError(f"output qudits must be integers, not {q!r}")
        q = operator.index(q)
        if not -n <= q < n:
            raise ValueError(f"malformed output register: qudit {q} is not a qudit of the circuit ({n} qudits)")
        qudits.append(q % n)
    if not qudits:
        raise _error("RF_NO_OUTPUT", "the output register is empty")
    if len(set(qudits)) != len(qudits):
        raise ValueError(f"malformed output register: a qudit is listed twice in {list(output)}")
    return qudits


def _measured_qudits(circuit: Circuit) -> dict:
    """{qudit: [instruction indices of M and M_X on it]}."""
    n = circuit.num_qudits
    out: dict = {}
    for i, op in enumerate(circuit.operations):
        if op.name in _M_GATES:
            out.setdefault(int(op.qudit_index) % n, []).append(i)
    return out


def _extended_copy(circuit: Circuit, output: list, kind: str) -> Circuit:
    """The circuit with an M (kind "Z") or an M_X (kind "X") of every output qudit appended, read as observables."""
    c = copy.deepcopy(circuit)
    first = _num_records(circuit)
    for v in output:
        c.add_gate("M" if kind == "Z" else "M_X", v)
    for i in range(len(output)):
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{first + i}]")
    return c


# ----------------------------------------------------------------------------------- the rows
class _Rows:
    """
    The rows of the circuit's axes, of its detectors and observables, and of the output targets
    Z_v and X_v**-1 at the end (generators a = 2 i for Z of output qudit i and 2 i + 1 for X**-1),
    from two sweeps. Gauge columns are the raw events, matched between the two sweeps.
    """

    def __init__(self, circuit: Circuit, output: list):
        m = _magic()
        self.circuit = circuit
        self.output = list(output)
        n_o = len(output)
        self.n_o = n_o
        res = {}
        for kind in "ZX":
            ext = _extended_copy(circuit, output, kind)
            res[kind] = m._analyze(ext, compress=False, check=False, noise=True, chains=True)
        an_z, faults_z = res["Z"]
        an_x, faults_x = res["X"]
        self.an_z, self.an_x = an_z, an_x
        self.faults_z, self.faults_x = faults_z, faults_x
        d = an_z.dimension
        self.d = d
        self.lam = an_z.lam
        self.n_det = an_z.num_detectors
        self.n_real = an_z.num_targets          # detectors, observables, then the n_O output targets
        self.n_obs = self.n_real - self.n_det - n_o
        self.n_axes = an_z.num_axes
        if not (np.array_equal(an_z.axis_sign, an_x.axis_sign) and np.array_equal(an_z.axis_parent, an_x.axis_parent)):
            raise RuntimeError("the two sweeps disagree on the axes")
        # Gauge columns, matched by their event.
        keys = {}
        self.col_maps = {}
        for kind, an in (("Z", an_z), ("X", an_x)):
            mp = np.empty(an.num_gauge_columns, dtype=np.int64)
            for k in range(an.num_gauge_columns):
                key = (int(an.gauge_kind[k]), int(an.gauge_instruction[k]), int(an.gauge_qudit[k]))
                mp[k] = keys.setdefault(key, len(keys))
            self.col_maps[kind] = mp
        self.col_keys = list(keys)
        self.n_cols = len(keys)
        mz = self.col_maps["Z"]
        # Circuit axes: weight, phase, parent, chain rows kappa~ (raw columns), img over detectors and observables.
        self.weight = an_z.axis_sign.astype(np.int64)
        self.phase = (an_z.axis_phase % d).astype(np.int64)
        self.parent = an_z.axis_parent.astype(np.int64)
        self.kappa_chain = [{int(mz[k]): v for k, v in _csr_row(an_z.kappa_ptr, an_z.kappa_column, an_z.kappa_value,
                                                                g).items()}
                            for g in range(self.n_axes)]
        n_do = self.n_det + self.n_obs
        self.img_do = []
        self.img_gen = []                       # per axis: {generator: value}
        for g in range(self.n_axes):
            row_z = _csr_row(an_z.img_ptr, an_z.img_target, an_z.img_value, g)
            row_x = _csr_row(an_x.img_ptr, an_x.img_target, an_x.img_value, g)
            self.img_do.append({j: v for j, v in row_z.items() if j < n_do})
            gen = {}
            for j, v in row_z.items():
                if j >= n_do:
                    gen[2 * (j - n_do)] = v
            for j, v in row_x.items():
                if j >= n_do:
                    gen[2 * (j - n_do) + 1] = v
            self.img_gen.append(gen)
        # The output targets: gauge row and phase of each generator.
        self.gen_zeta = []
        self.gen_phase = []
        for i in range(n_o):
            for kind, an in (("Z", an_z), ("X", an_x)):
                j = n_do + i
                mp = self.col_maps[kind]
                self.gen_zeta.append({int(mp[k]): v for k, v in _csr_row(an.zeta_ptr, an.zeta_column, an.zeta_value,
                                                                         j).items()})
                self.gen_phase.append(int(an.target_phase[j]) % d)
        # Detector and observable rows (raw columns) and values, for the extended model.
        self.do_zeta = [{int(mz[k]): v for k, v in _csr_row(an_z.zeta_ptr, an_z.zeta_column, an_z.zeta_value,
                                                            j).items()} for j in range(n_do)]
        self.do_phase = an_z.target_phase[:n_do].astype(np.int64)
        self.do_reference = an_z.reference[:n_do].astype(np.int64)
        self._kappa = None

    # labels of output Paulis: {output position i: (x, z)} <-> generator coefficients
    def coefficients(self, label: dict) -> list:
        d = self.d
        c = [0] * (2 * self.n_o)
        for i, (x, z) in label.items():
            c[2 * i] = z % d
            c[2 * i + 1] = (-x) % d
        return c

    def label(self, coefficients) -> dict:
        d = self.d
        out = {}
        for i in range(self.n_o):
            z, xm = coefficients[2 * i] % d, coefficients[2 * i + 1] % d
            if z or xm:
                out[i] = ((-xm) % d, z)
        return out

    def gen_label(self, a: int) -> dict:
        i, kind = divmod(a, 2)
        return {i: (0, 1)} if kind == 0 else {i: (self.d - 1, 0)}

    def kappa(self, g: int) -> dict:
        """kappa_g: the sum of the chain rows of g and of the axes before it on its chain."""
        if self._kappa is None:
            out = []
            d = self.d
            for g2 in range(self.n_axes):
                p = int(self.parent[g2])
                row = dict(out[p]) if p >= 0 else {}
                out.append(_add(row, self.kappa_chain[g2], 1, d))
            self._kappa = out
        return self._kappa[g]


class _Axis(NamedTuple):
    """An axis for the linear algebra of section 22: weight (an integer), phase b, kappa (dict), s over generators (dict)."""

    weight: int
    phase: int
    kappa: dict
    s: dict


def _circuit_axes(rows: _Rows) -> list:
    """
    The axes that act on the output, merged: axes with equal kappa, b and img over the output
    generators add their weights (they act on the output as one rotation, section 15.2). Only axes
    with a non-empty img on the output generators are kept.
    """
    d = rows.d
    groups: dict = {}
    for g in range(rows.n_axes):
        gen = rows.img_gen[g]
        if not gen:
            continue
        kap = rows.kappa(g)
        key = (tuple(sorted(kap.items())), int(rows.phase[g]), tuple(sorted(gen.items())))
        groups[key] = groups.get(key, 0) + int(rows.weight[g])
    out = []
    for (kap, b, gen), w in groups.items():
        s = {a: (-v) % d for a, v in gen}
        out.append(_Axis(w, b, dict(kap), s))
    return out


def _undo_axes(rows: _Rows, undo: list) -> list:
    """The undo rotations T^-w about output labels, as axes."""
    d = rows.d
    out = []
    for label, w in undo:
        c = rows.coefficients(label)
        kap = _combine(rows.gen_zeta, c, d)
        b = sum(ci * p for ci, p in zip(c, rows.gen_phase)) % d
        s = {}
        for a in range(2 * rows.n_o):
            v = _symplectic(label, rows.gen_label(a), d)   # [v', o_a]
            if v:
                s[a] = v
        out.append(_Axis(-w, b, kap, s))
    return out


def _pair_key(k1, k2):
    return (k1, k2) if k1 <= k2 else (k2, k1)


def _deterministic_outputs(rows: _Rows, axes: list) -> list:
    """
    A basis of the kernel (22.1): the output labels whose Weyl operator has the state as an
    eigenvector, as generator coefficient vectors (dicts {a: c_a}).
    """
    d, lam = rows.d, rows.lam
    columns = []
    for a in range(2 * rows.n_o):
        col: dict = {}
        # (D1): sum_g w_g s_g kappa_g kappa_g^T, upper triangle.
        for ax in axes:
            sa = ax.s.get(a, 0)
            w = ax.weight % d
            if not sa or not w:
                continue
            f = w * sa % d
            items = sorted(ax.kappa.items())
            for i, (k1, v1) in enumerate(items):
                for k2, v2 in items[i:]:
                    _add(col, {("D1", k1, k2): v1 * v2 % d}, f, d)
        # linear (D2): zeta - lam sum_g w_g s_g b_g kappa_g.
        for k, v in rows.gen_zeta[a].items():
            _add(col, {("D2", k): v}, 1, d)
        for ax in axes:
            sa = ax.s.get(a, 0)
            w = ax.weight % d
            if not sa or not w:
                continue
            f = (-lam * w * sa % d) * (ax.phase % d) % d
            _add(col, {("D2", k): v for k, v in ax.kappa.items()}, f, d)
        columns.append(col)
    return _kernel(columns, d)


def _value(rows: _Rows, axes: list, coefficients) -> int:
    """The noiseless value r of a deterministic output Pauli (Proposition 22.1, section 7 with weights)."""
    d = rows.d
    c = coefficients
    r = sum(int(ci) * p for ci, p in zip(c, rows.gen_phase)) % d
    if d >= 5:
        inv2, inv12 = pow(2, -1, d), pow(12, -1, d)
        for ax in axes:
            s = sum(int(c[a]) * v for a, v in ax.s.items()) % d
            if s:
                w = ax.weight % d
                r = (r + w * ((s * s % d * s % d * inv12 - s * ax.phase % d * ax.phase % d * inv2) % d)) % d
        return r % d
    plain, ninth = 0, 0
    for ax in axes:
        s = sum(int(c[a]) * v for a, v in ax.s.items()) % 3
        if s:
            plain += ax.weight * s * (1 + ax.phase * ax.phase)
            ninth += ax.weight * (s ** 3)
    ninth %= 9
    if ninth % 3:
        raise RuntimeError("a deterministic output Pauli has a ninth-root phase that is not a cube root of unity")
    return (r - plain - ninth // 3) % 3


def _rref_labels(rows: _Rows, vectors: list) -> list:
    """
    Reduced row echelon form of output labels, X parts before Z parts and qudits in increasing
    order, as generator coefficient lists.
    """
    d = rows.d
    n_o = rows.n_o

    def as_xz(c):
        lab = rows.label(c)
        v = {}
        for i, (x, z) in lab.items():
            if x:
                v[i] = x
            if z:
                v[n_o + i] = z
        return v

    ech = _Echelon(d)
    for c in vectors:
        ech.insert(as_xz(c))
    # fully reduce
    pivots = sorted(ech.rows)
    out_rows = []
    for p in pivots:
        r = dict(ech.rows[p])
        for p2 in pivots:
            if p2 != p and p2 in r:
                _add(r, ech.rows[p2], -r[p2], d)
        out_rows.append(r)
    result = []
    for r in out_rows:
        label = {}
        for k, v in r.items():
            i = k % n_o if k < n_o else k - n_o
            x, z = label.get(i, (0, 0))
            if k < n_o:
                x = v
            else:
                z = v
            label[i] = (x, z)
        result.append(rows.coefficients(label))
    return result


# ------------------------------------------------------------------------------------- the undo
def _find_undo(rows: _Rows, axes: list) -> list:
    """
    An undo (section 22.3): output labels commuting with every axis, with the weights of the
    groups of projected axes that they reproduce. Returns a list of (label, weight).
    """
    d, lam = rows.d, rows.lam
    modulus = 9 if d == 3 else d
    # The net axes of the cubic form: the merged axes with a non-Clifford weight. Axes that do not
    # act on the output are left out: their rotations act on the rest, and the undo does not touch them.
    net = [ax for ax in axes if (lam * ax.weight) % d and ax.kappa]
    if not net:
        return []
    cols = sorted({k for ax in net for k in ax.kappa})
    # N_C: n with sum_g w_g (kappa_g . n) kappa_g kappa_g^T = 0.
    eqs: dict = {}
    for ax in net:
        w = ax.weight % d
        items = sorted(ax.kappa.items())
        for i, (k1, v1) in enumerate(items):
            for k2, v2 in items[i:]:
                row = eqs.setdefault((k1, k2), {})
                f = w * v1 % d * v2 % d
                _add(row, ax.kappa, f, d)
    seen = set()
    for z in rows.gen_zeta:
        seen.update(z)
    ech = _Echelon(d)
    for row in eqs.values():
        ech.insert(row)
    null = []
    for f in cols:
        if f in ech.rows:
            continue
        vec = {f: 1}
        for p, br in ech.rows.items():
            if f in br:
                vec[p] = (-br[f]) % d
        null.append(vec)
    # A basis of N_C in echelon form, pivots first on the columns that no output target reads.
    nb = _Echelon(d, order=lambda k: (k in seen, k))
    for v in null:
        nb.insert(v)
    pivot_rows = list(nb.rows.items())

    def project(row):
        out = dict(row)
        for p, vec in pivot_rows:
            dot = sum(row.get(k, 0) * v for k, v in vec.items()) % d
            if dot:
                _add(out, {p: 1}, -dot, d)
        return out

    groups: dict = {}
    for ax in axes:
        if not ax.kappa:
            continue
        pk = project(ax.kappa)
        if not pk:
            continue
        key = tuple(sorted(pk.items()))
        groups[key] = groups.get(key, 0) + ax.weight
    # Labels that commute with every axis of the circuit.
    comm_rows = []
    for g in range(rows.n_axes):
        gen = rows.img_gen[g]
        if gen:
            comm_rows.append(gen)
    projected_gens = [project(z) for z in rows.gen_zeta]
    undo = []
    for key, w in groups.items():
        w %= modulus
        if (lam * w) % d == 0:
            continue
        target = dict(key)
        # Unknowns c_a: sum_a c_a projected zeta_a = target, sum_a c_a img_{g,a} = 0 for every axis g.
        columns = []
        for a in range(2 * rows.n_o):
            col = {("z", k): v for k, v in projected_gens[a].items()}
            for gi, gen in enumerate(comm_rows):
                if gen.get(a):
                    col[("c", gi)] = gen[a]
            columns.append(col)
        sol = _solve(columns, {("z", k): v for k, v in target.items()}, d)
        if sol is None:
            continue
        c = [sol.get(a, 0) for a in range(2 * rows.n_o)]
        if not any(c):
            continue
        signed = w if w <= modulus // 2 else w - modulus
        undo.append((rows.label(c), signed))
    return undo


# ----------------------------------------------------------------------------- the output analysis
class _Output:
    """
    The output of a circuit: rows, Pauli stabilizers, undo, the V_k and their values (section 22).

    Attributes:
        verdict (str): "strict" when the undone output has n_O deterministic Paulis, else "open".
    """

    def __init__(self, circuit: Circuit, output: list):
        self.rows = rows = _Rows(circuit, output)
        d = rows.d
        self.dimension = d
        axes = _circuit_axes(rows)
        self.circuit_axes = axes
        base = _deterministic_outputs(rows, axes)
        self.stabilizers = _rref_labels(rows, [[v.get(a, 0) for a in range(2 * rows.n_o)] for v in base])
        self.stabilizer_values = [_value(rows, axes, c) for c in self.stabilizers]
        self.undo = []
        self.verdict = "open"
        if len(base) == rows.n_o:
            self.generators = self.stabilizers
            self.verdict = "strict"
        else:
            undo = _find_undo(rows, axes)
            commuting = all(_symplectic(u1, u2, d) == 0 for i, (u1, _) in enumerate(undo) for u2, _ in undo[i + 1:])
            if undo and commuting:
                ext = axes + _undo_axes(rows, undo)
                found = _deterministic_outputs(rows, ext)
                if len(found) == rows.n_o:
                    self.undo = undo
                    self.extended_axes = ext
                    self.generators = _rref_labels(rows, [[v.get(a, 0) for a in range(2 * rows.n_o)] for v in found])
                    self.verdict = "strict"
            if self.verdict != "strict":
                self.generators = self.stabilizers
        ext_axes = axes + _undo_axes(rows, self.undo)
        self.generator_values = [_value(rows, ext_axes, c) for c in self.generators]

    def text(self, coefficients) -> str:
        """The Pauli product text of an output label, in the circuit's qudit indices."""
        rows = self.rows
        label = rows.label(coefficients)
        factors = tuple((rows.output[i], x, z) for i, (x, z) in sorted(label.items(), key=lambda t: rows.output[t[0]]))
        if not factors:
            return "I"
        return parse_pauli_product(factors, rows.d).text


# ------------------------------------------------------------------------------- the extended model
def _check_outputs_unmeasured(circuit: Circuit, output: list) -> None:
    measured = _measured_qudits(circuit)
    bad = [(q, measured[q][0]) for q in output if q in measured]
    if bad:
        q, i = bad[0]
        raise _error("RF_RECORD_ON_OUTPUT", f"output qudit {q} is measured ({circuit.operations[i].name} at instruction "
                     f"{i}). An output qudit must not be measured: move the output to a fresh qudit (RESET and SWAP) "
                     "before the end.")


def _extended_model(out: _Output):
    """
    The model of the extended circuit (section 22.5): detectors are the circuit's detectors and
    observables, observables are the V_k, axes are the circuit's axes and the undo rotations. The
    2 n_O last rows (in a mechanism of probability 0) are the faults X and Z of each output qudit
    after the last instruction, for the correction. Returns a `MagicDetectorErrorModel`.
    """
    m = _magic()
    rows = out.rows
    d = rows.d
    n_o, n_do = rows.n_o, rows.n_det + rows.n_obs
    n_real = n_do + n_o
    n_ax = rows.n_axes
    undo = out.undo
    n_u = len(undo)
    V = [list(c) for c in out.generators]
    U = [rows.coefficients(label) for label, _ in undo]
    vlab = [rows.label(c) for c in V]
    # Axes: img over the targets.
    img_rows = []
    for g in range(n_ax):
        row = dict(rows.img_do[g])
        for k, c in enumerate(V):
            v = sum(int(c[a]) * x for a, x in rows.img_gen[g].items()) % d
            if v:
                row[n_do + k] = v
        img_rows.append(row)
    for label, _ in undo:
        row = {}
        for k in range(n_o):
            v = _symplectic(vlab[k], label, d)          # [o_V, v']
            if v:
                row[n_do + k] = v
        img_rows.append(row)
    kappa_rows = list(rows.kappa_chain) + [_combine(rows.gen_zeta, c, d) for c in U]
    zeta_rows = list(rows.do_zeta) + [_combine(rows.gen_zeta, c, d) for c in V]
    weight = np.concatenate((rows.weight, np.array([-w for _, w in undo], dtype=np.int64)))
    phase = np.concatenate((rows.phase, np.array([sum(int(ci) * p for ci, p in zip(c, rows.gen_phase)) % d
                                                  for c in U], dtype=np.int64)))
    parent = np.concatenate((rows.parent, np.full(n_u, -1, dtype=np.int64)))
    target_phase = np.concatenate((rows.do_phase, np.array([sum(int(ci) * p for ci, p in zip(c, rows.gen_phase)) % d
                                                            for c in V], dtype=np.int64)))
    reference = np.concatenate((rows.do_reference % d, np.array(out.generator_values, dtype=np.int64)))

    # Raw gauge columns of the targets and the axes (row index: target j, or n_real + axis).
    all_rows = zeta_rows + kappa_rows
    col_entries: dict = {}
    for r, row in enumerate(all_rows):
        for k, v in row.items():
            col_entries.setdefault(k, []).append((r, v))
    raw_cols = sorted(col_entries)
    cptr = np.zeros(len(raw_cols) + 1, dtype=np.int64)
    ctgt, cval = [], []
    for i, k in enumerate(raw_cols):
        ent = sorted(col_entries[k])
        ctgt += [r for r, _ in ent]
        cval += [v for _, v in ent]
        cptr[i + 1] = len(ctgt)
    ctgt = np.array(ctgt, dtype=np.int64)
    cval = np.array(cval, dtype=np.int64)
    kept = m._column_basis(cptr, ctgt, cval, d) if len(raw_cols) else np.zeros(0, dtype=np.int64)
    new_col = {raw_cols[int(i)]: n for n, i in enumerate(kept.tolist())}

    def csr(row_list, remap=None):
        ptr = np.zeros(len(row_list) + 1, dtype=np.int64)
        idx, val = [], []
        for i, row in enumerate(row_list):
            items = sorted((remap[k], v) for k, v in row.items() if remap is None or k in remap) if remap is not None \
                else sorted(row.items())
            idx += [k for k, _ in items]
            val += [v for _, v in items]
            ptr[i + 1] = len(idx)
        return ptr, np.array(idx, dtype=np.int64), np.array(val, dtype=np.int64)

    img_ptr, img_tgt, img_val = csr(img_rows)
    kap_ptr, kap_col, kap_val = csr(kappa_rows, new_col)
    zeta_ptr, zeta_col, zeta_val = csr(zeta_rows, new_col)
    keys = [rows.col_keys[raw_cols[int(i)]] for i in kept.tolist()]
    gauge_kind = np.array([k[0] for k in keys], dtype=np.int64)
    gauge_instruction = np.array([k[1] for k in keys], dtype=np.int64)
    gauge_qudit = np.array([k[2] for k in keys], dtype=np.int64)
    an_z = rows.an_z
    end = len(rows.circuit.operations)
    axis_instruction = np.concatenate((an_z.axis_instruction, np.full(n_u, end, dtype=np.int64)))
    axis_qudit = np.concatenate((an_z.axis_qudit, np.array([rows.output[min(lab)] for lab, _ in undo],
                                                            dtype=np.int64)))
    det_labels = list(an_z.detector_labels) + list(an_z.observable_labels[:rows.n_obs])
    analysis = m.MagicAnalysis(
        dimension=d, num_qudits=an_z.num_qudits, num_detectors=n_do, num_observables=n_o,
        detector_labels=det_labels, observable_labels=[out.text(c) for c in V], lam=rows.lam,
        axis_instruction=axis_instruction, axis_qudit=axis_qudit, axis_sign=weight, axis_phase=phase,
        img_ptr=img_ptr, img_target=img_tgt, img_value=img_val,
        kappa_ptr=kap_ptr, kappa_column=kap_col, kappa_value=kap_val,
        zeta_ptr=zeta_ptr, zeta_column=zeta_col, zeta_value=zeta_val,
        target_phase=target_phase, reference=reference, gauge_kind=gauge_kind,
        gauge_instruction=gauge_instruction, gauge_qudit=gauge_qudit, num_gauge_events=len(raw_cols),
        compressed=True, axis_parent=parent)

    # Unit-fault rows of the noise gates over the targets and the axes.
    noise, rp_z, rt_z, rv_z, _ = rows.faults_z
    _, rp_x, rt_x, rv_x, _ = rows.faults_x
    n_probes = len(rp_z) - 1
    fptr = np.zeros(n_probes + 1, dtype=np.int64)
    ftgt, fval = [], []
    for p in range(n_probes):
        rz = _csr_row(rp_z, rt_z, rv_z, p)
        rx = _csr_row(rp_x, rt_x, rv_x, p)
        gen = {}
        do = {}
        ax = {}
        for j, v in rz.items():
            if j < n_do:
                do[j] = v
            elif j < n_real:
                gen[2 * (j - n_do)] = v
            else:
                ax[j] = v
        for j, v in rx.items():
            if n_do <= j < n_real:
                gen[2 * (j - n_do) + 1] = v
        row = dict(do)
        for k, c in enumerate(V):
            v = sum(int(c[a]) * x for a, x in gen.items()) % d
            if v:
                row[n_do + k] = v
        row.update(ax)
        for u_index, c in enumerate(U):
            v = sum(int(c[a]) * x for a, x in gen.items()) % d
            if v:
                row[n_real + n_ax + u_index] = v
        items = sorted(row.items())
        ftgt += [k for k, _ in items]
        fval += [v for _, v in items]
        fptr[p + 1] = len(ftgt)
    ftgt = np.array(ftgt, dtype=np.int64)
    fval = np.array(fval, dtype=np.int64)
    # Gauge shifts against the raw columns of the extended rows.
    shift = m._gauge_shifts(cptr, ctgt, cval, fptr, ftgt, fval, d) if len(raw_cols) else np.zeros(n_probes,
                                                                                                   dtype=bool)
    model = m._build_model(analysis, (noise, fptr, ftgt, fval, shift), True)
    dem = model.to_dem()
    # The correction rows: X and Z of each output qudit after the last instruction.
    cf_ptr, cf_tgt, cf_val = [0], [], []
    ct_ptr, ct_ax, ct_val = [0], [], []
    for i in range(n_o):
        for p_label in ({i: (1, 0)}, {i: (0, 1)}):
            for k in range(n_o):
                v = _symplectic(vlab[k], p_label, d)
                if v:
                    cf_tgt.append(n_do + k)
                    cf_val.append(v)
            cf_ptr.append(len(cf_tgt))
            for u_index, (label, _) in enumerate(undo):
                v = _symplectic(label, p_label, d)
                if v:
                    ct_ax.append(n_ax + u_index)
                    ct_val.append(v)
            ct_ptr.append(len(ct_ax))
    n_rows = int(dem.f_ptr.size - 1)
    ext = m.MagicDetectorErrorModel(
        d, dem.num_detectors, dem.num_observables, dem.num_gauge_columns, dem.axis_sign, dem.axis_phase,
        dem.img_ptr, dem.img_target, dem.img_value, dem.kappa_ptr, dem.kappa_column, dem.kappa_value,
        np.append(dem.probability, 0.0), np.append(dem.generator_ptr, dem.generator_ptr[-1] + 2 * n_o),
        np.append(dem.table_index, -1), dem.tables,
        np.concatenate((dem.f_ptr, dem.f_ptr[-1] + np.array(cf_ptr[1:], dtype=np.int64))),
        np.concatenate((dem.f_target, np.array(cf_tgt, dtype=np.int64))),
        np.concatenate((dem.f_value, np.array(cf_val, dtype=np.int64))),
        np.concatenate((dem.tau_ptr, dem.tau_ptr[-1] + np.array(ct_ptr[1:], dtype=np.int64))),
        np.concatenate((dem.tau_axis, np.array(ct_ax, dtype=np.int64))),
        np.concatenate((dem.tau_value, np.array(ct_val, dtype=np.int64))),
        sources=list(dem.sources) + ["output correction"], detector_labels=list(dem.detector_labels),
        observable_labels=list(dem.observable_labels), axis_parent=dem.axis_parent)
    return ext, n_rows, model


# ------------------------------------------------------------------------------------ the fidelity
class OutputShots(NamedTuple):
    """
    Shots drawn by `OutputFidelity.sample`, with what `evaluate` needs.

    Attributes:
        detectors (np.ndarray): (shots, num_detectors) detector values, shifts from the noiseless
            values as sdim samples them.
        observables (np.ndarray): (shots, num_observables) observable values.
        faults: The fired faults of each shot, as a `sdim.magic.Hypothesis` on the rows of the
            fault table of `OutputFidelity.model`.
    """

    detectors: np.ndarray
    observables: np.ndarray
    faults: object


class OutputFidelity:
    """
    The exact fidelity of the output register, shot by shot (section 22 of `MAGIC.md`).

    `compile_fidelity` builds one. `sample` draws shots of the noisy circuit with their faults, and
    `evaluate` gives each shot's fidelity

        F = <phi| P_c rho P_c^dag |phi>,

    with |phi> the noiseless output, rho the state of the output given the shot's faults and its
    detector and observable values, and P_c an optional Pauli correction on the output. F is
    exact: it is q**-rho or 0 (Theorem 22.3), so a post-selected mean 1 - F is resolved far below
    1 / shots. xtim's `RecordFidelity` also conditions on the random parts of the measurement
    records. The two have the same mean under any post-selection on the detectors and observables
    (section 22.6).

    Attributes:
        dimension (int): q.
        output (list): The output qudits, in register order.
        num_detectors, num_observables (int): Those of the circuit.
        model (MagicDetectorErrorModel): The model of the extended circuit: its detectors are the
            circuit's detectors and observables, its observables the stabilizers V_k of the undone
            output (`output_state`).
    """

    def __init__(self, circuit: Circuit, output=None, *, name=None):
        if not isinstance(circuit, Circuit):
            raise TypeError(f"compile_fidelity needs a Circuit, not {type(circuit).__name__}")
        qudits = _output_qudits(circuit, output, name)
        _check_outputs_unmeasured(circuit, qudits)
        m = _magic()
        m.analyze(circuit)                    # the circuit must be accepted (section 8)
        out = _Output(circuit, qudits)
        if out.verdict != "strict":
            raise _error("RF_OUTPUT_NOT_STRICT", _not_strict_message(out))
        self._out = out
        self.dimension = out.dimension
        self.output = qudits
        self.num_detectors = out.rows.n_det
        self.num_observables = out.rows.n_obs
        self.model, self._num_fault_rows, self._magic_model = _extended_model(out)
        self._corrector = None

    @property
    def num_fault_rows(self) -> int:
        """The rows of the fault table that faults can name; the correction rows come after them."""
        return self._num_fault_rows

    def output_state(self) -> "OutputState":
        """The noiseless output (`output_state`)."""
        return _state_of(self._out)

    def _sampler(self, seed):
        return _magic().compile_sampler(self.model, seed=seed)

    def sample(self, shots: int, seed=None) -> OutputShots:
        """
        Draws shots of the noisy circuit with their faults.

        Each mechanism of `model` fires as `MagicSampler` fires it, and the detectors and
        observables of a shot are drawn from the exact law of its faults.

        Args:
            shots (int): Number of shots.
            seed: A seed for `numpy.random.default_rng`.

        Returns:
            OutputShots: The detectors, the observables and the faults of each shot.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        m = _magic()
        rng = np.random.default_rng(seed)
        dem = self.model
        d = self.dimension
        n_mech = dem.num_mechanisms - 1       # the last one is the correction, of probability 0
        sampler = self._sampler(int(rng.integers(2 ** 62)))
        n_cols = dem.num_gauge_columns
        ptr = [0]
        rows_out, coefs_out = [], []
        det = np.zeros((shots, dem.num_detectors), dtype=np.int64)
        prob = np.asarray(dem.probability[:n_mech], dtype=np.float64)
        fire = rng.random((shots, n_mech)) < prob if n_mech else np.zeros((shots, 0), dtype=bool)
        for s in range(shots):
            faults = []
            for mech in np.flatnonzero(fire[s]).tolist():
                a, b = int(dem.generator_ptr[mech]), int(dem.generator_ptr[mech + 1])
                t = int(dem.table_index[mech])
                if t < 0:
                    coef = rng.integers(0, d, size=b - a).tolist()
                else:
                    table = dem.tables[t]
                    p = np.asarray(table.probabilities, dtype=np.float64)
                    k = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right"))
                    coef = np.asarray(table.coefficients[min(k, len(p) - 1)]).tolist()
                faults.append((mech, coef))
                for r, c in zip(range(a, b), coef):
                    if c % d:
                        rows_out.append(r)
                        coefs_out.append(int(c) % d)
            ptr.append(len(rows_out))
            coins = {k: int(v) for k, v in enumerate(rng.integers(0, d, size=n_cols).tolist())} if n_cols else None
            x, _ = sampler._shot(faults, coins)
            det[s] = x[:dem.num_detectors]
        hyp = m.Hypothesis(np.array(ptr, dtype=np.int64), np.array(rows_out, dtype=np.int64),
                           np.array(coefs_out, dtype=np.int64))
        n_det = self.num_detectors
        return OutputShots(det[:, :n_det], det[:, n_det:], hyp)

    def evaluate(self, shots: OutputShots, shot_index=None, *, correction=None):
        """
        The exact fidelity of each shot (Theorem 22.3 of `MAGIC.md`).

        Args:
            shots (OutputShots): Shots from `sample`, or any detectors, observables and faults
                (a `Hypothesis` on the rows of `model`) that belong together.
            shot_index (optional): None for every shot, an index for one shot (a float is
                returned), or a sequence of indices.
            correction (optional): (shots, 2, n_O) integers, the Pauli X**x Z**z on the output
                applied after the circuit: row 0 holds the powers of X and row 1 the powers of Z
                of the output qudits in register order. Read mod q. None applies no correction.

        Returns:
            np.ndarray or float: F per shot, float64.

        Raises:
            MagicCircuitError: `RF_CORRECTION_OFF_OUTPUT` if the correction does not have the
                shape (shots, 2, n_O).
        """
        m = _magic()
        d = self.dimension
        n_o = len(self.output)
        det = np.concatenate((np.asarray(shots.detectors, dtype=np.int64),
                              np.asarray(shots.observables, dtype=np.int64)), axis=1) % d
        ptr, row, coef = (np.asarray(a, dtype=np.int64) for a in shots.faults)
        total = det.shape[0]
        if correction is not None:
            corr = np.asarray(correction)
            if corr.ndim != 3 or corr.shape != (total, 2, n_o):
                raise _error("RF_CORRECTION_OFF_OUTPUT", f"a correction must have the shape (shots, 2, {n_o}) = "
                             f"({total}, 2, {n_o}): an X row and a Z row over the output qudits; got {corr.shape}")
            corr = corr.astype(np.int64) % d
        scalar = shot_index is not None and np.ndim(shot_index) == 0
        index = np.arange(total) if shot_index is None else np.atleast_1d(np.asarray(shot_index, dtype=np.int64))
        new_ptr = [0]
        new_row, new_coef = [], []
        base = self._num_fault_rows
        for s in index.tolist():
            a, b = int(ptr[s]), int(ptr[s + 1])
            new_row += row[a:b].tolist()
            new_coef += coef[a:b].tolist()
            if correction is not None:
                for i in range(n_o):
                    for kind in range(2):
                        c = int(corr[s, kind, i])
                        if c:
                            new_row.append(base + 2 * i + kind)
                            new_coef.append(c)
            new_ptr.append(len(new_row))
        if self._corrector is None:
            self._corrector = m.ExactCorrector(self.model)
        hyp = m.Hypothesis(np.array(new_ptr, dtype=np.int64), np.array(new_row, dtype=np.int64),
                           np.array(new_coef, dtype=np.int64))
        res = self._corrector.correct(det[index], hyp, np.zeros((len(index), n_o), dtype=np.int64))
        hit = ~res.outside & ~res.predictions.any(axis=1)
        f = np.where(hit, np.power(float(d), -res.rank.astype(np.float64)), 0.0)
        return float(f[0]) if scalar else f


def compile_fidelity(circuit: Circuit, output=None, *, name=None) -> OutputFidelity:
    """
    The exact per-shot fidelity of a circuit's output register (section 22 of `MAGIC.md`).

    Args:
        circuit (Circuit): A noisy circuit accepted by `sdim.magic`.
        output (optional): The output qudits. Defaults to the circuit's `OUTPUT_QUBITS` register.
        name (str, optional): The register to use when the circuit declares several.

    Returns:
        OutputFidelity: Its `sample` and `evaluate` give shots and their fidelities.

    Raises:
        MagicCircuitError: `RF_NO_OUTPUT` if there is no output register, `RF_RECORD_ON_OUTPUT` if
            an output qudit is measured, `RF_OUTPUT_NOT_STRICT` if the noiseless output is not
            shown to be one fixed pure state (section 22.4), and the refusals of `sdim.magic.analyze`.
    """
    return OutputFidelity(circuit, output, name=name)


def _not_strict_message(out: _Output) -> str:
    rows = out.rows
    s = len(out.generators)
    return (f"the noiseless output on qudits {rows.output} is not shown to be one fixed pure state: {s} of its "
            f"{rows.n_o} directions are fixed after undoing its rotations (section 22.4 of MAGIC.md). Fixed output "
            f"Paulis: {[out.text(c) for c in out.generators] or 'none'}. A direction that depends on a measurement "
            "outcome needs Pauli feedback to close its frame (see extract_frame).")


# ---------------------------------------------------------------------------------- output state
class OutputState(NamedTuple):
    """
    The noiseless output on some qudits, as |phi> = R |S> (section 22.7 of `MAGIC.md`).

    Every Pauli is a pair (text, value): the Pauli product in Weyl form, in the circuit's qudit
    indices (the text of `TPP`), and the exponent of its eigenvalue on the state, omega**value.

    Attributes:
        qudits (tuple): The qudits, in the order given.
        rotations (tuple): Pairs (text, weight): R is the product of the rotations T**weight about
            these Paulis. They commute.
        pauli_stabilizers (tuple): The Pauli stabilizer group of |phi>, as generators in reduced
            row echelon form on their labels (X parts, then Z parts, qudits in increasing order).
        clifford_paulis (tuple): Paulis that, with the Pauli stabilizers, generate the stabilizer
            group of |S>.
    """

    qudits: tuple
    rotations: tuple
    pauli_stabilizers: tuple
    clifford_paulis: tuple


def _state_of(out: _Output) -> OutputState:
    rows = out.rows
    d = rows.d
    stabs = tuple((out.text(c), int(v)) for c, v in zip(out.stabilizers, out.stabilizer_values))
    rotations = tuple((out.text(rows.coefficients(label)), int(w)) for label, w in out.undo)
    # Clifford Paulis: generators of the undone output not in the span of the Pauli stabilizers.
    ech = _Echelon(d)
    for c in out.stabilizers:
        ech.insert({a: v for a, v in enumerate(c) if v})
    cliff = []
    for c, v in zip(out.generators, out.generator_values):
        p, _ = ech.insert({a: x for a, x in enumerate(c) if x})
        if p is not None:
            cliff.append((out.text(c), int(v)))
    return OutputState(tuple(rows.output), rotations, stabs, tuple(cliff))
