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
`RF_OUTPUT_NOT_DETERMINISTIC`, `RF_CORRECTION_OFF_OUTPUT`), or sdim's own `RF_NO_FRAME`,
`RF_BORN_RECORD` and `RF_CORRECTION_ROTATES_OUTPUT`.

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

At q = 2 (section 22.9) the stabilizers are the kernel of (D2) on the (D1) kernel intersected with
the span of the gauge rows (Proposition 22.6). The signs of the axes are one sign function over all
of them, so the undo is appended to a copy of the circuit as TPP and SPP gates, the V_k are measured
with fresh ancillas and read as observables, and the sweep of section 19 builds the extended model
and the values.

Cost. The sweeps cost what the sweep of `sdim.magic` costs, with 2 n_O more targets. The kernel and
the undo are eliminations over 2 n_O unknowns and the gauge columns of the axes that the output
sees. A shot costs what `ExactCorrector.correct` costs for its faults. Nothing depends on q: every
number is a residue below q < 2**31 and every inverse is a modular inverse.
"""

from __future__ import annotations

import copy
import operator
import re
from typing import NamedTuple

import numpy as np

from .circuit import Circuit, _own_operations
from .gatedata import parse_pauli_product

_M_GATES = ("M", "M_X")
# Build the extended model from a real circuit at odd q too (it always is at q = 2).
_CIRCUIT_ROUTE = False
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


def _reduced_rows(ech: _Echelon) -> dict:
    """The rows of an echelon basis fully reduced: each row is zero at every other pivot."""
    d = ech.d
    out = {p: dict(r) for p, r in ech.rows.items()}
    pivots = sorted(out, key=ech.order)
    for p in reversed(pivots):
        for p2 in pivots:
            if p2 != p and p in out[p2]:
                _add(out[p2], out[p], -out[p2][p], d)
    return out


def _null_space(equations: list, variables: list, d: int) -> list:
    """A basis of {n : sum_k e[k] n_k = 0 for every equation e}, as dicts over the variables."""
    columns = []
    for k in variables:
        columns.append({i: e[k] for i, e in enumerate(equations) if e.get(k, 0) % d})
    return [{variables[i]: v for i, v in vec.items()} for vec in _kernel(columns, d)]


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


def _extended_copy(circuit: Circuit, output: list, kind: str, records: bool = False) -> Circuit:
    """
    The circuit with an M (kind "Z") or an M_X (kind "X") of every output qudit appended, read as
    observables after the circuit's own. With `records`, every record of the circuit is read as an
    observable too, before the output reads.
    """
    c = copy.deepcopy(circuit)
    first = _num_records(circuit)
    for v in output:
        c.add_gate("M" if kind == "Z" else "M_X", v)
    if records:
        for i in range(first):
            c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{i}]")
    for i in range(len(output)):
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{first + i}]")
    return c


# ----------------------------------------------------------------------------------- the rows
class _Rows:
    """
    The rows of the circuit's axes, of its detectors and observables, and of the output targets
    Z_v and X_v**-1 at the end (generators a = 2 i for Z of output qudit i and 2 i + 1 for X**-1),
    from two sweeps. Gauge columns are the raw events, matched between the two sweeps. With
    `records`, every record is a target too (rec_zeta, rec_phase, img_rec).

    The targets of each sweep are the detectors (n_det), the observables (n_obs), the records
    (n_rec_t: 0, or every record) and the output reads (n_o), in this order.
    """

    def __init__(self, circuit: Circuit, output: list, records: bool = False):
        m = _magic()
        self.circuit = circuit
        self.output = list(output)
        n_o = len(output)
        self.n_o = n_o
        res = {}
        for kind in "ZX":
            ext = _extended_copy(circuit, output, kind, records)
            res[kind] = m._analyze(ext, compress=False, check=False, noise=True, chains=True)
        an_z, faults_z = res["Z"]
        an_x, faults_x = res["X"]
        self.an_z, self.an_x = an_z, an_x
        self.faults_z, self.faults_x = faults_z, faults_x
        d = an_z.dimension
        self.d = d
        self.lam = an_z.lam
        self.n_det = an_z.num_detectors
        self.n_rec_t = _num_records(circuit) if records else 0
        self.n_real = an_z.num_targets
        self.n_obs = self.n_real - self.n_det - n_o - self.n_rec_t
        self.first_rec = self.n_det + self.n_obs
        self.first_gen = self.first_rec + self.n_rec_t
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
        # Circuit axes: weight, phase, parent, chain rows kappa~ (raw columns), img over the targets.
        self.weight = an_z.axis_sign.astype(np.int64)
        self.phase = (an_z.axis_phase % d).astype(np.int64)
        self.parent = an_z.axis_parent.astype(np.int64)
        self.kappa_chain = [{int(mz[k]): v for k, v in _csr_row(an_z.kappa_ptr, an_z.kappa_column, an_z.kappa_value,
                                                                g).items()}
                            for g in range(self.n_axes)]
        n_do, first_gen = self.first_rec, self.first_gen
        self.img_do = []
        self.img_rec = []                       # per axis: {record: value}
        self.img_gen = []                       # per axis: {generator: value}
        for g in range(self.n_axes):
            row_z = _csr_row(an_z.img_ptr, an_z.img_target, an_z.img_value, g)
            row_x = _csr_row(an_x.img_ptr, an_x.img_target, an_x.img_value, g)
            self.img_do.append({j: v for j, v in row_z.items() if j < n_do})
            self.img_rec.append({j - n_do: v for j, v in row_z.items() if n_do <= j < first_gen})
            gen = {}
            for j, v in row_z.items():
                if j >= first_gen:
                    gen[2 * (j - first_gen)] = v
            for j, v in row_x.items():
                if j >= first_gen:
                    gen[2 * (j - first_gen) + 1] = v
            self.img_gen.append(gen)
        # The output targets: gauge row and phase of each generator.
        self.gen_zeta = []
        self.gen_phase = []
        for i in range(n_o):
            for kind, an in (("Z", an_z), ("X", an_x)):
                j = first_gen + i
                mp = self.col_maps[kind]
                self.gen_zeta.append({int(mp[k]): v for k, v in _csr_row(an.zeta_ptr, an.zeta_column, an.zeta_value,
                                                                         j).items()})
                self.gen_phase.append(int(an.target_phase[j]) % d)
        # Detector, observable and record rows (raw columns) and values.
        self.do_zeta = [{int(mz[k]): v for k, v in _csr_row(an_z.zeta_ptr, an_z.zeta_column, an_z.zeta_value,
                                                            j).items()} for j in range(n_do)]
        self.do_phase = an_z.target_phase[:n_do].astype(np.int64)
        self.do_reference = an_z.reference[:n_do].astype(np.int64)
        self.rec_zeta = [{int(mz[k]): v for k, v in _csr_row(an_z.zeta_ptr, an_z.zeta_column, an_z.zeta_value,
                                                             j).items()} for j in range(n_do, first_gen)]
        self.rec_phase = an_z.target_phase[n_do:first_gen].astype(np.int64)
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


def _circuit_axes(rows: _Rows, records: bool = False, every: bool = False) -> list:
    """
    The axes that act on the output, merged: axes with equal kappa, b and img over the output
    generators add their weights (they act on the output as one rotation, section 15.2). Only axes
    with a non-empty img on the output generators are kept. With `records`, the axes that a record
    target sees are kept too, and s also holds the entries ("r", j) of record j.
    """
    d = rows.d
    groups: dict = {}
    for g in range(rows.n_axes):
        gen = dict(rows.img_gen[g])
        if records:
            gen.update({("r", j): v for j, v in rows.img_rec[g].items()})
        if not gen and not every:
            continue
        kap = rows.kappa(g)
        key = (tuple(sorted(kap.items())), int(rows.phase[g]), tuple(sorted(gen.items(), key=repr)))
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


def _target_zeta(rows: _Rows, ident) -> dict:
    """The raw gauge row of output generator `ident` (an int) or of record target ("r", j)."""
    return rows.rec_zeta[ident[1]] if isinstance(ident, tuple) else rows.gen_zeta[ident]


def _columns(rows: _Rows, axes: list, idents: list) -> list:
    """
    The columns of the linear map (22.1) for the targets `idents` (output generators and record
    targets): (D1) on pairs of gauge columns, and the linear form of (D2) on gauge columns.
    """
    d, lam = rows.d, rows.lam
    columns = []
    for a in idents:
        col: dict = {}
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
            g = (-lam * f % d) * (ax.phase % d) % d
            _add(col, {("D2", k): v for k, v in ax.kappa.items()}, g, d)
        _add(col, {("D2", k): v for k, v in _target_zeta(rows, a).items()}, 1, d)
        columns.append(col)
    return columns


def _qubit_d2(rows: _Rows, axes: list, combination: dict) -> dict:
    """
    (D2) of Theorem 19.2 for a combination of targets at q = 2, as the vector zeta_J plus its right
    side over the gauge columns: zero exactly when (D2) holds.
    """
    out: dict = {}
    for a, v in combination.items():
        if v % 2:
            _add(out, {k: 1 for k, x in _target_zeta(rows, a).items() if x % 2}, 1, 2)
    half: dict = {}
    for ax in axes:
        if not sum(ax.s.get(a, 0) for a, v in combination.items() if v % 2) % 2:
            continue
        w = ax.weight % 8
        kap = [k for k, x in ax.kappa.items() if x % 2]
        if w % 4 == 2:
            _add(out, {k: 1 for k in kap}, 1, 2)
        elif w % 2:
            if ax.phase % 2:
                _add(out, {k: 1 for k in kap}, 1, 2)
            step = 1 if w % 4 == 1 else -1
            for k in kap:
                half[k] = half.get(k, 0) + step
    for k, v in half.items():
        if v % 2:
            raise RuntimeError("(D2) was read on a combination that fails (D1)")
        if (v // 2) % 2:
            _add(out, {k: 1}, 1, 2)
    return out


def _qubit_kernel(rows: _Rows, axes: list, idents: list) -> list:
    """
    Proposition 22.6: a basis of the combinations of the targets `idents` (output generators and
    record targets) whose Pauli has the state as an eigenvector at q = 2, as dicts over positions.
    (D1) and the condition that zeta_J is a combination of the rows kappa_g are linear, and (D2) is
    linear on their common kernel K'.
    """
    span = _Echelon(2)
    for g in range(rows.n_axes):
        span.insert({k: 1 for k, v in rows.kappa(g).items() if v % 2})
    odd = [ax for ax in axes if ax.weight % 2]
    columns = []
    for a in idents:
        col: dict = {}
        for ax in odd:
            if ax.s.get(a, 0) % 2:
                keys = sorted(k for k, v in ax.kappa.items() if v % 2)
                for i, k1 in enumerate(keys):
                    for k2 in keys[i:]:
                        _add(col, {("D1", k1, k2): 1}, 1, 2)
        rest, _ = span.reduce({k: 1 for k, v in _target_zeta(rows, a).items() if v % 2})
        _add(col, {("Z", k): v for k, v in rest.items()}, 1, 2)
        columns.append(col)
    base = _kernel(columns, 2)
    d2 = [_qubit_d2(rows, axes, {idents[i]: v for i, v in vec.items()}) for vec in base]
    out = []
    for vec in _kernel(d2, 2):
        total: dict = {}
        for i, v in vec.items():
            _add(total, base[i], v, 2)
        if total:
            out.append(total)
    return out


def _deterministic_outputs(rows: _Rows, axes: list) -> list:
    """
    A basis of the kernel (22.1) (Proposition 22.6 at q = 2): the output labels whose Weyl operator
    has the state as an eigenvector, as generator coefficient vectors (dicts {a: c_a}).
    """
    if rows.d == 2:
        return _qubit_kernel(rows, axes, list(range(2 * rows.n_o)))
    return _kernel(_columns(rows, axes, list(range(2 * rows.n_o))), rows.d)


def _frame_kernel(rows: _Rows, axes: list) -> list:
    """
    A basis of the combinations of output generators and records that are deterministic, as dicts
    over the generators a and the records ("r", j): the frames of section 22.8.
    """
    idents = list(range(2 * rows.n_o)) + [("r", j) for j in range(rows.n_rec_t)]
    if rows.d == 2:
        basis = _qubit_kernel(rows, axes, idents)
    else:
        basis = _kernel(_columns(rows, axes, idents), rows.d)
    return [{idents[i]: v for i, v in vec.items()} for vec in basis]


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
def _find_undo(rows: _Rows, axes: list, project_nc: bool = True) -> list:
    """
    An undo (section 22.3, and section 22.9 at q = 2): output labels commuting with every axis,
    with the weights of the groups of projected axes that they reproduce. With `project_nc` False
    the rows are grouped as they are, without the projection along N_C. Returns a list of
    (label, weight).
    """
    d, lam = rows.d, rows.lam
    qubit = d == 2
    modulus = 8 if qubit else 9 if d == 3 else d

    def clifford(w):
        return w % 2 == 0 if qubit else (lam * w) % d == 0

    # The net axes of the cubic form: the merged axes with a non-Clifford weight. Axes that do not
    # act on the output are left out: their rotations act on the rest, and the undo does not touch them.
    net = [ax for ax in axes if not clifford(ax.weight) and ax.kappa]
    if not net:
        return []
    cols = sorted({k for ax in net for k in ax.kappa})
    # N_C: the translations n of the gauge values that change the phases of the rotations by a Pauli
    # phase only, sum_g w_g (kappa_g . n) kappa_g kappa_g^T = 0, with the weights read mod 2 at q = 2.
    eqs: dict = {}
    for ax in net:
        items = sorted(ax.kappa.items())
        w = ax.weight % d
        for i, (k1, v1) in enumerate(items):
            for k2, v2 in items[i:]:
                _add(eqs.setdefault((k1, k2), {}), ax.kappa, w * v1 % d * v2 % d, d)
    null = _null_space([e for e in eqs.values() if e], cols, d) if project_nc else []
    seen = set()
    for z in rows.gen_zeta:
        seen.update(z)
    # A basis of N_C in reduced echelon form, pivots first on the columns that no output target reads.
    nb = _Echelon(d, order=lambda k: (k in seen, k))
    for v in null:
        nb.insert(v)
    pivot_rows = list(_reduced_rows(nb).items())

    def project(row):
        # The row with the same entries off the pivots that vanishes on N_C.
        out = dict(row)
        for p, vec in pivot_rows:
            dot = sum(row.get(k, 0) * v for k, v in vec.items()) % d
            if dot:
                _add(out, {p: 1}, -dot, d)
        return out

    groups: dict = {}
    raw: dict = {}
    for ax in axes:
        if not ax.kappa:
            continue
        pk = project(ax.kappa)
        if not pk:
            continue
        key = tuple(sorted(pk.items()))
        groups[key] = groups.get(key, 0) + ax.weight
        raw.setdefault(key, [])
        if ax.kappa not in raw[key]:
            raw[key].append(ax.kappa)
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
        if clifford(w):
            continue
        # Unknowns c_a: sum_a c_a zeta_a = target, sum_a c_a img_{g,a} = 0 for every axis g. A label
        # with the gauge row of an axis of the group is that axis on the state, so it comes first. Only
        # when there is none, a label with the projected row is taken.
        sol = None
        for gens, targets in ((rows.gen_zeta, raw[key]), (projected_gens, [dict(key)])):
            columns = []
            for a in range(2 * rows.n_o):
                col = {("z", k): v for k, v in gens[a].items()}
                for gi, gen in enumerate(comm_rows):
                    if gen.get(a):
                        col[("c", gi)] = gen[a]
                columns.append(col)
            for target in targets:
                sol = _solve(columns, {("z", k): v for k, v in target.items()}, d)
                if sol is not None and any(sol.values()):
                    break
                sol = None
            if sol is not None:
                break
        if sol is None:
            continue
        c = [sol.get(a, 0) for a in range(2 * rows.n_o)]
        if not any(c):
            continue
        signed = w if w <= modulus // 2 else w - modulus
        undo.append((rows.label(c), signed))
    return undo


# --------------------------------------------------------------- circuits for the qubit case
def _rebuild(circuit: Circuit, extra: int = 0, noise: bool = True, annotations: str = "keep",
             independent: tuple = ()) -> tuple:
    """
    A copy of the circuit on num_qudits + extra qudits, instruction by instruction. `noise=False`
    leaves out the noise gates. `annotations` is "keep", "drop" (no detectors and no observables)
    or "detect" (the observables become detectors in place). Returns (circuit, sources) with
    sources[k] = ("D", j) or ("L", j): the detector or observable of the circuit that the k-th
    detector of the copy is.
    """
    new = Circuit(circuit.num_qudits + extra, circuit.dimension)
    sources = []
    n_det = n_obs = 0
    for op in _own_operations(circuit):
        name = op.name
        params = dict(op.params or {})
        if name in ("N1", "N2") and not noise:
            continue
        if name == "DETECTOR":
            n_det += 1
            if annotations == "drop":
                continue
            sources.append(("D", n_det - 1))
        elif name == "LOGICAL_OBSERVABLE":
            n_obs += 1
            if annotations == "drop" or n_obs - 1 in independent:
                continue
            if annotations == "detect":
                sources.append(("L", n_obs - 1))
                new.add_gate("DETECTOR", **params)
                continue
        new.add_gate(op.gate_name, op.qudit_index, op.target_index, **params)
    return new, sources


def _add_undo(circuit: Circuit, texts_and_weights: list) -> None:
    """
    Appends the rotations T**w about the Pauli products as gates: at q = 2 (w odd, mod 8) as TPP
    and SPP gates, at odd q as one TPP that carries the weight w. So a rotation is one axis of the
    model, as in `_undo_axes`, and the cost does not depend on q.
    """
    d = circuit.dimension
    for text, w in texts_and_weights:
        if d == 2:
            w %= 8
            for gate in {1: ["TPP"], 3: ["TPP", "SPP"], 5: ["TPP_INV", "SPP_INV"], 7: ["TPP_INV"]}[w]:
                circuit.add_gate(gate, text)
            continue
        circuit.add_gate("TPP", text)
        gate = circuit.operations[-1]
        gate.params = {**gate.params, "_weight": int(w)}


def _scaled(circuit: Circuit, gate: str, ancilla: int, target: int, scale: int) -> None:
    """The gate controlled by scale times the ancilla's value: MUL scale, gate, MUL 1/scale."""
    d = circuit.dimension
    scale %= d
    if scale != 1:
        circuit.add_gate("MUL", ancilla, scalar=scale)
    circuit.add_gate(gate, ancilla, target)
    if scale != 1:
        circuit.add_gate("MUL", ancilla, scalar=pow(scale, -1, d))


def _quadratic_phase(circuit: Circuit, qudit: int, kappa: int) -> None:
    """
    diag(w**(kappa k (k - 1) / 2)) on a qudit up to a linear phase (a Z power), at odd q. With
    kappa = n s**2 and n = 1 or the least non-residue, it is P**n between MUL s and MUL 1/s.
    """
    d = circuit.dimension
    kappa %= d
    if not kappa:
        return
    n = 1
    if pow(kappa, (d - 1) // 2, d) != 1:
        n = 2
        while pow(n, (d - 1) // 2, d) == 1:
            n += 1
    s = _sqrt_mod(kappa * pow(n, -1, d) % d, d)
    if s != 1:
        circuit.add_gate("MUL", qudit, scalar=s)
    for _ in range(n):
        circuit.add_gate("P", qudit)
    if s != 1:
        circuit.add_gate("MUL", qudit, scalar=pow(s, -1, d))


def _sqrt_mod(a: int, d: int) -> int:
    """A square root of the quadratic residue a mod the odd prime d (Tonelli and Shanks)."""
    a %= d
    if a == 0:
        return 0
    if d % 4 == 3:
        return pow(a, (d + 1) // 4, d)
    q, s = d - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (d - 1) // 2, d) != d - 1:
        z += 1
    m, c, t, r = s, pow(z, q, d), pow(a, q, d), pow(a, (q + 1) // 2, d)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % d
            i += 1
        b = pow(c, 1 << (m - i - 1), d)
        m, c, t, r = i, b * b % d, t * b * b % d, r * b % d
    return r


def _product_mod(a: np.ndarray, b: np.ndarray, d: int) -> np.ndarray:
    """a @ b mod d for int64 matrices of residues mod d. Each product is reduced, since three of them can pass 2**63."""
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
    for k in range(b.shape[0]):
        out = (out + a[:, k:k + 1] * b[k:k + 1] % d) % d
    return out


def _add_pauli_measurement(circuit: Circuit, output: list, label: dict, ancilla: int) -> None:
    """
    Measures the Pauli W(label) on the output with a fresh ancilla, so that the record is its
    eigenvalue exponent up to a sign and a constant. At q = 2 (Hermitian W, Y = W(1, 1) controlled
    as P CNOT P_INV) the record is 0 exactly on the eigenvalue +1. At odd q the ancilla in |+>
    controls X**(x a) and Z**(z a) on each qudit, which is (X**x Z**z)**a times the phase
    w**(kappa a (a - 1) / 2), kappa = sum x z, and P**-kappa on the ancilla removes that phase up
    to a linear one, which shifts the record by a constant.
    """
    d = circuit.dimension
    circuit.add_gate("H", ancilla)
    if d == 2:
        for i, (x, z) in sorted(label.items()):
            q = output[i]
            if x % 2 and z % 2:
                circuit.add_gate("P_INV", q)
                circuit.add_gate("CNOT", ancilla, q)
                circuit.add_gate("P", q)
            elif x % 2:
                circuit.add_gate("CNOT", ancilla, q)
            elif z % 2:
                circuit.add_gate("CZ", ancilla, q)
        circuit.add_gate("H", ancilla)
    else:
        kappa = 0
        for i, (x, z) in sorted(label.items()):
            q = output[i]
            if x % d:
                _scaled(circuit, "CNOT", ancilla, q, x)
            if z % d:
                _scaled(circuit, "CZ", ancilla, q, z)
            kappa += x * z
        _quadratic_phase(circuit, ancilla, -kappa)
        circuit.add_gate("H_INV", ancilla)
    circuit.add_gate("M", ancilla)


def _qubit_values(circuit: Circuit, output: list, labels: list) -> list:
    """
    The noiseless values r (eigenvalue (-1)**r) of deterministic Paulis on the output at q = 2, read
    as the reference values of detectors that measure them at the end of the noiseless circuit.
    """
    if not labels:
        return []
    m = _magic()
    c, _ = _rebuild(circuit, extra=len(labels), noise=False, annotations="drop")
    for k, label in enumerate(labels):
        _add_pauli_measurement(c, output, label, circuit.num_qudits + k)
        c.add_gate("DETECTOR", expr="rec[-1]")
    return [int(v) % 2 for v in m.analyze(c).reference]


# ----------------------------------------------------------------------------- the output analysis
class _Output:
    """
    The output of a circuit: rows, Pauli stabilizers, undo, the V_k and their values (section 22).

    Attributes:
        verdict (str): "strict" when the undone output has n_O deterministic Paulis, else "open".
    """

    def __init__(self, circuit: Circuit, output: list):
        self.circuit = circuit
        self.rows = rows = _Rows(circuit, output)
        d = rows.d
        self.dimension = d
        axes = _circuit_axes(rows)
        self.circuit_axes = axes
        base = _deterministic_outputs(rows, axes)
        self.stabilizers = _rref_labels(rows, [[v.get(a, 0) for a in range(2 * rows.n_o)] for v in base])
        self.undo = []
        # At q = 2 the undo is appended to a copy of the circuit as TPP gates, and the sweep reads
        # the signs of its axes (section 19.4) with the circuit's.
        self.undone = circuit
        self.verdict = "open"
        if len(base) == rows.n_o:
            self.generators = self.stabilizers
            self.verdict = "strict"
        else:
            # The undo is searched on the cubic form of the axes that act on the output. If that undo
            # fails the check of item 4 of section 22.3, it is searched on the form of every axis, which
            # holds the rotations of the rest that combine with them (a transversal T before a code
            # switch), and then on the rows without the projection along N_C, which can merge axes
            # that the output tells apart (a transversal CCZ).
            every = _circuit_axes(rows, every=True)
            tried = []
            for search, project_nc in ((axes, True), (every, True), (axes, False), (every, False)):
                undo = _find_undo(rows, search, project_nc)
                if undo in tried:
                    continue
                tried.append(undo)
                commuting = all(_symplectic(u1, u2, d) == 0 for i, (u1, _) in enumerate(undo)
                                for u2, _ in undo[i + 1:])
                if not (undo and commuting):
                    continue
                found = []
                if d == 2:
                    undone = copy.deepcopy(circuit)
                    _add_undo(undone, [(self.text(rows.coefficients(label)), -w) for label, w in undo])
                    try:
                        rows2 = _Rows(undone, output)
                        found = _deterministic_outputs(rows2, _circuit_axes(rows2))
                    except _magic().MagicCircuitError:
                        found = []
                else:
                    ext = axes + _undo_axes(rows, undo)
                    found = _deterministic_outputs(rows, ext)
                if len(found) == rows.n_o:
                    self.undo = undo
                    if d == 2:
                        self.undone = undone
                    self.generators = _rref_labels(rows, [[v.get(a, 0) for a in range(2 * rows.n_o)] for v in found])
                    self.verdict = "strict"
                    break
            if self.verdict != "strict":
                self.generators = self.stabilizers
        if d == 2:
            self.stabilizer_values = _qubit_values(circuit, rows.output, [rows.label(c) for c in self.stabilizers])
            self.generator_values = _qubit_values(self.undone, rows.output, [rows.label(c) for c in self.generators])
        else:
            self.stabilizer_values = [_value(rows, axes, c) for c in self.stabilizers]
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


def _extended_model(out: _Output, merge: bool = True):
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
    if rows.n_rec_t:
        raise RuntimeError("the extended model is built from rows without record targets")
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
    model = m._build_model(analysis, (noise, fptr, ftgt, fval, shift), merge)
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
def _with_probability(dem, probability):
    """The model with other mechanism probabilities."""
    m = _magic()
    return m.MagicDetectorErrorModel(
        dem.dimension, dem.num_detectors, dem.num_observables, dem.num_gauge_columns, dem.axis_sign, dem.axis_phase,
        dem.img_ptr, dem.img_target, dem.img_value, dem.kappa_ptr, dem.kappa_column, dem.kappa_value,
        np.asarray(probability, dtype=np.float64), dem.generator_ptr, dem.table_index, dem.tables,
        dem.f_ptr, dem.f_target, dem.f_value, dem.tau_ptr, dem.tau_axis, dem.tau_value,
        sources=list(dem.sources), detector_labels=list(dem.detector_labels),
        observable_labels=list(dem.observable_labels), axis_parent=dem.axis_parent)


def _extended_circuit(out: _Output, correction: bool = True, independent: tuple = ()) -> tuple:
    """
    The extended circuit: the circuit with its observables read as detectors in place, with
    `correction` an N1 channel on each output qudit for the correction, the undo as TPP gates,
    and a measurement of each V_k with a fresh ancilla, read as an observable. Returns (circuit,
    detector sources, index of the first correction channel).
    """
    rows = out.rows
    circuit = out.circuit
    ext, sources = _rebuild(circuit, extra=len(out.generators), annotations="detect", independent=independent)
    first = len(ext.operations)
    if correction:
        for q in rows.output:
            ext.add_gate("N1", q, prob=0.5)
    _add_undo(ext, [(out.text(rows.coefficients(label)), -w) for label, w in out.undo])
    for k, c in enumerate(out.generators):
        _add_pauli_measurement(ext, rows.output, rows.label(c), circuit.num_qudits + k)
        ext.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return ext, sources, first


def _corrected_and_undone(out: _Output) -> Circuit:
    """
    The circuit, an N1 channel on each output qudit for the correction, and the undo as gates.

    The channels keep the gates of the circuit from merging with the undo, as in `_extended_circuit`,
    so its axes are those of the model.
    """
    circuit = copy.deepcopy(out.circuit)
    for q in out.rows.output:
        circuit.add_gate("N1", q, prob=0.5)
    _add_undo(circuit, [(out.text(out.rows.coefficients(label)), -w) for label, w in out.undo])
    return circuit


def _independent_readouts(out: _Output, observables: tuple) -> bool:
    """Certify uniform logical bits jointly independent of the remaining readouts for every fault."""
    ext, sources, _ = _extended_circuit(out)
    an = _magic()._analyze(ext, compress=False, check=False)
    free = {i for i, (kind, k) in enumerate(sources) if kind == "L" and k in observables}
    if len(free) != len(observables):
        return False
    # A Walsh character containing a free bit vanishes if its gauge row
    # cannot be made from the axes that reach the measured targets.
    span = _Echelon(2)
    for g in range(an.num_axes):
        if an.img_ptr[g] != an.img_ptr[g + 1]:
            span.insert(an.kappa(g))
    for i in range(an.num_targets):
        if i not in free:
            span.insert(an.zeta(i))
    return all(span.insert(an.zeta(i))[0] is not None for i in sorted(free))


def _circuit_extended_model(out: _Output, merge: bool = True, independent: tuple = ()):
    """
    The model of the extended circuit (sections 22.5 and 22.9), built from a circuit: the
    circuit with its observables read as detectors in place, an N1 channel on each output qubit
    for the correction, the undo as TPP gates, and a measurement of each V_k with a fresh ancilla,
    read as an observable. The correction channels get probability 0 in the returned model.
    Returns (model, number of fault rows before the correction, MagicModel, correction rows of
    shape (n_O, 2) for X and Z, detector sources).
    """
    m = _magic()
    rows = out.rows
    n_o = rows.n_o
    ext, sources, first = _extended_circuit(out, correction=True, independent=independent)
    # The zero-probability correction rows must stay separate from physical faults.
    with m._gc_paused():
        analysis, faults = m._analyze(ext, compress=True, noise=True)
        model = m._build_model(analysis, faults, merge, merge_before=first)
    dem = model.to_dem()
    corr = np.full((n_o, 2), -1, dtype=np.int64)
    position = {q: i for i, q in enumerate(rows.output)}
    for r in range(int(model.num_rows)):
        if int(model.noise_instruction[int(model.fault_gate[r])]) >= first:
            corr[position[int(model.fault_qudit[r])], int(model.fault_kind[r])] = r
    # A correction fault that commutes with every V_k and every undo axis changes nothing, and the
    # model keeps no row for it (-1).
    gptr = np.asarray(dem.generator_ptr)
    found = [r for r in corr.ravel().tolist() if r >= 0]
    mechanisms = sorted({int(np.searchsorted(gptr, r, side="right")) - 1 for r in found})
    probability = np.array(dem.probability, dtype=np.float64)
    probability[mechanisms] = 0.0
    first_row = min(found) if found else int(model.num_rows)
    return _with_probability(dem, probability), first_row, model, corr, sources


def _shot_indices(shot_index, total: int) -> np.ndarray:
    """Use the same shot number for array indexing, CSR bounds and seeded replay."""
    if shot_index is None:
        return np.arange(total)
    index = np.atleast_1d(np.asarray(shot_index, dtype=np.int64))
    if np.any(index < 0):
        if np.any(index < -total):
            raise IndexError("shot index out of range")
        index = np.where(index < 0, index + total, index)
    return index


def _shot_entries(ptr, row, coef, index, corr, corr_rows, d: int) -> tuple:
    """
    The fault rows of the selected shots with the correction added as faults after the circuit:
    (entries per shot, rows, coefficients, shot of each entry), entries grouped by shot.
    """
    n = len(index)
    if len(index) == len(ptr) - 1 and np.array_equal(index, np.arange(n)):
        counts = np.diff(ptr)
        rows, coefs = row[ptr[0]:ptr[-1]], coef[ptr[0]:ptr[-1]]
    else:
        starts, counts = ptr[index], ptr[index + 1] - ptr[index]
        first = np.concatenate(([0], np.cumsum(counts)[:-1])) if n else np.zeros(0, dtype=np.int64)
        gather = np.repeat(starts - first, counts) + np.arange(int(counts.sum()), dtype=np.int64)
        rows, coefs = row[gather], coef[gather]
    shot_of = np.repeat(np.arange(n, dtype=np.int64), counts)
    if corr is not None:
        c = np.transpose(corr[index], (0, 2, 1))             # (shots, n_O, 2): X and Z of each output qudit
        c = np.where(corr_rows[None, :, :] >= 0, c, 0)
        s, i, kind = np.nonzero(c)
        order = np.argsort(np.concatenate((shot_of, s)), kind="stable")
        rows = np.concatenate((rows, corr_rows[i, kind]))[order]
        coefs = np.concatenate((coefs, c[s, i, kind]))[order]
        shot_of = np.concatenate((shot_of, s))[order]
        counts = np.bincount(shot_of, minlength=n)
    return counts, np.asarray(rows, dtype=np.int64), np.asarray(coefs, dtype=np.int64) % d, shot_of


class OutputShots(NamedTuple):
    """
    Shots drawn by `OutputFidelity.sample`, with what `evaluate` needs.

    Attributes:
        detectors (np.ndarray): (shots, num_detectors) detector values, shifts from the noiseless
            values as sdim samples them.
        observables (np.ndarray): (shots, num_observables) observable values.
        faults: The fired faults of each shot, as a `sdim.magic.Hypothesis` on the rows of the
            fault table of `OutputFidelity.model`.
        outputs (np.ndarray or None): (shots, n_O) shifts of the Paulis V_k of the undone output
            from their noiseless values, as the shot drew them (section 22.6). `RecordFidelity`
            reads them, `OutputFidelity.evaluate` does not. None for shots built by hand.
        coins (MagicCoins or None): The gauge coins that each shot drew (`MagicSampler.sample`
            with `return_coins`). `RecordFidelity` reads them for a correction that rotates an
            axis of the undo. None for shots with decisions, whose coins are in the coordinates
            of the decision model.
        decisions (np.ndarray or None): (shots, num_decisions) raw values of the circuit's
            `DECISION` records, drawn with the rest of the shot from their joint law (section
            24 of `MAGIC.md`). None for a circuit without decisions.
    """

    detectors: np.ndarray
    observables: np.ndarray
    faults: object
    outputs: np.ndarray = None
    coins: object = None
    decisions: np.ndarray = None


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
    when the correction reads the detectors and observables only (Proposition 22.5). A correction
    built from another record, such as a frame of `extract_frame`, changes the comparison.

    Attributes:
        dimension (int): q.
        output (list): The output qudits, in register order.
        num_detectors, num_observables (int): Those of the circuit.
        independent_observables (tuple): Logical indices whose raw bits are sampled separately.
        model (MagicDetectorErrorModel): The model of the extended circuit: its detectors are the
            circuit's detectors and deterministic observables, its observables the stabilizers V_k of the undone
            output (`output_state`).
    """

    def __init__(self, circuit: Circuit, output=None, *, name=None, merge: bool = True,
                 allow_independent_observables: bool = False):
        if not isinstance(circuit, Circuit):
            raise TypeError(f"compile_fidelity needs a Circuit, not {type(circuit).__name__}")
        qudits = _output_qudits(circuit, output, name)
        _check_outputs_unmeasured(circuit, qudits)
        m = _magic()
        if not isinstance(allow_independent_observables, bool):
            raise TypeError("allow_independent_observables must be a bool")
        self.independent_observables = ()
        try:
            m.analyze(circuit)
        except m.MagicCircuitError as exc:
            if (not allow_independent_observables or circuit.dimension != 2
                    or exc.code != "NONDETERMINISTIC_DETECTOR" or not exc.targets
                    or any(not t.startswith("L") for t in exc.targets)
                    or any(op.name == "DECISION" for op in circuit.operations)):
                raise
            out = _Output(circuit, qudits)
            independent = tuple(int(t[1:]) for t in exc.targets)
            if out.verdict != "strict" or not _independent_readouts(out, independent):
                raise
            self.independent_observables = independent
        else:
            out = _Output(circuit, qudits)
        if out.verdict != "strict":
            raise _error("RF_OUTPUT_NOT_STRICT", _not_strict_message(out))
        self._out = out
        self.dimension = out.dimension
        self.output = qudits
        self.num_detectors = out.rows.n_det
        self.num_observables = out.rows.n_obs
        n_o = len(qudits)
        # Decisions are drawn by the decision model of the extended circuit, whose fault rows are
        # mapped onto this model's by their unit fault, so both are built unmerged.
        self.num_decisions = sum(op.name == "DECISION" for op in circuit.operations)
        if self.num_decisions:
            merge = False
        self._decisions = None
        if self.dimension == 2 or _CIRCUIT_ROUTE or self.num_decisions:
            self.model, self._num_fault_rows, self._magic_model, self._correction_rows, sources = \
                _circuit_extended_model(out, merge, self.independent_observables)
            index = {("D", j): j for j in range(self.num_detectors)}
            index.update({("L", j): self.num_detectors + j for j in range(self.num_observables)})
            # The k-th detector of the model is the column order[k] of (detectors, observables).
            self._order = np.array([index[s] for s in sources], dtype=np.int64)
        else:
            self.model, self._num_fault_rows, self._magic_model = _extended_model(out, merge)
            self._correction_rows = self._num_fault_rows + np.arange(2 * n_o, dtype=np.int64).reshape(n_o, 2)
            self._order = np.arange(self.num_detectors + self.num_observables, dtype=np.int64)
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

        Without decisions, the rows are those of `compile_sampler(model, seed)` with fired faults
        and coins. Certified independent observables are supplied by a separate child stream.
        With decisions, the decision sampler draws the joint rows of the extended
        circuit. That stream need not match the rows of `compile_sampler(model, seed)`.

        Args:
            shots (int): Number of shots.
            seed: A seed, as `compile_sampler` takes it.

        Returns:
            OutputShots: The detectors, observables, faults and drawn shifts of the V_k, with
                the raw decisions when present or the gauge coins otherwise.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if self.num_decisions:
            return self._sample_with_decisions(shots, seed)
        from ._magic_sample import fired_hypothesis
        bits = None
        if self.independent_observables:
            seed = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            bits = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 1), pool_size=seed.pool_size)
        sampler = self._sampler(seed)
        det, outputs, fired, coins = sampler.sample(shots, return_fired=True, return_coins=True)
        hyp = fired_hypothesis(self.model, fired)
        n_det = self.num_detectors
        values = np.empty((shots, n_det + self.num_observables), dtype=np.int64)
        values[:, self._order] = np.asarray(det, dtype=np.int64)
        if bits is not None:
            free = np.asarray(self.independent_observables, dtype=np.int64)
            values[:, n_det + free] = np.random.default_rng(bits).integers(2, size=(shots, len(free)), dtype=np.int64)
        return OutputShots(values[:, :n_det], values[:, n_det:], hyp, np.asarray(outputs, dtype=np.int64), coins)

    def _sample_with_decisions(self, shots: int, seed) -> OutputShots:
        """
        Shots with the circuit's decisions: the decision model of the extended circuit draws the
        detectors, the V_k and the decisions together with the fired faults (section 24 of
        `MAGIC.md`), and the faults are mapped onto the rows of `model` by their unit fault (gate,
        qudit, kind). A fault that changes only decisions has no row in `model` and is left out.
        """
        try:
            from . import _magic_decisions
        except ImportError as exc:                  # pragma: no cover - the decision model is part of sdim.magic
            raise _error("UNSUPPORTED_GATE", "drawing DECISION records with the output needs the decision model of "
                         "sdim.magic (section 24 of MAGIC.md)") from exc
        if self._decisions is None:
            ext, _, _ = _extended_circuit(self._out, correction=False)
            dm = _magic_decisions.decision_model(ext, merge=False)

            def unit(mm, r):
                return (int(mm.noise_instruction[int(mm.fault_gate[r])]), int(mm.fault_qudit[r]), int(mm.fault_kind[r]))

            mine = {unit(self._magic_model, r): r for r in range(self._num_fault_rows)}
            mapping = np.array([mine.get(unit(dm.model, r), -1) for r in range(int(dm.model.num_rows))] or [-1],
                               dtype=np.int64)
            self._decisions = (dm, mapping)
        dm, mapping = self._decisions
        det, outputs, decisions, hyp = dm.compile_sampler(seed=seed).sample(shots, return_fired=True)
        ptr, row, coef = (np.asarray(a, dtype=np.int64) for a in hyp)
        shot_of = np.repeat(np.arange(shots, dtype=np.int64), np.diff(ptr))
        mapped = mapping[row] if len(row) else row
        keep = mapped >= 0
        faults = _magic().Hypothesis(np.concatenate(([0], np.cumsum(np.bincount(shot_of[keep], minlength=shots))))
                                     .astype(np.int64), mapped[keep], coef[keep] % self.dimension)
        n_det = self.num_detectors
        values = np.empty((shots, len(self._order)), dtype=np.int64)
        values[:, self._order] = np.asarray(det, dtype=np.int64)
        return OutputShots(values[:, :n_det], values[:, n_det:], faults, np.asarray(outputs, dtype=np.int64), None,
                           np.asarray(decisions, dtype=np.int64))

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
        dets = np.asarray(shots.detectors, dtype=np.int64)
        obs = np.asarray(shots.observables, dtype=np.int64)
        ptr, row, coef = (np.asarray(a, dtype=np.int64) for a in shots.faults)
        total = dets.shape[0]
        if correction is not None:
            corr = np.asarray(correction)
            if corr.ndim != 3 or corr.shape != (total, 2, n_o):
                raise _error("RF_CORRECTION_OFF_OUTPUT", f"a correction must have the shape (shots, 2, {n_o}) = "
                             f"({total}, 2, {n_o}): an X row and a Z row over the output qudits; got {corr.shape}")
            corr = corr.astype(np.int64) % d
        scalar = shot_index is not None and np.ndim(shot_index) == 0
        index = _shot_indices(shot_index, total)
        n = len(index)
        # The faults of the selected shots, and the correction as faults after the circuit.
        sizes, new_row, new_coef, _ = _shot_entries(ptr, row, coef, index, corr if correction is not None else None,
                                                    self._correction_rows, d)
        if shot_index is not None:
            dets, obs = dets[index], obs[index]
        # A shot without faults and with the noiseless detector values leaves the noiseless output.
        f = np.ones(n, dtype=np.float64)
        rest = (sizes > 0) | dets.any(axis=1) | obs.any(axis=1)
        if rest.any():
            syndromes = np.concatenate((dets[rest], obs[rest]), axis=1)[:, self._order] % d
            if self._corrector is None:
                self._corrector = m.ExactCorrector(self.model)
            new_ptr = np.concatenate(([0], np.cumsum(sizes[rest]))).astype(np.int64)
            hyp = m.Hypothesis(new_ptr, new_row, new_coef)
            res = self._corrector.correct(syndromes, hyp, np.zeros((int(rest.sum()), n_o), dtype=np.int64))
            hit = ~res.outside & ~res.predictions.any(axis=1)
            f[rest] = np.where(hit, np.power(float(d), -res.rank.astype(np.float64)), 0.0)
        return float(f[0]) if scalar else f


def compile_fidelity(circuit: Circuit, output=None, *, name=None, merge: bool = True,
                     allow_independent_observables: bool = False) -> OutputFidelity:
    """
    The exact per-shot fidelity of a circuit's output register (section 22 of `MAGIC.md`).

    Args:
        circuit (Circuit): A noisy circuit accepted by `sdim.magic`.
        output (optional): The output qudits. Defaults to the circuit's `OUTPUT_QUBITS` register.
        name (str, optional): The register to use when the circuit declares several.
        merge (bool): Merge mechanisms with one generator on the same line, as `sdim.magic.model`
            does. With False every noise gate is one mechanism with one row per unit fault.
            Defaults to True.
        allow_independent_observables (bool): For qubit circuits without decisions, accept random
            logical observables only when their joint independence from the other readouts and
            undone output is certified for every fault. Their raw bits are returned in their
            original columns; only the remaining targets enter the conditional error model.

    Returns:
        OutputFidelity: Its `sample` and `evaluate` give shots and their fidelities.

    Raises:
        MagicCircuitError: `RF_NO_OUTPUT` if there is no output register, `RF_RECORD_ON_OUTPUT` if
            an output qudit is measured, `RF_OUTPUT_NOT_STRICT` if the noiseless output is not
            shown to be one fixed pure state (section 22.4), and the refusals of `sdim.magic.analyze`.
    """
    return OutputFidelity(circuit, output, name=name, merge=merge,
                          allow_independent_observables=allow_independent_observables)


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


# ------------------------------------------------------------------------------- the helpers
def _qudits_of(op, n: int) -> list:
    """The qudits that an instruction acts on (a gate, a measurement, a reset or a noise gate)."""
    params = op.params or {}
    if op.name == "CCZ":
        return [int(q) % n for q in params.get("qudits", ())]
    if op.name in ("TPP", "TPP_INV", "SPP", "SPP_INV"):
        return [int(q) % n for q in _pauli_qudits(params["pauli"])]
    out = []
    if op.qudit_index is not None:
        out.append(int(op.qudit_index) % n)
    if op.target_index is not None:
        out.append(int(op.target_index) % n)
    return out


def _pauli_qudits(pauli) -> list:
    """The qudits of a Pauli product, text or structured, without reading its powers."""
    if isinstance(pauli, str):
        return [int(m.group(1)) for m in re.finditer(r"[XYZxyz]\s*([0-9]+)", pauli)]
    return [int(f[0]) for f in pauli]


def _last_events(circuit: Circuit) -> tuple:
    """Per qudit: the index of its last gate, and of its last M, M_X or RESET (-1 for none)."""
    n = circuit.num_qudits
    last_gate = [-1] * n
    last_end = [-1] * n
    for i, op in enumerate(circuit.operations):
        name = op.name
        if name in _ANNOTATIONS or name in ("N1", "N2"):
            continue
        qs = _qudits_of(op, n)
        if name in _M_GATES or name == "RESET":
            for q in qs:
                last_end[q] = i
        else:
            for q in qs:
                last_gate[q] = i
    return last_gate, last_end


def output_candidates(circuit: Circuit) -> list:
    """
    The qudits that are live at the end of the circuit: acted on by a gate, with no `M`, `M_X` or
    `RESET` on them after their last gate, in increasing order.

    A candidate is not a promise: `output_is_deterministic` decides it. A qudit measured and then
    gated again (`M 0`, `H 0`) is a candidate, but its state depends on the outcome.

    Args:
        circuit (Circuit): The circuit.

    Returns:
        list: The candidate qudits.
    """
    if not isinstance(circuit, Circuit):
        raise TypeError(f"output_candidates needs a Circuit, not {type(circuit).__name__}")
    last_gate, last_end = _last_events(circuit)
    return [q for q in range(circuit.num_qudits) if last_gate[q] >= 0 and last_gate[q] > last_end[q]]


def _helper_qudits(circuit: Circuit, qudits, surface: str) -> list:
    if not isinstance(circuit, Circuit):
        raise TypeError(f"{surface} needs a Circuit, not {type(circuit).__name__}")
    qudits = list(qudits)
    if not qudits:
        raise ValueError(f"{surface}: malformed qudit list: it is empty")
    out = _output_qudits(circuit, qudits, None)
    last_gate, last_end = _last_events(circuit)
    measured = _measured_qudits(circuit)
    for q in out:
        late = [i for i in measured.get(q, []) if i > last_gate[q]]
        if late:
            raise _error("RF_OUTPUT_MEASURED", f"qudit {q} is measured after its last gate ({circuit.operations[late[0]].name} "
                         f"at instruction {late[0]}): its state is the outcome. Move the output to a fresh qudit "
                         "(RESET and SWAP) or leave the qudit out.")
    return out


def _decide(circuit: Circuit, qudits: list) -> tuple:
    """(verdict, message, out): verdict True, False, or None for undecided."""
    out = _Output(circuit, qudits)
    if out.verdict == "strict":
        return True, "", out
    rows = out.rows
    d = rows.d
    # Certificate 1: an output Pauli whose value the records fix but the state does not.
    if d == 2:
        rec_rows = _Rows(out.undone, qudits, records=True)
        axes = _circuit_axes(rec_rows, records=True)
    else:
        rec_rows = _Rows(circuit, qudits, records=True)
        axes = _circuit_axes(rec_rows, records=True) + _undo_axes(rec_rows, out.undo)
    frames = _frame_kernel(rec_rows, axes)
    det = _Echelon(d)
    for c in out.generators:
        det.insert({a: v for a, v in enumerate(c) if v})
    for vec in frames:
        gen = {a: v for a, v in vec.items() if not isinstance(a, tuple)}
        if not gen:
            continue
        rest, _ = det.reduce(gen)
        if rest:
            label = rec_rows.label([gen.get(a, 0) for a in range(2 * rec_rows.n_o)])
            text = out.text(rec_rows.coefficients(label))
            recs = sorted(j for j in ((a[1]) for a in vec if isinstance(a, tuple)))
            msg = (f"RF_OUTPUT_NOT_DETERMINISTIC: the output Pauli {text} is fixed by the measurements {recs} (0-based, "
                   "in circuit order) and not by the state alone, so the output depends on their outcomes. Close "
                   "its frame with Pauli feedback that undoes the byproduct of each outcome (extract_frame gives the "
                   "records and their coefficients).")
            return False, msg, out
    # Certificate 2: no rotation of non-Clifford weight acts on the output, so the output is the
    # reduced state of a stabilizer state, and it is mixed when it has fewer than n_O stabilizers.
    lam = rows.lam
    if all((lam * ax.weight) % d == 0 for ax in out.circuit_axes):
        msg = (f"RF_OUTPUT_NOT_DETERMINISTIC: no rotation acts on the output on qudits {rows.output}, so it is the "
               f"reduced state of a stabilizer state, and only {len(out.stabilizers)} of its {rows.n_o} directions are "
               "fixed: it is entangled with the rest of the circuit or depends on measurement outcomes (Pauli "
               "feedback closes such a frame, see extract_frame).")
        return False, msg, out
    # Certificate 3: every axis that acts on the output is its output part times stabilizers of the
    # T-free state, so the rotations are local, and the output is pure exactly when the T-free output is.
    if _rotations_are_local(rows):
        skeleton = _kernel([dict(z) and {("D2", k): v for k, v in z.items()} for z in rows.gen_zeta], d)
        if len(skeleton) < rows.n_o:
            msg = (f"RF_OUTPUT_NOT_DETERMINISTIC: the output on qudits {rows.output} is entangled with the rest of the "
                   f"circuit: its rotations act on it alone, and without them it has {len(skeleton)} of {rows.n_o} "
                   "stabilizers.")
            return False, msg, out
    return None, _not_strict_message(out), out


def _rotations_are_local(rows: _Rows) -> bool:
    """
    Whether every axis that acts on the output equals, on the state of the T-free circuit, the
    rotation about its own output part: that part commutes with every axis and has the gauge row
    of the axis.
    """
    d = rows.d
    for g in range(rows.n_axes):
        gen = rows.img_gen[g]
        if not gen:
            continue
        # The output part of the axis, read from its shifts of the generators: s(Z_i) = -x_i and s(X_i^-1) = -z_i.
        label = {}
        for a, v in gen.items():
            i, kind = divmod(a, 2)
            x, z = label.get(i, (0, 0))
            if kind == 0:
                x = v % d
            else:
                z = v % d
            label[i] = (x, z)
        c = rows.coefficients(label)
        if _combine(rows.gen_zeta, c, d) != rows.kappa(g):
            return False
        for h in range(rows.n_axes):
            if sum(int(c[a]) * v for a, v in rows.img_gen[h].items()) % d:
                return False
    return True


def output_is_deterministic(circuit: Circuit, qudits, explain: bool = False):
    """
    Whether the noiseless state on `qudits` is pure and the same for every measurement outcome.

    True when the construction of section 22.3 of `MAGIC.md` undoes the rotations of the output
    and leaves n_O deterministic Paulis on it (Proposition 22.2). False when an output Pauli is
    fixed by measurement records but not by the state alone (its value depends on the outcomes),
    or when no rotation of non-Clifford weight acts on the qudits and they have fewer than n_O
    stabilizers. Every True and False is proven.

    Args:
        circuit (Circuit): The circuit. Noise is ignored.
        qudits: The qudits, in any order.
        explain (bool): Return (bool, message) with the reason for False ("" for True).

    Returns:
        bool, or (bool, str) with `explain`.

    Raises:
        MagicCircuitError: `RF_OUTPUT_UNDECIDED` when neither holds (the rotations that act on the
            qudits are not undone by rotations about output Paulis), `RF_OUTPUT_MEASURED` when a
            qudit is measured after its last gate, and the refusals of `sdim.magic` for a circuit
            whose T gates do not commute.
        ValueError: For an empty list, a repeated qudit or a qudit the circuit does not have.
    """
    qs = _helper_qudits(circuit, qudits, "output_is_deterministic")
    verdict, message, _ = _decide(circuit, qs)
    if verdict is None:
        raise _error("RF_OUTPUT_UNDECIDED", message)
    return (verdict, message) if explain else verdict


def output_state(circuit: Circuit, qudits) -> OutputState:
    """
    The noiseless output of `circuit` on `qudits` as |phi> = R |S> (section 22.7 of `MAGIC.md`).

    Args:
        circuit (Circuit): The circuit. Noise is ignored.
        qudits: The qudits. `OutputState.qudits` keeps their order, and the other fields do not
            depend on it.

    Returns:
        OutputState: The rotations R, the Pauli stabilizers of |phi> and the Clifford Paulis that
            complete them to the stabilizers of |S>.

    Raises:
        MagicCircuitError: `RF_OUTPUT_NOT_DETERMINISTIC` (with its reason) when
            `output_is_deterministic` is False, and what it raises.
    """
    qs = _helper_qudits(circuit, qudits, "output_state")
    verdict, message, out = _decide(circuit, sorted(qs))
    if verdict is None:
        raise _error("RF_OUTPUT_UNDECIDED", message)
    if not verdict:
        raise _error("RF_OUTPUT_NOT_DETERMINISTIC", message.split(": ", 1)[1])
    state = _state_of(out)
    return OutputState(tuple(qs), state.rotations, state.pauli_stabilizers, state.clifford_paulis)


def extract_frame(circuit: Circuit, operator_, *, minimal: bool = True) -> list:
    """
    The records whose combination fixes the value of a Pauli at the end of the circuit (section 22.8).

    The Pauli P = W(mu) of `operator_` (the text of `TPP`, such as "X3*Z5^2", or (qudit, x, z)
    triples) has, on every shot of the noiseless circuit, the eigenvalue omega**v with
    v = r + sum_i alpha_i m_i, m_i the record values. The frame is alpha.

    Args:
        circuit (Circuit): The circuit. Noise is ignored.
        operator_: The Pauli product.
        minimal (bool): Reduce alpha by the deterministic combinations of records, so that it reads
            the earliest records it can. Defaults to True. With False the first solution found is
            returned.

    Returns:
        list: Pairs (k, alpha) with rec[-k] the record (k = num_records - index) and alpha its
            coefficient, in increasing record index. At q = 2 every alpha is 1. An empty list
            means that P is deterministic.

    Raises:
        MagicCircuitError: `RF_NO_FRAME` when no combination of records fixes P.

    xtim's `extract_frame` differs in three ways (section 22.8 of `MAGIC.md`). It returns [] for
    a Pauli whose expectation no record controls, a magic direction included (Z0, X0 and Y0 after
    `H 0; T 0`), where sdim raises `RF_NO_FRAME` because no records fix the value. On
    `H 0; T 0; CX 0 1; M 1` it returns [] for Z0, whose value is the record, where sdim returns
    [(1, 1)]. Its `minimal=True` frame is the reduction of its own echelon basis of records and
    its `minimal=False` frame is a declared `PAULI_EXPECTATION` frame, where sdim reduces toward
    the earliest records or returns the first solution. Neither is a frame of fewest records in
    general.
        ValueError: For a malformed Pauli product.
    """
    if not isinstance(circuit, Circuit):
        raise TypeError(f"extract_frame needs a Circuit, not {type(circuit).__name__}")
    d = circuit.dimension
    product = parse_pauli_product(operator_, d, circuit.num_qudits)
    factors = sorted(product.factors)
    qudits = [q for q, _, _ in factors]
    rows = _Rows(circuit, qudits, records=True)
    label = {i: (x, z) for i, (_, x, z) in enumerate(factors)}
    target = rows.coefficients(label)
    axes = _circuit_axes(rows, records=True)
    if d == 2:
        return _qubit_frame(rows, axes, target, product.text, minimal)
    idents = list(range(2 * rows.n_o)) + [("r", j) for j in range(rows.n_rec_t)]
    cols = _columns(rows, axes, idents)
    gen_part = _combine(cols[:2 * rows.n_o], target, d)
    sol = _solve(cols[2 * rows.n_o:], {k: (-v) % d for k, v in gen_part.items()}, d)
    if sol is None:
        raise _error("RF_NO_FRAME", f"no combination of measurement records fixes the value of {product.text}: it has a "
                     "direction that the state leaves random and no measurement reads")
    alpha = {j: (-v) % d for j, v in sol.items() if v % d}
    if minimal and alpha:
        det_rec = _kernel(cols[2 * rows.n_o:], d)
        ech = _Echelon(d, order=lambda j: -j)
        for vec in det_rec:
            ech.insert(vec)
        alpha, _ = ech.reduce(alpha)
    n_rec = rows.n_rec_t
    return [(n_rec - j, int(v)) for j, v in sorted(alpha.items())]


def _qubit_frame(rows: _Rows, axes: list, target: list, text: str, minimal: bool) -> list:
    """extract_frame at q = 2, from the deterministic combinations of Proposition 22.6."""
    frames = _frame_kernel(rows, axes)
    gen_parts = [{a: v for a, v in f.items() if not isinstance(a, tuple)} for f in frames]
    sol = _solve(gen_parts, {a: 1 for a, v in enumerate(target) if v % 2}, 2)
    if sol is None:
        raise _error("RF_NO_FRAME", f"no combination of measurement records fixes the value of {text}: it has a "
                     "direction that the state leaves random and no measurement reads")
    alpha: dict = {}
    for i, v in sol.items():
        _add(alpha, {a[1]: x for a, x in frames[i].items() if isinstance(a, tuple)}, v, 2)
    if minimal and alpha:
        # The deterministic combinations of records alone, to read the earliest records.
        ech = _Echelon(2, order=lambda j: -j)
        for vec in _kernel(gen_parts, 2):
            row: dict = {}
            for i, v in vec.items():
                _add(row, {a[1]: x for a, x in frames[i].items() if isinstance(a, tuple)}, v, 2)
            ech.insert(row)
        alpha, _ = ech.reduce(alpha)
    n_rec = rows.n_rec_t
    return [(n_rec - j, 1) for j in sorted(alpha)]


def correction_from_observables(fidelity: OutputFidelity, predictions, duals) -> np.ndarray:
    """
    The Pauli correction on the output from a decoder's predicted observable shifts.

    `duals[j]` is the Pauli on the output register that undoes a shift 1 of observable j: its
    row 0 holds the powers of X and row 1 the powers of Z of the output qudits in register order.
    The correction of a shot is sum_j predictions[shot, j] duals[j] mod q, the Pauli that undoes
    the predicted shifts.

    Args:
        fidelity (OutputFidelity): For q, the observables and the output register.
        predictions: (shots, num_observables) integers, the predicted shifts. Read mod q.
        duals: (num_observables, 2, n_O) integers. Read mod q.

    Returns:
        np.ndarray: (shots, 2, n_O) int64, for `OutputFidelity.evaluate(..., correction=)`.

    Raises:
        ValueError: If a shape is wrong.
    """
    d = fidelity.dimension
    n_obs = fidelity.num_observables
    n_o = len(fidelity.output)
    p = np.asarray(predictions)
    du = np.asarray(duals)
    if p.ndim != 2 or p.shape[1] != n_obs:
        raise ValueError(f"predictions must have the shape (shots, {n_obs}), one column per observable; got {p.shape}")
    if du.shape != (n_obs, 2, n_o):
        raise ValueError(f"duals must have the shape ({n_obs}, 2, {n_o}): per observable a Pauli on the {n_o} output "
                         f"qudits; got {du.shape}")
    p = p.astype(np.int64) % d
    du = du.astype(np.int64).reshape(n_obs, 2 * n_o) % d
    out = np.zeros((p.shape[0], 2 * n_o), dtype=np.int64)
    for j in range(n_obs):
        out = (out + p[:, j:j + 1] * du[j] % d) % d
    return out.reshape(-1, 2, n_o)


class _RecordLaw:
    """
    The law of the records and the V_k given a shot's faults (section 22.6 of `MAGIC.md`).

    Given the faults, the joint law of the records and the shifts of the V_k is uniform on an
    affine space (Proposition 22.4, and Proposition 22.7 at q = 2), whose directions are the
    annihilator of Lambda_F, the combinations J of records and V_k that the faults leave
    deterministic. Lambda_F depends on the faults only through the rotation totals T_g of the axes,
    so it is computed once per pattern of totals. A shot that drew the shifts x_V of the V_k then has
    the fidelity given every record

        F = q**-(n_O - rank pi_V Lambda_F)   if J_V . x_V = 0 for every J in Lambda_F, else 0,

    whatever the records were (Theorem 22.8).
    """

    def __init__(self, fidelity):
        out = fidelity._out
        d = out.dimension
        self.d = d
        rows = _Rows(_corrected_and_undone(out) if d == 2 else out.circuit, out.rows.output, records=True)
        n_r, n_v = rows.n_rec_t, len(out.generators)
        self.n_r, self.n_v = n_r, n_v
        vs = [list(c) for c in out.generators]
        # The axes of the model, in its order: weight, phase, kappa, img over the targets (records, then V_k).
        axes = []
        for g in range(rows.n_axes):
            img = dict(rows.img_rec[g])
            for k, c in enumerate(vs):
                v = sum(int(c[a]) * x for a, x in rows.img_gen[g].items()) % d
                if v:
                    img[n_r + k] = v
            axes.append((int(rows.weight[g]), int(rows.phase[g]) % d, rows.kappa(g), img))
        if d != 2:
            for ax in _undo_axes(rows, out.undo):
                img = {}
                for k, c in enumerate(vs):
                    v = (-sum(int(c[a]) * x for a, x in ax.s.items())) % d
                    if v:
                        img[n_r + k] = v
                axes.append((int(ax.weight), int(ax.phase) % d, ax.kappa, img))
        modulus = 9 if d == 3 else 8 if d == 2 else d
        if [ax[0] % modulus for ax in axes] != [int(w) % modulus for w in fidelity.model.axis_sign]:
            raise RuntimeError("the record law and the model disagree on the axes")
        self.axes = axes

        zeta = [dict(rows.rec_zeta[j]) for j in range(n_r)] + [_combine(rows.gen_zeta, c, d) for c in vs]
        # K': the combinations whose gauge row is a combination of the rows kappa_g.
        span = _Echelon(d)
        for ax in axes:
            span.insert({k: v % d for k, v in ax[2].items() if v % d})
        columns = []
        for z in zeta:
            rest, _ = span.reduce({k: v % d for k, v in z.items() if v % d})
            columns.append(rest)
        self.basis = _kernel(columns, d)            # dicts over targets
        # (D1) on K': otherwise a record has a law that is not uniform on a coset (a Born record).
        for vec in self.basis:
            if self._d1(vec):
                raise _error("RF_BORN_RECORD", "a combination of records has a law that is not uniform on a coset given "
                             "the faults ((D1) fails on it, section 22.6 of MAGIC.md), as an M_X of a qudit in a T "
                             "state does. RecordFidelity conditions on records with such laws only in xtim. "
                             "OutputFidelity.evaluate conditions on the detectors and observables and accepts the "
                             "circuit.")
        self.zeta = zeta
        self.base = [self._linear(vec, {}) for vec in self.basis]
        # A rotation total T_g adds c_g (J . img_g) kappa_g to the map of J (Proposition 22.4, and
        # Proposition 22.7 at q = 2, where only the axes of odd weight count). The axes that no
        # combination of K' sees do not change Lambda_F and are left out.
        self.seen: dict = {}
        for g, ax in enumerate(axes):
            if d == 2 and not ax[0] % 2:
                continue
            col = {i: s for i, vec in enumerate(self.basis) if (s := self._img(ax, vec))}
            if col:
                self.seen[g] = col
        lam = 2 if d == 3 else 1
        self.scale = {g: 1 if d == 2 else lam * (axes[g][0] % d) % d for g in self.seen}
        self.cache: dict = {}

    def _img(self, ax, vec):
        return sum(c * ax[3].get(j, 0) for j, c in vec.items()) % self.d

    def _d1(self, vec) -> bool:
        d = self.d
        mat: dict = {}
        for w, _, kap, img in self.axes:
            s = self._img((w, 0, kap, img), vec)
            f = (w % 2) * s % 2 if d == 2 else w * s % d
            if not f:
                continue
            items = sorted((k, v % d) for k, v in kap.items() if v % d)
            for i, (k1, v1) in enumerate(items):
                for k2, v2 in items[i:]:
                    _add(mat, {(k1, k2): v1 * v2 % d}, f, d)
        return bool(mat)

    def _linear(self, vec, rotated) -> dict:
        """
        The coefficient of the gauge values u in J . x(u) for J = vec, given the rotation totals
        `rotated` {axis: T_g}: zero exactly when J is deterministic given the faults.
        """
        d = self.d
        out: dict = {}
        for j, c in vec.items():
            _add(out, self.zeta[j], c, d)
        if d == 2:
            half: dict = {}
            for g, (w, b, kap, img) in enumerate(self.axes):
                if not self._img((w, b, kap, img), vec):
                    continue
                w %= 8
                bits = {k: 1 for k, v in kap.items() if v % 2}
                if w % 4 == 2:
                    _add(out, bits, 1, 2)
                elif w % 2:
                    if b % 2:
                        _add(out, bits, 1, 2)
                    if rotated.get(g, 0) % 2:
                        _add(out, bits, 1, 2)
                    step = 1 if w % 4 == 1 else -1
                    for k in bits:
                        half[k] = half.get(k, 0) + step
            for k, v in half.items():
                if (v // 2) % 2:
                    _add(out, {k: 1}, 1, 2)
            return out
        lam = 2 if d == 3 else 1
        for g, (w, b, kap, img) in enumerate(self.axes):
            s = self._img((w, b, kap, img), vec)
            if s:
                _add(out, kap, lam * (w % d) % d * s % d * ((b + rotated.get(g, 0)) % d) % d, d)
        return out

    def pattern(self, rotated: dict):
        """(rows of pi_V Lambda_F in echelon form as an array, F when they all vanish) for the totals."""
        d = self.d
        seen = self.seen
        key = tuple(sorted((g, v % d) for g, v in rotated.items() if v % d and g in seen))
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        cols = [dict(c) for c in self.base]
        for g, total in key:
            kap = self.axes[g][2]
            c = self.scale[g] * total % d
            for i, s in seen[g].items():
                _add(cols[i], kap, c * s % d, d)
        lam_f = []
        for comb in _kernel(cols, d):
            total: dict = {}
            for i, c in comb.items():
                _add(total, self.basis[i], c, d)
            lam_f.append(total)
        ech = _Echelon(d)
        for vec in lam_f:
            ech.insert({j - self.n_r: v for j, v in vec.items() if j >= self.n_r})
        rows = np.zeros((len(ech.rows), self.n_v), dtype=np.int64)
        for i, row in enumerate(ech.rows.values()):
            for k, v in row.items():
                rows[i, k] = v
        hit = (rows, float(d) ** -(self.n_v - len(ech.rows)))
        self.cache[key] = hit
        return hit


def _signed_row(basis: dict, h: int, a: int, phase: int | None = None, rng=None) -> int:
    """
    Insert a signed character or complete its sign conditional on the previous rows.
    The character translates by a and multiplies by i**phase * (-1)**(h.t) at
    axis label t. Applying (k,b,p) next therefore adds p + 2 a.k to the phase.
    """
    shift = 0
    while h:
        pivot = h.bit_length() - 1
        if pivot not in basis:
            break
        k, b, p = basis[pivot]
        shift += p + 2 * (a & k).bit_count()
        h ^= k
        a ^= b
    if phase is None:
        # Only the low bit is fixed for an independent row. A dependent
        # product has to give +1, including its Pauli multiplication sign.
        bit = int(rng.integers(2)) if h and rng is not None else 0
        phase = ((a & h).bit_count() % 2 + 2 * bit - shift) % 4
    reduced = (phase + shift) % 4
    if h:
        if (reduced ^ (a & h).bit_count()) & 1:
            raise RuntimeError("inconsistent qubit character phase")
        basis[h.bit_length() - 1] = h, a, reduced
    elif reduced:
        raise ValueError("the measured shifts are outside the joint fault law")
    return phase


class _QubitReplay:
    """Condition the record characters on the original D,V before applying a correction."""

    def __init__(self, law: _RecordLaw, model):
        self.model = model
        span = _Echelon(2)
        for g, (_, _, kappa, _) in enumerate(law.axes):
            span.insert(kappa, {g: 1})

        def coordinates(row: dict) -> int:
            rest, comb = span.reduce(row, {})
            if rest:
                raise RuntimeError("a record character lies outside the axis span")
            return sum(1 << g for g in comb)

        # Coordinates in independent axis rows, indexed by their original
        # axis numbers so that pairing with an image mask needs no remap.
        self.kappa = [coordinates(ax[2]) for ax in law.axes]
        self.weight = [w * (1 - 2 * b) for w, b, _, _ in law.axes]
        self.targets = [0] * model.num_targets
        for g in range(len(law.axes)):
            for j in model.img(g):
                self.targets[j] |= 1 << g
        self.records = []
        # _kernel visits records first. Every V is deterministic without
        # noise, so the remaining basis elements are individual V targets.
        for vec, base in zip(law.basis, law.base):
            if all(j < law.n_r for j in vec):
                a = sum(1 << g for g, ax in enumerate(law.axes) if law._img(ax, vec))
                self.records.append((coordinates(base), a))

    def _row(self, a: int, rotated: dict, h: int = 0) -> tuple:
        p = 0
        for g in rotated:
            if a & (1 << int(g)):
                p += self.weight[g]
                if self.weight[g] & 1:
                    h ^= self.kappa[g]
        return h, p

    def correct(self, physical, corrected, observed, rng) -> list:
        """One compatible V representative for Theorem 22.8, not a measurement sample."""
        shifts, rotated = self.model.totals(physical)
        known = {}
        for j, a in enumerate(self.targets):
            h, p = self._row(a, rotated)
            _signed_row(known, h, a, p + 2 * (int(observed[j]) ^ int(shifts.get(j, 0))))

        records = {}
        # The unknown direct record shift and constant sign are the same
        # under every correction. Sample their combination with the outcome.
        for base, a in self.records:
            h, _ = self._row(a, rotated, base)
            if h:
                phase = _signed_row(known, h, a, rng=rng)
                _signed_row(records, h, a, phase)

        # The old V measurements are hypothetical. Only the record
        # characters are imposed on the corrected V measurements.
        shifts, rotated = self.model.totals(corrected)
        values = []
        for j in range(self.model.num_detectors, len(self.targets)):
            a = self.targets[j]
            h, p = self._row(a, rotated)
            phase = _signed_row(records, h, a)
            if (phase - p) & 1:
                raise RuntimeError("inconsistent corrected output phase")
            values.append(((phase - p) // 2 + shifts.get(j, 0)) % 2)
        return values


class RecordFidelity:
    """
    The exact fidelity of the output given every record of the shot, as xtim's `RecordFidelity`.

    `RecordFidelity(fidelity).evaluate(shots, shot_index, correction=, threads=)` gives, for each
    shot of `OutputFidelity.sample`, the fidelity of the output with its noiseless state given the
    shot's faults and the values of all its records (Theorem 22.8 of `MAGIC.md`), where
    `OutputFidelity.evaluate` conditions on the detectors and observables only. The two have the
    same mean under any post-selection on the detectors and observables, when the correction reads
    the detectors and observables only (Proposition 22.5). The shot's records need not be known:
    its shifts of the V_k (`OutputShots.outputs`) carry what they say about the output.

    Args:
        fidelity (OutputFidelity or Circuit): The evaluator, or a circuit to compile one from.

    Raises:
        MagicCircuitError: `RF_BORN_RECORD` (at the first `evaluate`) when a combination of records
            has a law that is not uniform on a coset given the faults.
    """

    def __init__(self, fidelity):
        self._fidelity = fidelity if isinstance(fidelity, OutputFidelity) else compile_fidelity(fidelity)
        self._law = None
        self._tau: dict = {}
        self._replay = None

    def evaluate(self, shots, shot_index=None, *, correction=None, keep_memo: bool = False, threads=1, seed=None):
        """
        The exact fidelity of each shot given its faults and every record.

        Args:
            shots (OutputShots): Shots from `OutputFidelity.sample`, with their `outputs`.
            shot_index (optional): None for every shot, an index (a float is returned), or a
                sequence of indices.
            correction (optional): As for `OutputFidelity.evaluate`. A correction that rotates
                an axis of the undo requires shots with `OutputShots.coins`. At q = 2, replay
                conditions the hidden records on the measured shifts and original outputs.
                At odd q, replay uses the shot's gauge coins and draws missing ones from `seed`.
            keep_memo (bool): Accepted for xtim's signature. The patterns of rotation totals stay
                cached in this object.
            threads: An int >= 1 or "auto", as in xtim. The values do not depend on it, and the
                evaluation runs on one thread.
            seed (optional): Seed for missing information. Reuse the same integer seed and
                original shots for qubit corrections on a common hidden history, including
                reordered or repeated indices. None draws fresh randomness on each call.

        Returns:
            np.ndarray or float: F per shot, float64.

        Raises:
            ValueError: If `shots` has no `outputs`, or threads is not valid.
            MagicCircuitError: `RF_BORN_RECORD` (see the class), `RF_CORRECTION_OFF_OUTPUT` for a
                correction of the wrong shape, and `RF_CORRECTION_ROTATES_OUTPUT` for a correction
                that rotates an axis of the undo on shots without coins.
        """
        if not (threads == "auto" or (isinstance(threads, (int, np.integer)) and not isinstance(threads, bool)
                                      and threads >= 1)):
            raise ValueError(f"threads must be an int >= 1 or 'auto', not {threads!r}")
        fid = self._fidelity
        if getattr(shots, "outputs", None) is None:
            raise ValueError("RecordFidelity needs the shifts of the V_k that each shot drew (OutputShots.outputs): "
                             "draw the shots with OutputFidelity.sample")
        if self._law is None:
            self._law = _RecordLaw(fid)
        law = self._law
        d = fid.dimension
        model = fid.model
        n_o = len(fid.output)
        x_v = np.asarray(shots.outputs, dtype=np.int64) % d
        total = x_v.shape[0]
        ptr, row, coef = (np.asarray(a, dtype=np.int64) for a in shots.faults)
        corr = None
        if correction is not None:
            corr = np.asarray(correction)
            if corr.ndim != 3 or corr.shape != (total, 2, n_o):
                raise _error("RF_CORRECTION_OFF_OUTPUT", f"a correction must have the shape (shots, 2, {n_o}) = "
                             f"({total}, 2, {n_o}): an X row and a Z row over the output qudits; got {corr.shape}")
            corr = corr.astype(np.int64) % d
        scalar = shot_index is not None and np.ndim(shot_index) == 0
        index = _shot_indices(shot_index, total)
        n = len(index)
        x_sel = x_v[index].copy()
        counts, rows_used, coefs, shot_of = _shot_entries(ptr, row, coef, index, corr, fid._correction_rows, d)
        if corr is not None:
            x_sel = self._corrected_outputs(shots, index, corr, x_sel, counts, rows_used, coefs, seed)
        # The rotation totals of the axes that change Lambda_F, one row per shot, the correction included.
        axes = list(law.seen)
        column = {g: i for i, g in enumerate(axes)}
        totals = np.zeros((n, len(axes)), dtype=np.int64)
        if axes and len(rows_used):
            tau = self._tau
            for r in np.unique(rows_used).tolist():
                if r not in tau:
                    tau[r] = [(column[g], v % d) for g, v in model.tau(r).items() if g in column and v % d]
            lens = np.array([len(tau[r]) for r in rows_used.tolist()], dtype=np.int64)
            ent_ax = np.array([a for r in rows_used.tolist() for a, _ in tau[r]], dtype=np.int64)
            ent_val = np.array([v for r in rows_used.tolist() for _, v in tau[r]], dtype=np.int64)
            np.add.at(totals, (np.repeat(shot_of, lens), ent_ax), np.repeat(coefs, lens) * ent_val % d)
            totals %= d
        # Group the shots by their totals: shots without a rotation first, then by an exact integer key
        # when the totals fit in 62 bits, else by the rows themselves.
        bits = max(1, (d - 1).bit_length())
        if len(axes) * bits <= 62:
            shift = np.arange(len(axes), dtype=np.int64) * bits
            keys = (totals << shift).sum(axis=1) if len(axes) else np.zeros(n, dtype=np.int64)
            uniq, first_of, which = np.unique(keys, return_index=True, return_inverse=True)
            patterns = totals[first_of]
        else:
            patterns, which = np.unique(totals, axis=0, return_inverse=True)
        which = np.asarray(which).reshape(-1)
        out = np.empty(n, dtype=np.float64)
        order = np.argsort(which, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(np.bincount(which, minlength=len(patterns)))))
        for u in range(len(patterns)):
            members = order[bounds[u]:bounds[u + 1]]
            rotated = {axes[i]: int(v) for i, v in enumerate(patterns[u].tolist()) if v}
            rows_v, value = law.pattern(rotated)
            ok = ~_product_mod(x_sel[members], rows_v.T, d).any(axis=1)
            out[members] = np.where(ok, value, 0.0)
        return float(out[0]) if scalar else out

    def _corrected_outputs(self, shots, index, corr, x_sel, counts, rows_used, coefs, seed):
        """
        A representative of the corrected V shifts given the records (section 22.6).
        A correction that rotates no axis adds its row f.
        """
        fid = self._fidelity
        model = fid.model
        d = fid.dimension
        n_o = len(fid.output)
        n_det = model.num_detectors
        rows_of = fid._correction_rows
        shift = np.zeros((n_o, 2, n_o), dtype=np.int64)
        rotates = np.zeros((n_o, 2), dtype=bool)
        for i in range(n_o):
            for kind in range(2):
                r = int(rows_of[i, kind])
                if r < 0:
                    continue
                rotates[i, kind] = bool(model.tau(r))
                for k, v in model.f(r).items():
                    if k >= n_det:
                        shift[i, kind, k - n_det] = v % d
        c = corr[index]                                     # (shots, 2, n_O)
        replay = ((np.transpose(c, (0, 2, 1)) != 0) & rotates[None, :, :]).any(axis=(1, 2))
        plain = ~replay
        flat = np.transpose(c[plain], (0, 2, 1)).reshape(-1, 2 * n_o)
        x_sel[plain] = (x_sel[plain] + _product_mod(flat, shift.reshape(2 * n_o, n_o), d)) % d
        if not replay.any():
            return x_sel
        coins = getattr(shots, "coins", None)
        if coins is None:
            hint = ("shots of a circuit with decisions keep the decisions and not the coins, so use "
                    "OutputFidelity.evaluate with this correction") if fid.num_decisions else \
                "draw the shots with OutputFidelity.sample, which keeps them (OutputShots.coins)"
            raise _error("RF_CORRECTION_ROTATES_OUTPUT", "the correction anticommutes with a rotation of the undo, so "
                         f"its effect given the records depends on the gauge coins of the shot: {hint}")
        if self._replay is None:
            self._replay = _QubitReplay(self._law, model) if d == 2 else fid._sampler(0)
        sampler = self._replay
        gptr = np.asarray(model.generator_ptr, dtype=np.int64)
        rng = np.random.default_rng(seed)
        if d == 2:
            entropy = int.from_bytes(rng.bytes(16), "little")
        starts = np.concatenate(([0], np.cumsum(counts)))
        for s in np.flatnonzero(replay).tolist():
            faults: dict = {}
            for e in range(int(starts[s]), int(starts[s + 1])):
                r, v = int(rows_used[e]), int(coefs[e])
                mech = int(np.searchsorted(gptr, r, side="right")) - 1
                vec = faults.setdefault(mech, [0] * int(gptr[mech + 1] - gptr[mech]))
                vec[r - int(gptr[mech])] = (vec[r - int(gptr[mech])] + v) % d
            pairs = sorted(faults.items())
            if d == 2:
                shot = int(index[s])
                observed = np.concatenate((shots.detectors[shot], shots.observables[shot]),
                                          dtype=np.int64)[fid._order]
                physical = [(i, v) for i, v in pairs if gptr[i] < fid.num_fault_rows]
                x_sel[s] = sampler.correct(physical, pairs, np.concatenate((observed, shots.outputs[shot])),
                                           np.random.default_rng([entropy, shot]))
                continue
            drawn = coins.of_shot(int(index[s]))
            _, columns = sampler._shot(pairs, drawn)
            for k in columns:
                if k not in drawn:
                    drawn[k] = int(rng.integers(d))
            x, _ = sampler._shot(pairs, drawn)
            x_sel[s] = x[n_det:n_det + n_o] % d
        return x_sel


__all__ = ["OutputFidelity", "OutputShots", "OutputState", "RecordFidelity", "compile_fidelity",
           "correction_from_observables", "extract_frame", "output_candidates", "output_is_deterministic",
           "output_state"]
