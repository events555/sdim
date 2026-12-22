"""
The operator model of `sdim.magic` with hidden qudits (section 5.4 of `sdim/tableau/MAGIC.md`).

The law of a fault set needs, per fault, its shift f of the detectors and observables and its
shift tau of the axes of the later T gates. To write each fault as an operator on the model
qudits, as the xdem format of xtim does and as the Clifford corrections of section 20 need, a
fault also needs its shift of the axes of the earlier T gates: the strict tau_g = [v_g, p] for
every gate g. This module computes it and builds the reduced model of section 5.4:

- the pivot axes and the gauge coordinates kappa'_g of every axis in the pivot rows,
- the phases b'_g = b_g - kappa'_g . b_pivots,
- the hidden qudits and their rows varsigma_g,
- per row of the fault table an X string chi on the gauge and hidden qudits with
  (kappa'_g | varsigma_g) . chi = tau_g for every gate g.

The shifts of the earlier gates come from the backward sweep of `sdim.magic` run over the
reversed circuit with every Clifford gate inverted. In that circuit a T gate comes after the
faults that follow it in the real circuit, and the sweep reads, for a fault at time t, the
symplectic product of the fault with the axis pushed forward from its gate to t, which is
[v_g, p]. A record that a Pauli controlled by records reads (section 18 of the note) is a qudit
f_r of the normal form there: its measurement is the inverse of the CNOT that writes it, and each
such Pauli is the inverse of its coherent CNOT or CZ from f_r. Nothing in this module is on the
path of the sampler.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import numpy as np

from .circuit import Circuit
from .dem import _gc_paused
from .gatedata import SKIPPED_ANNOTATION_IDS

__all__ = ["MagicOperatorModel", "operator_model"]

# The inverse of every gate of the sweep's op list (gate ids of `sdim.gatedata`). M and M_X do not
# change the components of a Pauli on later faults, so they become the identity (0) in the
# reversed circuit. RESET stays a RESET: a component on the reset qudit does not reach a later fault.
# Annotations (DETECTOR, LOGICAL_OBSERVABLE, TICK, OUTPUT_QUBITS, DECISION) act on no qudit.
_INVERSE_GATE = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 13: 13,
                 14: 0, 15: 0, 16: 16, 19: 0, 20: 0, 21: 0, 22: 22, 1000: 1000,
                 **{g: 0 for g in SKIPPED_ANNOTATION_IDS}}
_T_GATE = 23
# The op code of the sweep for P^a Z^b (a = mul_a, b = mul_inv), the Clifford of a merged run of T gates,
# and those of the Paulis controlled by records.
_DIAG = 1000
_FEEDBACK_OPS = (1001, 1002)


_H, _H_INV, _CNOT, _CNOT_INV, _CZ, _CZ_INV, _M, _M_X, _RESET = 5, 6, 9, 10, 11, 12, 14, 15, 16


def _reversed_sweep(sweep):
    """
    The op list of a prepared circuit reversed, with every gate inverted, for `_forward_responses`.

    Kept on the sweep. A T gate keeps its place (mirrored) and is a T op whose virtual record is
    read by its own axis only, so the target of axis g is Z of its qudit at the gate, pushed
    forward through the later Clifford gates as the sweep goes back over the reversed circuit.

    The Paulis controlled by records (section 18 of `MAGIC.md`) are the coherent gates (18.1) of
    the normal form, on one more qudit f_r per record that they read (slot s of the sweep is qudit
    n_qudits + s). In the kernel's rules `FEEDBACK_X` of power c is CNOT(f_r, q)^c and `FEEDBACK_Z`
    is CZ(f_r, q)^c, and the measurement of the record is CNOT(nu, f_r) for M and
    H CNOT(nu, f_r) H^dag on nu for M_X, which give the M and M_X rules of event 1 of section 5.1.
    The reversed list holds their inverses. So an axis with an X part on nu at the measurement
    carries it to f_r, and each later feedback from f_r moves it onto its qudit, where a later
    fault sees it. The phase S_Z(xz) of a Y feedback acts on f_r alone, which no fault touches,
    and is left out.

    Returns:
        tuple: (gid, qa, qb, mul_a, mul_inv, rec_of_op, probe_at, n_qudits): the reversed op list,
            probe_at[p + 1] the op of the reversed list at which a probe right after op p of the
            sweep reads (p = -1: at the start), and the number of qudits with the record qudits.

    Raises:
        ValueError: If the circuit has a gate this module does not invert.
    """
    found = sweep.__dict__.get("_reversed")
    if found is not None:
        return found
    gid = np.asarray(sweep.gid, dtype=np.int64)
    qa = np.asarray(sweep.qa, dtype=np.int64)
    qb = np.asarray(sweep.qb, dtype=np.int64)
    n_ops = len(gid)
    d = sweep.dimension
    n_qudits = int(sweep.num_qudits)
    is_axis = np.zeros(n_ops, dtype=bool)
    is_axis[sweep.axis_op] = True
    feedback = np.isin(gid, _FEEDBACK_OPS) & ~is_axis
    n_slots = int(qb[feedback].max()) + 1 if feedback.any() else 0
    inverse = np.zeros(n_ops, dtype=np.int64)
    for g in np.unique(gid[~is_axis & ~feedback]).tolist():
        if g not in _INVERSE_GATE:
            raise ValueError(f"the operator model of sdim.magic does not handle the gate with id {g} yet")
        inverse[gid == g] = _INVERSE_GATE[g]
    inverse[is_axis] = _T_GATE
    rec_of_op = np.full(n_ops, -1, dtype=np.int64)
    rec_of_op[sweep.axis_op] = np.arange(len(sweep.axis_op), dtype=np.int64)
    # MUL a is undone by MUL a^-1 (the kernel reads a and a^-1 from mul_a and mul_inv), and P^a Z^b by
    # P^-a Z^-b, since the two commute.
    a_rev = np.asarray(sweep.mul_inv, dtype=np.int64).copy()
    b_rev = np.asarray(sweep.mul_a, dtype=np.int64).copy()
    diag = gid == _DIAG
    a_rev[diag] = (-np.asarray(sweep.mul_a, dtype=np.int64)[diag]) % d
    b_rev[diag] = (-np.asarray(sweep.mul_inv, dtype=np.int64)[diag]) % d
    # Each op of the sweep becomes a block of ops of the reversed circuit, in its time order: one op,
    # or the inverse of the gate of the normal form for a measured record and a feedback.
    blocks = {}
    for op in np.flatnonzero(feedback).tolist():
        f = n_qudits + int(qb[op])
        c = int(sweep.mul_a[op]) % d
        if c not in (1, d - 1):
            raise ValueError(f"the operator model of sdim.magic does not handle a feedback of power {c}")
        if gid[op] == _FEEDBACK_OPS[0]:
            g = _CNOT_INV if c == 1 else _CNOT
        else:
            g = _CZ_INV if c == 1 else _CZ
        blocks[op] = [(g, f, int(qa[op]))]
    if n_slots:
        for op in np.flatnonzero(((gid == _M) | (gid == _M_X)) & (qb >= 0) & ~is_axis).tolist():
            nu, f = int(qa[op]), n_qudits + int(qb[op])
            # The sweep goes back over a block from its end, so the RESET last in time order clears f_r
            # first: at q = 2 an earlier record can use the same slot (`_magic_qubit`).
            if gid[op] == _M:
                blocks[op] = [(_CNOT_INV, nu, f), (_RESET, f, -1)]
            else:
                blocks[op] = [(_H_INV, nu, -1), (_CNOT_INV, nu, f), (_H, nu, -1), (_RESET, f, -1)]
    length = np.ones(n_ops, dtype=np.int64)
    for op, block in blocks.items():
        length[op] = len(block)
    # The block of op p starts after the blocks of the ops after it.
    after = np.zeros(n_ops + 1, dtype=np.int64)
    after[:-1] = np.cumsum(length[::-1])[::-1]
    total = int(after[0])
    start = after[1:]
    out = [np.zeros(total, dtype=np.int64) for _ in range(6)]
    plain = np.ones(n_ops, dtype=bool)
    plain[list(blocks)] = False
    at = start[plain]
    for arr, col in zip(out, (inverse, qa, qb, a_rev, b_rev, rec_of_op)):
        arr[at] = col[plain]
    for op, block in blocks.items():
        for k, (g, a, b) in enumerate(block):
            i = int(start[op]) + k
            out[0][i], out[1][i], out[2][i], out[5][i] = g, a, b, -1
    # A probe right after op p reads once the blocks of ops 0..p are done, just before the sweep goes
    # back over the last op of the block of op p + 1.
    probe_at = after - 1
    found = tuple(np.ascontiguousarray(a) for a in out) + (probe_at, n_qudits + n_slots)
    sweep.__dict__["_reversed"] = found
    return found


def _forward_responses(sweep, probe_op, probe_qudit, probe_kind) -> tuple:
    """
    The shifts [v_g, p] of the earlier axes by unit faults, per axis (no chains).

    Probe k is a unit fault (kind 0: X, kind 1: Z) on qudit probe_qudit[k] right after op
    probe_op[k] of the sweep (-1: at the start). Its response lists every axis g of a gate before
    the fault with [v_g, p] != 0, where v_g is the axis at the end of the circuit and p the fault
    pushed to the end. Both are pushed through the same Clifford gates after the fault, so the
    product is that of the fault with Z of the gate's qudit pushed forward from the gate to the
    fault, which is what the backward sweep of the reversed circuit with inverted gates reads.

    Returns:
        tuple: (ptr, axis, value), the responses as CSR rows, axes in increasing order and values
            in [1, q).
    """
    from .magic import _magic_kernel
    gid, qa, qb, mul_a, mul_inv, rec_of_op, probe_at, n_qudits = _reversed_sweep(sweep)
    n_axes = len(sweep.axis_op)
    probe_op = probe_at[np.asarray(probe_op, dtype=np.int64) + 1]
    visit = np.argsort(-probe_op, kind="stable")
    rptr = np.arange(n_axes + 1, dtype=np.int64)
    rtgt = np.arange(n_axes, dtype=np.int64)
    rcoef = np.ones(n_axes, dtype=np.int64)
    ptr, tgt, val, _, _ = _magic_kernel(
        gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, np.ascontiguousarray(probe_op),
        np.ascontiguousarray(probe_qudit, dtype=np.int64), np.ascontiguousarray(probe_kind, dtype=np.int64),
        np.zeros(len(probe_op), dtype=np.int64), sweep.dimension, n_qudits, n_axes, 0, 0, 1)
    return ptr, tgt, val


def _csr_rows(ptr, idx, val) -> list:
    """CSR rows as a list of dicts."""
    p, i, v = ptr.tolist(), idx.tolist(), val.tolist()
    return [dict(zip(i[p[r]:p[r + 1]], v[p[r]:p[r + 1]])) for r in range(len(p) - 1)]


def _csr_of(rows: list) -> tuple:
    """A list of dicts as CSR arrays (ptr, idx, val) of int64, indices sorted."""
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    idx, val = [], []
    for r, row in enumerate(rows):
        for k in sorted(row):
            idx.append(k)
            val.append(row[k])
        ptr[r + 1] = len(idx)
    return ptr, np.array(idx, dtype=np.int64), np.array(val, dtype=np.int64)


def _add(target: dict, source: dict, scale: int, d: int) -> None:
    scale %= d
    if not scale:
        return
    for k, y in source.items():
        y = (target.get(k, 0) + scale * y) % d
        if y:
            target[k] = y
        else:
            target.pop(k, None)


class _Echelon:
    """
    An echelon basis over F_q of sparse vectors, with the coordinates of each basis vector in the inserted ones.

    `insert(vector)` returns None and adds the vector as a new basis element (its own coordinate
    1) if it is independent of the earlier ones, and otherwise returns its coordinates in the
    inserted independent vectors, as a dict {index of the independent vector: coefficient}.
    """

    def __init__(self, d: int):
        self.d = d
        self.basis: dict = {}
        self.count = 0

    def insert(self, vector: dict):
        d = self.d
        vector = {k: y % d for k, y in vector.items() if y % d}
        coords: dict = {}
        while vector:
            pivot = min(vector)
            found = self.basis.get(pivot)
            if found is None:
                # vector = (new element) - coords, in the inserted vectors.
                inverse = pow(vector[pivot], -1, d)
                own = {self.count: 1}
                _add(own, coords, -1, d)
                self.basis[pivot] = ({k: y * inverse % d for k, y in vector.items()},
                                     {k: y * inverse % d for k, y in own.items()})
                self.count += 1
                return None
            scale = vector[pivot]
            _add(vector, found[0], -scale, d)
            _add(coords, found[1], scale, d)
        return coords


class MagicOperatorModel(NamedTuple):
    """
    The operator model of a noisy Clifford+T circuit with hidden qudits (section 5.4 of `MAGIC.md`).

    Made by `operator_model`. It holds a `MagicModel` whose rows are those of
    `sdim.magic.model(circuit, merge)` with two differences: a fault that changes no law but
    whose X part does not commute with an earlier axis is kept as a mechanism (xtim keeps it as a
    line with an `x` field), and two faults are merged on one line only if their shifts of the
    earlier axes agree as well. On most circuits the mechanisms are those of `model`.

    The model qudits are n readout qudits and r gauge qudits in |+> and m hidden qudits in |0>.
    Axis g is w^b'_g Z[img_g | kappa'_g | varsigma_g]. Row i of the fault table is the operator
    X[chi_i] Z[f_i] prod_g Zhat_g^(E_g tau_g / 2) S_Zhat_g(E_g) of equation (5.2), with tau over
    the later gates in E and the strict tau over every gate in chi.

    Attributes:
        model (MagicModel): The fault table and the analysis.
        strict_ptr, strict_axis, strict_value (np.ndarray): The strict tau of every row over all
            axes, [v_g, p] per axis g, as CSR rows with axes in increasing order.
        pivots (np.ndarray): The pivot axes, one per gauge qudit, in circuit order.
        kappa_ptr, kappa_column, kappa_value (np.ndarray): kappa'_g of every axis over the r gauge
            qudits, as CSR rows.
        phase (np.ndarray): b'_g, 0 on the pivots.
        hidden_pivots (np.ndarray): The axes that own a hidden qudit, in circuit order.
        hidden_ptr, hidden_column, hidden_value (np.ndarray): varsigma_g of every axis over the m
            hidden qudits, as CSR rows.
        chi_ptr, chi_column, chi_value (np.ndarray): chi of every row over the r + m gauge and
            hidden qudits (gauge qudit t is column t, hidden qudit t is column r + t).
        tc_instruction (int): The instruction that measures the last record a detector reads, -1
            when no detector reads one (t_c is right after it).
        late_axis, late_mechanism (np.ndarray): Whether each axis and each mechanism comes after t_c.
        canonical (tuple): `sdim.magic.canonical_report` of the circuit: (True, None) or
            (False, reason).
    """

    model: object
    strict_ptr: np.ndarray
    strict_axis: np.ndarray
    strict_value: np.ndarray
    pivots: np.ndarray
    kappa_ptr: np.ndarray
    kappa_column: np.ndarray
    kappa_value: np.ndarray
    phase: np.ndarray
    hidden_pivots: np.ndarray
    hidden_ptr: np.ndarray
    hidden_column: np.ndarray
    hidden_value: np.ndarray
    chi_ptr: np.ndarray
    chi_column: np.ndarray
    chi_value: np.ndarray
    tc_instruction: int = -1
    late_axis: np.ndarray = None
    late_mechanism: np.ndarray = None
    canonical: tuple = (True, None)

    @property
    def dimension(self) -> int:
        """The qudit dimension q."""
        return self.model.dimension

    @property
    def num_axes(self) -> int:
        """Number of axes (T and T_INV gates)."""
        return self.model._axes.num_axes

    @property
    def tc(self) -> int:
        """
        t_c as an instruction index: the point right after the instruction that measures the last
        record a detector reads, or -1 (the start of the circuit) when no detector reads a record.
        For the operator model of an xdem file, the file's `tc`: the number of lines before t_c.
        """
        return self.tc_instruction

    @property
    def late_axes(self) -> list:
        """The axes of the T gates after t_c, in circuit order."""
        return np.flatnonzero(self.late_axis).tolist()

    @property
    def r2b_available(self) -> tuple:
        """
        (ok, reason): whether the "r2b" correction is defined (section 20.5 of `MAGIC.md`).

        It is when no mechanism after t_c shifts a detector or rotates the late axes, and no late
        axis has a detector in its row img. A row rotates the late axes when its exponents
        lam w_g tau_g, summed over the late axes with the same operator (the same phi_g and
        b'_g), are not all 0 mod q, or at q = 2 when such a sum of -w_g (tau_g mod 2) mod 4 is
        odd: an even one is a Clifford rotation, and a `T` and a `T_INV` that undo each other
        rotate nothing.
        """
        an = self.model._axes
        nd = an.num_detectors
        d = int(an.dimension)
        late = self.late_axes
        for g in late:
            if any(j < nd for j in an.img(g)):
                where = f" (instruction {int(an.axis_instruction[g])})" if hasattr(an, "axis_instruction") else ""
                return False, f"the late axis {g}{where} has a detector in its row img"
        key = {g: self._operator_key(g) for g in late}
        model = self.model
        for m in np.flatnonzero(self.late_mechanism).tolist():
            for r in model.rows(m):
                if any(j < nd for j in model.f(r)):
                    return False, f"mechanism {m} ({model.source(m)}) comes after t_c and shifts a detector"
                if self._rotated_groups(r, key):
                    return False, f"mechanism {m} ({model.source(m)}) comes after t_c and rotates the late axes"
        return True, None

    @property
    def invisible_residues(self) -> int:
        """
        xtim's `invisible_residues`: rank img[A] - rank img[A] on the detectors.

        A is the set of the axes, grouped by their operator as in `r2b_available`, that some row
        of the model rotates. The difference counts the directions of the readouts that these
        rotations move and that no detector sees.
        """
        from .magic import _row_reduce
        an = self.model._axes
        d = int(an.dimension)
        nd = an.num_detectors
        key = {g: self._operator_key(g) for g in range(an.num_axes)}
        rotated = set()
        for r in range(self.model.num_rows):
            rotated |= self._rotated_groups(r, key)
        imgs = [dict(k[0]) for k in rotated if k[0]]
        on_detectors = [{j: y for j, y in img.items() if j < nd} for img in imgs]
        return len(_row_reduce(imgs, d)) - len(_row_reduce([x for x in on_detectors if x], d))

    def _operator_key(self, g: int) -> tuple:
        """The operator of axis g as (img_g, kappa'_g, varsigma_g, b'_g): axes with equal keys are one axis."""
        an = self.model._axes
        return (tuple(sorted(an.img(g).items())), tuple(sorted(self.kappa(g).items())),
                tuple(sorted(self.hidden(g).items())), int(self.phase[g]) % int(an.dimension))

    def _rotated_groups(self, r: int, key: dict) -> set:
        """
        The groups of `key` that row r rotates: those whose exponents lam w_g tau_g sum to a non-zero
        residue mod q, or at q = 2 whose exponents -w_g (tau_g mod 2) mod 4 have an odd sum. An axis
        outside `key` is a group of its own.
        """
        an = self.model._axes
        d = int(an.dimension)
        lam = 2 if d == 3 else 1
        sums: dict = {}
        for g, t in self.model.tau(r).items():
            w = int(an.axis_sign[g])
            e = (-w * (t % 2)) % 4 if d == 2 else lam * w % d * t % d
            k = key.get(g, ("axis", g))
            sums[k] = (sums.get(k, 0) + e) % (4 if d == 2 else d)
        return {k for k, v in sums.items() if (v % 2 if d == 2 else v)}

    @property
    def num_gauge(self) -> int:
        """r, the number of gauge qudits of the reduced model (the rank of the gauge rows kappa)."""
        return len(self.pivots)

    @property
    def num_hidden(self) -> int:
        """m, the number of hidden qudits."""
        return len(self.hidden_pivots)

    def strict_tau(self, r: int) -> dict:
        """The strict tau of row r: {axis: [v_g, p]} over every axis, in increasing axis order."""
        a, b = int(self.strict_ptr[r]), int(self.strict_ptr[r + 1])
        return dict(zip(self.strict_axis[a:b].tolist(), self.strict_value[a:b].tolist()))

    def kappa(self, g: int) -> dict:
        """kappa'_g of axis g over the gauge qudits."""
        a, b = int(self.kappa_ptr[g]), int(self.kappa_ptr[g + 1])
        return dict(zip(self.kappa_column[a:b].tolist(), self.kappa_value[a:b].tolist()))

    def hidden(self, g: int) -> dict:
        """varsigma_g of axis g over the hidden qudits."""
        a, b = int(self.hidden_ptr[g]), int(self.hidden_ptr[g + 1])
        return dict(zip(self.hidden_column[a:b].tolist(), self.hidden_value[a:b].tolist()))

    def chi(self, r: int) -> dict:
        """chi of row r over the gauge (0 .. r - 1) and hidden (r ..) qudits."""
        a, b = int(self.chi_ptr[r]), int(self.chi_ptr[r + 1])
        return dict(zip(self.chi_column[a:b].tolist(), self.chi_value[a:b].tolist()))


def operator_model(circuit: Circuit, *, merge: bool = True, compress: bool = True) -> MagicOperatorModel:
    """
    Builds the operator model with hidden qudits of a noisy Clifford+T circuit (section 5.4 of `MAGIC.md`).

    `circuit` may also be an `XdemModel` (`sdim.magic.read_xdem`), an xdem file at q = 2: its axes,
    gauge and hidden rows and lines are already an operator model, and `_from_xdem` lays them out
    as one (merge and compress do not apply).

    The fault table is that of `sdim.magic.model(circuit, merge=merge, compress=compress)`, with
    the faults that only an earlier axis sees kept and with the merge of lines refined by the
    strict tau (see `MagicOperatorModel`). The cost is the sweep of `model`, one more sweep over
    the reversed circuit that costs the pairs (fault, earlier axis) that meet, and the elimination
    over the N gauge rows of section 5.4. The per-axis strict tau of every row is stored, so a
    long chain of T gates on one qudit costs its length per fault that reaches it.

    Args:
        circuit (Circuit): The noisy circuit.
        merge (bool): As in `sdim.magic.model`. Defaults to True.
        compress (bool): As in `sdim.magic.model`. Defaults to True.

    Returns:
        MagicOperatorModel: The model.

    Raises:
        MagicCircuitError, ValueError: As `sdim.magic.model` raises, and for an xdem file as
            `XdemModel.to_model` raises.
    """
    from ._magic_xdem import XdemModel
    if isinstance(circuit, XdemModel):
        return _from_xdem(circuit)
    from .magic import _analyze, _build_model, _expand
    with _gc_paused():
        analysis, faults = _analyze(circuit, compress, noise=True)
        parsed, row_ptr, row_tgt, row_val, shift = faults
        sweep = analysis._sweep
        d = analysis.dimension
        n_real = analysis.num_targets
        n_axes = analysis.num_axes
        # The strict shifts of the earlier axes, as targets n_real + n_axes + g after the entries of
        # each probe, so that the merge of lines in `_build_model` reads them too.
        fptr, faxis, fval = _forward_responses(sweep, parsed.probe_op, parsed.probe_qudit, parsed.probe_kind)
        n_probes = len(row_ptr) - 1
        owner = np.concatenate((np.repeat(np.arange(n_probes, dtype=np.int64), np.diff(row_ptr)),
                                np.repeat(np.arange(n_probes, dtype=np.int64), np.diff(fptr))))
        tgt = np.concatenate((row_tgt, n_real + n_axes + faxis))
        val = np.concatenate((row_val, fval))
        by = np.lexsort((tgt, owner))
        aug_ptr = np.zeros(n_probes + 1, dtype=np.int64)
        np.cumsum(np.bincount(owner, minlength=n_probes), out=aug_ptr[1:])
        # A fault whose X part is a stabilizer where it acts (an X right after a preparation in |+>, say)
        # changes no outcome, and `sdim.magic.model` leaves it out. The operator model keeps it: a
        # decoder's hypothesis can name it, and the Pauli of "r2b" and the Clifford of "optimal" read
        # its shifts (xtim keeps such a fault as a line too).
        full = _build_model(analysis, (parsed, aug_ptr, tgt[by], val[by], np.zeros_like(shift)), merge)
        # Split each row's tau into the chain rows of the later axes and the strict earlier part.
        n_rows = full.num_rows
        tau_row = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(full.tau_ptr))
        later = full.tau_axis < n_axes
        tau_ptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum(np.bincount(tau_row[later], minlength=n_rows), out=tau_ptr[1:])
        model = dataclasses.replace(full, tau_ptr=tau_ptr, tau_axis=full.tau_axis[later].copy(),
                                    tau_value=full.tau_value[later].copy())
        early_ptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum(np.bincount(tau_row[~later], minlength=n_rows), out=early_ptr[1:])
        early_axis = full.tau_axis[~later] - n_axes
        early_val = full.tau_value[~later]

        strict = []
        for r in range(n_rows):
            row = _expand(analysis, model._chain_row(r))
            a, b = int(early_ptr[r]), int(early_ptr[r + 1])
            for g, y in zip(early_axis[a:b].tolist(), early_val[a:b].tolist()):
                row[g] = y
            strict.append(row)
        op = _reduce(model, strict, sweep)
        return op._replace(**_timing(circuit, model, sweep))


def _virtual_gate_sides(xm) -> list:
    """
    For each gate of `XdemModel.virtual_gates`, in its order, whether it is on the late side.

    `virtual_gates` puts, for each axis and each side of t_c ("rot" before, "late" after), the gates
    that give every line its exponent on that side. This walks the same loops and counts the gates.
    """
    shifting: dict = {}
    for j, line in enumerate(xm.lines):
        for a in line.x:
            shifting.setdefault(a, []).append(j)
    late = []
    for a in range(len(xm.axes)):
        lines = shifting.get(a, [])
        for side in ("rot", "late"):
            exps = [getattr(xm.lines[j], side).get(a, 0) % 4 for j in lines] + [0]
            for i in range(len(lines)):
                late.extend([side == "late"] * (0, 1, 2, 1)[(exps[i] - exps[i + 1]) % 4])
    return late


def _from_xdem(xm) -> MagicOperatorModel:
    """
    The operator model of an xdem file at q = 2 (section 20.6 of `MAGIC.md`).

    The fault table is `XdemModel.to_model()`: one rank-1 mechanism per line, in file order, so
    row j is line j, and one axis per gate of `virtual_gates`, with the row img, the gauge row and
    the sign of its file axis. The operator model reads the rest from the file:

    1. The strict tau of line j is 1 on every gate of an axis in its field `x`.
    2. kappa'_g, varsigma_g and b'_g of a gate are the gauge row, the hidden row and the sign of its
       file axis: the file's gauge rows are already in the coordinates of section 5.4. The pivot
       of gauge qubit t is a gate of the axis that owns t alone, and the hidden pivot of hidden
       qubit t a gate of the first axis that holds it, or -1 when that axis has no gate.
    3. chi of line j solves (kappa'_a | varsigma_a) . chi = [a in x] over every file axis a, by
       one elimination of the file's rows over GF(2).
    4. t_c is the file's `tc`, a line index: the lines from `tc` on are the late mechanisms, and
       the gates on the late side of `virtual_gates` the late axes.

    A file holds no circuit, so `canonical` is (None, reason).
    """
    dem = xm.to_model()
    gate_axis, _, _ = xm.virtual_gates()
    # XdemModel.virtual_gate_late (parity-decoder-model) gives the sides itself, where it is.
    late_side = xm.virtual_gate_late() if hasattr(xm, "virtual_gate_late") else _virtual_gate_sides(xm)
    if len(late_side) != len(gate_axis):
        raise AssertionError("the gates of virtual_gates were counted differently")
    axes, lines = xm.axes, xm.lines
    r, m = int(xm.num_gauge), int(xm.num_hidden)
    n_gates = len(gate_axis)

    def csr(rows):
        ptr = np.zeros(len(rows) + 1, dtype=np.int64)
        idx = []
        for i, row in enumerate(rows):
            idx.extend(sorted(row))
            ptr[i + 1] = len(idx)
        return ptr, np.array(idx, dtype=np.int64), np.ones(len(idx), dtype=np.int64)

    gates_of: dict = {}
    for g, a in enumerate(gate_axis):
        gates_of.setdefault(a, []).append(g)
    strict = csr([[g for a in line.x for g in gates_of.get(a, [])] for line in lines])
    kappa = csr([axes[a].gauge for a in gate_axis])
    hidden = csr([axes[a].hidden for a in gate_axis])
    phase = np.array([axes[a].sign % 2 for a in gate_axis], dtype=np.int64)
    owner = {next(iter(ax.gauge)): a for a, ax in enumerate(axes) if len(ax.gauge) == 1}
    pivots = np.array([gates_of.get(owner.get(t), [-1])[0] for t in range(r)], dtype=np.int64)
    holder = {}
    for a, ax in enumerate(axes):
        for t in ax.hidden:
            holder.setdefault(t, a)
    hidden_pivots = np.array([gates_of.get(holder.get(t), [-1])[0] for t in range(m)], dtype=np.int64)

    # chi: eliminate the rows (gauge | hidden) of the file axes over GF(2), keeping for each pivot
    # row the set of axes it sums. Then chi_c of pivot c is the parity of the line's x on that set.
    reduced = []                                   # (row bits, pivot bit, axes bits)
    for a, ax in enumerate(axes):
        row = sum(1 << t for t in ax.gauge) | sum(1 << (r + t) for t in ax.hidden)
        mix = 1 << a
        for prow, pbit, pmix in reduced:
            if row & pbit:
                row ^= prow
                mix ^= pmix
        if row:
            pbit = row & -row
            for i, (prow, qbit, qmix) in enumerate(reduced):
                if prow & pbit:
                    reduced[i] = (prow ^ row, qbit, qmix ^ mix)
            reduced.append((row, pbit, mix))
    chi_rows = []
    for j, line in enumerate(lines):
        x = sum(1 << a for a in line.x)
        chi = 0
        for prow, pbit, pmix in reduced:
            if bin(x & pmix).count("1") % 2:
                chi |= pbit
        for a, ax in enumerate(axes):
            row = sum(1 << t for t in ax.gauge) | sum(1 << (r + t) for t in ax.hidden)
            if bin(row & chi).count("1") % 2 != (a in line.x):
                raise ValueError(f"error line {j}: its field x is no X string on the gauge and hidden qubits")
        chi_rows.append([c for c in range(r + m) if chi >> c & 1])
    chi_csr = csr(chi_rows)
    return MagicOperatorModel(
        model=dem, strict_ptr=strict[0], strict_axis=strict[1], strict_value=strict[2], pivots=pivots,
        kappa_ptr=kappa[0], kappa_column=kappa[1], kappa_value=kappa[2], phase=phase, hidden_pivots=hidden_pivots,
        hidden_ptr=hidden[0], hidden_column=hidden[1], hidden_value=hidden[2], chi_ptr=chi_csr[0],
        chi_column=chi_csr[1], chi_value=chi_csr[2], tc_instruction=int(xm.tc),
        late_axis=np.array(late_side, dtype=bool).reshape(n_gates),
        late_mechanism=np.arange(len(lines)) >= int(xm.tc),
        canonical=(None, "an xdem file holds no circuit for canonical_report to check"))


def _timing(circuit, model, sweep) -> dict:
    """
    t_c, the late axes and mechanisms, and the canonical form check (section 20 of `MAGIC.md`).

    t_c is the point right after the instruction that measures the last record read by a
    detector. The canonical form is `sdim.magic.canonical_report`: (C1') every observable reads a
    record measured after t_c and (C2') no noise with a non-zero probability acts between t_c and
    the last non-Clifford gate after t_c, xtim's conditions.
    """
    from ._magic_reject import canonical_report
    an = model.analysis
    nd = an.num_detectors
    n_real = an.num_targets
    rec_ops = np.flatnonzero(sweep.rec_of_op >= 0)
    rec_ops = rec_ops[sweep.rec_of_op[rec_ops] < sweep.rptr.size - 1 - sweep.num_axes]
    n_recs = len(rec_ops)
    rec_instr = np.empty(n_recs, dtype=np.int64)
    rec_instr[sweep.rec_of_op[rec_ops]] = sweep.instruction[rec_ops]
    rptr, rtgt, rcoef = sweep.rptr.tolist(), sweep.rtgt.tolist(), sweep.rcoef.tolist()
    tc = -1
    for i in range(n_recs):
        for e in range(rptr[i], rptr[i + 1]):
            t = rtgt[e]
            if t >= n_real or not rcoef[e] % sweep.dimension:
                continue
            if t < nd:
                tc = max(tc, int(rec_instr[i]))
    late_axis = np.asarray(an.axis_instruction, dtype=np.int64) > tc
    n_mech = model.num_mechanisms
    late_mechanism = np.zeros(n_mech, dtype=bool)
    instr = np.asarray(model.noise_instruction, dtype=np.int64)
    for m in range(n_mech):
        gates = model.source_gate[int(model.source_ptr[m]):int(model.source_ptr[m + 1])]
        late_mechanism[m] = bool((instr[gates] > tc).any())
    return {"tc_instruction": int(tc), "late_axis": late_axis, "late_mechanism": late_mechanism,
            "canonical": canonical_report(circuit)}


def _prep_responses(sweep, analysis) -> list:
    """
    The shifts of every axis by a unit X fault right after each preparation (the start of a qudit, a RESET).

    These are the coefficients of a product of axes on the destabilizers of the fresh qudits of
    the normal form (section 1.4 of `MAGIC.md`): a product of axes that is a stabilizer of the
    noiseless state up to a phase is the identity exactly when they all vanish. The fresh qudit
    f_r of a record gets a Z component from an axis only through a Pauli controlled by the record
    (section 18), and the sweep holds that component in the map of the record's slot until the
    measurement. So for each record that some feedback reads, a probe reads the slot right after
    its M or M_X op, where f_r is prepared in |0>.

    Returns:
        list: One dict {event: value} per axis.
    """
    from .magic import _RESET
    n_qudits = sweep.num_qudits
    gid = np.asarray(sweep.gid)
    qb = np.asarray(sweep.qb, dtype=np.int64)
    resets = np.flatnonzero(gid == _RESET)
    is_axis = np.zeros(len(gid), dtype=bool)
    is_axis[sweep.axis_op] = True
    if np.isin(gid, _FEEDBACK_OPS).any():
        records = np.flatnonzero(((gid == _M) | (gid == _M_X)) & (qb >= 0) & ~is_axis)
    else:
        records = np.zeros(0, dtype=np.int64)
    slots = qb[records]
    probe_op = np.concatenate((np.full(n_qudits, -1, dtype=np.int64), resets, records))
    probe_qudit = np.concatenate((np.arange(n_qudits, dtype=np.int64), sweep.qa[resets], n_qudits + slots // 2))
    probe_kind = np.concatenate((np.zeros(n_qudits + len(resets), dtype=np.int64), slots % 2))
    ptr, tgt, val, _, _ = sweep.run(probe_op, probe_qudit, probe_kind, chains=False)
    n_real = analysis.num_targets
    rows = [dict() for _ in range(analysis.num_axes)]
    p, t, v = ptr.tolist(), tgt.tolist(), val.tolist()
    for k in range(len(probe_op)):
        for e in range(p[k], p[k + 1]):
            if t[e] >= n_real:
                rows[t[e] - n_real][k] = v[e]
    return rows


def _reduce(model, strict: list, sweep) -> MagicOperatorModel:
    """Section 5.4: pivots, kappa', b', hidden qudits and chi, from the model and the strict tau of every row."""
    an = model.analysis
    d = an.dimension
    n_axes = an.num_axes
    # 1. Pivots in circuit order and the coordinates kappa'_g of every row kappa_g in the pivot rows.
    gauge = _Echelon(d)
    pivots, kprime = [], []
    for g in range(n_axes):
        coords = gauge.insert(an.kappa(g))
        if coords is None:
            kprime.append({len(pivots): 1})
            pivots.append(g)
        else:
            kprime.append(coords)
    # 2. b'_g = b_g - kappa'_g . b of the pivots.
    b = np.asarray(an.axis_phase, dtype=np.int64) % d
    phase = np.zeros(n_axes, dtype=np.int64)
    pivot_set = set(pivots)
    for g in range(n_axes):
        if g in pivot_set:
            continue
        y = int(b[g])
        for t, c in kprime[g].items():
            y -= c * int(b[pivots[t]])
        phase[g] = y % d
    # 3. Hidden qudits: the relations Q_g prod_pi Q_pi^-kappa'_g,pi are stabilizers up to a phase, and
    #    their coefficients on the destabilizers of the preparations tell them apart.
    prep = _prep_responses(sweep, an)
    hidden = _Echelon(d)
    hidden_pivots, sigma = [], []
    for g in range(n_axes):
        if g in pivot_set:
            sigma.append({})
            continue
        relation = dict(prep[g])
        for t, c in kprime[g].items():
            _add(relation, prep[pivots[t]], -c, d)
        coords = hidden.insert(relation)
        if coords is None:
            sigma.append({len(hidden_pivots): 1})
            hidden_pivots.append(g)
        else:
            sigma.append(coords)
    r, m = len(pivots), len(hidden_pivots)
    # 4. chi of every row: chi_t = tau_(pivot t) on the gauge qudits, and on hidden qudit t
    #    tau_(h_t) - kappa'_(h_t) . chi_gauge, since varsigma_(h_t) = e_t.
    chis = []
    for row in strict:
        chi = {}
        for t, g in enumerate(pivots):
            y = row.get(g, 0) % d
            if y:
                chi[t] = y
        for t, g in enumerate(hidden_pivots):
            y = row.get(g, 0)
            for k, c in kprime[g].items():
                y -= c * chi.get(k, 0)
            y %= d
            if y:
                chi[r + t] = y
        chis.append(chi)
    strict_csr = _csr_of(strict)
    k_csr = _csr_of(kprime)
    h_csr = _csr_of(sigma)
    c_csr = _csr_of(chis)
    return MagicOperatorModel(model, *strict_csr, np.array(pivots, dtype=np.int64), *k_csr, phase,
                              np.array(hidden_pivots, dtype=np.int64), *h_csr, *c_csr)


def check_operator_model(op: MagicOperatorModel) -> None:
    """
    Checks that chi of every row solves (kappa'_g | varsigma_g) . chi = tau_g for every axis g.

    Raises:
        AssertionError: Naming the first row and axis where it fails.
    """
    d = op.dimension
    r = op.num_gauge
    n_axes = op.num_axes
    rows_k = [op.kappa(g) for g in range(n_axes)]
    rows_h = [op.hidden(g) for g in range(n_axes)]
    for i in range(op.model.num_rows):
        chi = op.chi(i)
        tau = op.strict_tau(i)
        for g in range(n_axes):
            y = sum(c * chi.get(t, 0) for t, c in rows_k[g].items())
            y += sum(c * chi.get(r + t, 0) for t, c in rows_h[g].items())
            if (y - tau.get(g, 0)) % d:
                raise AssertionError(f"row {i}: chi gives {y % d} on axis {g}, but tau is {tau.get(g, 0)}")

