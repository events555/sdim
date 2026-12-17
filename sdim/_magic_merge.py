"""
Merging of T gates about the same axis (section 17 of `sdim/tableau/MAGIC.md`).

`sdim.magic` tests that the axes of all `T` and `T_INV` gates commute. Some circuits fail that test
only because gates about the same axis sit on both sides of a gate whose axis does not commute
with the others, as in `T; H; T; T_INV` on one qudit, where the last two gates cancel. xtim accepts
such circuits after its static fixed-axis merge, and so does `sdim.magic`, by the same rule:

1. Push every gate and every fault site to the end of the circuit. A gate becomes a rotation about
   its axis, a Pauli with a phase, and a fault site becomes the Paulis its faults can be.
2. Two gates whose axes are the same Pauli, up to a phase, merge when no gate between them has an
   axis that fails to commute with theirs, and no fault that can fire between them fails to commute
   with it. A run of such gates is one rotation about the axis of its first gate.
3. When the net weight of a run makes the rotation a Clifford gate (T T_INV = 1, T^3 = Z at q = 3,
   T T = P at q = 2), the run becomes that Clifford gate, a diagonal Clifford P^a Z^b on the qudit
   of its first gate, at the place of its first gate. The axes of the earlier gates change.
4. Repeat until the axes commute or no run merges.

The pass works on the op list of `_Sweep` and is called through one hook in `_Sweep.__init__`.
`sdim.magic` calls it only for a circuit whose gates as written fail the commutation test, so a
circuit that is accepted without merging keeps every output as it was.

Each round is one backward sweep of `_magic_kernel` with the axes as its only targets. It reads,
for every axis, its components at every gauge event (the start of each qudit, each `RESET`, each
record): together they are the label of the axis in the normal form of section 1.4, so two axes
are the same Pauli exactly when these rows are equal, and the phases of the sweep give the phase
between them. The same sweep reads the axes that fail to commute with each gate and the axes that
each fault site rotates. The cost of a round is that of the sweep without chains (section 11 of the
note), and no step depends on q.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

_X_OP, _Z_OP, _P_OP = 1, 3, 7
_M, _M_X, _RESET = 14, 15, 16
_T, _T_INV = 23, 24
_DIAG, _FEEDBACK_X, _FEEDBACK_Z = 1000, 1001, 1002


class MergeReport(NamedTuple):
    """
    What the merge pass did.

    Attributes:
        folded (tuple): One entry per run of gates that became a Clifford gate: the instruction
            indices of its gates, in circuit order.
        commutes (bool): Whether the axes commute after the pass.
        blocked (tuple | None): The first pair of gates whose merge a fault site blocked, as
            (instruction of the earlier gate, instruction of the later gate, instruction of the
            noise gate, names of the two gates), or None.
        commutes_without_faults (bool | None): When the axes do not commute and a fault site
            blocked a merge, whether the pass would make them commute with no fault sites. None
            otherwise.
    """
    folded: tuple
    commutes: bool
    blocked: tuple | None
    commutes_without_faults: bool | None


class Merged(NamedTuple):
    """The op list after merging, in the form `_Sweep.__init__` builds, and the report."""
    gid: np.ndarray
    qa: np.ndarray
    qb: np.ndarray
    mul_a: np.ndarray
    mul_inv: np.ndarray
    instruction: np.ndarray
    t_qudit: list
    t_sign: list
    t_instr: list
    t_source: list
    t_parent: list
    noise: list
    report: MergeReport


def weight_modulus(d: int) -> int:
    """The order of T: q at q >= 5, 9 at q = 3, 8 at q = 2. The weight of a gate is taken modulo it."""
    return 9 if d == 3 else 8 if d == 2 else d


def fold(d: int, weights, phases):
    """
    The Clifford gate of a run of gates about one axis, or None when the run is not Clifford.

    Gate m of the run is T^(w_m) about omega^(c_m) Q, where Q is the axis of the first gate
    (c_0 = 0). On the qudit of the first gate, right after it, Q is Z, and the run is the diagonal
    gate D(k) = prod_m t(k + c_m)^(w_m) (section 17.2 of the note).

    Args:
        d (int): The prime dimension.
        weights (list): The weights w_m, as integers.
        phases (list): The phases c_m in Z_q. At q = 2 the phase is the sign bit of the axis.

    Returns:
        tuple | None: (a, b) with D = P^a Z^b up to a global phase, a and b in Z_q (in Z_4 and
            Z_2 at q = 2, where P is S), or None when the cubic part of D does not vanish.
    """
    if d == 2:
        e = sum(w * (1 - 2 * (c % 2)) for w, c in zip(weights, phases)) % 8
        if e % 2:
            return None
        return (e // 2) % 4, 0
    if d == 3:
        total = sum(weights) % 9
        if total % 3:
            return None
        s = total // 3
        linear = sum(w * c for w, c in zip(weights, phases)) % 3
        square = sum(w * c * c for w, c in zip(weights, phases)) % 3
        a = (2 * linear) % 3
        return a, (s + square + 2 * a) % 3
    if sum(weights) % d:
        return None
    a = sum(w * c % d for w, c in zip(weights, phases)) % d
    square = sum(w * (c * c % d) % d for w, c in zip(weights, phases)) % d
    return a, (square + a) * ((d + 1) // 2) % d


def _clifford_ops(d: int, a: int, b: int) -> list:
    """The ops (gate id, mul_a, mul_inv) of P^a Z^b: plain P and Z ops at q <= 3, one DIAG op above."""
    if d <= 3:
        return [(_P_OP, 1, 1)] * a + [(_Z_OP, 1, 1)] * b
    if a == 0 and b == 0:
        return []
    return [(_DIAG, a, b)]


def _noise_sites(circuit, noise, d: int, n_qudits: int):
    """
    The unit faults of the noise gates that can fire: per probe, its noise gate (an index into
    `noise`), its qudit and its kind (0: X, 1: Z). A gate's probes are the unit faults its channel
    uses, so a fault of the gate fails to commute with an axis exactly when one of its probes does,
    for every channel but a table, where the test is conservative.
    """
    if not noise:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    from .magic import _read_noise

    class _View:
        pass

    view = _View()
    view.noise, view.dimension, view.num_qudits = noise, d, n_qudits
    parsed = _read_noise(circuit, view)
    row = parsed.probe_gate
    fires = np.asarray(parsed.pi, dtype=float)[row] > 0
    gate = np.asarray(parsed.gate_rows, dtype=np.int64)[row]
    return gate[fires], np.asarray(parsed.probe_qudit)[fires], np.asarray(parsed.probe_kind)[fires]


class _Round(NamedTuple):
    axis_op: np.ndarray
    group: np.ndarray
    phase: np.ndarray
    last_anti: np.ndarray
    last_noise_op: np.ndarray
    last_noise_gate: np.ndarray
    any_anti: bool
    sweep: tuple


def _sweep_round(gid, qa, qb, mul_a, mul_inv, d, n_qudits, noise_before, site_gate, site_qudit, site_kind):
    """One backward sweep with the axes as targets, read as in the module docstring."""
    from .dem import _line_groups
    from .magic import _magic_kernel

    is_t = (gid == _T) | (gid == _T_INV)
    axis_op = np.flatnonzero(is_t)
    n_axes = len(axis_op)
    is_meas = (gid == _M) | (gid == _M_X)
    n_recs = int(is_meas.sum())
    rec_of_op = np.full(len(gid), -1, dtype=np.int64)
    rec_of_op[is_meas] = np.arange(n_recs, dtype=np.int64)
    rec_of_op[is_t] = n_recs + np.arange(n_axes, dtype=np.int64)
    rptr = np.zeros(n_recs + n_axes + 1, dtype=np.int64)
    rptr[n_recs + 1:] = 1 + np.arange(n_axes, dtype=np.int64)
    rtgt = np.arange(n_axes, dtype=np.int64)
    rcoef = np.ones(n_axes, dtype=np.int64)

    resets = np.flatnonzero(gid == _RESET)
    meas = np.flatnonzero(is_meas)
    slots = meas[qb[meas] >= 0]
    qudits = np.arange(n_qudits, dtype=np.int64)
    # Probes: the anticommuting axes of each gate, then the gauge events (both components at the
    # start of each qudit and at each RESET, the component on the fresh qudit of each record, the
    # feedback reads of each record), then the fault sites.
    parts = [
        (axis_op, qa[axis_op], np.ones(n_axes, dtype=np.int64)),
        (np.full(n_qudits, -1, dtype=np.int64), qudits, np.zeros(n_qudits, dtype=np.int64)),
        (np.full(n_qudits, -1, dtype=np.int64), qudits, np.ones(n_qudits, dtype=np.int64)),
        (resets, qa[resets], np.zeros(len(resets), dtype=np.int64)),
        (resets, qa[resets], np.ones(len(resets), dtype=np.int64)),
        (meas, qa[meas], np.where(gid[meas] == _M, 1, 0).astype(np.int64)),
        (slots, n_qudits + qb[slots] // 2, qb[slots] % 2),
    ]
    site_op = noise_before[site_gate] - 1 if len(site_gate) else np.zeros(0, dtype=np.int64)
    parts.append((site_op, site_qudit, site_kind))
    probe_op = np.concatenate([p[0] for p in parts]).astype(np.int64)
    probe_qudit = np.concatenate([p[1] for p in parts]).astype(np.int64)
    probe_kind = np.concatenate([p[2] for p in parts]).astype(np.int64)
    bounds = np.cumsum([0] + [len(p[0]) for p in parts])
    visit = np.argsort(-probe_op, kind="stable")
    dedupe = np.zeros(len(probe_op), dtype=np.int64)
    if d == 2:
        # The qubit sweep (section 19 of the note): labels mod 2, which is all the rows need. The
        # signs between axes come from `_run_signs`.
        from ._magic_qubit import _qubit_kernel
        ptr, tgt, val, phase, _ = _qubit_kernel(gid, qa, qb, rec_of_op, rptr, rtgt, rcoef, visit, probe_op,
                                                probe_qudit, probe_kind, dedupe, n_qudits, n_axes)
    else:
        ptr, tgt, val, phase, _ = _magic_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit,
                                                probe_op, probe_qudit, probe_kind, dedupe, d, n_qudits, n_axes)
    probe_of = np.repeat(np.arange(len(probe_op), dtype=np.int64), np.diff(ptr))

    # Anticommuting pairs: probe g holds the later axes h with an X component on the qudit of g.
    anti = slice(int(ptr[bounds[0]]), int(ptr[bounds[1]]))
    last_anti = np.full(n_axes, -1, dtype=np.int64)
    np.maximum.at(last_anti, tgt[anti], probe_of[anti])

    # The label of every axis in the normal form: its entries at the gauge events.
    lo, hi = int(ptr[bounds[1]]), int(ptr[bounds[7]])
    order = np.lexsort((probe_of[lo:hi], tgt[lo:hi]))
    row_tgt = tgt[lo:hi][order]
    row_ptr = np.zeros(n_axes + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_tgt, minlength=n_axes), out=row_ptr[1:])
    group = _line_groups(row_ptr, probe_of[lo:hi][order], val[lo:hi][order])

    # The latest fault site, as an op position, at which a fault fails to commute with each axis.
    last_noise_op = np.full(n_axes, -1, dtype=np.int64)
    last_noise_gate = np.full(n_axes, -1, dtype=np.int64)
    sites = slice(int(ptr[bounds[7]]), int(ptr[bounds[8]]))
    if sites.stop > sites.start:
        k = probe_of[sites] - bounds[7]
        op_of = site_op[k]
        np.maximum.at(last_noise_op, tgt[sites], op_of)
        hit = op_of == last_noise_op[tgt[sites]]
        last_noise_gate[tgt[sites][hit]] = site_gate[k[hit]]
    return _Round(axis_op, group, phase, last_anti, last_noise_op, last_noise_gate,
                  bool(anti.stop > anti.start), (gid, qa, qb, rec_of_op, rptr, rtgt, rcoef, n_qudits, n_axes))


def _run_phases(rnd: _Round, runs: list, d: int) -> list:
    """
    The phases c_i of the gates of each run relative to its first gate (section 17.2 of the note).

    For odd q they are differences of the phases that the sweep gives at the start of the circuit,
    since conjugation changes the Weyl phase of equal labels by equal amounts (section 1.3). At
    q = 2 the qubit sweep keeps labels lifted to Z_4, so instead the product Q_(g_1) Q_(g_i), which
    is +1 or -1 for two axes with the same label mod 2, is swept as one target
    (`sdim._magic_qubit.query_phases`): its phase is 0 or 2 in units of i, and c_i is its half.
    """
    if d != 2:
        return [[int(rnd.phase[g] - rnd.phase[run[0]]) % d for g in run] for run in runs]
    from ._magic_qubit import query_phases

    class _View:
        pass

    view = _View()
    (view.gid, view.qa, view.qb, view.rec_of_op, view.rptr, view.rtgt, view.rcoef, view.num_qudits,
     view.num_axes) = rnd.sweep
    queries = [((run[0], g), -1) for run in runs for g in run[1:]]
    phases = query_phases(view, queries).tolist() if queries else []
    out, k = [], 0
    for run in runs:
        signs = [0]
        for _ in run[1:]:
            t = int(phases[k]) % 4
            if t % 2:
                raise RuntimeError("two axes with one label mod 2 multiply to an anti-Hermitian Pauli")
            signs.append(t // 2)
            k += 1
        out.append(signs)
    return out


def _runs(rnd: _Round, block: bool):
    """
    The runs of gates about one axis, each a list of axis indices, and the first link that a fault
    site blocked, as (earlier axis, later axis, noise gate) or None.
    """
    members: dict = {}
    for g, k in enumerate(rnd.group.tolist()):
        members.setdefault(k, []).append(g)
    runs, blocked = [], None
    for gates in members.values():
        run = [gates[0]]
        for i, j in zip(gates, gates[1:]):
            linked = rnd.last_anti[j] < i
            if linked and block and rnd.last_noise_op[j] >= rnd.axis_op[i]:
                if blocked is None or j < blocked[1]:
                    blocked = (i, j, int(rnd.last_noise_gate[j]))
                linked = False
            if linked:
                run.append(j)
            else:
                if len(run) > 1:
                    runs.append(run)
                run = [j]
        if len(run) > 1:
            runs.append(run)
    return runs, blocked


def _t_parents(gid, qa) -> list:
    """The previous T gate of the same qudit since its last RESET, per T gate (section 15.1)."""
    last: dict = {}
    parent = []
    for op in np.flatnonzero((gid == _T) | (gid == _T_INV) | (gid == _RESET)).tolist():
        q = int(qa[op])
        if gid[op] == _RESET:
            last.pop(q, None)
            continue
        parent.append(last.get(q, -1))
        last[q] = len(parent) - 1
    return parent


def _merge_once(ops, t_lists, noise, sites, d, n_qudits, block):
    """The rounds of the pass on one op list. Returns the new op list, the axis lists and the report."""
    gid, qa, qb, mul_a, mul_inv, instruction = ops
    t_qudit, t_sign, t_instr, t_source = (list(x) for x in t_lists)
    noise = list(noise)
    modulus = weight_modulus(d)
    folded, first_blocked = [], None
    site_gate, site_qudit, site_kind = sites
    while True:
        before = np.array([b for _, b, _ in noise], dtype=np.int64)
        rnd = _sweep_round(gid, qa, qb, mul_a, mul_inv, d, n_qudits, before, site_gate, site_qudit, site_kind)
        if not rnd.any_anti:
            commutes = True
            break
        runs, blocked = _runs(rnd, block)
        if blocked is not None and first_blocked is None:
            first_blocked = (int(t_instr[blocked[0]]), int(t_instr[blocked[1]]),
                             int(noise[blocked[2]][0]) if blocked[2] >= 0 else -1,
                             (t_source[blocked[0]], t_source[blocked[1]]))
        replace: dict = {}
        remove = set()
        for run, phases in zip(runs, _run_phases(rnd, runs, d)):
            weights = [int(t_sign[g]) % modulus for g in run]
            clifford = fold(d, weights, phases)
            if clifford is None:
                continue
            replace[int(rnd.axis_op[run[0]])] = _clifford_ops(d, *clifford)
            remove.update(int(rnd.axis_op[g]) for g in run[1:])
            folded.append(tuple(int(t_instr[g]) for g in run))
        if not replace:
            commutes = False
            break
        # Rebuild the op list, and count the new ops before every old position for the noise gates.
        emitted = np.ones(len(gid), dtype=np.int64)
        new = []
        for op in range(len(gid)):
            if op in remove:
                emitted[op] = 0
            elif op in replace:
                emitted[op] = len(replace[op])
                new.extend((g, int(qa[op]), -1, a, b, int(instruction[op])) for g, a, b in replace[op])
            else:
                new.append((int(gid[op]), int(qa[op]), int(qb[op]), int(mul_a[op]), int(mul_inv[op]),
                            int(instruction[op])))
        count = np.zeros(len(gid) + 1, dtype=np.int64)
        np.cumsum(emitted, out=count[1:])
        noise = [(index, int(count[b]), ir) for index, b, ir in noise]
        keep = [g for g in range(len(t_sign)) if int(rnd.axis_op[g]) not in remove and int(rnd.axis_op[g])
                not in replace]
        t_qudit = [t_qudit[g] for g in keep]
        t_sign = [t_sign[g] for g in keep]
        t_instr = [t_instr[g] for g in keep]
        t_source = [t_source[g] for g in keep]
        cols = list(zip(*new)) if new else [()] * 6
        gid, qa, qb, mul_a, mul_inv, instruction = (np.array(c, dtype=np.int64) for c in cols)
    ops = (gid, qa, qb, mul_a, mul_inv, instruction)
    return ops, (t_qudit, t_sign, t_instr, t_source), noise, tuple(folded), commutes, first_blocked


def merge(circuit, gid, qa, qb, mul_a, mul_inv, instruction, t_qudit, t_sign, t_instr, t_source, noise, d: int,
          n_qudits: int) -> Merged:
    """
    Merges the runs of T gates about one axis whose net weight is Clifford, until the axes commute.

    Args:
        circuit (Circuit): The circuit, for its noise gates.
        gid, qa, qb, mul_a, mul_inv, instruction: The op list of `_Sweep.__init__`, T gates
            included.
        t_qudit, t_sign, t_instr, t_source (list): Qudit, weight, instruction index and name of every
            T gate, in circuit order.
        noise (list): (instruction index, number of ops before it, IR index) of every noise gate.
        d (int): The prime dimension.
        n_qudits (int): The number of qudits.

    Returns:
        Merged: The new op list and axis lists, the chain parents, the noise list with its new
            positions, and the `MergeReport`.
    """
    ops = tuple(np.ascontiguousarray(a, dtype=np.int64) for a in (gid, qa, qb, mul_a, mul_inv, instruction))
    sites = _noise_sites(circuit, noise, d, n_qudits)
    lists = (t_qudit, t_sign, t_instr, t_source)
    new_ops, t_lists, new_noise, folded, commutes, blocked = _merge_once(ops, lists, noise, sites, d, n_qudits,
                                                                         block=True)
    without = None
    if not commutes and blocked is not None:
        without = _merge_once(ops, lists, noise, sites, d, n_qudits, block=False)[4]
    report = MergeReport(folded, commutes, blocked, without)
    return Merged(*new_ops, *t_lists, _t_parents(new_ops[0], new_ops[1]), new_noise, report)
