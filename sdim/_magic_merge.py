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
        blocked (tuple | None): The first pair of gates of the last round whose merge a fault site blocked, as
            (instruction of the earlier gate, instruction of the later gate, instruction of the
            noise gate, names of the two gates), or None.
        commutes_without_faults (bool | None): When the axes do not commute and a fault site
            blocked a merge, whether the pass would make them commute with no fault sites. None
            otherwise.
        blocked_links (tuple): When the axes do not commute, every pair of gates of the last round
            whose merge a fault site blocked, in the form of `blocked`, ordered by the later gate.
        port_checks (tuple): The conditions on an input frame, one per merge across an input port
            (see `_merge_once`).
    """
    folded: tuple
    commutes: bool
    blocked: tuple | None
    commutes_without_faults: bool | None
    blocked_links: tuple = ()
    port_checks: tuple = ()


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


def fold(d: int, weights, phases, powers=None):
    """
    The Clifford gate of a run of gates about one axis, or None when the run is not Clifford.

    Gate m of the run is T^(w_m) about omega^(c_m) Q^(a_m), where Q is the axis of the first gate
    (a_0 = 1, c_0 = 0). On the qudit of the first gate, right after it, Q is Z, and the run is the
    diagonal gate D(k) = prod_m t(a_m k + c_m)^(w_m) (section 17.2 of the note).

    Args:
        d (int): The prime dimension.
        weights (list): The weights w_m, as integers.
        phases (list): The phases c_m in Z_q. At q = 2 the phase is the sign bit of the axis.
        powers (list): The powers a_m in Z_q, all 1 if None. At q = 2 they are all 1.

    Returns:
        tuple | None: (a, b) with D = P^a Z^b up to a global phase, a and b in Z_q (in Z_4 and
            Z_2 at q = 2, where P is S), or None when the cubic part of D does not vanish.
    """
    if powers is None:
        powers = [1] * len(weights)
    if d == 2:
        e = sum(w * (1 - 2 * (c % 2)) for w, c in zip(weights, phases)) % 8
        if e % 2:
            return None
        return (e // 2) % 4, 0
    if d == 3:
        # (a k + c)^3 = a^3 k^3 + 3 a^2 c k^2 + 3 a c^2 k + c^3 in the integers, with a in {1, 2}.
        total = sum(w * a ** 3 for w, a in zip(weights, powers)) % 9
        if total % 3:
            return None
        s = total // 3
        linear = sum(w * a * a * c for w, a, c in zip(weights, powers, phases)) % 3
        square = sum(w * a * c * c for w, a, c in zip(weights, powers, phases)) % 3
        p = (2 * linear) % 3
        return p, (s + square + 2 * p) % 3
    if sum(w * pow(a, 3, d) % d for w, a in zip(weights, powers)) % d:
        return None
    p = sum(w * (a * a % d) % d * c % d for w, a, c in zip(weights, powers, phases)) % d
    square = sum(w * a % d * (c * c % d) % d for w, a, c in zip(weights, powers, phases)) % d
    return p, (square + p) * ((d + 1) // 2) % d


def _clifford_ops(d: int, a: int, b: int) -> list:
    """The ops (gate id, mul_a, mul_inv) of P^a Z^b: plain P and Z ops at q <= 3, one DIAG op above."""
    if d <= 3:
        return [(_P_OP, 1, 1)] * a + [(_Z_OP, 1, 1)] * b
    if a == 0 and b == 0:
        return []
    return [(_DIAG, a, b)]


class _Sites(NamedTuple):
    """
    The unit faults of the noise gates that can fire, and how they combine into faults.

    `gate`, `qudit` and `kind` give, per probe, its noise gate (an index into `noise`), its qudit
    and its kind (0: X, 1: Z). A probe with `direct` set belongs to a gate whose faults fail to
    commute with an axis exactly when one of its unit faults does. The other probes belong to the
    entries of `combos`, one per such gate: (its probe indices, the coefficients of its faults over
    them, one row per fault that fires). `port` marks the probes of the input ports.
    """
    gate: np.ndarray
    qudit: np.ndarray
    kind: np.ndarray
    direct: np.ndarray
    combos: list
    port: np.ndarray


def _noise_sites(circuit, noise, d: int, n_qudits: int, fires=frozenset()) -> _Sites:
    """
    The faults of the noise gates, read with the parser of `sdim.dem` (section 17.5 of the note).

    A row whose faults are every element of the group its unit faults span (`d`, `f` and `p` of N1,
    the depolarizing N2, and each subgroup mechanism of a channel of class keys) is tested on its
    unit faults. A table of Paulis (`pauli_probs`, `prob_dist`) is tested on each of its Paulis with
    a non-zero probability. The `N1` gates at the instructions `fires` are input ports. They count
    as gates that fire at any probability, since a frame puts a Pauli on them (section 24.8).
    """
    empty = np.zeros(0, dtype=np.int64)
    if not noise:
        return _Sites(empty, empty, empty, np.zeros(0, dtype=bool), [], np.zeros(0, dtype=bool))
    from .magic import _read_noise

    class _View:
        pass

    view = _View()
    view.noise, view.dimension, view.num_qudits = noise, d, n_qudits
    parsed = _read_noise(circuit, view)
    codes = np.asarray(parsed.codes, dtype=np.int64)
    start = np.asarray(parsed.probe_start, dtype=np.int64)
    pi = np.asarray(parsed.pi, dtype=float)
    gate_rows = np.asarray(parsed.gate_rows, dtype=np.int64)
    gate, qudit, kind, direct, combos, port = [], [], [], [], [], []
    for row in range(len(codes)):
        is_port = noise[int(gate_rows[row])][0] in fires
        if not (pi[row] > 0 or is_port):
            continue
        probes = range(int(start[row]), int(start[row + 1]))
        code = int(codes[row])
        alternatives = None
        if code in (4, 5):
            table = parsed.tables[row]
            possible = np.asarray(table.probabilities, dtype=float) > 0
            alternatives = np.asarray(table.coefficients, dtype=np.int64)[possible] % d
            alternatives = alternatives[alternatives.any(axis=1)]
        first = len(gate)
        for k in probes:
            gate.append(int(gate_rows[row]))
            qudit.append(int(parsed.probe_qudit[k]))
            kind.append(int(parsed.probe_kind[k]))
            direct.append(alternatives is None)
            port.append(is_port)
        if alternatives is not None and len(alternatives):
            combos.append((np.arange(first, len(gate), dtype=np.int64), alternatives))
    return _Sites(np.array(gate, dtype=np.int64), np.array(qudit, dtype=np.int64), np.array(kind, dtype=np.int64),
                  np.array(direct, dtype=bool), combos, np.array(port, dtype=bool))


# The number of latest anticommuting gates a round keeps for each axis (and of latest fault
# positions). One is all that the round itself needs. The others let the next round be read from
# this one when the runs of this one fold to the identity (`_restrict`).
_DEPTH = 32


class _Round(NamedTuple):
    """
    What a round reads from its sweep, per axis: its op, its label (as a group of equal labels, the
    leading entry and the phase), the latest earlier axis that fails to commute with it, and the
    latest fault position and noise gate whose fault fails to commute with it. anti_ptr and
    anti_src hold, per axis, the up to _DEPTH latest earlier axes that fail to commute with it, in
    decreasing order, with anti_full set where there may be more. site_op is the op position of
    every fault site.
    """
    axis_op: np.ndarray
    group: np.ndarray
    lead: np.ndarray
    phase: np.ndarray
    last_anti: np.ndarray
    last_noise_op: np.ndarray
    last_noise_gate: np.ndarray
    any_anti: bool
    anti_ptr: np.ndarray = np.zeros(1, dtype=np.int64)
    anti_src: np.ndarray = np.zeros(0, dtype=np.int64)
    anti_full: np.ndarray = np.zeros(0, dtype=bool)
    site_op: np.ndarray = np.zeros(0, dtype=np.int64)
    port_entries: dict = {}
    anti: tuple = ()


def _sweep_round(gid, qa, qb, mul_a, mul_inv, d, n_qudits, noise_before, sites: _Sites, open_ports: bool = False,
                 every: bool = False):
    """
    One backward sweep with the axes as targets, read as in the module docstring. With `open_ports`
    the port probes do not count as faults, and their entries are returned as a dict from axis to
    [(op position, noise gate, kind, value), ...]. With `every` the round holds every pair of axes that
    fail to commute (`_needed` reads them), and it is swept in full also when the axes commute.
    """
    from .dem import _line_groups, _scale_lines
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

    def sweep(probe_op, probe_qudit, probe_kind, stop, dedupe=None):
        visit = np.argsort(-probe_op, kind="stable")
        if dedupe is None:
            dedupe = np.zeros(len(probe_op), dtype=np.int64)
        if d == 2:
            # The qubit sweep (section 19 of the note): labels mod 2 for the rows, phases mod 4.
            from ._magic_qubit import _qubit_kernel
            return _qubit_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op,
                                 probe_qudit, probe_kind, dedupe, n_qudits, n_axes, stop, 0, _DEPTH)
        return _magic_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit,
                             probe_kind, dedupe, d, n_qudits, n_axes, stop, 0, _DEPTH)

    # A round whose axes commute ends the pass and needs nothing else, so a first sweep reads only
    # the anticommuting axes of each gate, and ends at the first one it finds.
    if not every:
        first = sweep(axis_op, np.ascontiguousarray(qa[axis_op]), np.ones(n_axes, dtype=np.int64), n_axes)
        if not first[0][-1]:
            empty = np.zeros(0, dtype=np.int64)
            return _Round(axis_op, empty, empty, empty, empty, empty, empty, False)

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
    site_op = noise_before[sites.gate] - 1 if len(sites.gate) else np.zeros(0, dtype=np.int64)
    parts.append((site_op, sites.qudit, sites.kind))
    probe_op = np.concatenate([p[0] for p in parts]).astype(np.int64)
    probe_qudit = np.concatenate([p[1] for p in parts]).astype(np.int64)
    probe_kind = np.concatenate([p[2] for p in parts]).astype(np.int64)
    bounds = np.cumsum([0] + [len(p[0]) for p in parts])
    # Of the anticommuting axes and of the direct faults only the latest matter: the kernel stores,
    # for each axis, the probes of the class that hold it at its _DEPTH largest ops (classes 0 and 1).
    classes = np.zeros(len(probe_op), dtype=np.int64)
    classes[bounds[0]:bounds[1]] = 0 if every else 2
    classes[bounds[7]:bounds[8]] = np.where(sites.direct & ~sites.port if open_ports else sites.direct, 3, 0)
    ptr, tgt, val, phase, _ = sweep(probe_op, probe_qudit, probe_kind, 0, classes)
    probe_of = np.repeat(np.arange(len(probe_op), dtype=np.int64), np.diff(ptr))

    # Anticommuting pairs: probe g holds the later axes h with an X component on the qudit of g.
    anti = slice(int(ptr[bounds[0]]), int(ptr[bounds[1]]))
    by_axis = np.lexsort((-probe_of[anti], tgt[anti]))
    anti_src = probe_of[anti][by_axis]
    anti_ptr = np.zeros(n_axes + 1, dtype=np.int64)
    np.cumsum(np.bincount(tgt[anti], minlength=n_axes), out=anti_ptr[1:])
    sizes = np.diff(anti_ptr)
    last_anti = np.full(n_axes, -1, dtype=np.int64)
    last_anti[sizes > 0] = anti_src[anti_ptr[:-1][sizes > 0]]

    # The label of every axis in the normal form: its entries at the gauge events.
    lo, hi = int(ptr[bounds[1]]), int(ptr[bounds[7]])
    order = np.lexsort((probe_of[lo:hi], tgt[lo:hi]))
    row_tgt = tgt[lo:hi][order]
    row_ptr = np.zeros(n_axes + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_tgt, minlength=n_axes), out=row_ptr[1:])
    # Labels equal up to a scalar a give axes Q and Q^a up to a phase. Rows scaled to a leading 1
    # are equal exactly then, and the leading entries give a.
    row_val = val[lo:hi][order]
    lead = row_val[row_ptr[:-1]] if n_axes else np.zeros(0, dtype=np.int64)
    scaled, _ = _scale_lines(row_ptr, row_val, d)
    group = _line_groups(row_ptr, probe_of[lo:hi][order], scaled)

    # The latest fault site, as an op position, at which a fault fails to commute with each axis.
    last_noise_op = np.full(n_axes, -1, dtype=np.int64)
    last_noise_gate = np.full(n_axes, -1, dtype=np.int64)
    span = slice(int(ptr[bounds[7]]), int(ptr[bounds[8]]))
    k_all = probe_of[span.start:span.stop] - bounds[7]
    t_all = tgt[span.start:span.stop]
    v_all = val[span.start:span.stop]
    # A fault that fails to commute with axis t: a direct unit fault with an entry at t, or a fault
    # of a table whose combination of the entries at t is not zero mod q.
    port_entries: dict = {}
    counted = sites.direct[k_all]
    if open_ports:
        at_port = sites.port[k_all]
        counted &= ~at_port
        for k, t, v in zip(k_all[at_port].tolist(), t_all[at_port].tolist(), v_all[at_port].tolist()):
            port_entries.setdefault(t, []).append((int(site_op[k]), int(sites.gate[k]), int(sites.kind[k]), v))
    hits_t, hits_k = [t_all[counted]], [k_all[counted]]
    for probes, alternatives in sites.combos:
        mine = np.isin(k_all, probes)
        if not mine.any():
            continue
        local = np.searchsorted(probes, k_all[mine])
        for t in np.unique(t_all[mine]).tolist():
            at = t_all[mine] == t
            vector = np.zeros(len(probes), dtype=np.int64)
            vector[local[at]] = v_all[mine][at]
            # Reduced before the sum: four products of residues near 2**31 do not fit in int64.
            if ((alternatives * vector % d).sum(axis=1) % d).any():
                hits_t.append(np.array([t], dtype=np.int64))
                hits_k.append(probes[:1])
    hit_t, hit_k = np.concatenate(hits_t), np.concatenate(hits_k)
    if len(hit_t):
        op_of = site_op[hit_k]
        np.maximum.at(last_noise_op, hit_t, op_of)
        latest = op_of == last_noise_op[hit_t]
        last_noise_gate[hit_t[latest]] = sites.gate[hit_k[latest]]
    return _Round(axis_op, group, lead, phase, last_anti, last_noise_op, last_noise_gate,
                  bool(anti.stop > anti.start), anti_ptr, anti_src, sizes >= _DEPTH, site_op, port_entries,
                  (probe_of[anti], tgt[anti]))


def _restrict(rnd: _Round, gone: np.ndarray, count: np.ndarray):
    """
    The next round, read from `rnd`, after a round whose runs all fold to the identity, or None when
    `rnd` does not hold enough for it.

    `gone` flags the axes of the runs, which are removed, and count[op] is the number of ops left
    before op. Removing gates whose product is the identity leaves the Cliffords of the circuit as
    they were, so every other axis keeps its label, its phase, the axes that fail to commute with
    it and the faults that fail to commute with it. Only the positions move. Two things are
    needed beyond `rnd`: an axis whose kept anticommuting axes are all removed must have no others
    (anti_full not set), and no two fault positions may come together, since the noise gate that a
    round names for a tie depends on the order of the faults at one position.
    """
    if len(rnd.site_op):
        moved = count[np.unique(rnd.site_op) + 1]
        if (np.diff(moved) == 0).any():
            return None
    keep = ~gone
    new_index = np.cumsum(keep) - 1
    owner = np.repeat(np.arange(len(keep), dtype=np.int64), np.diff(rnd.anti_ptr))
    live = keep[rnd.anti_src] & keep[owner]
    sizes = np.bincount(new_index[owner[live]], minlength=int(keep.sum()))
    if (rnd.anti_full[keep] & (sizes == 0)).any():
        return None
    anti_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=anti_ptr[1:])
    anti_src = new_index[rnd.anti_src[live]]
    last_anti = np.full(len(sizes), -1, dtype=np.int64)
    last_anti[sizes > 0] = anti_src[anti_ptr[:-1][sizes > 0]]
    return _Round(count[rnd.axis_op[keep]], rnd.group[keep], rnd.lead[keep], rnd.phase[keep], last_anti,
                  count[rnd.last_noise_op[keep] + 1] - 1, rnd.last_noise_gate[keep], bool((sizes > 0).any()),
                  anti_ptr, anti_src, rnd.anti_full[keep], count[rnd.site_op + 1] - 1)


def _run_phases(rnd: _Round, runs: list, d: int) -> list:
    """
    The powers a_i and phases c_i of the gates of each run relative to its first gate, with
    Q_(g_i) = omega^(c_i) Q_(g_1)^(a_i) (section 17.2 of the note), as one list of pairs per run.

    For odd q, a_i is the ratio of the leading entries of the rows, and with Weyl phases p at the
    start of the circuit, Q_(g_i) = omega^(p_i) W(a_i v) = omega^(p_i - a_i p_1) Q_(g_1)^(a_i), since
    conjugation changes the Weyl phase of a label by an amount that depends only on the label
    (section 1.3). At q = 2, a_i = 1, and the qubit sweep gives target t as i^phase X^x Z^z on the
    prepared qubits, with the phase mod 4 (section 19 of the note). Two axes with the same label mod
    2 are Hermitian, so their phases differ by 0 or 2, and c_i is half the difference.
    """
    out = []
    for run in runs:
        if d != 2:
            inverse = pow(int(rnd.lead[run[0]]), -1, d)
            powers = [int(rnd.lead[g]) * inverse % d for g in run]
            p1 = int(rnd.phase[run[0]])
            out.append([(a, (int(rnd.phase[g]) - a * p1) % d) for g, a in zip(run, powers)])
            continue
        diffs = [(int(rnd.phase[g]) - int(rnd.phase[run[0]])) % 4 for g in run]
        if any(t % 2 for t in diffs):
            raise RuntimeError("two axes with one label mod 2 differ by a phase that is not a sign")
        out.append([(1, t // 2) for t in diffs])
    return out


def _runs(rnd: _Round, block: bool):
    """
    The runs of gates about one axis, each a list of axis indices, and every link that a fault site
    blocked, as (earlier axis, later axis, noise gate), ordered by the later axis.

    The axes are taken label by label, in the order in which the labels first occur, and in circuit
    order within a label. Two neighbours i < j of one label link when no axis between them fails
    to commute with j and no fault between them does. A run is a maximal chain of links.
    """
    n = len(rnd.group)
    if n < 2:
        return [], []
    _, first, inverse = np.unique(rnd.group, return_index=True, return_inverse=True)
    label = first[inverse.reshape(-1)]
    order = np.lexsort((np.arange(n), label))
    i, j = order[:-1], order[1:]
    linked = (label[i] == label[j]) & (rnd.last_anti[j] < i)
    if block:
        stopped = linked & (rnd.last_noise_op[j] >= rnd.axis_op[i])
        linked &= ~stopped
    else:
        stopped = np.zeros(n - 1, dtype=bool)
    # Link p joins order[p] and order[p + 1]: a run is order[s:e + 1] for a maximal block s:e of links.
    edges = np.diff(np.concatenate(([0], linked.astype(np.int8), [0])))
    runs = [order[s:e + 1].tolist() for s, e in zip(np.flatnonzero(edges == 1).tolist(),
                                                     np.flatnonzero(edges == -1).tolist())]
    at = np.flatnonzero(stopped)
    at = at[np.argsort(j[at], kind="stable")]
    blocked = list(zip(i[at].tolist(), j[at].tolist(), rnd.last_noise_gate[j[at]].tolist()))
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


def _needed(rnd: _Round, runs: list) -> set:
    """
    A small choice of the runs that leaves no pair of axes that fail to commute, as far as merging
    can: every such pair with an axis in one of the runs has an axis in a chosen run.
    """
    of = np.full(len(rnd.axis_op), -1, dtype=np.int64)
    for i, run in enumerate(runs):
        of[run] = i
    a, b = of[rnd.anti[0]], of[rnd.anti[1]]
    chosen = set(np.maximum(a, b)[(a < 0) != (b < 0)].tolist())
    both = (a >= 0) & (b >= 0)
    for i, j in sorted(set(zip(a[both].tolist(), b[both].tolist()))):
        if i not in chosen and j not in chosen:
            chosen.add(i)
    return chosen


def _merge_once(ops, t_lists, noise, sites, d, n_qudits, block, open_ports=False, once=False, across=frozenset()):
    """
    The rounds of the pass on one op list. Returns the new op list, the axis lists and the report.

    With `open_ports` gates merge across the input ports, and the last item holds one condition per
    such merge, as (instructions of the two gates, their names, {(port instruction, kind): value}):
    a frame commutes with the merged axis when its coefficients times these values add up to 0 mod q.
    With `once` there is one round, and it merges only the runs that `_needed` chooses and those with
    a gate at the instructions `across`.
    """
    gid, qa, qb, mul_a, mul_inv, instruction = ops
    t_qudit, t_sign, t_instr, t_source = (list(x) for x in t_lists)
    noise = list(noise)
    modulus = weight_modulus(d)
    folded, blocked_links, checks = [], [], []
    rnd = None
    while True:
        if rnd is None:
            before = np.array([b for _, b, _ in noise], dtype=np.int64)
            rnd = _sweep_round(gid, qa, qb, mul_a, mul_inv, d, n_qudits, before, sites, open_ports, once)
        if not rnd.any_anti and not once:
            commutes = True
            break
        runs, blocked = _runs(rnd, block)
        # The links blocked in the last round are the ones between the gates that are left.
        blocked_links = [(int(t_instr[i]), int(t_instr[j]), int(noise[k][0]) if k >= 0 else -1,
                          (t_source[i], t_source[j])) for i, j, k in blocked]
        replace: dict = {}
        remove = set()
        folds = []
        for run, relative in zip(runs, _run_phases(rnd, runs, d)):
            weights = [int(t_sign[g]) % modulus for g in run]
            clifford = fold(d, weights, [c for _, c in relative], [a for a, _ in relative])
            if clifford is not None:
                folds.append((run, clifford))
        if once:
            chosen = _needed(rnd, [run for run, _ in folds])
            chosen.update(i for i, (run, _) in enumerate(folds) if any(t_instr[g] in across for g in run))
            folds = [f for i, f in enumerate(folds) if i in chosen]
        for run, clifford in folds:
            replace[int(rnd.axis_op[run[0]])] = _clifford_ops(d, *clifford)
            remove.update(int(rnd.axis_op[g]) for g in run[1:])
            folded.append(tuple(int(t_instr[g]) for g in run))
            if rnd.port_entries:
                for i, j in zip(run, run[1:]):
                    between = {(int(noise[k][0]), kind): v % d for op, k, kind, v in rnd.port_entries.get(j, ())
                               if op >= rnd.axis_op[i] and v % d}
                    if between:
                        checks.append(((int(t_instr[i]), int(t_instr[j])), (t_source[i], t_source[j]), between))
        if not replace:
            commutes = False
            break
        # Rebuild the op list, and count the new ops before every old position for the noise gates.
        emitted = np.ones(len(gid), dtype=np.int64)
        emitted[sorted(remove)] = 0
        firsts = sorted(replace)
        emitted[firsts] = [len(replace[op]) for op in firsts]
        count = np.zeros(len(gid) + 1, dtype=np.int64)
        np.cumsum(emitted, out=count[1:])
        noise = [(index, int(count[b]), ir) for index, b, ir in noise]
        gone = np.isin(rnd.axis_op, np.array(sorted(remove) + firsts, dtype=np.int64))
        keep = np.flatnonzero(~gone).tolist()
        t_qudit = [t_qudit[g] for g in keep]
        t_sign = [t_sign[g] for g in keep]
        t_instr = [t_instr[g] for g in keep]
        t_source = [t_source[g] for g in keep]
        # Every op is copied emitted[op] times, and the copies of a replaced op become its Clifford ops.
        gid, qa, qb, mul_a, mul_inv, instruction = (np.repeat(a, emitted) for a in (gid, qa, qb, mul_a, mul_inv,
                                                                                   instruction))
        for op in firsts:
            for k, (g, a, b) in enumerate(replace[op], start=int(count[op])):
                gid[k], qb[k], mul_a[k], mul_inv[k] = g, -1, a, b
        if once:
            commutes = False
            break
        # Runs that all fold to the identity leave the frame of the other axes as it was, and the next
        # round is read from this one when it can be (a sweep otherwise). The conditions on a frame
        # need every port entry, which a round read this way does not have.
        rnd = None if open_ports or any(replace.values()) else _restrict(rnd, gone, count)
    ops = (gid, qa, qb, mul_a, mul_inv, instruction)
    return (ops, (t_qudit, t_sign, t_instr, t_source), noise, tuple(folded), commutes, tuple(blocked_links),
            tuple(checks))


def _merge_across_ports(done, sites, d, n_qudits, across):
    """
    Goes on from the result of `_merge_once` with merges across the input ports, and as few of them
    as it can, since each one refuses frames: those that the axes need to commute, and those of the
    gates at the instructions `across`. Returns None if the axes still do not commute.
    """
    folded, checks = done[3], ()
    while across or not done[4]:
        step = _merge_once(*done[:3], sites, d, n_qudits, block=True, open_ports=True, once=True, across=across)
        if not step[3]:
            if done[4]:
                break
            return None
        checks += step[6]
        done = _merge_once(*step[:3], sites, d, n_qudits, block=True)
        folded += step[3] + done[3]
    return (*done[:3], folded, True, (), checks)


def merge(circuit, gid, qa, qb, mul_a, mul_inv, instruction, t_qudit, t_sign, t_instr, t_source, noise, d: int,
          n_qudits: int, fires=frozenset(), across=frozenset()) -> Merged:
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
        fires: Instruction indices of the `N1` gates of the input ports (section 24.8). Gates merge
            across a port only if the axes do not commute otherwise, and the report then holds the
            condition on a frame of each such merge.
        across: Instruction indices of T gates that merge across a port also when the axes commute.

    Returns:
        Merged: The new op list and axis lists, the chain parents, the noise list with its new
            positions, and the `MergeReport`.
    """
    ops = tuple(np.ascontiguousarray(a, dtype=np.int64) for a in (gid, qa, qb, mul_a, mul_inv, instruction))
    sites = _noise_sites(circuit, noise, d, n_qudits, fires)
    lists = (t_qudit, t_sign, t_instr, t_source)
    done = _merge_once(ops, lists, noise, sites, d, n_qudits, block=True)
    if fires and (across or not done[4]):
        done = _merge_across_ports(done, sites, d, n_qudits, across) or \
            _merge_once(ops, lists, noise, sites, d, n_qudits, block=True, open_ports=True)
    new_ops, t_lists, new_noise, folded, commutes, links, checks = done
    without = None
    if not commutes and links:
        without = _merge_once(ops, lists, noise, sites, d, n_qudits, block=False)[4]
    report = MergeReport(folded, commutes, links[0] if links else None, without, links if not commutes else (), checks)
    return Merged(*new_ops, *t_lists, _t_parents(new_ops[0], new_ops[1]), new_noise, report)
