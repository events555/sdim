"""
T gates at q = 2 in `sdim.magic`: the parts of the analysis that differ from odd q (section 19 of
`sdim/tableau/MAGIC.md`).

At q = 2 the backward sweep runs on Pauli labels lifted to Z_4 with phases in units of i, so that
every rule is exact (section 19.2 of the note). The signs b_g of the axes are a sign function
(section 19.4): 0 on the pivots of the chain targets' gauge rows in circuit order, and for the
others the sign of their product with their pivots, which a second backward sweep of those
products reads. The determinism test and the noiseless values are those of Theorem 19.2. The law,
the sampler and the correction share the terms of the chain form with odd q and add the solve of
Theorem 19.1 (`sdim.dem._odd_term_flips`).

`sdim.magic` calls the functions of this module where q = 2 differs. Everything here is exact
arithmetic on bits and on residues mod 4 or mod 8, and no cost depends on a residue.
"""

from __future__ import annotations

import numpy as np

from ._lazy_jit import _kernel, njit
from .dem import _segments


def _qubit_kernel(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit, probe_kind,
                  probe_dedupe, n_qudits, n_targets, stop_probes=0, stop_target=0,
                  class_limit=1):
    """Use bit planes for small sweeps and bounded sparse rows for larger native sweeps."""
    args = (gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit, probe_kind,
            probe_dedupe, n_qudits, n_targets, stop_probes, stop_target, class_limit)
    if n_targets <= 32768 and n_qudits <= 4096 and len(gid) <= 65536 and len(visit) <= 65536:
        from ._backend import _native
        if n_targets <= 256 and n_qudits <= 128 and len(gid) <= 4096 and len(visit) <= 8192:
            name = "qubit_sweep_small" if n_targets <= 64 else "qubit_sweep_wide"
        else:
            name = "qubit_sweep_sparse"
        sweep = getattr(_native(), name, None)
        if sweep is not None:
            result = sweep(*args)
            if result is not None:
                return result
    return _qubit_kernel_jit(*args)


@_kernel(nogil=True)
def _qubit_kernel_jit(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, visit, probe_op, probe_qudit,
                      probe_kind, probe_dedupe, n_qudits, n_targets, stop_probes, stop_target, class_limit):
    """
    One backward sweep over a qubit Clifford+T circuit, on labels lifted to Z_4 (section 19.2 of `MAGIC.md`).

    The maps are those of `sdim.magic._magic_kernel`: map 2u (2u + 1) holds, for every target with
    the component (x, z) on qubit u, the value z (-x), now a residue mod 4. The rules are those of
    `_magic_kernel` read mod 4, except for the phases (residues mod 4, in units of i):

        P, P_INV       no phase
        X, X_INV       phase <- phase + 2 X          Z, Z_INV   phase <- phase + 2 Z
        M, T, T_INV    phase <- phase + c Z(t)  for every target t that reads the record with
                       coefficient c, then X <- X + R
        M_X            phase <- phase - c X(t), then Z <- Z + R
        RESET          phase <- phase + x z  for every target, then X <- 0, Z <- 0
        MUL            nothing (a = 1 at q = 2)
        DIAG a b       X <- X + a Z,  phase <- phase + 2 b Z   (P^a Z^b: P = S changes no phase)
        FEEDBACK_X     S <- S + c X(qa)      FEEDBACK_Z   S <- S + c Z(qa)
        M, M_X         with qb >= 0, the reads S of slot qb are added as the record's reads R are,
                       then S <- 0

    and the start of every qubit acts as a RESET after the last op. A record (a measurement, or
    the virtual record of a T gate) multiplies its readers on the right by Z (or X) of its qubit,
    with the phase i^(-c x) of the normal form's fresh qubit, so the phases are exact.

    Paulis controlled by a record (`sdim.magic._FEEDBACK_X`, `_FEEDBACK_Z`, with c = mul_a and the
    record's slot qb) are, in the normal form, a CNOT or a CZ from the record's fresh qubit, whose
    lifted rules change no phase. Going backward they add c times the qubit's X map (or Z map) to
    the slot's map, which holds the Z part of every target on that fresh qubit, and the M or M_X
    op of the record reads the slot as more readers of the record: the phase -c' x for a total read
    c' is linear in c', so the record's own reads and the slot's add up. The fresh qubit is
    prepared just before that record, so the op then clears the slot, and a slot can be used
    again by an earlier record.

    A probe reads its map just before the sweep goes back over op probe_op, as in `_magic_kernel`,
    and its response is the set of targets with an odd value (the values mod 2). With
    probe_dedupe set, a probe whose response equals the response of an earlier such probe is not
    stored, and rep names that probe. Probe classes (probe_dedupe >= 2) and the checks k < stop_probes
    are as in `_magic_kernel`.

    Returns:
        tuple: (ptr, tgt, val, phase, rep) as `_magic_kernel` returns them, with val all 1 and
            phase[t] the phase mod 4 of target t at the start of the circuit, in the standard
            form i^phase X^x Z^z on the prepared qubits.
    """
    n_ops = gid.shape[0]
    n_probes = visit.shape[0]
    # The maps of the qubits, then one map per record slot of the feedback ops.
    n_dyn = 0
    for op in range(n_ops):
        if (gid[op] == 1001 or gid[op] == 1002) and qb[op] + 1 > n_dyn:
            n_dyn = qb[op] + 1
    n_maps = 2 * n_qudits + n_dyn
    phase = np.zeros(n_targets, dtype=np.int64)
    mstart = np.zeros(n_maps, dtype=np.int64)
    mlen = np.zeros(n_maps, dtype=np.int64)
    pool_t = np.empty(max(1024, 2 * n_maps), dtype=np.int64)
    pool_v = np.empty(pool_t.shape[0], dtype=np.int64)
    used = 0
    res_start = np.zeros(n_probes, dtype=np.int64)
    res_len = np.zeros(n_probes, dtype=np.int64)
    rep = np.full(n_probes, -1, dtype=np.int64)
    table_size = 1024
    table_key = np.full(table_size, -1, dtype=np.int64)
    table_probe = np.zeros(table_size, dtype=np.int64)
    table_count = 0
    hash_p1 = 2147483647
    hash_p2 = 2147483629
    hash_b1 = 1000003
    hash_b2 = 998244353
    out_t = np.empty(1024, dtype=np.int64)
    w = 0
    scratch = np.empty(1024, dtype=np.int64)
    act = np.empty((2, 3), dtype=np.int64)
    n_classes = 1
    for k in range(n_probes):
        if probe_dedupe[k] - 1 > n_classes:
            n_classes = probe_dedupe[k] - 1
    first_op = np.full((n_classes, n_targets), -2, dtype=np.int64)
    class_count = np.zeros((n_classes, n_targets), dtype=np.int64)
    v = 0
    stopped = False
    op = n_ops - 1
    while True:
        while v < n_probes and probe_op[visit[v]] >= op:
            pr = visit[v]
            m = 2 * probe_qudit[pr] + probe_kind[pr]
            s = mstart[m]
            if mlen[m] > scratch.shape[0]:
                scratch = np.empty(2 * mlen[m], dtype=np.int64)
            n = 0
            for i in range(mlen[m]):
                if pool_v[s + i] & 1:
                    scratch[n] = pool_t[s + i]
                    n += 1
            if probe_dedupe[pr] >= 2:
                # Only the targets that probes of the class have read at fewer than
                # class_limit later ops.
                c = probe_dedupe[pr] - 2
                p = probe_op[pr]
                kept = 0
                for i in range(n):
                    t = scratch[i]
                    if first_op[c, t] != p and class_count[c, t] < class_limit:
                        first_op[c, t] = p
                        class_count[c, t] += 1
                    if first_op[c, t] == p:
                        scratch[kept] = t
                        kept += 1
                n = kept
            if probe_dedupe[pr] == 1:
                if n == 0:
                    v += 1
                    continue
                h1 = n % hash_p1
                h2 = n % hash_p2
                for i in range(n):
                    h1 = (h1 * hash_b1 + scratch[i] % hash_p1) % hash_p1
                    h2 = (h2 * hash_b2 + scratch[i] % hash_p2) % hash_p2
                key = h1 * 2147483648 + h2
                slot = key & (table_size - 1)
                found = -1
                while table_key[slot] != -1:
                    if table_key[slot] == key:
                        other = table_probe[slot]
                        if res_len[other] == n:
                            o = res_start[other]
                            same = True
                            for i in range(n):
                                if out_t[o + i] != scratch[i]:
                                    same = False
                                    break
                            if same:
                                found = other
                                break
                    slot = (slot + 1) & (table_size - 1)
                if found >= 0:
                    rep[pr] = found
                    v += 1
                    continue
                rep[pr] = pr
                table_key[slot] = key
                table_probe[slot] = pr
                table_count += 1
                if 2 * table_count > table_size:
                    old_key = table_key
                    old_probe = table_probe
                    table_size *= 2
                    table_key = np.full(table_size, -1, dtype=np.int64)
                    table_probe = np.zeros(table_size, dtype=np.int64)
                    for i in range(old_key.shape[0]):
                        if old_key[i] != -1:
                            slot = old_key[i] & (table_size - 1)
                            while table_key[slot] != -1:
                                slot = (slot + 1) & (table_size - 1)
                            table_key[slot] = old_key[i]
                            table_probe[slot] = old_probe[i]
            if w + n > out_t.shape[0]:
                size = 2 * out_t.shape[0]
                while size < w + n:
                    size *= 2
                grown = np.empty(size, dtype=np.int64)
                grown[:w] = out_t[:w]
                out_t = grown
            for i in range(n):
                out_t[w + i] = scratch[i]
            res_start[pr] = w
            res_len[pr] = n
            w += n
            v += 1
            if pr < stop_probes:
                for i in range(w - n, w):
                    if out_t[i] >= stop_target:
                        stopped = True
                if stopped:
                    break
        if op < 0 or stopped:
            break
        g = gid[op]
        n_act = 0
        clear = -1
        if g >= 9 and g <= 13:
            if qb[op] >= 0:
                xa = 2 * qa[op]
                xb = 2 * qb[op]
                if g == 13:  # SWAP
                    for c in range(2):
                        t0 = mstart[xa + c]
                        mstart[xa + c] = mstart[xb + c]
                        mstart[xb + c] = t0
                        t0 = mlen[xa + c]
                        mlen[xa + c] = mlen[xb + c]
                        mlen[xb + c] = t0
                else:
                    n_act = 2
                    if g == 9 or g == 10:  # CNOT, CNOT_INV
                        act[0, 0] = xa
                        act[0, 1] = xb
                        act[1, 0] = xb + 1
                        act[1, 1] = xa + 1
                        act[0, 2] = 1 if g == 9 else 3
                        act[1, 2] = 3 if g == 9 else 1
                    else:  # CZ, CZ_INV
                        act[0, 0] = xa
                        act[0, 1] = xb + 1
                        act[1, 0] = xb
                        act[1, 1] = xa + 1
                        act[0, 2] = 1 if g == 11 else 3
                        act[1, 2] = act[0, 2]
        elif g >= 1 and g <= 4:  # X, X_INV, Z, Z_INV: phases only, twice the map
            m = 2 * qa[op] + (0 if g <= 2 else 1)
            for i in range(mstart[m], mstart[m] + mlen[m]):
                t = pool_t[i]
                phase[t] = (phase[t] + 2 * pool_v[i]) & 3
        elif g == 1000:  # DIAG: P^a Z^b with a = mul_a, b = mul_inv
            x = 2 * qa[op]
            z = x + 1
            if mul_inv[op] & 1:
                for i in range(mstart[z], mstart[z] + mlen[z]):
                    t = pool_t[i]
                    phase[t] = (phase[t] + 2 * pool_v[i]) & 3
            if mul_a[op] & 3:
                n_act = 1
                act[0, 0] = x
                act[0, 1] = z
                act[0, 2] = mul_a[op] & 3
        elif g == 1001 or g == 1002:  # FEEDBACK_X, FEEDBACK_Z: the slot qb reads c X or c Z of qubit qa
            if mul_a[op] & 3:
                n_act = 1
                act[0, 0] = 2 * n_qudits + qb[op]
                act[0, 1] = 2 * qa[op] + (0 if g == 1001 else 1)
                act[0, 2] = mul_a[op] & 3
        elif g >= 5 and g <= 8 or g == 22 or g >= 14 and g <= 16 or g == 23 or g == 24:
            x = 2 * qa[op]
            z = x + 1
            neg = -1
            if g == 5 or g == 6:  # H, H_INV
                t0 = mstart[x]
                mstart[x] = mstart[z]
                mstart[z] = t0
                t0 = mlen[x]
                mlen[x] = mlen[z]
                mlen[z] = t0
                neg = z if g == 5 else x
            elif g == 7 or g == 8:  # P, P_INV: no phase at q = 2
                n_act = 1
                act[0, 0] = x
                act[0, 1] = z
                act[0, 2] = 1 if g == 7 else 3
            elif g == 22:  # MUL: the identity at q = 2
                pass
            elif g == 16:  # RESET: the phase x z of the dropped component
                _prepare(pool_t, pool_v, mstart[x], mlen[x], mstart[z], mlen[z], phase)
                mlen[x] = 0
                mlen[z] = 0
            else:  # M, T and T_INV read Z and add to X, M_X reads X and adds to Z
                rec = rec_of_op[op]
                other = x if g == 15 else z
                sign = 3 if g == 15 else 1
                _record_phase(rtgt, rcoef, rptr[rec], rptr[rec + 1], pool_t, pool_v, mstart[other], mlen[other],
                              phase, sign)
                n_act = 1
                act[0, 0] = z if g == 15 else x
                act[0, 1] = -1 - rec
                act[0, 2] = 1
                if g != 23 and g != 24 and qb[op] >= 0:  # the reads that feedback ops added to this record
                    slot = 2 * n_qudits + qb[op]
                    _record_phase(pool_t, pool_v, mstart[slot], mstart[slot] + mlen[slot], pool_t, pool_v,
                                  mstart[other], mlen[other], phase, sign)
                    n_act = 2
                    act[1, 0] = act[0, 0]
                    act[1, 1] = slot
                    act[1, 2] = 1
                    clear = slot
            if neg >= 0:
                for i in range(mstart[neg], mstart[neg] + mlen[neg]):
                    pool_v[i] = 4 - pool_v[i]
        for a in range(n_act):
            dst = act[a, 0]
            src = act[a, 1]
            c = act[a, 2]
            if src >= 0:
                ns = mlen[src]
            else:
                ns = rptr[-src] - rptr[-1 - src]
            if ns == 0:
                continue
            need = mlen[dst] + ns
            if used + need > pool_t.shape[0]:
                live = 0
                for m in range(n_maps):
                    live += mlen[m]
                size = max(2 * (live + need), 2 * n_maps, 1024)
                new_t = np.empty(size, dtype=np.int64)
                new_v = np.empty(size, dtype=np.int64)
                pos = 0
                for m in range(n_maps):
                    s = mstart[m]
                    for i in range(mlen[m]):
                        new_t[pos + i] = pool_t[s + i]
                        new_v[pos + i] = pool_v[s + i]
                    mstart[m] = pos
                    pos += mlen[m]
                pool_t = new_t
                pool_v = new_v
                used = pos
            if src >= 0:
                src_t = pool_t
                src_v = pool_v
                j = mstart[src]
            else:
                src_t = rtgt
                src_v = rcoef
                j = rptr[-1 - src]
            j_end = j + ns
            i = mstart[dst]
            i_end = i + mlen[dst]
            k = used
            while i < i_end or j < j_end:
                if j == j_end or (i < i_end and pool_t[i] < src_t[j]):
                    tt = pool_t[i]
                    y = pool_v[i]
                    i += 1
                elif i == i_end or src_t[j] < pool_t[i]:
                    tt = src_t[j]
                    y = (c * src_v[j]) & 3
                    j += 1
                else:
                    tt = pool_t[i]
                    y = (pool_v[i] + c * src_v[j]) & 3
                    i += 1
                    j += 1
                if y != 0:
                    pool_t[k] = tt
                    pool_v[k] = y
                    k += 1
            mstart[dst] = used
            mlen[dst] = k - used
            used = k
        if clear >= 0:  # the fresh qubit of the record is prepared here: its slot is dropped
            mlen[clear] = 0
        op -= 1
    # The start of every qubit prepares |0>: the phase x z of every component that is left.
    for u in range(n_qudits):
        _prepare(pool_t, pool_v, mstart[2 * u], mlen[2 * u], mstart[2 * u + 1], mlen[2 * u + 1], phase)
    ptr = np.zeros(n_probes + 1, dtype=np.int64)
    for pr in range(n_probes):
        ptr[pr + 1] = ptr[pr] + res_len[pr]
    tgt = np.empty(ptr[n_probes], dtype=np.int64)
    for pr in range(n_probes):
        s = res_start[pr]
        for i in range(res_len[pr]):
            tgt[ptr[pr] + i] = out_t[s + i]
    return ptr, tgt, np.ones(ptr[n_probes], dtype=np.int64), phase, rep


@njit(inline="always")
def _prepare(pool_t, pool_v, xs, xn, zs, zn, phase):
    """Adds x z to the phase of every target with a component on a qubit that is prepared: X map z, Z map -x."""
    i = xs
    j = zs
    while i < xs + xn and j < zs + zn:
        if pool_t[i] < pool_t[j]:
            i += 1
        elif pool_t[j] < pool_t[i]:
            j += 1
        else:
            t = pool_t[i]
            phase[t] = (phase[t] + pool_v[i] * (4 - pool_v[j])) & 3
            i += 1
            j += 1


@njit(inline="always")
def _record_phase(rtgt, rcoef, a, b, pool_t, pool_v, ms, mn, phase, sign):
    """phase[t] += sign c v for every reader t of a record with coefficient c and value v in the other map."""
    i = a
    j = ms
    while i < b and j < ms + mn:
        if rtgt[i] < pool_t[j]:
            i += 1
        elif pool_t[j] < rtgt[i]:
            j += 1
        else:
            t = rtgt[i]
            phase[t] = (phase[t] + sign * rcoef[i] * pool_v[j]) & 3
            i += 1
            j += 1


def run_sweep(sweep, probe_op, probe_qudit, probe_kind, probe_dedupe=None, chains: bool = False, stop_probes: int = 0,
              stop_target: int = 0):
    """`sdim.magic._Sweep.run` at q = 2: the same probes, read by `_qubit_kernel`."""
    if probe_dedupe is None:
        probe_dedupe = np.zeros(len(probe_op), dtype=np.int64)
    probe_op = np.ascontiguousarray(probe_op, dtype=np.int64)
    visit = np.argsort(-probe_op, kind="stable")
    n_targets = sweep.num_detectors + sweep.num_observables + sweep.num_axes
    rptr, rtgt, rcoef = sweep.chain_records if chains else (sweep.rptr, sweep.rtgt, sweep.rcoef)
    return _qubit_kernel(sweep.gid, sweep.qa, sweep.qb, sweep.mul_a, sweep.mul_inv, sweep.rec_of_op, rptr, rtgt,
                         rcoef, visit, probe_op,
                         np.ascontiguousarray(probe_qudit, dtype=np.int64),
                         np.ascontiguousarray(probe_kind, dtype=np.int64),
                         np.ascontiguousarray(probe_dedupe, dtype=np.int64), sweep.num_qudits, n_targets,
                         stop_probes, stop_target, 1)


# ------------------------------------------------------------------------------ signs (section 19.4)
def signs(sweep, parent, kappa_ptr, kappa_col, zeta_ptr, zeta_col, phase, n_real: int) -> tuple:
    """
    The signs of the chain targets and the Clifford values of the targets (sections 19.4 and 19.8 of `MAGIC.md`).

    The chain targets are taken in circuit order and their gauge rows (the chain rows kappa~,
    compressed) are eliminated. A pivot gets the sign 0. A chain target whose row is a sum of
    earlier pivot rows gets the sign of its product with them, and a target whose gauge row zeta
    is such a sum gets the phase of its product with them: one query target per such product,
    all read by one more backward sweep. Every other target with zeta = 0 has the Clifford value
    of the first sweep, its phase. A target whose zeta is not in the span gets its phase as well:
    it is random (Theorem 19.2) and its value is never used.

    Args:
        sweep: The `sdim.magic._Sweep` of the circuit.
        parent (np.ndarray): The chain parent of each axis, or -1.
        kappa_ptr, kappa_col: The chain rows of the axes over the gauge columns, CSR.
        zeta_ptr, zeta_col: The gauge rows of the targets, CSR.
        phase (np.ndarray): The phases of the first sweep, targets first.
        n_real (int): The number of detectors and observables.

    Returns:
        tuple: (btilde, cprime): btilde the sign of each chain target (0 or 1), cprime the Clifford
            value of each target mod 4.
    """
    n_axes = len(parent)
    kp, kc = kappa_ptr.tolist(), kappa_col.tolist()
    zp, zc = zeta_ptr.tolist(), zeta_col.tolist()
    parent_l = parent.tolist()
    basis: dict = {}

    def reduce(row):
        """Reduces a set of columns by the basis. Returns (rest, combination of chain targets)."""
        combo: set = set()
        while row:
            pivot = min(row)
            vector = basis.get(pivot)
            if vector is None:
                return row, combo
            row ^= vector[0]
            combo ^= vector[1]
        return row, combo

    def gates_of(targets):
        """The gates whose virtual records a product of chain targets reads: h and its parent, for each h."""
        out: set = set()
        for h in targets:
            out ^= {h}
            if parent_l[h] >= 0:
                out ^= {parent_l[h]}
        return out

    queries = []                        # (target kind, index, gates, detector or -1)
    for h in range(n_axes):
        row = set(kc[kp[h]:kp[h + 1]])
        if not row:
            # An empty chain row is in the span of nothing: the product of the chain target alone is a stabilizer.
            queries.append(("axis", h, gates_of({h}), -1))
            continue
        rest, combo = reduce(row)
        if rest:
            basis[min(rest)] = (rest, combo | {h})
        else:
            queries.append(("axis", h, gates_of(combo | {h}), -1))
    cprime = (np.asarray(phase[:n_real], dtype=np.int64) & 3).copy()
    for j in range(n_real):
        row = set(zc[zp[j]:zp[j + 1]])
        if not row:
            continue
        rest, combo = reduce(row)
        if not rest:
            queries.append(("target", j, gates_of(combo), j))
    btilde = np.zeros(n_axes, dtype=np.int64)
    if not queries:
        return btilde, cprime
    result = query_phases(sweep, [(gates, det) for _, _, gates, det in queries])
    for (kind, index, _, _), t in zip(queries, result.tolist()):
        if kind == "axis":
            if t & 1:
                raise RuntimeError("a product of commuting axes that is a stabilizer up to a phase has an odd phase")
            btilde[index] = t >> 1
        else:
            cprime[index] = t
    return btilde, cprime


def query_phases(sweep, queries) -> np.ndarray:
    """
    The phases t of products T = O_j Q_(g_1) ... Q_(g_m) with T = i^t times a stabilizer, from one sweep.

    Query q is (gates, j): the axes of the gates (each a virtual record of the sweep, read with
    coefficient 1) and the detector or observable j (its records, with their coefficients), or
    -1 for none. The query targets are swept backward together by `_qubit_kernel` (equation
    (19.9) of `MAGIC.md`). The cost is that of one sweep with these targets.
    """
    n_recs = int(sweep.rptr.shape[0] - 1 - sweep.num_axes)
    n_records = n_recs + sweep.num_axes
    rec, tgt, coef = [], [], []
    real_ptr = sweep.rptr.tolist()
    real_tgt = sweep.rtgt.tolist()
    real_coef = sweep.rcoef.tolist()
    reads: dict = {}
    for r in range(n_recs):
        for e in range(real_ptr[r], real_ptr[r + 1]):
            reads.setdefault(real_tgt[e], []).append((r, real_coef[e]))
    for q, (gates, j) in enumerate(queries):
        for g in gates:
            rec.append(n_recs + g)
            tgt.append(q)
            coef.append(1)
        if j >= 0:
            for r, c in reads.get(j, ()):
                rec.append(r)
                tgt.append(q)
                coef.append(c & 3)
    rec = np.array(rec, dtype=np.int64)
    order = np.lexsort((np.array(tgt, dtype=np.int64), rec))
    rptr = np.zeros(n_records + 1, dtype=np.int64)
    np.cumsum(np.bincount(rec, minlength=n_records), out=rptr[1:])
    rtgt = np.ascontiguousarray(np.array(tgt, dtype=np.int64)[order])
    rcoef = np.ascontiguousarray(np.array(coef, dtype=np.int64)[order])
    empty = np.zeros(0, dtype=np.int64)
    _, _, _, out, _ = _qubit_kernel(sweep.gid, sweep.qa, sweep.qb, sweep.mul_a, sweep.mul_inv, sweep.rec_of_op, rptr,
                                    rtgt, rcoef, empty, empty, empty, empty, empty, sweep.num_qudits, len(queries), 0,
                                    0, 1)
    return out


def axis_signs(btilde, parent) -> np.ndarray:
    """b_g, the prefix sum of the chain signs along the chain of g (section 19.8 of `MAGIC.md`)."""
    b = np.asarray(btilde, dtype=np.int64).copy()
    for g in np.flatnonzero(np.asarray(parent) >= 0).tolist():
        b[g] ^= b[parent[g]]
    return b


# ------------------------------------------------------------------------------ determinism (section 19.6)
def determinism(n_real, weight, b, cprime, img_ptr, img_tgt, zeta_ptr, zeta_col, chains, net_kappa, n_cols):
    """
    The determinism test of Theorem 19.2 of `MAGIC.md` on every target, and the noiseless values.

    The axes of a run have equal rows, so (D1) and (D2) sum over the runs with their counts of
    odd weights n_odd, of weights 2 mod 4 n_2 and their odd weights added as +1 and -1 (W_odd).
    A run whose weight W is 0 mod 4 adds nothing to either, so only the runs of `chains.net_runs`
    (W not 0 mod 4 and img not empty) are read, with kappa_g from `net_kappa`. The value (19.14)
    reads every axis: r_j = (2 c'_j + sum_g w_g (2 b_g - 1)) / 4 mod 2, the sum mod 8.

    Returns:
        tuple: (random, reference): a bool array marking the targets that fail (D1) or (D2), and
            r_j for the others (0 where the test fails).
    """
    random = np.zeros(n_real, dtype=bool)
    n_axes = len(weight)
    w8 = np.asarray(weight, dtype=np.int64) % 8
    # Per run of net_runs: n_odd mod 2, n_2 mod 2 and W_odd, from prefix sums over the positions.
    order = chains.order
    odd = (w8[order] & 1).astype(np.int64)
    two = ((w8[order] & 3) == 2).astype(np.int64)
    signed = np.where(odd > 0, np.where((w8[order] & 3) == 1, 1, -1), 0).astype(np.int64)
    pre_odd, pre_two, pre_signed = (np.concatenate(([0], np.cumsum(a))) for a in (odd, two, signed))
    runs = chains.net_runs
    rs, re = chains.run_start[runs], chains.run_end[runs]
    n_odd = pre_odd[re] - pre_odd[rs]
    n_two = pre_two[re] - pre_two[rs]
    w_odd = pre_signed[re] - pre_signed[rs]
    rb = chains.run_phase[runs] & 1
    # n_two is 0 for every circuit that sdim.magic analyzes: at q = 2 every axis of `_Sweep` has an
    # odd weight (T, T_INV and the gates that decompose into them). Theorem 19.2 allows weights
    # 2 mod 4, and the reference code tests them.
    lin = (n_two + rb * n_odd) & 1                 # the F_2 part of (D2)
    kappa_ptr, kappa_col, _ = net_kappa
    klen = np.diff(kappa_ptr)
    lens = chains.img_ptr[runs + 1] - chains.img_ptr[runs]
    ents = _segments(chains.img_ptr[runs], lens)
    owner = np.repeat(np.arange(len(runs), dtype=np.int64), lens)
    dj = chains.img_tgt[ents]
    # (D2): per (target, column), the F_2 part, the integer part (to be halved), and zeta.
    counts = klen[owner]
    idx = _segments(kappa_ptr[owner], counts)
    rep_owner = np.repeat(owner, counts)
    key = np.repeat(dj, counts) * n_cols + kappa_col[idx]
    zkey = np.repeat(np.arange(n_real, dtype=np.int64), np.diff(zeta_ptr)) * n_cols + zeta_col
    all_key = np.concatenate((key, zkey))
    f2 = np.concatenate((lin[rep_owner], np.ones(len(zkey), dtype=np.int64)))
    integer = np.concatenate((w_odd[rep_owner], np.zeros(len(zkey), dtype=np.int64)))
    if len(all_key):
        by = np.argsort(all_key, kind="stable")
        all_key, f2, integer = all_key[by], f2[by], integer[by]
        starts = np.flatnonzero(np.concatenate(([True], all_key[1:] != all_key[:-1])))
        s_f2 = np.add.reduceat(f2, starts) & 1
        s_int = np.add.reduceat(integer, starts)
        bad = ((s_int & 1) != 0) | (((s_f2 + (s_int >> 1)) & 1) != 0)
        random[all_key[starts[bad]] // n_cols] = True
    # (D1) off the diagonal: per (target, k1 < k2), the parity of the runs with n_odd odd.
    sel = np.flatnonzero((n_odd[owner] & 1) != 0)
    if len(sel):
        o = owner[sel]
        jj = dj[sel]
        c = klen[o]
        pairs = c * (c - 1) // 2
        if pairs.sum():
            first = _segments(kappa_ptr[o], c)
            ow = np.repeat(np.arange(len(sel), dtype=np.int64), c)
            again = c[ow]
            second = _segments(kappa_ptr[o[ow]], again)
            first = np.repeat(first, again)
            ow = np.repeat(ow, again)
            upper = kappa_col[first] < kappa_col[second]
            k1, k2, jj2 = kappa_col[first[upper]], kappa_col[second[upper]], jj[ow[upper]]
            if len(k1):
                by = np.lexsort((k2, k1, jj2))
                k1, k2, jj2 = k1[by], k2[by], jj2[by]
                new = np.concatenate(([True], (jj2[1:] != jj2[:-1]) | (k1[1:] != k1[:-1]) | (k2[1:] != k2[:-1])))
                starts = np.flatnonzero(new)
                odd_count = np.diff(np.append(starts, len(k1))) & 1
                random[jj2[starts[odd_count != 0]]] = True
    # The values (19.14): every axis, w_g (2 b_g - 1) mod 8, summed per target.
    total = (2 * np.asarray(cprime, dtype=np.int64)) % 8
    if n_axes:
        entry_axis = np.repeat(np.arange(n_axes, dtype=np.int64), np.diff(img_ptr))
        term = (w8[entry_axis] * (2 * (np.asarray(b, dtype=np.int64)[entry_axis] & 1) - 1)) % 8
        np.add.at(total, img_tgt, term)
        total %= 8
    reference = np.where(random, 0, total // 4).astype(np.int64)
    if np.any(((total % 4) != 0) & ~random):
        raise RuntimeError("a deterministic target has a value that is not a fourth root of unity")
    return random, reference



# ------------------------------------------------------------------------------ the law (section 19.5)
def _offset_and_coins(axes, F, terms) -> tuple:
    """
    The offset and the coin rows of Theorem 19.1 of `MAGIC.md` from the terms (run, W, A) of a fault set.

    A term rotates by S_Q(eta), eta = -W mod 4 (section 19.8). The offset is F, plus img for every
    term with eta = 2, plus (h + b) img for every odd term with eta = 1 + 2 h, plus img for the odd
    terms that `sdim.dem._odd_term_flips` returns, the function the sampler calls. The coin rows,
    one per gauge column k of the rows kappa' of the odd terms, are the sums of their img.

    Returns:
        tuple: (offset, coins): a set of targets, and a dict {gauge column: set of targets}.
    """
    from .dem import _odd_term_flips
    from .magic import _chains_of, _run_table

    runs = _run_table(axes)
    offset = set(F)
    coins: dict = {}
    odd = []
    for r, w, _ in terms:
        phase, img, kap = runs[r]
        eta = (-w) % 4
        if eta == 2:
            offset ^= img.keys()
            continue
        odd.append(r)
        if (eta == 3) ^ bool(phase & 1):
            offset ^= img.keys()
        for k in kap:
            coins.setdefault(k, set())
            coins[k] ^= img.keys()
    if len(odd) >= 2:
        ch = _chains_of(axes)
        flips = _odd_term_flips(np.array(odd, dtype=np.int64), len(odd), ch.kap_ptr, ch.kap_col)
        for r, flip in zip(odd, flips.tolist()):
            if flip:
                offset ^= runs[r][1].keys()
    return offset, coins


def _canonical_offset(offset: set, coins: list) -> tuple:
    """
    The point of the coset offset + span(coins) over F_2 that the RREF of the coin rows reduces to.

    Returns:
        tuple: (point, basis): the point as a set of targets, and the RREF basis of the coin rows as
            dicts {target: 1}, each with its pivot at its smallest target.
    """
    from .magic import _row_reduce

    basis = _row_reduce([{j: 1 for j in row} for row in coins if row], 2)
    point = set(offset)
    for row in basis:
        if min(row) in point:
            point ^= row.keys()
    return point, basis


def law_chain(axes, F: dict, increments: dict):
    """
    `sdim.magic._law_chain` at q = 2: Theorem 19.1 of `MAGIC.md` on the terms of the chain form.

    The offset and the coin rows are those of `_offset_and_coins`. The result is canonical, so it
    does not depend on the gauge coordinates.
    """
    from .magic import CosetLaw, _terms

    offset, coins = _offset_and_coins(axes, {j for j, v in F.items() if v % 2}, _terms(axes, [increments])[0])
    point, basis = _canonical_offset(offset, list(coins.values()))
    return CosetLaw({j: 1 for j in sorted(point)}, [dict(sorted(row.items())) for row in basis])


# ------------------------------------------------------------------------------ first-order lines (section 19.9)
def batched_support_parts(mechanism_rows: list, axes) -> list:
    """
    `sdim.magic._batched_support_parts` at q = 2 (section 19.9 of `MAGIC.md`): (A, others) per mechanism.

    A mechanism with r rows has the faults c in F_2^r. Write off(c) for the canonical offset of the
    law of c, the point of its coset that the RREF of its coin rows reduces to, so that off(c)
    depends on the law alone and not on the form of the model. A[i] is off(e_i), an empty dict when
    it is 0. `others` holds D_ii' = off(e_i + e_i') + off(e_i) + off(e_i') for i < i', in the order
    (0, 1), (0, 2), ..., (1, 2), ..., with the zero ones left out, then the coin rows of the faults
    e_i, row by row in gauge column order. By Proposition 19.3 the span of A and `others` is the
    span of all outcomes of all 2**r faults, from r + r (r - 1) / 2 laws. The A coordinates of an
    outcome read the coefficients c as in section 14.4. The terms of every fault of every mechanism
    come from one call of the terms kernel. A mechanism whose chain rows are all empty rotates
    nothing: A_i = f_i and `others` is empty.
    """
    from .magic import _terms

    out = [None] * len(mechanism_rows)
    flat, owner = [], []
    for m, rows in enumerate(mechanism_rows):
        if not any(chain for _, chain in rows):
            out[m] = ([{j: 1 for j, v in f.items() if v % 2} for f, _ in rows], [])
            continue
        r = len(rows)
        faults = [1 << i for i in range(r)] + [(1 << i) | (1 << k) for i in range(r) for k in range(i + 1, r)]
        for c in faults:
            F, inc = set(), {}
            for i in range(r):
                if c >> i & 1:
                    f, chain = rows[i]
                    F ^= {j for j, v in f.items() if v % 2}
                    for g, v in chain.items():
                        if v % 2:
                            inc[g] = inc.get(g, 0) ^ 1
            flat.append((F, {g: 1 for g, v in inc.items() if v}))
            owner.append((m, c))
    if flat:
        terms = _terms(axes, [inc for _, inc in flat])
        offsets: dict = {}
        coins_of: dict = {}
        for (F, _), (m, c), t in zip(flat, owner, terms):
            offset, coins = _offset_and_coins(axes, F, t)
            offsets.setdefault(m, {})[c] = _canonical_offset(offset, list(coins.values()))[0]
            if c & (c - 1) == 0:
                coins_of.setdefault(m, []).extend(coins[k] for k in sorted(coins) if coins[k])
        for m, off in offsets.items():
            r = len(mechanism_rows[m])
            a_rows = [{j: 1 for j in sorted(off[1 << i])} for i in range(r)]
            others = []
            for i in range(r):
                for k in range(i + 1, r):
                    D = off[(1 << i) | (1 << k)] ^ off[1 << i] ^ off[1 << k]
                    if D:
                        others.append({j: 1 for j in sorted(D)})
            others.extend({j: 1 for j in sorted(row)} for row in coins_of.get(m, []))
            out[m] = (a_rows, others)
    return out


def flip_terms(term_ptr, term_run, term_w, term_a, axes) -> tuple:
    """
    The terms of a batch of hypotheses at q = 2 with the solve of Theorem 19.1 as extra terms.

    `sdim.dem._hypothesis_flip_terms` appends, per shot, a term (run, 2, 1) for each odd term whose
    img the offset holds once more, so that a kernel that reads terms needs no solve: a term with
    W = 2 rotates by S_Q(2) = Q, which flips img and draws no coin.
    """
    from .dem import _hypothesis_flip_terms
    from .magic import _chains_of

    ch = _chains_of(axes)
    return _hypothesis_flip_terms(term_ptr, term_run, term_w, term_a, ch.kap_ptr, ch.kap_col)
