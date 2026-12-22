"""Numba draws and frame updates for the stream defined by sdim.frame_chain."""

from __future__ import annotations

import numpy as np

from . import frame_packed
from ._geometric import _skip
from ._lazy_jit import _kernel
from .frame_chain import (
    AUX, DISTRIBUTION, PER_GROUP, SUBGROUP, _ALL_GROUPS, _GOLDEN, _LOW11, _MIX1, _MIX2, _ONE_DRAW, _ONE_N, _UNIT,
)
from .program import (
    _NOISE_GEOMETRIC, _NOISE_PAULI_CLASS, _Z_A, _Z_B, _add_mod, _add_one, _rng_below, _rng_fill_below, _rng_next,
    _sub_mod,
)

# --------------------------------------------------------------------------
# Generators


@_kernel(inline="always")
def _mix(z):
    """SplitMix64's output function."""
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return z ^ (z >> np.uint64(31))


@_kernel
def block_words(seed, c, words):
    """The four words of block c into words (see the module docstring)."""
    base = np.uint64(seed) + np.uint64(4) * np.uint64(c) * _GOLDEN
    for j in range(4):
        words[j] = _mix(base + np.uint64(j + 1) * _GOLDEN)


@_kernel
def generator(words, i, state):
    """Generator i of the block whose words are `words`, into state."""
    step = np.uint64(i) * _GOLDEN
    for j in range(4):
        state[j] = _mix(words[j] + step)
    if state[0] == 0 and state[1] == 0 and state[2] == 0 and state[3] == 0:
        state[0] = np.uint64(1)


# --------------------------------------------------------------------------
# Walks


@_kernel(inline="always")
def _below(state, n):
    """below(n) of the module docstring: _rng_below, and 0 without a draw for n = 1."""
    if n == 1:
        return np.int64(0)
    return _rng_below(state, n)


@_kernel
def _vector_size(d, coords):
    """q**r - 1 for a subgroup mechanism on the r coordinates of coords, or 0 when it is 2**62 or more."""
    n = np.int64(1)
    for j in range(4):
        if (coords >> j) & 1:
            if n >= _ONE_DRAW // d:
                return np.int64(0)
            n *= d
    return n - 1


@_kernel
def _subgroup_vector(d, coords, n, low, aux, out):
    """
    The exponents (x1, z1, x2, z2) of a firing of a subgroup mechanism on coords into out, with
    n = _vector_size(d, coords) and `low` the 11 low bits of its skip draw, or -1 for none (see the
    module docstring).
    """
    for j in range(4):
        out[j] = 0
    if n == 0:
        while True:
            nonzero = False
            for j in range(4):
                if (coords >> j) & 1:
                    v = _rng_below(aux, d)
                    out[j] = v
                    if v != 0:
                        nonzero = True
            if nonzero:
                return
    if n == 1:
        v = np.int64(0)
    elif d == 2 and low >= 0:
        nn = np.uint64(n)
        m = np.uint64(low) * nn
        if (m & _LOW11) >= np.uint64(2048) % nn:
            v = np.int64(m >> np.uint64(11))
        else:
            v = _rng_below(aux, n)
    else:
        v = _rng_below(aux, n)
    v += 1
    for j in range(4):
        if (coords >> j) & 1:
            out[j] = v % d
            v //= d


@_kernel
def _table_row(kind, d, aux, toff, tsize, table_cdf, table_exponents, out):
    """The exponents of a firing of a table mechanism into out (see the module docstring)."""
    u = np.float64(_rng_next(aux) >> np.uint64(11)) * _UNIT
    lo = toff
    hi = toff + tsize - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if table_cdf[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    for j in range(4):
        e = table_exponents[lo, j]
        if kind == _NOISE_PAULI_CLASS and e != 0:
            e = 1 + _below(aux, d - 1)
        out[j] = e


@_kernel(inline="always")
def _lane_next(st, i):
    """The next output of generator st[i] (a row of a 2-D state array), without a view of the row."""
    s0 = st[i, 0]
    s1 = st[i, 1]
    s2 = st[i, 2]
    s3 = st[i, 3]
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    st[i, 0] = s0
    st[i, 1] = s1
    st[i, 2] = s2
    st[i, 3] = s3
    return result


@_kernel
def _walk_q2(gens, aux, width, npos, g0, gate, coords, nv, lk, ev_gate, ev_shot, ev_exp, n):
    """walk_group's walk of a geometric subgroup group at q = 2 (the same draws)."""
    cap = ev_gate.shape[0]
    p0 = -1
    p1 = -1
    p2 = -1
    p3 = -1
    r_count = 0
    for j in range(4):
        if (coords >> j) & 1:
            if r_count == 0:
                p0 = j
            elif r_count == 1:
                p1 = j
            elif r_count == 2:
                p2 = j
            else:
                p3 = j
            r_count += 1
    rej = np.uint64(2048) % np.uint64(nv)
    nn = np.uint64(nv)
    shift = -1
    if width & (width - 1) == 0:
        shift = 0
        while (np.int64(1) << shift) < width:
            shift += 1
    x = np.int64(-1)
    lane = 0
    while True:
        r = _lane_next(gens, lane)
        lane = (lane + 1) & 3
        limit = npos - 1 - x
        gap = _skip(_ONE_N - ((r >> np.uint64(11)) << np.uint64(1)), lk, limit)
        if gap >= limit:
            break
        x += 1 + np.int64(gap)
        if n == cap:
            return np.int64(-1)
        if shift >= 0:
            j = x >> shift
            ev_shot[n] = x & (width - 1)
        else:
            j = x // width
            ev_shot[n] = x - j * width
        ev_gate[n] = gate[g0 + j]
        if nv == 1:
            v = np.int64(1)
        else:
            mm = (r & _LOW11) * nn
            if (mm & _LOW11) >= rej:
                v = np.int64(mm >> np.uint64(11)) + 1
            else:
                v = _rng_below(aux, nv) + 1
        ev_exp[n, 0] = 0
        ev_exp[n, 1] = 0
        ev_exp[n, 2] = 0
        ev_exp[n, 3] = 0
        ev_exp[n, p0] = v & 1
        if p1 >= 0:
            ev_exp[n, p1] = (v >> 1) & 1
        if p2 >= 0:
            ev_exp[n, p2] = (v >> 2) & 1
        if p3 >= 0:
            ev_exp[n, p3] = (v >> 3) & 1
        n += 1
    return n


@_kernel
def walk_group(gens, gi, d, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf,
               table_exponents, cdf_data, cdf_len, ev_gate, ev_shot, ev_exp, n):
    """
    Appends the events of group gi in a block of `width` shots, from its generators gens (lanes
    0 .. 3, then aux), to the arrays from event n on: event e is noise gate ev_gate[e] on shot
    ev_shot[e] of the block with exponents ev_exp[e, 0:4] = (x1, z1, x2, z2).  Returns the new
    number of events, or -1 when the arrays have no room (walking again from the same
    generators draws the same).
    """
    cap = ev_gate.shape[0]
    g0 = start[gi]
    npos = (start[gi + 1] - g0) * width
    m = mode[gi]
    t = typ[gi]
    c = coords[gi]
    nv = _vector_size(d, c)
    aux = gens[AUX]
    if m == _NOISE_GEOMETRIC and t == SUBGROUP and d == 2:
        return _walk_q2(gens, aux, width, npos, g0, gate, c, nv, lq[gi], ev_gate, ev_shot, ev_exp, n)
    if m == _NOISE_GEOMETRIC:
        lk = lq[gi]
        x = np.int64(-1)
        lane = 0
        while True:
            r = _rng_next(gens[lane])
            lane = (lane + 1) & 3
            limit = npos - 1 - x
            gap = _skip(_ONE_N - ((r >> np.uint64(11)) << np.uint64(1)), lk, limit)
            if gap >= limit:
                break
            x += 1 + np.int64(gap)
            if n == cap:
                return np.int64(-1)
            j = x // width
            ev_gate[n] = gate[g0 + j]
            ev_shot[n] = x - j * width
            if t == SUBGROUP:
                _subgroup_vector(d, c, nv, np.int64(r & _LOW11), aux, ev_exp[n])
            else:
                _table_row(kind[gi], d, aux, toff[gi], tsize[gi], table_cdf, table_exponents, ev_exp[n])
            n += 1
    elif t == DISTRIBUTION:
        off = coff[gi]
        first = cdf_data[off]
        for x in range(npos):
            u = np.float64(_rng_next(aux) >> np.uint64(11)) * _UNIT
            if u < first:
                continue
            lo = 1
            hi = cdf_len - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf_data[off + mid] > u:
                    hi = mid
                else:
                    lo = mid + 1
            if n == cap:
                return np.int64(-1)
            j = x // width
            ev_gate[n] = gate[g0 + j]
            ev_shot[n] = x - j * width
            idx = np.int64(lo)
            ev_exp[n, 3] = idx % d
            idx //= d
            ev_exp[n, 2] = idx % d
            idx //= d
            ev_exp[n, 1] = idx % d
            ev_exp[n, 0] = idx // d
            n += 1
    else:
        for x in range(npos):
            if n == cap:
                return np.int64(-1)
            j = x // width
            ev_gate[n] = gate[g0 + j]
            ev_shot[n] = x - j * width
            if t == SUBGROUP:
                _subgroup_vector(d, c, nv, np.int64(-1), aux, ev_exp[n])
            else:
                _table_row(kind[gi], d, aux, toff[gi], tsize[gi], table_cdf, table_exponents, ev_exp[n])
            n += 1
    return n


@_kernel
def walk_block(words, d, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf,
               table_exponents, cdf_data, cdf_len, visible, gens, ev_gate, ev_shot, ev_exp):
    """
    The noise events of the block whose words are `words`, of `width` shots, the groups' in turn
    (see walk_group), into the arrays; returns their number, or -1 when the arrays have no room.
    Only the groups with visible[group] walk (an empty `visible` walks them all).  gens is the
    caller's (5, 4) uint64 scratch.
    """
    n = np.int64(0)
    for gi in range(mode.shape[0]):
        if visible.shape[0] and not visible[gi]:
            continue
        for i in range(PER_GROUP):
            generator(words, PER_GROUP * gi + i + 1, gens[i])
        n = walk_group(gens, gi, d, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff,
                       table_cdf, table_exponents, cdf_data, cdf_len, ev_gate, ev_shot, ev_exp, n)
        if n < 0:
            return np.int64(-1)
    return n


@_kernel
def bucket_events(n, ev_gate, num_gates, gate_start, order):
    """
    Counting sort of the events 0 .. n - 1 by gate, stable: the events of gate k are
    order[gate_start[k]:gate_start[k + 1]] (gate_start has num_gates + 1 entries).
    """
    for k in range(num_gates + 1):
        gate_start[k] = 0
    for e in range(n):
        gate_start[ev_gate[e] + 1] += 1
    for k in range(num_gates):
        gate_start[k + 1] += gate_start[k]
    for e in range(n):
        k = ev_gate[e]
        order[gate_start[k]] = e
        gate_start[k] += 1
    for k in range(num_gates, 0, -1):
        gate_start[k] = gate_start[k - 1]
    gate_start[0] = 0


# --------------------------------------------------------------------------
# The int64 frame kernel on the chain stream


@_kernel
def frame_ops(op, qa, qb, pa, pb, zf, d, x, z, z_live0, block, records, first, last, shots, seed, start, gate,
              mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf, table_exponents, cdf_data, cdf_len,
              num_gates, cap):
    """
    sdim.program._frame_ops(..., lazy=True) on the chain stream: applies the frame ops to the
    shots first .. last - 1 of `shots`, in blocks of `block` from first (a multiple of block),
    with x and z scratch rows of one block, and writes the records of shot s to
    records[row, s - first].  cap is the first size of the event arrays, which grow as needed.
    """
    words = np.empty(4, dtype=np.uint64)
    fill = np.empty(4, dtype=np.uint64)
    gens = np.empty((PER_GROUP, 4), dtype=np.uint64)
    cap = max(cap, 16)
    ev_gate = np.empty(cap, dtype=np.int64)
    ev_shot = np.empty(cap, dtype=np.int64)
    ev_exp = np.empty((cap, 4), dtype=np.int64)
    order = np.empty(cap, dtype=np.int64)
    gate_start = np.empty(num_gates + 1, dtype=np.int64)
    col0 = np.int64(first)
    while col0 < last:
        width = min(block, shots - col0)
        block_words(seed, col0 // block, words)
        generator(words, 0, fill)
        while True:
            n = walk_block(words, d, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf,
                           table_exponents, cdf_data, cdf_len, _ALL_GROUPS, gens, ev_gate, ev_shot, ev_exp)
            if n >= 0:
                break
            cap *= 2
            ev_gate = np.empty(cap, dtype=np.int64)
            ev_shot = np.empty(cap, dtype=np.int64)
            ev_exp = np.empty((cap, 4), dtype=np.int64)
            order = np.empty(cap, dtype=np.int64)
        bucket_events(n, ev_gate, num_gates, gate_start, order)
        x[:, :] = 0
        for q in range(z_live0.shape[0]):
            if z_live0[q]:
                _rng_fill_below(fill, d, z[q], width)
        for i in range(op.shape[0]):
            g = op[i]
            a = qa[i]
            f = zf[i]
            if g == 9:  # CNOT
                b = qb[i]
                _add_mod(x[b], x[a], d, width)
                if f & _Z_A:
                    _sub_mod(z[a], z[b], d, width)
            elif g == 17 or g == 18:  # noise
                k = pa[i]
                b = qb[i]
                for at in range(gate_start[k], gate_start[k + 1]):
                    e = order[at]
                    s = ev_shot[e]
                    if ev_exp[e, 0] != 0:
                        _add_one(x[a], s, ev_exp[e, 0], d)
                    if (f & _Z_A) and ev_exp[e, 1] != 0:
                        _add_one(z[a], s, ev_exp[e, 1], d)
                    if ev_exp[e, 2] != 0:
                        _add_one(x[b], s, ev_exp[e, 2], d)
                    if (f & _Z_B) and ev_exp[e, 3] != 0:
                        _add_one(z[b], s, ev_exp[e, 3], d)
            elif g == 15:  # M_X: the outcome is the Z part, which stays; the X part becomes random
                zr = z[a]
                rec = records[pa[i]]
                for s in range(width):
                    rec[col0 - first + s] = zr[s]
                _rng_fill_below(fill, d, x[a], width)
            elif g == 14 or g == 16:  # M, RESET
                xr = x[a]
                rec = records[pa[i]]
                for s in range(width):
                    rec[col0 - first + s] = xr[s]
                if g == 16:
                    for s in range(width):
                        xr[s] = 0
                if f & _Z_A:
                    _rng_fill_below(fill, d, z[a], width)
            elif g == 5:  # H
                xr = x[a]
                zr = z[a]
                if f & _Z_A:
                    for s in range(width):
                        t = xr[s]
                        v = zr[s]
                        xr[s] = d - v if v != 0 else 0
                        zr[s] = t
                else:
                    for s in range(width):
                        v = zr[s]
                        xr[s] = d - v if v != 0 else 0
            elif g == 6:  # H inverse
                xr = x[a]
                zr = z[a]
                if f & _Z_A:
                    for s in range(width):
                        t = xr[s]
                        xr[s] = zr[s]
                        zr[s] = d - t if t != 0 else 0
                else:
                    for s in range(width):
                        xr[s] = zr[s]
            elif g == 7:  # P
                if f & _Z_A:
                    _add_mod(z[a], x[a], d, width)
            elif g == 8:  # P inverse
                if f & _Z_A:
                    _sub_mod(z[a], x[a], d, width)
            elif g == 10:  # CNOT inverse
                b = qb[i]
                _sub_mod(x[b], x[a], d, width)
                if f & _Z_A:
                    _add_mod(z[a], z[b], d, width)
            elif g == 11:  # CZ
                b = qb[i]
                if f & _Z_B:
                    _add_mod(z[b], x[a], d, width)
                if f & _Z_A:
                    _add_mod(z[a], x[b], d, width)
            elif g == 12:  # CZ inverse
                b = qb[i]
                if f & _Z_B:
                    _sub_mod(z[b], x[a], d, width)
                if f & _Z_A:
                    _sub_mod(z[a], x[b], d, width)
            elif g == 13:  # SWAP
                b = qb[i]
                if a != b:
                    xa = x[a]
                    xb = x[b]
                    za = z[a]
                    zb = z[b]
                    for s in range(width):
                        t = xa[s]
                        xa[s] = xb[s]
                        xb[s] = t
                        t = za[s]
                        za[s] = zb[s]
                        zb[s] = t
            elif g == 22:  # MUL: X -> X^a, Z -> Z^(a^-1)
                ma = pa[i]
                xr = x[a]
                for s in range(width):
                    xr[s] = xr[s] * ma % d
                if f & _Z_A:
                    mi = pb[i]
                    zr = z[a]
                    for s in range(width):
                        zr[s] = zr[s] * mi % d
        col0 += width


# _SPREAD[b]: the 8 bits of b as 8 bytes of 0 and 1, little-endian.
_SPREAD = np.array([sum(((b >> i) & 1) << (8 * i) for i in range(8)) for b in range(256)], dtype=np.uint64)


@_kernel
def event_run(first, last, block, shots, seed, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff,
              table_cdf, table_exponents, cdf_data, cdf_len, visible, comp_off, comp_cols, n_det, n_obs, det_flip,
              obs_flip, det_out, det64, obs_out, obs64, packed, spread, cap):
    """
    The detectors and observables of the shots first .. last - 1 of `shots` at q = 2 into rows
    0 .. last - first - 1 of det_out and obs_out (bit-packed rows when packed): every event of the
    visible groups (walk_block) toggles, in a block's bit rows, the columns of its odd exponents'
    components, the EventModel's lists comp_cols[comp_off[4 k + c]:comp_off[4 k + c + 1]] of gate
    k's component c, and the rows are then written XOR the constants' bit rows det_flip and
    obs_flip (see _write_row; det64 and obs64 are uint64 views of uint8 outputs, or have no rows).
    """
    words = np.empty(4, dtype=np.uint64)
    gens = np.empty((PER_GROUP, 4), dtype=np.uint64)
    cap = max(cap, 16)
    ev_gate = np.empty(cap, dtype=np.int64)
    ev_shot = np.empty(cap, dtype=np.int64)
    ev_exp = np.empty((cap, 4), dtype=np.int64)
    det_bits = np.zeros((block, det_flip.shape[0]), dtype=np.uint8)
    obs_bits = np.zeros((block, obs_flip.shape[0]), dtype=np.uint8)
    tmp64 = np.zeros(max(det_flip.shape[0], obs_flip.shape[0]), dtype=np.uint64)
    tmp8 = tmp64.view(np.uint8)
    col0 = np.int64(first)
    while col0 < last:
        width = min(block, shots - col0)
        block_words(seed, col0 // block, words)
        while True:
            n = walk_block(words, 2, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf,
                           table_exponents, cdf_data, cdf_len, visible, gens, ev_gate, ev_shot, ev_exp)
            if n >= 0:
                break
            cap *= 2
            ev_gate = np.empty(cap, dtype=np.int64)
            ev_shot = np.empty(cap, dtype=np.int64)
            ev_exp = np.empty((cap, 4), dtype=np.int64)
        for e in range(n):
            k = ev_gate[e]
            s = ev_shot[e]
            for c in range(4):
                if ev_exp[e, c] & 1:
                    for t in range(comp_off[4 * k + c], comp_off[4 * k + c + 1]):
                        col = comp_cols[t]
                        if col < n_det:
                            det_bits[s, col >> 3] ^= np.uint8(1 << (col & 7))
                        else:
                            col -= n_det
                            obs_bits[s, col >> 3] ^= np.uint8(1 << (col & 7))
        r0 = col0 - first
        nbd = det_flip.shape[0]
        nbo = obs_flip.shape[0]
        for s in range(width):
            r = r0 + s
            if packed:
                for b in range(nbd):
                    det_out[r, b] = det_bits[s, b] ^ det_flip[b]
                    det_bits[s, b] = 0
                for b in range(nbo):
                    obs_out[r, b] = obs_bits[s, b] ^ obs_flip[b]
                    obs_bits[s, b] = 0
                continue
            if det64.shape[0]:
                for b in range(nbd):
                    det64[r, b] = spread[det_bits[s, b] ^ det_flip[b]]
                    det_bits[s, b] = 0
            else:
                for b in range(nbd):
                    tmp64[b] = spread[det_bits[s, b] ^ det_flip[b]]
                    det_bits[s, b] = 0
                for c in range(n_det):
                    det_out[r, c] = tmp8[c]
            for b in range(nbo):
                tmp64[b] = spread[obs_bits[s, b] ^ obs_flip[b]]
                obs_bits[s, b] = 0
            for c in range(n_obs):
                obs_out[r, c] = tmp8[c]
        col0 += width


# --------------------------------------------------------------------------
# The packed frame kernels on the chain stream (sdim.frame_packed's apply pass, this stream's draws)


@_kernel
def packed_run(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, draw_fill, draw_arg, q, block, super_block,
               cap, xl, xh, zl, zh, fill_lo, fill_hi, events, order, starts, rec_lo, rec_hi, first, last, shots, seed,
               start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf, table_exponents, cdf_data,
               cdf_len, ev_cap):
    """
    sdim.frame_packed._packed_run on the chain stream: the shots first .. last - 1 of `shots` in
    super-blocks of at most `super_block` shots, each a draw pass (for every block, the fills of
    the draw list's fill entries in order from the block's fill stream, then the noise events of
    walk_block) and then sdim.frame_packed's apply pass.  A super-block ends before the block
    that would take its events past cap; a block whose events pass cap alone grows the buffers.
    """
    n_ops = op.shape[0]
    words = np.empty(4, dtype=np.uint64)
    fill = np.empty(4, dtype=np.uint64)
    gens = np.empty((PER_GROUP, 4), dtype=np.uint64)
    buf = np.empty(64, dtype=np.uint64)
    ev_cap = max(ev_cap, 16)
    ev_gate = np.empty(ev_cap, dtype=np.int64)
    ev_shot = np.empty(ev_cap, dtype=np.int64)
    ev_exp = np.empty((ev_cap, 4), dtype=np.int64)
    col0 = np.int64(first)
    while col0 < last:
        end = min(col0 + super_block, last)
        n = np.int64(0)
        b0 = col0
        while b0 < end:
            width = min(block, shots - b0)
            woff = (b0 - col0) >> 6
            block_words(seed, b0 // block, words)
            generator(words, 0, fill)
            for e in range(draw_fill.shape[0]):
                if draw_fill[e]:
                    slot = draw_arg[e]
                    if q == 3:
                        frame_packed._fill_planes(fill, q, fill_lo[slot], fill_hi[slot], woff, width, buf)
                    else:
                        frame_packed._fill_planes(fill, q, fill_lo[slot], fill_lo[slot], woff, width, buf)
            while True:
                m = walk_block(words, q, width, start, gate, mode, typ, coords, kind, lq, toff, tsize, coff, table_cdf,
                               table_exponents, cdf_data, cdf_len, _ALL_GROUPS, gens, ev_gate, ev_shot, ev_exp)
                if m >= 0:
                    break
                ev_cap *= 2
                ev_gate = np.empty(ev_cap, dtype=np.int64)
                ev_shot = np.empty(ev_cap, dtype=np.int64)
                ev_exp = np.empty((ev_cap, 4), dtype=np.int64)
            if n + m > cap and b0 > col0:
                break
            if n + m > events.shape[0]:
                grown = np.empty(n + m, dtype=np.int64)
                grown[:n] = events[:n]
                events = grown
                order = np.empty(n + m, dtype=np.int64)
            for i in range(m):
                events[n + i] = frame_packed._event(ev_gate[i], b0 - col0 + ev_shot[i], ev_exp[i, 0],
                                                    ev_exp[i, 1], ev_exp[i, 2], ev_exp[i, 3])
            n += m
            b0 += width
        frame_packed._packed_apply(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, q, xl, xh, zl, zh,
                                   fill_lo, fill_hi, events, order, starts, n, rec_lo, rec_hi,
                                   (b0 - col0 + 63) >> 6, (col0 - first) >> 6, 0, n_ops)
        col0 = b0
