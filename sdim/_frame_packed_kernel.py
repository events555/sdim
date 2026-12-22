"""Draw and apply passes for packed frames when the native runner cannot handle the call."""

import numpy as np

from ._lazy_jit import _kernel
from .frame_packed import _add3, _add_lane3, _digits, _draw_pauli, _event, _fill_planes
from .program import (_NOISE_GEOMETRIC, _NOISE_NEVER, _NOISE_PER_SHOT, _Z_A, _Z_B,
                      _rng_double, _rng_next_hit)


# --------------------------------------------------------------------------
# The frame kernel: a draw pass and an apply pass per super-block


@_kernel
def _packed_draw(draw_fill, draw_arg, q, block, col0, end, e_start, cap, shots, kinds, modes, log_q, next_hit,
                 cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf, table_exponents, rng, fill_lo,
                 fill_hi, events):
    """
    Draws the random numbers of the shots col0 .. end - 1 in blocks of `block`, in the order of
    `_frame_ops(..., lazy=True)`, from draw entry e_start of the first block, and returns
    (number of events, stop, e_next).

    For each block, the entries e of the draw list run in op order: a fill (draw_fill[e]) of
    slot draw_arg[e] writes the block's words of fill_lo[slot] (and fill_hi at q = 3), and a noise
    gate k = draw_arg[e] appends an event (see _event) on shot - col0 to events for each shot
    of the block where it fires.  The numbers drawn do not depend on the frame, only on the op order
    and the block size, so the apply pass can then run all the blocks together.

    The events stay below cap plus one entry's events, at most `block`, so events needs cap + block
    entries.  Once an entry leaves cap or more events:
    - in a later block of the call, that block is undone: the generator goes back to its state at
      the start of the block, each geometric gate's next hit goes back to its first event in the
      block, and its events are dropped.  The call returns (n, start of that block, 0), and the
      block is drawn again, from the same state, by the next call.
    - in the first block, the call returns (n, col0, e + 1): the block is drawn up to entry e.
      Within one block the draws run in op order, so the caller applies the ops up to the next
      entry's op and calls again from e_start = e + 1.
    A call from e_start > 0 draws the rest of its first block only.  A call that stops on neither
    returns (n, last shot drawn + 1, 0).
    """
    n = np.int64(0)
    three = q == 3
    buf = np.empty(64, dtype=np.uint64)
    saved = np.empty(4, dtype=np.uint64)
    b0 = np.int64(col0)
    e0 = e_start
    while b0 < end:
        width = min(block, end - b0)
        bend = b0 + width
        woff = (b0 - col0) >> 6
        n_block = n
        for j in range(4):
            saved[j] = rng[j]
        for e in range(e0, draw_fill.shape[0]):
            k = draw_arg[e]
            if draw_fill[e]:
                if three:
                    _fill_planes(rng, q, fill_lo[k], fill_hi[k], woff, width, buf)
                else:
                    _fill_planes(rng, q, fill_lo[k], fill_lo[k], woff, width, buf)
                continue
            mode = modes[k]
            if mode == _NOISE_GEOMETRIC:
                if next_hit[k] >= bend:
                    continue
            elif mode == _NOISE_NEVER:
                continue
            if mode == _NOISE_PER_SHOT:
                off = cdf_offset[k]
                first = cdf_data[off]
                for s in range(width):
                    u = _rng_double(rng)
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
                    x1, z1, x2, z2 = _digits(lo, q)
                    events[n] = _event(k, b0 - col0 + s, x1, z1, x2, z2)
                    n += 1
            else:
                geometric = mode == _NOISE_GEOMETRIC
                h = next_hit[k] if geometric else b0
                lq = log_q[k]
                table_start = table_offset[k]
                table_len = table_size[k]
                while h < bend:
                    x1, z1, x2, z2 = _draw_pauli(kinds[k], q, rng, table_start, table_len, table_cdf,
                                                 table_exponents)
                    events[n] = _event(k, h - col0, x1, z1, x2, z2)
                    n += 1
                    if geometric:
                        h = _rng_next_hit(rng, lq, h, shots)
                    else:
                        h += 1
                if geometric:
                    next_hit[k] = h
            if n >= cap:
                if b0 > col0:
                    for j in range(4):
                        rng[j] = saved[j]
                    # Backwards, so each geometric gate ends at its first event of the block.
                    for i in range(n - 1, n_block - 1, -1):
                        kk = events[i] >> 24
                        if modes[kk] == _NOISE_GEOMETRIC:
                            next_hit[kk] = col0 + ((events[i] >> 8) & 0xFFFF)
                    return n_block, b0, 0
                if e + 1 < draw_fill.shape[0]:
                    return n, col0, e + 1
        b0 = bend
        if e_start > 0 or n >= cap:
            break
        e0 = 0
    return n, b0, 0


@_kernel(inline="always")
def _event_toggle(e, a, b, f, xl, zl):
    """Applies the event e (see _event) at q = 2, skipping Z parts that are not live."""
    s = (e >> 8) & 0xFFFF
    w = s >> 6
    sh = np.uint64(s & 63)
    # Branch-free: at p near 1/2 the exponents are coin flips, which a branch would mispredict.
    za = np.uint64(1) if f & _Z_A else np.uint64(0)
    xl[a, w] ^= np.uint64(e & 1) << sh
    zl[a, w] ^= (np.uint64((e >> 2) & 1) & za) << sh
    if e & 0xF0:
        zb = np.uint64(1) if f & _Z_B else np.uint64(0)
        xl[b, w] ^= np.uint64((e >> 4) & 1) << sh
        zl[b, w] ^= (np.uint64((e >> 6) & 1) & zb) << sh


@_kernel
def _xor_into(dst, src, nw):
    for w in range(nw):
        dst[w] ^= src[w]


@_kernel
def _copy_into(dst, src, nw):
    for w in range(nw):
        dst[w] = src[w]


@_kernel
def _swap_rows(a, b, nw):
    for w in range(nw):
        t = a[w]
        a[w] = b[w]
        b[w] = t


@_kernel
def _packed_apply2(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, nw, xl, zl, fill_lo, events, n_events,
                   rec_lo, r0, i_lo, i_hi):
    """
    The apply pass at q = 2: runs the ops i_lo .. i_hi - 1 on nw words of shots (one bit per shot),
    with the fills and noise events of the draw pass, and writes record r of word w to
    rec_lo[r, r0 + w].  From i_lo = 0 it starts the frame first; otherwise it carries on from where
    the previous call left it.
    """
    if i_lo == 0:
        for qu in range(xl.shape[0]):
            xr = xl[qu]
            for w in range(nw):
                xr[w] = 0
        for j in range(live_qudits.shape[0]):
            _copy_into(zl[live_qudits[j]], fill_lo[live_slots[j]], nw)
    cursor = 0
    for i in range(i_lo, i_hi):
        g = op[i]
        a = qa[i]
        f = zf[i]
        if g == 9 or g == 10:  # CNOT and CNOT_INV: x[b] ^= x[a], z[a] ^= z[b]
            b = qb[i]
            _xor_into(xl[b], xl[a], nw)
            if f & _Z_A:
                _xor_into(zl[a], zl[b], nw)
        elif g == 17 or g == 18:  # noise: the gate's events, in shot order
            k = pa[i]
            if cursor < n_events and (events[cursor] >> 24) == k:
                b = qb[i]
                while cursor < n_events and (events[cursor] >> 24) == k:
                    _event_toggle(events[cursor], a, b, f, xl, zl)
                    cursor += 1
        elif g == 15:  # M_X: records z[a], which stays; x[a] becomes random
            rec = rec_lo[pa[i]]
            za = zl[a]
            for w in range(nw):
                rec[r0 + w] = za[w]
            _copy_into(xl[a], fill_lo[fill_slot[i]], nw)
        elif g == 14 or g == 16:  # M, RESET
            rec = rec_lo[pa[i]]
            xa = xl[a]
            for w in range(nw):
                rec[r0 + w] = xa[w]
            if g == 16:
                for w in range(nw):
                    xa[w] = 0
            if f & _Z_A:
                _copy_into(zl[a], fill_lo[fill_slot[i]], nw)
        elif g == 5 or g == 6:  # H and H_INV: swap x and z (-1 = 1)
            if f & _Z_A:
                _swap_rows(xl[a], zl[a], nw)
            else:
                _copy_into(xl[a], zl[a], nw)
        elif g == 7 or g == 8:  # P and P_INV: z ^= x
            if f & _Z_A:
                _xor_into(zl[a], xl[a], nw)
        elif g == 11 or g == 12:  # CZ and CZ_INV: z[b] ^= x[a], z[a] ^= x[b]
            b = qb[i]
            if f & _Z_B:
                _xor_into(zl[b], xl[a], nw)
            if f & _Z_A:
                _xor_into(zl[a], xl[b], nw)
        elif g == 13:  # SWAP
            b = qb[i]
            if a != b:
                _swap_rows(xl[a], xl[b], nw)
                _swap_rows(zl[a], zl[b], nw)
        # MUL by 1, the only unit mod 2, changes nothing.


@_kernel(inline="always")
def _event_add3(e, a, b, f, xl, xh, zl, zh):
    """Applies the event e (see _event) at q = 3, skipping Z parts that are not live."""
    s = (e >> 8) & 0xFFFF
    w = s >> 6
    bit = s & 63
    _add_lane3(xl, xh, a, w, bit, e & 3)
    if f & _Z_A:
        _add_lane3(zl, zh, a, w, bit, (e >> 2) & 3)
    if e & 0xF0:
        _add_lane3(xl, xh, b, w, bit, (e >> 4) & 3)
        if f & _Z_B:
            _add_lane3(zl, zh, b, w, bit, (e >> 6) & 3)


@_kernel
def _packed_apply3(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, nw, xl, xh, zl, zh, fill_lo, fill_hi,
                   events, n_events, rec_lo, rec_hi, r0, i_lo, i_hi):
    """
    The apply pass at q = 3: runs the ops i_lo .. i_hi - 1 on nw bit-sliced words of shots, with
    the fills and noise events of the draw pass, as _packed_apply2 does.  Negation swaps the two
    planes; adds use _add3.
    """
    if i_lo == 0:
        for qu in range(xl.shape[0]):
            for w in range(nw):
                xl[qu, w] = 0
                xh[qu, w] = 0
        for j in range(live_qudits.shape[0]):
            qu = live_qudits[j]
            slot = live_slots[j]
            for w in range(nw):
                zl[qu, w] = fill_lo[slot, w]
                zh[qu, w] = fill_hi[slot, w]
    cursor = 0
    for i in range(i_lo, i_hi):
        g = op[i]
        a = qa[i]
        f = zf[i]
        if g == 9 or g == 10:  # CNOT: x[b] += x[a], z[a] -= z[b]; CNOT_INV: x[b] -= x[a], z[a] += z[b]
            b = qb[i]
            inv = g == 10
            for w in range(nw):
                c0 = xl[a, w]
                c1 = xh[a, w]
                if inv:
                    c0, c1 = c1, c0
                xl[b, w], xh[b, w] = _add3(xl[b, w], xh[b, w], c0, c1)
            if f & _Z_A:
                for w in range(nw):
                    c0 = zh[b, w]
                    c1 = zl[b, w]
                    if inv:
                        c0, c1 = c1, c0
                    zl[a, w], zh[a, w] = _add3(zl[a, w], zh[a, w], c0, c1)
        elif g == 17 or g == 18:
            k = pa[i]
            b = qb[i]
            while cursor < n_events and (events[cursor] >> 24) == k:
                _event_add3(events[cursor], a, b, f, xl, xh, zl, zh)
                cursor += 1
        elif g == 15:  # M_X
            r = pa[i]
            slot = fill_slot[i]
            for w in range(nw):
                rec_lo[r, r0 + w] = zl[a, w]
                rec_hi[r, r0 + w] = zh[a, w]
                xl[a, w] = fill_lo[slot, w]
                xh[a, w] = fill_hi[slot, w]
        elif g == 14 or g == 16:  # M, RESET
            r = pa[i]
            for w in range(nw):
                rec_lo[r, r0 + w] = xl[a, w]
                rec_hi[r, r0 + w] = xh[a, w]
            if g == 16:
                for w in range(nw):
                    xl[a, w] = 0
                    xh[a, w] = 0
            if f & _Z_A:
                slot = fill_slot[i]
                for w in range(nw):
                    zl[a, w] = fill_lo[slot, w]
                    zh[a, w] = fill_hi[slot, w]
        elif g == 5:  # H: x = -z, z = x
            if f & _Z_A:
                for w in range(nw):
                    t0 = xl[a, w]
                    t1 = xh[a, w]
                    xl[a, w] = zh[a, w]
                    xh[a, w] = zl[a, w]
                    zl[a, w] = t0
                    zh[a, w] = t1
            else:
                for w in range(nw):
                    xl[a, w] = zh[a, w]
                    xh[a, w] = zl[a, w]
        elif g == 6:  # H_INV: x = z, z = -x
            if f & _Z_A:
                for w in range(nw):
                    t0 = xl[a, w]
                    t1 = xh[a, w]
                    xl[a, w] = zl[a, w]
                    xh[a, w] = zh[a, w]
                    zl[a, w] = t1
                    zh[a, w] = t0
            else:
                for w in range(nw):
                    xl[a, w] = zl[a, w]
                    xh[a, w] = zh[a, w]
        elif g == 7 or g == 8:  # P: z += x; P_INV: z -= x
            if f & _Z_A:
                inv = g == 8
                for w in range(nw):
                    c0 = xl[a, w]
                    c1 = xh[a, w]
                    if inv:
                        c0, c1 = c1, c0
                    zl[a, w], zh[a, w] = _add3(zl[a, w], zh[a, w], c0, c1)
        elif g == 11 or g == 12:  # CZ: z[b] += x[a], z[a] += x[b]; CZ_INV subtracts
            b = qb[i]
            inv = g == 12
            if f & _Z_B:
                for w in range(nw):
                    c0 = xl[a, w]
                    c1 = xh[a, w]
                    if inv:
                        c0, c1 = c1, c0
                    zl[b, w], zh[b, w] = _add3(zl[b, w], zh[b, w], c0, c1)
            if f & _Z_A:
                for w in range(nw):
                    c0 = xl[b, w]
                    c1 = xh[b, w]
                    if inv:
                        c0, c1 = c1, c0
                    zl[a, w], zh[a, w] = _add3(zl[a, w], zh[a, w], c0, c1)
        elif g == 13:  # SWAP
            b = qb[i]
            if a != b:
                for w in range(nw):
                    t = xl[a, w]
                    xl[a, w] = xl[b, w]
                    xl[b, w] = t
                    t = xh[a, w]
                    xh[a, w] = xh[b, w]
                    xh[b, w] = t
                    t = zl[a, w]
                    zl[a, w] = zl[b, w]
                    zl[b, w] = t
                    t = zh[a, w]
                    zh[a, w] = zh[b, w]
                    zh[b, w] = t
        elif g == 22:  # MUL by 2 = -1 negates X and Z (2^-1 = 2); MUL by 1 changes nothing
            if pa[i] == 2:
                for w in range(nw):
                    t = xl[a, w]
                    xl[a, w] = xh[a, w]
                    xh[a, w] = t
                if f & _Z_A:
                    for w in range(nw):
                        t = zl[a, w]
                        zl[a, w] = zh[a, w]
                        zh[a, w] = t


@_kernel
def _packed_apply(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, q, xl, xh, zl, zh, fill_lo, fill_hi, events,
                  order, starts, n, rec_lo, rec_hi, nw, r0, i0, i1):
    """
    The apply pass of a draw pass's n events (see _packed_run): the ops i0 .. i1 - 1 on nw words
    of shots, with records from word r0 of rec_lo (and rec_hi).
    """
    # The apply pass visits the noise gates in op order, so it takes the events sorted by gate,
    # and within a gate in shot order (the order they were drawn in): a counting sort.
    starts[:] = 0
    for e in range(n):
        starts[(events[e] >> 24) + 1] += 1
    for k in range(1, starts.shape[0]):
        starts[k] += starts[k - 1]
    for e in range(n):
        k = events[e] >> 24
        order[starts[k]] = events[e]
        starts[k] += 1
    if i1 > i0:
        if q == 2:
            _packed_apply2(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, nw, xl, zl, fill_lo, order,
                           n, rec_lo, r0, i0, i1)
        else:
            _packed_apply3(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, nw, xl, xh, zl, zh, fill_lo,
                           fill_hi, order, n, rec_lo, rec_hi, r0, i0, i1)


@_kernel
def _packed_run(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, draw_fill, draw_arg, draw_op, q, block,
                super_block, cap, xl, xh, zl, zh, fill_lo, fill_hi, events, order, starts, rec_lo, rec_hi, first,
                last, shots, kinds, modes, log_q, next_hit, cdf_offset, cdf_data, cdf_len, table_offset, table_size,
                table_cdf, table_exponents, rng):
    """
    Runs the shots first .. last - 1 of the call's `shots` in super-blocks of at most `super_block`
    shots (a multiple of `block`): the draw pass, then the apply pass, of each.  first must be a
    multiple of block.  events and order (the events sorted) are buffers of cap + block entries;
    starts has one entry per noise gate plus one; draw_op[e] is the op of draw entry e (0 for the
    fills of the live initial Z rows).

    A super-block ends early at the block where its events reach cap (see _packed_draw), and a
    block that reaches cap alone is run in pieces of ops: the draws up to an entry, then the ops
    before that entry's op, and so on.  So the events never take more than cap + block entries,
    whatever the noise, and the random numbers are drawn in the same order.
    """
    n_ops = op.shape[0]
    n_entries = draw_fill.shape[0]
    col0 = np.int64(first)
    e0 = 0
    i0 = 0
    while col0 < last:
        end = min(col0 + super_block, last)
        n, stop, e_next = _packed_draw(draw_fill, draw_arg, q, block, col0, end, e0, cap, shots, kinds, modes,
                                       log_q, next_hit, cdf_offset, cdf_data, cdf_len, table_offset, table_size,
                                       table_cdf, table_exponents, rng, fill_lo, fill_hi, events)
        if e_next > 0:
            # The block col0 .. col0 + block - 1 is drawn up to entry e_next: run the ops before its op.
            stop = min(col0 + block, last)
            i1 = draw_op[e_next] if e_next < n_entries else n_ops
        else:
            i1 = n_ops
        _packed_apply(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, q, xl, xh, zl, zh, fill_lo, fill_hi,
                      events, order, starts, n, rec_lo, rec_hi, (stop - col0 + 63) >> 6, (col0 - first) >> 6, i0, i1)
        if e_next > 0:
            e0 = e_next
            i0 = i1
        else:
            col0 = stop
            e0 = 0
            i0 = 0
