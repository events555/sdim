"""Numba passes for the binary event sampler in sdim.frame_events."""

import numpy as np

from ._geometric import _skip_unit
from ._lazy_jit import _kernel
from .frame_events import (
    _CNOT, _CNOT_INV, _CZ, _CZ_INV, _G_ENDS, _G_KIND, _G_LOGQ, _G_NEXT, _G_START, _H, _H_INV,
    _INLINE, _INLINE_FLAG, _LOW32, _M, _MAX_ENDS, _M_X, _NOISE1, _NOISE2, _ONE, _P, _P_INV, _RESET, _SWAP,
)
from .frame_packed import _digits, _pack_rows, _spread, _spread_bytes
from .program import (
    _MASK32, _NOISE_GEOMETRIC, _NOISE_N1_D, _NOISE_N1_F, _NOISE_N1_P, _NOISE_NEVER,
    _NOISE_PAULI_CLASS, _NOISE_PAULI_TABLE, _NOISE_PER_SHOT, _TWO32, _Z_A, _Z_B,
)


@_kernel
def _poly_mulmod(a, b, p, out):
    """out = a * b mod P over GF(2), polynomials of degree below 256 as four uint64 words."""
    r0 = np.uint64(0)
    r1 = np.uint64(0)
    r2 = np.uint64(0)
    r3 = np.uint64(0)
    a0 = a[0]
    a1 = a[1]
    a2 = a[2]
    a3 = a[3]
    for w in range(4):
        word = b[w]
        for i in range(64):
            if (word >> np.uint64(i)) & _ONE:
                r0 ^= a0
                r1 ^= a1
                r2 ^= a2
                r3 ^= a3
            # a = a * x mod P
            top = a3 >> np.uint64(63)
            a3 = (a3 << _ONE) | (a2 >> np.uint64(63))
            a2 = (a2 << _ONE) | (a1 >> np.uint64(63))
            a1 = (a1 << _ONE) | (a0 >> np.uint64(63))
            a0 = a0 << _ONE
            if top:
                a0 ^= p[0]
                a1 ^= p[1]
                a2 ^= p[2]
                a3 ^= p[3]
    out[0] = r0
    out[1] = r1
    out[2] = r2
    out[3] = r3


@_kernel
def _poly_powers(steps, p, out, base, acc, tmp):
    """
    out[i] = x**steps[i] mod P for each i, by squaring and multiplying.  base, acc and tmp are the
    caller's scratch of four words: a kernel that makes arrays imports numba's array support when
    it is loaded from numba's cache, which costs more than the jumps of a first call.
    """
    for i in range(steps.shape[0]):
        n = steps[i]
        for w in range(4):
            base[w] = np.uint64(0)
            acc[w] = np.uint64(0)
        base[0] = np.uint64(2)  # x
        acc[0] = _ONE
        while n > 0:
            if n & 1:
                _poly_mulmod(acc, base, p, tmp)
                for w in range(4):
                    acc[w] = tmp[w]
            n >>= 1
            if n:
                _poly_mulmod(base, base, p, tmp)
                for w in range(4):
                    base[w] = tmp[w]
        for w in range(4):
            out[i, w] = acc[w]


@_kernel(inline="always")
def _jump(rng, poly):
    """Steps the xoshiro256** state rng as n steps would, for poly = x**n mod P: c(T) s."""
    s0 = rng[0]
    s1 = rng[1]
    s2 = rng[2]
    s3 = rng[3]
    j0 = np.uint64(0)
    j1 = np.uint64(0)
    j2 = np.uint64(0)
    j3 = np.uint64(0)
    for w in range(4):
        word = poly[w]
        for i in range(64):
            mask = np.uint64(0) - ((word >> np.uint64(i)) & _ONE)
            j0 ^= s0 & mask
            j1 ^= s1 & mask
            j2 ^= s2 & mask
            j3 ^= s3 & mask
            t = s1 << np.uint64(17)
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    rng[0] = j0
    rng[1] = j1
    rng[2] = j2
    rng[3] = j3


# --------------------------------------------------------------------------
# The analysis: the transpose of _packed_apply2, backwards, one bit per column


@_kernel(inline="always")
def _trim(rows, lo, hi, i):
    """Narrows [lo[i], hi[i]) to the nonzero words of row i (both 0 when it has none), so that rows
    whose bits cancelled are not scanned and XORed over their old span."""
    a = lo[i]
    b = hi[i]
    while a < b and rows[i, a] == 0:
        a += 1
    while b > a and rows[i, b - 1] == 0:
        b -= 1
    if a >= b:
        a = 0
        b = 0
    lo[i] = a
    hi[i] = b


@_kernel(inline="always")
def _xor_row(dst, dlo, dhi, src, slo, shi, i, j):
    """Row i of dst ^= row j of src, with the word ranges [lo, hi) of the rows kept tight."""
    lo = slo[j]
    hi = shi[j]
    if lo >= hi:
        return
    for w in range(lo, hi):
        dst[i, w] ^= src[j, w]
    if dlo[i] >= dhi[i]:
        dlo[i] = lo
        dhi[i] = hi
    else:
        dlo[i] = min(dlo[i], lo)
        dhi[i] = max(dhi[i], hi)
    _trim(dst, dlo, dhi, i)


@_kernel(inline="always")
def _clear_row(rows, lo, hi, i):
    for w in range(lo[i], hi[i]):
        rows[i, w] = 0
    lo[i] = 0
    hi[i] = 0


@_kernel(inline="always")
def _row_nonzero(rows, lo, hi, i):
    for w in range(lo[i], hi[i]):
        if rows[i, w]:
            return True
    return False


@_kernel(inline="always")
def _swap_row(a, alo, ahi, i, b, blo, bhi, j):
    """Swaps row i of a with row j of b (a and b may be the same array, i != j or a is not b)."""
    lo = min(alo[i], blo[j]) if alo[i] < ahi[i] and blo[j] < bhi[j] else (alo[i] if alo[i] < ahi[i] else blo[j])
    hi = max(ahi[i], bhi[j])
    if hi > lo:
        for w in range(lo, hi):
            t = a[i, w]
            a[i, w] = b[j, w]
            b[j, w] = t
    t0 = alo[i]
    t1 = ahi[i]
    alo[i] = blo[j]
    ahi[i] = bhi[j]
    blo[j] = t0
    bhi[j] = t1


@_kernel(inline="always")
def _xor_cols(rows, lo, hi, i, cols, start, stop):
    """Toggles the bits of the columns cols[start:stop] in row i."""
    for e in range(start, stop):
        c = cols[e]
        w = c >> 6
        rows[i, w] ^= _ONE << np.uint64(c & 63)
        if lo[i] >= hi[i]:
            lo[i] = w
            hi[i] = w + 1
        else:
            lo[i] = min(lo[i], w)
            hi[i] = max(hi[i], w + 1)
    _trim(rows, lo, hi, i)


@_kernel
def _append_bits(rows, lo, hi, i, out, n):
    """Writes the columns of the set bits of row i to out from n on; returns the new n, or -1 when out
    has no room for them."""
    for w in range(lo[i], hi[i]):
        word = rows[i, w]
        while word:
            bit = word & (np.uint64(0) - word)
            c = np.int64(w) * 64 + np.int64(_ctz(bit))
            if n == out.shape[0]:
                return -1
            out[n] = np.int32(c)
            n += 1
            word ^= bit
    return n


@_kernel(inline="always")
def _ctz(bit):
    """The index of the single set bit of bit."""
    n = 0
    if bit & np.uint64(0xFFFFFFFF00000000):
        n += 32
    if bit & np.uint64(0xFFFF0000FFFF0000):
        n += 16
    if bit & np.uint64(0xFF00FF00FF00FF00):
        n += 8
    if bit & np.uint64(0xF0F0F0F0F0F0F0F0):
        n += 4
    if bit & np.uint64(0xCCCCCCCCCCCCCCCC):
        n += 2
    if bit & np.uint64(0xAAAAAAAAAAAAAAAA):
        n += 1
    return n


@_kernel
def _analyze_numba(op, qa, qb, pa, zf, n_qudits, num_records, rec_off, rec_cols, num_gates, sx, sz,
                   xlo, xhi, zlo, zhi, comp_start, comp_end, cols, written, seen):
    """
    Runs the transpose of _packed_apply2 backwards over the ops (see the module docstring) and
    returns the number n of entries of cols it wrote, -1 when a fill or an initial Z row reaches a
    column (or a record that a column reads is never written), or -2 when cols has no room.  On
    success the columns of component 4 k + j of noise gate k are cols[comp_start[4 k + j]:
    comp_end[4 k + j]], for j = 0, 1, 2, 3 the X and Z parts of its first qudit and of its second.
    rec_off and rec_cols list the columns that read each record.  The caller gives the scratch, all
    zero (sx and sz of one bit per column, xlo to zhi their rows' word ranges, written per record,
    seen per gate): a kernel that makes arrays imports numba's array support when it is loaded from
    numba's cache, which costs more than the analysis.
    """
    n = 0
    for i in range(op.shape[0] - 1, -1, -1):
        g = op[i]
        a = qa[i]
        f = zf[i]
        if g == _CNOT or g == _CNOT_INV:
            b = qb[i]
            _xor_row(sx, xlo, xhi, sx, xlo, xhi, a, b)
            if f & _Z_A:
                _xor_row(sz, zlo, zhi, sz, zlo, zhi, b, a)
        elif g == _NOISE1 or g == _NOISE2:
            k = pa[i]
            if k < 0 or k >= num_gates or seen[k]:
                return -1
            seen[k] = True
            b = qb[i]
            for j in range(4):
                comp_start[4 * k + j] = n
                q = a if j < 2 else b
                if j % 2 == 0:
                    n = _append_bits(sx, xlo, xhi, q, cols, n)
                elif f & (_Z_A if j == 1 else _Z_B):
                    n = _append_bits(sz, zlo, zhi, q, cols, n)
                if n < 0:
                    return -2
                comp_end[4 * k + j] = n
        elif g == _M_X:
            r = pa[i]
            if _row_nonzero(sx, xlo, xhi, a):
                return -1
            _clear_row(sx, xlo, xhi, a)
            if not written[r]:
                written[r] = True
                _xor_cols(sz, zlo, zhi, a, rec_cols, rec_off[r], rec_off[r + 1])
        elif g == _M or g == _RESET:
            r = pa[i]
            if f & _Z_A:
                if _row_nonzero(sz, zlo, zhi, a):
                    return -1
                _clear_row(sz, zlo, zhi, a)
            if g == _RESET:
                _clear_row(sx, xlo, xhi, a)
            if not written[r]:
                written[r] = True
                _xor_cols(sx, xlo, xhi, a, rec_cols, rec_off[r], rec_off[r + 1])
        elif g == _H or g == _H_INV:
            if f & _Z_A:
                _swap_row(sx, xlo, xhi, a, sz, zlo, zhi, a)
            else:
                _xor_row(sz, zlo, zhi, sx, xlo, xhi, a, a)
                _clear_row(sx, xlo, xhi, a)
        elif g == _P or g == _P_INV:
            if f & _Z_A:
                _xor_row(sx, xlo, xhi, sz, zlo, zhi, a, a)
        elif g == _CZ or g == _CZ_INV:
            b = qb[i]
            if f & _Z_B:
                _xor_row(sx, xlo, xhi, sz, zlo, zhi, a, b)
            if f & _Z_A:
                _xor_row(sx, xlo, xhi, sz, zlo, zhi, b, a)
        elif g == _SWAP:
            b = qb[i]
            if a != b:
                _swap_row(sx, xlo, xhi, a, sx, xlo, xhi, b)
                _swap_row(sz, zlo, zhi, a, sz, zlo, zhi, b)
    # Every block starts from X = 0 and a Z row that is random (live) or left from before.
    for qu in range(n_qudits):
        if _row_nonzero(sz, zlo, zhi, qu):
            return -1
    for r in range(num_records):
        if rec_off[r + 1] > rec_off[r] and not written[r]:
            return -1
    for k in range(num_gates):
        if not seen[k]:
            return -1
    return n


# --------------------------------------------------------------------------
# The sampler

# The draws of a firing gate at q = 2: inlined copies of sdim.program._rng_next, _rng_double,
# _rng_below and _rng_next_hit and of sdim.frame_packed._draw_pauli, which the kernel calls once per
# event; a call of those kernels costs more than the draw.  They draw the same numbers.

@_kernel(inline="always")
def _next(state):
    s0 = state[0]
    s1 = state[1]
    s2 = state[2]
    s3 = state[3]
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    state[0] = s0
    state[1] = s1
    state[2] = s2
    state[3] = s3
    return result


@_kernel(inline="always")
def _double(state):
    return np.float64(_next(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@_kernel(inline="always")
def _below(state, n):
    """_rng_below for 1 <= n <= 2**32 - 1."""
    nn = np.uint64(n)
    m = (_next(state) >> np.uint64(32)) * nn
    low = m & _MASK32
    if low < nn:
        threshold = (_TWO32 - nn) % nn
        while low < threshold:
            m = (_next(state) >> np.uint64(32)) * nn
            low = m & _MASK32
    return np.int64(m >> np.uint64(32))


@_kernel(inline="always")
def _next_hit(state, log_q, s, limit):
    u = 1.0 - _double(state)
    gap = _skip_unit(u, log_q, limit - 1 - s)
    if gap >= limit - 1 - s:
        return limit
    return s + 1 + np.int64(gap)


@_kernel
def _draw_table(kind, rng, table_start, table_len, table_cdf, table_exponents):
    """sdim.frame_packed._draw_pauli_table at q = 2."""
    u = _double(rng)
    lo = table_start
    hi = table_start + table_len - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if table_cdf[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    x1 = table_exponents[lo, 0]
    z1 = table_exponents[lo, 1]
    x2 = table_exponents[lo, 2]
    z2 = table_exponents[lo, 3]
    if kind == _NOISE_PAULI_CLASS:
        if x1 != 0:
            x1 = 1 + _below(rng, 1)
        if z1 != 0:
            z1 = 1 + _below(rng, 1)
        if x2 != 0:
            x2 = 1 + _below(rng, 1)
        if z2 != 0:
            z2 = 1 + _below(rng, 1)
    return x1, z1, x2, z2


@_kernel(inline="always")
def _draw2(kind, rng):
    """_draw_pauli at q = 2 for the kinds without a table.  Its only array is the generator's: an
    inlined function with more arrays costs more than the draw."""
    x1 = np.int64(0)
    z1 = np.int64(0)
    x2 = np.int64(0)
    z2 = np.int64(0)
    if kind == _NOISE_N1_D:
        r = 1 + _below(rng, 3)
        x1 = r & 1
        z1 = r >> 1
    elif kind == _NOISE_N1_F:
        x1 = 1 + _below(rng, 1)
    elif kind == _NOISE_N1_P:
        z1 = 1 + _below(rng, 1)
    else:
        while True:
            x1 = _below(rng, 2)
            z1 = _below(rng, 2)
            x2 = _below(rng, 2)
            z2 = _below(rng, 2)
            if x1 != 0 or z1 != 0 or x2 != 0 or z2 != 0:
                break
    return x1, z1, x2, z2


@_kernel(inline="always")
def _flip_out(out, row, c, packed):
    """Flips column c of row `row` of out: a bit of stim's bit_packed rows, or a value."""
    if packed:
        out[row, c >> 3] ^= np.uint8(1 << (c & 7))
    else:
        out[row, c] ^= 1


@_kernel
def _fill_rows(out, r0, width, template):
    """out[r0 + r] = template for r < width."""
    for r in range(r0, r0 + width):
        row = out[r]
        for c in range(template.shape[0]):
            row[c] = template[c]


@_kernel
def _write_rows(lo, flip, shots, out, out64, mode, tile, tile_hi):
    """Writes the shots of lo (columns, words) plus flip into the rows of out, as sdim.frame_packed.write."""
    if mode == 0:
        _pack_rows(lo, flip, shots, out, tile)
    elif mode == 1:
        _spread_bytes(lo, flip, shots, out64, tile)
    else:
        _spread(lo, tile_hi.reshape(1, 64), 2, flip, shots, out, tile, tile_hi)


@_kernel(inline="always")
def _schedule(ring, rlo, rhi, far, nfar, k, nb, cur):
    """Puts gate k in the bitset of block nb of the ring if the ring reaches it, else in far; returns nfar."""
    r = ring.shape[0]
    if nb < cur + r:
        slot = nb & (r - 1)
        w = k >> 6
        ring[slot, w] |= _ONE << np.uint64(k & 63)
        rlo[slot] = min(rlo[slot], w)
        rhi[slot] = max(rhi[slot], w + 1)
        return nfar
    far[nfar] = k
    return nfar + 1


@_kernel(inline="always")
def _list_toggles(tog, n_t, gate, gate32, cols, k, sh, bits):
    """Appends the columns of the event `bits` (x1 | z1 << 1 | x2 << 2 | z2 << 3) of gate k on
    shot sh of the block to tog, as sh << 32 | column; returns the new length."""
    ends = gate[k, _G_ENDS]
    key = sh << 32
    if ends < 0:
        for t in range(_INLINE):
            tog[n_t] = key | np.int64(gate32[k, 8 + t])
            n_t += (bits >> ((ends >> (3 * t)) & 7)) & 1
        return n_t
    base = gate[k, _G_START]
    a = np.int64(0)
    for i in range(4):
        e = (ends >> (16 * i)) & 0xFFFF
        if (bits >> i) & 1:
            for t in range(a, e):
                tog[n_t] = key | np.int64(cols[base + t])
                n_t += 1
        a = e
    return n_t


@_kernel
def _apply_sliced(tog, n_t, lo):
    """Toggles the columns of tog[:n_t] (see _event_run) in the bit-sliced scratch lo."""
    for j in range(n_t):
        sh = tog[j] >> 32
        lo[tog[j] & _LOW32, sh >> 6] ^= _ONE << np.uint64(sh & 63)


@_kernel
def _apply_direct(tog, lo_t, hi_t, r0, n_det, det_out, obs_out, packed):
    """Flips the columns of tog[lo_t:hi_t] (see _event_run) in rows r0 + shot of the outputs."""
    for j in range(lo_t, hi_t):
        row = r0 + (tog[j] >> 32)
        c = tog[j] & _LOW32
        if c < n_det:
            _flip_out(det_out, row, c, packed)
        else:
            _flip_out(obs_out, row, c - n_det, packed)


@_kernel
def _apply_rows(tog, n_t, order, order_start, width, r0, n_det, det_out, obs_out, det_row, obs_row, packed):
    """
    Writes the rows r0 .. r0 + width - 1 of the outputs: det_row and obs_row, with the columns of
    tog[:n_t] flipped.  Row by row, the toggles sorted by shot first, so that a row's flips find
    it in the cache.
    """
    for r in range(width + 1):
        order_start[r] = 0
    for j in range(n_t):
        order_start[(tog[j] >> 32) + 1] += 1
    for r in range(width):
        order_start[r + 1] += order_start[r]
    for j in range(n_t):
        r = tog[j] >> 32
        order[order_start[r]] = tog[j]
        order_start[r] += 1
    j = 0
    for r in range(width):
        if det_row.shape[0]:
            _fill_rows(det_out, r0 + r, 1, det_row)
        if obs_row.shape[0]:
            _fill_rows(obs_out, r0 + r, 1, obs_row)
        stop = order_start[r]
        _apply_direct(order, j, stop, r0, n_det, det_out, obs_out, packed)
        j = stop


@_kernel
def _flush(tog, n_t, filled, r0, width, lo, n_det, det_out, obs_out, det_row, obs_row, packed, direct):
    """Applies tog[:n_t] when the list is full (see _event_run); returns the new `filled`."""
    if direct:
        if not filled:
            if det_row.shape[0]:
                _fill_rows(det_out, r0, width, det_row)
            if obs_row.shape[0]:
                _fill_rows(obs_out, r0, width, obs_row)
        _apply_direct(tog, 0, n_t, r0, n_det, det_out, obs_out, packed)
        return True
    _apply_sliced(tog, n_t, lo)
    return filled


@_kernel(_nrt=False)
def _event_run(first, last, block, shots, rng, gate, gate_f, gate32, every, cols, cdf_offset, cdf_data, cdf_len,
               table_offset, table_size, table_cdf, table_exponents, polys_full, polys_last, ring, rlo, rhi, far,
               fire, tog, order, order_start, tile, tile_hi, lo, n_det, det_flip, det_out, det64, det_mode,
               obs_flip, obs_out, obs64, obs_mode, direct, det_row, obs_row):
    """
    Draws the noise of the shots first .. last - 1 of the call's `shots`, block by block of `block`
    shots from first (a multiple of block), with the numbers and in the order of the frame kernels,
    and writes the detectors and observables of the shots into rows 0 .. last - first - 1 of
    det_out and obs_out (see _write_rows for the modes).

    gate (with its float64 and int32 views gate_f and gate32) holds the record of every noise
    gate (see _G_NEXT).  polys_full[r] (polys_last[r] for a last block narrower than `block`)
    jumps the generator over fill run r.  every lists the gates that draw in every block (ALWAYS
    and PER_SHOT).  A geometric gate waits for the block of its next hit in a ring of bitsets
    over the gates (ring, zero, with rlo and rhi bounding the words in use: num_gates words and
    0), one per coming block, or, beyond the ring, in the list far, which moves into the ring
    every ring_size / 2 blocks.  A block runs its gates in gate order (fire), after a pass that
    loads their records (so the loads overlap), and lists the toggles of its events in tog (shot
    << 32 | column), which a pass of their own applies.  The scratch arrays come from the caller,
    so that the kernel runs without numba's reference counts, which cost more than a draw in its
    loops.

    Without `direct`, the toggles go to the bit-sliced scratch lo (columns, block / 64 words),
    which _write_rows writes out.  With `direct`, a block's rows start as det_row and obs_row (the
    constants of the columns in the form of the rows: bits of stim's bit_packed rows when
    det_mode is 0, else values) and every event flips its columns in them: a write per toggle
    instead of a pass over all the columns, for outputs that are mostly constant.  Returns a
    value of the loading pass, which keeps the compiler from dropping it.
    """
    num_runs = polys_full.shape[0]
    num_gates = gate.shape[0]
    ring_size = ring.shape[0]
    n_blocks = (last - first + block - 1) // block
    nwg = ring.shape[1]
    # The toggles of an event fit in tog while it has room for _MAX_ENDS more.
    room = tog.shape[0] - _MAX_ENDS - 1
    nfar = 0
    half = max(ring_size // 2, 1)
    bshift = 0
    while (1 << bshift) < block:
        bshift += 1
    packed = det_mode == 0
    touch = np.int64(0)
    for k in range(num_gates):
        if ((gate[k, _G_KIND] >> 8) & 255) == _NOISE_GEOMETRIC:
            h = gate[k, _G_NEXT]
            if h < last:
                nfar = _schedule(ring, rlo, rhi, far, nfar, k, (h - first) >> bshift, 0)
    n_cols = lo.shape[0]
    for bk in range(n_blocks):
        b0 = first + bk * block
        width = min(block, last - b0)
        bend = b0 + width
        nw = (width + 63) >> 6
        if bk and bk & (half - 1) == 0 and nfar:
            kept = 0
            for j in range(nfar):
                k = far[j]
                nb = (gate[k, _G_NEXT] - first) >> bshift
                if nb < bk + ring_size:
                    _schedule(ring, rlo, rhi, far, kept, k, nb, bk)
                else:
                    far[kept] = k
                    kept += 1
            nfar = kept
        if not direct:
            for c in range(n_cols):
                for w in range(nw):
                    lo[c, w] = 0
        slot = bk & (ring_size - 1)
        for j in range(every.shape[0]):
            _schedule(ring, rlo, rhi, far, nfar, every[j], bk, bk)
        n_fire = 0
        for w in range(rlo[slot], rhi[slot]):
            word = ring[slot, w]
            ring[slot, w] = 0
            while word:
                bit = word & (np.uint64(0) - word)
                word ^= bit
                k = np.int64(w) * 64 + np.int64(_ctz(bit))
                fire[n_fire] = k
                n_fire += 1
                touch ^= gate[k, _G_KIND]
        rlo[slot] = nwg
        rhi[slot] = 0
        consumed = 0
        n_t = 0
        filled = False
        for j in range(n_fire):
            k = fire[j]
            meta = gate[k, _G_KIND]
            runs = meta >> 16
            while consumed < runs:
                if width == block:
                    _jump(rng, polys_full[consumed])
                else:
                    _jump(rng, polys_last[consumed])
                consumed += 1
            kind = meta & 255
            mode = (meta >> 8) & 255
            if mode == _NOISE_PER_SHOT:
                off = cdf_offset[k]
                first_cdf = cdf_data[off]
                for s in range(width):
                    u = _double(rng)
                    if u < first_cdf:
                        continue
                    lo_i = 1
                    hi_i = cdf_len - 1
                    while lo_i < hi_i:
                        mid = (lo_i + hi_i) // 2
                        if cdf_data[off + mid] > u:
                            hi_i = mid
                        else:
                            lo_i = mid + 1
                    x1, z1, x2, z2 = _digits(lo_i, 2)
                    bits = (x1 & 1) | ((z1 & 1) << 1) | ((x2 & 1) << 2) | ((z2 & 1) << 3)
                    if bits:
                        if n_t > room:
                            filled = _flush(tog, n_t, filled, b0 - first, width, lo, n_det, det_out, obs_out,
                                            det_row, obs_row, packed, direct)
                            n_t = 0
                        n_t = _list_toggles(tog, n_t, gate, gate32, cols, k, s, bits)
            elif mode != _NOISE_NEVER:
                geometric = mode == _NOISE_GEOMETRIC
                h = gate[k, _G_NEXT] if geometric else b0
                lq = gate_f[k, _G_LOGQ]
                table = kind == _NOISE_PAULI_TABLE or kind == _NOISE_PAULI_CLASS
                while h < bend:
                    if table:
                        x1, z1, x2, z2 = _draw_table(kind, rng, table_offset[k], table_size[k], table_cdf,
                                                     table_exponents)
                    else:
                        x1, z1, x2, z2 = _draw2(kind, rng)
                    bits = (x1 & 1) | ((z1 & 1) << 1) | ((x2 & 1) << 2) | ((z2 & 1) << 3)
                    if bits:
                        if n_t > room:
                            filled = _flush(tog, n_t, filled, b0 - first, width, lo, n_det, det_out, obs_out,
                                            det_row, obs_row, packed, direct)
                            n_t = 0
                        n_t = _list_toggles(tog, n_t, gate, gate32, cols, k, h - b0, bits)
                    if geometric:
                        h = _next_hit(rng, lq, h, shots)
                    else:
                        h += 1
                if geometric:
                    gate[k, _G_NEXT] = h
                    if h < last:
                        nfar = _schedule(ring, rlo, rhi, far, nfar, k, (h - first) >> bshift, bk)
        while consumed < num_runs:
            if width == block:
                _jump(rng, polys_full[consumed])
            else:
                _jump(rng, polys_last[consumed])
            consumed += 1
        r0 = b0 - first
        if direct:
            if filled:
                _apply_direct(tog, 0, n_t, r0, n_det, det_out, obs_out, packed)
            else:
                _apply_rows(tog, n_t, order, order_start, width, r0, n_det, det_out, obs_out, det_row, obs_row,
                            packed)
            continue
        _apply_sliced(tog, n_t, lo)
        if det_flip.shape[0]:
            _write_rows(lo[:n_det], det_flip, width, det_out[r0:r0 + width], det64[r0:r0 + width], det_mode, tile,
                        tile_hi)
        if obs_flip.shape[0]:
            _write_rows(lo[n_det:], obs_flip, width, obs_out[r0:r0 + width], obs64[r0:r0 + width], obs_mode, tile,
                        tile_hi)
    return touch


@_kernel
def _gate_columns(off, comp_cols, inline, gate, gate32):
    """
    The fourth and fifth fields of the gates' records (see _G_ENDS), and their int32 fields 8 ..
    15 (gate32, gate's view) where inline: from the ends off[4 i + 1 .. 4 i + 4] of gate i's 4
    components' lists in comp_cols, which start at off[4 i].  A gate's columns are inline where
    `inline` and it has at most _INLINE of them.
    """
    for i in range(gate.shape[0]):
        start = off[4 * i]
        e0 = off[4 * i + 1] - start
        e1 = off[4 * i + 2] - start
        e2 = off[4 * i + 3] - start
        e3 = off[4 * i + 4] - start
        if inline and e3 <= _INLINE:
            code = _INLINE_FLAG
            for t in range(_INLINE):
                # The component of slot t: the number of ends at most t (4 past the columns).
                comp = 0
                if t >= e0:
                    comp += 1
                if t >= e1:
                    comp += 1
                if t >= e2:
                    comp += 1
                if t >= e3:
                    comp += 1
                code |= np.int64(comp) << np.int64(3 * t)
                gate32[i, 8 + t] = comp_cols[start + t] if t < e3 else 0
            gate[i, _G_ENDS] = code
        else:
            gate[i, _G_ENDS] = e0 | (e1 << 16) | (e2 << 32) | (e3 << 48)
            gate[i, _G_START] = start
