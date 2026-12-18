"""
The frame sampler on shots packed into machine words, for small qudit dimensions q.

`Program.sample_detectors`, `iter_detectors`, `sample_measurements` and `iter_measurements` run
their frame shots here at q = 2 and q = 3 when `packing_pays` (see Routing below), and on the
int64 frame kernel of `sdim.program` (`_frame_ops`) otherwise and at every other q.  Both give the same bytes for the same seeds: the packed kernels
draw the same random numbers, in the same order, as `_frame_ops`, and only store the frame
differently.  Here q is the qudit dimension.

Layout.  A frame row of the int64 kernel holds one value in [0, q) per shot of a block.  Here a
row is a list of uint64 words, 64 shots to a word (shot s of the block is bit s % 64 of word
s // 64).  At q = 2 a row is one bit plane.  At q = 3 it is two bit planes, a value v being
(v & 1, v >> 1): 0 = (0, 0), 1 = (1, 0) and 2 = (0, 1).  A gate is then a few bitwise operations
per word (an XOR at q = 2) instead of a modular add per shot.  Measurement records are kept the
same way, one word per 64 shots per record, and the detectors are XORs (q = 2) or bit-sliced sums
(q = 3) of record words, so a detector costs a few operations per 64 shots per term.

Random numbers.  By default every frame kernel draws the chain stream of `sdim.frame_chain`: each
block of `_frame_block_size` shots draws its fills, in op order, from its own fill generator and
the noise of each group of equal mechanisms from that group's own generators, all keyed by the
stream's seed and the block.  The packed kernels draw the fills into their words and the noise
events with `sdim.frame_chain.packed_run` (or sdim._native's PackedDraw2 after `set_chain`), and
then apply them as below.  The rest of this paragraph and the next describe the previous stream,
which SDIM_FRAME_CHAIN=0 (or a shot count beyond int64) still selects.

The int64 kernel runs the shots in blocks of `_frame_block_size` shots (64 to
4096, a multiple of 64), and within a block it visits the ops in circuit order.  Each block starts
by filling the live random Z rows, one draw per shot, an M or RESET with a live Z refills that row,
an M_X refills the X row, and a noise gate applies its errors on the shots where it fires, which
it finds by geometric skipping over all the shots of the call (one draw per error, as stim does).
So the random stream depends on the block size and the op order, and not on how a row is stored.
The packed kernels keep both, and draw every number with the same method as the int64 kernel: a
row fill takes one xoshiro256** output per shot (at q = 2 the bit is the output's top bit, which
is what Lemire's method gives for n = 2), and a noise error draws its Pauli exactly as
`_apply_sampled_pauli` does.  Every block thus draws the same numbers and gives the same records,
and the outputs are byte for byte those of the int64 kernel, which the tests check.

Packing across more shots per word, or drawing 64 random bits per generator output, would change
the stream and so is not done here: such a path would have to be opt-in with its own fingerprint.

Noise events and memory.  Shots run in super-blocks of whole blocks, in two passes: the first
draws every random number of the super-block in stream order (row fills into fill buffers, and
each noise error as one int64 event: noise index, shot and Pauli exponents), and the second sorts
the events by noise index and applies the ops to the words.  The event buffers hold `_EVENT_CAP`
entries plus one block, whatever the noise: a super-block covers at most `_EVENT_CAP / 2`
expected events (`expected_events_per_shot`), and if its draws still reach the cap, the draw
stops.  If the cap is reached in a later block of the super-block, that block is undone (the
generator state saved at its start is restored, and each geometric noise gate's next hit is set
back to its first event in the block) and drawn again as the first block of the next super-block.
If it is reached within a first block, the block runs in pieces: the ops up to the noise gate that
reached the cap are applied, and the draw continues from the next stream entry in the same block.
Within a block the draws follow the ops, so both keep the stream and the values.  Scratch memory is
thus about 4 MB for the events plus `_SUPER_BLOCK_BYTES` for the frame and fills.

Routing.  A noise event costs the packed kernels more than the int64 kernel (it is stored, sorted
and applied to one lane of a word), while every other op costs them less.  `packing_pays` compares
the expected events per shot with the number of ops that are not noise gates, and above
`_EVENTS_PER_OP[q]` (0.2 at q = 2, 0.04 at q = 3, measured) the int64 kernel runs instead.  Both
give the same values, so the choice changes only the speed.

Outputs.  The detector words of each 64 shots are either spread to one value per byte (or per
entry of any integer dtype), the format of the int64 path, or, at q = 2 with `bit_packed=True`,
transposed to rows of ceil(n / 8) bytes per shot, bit k % 8 of byte k // 8 holding column k:
stim's `bit_packed=True` format (numpy.unpackbits with bitorder="little" undoes it).

Cost.  At q = 2 a gate costs O(shots / 64) word operations, a row fill one generator output per
shot, a detector O(terms * shots / 64), and the output O(columns * shots) for one value per entry
or O(columns * shots / 8) bit-packed.  Nothing depends on q beyond the choice of kernel.
"""

from __future__ import annotations

import numpy as np

from ._lazy_jit import _kernel
from . import _backend
from .program import (_NOISE_ALWAYS, _NOISE_GEOMETRIC, _NOISE_N1_D, _NOISE_N1_F, _NOISE_N1_P,
                      _NOISE_NEVER, _NOISE_PAULI_CLASS, _NOISE_PAULI_TABLE, _NOISE_PER_SHOT, _Z_A, _Z_B,
                      _rng_below, _rng_double, _rng_next_hit)

# The dimensions with a packed kernel.  Every other dimension keeps the int64 kernel.
PACKED_DIMENSIONS = (2, 3)
# The frame and fills of a super-block, in bytes, and its most shots (see PackedFrameShots).  Large
# codes need wide super-blocks: every op of the apply pass loops over the super-block's words, and
# 4 MB (1280 shots at unrotated d = 17, 448 at d = 25) measured up to 15% faster there than 1 MB.
_SUPER_BLOCK_BYTES = 1 << 22
_SUPER_BLOCK_SHOTS = 1 << 14
# The records of a piece, in bytes, as for the int64 kernel (sdim.program._PIECE_BYTES).
_PIECE_BYTES = 1 << 21
# The most expected noise events per shot, per op that is not a noise gate, at which the packed
# kernel still pays at q = 2 and 3.  A noise event costs the packed kernel about 3 ns more at q = 2
# and 10 ns more at q = 3 than the int64 kernel (it is stored, sorted and applied to one lane),
# while every other op costs it less, so above these ratios, measured on surface code memories
# and on circuits of few qudits with noise after every gate, the int64 kernel runs instead.
_EVENTS_PER_OP = {2: 0.2, 3: 0.04}
# The most noise events a super-block holds before it is applied (two int64 buffers of this many
# entries plus one block, about 2 MB each), whatever the noise.  It bounds the super-blocks of large
# codes (_SUPER_BLOCK_BYTES): 1 << 18 measured 5 to 20% faster than 1 << 17 on surface codes of
# d = 17 to 25 at p = 0.001, and 1 << 19 no faster.
_EVENT_CAP = 1 << 18

_ONE = np.uint64(1)
_TOP = np.uint64(63)
_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
_MASK32 = np.uint64(0xFFFFFFFF)


# --------------------------------------------------------------------------
# Random rows


@_kernel
def _fill_planes(rng, q, lo, hi, off, width, buf):
    """
    Fills the words lo[off:] (and hi[off:] at q = 3) with `width` values uniform on [0, q), one
    per shot.  buf is scratch space for 64 uint64.

    The values, and the generator outputs they use, are those of `_rng_fill_below(rng, q, row,
    width)`: Lemire's multiply-and-reject on the top 32 bits of each xoshiro256** output.  At
    q = 2 no output is rejected and the value is the output's top bit.  At q = 3 an output is
    rejected when the low 32 bits of the product are 0 (below (2**32 - 3) % 3 = 1).  The lanes
    past the last shot are 0.

    The generator's state steps through a word's 64 outputs first, then the scrambler and the
    packing run over them in one loop that the compiler can vectorize.  At q = 3 a word with a
    rejected output (about one in 2**26) is drawn again from its first state, one output at a time.
    """
    s0 = rng[0]
    s1 = rng[1]
    s2 = rng[2]
    s3 = rng[3]
    nw = (width + 63) >> 6
    for w in range(nw):
        n = min(64, width - 64 * w)
        t0 = s0
        t1 = s1
        t2 = s2
        t3 = s3
        for i in range(n):
            buf[i] = s1
            t = s1 << np.uint64(17)
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
        a = np.uint64(0)
        b = np.uint64(0)
        if q == 2:
            for i in range(n):
                m = buf[i] * np.uint64(5)
                out = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
                a |= (out >> _TOP) << np.uint64(i)
        else:
            low = _ALL
            for i in range(n):
                m = buf[i] * np.uint64(5)
                out = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
                prod = (out >> np.uint64(32)) * np.uint64(3)
                low = min(low, prod & _MASK32)
                v = prod >> np.uint64(32)
                a |= (v & _ONE) << np.uint64(i)
                b |= (v >> _ONE) << np.uint64(i)
            if low == 0:
                s0 = t0
                s1 = t1
                s2 = t2
                s3 = t3
                a = np.uint64(0)
                b = np.uint64(0)
                for i in range(n):
                    prod = np.uint64(0)
                    while True:
                        m = s1 * np.uint64(5)
                        out = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
                        t = s1 << np.uint64(17)
                        s2 ^= s0
                        s3 ^= s1
                        s1 ^= s2
                        s0 ^= s3
                        s2 ^= t
                        s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
                        prod = (out >> np.uint64(32)) * np.uint64(3)
                        if (prod & _MASK32) >= _ONE:
                            break
                    v = prod >> np.uint64(32)
                    a |= (v & _ONE) << np.uint64(i)
                    b |= (v >> _ONE) << np.uint64(i)
        lo[off + w] = a
        if q == 3:
            hi[off + w] = b
    rng[0] = s0
    rng[1] = s1
    rng[2] = s2
    rng[3] = s3


# --------------------------------------------------------------------------
# Bit-sliced arithmetic mod 3: v = (lo, hi) with 0 = (0, 0), 1 = (1, 0), 2 = (0, 1).


@_kernel
def _add3(a0, a1, b0, b1):
    """(a + b) mod 3 on the 64 lanes of two bit-sliced words."""
    na = ~(a0 | a1)
    nb = ~(b0 | b1)
    r0 = (a0 & nb) | (b0 & na) | (a1 & b1)
    r1 = (a1 & nb) | (b1 & na) | (a0 & b0)
    return r0, r1


@_kernel(inline="always")
def _add_lane3(lo, hi, r, w, bit, v):
    """Adds v in [0, 3) to lane `bit` of word w of the bit-sliced row r of (lo, hi)."""
    # Branch-free masks: v & 1 is 1 only for v = 1, and v >> 1 only for v = 2.
    b0 = np.uint64(v & 1) << np.uint64(bit)
    b1 = np.uint64(v >> 1) << np.uint64(bit)
    lo[r, w], hi[r, w] = _add3(lo[r, w], hi[r, w], b0, b1)


# --------------------------------------------------------------------------
# Noise


@_kernel
def _digits(idx, q):
    """(x1, z1, x2, z2) for idx = ((x1 * q + z1) * q + x2) * q + z2 at q = 2 or 3."""
    if q == 2:
        return idx >> 3, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
    return idx // 27, (idx // 9) % 3, (idx // 3) % 3, idx % 3


@_kernel
def _draw_pauli_table(kind, d, rng, table_start, table_len, table_cdf, table_exponents):
    """The exponents of a firing pauli_probs gate (see _draw_pauli)."""
    u = _rng_double(rng)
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
            x1 = 1 + _rng_below(rng, d - 1)
        if z1 != 0:
            z1 = 1 + _rng_below(rng, d - 1)
        if x2 != 0:
            x2 = 1 + _rng_below(rng, d - 1)
        if z2 != 0:
            z2 = 1 + _rng_below(rng, d - 1)
    return x1, z1, x2, z2


@_kernel
def _draw_pauli(kind, d, rng, table_start, table_len, table_cdf, table_exponents):
    """
    The exponents (x1, z1, x2, z2) of the non-identity Pauli of a firing N1, N2-with-prob or
    pauli_probs gate, drawn with the same numbers, in the same order, as `_apply_sampled_pauli`.
    """
    x1 = np.int64(0)
    z1 = np.int64(0)
    x2 = np.int64(0)
    z2 = np.int64(0)
    if kind == _NOISE_N1_D:
        r = 1 + _rng_below(rng, d * d - 1)
        if d == 2:
            x1 = r & 1
            z1 = r >> 1
        else:
            x1 = r % 3
            z1 = r // 3
    elif kind == _NOISE_N1_F:
        x1 = 1 + _rng_below(rng, d - 1)
    elif kind == _NOISE_N1_P:
        z1 = 1 + _rng_below(rng, d - 1)
    elif kind == _NOISE_PAULI_TABLE or kind == _NOISE_PAULI_CLASS:
        return _draw_pauli_table(kind, d, rng, table_start, table_len, table_cdf, table_exponents)
    else:
        while True:
            x1 = _rng_below(rng, d)
            z1 = _rng_below(rng, d)
            x2 = _rng_below(rng, d)
            z2 = _rng_below(rng, d)
            if x1 != 0 or z1 != 0 or x2 != 0 or z2 != 0:
                break
    return x1, z1, x2, z2


@_kernel
def _event(k, s, x1, z1, x2, z2):
    """
    The event of noise gate k on shot s with the exponents (x1, z1, x2, z2), each below 4, as one
    int64, k << 24 | s << 8 | x1 | z1 << 2 | x2 << 4 | z2 << 6, so the events sort by gate, then shot.
    """
    return (k << 24) | (s << 8) | x1 | (z1 << 2) | (x2 << 4) | (z2 << 6)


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


# --------------------------------------------------------------------------
# Detectors and outputs


@_kernel
def _packed_targets(rec_lo, rec_hi, q, offsets, rows, coefs, consts, nw, out_lo, out_hi):
    """
    out[t, w] = (consts[t] + sum of coefs[k] * rec[rows[k], w]) mod q for the words w < nw, with k
    from offsets[t] to offsets[t + 1] - 1: an XOR of record words at q = 2, bit-sliced sums at q = 3
    (a coefficient 2 adds the negated word).
    """
    for t in range(consts.shape[0]):
        c = consts[t]
        a = out_lo[t]
        start = offsets[t]
        stop = offsets[t + 1]
        if q == 2:
            fill = _ALL if c == 1 else np.uint64(0)
            if stop > start:
                first = rec_lo[rows[start]]
                for w in range(nw):
                    a[w] = first[w] ^ fill
                for k in range(start + 1, stop):
                    row = rec_lo[rows[k]]
                    for w in range(nw):
                        a[w] ^= row[w]
            else:
                for w in range(nw):
                    a[w] = fill
        else:
            h = out_hi[t]
            for w in range(nw):
                a[w] = _ALL if c == 1 else np.uint64(0)
                h[w] = _ALL if c == 2 else np.uint64(0)
            for k in range(start, stop):
                lo = rec_lo[rows[k]]
                hi = rec_hi[rows[k]]
                if coefs[k] == 2:
                    lo, hi = hi, lo
                for w in range(nw):
                    a[w], h[w] = _add3(a[w], h[w], lo[w], hi[w])


@_kernel
def _transpose64(block):
    """Transposes a 64 x 64 bit matrix in place: bit j of block[i] <-> bit i of block[j]."""
    j = 32
    m = np.uint64(0x00000000FFFFFFFF)
    while j != 0:
        k = 0
        while k < 64:
            for i in range(k, k + j):
                t = ((block[i] >> np.uint64(j)) ^ block[i + j]) & m
                block[i] ^= t << np.uint64(j)
                block[i + j] ^= t
            k += 2 * j
        j >>= 1
        m ^= m << np.uint64(j)


@_kernel
def _load_tile(words, c0, nc, w, tile):
    """tile[i] = words[c0 + i, w] for i < nc, and 0 after."""
    for i in range(nc):
        tile[i] = words[c0 + i, w]
    for i in range(nc, 64):
        tile[i] = 0


# Byte b spread to 8 bytes, bit i of b to byte i: the rows of 64 columns, 8 at a time.
_SPREAD = np.zeros(256, dtype=np.uint64)
for _i in range(8):
    _SPREAD |= ((np.arange(256, dtype=np.uint64) >> np.uint64(_i)) & np.uint64(1)) << np.uint64(8 * _i)
del _i


@_kernel
def _spread(lo, hi, q, flip, shots, out, tile_lo, tile_hi):
    """
    out[s, c] = (value of shot s in the words of column c + flip[c]) mod q, for s < shots: one
    value per entry, in any integer dtype.  lo (and hi at q = 3) are (columns, words) uint64;
    flip holds the reference outcomes of measurements, 0 for detectors.  The shots go 64 at a
    time and the columns in tiles of 64, which a bit transpose turns into one word per shot.
    """
    ncols = out.shape[1]
    nwords = (shots + 63) >> 6
    for w in range(nwords):
        s0 = w * 64
        ns = min(64, shots - s0)
        for c0 in range(0, ncols, 64):
            nc = min(64, ncols - c0)
            _load_tile(lo, c0, nc, w, tile_lo)
            if q == 2:
                for i in range(nc):
                    if flip[c0 + i]:
                        tile_lo[i] = ~tile_lo[i]
                _transpose64(tile_lo)
                for s in range(ns):
                    v = tile_lo[s]
                    row = out[s0 + s]
                    for i in range(nc):
                        row[c0 + i] = (v >> np.uint64(i)) & _ONE
            else:
                _load_tile(hi, c0, nc, w, tile_hi)
                for i in range(nc):
                    f = flip[c0 + i]
                    if f:
                        tile_lo[i], tile_hi[i] = _add3(tile_lo[i], tile_hi[i], _ALL if f == 1 else np.uint64(0),
                                                       _ALL if f == 2 else np.uint64(0))
                _transpose64(tile_lo)
                _transpose64(tile_hi)
                for s in range(ns):
                    v = tile_lo[s]
                    u = tile_hi[s]
                    row = out[s0 + s]
                    for i in range(nc):
                        row[c0 + i] = ((v >> np.uint64(i)) & _ONE) + (((u >> np.uint64(i)) & _ONE) << _ONE)


@_kernel
def _spread_bytes(lo, flip, shots, out, tile):
    """
    _spread at q = 2 into uint8 rows seen as uint64 (out is (shots, columns / 8) uint64, so the
    number of columns is a multiple of 8): eight values per store.
    """
    nwords_out = out.shape[1]
    nwords = (shots + 63) >> 6
    ncols = nwords_out * 8
    for w in range(nwords):
        s0 = w * 64
        ns = min(64, shots - s0)
        for c0 in range(0, ncols, 64):
            nc = min(64, ncols - c0)
            _load_tile(lo, c0, nc, w, tile)
            for i in range(nc):
                if flip[c0 + i]:
                    tile[i] = ~tile[i]
            _transpose64(tile)
            b0 = c0 >> 3
            nb = nc >> 3
            for s in range(ns):
                v = tile[s]
                row = out[s0 + s]
                for k in range(nb):
                    row[b0 + k] = _SPREAD[(v >> np.uint64(8 * k)) & np.uint64(0xFF)]


@_kernel
def _pack_rows(lo, flip, shots, out, tile):
    """
    out[s, c // 8] bit c % 8 = (bit s % 64 of lo[c, s // 64]) XOR flip[c], for s < shots and every
    column c: the rows of stim's bit_packed format, with the bits past the last column 0.
    """
    nbytes = out.shape[1]
    ncols = lo.shape[0]
    nwords = (shots + 63) >> 6
    for w in range(nwords):
        s0 = w * 64
        ns = min(64, shots - s0)
        for c0 in range(0, ncols, 64):
            nc = min(64, ncols - c0)
            _load_tile(lo, c0, nc, w, tile)
            for i in range(nc):
                if flip[c0 + i]:
                    tile[i] = ~tile[i]
            _transpose64(tile)
            b0 = c0 >> 3
            nb = min(8, nbytes - b0)
            for s in range(ns):
                v = tile[s]
                row = out[s0 + s]
                for k in range(nb):
                    row[b0 + k] = np.uint8((v >> np.uint64(8 * k)) & np.uint64(0xFF))


# --------------------------------------------------------------------------
# Python side


def expected_events_per_shot(stream) -> float:
    """
    The expected number of noise events per shot of a sampled-noise stream (`sdim.program`'s
    stream of the frame kernel): the sum over its noise gates of the probability that the gate
    fires on a shot.  Kept in the stream's memo (shared by the streams of the same noise), or on
    the stream, whose noise does not change, for the second caller.
    """
    memo = getattr(stream, "memo", None)
    if type(memo) is not dict:
        memo = getattr(stream, "__dict__", None)
    if memo is None:
        return _expected_events_per_shot(stream)
    rate = memo.get("_expected_events")
    if rate is None:
        rate = memo["_expected_events"] = _expected_events_per_shot(stream)
    return rate


def _expected_events_per_shot(stream) -> float:
    modes = np.asarray(stream.modes)
    if modes.shape[0] == 0:
        return 0.0
    log_q = np.asarray(stream.log_q, dtype=np.float64)
    geometric = modes == _NOISE_GEOMETRIC
    if geometric.all():
        # The array of the general case below, entry for entry, in fewer NumPy calls.
        return float((-np.expm1(log_q)).sum())
    fire = np.where(geometric, -np.expm1(log_q), 0.0)
    fire[modes == _NOISE_ALWAYS] = 1.0
    per_shot = np.flatnonzero(modes == _NOISE_PER_SHOT)
    if per_shot.shape[0]:
        fire[per_shot] = 1.0 - np.asarray(stream.cdf_data)[np.asarray(stream.cdf_offset)[per_shot]]
    return float(fire.sum())


def packing_pays(stream) -> bool:
    """
    Whether the packed kernel is expected to be faster than the int64 kernel on a sampled-noise
    stream at q = 2 or 3: whether its expected noise events per shot are at most _EVENTS_PER_OP[q]
    times its ops that are not noise gates.  Both kernels give the same values, so this only
    picks the faster one.
    """
    op = stream.plan.op
    memo = getattr(stream, "memo", None)
    if type(memo) is dict:
        # Kept with the noise, as the expected events are, for this plan's ops.
        kept = memo.get("_packing_pays")
        if kept is not None and kept[0] is op and kept[1] == stream.plan.dimension:
            return kept[2]
    other = int(np.count_nonzero((op != 17) & (op != 18)))
    pays = expected_events_per_shot(stream) <= _EVENTS_PER_OP[stream.plan.dimension] * other
    if type(memo) is dict:
        memo["_packing_pays"] = (op, stream.plan.dimension, pays)
    return pays


def _event_scratch(num_noise: int, super_block: int, shots: int, block: int) -> int:
    """
    Entries of the event buffers: _EVENT_CAP + block (see _packed_run), or fewer where the noise
    gates cannot draw that many events in one super-block, since a gate draws at most one event per
    shot (its geometric hits strictly increase) and a draw pass covers at most min(super_block,
    shots) shots.  So a small call does not allocate (and free) two buffers of a megabyte each.
    """
    full = _EVENT_CAP + block
    return min(full, num_noise * min(super_block, shots))


def native_setup(stream, reference, program, widths):
    """
    packing_pays(stream), then PackedFrameShots(stream, reference) and (for a `program`) the
    PackedTargets of its detectors and observables, in one call of sdim._native: False where
    packing does not pay, (packed, targets) with targets None for no program, or None where the
    Python set-up must run (no sdim._native, or targets that PackedTargets converts or refuses).
    """
    native = _backend._native()
    if native is None:
        return None
    plan = stream.plan
    q = plan.dimension
    memo = getattr(stream, "memo", None)
    kept = -1
    if type(memo) is dict:
        pays = memo.get("_packing_pays")
        if pays is not None and pays[0] is plan.op and pays[1] == q:
            kept = int(bool(pays[2]))
    rate = 0.0
    if kept != 0:
        kept_rate = memo if type(memo) is dict else getattr(stream, "__dict__", None)
        rate = None if kept_rate is None else kept_rate.get("_expected_events")
    # Without the rate, sdim._native bounds it from the noise, which decides everything the rate
    # decides unless it is close to a threshold: then it asks for the rate itself.
    bound = rate is None
    if program is None:
        linear = (None, None)
        widths = (0, 0)
    else:
        linear = (program.linear[False], program.linear[True])
    arguments = [plan.op, plan.zf, plan.z_live0, plan.pa, _Z_A, plan.n_qudits, plan.num_records,
                 plan.noise_ops.shape[0], plan.shots, stream.block, q, 0.0 if bound else rate, _EVENTS_PER_OP[q],
                 kept, _SUPER_BLOCK_BYTES, _SUPER_BLOCK_SHOTS, _EVENT_CAP, _PIECE_BYTES, program is not None, linear[0],
                 widths[0], linear[1], widths[1], bound, *((stream.modes, stream.log_q) if bound else (None, None))]
    out = native.packed_frame_setup(*arguments)
    if type(out) is str:
        arguments[11] = expected_events_per_shot(stream)
        arguments[23] = False
        out = native.packed_frame_setup(*arguments)
    if out is None:
        return None
    pays, layout, buffers, arrays = out
    if type(memo) is dict and kept < 0:
        memo["_packing_pays"] = (plan.op, q, pays)
    if not pays:
        return False
    packed = object.__new__(_SETUP_CLASSES[0])
    state = packed.__dict__
    state.update(stream=stream, reference=reference, dimension=q, shots=plan.shots, alignment=stream.block,
                 measurement_rows=plan.measurement_rows, num_records=plan.num_records)
    state.update(zip(_SETUP_CLASSES[0]._LAYOUT, layout))
    state["_buffers"] = None
    if buffers is not None:
        state.update(zip(("xl", "zl", "fill_lo", "xh", "zh", "fill_hi", "events", "order", "starts"), buffers))
    targets = None
    if arrays is not None:
        targets = []
        for num_columns, (offsets, rows, coefs, consts, zero_flip) in zip(widths, arrays):
            target = object.__new__(_SETUP_CLASSES[1])
            target.__dict__.update(q=q, num_columns=num_columns, offsets=offsets, rows=rows, coefs=coefs,
                                   consts=consts, zero_flip=zero_flip, _scratch=None)
            targets.append(target)
        targets = tuple(targets)
    return packed, targets


class PackedFrameShots:
    """
    The records of the frame shots after the reference shot, piece by piece, from the packed
    kernel: what `sdim.program._FrameShots` gives, with the records as words of 64 shots.

    `next(count)` returns (rec_lo, rec_hi, count): (num_records, at least ceil(count / 64)) uint64
    words (rec_hi is used at q = 3 only), valid until the next call.
    """

    # What __init__ reads off the plan and the stream's noise, the same for every number of shots:
    # given back to it as `layout` by a caller that keeps it (see sdim.program._FrameCache).
    _LAYOUT = ("live_qudits", "live_slots", "fill_slot", "draw_fill", "draw_arg", "draw_op", "super_block",
               "cap", "piece", "num_slots")

    def __init__(self, stream, reference, layout=None):
        plan = stream.plan
        q = plan.dimension
        if q not in PACKED_DIMENSIONS:
            raise ValueError(f"The packed frame sampler handles q in {PACKED_DIMENSIONS}, not q = {q}.")
        self.stream = stream
        self.reference = reference
        self.dimension = q
        self.shots = plan.shots
        self.alignment = stream.block
        self.measurement_rows = plan.measurement_rows
        self.num_records = plan.num_records
        if layout is None:
            self._make_layout(stream)
        else:
            self.__dict__.update(zip(self._LAYOUT, layout))
        self._buffers = None
        if self.shots:
            words = min(self.super_block, -(-self.shots // 64) * 64) // 64
            num_slots = self.num_slots
            self.xl = np.zeros((plan.n_qudits, words), dtype=np.uint64)
            self.zl = np.zeros((plan.n_qudits, words), dtype=np.uint64)
            self.fill_lo = np.zeros((num_slots, words), dtype=np.uint64)
            three = (plan.n_qudits, words) if q == 3 else (1, 1)
            self.xh = np.zeros(three, dtype=np.uint64)
            self.zh = np.zeros(three, dtype=np.uint64)
            self.fill_hi = np.zeros((num_slots, words) if q == 3 else (1, 1), dtype=np.uint64)
            # Scratch that the kernels write before they read (entries below the event count), so
            # it is not zeroed: at 2 MiB, that was most of the set-up of a small circuit.
            scratch = _event_scratch(plan.noise_ops.shape[0], self.super_block, self.shots, stream.block)
            self.events = np.empty(scratch, dtype=np.int64)
            self.order = np.empty(scratch, dtype=np.int64)
            self.starts = np.zeros(plan.noise_ops.shape[0] + 1, dtype=np.int64)

    @property
    def layout(self) -> tuple:
        """The `layout` argument that makes the same sampler for another stream of the same plan and noise."""
        return tuple(getattr(self, name) for name in self._LAYOUT)

    def _make_layout(self, stream):
        plan = stream.plan
        q = plan.dimension
        planes = 1 if q == 2 else 2
        # The draw list: the fills of the live initial Z rows, then the fills and noise gates of
        # the ops, in the order _frame_ops draws them.
        op, zf = plan.op, plan.zf
        from ._backend import _native
        native = _native()
        arrays = None if native is None else native.packed_layout(op, zf, plan.z_live0, plan.pa, _Z_A)
        if arrays is not None:
            # The arrays below in one pass.
            (self.live_qudits, self.live_slots, self.fill_slot, self.draw_fill, self.draw_arg, self.draw_op,
             num_slots) = arrays
        else:
            num_slots = self._draw_arrays(plan)
        # A super-block runs many blocks together in the apply pass: as many as keep its frame
        # and its fills near _SUPER_BLOCK_BYTES, at most _SUPER_BLOCK_SHOTS shots, and its
        # expected events at most half of _EVENT_CAP, so that few super-blocks end early on the cap.
        bits = planes * (2 * plan.n_qudits + num_slots)
        shots_fit = max(_SUPER_BLOCK_BYTES * 8 // max(bits, 1), 1)
        rate = expected_events_per_shot(stream)
        if rate > 0:
            # Compared before int(): a rate below _EVENT_CAP / (2 * DBL_MAX), about 7.3e-304, makes the
            # quotient infinite.
            fit = _EVENT_CAP / (2 * rate)
            if fit < shots_fit:
                shots_fit = int(fit)
        block = stream.block
        self.super_block = max(block, min(shots_fit, _SUPER_BLOCK_SHOTS) // block * block)
        self.cap = _EVENT_CAP
        # A piece holds one bit per record per shot at q = 2 and two at q = 3, in whole super-blocks.
        piece = _PIECE_BYTES * 8 // max(planes * self.num_records, 1)
        self.piece = max(self.super_block, piece // self.super_block * self.super_block)
        self.num_slots = num_slots

    def _draw_arrays(self, plan) -> int:
        """The draw list of _make_layout without sdim._native: sets its arrays, returns num_slots."""
        op, zf = plan.op, plan.zf
        live_qudits = np.flatnonzero(plan.z_live0).astype(np.int64)
        fills = (op == 15) | (((op == 14) | (op == 16)) & ((zf & _Z_A) != 0))
        noise = (op == 17) | (op == 18)
        fill_ops = np.flatnonzero(fills)
        num_slots = live_qudits.shape[0] + fill_ops.shape[0]
        self.live_qudits = live_qudits
        self.live_slots = np.arange(live_qudits.shape[0], dtype=np.int64)
        self.fill_slot = np.full(op.shape[0], -1, dtype=np.int64)
        self.fill_slot[fill_ops] = np.arange(live_qudits.shape[0], num_slots, dtype=np.int64)
        drawing = np.flatnonzero(fills | noise)
        self.draw_fill = np.concatenate([np.ones(live_qudits.shape[0], dtype=np.bool_), fills[drawing]])
        self.draw_arg = np.concatenate([self.live_slots,
                                        np.where(fills[drawing], self.fill_slot[drawing], plan.pa[drawing])])
        self.draw_op = np.concatenate([np.zeros(live_qudits.shape[0], dtype=np.int64), drawing.astype(np.int64)])
        return num_slots

    @property
    def position(self) -> int:
        return self.stream.position

    def next(self, count: int) -> tuple:
        """
        Simulates the next `count` shots and returns (rec_lo, rec_hi, count), their records as
        (num_records, at least ceil(count / 64)) uint64 words (rec_hi at q = 3 only), valid until
        the next call.
        """
        stream = self.stream
        plan = stream.plan
        first = stream.position
        last = first + count
        if not first <= last <= plan.shots or (last != plan.shots and last % stream.block):
            raise ValueError(f"Cannot run the frame from shot {first} to shot {last} of {plan.shots} "
                             f"in blocks of {stream.block}.")
        nw = (count + 63) >> 6
        if self._buffers is None or self._buffers[0].shape[1] < nw:
            self._buffers = None
            lo = np.empty((self.num_records, nw), dtype=np.uint64)
            hi = np.empty((self.num_records, nw) if self.dimension == 3 else (1, 1), dtype=np.uint64)
            self._buffers = (lo, hi)
        rec_lo, rec_hi = self._buffers
        chain = getattr(stream, "chain", None)
        if chain is not None:
            if count:
                drawer = self._chain_drawer(chain) if self.dimension == 2 else None
                run = _backend._native()
                run = None if drawer is None or run is None else getattr(run, "packed_run2", None)
                if run is None or run(drawer, self, first, last, rec_lo) is None:
                    chain.run_packed(self, first, last, rec_lo, rec_hi)
            stream.position = last
            return rec_lo, rec_hi, count
        drawer = self._drawer() if count and self.dimension == 2 else None
        if drawer is not None:
            run = _PACKED_RUN2[0] if _NATIVE_RUN else None
            if run is None or run(drawer, self, first, last, rec_lo) is None:
                self._run_native(drawer, first, last, rec_lo, rec_hi)
        elif count:
            _packed_run(
                plan.op, plan.qa, plan.qb, plan.pa, plan.zf, self.fill_slot, self.live_qudits, self.live_slots,
                self.draw_fill, self.draw_arg, self.draw_op, plan.dimension, stream.block, self.super_block,
                self.cap, self.xl, self.xh,
                self.zl, self.zh, self.fill_lo, self.fill_hi, self.events, self.order, self.starts, rec_lo, rec_hi,
                first, last, plan.shots,
                stream.kinds, stream.modes, stream.log_q, stream.next_hit, stream.cdf_offset, stream.cdf_data,
                stream.cdf_len, stream.table_offset, stream.table_size, stream.table_cdf, stream.table_exponents,
                stream.rng)
        stream.position = last
        return rec_lo, rec_hi, count


    def _drawer(self):
        """sdim._native's PackedDraw2 for this layout and noise (q = 2), or None without the extension."""
        drawer = self.__dict__.get("_native_draw")
        if drawer is None:
            module = _backend._native()
            drawer = False
            # The stream's noise memo keeps the last drawer, for this layout's arrays (the same
            # objects: a cached layout), instruction set and construction path; it holds no state
            # between draws.
            memo = getattr(self.stream, "memo", None)
            isa = _backend.native_isa() if module is not None else None
            how = _NATIVE_RUN
            kept = memo.get("_packed_draw2") if isinstance(memo, dict) else None
            if (kept is not None and kept[0] is self.draw_fill and kept[1] is self.draw_arg and kept[2] == isa
                    and kept[3] is how):
                self._native_draw = kept[4]
                return kept[4]
            if module is not None and hasattr(module, "PackedDraw2"):
                s = self.stream
                made = getattr(module, "packed_draw2_from", None) if how else None
                _PACKED_RUN2[0] = getattr(module, "packed_run2", None)
                if made is not None:
                    drawer = made(s, self.draw_fill, self.draw_arg, _draw_constants(), isa)
                if made is None or drawer is None:
                    i64, f64 = _I64, _F64
                    table_exponents = s.table_exponents
                    if not (type(table_exponents) is np.ndarray and table_exponents.dtype is i64
                            and table_exponents.ndim == 2 and table_exponents.shape[1] == 4
                            and table_exponents.flags.c_contiguous):
                        table_exponents = np.ascontiguousarray(
                            np.asarray(table_exponents, dtype=np.int64).reshape(-1, 4))
                    drawer = module.PackedDraw2(
                        np.ascontiguousarray(self.draw_fill, dtype=np.bool_).view(np.uint8),
                        _contiguous(self.draw_arg, i64), _contiguous(s.kinds, i64), _contiguous(s.modes, i64),
                        _contiguous(s.log_q, f64), _contiguous(s.cdf_offset, i64), _contiguous(s.cdf_data, f64),
                        int(s.cdf_len), _contiguous(s.table_offset, i64), _contiguous(s.table_size, i64),
                        _contiguous(s.table_cdf, f64), table_exponents, *_draw_constants(), isa)
                if isinstance(memo, dict):
                    memo["_packed_draw2"] = (self.draw_fill, self.draw_arg, isa, how, drawer)
            self._native_draw = drawer
        return drawer or None

    def _chain_drawer(self, chain):
        """sdim._native's PackedDraw2 for this layout drawing the chain stream (set_chain), kept in the
        stream's noise memo, or None without the extension."""
        drawer = self.__dict__.get("_native_chain_draw")
        if drawer is not None:
            return drawer or None
        module = _backend._native()
        drawer = False
        memo = getattr(self.stream, "memo", None)
        isa = _backend.native_isa() if module is not None else None
        kept = memo.get("_packed_draw2_chain") if isinstance(memo, dict) else None
        if kept is not None and kept[0] is self.draw_fill and kept[1] is self.draw_arg and kept[2] == isa:
            drawer = kept[3]
        elif module is not None and hasattr(module, "PackedDraw2") and hasattr(module.PackedDraw2, "set_chain"):
            s = self.stream
            i64, f64 = _I64, _F64
            table_exponents = np.ascontiguousarray(np.asarray(s.table_exponents, dtype=np.int64).reshape(-1, 4))
            drawer = module.PackedDraw2(
                np.ascontiguousarray(self.draw_fill, dtype=np.bool_).view(np.uint8),
                _contiguous(self.draw_arg, i64), _contiguous(s.kinds, i64), _contiguous(s.modes, i64),
                _contiguous(s.log_q, f64), _contiguous(s.cdf_offset, i64), _contiguous(s.cdf_data, f64),
                int(s.cdf_len), _contiguous(s.table_offset, i64), _contiguous(s.table_size, i64),
                _contiguous(s.table_cdf, f64), table_exponents, *_draw_constants(), isa)
            drawer.set_chain(*chain.groups_of(s).arrays)
            if isinstance(memo, dict):
                memo["_packed_draw2_chain"] = (self.draw_fill, self.draw_arg, isa, drawer)
        self._native_chain_draw = drawer
        return drawer or None

    def _run_native(self, drawer, first, last, rec_lo, rec_hi):
        """_packed_run at q = 2 with the draw pass of `drawer` (PackedDraw2): the same draws and records."""
        stream = self.stream
        plan = stream.plan
        op = plan.op
        n_ops = op.shape[0]
        n_entries = self.draw_fill.shape[0]
        block, cap, shots = stream.block, self.cap, plan.shots
        col0, e0, i0 = first, 0, 0
        while col0 < last:
            end = min(col0 + self.super_block, last)
            n, stop, e_next = drawer.draw(block, col0, end, e0, cap, shots, stream.next_hit, stream.rng,
                                          self.fill_lo, self.events)
            if e_next > 0:
                stop = min(col0 + block, last)
                i1 = int(self.draw_op[e_next]) if e_next < n_entries else n_ops
            else:
                i1 = n_ops
            _packed_apply(op, plan.qa, plan.qb, plan.pa, plan.zf, self.fill_slot, self.live_qudits, self.live_slots,
                          2, self.xl, self.xh, self.zl, self.zh, self.fill_lo, self.fill_hi, self.events, self.order,
                          self.starts, n, rec_lo, rec_hi, (stop - col0 + 63) >> 6, (col0 - first) >> 6, i0, i1)
            if e_next > 0:
                e0, i0 = e_next, i1
            else:
                col0, e0, i0 = stop, 0, 0


_I64, _F64 = np.dtype(np.int64), np.dtype(np.float64)

# sdim._native.packed_run2 (the draw and apply passes of _run_native in one call), set when the
# first PackedDraw2 is made.  _NATIVE_RUN False takes _run_native and the Python-built PackedDraw2
# instead (the same draws and records; the tests compare them).
_PACKED_RUN2 = [None]
_NATIVE_RUN = True


def _contiguous(array, dtype):
    """np.ascontiguousarray(array, dtype=dtype), without the call when array already is one."""
    if type(array) is np.ndarray and array.dtype is dtype and array.flags.c_contiguous and array.ndim:
        return array
    return np.ascontiguousarray(array, dtype=dtype)


# The constant arguments of PackedDraw2 (the geometric-skip tables and ln 2), made whole on first use and then published in one assignment.
_DRAW_CONSTANTS = None


def _draw_constants() -> tuple:
    global _DRAW_CONSTANTS
    constants = _DRAW_CONSTANTS
    if constants is None:
        from . import _geometric as geo
        from .dem_fast import _INV_C, _LN2, _LN_C
        constants = (np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
                     np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2),
                     float(geo._LN2_LO))
        _DRAW_CONSTANTS = constants
    return constants


class PackedTargets:
    """
    The linear detectors or observables of a `_DetectorProgram` (or the measurement records), as
    the packed kernels evaluate them.  Every column must be linear (see `_linear_form`).
    """

    def __init__(self, linear, num_columns: int, q: int):
        self.q = q
        self.num_columns = num_columns
        if linear is None:
            offsets = np.zeros(1, dtype=np.int64)
            rows = coefs = consts = np.zeros(0, dtype=np.int64)
        else:
            offsets, rows, coefs, consts, cols = linear
            if not np.array_equal(cols, np.arange(num_columns)):
                raise ValueError("The packed frame sampler needs every column to be linear.")
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        self.rows = np.ascontiguousarray(rows, dtype=np.int64)
        self.coefs = np.ascontiguousarray(coefs, dtype=np.int64)
        self.consts = np.ascontiguousarray(consts, dtype=np.int64)
        self.zero_flip = np.zeros(num_columns, dtype=np.int64)
        self._scratch = None

    def fresh(self) -> "PackedTargets":
        """The same targets, with scratch of their own."""
        targets = object.__new__(PackedTargets)
        targets.__dict__.update(self.__dict__)
        targets._scratch = None
        return targets

    def words(self, rec_lo, rec_hi, nw):
        """The target words of the first nw words of the records: (lo, hi), (num_columns, nw) uint64."""
        if self._scratch is None or self._scratch[0].shape[1] < nw:
            self._scratch = None
            shape = (self.num_columns, nw)
            self._scratch = (np.empty(shape, dtype=np.uint64),
                             np.empty(shape if self.q == 3 else (1, 1), dtype=np.uint64))
        lo, hi = self._scratch
        _packed_targets(rec_lo, rec_hi, self.q, self.offsets, self.rows, self.coefs, self.consts, nw, lo, hi)
        return lo, hi

    def fill(self, rec_lo, rec_hi, count, out, bit_packed: bool):
        """
        Writes the values of `count` shots into the rows of out (one value per entry, or
        bit-packed): words then write, or sdim._native's packed_fill, which gives the same values.
        """
        if count == 0 or self.num_columns == 0:
            return
        native = _backend._native()
        if native is not None and self.consts.shape[0] == self.num_columns:
            try:
                if native.packed_fill(rec_lo, rec_hi, self.q, self.offsets, self.rows, self.coefs, self.consts,
                                      self.zero_flip, count, out, bit_packed):
                    return
            except TypeError:
                # Arrays of other dtypes or layouts than the native call takes.
                pass
        lo, hi = self.words(rec_lo, rec_hi, (count + 63) >> 6)
        write(lo, hi, self.q, self.zero_flip, count, out, bit_packed)



# The classes that native_setup makes, as defined here.
_SETUP_CLASSES = (PackedFrameShots, PackedTargets)

def _native_write():
    """sdim._native's packed_write2, or None without the extension."""
    from ._backend import _native
    module = _native()
    return None if module is None else getattr(module, "packed_write2", None)


def _isa() -> str:
    from ._backend import native_isa
    return native_isa()


def write(lo, hi, q, flip, count, out, bit_packed: bool):
    """
    Writes `count` shots of the words lo (and hi at q = 3), (columns, words) uint64, plus flip,
    into the rows of out: one value per entry, or bit-packed (uint8, ceil(columns / 8) per row).
    sdim._native writes the same values where it can.
    """
    if (q == 2 and out.dtype == np.uint8 and out.flags.c_contiguous and lo.flags.c_contiguous and out.ndim == 2
            and out.shape[0] >= count and out.shape[1] == ((lo.shape[0] + 7) >> 3 if bit_packed else lo.shape[0])):
        native = _native_write()
        if native is not None:
            native(lo, np.ascontiguousarray(flip, dtype=np.int64), count, out, bit_packed, _isa())
            return
    native = _backend._native()
    if native is not None:
        try:
            if native.packed_write(lo, hi, q, flip, count, out, bit_packed):
                return
        except TypeError:
            # Arrays of other dtypes or layouts than the native call takes.
            pass
    tile_lo = np.empty(64, dtype=np.uint64)
    if bit_packed:
        _pack_rows(lo, flip, count, out, tile_lo)
    elif q == 2 and out.dtype == np.uint8 and out.shape[1] % 8 == 0 and out.flags.c_contiguous:
        _spread_bytes(lo, flip, count, out.view(np.uint64), tile_lo)
    else:
        _spread(lo, hi, q, flip, count, out, tile_lo, np.empty(64, dtype=np.uint64))
