"""
Shots of a stabilizer circuit at odd q that follow one point of a phase space each.

A shot keeps two numbers mod q for each qudit, x and z, instead of a tableau, and the law of its
records is exact (sdim/tableau/PHASE_SPACE.md has the theory).  `PointPlan` compiles a circuit once,
and `PointPlan.run` makes any number of shots from a 64-bit seed.

Compiling
---------
Each coordinate of the point is held as sign * row + constant mod q, for a row of numbers with one
entry per shot.  So most of a circuit costs nothing when it runs:

* H, SWAP and the Paulis only change which row, sign and constant a coordinate has.
* A record is the row, sign and constant of the coordinate it reads.  A row that a record or another
  coordinate still needs is never changed, and the next gate writes a new row instead.
* What nothing reads later, such as the z of a qudit between its M and its RESET, is not computed.

What is left are the steps below: sums of two rows, random rows and noise.

Random numbers
--------------
The shots run in blocks, BLOCK_BITS at a time at q = 3 and BLOCK_INTS otherwise.  Every block has two
generators seeded from (seed, block): xoshiro256** for the noise, and eight interleaved xoshiro256++
for the random rows.  A block thus depends on the seed, its index and its number of shots only, and
not on how the blocks are run.  sdim._native and the numba kernels here give the same bytes.

* At q = 3 a block of at least 64 shots keeps two bits for each entry, in the words of two bit planes.
* Otherwise an entry is an integer, drawn with Lemire's method from 32 random bits.
* The noise gates of one probability share one sequence of trials, gate after gate and shot after
  shot, and geometric gaps lead from hit to hit.  So the cost follows the number of errors.
"""

from __future__ import annotations

import numpy as np

from . import _backend
from ._geometric import _skip_unit
from ._lazy_jit import _kernel

# Shots in a block at q = 3 and at the other q.  Part of what a seed means: changing one changes the shots.
BLOCK_BITS = 512
BLOCK_INTS = 256
# Below this many shots a block at q = 3 holds integers.
MIN_BITS = 64

# The steps of a plan, rows (kind, d, a, b) of int32.
ADD = 0         # row d = row a + row b
SUB = 1         # row d = row a - row b
DRAW = 2        # row d = uniform
ZERO = 3        # row d = 0
COPY = 4        # row d = row a
SCALE = 5       # row d = b * row a
NOISE = 6       # noise gates d .. d + a - 1 of the plan
START = 7       # rows 0 .. 2n - 1 = a random point of the initial tableau

# Slots of the counters of _lower.
_STEPS, _FREE, _ROWS, _RECORDS, _GATES, _PENDING = 0, 1, 2, 3, 4, 5

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_LOW32 = np.uint64(0xFFFFFFFF)


# --------------------------------------------------------------------------
# Compiling


@_kernel
def _liveness(gid, qa, qb, kinds, lx, lz, flags):
    """
    Marks in flags (zeros, one per instruction) which of an instruction's writes something later
    reads.  lx and lz, all True on entry (the last point is read), are the live coordinates of each
    qudit, and on return those of the start.  Bits by gate, in the order that _lower writes them:
    CNOT x_b, z_a; CZ z_a, z_b; P z; MUL x, z; M and RESET the new z; M_X the new x; FEEDBACK x, z;
    N1 x, z; N2 x_a, z_a, x_b, z_b.
    """
    k = kinds.shape[0]
    for i in range(gid.shape[0] - 1, -1, -1):
        g = gid[i]
        a = qa[i]
        b = qb[i]
        f = 0
        if g == 9 or g == 10:
            f = (1 if lx[b] else 0) | (2 if lz[a] else 0)
            if f & 1:
                lx[a] = True
            if f & 2:
                lz[b] = True
        elif g == 11 or g == 12:
            f = (1 if lz[a] else 0) | (2 if lz[b] else 0)
            if f & 1:
                lx[b] = True
            if f & 2:
                lx[a] = True
        elif g == 5 or g == 6:
            t = lx[a]
            lx[a] = lz[a]
            lz[a] = t
        elif g == 7 or g == 8:
            if lz[a]:
                f = 1
                lx[a] = True
        elif g == 13:
            t = lx[a]
            lx[a] = lx[b]
            lx[b] = t
            t = lz[a]
            lz[a] = lz[b]
            lz[b] = t
        elif g == 14 or g == 16:
            f = 1 if lz[a] else 0
            lz[a] = False
            lx[a] = True
        elif g == 15:
            f = 1 if lx[a] else 0
            lx[a] = False
            lz[a] = True
        elif g == 17 or g == 18 or g == 22 or g == 33:
            f = (1 if lx[a] else 0) | (2 if lz[a] else 0)
            if g == 17 or g == 18:
                k -= 1
                kind = kinds[k]
                if kind == 1:           # N1 "f" has no z part, and "p" no x part
                    f &= 1
                elif kind == 2:
                    f &= 2
                if g == 18:
                    f |= (4 if lx[b] else 0) | (8 if lz[b] else 0)
        flags[i] = f


@_kernel
def _emit(steps, cnt, kind, d, a, b):
    k = cnt[_STEPS]
    steps[k, 0] = kind
    steps[k, 1] = d
    steps[k, 2] = a
    steps[k, 3] = b
    cnt[_STEPS] = k + 1


@_kernel
def _flush(steps, cnt):
    """Writes the step of the noise gates that wait for it."""
    first = cnt[_PENDING]
    if first >= 0:
        _emit(steps, cnt, NOISE, first, cnt[_GATES] - first, 0)
        cnt[_PENDING] = -1


@_kernel
def _new_row(refs, free, cnt):
    if cnt[_FREE] > 0:
        cnt[_FREE] -= 1
        r = free[cnt[_FREE]]
    else:
        r = cnt[_ROWS]
        cnt[_ROWS] = r + 1
    refs[r] = 1
    return r


@_kernel
def _release(coord, c, refs, free, cnt):
    """Coordinate c stops using its row, and becomes the constant 0."""
    if coord[c, 1] != 0:
        r = coord[c, 0]
        refs[r] -= 1
        if refs[r] == 0:
            free[cnt[_FREE]] = r
            cnt[_FREE] += 1
    coord[c, 0] = 0
    coord[c, 1] = 0
    coord[c, 2] = 0


@_kernel
def _target_row(coord, c, refs, free, cnt):
    """The row to write the next value of coordinate c in: its own, or a new one if others use that."""
    r = coord[c, 0]
    if refs[r] > 1:
        refs[r] -= 1
        r = _new_row(refs, free, cnt)
        coord[c, 0] = r
    return r


@_kernel
def _lower_add(coord, c, row, sign, const, by, q, refs, free, cnt, steps):
    """Coordinate c gains by * (sign * row + const), for by = 1 or -1."""
    coord[c, 2] = (coord[c, 2] + by * const) % q
    if sign == 0:
        return
    if coord[c, 1] == 0:
        coord[c, 0] = row
        coord[c, 1] = by * sign
        refs[row] += 1
        return
    _flush(steps, cnt)
    old = coord[c, 0]
    kind = ADD if by * sign * coord[c, 1] > 0 else SUB
    _emit(steps, cnt, kind, _target_row(coord, c, refs, free, cnt), old, row)


@_kernel
def _lower_scale(coord, c, by, q, refs, free, cnt, steps):
    coord[c, 2] = coord[c, 2] * by % q
    if coord[c, 1] == 0 or by == 1:
        return
    if by == q - 1:
        coord[c, 1] = -coord[c, 1]
        return
    _flush(steps, cnt)
    old = coord[c, 0]
    _emit(steps, cnt, SCALE, _target_row(coord, c, refs, free, cnt), old, by)


@_kernel
def _lower_draw(coord, c, live, refs, free, cnt, steps):
    _release(coord, c, refs, free, cnt)
    if live:
        _flush(steps, cnt)
        r = _new_row(refs, free, cnt)
        coord[c, 0] = r
        coord[c, 1] = 1
        _emit(steps, cnt, DRAW, r, 0, 0)


@_kernel
def _lower_record(coord, c, refs, cnt, records):
    k = cnt[_RECORDS]
    for j in range(3):
        records[k, j] = coord[c, j]
    if coord[c, 1] != 0:
        refs[coord[c, 0]] += 1
    cnt[_RECORDS] = k + 1


@_kernel
def _lower_noise(coord, c, part, refs, free, noisy, cnt, steps, gates):
    """
    Gives coordinate c a row of its own and notes it as the given part of the next noise gate.  The
    step that fills a new row goes before the noise gates that wait, unless one of them changes the
    new row or the one it copies.  noisy[r] is 1 + the last noise gate that changes row r.
    """
    k = cnt[_GATES]
    if coord[c, 1] == 0:
        r = _new_row(refs, free, cnt)
        if noisy[r] > cnt[_PENDING]:
            _flush(steps, cnt)
        _emit(steps, cnt, ZERO, r, 0, 0)
        coord[c, 0] = r
        coord[c, 1] = 1
    elif refs[coord[c, 0]] > 1:
        old = coord[c, 0]
        r = _target_row(coord, c, refs, free, cnt)
        if noisy[r] > cnt[_PENDING] or noisy[old] > cnt[_PENDING]:
            _flush(steps, cnt)
        _emit(steps, cnt, COPY, r, old, 0)
    noisy[coord[c, 0]] = k + 1
    gates[k, 1 + 2 * part] = coord[c, 0]
    gates[k, 2 + 2 * part] = coord[c, 1]


@_kernel
def _lower(gid, qa, qb, pa, pb, flags, modes, q, start, lx, lz, coord, refs, free, noisy, steps, records, gates, cnt):
    """
    Writes the steps of a circuit (see _liveness for flags, lx and lz).

    Args:
        gid, qa, qb: The gates and their qudits.
        pa, pb: MUL: the scalar and its inverse.  FEEDBACK: the units of x and z, with the record in qb.
        modes: The mode of each noise gate (see sdim.program.NoiseModel).
        start (bool): Whether the shots start from an initial tableau, with its constants in
            coord[:, 2], and not from |0...0>.
        coord: (2n, 3) int64, the row, sign and constant of x and z of each qudit.  On return, those
            of the last point.
        refs, free, noisy: Scratch, zeros, one int64 for each possible row (2n + records).
        steps: (capacity, 4) int32.
        records: (records, 3) int64, the row, sign and constant of each record.
        gates: (noise gates, 9) int64: the gate's index in the noise model, then the row (-1 for a
            part that nothing reads) and sign of x_a, z_a, x_b and z_b.  Gates that never fire or
            change nothing are left out.
        cnt: The counters, zeros but for -1 in _PENDING.
    """
    n = lx.shape[0]
    half = (q + 1) // 2
    if start:
        for c in range(2 * n):
            coord[c, 0] = _new_row(refs, free, cnt)
            coord[c, 1] = 1
        _emit(steps, cnt, START, 0, 0, 0)
    else:
        for a in range(n):
            _lower_draw(coord, 2 * a + 1, lz[a], refs, free, cnt, steps)
    k = -1
    for i in range(gid.shape[0]):
        g = gid[i]
        f = flags[i]
        a = qa[i]
        xa = 2 * a
        za = xa + 1
        if g == 9 or g == 10:
            b = qb[i]
            by = 1 if g == 9 else -1
            if f & 1:
                _lower_add(coord, 2 * b, coord[xa, 0], coord[xa, 1], coord[xa, 2], by, q, refs, free, cnt, steps)
            if f & 2:
                zb = 2 * b + 1
                _lower_add(coord, za, coord[zb, 0], coord[zb, 1], coord[zb, 2], -by, q, refs, free, cnt, steps)
        elif g == 17 or g == 18:
            k += 1
            if f == 0 or modes[k] == 0:
                continue
            m = cnt[_GATES]
            gates[m, 0] = k
            for part in range(4):
                gates[m, 1 + 2 * part] = -1
                gates[m, 2 + 2 * part] = 1
                if f & (1 << part):
                    c = xa + part if part < 2 else 2 * qb[i] + part - 2
                    _lower_noise(coord, c, part, refs, free, noisy, cnt, steps, gates)
            if cnt[_PENDING] < 0:
                cnt[_PENDING] = m
            cnt[_GATES] = m + 1
        elif g == 14 or g == 16:
            _lower_record(coord, xa, refs, cnt, records)
            if g == 16:
                _release(coord, xa, refs, free, cnt)
            _lower_draw(coord, za, f & 1, refs, free, cnt, steps)
        elif g == 15:
            _lower_record(coord, za, refs, cnt, records)
            _lower_draw(coord, xa, f & 1, refs, free, cnt, steps)
        elif g == 5 or g == 6:
            # H: (x, z) -> (-z, x).  Its inverse: (x, z) -> (z, -x).
            to_x = -1 if g == 5 else 1
            r, s, v = coord[xa, 0], coord[xa, 1], coord[xa, 2]
            coord[xa, 0] = coord[za, 0]
            coord[xa, 1] = to_x * coord[za, 1]
            coord[xa, 2] = to_x * coord[za, 2] % q
            coord[za, 0] = r
            coord[za, 1] = -to_x * s
            coord[za, 2] = -to_x * v % q
        elif g == 7 or g == 8:
            if f:
                by = 1 if g == 7 else -1
                _lower_add(coord, za, coord[xa, 0], coord[xa, 1], (coord[xa, 2] - half) % q, by, q, refs, free,
                           cnt, steps)
        elif g == 11 or g == 12:
            xb = 2 * qb[i]
            by = 1 if g == 11 else -1
            if f & 1:
                _lower_add(coord, za, coord[xb, 0], coord[xb, 1], coord[xb, 2], by, q, refs, free, cnt, steps)
            if f & 2:
                _lower_add(coord, xb + 1, coord[xa, 0], coord[xa, 1], coord[xa, 2], by, q, refs, free, cnt, steps)
        elif g == 13:
            xb = 2 * qb[i]
            for part in range(2):
                for j in range(3):
                    v = coord[xa + part, j]
                    coord[xa + part, j] = coord[xb + part, j]
                    coord[xb + part, j] = v
        elif g == 1:
            coord[xa, 2] = (coord[xa, 2] + 1) % q
        elif g == 2:
            coord[xa, 2] = (coord[xa, 2] - 1) % q
        elif g == 3:
            coord[za, 2] = (coord[za, 2] + 1) % q
        elif g == 4:
            coord[za, 2] = (coord[za, 2] - 1) % q
        elif g == 22:
            if f & 1:
                _lower_scale(coord, xa, pa[i], q, refs, free, cnt, steps)
            if f & 2:
                _lower_scale(coord, za, pb[i], q, refs, free, cnt, steps)
        elif g == 33:
            r = qb[i]
            for part in range(2):
                by = pa[i] if part == 0 else pb[i]
                if by != 0 and f & (1 << part):
                    _lower_add(coord, xa + part, records[r, 0], records[r, 1], records[r, 2], by, q, refs, free,
                               cnt, steps)
    _flush(steps, cnt)


@_kernel
def _classes(gates, modes, log_q, table, class_of, class_log, class_start, members):
    """
    Groups the noise gates of a plan that fire at random by their log(1 - p), in the order each value
    first appears, and returns the number of groups.  class_of[k] is the group of gate k, or -1 for a
    gate that draws in every shot, and members[class_start[c]:class_start[c + 1]] the gates of group c.
    table is a scratch of -1, a power of two and at least twice the number of gates.
    """
    mask = np.uint64(table.shape[0] - 1)
    groups = 0
    for k in range(gates.shape[0]):
        m = gates[k, 0]
        if modes[m] != 2:
            class_of[k] = -1
            continue
        value = log_q[m]
        # The number itself as the hash: its fraction bits, scaled to an integer.
        h = np.uint64(np.int64(value * -1048576.0) & 0x3FFFFFFFFFFFFF) * _GAMMA
        pos = np.int64((h >> np.uint64(29)) & mask)
        while table[pos] >= 0 and class_log[table[pos]] != value:
            pos = np.int64(np.uint64(pos + 1) & mask)
        if table[pos] < 0:
            table[pos] = groups
            class_log[groups] = value
            class_start[groups] = 0
            groups += 1
        class_of[k] = table[pos]
        class_start[table[pos]] += 1
    total = 0
    for c in range(groups):
        size = class_start[c]
        class_start[c] = total
        total += size
    class_start[groups] = total
    for k in range(gates.shape[0]):
        c = class_of[k]
        if c >= 0:
            members[class_start[c]] = k
            class_start[c] += 1
    for c in range(groups, 0, -1):
        class_start[c] = class_start[c - 1]
    if groups:
        class_start[0] = 0
    return groups


# --------------------------------------------------------------------------
# Random numbers


@_kernel
def _mix(x):
    x = x + _GAMMA
    x = (x ^ (x >> np.uint64(30))) * _M1
    x = (x ^ (x >> np.uint64(27))) * _M2
    return x ^ (x >> np.uint64(31))


@_kernel
def _seed_block(seed, block, noise, fill):
    """Seeds a block's generators: noise (4 words) and fill, (4, 8), generator j in column j."""
    x = _mix(_mix(seed) + np.uint64(block))
    for i in range(4):
        noise[i] = _mix(x)
        x = x + _GAMMA
    for j in range(8):
        for i in range(4):
            fill[i, j] = _mix(x)
            x = x + _GAMMA


@_kernel
def _next(state):
    """The next output of xoshiro256**."""
    s0, s1, s2, s3 = state[0], state[1], state[2], state[3]
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    state[0], state[1], state[2], state[3] = s0, s1, s2, s3
    return result


@_kernel
def _unit(state):
    """Uniform in [0, 1) with 53 random bits."""
    return np.float64(_next(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@_kernel
def _below(state, m):
    """Exactly uniform in [0, m), for 1 <= m < 2**32."""
    mm = np.uint64(m)
    threshold = (np.uint64(0x100000000) - mm) % mm
    while True:
        product = (_next(state) >> np.uint64(32)) * mm
        if (product & _LOW32) >= threshold:
            return np.int64(product >> np.uint64(32))


@_kernel
def _next_trial(state, log_keep, t, limit):
    """The first trial after t that hits, or limit if none below limit does."""
    room = limit - 1 - t
    gap = _skip_unit(1.0 - _unit(state), log_keep, room)
    if gap >= room:
        return limit
    return t + 1 + np.int64(gap)


@_kernel
def _fill_step(fill, out):
    """The next eight words of the xoshiro256++ generators."""
    for j in range(8):
        s0, s1, s2, s3 = fill[0, j], fill[1, j], fill[2, j], fill[3, j]
        r = s0 + s3
        out[j] = ((r << np.uint64(23)) | (r >> np.uint64(41))) + s0
        t = s1 << np.uint64(17)
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
        fill[0, j], fill[1, j], fill[2, j], fill[3, j] = s0, s1, s2, s3


@_kernel
def _fill_word(fill, buffer, used):
    """The words of _fill_step one after the other.  used[0] is how many of buffer were taken."""
    if used[0] == 8:
        _fill_step(fill, buffer)
        used[0] = 0
    w = buffer[used[0]]
    used[0] += 1
    return w


@_kernel
def _draw_ints(fill, buffer, used, q, row):
    """
    A row of uniform integers in [0, q): entries 2i and 2i + 1 from the low and high half of word i,
    and then a new word for each rejected entry in turn, until one is accepted.
    """
    width = row.shape[0]
    qq = np.uint64(q)
    threshold = (np.uint64(0x100000000) - qq) % qq
    for s in range(0, width, 2):
        w = _fill_word(fill, buffer, used)
        for j in range(2):
            if s + j < width:
                product = ((w >> np.uint64(32 * j)) & _LOW32) * qq
                row[s + j] = np.int64(product >> np.uint64(32)) if (product & _LOW32) >= threshold else -1
    for s in range(width):
        while row[s] < 0:
            product = (_fill_word(fill, buffer, used) & _LOW32) * qq
            if (product & _LOW32) >= threshold:
                row[s] = np.int64(product >> np.uint64(32))


@_kernel
def _draw_bits(fill, buffer, lo, hi):
    """
    A row of uniform entries 0, 1 and 2 in two bit planes, eight words at a time.  Each entry takes a
    bit of two words, and all eight words draw again for the entries that came out as 3 until none is left.
    """
    a, b, redo = buffer[1], buffer[2], buffer[3]
    for start in range(0, lo.shape[0], 8):
        count = min(8, lo.shape[0] - start)
        for j in range(8):
            redo[j] = ~np.uint64(0)
        for j in range(count):
            lo[start + j] = 0
            hi[start + j] = 0
        left = ~np.uint64(0)
        while left != 0:
            _fill_step(fill, a)
            _fill_step(fill, b)
            left = np.uint64(0)
            for j in range(8):
                bad = a[j] & b[j] & redo[j]
                if j < count:
                    lo[start + j] |= a[j] & redo[j] & ~bad
                    hi[start + j] |= b[j] & redo[j] & ~bad
                redo[j] = bad
                left |= bad


# --------------------------------------------------------------------------
# Running


@_kernel
def _add_entry(ints, planes, bits, row, sign, s, e, q):
    """Adds sign * e, for e in [0, q), to entry s of a row, and nothing for row -1."""
    if row < 0 or e == 0:
        return
    if sign < 0:
        e = q - e
    if bits:
        w = s >> 6
        j = np.uint64(s & 63)
        one = np.uint64(1) << j
        v = np.int64((planes[row, 0, w] >> j) & np.uint64(1)) + 2 * np.int64((planes[row, 1, w] >> j) & np.uint64(1))
        v = (v + e) % 3
        planes[row, 0, w] = (planes[row, 0, w] & ~one) | (np.uint64(v & 1) << j)
        planes[row, 1, w] = (planes[row, 1, w] & ~one) | (np.uint64(v >> 1) << j)
    else:
        v = ints[row, s] + e
        ints[row, s] = v - q if v >= q else v


@_kernel
def _noise_hit(ints, planes, bits, gates, k, s, q, noise, kinds, table_offset, table_size, table_cdf,
               table_exponents):
    """
    Draws the Pauli of an error of noise gate k in shot s and applies it.  It draws every exponent of
    the gate, also of the parts that nothing reads.
    """
    m = gates[k, 0]
    kind = kinds[m]
    x1 = z1 = x2 = z2 = np.int64(0)
    if kind == 0:                       # N1 "d"
        while x1 == 0 and z1 == 0:
            x1 = _below(noise, q)
            z1 = _below(noise, q)
    elif kind == 1:
        x1 = 1 + _below(noise, q - 1)
    elif kind == 2:
        z1 = 1 + _below(noise, q - 1)
    elif kind == 5 or kind == 6:        # pauli_probs, with or without class keys
        u = _unit(noise)
        lo = table_offset[m]
        hi = lo + table_size[m] - 1
        while lo < hi:                  # the first entry whose cumulative probability is above u
            mid = (lo + hi) >> 1
            if table_cdf[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        x1, z1, x2, z2 = table_exponents[lo, 0], table_exponents[lo, 1], table_exponents[lo, 2], table_exponents[lo, 3]
        if kind == 6:
            if x1 != 0:
                x1 = 1 + _below(noise, q - 1)
            if z1 != 0:
                z1 = 1 + _below(noise, q - 1)
            if x2 != 0:
                x2 = 1 + _below(noise, q - 1)
            if z2 != 0:
                z2 = 1 + _below(noise, q - 1)
    else:                               # N2 with prob
        while x1 == 0 and z1 == 0 and x2 == 0 and z2 == 0:
            x1 = _below(noise, q)
            z1 = _below(noise, q)
            x2 = _below(noise, q)
            z2 = _below(noise, q)
    _add_entry(ints, planes, bits, gates[k, 1], gates[k, 2], s, x1, q)
    _add_entry(ints, planes, bits, gates[k, 3], gates[k, 4], s, z1, q)
    _add_entry(ints, planes, bits, gates[k, 5], gates[k, 6], s, x2, q)
    _add_entry(ints, planes, bits, gates[k, 7], gates[k, 8], s, z2, q)


@_kernel
def _noise_listed(ints, planes, bits, gates, k, s, q, noise, cdf, offset, size):
    """Draws the Pauli of an N2 gate with prob_dist in shot s: entry x1 z1 x2 z2 in base q of its list."""
    u = _unit(noise)
    lo = np.int64(0)
    hi = np.int64(size - 1)
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf[offset + mid] > u:
            hi = mid
        else:
            lo = mid + 1
    for part in range(3, -1, -1):
        _add_entry(ints, planes, bits, gates[k, 1 + 2 * part], gates[k, 2 + 2 * part], s, lo % q, q)
        lo //= q


@_kernel
def _start_rows(ints, planes, bits, width, q, stabilizers, fill, buffer, used, spare):
    """Rows 0 .. 2n - 1 = a uniform combination of the stabilizers, (n, 2n), with row `spare` as scratch."""
    n, coords = stabilizers.shape
    words = (width + 63) >> 6
    for c in range(coords):
        if bits:
            for w in range(words):
                planes[c, 0, w] = 0
                planes[c, 1, w] = 0
        else:
            for s in range(width):
                ints[c, s] = 0
    for i in range(n):
        if bits:
            _draw_bits(fill, buffer, planes[spare, 0, :words], planes[spare, 1, :words])
        else:
            _draw_ints(fill, buffer[0], used, q, ints[spare, :width])
        for c in range(coords):
            by = stabilizers[i, c]
            if by == 0:
                continue
            if bits:
                _add_planes(planes, c, c, spare, by == 2, words)
            else:
                for s in range(width):
                    ints[c, s] = (ints[c, s] + by * ints[spare, s]) % q


@_kernel
def _add_planes(planes, d, a, b, minus, words):
    first = 1 if minus else 0           # -b swaps the planes of b
    for w in range(words):
        a0, a1 = planes[a, 0, w], planes[a, 1, w]
        b0, b1 = planes[b, first, w], planes[b, 1 - first, w]
        t = (a0 | b1) ^ (a1 | b0)
        planes[d, 0, w] = (a1 | b1) ^ t
        planes[d, 1, w] = (a0 | b0) ^ t


@_kernel
def _run_block(ints, planes, bits, width, q, steps, gates, class_of, class_log, class_start, members, cursor,
               kinds, modes, table_offset, table_size, table_cdf, table_exponents, cdf_offset, cdf_data,
               stabilizers, noise, fill, buffer, used, spare):
    """Runs the steps of a plan on one block.  cursor[c] is the next trial of group c that hits."""
    words = (width + 63) >> 6
    used[0] = 8
    for c in range(class_log.shape[0]):
        cursor[c] = _next_trial(noise, class_log[c], np.int64(-1), (class_start[c + 1] - class_start[c]) * width)
    for i in range(steps.shape[0]):
        kind = steps[i, 0]
        d, a, b = steps[i, 1], steps[i, 2], steps[i, 3]
        if kind == NOISE:
            for k in range(d, d + a):
                c = class_of[k]
                if c >= 0:
                    first = class_start[c]
                    limit = (class_start[c + 1] - first) * width
                    while cursor[c] < limit and members[first + cursor[c] // width] == k:
                        _noise_hit(ints, planes, bits, gates, k, cursor[c] % width, q, noise, kinds, table_offset,
                                   table_size, table_cdf, table_exponents)
                        cursor[c] = _next_trial(noise, class_log[c], cursor[c], limit)
                elif modes[gates[k, 0]] == 1:
                    for s in range(width):
                        _noise_hit(ints, planes, bits, gates, k, s, q, noise, kinds, table_offset, table_size,
                                   table_cdf, table_exponents)
                else:
                    for s in range(width):
                        _noise_listed(ints, planes, bits, gates, k, s, q, noise, cdf_data,
                                      cdf_offset[gates[k, 0]], q * q * q * q)
        elif kind == START:
            _start_rows(ints, planes, bits, width, q, stabilizers, fill, buffer, used, spare)
        elif bits:
            if kind <= SUB:
                _add_planes(planes, d, a, b, kind == SUB, words)
            elif kind == DRAW:
                _draw_bits(fill, buffer, planes[d, 0, :words], planes[d, 1, :words])
            else:                       # ZERO and COPY: a scale mod 3 is a sign
                for w in range(words):
                    planes[d, 0, w] = planes[a, 0, w] if kind == COPY else np.uint64(0)
                    planes[d, 1, w] = planes[a, 1, w] if kind == COPY else np.uint64(0)
        elif kind == ADD:
            for s in range(width):
                v = ints[a, s] + ints[b, s]
                ints[d, s] = v - q if v >= q else v
        elif kind == SUB:
            for s in range(width):
                v = ints[a, s] - ints[b, s]
                ints[d, s] = v + q if v < 0 else v
        elif kind == DRAW:
            _draw_ints(fill, buffer[0], used, q, ints[d, :width])
        elif kind == ZERO:
            for s in range(width):
                ints[d, s] = 0
        elif kind == COPY:
            for s in range(width):
                ints[d, s] = ints[a, s]
        else:
            for s in range(width):
                ints[d, s] = ints[a, s] * np.int64(b) % q


@_kernel
def _value(ints, planes, bits, forms, r, s, q):
    """sign * row + constant mod q of form r in shot s."""
    v = forms[r, 2]
    sign = forms[r, 1]
    if sign != 0:
        row = forms[r, 0]
        if bits:
            w = s >> 6
            j = np.uint64(s & 63)
            e = np.int64((planes[row, 0, w] >> j) & np.uint64(1)) + 2 * np.int64((planes[row, 1, w] >> j) & np.uint64(1))
        else:
            e = ints[row, s]
        v += e if sign > 0 else q - e
        if v >= q:
            v -= q
    return v


@_kernel
def _run(q, seed, first, last, shots, block, ints, planes, steps, gates, class_of, class_log, class_start, members,
         cursor, kinds, modes, table_offset, table_size, table_cdf, table_exponents, cdf_offset, cdf_data,
         stabilizers, noise, fill, buffer, used, records, coord, point, out):
    """
    Shots first .. last - 1 of a call of `shots`, with their records in the rows of out.  first is a
    multiple of the block.  The last point of shot shots - 1 goes to point, if the range holds it.
    """
    spare = max(ints.shape[0], planes.shape[0]) - 1
    for start in range(first, last, block):
        width = min(block, shots - start)
        bits = block == BLOCK_BITS and width >= MIN_BITS
        _seed_block(seed, start // block, noise, fill)
        _run_block(ints, planes, bits, width, q, steps, gates, class_of, class_log, class_start, members, cursor,
                   kinds, modes, table_offset, table_size, table_cdf, table_exponents, cdf_offset, cdf_data,
                   stabilizers, noise, fill, buffer, used, spare)
        for s in range(min(width, last - start)):
            for r in range(records.shape[0]):
                out[start - first + s, r] = _value(ints, planes, bits, records, r, s, q)
        if start + width == shots:
            for c in range(coord.shape[0]):
                point[c] = _value(ints, planes, bits, coord, c, width - 1, q)


def _compile(q, n, gid, qa, qb, pa, pb, kinds, modes, log_q, start, coord, steps, records, gates, class_of,
             class_log, class_start, members) -> tuple:
    """
    Compiles a circuit into arrays with room for it (see PointPlan), and returns the number of steps,
    rows, noise gates and groups in them.  sdim._native's point_compile fills the same arrays.
    """
    lx = np.ones(n, dtype=np.bool_)
    lz = np.ones(n, dtype=np.bool_)
    flags = np.zeros(gid.shape[0], dtype=np.int64)
    _liveness(gid, qa, qb, kinds[:gates.shape[0]], lx, lz, flags)
    refs, free, noisy = np.zeros((3, 2 * n + records.shape[0]), dtype=np.int64)
    cnt = np.zeros(6, dtype=np.int64)
    cnt[_PENDING] = -1
    _lower(gid, qa, qb, pa, pb, flags, modes, q, start, lx, lz, coord, refs, free, noisy, steps, records, gates, cnt)
    count = int(cnt[_GATES])
    table = np.full(1 << (2 * count).bit_length(), -1, dtype=np.int64)
    with np.errstate(over="ignore"):
        groups = _classes(gates[:count], modes, log_q, table, class_of, class_log, class_start, members)
    return int(cnt[_STEPS]), int(cnt[_ROWS]), count, int(groups)


def _as(array, dtype=np.int64):
    return np.ascontiguousarray(array, dtype=dtype)


class PointPlan:
    """
    A circuit compiled for `run`.  The arrays are not checked again: qudit indices must be in
    [0, n), the scalars of MUL must have inverses, and FEEDBACK must read an earlier record.

    Args:
        q (int): An odd number below 2**31, prime or not.
        n (int): The number of qudits.
        gid, qa, qb, pa, pb: The gates (see _lower).
        noise (tuple | None): (kinds, modes, log_q, cdf_offset, cdf_data, table_offset, table_size,
            table_cdf, table_exponents) of the noise gates, as in sdim.program.NoiseModel.
        start (tuple | None): (stabilizers, constants) of the initial state, from `tableau_points`,
            or None for |0...0>.
    """

    def __init__(self, q, n, gid, qa, qb, pa, pb, noise=None, start=None):
        if not 2 < q < 2 ** 31 or q % 2 == 0:
            raise ValueError(f"The phase space method needs an odd dimension from 3 to 2**31 - 1, not {q}.")
        self.q, self.n = int(q), int(n)
        gid, qa, qb, pa, pb = (_as(column) for column in (gid, qa, qb, pa, pb))
        if noise is None:
            i, f = np.zeros(0, dtype=np.int64), np.zeros(0)
            noise = (i, i, f, i, f, i, i, f, np.zeros((0, 4), dtype=np.int64))
        (self.kinds, self.modes, log_q, self.cdf_offset, self.cdf_data, self.table_offset, self.table_size,
         self.table_cdf, self.table_exponents) = noise
        num_noise = int(np.count_nonzero((gid == 17) | (gid == 18)))
        num_records = int(np.count_nonzero((gid >= 14) & (gid <= 16)))
        if num_noise > self.kinds.shape[0]:
            raise ValueError(f"The circuit has {num_noise} noise gates and the noise model {self.kinds.shape[0]}.")
        self.coord = np.zeros((2 * self.n, 3), dtype=np.int64)
        self.stabilizers = np.zeros((0, 2 * self.n), dtype=np.int64)
        if start is not None:
            self.stabilizers = _as(start[0])
            self.coord[:, 2] = start[1]
        steps = np.empty((2 * self.n + 2 + 3 * gid.shape[0] + 2 * num_noise, 4), dtype=np.int32)
        self.records = np.zeros((num_records, 3), dtype=np.int64)
        gates = np.empty((num_noise, 9), dtype=np.int64)
        class_of = np.empty(num_noise, dtype=np.int64)
        class_log = np.empty(num_noise)
        class_start = np.zeros(num_noise + 1, dtype=np.int64)
        members = np.empty(num_noise, dtype=np.int64)
        native = _backend._native()
        compiled = _compile if native is None else native.point_compile
        num_steps, self.rows, count, groups = compiled(
            self.q, self.n, gid, qa, qb, pa, pb, self.kinds, self.modes, log_q, start is not None, self.coord, steps,
            self.records, gates, class_of, class_log, class_start, members)
        # Copies, so that a kept plan doesn't hold the room for the largest one.
        self.steps = steps[:num_steps].copy()
        self.gates = gates[:count].copy()
        self.class_of = class_of[:count].copy()
        self.class_log = class_log[:groups].copy()
        self.class_start = class_start[:groups + 1].copy()
        self.members = members[:self.class_start[-1]].copy()

    @property
    def block(self) -> int:
        """Shots in a block.  A range of shots starts at a multiple of it."""
        return BLOCK_BITS if self.q == 3 else BLOCK_INTS

    def run(self, seed: int, shots: int, first: int = 0, last: int | None = None, out=None) -> tuple:
        """
        Shots first .. last - 1 of the `shots` that a seed in [0, 2**64) stands for.

        Args:
            seed (int): The seed.
            shots (int): The shots of the whole call.  The last block's draws depend on it.
            first (int): A multiple of `block`.
            last (int | None): A multiple of `block`, or shots, the default.
            out (np.ndarray | None): Where the records go, (last - first, records).  int64 if None.

        Returns:
            tuple: out, and the point (x_0, z_0, x_1, ...) after shot shots - 1, or None if the
            range does not reach it.
        """
        last = shots if last is None else last
        block = self.block
        if not 0 <= first <= last <= shots or (first != last and (first % block or (last != shots and last % block))):
            raise ValueError(f"Cannot run shots {first} to {last} of {shots} in blocks of {block}.")
        if out is None:
            out = np.empty((last - first, self.records.shape[0]), dtype=np.int64)
        elif out.shape != (last - first, self.records.shape[0]):
            raise ValueError(f"The records need shape {(last - first, self.records.shape[0])}, not {out.shape}.")
        point = np.zeros(2 * self.n, dtype=np.int64)
        native = _backend._native()
        if last > first and native is not None:
            from .frame_packed import _draw_constants
            native.point_run(self.q, seed, first, last, shots, block, self.rows, self.steps, self.gates, self.class_of,
                             self.class_log, self.class_start, self.members, self.kinds, self.modes,
                             self.table_offset, self.table_size, self.table_cdf, self.table_exponents,
                             self.cdf_offset, self.cdf_data, self.stabilizers, self.records, self.coord, point, out,
                             *_draw_constants(), _backend.native_isa())
        elif last > first:
            width = min(block, shots)
            rows = self.rows + 1            # one more for START
            # At q = 3 the last block can hold integers when the others hold bits.
            short = block != BLOCK_BITS or 0 < shots % block < MIN_BITS
            ints = np.empty((rows if short else 0, width if block != BLOCK_BITS else MIN_BITS), dtype=np.int64)
            planes = np.empty((rows if block == BLOCK_BITS and width >= MIN_BITS else 0, 2, (width + 63) >> 6),
                              dtype=np.uint64)
            with np.errstate(over="ignore"):
                _run(self.q, np.uint64(seed), first, last, shots, block, ints, planes, self.steps, self.gates,
                     self.class_of, self.class_log, self.class_start, self.members,
                     np.zeros(self.class_log.shape[0], dtype=np.int64), self.kinds, self.modes, self.table_offset,
                     self.table_size, self.table_cdf, self.table_exponents, self.cdf_offset, self.cdf_data,
                     self.stabilizers, np.zeros(4, dtype=np.uint64), np.zeros((4, 8), dtype=np.uint64),
                     np.zeros((4, 8), dtype=np.uint64), np.zeros(1, dtype=np.int64), self.records, self.coord,
                     point, out)
        return out, point if last == shots and last > first else None


def _dot(a, b, q: int):
    """a @ b mod q for int64 matrices with entries in [0, q), q < 2**31: exact, in two halves of a."""
    return ((((a >> 16) @ b) % q << 16) + (a & 0xFFFF) @ b) % q


def _generators(x_block, z_block, q: int):
    """Generators in the columns of a tableau's blocks as the rows of (a, b) mod q."""
    return _as(x_block).T % q, _as(z_block).T % q


def tableau_points(tableau) -> tuple:
    """
    The points of the state of an ExtendedTableau, for PointPlan.

    Returns:
        tuple: (stabilizers, constants) in the order x_0, z_0, x_1, ...: the points are the constants
            plus any combination of the rows.

    Raises:
        ValueError: If the commutator of a destabilizer i and a stabilizer j is not 1 for i = j and
            0 otherwise.
    """
    q, n = tableau.dimension, tableau.num_qudits
    a, b = _generators(tableau.x_block, tableau.z_block, q)
    da, db = _generators(tableau.destab_x_block, tableau.destab_z_block, q)
    if ((_dot(da, b.T, q) - _dot(db, a.T, q) - np.eye(n, dtype=np.int64)) % q).any():
        raise ValueError("The destabilizers of the initial tableau don't pair with its stabilizers.")
    factors = (_half_products(a, b, q) - _as(tableau.phase_vector)) % q
    stabilizers = np.empty((n, 2 * n), dtype=np.int64)
    stabilizers[:, 0::2], stabilizers[:, 1::2] = a, b
    constants = np.empty(2 * n, dtype=np.int64)
    constants[0::2], constants[1::2] = _dot(factors, da, q), _dot(factors, db, q)
    return stabilizers, constants


def _half_products(a, b, q: int):
    """a_i . b_i / 2 mod q for each row i."""
    return (a * b % q).sum(axis=1) % q * ((q + 1) // 2) % q


def weyl_phases(x_block, z_block, point, q: int):
    """The same for the generators of a WeylTableau: the values b x - a z of its Weyl operators."""
    a, b = _generators(x_block, z_block, q)
    return (_dot(b, point[0::2], q) - _dot(a, point[1::2], q)) % q


def tableau_phases(x_block, z_block, point, q: int):
    """The phase vector that makes stabilizers with these blocks hold at a point (PHASE_SPACE.md, section 6)."""
    a, b = _generators(x_block, z_block, q)
    return (_half_products(a, b, q) - _dot(b, point[0::2], q) + _dot(a, point[1::2], q)) % q


def compile_ir(ir_array, n: int, q: int, noise_model=None, start=None) -> PointPlan:
    """
    The PointPlan of the IR and the noise model of sdim.program.Program._build_ir, whose checks of
    the gates and the noise it repeats, since the kernels don't check.  Its columns also take FEEDBACK
    (gate 33): the record, counting RESET, in target_index and x + 3 z in scalar, for units x and z in
    -1, 0 and 1.

    Raises:
        ValueError: If q is not an odd number below 2**31, a gate is not a Clifford gate of
            PHASE_SPACE.md, a scalar has no inverse mod q or the noise model is not valid.
        IndexError: If a gate is on a qudit outside [-n, n), or the noise model is too short.
    """
    from .program import _table_arrays

    q, n = int(q), int(n)
    gid = np.asarray(ir_array["gate_id"], dtype=np.int64)
    # Annotations (19 - 21, 34, 35) and I do nothing.
    keep = np.flatnonzero((gid != 0) & ((gid < 19) | (gid > 21)) & (gid != 34) & (gid != 35))
    gid = gid[keep]
    known = ((gid >= 1) & (gid <= 18)) | (gid == 22) | (gid == 33)
    if not known.all():
        raise ValueError(f"The phase space method has no rule for gate id {int(gid[np.argmin(known)])}.")
    qa, qb, scalar = (np.asarray(ir_array[name], dtype=np.int64)[keep]
                      for name in ("qudit_index", "target_index", "scalar"))
    two = ((gid >= 9) & (gid <= 13)) | (gid == 18)
    for name, index, used in (("qudit", qa, np.ones(gid.shape[0], dtype=bool)), ("target", qb, two)):
        bad = used & ((index < -n) | (index >= n))
        if bad.any():
            k = int(np.argmax(bad))
            raise IndexError(f"Gate {int(gid[k])} has {name} index {int(index[k])} outside {n} qudits.")
        index[used & (index < 0)] += n
    if (two & (qa == qb)).any():
        raise ValueError(f"Gate {int(gid[np.argmax(two & (qa == qb))])} has the same qudit twice.")
    pa = np.zeros(gid.shape[0], dtype=np.int64)
    pb = np.zeros(gid.shape[0], dtype=np.int64)
    for k in np.flatnonzero(gid == 22).tolist():
        pa[k] = int(scalar[k]) % q
        pb[k] = pow(int(pa[k]), -1, q)
    feedback = np.flatnonzero(gid == 33)
    if feedback.shape[0]:
        earlier = np.cumsum((gid >= 14) & (gid <= 16))
        if ((qb < 0) | (qb >= earlier))[feedback].any() or (np.abs(scalar[feedback]) > 4).any():
            raise ValueError("FEEDBACK needs an earlier record, and units in -1, 0 and 1.")
        pb[feedback] = (scalar[feedback] + 1) // 3
        pa[feedback] = scalar[feedback] - 3 * pb[feedback]

    noise = None
    count = int(np.count_nonzero((gid == 17) | (gid == 18)))
    if count:
        if noise_model is None:
            raise ValueError("The circuit has noise gates, so it needs a noise model.")
        if len(noise_model.kind) < count:
            raise IndexError(f"The noise model describes {len(noise_model.kind)} noise gates, "
                             f"but the circuit has {count}.")
        kinds, modes = _as(noise_model.kind), _as(noise_model.mode)
        noise = (kinds, modes, _as(noise_model.log_q, np.float64), _as(noise_model.cdf_offset),
                 _as(noise_model.cdf_data, np.float64), *_table_arrays(noise_model, kinds, modes, q))
    return PointPlan(q, n, gid, qa, qb, pa, pb, noise, start)
