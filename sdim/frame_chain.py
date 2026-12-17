"""
The chain stream of the frame samplers: how a block of frame shots draws its noise and its random
measurement outcomes.

Every frame sampler (simulate's frame run, `Program.sample_measurements`, `sample_detectors`,
`iter_detectors`, in numba and in sdim._native, at every q) draws the same numbers this way, so
they give the same values, and `sample_detectors(shots)` the frame values of `simulate(shots + 1)`.
The stream is used when `ENABLED` is true (set by SDIM_FRAME_CHAIN=1 for now); otherwise the
samplers draw the stream of `sdim.program._frame_ops`.

Blocks.  The shots run in blocks of the stream's block size B (see `_frame_block_size`); block c
holds the shots c B .. c B + W - 1, W = B but for a last block that the shot count cuts short.
A block's words are w_j = mix(seed + (4 c + j + 1) G), j = 0 .. 3, with seed the stream's seed
(one draw from NumPy's global generator), mix the output function of SplitMix64 and G =
0x9E3779B97F4A7C15.  The block draws from xoshiro256** generators made from its words: generator
i starts from the state mix(w_j + i G), j = 0 .. 3 (a state of four zero words, where
xoshiro256** must not start, gets s0 = 1 instead).  Generator 0 is the fill stream; group g (see
below) draws from generators 5 g + 1 .. 5 g + 4, its skip lanes, and 5 g + 5, its aux stream.  So
nothing passes from one block to the next, and no group's draws depend on another's: a sampler
may skip a group whose noise it does not need.

Mechanisms.  Each noise gate that can fire is one or more independent mechanisms:
  * A subgroup mechanism on a set T of the coordinates (x1, z1, x2, z2): when it fires, it adds a
    vector of exponents on T uniform among the q**|T| - 1 that are not all 0.  N1 "d" is one on
    {x1, z1}, N1 "f" on {x1}, N1 "p" on {z1}, N2 with prob on all four, each firing with the
    gate's probability.  A one-qudit pauli_probs table, of class keys at any q or of X, Y and Z
    at q = 2, whose class probabilities pX (X*), pZ (Z*) and pXZ (X*Z*) are known
    (NoiseModel.table_probs) and that fires with probability below 1, is the product of
    independent subgroup mechanisms on {x1}, {z1} and {x1, z1} when it has one (see
    `split_one_qudit`), each firing with its own probability.
  * A table mechanism (any other pauli_probs table): when it fires, a row of its table, from the
    unit u = (r >> 11) 2**-53 of an aux draw: the first row whose conditional cumulative
    probability exceeds u; a table of class keys then draws 1 + below(q - 1) for each starred
    exponent, x1, z1, x2, z2 in order.
  * A distribution (N2 with prob_dist): at every position, a unit u from aux; the identity when u
    is below the distribution's first cumulative value, else the first entry whose cumulative
    value exceeds u, its exponents the digits of the entry's index in base q, x1 first.
A mechanism fires with probability p at each shot (through log(1 - p)), or at every shot when it
always fires.  The mechanisms of equal noise (mode, type, coordinates, log(1 - p), table,
distribution) form a group, the groups in the order of their first mechanism, the mechanisms in
gate order and, within a gate, in the order {x1}, {z1}, {x1, z1}.

The walk of a group of n mechanisms over the n W positions of its mechanisms by the block's
shots, mechanism-major (position j W + s is shot s of its mechanism j):
  * Firing with p < 1: from position x (-1 at first) to x + 1 + the geometric skip of the next
    skip draw r, `sdim._geometric._skip` of u = 1 - (r >> 11) 2**-53 = m 2**-54, m = 2**54 - 2
    (r >> 11); a jump past the last position ends the walk.  Draw number n of the group is the
    next output of its lane n mod 4.
  * Firing always, or a distribution: every position.
The vector of a subgroup mechanism on r coordinates is v = 1 + below(q**r - 1) written in base q,
its digits (lowest first) on the coordinates of T in the order x1, z1, x2, z2.  At q = 2 with
p < 1 and r >= 2, below(n) takes the 11 low bits L of the skip draw (which the skip does not read)
first: m = L n, below(n) = m >> 11 when m mod 2048 >= 2048 mod n, and below(n) from aux
otherwise.  below(n) from aux is _rng_below (Lemire's method on the top 32 bits of each output
for n < 2**32, else rejection on 63 bits), and below(1) is 0 with no draw.  When q**r - 1 is
2**62 or more, the vector is instead below(q) for each coordinate, drawn again while all are 0.

Fills.  The fill stream draws the random values of the frame in op order, as the frame kernels
need them: at the start of the block the initial Z rows of the qudits whose Z is live, then a
new Z row at each M and RESET with a live Z, and a new X row at each M_X, each row W values by
_rng_fill_below.  The detector samplers, which read no fill, never draw from it.

The walks do not depend on the frame, so a frame kernel walks a block's noise first and applies
each gate's events at its op, and a detector sampler can XOR their detector masks directly.
"""

from __future__ import annotations

import os
from fractions import Fraction

import numpy as np

from ._geometric import _skip
from ._lazy_jit import _kernel
from .frame_packed import _event, _fill_planes, _packed_apply
from .program import (
    _NOISE_GEOMETRIC,
    _NOISE_N1_D,
    _NOISE_N1_F,
    _NOISE_N1_P,
    _NOISE_NEVER,
    _NOISE_PAULI_CLASS,
    _NOISE_PAULI_TABLE,
    _NOISE_PER_SHOT,
    _Z_A,
    _Z_B,
    _add_mod,
    _add_one,
    _event_probability_mode,
    _rng_below,
    _rng_fill_below,
    _rng_next,
    _sub_mod,
)

# Whether the frame samplers draw this stream.
ENABLED = os.environ.get("SDIM_FRAME_CHAIN", "") == "1"

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_ONE_N = np.uint64(1 << 54)
_UNIT = 1.0 / 9007199254740992.0
_LOW11 = np.uint64(2047)
# Generators per group: four skip lanes, then aux.
PER_GROUP = 5
AUX = 4
# Mechanism types.
SUBGROUP = 0
TABLE = 1
DISTRIBUTION = 2
# Coordinates (bit j of a mask is coordinate j of x1, z1, x2, z2).
_KIND_COORDS = {_NOISE_N1_D: 0b0011, _NOISE_N1_F: 0b0001, _NOISE_N1_P: 0b0010}
# The largest q**r - 1 drawn with one below(), plus one.
_ONE_DRAW = 1 << 62
# walk_block's `visible` that walks every group.
_ALL_GROUPS = np.zeros(0, dtype=np.bool_)


# --------------------------------------------------------------------------
# Mechanisms and groups (once per noise model)


def split_one_qudit(d: int, rows, probs):
    """
    The independent subgroup mechanisms of a one-qudit channel of classes, or None.

    rows are (x1, z1, x2, z2) support patterns (or, at q = 2, the exponents themselves) and probs
    their probabilities; the classes X* ({x1}), Z* ({z1}) and X*Z* ({x1, z1}) get the totals pX,
    pZ and pXZ, each spread uniformly over its (q - 1)**|S| Paulis.  The Fourier transform of the
    channel at a character of support U is F(U) = sum_S p_S (-1/(q - 1))**|S and U| (the identity
    included), and a subgroup mechanism on T that fires with probability pi_T, uniform on the
    q**|T| Paulis of T (the identity included), multiplies F(U) by 1 - pi_T when T meets U.  So

        F(x) = (1 - pi_X)(1 - pi_F), F(z) = (1 - pi_Z)(1 - pi_F), F(xz) = (1 - pi_X)(1 - pi_Z)(1 - pi_F),

    and the channel is their product exactly when 1 - pi_F = F(x) F(z) / F(xz), 1 - pi_X =
    F(xz) / F(z) and 1 - pi_Z = F(xz) / F(x) are in [0, 1] with every F(U) > 0.  The rates are
    computed exactly from the float probabilities and each rounded once to the nearest float.
    A mechanism on T fires a non-identity Pauli with probability pi_T (q**|T| - 1) / q**|T|.

    Returns:
        list | None: (mask, probability) of each mechanism of non-zero probability, in the order
            {x1}, {z1}, {x1, z1}, or None when the channel has no such split or is not of one qudit.
    """
    pX = pZ = pXZ = Fraction(0)
    for row, p in zip(rows, probs):
        x1, z1, x2, z2 = (int(v) for v in row)
        if x2 or z2:
            return None
        f = Fraction(float(p))
        if x1 and z1:
            pXZ += f
        elif x1:
            pX += f
        elif z1:
            pZ += f
    c = Fraction(d, d - 1)
    fx = 1 - (pX + pXZ) * c
    fz = 1 - (pZ + pXZ) * c
    fxz = 1 - (pX + pZ) * c - pXZ * (1 - Fraction(1, (d - 1) ** 2))
    if fx <= 0 or fz <= 0 or fxz <= 0:
        return None
    pi_x = 1 - fxz / fz
    pi_z = 1 - fxz / fx
    pi_f = 1 - fx * fz / fxz
    if pi_x < 0 or pi_z < 0 or pi_f < 0:
        return None
    rates = ((0b0001, pi_x * Fraction(d - 1, d)), (0b0010, pi_z * Fraction(d - 1, d)),
             (0b0011, pi_f * Fraction(d * d - 1, d * d)))
    out = []
    for mask, rate in rates:
        p = float(rate)     # correctly rounded
        if p > 0.0:
            out.append((mask, p))
    return out


def mechanisms(d, kinds, modes, log_q, cdf_offset, table_offset, table_size, table_exponents, table_probs,
               num_gates: int) -> list:
    """
    The mechanisms of noise gates 0 .. num_gates - 1 (see the module docstring), each
    (gate, key), key = (mode, type, coords, kind, log(1 - p) bits, table offset, table size,
    cdf offset), in gate order.
    """
    out = []
    splits = {}
    for k in range(num_gates):
        mode = int(modes[k])
        if mode == _NOISE_NEVER:
            continue
        kind = int(kinds[k])
        lq_bits = int(np.float64(log_q[k]).view(np.uint64)) if mode == _NOISE_GEOMETRIC else 0
        if mode == _NOISE_PER_SHOT:
            out.append((k, (mode, DISTRIBUTION, 0b1111, kind, 0, -1, 0, int(cdf_offset[k]))))
            continue
        if kind == _NOISE_PAULI_TABLE or kind == _NOISE_PAULI_CLASS:
            toff, tsize = int(table_offset[k]), int(table_size[k])
            split = None
            if mode == _NOISE_GEOMETRIC and table_probs is not None and (kind == _NOISE_PAULI_CLASS or d == 2):
                key = (kind, toff, tsize)
                if key not in splits:
                    splits[key] = split_one_qudit(d, table_exponents[toff:toff + tsize],
                                                  table_probs[toff:toff + tsize])
                split = splits[key]
            if split is None:
                out.append((k, (mode, TABLE, 0b1111, kind, lq_bits, toff, tsize, -1)))
                continue
            for mask, p in split:
                m, lq = _event_probability_mode(p)
                if m == _NOISE_NEVER:
                    continue
                bits = int(np.float64(lq).view(np.uint64)) if m == _NOISE_GEOMETRIC else 0
                out.append((k, (m, SUBGROUP, mask, 0, bits, -1, 0, -1)))
            continue
        coords = _KIND_COORDS.get(kind, 0b1111)
        out.append((k, (mode, SUBGROUP, coords, 0, lq_bits, -1, 0, -1)))
    return out


class Groups:
    """
    The groups of a noise model's mechanisms, as arrays for the kernels: the mechanisms of group
    i are start[i] .. start[i + 1] - 1, mechanism j on noise gate gate[j], and each other field
    an array over the groups.
    """

    __slots__ = ("start", "gate", "mode", "typ", "coords", "kind", "lq", "toff", "tsize", "coff", "num_gates")

    def __init__(self, mechs: list, num_gates: int):
        order = {}
        members = []
        for k, key in mechs:
            i = order.get(key)
            if i is None:
                i = order[key] = len(members)
                members.append((key, []))
            members[i][1].append(k)
        count = len(members)
        self.start = np.zeros(count + 1, dtype=np.int64)
        self.gate = np.zeros(len(mechs), dtype=np.int64)
        self.mode = np.zeros(count, dtype=np.int64)
        self.typ = np.zeros(count, dtype=np.int64)
        self.coords = np.zeros(count, dtype=np.int64)
        self.kind = np.zeros(count, dtype=np.int64)
        self.lq = np.zeros(count, dtype=np.float64)
        self.toff = np.zeros(count, dtype=np.int64)
        self.tsize = np.zeros(count, dtype=np.int64)
        self.coff = np.zeros(count, dtype=np.int64)
        at = 0
        for i, (key, ks) in enumerate(members):
            self.start[i] = at
            self.gate[at:at + len(ks)] = ks
            at += len(ks)
            self.mode[i], self.typ[i], self.coords[i], self.kind[i] = key[0], key[1], key[2], key[3]
            self.lq[i] = np.uint64(key[4]).view(np.float64)
            self.toff[i], self.tsize[i], self.coff[i] = key[5], key[6], key[7]
        self.start[count] = at
        self.num_gates = num_gates

    @property
    def arrays(self) -> tuple:
        return (self.start, self.gate, self.mode, self.typ, self.coords, self.kind, self.lq, self.toff, self.tsize,
                self.coff)

    def expected_events(self, width: int) -> float:
        """The expected number of events of a block of `width` shots."""
        total = 0.0
        for i in range(self.mode.shape[0]):
            n = int(self.start[i + 1] - self.start[i])
            if self.mode[i] == _NOISE_GEOMETRIC:
                total += n * width * -np.expm1(self.lq[i])
            else:
                total += n * width
        return total


def groups_of(stream) -> Groups:
    """The Groups of a _FrameStream's noise, memoised in its memo."""
    groups = stream.memo.get("chain_groups")
    if groups is None:
        num_gates = stream.kinds.shape[0]
        mechs = mechanisms(int(stream.plan.dimension), stream.kinds, stream.modes, stream.log_q, stream.cdf_offset,
                           stream.table_offset, stream.table_size, stream.table_exponents,
                           stream.memo.get("table_probs"), num_gates)
        groups = stream.memo["chain_groups"] = Groups(mechs, num_gates)
    return groups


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


def run_frame(stream, first: int, last: int, records) -> None:
    """_FrameStream.run's kernel call on the chain stream."""
    plan = stream.plan
    groups = groups_of(stream)
    width = min(stream.block, plan.shots)
    cap = int(groups.expected_events(width) * 1.25) + 64
    frame_ops(plan.op, plan.qa, plan.qb, plan.pa, plan.pb, plan.zf, plan.dimension, stream.x, stream.z, plan.z_live0,
              stream.block, records, first, last, plan.shots, stream.seed, *groups.arrays, stream.table_cdf,
              stream.table_exponents, stream.cdf_data, stream.cdf_len, groups.num_gates, cap)


# --------------------------------------------------------------------------
# The q = 2 detector sampler on the chain stream (numba; sdim._native's ChainRunner is the same)


def visible_groups(groups: Groups, comp_off: np.ndarray) -> np.ndarray:
    """Which groups have a mechanism with a column on one of its coordinates (comp_off: the
    EventModel's component offsets, 4 per noise gate)."""
    lengths = np.diff(np.asarray(comp_off, dtype=np.int64)).reshape(-1, 4) > 0
    out = np.zeros(groups.mode.shape[0], dtype=np.bool_)
    for gi in range(out.shape[0]):
        gates = groups.gate[groups.start[gi]:groups.start[gi + 1]]
        cols = [(int(groups.coords[gi]) >> j) & 1 == 1 for j in range(4)]
        out[gi] = bool(lengths[gates][:, cols].any()) if gates.shape[0] else False
    return out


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
                        _fill_planes(fill, q, fill_lo[slot], fill_hi[slot], woff, width, buf)
                    else:
                        _fill_planes(fill, q, fill_lo[slot], fill_lo[slot], woff, width, buf)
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
                events[n + i] = _event(ev_gate[i], b0 - col0 + ev_shot[i], ev_exp[i, 0], ev_exp[i, 1], ev_exp[i, 2],
                                       ev_exp[i, 3])
            n += m
            b0 += width
        _packed_apply(op, qa, qb, pa, zf, fill_slot, live_qudits, live_slots, q, xl, xh, zl, zh, fill_lo, fill_hi,
                      events, order, starts, n, rec_lo, rec_hi, (b0 - col0 + 63) >> 6, (col0 - first) >> 6, 0, n_ops)
        col0 = b0


def run_packed(packed, first: int, last: int, rec_lo, rec_hi) -> None:
    """PackedFrameShots.next's kernel call on the chain stream."""
    stream = packed.stream
    plan = stream.plan
    groups = groups_of(stream)
    cap = int(groups.expected_events(min(stream.block, plan.shots)) * 1.25) + 64
    packed_run(plan.op, plan.qa, plan.qb, plan.pa, plan.zf, packed.fill_slot, packed.live_qudits, packed.live_slots,
               packed.draw_fill, packed.draw_arg, plan.dimension, stream.block, packed.super_block, packed.cap,
               packed.xl, packed.xh, packed.zl, packed.zh, packed.fill_lo, packed.fill_hi, packed.events, packed.order,
               packed.starts, rec_lo, rec_hi, first, last, plan.shots, np.uint64(stream.seed), *groups.arrays,
               stream.table_cdf, stream.table_exponents, stream.cdf_data, np.int64(stream.cdf_len), np.int64(cap))
