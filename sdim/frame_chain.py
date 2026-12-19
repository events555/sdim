"""
The chain stream of the frame samplers: how a block of frame shots draws its noise and its random
measurement outcomes.

Every frame sampler (simulate's frame run, `Program.sample_measurements`, `sample_detectors`,
`iter_detectors`, in numba and in sdim._native, at every q) draws the same numbers this way, so
they give the same values, and `sample_detectors(shots)` the frame values of `simulate(shots + 1)`.
The stream is used when `ENABLED` is true, the default (SDIM_FRAME_CHAIN=0 sets it false); otherwise,
and for a shot count beyond int64, the samplers draw the previous stream of
`sdim.program._frame_ops`.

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

# Whether the frame samplers draw this stream (read when a _FrameStream is made).
ENABLED = os.environ.get("SDIM_FRAME_CHAIN", "") != "0"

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
    # All float denominators are powers of two. Keep the three totals over
    # their largest denominator instead of normalizing after every operation.
    pX = pZ = pXZ = 0
    scale = 1
    for row, p in zip(rows, probs):
        x1, z1, x2, z2 = (int(v) for v in row)
        if x2 or z2:
            return None
        f, den = float(p).as_integer_ratio()
        if den > scale:
            factor = den // scale
            pX *= factor
            pZ *= factor
            pXZ *= factor
            scale = den
        else:
            f *= scale // den
        if x1 and z1:
            pXZ += f
        elif x1:
            pX += f
        elif z1:
            pZ += f
    # Numerators of F over the common denominator base.
    d = int(d)
    base = scale * (d - 1) ** 2
    c = d * (d - 1)
    fx = base - (pX + pXZ) * c
    fz = base - (pZ + pXZ) * c
    fxz = base - (pX + pZ) * c - pXZ * d * (d - 2)
    if fx <= 0 or fz <= 0 or fxz <= 0:
        return None
    pi_x = fz - fxz
    pi_z = fx - fxz
    pi_f = base * fxz - fx * fz
    if pi_x < 0 or pi_z < 0 or pi_f < 0:
        return None
    # int / int rounds once, just like float(Fraction(numerator, denominator)).
    rates = ((0b0001, pi_x * (d - 1) / (fz * d)), (0b0010, pi_z * (d - 1) / (fx * d)),
             (0b0011, pi_f * (d * d - 1) / (base * fxz * d * d)))
    out = []
    for mask, p in rates:
        if p > 0.0:
            out.append((mask, p))
    return out


def _canonical_in_order(values: np.ndarray, content) -> np.ndarray:
    """values with each (>= 0) replaced by the first value, in array order, of equal content(value)."""
    live = values[values >= 0]
    if not live.shape[0]:
        return values
    distinct, first_at = np.unique(live, return_index=True)
    if distinct.shape[0] < 2:
        return values
    first = {}
    to = {}
    for value in distinct[np.argsort(first_at)].tolist():
        to[value] = first.setdefault(content(value), value)
    if all(k == v for k, v in to.items()):
        return values
    out = values.copy()
    for value, canon in to.items():
        if value != canon:
            out[values == value] = canon
    return out


def mechanism_keys(d, kinds, modes, log_q, cdf_offset, table_offset, table_size, table_exponents, table_probs,
                   num_gates: int, table_cdf=None, cdf_data=None, cdf_len: int = 0) -> tuple:
    """
    The mechanisms of noise gates 0 .. num_gates - 1 (see the module docstring), in gate order and
    within a gate in the order of its split: (keys, count, split, split_keys), with keys an
    (num_gates, 8) int64 array of each gate's (mode, type, coords, kind, bits of log(1 - p), table
    offset, table size, cdf offset), count[k] gate k's number of mechanisms, and split[k] = t >= 0
    where gate k's mechanisms are the rows of split_keys[t] instead (its table's split).
    """
    n = int(num_gates)
    kinds = np.asarray(kinds[:n], dtype=np.int64)
    modes = np.asarray(modes[:n], dtype=np.int64)
    geometric = modes == _NOISE_GEOMETRIC
    per_shot = modes == _NOISE_PER_SHOT
    tables = ((kinds == _NOISE_PAULI_TABLE) | (kinds == _NOISE_PAULI_CLASS)) & ~per_shot
    typ = np.where(per_shot, DISTRIBUTION, np.where(tables, TABLE, SUBGROUP)).astype(np.int64)
    coords = np.full(n, 0b1111, dtype=np.int64)
    for kind, mask in _KIND_COORDS.items():
        coords[(kinds == kind) & (typ == SUBGROUP)] = mask
    keys = np.zeros((n, 8), dtype=np.int64)
    keys[:, 0] = modes
    keys[:, 1] = typ
    keys[:, 2] = coords
    keys[:, 3] = np.where(typ == SUBGROUP, 0, kinds)
    keys[:, 4] = np.where(geometric & ~per_shot, np.ascontiguousarray(log_q[:n], dtype=np.float64).view(np.int64), 0)
    keys[:, 5] = np.where(typ == TABLE, np.asarray(table_offset[:n], dtype=np.int64), -1)
    keys[:, 6] = np.where(typ == TABLE, np.asarray(table_size[:n], dtype=np.int64), 0)
    keys[:, 7] = np.where(per_shot, np.asarray(cdf_offset[:n], dtype=np.int64), -1)
    # A table or distribution goes by its content, not its offset (sdim._native's chain_groups_noise).
    # The first offset of each content in gate order is the one kept.
    if cdf_data is not None and per_shot.any():
        keys[:, 7] = _canonical_in_order(keys[:, 7], lambda off: np.asarray(cdf_data[off:off + cdf_len]).tobytes())
    if table_cdf is not None and (typ == TABLE).any():
        tab = typ == TABLE
        code = np.where(tab, keys[:, 5] * 8 + keys[:, 3], -1)
        sizes = dict(zip(code[tab].tolist(), keys[tab, 6].tolist()))

        def content(c):
            off, kind = c >> 3, c & 7
            size = sizes[c]
            return (kind, size, np.asarray(table_cdf[off:off + size]).tobytes(),
                    np.asarray(table_exponents[off:off + size]).tobytes())

        canon = _canonical_in_order(code, content)
        keys[tab, 5] = canon[tab] >> 3
    count = (modes != _NOISE_NEVER).astype(np.int64)
    # The tables that split, by (kind, offset, size): their mechanisms' keys.
    split_of = np.full(n, -1, dtype=np.int64)
    split_keys = []
    if table_probs is not None and n:
        candidates = tables & geometric
        if d != 2:
            candidates &= kinds == _NOISE_PAULI_CLASS
        if candidates.any():
            at = np.flatnonzero(candidates)
            distinct, inverse = _distinct_rows(np.stack([kinds[at], keys[at, 5], keys[at, 6]], axis=1))
            ids = np.full(distinct.shape[0], -1, dtype=np.int64)
            for i, (kind, toff, tsize) in enumerate(distinct.tolist()):
                rows = _split_rows(d, kind, toff, tsize, table_exponents, table_probs)
                if rows is not None:
                    ids[i] = len(split_keys)
                    split_keys.append(rows)
            split_of[at] = ids[inverse.reshape(-1)]
            has = split_of >= 0
            sizes = np.array([rows.shape[0] for rows in split_keys] + [0], dtype=np.int64)
            count[has] = sizes[split_of[has]]
    return keys, count, split_of, split_keys


def _expand(keys, count, split_of, split_keys) -> tuple:
    """(gate, keys) of every mechanism, from mechanism_keys."""
    n = keys.shape[0]
    gate = np.repeat(np.arange(n, dtype=np.int64), count)
    out = keys[gate]
    if split_keys:
        starts = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(count, out=starts[1:])
        within = np.arange(gate.shape[0], dtype=np.int64) - starts[gate]
        which = split_of[gate]
        for t, rows in enumerate(split_keys):
            at = which == t
            out[at] = rows[within[at]]
    return gate, out


def _row_codes(rows: np.ndarray):
    """One int64 per row of an int64 array, equal exactly for equal rows, or None where the codes
    would not fit: each column's values by rank among its distinct ones, in mixed radix.  A
    column of few distinct values in a small range is ranked by an offset, without a sort."""
    code = np.zeros(rows.shape[0], dtype=np.int64)
    radix = 1
    for c in range(rows.shape[1]):
        col = rows[:, c]
        lo, hi = int(col.min()), int(col.max())
        if hi - lo < 1 << 16:
            rank, size = col - lo, hi - lo + 1
        else:
            values, rank = np.unique(col, return_inverse=True)
            rank, size = rank.reshape(-1), values.shape[0]
        if radix * size >= 1 << 62:
            return None
        code = code * size + rank
        radix *= size
    return code


def _first_rows(rows: np.ndarray) -> tuple:
    """(first, inverse) of the distinct rows of an int64 array, as np.unique(axis=0) gives them."""
    code = _row_codes(rows)
    if code is None:
        view = np.ascontiguousarray(rows).view(np.dtype((np.void, 8 * rows.shape[1]))).ravel()
        _, first, inverse = np.unique(view, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def _distinct_rows(rows: np.ndarray) -> tuple:
    """(distinct rows, inverse) of an int64 array."""
    first, inverse = _first_rows(rows)
    return rows[first], inverse


class Groups:
    """
    The groups of a noise model's mechanisms, as arrays for the kernels: the mechanisms of group
    i are start[i] .. start[i + 1] - 1, mechanism j on noise gate gate[j], and each other field
    an array over the groups.  The groups are in the order of their first mechanism, and the
    mechanisms of a group in mechanism order (see mechanism_keys).
    """

    __slots__ = ("start", "gate", "mode", "typ", "coords", "kind", "lq", "toff", "tsize", "coff", "num_gates")

    def __init__(self, gate: np.ndarray, keys: np.ndarray, num_gates: int, head=None, start=None):
        self.num_gates = num_gates
        if head is not None:
            self.gate, self.start = gate, start
        elif gate.shape[0]:
            first, inverse = _first_rows(keys)
            order = np.argsort(first, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(order.shape[0])
            group = rank[inverse.reshape(-1)]
            perm = np.argsort(group, kind="stable")
            self.gate = np.ascontiguousarray(gate[perm], dtype=np.int64)
            self.start = np.zeros(order.shape[0] + 1, dtype=np.int64)
            np.cumsum(np.bincount(group, minlength=order.shape[0]), out=self.start[1:])
            head = keys[first[order]]
        else:
            self.gate = np.zeros(0, dtype=np.int64)
            self.start = np.zeros(1, dtype=np.int64)
            head = np.zeros((0, 8), dtype=np.int64)
        head = np.asarray(head, dtype=np.int64)
        self.mode = np.ascontiguousarray(head[:, 0])
        self.typ = np.ascontiguousarray(head[:, 1])
        self.coords = np.ascontiguousarray(head[:, 2])
        self.kind = np.ascontiguousarray(head[:, 3])
        self.lq = np.ascontiguousarray(head[:, 4]).view(np.float64)
        self.toff = np.ascontiguousarray(head[:, 5])
        self.tsize = np.ascontiguousarray(head[:, 6])
        self.coff = np.ascontiguousarray(head[:, 7])

    @property
    def arrays(self) -> tuple:
        return (self.start, self.gate, self.mode, self.typ, self.coords, self.kind, self.lq, self.toff, self.tsize,
                self.coff)

    def expected_events(self, width: int) -> float:
        """The expected number of events of a block of `width` shots."""
        sizes = np.diff(self.start).astype(np.float64)
        rate = np.where(self.mode == _NOISE_GEOMETRIC, -np.expm1(self.lq), 1.0)
        return float((sizes * rate).sum()) * width


def _split_rows(d, kind, toff, tsize, table_exponents, table_probs):
    """The mechanism keys (an (m, 8) int64 array) of a table's split, or None where it has none."""
    split = split_one_qudit(d, table_exponents[toff:toff + tsize], table_probs[toff:toff + tsize])
    if split is None:
        return None
    rows = []
    for mask, p in split:
        m, lq = _event_probability_mode(p)
        if m == _NOISE_NEVER:
            continue
        bits = int(np.float64(lq).view(np.int64)) if m == _NOISE_GEOMETRIC else 0
        rows.append((m, SUBGROUP, mask, 0, bits, -1, 0, -1))
    return np.array(rows, dtype=np.int64).reshape(-1, 8)


def _native_groups(native, d, stream, num_gates: int):
    """groups_of by sdim._native's chain_split_tables and chain_groups_noise, or None without them."""
    if not hasattr(native, "chain_groups_noise"):
        return None
    i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)  # noqa: E731
    kinds, modes = i64(stream.kinds), i64(stream.modes)
    toffs, tsizes = i64(stream.table_offset), i64(stream.table_size)
    probs = stream.memo.get("table_probs")
    tables, rows = [], []
    if probs is not None:
        for kind, toff, tsize in native.chain_split_tables(kinds, modes, toffs, tsizes, num_gates, d).tolist():
            split = _split_rows(d, kind, toff, tsize, stream.table_exponents, probs)
            if split is not None:
                tables.append((kind, toff, tsize))
                rows.append(split)
    split_tables = np.array(tables, dtype=np.int64).reshape(-1, 3)
    split_rows = np.concatenate(rows) if rows else np.zeros((0, 8), dtype=np.int64)
    starts = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([r.shape[0] for r in rows], out=starts[1:])
    start, gate, head = native.chain_groups_noise(
        kinds, modes, np.ascontiguousarray(stream.log_q, dtype=np.float64), i64(stream.cdf_offset), toffs, tsizes,
        num_gates, d, split_tables, split_rows, starts, np.ascontiguousarray(stream.table_cdf, dtype=np.float64),
        np.ascontiguousarray(np.asarray(stream.table_exponents, dtype=np.int64).reshape(-1, 4)),
        np.ascontiguousarray(stream.cdf_data, dtype=np.float64), int(stream.cdf_len))
    return Groups(gate, head, num_gates, head=head, start=start)


def groups_of(stream) -> Groups:
    """The Groups of a _FrameStream's noise, memoised in its memo."""
    groups = stream.memo.get("chain_groups")
    if groups is None:
        num_gates = stream.kinds.shape[0]
        from ._backend import _native
        native = _native()
        if native is not None:
            groups = _native_groups(native, int(stream.plan.dimension), stream, num_gates)
            if groups is not None:
                stream.memo["chain_groups"] = groups
                return groups
        parts = mechanism_keys(int(stream.plan.dimension), stream.kinds, stream.modes, stream.log_q,
                               stream.cdf_offset, stream.table_offset, stream.table_size, stream.table_exponents,
                               stream.memo.get("table_probs"), num_gates, stream.table_cdf, stream.cdf_data,
                               int(stream.cdf_len))
        groups = stream.memo["chain_groups"] = make_groups(parts, num_gates)
    return groups


def make_groups(parts: tuple, num_gates: int) -> Groups:
    """The Groups of mechanism_keys's parts, by sdim._native's chain_groups where it has it."""
    from ._backend import _native
    native = _native()
    keys, count, split_of, split_keys = parts
    if native is not None and hasattr(native, "chain_groups"):
        rows = np.concatenate(split_keys) if split_keys else np.zeros((0, 8), dtype=np.int64)
        starts = np.zeros(len(split_keys) + 1, dtype=np.int64)
        np.cumsum([r.shape[0] for r in split_keys], out=starts[1:])
        start, gate, head = native.chain_groups(np.ascontiguousarray(keys), np.ascontiguousarray(split_of), rows, starts)
        return Groups(gate, head, num_gates, head=head, start=start)
    gate, mech = _expand(*parts)
    return Groups(gate, mech, num_gates)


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
