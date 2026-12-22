"""
The chain stream of the frame samplers: how a block of frame shots draws its noise and its random
measurement outcomes.

Every frame sampler (simulate's frame run, `Program.sample_measurements`, `sample_detectors`,
`iter_detectors`, in numba and in sdim._native, at every q) draws the same numbers this way, so
they give the same values, and `sample_detectors(shots)` the frame values of `simulate(shots + 1)`.
The stream is experimental and used when `ENABLED` is true, which only SDIM_FRAME_CHAIN=1 sets. The
rows for a seed then differ. By default, and for a shot count beyond int64, the samplers draw the
stream of `sdim.program._frame_ops`. A later release may remove the switch.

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

The Numba passes load from `sdim._frame_chain_kernel` on fallback.
The walks do not depend on the frame, so a frame kernel walks a block's noise first and applies
each gate's events at its op, and a detector sampler can XOR their detector masks directly.
"""

from __future__ import annotations

import os
import struct

import numpy as np

from . import _backend, frame_packed
from .program import (
    _NOISE_GEOMETRIC,
    _NOISE_N1_D,
    _NOISE_N1_F,
    _NOISE_N1_P,
    _NOISE_NEVER,
    _NOISE_PAULI_CLASS,
    _NOISE_PAULI_TABLE,
    _NOISE_PER_SHOT,
    _event_probability_mode,
)

# Whether the frame samplers draw this stream (read when a _FrameStream is made).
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
    # All float denominators are powers of two. Keep the three totals over
    # their largest denominator instead of normalizing after every operation.
    pX = pZ = pXZ = 0
    scale = 1
    for row, p in zip(rows, probs):
        x1, z1, x2, z2 = map(int, row)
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
    offsets = np.asarray(table_offset[:n], dtype=np.int64)
    keys[:, 5] = np.where(typ == TABLE, offsets, -1)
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
            # The split uses absolute probabilities. Equal conditional CDFs can have different totals.
            distinct, inverse = _distinct_rows(np.stack([kinds[at], offsets[at], keys[at, 6]], axis=1))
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
        # Pack all eight columns together; each field is a disjoint contiguous row.
        columns = np.ascontiguousarray(np.asarray(head, dtype=np.int64).T)
        self.mode, self.typ, self.coords, self.kind, bits, self.toff, self.tsize, self.coff = columns
        self.lq = bits.view(np.float64)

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
    exponents = table_exponents[toff:toff + tsize]
    probabilities = table_probs[toff:toff + tsize]
    # A one-qudit class table has at most three rows. Convert them together
    # instead of constructing a NumPy scalar per coordinate and probability.
    if tsize <= 3 and type(exponents) is np.ndarray and type(probabilities) is np.ndarray:
        exponents = exponents.tolist()
        probabilities = probabilities.tolist()
    split = split_one_qudit(d, exponents, probabilities)
    if split is None:
        return None
    # Write the binary64 log directly into the fifth int64 slot. The other
    # fields are native-endian int64, just like the keys in mechanism_keys.
    rows = np.empty((len(split), 8), dtype=np.int64)
    count = 0
    for mask, p in split:
        m, lq = _event_probability_mode(p)
        if m == _NOISE_NEVER:
            continue
        struct.pack_into("=4qd3q", rows, count * 64, m, SUBGROUP, mask, 0,
                         lq if m == _NOISE_GEOMETRIC else 0.0, -1, 0, -1)
        count += 1
    return rows if count == len(split) else rows[:count]


def _native_groups(native, d, stream, num_gates: int):
    """groups_of by sdim._native's chain_split_tables and chain_groups_noise, or None without them."""
    if not hasattr(native, "chain_groups_noise"):
        return None
    i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)  # noqa: E731
    kinds, modes = i64(stream.kinds), i64(stream.modes)
    toffs, tsizes = i64(stream.table_offset), i64(stream.table_size)
    probs = stream.memo.get("table_probs")
    tables, rows = [], []
    # A validated stream needs at least one CDF entry per active table.
    if probs is not None and stream.table_cdf.size:
        candidates = native.chain_split_tables(kinds, modes, toffs, tsizes, num_gates, d)
        for kind, toff, tsize in candidates.tolist():
            split = _split_rows(d, kind, toff, tsize, stream.table_exponents, probs)
            if split is not None:
                tables.append((kind, toff, tsize))
                rows.append(split)
    if not rows:
        split_tables = np.empty((0, 3), dtype=np.int64)
        split_rows = np.empty((0, 8), dtype=np.int64)
        starts = np.zeros(1, dtype=np.int64)
    else:
        split_tables = candidates if len(rows) == len(candidates) else np.array(tables, dtype=np.int64)
        if len(rows) == 1:
            split_rows = rows[0]
            starts = np.array((0, len(split_rows)), dtype=np.int64)
        else:
            split_rows = np.concatenate(rows)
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
        native = _backend._native()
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
    native = _backend._native()
    keys, count, split_of, split_keys = parts
    if native is not None and hasattr(native, "chain_groups"):
        rows = np.concatenate(split_keys) if split_keys else np.zeros((0, 8), dtype=np.int64)
        starts = np.zeros(len(split_keys) + 1, dtype=np.int64)
        np.cumsum([r.shape[0] for r in split_keys], out=starts[1:])
        start, gate, head = native.chain_groups(np.ascontiguousarray(keys), np.ascontiguousarray(split_of), rows, starts)
        return Groups(gate, head, num_gates, head=head, start=start)
    gate, mech = _expand(*parts)
    return Groups(gate, mech, num_gates)


def run_frame(stream, first: int, last: int, records) -> None:
    """_FrameStream.run's kernel call on the chain stream."""
    plan = stream.plan
    groups = groups_of(stream)
    width = min(stream.block, plan.shots)
    cap = int(groups.expected_events(width) * 1.25) + 64
    from ._frame_chain_kernel import frame_ops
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


def run_packed(packed, first: int, last: int, rec_lo, rec_hi) -> None:
    """PackedFrameShots.next's kernel call on the chain stream."""
    stream = packed.stream
    plan = stream.plan
    groups = groups_of(stream)
    cap = int(groups.expected_events(min(stream.block, plan.shots)) * 1.25) + 64
    from ._frame_chain_kernel import packed_run
    packed_run(plan.op, plan.qa, plan.qb, plan.pa, plan.zf, packed.fill_slot, packed.live_qudits, packed.live_slots,
               packed.draw_fill, packed.draw_arg, plan.dimension, stream.block, packed.super_block, packed.cap,
               packed.xl, packed.xh, packed.zl, packed.zh, packed.fill_lo, packed.fill_hi, packed.events, packed.order,
               packed.starts, rec_lo, rec_hi, first, last, plan.shots, np.uint64(stream.seed), *groups.arrays,
               stream.table_cdf, stream.table_exponents, stream.cdf_data, np.int64(stream.cdf_len), np.int64(cap))


_KERNEL_NAMES = (
    "_mix", "block_words", "generator", "_below", "_vector_size", "_subgroup_vector", "_table_row", "_lane_next",
    "_walk_q2", "walk_group", "walk_block", "bucket_events", "frame_ops", "_SPREAD", "event_run", "packed_run",
)


def __dir__():
    return sorted(set(globals()) | set(_KERNEL_NAMES))


def __getattr__(name):
    if name == "__all__":
        return [key for key in __dir__() if not key.startswith("_")]
    if name not in _KERNEL_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import _frame_chain_kernel
    value = getattr(_frame_chain_kernel, name)
    globals()[name] = value
    return value
