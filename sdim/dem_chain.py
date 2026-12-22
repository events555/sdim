"""
The chain walk of the DEM sampler, which the experimental switch SDIM_DEM_CHAIN=1 turns on. The
switch is read when sdim.dem loads and is off by default. A later release may remove it. With it `DetectorErrorModel.sample`, `DetectorErrorModel.compile_sampler`
(with or without `fast`) and `Program.sample_detectors(method="dem")` all draw their rows here
instead of from the default walk of `sdim.dem` or the fast walk of `sdim.dem_fast`. The rows have
the same law, and the rows for a seed differ from those of the default walk.

The law.  A subgroup mechanism of probability p and r generators fires with probability
min(p, 1) and adds sum_g a_g * generator_g for a vector (a_g) uniform on Z_q**r, zero included.
The walk draws the firings that change something: with probability p' = min(p, 1) * k(q, r), where
k(q, r) = 1 - q**-r rounded correctly, a firing whose vector is uniform among the q**r - 1 that are
not all 0.  Every non-zero vector then has probability p' / (q**r - 1) = min(p, 1) / q**r, as in
the law.  The firings with the zero vector change no row.  They matter only to the fired lists of
`CompiledDemSampler.sample(..., return_fired=True)`, which list every firing: those calls draw them
afterwards, from a stream of their own (below), so the rows are the same with and without the lists.
A table mechanism fires with min(p, 1) (p is its table's total) and adds one row of its table, drawn
from the table's alias table.

Chains.  The mechanisms that can fire (an entry, p > 0) are split into chains.  A chain holds
mechanisms of one kind, one number of generators r and, in an exact chain, one probability p'; a
binned chain holds those whose p' share a binary exponent and the top 3 bits of the mantissa, so
they are within 9/8 of the chain's largest, pmax.  A model with at most 32 distinct (kind, r, p)
gets exact chains only.  Otherwise a group of n mechanisms of one (kind, r, p) gets an exact chain
when n * p' >= 1/64 (four candidates per block, or more) and goes to a binned chain otherwise.
Exact chains come first, ordered by (kind, r, the bits of min(p, 1)), then binned chains, by (kind,
r, the class of p'); the mechanisms of a chain are in index order.  The kinds:

=========  =================================================================================
LINE       q = 2, r = 1: the vector is 1.
BITS       q = 2, 2 <= r <= 11: the vector from the 11 low bits of the skip's draw (below).
WIDE       q = 2, r >= 12: r random bits from the aux stream, drawn again while all 0.
TABLE      a table mechanism, any q: a row of the table from the aux stream.
ONE        q != 2, r = 1: a in [1, q) from the aux stream.
MANY       q != 2, r >= 2: each a_g in [0, q) from the aux stream, drawn again while all 0.
=========  =================================================================================

Streams.  Shots come in blocks: block 0 holds shot 0, block b in 1 .. 8 holds the 2**(b - 1)
shots from 2**(b - 1), and block b >= 9 the 256 shots from 256 (b - 8).  So the first 256 shots
take blocks 0 to 8, and a call for a few shots at the start of a stream walks a few shots, not 256.
Block c starts from the xoshiro256** state (s0, s1, s2, s3) of block c of the seed's stream
(`sdim.dem._BlockStream`).  The block draws from xoshiro256**
generators made from that state: generator i (1 to 6) starts from the words mix(s_j + i * G), mix
being splitmix64's output function and G = 0x9E3779B97F4A7C15.  Generators 1 to 4 are the lanes
of the skip stream: its draw n is output n // 4 of lane n % 4 + 1.  Generator 5 is the aux stream,
which a candidate reads when it needs more numbers.  Generator 6 is the zero stream of the fired
lists.  The skip stream thus depends on the skips alone, not on what a candidate draws, and its
numbers can be made several at a time.

The walk.  The chains are walked in order.  In a block of B = 2**k shots, a chain of n mechanisms
has the n B positions B j + s of its j-th mechanism and the block's shot s, and from position x (-1 at first) the next candidate is
x + 1 + floor(ln(u) / ln(1 - p')), the number of positions skipped being geometric, with u from
the next draw d of the skip stream: u = (2 (d >> 11) + 1) * 2**-54, uniform on (0, 1).  The skip
is that of `sdim._geometric._skip`: the floor of ln(u) / lk with lk = ln(1 - p') and ln(u) both
rounded correctly, the same on every platform.  A candidate past the chain's last position ends
the chain (its draw is used up), and the next chain takes the next draw.  In a binned chain a
candidate of a mechanism with p' < pmax is kept when the top 53 bits of an aux draw are below
T = floor(p' * 2**53 / pmax); a mechanism with p' = pmax draws nothing.  Then the candidate draws
its vector:

* BITS: with L the 11 low bits of d, which the skip does not read, and m = L * (2**r - 1), the
  vector is (m >> 11) + 1 when m mod 2048 >= 2048 mod (2**r - 1) (Lemire's method).  Otherwise
  aux draws a, m = (a >> 32) * (2**r - 1), until m mod 2**32 >= 2**32 mod (2**r - 1), and the
  vector is (m >> 32) + 1.  Generator g takes bit g of the vector.
* WIDE: ceil(r / 64) aux draws, generator g taking bit g % 64 of draw g // 64 (the bits of the
  last draw from r % 64 on cleared when r % 64 != 0), all drawn again while every bit is 0.
* ONE and MANY: each coefficient by Lemire's method on the top 32 bits of aux draws, for the
  bound q - 1 (then plus 1) or q; MANY draws all r again while they are all 0.
* TABLE: a slot uniform among the n rows by Lemire's method on the top 32 bits of aux draws (none
  when n = 1), then an aux draw a, and the slot's row, or its alias when a >= the slot's keep
  value (`PauliTable.alias_table`).

The zero firings (fired lists only).  A position of a subgroup mechanism that holds no non-zero
firing holds a zero firing with probability z = min(p, 1) * q**-r / (1 - p') (q**-r rounded
correctly, at most 1), which makes the three outcomes min(p, 1) * q**-r, p' and 1 - min(p, 1).
After the block's walk, each subgroup chain is walked again on the zero stream with zmax, the
largest z of the chain, and in a binned chain the threshold floor(z * 2**53 / zmax) on a draw of
the zero stream; a candidate where the walk put a firing is dropped, any other is a zero firing.

Cost.  A block costs one draw per chain past its last candidate, plus per candidate its skip and
entries (and its aux draws), plus its rows once, to clear and write them.
"""

from __future__ import annotations

import functools
import math
import sys

import numpy as np

from . import _backend
from ._blocks import BLOCK, BLOCK_SHIFT, SMALL_BLOCKS, block_rows, block_shift, block_start, blocks_for, whole_rows
from ._geometric import _MARGIN, _ln_fast, _skip, _skip_exact
from ._lazy_jit import _kernel
from .dem_fast import _copy_residues, _copy_rows, _spread_bits

# The kinds of a chain.
LINE = 0
BITS = 1
WIDE = 2
TABLE = 3
ONE = 4
MANY = 5

# A thinning threshold that keeps every candidate (and draws nothing).
FULL = 1 << 53
# A model with at most this many distinct (kind, r, p) gets exact chains only.
EXACT_GROUPS = 32
# Otherwise a group gets an exact chain when n * p' is at least this.
EXACT_MIN_RATE = 1.0 / 64.0
# The free low bits of a skip draw, and the largest r of a BITS chain.
FREE_BITS = 11
MAX_BITS_RANK = 11
# splitmix64's increment, the generators' offsets.
GOLDEN = 0x9E3779B97F4A7C15
AUX = 5
ZERO = 6


_block_shift = _kernel(inline="always")(block_shift)
_block_start = _kernel(inline="always")(block_start)


@functools.lru_cache(maxsize=4096)
def keep_factor(q: int, r: int) -> float:
    """1 - q**-r, rounded correctly (0.0 for q = 1)."""
    if r * (q.bit_length() - 1) > 1100:
        return 1.0
    from fractions import Fraction
    return float(1 - Fraction(1, q ** r))


@functools.lru_cache(maxsize=4096)
def zero_factor(q: int, r: int) -> float:
    """q**-r, rounded correctly."""
    if r * (q.bit_length() - 1) > 1100:
        return 0.0
    from fractions import Fraction
    return float(Fraction(1, q ** r))


def kind_of(q: int, rank: int, table: bool) -> int:
    if table:
        return TABLE
    if q == 2:
        return LINE if rank == 1 else BITS if rank <= MAX_BITS_RANK else WIDE
    return ONE if rank == 1 else MANY


def threshold(p: float, pmax: float) -> int:
    """floor(p * 2**53 / pmax) for 0 <= p <= pmax, FULL when p = pmax or pmax = 0."""
    if pmax <= 0.0 or p >= pmax:
        return FULL
    from fractions import Fraction
    return int(Fraction(p) * FULL // Fraction(pmax))


class ChainPlan:
    """
    The chains of a model (see the module docstring), from the arrays of `sdim.dem._sampler_arrays`.

    Attributes (one entry per chain): ch_first, ch_n (its records), ch_kind, ch_rank, ch_p (p', or
    pmax of a binned chain), ch_lk (ln(1 - ch_p), rounded correctly), ch_binned.  Per record, in
    chain order: rec_off (the block of `pack`), rec_mech (the mechanism), rec_thr (the threshold,
    FULL for none), and for the zero firings (made by `zero_arrays`) rec_z.
    """

    def __init__(self, q: int, order, info, always_off, pack, tab_info, log_keep):
        q = int(q)
        self.q = q
        n_live = len(info)
        mech = np.ascontiguousarray(order, dtype=np.int64)
        off = np.concatenate((info[:, 0], always_off)).astype(np.int64) if len(order) else np.zeros(0, np.int64)
        p_eff = np.concatenate((info[:, 1].view(np.float64), np.ones(len(always_off)))) if len(order) else np.zeros(0)
        head = pack[off].astype(np.int64) if len(off) else np.zeros(0, np.int64)
        table = np.where(head < 0, -head - 1, -1)
        rank = np.where(head < 0, tab_info[np.maximum(table, 0), 3] if len(tab_info) else 0, head)
        n_rec = len(off)
        is_table = table >= 0
        # p' = min(p, 1) * k(q, r) for a subgroup mechanism (one multiplication), min(p, 1) for a table.
        pbits = p_eff.view(np.int64)
        if (0 < n_rec <= EXACT_GROUPS and rank.dtype == np.int64
                and mech.shape == rank.shape == pbits.shape == (n_rec,)):
            # At most one group per record. Keep rank evaluation order and NumPy's multiply diagnostics.
            heads = head.tolist()
            factors = {r: keep_factor(q, r) for r in sorted({r for r in heads if r >= 0})}
            factor = np.array([factors.get(r, 1.0) for r in heads], dtype=np.float64)
            prime = np.where(is_table, p_eff, p_eff * factor)
            groups = [(kind_of(q, r, r < 0), max(r, 0), p) for r, p in zip(heads, pbits.tolist())]
            records = list(zip(groups, mech.tolist()))
            indices = sorted(range(n_rec), key=records.__getitem__)
            starts = [0] + [i for i in range(1, n_rec) if groups[indices[i]] != groups[indices[i - 1]]]
            by = np.array(indices, dtype=np.intp)
            self.ch_first = cstart = np.array(starts, dtype=np.int64)
            self.ch_n = np.diff(starts + [n_rec]).astype(np.int64)
            self.ch_kind = np.array([groups[indices[i]][0] for i in starts], dtype=np.int64)
            self.ch_rank = np.array([groups[indices[i]][1] for i in starts], dtype=np.int64)
            self.ch_binned = np.zeros(len(starts), dtype=np.int64)
        else:
            if q == 2:
                kind = np.where(rank == 1, LINE, np.where(rank <= MAX_BITS_RANK, BITS, WIDE))
            else:
                kind = np.where(rank == 1, ONE, MANY)
            kind = np.where(is_table, TABLE, kind).astype(np.int64)
            factor = np.ones(n_rec)
            ranks = np.unique(rank[~is_table]) if n_rec else np.zeros(0, np.int64)
            for r in ranks.tolist():
                factor[(rank == r) & ~is_table] = keep_factor(q, int(r))
            prime = np.where(is_table, p_eff, p_eff * factor)
            rank_key = np.where(kind == TABLE, 0, rank)
            # Groups of one (kind, r, p), in key order.
            order_g = np.lexsort((pbits, rank_key, kind)) if n_rec else np.zeros(0, np.int64)
            gk = np.stack((kind[order_g], rank_key[order_g], pbits[order_g])) if n_rec else np.zeros((3, 0), np.int64)
            new = np.ones(n_rec, dtype=bool)
            if n_rec > 1:
                new[1:] = np.any(gk[:, 1:] != gk[:, :-1], axis=0)
            starts = np.flatnonzero(new)
            counts = np.diff(np.append(starts, n_rec))
            exact_rec = np.ones(n_rec, dtype=bool)
            if len(starts) > EXACT_GROUPS:
                rate = counts.astype(np.float64) * prime[order_g[starts]]
                exact_group = rate >= EXACT_MIN_RATE
                exact_rec[order_g] = np.repeat(exact_group, counts)
            # Chain keys: (0, kind, r, bits of p) for exact chains, (1, kind, r, class of p') for binned ones.
            cls = prime.view(np.int64) >> 49
            key3 = np.where(exact_rec, pbits, cls)
            flag = (~exact_rec).astype(np.int64)
            by = np.lexsort((mech, key3, rank_key, kind, flag)) if n_rec else np.zeros(0, np.int64)
            keys = np.stack((flag[by], kind[by], rank_key[by], key3[by])) if n_rec else np.zeros((4, 0), np.int64)
            new = np.ones(n_rec, dtype=bool)
            if n_rec > 1:
                new[1:] = np.any(keys[:, 1:] != keys[:, :-1], axis=0)
            cstart = np.flatnonzero(new)
            self.ch_first = cstart.astype(np.int64)
            self.ch_n = np.diff(np.append(cstart, n_rec)).astype(np.int64)
            self.ch_kind = kind[by][cstart].astype(np.int64)
            self.ch_rank = rank_key[by][cstart].astype(np.int64)
            self.ch_binned = flag[by][cstart].astype(np.int64)
        prime_by = prime[by]
        pmax = np.maximum.reduceat(prime_by, cstart) if n_rec else np.zeros(0)
        self.ch_p = np.ascontiguousarray(pmax, dtype=np.float64)
        self.ch_lk = np.array([log_keep(p) if 0.0 < p < 1.0 else (-math.inf if p >= 1.0 else 0.0)
                               for p in pmax.tolist()], dtype=np.float64)
        self.rec_off = np.ascontiguousarray(off[by])
        self.rec_mech = np.ascontiguousarray(mech[by])
        thr = np.full(n_rec, FULL, dtype=np.int64)
        for c in np.flatnonzero(self.ch_binned).tolist():
            lo, hi = int(cstart[c]), int(cstart[c]) + int(self.ch_n[c])
            pm = float(pmax[c])
            for i in range(lo, hi):
                thr[i] = threshold(float(prime_by[i]), pm)
        self.rec_thr = thr
        self._p_eff = p_eff[by]
        self._prime = prime_by
        self._zero = None

    def zero_arrays(self, log_keep):
        """(ch_z, ch_lz, rec_zthr): zmax and ln(1 - zmax) per chain (0 for a table chain), and the thresholds."""
        if self._zero is None:
            q = self.q
            n_rec = len(self.rec_off)
            z = np.zeros(n_rec)
            for c in range(len(self.ch_first)):
                if self.ch_kind[c] == TABLE:
                    continue
                lo, hi = int(self.ch_first[c]), int(self.ch_first[c] + self.ch_n[c])
                zq = zero_factor(q, int(self.ch_rank[c]))
                for i in range(lo, hi):
                    pp = float(self._prime[i])
                    if pp >= 1.0 or zq == 0.0:
                        continue
                    z[i] = min(1.0, (float(self._p_eff[i]) * zq) / (1.0 - pp))
            zmax = np.zeros(len(self.ch_first))
            zthr = np.full(n_rec, FULL, dtype=np.int64)
            for c in range(len(self.ch_first)):
                lo, hi = int(self.ch_first[c]), int(self.ch_first[c] + self.ch_n[c])
                if hi > lo:
                    zmax[c] = float(z[lo:hi].max())
                    for i in range(lo, hi):
                        zthr[i] = threshold(float(z[i]), float(zmax[c]))
            lz = np.array([log_keep(p) if 0.0 < p < 1.0 else (-math.inf if p >= 1.0 else 0.0)
                           for p in zmax.tolist()], dtype=np.float64)
            self._zero = (zmax, lz, zthr)
        return self._zero


# ---------------------------------------------------------------------------
# The kernels.  Every number below is a uint64 or a float64 computed by IEEE operations in a fixed
# order, so the kernels give the same rows with and without the JIT and on every platform, and the
# C++ walk (sdim._native's chain_walk) gives them too.

_U1 = np.uint64(1)
_U11 = np.uint64(11)
_U32 = np.uint64(32)
_U6 = np.uint64(6)
_U8 = np.uint64(8)
_U63 = np.uint64(63)
_U255 = np.uint64(255)
_LOW11 = np.uint64(2047)
_LOW32 = np.uint64(0xFFFFFFFF)
_GOLD = np.uint64(GOLDEN)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_FULL_U = np.uint64(FULL)
_NEG_INF = -math.inf


@_kernel(inline="always")
def _mix(z):
    """splitmix64's output function."""
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return z ^ (z >> np.uint64(31))


@_kernel(inline="always")
def _seed(state, i, g):
    """Generator i of a block whose state is `state`, into g (4 words)."""
    k = np.uint64(i) * _GOLD
    for j in range(4):
        g[j] = _mix(state[j] + k)


@_kernel(inline="always")
def _step(g):
    """One output of the xoshiro256** generator g (4 words), which moves on."""
    s0 = g[0]
    s1 = g[1]
    s2 = g[2]
    s3 = g[3]
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    g[0] = s0
    g[1] = s1
    g[2] = s2
    g[3] = s3
    return result


@_kernel(inline="always")
def _start_block(state, lanes, aux):
    """The skip lanes (4 x 4 words: word j of lane i in lanes[j, i]) and the aux generator of a block."""
    for lane in range(4):
        k = np.uint64(lane + 1) * _GOLD
        for j in range(4):
            lanes[j, lane] = _mix(state[j] + k)
    _seed(state, AUX, aux)


@_kernel(inline="always")
def _refill(lanes, buf8, ln8):
    """The next 8 draws of the skip stream, two of each lane, and ln(u) of each (`_ln_fast`)."""
    for step in range(2):
        for lane in range(4):
            s0 = lanes[0, lane]
            s1 = lanes[1, lane]
            s2 = lanes[2, lane]
            s3 = lanes[3, lane]
            m = s1 * np.uint64(5)
            buf8[4 * step + lane] = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
            t = s1 << np.uint64(17)
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            lanes[0, lane] = s0
            lanes[1, lane] = s1
            lanes[2, lane] = s2
            lanes[3, lane] = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    for i in range(8):
        ln8[i] = _ln_fast(((buf8[i] >> _U11) << _U1) | _U1)


@_kernel(inline="always")
def _lemire32(g, n, t):
    """A number uniform in [0, n) from the top 32 bits of draws of g, t being 2**32 mod n."""
    while True:
        m = (_step(g) >> _U32) * n
        if (m & _LOW32) >= t:
            return m >> _U32


@_kernel(inline="always")
def _bits_vector(d, rank, aux):
    """The vector of a BITS candidate whose skip drew d (see the module docstring)."""
    n = (_U1 << np.uint64(rank)) - _U1
    m = (d & _LOW11) * n
    if (m & _LOW11) >= (np.uint64(2048) % n):
        return (m >> _U11) + _U1
    return _lemire32(aux, n, np.uint64(1 << 32) % n) + _U1


@_kernel(inline="always")
def _wide_vector(rank, aux, sw):
    """The vector of a WIDE candidate into the words sw."""
    nw = (rank + 63) >> 6
    tail = rank & 63
    while True:
        nonzero = False
        for i in range(nw):
            r = _step(aux)
            if i == nw - 1 and tail != 0:
                r &= (_U1 << np.uint64(tail)) - _U1
            sw[i] = r
            if r != np.uint64(0):
                nonzero = True
        if nonzero:
            return


@_kernel(inline="always")
def _table_slot(tab_info, tab_keep, tab_alias, tb, aux):
    """The row of table tb that a candidate draws."""
    n_alt = tab_info[tb, 1]
    if n_alt <= 1:
        return np.int64(0)
    slot = np.int64(_lemire32(aux, np.uint64(n_alt), np.uint64(tab_info[tb, 4])))
    if _step(aux) >= tab_keep[tab_info[tb, 0] + slot]:
        slot = tab_alias[tab_info[tb, 0] + slot]
    return slot


@_kernel(inline="always")
def _skip_rest(n, x, lk, inv, limit):
    """The rest of `_next_skip` and `_chain_skip`: sdim._geometric._skip given x = ln(u) * inv."""
    if lk == _NEG_INF:
        return 0.0
    delta = (x - inv) * _MARGIN
    if x - delta >= limit:
        return x
    f = np.floor(x)
    if x - f > delta and (f + 1.0) - x > delta:
        return f
    return _skip_exact(n, lk)


@_kernel(inline="always")
def _next_skip(d, lk, inv, limit):
    """
    The skip of draw d for lk = ln(1 - p') and inv = 1 / lk: sdim._geometric._skip of
    n = 2 (d >> 11) + 1, or any value >= limit when the skip is limit or more (0 when lk = -inf).
    """
    n = ((d >> _U11) << _U1) | _U1
    return _skip_rest(n, _ln_fast(n) * inv, lk, inv, limit)


@_kernel(inline="always")
def _chain_skip(d, ln, lk, inv, total, dmax, limit):
    """
    `_next_skip` given ln = `_ln_fast` of the draw, in a chain of `total` positions with
    dmax = (total - inv) * 2**-47.  A quotient x <= total has delta <= dmax (sdim._geometric), so
    when no integer is within dmax of x its floor is the skip; otherwise `_skip` decides.
    """
    x = ln * inv
    f = np.floor(x)
    lo = x - f
    if x <= total and min(lo, 1.0 - lo) > dmax:
        return f
    return _skip_rest(((d >> _U11) << _U1) | _U1, x, lk, inv, limit)


@_kernel(inline="always")
def _chain_lines(first, sh, mask, total, lk, inv, dmax, binned, rec_thr, ent_ptr, ent_code, rowbits, buf, lanes, buf8, ln8,
                 idx, aux):
    """The candidates of a LINE chain in a block of `_walk_bits`.  Returns the next draw's index in buf8."""
    posf = -1.0
    while True:
        if idx == _U8:
            _refill(lanes, buf8, ln8)
            idx = np.uint64(0)
        d = buf8[idx]
        posf += 1.0 + _chain_skip(d, ln8[idx], lk, inv, total, dmax, total - 1.0 - posf)
        idx += _U1
        if posf >= total:
            return idx
        pos = np.uint64(posf)
        j = first + (pos >> sh)
        if binned:
            th = rec_thr[j]
            if th != FULL:
                if (_step(aux) >> _U11) >= np.uint64(th):
                    continue
        row = (pos & mask) * rowbits
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + _U1])
        while e < e1:
            x = row + (ent_code[e] >> _U6)
            buf[x >> _U6] ^= _U1 << (x & _U63)
            e += _U1


@_kernel(inline="always")
def _chain_bits(first, sh, mask, total, lk, inv, dmax, binned, rank, rec_thr, ent_ptr, ent_code, rowbits, buf, lanes, buf8,
                ln8, idx, aux):
    """The candidates of a BITS chain in a block of `_walk_bits`.  Returns the next draw's index in buf8."""
    posf = -1.0
    while True:
        if idx == _U8:
            _refill(lanes, buf8, ln8)
            idx = np.uint64(0)
        d = buf8[idx]
        posf += 1.0 + _chain_skip(d, ln8[idx], lk, inv, total, dmax, total - 1.0 - posf)
        idx += _U1
        if posf >= total:
            return idx
        pos = np.uint64(posf)
        j = first + (pos >> sh)
        if binned:
            th = rec_thr[j]
            if th != FULL:
                if (_step(aux) >> _U11) >= np.uint64(th):
                    continue
        row = (pos & mask) * rowbits
        v = _bits_vector(d, rank, aux)
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + _U1])
        while e < e1:
            code = ent_code[e]
            x = row + (code >> _U6)
            buf[x >> _U6] ^= ((v >> (code & _U63)) & _U1) << (x & _U63)
            e += _U1


@_kernel(inline="always")
def _chain_general(first, sh, mask, total, lk, inv, dmax, binned, kind, rank, rec_thr, ent_ptr, ent_code, ent_gw, rec_table,
                   tab_info, tab_keep, tab_alias, tab_coef, rowbits, buf, sw, lanes, buf8, ln8, idx, aux):
    """The candidates of a WIDE or TABLE chain in a block of `_walk_bits`.  Returns the next draw's index."""
    posf = -1.0
    while True:
        if idx == _U8:
            _refill(lanes, buf8, ln8)
            idx = np.uint64(0)
        d = buf8[idx]
        posf += 1.0 + _chain_skip(d, ln8[idx], lk, inv, total, dmax, total - 1.0 - posf)
        idx += _U1
        if posf >= total:
            return idx
        pos = np.uint64(posf)
        j = first + (pos >> sh)
        if binned:
            th = rec_thr[j]
            if th != FULL:
                if (_step(aux) >> _U11) >= np.uint64(th):
                    continue
        row = (pos & mask) * rowbits
        if kind == WIDE:
            _wide_vector(rank, aux, sw)
        else:
            tb = rec_table[j]
            slot = _table_slot(tab_info, tab_keep, tab_alias, tb, aux)
            base = tab_info[tb, 2] + slot * tab_info[tb, 3]
            for i in range((tab_info[tb, 3] + 63) >> 6):
                sw[i] = np.uint64(0)
            for g in range(tab_info[tb, 3]):
                if tab_coef[base + g] & _U1:
                    sw[g >> 6] |= _U1 << np.uint64(g & 63)
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + _U1])
        while e < e1:
            code = ent_code[e]
            x = row + (code >> _U6)
            buf[x >> _U6] ^= ((sw[ent_gw[e]] >> (code & _U63)) & _U1) << (x & _U63)
            e += _U1


@_kernel(nogil=True)
def _walk_bits(c_lo, c_hi, states, b0, ch_first, ch_n, ch_kind, ch_rank, ch_p, ch_lk, ch_binned, rec_off, rec_thr,
               ent_ptr, ent_code, ent_gw, rec_table, tab_info, tab_keep, tab_alias, tab_coef, nd, no, out_det,
               out_obs, mode, little):
    """
    Draws blocks c_lo .. c_hi - 1 of a model at q = 2 from the states states[c], block c being block
    b0 + c of the stream, into the rows of out_det and out_obs (those that exist) from
    block_start(b0 + c) - block_start(b0) on.  Row s of a block is the bits 8 R s onwards of a
    buffer of words, R = ceil(nd / 8) + ceil(no / 8): the detectors, then the observables from bit
    8 ceil(nd / 8) of the row, the layout of stim's bit-packed rows.  Record j flips bit
    ent_code[e] >> 6 of the row for e in ent_ptr[j] .. ent_ptr[j + 1] - 1 when its generator g has
    coefficient 1, with g % 64 = ent_code[e] % 64 and g // 64 = ent_gw[e] (`q2_entries`);
    rec_table[j] is its table, or -1.  mode 0 copies the bytes of
    each row to bit-packed uint8 rows, mode 1 spreads them to uint8 rows of one value per byte
    (little-endian machines, C-contiguous rows) and mode 2 writes one value at a time.  `little`
    says that the machine is little-endian.
    """
    nbd = (nd + 7) >> 3
    row_bytes = nbd + ((no + 7) >> 3)
    rows = out_obs.shape[0]
    buf = np.zeros(((BLOCK * row_bytes + 7) >> 3) + 1, dtype=np.uint64)
    lanes = np.zeros((4, 4), dtype=np.uint64)
    aux = np.zeros(4, dtype=np.uint64)
    buf8 = np.zeros(8, dtype=np.uint64)
    ln8 = np.zeros(8, dtype=np.float64)
    most = 1
    for k in range(ch_first.shape[0]):
        most = max(most, (ch_rank[k] + 63) >> 6)
    for t in range(tab_info.shape[0]):
        most = max(most, (tab_info[t, 3] + 63) >> 6)
    sw = np.zeros(most, dtype=np.uint64)
    rowbits = np.uint64(8 * row_bytes)
    n_chains = ch_first.shape[0]
    totals = np.empty(n_chains, dtype=np.float64)
    invs = np.empty(n_chains, dtype=np.float64)
    dmaxs = np.empty(n_chains, dtype=np.float64)
    for k in range(n_chains):
        invs[k] = 1.0 / ch_lk[k] if ch_lk[k] != 0.0 else 0.0
    start0 = _block_start(b0)
    last_shift = -1
    for c in range(c_lo, c_hi):
        b = b0 + c
        shift = _block_shift(b)
        if shift != last_shift:
            last_shift = shift
            for k in range(n_chains):
                totals[k] = np.float64(ch_n[k] << shift)
                dmaxs[k] = (totals[k] - invs[k]) * _MARGIN
        sh = np.uint64(shift)
        mask = (_U1 << sh) - _U1
        size = 1 << shift
        _start_block(states[c], lanes, aux)
        buf[:((size * row_bytes + 7) >> 3) + 1] = 0
        idx = _U8
        for k in range(n_chains):
            if ch_p[k] <= 0.0:
                continue
            total = totals[k]
            lk = ch_lk[k]
            inv = invs[k]
            kind = ch_kind[k]
            binned = ch_binned[k] != 0
            first = np.uint64(ch_first[k])
            dmax = dmaxs[k]
            if kind == LINE:
                idx = _chain_lines(first, sh, mask, total, lk, inv, dmax, binned, rec_thr, ent_ptr, ent_code,
                                   rowbits, buf, lanes, buf8, ln8, idx, aux)
            elif kind == BITS:
                idx = _chain_bits(first, sh, mask, total, lk, inv, dmax, binned, ch_rank[k], rec_thr, ent_ptr,
                                  ent_code, rowbits, buf, lanes, buf8, ln8, idx, aux)
            else:
                idx = _chain_general(first, sh, mask, total, lk, inv, dmax, binned, kind, ch_rank[k], rec_thr,
                                     ent_ptr, ent_code, ent_gw, rec_table, tab_info, tab_keep, tab_alias, tab_coef,
                                     rowbits, buf, sw, lanes, buf8, ln8, idx, aux)
        row0 = _block_start(b) - start0
        n_rows = min(size, rows - row0)
        if n_rows <= 0:
            continue
        if mode == 0:
            _copy_rows(buf, row_bytes, 0, out_det, row0, n_rows, nbd, little)
            _copy_rows(buf, row_bytes, nbd, out_obs, row0, n_rows, row_bytes - nbd, little)
        else:
            _spread_bits(buf, row_bytes, 0, out_det, row0, n_rows, nd, mode == 1)
            _spread_bits(buf, row_bytes, nbd, out_obs, row0, n_rows, no, mode == 1)


@_kernel
def _q2_arrays(pack, rec_off, tab_info, nd, obs_bit):
    """The arrays of `q2_entries` (with the bits and generators apart), in two passes over the records' blocks."""
    n = rec_off.shape[0]
    ent_ptr = np.zeros(n + 1, dtype=np.int64)
    for j in range(n):
        off = rec_off[j]
        head = pack[off]
        ng = head if head >= 0 else tab_info[-head - 1, 3]
        p = off + 1
        c = 0
        for g in range(ng):
            size = pack[p]
            p += 1
            for e in range(size):
                if pack[p + 1] & 1:
                    c += 1
                p += 2
        ent_ptr[j + 1] = ent_ptr[j] + c
    ent_bit = np.empty(ent_ptr[n], dtype=np.int64)
    ent_gen = np.empty(ent_ptr[n], dtype=np.int64)
    rec_table = np.empty(n, dtype=np.int64)
    for j in range(n):
        off = rec_off[j]
        head = pack[off]
        rec_table[j] = -head - 1 if head < 0 else -1
        ng = head if head >= 0 else tab_info[-head - 1, 3]
        p = off + 1
        k = ent_ptr[j]
        for g in range(ng):
            size = pack[p]
            p += 1
            for e in range(size):
                if pack[p + 1] & 1:
                    t = np.int64(pack[p])
                    ent_bit[k] = t if t < nd else obs_bit + t - nd
                    ent_gen[k] = g
                    k += 1
                p += 2
    return ent_ptr, ent_bit, ent_gen, rec_table


def q2_entries(pack, rec_off, tab_info, nd: int) -> tuple:
    """
    (ent_ptr, ent_code, ent_gw, rec_table) of `_walk_bits`: the entries of each record's block with
    an odd coefficient, as 64 times the bit of its target in a row (detectors from bit 0, observables
    from bit 8 * ceil(nd / 8)) plus g % 64 for its generator g, and g // 64, and the table of each
    record (-1 for none).
    """
    ent_ptr, ent_bit, ent_gen, rec_table = _q2_arrays(pack, rec_off, tab_info, nd, 8 * ((nd + 7) >> 3))
    code = ((ent_bit << 6) | (ent_gen & 63)).astype(np.uint64)
    return ent_ptr, code, ent_gen >> 6, rec_table


@_kernel(inline="always")
def _grow(a, need):
    """a, or a copy of it at least twice as long when it holds fewer than need items."""
    if need <= a.shape[0]:
        return a
    b = np.empty(max(need, 2 * a.shape[0]), dtype=a.dtype)
    b[:a.shape[0]] = a
    return b


@_kernel(inline="always")
def _next4(s0, s1, s2, s3):
    """One output of the xoshiro256** state (s0, s1, s2, s3), and the state after it."""
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    return result, s0, s1, s2, s3


@_kernel(inline="always")
def _lemire4(n, t, s0, s1, s2, s3):
    """`_lemire32` on the state (s0, s1, s2, s3): the number and the state after it."""
    while True:
        r, s0, s1, s2, s3 = _next4(s0, s1, s2, s3)
        m = (r >> _U32) * n
        if (m & _LOW32) >= t:
            return m >> _U32, s0, s1, s2, s3


@_kernel(inline="always")
def _binary4(kind, rank, d, coef, s0, s1, s2, s3):
    """The binary subgroup coefficients for a fired list. Dense binary draws use _walk_bits."""
    if kind == LINE:
        coef[0] = _U1
    elif kind == BITS:
        n = (_U1 << np.uint64(rank)) - _U1
        m = (d & _LOW11) * n
        if (m & _LOW11) >= (np.uint64(2048) % n):
            v = (m >> _U11) + _U1
        else:
            v, s0, s1, s2, s3 = _lemire4(n, np.uint64(1 << 32) % n, s0, s1, s2, s3)
            v += _U1
        for g in range(rank):
            coef[g] = (v >> np.uint64(g)) & _U1
    elif kind == WIDE:
        nw = (rank + 63) >> 6
        tail = rank & 63
        while True:
            nonzero = False
            for i in range(nw):
                r, s0, s1, s2, s3 = _next4(s0, s1, s2, s3)
                if i == nw - 1 and tail != 0:
                    r &= (_U1 << np.uint64(tail)) - _U1
                for g in range(64 * i, min(rank, 64 * i + 64)):
                    coef[g] = (r >> np.uint64(g - 64 * i)) & _U1
                if r != np.uint64(0):
                    nonzero = True
            if nonzero:
                break
    return s0, s1, s2, s3


@_kernel(inline="always")
def _table4(tb, tab_info, tab_keep, tab_alias, tab_coef, coef, s0, s1, s2, s3):
    """Draw a row of table tb into coef and return its slot and updated aux state."""
    n_alt = tab_info[tb, 1]
    slot = np.int64(0)
    if n_alt > 1:
        a, s0, s1, s2, s3 = _lemire4(np.uint64(n_alt), np.uint64(tab_info[tb, 4]), s0, s1, s2, s3)
        slot = np.int64(a)
        r, s0, s1, s2, s3 = _next4(s0, s1, s2, s3)
        if r >= tab_keep[tab_info[tb, 0] + slot]:
            slot = tab_alias[tab_info[tb, 0] + slot]
    base = tab_info[tb, 2] + slot * tab_info[tb, 3]
    for g in range(tab_info[tb, 3]):
        coef[g] = tab_coef[base + g]
    return slot, s0, s1, s2, s3


@_kernel(inline="always")
def _add_gens(rec_gen, gen_ent, ent_tgt, ent_val, j, coef, qu, nprime, flat, row):
    """Adds sum_g coef[g] * generator_g of record j to the row of flat starting at row (residues mod q)."""
    g0 = np.uint64(rec_gen[j])
    g1 = np.uint64(rec_gen[j + _U1])
    g = g0
    while g < g1:
        a = coef[g - g0]
        if a != np.uint64(0):
            e = np.uint64(gen_ent[g])
            e1 = np.uint64(gen_ent[g + _U1])
            while e < e1:
                v = ent_val[e]
                if nprime != np.uint64(0):
                    prod = a * v
                    m = ((prod & _LOW32) * nprime) & _LOW32
                    x = (prod + m * qu) >> _U32
                    inc = x - qu if x >= qu else x
                else:
                    inc = (a * v) % qu
                k = row + np.uint64(ent_tgt[e])
                y = np.uint64(flat[k]) + inc
                flat[k] = y - qu if y >= qu else y
                e += _U1
        g += _U1


@_kernel
def _qn_arrays(pack, rec_off, tab_info):
    """The arrays of `qn_entries`, in two passes over the records' blocks."""
    n = rec_off.shape[0]
    rec_gen = np.zeros(n + 1, dtype=np.int64)
    n_ent = 0
    for j in range(n):
        off = rec_off[j]
        head = pack[off]
        ng = head if head >= 0 else tab_info[-head - 1, 3]
        rec_gen[j + 1] = rec_gen[j] + ng
        p = off + 1
        for g in range(ng):
            size = pack[p]
            n_ent += size
            p += 1 + 2 * size
    gen_ent = np.zeros(rec_gen[n] + 1, dtype=np.int64)
    ent_tgt = np.empty(n_ent, dtype=np.int64)
    ent_val = np.empty(n_ent, dtype=np.uint64)
    rec_table = np.empty(n, dtype=np.int64)
    k = 0
    e = 0
    for j in range(n):
        off = rec_off[j]
        head = pack[off]
        rec_table[j] = -head - 1 if head < 0 else -1
        ng = head if head >= 0 else tab_info[-head - 1, 3]
        p = off + 1
        for g in range(ng):
            size = pack[p]
            p += 1
            for i in range(size):
                ent_tgt[e] = pack[p]
                ent_val[e] = np.uint64(pack[p + 1])
                e += 1
                p += 2
            k += 1
            gen_ent[k] = e
    return rec_gen, gen_ent, ent_tgt, ent_val, rec_table


def qn_entries(pack, rec_off, tab_info) -> tuple:
    """
    (rec_gen, gen_ent, ent_tgt, ent_val, rec_table) of the residue walk: the generators of record j
    are rec_gen[j] .. rec_gen[j + 1] - 1, the entries of generator g are gen_ent[g] ..
    gen_ent[g + 1] - 1, each a target (a column: detectors, then observables) and its value as in
    `pack`, and rec_table[j] is the table of record j, or -1.
    """
    return _qn_arrays(pack, rec_off, tab_info)


@_kernel(nogil=True)
def _walk_table(c_lo, c_hi, states, first, lk, tb, tab_info, tab_keep, tab_alias, shifts, det, obs):
    """Draw a single table with the same skip lanes and auxiliary stream as the residue walk."""
    lanes = np.empty((4, 4), dtype=np.uint64)
    aux = np.empty(4, dtype=np.uint64)
    words = np.empty(8, dtype=np.uint64)
    logs = np.empty(8, dtype=np.float64)
    inv = 1.0 / lk
    slots = np.empty(BLOCK, dtype=np.uint8)
    nd = det.shape[1]
    for c in range(c_lo, c_hi):
        _start_block(states[c], lanes, aux)
        base = _block_start(first + c) - _block_start(first)
        size = 1 << _block_shift(first + c)
        rows = min(size, len(det) - base)
        slots[:rows] = 0
        total = float(size)
        dmax = (total - inv) * _MARGIN
        pos = -1.0
        i = 8
        while True:
            if i == 8:
                _refill(lanes, words, logs)
                i = 0
            pos += 1.0 + _chain_skip(words[i], logs[i], lk, inv, total, dmax, total - 1.0 - pos)
            i += 1
            if pos >= rows:
                break
            slots[int(pos)] = 1 + _table_slot(tab_info, tab_keep, tab_alias, tb, aux)
        for s in range(rows):
            row = slots[s]
            for j in range(nd):
                det[base + s, j] = shifts[row, j]
            for j in range(obs.shape[1]):
                obs[base + s, j] = shifts[row, nd + j]


@_kernel(inline="always")
def _listed(ev_c, rec_gen, ev_j, e):
    """How many numbers the fired lists give event e: its row for a table, else its coefficients."""
    ng = rec_gen[ev_j[e] + 1] - rec_gen[ev_j[e]]
    n = ev_c[e + 1] - ev_c[e]
    return 1 if n > ng else n


def _make_walk_residues(name: str, record: bool):
    """The residue walk (any q), and with `record` the walk that also lists every firing, named `name`."""

    def walk(c_lo, c_hi, states, b0, ch_first, ch_n, ch_kind, ch_rank, ch_p, ch_lk, ch_binned, rec_off, rec_thr,
             rec_gen, gen_ent, ent_tgt, ent_val, rec_table, tab_info, tab_keep, tab_alias, tab_coef, q, nprime, nd,
             buf, out_det, out_obs, rec_mech, ch_z, ch_lz, rec_zthr, capacity):
        rows = out_obs.shape[0]
        cols = buf.shape[1]
        flat = buf.reshape(-1)
        qu = np.uint64(q)
        t_q = np.uint64((1 << 32) % q)
        t_q1 = np.uint64((1 << 32) % (q - 1)) if q > 2 else np.uint64(0)
        lanes = np.zeros((4, 4), dtype=np.uint64)
        aux = np.zeros(4, dtype=np.uint64)
        buf8 = np.zeros(8, dtype=np.uint64)
        ln8 = np.zeros(8, dtype=np.float64)
        n_chains = ch_first.shape[0]
        most = 1
        for k in range(n_chains):
            most = max(most, ch_rank[k])
        for t in range(tab_info.shape[0]):
            most = max(most, tab_info[t, 3])
        coef = np.zeros(most, dtype=np.uint64)
        totals = np.empty(n_chains, dtype=np.float64)
        invs = np.empty(n_chains, dtype=np.float64)
        dmaxs = np.empty(n_chains, dtype=np.float64)
        for k in range(n_chains):
            invs[k] = 1.0 / ch_lk[k] if ch_lk[k] != 0.0 else 0.0
        start0 = _block_start(b0)
        if record:
            zg = np.zeros(4, dtype=np.uint64)
            task_row0 = _block_start(b0 + c_lo) - start0
            task_rows = max(0, min(rows, _block_start(b0 + c_hi) - start0) - task_row0)
            counts = np.zeros(task_rows, dtype=np.int64)
            out_m = np.empty(capacity, dtype=np.int64)
            out_c = np.empty(capacity * 2, dtype=np.int64)
            n_out = 0
            n_outc = 0
            ev_j = np.empty(64, dtype=np.int64)
            ev_s = np.empty(64, dtype=np.int64)
            ev_pos = np.empty(64, dtype=np.int64)
            ev_c = np.empty(65, dtype=np.int64)
            ev_coef = np.empty(256, dtype=np.int64)
            ch_lo = np.zeros(n_chains, dtype=np.int64)
            ch_hi = np.zeros(n_chains, dtype=np.int64)
            per_shot = np.zeros(BLOCK + 1, dtype=np.int64)
        ucols = np.uint64(cols)
        last_shift = -1
        for c in range(c_lo, c_hi):
            b = b0 + c
            shift = _block_shift(b)
            if shift != last_shift:
                last_shift = shift
                for k in range(n_chains):
                    totals[k] = np.float64(ch_n[k] << shift)
                    dmaxs[k] = (totals[k] - invs[k]) * _MARGIN
            sh = np.uint64(shift)
            mask = (_U1 << sh) - _U1
            size = 1 << shift
            _start_block(states[c], lanes, aux)
            a0 = aux[0]
            a1 = aux[1]
            a2 = aux[2]
            a3 = aux[3]
            buf[:size] = 0
            idx = _U8
            n_ev = 0
            n_evc = 0
            for k in range(n_chains):
                if record:
                    ch_lo[k] = n_ev
                    ch_hi[k] = n_ev
                if ch_p[k] <= 0.0:
                    continue
                total = totals[k]
                first = np.uint64(ch_first[k])
                kind = ch_kind[k]
                rank = ch_rank[k]
                lk = ch_lk[k]
                inv = invs[k]
                dmax = dmaxs[k]
                binned = ch_binned[k] != 0
                posf = -1.0
                while True:
                    if idx == _U8:
                        _refill(lanes, buf8, ln8)
                        idx = np.uint64(0)
                    d = buf8[idx]
                    posf += 1.0 + _chain_skip(d, ln8[idx], lk, inv, total, dmax, total - 1.0 - posf)
                    idx += _U1
                    if posf >= total:
                        break
                    pos = np.uint64(posf)
                    j = first + (pos >> sh)
                    s = pos & mask
                    if binned:
                        th = rec_thr[j]
                        if th != FULL:
                            r, a0, a1, a2, a3 = _next4(a0, a1, a2, a3)
                            if (r >> _U11) >= np.uint64(th):
                                continue
                    tb = rec_table[j]
                    slot = np.int64(-1)
                    if kind == MANY:
                        while True:
                            nonzero = False
                            for g in range(rank):
                                while True:
                                    r, a0, a1, a2, a3 = _next4(a0, a1, a2, a3)
                                    m = (r >> _U32) * qu
                                    if (m & _LOW32) >= t_q:
                                        break
                                coef[g] = m >> _U32
                                if coef[g] != np.uint64(0):
                                    nonzero = True
                            if nonzero:
                                break
                    elif kind == ONE:
                        while True:
                            r, a0, a1, a2, a3 = _next4(a0, a1, a2, a3)
                            m = (r >> _U32) * np.uint64(q - 1)
                            if (m & _LOW32) >= t_q1:
                                break
                        coef[0] = (m >> _U32) + _U1
                    elif kind == TABLE:
                        slot, a0, a1, a2, a3 = _table4(tb, tab_info, tab_keep, tab_alias, tab_coef, coef,
                                                       a0, a1, a2, a3)
                    elif record:
                        a0, a1, a2, a3 = _binary4(kind, rank, d, coef, a0, a1, a2, a3)
                    _add_gens(rec_gen, gen_ent, ent_tgt, ent_val, j, coef, qu, nprime, flat, s * ucols)
                    if record:
                        ng = rec_gen[j + _U1] - rec_gen[j]
                        nc = (1 if slot >= 0 else 0) + ng
                        ev_j = _grow(ev_j, n_ev + 1)
                        ev_s = _grow(ev_s, n_ev + 1)
                        ev_pos = _grow(ev_pos, n_ev + 1)
                        ev_c = _grow(ev_c, n_ev + 2)
                        ev_coef = _grow(ev_coef, n_evc + nc)
                        ev_j[n_ev] = j
                        ev_s[n_ev] = s
                        ev_pos[n_ev] = pos
                        ev_c[n_ev] = n_evc
                        # The coefficients, then the row of a table.
                        for g in range(ng):
                            ev_coef[n_evc + g] = np.int64(coef[g])
                        if slot >= 0:
                            ev_coef[n_evc + ng] = slot
                        n_ev += 1
                        n_evc += nc
                if record:
                    ch_hi[k] = n_ev
            row0 = _block_start(b) - start0
            n_rows = min(size, rows - row0)
            if record:
                # The zero firings, chain by chain, where the walk put no firing.
                _seed(states[c], ZERO, zg)
                for k in range(n_chains):
                    if ch_kind[k] == TABLE or ch_z[k] <= 0.0:
                        continue
                    n = ch_n[k]
                    total = np.float64(n << shift)
                    first = ch_first[k]
                    lz = ch_lz[k]
                    inv = 1.0 / lz
                    binned = ch_binned[k] != 0
                    i = ch_lo[k]
                    posf = -1.0
                    while True:
                        posf += 1.0 + _next_skip(_step(zg), lz, inv, total - 1.0 - posf)
                        if posf >= total:
                            break
                        pos = np.int64(posf)
                        j = first + (pos >> shift)
                        if binned:
                            th = rec_zthr[j]
                            if th != FULL:
                                if (_step(zg) >> _U11) >= np.uint64(th):
                                    continue
                        while i < ch_hi[k] and ev_pos[i] < pos:
                            i += 1
                        if i < ch_hi[k] and ev_pos[i] == pos:
                            continue
                        ng = rec_gen[j + 1] - rec_gen[j]
                        ev_j = _grow(ev_j, n_ev + 1)
                        ev_s = _grow(ev_s, n_ev + 1)
                        ev_pos = _grow(ev_pos, n_ev + 1)
                        ev_c = _grow(ev_c, n_ev + 2)
                        ev_coef = _grow(ev_coef, n_evc + ng)
                        ev_j[n_ev] = j
                        ev_s[n_ev] = pos & (size - 1)
                        ev_pos[n_ev] = pos
                        ev_c[n_ev] = n_evc
                        for g in range(ng):
                            ev_coef[n_evc + g] = 0
                        n_ev += 1
                        n_evc += ng
                ev_c[n_ev] = n_evc
                # The block's events by shot, in the order they came.
                per_shot[:] = 0
                for e in range(n_ev):
                    per_shot[ev_s[e] + 1] += 1
                for s2 in range(BLOCK):
                    per_shot[s2 + 1] += per_shot[s2]
                kept = per_shot[max(n_rows, 0)]
                kept_c = 0
                for e in range(n_ev):
                    if ev_s[e] < n_rows:
                        kept_c += _listed(ev_c, rec_gen, ev_j, e)
                out_m = _grow(out_m, n_out + kept)
                out_c = _grow(out_c, n_outc + kept_c)
                place = per_shot.copy()
                cplace = np.zeros(BLOCK + 1, dtype=np.int64)
                for e in range(n_ev):
                    if ev_s[e] < n_rows:
                        cplace[ev_s[e] + 1] += _listed(ev_c, rec_gen, ev_j, e)
                for s2 in range(BLOCK):
                    cplace[s2 + 1] += cplace[s2]
                for e in range(n_ev):
                    s2 = ev_s[e]
                    if s2 >= n_rows:
                        continue
                    out_m[n_out + place[s2]] = rec_mech[ev_j[e]]
                    place[s2] += 1
                    x0 = ev_c[e]
                    ng = rec_gen[ev_j[e] + 1] - rec_gen[ev_j[e]]
                    if ev_c[e + 1] - x0 > ng:
                        # A table's firing lists its row alone.
                        x0 += ng
                    for x in range(x0, ev_c[e + 1]):
                        out_c[n_outc + cplace[s2]] = ev_coef[x]
                        cplace[s2] += 1
                for s2 in range(max(n_rows, 0)):
                    counts[row0 - task_row0 + s2] = per_shot[s2 + 1] - per_shot[s2]
                n_out += kept
                n_outc += kept_c
            if n_rows > 0:
                _copy_residues(buf, out_det, out_obs, row0, n_rows, nd)
        if record:
            return counts, out_m[:n_out], out_c[:n_outc]

    walk.__name__ = walk.__qualname__ = name
    return walk


_walk_residues = _kernel(nogil=True)(_make_walk_residues("_walk_residues", False))
_walk_fired = _kernel(nogil=True)(_make_walk_residues("_walk_fired", True))


def _native():
    return _backend._native_chain()


@functools.cache
def _dem():
    """The module sdim.dem, which imports this one, for what the walk reads from it at each call."""
    from . import dem
    return dem


class ChainWalk:
    """
    A model packed for the walk: its `ChainPlan` and the arrays of `sdim.dem._sampler_arrays` it reads.

    `draw` fills rows from blocks of a `sdim.dem._BlockStream`, and `draw_fired` lists the firings too.

    Args:
        arrays (tuple): What `sdim.dem._sampler_arrays` returns: (cost, args).
        mech (np.ndarray): The mechanism of every block, binned ones then always-on ones (the
            info_mech and always_mech of the fired arrays, put together).
        num_detectors, num_observables (int): Of the model.
    """

    @classmethod
    def of_model(cls, dem):
        """
        The walk of a model (an `EmptyWalk` for one without mechanisms), packed once per call.

        Raises:
            ValueError: As `DetectorErrorModel.sample`.
        """
        from .dem import _native_sampler_plan, _python_sampler_arrays, _sampler_dimension
        nd, no = int(dem.num_detectors), int(dem.num_observables)
        if not dem.mechanisms:
            return EmptyWalk(nd, no)
        # Preserve both getter reads: the walk checked the dimension before the packer read it.
        _sampler_dimension(dem)
        d = _sampler_dimension(dem)
        flat = []
        logs = []

        def prepare_walk():
            if _native() is None:
                return None
            from .dem import _cached_log_keep

            def chain_log(p):
                value = _cached_log_keep(p)
                logs.append(value)
                return value

            return chain_log

        packed = _native_sampler_plan(dem, d, flat, (nd, no, prepare_walk))
        if packed is None:
            arrays = _python_sampler_arrays(dem, d, flat)
        elif isinstance(packed, tuple):
            arrays = packed
        elif packed.chain() is None and not logs:
            # Tiny probabilities need NumPy's original rounding diagnostics on the same snapshot.
            arrays, flat = packed.arrays(), packed.flat()
        else:
            def source():
                info, always, _ = packed.flat()[1]
                return packed.arrays(), np.concatenate((info, always))

            walk = cls.from_core(packed, d, nd, no, lambda: packed.flat()[1][2], source)
            walk._direct_logs = logs
            return walk
        info_mech, always_mech, num_coefficients = flat[1]
        return cls(arrays, np.concatenate((info_mech, always_mech)), nd, no, num_coefficients)

    def __init__(self, arrays, mech, num_detectors: int, num_observables: int, num_coefficients=None):
        self.num_coefficients = num_coefficients
        self.num_detectors = int(num_detectors)
        self.num_observables = int(num_observables)
        self.cost = arrays[0]
        self.q = int(arrays[1][7])
        self._source = lambda: (arrays, mech)
        self._unpacked = None
        self._q2 = None
        self._qn = None
        native = _native()
        self.native_plan = None
        if native is not None:
            p = self.plan
            tab_info, tab_keep, tab_alias, tab_coef = self.tables
            self.native_plan = native.chain_walk_plan(
                self.q, self.num_detectors, self.num_observables, p.ch_first, p.ch_n, p.ch_kind, p.ch_rank, p.ch_p,
                p.ch_lk, p.ch_binned, p.rec_off, p.rec_thr, self.pack, tab_info, tab_keep, tab_alias, tab_coef,
                int(self.nprime))

    @classmethod
    def from_core(cls, core, q: int, num_detectors: int, num_observables: int, num_coefficients, source):
        """
        The walk of a sampler whose model sdim._native's DemSamplerCore packed: its ChainWalkPlan
        draws the rows, and the Python arrays are made from source() = (arrays, mech) only when a
        numba kernel needs them (the fired lists, or a plan the native walk refused).
        """
        self = object.__new__(cls)
        self.num_coefficients = num_coefficients
        self.num_detectors = int(num_detectors)
        self.num_observables = int(num_observables)
        self.cost = core.cost
        self._source = source
        self._unpacked = None
        self._q2 = None
        self._qn = None
        self.q = int(q)
        self.native_plan = core.chain() if _native() is not None else None
        return self

    def _unpack(self):
        """The Python side of the walk: (plan, pack, tables, nprime, chain_args, work_dtype), made once."""
        made = self._unpacked
        if made is None:
            from .dem import _cached_log_keep
            arrays, mech = self._source()
            (_, _, _, info, _, always_off, pack, d, _, nprime, tab_info, tab_keep, tab_alias, tab_coef) = arrays[1]
            # A declined direct draw must not call the log hooks or touch the cache twice.
            logs = getattr(self, "_direct_logs", None)
            log_keep = _cached_log_keep
            if logs is not None:
                values = iter(logs)

                def log_keep(p):
                    return next(values)
            plan = ChainPlan(self.q, mech, info, always_off, pack, tab_info, log_keep)
            chain_args = (plan.ch_first, plan.ch_n, plan.ch_kind, plan.ch_rank, plan.ch_p, plan.ch_lk, plan.ch_binned,
                          plan.rec_off, plan.rec_thr)
            work_dtype = np.uint8 if self.q <= 1 << 8 else np.uint16 if self.q <= 1 << 16 else np.uint32
            made = (plan, pack, (tab_info, tab_keep, tab_alias, tab_coef), np.uint64(nprime), chain_args, work_dtype)
            self._unpacked = made
        return made

    plan = property(lambda self: self._unpack()[0], doc="The `ChainPlan` of the model.")
    pack = property(lambda self: self._unpack()[1], doc="The `pack` of sdim.dem._sampler_arrays.")
    tables = property(lambda self: self._unpack()[2], doc="(tab_info, tab_keep, tab_alias, tab_coef).")
    nprime = property(lambda self: self._unpack()[3], doc="-q**-1 mod 2**32 for odd q, else 0.")
    chain_args = property(lambda self: self._unpack()[4], doc="The plan's arrays the kernels take.")
    work_dtype = property(lambda self: self._unpack()[5], doc="The dtype of the residue buffer.")

    @property
    def q2(self):
        """`q2_entries` of the model, made on first use."""
        if self._q2 is None:
            self._q2 = q2_entries(self.pack, self.plan.rec_off, self.tables[0], self.num_detectors)
        return self._q2

    @property
    def qn(self):
        """`qn_entries` of the model, made on first use."""
        if self._qn is None:
            self._qn = qn_entries(self.pack, self.plan.rec_off, self.tables[0])
        return self._qn

    def _tasks(self, first: int, shots: int):
        n_blocks = blocks_for(first, shots)
        if n_blocks <= 1:
            return n_blocks, 1, 1, [0, n_blocks]
        dem = _dem()
        n_threads = dem._thread_count() if shots * self.cost > dem._SAMPLE_PARALLEL_WORK else 1
        n_tasks = min(n_blocks, n_threads * dem._SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
        return n_blocks, n_threads, n_tasks, [n_blocks * i // n_tasks for i in range(n_tasks + 1)]

    def _small_table_rows(self, dtype):
        """Precompute the shifts of a single table, or the sum of fixed shifts. Row zero means no firing."""
        plan = self.plan
        if not (len(plan.ch_kind) == 1 and plan.ch_kind[0] == TABLE and not plan.ch_binned[0]
                and len(self.pack) <= 4096 and self.num_detectors + self.num_observables <= 4096):
            return None
        tab_info, _, _, tab_coef = self.tables
        q = self.q
        pack = self.pack.tolist()
        starts = plan.rec_off.tolist()
        tb = -pack[starts[0]] - 1
        count = int(tab_info[tb, 1])
        fixed = plan.ch_p[0] == 1 and (tab_info[:, 1] == 1).all()
        if not fixed and (len(starts) != 1 or count > 16 or count * len(pack) > 4096):
            return None
        # Odd-q generator values in pack have already been multiplied by 2**32.
        scale = pow(1 << 32, -1, q) if q & 1 else 1
        nd = self.num_detectors
        shifts = np.zeros((count + 1, nd + self.num_observables), dtype=dtype)
        for start in starts:
            table = -pack[start] - 1
            base, width = map(int, tab_info[table, 2:4])
            for row in range(count):
                shift = shifts[row + 1]
                pos = start + 1
                for g in range(width):
                    a = int(tab_coef[base + row * width + g]) * scale % q
                    size = pack[pos]
                    pos += 1
                    for _ in range(size):
                        target = pack[pos]
                        shift[target] = (int(shift[target]) + a * pack[pos + 1]) % q
                        pos += 2
        return shifts, tb, fixed

    def draw(self, stream, first: int, det, obs, bit_packed: bool, warm: bool = False) -> int:
        """
        Fills det and obs with the rows of blocks first, first + 1, ... of `stream`: bit-packed uint8
        rows at q = 2 with `bit_packed`, one value per entry otherwise.  A last block with room for
        k rows fewer than its own gets its first k rows.  Every row is written.  `warm` says that
        every page of det was touched before, which lets the native walk write large dense rows
        with streaming stores.  Returns the block after the last one used.
        """
        shots = det.shape[0]
        n_blocks, n_threads, n_tasks, bounds = self._tasks(first, shots)
        if shots == 0:
            return first + n_blocks
        states = stream.states(first, n_blocks)
        nd, no = self.num_detectors, self.num_observables
        plan = self.native_plan
        _run_tasks = _dem()._run_tasks
        if plan is not None:
            native = _native()
            if native is not None:
                isa = _backend.native_isa()
                if n_tasks == 1:
                    if native.chain_walk(plan, first, 0, n_blocks, states, det, obs, bool(bit_packed), isa, warm):
                        return first + n_blocks
                else:
                    done = [False] * n_tasks

                    def task(i):
                        done[i] = native.chain_walk(plan, first, bounds[i], bounds[i + 1], states, det, obs,
                                                    bool(bit_packed), isa, warm)

                    _run_tasks(task, n_tasks, n_threads)
                    if all(done):
                        return first + n_blocks
        tab_info, tab_keep, tab_alias, tab_coef = self.tables
        if self.q == 2:
            little = sys.byteorder == "little"
            if bit_packed:
                mode = 0
            elif (little and det.dtype == np.uint8 and obs.dtype == np.uint8 and det.flags.c_contiguous
                  and obs.flags.c_contiguous):
                mode = 1
            else:
                mode = 2

            def task(i):
                _walk_bits(bounds[i], bounds[i + 1], states, first, *self.chain_args, *self.q2, tab_info, tab_keep,
                           tab_alias, tab_coef, nd, no, det, obs, mode, little)
        elif len(tab_info) and (table := self._small_table_rows(det.dtype)) is not None:
            shifts, tb, fixed = table
            if fixed:
                det[:] = shifts[1, :nd]
                obs[:] = shifts[1, nd:]
                return first + n_blocks

            def task(i):
                _walk_table(bounds[i], bounds[i + 1], states, first, self.plan.ch_lk[0], tb, tab_info,
                            tab_keep, tab_alias, shifts, det, obs)
        else:
            def task(i):
                buf = np.zeros((BLOCK, nd + no), dtype=self.work_dtype)
                _walk_residues(bounds[i], bounds[i + 1], states, first, *self.chain_args, *self.qn, tab_info, tab_keep,
                               tab_alias, tab_coef, self.q, self.nprime, nd, buf, det, obs, _NO_I64, _NO_F64,
                               _NO_F64, _NO_I64, 0)

        _run_tasks(task, n_tasks, n_threads)
        return first + n_blocks

    def _fired_plan(self):
        """
        The native plan of `draw_fired` (at q = 2 every chain on the general entries), made on first
        use, or None without the extension.
        """
        made = getattr(self, "_fired_native", False)
        if made is False:
            made = None
            native = _native()
            if native is not None:
                p = self.plan
                tab_info, tab_keep, tab_alias, tab_coef = self.tables
                made = native.chain_walk_plan(
                    self.q, self.num_detectors, self.num_observables, p.ch_first, p.ch_n, p.ch_kind, p.ch_rank, p.ch_p,
                    p.ch_lk, p.ch_binned, p.rec_off, p.rec_thr, self.pack, tab_info, tab_keep, tab_alias, tab_coef,
                    int(self.nprime), general=True)
            self._fired_native = made
        return made if _native() is not None else None

    def draw_fired(self, stream, first: int, det, obs, num_coefficients=None) -> tuple:
        """`draw` of dense rows that also lists every firing: (block after the last, FiredMechanisms)."""
        if num_coefficients is None:
            num_coefficients = self.num_coefficients
            if callable(num_coefficients):
                num_coefficients = num_coefficients()
        from .dem import _cached_log_keep, _fired_from_counts, _fired_in_index_order
        _run_tasks = _dem()._run_tasks
        shots = det.shape[0]
        n_blocks, n_threads, n_tasks, bounds = self._tasks(first, shots)
        states = stream.states(first, n_blocks)
        nd = self.num_detectors
        tab_info, tab_keep, tab_alias, tab_coef = self.tables
        ch_z, ch_lz, rec_zthr = self.plan.zero_arrays(_cached_log_keep)
        parts = [None] * n_tasks
        fired_plan = self._fired_plan()
        if fired_plan is not None:
            native = _native()
            isa = _backend.native_isa()
            rec_mech = self.plan.rec_mech

            def task(i):
                parts[i] = native.chain_walk_fired(fired_plan, first, bounds[i], bounds[i + 1], states, det, obs,
                                                   rec_mech, ch_z, ch_lz, rec_zthr, isa)

            if native is not None:
                _run_tasks(task, n_tasks, n_threads)
                if all(part is not None for part in parts):
                    return first + n_blocks, _fired_of_parts(parts)
                parts = [None] * n_tasks
        capacity = int(min(1 << 20, max(64, 2 * shots * float(self.plan.ch_p.sum() if len(self.plan.ch_p) else 0))))

        def task(i):
            buf = np.zeros((BLOCK, nd + self.num_observables), dtype=self.work_dtype)
            counts, mechanism_index, coefficients = _walk_fired(
                bounds[i], bounds[i + 1], states, first, *self.chain_args, *self.qn, tab_info, tab_keep, tab_alias,
                tab_coef, self.q, self.nprime, nd, buf, det, obs, self.plan.rec_mech, ch_z, ch_lz, rec_zthr,
                capacity)
            _fired_in_index_order(counts, mechanism_index, coefficients, num_coefficients)
            parts[i] = (counts, mechanism_index, coefficients)

        _run_tasks(task, n_tasks, n_threads)
        if n_tasks > 1:
            parts = [tuple(np.concatenate(column) for column in zip(*parts))]
        return first + n_blocks, _fired_from_counts(*parts[0], num_coefficients)


def _fired_of_parts(parts) -> "FiredMechanisms":
    """The FiredMechanisms of the tasks' (counts, mechanism_index, coefficient_offsets, coefficients), in order."""
    from .dem import FiredMechanisms
    counts = parts[0][0] if len(parts) == 1 else np.concatenate([p[0] for p in parts])
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    if len(parts) == 1:
        return FiredMechanisms(offsets, parts[0][1], parts[0][2], parts[0][3])
    shift = np.cumsum([0] + [len(p[3]) for p in parts[:-1]])
    coefficient_offsets = np.concatenate([parts[0][2][:1]] + [p[2][1:] + k for p, k in zip(parts, shift)])
    return FiredMechanisms(offsets, np.concatenate([p[1] for p in parts]), coefficient_offsets,
                           np.concatenate([p[3] for p in parts]))


class EmptyWalk:
    """The walk of a model without mechanisms: every row is 0."""

    cost = 0.0

    def __init__(self, num_detectors: int, num_observables: int):
        self.num_detectors = num_detectors
        self.num_observables = num_observables

    def draw(self, stream, first: int, det, obs, bit_packed: bool, warm: bool = False) -> int:
        det[...] = 0
        obs[...] = 0
        return first + blocks_for(first, det.shape[0])


_NO_I64 = np.zeros(0, dtype=np.int64)
_NO_F64 = np.zeros(0, dtype=np.float64)
