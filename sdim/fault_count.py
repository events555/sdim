"""
Fault-count sampling for detector error models.

A `DetectorErrorModel` is a list of independent mechanisms, and mechanism i
fires with probability pi_i. Let K be the number of mechanisms that fire in a
shot. At low noise almost every shot has a small K, and small K rarely gives
a logical error, so direct sampling spends its shots on cases that tell
little. Sampling each value of K apart fixes that. With f_k the failure rate
of a decoder on shots with K = k,

    logical error rate = sum_k P(K = k) * f_k.

This module computes P(K = k) exactly, draws shots with K = k from the exact
conditional law, and combines per-k failure rates into the sum above with a
bound on the part of the sum that was left out. The public entry points are
`DetectorErrorModel.fault_count_distribution`,
`CompiledDemSampler.fault_count_distribution`,
`CompiledDemSampler.sample_with_fault_count` and
`stratified_logical_error_rate`.

## What K counts

K counts the mechanisms with 0 < pi < 1 and at least one generator entry
that fire. These are the counted mechanisms. A firing is a firing in the
subgroup sense: the mechanism draws its coefficients uniformly on Z_d, and
they may all be 0, so a shot with K = k can still have no visible change. A
mechanism with pi >= 1 fires in every shot, conditional shots included, and
is not counted. A mechanism with pi <= 0 or with no generator entry never
changes a shot and is not counted either. This is the split that
`DetectorErrorModel.sample` uses.

## The distribution of K

K is a sum of independent Bernoulli variables, so P(K = k) is
prod_i (1 - pi_i) times the elementary symmetric polynomial e_k of the odds
w_i = pi_i / (1 - pi_i). `_count_distribution` runs the recursion for e_k
with that product already multiplied in, which is the update

    P_k <- P_k * (1 - pi_i) + P_{k-1} * pi_i

over the mechanisms. Every term is a product of non-negative numbers, so
nothing cancels and nothing overflows, whatever the number of mechanisms and
however close to 1 their probabilities are. The tail P(K > kmax) is the sum
of the mass P_kmax * pi_i that moves past kmax at each step, not one minus a
sum. Values below the smallest double (about 1e-308) come out as 0.

## Shots with exactly k firings

Given K = k, the set S of mechanisms that fired has probability proportional
to prod_{i in S} w_i. The sampler draws it in one of two ways.

1. Rejection. Draw k mechanisms independently with probabilities
   q_i = w_i / sum(w), by an alias table, and start again if two of them
   coincide. An accepted draw is a set S with probability proportional to
   prod_{i in S} q_i. One try is accepted with probability k! e_k(q), which
   `_distinct_probability` computes by the same kind of recursion.
2. Sequential draw. When a try is accepted with probability below
   1 / `_MAX_EXPECTED_TRIES`, the sampler walks the counted mechanisms in
   order instead and decides each one in turn. With r firings still to
   place, mechanism i fires with probability
   p_i * T[i + 1, r - 1] / T[i, r], where T[i, r] is the probability that
   exactly r of the mechanisms i, i + 1, ... fire (`_suffix_count_table`).
   The conditional law only depends on the odds up to a common factor, so
   the table uses probabilities p_i with odds c * w_i, with c chosen so that
   k firings are typical and the table entries on the walk are not tiny.
   The table has (n + 1) * (k + 1) entries for n counted mechanisms. Above
   `_MAX_TABLE_ENTRIES` the sampler refuses with a ValueError that gives the
   acceptance probability.

Both ways give the exact conditional law, up to the rounding of double
precision probabilities. Choosing the mechanisms is one kernel, and its
output is a CSR list per shot of indices into `dem.mechanisms`, in increasing
order (mechanisms with pi >= 1 included, since they fire too). Firing the
listed mechanisms, which draws their coefficients, is a second kernel
(`_fire_listed`) that reads each mechanism's packed block as
`sdim.dem._sample_chunks` does.

## Random stream

Fault-count draws use their own stream of blocks, a child of the sampler's
seed (see `_fault_count_seed`), so they never move or change the stream of
`CompiledDemSampler.sample`. Shots come in blocks of 256, as for `sample`.
Each block of shots takes two xoshiro256** states from the stream, one for
choosing the mechanisms and one for firing them, so for a fixed seed the
output does not depend on the number of threads, and a call for fewer shots
returns the first rows of a call for more. A call takes whole blocks: the
next call starts at a new block whatever the number of shots was.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import operator
import threading

import numpy as np

from ._jit import _kernel
from .dem import (_BlockStream, _SAMPLE_CHUNK, _SAMPLE_PARALLEL_WORK, _SAMPLE_TASKS_PER_THREAD, _next_u64,
                  _open_unit, _run_tasks, _thread_count)

# Extra spawn_key word of the fault-count stream, the ASCII bytes of "FCNT". A SeedSequence gives its
# own children the words 0, 1, 2, ..., so only its child number 1178029652 would get the same key.
_FAULT_COUNT_SPAWN_WORD = 0x46434E54
# The rejection step is used while one try is accepted with probability at least 1 / this, so a shot
# takes at most this many tries on average. Below that the sequential draw takes over.
_MAX_EXPECTED_TRIES = 64
# Largest suffix table of the sequential draw, in float64 entries (2**26 entries are 512 MiB).
_MAX_TABLE_ENTRIES = 1 << 26
# Blocks of 256 shots that one task selects and fires at a time, which bounds the fired list it holds.
_BATCH_BLOCKS = 64
# Up to this many chosen mechanisms are sorted by insertion.
_INSERTION_SORT_MAX = 24


# ---------------------------------------------------------------------------
# The distribution of K


@_kernel
def _count_distribution(prob, kmax):
    """
    The law of the number of successes among independent Bernoulli(prob[i]) trials, up to kmax.

    Returns (P, tail): P[k] is the probability of exactly k successes for
    k = 0 .. kmax, and tail the probability of more than kmax. Every
    prob[i] must be in [0, 1]. The update is
    P[k] <- P[k] * (1 - p) + P[k - 1] * p, and tail collects the mass
    P[kmax] * p that passes kmax, so only non-negative terms are added.
    """
    dist = np.zeros(kmax + 1, dtype=np.float64)
    dist[0] = 1.0
    tail = 0.0
    top = 0  # largest k that can be non-zero so far
    for i in range(prob.shape[0]):
        p = prob[i]
        keep = 1.0 - p
        if top == kmax:
            tail += dist[kmax] * p
        else:
            top += 1
        for k in range(top, 0, -1):
            dist[k] = dist[k] * keep + dist[k - 1] * p
        dist[0] *= keep
    return dist, tail


@_kernel
def _distinct_probability(q, k):
    """
    The probability that k independent draws from the distribution q are all different.

    This is k! * e_k(q), e_k being the elementary symmetric polynomial. With
    a_j = j! * e_j of the entries seen so far, a new entry x gives
    a_j <- a_j + j * x * a_{j-1}. Each a_j is itself a probability (j draws
    all different and all among the entries seen), so nothing overflows.
    """
    a = np.zeros(k + 1, dtype=np.float64)
    a[0] = 1.0
    for i in range(q.shape[0]):
        x = q[i]
        for j in range(min(i + 1, k), 0, -1):
            a[j] += j * x * a[j - 1]
    return a[k]


@_kernel
def _suffix_count_table(p, keep, k):
    """
    table[i, r]: the probability that exactly r of the trials i, i + 1, ..., n - 1 succeed, r = 0 .. k.

    Trial i succeeds with probability p[i], and keep[i] is 1 - p[i], passed
    apart so that it stays accurate when p[i] is close to 1. The table has
    n + 1 rows, and row n is (1, 0, ..., 0).
    """
    n = p.shape[0]
    table = np.zeros((n + 1, k + 1), dtype=np.float64)
    table[n, 0] = 1.0
    for i in range(n - 1, -1, -1):
        table[i, 0] = table[i + 1, 0] * keep[i]
        for r in range(1, min(n - i, k) + 1):
            table[i, r] = table[i + 1, r] * keep[i] + table[i + 1, r - 1] * p[i]
    return table


@_kernel
def _alias_table(q):
    """
    Walker's alias table of the distribution q, built by Vose's method.

    Returns (accept, alias). To draw, pick i uniformly, then keep i with
    probability accept[i] and take alias[i] otherwise. An entry with
    q[i] = 0 has accept[i] = 0 and is never returned.
    """
    n = q.shape[0]
    accept = np.empty(n, dtype=np.float64)
    alias = np.arange(n)
    scaled = q * n
    small = np.empty(n, dtype=np.int64)
    large = np.empty(n, dtype=np.int64)
    n_small = 0
    n_large = 0
    for i in range(n):
        if scaled[i] < 1.0:
            small[n_small] = i
            n_small += 1
        else:
            large[n_large] = i
            n_large += 1
    while n_small > 0 and n_large > 0:
        n_small -= 1
        s = small[n_small]
        g = large[n_large - 1]
        accept[s] = scaled[s]
        alias[s] = g
        scaled[g] = (scaled[g] + scaled[s]) - 1.0
        if scaled[g] < 1.0:
            n_large -= 1
            small[n_small] = g
            n_small += 1
    # What is left has scaled weight 1 up to rounding.
    for j in range(n_large):
        accept[large[j]] = 1.0
    for j in range(n_small):
        accept[small[j]] = 1.0
    return accept, alias


def _counted_mechanisms(dem) -> tuple:
    """
    Which mechanisms of a model the fault count K covers.

    Returns (prob, counted, always): the probability of every mechanism as a
    float64 array, the indices of the counted mechanisms (0 < pi < 1 and at
    least one generator entry) and the indices of those that fire in every
    shot (pi >= 1 and at least one entry), both increasing.

    Raises:
        ValueError: If a mechanism probability is NaN.
    """
    mechs = dem.mechanisms
    prob = np.array([m.probability for m in mechs], dtype=np.float64).reshape(len(mechs))
    if np.isnan(prob).any():
        raise ValueError("a mechanism probability is NaN")
    has_entries = np.fromiter((any(map(len, m.generators)) for m in mechs), dtype=np.bool_, count=len(mechs))
    counted = np.flatnonzero(has_entries & (prob > 0.0) & (prob < 1.0))
    always = np.flatnonzero(has_entries & (prob >= 1.0))
    return prob, counted, always


def _checked_kmax(kmax) -> int:
    """kmax as a Python int, or a ValueError if it is negative."""
    kmax = operator.index(kmax)
    if kmax < 0:
        raise ValueError(f"kmax must be at least 0, not {kmax}")
    return kmax


def _distribution(counted_prob: np.ndarray, kmax) -> tuple:
    """`DetectorErrorModel.fault_count_distribution` for the probabilities of the counted mechanisms."""
    kmax = _checked_kmax(kmax)
    # K never exceeds the number of counted mechanisms, so the recursion stops there.
    top = min(kmax, len(counted_prob))
    dist, tail = _count_distribution(np.ascontiguousarray(counted_prob, dtype=np.float64), top)
    out = np.zeros(kmax + 1, dtype=np.float64)
    out[:top + 1] = dist
    return out, float(tail)


def _model_distribution(dem, kmax) -> tuple:
    """`DetectorErrorModel.fault_count_distribution`, see there."""
    kmax = _checked_kmax(kmax)
    prob, counted, _ = _counted_mechanisms(dem)
    return _distribution(prob[counted], kmax)


# ---------------------------------------------------------------------------
# Choosing the mechanisms that fire


@_kernel(nogil=True)
def _select_by_rejection(c_lo, c_hi, shots, chunk, states, k, accept, alias, thresh, counted, always, out):
    """
    Chooses the fired mechanisms of blocks c_lo .. c_hi - 1 by rejection.

    Block c is shots c * chunk onwards (of `shots` in all) and draws from
    the xoshiro256** state states[c]. Each shot is finished before the
    next, so a last block of fewer shots gets the first shots of the whole
    block. For each shot the kernel
    draws k counted mechanisms from the alias table (accept, alias) and
    starts the shot's draw again if two coincide. A draw takes a uniform
    index by Lemire's method (thresh is 2**32 mod the number of counted
    mechanisms) and one more number for the alias coin.

    The row of a shot in `out` has k + len(always) entries: the chosen
    mechanisms and the always-on ones as indices into `dem.mechanisms`
    (`counted` and `always` map to them), in increasing order. Rows are
    numbered from the first shot of block c_lo.
    """
    n = accept.shape[0]
    n_always = always.shape[0]
    per = k + n_always
    n_u = np.uint64(n)
    low32 = np.uint64(0xFFFFFFFF)
    mark = np.zeros(n, dtype=np.int64)
    stamp = 0
    buf = np.empty(k, dtype=np.int64)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        n_shots = min(chunk, shots - c * chunk)
        row = (c - c_lo) * chunk * per
        for _ in range(n_shots):
            while True:
                stamp += 1
                distinct = True
                for j in range(k):
                    while True:
                        r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                        prod = (r >> np.uint64(32)) * n_u
                        if (prod & low32) >= thresh:
                            break
                    i = np.int64(prod >> np.uint64(32))
                    r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    if not _open_unit(r) < accept[i]:
                        i = alias[i]
                    if mark[i] == stamp:
                        distinct = False
                        break
                    mark[i] = stamp
                    buf[j] = counted[i]
                if distinct:
                    break
            if k <= _INSERTION_SORT_MAX:
                for j in range(1, k):
                    x = buf[j]
                    m = j - 1
                    while m >= 0 and buf[m] > x:
                        buf[m + 1] = buf[m]
                        m -= 1
                    buf[m + 1] = x
            else:
                buf.sort()
            # Merge the chosen mechanisms with the always-on ones.
            ia = 0
            ib = 0
            for j in range(per):
                if ib >= k or (ia < n_always and always[ia] < buf[ib]):
                    out[row + j] = always[ia]
                    ia += 1
                else:
                    out[row + j] = buf[ib]
                    ib += 1
            row += per


@_kernel(nogil=True)
def _select_sequential(c_lo, c_hi, shots, chunk, states, k, p, table, counted, always, out):
    """
    Chooses the fired mechanisms of blocks c_lo .. c_hi - 1 by a sequential conditional draw.

    The blocks, states and rows of `out` are as in `_select_by_rejection`.
    For each shot the kernel walks the counted mechanisms in order with r
    firings still to place. Mechanism i fires with probability
    p[i] * table[i + 1, r - 1] / table[i, r] (`_suffix_count_table` of p),
    which is its probability given that exactly r of the mechanisms from i
    on fire. When as many mechanisms are left as firings, all of them fire,
    so a shot always ends with exactly k and the walk never passes the end.
    With k equal to the number of counted mechanisms the table is not read.
    """
    n = p.shape[0]
    n_always = always.shape[0]
    per = k + n_always
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        n_shots = min(chunk, shots - c * chunk)
        row = (c - c_lo) * chunk * per
        for _ in range(n_shots):
            # `counted` and `always` are both increasing, so the merge can run along with the walk.
            ia = 0
            j = 0
            r = k
            i = 0
            while r > 0:
                fire = True
                if n - i > r:
                    u, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    fire = _open_unit(u) * table[i, r] < p[i] * table[i + 1, r - 1]
                if fire:
                    m = counted[i]
                    while ia < n_always and always[ia] < m:
                        out[row + j] = always[ia]
                        ia += 1
                        j += 1
                    out[row + j] = m
                    j += 1
                    r -= 1
                i += 1
            while ia < n_always:
                out[row + j] = always[ia]
                ia += 1
                j += 1
            row += per


# ---------------------------------------------------------------------------
# Firing the chosen mechanisms


@_kernel(nogil=True)
def _fire_listed(c_lo, c_hi, det, obs, chunk, states, offsets, mechanism_index, block_of, pack, d, thresh, nprime):
    """
    Fires the listed mechanisms of blocks c_lo .. c_hi - 1 and adds them to the rows of det and obs.

    Block c is rows c * chunk onwards and draws from states[c]. The fired
    list is in CSR form with rows numbered from the first shot of block
    c_lo: the mechanisms of row s are
    mechanism_index[offsets[s]:offsets[s + 1]], indices into
    `dem.mechanisms`. block_of[m] is where the block of mechanism m starts
    in `pack`, in the layout of `sdim.dem._sample_plan`: the number of
    generators, then for each generator its number of entries followed by
    (target, value) pairs.

    A fired mechanism adds sum_j a_j * generator_j with each a_j uniform on
    Z_d, drawn and multiplied exactly as in `sdim.dem._sample_chunks`
    (Lemire's method with thresh = 2**32 mod d, and for odd d a Montgomery
    product with nprime = -d^-1 mod 2**32 on values packed as v * 2**32
    mod d).
    """
    shots = det.shape[0]
    nd = det.shape[1]
    d_u = np.uint64(d)
    low32 = np.uint64(0xFFFFFFFF)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        lo = c * chunk
        n_shots = min(chunk, shots - lo)
        base = (c - c_lo) * chunk
        for s in range(n_shots):
            shot = lo + s
            for e in range(offsets[base + s], offsets[base + s + 1]):
                kk = block_of[mechanism_index[e]]
                n_gen = np.int64(pack[kk])
                kk += 1
                for _ in range(n_gen):
                    n_ent = np.int64(pack[kk])
                    kk += 1
                    while True:
                        r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                        prod = (r >> np.uint64(32)) * d_u
                        if (prod & low32) >= thresh:
                            break
                    a = prod >> np.uint64(32)
                    if a == 0:
                        kk += 2 * n_ent
                        continue
                    for _ in range(n_ent):
                        t = np.int64(pack[kk])
                        if nprime != 0:
                            prod = a * np.uint64(pack[kk + 1])
                            q = ((prod & low32) * nprime) & low32
                            x = (prod + q * d_u) >> np.uint64(32)
                            inc = np.int64(x - d_u if x >= d_u else x)
                        else:
                            inc = (np.int64(a) * np.int64(pack[kk + 1])) % d
                        if t < nd:
                            y = det[shot, t] + inc
                            det[shot, t] = y - d if y >= d else y
                        else:
                            y = obs[shot, t - nd] + inc
                            obs[shot, t - nd] = y - d if y >= d else y
                        kk += 2


def _mechanism_blocks(prob: np.ndarray, counted: np.ndarray, always: np.ndarray, info: np.ndarray,
                      always_off: np.ndarray) -> np.ndarray:
    """
    Where each mechanism's block starts in the sampler's `pack`, by index into `dem.mechanisms`.

    `sdim.dem._sample_plan` lists the blocks of the binned mechanisms in bin
    order (info[:, 0]) and those of the always-on mechanisms in index order
    (always_off). The bin order is a stable sort of the counted mechanisms
    by the exponent and top 3 mantissa bits of their probability, and
    info[:, 1] holds the probability bits in that order, which this
    function checks against its own ordering. Mechanisms without a block
    get -1.

    Raises:
        RuntimeError: If the packed arrays do not match that layout.
    """
    block_of = np.full(len(prob), -1, dtype=np.int64)
    bits = prob[counted].view(np.int64)
    in_bin_order = counted[np.argsort(bits >> 49, kind="stable")]
    if (len(in_bin_order) != len(info) or len(always) != len(always_off)
            or not np.array_equal(prob[in_bin_order].view(np.int64), info[:, 1])):
        raise RuntimeError("the sampler's packed mechanisms are not in the order fault-count sampling expects")
    block_of[in_bin_order] = info[:, 0]
    block_of[always] = always_off
    return block_of


def _fault_count_seed(seed: np.random.SeedSequence) -> np.random.SeedSequence:
    """
    The seed of a sampler's fault-count stream, from the seed of its `sample` stream.

    It has the same entropy and pool size, and the spawn key with the word
    `_FAULT_COUNT_SPAWN_WORD` added at the end. It is built from those
    values rather than with `seed.spawn`, which would change `seed` (it
    counts the children it has made), and `seed` may be the caller's object.
    """
    return np.random.SeedSequence(entropy=seed.entropy, spawn_key=tuple(seed.spawn_key) + (_FAULT_COUNT_SPAWN_WORD,),
                                  pool_size=seed.pool_size)


class _SelectionPlan:
    """
    How shots with one value of k choose their mechanisms.

    Attributes:
        k (int): The fault count.
        acceptance (float): Probability that one rejection try is accepted, k! e_k(q).
        sequential (bool): Whether the sequential draw is used instead of rejection.
        p (np.ndarray or None): Tilted probabilities of the sequential draw.
        table (np.ndarray or None): Their suffix table.
    """

    def __init__(self, k: int, acceptance: float, sequential: bool, p=None, table=None):
        self.k = k
        self.acceptance = acceptance
        self.sequential = sequential
        self.p = p
        self.table = table


def _tilted_probabilities(log_odds: np.ndarray, k: int) -> tuple:
    """
    Probabilities with odds c * w_i whose expected number of successes is k, for 0 < k < n.

    `log_odds` holds log(w_i). The sum of c w_i / (1 + c w_i) grows with c
    from 0 to n, and bisection on log(c) finds the c where it is k. Any c
    gives the same law given the number of successes, so the result does
    not need to be exact.

    Returns:
        tuple[np.ndarray, np.ndarray]: (p, 1 - p), each computed directly
            so that both are accurate near 0 and near 1.
    """
    lo = -float(log_odds.max()) - 50.0
    hi = -float(log_odds.min()) + 50.0
    with np.errstate(over="ignore"):
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if float((1.0 / (1.0 + np.exp(-(mid + log_odds)))).sum()) < k:
                lo = mid
            else:
                hi = mid
        x = 0.5 * (lo + hi) + log_odds
        return 1.0 / (1.0 + np.exp(-x)), 1.0 / (1.0 + np.exp(x))


class _FaultCountDraws:
    """
    The fault-count side of a `CompiledDemSampler`: the law of K and the shots with K = k.

    It keeps the probabilities of the model's mechanisms and builds what a
    draw needs (alias table, block offsets, the stream, the plan for each k)
    on first use, so compiling a sampler pays only one pass over the
    mechanisms for it.
    """

    def __init__(self, dem, seed: np.random.SeedSequence):
        self.dimension = int(dem.dimension)
        self.num_detectors = dem.num_detectors
        self.num_observables = dem.num_observables
        self._prob, self.counted, self.always = _counted_mechanisms(dem)
        self._seed = seed
        self._stream = None
        self._next_block = 0
        self._tables = None
        self._acceptance = {}
        # The plan of the last k drawn. Sequential plans hold a large table, so only one is kept.
        self._plan = None
        self._lock = threading.Lock()

    @property
    def num_counted(self) -> int:
        """Number of counted mechanisms, the largest possible K."""
        return len(self.counted)

    def distribution(self, kmax) -> tuple:
        """`CompiledDemSampler.fault_count_distribution`, see there."""
        return _distribution(self._prob[self.counted], kmax)

    def _setup(self, arrays) -> None:
        """Builds the stream, the block offsets and the alias table. Called with the lock held."""
        if self._stream is None:
            self._stream = _BlockStream(_fault_count_seed(self._seed), ahead=64)
        if self._tables is not None or arrays is None:
            return
        _, (_, _, _, info, _, always_off, pack, d, thresh, nprime) = arrays
        block_of = _mechanism_blocks(self._prob, self.counted, self.always, info, always_off)
        p = self._prob[self.counted]
        n = len(p)
        if n:
            # The odds are at most about 9e15 (pi one ulp below 1), so their sum is finite.
            odds = p / (1.0 - p)
            q = odds / odds.sum()
            accept, alias = _alias_table(q)
            log_odds = np.log(p) - np.log1p(-p)
        else:
            q = accept = log_odds = np.zeros(0, dtype=np.float64)
            alias = np.zeros(0, dtype=np.int64)
        self._tables = (block_of, pack, d, thresh, nprime, q, accept, alias, log_odds)

    def acceptance(self, k: int) -> float:
        """The probability that k independent draws from the odds hit k different mechanisms."""
        value = self._acceptance.get(k)
        if value is None:
            value = float(_distinct_probability(self._tables[5], k)) if 0 < k <= self.num_counted else float(k == 0)
            self._acceptance[k] = value
        return value

    def _plan_for(self, k: int) -> _SelectionPlan:
        """The plan for k, 0 <= k <= num_counted. Called with the lock held, after `_setup`."""
        plan = self._plan
        if plan is not None and plan.k == k:
            return plan
        n = self.num_counted
        acceptance = self.acceptance(k)
        if k == 0 or acceptance * _MAX_EXPECTED_TRIES >= 1.0:
            plan = _SelectionPlan(k, acceptance, False)
        elif k == n:
            # Every counted mechanism fires, and the kernel never reads the table.
            plan = _SelectionPlan(k, acceptance, True, np.ones(n, dtype=np.float64),
                                  np.zeros((1, 1), dtype=np.float64))
        else:
            if (n + 1) * (k + 1) > _MAX_TABLE_ENTRIES:
                raise ValueError(
                    f"cannot draw shots with {k} of {n} mechanisms firing: one rejection try is accepted with "
                    f"probability {acceptance:.6g}, below 1/{_MAX_EXPECTED_TRIES}, and the table of the exact "
                    f"sequential draw would need {(n + 1) * (k + 1)} entries, more than {_MAX_TABLE_ENTRIES}")
            p, keep = _tilted_probabilities(self._tables[8], k)
            plan = _SelectionPlan(k, acceptance, True, p, _suffix_count_table(p, keep, k))
        self._plan = plan
        return plan

    def _checked(self, k, shots) -> tuple:
        k = operator.index(k)
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        if k < 0:
            raise ValueError(f"the fault count must be at least 0, not {k}")
        if k > self.num_counted:
            raise ValueError(f"cannot make {k} mechanisms fire: the model has {self.num_counted} mechanisms "
                             "with a probability strictly between 0 and 1 and at least one generator entry")
        return k, shots

    def draw(self, arrays, k, shots, fire: bool = True):
        """
        Draws `shots` shots with fault count k from the next blocks of the fault-count stream.

        `arrays` is the sampler's `_sampler_arrays` result, or None for a
        model without mechanisms. With `fire` the result is (det, obs).
        Without it only the mechanisms are chosen, and the result is the
        fired list (offsets, mechanism_index) in CSR form: the mechanisms
        of shot s are mechanism_index[offsets[s]:offsets[s + 1]], indices
        into `dem.mechanisms` in increasing order, always-on mechanisms
        included. Both take the same blocks of the stream, and choosing
        and firing draw from different blocks, so for the same seed and
        the same earlier calls the list is the one behind the rows.

        Raises:
            TypeError: If k or shots is not an integer.
            ValueError: If shots or k is negative, k is above the number of
                counted mechanisms, or the sequential draw needs too large a
                table (see `CompiledDemSampler.sample_with_fault_count`).
        """
        k, shots = self._checked(k, shots)
        per = k + len(self.always)
        det = np.zeros((shots, self.num_detectors), dtype=np.int64)
        obs = np.zeros((shots, self.num_observables), dtype=np.int64)
        index = None if fire else np.empty(shots * per, dtype=np.int64)
        if shots and per:
            with self._lock:
                self._setup(arrays)
                plan = self._plan_for(k)
                n_chunks = -(-shots // _SAMPLE_CHUNK)
                # Block c of the call chooses with stream block 2c and fires with stream block 2c + 1.
                states = self._stream.states(self._next_block, 2 * n_chunks)
                self._run(plan, np.ascontiguousarray(states[0::2]), np.ascontiguousarray(states[1::2]), det, obs,
                          index)
                # As in `CompiledDemSampler.sample`, the stream moves on only after a call that did not raise.
                self._next_block += 2 * n_chunks
        if fire:
            return det, obs
        return np.arange(shots + 1, dtype=np.int64) * per, index

    def _run(self, plan: _SelectionPlan, states, fire_states, det, obs, index) -> None:
        """Selects and (unless `index` is given) fires every block, in batches spread over the threads."""
        block_of, pack, d, thresh, nprime, _, accept, alias, _ = self._tables
        k = plan.k
        counted, always = self.counted, self.always
        per = k + len(always)
        shots = det.shape[0]
        n_chunks = len(states)
        work = shots * (len(counted) if plan.sequential else 8 * per)
        n_threads = _thread_count() if n_chunks > 1 and work > _SAMPLE_PARALLEL_WORK else 1
        batch = max(1, min(_BATCH_BLOCKS, n_chunks // (n_threads * _SAMPLE_TASKS_PER_THREAD)))
        n_tasks = -(-n_chunks // batch)
        n_thresh = np.uint64((1 << 32) % max(len(counted), 1))

        def task(i):
            c_lo, c_hi = i * batch, min((i + 1) * batch, n_chunks)
            first, last = c_lo * _SAMPLE_CHUNK, min(c_hi * _SAMPLE_CHUNK, shots)
            chosen = (np.empty((last - first) * per, dtype=np.int64) if index is None
                      else index[first * per:last * per])
            if plan.sequential:
                _select_sequential(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, plan.p, plan.table, counted,
                                   always, chosen)
            else:
                _select_by_rejection(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, accept, alias, n_thresh,
                                     counted, always, chosen)
            if index is None:
                offsets = np.arange(last - first + 1, dtype=np.int64) * per
                _fire_listed(c_lo, c_hi, det, obs, _SAMPLE_CHUNK, fire_states, offsets, chosen, block_of, pack, d,
                             thresh, nprime)

        _run_tasks(task, n_tasks, n_threads)


# ---------------------------------------------------------------------------
# The stratified estimator


@dataclass
class FaultCountEstimate:
    """
    A logical error rate estimated stratum by stratum of the fault count K.

    Entry k of each array belongs to the shots with K = k, for k = 0 .. kmax.

    Attributes:
        probabilities (np.ndarray): P(K = k), exact.
        shots (np.ndarray): Shots decoded with K = k. 0 for a stratum that
            was not sampled: one with P(K = k) = 0, or one the caller gave
            0 shots. 1 for the exact K = 0 stratum.
        failures (np.ndarray): How many of them failed.
        rates (np.ndarray): f_k = failures / shots, and 0 where shots is 0.
        rate_errors (np.ndarray): Binomial standard error of f_k,
            sqrt(f_k (1 - f_k) / shots). It is 0 for a stratum without
            failures, for one where every shot failed, and for the exact
            K = 0 stratum (see `stratified_logical_error_rate`).
        estimate (float): sum_k P(K = k) f_k over the sampled strata.
        standard_error (float): Standard error of `estimate`,
            sqrt(sum_k (P(K = k) * rate_errors[k])**2).
        tail (float): P(K > kmax), exact.
        unsampled (float): Total P(K = k) of the strata up to kmax that have
            P(K = k) > 0 and got no shots.
    """

    probabilities: np.ndarray
    shots: np.ndarray
    failures: np.ndarray
    rates: np.ndarray
    rate_errors: np.ndarray
    estimate: float
    standard_error: float
    tail: float
    unsampled: float

    @property
    def upper_bound(self) -> float:
        """
        `estimate + tail + unsampled`.

        The strata that were not sampled fail at a rate between 0 and 1, so
        up to sampling error the true rate lies between `estimate` and this.
        """
        return self.estimate + self.tail + self.unsampled


def stratified_logical_error_rate(model, decode, kmax: int, shots: int | Sequence[int],
                                  seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                                  batch_size: int = 1 << 16) -> FaultCountEstimate:
    """
    Estimates a decoder's logical error rate as sum_k P(K = k) f_k over the fault counts k <= kmax.

    K is the number of counted mechanisms that fire in a shot (see
    `CompiledDemSampler.sample_with_fault_count` for what is counted). For
    each k with P(K = k) > 0 the function draws shots with exactly k
    firings, decodes them, and takes f_k as the fraction that failed. A
    shot fails when any predicted observable differs from the sampled one
    mod d. The strata above kmax are not sampled: they add between 0 and
    P(K > kmax) to the true rate, which the result reports as `tail`.

    When the model has no mechanism that fires in every shot (none with
    pi >= 1), a shot with K = 0 is always all zeros. The function then
    decodes one such shot and takes f_0 from it exactly, 0 or 1, instead
    of assuming that the decoder maps the zero syndrome to zero.

    Args:
        model (DetectorErrorModel or CompiledDemSampler): What to sample.
            A model is compiled with `seed`. A compiled sampler draws from
            its own fault-count stream, which goes on where earlier
            `sample_with_fault_count` calls left it; its `sample` stream
            is not touched.
        decode (callable): Takes the detector values, an int64 array of
            shape (shots, num_detectors), and returns the predicted
            observable values with shape (shots, num_observables), as
            integers mod d (any representatives). shepherd's
            `CompiledDecoder.decode_shots` has this form.
        kmax (int): Largest fault count to sample.
        shots (int or sequence of ints): Shots per stratum: one number for
            all of them, or kmax + 1 numbers, entry k for K = k. A stratum
            given 0 shots is left out and reported in `unsampled`.
        seed (int, sequence of ints or np.random.SeedSequence, optional):
            Seed for a `model` that is a DetectorErrorModel. Fresh entropy
            is used if None. Not allowed with a compiled sampler.
        batch_size (int): Most shots drawn and decoded at once. Defaults to
            65536. Every multiple of 256 gives the same shots.

    Returns:
        FaultCountEstimate: Per-stratum counts and rates, the estimate with
            its standard error, and the exact P(K > kmax).

    Raises:
        TypeError: If kmax, a shot count or batch_size is not an integer.
        ValueError: If kmax or a shot count is negative, batch_size is not
            positive, `shots` is a sequence whose length is not kmax + 1, a
            seed is given with a compiled sampler, `decode` returns an array
            of the wrong shape, or a stratum cannot be drawn (see
            `CompiledDemSampler.sample_with_fault_count`).
    """
    kmax = _checked_kmax(kmax)
    batch_size = operator.index(batch_size)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, not {batch_size}")
    if isinstance(shots, (Sequence, np.ndarray)):
        per_k = [operator.index(n) for n in shots]
        if len(per_k) != kmax + 1:
            raise ValueError(f"shots has {len(per_k)} entries, but kmax = {kmax} needs {kmax + 1} (one for "
                             "each fault count 0 .. kmax)")
    else:
        per_k = [operator.index(shots)] * (kmax + 1)
    if min(per_k) < 0:
        raise ValueError(f"cannot draw {min(per_k)} shots")
    if hasattr(model, "compile_sampler"):
        sampler = model.compile_sampler(seed)
    elif seed is not None:
        raise ValueError("a compiled sampler has its own seed; pass seed only with a DetectorErrorModel")
    else:
        sampler = model
    draws = sampler._fault_count
    d = draws.dimension
    probabilities, tail = sampler.fault_count_distribution(kmax)
    n_shots = np.zeros(kmax + 1, dtype=np.int64)
    failures = np.zeros(kmax + 1, dtype=np.int64)
    for k in range(kmax + 1):
        if probabilities[k] <= 0.0 or per_k[k] == 0:
            continue
        # Without an always-on mechanism every K = 0 shot is the zero shot, so one of them is enough.
        todo = 1 if k == 0 and len(draws.always) == 0 else per_k[k]
        n_shots[k] = todo
        while todo:
            n = min(todo, batch_size)
            det, obs = sampler.sample_with_fault_count(k, n)
            predicted = np.asarray(decode(det))
            if predicted.shape != obs.shape:
                raise ValueError(f"decode returned an array of shape {predicted.shape} for {n} shots, not "
                                 f"{obs.shape}")
            failures[k] += int(np.count_nonzero(((predicted - obs) % d != 0).any(axis=1)))
            todo -= n
    sampled = n_shots > 0
    rates = np.zeros(kmax + 1, dtype=np.float64)
    rates[sampled] = failures[sampled] / n_shots[sampled]
    rate_errors = np.zeros(kmax + 1, dtype=np.float64)
    rate_errors[sampled] = np.sqrt(rates[sampled] * (1.0 - rates[sampled]) / n_shots[sampled])
    if len(draws.always) == 0:
        rate_errors[0] = 0.0
    estimate = math.fsum((probabilities * rates).tolist())
    standard_error = math.sqrt(math.fsum(((probabilities * rate_errors) ** 2).tolist()))
    unsampled = math.fsum(probabilities[~sampled].tolist())
    return FaultCountEstimate(probabilities, n_shots, failures, rates, rate_errors, estimate, standard_error,
                              tail, unsampled)
