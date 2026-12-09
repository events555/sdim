"""
Fault-count sampling for detector error models.

A `DetectorErrorModel` is a list of independent mechanisms, and mechanism i
fires with probability pi_i. Let K be the number of mechanisms that fire in a
shot. At low noise almost every shot has a K near its mean, and the shots
that decide the logical error rate can sit elsewhere, so direct sampling
spends its shots on cases that tell little. Sampling each value of K apart
fixes that. With f_k the failure rate of a decoder on shots with K = k,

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

## Groups

The counted mechanisms are split into groups of exactly equal probability
(equal float64 values). The number of firings in a group of n_g mechanisms
with probability p_g is Binomial(n_g, p_g), and K is the sum of the group
counts. A model built from a circuit has few distinct probabilities, so the
number of groups G is small, and everything below costs G rather than the
number of mechanisms. A model read from a file can have a different
probability on every mechanism. Then G is the number of mechanisms and each
group is a single coin. The results are the same and exact, and the cost is
that of the plain recursion over the mechanisms.

## The distribution of K

`_group_pmfs` computes each group's binomial pmf by the ratio recurrence
b(c + 1) / b(c) = (n - c) / (c + 1) * p / (1 - p), outward from the mode
until the terms fall below 1e-300 of the mode, and divides by their sum. It
keeps only that window of entries, about 38 standard deviations each side of
the mode. `_convolve_groups` convolves the group pmfs over the counts
0 .. kmax. Counts only grow, so the cut at kmax is exact: the mass that
passes kmax is added to the upper tail and never comes back. P(K < kmin) is
the sum of the entries below kmin. Every term is a product of non-negative
numbers. Nothing cancels, nothing overflows, and no result is one minus a
sum. Entries below about 1e-300 can come out as 0.

Time: for each group, the width of the running distribution's non-zero
window (at most kmax + 1) times the width of the group's pmf window, plus
kmax. Memory: kmax, or G * kmax when the sampler keeps every prefix (below).

## Shots with exactly k firings

Given K = k, the set S of mechanisms that fired has probability proportional
to prod_{i in S} w_i with the odds w_i = pi_i / (1 - pi_i). Multiplying
every w_i by the same c does not change this law. The sampler picks c so
that the tilted probabilities c w_i / (1 + c w_i) have k firings on average,
which keeps every probability it works with away from underflow for any k.
Mechanisms of equal probability stay equal, so the groups are the same. It
then draws the set in one of two ways, and both give the exact law up to the
rounding of double precision probabilities.

1. Rejection, for small k. Draw k mechanisms independently with
   probabilities q_i = w_i / sum(w), by an alias table, and start again if
   two of them coincide. An accepted draw is a set S with probability
   proportional to prod_{i in S} q_i. One try is accepted with probability
   k! e_k(q), with e_k the elementary symmetric polynomial. This is about
   exp(-k**2 / (2 n)) for n similar mechanisms. Rejection is used while a
   shot takes at most `_MAX_EXPECTED_TRIES` tries on average, or at most
   G / k tries when that is more, since the group draw below costs about
   one step per group and shot.
2. Group counts, for every other k. Keep the prefix tables
   T[g, j] = P(the first g + 1 groups have j firings), j <= k, of the tilted
   model. Walk the groups from last to first with j firings still to place.
   The count c of group g has probability
   b_g(c) * T[g - 1, j - c] / T[g, j], and the first group takes what is
   left. Then choose c of the group's n_g mechanisms uniformly without
   replacement by Floyd's algorithm, with a marker array stamped per shot
   in place of a set. A shot costs about one pass over each group's pmf
   window (the scan starts at the mode, so it usually stops after a few
   standard deviations) plus k, whatever the number of mechanisms. The
   tables hold G * (k + 1) numbers. Above `_MAX_TABLE_ENTRIES`, which can
   only happen with very many distinct probabilities, the sampler refuses
   with a ValueError.

The acceptance probability of the rejection step comes from the same
convolution: with the tilt c, k! e_k(q) is
k! * P_c(K = k) * prod_i (1 + c w_i) / (c * sum(w))**k, computed in logs.

Choosing the mechanisms is one kernel per branch, and its output is a CSR
list per shot of indices into `dem.mechanisms`, in increasing order
(mechanisms with pi >= 1 included, since they fire too). Firing the listed
mechanisms, which draws their coefficients, is a second kernel
(`_fire_listed`) that reads each mechanism's packed block as
`sdim.dem._sample_chunks` does. Nothing here depends on the dimension d
except the coefficient arithmetic, which is the sampler's (any d below
2**31, Montgomery products for odd d).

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
from typing import NamedTuple

import numpy as np

from ._jit import _kernel
from .dem import (_BlockStream, _SAMPLE_CHUNK, _SAMPLE_PARALLEL_WORK, _SAMPLE_TASKS_PER_THREAD, _next_u64,
                  _open_unit, _run_tasks, _thread_count)

# Extra spawn_key word of the fault-count stream, the ASCII bytes of "FCNT". A SeedSequence gives its
# own children the words 0, 1, 2, ..., so only its child number 1178029652 would get the same key.
_FAULT_COUNT_SPAWN_WORD = 0x46434E54
# The rejection step is used while a shot takes at most this many tries on average, or at most
# _GROUP_STEP_TRIES * G / k tries (G groups, k firings) when that is more: the group-count draw walks
# every group for every shot, which is the price of that many tries of k draws. Otherwise the
# group-count draw takes over.
_MAX_EXPECTED_TRIES = 2.0
_GROUP_STEP_TRIES = 1.0
# Largest table of the group-count draw, in float64 entries (2**26 entries are 512 MiB).
_MAX_TABLE_ENTRIES = 1 << 26
# Blocks of 256 shots that one task selects and fires at a time, at most, and the most bytes of fired
# list (int64 indices) it holds for them. A task always takes at least one block, so a single block
# of 256 shots with more than _BATCH_BYTES / 2048 fired mechanisms per shot goes over.
_BATCH_BLOCKS = 64
_BATCH_BYTES = 1 << 25
# Up to this many chosen mechanisms are sorted by insertion.
_INSERTION_SORT_MAX = 24
# A binomial pmf is kept down to this fraction of its value at the mode.
_PMF_FLOOR = 1e-300
# `stratified_logical_error_rate` draws at most this many bytes of detector and observable values at once.
_ESTIMATE_BATCH_BYTES = 1 << 28


class FaultCountDistribution(NamedTuple):
    """
    The law of the fault count K on a window kmin .. kmax.

    Attributes:
        probabilities (np.ndarray): P(K = k) for k = kmin .. kmax, entry k - kmin.
        below (float): P(K < kmin).
        above (float): P(K > kmax).
    """

    probabilities: np.ndarray
    below: float
    above: float


# ---------------------------------------------------------------------------
# The distribution of K


@_kernel
def _group_pmfs(group_n, p, odds):
    """
    The binomial pmfs of the groups, each on the window where it is not negligible.

    Group g is Binomial(group_n[g], p[g]), and odds[g] is p[g] / (1 - p[g]),
    passed apart so that it stays accurate when p[g] is close to 1 (it may
    be 0 or infinite when p[g] rounds to 0 or 1). Each pmf is built from
    the mode outward by the ratio b(c + 1) / b(c) = (n - c) / (c + 1) * odds
    until a term falls below `_PMF_FLOOR` times the mode's, then divided by
    the sum of the terms kept.

    Returns (win_lo, ptr, pmf, mode): the pmf of group g at the counts
    win_lo[g], win_lo[g] + 1, ... is pmf[ptr[g]:ptr[g + 1]], and mode[g] is
    the count the recurrence started from.
    """
    n_groups = group_n.shape[0]
    win_lo = np.zeros(n_groups, dtype=np.int64)
    win_hi = np.zeros(n_groups, dtype=np.int64)
    mode = np.zeros(n_groups, dtype=np.int64)
    ptr = np.zeros(n_groups + 1, dtype=np.int64)
    for g in range(n_groups):
        n = group_n[g]
        m = np.int64(np.floor((n + 1.0) * p[g]))
        m = min(max(m, 0), n)
        hi = m
        term = 1.0
        while hi < n:
            term *= (n - hi) / (hi + 1.0) * odds[g]
            if not term >= _PMF_FLOOR:
                break
            hi += 1
        lo = m
        term = 1.0
        while lo > 0:
            term *= lo / ((n - lo + 1.0) * odds[g])
            if not term >= _PMF_FLOOR:
                break
            lo -= 1
        mode[g] = m
        win_lo[g] = lo
        win_hi[g] = hi
        ptr[g + 1] = ptr[g] + (hi - lo + 1)
    pmf = np.empty(ptr[n_groups], dtype=np.float64)
    for g in range(n_groups):
        n = group_n[g]
        base = ptr[g] - win_lo[g]
        m = mode[g]
        pmf[base + m] = 1.0
        total = 1.0
        term = 1.0
        for c in range(m, win_hi[g]):
            term *= (n - c) / (c + 1.0) * odds[g]
            pmf[base + c + 1] = term
            total += term
        term = 1.0
        for c in range(m, win_lo[g], -1):
            term *= c / ((n - c + 1.0) * odds[g])
            pmf[base + c - 1] = term
            total += term
        for c in range(win_lo[g], win_hi[g] + 1):
            pmf[base + c] /= total
    return win_lo, ptr, pmf, mode


@_kernel
def _convolve_groups(win_lo, ptr, pmf, kmax, keep_rows):
    """
    The law of the total count of the groups of `_group_pmfs`, cut at kmax.

    Returns (table, last, above). last[j] is the probability that all
    groups together have j firings, j = 0 .. kmax, and above the
    probability of more than kmax. With keep_rows, table[g, j] is the
    same for the groups 0 .. g alone; otherwise table is empty.

    Each group is convolved into the running law over the range where that
    law is not zero. A product that lands above kmax goes to `above`
    through the suffix sums of the group's pmf, so only non-negative terms
    are added and nothing is found as a difference.
    """
    n_groups = win_lo.shape[0]
    table = np.zeros((n_groups if keep_rows else 0, kmax + 1), dtype=np.float64)
    cur = np.zeros(kmax + 1, dtype=np.float64)
    new = np.zeros(kmax + 1, dtype=np.float64)
    cur[0] = 1.0
    a_lo = 0
    a_hi = 0
    above = 0.0
    widest = 0
    for g in range(n_groups):
        widest = max(widest, ptr[g + 1] - ptr[g])
    suffix = np.zeros(widest + 1, dtype=np.float64)
    for g in range(n_groups):
        lo = win_lo[g]
        base = ptr[g]
        w = ptr[g + 1] - base
        suffix[w] = 0.0
        for m in range(w - 1, -1, -1):
            suffix[m] = suffix[m + 1] + pmf[base + m]
        for j in range(kmax + 1):
            new[j] = 0.0
        for i in range(a_lo, a_hi + 1):
            x = cur[i]
            if x == 0.0:
                continue
            # The group counts lo .. lo + m_end - 1 keep the total at or below kmax.
            m_end = min(w, max(kmax - i - lo + 1, 0))
            for m in range(m_end):
                new[i + lo + m] += x * pmf[base + m]
            if m_end < w:
                above += x * suffix[m_end]
        n_lo = a_lo + lo
        n_hi = min(kmax, a_hi + lo + w - 1)
        while n_lo <= n_hi and new[n_lo] == 0.0:
            n_lo += 1
        while n_hi >= n_lo and new[n_hi] == 0.0:
            n_hi -= 1
        a_lo = n_lo
        a_hi = n_hi
        cur, new = new, cur
        if keep_rows:
            table[g, :] = cur
    return table, cur, above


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


def _counted_from_flat(flat) -> tuple:
    """`_counted_mechanisms` from the (mech_prob, n_gens, sizes) arrays of `DetectorErrorModel._flatten`."""
    prob, n_gens, sizes = flat
    gen_ptr = np.zeros(len(prob) + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    has_entries = ent_ptr[gen_ptr[1:]] > ent_ptr[gen_ptr[:-1]]
    counted = np.flatnonzero(has_entries & (prob > 0.0) & (prob < 1.0))
    always = np.flatnonzero(has_entries & (prob >= 1.0))
    return prob, counted, always


class _Groups:
    """
    The counted mechanisms split into groups of exactly equal probability.

    Attributes:
        p (np.ndarray): The distinct probabilities, increasing.
        n (np.ndarray): Number of mechanisms with each, int64.
        start (np.ndarray): Where each group starts in `order`.
        cum_n (np.ndarray): Mechanisms in the groups up to and including each one.
        order (np.ndarray): Positions among the counted mechanisms, group by
            group, increasing within a group.
        log_odds (np.ndarray): log(p / (1 - p)) of each group.
        total (int): Number of counted mechanisms.
    """

    def __init__(self, counted_prob: np.ndarray):
        self.p, inverse = np.unique(counted_prob, return_inverse=True)
        self.n = np.bincount(inverse, minlength=len(self.p)).astype(np.int64)
        self.order = np.argsort(inverse, kind="stable").astype(np.int64)
        self.cum_n = np.cumsum(self.n)
        self.start = self.cum_n - self.n
        self.log_odds = np.log(self.p) - np.log1p(-self.p)
        self.total = len(counted_prob)

    def pmfs(self, shift=None) -> tuple:
        """`_group_pmfs` of the groups, or with `shift` of the groups with their log odds moved by it."""
        if shift is None:
            return _group_pmfs(self.n, self.p, self.p / (1.0 - self.p))
        x = shift + self.log_odds
        with np.errstate(over="ignore"):
            return _group_pmfs(self.n, 1.0 / (1.0 + np.exp(-x)), np.exp(x))

    def tilt(self, mean: float) -> float:
        """
        The shift of the log odds at which the expected number of firings is `mean`, 0 < mean < total.

        With t the shift, the expectation sum_g n_g / (1 + exp(-(t + log_odds_g)))
        grows with t from 0 to the number of mechanisms, and bisection finds
        the t where it is `mean`. Any t gives the same law of the fired set
        given its size, so the result does not need to be exact.
        """
        lo = -float(self.log_odds.max()) - 50.0 - math.log(self.total)
        hi = -float(self.log_odds.min()) + 50.0 + math.log(self.total)
        with np.errstate(over="ignore"):
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if float((self.n / (1.0 + np.exp(-(mid + self.log_odds)))).sum()) < mean:
                    lo = mid
                else:
                    hi = mid
        return 0.5 * (lo + hi)

    def distribution(self, kmin: int, kmax: int) -> FaultCountDistribution:
        """`DetectorErrorModel.fault_count_distribution` for these groups."""
        # K never exceeds the number of counted mechanisms, so the convolution stops there.
        top = min(kmax, self.total)
        win_lo, ptr, pmf, _ = self.pmfs()
        _, row, above = _convolve_groups(win_lo, ptr, pmf, top, False)
        out = np.zeros(kmax - kmin + 1, dtype=np.float64)
        if kmin <= top:
            out[:top - kmin + 1] = row[kmin:]
        below = math.fsum(row[:min(kmin, top + 1)].tolist())
        # Rounding can leave a sum of probabilities a few ulps above 1.
        return FaultCountDistribution(out, min(below, 1.0), min(float(above), 1.0))


def _window(kmin, kmax) -> tuple:
    """
    The window of `fault_count_distribution(kmax)` or `fault_count_distribution(kmin, kmax)` as two ints.

    Raises:
        TypeError: If no bound is given or one is not an integer.
        ValueError: If kmin is negative or above kmax.
    """
    if kmax is None:
        kmin, kmax = 0, kmin
    if kmax is None:
        raise TypeError("fault_count_distribution needs kmax, or kmin and kmax")
    kmin = operator.index(0 if kmin is None else kmin)
    kmax = operator.index(kmax)
    if kmax < 0:
        raise ValueError(f"kmax must be at least 0, not {kmax}")
    if kmin < 0:
        raise ValueError(f"kmin must be at least 0, not {kmin}")
    if kmin > kmax:
        raise ValueError(f"kmin = {kmin} is above kmax = {kmax}")
    return kmin, kmax


def _model_distribution(dem, kmin, kmax) -> FaultCountDistribution:
    """`DetectorErrorModel.fault_count_distribution`, see there."""
    kmin, kmax = _window(kmin, kmax)
    prob, counted, _ = _counted_mechanisms(dem)
    return _Groups(prob[counted]).distribution(kmin, kmax)


# ---------------------------------------------------------------------------
# Choosing the mechanisms that fire


@_kernel(nogil=True)
def _select_by_rejection(c_lo, c_hi, shots, chunk, states, k, accept, alias, thresh, counted, always, mark, epoch,
                         out):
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

    `mark` has one int64 per counted mechanism and remembers what a try
    has drawn: entry i holds the stamp of the last try that drew i. The
    stamps go on from epoch[0], which is updated at the end, so the same
    array serves every call without being cleared.
    """
    n = accept.shape[0]
    n_always = always.shape[0]
    per = k + n_always
    n_u = np.uint64(n)
    low32 = np.uint64(0xFFFFFFFF)
    stamp = epoch[0]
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
    epoch[0] = stamp


@_kernel(nogil=True)
def _select_by_groups(c_lo, c_hi, shots, chunk, states, k, group_n, group_start, cum_n, members, win_lo, ptr, pmf,
                      mode, table, always, mark, epoch, out):
    """
    Chooses the fired mechanisms of blocks c_lo .. c_hi - 1 group by group.

    The blocks, states and rows of `out` are as in `_select_by_rejection`.
    The groups have group_n[g] mechanisms each, members[group_start[g]:]
    onwards (indices into `dem.mechanisms`), and cum_n[g] mechanisms up to
    and including group g. (win_lo, ptr, pmf, mode) are their pmfs from
    `_group_pmfs` and `table` the prefix tables from `_convolve_groups`,
    both for the same (tilted) probabilities.

    For each shot the kernel walks the groups from last to first with j
    firings still to place. Group g > 0 gets the count c with probability
    pmf_g(c) * table[g - 1, j - c] / table[g, j], found by adding the
    weights from the mode outward, to the right and to the left in turn,
    until they pass a uniform number times table[g, j]. Group 0 takes the
    j that are left. A count always leaves a number the earlier groups can
    hold, so a shot ends with exactly k. The c mechanisms of a group are
    chosen uniformly without replacement by Floyd's algorithm: for
    t = n - c .. n - 1 draw r uniform on 0 .. t and take r, or t if r was
    taken. `mark` (one int64 per counted mechanism) remembers what was
    taken with a stamp per shot, going on from epoch[0] as in
    `_select_by_rejection`, so nothing is cleared between shots or calls.
    """
    n_groups = group_n.shape[0]
    n_always = always.shape[0]
    per = k + n_always
    low32 = np.uint64(0xFFFFFFFF)
    two32 = np.uint64(0x100000000)
    stamp = epoch[0]
    buf = np.empty(k, dtype=np.int64)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        n_shots = min(chunk, shots - c * chunk)
        row = (c - c_lo) * chunk * per
        for _ in range(n_shots):
            stamp += 1
            j = k
            pos = 0
            for g in range(n_groups - 1, -1, -1):
                n_g = group_n[g]
                if g == 0:
                    count = j
                else:
                    # The earlier groups hold at most cum_n[g - 1], and this one at most n_g.
                    before = cum_n[g - 1]
                    c_min = j - before if j > before else 0
                    c_max = n_g if n_g < j else j
                    count = -1
                    if c_min == c_max:
                        count = c_min
                    else:
                        base = ptr[g]
                        lo = win_lo[g]
                        s_lo = max(c_min, lo)
                        s_hi = min(c_max, lo + (ptr[g + 1] - base) - 1)
                        if s_lo <= s_hi:
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            u = _open_unit(r) * table[g, j]
                            right = min(max(mode[g], s_lo), s_hi)
                            left = right - 1
                            acc = 0.0
                            last = -1
                            while right <= s_hi or left >= s_lo:
                                if right <= s_hi:
                                    weight = pmf[base + right - lo] * table[g - 1, j - right]
                                    if weight > 0.0:
                                        acc += weight
                                        last = right
                                        if acc > u:
                                            count = right
                                            break
                                    right += 1
                                if left >= s_lo:
                                    weight = pmf[base + left - lo] * table[g - 1, j - left]
                                    if weight > 0.0:
                                        acc += weight
                                        last = left
                                        if acc > u:
                                            count = left
                                            break
                                    left -= 1
                            if count < 0:
                                # Rounding left the sum of the weights just below u.
                                count = last
                        if count < 0:
                            # Every weight underflowed, which takes a state of probability below 1e-300.
                            count = min(max(mode[g], c_min), c_max)
                first = group_start[g]
                for t in range(n_g - count, n_g):
                    span = np.uint64(t + 1)
                    r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                    prod = (r >> np.uint64(32)) * span
                    if (prod & low32) < span:
                        thresh = (two32 - span) % span
                        while (prod & low32) < thresh:
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            prod = (r >> np.uint64(32)) * span
                    i = first + np.int64(prod >> np.uint64(32))
                    if mark[i] == stamp:
                        i = first + t
                    mark[i] = stamp
                    buf[pos] = members[i]
                    pos += 1
                j -= count
            if k <= _INSERTION_SORT_MAX:
                for jj in range(1, k):
                    x = buf[jj]
                    m = jj - 1
                    while m >= 0 and buf[m] > x:
                        buf[m + 1] = buf[m]
                        m -= 1
                    buf[m + 1] = x
            else:
                buf.sort()
            ia = 0
            ib = 0
            for jj in range(per):
                if ib >= k or (ia < n_always and always[ia] < buf[ib]):
                    out[row + jj] = always[ia]
                    ia += 1
                else:
                    out[row + jj] = buf[ib]
                    ib += 1
            row += per
    epoch[0] = stamp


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


def _batch_blocks(n_chunks: int, n_threads: int, per: int) -> int:
    """
    How many blocks of 256 shots one task takes, for a call of n_chunks blocks with `per` fired mechanisms per shot.

    At most `_BATCH_BLOCKS`, at most what keeps the task's fired list within
    `_BATCH_BYTES`, and few enough that every thread gets
    `_SAMPLE_TASKS_PER_THREAD` tasks, but at least one block.
    """
    by_bytes = _BATCH_BYTES // (_SAMPLE_CHUNK * 8 * max(per, 1))
    return max(1, min(_BATCH_BLOCKS, by_bytes, n_chunks // (n_threads * _SAMPLE_TASKS_PER_THREAD)))


class _SelectionPlan:
    """
    How shots with one value of k choose their mechanisms.

    Attributes:
        k (int): The fault count.
        acceptance (float): Probability that one rejection try is accepted, k! e_k(q).
        by_groups (bool): Whether the group-count draw is used instead of rejection.
        tables (tuple or None): (win_lo, ptr, pmf, mode, table) of the group-count draw.
    """

    def __init__(self, k: int, acceptance: float, by_groups: bool, tables=None):
        self.k = k
        self.acceptance = acceptance
        self.by_groups = by_groups
        self.tables = tables


class _FaultCountDraws:
    """
    The fault-count side of a `CompiledDemSampler`: the law of K and the shots with K = k.

    It is made with the arrays `DetectorErrorModel._flatten` gave the
    sampler and builds everything else (the groups, the block offsets, the
    stream, the alias table, the plan for each k) on first use, so compiling
    a sampler costs nothing extra.
    """

    def __init__(self, dimension, num_detectors, num_observables, flat, seed: np.random.SeedSequence):
        self.dimension = int(dimension)
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self._flat = flat
        self._seed = seed
        self._model = None
        self._stream = None
        self._next_block = 0
        self._blocks = None
        self._alias = None
        self._acceptance = {}
        # The plan of the last k drawn. A group plan holds a table with k + 1 columns, so only one is kept.
        self._plan = None
        # Marker arrays of the selection kernels, each with its stamp counter: (mark, epoch) pairs that
        # no task is using. A task takes one, or makes one, and puts it back, so a sampler ends up with
        # one per thread and no call pays for an array over all the counted mechanisms again.
        self._scratch = []
        self._scratch_lock = threading.Lock()
        self._lock = threading.Lock()

    def _counted(self) -> tuple:
        """(prob, counted, always, groups, members), built once. Safe to call with or without the lock."""
        model = self._model
        if model is None:
            if self._flat is None:
                prob = np.zeros(0, dtype=np.float64)
                counted = always = np.zeros(0, dtype=np.int64)
            else:
                prob, counted, always = _counted_from_flat(self._flat)
            groups = _Groups(prob[counted])
            model = self._model = (prob, counted, always, groups, np.ascontiguousarray(counted[groups.order]))
        return model

    @property
    def num_counted(self) -> int:
        """Number of counted mechanisms, the largest possible K."""
        return len(self._counted()[1])

    @property
    def always(self) -> np.ndarray:
        """Indices of the mechanisms that fire in every shot."""
        return self._counted()[2]

    def distribution(self, kmin, kmax) -> FaultCountDistribution:
        """`CompiledDemSampler.fault_count_distribution`, see there."""
        kmin, kmax = _window(kmin, kmax)
        return self._counted()[3].distribution(kmin, kmax)

    def _tilted(self, k: int) -> tuple:
        """The shift for k firings on average (k - 1/2 when every mechanism fires) and the group pmfs there."""
        groups = self._counted()[3]
        shift = groups.tilt(k if k < groups.total else k - 0.5)
        return shift, groups.pmfs(shift)

    def acceptance(self, k: int) -> float:
        """
        The probability that k independent draws from the odds hit k different mechanisms, k! e_k(q).

        With the shift t of `_tilted` and c = exp(t), this is
        k! * P_c(K = k) * prod_i (1 + c w_i) / (c * sum(w))**k, where P_c
        is the law of K at the tilted probabilities. It is computed in
        logs, to about 1e-12 absolute error in the log.
        """
        value = self._acceptance.get(k)
        if value is None:
            groups = self._counted()[3]
            if k == 0:
                value = 1.0
            elif k > groups.total:
                value = 0.0
            else:
                shift, (win_lo, ptr, pmf, _) = self._tilted(k)
                _, row, _ = _convolve_groups(win_lo, ptr, pmf, k, False)
                # The odds are at most about 9e15 (pi one ulp below 1), so their sum is finite.
                log_sum_odds = math.log(math.fsum((groups.n * (groups.p / (1.0 - groups.p))).tolist()))
                log_norm = math.fsum((groups.n * np.logaddexp(0.0, shift + groups.log_odds)).tolist())
                if row[k] > 0.0:
                    log_value = math.lgamma(k + 1.0) + math.log(row[k]) + log_norm - k * (shift + log_sum_odds)
                    value = math.exp(min(log_value, 0.0))
                else:
                    value = 0.0
            self._acceptance[k] = value
        return value

    def _plan_for(self, k: int) -> _SelectionPlan:
        """The plan for k, 0 <= k <= num_counted. Called with the lock held."""
        plan = self._plan
        if plan is not None and plan.k == k:
            return plan
        prob, counted, _, groups, _ = self._counted()
        acceptance = self.acceptance(k)
        n_groups = len(groups.n)
        max_tries = max(_MAX_EXPECTED_TRIES, _GROUP_STEP_TRIES * n_groups / max(k, 1))
        if k == 0 or acceptance * max_tries >= 1.0:
            if k and self._alias is None:
                p = prob[counted]
                odds = p / (1.0 - p)
                self._alias = _alias_table(odds / odds.sum())
            plan = _SelectionPlan(k, acceptance, False)
        else:
            if n_groups * (k + 1) > _MAX_TABLE_ENTRIES:
                raise ValueError(
                    f"cannot draw shots with {k} of {groups.total} mechanisms firing: one rejection try is "
                    f"accepted with probability {acceptance:.6g}, too low for the rejection draw, and the table "
                    f"of the group-count draw would need {n_groups * (k + 1)} entries ({n_groups} distinct "
                    f"probabilities times {k + 1} counts), more than {_MAX_TABLE_ENTRIES}")
            _, (win_lo, ptr, pmf, mode) = self._tilted(k)
            table, _, _ = _convolve_groups(win_lo, ptr, pmf, k, True)
            plan = _SelectionPlan(k, acceptance, True, (win_lo, ptr, pmf, mode, table))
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
                counted mechanisms, or the group-count draw needs too large
                a table (see `CompiledDemSampler.sample_with_fault_count`).
        """
        k, shots = self._checked(k, shots)
        per = k + len(self.always)
        if fire:
            det = np.zeros((shots, self.num_detectors), dtype=np.int64)
            obs = np.zeros((shots, self.num_observables), dtype=np.int64)
            index = None
        else:
            det = obs = None
            index = np.empty(shots * per, dtype=np.int64)
        if shots and per:
            with self._lock:
                plan = self._plan_for(k)
                if self._stream is None:
                    self._stream = _BlockStream(_fault_count_seed(self._seed), ahead=64)
                if self._blocks is None:
                    prob, counted, always, _, _ = self._counted()
                    _, (_, _, _, info, _, always_off, pack, d, thresh, nprime) = arrays
                    self._blocks = (_mechanism_blocks(prob, counted, always, info, always_off), pack, d, thresh,
                                    nprime)
                n_chunks = -(-shots // _SAMPLE_CHUNK)
                # Block c of the call chooses with stream block 2c and fires with stream block 2c + 1.
                states = self._stream.states(self._next_block, 2 * n_chunks)
                self._run(plan, shots, np.ascontiguousarray(states[0::2]), np.ascontiguousarray(states[1::2]),
                          det, obs, index)
                # As in `CompiledDemSampler.sample`, the stream moves on only after a call that did not raise.
                self._next_block += 2 * n_chunks
        if fire:
            return det, obs
        return np.arange(shots + 1, dtype=np.int64) * per, index

    def _run(self, plan: _SelectionPlan, shots, states, fire_states, det, obs, index) -> None:
        """Selects and (unless `index` is given) fires every block, in batches spread over the threads."""
        block_of, pack, d, thresh, nprime = self._blocks
        _, counted, always, groups, members = self._counted()
        k = plan.k
        per = k + len(always)
        n_chunks = len(states)
        work = shots * 8 * (per + (len(groups.n) if plan.by_groups else 0))
        n_threads = _thread_count() if n_chunks > 1 and work > _SAMPLE_PARALLEL_WORK else 1
        batch = _batch_blocks(n_chunks, n_threads, per)
        n_tasks = -(-n_chunks // batch)
        n_thresh = np.uint64((1 << 32) % max(len(counted), 1))

        def task(i):
            with self._scratch_lock:
                scratch = self._scratch.pop() if self._scratch else None
            if scratch is None:
                scratch = (np.zeros(len(counted), dtype=np.int64), np.zeros(1, dtype=np.int64))
            try:
                select(i, *scratch)
            finally:
                with self._scratch_lock:
                    self._scratch.append(scratch)

        def select(i, mark, epoch):
            c_lo, c_hi = i * batch, min((i + 1) * batch, n_chunks)
            first, last = c_lo * _SAMPLE_CHUNK, min(c_hi * _SAMPLE_CHUNK, shots)
            chosen = (np.empty((last - first) * per, dtype=np.int64) if index is None
                      else index[first * per:last * per])
            if plan.by_groups:
                win_lo, ptr, pmf, mode, table = plan.tables
                _select_by_groups(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, groups.n, groups.start,
                                  groups.cum_n, members, win_lo, ptr, pmf, mode, table, always, mark, epoch,
                                  chosen)
            else:
                accept, alias = self._alias if k else (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64))
                _select_by_rejection(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, accept, alias, n_thresh,
                                     counted, always, mark, epoch, chosen)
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

    Entry k - kmin of each array belongs to the shots with K = k, for
    k = kmin .. kmax.

    Attributes:
        kmin (int): Smallest fault count of the window.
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
        below (float): P(K < kmin), exact. 0 when kmin is 0.
        unsampled (float): Total P(K = k) of the strata in the window that
            have P(K = k) > 0 and got no shots.
    """

    kmin: int
    probabilities: np.ndarray
    shots: np.ndarray
    failures: np.ndarray
    rates: np.ndarray
    rate_errors: np.ndarray
    estimate: float
    standard_error: float
    tail: float
    below: float
    unsampled: float

    @property
    def upper_bound(self) -> float:
        """
        `estimate + tail + below + unsampled`.

        The strata that were not sampled fail at a rate between 0 and 1, so
        up to sampling error the true rate lies between `estimate` and this.
        """
        return self.estimate + self.tail + self.below + self.unsampled


def stratified_logical_error_rate(model, decode, kmax: int, shots: int | Sequence[int],
                                  seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                                  batch_size: int | None = None, kmin: int = 0) -> FaultCountEstimate:
    """
    Estimates a decoder's logical error rate as sum_k P(K = k) f_k over the fault counts kmin <= k <= kmax.

    K is the number of counted mechanisms that fire in a shot (see
    `CompiledDemSampler.sample_with_fault_count` for what is counted). For
    each k in the window with P(K = k) > 0 the function draws shots with
    exactly k firings, decodes them, and takes f_k as the fraction that
    failed. A shot fails when any predicted observable differs from the
    sampled one mod d. The strata outside the window are not sampled: they
    add between 0 and P(K < kmin) + P(K > kmax) to the true rate, which the
    result reports as `below` and `tail`. For a large circuit, whose K is
    in the thousands, put the window around the mean of K
    (`fault_count_distribution` gives the mass outside any window).

    When kmin is 0 and the model has no mechanism that fires in every shot
    (none with pi >= 1), a shot with K = 0 is always all zeros. The
    function then decodes one such shot and takes f_0 from it exactly, 0
    or 1, instead of assuming that the decoder maps the zero syndrome to
    zero.

    The cost is that of `sample_with_fault_count` and of `decode` for
    every stratum. Shots are drawn and decoded `batch_size` at a time, so
    the memory in use is one batch of detector values.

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
            all of them, or kmax - kmin + 1 numbers, entry k - kmin for
            K = k. A stratum given 0 shots is left out and reported in
            `unsampled`.
        seed (int, sequence of ints or np.random.SeedSequence, optional):
            Seed for a `model` that is a DetectorErrorModel. Fresh entropy
            is used if None. Not allowed with a compiled sampler.
        batch_size (int, optional): Most shots drawn and decoded at once.
            By default the largest multiple of 256 whose detector and
            observable values fit in 256 MiB (at least 256, at most
            65536). Every multiple of 256 gives the same shots.
        kmin (int): Smallest fault count to sample. Defaults to 0.

    Returns:
        FaultCountEstimate: Per-stratum counts and rates, the estimate with
            its standard error, and the exact P(K < kmin) and P(K > kmax).

    Raises:
        TypeError: If kmin, kmax, a shot count or batch_size is not an integer.
        ValueError: If kmin, kmax or a shot count is negative, kmin is
            above kmax, batch_size is not positive, `shots` is a sequence
            whose length is not kmax - kmin + 1, a seed is given with a
            compiled sampler, `decode` returns an array of the wrong shape,
            or a stratum cannot be drawn (see
            `CompiledDemSampler.sample_with_fault_count`).
    """
    kmin, kmax = _window(kmin, kmax)
    n_strata = kmax - kmin + 1
    if isinstance(shots, (Sequence, np.ndarray)):
        per_k = [operator.index(n) for n in shots]
        if len(per_k) != n_strata:
            raise ValueError(f"shots has {len(per_k)} entries, but the window {kmin} .. {kmax} needs {n_strata} "
                             "(one for each fault count)")
    else:
        per_k = [operator.index(shots)] * n_strata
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
    if batch_size is None:
        row_bytes = 8 * max(1, draws.num_detectors + draws.num_observables)
        batch_size = min(max(_ESTIMATE_BATCH_BYTES // row_bytes // _SAMPLE_CHUNK, 1), 256) * _SAMPLE_CHUNK
    batch_size = operator.index(batch_size)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, not {batch_size}")
    probabilities, below, tail = sampler.fault_count_distribution(kmin, kmax)
    n_shots = np.zeros(n_strata, dtype=np.int64)
    failures = np.zeros(n_strata, dtype=np.int64)
    for i in range(n_strata):
        k = kmin + i
        if probabilities[i] <= 0.0 or per_k[i] == 0:
            continue
        # Without an always-on mechanism every K = 0 shot is the zero shot, so one of them is enough.
        todo = 1 if k == 0 and len(draws.always) == 0 else per_k[i]
        n_shots[i] = todo
        while todo:
            n = min(todo, batch_size)
            det, obs = sampler.sample_with_fault_count(k, n)
            predicted = np.asarray(decode(det))
            if predicted.shape != obs.shape:
                raise ValueError(f"decode returned an array of shape {predicted.shape} for {n} shots, not "
                                 f"{obs.shape}")
            failures[i] += int(np.count_nonzero(((predicted - obs) % d != 0).any(axis=1)))
            todo -= n
    sampled = n_shots > 0
    rates = np.zeros(n_strata, dtype=np.float64)
    rates[sampled] = failures[sampled] / n_shots[sampled]
    rate_errors = np.zeros(n_strata, dtype=np.float64)
    rate_errors[sampled] = np.sqrt(rates[sampled] * (1.0 - rates[sampled]) / n_shots[sampled])
    estimate = math.fsum((probabilities * rates).tolist())
    standard_error = math.sqrt(math.fsum(((probabilities * rate_errors) ** 2).tolist()))
    unsampled = math.fsum(probabilities[~sampled].tolist())
    return FaultCountEstimate(kmin, probabilities, n_shots, failures, rates, rate_errors, estimate, standard_error,
                              float(tail), float(below), unsampled)
