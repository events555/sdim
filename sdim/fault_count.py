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
that fire. These are the counted mechanisms. A subgroup mechanism that
fires draws its coefficients uniformly on Z_q, and they may all be 0. A
table mechanism counts once, whatever its number of rows. When it fires it
draws row k of its table with probability p_k / P, P being the total of the
table, and adds that row's combination of its generators, which can be
zero. So a shot with K = k can still have no visible change. A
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
kmax. A pmf window is at most about 76 standard deviations of the group's
count, 38 each side of the mode, and so is the running window. The time is
therefore bounded by about 76**2 * G * (sum of the group variances), which
is linear in the number of mechanisms at a fixed noise strength. Below a
group mean of about 1444 (where 38 standard deviations reach 0) the windows
are cut at 0 and grow faster than that, so over a range of circuit sizes
that crosses it the measured exponent is above 1: 1.46 to 1.84 in the number
of mechanisms for surface codes from d = 21 to d = 51 (25 ms at d = 51 with
910,402 mechanisms), and 1.02 to 1.06 from d = 101 to d = 201 on groups
scaled to those sizes. Memory: kmax, or G * kmax when the sampler keeps
every prefix (below).

## Shots with exactly k firings

Given K = k, the set S of mechanisms that fired has probability proportional
to prod_{i in S} w_i with the odds w_i = pi_i / (1 - pi_i). Multiplying
every w_i by the same c does not change this law. The sampler picks c so
that the tilted probabilities c w_i / (1 + c w_i) have k firings on average,
which keeps every probability it works with away from underflow for any k.
Mechanisms of equal probability stay equal, so the groups are the same. It
then draws the set in one of three ways, and all give the exact law up to the
rounding of double precision probabilities.

1. Rejection. Draw k mechanisms independently with probabilities
   r_i = w_i / sum(w), by an alias table, and start again if two of them
   coincide. An accepted draw is a set S with probability proportional to
   prod_{i in S} r_i. One try is accepted with probability k! e_k(r), with
   e_k the elementary symmetric polynomial, about exp(-k**2 / (2 n)) for n
   similar mechanisms. A shot costs about k / acceptance draws.
2. Group counts. Keep the prefix tables
   T[g, j] = P(the first g + 1 groups have j firings), j <= k, of the tilted
   model. Walk the groups from last to first with j firings still to place.
   The count c of group g has probability
   b_g(c) * T[g - 1, j - c] / T[g, j], and the first group takes what is
   left. Then choose c of the group's n_g mechanisms uniformly without
   replacement by Floyd's algorithm, with a marker array stamped per shot
   in place of a set. A shot costs k draws plus a scan per group that
   starts at the mode of its pmf and usually stops within a few standard
   deviations, whatever the number of mechanisms. The tables hold
   G * (k + 1) numbers, so this branch is left out above
   `_MAX_TABLE_ENTRIES`, which only happens with very many distinct
   probabilities.
3. Conditional Poisson rejection. Fire every counted mechanism
   independently with its tilted probability, by the bins and geometric
   skips of `sdim.dem._sample_chunks`, and keep the try when exactly k
   fired. A try stops as soon as it passes k. The kept set has probability
   proportional to the product of its odds. One try is accepted with
   probability P_c(K = k), about 1 / sqrt(2 pi Var_c(K)), which is at least
   about 1 / sqrt(2 pi k), and costs about k draws plus one per bin. It
   needs no table, so it serves the models with many distinct probabilities
   at a large k.

For each k the sampler estimates the draws per shot of each branch,
k / acceptance for rejection, k + sum over the groups of
min(pmf window, 2 + 4 standard deviations) for the group counts, and
(k + 2 * bins) / P_c(K = k) for Poisson rejection, and uses the cheapest
(`_FaultCountDraws._plan_for`). Both acceptance probabilities come from the
convolution of the tilted group pmfs: P_c(K = k) is its entry k, and
k! e_k(r) is k! * P_c(K = k) * prod_i (1 + c w_i) / (c * sum(w))**k,
computed in logs.

No call loops without bound. When one shot has taken `_RETRY_FACTOR` (1000)
times the expected tries of its branch, the kernel stops and the whole block
of 256 shots is drawn again by the next cheapest branch (a branch that
expects more tries than that limit is not used for this). The new attempt
starts from a random state of its own, the same block index in a stream
keyed by the attempt number, and not from the state the first attempt used:
whether an attempt runs out depends on its bits, so a redraw from the same
bits would be conditioned on the failure and biased. With separate bits the
attempt that ends is an independent draw from the exact law. The group-count
draw always ends, and it closes the chain whenever its table fits. Otherwise
the last branch is tried again on fresh states, and after `_MAX_ATTEMPTS`
(64) attempts the call raises a RuntimeError.

Choosing the mechanisms is one kernel per branch, and its output is a CSR
list per shot of indices into `dem.mechanisms`, in increasing order
(mechanisms with pi >= 1 included, since they fire too). Firing the listed
mechanisms, which draws their coefficients, is a second kernel
(`_fire_listed`) that reads each mechanism's packed block as
`sdim.dem._sample_chunks` does. Nothing here depends on the dimension q
except the coefficient arithmetic, which is the sampler's (any q below
2**31, Montgomery products for odd q).

A call costs the tables of a new k once (time about G * k * w for a pmf
window w, and for Poisson rejection one pass over the counted mechanisms;
the G * k * w convolution is paid whichever branch draws, which is a known
cost for a model with very many distinct probabilities, about 1.5 s at
400,000 of them and k = 360),
then per shot the choosing above, a sort of the k indices, the firing of
the k mechanisms, and one row of num_detectors + num_observables int64
values. The marker arrays over the counted mechanisms are kept by the
sampler, one per thread, so a call for one shot does not pay for the size
of the model. A task holds the fired list of at most `_BATCH_BYTES` (32 MiB)
at a time.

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

from ._geometric import _skip_unit, log_keep as _log_keep, log_unit as _log_unit
from ._lazy_jit import _kernel
from .dem import (_BlockStream, _SAMPLE_CHUNK, _SAMPLE_PARALLEL_WORK, _SAMPLE_TASKS_PER_THREAD,
                  _fired_from_counts, _next_u64, _no_fired, _open_unit, _run_tasks, _thread_count)

# Extra spawn_key word of the fault-count stream, the ASCII bytes of "FCNT". A SeedSequence gives its
# own children the words 0, 1, 2, ..., so only its child number 1178029652 would get the same key.
_FAULT_COUNT_SPAWN_WORD = 0x46434E54
# Tests set this to "rejection", "groups" or "poisson" to make every k > 0 start on that branch.
_FORCE_BRANCH = None
# A block of shots leaves a rejection branch for the next one when a shot has taken this many times
# the expected number of tries (see `_FaultCountDraws._run`).
_RETRY_FACTOR = 1000.0
# The limit of tries of a branch that always ends (the group-count draw, and k = 0).
_NO_LIMIT = 1 << 62
# A block that has run out of tries is drawn again at most this many times, each time from a fresh
# random state, before the call gives up with a RuntimeError.
_MAX_ATTEMPTS = 64
# Up to this many entries, the group table is built by the convolution that gives the acceptance
# probabilities, whichever branch then draws (2**21 entries are 16 MiB).
_EAGER_TABLE_ENTRIES = 1 << 21
# Largest table of the group-count draw, in float64 entries (2**26 entries are 512 MiB). Above it
# the group-count draw is not used.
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


def _probabilities_and_entries(flat) -> tuple:
    """
    (probability, whether it has a generator entry) of every mechanism.

    `flat` is (mech_prob, n_gens, sizes) of `DetectorErrorModel._flatten`.
    The result is all that fault-count sampling keeps of it: 9 bytes per
    mechanism.
    """
    prob, n_gens, sizes = flat
    gen_ptr = np.zeros(len(prob) + 1, dtype=np.int64)
    np.cumsum(n_gens, out=gen_ptr[1:])
    ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ent_ptr[1:])
    return np.array(prob, dtype=np.float64), ent_ptr[gen_ptr[1:]] > ent_ptr[gen_ptr[:-1]]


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


def _window(window: tuple, kmin=None, kmax=None) -> tuple:
    """
    The window of a `fault_count_distribution` call as two ints.

    `window` holds the positional arguments, (kmax,) or (kmin, kmax), and
    kmin and kmax the keyword arguments. A lone keyword kmax means
    0 .. kmax.

    Raises:
        TypeError: If the bounds are given both by position and by keyword,
            more than two are given, kmax is missing, or one is not an integer.
        ValueError: If kmin is given without kmax, or kmin is negative or
            above kmax.
    """
    if window:
        if kmin is not None or kmax is not None or len(window) > 2:
            raise TypeError("fault_count_distribution takes kmax, or kmin and kmax, either by position or by keyword")
        kmin, kmax = (0, window[0]) if len(window) == 1 else window
    elif kmax is None:
        if kmin is not None:
            raise ValueError(f"kmin = {kmin!r} was given without kmax; pass both, as "
                             "fault_count_distribution(kmin, kmax)")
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


def _model_distribution(dem, window, kmin, kmax) -> FaultCountDistribution:
    """`DetectorErrorModel.fault_count_distribution`, see there."""
    kmin, kmax = _window(window, kmin, kmax)
    prob, counted, _ = _counted_mechanisms(dem)
    return _Groups(prob[counted]).distribution(kmin, kmax)


# ---------------------------------------------------------------------------
# Choosing the mechanisms that fire


@_kernel(nogil=True)
def _select_by_rejection(c_lo, c_hi, shots, chunk, states, k, accept, alias, thresh, counted, always, max_tries, mark,
                         epoch, out):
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

    Returns:
        int: -1, or the first block in which a shot took more than
            max_tries tries. That block and the later ones are not done.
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
            tries = 0
            while True:
                tries += 1
                if tries > max_tries:
                    epoch[0] = stamp
                    return c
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
    return -1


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

    Returns:
        int: Always -1, as every shot ends (the other selection kernels
            return the block they gave up on).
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
    return -1


@_kernel(nogil=True)
def _select_by_poisson(c_lo, c_hi, shots, chunk, states, k, bin_ptr, bin_pmax, bin_log_keep, bin_prob, bin_member,
                       always, max_tries, out):
    """
    Chooses the fired mechanisms of blocks c_lo .. c_hi - 1 by conditional Poisson rejection.

    The blocks, states and rows of `out` are as in `_select_by_rejection`.
    A try fires every counted mechanism independently with its tilted
    probability, and is kept when exactly k fired. The kept set then has
    probability proportional to the product of its odds, which is the law
    given K = k. A try is dropped as soon as a (k + 1)-th mechanism fires.

    The mechanisms are in bins of similar probability, as in
    `sdim.dem._sample_chunks`: bin b holds bin_member[bin_ptr[b]:bin_ptr[b + 1]]
    (indices into `dem.mechanisms`) with the probabilities bin_prob, all
    within a factor 9/8 below bin_pmax[b], and bin_log_keep[b] is
    log(1 - bin_pmax[b]). Within a bin the kernel jumps from one candidate
    to the next by a geometric skip, floor(log(u) / log(1 - pmax)), and a
    candidate with probability p below pmax fires with probability
    p / pmax. A try costs one skip per bin and one or two draws per
    candidate, about k of them.

    Returns:
        int: -1, or the first block in which a shot took more than
            max_tries tries. That block and the later ones are not done.
    """
    n_bins = bin_pmax.shape[0]
    n_always = always.shape[0]
    per = k + n_always
    buf = np.empty(k, dtype=np.int64)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        n_shots = min(chunk, shots - c * chunk)
        row = (c - c_lo) * chunk * per
        for _ in range(n_shots):
            tries = 0
            while True:
                tries += 1
                if tries > max_tries:
                    return c
                count = 0
                over = False
                for b in range(n_bins):
                    first = bin_ptr[b]
                    n_b = bin_ptr[b + 1] - first
                    pmax = bin_pmax[b]
                    pos = -1
                    while True:
                        r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                        skip = _skip_unit(_open_unit(r), bin_log_keep[b], n_b - 1 - pos)
                        # Also ends the bin when the skip is too large for an int64.
                        if not skip < n_b - 1 - pos:
                            break
                        pos += 1 + np.int64(skip)
                        pm = bin_prob[first + pos]
                        if pm < pmax:
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            if not _open_unit(r) * pmax < pm:
                                continue
                        if count == k:
                            over = True
                            break
                        buf[count] = bin_member[first + pos]
                        count += 1
                    if over:
                        break
                if count == k and not over:
                    break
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
    return -1


# ---------------------------------------------------------------------------
# Firing the chosen mechanisms


@_kernel(nogil=True)
def _fire_listed(c_lo, c_hi, det, obs, chunk, states, offsets, mechanism_index, block_of, pack, d, thresh, nprime,
                 tab_info, tab_keep, tab_alias, tab_coef, coef_ptr, coef_out):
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
    Z_q, drawn and multiplied exactly as in `sdim.dem._sample_chunks`
    (Lemire's method with thresh = 2**32 mod q, and for odd q a Montgomery
    product with nprime = -q^-1 mod 2**32 on values packed as v * 2**32
    mod q). A fired table mechanism, whose block starts with -(t + 1),
    adds the combination of one row of table t, drawn from the table's
    alias table as in `sdim.dem._sample_chunks`. det and obs may have any
    integer dtype that holds q - 1: each entry is read into an int64, added
    to and reduced there, and stored back.

    With a non-empty coef_ptr the draws are recorded as well, in the layout
    of `sdim.dem.FiredMechanisms`: entry e of mechanism_index writes its
    numbers to coef_out from coef_ptr[e] on, the coefficient of every
    generator for a subgroup mechanism (zeros included) and the drawn row
    for a table mechanism. An empty coef_ptr records nothing.
    """
    shots = det.shape[0]
    nd = det.shape[1]
    d_u = np.uint64(d)
    low32 = np.uint64(0xFFFFFFFF)
    record = coef_ptr.shape[0] > 0
    w = 0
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
                coef = -1     # the next coefficient of the row of a table mechanism, -1 for a subgroup mechanism
                if n_gen < 0:
                    tb = -n_gen - 1
                    alt = np.int64(0)
                    n_rows = tab_info[tb, 1]
                    if n_rows > 1:
                        while True:
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            prod = (r >> np.uint64(32)) * np.uint64(n_rows)
                            if (prod & low32) >= np.uint64(tab_info[tb, 4]):
                                break
                        alt = np.int64(prod >> np.uint64(32))
                        r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                        if r >= tab_keep[tab_info[tb, 0] + alt]:
                            alt = tab_alias[tab_info[tb, 0] + alt]
                    n_gen = tab_info[tb, 3]
                    coef = tab_info[tb, 2] + alt * n_gen
                if record:
                    w = coef_ptr[e]
                    if coef >= 0:
                        coef_out[w] = alt
                for _ in range(n_gen):
                    n_ent = np.int64(pack[kk])
                    kk += 1
                    if coef < 0:
                        while True:
                            r, s0, s1, s2, s3 = _next_u64(s0, s1, s2, s3)
                            prod = (r >> np.uint64(32)) * d_u
                            if (prod & low32) >= thresh:
                                break
                        a = prod >> np.uint64(32)
                        if record:
                            coef_out[w] = np.int64(a)
                            w += 1
                    else:
                        a = tab_coef[coef]
                        coef += 1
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
                            y = np.int64(det[shot, t]) + inc
                            det[shot, t] = y - d if y >= d else y
                        else:
                            y = np.int64(obs[shot, t - nd]) + inc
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


def _fault_count_seed(seed: np.random.SeedSequence, attempt: int = 0) -> np.random.SeedSequence:
    """
    The seed of a sampler's fault-count stream, from the seed of its `sample` stream.

    It has the same entropy and pool size, and the spawn key with the word
    `_FAULT_COUNT_SPAWN_WORD` added at the end. It is built from those
    values rather than with `seed.spawn`, which would change `seed` (it
    counts the children it has made), and `seed` may be the caller's object.

    With attempt >= 1 the key gets that number as one more word. This is
    the stream from which a block that ran out of tries is drawn again, the
    attempt-th time: the same block index in a stream whose bits no earlier
    attempt has read.
    """
    key = tuple(seed.spawn_key) + (_FAULT_COUNT_SPAWN_WORD,) + ((attempt,) if attempt else ())
    return np.random.SeedSequence(entropy=seed.entropy, spawn_key=key, pool_size=seed.pool_size)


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
        acceptance (float): Probability that one try of the rejection draw is accepted, k! e_k(r).
        count_probability (float): P_c(K = k) at the tilted probabilities, the
            probability that one try of the Poisson rejection draw is accepted.
        order (list[str]): The branches, "rejection", "groups" or "poisson":
            the one the shots use first, then the ones a block that ran out
            of tries is drawn again with, in turn. The last one is used for
            every further attempt.
        costs (dict): Estimated draws per shot of every branch that can be used.
        limits (dict): Most tries per shot of each branch before a block falls back.
    """

    def __init__(self, k, acceptance, count_probability, order, costs, limits, build):
        self.k = k
        self.acceptance = acceptance
        self.count_probability = count_probability
        self.order = order
        self.costs = costs
        self.limits = limits
        self._build = build
        self._data = {}
        self._lock = threading.Lock()

    @property
    def branch(self) -> str:
        """The branch the shots use first."""
        return self.order[0]

    @property
    def by_groups(self) -> bool:
        """Whether the shots use the group-count draw first."""
        return self.order[0] == "groups"

    def data(self, name: str) -> tuple:
        """The arrays of a branch, built on first use. Several tasks may ask at once."""
        with self._lock:
            if name not in self._data:
                self._data[name] = self._build(name)
            return self._data[name]


class _FaultCountDraws:
    """
    The fault-count side of a `CompiledDemSampler`: the law of K and the shots with K = k.

    It keeps one probability and one flag per mechanism and builds
    everything else (the groups, the block offsets, the stream, the alias
    table, the plan for each k) on first use, so compiling a sampler costs
    one pass over the packed arrays for it.
    """

    def __init__(self, dimension, num_detectors, num_observables, flat, seed: np.random.SeedSequence,
                 dtype=np.int64, num_coefficients=None):
        # A model without mechanisms samples zeros whatever its dimension, as `sample` does, so the
        # dimension is converted only when there are mechanisms (`_sampler_arrays` has checked it then).
        self.dimension = dimension if flat is None else int(dimension)
        self.dtype = np.dtype(dtype)
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        # Only the probabilities and which mechanisms have an entry are kept, not the arrays of `_flatten`.
        # `flat` is (mech_prob, n_gens, sizes) of `DetectorErrorModel._flatten`, or these two arrays already.
        self._flat = None if flat is None else flat if len(flat) == 2 else _probabilities_and_entries(flat)
        # How many numbers each mechanism draws when it fires (`sdim.dem._sampler_arrays`), for the fired lists.
        self._num_coefficients = num_coefficients
        self._seed = seed
        self._model = None
        self._stream = None
        self._retry_streams = {}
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
                prob, has_entries = self._flat
                counted = np.flatnonzero(has_entries & (prob > 0.0) & (prob < 1.0))
                always = np.flatnonzero(has_entries & (prob >= 1.0))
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

    def distribution(self, window, kmin=None, kmax=None) -> FaultCountDistribution:
        """`CompiledDemSampler.fault_count_distribution`, see there."""
        kmin, kmax = _window(window, kmin, kmax)
        return self._counted()[3].distribution(kmin, kmax)

    def _analysis(self, k: int) -> dict:
        """
        The tilted model for k firings, 0 < k <= num_counted, and what its convolution tells.

        Returns a dict with the shift of the log odds (k firings on
        average, k - 1/2 when every mechanism fires), the group pmfs there,
        P_c(K = k), the acceptance probability of the rejection draw and,
        when the group table is small (`_EAGER_TABLE_ENTRIES`), the table,
        so that one convolution serves both.

        The acceptance k! e_k(r) is
        k! * P_c(K = k) * prod_i (1 + c w_i) / (c * sum(w))**k with
        c = exp(shift), computed in logs, to about 1e-12 absolute error in
        the log.
        """
        groups = self._counted()[3]
        shift = groups.tilt(k if k < groups.total else k - 0.5)
        pmfs = groups.pmfs(shift)
        win_lo, ptr, pmf, _ = pmfs
        eager = len(groups.n) * (k + 1) <= _EAGER_TABLE_ENTRIES
        table, row, _ = _convolve_groups(win_lo, ptr, pmf, k, eager)
        count_probability = float(row[k])
        acceptance = 0.0
        if count_probability > 0.0:
            # The odds are at most about 9e15 (pi one ulp below 1), so their sum is finite.
            log_sum_odds = math.log(math.fsum((groups.n * (groups.p / (1.0 - groups.p))).tolist()))
            log_norm = math.fsum((groups.n * np.logaddexp(0.0, shift + groups.log_odds)).tolist())
            log_value = math.lgamma(k + 1.0) + math.log(count_probability) + log_norm - k * (shift + log_sum_odds)
            acceptance = math.exp(min(log_value, 0.0))
        self._acceptance[k] = acceptance
        return {"shift": shift, "pmfs": pmfs, "count_probability": count_probability, "acceptance": acceptance,
                "table": table if eager else None}

    def acceptance(self, k: int) -> float:
        """The probability that k independent draws from the odds hit k different mechanisms, k! e_k(r)."""
        value = self._acceptance.get(k)
        if value is None:
            if k == 0:
                value = self._acceptance[k] = 1.0
            elif k > self.num_counted:
                value = self._acceptance[k] = 0.0
            else:
                value = self._analysis(k)["acceptance"]
        return value

    def _plan_for(self, k: int) -> _SelectionPlan:
        """
        The plan for k, 0 <= k <= num_counted. Called with the lock held.

        The three branches are costed in draws per shot: rejection
        k / acceptance, the group-count draw k plus a few steps per group
        (two plus four standard deviations of its count, at most its pmf
        window), and Poisson rejection (k + 2 * bins) / P_c(K = k). The
        cheapest comes first. The group-count draw is left out when its
        table would pass `_MAX_TABLE_ENTRIES`, and a branch that can never
        accept is left out too. `_FORCE_BRANCH` puts one branch first.
        """
        plan = self._plan
        if plan is not None and plan.k == k:
            return plan
        prob, counted, _, groups, members = self._counted()
        if k == 0:
            # Nothing to choose: the rejection kernel writes the always-on mechanisms.
            plan = _SelectionPlan(0, 1.0, 1.0, ["rejection"], {"rejection": 0.0}, {"rejection": _NO_LIMIT},
                                  lambda name: (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)))
            self._plan = plan
            return plan
        analysis = self._analysis(k)
        shift = analysis["shift"]
        win_lo, ptr, pmf, mode = analysis["pmfs"]
        acceptance, count_probability = analysis["acceptance"], analysis["count_probability"]
        n_groups = len(groups.n)
        x = shift + groups.log_odds
        with np.errstate(over="ignore"):
            tilted, tilted_keep = 1.0 / (1.0 + np.exp(-x)), 1.0 / (1.0 + np.exp(x))
        keys = tilted.view(np.int64) >> 49
        live = tilted > 0.0
        n_bins = len(np.unique(keys[live]))
        costs, tries = {}, {}
        if acceptance > 0.0:
            costs["rejection"], tries["rejection"] = k / acceptance, 1.0 / acceptance
        if n_groups * (k + 1) <= _MAX_TABLE_ENTRIES:
            steps = np.minimum(np.diff(ptr), 2.0 + 4.0 * np.sqrt(groups.n * tilted * tilted_keep))
            costs["groups"], tries["groups"] = k + float(steps.sum()), 1.0
        if count_probability > 0.0:
            costs["poisson"], tries["poisson"] = (k + 2.0 * n_bins) / count_probability, 1.0 / count_probability
        order = sorted(costs, key=costs.get)
        if _FORCE_BRANCH is not None:
            if _FORCE_BRANCH not in costs:
                raise ValueError(f"the {_FORCE_BRANCH} branch cannot draw {k} of {groups.total} mechanisms")
            order.remove(_FORCE_BRANCH)
            order.insert(0, _FORCE_BRANCH)
        # A block leaves a branch after _RETRY_FACTOR times its expected tries on one shot. The
        # group-count draw always ends, so nothing comes after it. A branch that expects more tries
        # than the first one's limit is no use as a fallback and is left out.
        if "groups" in order:
            order = order[:order.index("groups") + 1]
        limits = {name: max(1, math.ceil(min(_RETRY_FACTOR * tries[name], 1e18))) for name in order}
        order = [order[0]] + [name for name in order[1:] if name == "groups" or tries[name] <= limits[order[0]]]
        if "groups" in order:
            limits["groups"] = _NO_LIMIT

        def build(name):
            if name == "rejection":
                if self._alias is None:
                    p = prob[counted]
                    odds = p / (1.0 - p)
                    self._alias = _alias_table(odds / odds.sum())
                return self._alias
            if name == "groups":
                table = analysis["table"]
                if table is None:
                    table, _, _ = _convolve_groups(win_lo, ptr, pmf, k, True)
                return win_lo, ptr, pmf, mode, table
            # Poisson rejection: the groups that can fire, in bins of similar tilted probability.
            by_key = np.flatnonzero(live)
            by_key = by_key[np.argsort(keys[by_key], kind="stable")]
            sizes = groups.n[by_key]
            starts = np.flatnonzero(np.concatenate(([True], keys[by_key][1:] != keys[by_key][:-1])))
            bin_ptr = np.append(np.concatenate(([0], np.cumsum(sizes)))[starts], sizes.sum()).astype(np.int64)
            pmax = np.maximum.reduceat(tilted[by_key], starts)
            keep = np.minimum.reduceat(tilted_keep[by_key], starts)
            # log(1 - pmax): log1p keeps it non-zero for a tiny pmax, and 1 - p computed apart
            # keeps it accurate for pmax close to 1 (minus infinity when every candidate fires).
            # Both correctly rounded, so the same on every platform (see sdim._geometric).
            log_keep = np.array([_log_keep(pm) if pm < 0.5 else _log_unit(kp)
                                 for pm, kp in zip(pmax.tolist(), keep.tolist())], dtype=np.float64)
            positions = np.concatenate([np.arange(groups.start[g], groups.start[g] + groups.n[g]) for g in by_key])
            return (bin_ptr, np.ascontiguousarray(pmax), np.ascontiguousarray(log_keep),
                    np.repeat(tilted[by_key], sizes), np.ascontiguousarray(members[positions]))

        plan = _SelectionPlan(k, acceptance, count_probability, order, costs, limits, build)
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

    def draw(self, arrays, k, shots, fire: bool = True, return_fired: bool = False):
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
        the same earlier calls the list is the one behind the rows. With
        `fire` and `return_fired` the result is (det, obs, fired), fired
        being the `sdim.dem.FiredMechanisms` of the shots: that list with
        the coefficients and table rows that the firing drew.

        Raises:
            TypeError: If k or shots is not an integer.
            ValueError: If shots or k is negative or k is above the number
                of counted mechanisms.
        """
        k, shots = self._checked(k, shots)
        per = k + len(self.always)
        if fire:
            det = np.zeros((shots, self.num_detectors), dtype=self.dtype)
            obs = np.zeros((shots, self.num_observables), dtype=self.dtype)
            index = np.empty(shots * per, dtype=np.int64) if return_fired else None
        else:
            det = obs = None
            index = np.empty(shots * per, dtype=np.int64)
        coefficients = [] if fire and return_fired else None
        if shots and per:
            with self._lock:
                plan = self._plan_for(k)
                if self._stream is None:
                    self._stream = _BlockStream(_fault_count_seed(self._seed), ahead=64)
                if self._blocks is None:
                    prob, counted, always, _, _ = self._counted()
                    _, (_, _, _, info, _, always_off, pack, d, thresh, nprime, *tables) = arrays
                    self._blocks = (_mechanism_blocks(prob, counted, always, info, always_off), pack, d, thresh,
                                    nprime, *tables)
                n_chunks = -(-shots // _SAMPLE_CHUNK)
                # Block c of the call chooses with stream block 2c and fires with stream block 2c + 1.
                states = self._stream.states(self._next_block, 2 * n_chunks)
                self._run(plan, shots, np.ascontiguousarray(states[0::2]), np.ascontiguousarray(states[1::2]),
                          det, obs, index, self._next_block, coefficients)
                # As in `CompiledDemSampler.sample`, the stream moves on only after a call that did not raise.
                self._next_block += 2 * n_chunks
        if fire and return_fired:
            if not (shots and per):
                return det, obs, _no_fired(shots)
            return det, obs, _fired_from_counts(np.full(shots, per, dtype=np.int64), index,
                                                np.concatenate(coefficients), self._num_coefficients)
        if fire:
            return det, obs
        return np.arange(shots + 1, dtype=np.int64) * per, index

    def _run(self, plan: _SelectionPlan, shots, states, fire_states, det, obs, index, first_block,
             coefficients=None) -> None:
        """
        Selects and (when `det` is given) fires every block, in batches spread over the threads.

        The chosen mechanisms go to `index` when it is given. A list given
        as `coefficients` gets what the firing drew, one array per batch
        in block order, in the layout of `sdim.dem.FiredMechanisms`.

        A batch runs on the plan's first branch. When a shot of a block
        passes the branch's limit of tries, the kernel stops there and the
        whole block is drawn again by the next branch of the plan, and
        again if that one runs out too, the last branch being used for
        every further attempt. Attempt j of a block starts from the state
        of the same block index in stream j (`_fault_count_seed`), so it
        reads no bit that an earlier attempt read. Whether an attempt ran
        out depends only on its own bits, so the attempt that ends is an
        independent draw from the exact law, and the result depends on the
        seed alone, not on the threads. After `_MAX_ATTEMPTS` attempts the
        call raises instead of going on.

        Raises:
            RuntimeError: If a block is still not drawn after
                `_MAX_ATTEMPTS` attempts. With the default retry factor
                this takes an event of probability far below 1e-300.
        """
        block_of, pack, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef = self._blocks
        _, counted, always, groups, members = self._counted()
        k = plan.k
        per = k + len(always)
        n_chunks = len(states)
        work = shots * 8 * (per + plan.costs[plan.order[0]])
        n_threads = _thread_count() if n_chunks > 1 and work > _SAMPLE_PARALLEL_WORK else 1
        batch = _batch_blocks(n_chunks, n_threads, per)
        n_tasks = -(-n_chunks // batch)
        n_thresh = np.uint64((1 << 32) % max(len(counted), 1))
        row_size = _SAMPLE_CHUNK * per

        if coefficients is not None:
            coefficients.extend([None] * n_tasks)
        nothing = np.zeros(0, dtype=np.int64)

        retry = {}

        def retry_states(attempt):
            """The choosing states of this call's blocks for the attempt-th redraw, made once per call."""
            with self._scratch_lock:
                if attempt not in retry:
                    stream = self._retry_streams.get(attempt)
                    if stream is None:
                        stream = self._retry_streams[attempt] = _BlockStream(_fault_count_seed(self._seed, attempt))
                    retry[attempt] = np.ascontiguousarray(stream.states(first_block, 2 * n_chunks)[0::2])
                return retry[attempt]

        def choose(name, c_lo, c_hi, states, mark, epoch, out):
            """Runs one branch on blocks c_lo .. c_hi - 1. Returns the block it gave up on, or -1."""
            limit = plan.limits[name]
            if name == "groups":
                win_lo, ptr, pmf, mode, table = plan.data(name)
                return _select_by_groups(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, groups.n, groups.start,
                                         groups.cum_n, members, win_lo, ptr, pmf, mode, table, always, mark, epoch,
                                         out)
            if name == "poisson":
                bin_ptr, bin_pmax, bin_log_keep, bin_prob, bin_member = plan.data(name)
                return _select_by_poisson(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, bin_ptr, bin_pmax,
                                          bin_log_keep, bin_prob, bin_member, always, limit, out)
            accept, alias = plan.data(name)
            return _select_by_rejection(c_lo, c_hi, shots, _SAMPLE_CHUNK, states, k, accept, alias, n_thresh,
                                        counted, always, limit, mark, epoch, out)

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
            c = c_lo
            while c < c_hi:
                failed = choose(plan.order[0], c, c_hi, states, mark, epoch, chosen[(c - c_lo) * row_size:])
                if failed < 0:
                    break
                attempt = 0
                while True:
                    attempt += 1
                    if attempt > _MAX_ATTEMPTS:
                        raise RuntimeError(f"a block of shots with {k} mechanisms firing was not drawn in "
                                           f"{_MAX_ATTEMPTS} attempts")
                    name = plan.order[min(attempt, len(plan.order) - 1)]
                    if choose(name, failed, failed + 1, retry_states(attempt), mark, epoch,
                              chosen[(failed - c_lo) * row_size:]) < 0:
                        break
                c = failed + 1
            if det is not None:
                offsets = np.arange(last - first + 1, dtype=np.int64) * per
                coef_ptr = coef_out = nothing
                if coefficients is not None:
                    coef_ptr = np.zeros(len(chosen) + 1, dtype=np.int64)
                    np.cumsum(self._num_coefficients[chosen], out=coef_ptr[1:])
                    coef_out = coefficients[i] = np.empty(int(coef_ptr[-1]), dtype=np.int64)
                _fire_listed(c_lo, c_hi, det, obs, _SAMPLE_CHUNK, fire_states, offsets, chosen, block_of, pack, d,
                             thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, coef_ptr, coef_out)

        _run_tasks(task, n_tasks, n_threads)


# ---------------------------------------------------------------------------
# The stratified estimator


@dataclass
class FaultCountEstimate:
    """
    A logical error rate estimated stratum by stratum of the fault count K.

    Entry k - kmin of each array belongs to the shots with K = k, for
    k = kmin .. kmax.

    Without post-selection the estimate is sum_k P(K = k) f_k. With
    post-selection a discarded shot is neither a failure nor a kept shot,
    and the estimate is the failure rate among the kept shots, a ratio of
    two stratified sums (see `estimate_from_counts`). Every field below
    reads the same in both cases when no shot was discarded.

    Attributes:
        kmin (int): Smallest fault count of the window.
        probabilities (np.ndarray): P(K = k), exact.
        shots (np.ndarray): Shots drawn with K = k, discarded ones
            included. 0 for a stratum that was not sampled: one with
            P(K = k) = 0, or one the caller gave 0 shots. 1 for the exact
            K = 0 stratum.
        failures (np.ndarray): How many of the kept shots failed.
        rates (np.ndarray): f_k = failures / kept shots, and 0 where no
            shot was kept.
        rate_errors (np.ndarray): Binomial standard error of f_k,
            sqrt(f_k (1 - f_k) / kept). It is 0 for a stratum without
            failures, for one where every kept shot failed, and for the
            exact K = 0 stratum (see `stratified_logical_error_rate`).
        estimate (float): sum_k P(K = k) f_k over the sampled strata, or
            with discards the rate among kept shots of
            `estimate_from_counts`.
        standard_error (float): Standard error of `estimate`,
            sqrt(sum_k (P(K = k) * rate_errors[k])**2) without discards.
        tail (float): P(K > kmax), exact.
        below (float): P(K < kmin), exact. 0 when kmin is 0.
        unsampled (float): Total P(K = k) of the strata in the window that
            have P(K = k) > 0 and got no shots.
        zero_failure_bound (float): What the sampled strata without a
            failure can still hide. Such a stratum has rate_errors 0, so
            `standard_error` says nothing about it. With n shots and no
            failure, the failure rate is below 3 / n at 95% confidence
            (the rule of three). This field is the sum of
            P(K = k) * min(1, 3 / n_k) over those strata, divided by
            `kept_probability`. The exact K = 0 stratum is not in it.
        discards (np.ndarray or None): Shots of each stratum that
            post-selection discarded. All zero without post-selection.
        kept_probability (float): The estimated probability that a shot
            is kept, 1 - sum_k P(K = k) * discards_k / shots_k, in which
            strata that were not sampled count as kept. 1.0 without
            discards.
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
    zero_failure_bound: float
    discards: np.ndarray | None = None
    kept_probability: float = 1.0

    @property
    def upper_bound(self) -> float:
        """
        `estimate + (tail + below + unsampled) / kept_probability + zero_failure_bound`.

        The strata that were not sampled fail at a rate between 0 and 1,
        and a sampled stratum without failures fails at a rate below 3 / n
        at 95% confidence. So the true rate lies between `estimate` and
        this, up to the sampling error `standard_error` of the strata that
        did show failures. Without discards `kept_probability` is 1 and
        this is `estimate + tail + below + unsampled + zero_failure_bound`.
        When `kept_probability` is 0 (every shot discarded) nothing bounds
        the rate, and this is 1.0.
        """
        if self.kept_probability <= 0.0:
            return 1.0
        if self.kept_probability == 1.0:
            return self.estimate + self.tail + self.below + self.unsampled + self.zero_failure_bound
        outside = (self.tail + self.below + self.unsampled) / self.kept_probability
        return self.estimate + outside + self.zero_failure_bound


def estimate_from_counts(probabilities, shots, failures, discards=None, *, kmin: int = 0, below: float = 0.0,
                         tail: float = 0.0, exact_zero: bool = False) -> FaultCountEstimate:
    """
    Combines per-stratum counts into a stratified estimate of the logical error rate.

    This is the arithmetic of `stratified_logical_error_rate`, for callers
    that draw and decode the shots themselves, in batches or in several
    processes, and add up the counts (shepherd's fault-count collection
    does). Entry i of each array belongs to the stratum K = kmin + i.

    Without discards (None or all zero) the estimate is
    sum_k P(K = k) f_k with f_k = failures_k / shots_k, and its standard
    error is sqrt(sum_k (P(K = k) * se_k)**2) with
    se_k = sqrt(f_k (1 - f_k) / shots_k).

    With discards, a discarded shot is neither a failure nor a kept shot,
    and the estimate is the failure rate among kept shots,

        R = A / D,  A = sum_k P(K = k) * failures_k / shots_k,
                    D = 1 - sum_k P(K = k) * discards_k / shots_k,

    the sums running over the sampled strata. A is the stratified
    estimate of P(fail and kept) and D that of P(kept). Strata that were
    not sampled, inside or outside the window, count in D as kept and
    without failure, as they count as without failure in the estimate
    without discards, so the two forms agree when nothing is discarded.
    The standard error is the delta-method one of the ratio,
    sqrt(sum_k P(K = k)**2 * v_k) / D, with v_k the variance of the mean
    of x = [fail and kept] - R [kept] over the n_k shots of stratum k:
    v_k = (a_k (1 - 2 R) + R**2 b_k - (a_k - R b_k)**2) / n_k, where
    a_k = failures_k / n_k and b_k = kept_k / n_k. Without discards
    v_k is f_k (1 - f_k) / n_k, the binomial variance above.

    Args:
        probabilities (array): P(K = k) for each stratum of the window.
        shots (array of ints): Shots drawn per stratum, discarded ones
            included. 0 for a stratum that was not sampled.
        failures (array of ints): Kept shots that failed, per stratum.
        discards (array of ints, optional): Shots discarded per stratum.
            None for no post-selection.
        kmin (int): Fault count of the first entry. Defaults to 0.
        below (float): P(K < kmin). Defaults to 0.
        tail (float): P(K > kmax). Defaults to 0.
        exact_zero (bool): Whether the first stratum is K = 0 with one
            exact shot (a model without always-on mechanisms), so that it
            is left out of `zero_failure_bound`. Defaults to False.

    Returns:
        FaultCountEstimate: The estimate and its per-stratum statistics.

    Raises:
        ValueError: If the arrays have different lengths, a count is
            negative, or a stratum has more failures and discards than
            shots.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    n_shots = np.asarray(shots, dtype=np.int64)
    failures = np.asarray(failures, dtype=np.int64)
    n_discards = np.zeros_like(n_shots) if discards is None else np.asarray(discards, dtype=np.int64)
    n_strata = probabilities.shape[0]
    if probabilities.ndim != 1 or any(a.shape != (n_strata,) for a in (n_shots, failures, n_discards)):
        raise ValueError("probabilities, shots, failures and discards must be one-dimensional and of one length")
    if n_strata and (min(n_shots.min(), failures.min(), n_discards.min()) < 0):
        raise ValueError("counts must be non-negative")
    if np.any(failures + n_discards > n_shots):
        raise ValueError("a stratum has more failures and discards than shots")
    sampled = n_shots > 0
    kept = n_shots - n_discards
    rates = np.zeros(n_strata, dtype=np.float64)
    has_kept = kept > 0
    rates[has_kept] = failures[has_kept] / kept[has_kept]
    rate_errors = np.zeros(n_strata, dtype=np.float64)
    rate_errors[has_kept] = np.sqrt(rates[has_kept] * (1.0 - rates[has_kept]) / kept[has_kept])
    unsampled = math.fsum(probabilities[~sampled].tolist())
    # Sampled strata without a failure, apart from the K = 0 stratum when one shot gives it exactly.
    clean = sampled & (failures == 0)
    if exact_zero and kmin == 0 and n_strata:
        clean[0] = False
    zero_failure_mass = math.fsum((probabilities[clean] * np.minimum(1.0, 3.0 / n_shots[clean])).tolist())
    if not n_discards.any():
        estimate = math.fsum((probabilities * rates).tolist())
        standard_error = math.sqrt(math.fsum(((probabilities * rate_errors) ** 2).tolist()))
        return FaultCountEstimate(kmin, probabilities, n_shots, failures, rates, rate_errors, estimate,
                                  standard_error, float(tail), float(below), unsampled, zero_failure_mass,
                                  n_discards, 1.0)
    p, n = probabilities[sampled], n_shots[sampled]
    a = failures[sampled] / n
    b = kept[sampled] / n
    kept_probability = 1.0 - math.fsum((p * (1.0 - b)).tolist())
    if kept_probability <= 0.0:
        nan = math.nan
        return FaultCountEstimate(kmin, probabilities, n_shots, failures, rates, rate_errors, nan, nan,
                                  float(tail), float(below), unsampled, nan, n_discards, 0.0)
    estimate = math.fsum((p * a).tolist()) / kept_probability
    r = estimate
    v = np.maximum(a * (1.0 - 2.0 * r) + r * r * b - (a - r * b) ** 2, 0.0) / n
    standard_error = math.sqrt(math.fsum((p * p * v).tolist())) / kept_probability
    return FaultCountEstimate(kmin, probabilities, n_shots, failures, rates, rate_errors, estimate, standard_error,
                              float(tail), float(below), unsampled, zero_failure_mass / kept_probability,
                              n_discards, kept_probability)


def stratified_logical_error_rate(model, decode, kmax: int, shots: int | Sequence[int],
                                  seed: int | Sequence[int] | np.random.SeedSequence | None = None,
                                  batch_size: int | None = None, kmin: int = 0, dtype=None) -> FaultCountEstimate:
    """
    Estimates a decoder's logical error rate as sum_k P(K = k) f_k over the fault counts kmin <= k <= kmax.

    K is the number of counted mechanisms that fire in a shot (see
    `CompiledDemSampler.sample_with_fault_count` for what is counted). For
    each k in the window with P(K = k) > 0 the function draws shots with
    exactly k firings, decodes them, and takes f_k as the fraction that
    failed. A shot fails when any predicted observable differs from the
    sampled one mod q. The strata outside the window are not sampled: they
    add between 0 and P(K < kmin) + P(K > kmax) to the true rate, which the
    result reports as `below` and `tail`. A sampled stratum without a
    failure has standard error 0, so the result also gives
    `zero_failure_bound`, the rule-of-three bound P(K = k) * 3 / n_k summed
    over those strata, and `upper_bound` includes it. For a large circuit, whose K is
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
        decode (callable): Takes the detector values, an array of shape
            (shots, num_detectors) in the sampler's dtype (int64 unless
            `dtype` or the compiled sampler says otherwise), and returns the predicted
            observable values with shape (shots, num_observables), as
            integers mod q (any representatives). shepherd's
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
        dtype (optional): Integer dtype of the rows drawn and handed to
            `decode`, for a `model` that is a DetectorErrorModel: anything
            `DetectorErrorModel.compile_sampler` takes, "auto" included.
            Defaults to np.int64. Every dtype gives the same counts. Not
            allowed with a compiled sampler, which has its own.

    Returns:
        FaultCountEstimate: Per-stratum counts and rates, the estimate with
            its standard error, and the exact P(K < kmin) and P(K > kmax).

    Raises:
        TypeError: If kmin, kmax, a shot count or batch_size is not an integer.
        ValueError: If kmin, kmax or a shot count is negative, kmin is
            above kmax, batch_size is not positive, `shots` is a sequence
            whose length is not kmax - kmin + 1, a seed or a dtype is given
            with a compiled sampler, dtype is not an integer dtype that
            holds q - 1, `decode` returns an array of the wrong shape,
            or a stratum cannot be drawn (see
            `CompiledDemSampler.sample_with_fault_count`).
    """
    kmin, kmax = _window((), kmin, kmax)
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
        sampler = model.compile_sampler(seed, np.int64 if dtype is None else dtype)
    elif seed is not None:
        raise ValueError("a compiled sampler has its own seed; pass seed only with a DetectorErrorModel")
    elif dtype is not None:
        raise ValueError("a compiled sampler has its own dtype; pass dtype only with a DetectorErrorModel")
    else:
        sampler = model
    draws = sampler._fault_count
    d = draws.dimension
    if batch_size is None:
        row_bytes = draws.dtype.itemsize * max(1, draws.num_detectors + draws.num_observables)
        batch_size = min(max(_ESTIMATE_BATCH_BYTES // row_bytes // _SAMPLE_CHUNK, 1), 256) * _SAMPLE_CHUNK
    batch_size = operator.index(batch_size)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, not {batch_size}")
    probabilities, below, tail = draws.distribution((kmin, kmax))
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
            # In int64, since an unsigned dtype would wrap the difference around.
            wrong = (predicted.astype(np.int64) - obs.astype(np.int64)) % d != 0
            failures[i] += int(np.count_nonzero(wrong.any(axis=1)))
            todo -= n
    exact_zero = kmin == 0 and len(draws.always) == 0
    return estimate_from_counts(probabilities, n_shots, failures, kmin=kmin, below=float(below), tail=float(tail),
                                exact_zero=exact_zero)
