"""The geometric gap skipping of sdim.wide: z-tests against the exact Bernoulli law, and the rounding margin of its tables."""

from decimal import Context, Decimal
import math
from random import Random

import numpy as np
import pytest

from sdim import wide

# Two-sided z bound for a false-alarm rate of about 1e-6 per check.
_Z = 4.9


def _z(count, n, p):
    return (count - n * p) / math.sqrt(n * p * (1 - p))


def _gap_tail_zs(shots_of_hits, n, p):
    """z values of the gap lengths against the geometric law, for P(gap >= k) at k = 1, 1/(2p) and 1/p.

    A gap runs from the site after a hit (or site 0) to the next hit. Only gaps that start at
    least m = n // 4 sites before the end of the shot are used, and only their lengths below m:
    such a gap always has room to reach m, so the end of the shot cuts none of them short, and
    by the memoryless property P(gap >= k | gap < m) = ((1-p)**k - (1-p)**m) / (1 - (1-p)**m).
    Gaps that start later can only be short, and counting them biases the tail low.
    """
    m = n // 4
    gaps = []
    for hits in shots_of_hits:
        start = 0
        for i in hits:
            if start <= n - m:
                gaps.append(i - start)
            start = i + 1
    g = np.array(gaps)
    short = g[g < m]
    zs = []
    for k in (1, round(0.5 / p), round(1 / p)):
        if k < m:
            tail = ((1 - p) ** k - (1 - p) ** m) / (1 - (1 - p) ** m)
            zs.append(_z((short >= k).sum(), len(short), tail))
    return zs


def test_gap_tail_statistic_is_unbiased_on_exact_bernoulli_shots():
    """The tail check itself, on independent Bernoulli(p) sites: gaps cut off by the end of a shot
    would give z near -9 here."""
    p, n, shots = 0.001, 5000, 6000
    rng = np.random.default_rng(20261217)
    rows = (np.flatnonzero(rng.random(n) < p) for _ in range(shots))
    for z in _gap_tail_zs(rows, n, p):
        assert abs(z) < _Z


@pytest.mark.parametrize("p,n,shots", [(0.001, 5000, 2000), (2.0 ** -10, 300, 30000), (1 / 64, 20000, 100),
                                       (1e-5, 2_000_000, 50), (3e-3, 1023 * 1024 + 5, 2)])
def test_gap_skipping_hits_each_site_with_probability_p(p, n, shots):
    num, den = p.as_integer_ratio()
    table = wide._gap_table(n, num, den)
    assert table
    rng = Random(20261217)
    counts = np.zeros(n, dtype=np.int64)
    shots_of_hits = []
    for _ in range(shots):
        hits = list(wide._hits(rng, n, num, den, table))
        assert hits == sorted(set(hits)) and all(0 <= i < n for i in hits)
        counts[hits] += 1
        shots_of_hits.append(hits)
    assert abs(_z(counts.sum(), n * shots, p)) < _Z
    for part in np.array_split(counts, 4):
        assert abs(_z(part.sum(), len(part) * shots, p)) < _Z
    for z in _gap_tail_zs(shots_of_hits, n, p):
        assert abs(z) < _Z


_S = 1 << 128

# Probabilities whose tables were measured against the Decimal reference below, including two with
# p * 2**128 just under 2, where the rounding error per site comes closest to the bound.
_TABLE_PROBABILITIES = [(1, 2 ** 10), (1, 2 ** 20), (3, 2 ** 12), (1, 2 ** 7), (1, 2 ** 30), (1, 2 ** 126),
                        (1, 2 ** 127), (1, 2 ** 128), (3, 2 ** 129), ((1 << 52) + 12345, 2 ** 62), (1, 2 ** 200),
                        ((1 << 21) - 1, 2 ** 148), ((1 << 40) - 1, 2 ** 167)]


@pytest.mark.parametrize("num,den", _TABLE_PROBABILITIES)
def test_gap_table_rounding_stays_below_two_units_per_site(num, den):
    # _hits treats a bucket as unambiguous when the table's lower bound plus 2 * gap is at most
    # the bucket's start, so every entry must be within 2 units of 2**-128 per site of the
    # exact CDF 1 - (1 - p)**k, and never above it.
    context = Context(prec=90)
    n = 3 * 1024 ** 2
    table = wide._gap_table(n, num, den)
    assert len(table) == 3
    keep = context.subtract(1, context.divide(num, den))
    exact = {}
    for r, row in enumerate(reversed(table)):
        unit = 1024 ** r
        step = context.power(keep, unit)
        survival = Decimal(1)
        for j, lower in enumerate(row, 1):
            survival = context.multiply(survival, step)
            error = context.subtract(context.multiply(context.subtract(1, survival), _S), lower)
            assert error > -1e-30
            assert error < 2 * j * unit
            exact[j * unit] = (survival, lower)
    # The digit-wise combination that _hits uses for gaps with several base-1024 digits.
    for gap in (1025, 1024 + 1000, 2 * 1024 + 1023, 1023 * 1024 + 1023, 2 * 1024 ** 2 + 1023 * 1024 + 1023):
        cdf, rest = 0, gap
        digits = []
        for _ in table:
            digits.append(rest % 1024)
            rest //= 1024
        for row, digit in zip(table, reversed(digits)):
            if digit:
                cdf += (_S - cdf) * row[digit - 1] >> 128
        error = context.subtract(context.multiply(context.subtract(1, context.power(keep, gap)), _S), cdf)
        assert -1e-30 < error < 2 * gap
