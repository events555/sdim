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


@pytest.mark.parametrize("p,n,shots", [(0.001, 5000, 2000), (2.0 ** -10, 300, 30000), (1 / 64, 20000, 100),
                                       (1e-5, 2_000_000, 50), (3e-3, 1023 * 1024 + 5, 2)])
def test_gap_skipping_hits_each_site_with_probability_p(p, n, shots):
    num, den = p.as_integer_ratio()
    table = wide._gap_table(n, num, den)
    assert table
    rng = Random(20261217)
    counts = np.zeros(n, dtype=np.int64)
    gaps = []
    for _ in range(shots):
        previous = -1
        for i in wide._hits(rng, n, num, den, table):
            assert previous < i < n
            counts[i] += 1
            gaps.append(i - previous - 1)
            previous = i
    assert abs(_z(counts.sum(), n * shots, p)) < _Z
    for part in np.array_split(counts, 4):
        assert abs(_z(part.sum(), len(part) * shots, p)) < _Z
    # A gap that does not reach the end is geometric: P(gap >= g | hit) = (1 - p)**g.
    g = np.array(gaps)
    for k in (1, round(0.5 / p), round(1 / p)):
        if k < n // 4:
            short = g[g < n // 4]
            # Conditioned on gap < n / 4, P(gap >= k) = ((1-p)**k - (1-p)**(n/4)) / (1 - (1-p)**(n/4)).
            m = n // 4
            tail = ((1 - p) ** k - (1 - p) ** m) / (1 - (1 - p) ** m)
            assert abs(_z((short >= k).sum(), len(short), tail)) < _Z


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
