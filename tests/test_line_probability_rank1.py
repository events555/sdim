"""
A rank-1 mechanism is its own only line, so `to_lines` keeps its probability p exactly, on every
platform. The formula of higher ranks, 1 - (1 - p) ** (q ** (1 - k)), evaluated with expm1 and
log1p, gives p back only up to the last bit, and differently with different math libraries.
"""

import math

import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism, line_probability

# 0.43276706790505337 does not survive -expm1(log1p(-p)) with glibc; the others are the values
# of the circuit-level noise of the benchmarks and the edges of [0, 1].
PROBABILITIES = [0.43276706790505337, 0.22876222127045265, 0.2, 0.001, 0.003, 1e-12, 0.5, 0.999, 0.0, 1.0]
QS = [2, 3, 65537, 1000003, 2147483629, 1099511627791]   # the last is about 2**40, beyond the array path


def _round_trip_changes_some():
    return any(-math.expm1(math.log1p(-p)) != p for p in PROBABILITIES if p < 1)


@pytest.mark.parametrize("q", QS)
def test_rank_1_line_probability_is_p(q):
    for p in PROBABILITIES:
        assert line_probability(p, q, 1) == p
        assert type(line_probability(p, q, 1)) is float


@pytest.mark.parametrize("q", QS)
def test_to_lines_keeps_the_probability_of_a_rank_1_mechanism(q):
    for p in PROBABILITIES:
        dem = DetectorErrorModel(q, 2, 0, [ErrorMechanism(p, [{0: 1, 1: q - 1}], "a")])
        lines = dem.to_lines(max_lines_per_mechanism=10).mechanisms
        if p == 0.0:
            assert all(line.probability == 0.0 for line in lines)
            continue
        assert [line.probability for line in lines] == [p], (q, p)


def test_some_probability_does_not_survive_the_round_trip_here():
    """Without such a value the tests above would not tell the exact rule from the formula."""
    if not _round_trip_changes_some():
        pytest.skip("this platform's expm1 and log1p give every listed p back")


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_higher_ranks_keep_the_formula(q):
    """Ranks 2 and up are within 2 ulp of the C library's -expm1(q ** (1 - k) * log1p(-p)).

    Until b1459c8 this asserted equality with that formula. Since then each step (log1p, the weight
    1/q**(k-1) and 1 - exp) is correctly rounded by `sdim._class_math`, the same on every platform, and
    glibc's log1p and expm1 are not correctly rounded: on Linux about 8% of inputs change by 1 or 2 ulp,
    and 0.43276706790505337 does at k = 2 for each q here. Equality with a C library would only hold where
    it rounds correctly, so this keeps the 2 ulp distance. Equality with the correctly rounded steps and
    the error against the exact value are tested with mpmath in tests/test_audit_restored.py.
    """
    for p in (0.43276706790505337, 0.01, 0.3):
        for k in (2, 3):
            formula = -math.expm1(float(q) ** (1 - k) * math.log1p(-p))
            assert abs(line_probability(p, q, k) - formula) <= 2 * math.ulp(formula)
