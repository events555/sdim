"""The fitted exponent that the linear-time tests use catches a quadratic step."""

from __future__ import annotations

import pytest

from ._timing import cpu_clock, growth_exponent

SIZES = (500, 1000, 2000, 4000)


def test_the_fit_reads_the_order_of_known_times():
    linear, _ = growth_exponent(lambda n: 2e-6 * n, SIZES, 1.35)
    quadratic, _ = growth_exponent(lambda n: 2e-9 * n * n, SIZES, 1.35)
    assert linear == pytest.approx(1.0) and quadratic == pytest.approx(2.0)
    # A quadratic step of the same cost as the linear work at the second size, which makes the
    # time grow 5.1 times over the first factor of four.
    planted, _ = growth_exponent(lambda n: 2e-6 * n + 2e-9 * n * n, SIZES, 1.35)
    assert planted > 1.35


def test_a_planted_quadratic_step_fails_on_real_work():
    def work(n, quadratic):
        t = cpu_clock()
        for _ in range(200 * n):
            pass
        if quadratic:
            for _ in range(n * n // 10):
                pass
        return cpu_clock() - t

    linear, best = growth_exponent(lambda n: work(n, False), SIZES, 1.35)
    assert linear < 1.35, best
    planted, best = growth_exponent(lambda n: work(n, True), SIZES, 1.35)
    assert planted > 1.35, best


def test_the_fit_needs_four_sizes():
    with pytest.raises(ValueError):
        growth_exponent(lambda n: n, (1, 2, 4), 1.35)
