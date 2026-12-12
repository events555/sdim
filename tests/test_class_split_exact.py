"""
The split of a channel of class keys gives the same bits on every platform.

`sdim.dem._class_split` takes the logarithms of the Fourier transform of a channel, and the final
exponentials, correctly rounded, preserving the binary64 inputs. The C library's log1p, log and expm1 are
not correctly rounded, and they differ between platforms and between processor features (glibc's FMA
and non-FMA code, on one machine). The sums of the transform magnify a difference of one unit in the
last place of one logarithm to tens or thousands of units in a rate, and a rate within rounding of the
tolerance could be kept on one platform and dropped on another.

So the pinned values below are floats written down from computations with 100 or more digits (the
mpmath library at 1200 digits, not the code under test), and every test compares bit for bit. They
run on every platform, and passing everywhere is the cross-platform check.
"""

import decimal
import math
from fractions import Fraction

import pytest

import sdim.dem as dem
from sdim import _class_math
from sdim.pauli_channel import STAR

X, Z, XZ = (STAR, 0), (0, STAR), (STAR, STAR)
Q_VALUES = [2, 3, 5, 7, 65537, 2147483629]


def _table(rates, q, width):
    """
    The class table of independent subgroup mechanisms with rates {mask: pi_T}, exactly.

    F(U) is the product of 1 - pi_T over the T that meet U, and the class probabilities follow by
    inverting F(U) = sum_S p_S c**|S & U| (c = -1/(q - 1)) one coordinate at a time, in fractions,
    then each rounds to a float. Bit j of a mask is coordinate j of (x1, z1, x2, z2).
    """
    full = (1 << width) - 1
    c = Fraction(-1, q - 1)
    a = []
    for u in range(full + 1):
        value = Fraction(1)
        for t, pi in rates.items():
            if t & u:
                value *= 1 - Fraction(pi)
        a.append(value)
    for j in range(width):
        bit = 1 << j
        for s in range(full + 1):
            if not s & bit:
                x, y = a[s], a[s | bit]
                a[s], a[s | bit] = (c * x - y) / (c - 1), (y - x) / (c - 1)
    return {tuple(STAR if s >> j & 1 else 0 for j in range(width)): float(a[s]) for s in range(1, full + 1) if a[s]}


def _class_split(table, q, width):
    return dem._class_split(table, q, width // 2, "N1" if width == 2 else "N2")


def _split(table, q, width):
    """The split of a table as [(mask, pi_T as a hex float)], so that a failure shows every bit."""
    return [(t, pi.hex()) for t, pi in _class_split(table, q, width)]


def _oracle(table, q, width, digits=150):
    """
    The result of `_class_split`, with every logarithm and exponential from `digits`-digit decimal
    arithmetic: (rates, kept), with the float rate of every subgroup and the kept [(mask, pi_T)],
    or None if the channel is refused. Written separately from the code under test.
    """
    context = decimal.Context(prec=digits, rounding=decimal.ROUND_HALF_EVEN, Emin=decimal.MIN_EMIN,
                              Emax=decimal.MAX_EMAX)
    full = (1 << width) - 1
    c = Fraction(-1, q - 1)
    log_f = {0: 0.0}
    for u in range(1, full + 1):
        x = Fraction(0)
        for key, p in table.items():
            overlap = sum(1 for j in range(width) if key[j] == STAR and u >> j & 1)
            x += Fraction(p) * (c ** overlap - 1)
        if x <= -1:
            return None
        arg = (context.add(1, decimal.Decimal.from_float(float(x))) if x > Fraction(-1, 2)
               else decimal.Decimal.from_float(float(1 + x)))
        log_f[u] = float(context.ln(arg))
    tolerance = dem.CLASS_SPLIT_TOLERANCE * max(-value for value in log_f.values())
    rates = {}
    for t in range(1, full + 1):
        rates[t] = math.fsum((-1) ** (bin(t).count("1") - bin(v).count("1")) * log_f[full ^ v]
                             for v in range(t + 1) if v & t == v)
    if min(rates.values()) < -tolerance:
        return None
    return rates, [(t, float(context.subtract(1, context.exp(decimal.Decimal(-rate)))))
                   for t, rate in rates.items() if rate > tolerance]


def _split_and_rates(table, q, width, monkeypatch):
    """The split, and the rate of every subgroup in order of mask, as `_class_split` computes it with math.fsum."""
    rates = []
    real = math.fsum

    def spy(values):
        rates.append(real(values))
        return rates[-1]

    with monkeypatch.context() as patch:
        patch.setattr(math, "fsum", spy)
        result = _class_split(table, q, width)
    return result, rates


class _Lcg:
    """The 64-bit linear congruential generator of Knuth's MMIX: the same draws on every platform."""

    def __init__(self, seed):
        self.state = seed

    def below(self, n):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        return (self.state >> 33) % n


def _random_channel(lcg):
    """A pseudo-random N1 or N2 table: independent subgroup mechanisms of rates from 1e-7 to 0.1, at a q of Q_VALUES."""
    width = 2 + 2 * lcg.below(2)
    q = Q_VALUES[lcg.below(len(Q_VALUES))]
    masks = [mask for mask in range(1, 1 << width) if lcg.below(3)] or [1]
    rates = {mask: Fraction(1 + lcg.below(999), 1000) / 10 ** (1 + lcg.below(4)) for mask in masks}
    return _table(rates, q, width), q, width


# The split of the table of (X*, Z*, X*Z*) with these probabilities at dimension q, from mpmath at 1200 digits:
# (q, p(X*), p(Z*), p(X*Z*), [(mask, pi_T)]). Round the original arguments to binary64 first.
N1_PINS = [
    (3, 0.05, 0.05, 0.05, [
        (1, "0x1.6969696969691p-5"),
        (2, "0x1.6969696969691p-5"),
        (3, "0x1.c5b5f4f8e9287p-4"),
    ]),
    (3, 0.05, 0.2, 0.03, [
        (1, "0x1.484e2afe0bb9ap-4"),
        (2, "0x1.42e8ba2e8ba2fp-2"),
        (3, "0x1.62df949612c7cp-5"),
    ]),
    (3, 0.2, 0.05, 0.03, [
        (1, "0x1.42e8ba2e8ba2fp-2"),
        (2, "0x1.484e2afe0bb9ap-4"),
        (3, "0x1.62df949612c7cp-5"),
    ]),
    (5, 0.03, 0.2, 0.05, [
        (1, "0x1.04a7904a7904ep-5"),
        (2, "0x1.0aaaaaaaaaaabp-2"),
        (3, "0x1.2073615a240e6p-4"),
    ]),
    (5, 0.2, 0.03, 0.05, [
        (1, "0x1.0aaaaaaaaaaabp-2"),
        (2, "0x1.04a7904a7904ep-5"),
        (3, "0x1.2073615a240e6p-4"),
    ]),
    (2, 0.005, 0.01, 0.001, [
        (1, "0x1.0c0a7868b4171p-7"),
        (2, "0x1.2a7e720212a7fp-6"),
        (3, "0x1.f8d473954d227p-9"),
    ]),
    (2, 0.01, 0.005, 0.001, [
        (1, "0x1.2a7e720212a7fp-6"),
        (2, "0x1.0c0a7868b4171p-7"),
        (3, "0x1.f8d473954d227p-9"),
    ]),
    (7, 0.001, 0.05, 0.005, [
        (1, "0x1.b3bd50593d605p-13"),
        (2, "0x1.d936f83cba315p-5"),
        (3, "0x1.bd3a4729da2d2p-8"),
    ]),
    (7, 0.001, 0.1, 0.001, [
        (1, "0x1.20e7a3c858d6ep-10"),
        (2, "0x1.de2f9d0289981p-4"),
        (3, "0x1.431edf6c4bb15p-10"),
    ]),
    (65537, 0.001, 0.005, 0.03, [
        (1, "0x1.0f882111abc62p-10"),
        (2, "0x1.52232dec84c58p-8"),
        (3, "0x1.eb733774aed4dp-6"),
    ]),
    (65537, 0.001, 0.005, 0.05, [
        (1, "0x1.1531a3050e5bdp-10"),
        (2, "0x1.593e1dd4ab8cdp-8"),
        (3, "0x1.9991b3b9f55d3p-5"),
    ]),
    (2147483629, 0.001, 0.001, 0.1, [
        (1, "0x1.239857f724c0ep-10"),
        (2, "0x1.239857f724c0ep-10"),
        (3, "0x1.99986eb2fa2f5p-4"),
    ]),
    (2147483629, 0.001, 0.001, 0.03, [
        (1, "0x1.0e87caec40dc6p-10"),
        (2, "0x1.0e87caec40dc6p-10"),
        (3, "0x1.eb80c9833a4f0p-6"),
    ]),
]

# The same for the N2 channel of independent subgroup mechanisms with these rates, as the table
# `_table` makes of it: (q, {mask: pi_T}, [(mask, kept pi_T)]).
N2_PINS = [
    (2, {6: "0.05", 13: "0.005", 14: "0.02", 15: "0.001"}, [
        (6, "0x1.999999999999ap-5"),
        (13, "0x1.47ae147ae146dp-8"),
        (14, "0x1.47ae147ae147bp-6"),
        (15, "0x1.0624dd2f1aa35p-10"),
    ]),
    (3, {1: "0.001", 3: "0.05", 12: "0.001", 15: "0.02"}, [
        (1, "0x1.0624dd2f1a9cdp-10"),
        (3, "0x1.999999999999cp-5"),
        (12, "0x1.0624dd2f1a9cdp-10"),
        (15, "0x1.47ae147ae147ap-6"),
    ]),
    (3, {3: "0.005", 5: "0.001", 6: "0.05", 7: "0.001", 8: "0.05", 11: "0.01", 13: "0.002"}, [
        (3, "0x1.47ae147ae148dp-8"),
        (5, "0x1.0624dd2f1aa0dp-10"),
        (6, "0x1.999999999999ap-5"),
        (7, "0x1.0624dd2f1a98dp-10"),
        (8, "0x1.999999999999ap-5"),
        (11, "0x1.47ae147ae1470p-7"),
        (13, "0x1.0624dd2f1a9f7p-9"),
    ]),
    (5, {4: "0.001", 9: "0.001", 13: "0.02", 14: "0.05"}, [
        (4, "0x1.0624dd2f1aa4dp-10"),
        (9, "0x1.0624dd2f1aa4dp-10"),
        (13, "0x1.47ae147ae1473p-6"),
        (14, "0x1.9999999999998p-5"),
    ]),
    (7, {3: "0.001", 7: "0.05", 10: "0.01", 13: "0.002"}, [
        (3, "0x1.0624dd2f1a9cdp-10"),
        (7, "0x1.999999999999ap-5"),
        (10, "0x1.47ae147ae1474p-7"),
        (13, "0x1.0624dd2f1a9e7p-9"),
    ]),
    (7, {3: "0.002", 6: "0.005", 9: "0.05", 10: "0.005"}, [
        (3, "0x1.0624dd2f1aa17p-9"),
        (6, "0x1.47ae147ae1485p-8"),
        (9, "0x1.999999999999ap-5"),
        (10, "0x1.47ae147ae1485p-8"),
    ]),
    (65537, {2: "0.05", 5: "0.001", 9: "0.05", 13: "0.005"}, [
        (2, "0x1.999999999999ap-5"),
        (5, "0x1.0624dd2f1a9cdp-10"),
        (9, "0x1.9999999999999p-5"),
        (13, "0x1.47ae147ae1485p-8"),
    ]),
    (2147483629, {2: "0.05", 4: "0.005", 7: "0.02", 9: "0.001"}, [
        (2, "0x1.9999999999998p-5"),
        (4, "0x1.47ae147ae147dp-8"),
        (7, "0x1.47ae147ae147bp-6"),
        (9, "0x1.0624dd2f1a9cdp-10"),
    ]),
]

# Individual binary64 calls including the smallest subnormal and near-midpoint cases.
LOG1P_PINS = [
    (-0.0, "-0x0.0p+0"),
    (-0.5, "-0x1.62e42fefa39efp-1"),
    (math.nextafter(-0.5, 0), "-0x1.62e42fefa39eep-1"),
    (-1/3, "-0x1.9f323ecbf984bp-2"),
    (-0.05, "-0x1.a431d5bcc1938p-5"),
    (-1e-10, "-0x1.b7cdfd9dda4e3p-34"),
    (-2.0**-52, "-0x1.0000000000001p-52"),
    (-1e-300, "-0x1.56e1fc2f8f359p-997"),
    (-5e-324, "-0x0.0000000000001p-1022"),
]
LOG_PINS = [
    (0.5, "-0x1.62e42fefa39efp-1"),
    (math.nextafter(0.5, 0), "-0x1.62e42fefa39f0p-1"),
    (0.3, "-0x1.34378fcbda721p+0"),
    (2.0**-60, "-0x1.4cb5ecf0a9650p+5"),
    (2.0**-1022, "-0x1.6232bdd7abcd2p+9"),
    (5e-324, "-0x1.74385446d71c3p+9"),
]
EXP_PINS = [
    (5e-324, "0x0.0000000000001p-1022"),
    (1e-300, "0x1.56e1fc2f8f359p-997"),
    (2.0 ** -53, "0x1.0000000000000p-53"),
    (2.0 ** -44, "0x1.fffffffffff00p-45"),
    (1e-10, "0x1.b7cdfd9d1d693p-34"),
    (0.5, "0x1.92e9a0720d3ecp-2"),
    (1.0, "0x1.43a54e4e98864p-1"),
    (37.0, "0x1.fffffffffffffp-1"),
    (38.0, "0x1.0000000000000p+0"),
    (40.0, "0x1.0000000000000p+0"),
    (800.0, "0x1.0000000000000p+0"),
]


@pytest.mark.parametrize("q,px,pz,pxz,expected", N1_PINS, ids=[f"q{q}-{px}-{pz}-{pxz}" for q, px, pz, pxz, _ in N1_PINS])
def test_pinned_n1_tables(q, px, pz, pxz, expected):
    assert _split({X: px, Z: pz, XZ: pxz}, q, 2) == expected


@pytest.mark.parametrize("q,rates,expected", N2_PINS, ids=[f"q{q}-masks{'.'.join(map(str, r))}" for q, r, _ in N2_PINS])
def test_pinned_n2_channels(q, rates, expected):
    table = _table({mask: Fraction(rate) for mask, rate in rates.items()}, q, 4)
    assert _split(table, q, 4) == expected


@pytest.mark.parametrize("q,table,expected", [
    (3, {X: 0.6661556, Z: 0.00022226666666666666, XZ: 0.0004444},
     [(1, "0x1.fff2e48e8a71dp-1"), (2, "0x1.0624dd2f1ae8cp-10")]),
    (3, {X: 2 / 3}, [(1, "0x1.0000000000000p+0")]),
    (2147483629, {X: 5e-324, Z: 2.0**-1022}, [(2, "0x1.0000000200000p-1022")]),
])
def test_full_mixing_boundary_and_subnormal_tables(q, table, expected):
    assert _split(table, q, 2) == expected


@pytest.mark.parametrize("x,expected", LOG_PINS)
def test_log_is_the_nearest_float(x, expected):
    assert _class_math.log(x).hex() == expected


@pytest.mark.parametrize("x,expected", LOG1P_PINS)
def test_log1p_is_the_nearest_float(x, expected):
    assert _class_math.log1p(x).hex() == expected


@pytest.mark.parametrize("rate,expected", EXP_PINS, ids=[f"{rate:.3g}" for rate, _ in EXP_PINS])
def test_one_minus_exp_is_the_nearest_float(rate, expected):
    assert _class_math.one_minus_exp(rate).hex() == expected


def test_refusal_diagnostic_uses_individually_rounded_expm1():
    # At q=3 the inverse gives 4/9 * (G11 - G10 - G01), G = expm1(-sum).
    # A one-ulp error in one G changes more than a hundred ulps in this weight.
    weight = dem._implied_weight(3, {1: 0.005, 2: 0.26}, 0.0, 3, 2)
    assert weight.hex() == "0x1.0a14179ecb3abp-11"


@pytest.mark.parametrize("t,q,expected", [(6, 2147483629, "0x1.c5075632d42fcp-65"),
                                           (1, 2, "0x1.0d390f56f97fep-6")])
def test_implied_weight_inverts_four_coordinates_exactly(t, q, expected):
    # Direct tensor-product inverse of the rounded G(U), evaluated in fractions.
    rates = {1: .005, 6: .26, 5: .015, 12: .001, 11: .0005, 15: .25}
    assert dem._implied_weight(t, rates, 0.0, q, 4).hex() == expected


def test_pseudo_random_channels_follow_the_decimal_oracle_bit_for_bit(monkeypatch):
    """300 channels: every rate, and every kept pi_T, is the float of the 150-digit value."""
    lcg = _Lcg(20240607)
    widths = set()
    for _ in range(300):
        table, q, width = _random_channel(lcg)
        widths.add(width)
        rates, kept = _oracle(table, q, width)
        result, got_rates = _split_and_rates(table, q, width, monkeypatch)
        assert got_rates == [rates[t] for t in range(1, 1 << width)], (q, table)
        assert list(result) == kept, (q, table)
    assert widths == {2, 4}


@pytest.mark.parametrize("q", Q_VALUES)
def test_round_number_n1_tables_are_split_or_refused_as_the_oracle_says(q):
    values = [0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.2]
    refused = 0
    for px in values:
        for pz in values:
            for pxz in values:
                table = {X: px, Z: pz, XZ: pxz}
                expected = _oracle(table, q, 2)
                if expected is None:
                    refused += 1
                    with pytest.raises(ValueError, match="N1 pauli_probs"):
                        _class_split(table, q, 2)
                else:
                    assert list(_class_split(table, q, 2)) == expected[1], table
    assert 0 < refused < len(values) ** 3


@pytest.mark.parametrize("q", [3, 2147483629])
def test_a_rate_at_the_tolerance_is_kept_or_dropped_as_the_oracle_says(q):
    """
    X* and Z* fire with 0.1 and 0.05, and X*Z* with a rate that sweeps across the tolerance, 2**-44
    times the largest |log F(U)| (0.1567 here), so 8.9047e-15, in steps of 0.125 per cent. A step
    (1.1e-17) is smaller than one unit in the last place of the logarithms (1.4e-17 to 2.8e-17), so a
    logarithm that is off by one unit in the last place can put the rate on the wrong side of the
    tolerance, and then the subgroup is kept at one platform and dropped at another.
    """
    kept_at = []
    for step in range(-40, 41):
        pi = Fraction(89047, 10 ** 19) * (1 + Fraction(step, 800))
        table = _table({1: Fraction(1, 10), 2: Fraction(1, 20), 3: pi}, q, 2)
        _, kept = _oracle(table, q, 2)
        assert list(_class_split(table, q, 2)) == kept, (q, step)
        kept_at.append(any(t == 3 for t, _ in kept))
    assert not kept_at[0] and kept_at[-1], kept_at


def test_ordinary_channels_need_neither_libm_nor_decimal(monkeypatch):
    def refuse(*args):
        raise AssertionError("unexpected libm or decimal call")

    for name in ("log1p", "log", "expm1", "exp", "log2", "log10"):
        monkeypatch.setattr(math, name, refuse)
    monkeypatch.setattr(_class_math, "_decimal_round", refuse)
    q, px, pz, pxz, expected = N1_PINS[0]
    assert _split({X: px, Z: pz, XZ: pxz}, q, 2) == expected
    # The refusal words the weight that the other parts imply, from the same exponential.
    with pytest.raises(ValueError, match="already put 2.50e-03 there"):
        _class_split({X: 0.001, Z: 0.001, XZ: 0.005}, 3, 2)


def test_near_midpoints_refine_with_decimal(monkeypatch):
    real = _class_math._decimal_round
    calls = []

    def counting(op, x):
        calls.append(op)
        return real(op, x)

    monkeypatch.setattr(_class_math, "_decimal_round", counting)
    with decimal.localcontext(prec=5, rounding=decimal.ROUND_DOWN):
        assert _class_math.log1p(-2.0**-52).hex() == "-0x1.0000000000001p-52"
        assert _class_math.one_minus_exp(2.0**-53).hex() == "0x1.0000000000000p-53"
        assert calls == ["log1p", "one_minus_exp"]


def test_fallback_bits_also_with_the_pure_python_decimal(monkeypatch):
    import sys

    pure = pytest.importorskip("_pydecimal")
    monkeypatch.setitem(sys.modules, "decimal", pure)
    for op, pins in [("log", LOG_PINS), ("log1p", LOG1P_PINS), ("one_minus_exp", EXP_PINS)]:
        for x, expected in pins:
            if x != 0:
                assert _class_math._decimal_round(op, x).hex() == expected
