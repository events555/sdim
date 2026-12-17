"""
The merge of independent mechanisms is the double nearest to a + b - a * b, ties to even, with no
libm: `_merge_pair` and `merge_subgroup_probabilities` round an exact integer ratio, and the numba
kernels use `_merge_certified`, which gives that double or NaN (the caller then merges in Python).
The oracle below rounds an exact `Fraction` by comparing it with the neighbouring doubles, so it
does not share the integer division of the code under test. `line_probability` of rank 2 or more
is checked against `decimal` at a much higher precision.
"""

import decimal
import math
import random
import struct
from fractions import Fraction

import numpy as np
import pytest

from sdim import Circuit
from sdim import dem as dem_module
from sdim.dem import (
    DetectorErrorModel,
    ErrorMechanism,
    _merge_certified,
    _merge_line_groups,
    _merge_pair,
    depolarizing_subgroup_probability,
    line_probability,
    merge_subgroup_probabilities,
)

TINY = 2.0 ** -400


def _bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _nearest(x: Fraction) -> float:
    """The double nearest to x >= 0, ties to even, from comparisons of exact fractions only."""
    if x == 0:
        return 0.0
    c = float(x)
    best = None
    for y in (math.nextafter(c, -math.inf), c, math.nextafter(c, math.inf)):
        if y < 0 or math.isinf(y):
            continue
        key = (abs(Fraction(y) - x), _bits(y) & 1)
        if best is None or key < best[0]:
            best = key, y
    return best[1]


def _oracle(*pis: float) -> float:
    keep = Fraction(1)
    for p in pis:
        keep *= 1 - Fraction(p)
    return _nearest(1 - keep)


def _midpoint_distance(x: Fraction) -> Fraction:
    """|x - m| / ulp for the midpoint m of the two doubles around x."""
    lo = _nearest(x)
    hi = math.nextafter(lo, math.inf) if Fraction(lo) <= x else math.nextafter(lo, -math.inf)
    return abs(2 * x - Fraction(lo) - Fraction(hi)) / (2 * abs(Fraction(hi) - Fraction(lo)))


def _is_midpoint(x: Fraction) -> bool:
    return _midpoint_distance(x) == 0


def _may_be_uncertified(a: float, b: float) -> bool:
    """`_merge_certified` may give NaN only below 2**-400 or within 2**-38 ulp of a midpoint."""
    x = Fraction(a) + Fraction(b) - Fraction(a) * Fraction(b)
    return 0.0 < min(a, b) < TINY or _midpoint_distance(x) < Fraction(1, 2 ** 38)


def _ties():
    """Pairs whose exact merge is the midpoint of two doubles."""
    out = []
    for m1 in (1, 3, 5, 7):
        for m2 in (1, 3, 5, 7, 9):
            for i in range(1, 60):
                for j in range(i, i + 60):
                    a, b = math.ldexp(m1, -i), math.ldexp(m2, -j)
                    if a < 1.0 and b < 1.0:
                        x = Fraction(a) + Fraction(b) - Fraction(a) * Fraction(b)
                        if _is_midpoint(x):
                            out.append((a, b))
    return out


TIES = _ties()


def _random_pairs(seed: int, n: int):
    rng = random.Random(seed)

    def draw():
        kind = rng.randrange(6)
        if kind == 0:
            return rng.random()
        if kind == 1:                       # log-uniform over the normal and subnormal range
            return math.ldexp(rng.getrandbits(53) | (1 << 52), rng.randint(-1126, -53))
        if kind == 2:                       # near 1
            return 1.0 - math.ldexp(rng.getrandbits(52) | 1, rng.randint(-105, -53))
        if kind == 3:                       # subnormal
            return math.ldexp(rng.getrandbits(52) | 1, -1074)
        if kind == 4:                       # the probabilities of circuit-level noise
            return rng.choice((0.001, 0.003, 0.01, 0.1, 1e-12, 0.5)) * rng.choice((1.0, 2 / 3, 4 / 15, 1 / 8))
        return math.ldexp(rng.getrandbits(53) | (1 << 52), rng.randint(-60, -53))
    return [(draw(), draw()) for _ in range(n)]


EDGES = [0.0, 1.0, 0.5, 5e-324, 2.0 ** -1022, TINY, math.nextafter(1.0, 0.0), 1.0 - 2.0 ** -53 * 3,
         0.001, 0.43276706790505337, 1e-300]


def test_the_ties_exist_and_some_naive_merges_are_off():
    """Without ties or values that a + b - a * b rounds wrongly, the tests below would prove little."""
    assert len(TIES) > 100
    off = sum(1 for a, b in _random_pairs(1, 20_000) if a + b - a * b != _oracle(a, b))
    assert off > 100


@pytest.mark.parametrize("a", EDGES)
@pytest.mark.parametrize("b", EDGES)
def test_merge_of_edge_values(a, b):
    expected = _oracle(a, b)
    for got in (_merge_pair(a, b), merge_subgroup_probabilities(a, b)):
        assert _bits(got) == _bits(expected), (a, b, got, expected)
    certified = _merge_certified(a, b)
    if certified == certified:
        assert _bits(certified) == _bits(expected)
    else:
        assert _may_be_uncertified(a, b)


def test_merge_of_one_or_none_and_of_one_probability():
    assert _bits(merge_subgroup_probabilities()) == _bits(0.0)
    assert _bits(merge_subgroup_probabilities(0.0, 0.0)) == _bits(0.0)
    assert merge_subgroup_probabilities(0.3, 1.0) == 1.0
    for p in (0.0, 1e-300, 0.3, 1.0):
        assert merge_subgroup_probabilities(p) == p


def test_merge_of_ties_rounds_to_even_and_the_kernel_leaves_them_to_python():
    for a, b in TIES:
        expected = _oracle(a, b)
        assert _bits(_merge_pair(a, b)) == _bits(expected)
        assert _bits(_merge_pair(b, a)) == _bits(expected)
        assert math.isnan(_merge_certified(a, b)), (a, b)


def test_near_ties_are_exact_or_left_to_python():
    """Pairs a few units of 2**-100 from a tie: the kernel is right or gives NaN, never wrong."""
    nan = 0
    for a, b in TIES[:200]:
        for b2 in (math.nextafter(b, 0.0), math.nextafter(b, 1.0)):
            expected = _oracle(a, b2)
            assert _bits(_merge_pair(a, b2)) == _bits(expected)
            got = _merge_certified(a, b2)
            if got != got:
                nan += 1
            else:
                assert _bits(got) == _bits(expected), (a, b2)
    assert nan > 0


@pytest.mark.parametrize("seed", range(3))
def test_random_merges_match_the_oracle_bit_for_bit(seed):
    uncertified = 0
    for a, b in _random_pairs(seed, 20_000):
        expected = _oracle(a, b)
        assert _bits(_merge_pair(a, b)) == _bits(expected), (a, b)
        got = _merge_certified(a, b)
        if got != got:
            assert _may_be_uncertified(a, b), (a, b)
            uncertified += 1
        else:
            assert _bits(got) == _bits(expected), (a, b)
    assert uncertified > 0          # the subnormal draws


_NATIVE = __import__("sdim._backend", fromlist=["_native"])._native()


@pytest.mark.skipif(_NATIVE is None or not hasattr(_NATIVE, "merge_pair"), reason="needs sdim._native")
@pytest.mark.parametrize("seed", range(3))
def test_native_merge_matches_python_bit_for_bit(seed):
    """sdim._native's merge_pair (the merge of dem_mechanisms) against `_merge_pair`, ties and errors included."""
    pairs = _random_pairs(100 + seed, 20_000) + TIES + [(a, b) for a in EDGES for b in EDGES]
    pairs += [(-0.0, 0.5), (0.5, -0.0), (-0.0, -0.0)]
    for a, b in pairs:
        assert _bits(_NATIVE.merge_pair(a, b)) == _bits(_merge_pair.__wrapped__(a, b)), (a, b)
    for bad in (-0.1, 1.5, math.nan, math.inf, -math.inf, -5e-324, math.nextafter(1.0, 2.0), 1e300):
        for args in ((bad, 0.25), (0.25, bad), (bad, bad)):
            with pytest.raises(ValueError) as python_error:
                _merge_pair.__wrapped__(*args)
            with pytest.raises(ValueError) as native_error:
                _NATIVE.merge_pair(*args)
            assert str(native_error.value) == str(python_error.value)


def test_many_probabilities_merge_exactly():
    rng = random.Random(5)
    for n in range(3, 12):
        pis = [rng.choice((rng.random(), rng.random() * 1e-3, math.ldexp(1, -rng.randint(1, 1074))))
               for _ in range(n)]
        assert _bits(merge_subgroup_probabilities(*pis)) == _bits(_oracle(*pis))



def test_merge_takes_any_real_number_like_math_log1p_did():
    """Fractions and Decimals merge exactly at any count; NumPy integers and 0-d arrays merge as floats."""
    for pis in ((Fraction(1, 3), Fraction(1, 5), Fraction(2, 7)), (decimal.Decimal("0.1"),) * 3,
                (Fraction(1, 3), 0.25)):
        assert _bits(merge_subgroup_probabilities(*pis)) == _bits(_oracle(*pis))
    for pis in ((np.array(0.1), np.array(0.2)), (np.array(0.1), 0.2, 0.3), (np.int64(0), 0.25), (np.int64(1), 0.25)):
        assert _bits(merge_subgroup_probabilities(*pis)) == _bits(merge_subgroup_probabilities(*map(float, pis)))
    for p in (np.array(0.1), np.int64(0), Fraction(1, 10)):
        dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(p, [{0: 1}], "a"), ErrorMechanism(p, [{0: 2}], "b"),
                                           ErrorMechanism(p, [{0: 1}], "c")])
        dem.merge_lines()
        assert _bits(dem.mechanisms[0].probability) == _bits(_oracle(*(float(p),) * 3))

def test_bad_probabilities_raise():
    for bad in (-0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match="cannot merge"):
            _merge_pair(0.1, bad)
        with pytest.raises(ValueError, match="cannot merge"):
            merge_subgroup_probabilities(0.1, 0.2, bad)


def test_line_kernel_equals_python_and_falls_back_on_ties():
    rng = random.Random(7)
    pairs = _random_pairs(11, 3000)
    keep = [i for i, pair in enumerate(pairs) if not _may_be_uncertified(*pair)]
    assert len(keep) > 1000
    probs = np.array([p for i in keep for p in pairs[i]], dtype=np.float64)
    group = np.repeat(np.arange(len(keep), dtype=np.int64), 2)
    merged = np.empty(len(keep))
    first = np.empty(len(keep), dtype=np.int64)
    assert _merge_line_groups(group, probs, merged, first) == -1
    for g, i in enumerate(keep):
        assert _bits(float(merged[g])) == _bits(_merge_pair(*pairs[i]))
    # A run of merges into one group, then a tie: the kernel stops at the tie.
    run = [rng.random() * 0.01 for _ in range(50)]
    a, b = TIES[0]
    probs = np.array(run + [a, b], dtype=np.float64)
    group = np.array([0] * 50 + [1, 1], dtype=np.int64)
    assert _merge_line_groups(group, probs, np.empty(2), np.empty(2, dtype=np.int64)) == 51
    expected = run[0]
    for p in run[1:]:
        expected = _oracle(expected, p)
    merged = np.empty(2)
    assert _merge_line_groups(group[:50], probs[:50], merged, np.empty(2, dtype=np.int64)) == -1
    assert merged[0] == expected


def test_lines_of_a_tie_fall_back_to_the_exact_python_merge():
    for a, b in TIES[:20]:
        dem = DetectorErrorModel(2, 2, 0, [ErrorMechanism(a, [{0: 1}], "a"), ErrorMechanism(b, [{0: 1}], "b")])
        assert dem._line_arrays() is None
        lines = dem.to_lines().mechanisms
        assert len(lines) == 1 and _bits(lines[0].probability) == _bits(_oracle(a, b))
        dem.merge_lines()
        assert _bits(dem.mechanisms[0].probability) == _bits(_oracle(a, b))
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.1, [{0: 1}], "a"), ErrorMechanism(0.2, [{0: 2}], "b")])
    prob = dem._line_arrays()[0]
    assert prob.tolist() == [_oracle(0.1, 0.2)]


def _formula_with_correct_rounding(pi: float, d: int, k: int) -> float:
    """-expm1(w * log1p(-pi)), w = q ** (1 - k), each of w, log1p, the product and expm1 rounded once."""
    one = decimal.Decimal(1)

    def digits(x):      # 1 - x keeps about 80 significant digits of x
        return decimal.Context(prec=80 - min(0, math.frexp(x)[1]) * 30103 // 100000, Emin=-99999, Emax=99999)
    ctx = digits(pi)
    log_keep = float(ctx.ln(ctx.subtract(one, decimal.Decimal(pi))))
    w = _nearest(Fraction(1, d ** (k - 1)))
    y = w * log_keep
    if y == 0.0:
        return 0.0
    ctx = digits(-y)
    return float(ctx.subtract(one, ctx.exp(decimal.Decimal(y))))


@pytest.mark.parametrize("d", (2, 3, 5, 65537, 2147483629))
def test_line_probability_of_higher_ranks_rounds_each_step_once(d):
    rng = random.Random(d)
    values = [0.001, 0.01, 0.3, 0.5, 0.75, 0.43276706790505337, 1e-12, 5e-324, 1e-300, math.nextafter(1.0, 0.0)]
    values += [rng.random() for _ in range(40)] + [math.ldexp(rng.random(), -rng.randint(1, 1000)) for _ in range(40)]
    for pi in values:
        for k in (2, 3, 4):
            got = line_probability(pi, d, k)
            assert _bits(got) == _bits(_formula_with_correct_rounding(pi, d, k)), (pi, d, k)


def test_line_probability_of_higher_ranks_agrees_with_glibc_where_glibc_rounds_correctly():
    """The fingerprinted noise rates: there glibc's log1p and expm1 round correctly and the bits agree."""
    for d in (2, 3, 5, 7, 65537, 1000003, 2147483629):
        for p in (0.01, 0.02, 0.03):
            for k in (2, 4):
                pi = depolarizing_subgroup_probability(p, d, k // 2)
                assert line_probability(pi, d, k) == _formula_with_correct_rounding(pi, d, k)


def test_depolarizing_subgroup_probability_has_no_overflow():
    assert depolarizing_subgroup_probability(0.01, 2, 1) == 0.01 / (1.0 - 0.25)
    assert depolarizing_subgroup_probability(0.01, 65537, 100) == 0.01
    assert depolarizing_subgroup_probability(0.01, 2147483629, 2) == 0.01


def _circuit(d):
    c = Circuit(3, d)
    c.add_gates("RESET", [0, 1, 2])
    for _ in range(2):
        c.add_gates("N1", [0, 1, 2], prob=0.013)
        c.add_gate("CNOT", 0, 2)
        c.add_gate("N2", 0, 2, prob=0.0217)
        c.add_gate("CNOT", 1, 2)
        c.add_gate("N2", 1, 2, prob=0.0217)
        c.add_gate("MEASURE", 2)
        c.add_gate("RESET", 2)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    c.add_gates("MEASURE", [0, 1])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _outputs(d):
    for cache in (_merge_pair, dem_module._line_probability):
        cache.cache_clear()
    pis = [0.013, 0.0217, 0.43276706790505337, 1e-9]
    dem = DetectorErrorModel.from_circuit(_circuit(d))
    lines = dem.to_lines()
    out = [merge_subgroup_probabilities(*pis), merge_subgroup_probabilities(*pis[:2]),
           depolarizing_subgroup_probability(0.0217, d, 2),
           [line_probability(p, d, k) for p in pis for k in (1, 2, 4)],
           [m.probability for m in dem.mechanisms], [m.probability for m in lines.mechanisms]]
    arrays = dem._line_arrays()
    if arrays is not None:
        out.append(arrays[0].tolist())
    copy = DetectorErrorModel(d, dem.num_detectors, dem.num_observables,
                              [ErrorMechanism(m.probability, m.generators, m.source) for m in dem.mechanisms])
    copy.merge_lines()
    out.append([m.probability for m in copy.mechanisms])
    return repr(out)


@pytest.mark.parametrize("d", (2, 3, 65537))
def test_merges_do_not_use_the_math_library(d, monkeypatch):
    """log, log1p, expm1, exp and pow of math and NumPy one ulp off change no merged output."""
    before = _outputs(d)

    def off(f):
        return lambda *args: np.nextafter(f(*args), np.inf)
    for name in ("log", "log1p", "expm1", "exp", "pow", "log2", "log10"):
        monkeypatch.setattr(math, name, off(getattr(math, name)))
    for name in ("log", "log1p", "expm1", "exp", "power", "log2"):
        monkeypatch.setattr(np, name, off(getattr(np, name)))
    assert _outputs(d) == before
    monkeypatch.undo()
    for cache in (_merge_pair, dem_module._line_probability):
        cache.cache_clear()


_LIBM = ("log1p", "expm1", "@log", "@exp", "@pow", "llvm.log", "llvm.exp", "llvm.pow", "fmuladd", "llvm.fma",
         " contract ", " fast ")


def assert_no_libm(py_func, *args):
    """Compile py_func afresh (cached code cannot be inspected) and look for libm calls and fused operations."""
    import numba
    kernel = numba.njit(cache=False)(py_func)
    kernel(*args)
    for ir in kernel.inspect_llvm().values():
        lowered = ir.lower()
        for name in _LIBM:
            assert name not in lowered, name
    for asm in kernel.inspect_asm().values():
        assert "fmadd" not in asm.lower() and "fmsub" not in asm.lower()


def test_merge_kernels_have_no_libm_calls_or_fused_operations():
    """The compiled line kernel calls no log/exp and fuses no multiply-add (which would change bits)."""
    if not hasattr(_merge_line_groups, "py_func"):
        pytest.skip("numba JIT is disabled")
    assert_no_libm(_merge_line_groups.py_func, np.zeros(2, dtype=np.int64), np.array([0.1, 0.2]), np.empty(1),
                   np.empty(1, dtype=np.int64))
