"""Correctly rounded binary64 transforms on the restricted domains of Pauli class tables.

All fast enclosures use integer arithmetic in units of 2**-160. Python's integer
true division rounds to nearest/even; if both ends round alike, so must the result.
Neither the bounds nor the fallback depend on the platform's libm.
"""

_BITS = 160
_ONE = 1 << _BITS
_TINY = 2.0 ** -54


def _twice_atanh(n, d):
    """Approximate 2 atanh(n/d), 0 <= n/d <= 1/3, from below within 512 units."""
    z = (n << _BITS) // d
    square = z * z >> _BITS
    power = z
    total = 0
    odd = 1
    while power:
        total += power // odd
        power = power * square >> _BITS
        odd += 2
    # For the rounded z, each power differs from z**odd by <3 units:
    # E_next <= E/9 + 2 (one truncation in square and one in the product).
    # At most 51 nonzero terms (3**103 > 2**160), each loses <4 units
    # including division. At the first zero the remaining tail is <3/(1-1/9).
    # Doubling this sum and allowing 2/(1-z**2) <= 9/4 for rounding z
    # itself still costs <512 units.
    return 2 * total


_GRID = 256
# _LOG[j] = _twice_atanh(j, 2 * _GRID + j), approximately log(1 + j/_GRID), for j = 0 .. _GRID, each
# made at its first use (see _log_at): a call reads one or two, and making all of them would cost an
# import about 1.7 ms.
_LOG = [None] * (_GRID + 1)


def _log_at(j):
    value = _LOG[j]
    if value is None:
        value = _LOG[j] = _twice_atanh(j, 2 * _GRID + j)
    return value


def _log_ratio(n, d):
    """Approximate log(n/d) for 1 <= n/d <= 2 to within 2 * 512 units."""
    whole, rem = divmod(n * _GRID, d)
    # log(n/d) = log(whole/GRID) + 2 atanh(rem/(2*whole*d + rem)).
    # The second atanh sees at most 1/(2*GRID+1), not 1/3.
    return _log_at(whole - _GRID) + _twice_atanh(rem, 2 * whole * d + rem)


def _decimal_round(op, x):
    """Refine adjacent-decimal bounds until they select one binary64 number."""
    from decimal import Context, Decimal, ROUND_HALF_EVEN

    arg = Decimal.from_float(x)
    if op == "log1p":
        # A binary64 has at most 1074 fractional decimal places. Here -1/2 <= x <= 0.
        arg = Context(prec=1100, Emin=-9999, Emax=9999, traps=[]).add(1, arg)
    elif op == "one_minus_exp":
        arg = arg.copy_negate()
    precision = 50
    while True:
        c = Context(prec=precision, rounding=ROUND_HALF_EVEN, Emin=-9999, Emax=9999, traps=[])
        if op == "one_minus_exp":
            y = c.exp(arg)
            # exp and ln round to nearest. Widen *again* after subtracting,
            # since a midpoint decision cannot use an inward-rounded endpoint.
            lo = c.next_minus(c.subtract(1, c.next_plus(y)))
            hi = c.next_plus(c.subtract(1, c.next_minus(y)))
        else:
            y = c.ln(arg)
            lo, hi = c.next_minus(y), c.next_plus(y)
        lower = float(lo)
        if lower == float(hi):
            return lower
        # Zero/one were handled before the fallback. At nontrivial dyadic
        # inputs these values are transcendental, hence never binary midpoints.
        precision *= 2


def _rounded(y, error, op, x):
    lo = (y - error) / _ONE
    return lo if lo == (y + error) / _ONE else _decimal_round(op, x)


def log1p(x):
    """log(1+x) for binary64 -1/2 <= x <= 0."""
    if x >= -_TINY:
        # |log(1-r)+r| <= r*r/(2*(1-r)), less than half the adjacent
        # float spacing (including powers of two and subnormals).
        return x
    n, d = x.as_integer_ratio()
    y = _log_ratio(d, d + n)
    return _rounded(-y, 1024, "log1p", x)


def log(x):
    """log(x) for binary64 0 < x <= 1/2 (including subnormals)."""
    if x == 0:
        raise ValueError("math domain error")
    n, d = x.as_integer_ratio()
    unit = 1 << (n.bit_length() - 1)
    e = unit.bit_length() - d.bit_length()
    # x = 2**e * n/unit, 1 <= n/unit < 2; d is a power of two.
    y = e * _log_at(_GRID) + _log_ratio(n, unit)
    return _rounded(y, (2 - e) * 512, "log", x)


def _exp_series(u):
    """Approximate 1-exp(-u) for 0 <= u <= 1/2, within 322 units."""
    term = total = u
    k = 2
    while term:
        term = (term * u >> _BITS) // k
        total += -term if not (k & 1) else term
        k += 1
    # Alternating Taylor series for 1-exp(-u). Each term loses <2 units
    # (E_next < E/2 + 1), with at most 160 nonzero terms; at the first
    # zero the omitted alternating remainder is <2 units.
    return total


_STEP = _ONE // _GRID
# _EXP[j] = _exp_series(j * _STEP) for j = 0 .. _GRID // 2, each made at its first use, as _LOG.
_EXP = [None] * (_GRID // 2 + 1)


def _exp_at(j):
    value = _EXP[j]
    if value is None:
        value = _EXP[j] = _exp_series(j * _STEP)
    return value


def one_minus_exp(rate):
    """-expm1(-rate) for binary64 rate >= 0."""
    if rate <= _TINY:
        return rate  # The correction is at most rate**2/2.
    if rate >= 38.0:
        return 1.0  # 38 > 54 log(2): exp(-rate) is below half the gap to 1.
    n, d = rate.as_integer_ratio()
    shifts = max(0, n.bit_length() - d.bit_length() + 2)
    # u = rate / 2**shifts < 1/2, exactly representable in our units:
    # rate > 2**-54 has at most 106 fractional bits, shifts <= 7.
    u = n << (_BITS - (d.bit_length() - 1) - shifts)
    j, rem = divmod(u, _STEP)
    a, b = _exp_at(j), _exp_series(rem)
    # h(v+w) = a + b - a*b; both partial derivatives are in [0,1].
    total = a + b - (a * b >> _BITS)
    for _ in range(shifts):
        # h(2u) = 2h(u) - h(u)**2, derivative <= 2 on [0,1].
        total = 2 * total - (total * total >> _BITS)
    return _rounded(total, 646 << shifts, "one_minus_exp", rate)
