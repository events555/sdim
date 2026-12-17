"""
`_is_prime`, the primality test of `sdim.dem` (for DIMENSION and the dimension checks of its models).

Moved out of `sdim/dem.py` unchanged; `sdim.dem` imports `_is_prime` back, so `from sdim.dem import
_is_prime` still works. This module imports only the standard library, so it cannot form a cycle with
`sdim.dem`.
"""

import math
import operator


# Miller-Rabin with these bases is exact for every n below _MILLER_RABIN_EXACT (Sorenson and Webster, 2015).
_MILLER_RABIN_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_MILLER_RABIN_EXACT = 3317044064679887385961981


def _is_prime(n) -> bool:
    """
    Whether the integer n is prime, in microseconds for any size of n.

    Miller-Rabin with the 13 smallest prime bases decides every n below
    3.3 * 10**24 exactly. Larger n get the Baillie-PSW test (Miller-Rabin to
    base 2 and a strong Lucas test), which no known composite passes. (Trial
    division up to sqrt(n) never finishes for a DIMENSION such as 2**89 - 1.)
    A value that is not an integer is not prime.
    """
    try:
        n = operator.index(n)
    except TypeError:
        if not (isinstance(n, float) and n.is_integer()):
            return False
        n = int(n)
    if n < 2:
        return False
    for p in _MILLER_RABIN_BASES:
        if n % p == 0:
            return n == p
    odd, s = n - 1, 0
    while odd % 2 == 0:
        odd //= 2
        s += 1
    # Baillie-PSW needs base 2 only; below the bound, the 13 bases are exact without the Lucas test.
    for a in (_MILLER_RABIN_BASES if n < _MILLER_RABIN_EXACT else (2,)):
        x = pow(a, odd, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return n < _MILLER_RABIN_EXACT or _strong_lucas_probable_prime(n)


def _jacobi(a: int, n: int) -> int:
    """The Jacobi symbol (a / n) for odd n > 0."""
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _strong_lucas_probable_prime(n: int) -> bool:
    """
    The strong Lucas probable prime test with Selfridge's parameters, for odd n > 41.

    D is the first of 5, -7, 9, -11, ... with Jacobi symbol (D / n) = -1, P = 1
    and Q = (1 - D) / 4. Writing n + 1 = k * 2**s with k odd, n passes if
    U_k = 0 or V_(k * 2**r) = 0 (mod n) for some 0 <= r < s.
    """
    root = math.isqrt(n)
    if root * root == n:
        return False                    # no D has (D / n) = -1
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0 and abs(D) != n:
            return False                # D shares a factor with n
        D = -D - 2 if D > 0 else -D + 2
    Q = (1 - D) // 4
    k, s = n + 1, 0
    while k % 2 == 0:
        k //= 2
        s += 1

    def half(x):
        # x / 2 mod n (n is odd).
        x %= n
        return (x + n) // 2 if x % 2 else x // 2

    # U_m, V_m and Q**m for m = 1, then the bits of k from the top: m -> 2m, and m -> m + 1 on a 1 bit.
    U, V, Qm = 1, 1, Q % n
    for bit in bin(k)[3:]:
        U, V, Qm = U * V % n, (V * V - 2 * Qm) % n, Qm * Qm % n
        if bit == "1":
            U, V, Qm = half(U + V), half(D * U + V), Qm * Q % n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V, Qm = (V * V - 2 * Qm) % n, Qm * Qm % n
        if V == 0:
            return True
    return False
