"""
`isprime`, the answer of `sympy.isprime` without importing SymPy (about 0.3 s) for the integers
that sdim asks about.
"""

# Bases of a Miller-Rabin test that is exact for every n < 3.18 * 10**23 (the first strong pseudoprime
# to all of them is 318665857834031151167461; Sorenson and Webster, 2015).
_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_EXACT_BELOW = 318665857834031151167461


def isprime(n) -> bool:
    """
    Whether n is prime, as `sympy.isprime(n)` says.

    A Python int below 3.18 * 10**23 gets a deterministic Miller-Rabin test, O(log(n)**3) bit
    operations.  Anything else (larger ints, NumPy integers, floats, SymPy numbers) goes to
    `sympy.isprime`, imported then.

    Args:
        n: The number to test.

    Returns:
        bool: True if n is prime.
    """
    if type(n) is not int or n >= _EXACT_BELOW:
        from sympy import isprime as sympy_isprime
        return sympy_isprime(n)
    if n < 2:
        return False
    for p in _BASES:
        if n % p == 0:
            return n == p
    odd, twos = n - 1, 0
    while odd % 2 == 0:
        odd //= 2
        twos += 1
    for a in _BASES:
        x = pow(a, odd, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(twos - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True
