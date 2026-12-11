"""
NumPy's legacy integer draws, at every dimension sdim supports.

`np.random.randint` without a dtype draws NumPy's default integer type, a C long: 64 bits on
Linux and macOS, 32 bits on Windows, where an upper bound above 2**31 raises "high is out of
bounds for int32". sdim draws its random Pauli exponents with it, and q**2 for the qudit dimension q passes 2**31
from q = 46341 on.
"""

import numpy as np

# The largest exclusive upper bound a 32-bit signed integer draw accepts.
_INT32_BOUND = 2 ** 31


def randint(low, high, size=None):
    """
    `np.random.randint(low, high, size)` from NumPy's global generator, for any bound below 2**63.

    Up to an exclusive bound of 2**31 it passes no dtype and draws the platform's default integer
    type, as sdim always has, so the draws are the ones of before on every platform. Above that it
    asks for int64: the default on Linux and macOS, so the draws are the same there, and on
    Windows the bound no longer raises. Windows and Linux streams still differ at small bounds,
    because their default types differ.

    Args:
        low (int): The smallest value.
        high (int): One more than the largest value.
        size (int or tuple, optional): The output shape, None for one value.

    Returns:
        numpy.ndarray or int: The draws.
    """
    if high > _INT32_BOUND:
        return np.random.randint(low, high, size=size, dtype=np.int64)
    return np.random.randint(low, high, size=size)
