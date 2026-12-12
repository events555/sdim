"""
NumPy's legacy integer draws, with the same bytes on every platform.

`np.random.randint` without a dtype draws NumPy's default integer type, a C long: 64 bits on
Linux and macOS, 32 bits on Windows. The draws then differ between platforms, and on Windows an
upper bound above 2**31 raises "high is out of bounds for int32" (q**2 for the qudit dimension q
passes 2**31 from q = 46341 on). sdim draws its random Pauli exponents through `randint` below,
which always asks for int64.
"""

import numpy as np


def randint(low, high, size=None):
    """
    `np.random.randint(low, high, size, dtype=np.int64)` from NumPy's global generator.

    int64 is the default on Linux and macOS, so the draws there are the ones sdim always made.
    On Windows they are now the same as on Linux and macOS (before, they were 32-bit draws, a
    different stream, which raised for bounds above 2**31).

    Args:
        low (int): The smallest value.
        high (int): One more than the largest value, at most 2**63 - 1.
        size (int or tuple, optional): The output shape, None for one value.

    Returns:
        numpy.ndarray or numpy.int64: The draws.
    """
    return np.random.randint(low, high, size=size, dtype=np.int64)
