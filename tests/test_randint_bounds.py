"""
NumPy's legacy np.random.randint draws a C long without a dtype: 32 bits on Windows. sdim's draws
of random Pauli exponents must not raise there at a large qudit dimension q (q**2 passes 2**31
from q = 46341 on), and must keep the default dtype, and so their stream, wherever the bound fits in
32 bits. The fixture gives np.random.randint Windows' default on any platform.
"""

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import _random


@pytest.fixture
def windows_default(monkeypatch):
    """np.random.randint with Windows' 32-bit default dtype. Records (high, dtype) of each call."""
    real = np.random.randint
    calls = []

    def randint(low, high=None, size=None, dtype=None):
        calls.append((high, dtype))
        return real(low, high, size=size, dtype=np.int32 if dtype is None else dtype)

    monkeypatch.setattr(np.random, "randint", randint)
    return calls


def _noisy_circuit(q):
    """Every N1 channel and N2 at probability 1/2, so that every kind of draw happens."""
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("N1", [0, 1], prob=0.5, noise_channel="d")
    c.add_gate("N1", 0, prob=0.5, noise_channel="f")
    c.add_gate("N1", 1, prob=0.5, noise_channel="p")
    c.add_gate("N2", 0, 1, prob=0.5)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    return c


@pytest.mark.parametrize("q", [46341, 1000003, 2147483647])
def test_noise_draws_at_large_dimension_with_a_32_bit_default(windows_default, q):
    np.random.seed(1)
    Program._build_ir([_noisy_circuit(q)], 50)  # raised "high is out of bounds for int32" before
    assert (q ** 2, np.int64) in windows_default
    assert all(dtype is None for high, dtype in windows_default if high <= 2 ** 31)


@pytest.mark.parametrize("q", [2, 3, 7, 46340])
def test_noise_draws_keep_the_default_dtype_below_2_31(windows_default, q):
    np.random.seed(1)
    Program._build_ir([_noisy_circuit(q)], 50)
    assert windows_default and all(dtype is None for _, dtype in windows_default)


def test_tableau_noise_draws_at_large_dimension_with_a_32_bit_default(windows_default):
    np.random.seed(1)
    Program(_noisy_circuit(2147483647)).simulate(shots=2, force_tableau=True)
    assert windows_default and all(dtype is None for _, dtype in windows_default)


@pytest.mark.parametrize("high", [2, 7, 2 ** 31 - 1, 2 ** 31, 2 ** 31 + 1, 2147483647 ** 2])
def test_randint_draws_what_numpy_draws_here(high):
    np.random.seed(3)
    out = _random.randint(1, high, size=9)
    np.random.seed(3)
    expected = np.random.randint(1, high, size=9, dtype=np.int64) if high > 2 ** 31 else np.random.randint(1, high, size=9)
    assert out.dtype == expected.dtype and out.tobytes() == expected.tobytes()
