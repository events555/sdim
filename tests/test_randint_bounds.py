"""
NumPy's legacy np.random.randint draws a C long without a dtype: 32 bits on Windows, 64 bits on
Linux and macOS. sdim's draws of random Pauli exponents ask for int64 at every bound, so they are
the same on every platform and do not raise on Windows at a large qudit dimension q (q**2 passes
2**31 from q = 46341 on). The fixture gives np.random.randint Windows' default on any platform.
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


def _build_ir_output(q):
    np.random.seed(1)
    ir, noise, info = Program._build_ir([_noisy_circuit(q)], 50)
    return ir, noise


@pytest.mark.parametrize("q", [2, 3, 7, 46340, 46341, 1000003, 2147483647])
def test_noise_draws_ask_for_int64_and_match_the_64_bit_default(monkeypatch, q):
    """Under Windows' 32-bit default the draws are those of a platform whose default is int64."""
    expected = _build_ir_output(q)            # this platform, whatever its default
    real = np.random.randint
    calls = []

    def windows(low, high=None, size=None, dtype=None):
        calls.append(dtype)
        return real(low, high, size=size, dtype=np.int32 if dtype is None else dtype)

    monkeypatch.setattr(np.random, "randint", windows)
    got = _build_ir_output(q)                 # raised "high is out of bounds for int32" for q >= 46341
    assert calls and all(dtype is np.int64 for dtype in calls)
    for a, b in zip(expected, got):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_tableau_noise_draws_ask_for_int64(windows_default):
    np.random.seed(1)
    Program(_noisy_circuit(2147483647)).simulate(shots=2, force_tableau=True)
    assert windows_default and all(dtype is np.int64 for _, dtype in windows_default)


@pytest.mark.parametrize("high", [2, 7, 2 ** 31 - 1, 2 ** 31, 2 ** 31 + 1, 2147483647 ** 2])
def test_randint_draws_int64(high):
    np.random.seed(3)
    out = _random.randint(1, high, size=9)
    np.random.seed(3)
    expected = np.random.randint(1, high, size=9, dtype=np.int64)
    assert out.dtype == np.int64 and out.tobytes() == expected.tobytes()
