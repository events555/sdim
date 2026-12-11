"""
The optional C++ extension (sdim._native) against its numba twin: the same bytes at every
instruction set this CPU runs, and sdim choosing numba when the extension is switched off.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

from sdim import _backend
from sdim._backend import _axpy_mod_numba, axpy_mod

QS = [2, 3, 5, 7, 65537, 1000003, 2147483629]
INT64 = np.iinfo(np.int64)

needs_native = pytest.mark.skipif(_backend.NATIVE is None, reason=f"no native extension: {_backend.NATIVE_ERROR}")


def _rows(q, n=4096, seed=0):
    """Rows of residues, values just outside [0, q), and the int64 extremes."""
    rng = np.random.default_rng([seed, q])
    a = rng.integers(0, q, n, dtype=np.int64)
    b = rng.integers(0, q, n, dtype=np.int64)
    a[:64] = rng.integers(INT64.min, INT64.max, 64, dtype=np.int64, endpoint=True)
    b[64:128] = rng.integers(-q, 2 * q, 64, dtype=np.int64)
    a[128:132] = [INT64.min, INT64.max, -1, q - 1]
    b[128:132] = [INT64.max, INT64.min, q - 1, -q]
    return a, b


def _multipliers(q):
    return [0, 1, q - 1, q, -1, 2 * q + 3, INT64.min, INT64.max]


def _numba(a, b, c, q):
    out = np.empty_like(a)
    _axpy_mod_numba(out, a, b, np.int64(c), np.int64(q))
    return out


@pytest.mark.parametrize("q", QS)
def test_numba_twin_matches_python_integers(q):
    """The fallback against exact Python integer arithmetic."""
    a, b = _rows(q, n=512)
    for c in _multipliers(q):
        expected = [(int(x) + c * int(y)) % q for x, y in zip(a, b)]
        assert _numba(a, b, c, q).tolist() == expected


@pytest.mark.skipif(os.environ.get("SDIM_REQUIRE_NATIVE", "") != "1", reason="SDIM_REQUIRE_NATIVE is not 1")
def test_native_is_loaded_where_required():
    """The wheel builds set SDIM_REQUIRE_NATIVE=1, so a wheel that lost its extension fails here."""
    assert _backend.NATIVE is not None, _backend.NATIVE_ERROR
    assert _backend.backend() == "native"
    assert _backend.report().startswith(f"sdim backend: native, isa {_backend.native_isa()} ")


@needs_native
@pytest.mark.parametrize("q", QS)
def test_native_gives_the_bytes_of_numba_at_every_isa(q):
    a, b = _rows(q)
    before = _backend.NATIVE.isa()
    isas = _backend.NATIVE.available_isas()
    assert "scalar" in isas and isas[0] == before
    try:
        for isa in isas:
            _backend.NATIVE.set_isa(isa)
            for c in _multipliers(q):
                native = np.empty_like(a)
                _backend.NATIVE.axpy_mod(native, a, b, c, q)
                assert native.tobytes() == _numba(a, b, c, q).tobytes(), (isa, c)
    finally:
        _backend.NATIVE.set_isa(before)


@needs_native
def test_native_writes_in_place_and_refuses_bad_arguments():
    a, b = _rows(65537, n=200)
    expected = _numba(a, b, 12345, 65537)
    assert axpy_mod(a, b, 12345, 65537, out=a) is a
    assert a.tobytes() == expected.tobytes()
    with pytest.raises(TypeError):
        _backend.NATIVE.axpy_mod(np.empty(200, np.int32), a, b, 1, 5)
    with pytest.raises(ValueError, match="q must be"):
        _backend.NATIVE.axpy_mod(a, a, b, 1, 2**31)
    with pytest.raises(ValueError, match="same length"):
        _backend.NATIVE.axpy_mod(a, a[:5], b, 1, 5)
    with pytest.raises(ValueError, match="not available"):
        _backend.NATIVE.set_isa("no-such-isa")


@pytest.mark.parametrize("args, match", [
    (([1], [2], 1, 0), "q must be"),
    (([1], [2], 1, 2**31), "q must be"),
    (([1], [2], 2**63, 5), "c must fit"),
    (([1, 2], [2], 1, 5), "same length"),
    (([[1]], [[2]], 1, 5), "1-d"),
    (([1.5], [2], 1, 5), "integers"),
    ((np.array([1], np.uint64), [2], 1, 5), "integers"),
])
def test_axpy_mod_refuses_with_a_value_error(args, match):
    with pytest.raises(ValueError, match=match):
        axpy_mod(*args)


def test_axpy_mod_refuses_an_out_it_cannot_write():
    with pytest.raises(ValueError, match="out must be"):
        axpy_mod([1, 2], [3, 4], 1, 5, out=np.empty(2, np.int32))
    with pytest.raises(ValueError, match="out must be"):
        axpy_mod([1, 2], [3, 4], 1, 5, out=np.empty(4, np.int64)[::2])


def _run(code, **env):
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={**os.environ, **env}, check=False)
    return result


def test_sdim_no_native_runs_numba():
    """With the extension switched off, the dispatched kernel is the numba twin and gives the same result."""
    code = ("from sdim import _backend; "
            "print(_backend.backend(), _backend.native_isa(), _backend.NATIVE_ERROR, "
            "_backend.axpy_mod([1, 2, -3], [4, 5, 6], 7, 5).tolist())")
    result = _run(code, SDIM_NO_NATIVE="1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "numba None SDIM_NO_NATIVE is set [4, 2, 4]"
    result = _run("from sdim import _backend; print(_backend.report())", SDIM_NO_NATIVE="1")
    assert result.stdout.strip() == "sdim backend: numba (SDIM_NO_NATIVE is set)"


@needs_native
def test_sdim_native_isa_selects_and_refuses():
    code = "from sdim import _backend; print(_backend.native_isa())"
    result = _run(code, SDIM_NATIVE_ISA="scalar")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "scalar"
    result = _run(code, SDIM_NATIVE_ISA="no-such-isa")
    assert result.returncode != 0 and "ValueError" in result.stderr
