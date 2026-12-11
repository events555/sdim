"""
The one place that decides whether sdim runs a kernel from its optional C++ extension
(`sdim._native`) or the numba twin of that kernel.  Both give the same bytes.

The extension is used when it was built and imports, unless the environment variable
SDIM_NO_NATIVE is set to 1 (or true, yes, on).  It is absent from a pure-Python install, for
example one made without a C++20 compiler or with SDIM_NO_NATIVE=1 at build time; sdim then runs
numba alone.  The extension picks the fastest instruction set the CPU supports (AVX-512, AVX2,
SSE2, NEON, else portable scalar code); SDIM_NATIVE_ISA names another one from
`available_isas()`.
"""

import os

import numpy as np

from ._jit import _kernel

_TRUE = {"1", "true", "yes", "on"}

NATIVE = None
"""The extension module `sdim._native`, or None when sdim runs numba alone."""

NATIVE_ERROR = None
"""Why NATIVE is None: the import error, or that SDIM_NO_NATIVE is set. None when it loaded."""

if os.environ.get("SDIM_NO_NATIVE", "").strip().lower() in _TRUE:
    NATIVE_ERROR = "SDIM_NO_NATIVE is set"
else:
    try:
        from . import _native as NATIVE
    except ImportError as error:
        NATIVE_ERROR = f"{type(error).__name__}: {error}"

if NATIVE is not None and os.environ.get("SDIM_NATIVE_ISA"):
    NATIVE.set_isa(os.environ["SDIM_NATIVE_ISA"].strip().lower())

# Products of two residues stay below 2**62, so every step fits in int64.
_MAX_Q = 2**31


def backend():
    """
    Which implementation sdim's dispatched kernels run.

    Returns:
        "native" when the C++ extension is loaded, "numba" otherwise.
    """
    return "native" if NATIVE is not None else "numba"


def native_isa():
    """
    The instruction set the C++ extension runs with.

    Returns:
        "avx512", "avx2", "sse2", "neon" or "scalar", or None when the extension is not loaded.
    """
    return NATIVE.isa() if NATIVE is not None else None


@_kernel(nogil=True)
def _axpy_mod_numba(out, a, b, c, q):
    """The numba twin of the extension's axpy_mod: the same steps on the same int64 values."""
    cm = c % q
    for i in range(out.shape[0]):
        x = a[i] % q
        y = b[i] % q
        out[i] = (x + cm * y) % q


def _row(name, row):
    row = np.asarray(row)
    if row.ndim != 1:
        raise ValueError(f"{name} must be a 1-d array, got {row.ndim} dimensions")
    if row.dtype != np.int64 and not (row.dtype.kind in "iu" and np.can_cast(row.dtype, np.int64)):
        raise ValueError(f"{name} must hold integers that fit in int64, got dtype {row.dtype}")
    return np.ascontiguousarray(row, dtype=np.int64)


def axpy_mod(a, b, c, q, out=None):
    """
    The row operation a + c * b mod q, entry by entry, exact for any int64 entries.

    Runs the C++ extension when it is loaded and numba otherwise; both give the same bytes.
    Time O(n) for rows of n entries, independent of q.

    Args:
        a: 1-d integer array of n entries.
        b: 1-d integer array of n entries.
        c: Integer multiplier; any int64 value, reduced mod q.
        q: The modulus, 1 <= q < 2**31.
        out: Optional C-contiguous int64 array of n entries for the result. It may be a or b.

    Returns:
        The int64 array of (a[i] + c * b[i]) mod q, each in [0, q): out when given.

    Raises:
        ValueError: if q is outside [1, 2**31), c does not fit in int64, the rows are not 1-d
            integer arrays of one length, or out is not a writable C-contiguous int64 array of
            that length.
    """
    q = int(q)
    if not 1 <= q < _MAX_Q:
        raise ValueError(f"q must be in [1, 2**31), got {q}")
    c = int(c)
    if not -2**63 <= c < 2**63:
        raise ValueError(f"c must fit in int64, got {c}")
    a = _row("a", a)
    b = _row("b", b)
    if a.shape != b.shape:
        raise ValueError(f"a and b must have the same length, got {a.shape[0]} and {b.shape[0]}")
    if out is None:
        out = np.empty_like(a)
    elif not (isinstance(out, np.ndarray) and out.dtype == np.int64 and out.ndim == 1
              and out.flags.c_contiguous and out.flags.writeable and out.shape == a.shape):
        raise ValueError(f"out must be a writable C-contiguous int64 array of {a.shape[0]} entries")
    if NATIVE is not None:
        NATIVE.axpy_mod(out, a, b, c, q)
    else:
        _axpy_mod_numba(out, a, b, np.int64(c), np.int64(q))
    return out


def report():
    """
    One line on what sdim runs here, for logs and bug reports.

    Returns:
        For example "sdim backend: native, isa avx2 (available: avx2, sse2, scalar)", or
        "sdim backend: numba (SDIM_NO_NATIVE is set)".
    """
    if NATIVE is None:
        return f"sdim backend: numba ({NATIVE_ERROR})"
    return f"sdim backend: native, isa {NATIVE.isa()} (available: {', '.join(NATIVE.available_isas())})"
