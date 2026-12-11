"""
The optional C++ kernels of sdim and their numba twins.

sdim can be built with a C++ extension, `sdim._native`, whose kernels choose the widest
instruction set the CPU supports when they run (AVX-512, AVX2 or SSE2 on x86-64, NEON on
AArch64, portable C++ elsewhere). Every native kernel has a numba twin in this module that gives
the same bytes. The twin runs when the extension was not built (an install without a C++
compiler, or with SDIM_BUILD_NATIVE=OFF) or when the environment variable SDIM_NATIVE is 0 when
the extension is first asked for.

`import sdim` does not import this module or the extension. The extension loads on the first call
that needs it.
"""

from __future__ import annotations

import os

import numpy as np

from ._jit import _kernel

# The values of `backend`.
BACKENDS = ("auto", "native", "numba")

# The loaded extension, False when it is missing or switched off, None before the first lookup.
_native_module = None


def _native():
    """The module `sdim._native`, or None when it is not built or SDIM_NATIVE is 0."""
    global _native_module
    if _native_module is None:
        module = False
        if os.environ.get("SDIM_NATIVE", "1").strip() != "0":
            try:
                from . import _native as module
            except ImportError:
                module = False
        _native_module = module
    return _native_module or None


def native_available() -> bool:
    """
    Whether the C++ extension is built and switched on.

    Returns:
        bool: True if `sdim._native` imports and the environment variable SDIM_NATIVE was not 0
            at the first lookup.
    """
    return _native() is not None


def native_isa() -> str | None:
    """
    The instruction set the native kernels use on this CPU.

    Returns:
        str or None: "avx512", "avx2", "sse2", "neon" or "scalar", or None without the extension.
    """
    module = _native()
    return module.best_isa() if module is not None else None


def native_supported_isas() -> list[str]:
    """
    Every instruction set that the native kernels can be asked for on this CPU.

    Returns:
        list[str]: The names, "scalar" first, or [] without the extension.
    """
    module = _native()
    return list(module.supported_isas()) if module is not None else []


def _choose(backend: str):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    if backend == "numba":
        return None
    module = _native()
    if module is None and backend == "native":
        raise ValueError("backend='native' needs the C++ extension sdim._native, which is not built or is "
                         "switched off (SDIM_NATIVE=0); use backend='numba' or 'auto'")
    return module


@_kernel
def _axpy_mod_numba(y, x, c, q):
    """The numba twin of the native axpy_mod: y[i] = (y[i] + c * x[i]) mod q, in int64."""
    for i in range(y.shape[0]):
        s = y[i] + (c * x[i]) % q
        y[i] = s - q if s >= q else s


def axpy_mod(y: np.ndarray, x: np.ndarray, c: int, q: int, *, backend: str = "auto", isa: str = "auto") -> None:
    """
    Adds c times x to y mod q, entry by entry, in place.

    The product c * x[i] of two residues is below 2**62, so it is exact in 64 bits. The native
    kernel and its numba twin give the same bytes for every valid input.

    Args:
        y (numpy.ndarray): One-dimensional, C-contiguous, writable int64 array with entries in
            [0, q). It is overwritten with the result.
        x (numpy.ndarray): One-dimensional, C-contiguous int64 array of the same length, with
            entries in [0, q).
        c (int): Any integer. It is reduced mod q first.
        q (int): The modulus, 2 <= q < 2**31.
        backend (str): "auto" (the native kernel if it is built, else numba), "native" or "numba".
        isa (str): The instruction set of the native kernel: "auto" (the widest the CPU
            supports), or one of `native_supported_isas()`. Ignored by the numba twin.

    Raises:
        ValueError: If q is outside 2 .. 2**31 - 1, the arrays have another dtype, shape or
            layout, an entry is outside [0, q), y is read-only, the backend is unknown, or
            backend is "native" without the extension, or the isa is not supported.
    """
    q = int(q)
    if not 2 <= q < 2 ** 31:
        raise ValueError(f"q must be in 2 .. 2**31 - 1, not {q}")
    for name, a in (("y", y), ("x", x)):
        if not isinstance(a, np.ndarray) or a.dtype != np.int64 or a.ndim != 1 or not a.flags.c_contiguous:
            raise ValueError(f"{name} must be a one-dimensional C-contiguous int64 array")
    if y.shape != x.shape:
        raise ValueError(f"x and y must have the same length, not {x.shape[0]} and {y.shape[0]}")
    if not y.flags.writeable:
        raise ValueError("y must be writable")
    for name, a in (("y", y), ("x", x)):
        if a.size and (a.min() < 0 or a.max() >= q):
            raise ValueError(f"every entry of {name} must be in [0, q)")
    c = int(c) % q
    module = _choose(backend)
    if module is not None:
        module.axpy_mod(y, x, c, q, isa)
    else:
        _axpy_mod_numba(y, x, np.int64(c), np.int64(q))
