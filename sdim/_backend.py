"""
The one place that decides whether a kernel runs in sdim's optional C++ extension or in numba.

sdim can be built with a C++ extension, `sdim._native`, whose kernels choose the widest
instruction set the CPU supports when they run (AVX-512, AVX2 or SSE2 on x86-64, NEON on
AArch64, portable C++ elsewhere). The fallbacks give the same bytes: numba for modular
arithmetic, NumPy for sparse detector row conversion. They run when the extension was not built (an install without a C++20
compiler, or with SDIM_NO_NATIVE set at build time) or when the environment variable
SDIM_NO_NATIVE is 1, true, yes or on when the extension is first asked for. SDIM_NATIVE_ISA names
the instruction set the native kernels use instead of the widest one, from
`native_supported_isas()`.

`import sdim` imports neither this module nor the extension, and this module loads the extension
only on the first call that needs it, so the extension never slows `import sdim`.
"""

from __future__ import annotations

import contextlib
import os
import threading

import numpy as np

from . import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
from ._lazy_jit import _kernel
from .circuit import _OperationStore

# The values of `backend` in the kernels.
BACKENDS = ("auto", "native", "numba")

_TRUE = {"1", "true", "yes", "on"}

# The loaded extension, False when it is missing or switched off, None before the first lookup.
_native_module = None
# The extension whose chain walk has received the geometric tables.
_chain_module = None
# Why the extension is not used, once it has been looked up and is not.
_native_error = None
# The instruction set of `native_isa()`, read once from SDIM_NATIVE_ISA or the CPU.
_default_isa = None


# Threads that run without the extension for now (see _without_native): thread id -> depth.
_fallback_threads = {}


def _native_chain():
    """The native chain walk with its geometric tables installed, or None."""
    global _chain_module
    native = _native()
    if native is None or native is _chain_module:
        return native
    if not hasattr(native, "chain_walk"):
        return None
    from . import _geometric
    from .dem_fast import _INV_C, _LN2, _LN_C

    native.chain_walk_tables(_LN_C, _geometric._LN_C_LO, _INV_C, _geometric._INV_K_HI, _geometric._INV_K_LO,
                             float(_LN2), float(_geometric._LN2_LO))
    _chain_module = native
    return native


def _native():
    """
    The module `sdim._native`, or None when it is not built, SDIM_NO_NATIVE is set or the
    calling thread is inside _without_native().
    """
    global _native_module, _native_error
    if _fallback_threads and threading.get_ident() in _fallback_threads:
        return None
    if _native_module is None:
        module = False
        if os.environ.get("SDIM_NO_NATIVE", "").strip().lower() in _TRUE:
            _native_error = "SDIM_NO_NATIVE is set"
        else:
            try:
                from . import _native as module
            except ImportError as error:
                _native_error = f"{type(error).__name__}: {error}"
                module = False
        _native_module = module
    return _native_module or None


@contextlib.contextmanager
def _without_native():
    """
    Runs the block in the calling thread as without the extension: `_native()` returns None there
    (other threads are not affected).  Nestable.
    """
    ident = threading.get_ident()
    _fallback_threads[ident] = _fallback_threads.get(ident, 0) + 1
    try:
        yield
    finally:
        depth = _fallback_threads[ident] - 1
        if depth:
            _fallback_threads[ident] = depth
        else:
            del _fallback_threads[ident]


def backend() -> str:
    """
    Which implementation sdim's dispatched kernels run.

    Returns:
        str: "native" when the C++ extension is loaded, "numba" otherwise.
    """
    return "native" if _native() is not None else "numba"


def native_available() -> bool:
    """
    Whether the C++ extension is built and switched on.

    Returns:
        bool: True if `sdim._native` imports and SDIM_NO_NATIVE was not set at the first lookup.
    """
    return _native() is not None


def native_supported_isas() -> list[str]:
    """
    Every instruction set that the native kernels can be asked for on this CPU.

    Returns:
        list[str]: The names, "scalar" first and the widest last, or [] without the extension.
    """
    module = _native()
    return list(module.supported_isas()) if module is not None else []


def native_isa() -> str | None:
    """
    The instruction set the native kernels use by default, read once, at the first call.

    Returns:
        str or None: SDIM_NATIVE_ISA when it is set, else the widest the CPU supports ("avx512",
            "avx2", "sse2", "neon" or "scalar"). None without the extension.

    Raises:
        ValueError: If SDIM_NATIVE_ISA names an instruction set that is not in
            `native_supported_isas()`.
    """
    global _default_isa
    if _default_isa is not None:
        return _default_isa
    module = _native()
    if module is None:
        return None
    chosen = os.environ.get("SDIM_NATIVE_ISA", "").strip().lower()
    if not chosen:
        chosen = module.best_isa()
    supported = module.supported_isas()
    if chosen not in supported:
        raise ValueError(f"SDIM_NATIVE_ISA={chosen!r} is not supported here; use one of {supported}")
    _default_isa = chosen
    return chosen


def report() -> str:
    """
    One line on what sdim runs here, for logs and bug reports.

    Returns:
        str: For example "sdim backend: native, isa avx2 (supported: scalar, sse2, avx2)" or
            "sdim backend: numba (SDIM_NO_NATIVE is set)".
    """
    if _native() is None:
        return f"sdim backend: numba ({_native_error})"
    return f"sdim backend: native, isa {native_isa()} (supported: {', '.join(native_supported_isas())})"


def _choose(backend: str):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    if backend == "numba":
        return None
    module = _native()
    if module is None and backend == "native":
        raise ValueError(f"backend='native' needs the C++ extension sdim._native, which is not in use "
                         f"({_native_error}); use backend='numba' or 'auto'")
    return module


@_kernel(nogil=True)
def _axpy_mod_numba(y, x, c, q):
    """
    The numba twin of the native axpy_mod: y[i] = (y[i] + c * x[i]) mod q, in int64.

    Checks the entries it reads in the same pass and returns 1 | 2 for the arrays (1 for y, 2 for
    x) that had an entry outside [0, q), as the native kernel does.
    """
    bad = 0
    for i in range(y.shape[0]):
        a = y[i]
        b = x[i]
        if a < 0 or a >= q:
            bad |= 1
        if b < 0 or b >= q:
            bad |= 2
        s = a + (c * b) % q
        y[i] = s - q if s >= q else s
    return bad


def axpy_mod(y: np.ndarray, x: np.ndarray, c: int, q: int, *, backend: str = "auto",
             isa: str | None = None) -> None:
    """
    Adds c times x to y mod q, entry by entry, in place.

    The product c * x[i] of two residues is below 2**62, so it is exact in 64 bits. The native
    kernel and its numba twin give the same bytes for every valid input. Time O(n) for n entries,
    whatever q is, in one pass that also checks the entries.

    x may be y itself. If x and y overlap otherwise (two different views of one buffer), x is
    copied first, so the result is y plus c times x as it was before the call.

    Args:
        y (numpy.ndarray): One-dimensional, C-contiguous, writable int64 array with entries in
            [0, q). It is overwritten with the result.
        x (numpy.ndarray): One-dimensional, C-contiguous int64 array of the same length, with
            entries in [0, q).
        c (int): Any integer. It is reduced mod q first.
        q (int): The modulus, 2 <= q < 2**31.
        backend (str): "auto" (the native kernel if it is in use, else numba), "native" or
            "numba".
        isa (str or None): The instruction set of the native kernel, one of
            `native_supported_isas()`, or "auto" for the widest. None means `native_isa()`.
            Ignored by the numba twin.

    Raises:
        ValueError: If q is outside 2 .. 2**31 - 1, the arrays have another dtype, shape or
            layout, y is read-only, the backend is unknown, or backend is "native" without the
            extension, or the isa is not supported. Also if an entry of x or y is outside [0, q):
            that check runs in the same pass as the arithmetic, so y then holds unspecified values.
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
    # The SIMD loops read a block of x before they write the block of y, and numba runs entry by
    # entry, so they agree only when x is y or does not overlap it.
    if x is not y and np.may_share_memory(x, y) and x.ctypes.data != y.ctypes.data:
        x = x.copy()
    c = int(c) % q
    module = _choose(backend)
    if module is not None:
        module.axpy_mod(y, x, c, q, native_isa() if isa is None else isa)
        return
    bad = _axpy_mod_numba(y, x, np.int64(c), np.int64(q))
    if bad & 1:
        raise ValueError("every entry of y must be in [0, q)")
    if bad & 2:
        raise ValueError("every entry of x must be in [0, q)")


# Threads whose output arrays come from NumPy for now (see _without_pool): thread id -> depth.
_unpooled_threads = {}


@contextlib.contextmanager
def _without_pool():
    """
    Runs the block in the calling thread with `output_empty` and `output_zeros` as np.empty and
    np.zeros, for arrays that the caller shrinks in place (ndarray.resize refuses an array that
    does not own its data, as a pooled one does not).  Other threads are not affected.  Nestable.
    """
    ident = threading.get_ident()
    _unpooled_threads[ident] = _unpooled_threads.get(ident, 0) + 1
    try:
        yield
    finally:
        depth = _unpooled_threads[ident] - 1
        if depth:
            _unpooled_threads[ident] = depth
        else:
            del _unpooled_threads[ident]


def _pool_module():
    """The extension, for the output pool, or None without it and inside _without_pool."""
    if _unpooled_threads and threading.get_ident() in _unpooled_threads:
        return None
    return _native()


def output_empty(shape, dtype) -> np.ndarray:
    """
    np.empty(shape, dtype) for an array a sampler returns: its values are unspecified, so the
    caller writes every one.

    With the C++ extension in use, an array of 64 KiB or more takes its buffer from the output
    pool of sdim._native (native/src/output_pool.hpp), whose pages are usually in place already,
    so writing it costs a fraction of fresh pages. Its base is the capsule that gives the buffer
    back when the last array and view on it die, so it does not own its data. Smaller arrays,
    every array with SDIM_OUTPUT_POOL=0, and every array without the extension or inside
    `_without_native` or `_without_pool`, come from np.empty. With SDIM_OUTPUT_POOL=fresh an
    array of 64 KiB or more is mapped fresh and unmapped when it dies, for measuring fresh pages.

    Returns:
        np.ndarray: A C-contiguous, aligned, writeable array of the shape and dtype.
    """
    module = _pool_module()
    if module is None:
        return np.empty(shape, dtype)
    return module.output_array(shape, dtype, False)


def output_zeros(shape, dtype) -> np.ndarray:
    """
    np.zeros(shape, dtype) for an array a sampler returns, from the output pool as in
    `output_empty`, cleared with memset. Above 32 MiB it is np.zeros even with the pool on: fresh
    pages zeroed as they are first touched beat clearing a buffer larger than the caches in a pass
    of its own. A kernel that zeroes its rows block by block should take `output_empty` instead.
    """
    module = _pool_module()
    if module is None:
        return np.zeros(shape, dtype)
    return module.output_array(shape, dtype, True)


def output_empty_warm(shape, dtype) -> tuple[np.ndarray, bool]:
    """
    `output_empty(shape, dtype)` and whether every page of its buffer was touched before (it came
    from the pool), which is when streaming stores pay. False for every array not from the pool.
    """
    module = _pool_module()
    if module is None:
        return np.empty(shape, dtype), False
    return module.output_array_warm(shape, dtype, False)


def make_instructions(cls, gate_data, gate_name, controls, targets, gate_id, name, params):
    """
    sdim._native's make_instructions (see sdim.circuit._make_instructions): the list of new
    instances, or None without the extension or for arguments it does not take.
    """
    native = _native()
    make = None if native is None else getattr(native, "make_instructions", None)
    if make is None:
        return None
    return make(cls, gate_data, gate_name, controls, targets, gate_id, name, params)


_FIELDS = threading.local()


class shared_instruction_fields:
    """
    While this context is open (in this thread), `instruction_fields` reads each list of
    operations once and gives later calls on the same, unchanged list copies of what it read.  For
    one compile that reads its circuits in several places: nothing changes the circuits inside it.
    A list of another length, or another list at the same address, is read again.  A class rather
    than a contextlib generator, which costs microseconds per use on a first call.
    """
    __slots__ = ("_outer",)

    def __enter__(self):
        outer = self._outer = getattr(_FIELDS, "memo", None)
        if outer is None:
            _FIELDS.memo = {}

    def __exit__(self, *exc_info):
        if self._outer is None:
            _FIELDS.memo = None


def shared_fields(operations):
    """`instruction_fields(operations)` inside `shared_instruction_fields`, else None (not read)."""
    if getattr(_FIELDS, "memo", None) is None:
        return None
    return instruction_fields(operations)


def compile_operations(circuit):
    """
    The operations of a circuit for the compile passes: the circuit's _OperationStore while it
    has one, its indices fit in int64 and sdim._native is in use (the passes then read its arrays,
    see `instruction_fields`, and make only the instructions they need), else `circuit.operations`.
    """
    operations = getattr(circuit, "__dict__", {}).get("operations")
    if (type(operations) is _OperationStore and _native() is not None
            and operations.block_arrays() is not None):
        return operations
    return circuit.operations


def is_store(operations) -> bool:
    """Whether `operations` is an _OperationStore (see compile_operations)."""
    return type(operations) is _OperationStore


def instruction_fields(operations):
    """
    (gate ids, qudit indices, target indices, qudit is None, target is None) of a list of
    operations as NumPy arrays, read by sdim._native in one pass, or None without the extension or
    unless every gate id is a Python int and every index a Python int or None, all in int64.  A
    None index is 0 in its array.  The arrays are the caller's to change.
    """
    if type(operations) is not list:
        if (type(operations) is _OperationStore and _native() is not None
                and operations.block_arrays() is not None):
            return operations.fields()
        return None
    native = _native()
    if native is None:
        return None
    memo = getattr(_FIELDS, "memo", None)
    if memo is not None:
        entry = memo.get(id(operations))
        if entry is not None and entry[0] is operations and entry[1] == len(operations):
            return None if entry[2] is None else tuple(array.copy() for array in entry[2])
    count = len(operations)
    gid, qudit, target = (np.empty(count, dtype=np.int64) for _ in range(3))
    qudit_none, target_none = np.empty(count, dtype=np.bool_), np.empty(count, dtype=np.bool_)
    fields = (gid, qudit, target, qudit_none, target_none)
    if not native.instruction_fields(operations, *fields):
        fields = None
    if memo is not None:
        memo[id(operations)] = (operations, count, None if fields is None else tuple(a.copy() for a in fields))
    return fields
