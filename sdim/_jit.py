"""
The decorator of sdim's numba kernels.

Every cached kernel in the package is declared with `_kernel`, so all of them behave the same
when numba has nowhere to write its cache and when its JIT is switched off.
"""

import functools
import threading

import numpy as np
from numba import njit
from numba.core.caching import FunctionCache
from numba.core.dispatcher import Dispatcher

try:
    from numba.core.runtime import rtsys as _rtsys
except ImportError:  # a numba without its runtime here loads every kernel the usual way
    _rtsys = None

# Whether a kernel without the JIT is running on this thread, with overflow warnings off.
_quiet = threading.local()

# Whether this numba has the two steps of `FunctionCache.load_overload` that `_QuickLoadCache`
# calls apart.  Without them every kernel loads the usual way.
_QUICK_LOAD = (_rtsys is not None and hasattr(_rtsys, "initialize")
               and callable(getattr(FunctionCache, "_load_overload", None))
               and callable(getattr(FunctionCache, "_guard_against_spurious_io_errors", None)))


class _QuickLoadCache(FunctionCache):
    """
    numba's on-disk cache of one kernel, which loads a cached kernel without loading all of numba.

    Before it loads a kernel from its cache, numba loads every typing and lowering registry it has
    (`BaseContext.refresh`), once per process: about 0.2 s, half of it importing scipy.linalg to
    look for BLAS.  A cached kernel is machine code and needs none of them.  It needs numba's
    runtime (NRT), whose functions its code calls, so this cache starts the runtime and then loads
    the kernel as numba does.  A kernel that is not in the cache compiles as before, and numba's
    compiler loads the registries itself then.
    """

    def load_overload(self, sig, target_context):
        if not _QUICK_LOAD:
            return super().load_overload(sig, target_context)
        _rtsys.initialize(target_context)
        with self._guard_against_spurious_io_errors():
            return self._load_overload(sig, target_context)


def _kernel(func=None, **options):
    """
    `njit(cache=True, **options)`, written `@_kernel` or `@_kernel(nogil=True)`.  The kernel
    compiles on its first call, or loads from numba's on-disk cache when an earlier process
    compiled it.  It loads through `_QuickLoadCache`, which skips the registries that numba loads
    before its first cache load in a process.

    numba picks the cache directory when the cache is made (NUMBA_CACHE_DIR, the package's
    __pycache__ or the user-wide cache directory) and raises RuntimeError if none of them is
    writable, for example for a read-only install with a read-only home directory.  The package
    must still import then, so the kernel goes without the cache and compiles again in each
    process.  Any other error is raised.

    With the JIT switched off (NUMBA_DISABLE_JIT=1) the kernel runs as plain Python on NumPy
    scalars.  Its uint64 arithmetic (the random number generators) wraps around as in compiled
    code, but NumPy warns about every such overflow, so it runs with overflow warnings off.
    """
    if func is None:
        return functools.partial(_kernel, **options)
    kernel = njit(**options)(func)
    if isinstance(kernel, Dispatcher):
        # What njit(cache=True) does (Dispatcher.enable_caching), with the quick-loading cache.
        try:
            kernel._cache = _QuickLoadCache(func)
        except RuntimeError as error:
            if "no locator available" not in str(error):
                raise
        return kernel

    @functools.wraps(func)
    def without_overflow_warnings(*args, **kwargs):
        # Kernels call each other for every random draw, and np.errstate costs more than most of
        # them, so only the outermost call sets it.
        if getattr(_quiet, "on", False):
            return func(*args, **kwargs)
        _quiet.on = True
        try:
            with np.errstate(over="ignore"):
                return func(*args, **kwargs)
        finally:
            _quiet.on = False

    return without_overflow_warnings
