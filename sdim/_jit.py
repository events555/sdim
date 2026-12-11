"""
The decorator of sdim's numba kernels.

Every cached kernel in the package is declared with `_kernel`, so all of them behave the same
when numba has nowhere to write its cache and when its JIT is switched off.

Kernels load from numba's cache through `_QuickLoadCache`, which skips numba's typing and lowering
registries, and into `_LazyLinkLibrary`s, which parse a kernel's LLVM bitcode only when a kernel
compiled later links it.  Both use numba internals.  `_LazyLinkLibrary` repeats part of numba's
`JITCodeLibrary._unserialize`, so it is used only with the numba releases in `_LAZY_LINK_NUMBA`
(0.57 to 0.68, each tested), whose code for it is the same; with any other numba, or one missing
an internal either needs, kernels load numba's own way.  The machine code is the same either way.
"""

import functools
import threading

import numba
import numpy as np
from numba import njit
from numba.core.caching import FunctionCache
from numba.core.compiler_lock import global_compiler_lock
from numba.core.dispatcher import Dispatcher

try:
    from numba.core.runtime import rtsys as _rtsys
except ImportError:  # a numba without its runtime here loads every kernel the usual way
    _rtsys = None

try:
    from numba.core import codegen as _codegen
    _JITCodeLibrary = _codegen.JITCodeLibrary
except (ImportError, AttributeError):  # a numba without this JIT code library loads kernels the usual way
    _JITCodeLibrary = None

# Whether a kernel without the JIT is running on this thread, with overflow warnings off.
_quiet = threading.local()

# Whether this numba has the two steps of `FunctionCache.load_overload` that `_QuickLoadCache`
# calls apart.  Without them every kernel loads the usual way.
_QUICK_LOAD = (_rtsys is not None and hasattr(_rtsys, "initialize")
               and callable(getattr(FunctionCache, "_load_overload", None))
               and callable(getattr(FunctionCache, "_guard_against_spurious_io_errors", None)))


# The numba releases (major, minor) whose code libraries `_LazyLinkLibrary` was checked against:
# it repeats the machine-code branch of their `JITCodeLibrary._unserialize` and looks up entry
# points in their JIT engine directly.  Any other numba loads every kernel's library its own way.
_LAZY_LINK_NUMBA = {(0, minor) for minor in range(57, 69)}


def _numba_release():
    try:
        return tuple(int(part) for part in numba.__version__.split(".")[:2])
    except ValueError:
        return None


# Whether this numba is one of those, and builds code libraries, unserializes cached ones and looks
# up their symbols as `_LazyLinkLibrary` expects.
_LAZY_LINK = (_JITCodeLibrary is not None
              and _numba_release() in _LAZY_LINK_NUMBA
              and callable(getattr(getattr(_codegen, "ll", None), "parse_bitcode", None))
              and all(callable(getattr(_JITCodeLibrary, name, None)) for name in (
                  "_unserialize", "_get_module_for_linking", "get_pointer_to_function",
                  "enable_object_caching", "_set_compiled_object", "_finalize_final_module",
                  "_ensure_finalized"))
              and all(callable(getattr(getattr(_codegen, "JitEngine", None), name, None))
                      for name in ("_load_defined_symbols", "get_function_address")))


if _LAZY_LINK:
    class _LazyLinkLibrary(_JITCodeLibrary):
        """
        The code library of a kernel loaded from numba's cache, which parses its LLVM bitcode only
        when a kernel compiled later links it.

        numba's cache stores a kernel's machine code and the bitcode of its LLVM module.  Running the
        kernel needs only the machine code.  The bitcode is there to be linked into a kernel that
        calls this one and compiles later, yet numba parses it when it loads the kernel and walks
        it to record the kernel's symbols: about half the load time of a kernel.  This library keeps
        the bytes and parses them on the first link (`_get_module_for_linking`) instead.  It looks
        up the kernel's entry point in the JIT engine itself, which holds the machine code.
        """

        _linking_bitcode = None

        @classmethod
        def _unserialize(cls, codegen, state):
            name, kind, data = state
            if kind != "object":
                return super()._unserialize(codegen, state)
            # What JITCodeLibrary._unserialize does for machine code, without parsing the bitcode.
            object_code, linking_bitcode = data
            self = codegen.create_library(name)
            self.enable_object_caching()
            self._set_compiled_object(object_code)
            self._linking_bitcode = linking_bitcode
            self._finalize_final_module()
            return self

        def _parse_linking_bitcode(self):
            if self._linking_bitcode is None:
                return
            # One thread parses.  `_linking_bitcode` clears only once the engine lists the symbols,
            # since `get_pointer_to_function` asks the engine's list from then on.
            with global_compiler_lock:
                if self._linking_bitcode is not None:
                    # numba's own llvmlite.binding, as in JITCodeLibrary._unserialize.
                    self._shared_module = _codegen.ll.parse_bitcode(self._linking_bitcode)
                    self._codegen._engine._load_defined_symbols(self._shared_module)
                    self._linking_bitcode = None

        def _get_module_for_linking(self):
            self._parse_linking_bitcode()
            return super()._get_module_for_linking()

        def get_pointer_to_function(self, name):
            if self._linking_bitcode is None:
                return super().get_pointer_to_function(name)
            # The engine does not list this library's symbols yet; it finds them in the machine code.
            self._ensure_finalized()
            return self._codegen._engine.get_function_address(name)


class _QuickLoadCache(FunctionCache):
    """
    numba's on-disk cache of one kernel, which loads a cached kernel without loading all of numba.

    Before it loads a kernel from its cache, numba loads every typing and lowering registry it has
    (`BaseContext.refresh`), once per process: about 0.2 s, half of it importing scipy.linalg to
    look for BLAS.  A cached kernel is machine code and needs none of them.  It needs numba's
    runtime (NRT), whose functions its code calls, so this cache starts the runtime and then loads
    the kernel as numba does.  A kernel that is not in the cache compiles as before, and numba's
    compiler loads the registries itself then.

    The kernel's code library is a `_LazyLinkLibrary`, which parses the kernel's LLVM bitcode only
    if a kernel compiled later links it.
    """

    def load_overload(self, sig, target_context):
        if not _QUICK_LOAD:
            return super().load_overload(sig, target_context)
        _rtsys.initialize(target_context)
        with self._guard_against_spurious_io_errors():
            return self._load_overload(sig, target_context)

    def _load_overload(self, sig, target_context):
        codegen = target_context.codegen()
        if (not _LAZY_LINK or "_library_class" in vars(codegen)
                or type(codegen)._library_class is not _JITCodeLibrary):
            return super()._load_overload(sig, target_context)
        # The JIT codegen is one object for the whole process.  It makes `_LazyLinkLibrary`s only
        # while this kernel loads, under the lock that every numba compile and load holds.
        with global_compiler_lock:
            codegen._library_class = _LazyLinkLibrary
            try:
                return super()._load_overload(sig, target_context)
            finally:
                del codegen._library_class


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
