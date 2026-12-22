"""
The numba decorators of the decoders' kernels.

With an sdim that has `sdim._lazy_jit`, a kernel is made, and numba imported, when it first runs
or when numba compiles a kernel that calls it. A decoder whose kernels sdim._native replaces then
never imports numba. With an older sdim (shepherd accepts any sdim 1.4), the decorators are the
eager ones, as before.

`on_first_kernel(setup)` runs `setup()` once, under numba's compiler lock, before the first of
these kernels is made (at once with an older sdim): `_certify` registers its intrinsic there.
"""

from __future__ import annotations

import functools

try:
    from sdim import _lazy_jit
except ImportError:
    _lazy_jit = None

if _lazy_jit is None:
    import numba
    from numba import njit
    from sdim._jit import _kernel

    def jit_enabled() -> bool:
        """Whether numba's JIT is on (False under NUMBA_DISABLE_JIT=1)."""
        return not numba.config.DISABLE_JIT

    def on_first_kernel(setup) -> None:
        setup()

else:
    jit_enabled = _lazy_jit.jit_enabled
    _pending = []

    def on_first_kernel(setup) -> None:
        _pending.append(setup)

    def _run_pending() -> None:
        from sdim import _jit
        # The lock _lazy_jit makes kernels under (reentrant): a kernel waits for the setups.
        with _lazy_jit._resolution_lock(_jit):
            while _pending:
                _pending[0]()
                del _pending[0]

    class _Kernel(_lazy_jit._Kernel):
        def resolve(self):
            if _pending:
                _run_pending()
            return super().resolve()

    def _kernel(func=None, **options):
        if func is None:
            return functools.partial(_kernel, **options)
        return _Kernel(func, options, True)

    def njit(**options):
        """numba.njit(**options), made on first use (the inlined helpers)."""
        return lambda func: _Kernel(func, options, False)


def sdim_native():
    """sdim's native module, or None (none built, SDIM_NO_NATIVE set, or an sdim without one)."""
    try:
        from sdim._backend import _native
    except ImportError:
        return None
    return _native()
