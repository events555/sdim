"""
Wall-clock budgets for tests that guard a complexity property (for example "compiles without
enumerating q lines") with a time limit.

`time_budget(seconds)` is `seconds` in a normal build. Only when this process runs under a
sanitizer is it scaled: AddressSanitizer or ThreadSanitizer instrumentation makes native code
several times slower without changing its complexity, so a fixed limit tuned for a release build
then fails on speed alone. The scale is SDIM_TEST_TIME_SCALE when that is set (a number >= 1),
else SANITIZER_SCALE when a sanitizer runtime is loaded into the process, else 1. A Release or
pure-Python run therefore keeps the limit it always had.
"""

from __future__ import annotations

import os

SANITIZER_SCALE = 10.0
_RUNTIMES = ("libasan.so", "libtsan.so", "libclang_rt.asan", "libclang_rt.tsan")


def sanitizer_loaded() -> bool:
    """True when an ASan or TSan runtime is mapped into this process (Linux; False elsewhere)."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            return any(name in line for line in maps for name in _RUNTIMES)
    except OSError:
        return False


def time_scale() -> float:
    """The factor `time_budget` applies (see the module docstring)."""
    text = os.environ.get("SDIM_TEST_TIME_SCALE", "").strip()
    if text:
        scale = float(text)
        if not scale >= 1.0:
            raise ValueError(f"SDIM_TEST_TIME_SCALE must be a number >= 1, not {text!r}")
        return scale
    return SANITIZER_SCALE if sanitizer_loaded() else 1.0


def time_budget(seconds: float) -> float:
    """`seconds`, scaled by `time_scale()`."""
    return seconds * time_scale()
