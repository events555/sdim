"""
The clock of the timing tests. Test support, not part of the sdim package.

The tests time single-threaded calls with CPU time, since under load a call longer than a
scheduler time slice also waits for a core. Windows counts CPU time in steps of about 16 ms,
longer than many of those calls, so there they use wall time. Python reports a resolution of
100 ns for Windows' GetProcessTimes() whatever its real step, so check the platform as well.
"""

import os
import sys
import time

cpu_clock = (time.perf_counter
             if sys.platform == "win32" or time.get_clock_info("process_time").resolution > 1e-3
             else time.process_time)


# Sanitizer runs: ASan or TSan instrumentation (and their allocator, which replaces malloc for the
# whole process) slows a call without changing its complexity. time_budget(seconds) is `seconds`
# in a normal run, SDIM_TEST_TIME_SCALE times it when that is set (a number >= 1), else 10 times it
# when a sanitizer runtime is mapped into this process. shepherd/tests/_timing.py does the same.
SANITIZER_SCALE = 10.0
_RUNTIMES = ("libasan.so", "libtsan.so", "libclang_rt.asan", "libclang_rt.tsan")


def sanitizer_loaded():
    """True when an ASan or TSan runtime is mapped into this process (Linux; False elsewhere)."""
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            return any(name in line for line in maps for name in _RUNTIMES)
    except OSError:
        return False


def time_budget(seconds):
    """`seconds`, scaled as described above."""
    text = os.environ.get("SDIM_TEST_TIME_SCALE", "").strip()
    if text:
        scale = float(text)
        if not scale >= 1.0:
            raise ValueError(f"SDIM_TEST_TIME_SCALE must be a number >= 1, not {text!r}")
    else:
        scale = SANITIZER_SCALE if sanitizer_loaded() else 1.0
    return seconds * scale
