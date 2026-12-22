"""
The clock of the timing tests. Test support, not part of the sdim package.

The tests time single-threaded calls with CPU time, since under load a call longer than a
scheduler time slice also waits for a core. Windows counts CPU time in steps of about 16 ms,
longer than many of those calls, so there they use wall time. Python reports a resolution of
100 ns for Windows' GetProcessTimes() whatever its real step, so check the platform as well.
"""

import math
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


def growth_exponent(seconds, sizes, limit, *, rounds=3, batches=3, pause=0.0):
    """
    The exponent b of time ~ size**b, a least-squares fit of log time against log size.

    `seconds(size)` runs the work of one size once and returns the time it took. Each size keeps
    its best of `rounds` calls, taken in turn so that a slow phase of the machine hits all of
    them. A batch whose exponent is not below `limit` is followed by another after `pause`
    seconds, since a stall can outlast one batch. Work of the named order passes some batch, and
    a step of a higher order fails every one.

    Give four or more sizes. With three spaced evenly in log, the middle one has no weight and
    the fit is again one ratio.

    Returns:
        tuple: (exponent, best seconds of each size).
    """
    if len(sizes) < 4:
        raise ValueError("fit an exponent over four sizes or more")
    xs = [math.log(n) for n in sizes]
    mean_x = sum(xs) / len(xs)
    best = [math.inf] * len(sizes)
    for batch in range(batches):
        if batch:
            time.sleep(pause)
        for _ in range(rounds):
            for i, size in enumerate(sizes):
                best[i] = min(best[i], seconds(size))
        ys = [math.log(max(t, 1e-9)) for t in best]
        mean_y = sum(ys) / len(ys)
        exponent = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
                    / sum((x - mean_x) ** 2 for x in xs))
        if exponent < limit:
            break
    return exponent, best
