"""pytest plugin for emulated runs: report 1/SDIM_CLOCK_SCALE of the elapsed time on the clocks tests read.

Used to re-run tests whose assertions bound wall-clock time (for example "< 2 s") under Intel SDE,
which runs the code about 10-20x slower. The test code is unchanged; only the clocks are compressed."""
import os
import time

_SCALE = float(os.environ.get("SDIM_CLOCK_SCALE", "1"))

if _SCALE != 1.0:
    def _wrap(name, ns=False):
        real = getattr(time, name)
        start = real()

        def scaled():
            now = real()
            out = start + (now - start) / _SCALE
            return int(out) if ns else out
        scaled.__name__ = name
        setattr(time, name, scaled)

    for _name in ("perf_counter", "monotonic", "process_time", "time"):
        _wrap(_name)
    for _name in ("perf_counter_ns", "monotonic_ns", "process_time_ns", "time_ns"):
        _wrap(_name, ns=True)
