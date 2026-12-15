"""pytest plugin: records the time.perf_counter()/time.process_time() intervals that the test files measure
(calls made from tests/*.py only), and appends one line per test to $PROBE_OUT. Changes no test."""
import os, sys, time
import pytest

_rec = []
_orig = {"perf_counter": time.perf_counter, "process_time": time.process_time}


def _wrap(name):
    f = _orig[name]

    def clock():
        v = f()
        if os.sep + "tests" + os.sep in sys._getframe(1).f_code.co_filename:
            _rec.append((name, v))
        return v
    return clock


def pytest_configure(config):
    time.perf_counter = _wrap("perf_counter")
    time.process_time = _wrap("process_time")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _rec.clear()
    yield
    parts = []
    for name in ("perf_counter", "process_time"):
        v = [x for k, x in _rec if k == name]
        if v:
            parts.append(f"{name}=" + ",".join(f"{b - a:.4f}" for a, b in zip(v[::2], v[1::2])))
    if parts:
        with open(os.environ["PROBE_OUT"], "a") as out:
            out.write(f"{item.nodeid} {' '.join(parts)}\n")
