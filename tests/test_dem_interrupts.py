"""
An exception raised by a signal handler (Ctrl-C, or a SIGALRM handler that raises) while a numba
kernel of sdim.dem runs must reach the caller as that exception.

numba boxes a returned tuple of arrays without checking for errors. A signal that arrives while the
kernel runs makes its Python handler run inside that boxing, and the process then crashed with a
segmentation fault (exit status 139) instead of raising. The kernels now return integers or a single
array. Each test runs in a subprocess, so a crash fails the test instead of ending the test run.
"""

import os
import signal
import subprocess
import sys

import pytest

_SCRIPT = r"""
import signal
import sys
import time

import numpy as np

import sdim.dem as dem_module
from sdim.dem import DetectorErrorModel, ErrorMechanism

d = 65537
n_mech = 40


def model(d, n):
    # Rank 2 mechanisms on 3 targets each: (d + 1) lines per mechanism, so the kernel of to_lines runs long.
    dem = DetectorErrorModel(d, 3 * n, 0)
    dem.mechanisms += [ErrorMechanism(0.01, [{3 * i: 1, 3 * i + 1: 5}, {3 * i + 1: 7, 3 * i + 2: 11}], f"m{i}")
                       for i in range(n)]
    return dem


model(3, 2).to_lines()  # compile the kernels

# The kernel time of one mechanism, without the Python merge that follows it in to_lines.
gen_ptr = np.array([0, 2], dtype=np.int64)
ent_ptr = np.array([0, 2, 4], dtype=np.int64)
ent_tgt = np.array([0, 1, 1, 2], dtype=np.int64)
ent_val = np.array([1, 5, 7, 11], dtype=np.int64)
if hasattr(dem_module, "_line_capacity"):
    n_lines, n_entries = dem_module._line_capacity(gen_ptr, ent_ptr, d)
    out = (np.empty(n_lines, dtype=np.int64), np.zeros(n_lines + 1, dtype=np.int64),
           np.empty(n_entries, dtype=np.int64), np.empty(n_entries, dtype=np.int64))
else:
    out = ()  # the kernel allocated its own output before it took caller arrays
start = time.perf_counter()
dem_module._expand_lines(gen_ptr, ent_ptr, ent_tgt, ent_val, d, *out)
estimate = n_mech * (time.perf_counter() - start)
if estimate > float(sys.argv[1]):
    print(f"slow {estimate:.1f}")
    sys.exit(0)

dem = model(d, n_mech)


class Interrupted(Exception):
    pass


def handler(signum, frame):
    raise Interrupted()


signal.signal(signal.SIGALRM, handler)
# The timer fires while the kernel runs: the Python work before it takes a few milliseconds.
signal.setitimer(signal.ITIMER_REAL, estimate / 4)
try:
    dem.to_lines()
    print("finished")
except Interrupted:
    print("interrupted")
"""


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_signal_during_to_lines_kernel_raises_cleanly():
    """A handler that raises while the line expansion kernel of to_lines runs: the call raises the handler's
    exception (it used to crash the process with a segmentation fault, at q = 65537)."""
    import sdim
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(sdim.__file__)), env.get("PYTHONPATH", "")])
    proc = subprocess.run([sys.executable, "-P", "-c", _SCRIPT, "5"], env=env, capture_output=True, text=True, timeout=300)
    if proc.stdout.startswith("slow"):
        pytest.skip(f"the kernel would take {proc.stdout.split()[1]} s on this machine")
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    assert proc.stdout.strip() == "interrupted", proc.stdout
