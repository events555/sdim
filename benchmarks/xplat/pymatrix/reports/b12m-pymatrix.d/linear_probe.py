"""The exact statistic of tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds (b12m), printed per
attempt, plus the per-round times at more sizes. Run from the cell's repo copy:
  cd $V/repo && SDIM_REQUIRE_NATIVE=1 $V/venv-native/bin/python -P -c 'import sys; sys.path.append("."); exec(open(P).read())'
"""
import sys, platform
import sdim, sdim.dem as dem_module
from tests._timing import cpu_clock
from tests.test_dem_backward import rep_code

def best(rounds, reps=3):
    c = rep_code(rounds, n_data=8, observables="overlap")
    times = []
    for _ in range(reps):
        t = cpu_clock()
        dem_module._compile(c).mechanisms(True)
        times.append(cpu_clock() - t)
    return min(times)

from sdim import _backend
print("python", platform.python_version(), "backend", getattr(_backend, "BACKEND", "?"), sdim.__file__)
import gc, os
if os.environ.get("PROBE_GC_OFF"): gc.disable(); print("gc disabled")
best(20)
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    s, l = best(600), best(2400)
    print(f"attempt {i}: small {s:.4f} large {l:.4f} ratio {l / s:.2f}")
for r in (150, 300, 600, 1200, 2400, 4800):
    t = best(r)
    print(f"rounds {r:5d}: {t:.4f} s, {1e6 * t / r:.1f} us/round")
