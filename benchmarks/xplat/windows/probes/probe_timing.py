# Per-call CPU and wall time of the calls timed by tests/test_dem_backward.py linear-time tests.
import sys, time, os, platform
sys.path.append(os.environ["SDIM_SRC"])  # append: test the installed sdim
from tests.test_dem_backward import rep_code, idle_memory, DetectorErrorModel, compile_unit_responses
import sdim._backend as b
print(platform.system(), b.report())
def t(fn, c, n=5):
    out = []
    for _ in range(n):
        w0, c0 = time.perf_counter(), time.process_time(); fn(c); out.append((time.perf_counter()-w0, time.process_time()-c0))
    return " ".join("%.1f/%.1f" % (w*1e3, cp*1e3) for w, cp in out)
dem = lambda c: DetectorErrorModel.from_circuit(c, merge=False)
for name, fn, mk, r in [("rep_code(150) span2", dem, lambda r: rep_code(r, n_data=5, observables="span2", extra=10), 150),
                        ("rep_code(1200) span2", dem, lambda r: rep_code(r, n_data=5, observables="span2", extra=10), 1200),
                        ("idle_memory(200) dem", dem, lambda r: idle_memory(r, n_idle=20), 200),
                        ("idle_memory(200) cur", compile_unit_responses, lambda r: idle_memory(r, n_idle=20), 200),
                        ("idle_memory(1600) dem", dem, lambda r: idle_memory(r, n_idle=20), 1600)]:
    c = mk(r); fn(c)
    print("%-24s wall/cpu ms: %s" % (name, t(fn, c)), flush=True)
