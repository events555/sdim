import time, sys, resource, signal
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel
resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
class TO(Exception): pass
def handler(*a): raise TO()
signal.signal(signal.SIGALRM, handler)
def timed(label, fn, limit=40):
    signal.alarm(limit); t = time.perf_counter()
    try:
        out = fn(); print(f"   {label}: {time.perf_counter() - t:.3f}s", flush=True); return out
    except TO: print(f"   {label}: TIMEOUT >{limit}s", flush=True)
    except BaseException as e: print(f"   {label}: {type(e).__name__}: {str(e)[:150]}", flush=True)
    finally: signal.alarm(0)
L = int(sys.argv[1])
for q in [int(x) for x in sys.argv[2:]]:
    print(f"q={q} L={L}", flush=True)
    code = timed("code", lambda: surface_code(L, q))
    clean = timed("experiment", lambda: LogicalErrorRate(q, rounds="d").build(code))
    circ = timed("noise", lambda: NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(clean))
    dem = timed("dem build", lambda: DetectorErrorModel.from_circuit(circ))
    dem = timed("dem build 2", lambda: DetectorErrorModel.from_circuit(circ))
    ranks = np.bincount([len(m.generators) for m in dem.mechanisms])
    print("   mechanism ranks:", dict(enumerate(ranks.tolist())))
    s = timed("compile sampler", lambda: dem.compile_sampler(seed=1))
    r = timed("sample 20000", lambda: s.sample(20000))
    if r is not None: print("      dtype", r[0].dtype, "max", int(r[0].max()))
    timed("to_lines", lambda: len(dem.to_lines().mechanisms), 20)
    timed("str(dem)", lambda: len(str(dem)), 20)
    def frame():
        from sdim import Program as P
        return P(circ).simulate(shots=200, raw_detector_output=True)
    timed("Program.simulate 200 shots", frame, 40)
    print(f"   maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB", flush=True)
