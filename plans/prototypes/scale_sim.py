import time, sys, resource, signal
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.decoder import Decoder
from sdim.dem import DetectorErrorModel
from sdim import Program
resource.setrlimit(resource.RLIMIT_AS, (7 << 30, 7 << 30))
class TO(Exception): pass
def handler(*a): raise TO()
signal.signal(signal.SIGALRM, handler)
def timed(label, fn, limit=60):
    signal.alarm(limit); t = time.perf_counter()
    try:
        out = fn(); dt = time.perf_counter() - t; print(f"   {label}: {dt:.3f}s", flush=True); return out, dt
    except TO: print(f"   {label}: TIMEOUT >{limit}s", flush=True)
    except BaseException as e: print(f"   {label}: {type(e).__name__}: {str(e)[:150]}", flush=True)
    finally: signal.alarm(0)
    return None, None
q = 3
for L in [int(x) for x in sys.argv[1:]]:
    code = surface_code(L, q)
    circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
    print(f"L={L} qudits={circ.num_qudits} gates={len(circ.operations)}", flush=True)
    p, _ = timed("Program(circ)", lambda: Program(circ))
    if p is not None:
        timed("simulate 1 shot", lambda: p.simulate(shots=1, raw_detector_output=True), 90)
        timed("simulate 2 shots", lambda: p.simulate(shots=2, raw_detector_output=True), 90)
    dem = DetectorErrorModel.from_circuit(circ); s = dem.compile_sampler(seed=1)
    det, obs = s.sample(100)
    for name in ["union_find", "pymatching", "pymatching_keppens"]:
        c, dt = timed(f"{name} compile", lambda: Decoder.lookup(name)().compile_decoder_for_dem(dem), 90)
        if c is not None:
            n = 20 if name == "union_find" else 100
            r, dt = timed(f"{name} decode {n}", lambda: c.decode_shots(det[:n]), 90)
            if dt: print(f"      {dt/n*1e6:.0f} us/shot", flush=True)
    print(f"   maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB", flush=True)
