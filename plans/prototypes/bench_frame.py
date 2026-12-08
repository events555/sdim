import time
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel
from sdim import Program

q, L = 3, 7
code = surface_code(L, q)
circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
Program(circ).simulate(shots=101, raw_detector_output=True)
ts = {}
for n in (1001, 20001, 100001):
    best = 1e9
    for _ in range(2):
        t = time.perf_counter(); Program(circ).simulate(shots=n, raw_detector_output=True); best = min(best, time.perf_counter() - t)
    ts[n] = best
    print(f"frame simulator, {n - 1} shots: {best:.3f} s")
per = (ts[100001] - ts[20001]) / 80000
print(f"marginal cost {per * 1e6:.1f} us/shot -> {1 / per / 1e3:.0f}k shots/s; fixed cost about {ts[1001] - 1000 * per:.2f} s")
dem = DetectorErrorModel.from_circuit(circ)
s = dem.compile_sampler(seed=1); s.sample(1000)
t = time.perf_counter(); s.sample(100000); dt = time.perf_counter() - t
print(f"DEM sampler: {dt / 100000 * 1e6:.2f} us/shot")
