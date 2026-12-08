import time, sys
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel

for q, L in [(3, 7), (3, 11), (5, 11)]:
    code = surface_code(L, q)
    circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
    t = time.perf_counter(); dem = DetectorErrorModel.from_circuit(circ); t1 = time.perf_counter() - t
    t = time.perf_counter(); dem = DetectorErrorModel.from_circuit(circ); t2 = time.perf_counter() - t
    sampler = dem.compile_sampler(seed=1)
    sampler.sample(1000)
    n = 200_000
    t = time.perf_counter(); det, obs = sampler.sample(n); t3 = time.perf_counter() - t
    print(f"q={q} L={L}: gates={len(circ.operations)} mechs={len(dem.mechanisms)} D={dem.num_detectors} "
          f"build(first)={t1:.2f}s build={t2:.3f}s sample {n} shots {t3:.3f}s -> {n/t3/1e3:.0f} kshots/s, "
          f"fired/shot={np.count_nonzero(det)/n:.1f} det dtype={det.dtype}")
