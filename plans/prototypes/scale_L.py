import time, sys, resource
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel

q = int(sys.argv[1]); Ls = [int(x) for x in sys.argv[2:]]
for L in Ls:
    t = time.perf_counter(); code = surface_code(L, q)
    circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
    tc = time.perf_counter() - t
    t = time.perf_counter(); dem = DetectorErrorModel.from_circuit(circ); t1 = time.perf_counter() - t
    t = time.perf_counter(); dem = DetectorErrorModel.from_circuit(circ); t2 = time.perf_counter() - t
    t = time.perf_counter(); sampler = dem.compile_sampler(seed=1); sampler.sample(64); tcs = time.perf_counter() - t
    n = max(2000, int(4e8 / max(1, dem.num_detectors) / 8) // 4)
    n = min(n, 100000)
    t = time.perf_counter(); det, obs = sampler.sample(n); t3 = time.perf_counter() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"q={q} L={L} qudits={circ.num_qudits if hasattr(circ,'num_qudits') else '?'} gates={len(circ.operations)} "
          f"mechs={len(dem.mechanisms)} D={dem.num_detectors} circ={tc:.2f}s build1={t1:.2f}s build2={t2:.2f}s "
          f"compile_sampler={tcs:.2f}s sample={t3/n*1e6:.2f}us/shot ({n} shots) "
          f"nnz/shot={np.count_nonzero(det)/n:.1f} maxrss={rss:.2f}GB", flush=True)
