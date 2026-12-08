import time, sys, cProfile, pstats, io
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
q = 3
for L in [15, 21, 31]:
    t = time.perf_counter(); code = surface_code(L, q); a = time.perf_counter() - t
    t = time.perf_counter(); clean = LogicalErrorRate(q, rounds="d").build(code); b = time.perf_counter() - t
    t = time.perf_counter(); circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(clean); c = time.perf_counter() - t
    print(f"L={L} code={a:.2f}s experiment={b:.2f}s noise={c:.2f}s gates={len(circ.operations)}", flush=True)
L = 25
code = surface_code(L, q)
pr = cProfile.Profile(); pr.enable()
clean = LogicalErrorRate(q, rounds="d").build(code)
circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(clean)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(14); print("\n".join(s.getvalue().splitlines()[:40]))
pr = cProfile.Profile(); pr.enable(); surface_code(L, q); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(10); print("\n".join(s.getvalue().splitlines()[:30]))
