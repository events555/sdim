import cProfile, pstats, io
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim import Program
q, L = 3, 7
code = surface_code(L, q)
circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
Program(circ).simulate(shots=101, raw_detector_output=True)
pr = cProfile.Profile(); pr.enable()
Program(circ).simulate(shots=20001, raw_detector_output=True)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(14); print(s.getvalue()[:3800])
