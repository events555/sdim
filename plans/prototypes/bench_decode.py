import time
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel
from sdim import Program
import shepherd.decoders.union_find as uf
import shepherd.decoders.pymatching_binarized_qudit_syndromes as pm

q, L = 3, 7
code = surface_code(L, q)
circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
dem = DetectorErrorModel.from_circuit(circ)
det, obs = dem.sample(20000, seed=1)
for name, cls in [("union_find", uf.QuditUnionFindDecoder), ("pymatching", pm.MatchingDecoder)]:
    dec = cls().compile_decoder_for_dem(dem)
    dec.decode_shots(det[:200])
    t = time.perf_counter(); pred = dec.decode_shots(det); dt = time.perf_counter() - t
    print(name, f"{len(det)/dt/1e3:.1f}k shots/s")
# frame simulator for comparison
t = time.perf_counter(); Program(circ).simulate(shots=2001, raw_detector_output=True); t0 = time.perf_counter() - t
t = time.perf_counter(); Program(circ).simulate(shots=20001, raw_detector_output=True); t1 = time.perf_counter() - t
print(f"frame simulator: {20000/t1/1e3:.1f}k shots/s (first call {t0:.1f}s)")
