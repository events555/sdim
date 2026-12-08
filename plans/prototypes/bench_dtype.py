import time
import numpy as np
from shepherd.codes.css import surface_code
from shepherd.noise_model import NoiseModel
from shepherd.benchmarking.ler import LogicalErrorRate
from sdim.dem import DetectorErrorModel, _sampler_arrays, _draw_blocks, _BlockStream
import numba

for q, L in [(3, 7), (3, 11), (5, 15)]:
    code = surface_code(L, q)
    circ = NoiseModel.circuit_level(q, 0.003, two_qudit="N2").apply(LogicalErrorRate(q, rounds="d").build(code))
    dem = DetectorErrorModel.from_circuit(circ)
    arrays = _sampler_arrays(dem)
    n = 100_000
    res = {}
    for dt in (np.int64, np.int32, np.uint8):
        for threads in (1, 4):
            numba.set_num_threads(threads)
            det = np.zeros((1024, dem.num_detectors), dtype=dt); obs = np.zeros((1024, dem.num_observables), dtype=dt)
            _draw_blocks(arrays, _BlockStream(1), 0, det, obs)
            best = 1e9
            for _ in range(3):
                t = time.perf_counter()
                det = np.zeros((n, dem.num_detectors), dtype=dt); obs = np.zeros((n, dem.num_observables), dtype=dt)
                _draw_blocks(arrays, _BlockStream(1), 0, det, obs)
                best = min(best, time.perf_counter() - t)
            res[(np.dtype(dt).name, threads)] = best
            if dt is np.int64 and threads == 1: ref = det.copy()
            if threads == 1: assert np.array_equal(det.astype(np.int64), ref)
    print(f"q={q} L={L} D={dem.num_detectors} mechs={len(dem.mechanisms)}: " +
          ", ".join(f"{k[0]}/{k[1]}thr {n/v/1e3:.0f}k shots/s" for k, v in res.items()))
