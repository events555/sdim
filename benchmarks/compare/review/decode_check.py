"""Review (stim env): pymatching decode_batch on packed vs unpacked shots (the stim adapter uses packed in/out)."""
import statistics, time, sys
import numpy as np, stim, pymatching
from circuits import Spec, build, to_stim_text
def med(f, r=7):
    v=[]
    for _ in range(r):
        t=time.perf_counter(); f(); v.append(time.perf_counter()-t)
    return statistics.median(v)
for L in (5, 11):
    c = stim.Circuit(to_stim_text(build(Spec("surface", L, d=2, rotated=True, noise="dep", p=0.001))))
    dem = c.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem)
    n = 20000
    dp, _, _ = c.detector_error_model().compile_sampler(seed=1).sample(n, bit_packed=True)
    du, _, _ = c.detector_error_model().compile_sampler(seed=1).sample(n)
    a = med(lambda: m.decode_batch(dp, bit_packed_shots=True, bit_packed_predictions=True))
    b = med(lambda: m.decode_batch(du))
    print(f"rotated L={L}: packed in/out {a/n*1e9:8.1f} ns/shot | unpacked in/out {b/n*1e9:8.1f} ns/shot | packed/unpacked {a/b:.2f}")
