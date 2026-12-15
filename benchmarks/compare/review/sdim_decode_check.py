"""Review (sdim env): does decode_shots / sample timing depend on re-using the same input object?"""
import statistics, time
import numpy as np
from circuits import Spec, build
from adapters.sdim_adapter import to_sdim
from sdim.dem import DetectorErrorModel
from shepherd.decoder import Decoder
def med(f, r=7):
    v=[]
    for _ in range(r):
        t=time.perf_counter(); f(); v.append(time.perf_counter()-t)
    return statistics.median(v)
c = to_sdim(build(Spec("surface", 7, d=2, rotated=True, noise="dep", p=0.001)))
dem = DetectorErrorModel.from_circuit(c)
dec = Decoder.create("pymatching").compile_decoder_for_dem(dem)
dets, _ = dem.compile_sampler(1, dtype="auto").sample(20000)
dec.decode_shots(dets)
same = med(lambda: dec.decode_shots(dets))
fresh = med(lambda: dec.decode_shots(dets.copy()))
print(f"decode_shots same array {same*1e3:.1f} ms | copied array {fresh*1e3:.1f} ms | ratio {fresh/same:.2f}; dets dtype {dets.dtype}")
