"""
Review script: sdim 'warm' compile rows against UNCACHED compiles (fresh Circuit objects per call).

Mirrors the calls of adapters/sdim_adapter.py (step_dem, step_frame_compile, step_dem_compile,
step_decoder_compile) twice: as the adapter does (the same circuit/DEM object every repetition) and
with a freshly built circuit per repetition (construction is outside the timed region). Correctness
host only: ratios cached/uncached are meaningful, absolute numbers are not (shared node).

    PYTHONPATH=<checkout>/benchmarks/compare:<checkout>/shepherd/src python cache_check.py [L] [reps]
"""
import statistics
import sys
import time

import numpy as np

from circuits import Spec, build
from adapters.sdim_adapter import to_sdim


def med(fn, reps, setup=None):
    vals = []
    for _ in range(reps):
        arg = setup() if setup else None
        t = time.perf_counter()
        fn(arg)
        vals.append(time.perf_counter() - t)
    return statistics.median(vals), vals[0]


def main():
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    for family, rotated in (("surface", True), ("repetition", True)):
        spec = Spec(family, L, d=2, rotated=rotated, noise="dep", p=0.001)
        ir = build(spec)
        fresh = lambda: to_sdim(ir)  # noqa: E731
        c = to_sdim(ir)
        print(f"== {family} L={L}")
        # dem
        DetectorErrorModel.from_circuit(c)
        a = med(lambda _: DetectorErrorModel.from_circuit(c), reps)
        b = med(lambda x: DetectorErrorModel.from_circuit(x), reps, fresh)
        print(f"dem            adapter-style {a[0]*1e6:10.1f} us   fresh circuit {b[0]*1e6:10.1f} us   ratio {b[0]/a[0]:.1f}x")
        # frame_compile
        np.random.seed(1)
        Program(c).sample_detectors(1, dtype="auto")
        a = med(lambda _: Program(c).sample_detectors(1, dtype="auto"), reps)
        b = med(lambda x: Program(x).sample_detectors(1, dtype="auto"), reps, fresh)
        print(f"frame_compile  adapter-style {a[0]*1e6:10.1f} us   fresh circuit {b[0]*1e6:10.1f} us   ratio {b[0]/a[0]:.1f}x")
        # dem_compile
        dem = DetectorErrorModel.from_circuit(c)
        dem.compile_sampler(12345, dtype="auto").sample(1)
        a = med(lambda _: dem.compile_sampler(12345, dtype="auto").sample(1), reps)
        b = med(lambda x: x.compile_sampler(12345, dtype="auto").sample(1), reps,
                lambda: DetectorErrorModel.from_circuit(fresh()))
        print(f"dem_compile    adapter-style {a[0]*1e6:10.1f} us   fresh DEM     {b[0]*1e6:10.1f} us   ratio {b[0]/a[0]:.1f}x")
        # decoder_compile
        Decoder.create("pymatching").compile_decoder_for_dem(dem)
        a = med(lambda _: Decoder.create("pymatching").compile_decoder_for_dem(dem), reps)
        b = med(lambda x: Decoder.create("pymatching").compile_decoder_for_dem(x), reps,
                lambda: DetectorErrorModel.from_circuit(fresh()))
        print(f"decoder_compile adapter-style {a[0]*1e6:9.1f} us   fresh DEM     {b[0]*1e6:10.1f} us   ratio {b[0]/a[0]:.1f}x")


if __name__ == "__main__":
    main()
