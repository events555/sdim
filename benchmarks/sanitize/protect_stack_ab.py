"""
Timings of the native hot paths for the PROTECT_STACK A/B (see protect_stack_ab.sh): run once per
round in each wheel's venv, print one JSON object of seconds per workload (the minimum of `reps`
timed calls after one warm-up call).

Usage: python -P protect_stack_ab.py [reps]
"""

from __future__ import annotations

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "compare"))

import numpy as np  # noqa: E402

from adapters.sdim_adapter import to_sdim  # noqa: E402
from circuits import Spec, build  # noqa: E402
from sdim import Circuit, Program, _backend  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402


def best(fn, reps):
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    assert _backend._native() is not None, "needs sdim._native"
    random.seed(1)
    np.random.seed(1)
    out = {}
    q2 = Program(to_sdim(build(Spec("surface", 11, d=2))))
    out["frame q2 L11 65536 auto"] = best(lambda: q2.sample_detectors(65536, dtype="auto"), reps)
    out["frame q2 L11 65536 bit_packed"] = best(lambda: q2.sample_detectors(65536, bit_packed=True), reps)
    q3c = to_sdim(build(Spec("surface", 7, d=3)))
    q3 = Program(q3c)
    out["frame q3 L7 32768"] = best(lambda: q3.sample_detectors(32768), reps)
    q5 = Program(to_sdim(build(Spec("surface", 5, d=5))))
    out["frame q5 L5 16384"] = best(lambda: q5.sample_detectors(16384), reps)
    dem = DetectorErrorModel.from_circuit(q3c)
    out["dem q3 L7 100000"] = best(lambda: dem.sample(100000, seed=7), reps)
    small = Program(to_sdim(build(Spec("surface", 3, d=3))))
    out["tableau q3 L3 64"] = best(lambda: small.sample_measurements(64, method="tableau"), reps)
    tiny = Circuit(2, 2)
    tiny.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
    tiny.add_gates("M", [0, 1])
    tiny.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    tp = Program(tiny)

    def calls():
        for _ in range(2000):
            tp.sample_detectors(1)
    out["2000 calls sample_detectors(1)"] = best(calls, reps)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
