"""
Times the frame sampler and the DEM sampler per shot, packed and unpacked, against stim and xtim.

Each tool runs in its own Python (stim and xtim live in their own environments), so the script is
run once per tool and prints one JSON line per measurement:

    python benchmarks/bench_packed_sampling.py --tool sdim --q 2 --d 5,11,21
    /root/venv-stim/bin/python benchmarks/bench_packed_sampling.py --tool stim --d 5,11,21
    /root/venv-xtim/bin/python benchmarks/bench_packed_sampling.py --tool xtim --d 5,11,21

Here q is the qudit dimension and d the code distance. The circuits are the rotated surface code
memory circuits of `compare/circuits.py` (d rounds, dep noise with p = 0.001, as in the stim suite
of the comparison). A step is called once untimed, its batch then grows until one call takes about
`--target` seconds, and `--repeats` calls of that batch give the median, minimum and maximum time
per shot. Run it with NUMBA_NUM_THREADS=1 (and the other thread variables at 1) for single-thread
numbers.

Steps:
- sdim: `frame` (`Program.sample_detectors(n, dtype="auto")`), `frame_int64` (the same on the
  int64 frame kernel, with the packed kernels turned off), `frame_packed`
  (`sample_detectors(n, bit_packed=True)`), `frame_dem` and `frame_dem_packed` (the same two with
  `method="dem"`, the fast walk of the DEM sampler), `dem` (`compile_sampler(dtype="auto").sample(n)`),
  `dem_packed` (`sample(n, bit_packed=True)`), and `dem_fast` and `dem_fast_packed` (the same two
  from `compile_sampler(dtype="auto", fast=True)`).
- stim: `frame` (`compile_detector_sampler().sample(n, separate_observables=True)`),
  `frame_packed` (the same with `bit_packed=True`), `dem` and `dem_packed`
  (`dem.compile_sampler().sample(n, bit_packed=...)`).
- xtim: `frame_packed` (`compile_twirl_sampler(text, selfcheck=0, decisions=False).sample(n)`, whose
  output is bit-packed), `frame` (the same plus `numpy.unpackbits` to one byte per value) and
  `dem_packed` (`XdemSampler(text).sample(n, status=False, compute_cspace=False)`).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))

from circuits import Spec, build, to_stim_text  # noqa: E402


def per_shot(sample, target: float, repeats: int, min_shots: int = 64, min_batch: int = 1024,
             max_shots: int = 1 << 24) -> dict:
    """
    Median, min and max seconds per shot of sample(n), at a batch of at least `min_batch` shots
    that takes about `target` seconds. Two untimed calls come first: sdim's frame sampler keeps
    its set-up on the program from the second call on.
    """
    sample(min_shots)
    sample(min_shots)
    n = min_shots
    while True:
        t = time.perf_counter()
        sample(n)
        elapsed = time.perf_counter() - t
        if (elapsed >= target and n >= min_batch) or n >= max_shots:
            break
        n = min(max_shots, max(2 * n, int(n * min(target / max(elapsed, 1e-6), 16))))
    values = []
    for _ in range(repeats):
        t = time.perf_counter()
        sample(n)
        values.append((time.perf_counter() - t) / n)
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "shots": n}


def sdim_steps(spec: Spec, steps: list[str]):
    import random

    import numpy as np

    from adapters.sdim_adapter import to_sdim
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    random.seed(1)
    np.random.seed(1)
    circuit = to_sdim(build(spec))
    program = Program(circuit)
    import sdim.program

    def unpacked_kernel(n):
        sdim.program._PACKED_FRAME = False
        try:
            return program.sample_detectors(n, dtype="auto")
        finally:
            sdim.program._PACKED_FRAME = True

    calls = {
        "frame_int64": unpacked_kernel,
        "frame": lambda n: program.sample_detectors(n, dtype="auto"),
        "frame_packed": lambda n: program.sample_detectors(n, bit_packed=True),
        "frame_dem": lambda n: program.sample_detectors(n, dtype="auto", method="dem"),
        "frame_dem_packed": lambda n: program.sample_detectors(n, bit_packed=True, method="dem"),
    }
    if any(s.startswith("dem") for s in steps):
        dem = DetectorErrorModel.from_circuit(circuit)
        sampler = dem.compile_sampler(1, dtype="auto")
        fast = dem.compile_sampler(1, dtype="auto", fast=True)
        calls["dem"] = lambda n: sampler.sample(n)
        calls["dem_packed"] = lambda n: sampler.sample(n, bit_packed=True)
        calls["dem_fast"] = lambda n: fast.sample(n)
        calls["dem_fast_packed"] = lambda n: fast.sample(n, bit_packed=True)
    return calls


def stim_steps(spec: Spec, steps: list[str]):
    import stim
    circuit = stim.Circuit(to_stim_text(build(spec)))
    frame = circuit.compile_detector_sampler(seed=1)
    calls = {
        "frame": lambda n: frame.sample(n, separate_observables=True),
        "frame_packed": lambda n: frame.sample(n, separate_observables=True, bit_packed=True),
    }
    if any(s.startswith("dem") for s in steps):
        dem = circuit.detector_error_model().compile_sampler(seed=1)
        calls["dem"] = lambda n: dem.sample(n)
        calls["dem_packed"] = lambda n: dem.sample(n, bit_packed=True)
    return calls


def xtim_steps(spec: Spec, steps: list[str]):
    import numpy as np
    import xtim
    ir = build(spec)
    text = to_stim_text(ir)
    frame = xtim.compile_twirl_sampler(text, selfcheck=0, decisions=False)
    seed = [10_000]

    def packed(n):
        seed[0] += 1
        return frame.sample(n, seed=seed[0], threads=1)

    def unpacked(n):
        dets, obs = packed(n)
        return (np.unpackbits(dets, axis=1, bitorder="little", count=ir.num_detectors),
                np.unpackbits(obs, axis=1, bitorder="little", count=ir.num_observables))

    calls = {"frame": unpacked, "frame_packed": packed}
    if any(s.startswith("dem") for s in steps):
        dem = xtim.XdemSampler(xtim.Circuit(text).detector_error_model_text())

        def dem_packed(n):
            seed[0] += 1
            return dem.sample(n, seed=seed[0], threads=1, status=False, compute_cspace=False)

        calls["dem_packed"] = dem_packed
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--tool", choices=("sdim", "stim", "xtim"), required=True)
    parser.add_argument("--q", default="2", help="qudit dimensions, comma separated (sdim only)")
    parser.add_argument("--d", default="5,11,21", help="code distances, comma separated")
    parser.add_argument("--steps", default="frame,frame_packed,dem,dem_packed")
    parser.add_argument("--family", default="surface")
    parser.add_argument("--unrotated", action="store_true")
    parser.add_argument("--target", type=float, default=0.3)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    steps = args.steps.split(",")
    qs = [int(q) for q in args.q.split(",")] if args.tool == "sdim" else [2]
    make = {"sdim": sdim_steps, "stim": stim_steps, "xtim": xtim_steps}[args.tool]
    for q in qs:
        for d in (int(x) for x in args.d.split(",")):
            spec = Spec(args.family, d, d=q, rotated=not args.unrotated)
            calls = make(spec, steps)
            for step in steps:
                if step not in calls:
                    continue
                if args.tool == "sdim" and step.endswith("_packed") and q != 2:
                    continue
                result = per_shot(calls[step], args.target, args.repeats)
                print(json.dumps({"tool": args.tool, "q": q, "d": d, "step": step, **result,
                                  "load": os.getloadavg()[0]}), flush=True)


if __name__ == "__main__":
    main()
