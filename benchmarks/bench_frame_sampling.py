"""
Circuit (frame) sampling speed of sdim, stim and xtim, one fresh process per cell.

    python benchmarks/bench_frame_sampling.py --tools sdim,stim,xtim --codes repetition,rotated,unrotated \
        --distances 3,5,7,11,17 --python stim=/root/venv-stim/bin/python \
        --python xtim=/root/venv-xtim/bin/python

Each cell builds the q = 2 memory circuit of `benchmarks/compare/circuits.py` (d rounds at code
distance d, p = 0.001 unless --p, noise --noise), compiles the tool's circuit sampler, and times
`sample(n)` after a warm-up: the median of --repeats calls of about --seconds each, in
microseconds per shot. Kinds:

* detectors: sdim `Program(circuit).sample_detectors(n, dtype="auto")`, stim
  `compile_detector_sampler().sample(n, separate_observables=True)`, xtim
  `compile_twirl_sampler(text, selfcheck=0, decisions=False).sample(n, seed, threads=1)` (the
  sampler of the comparison's xtim adapter).
* measurements: sdim `Program(circuit).sample_measurements(n, dtype="auto")`, stim
  `compile_sampler().sample(n)`. xtim serves no measurement records.

Forms, like for like: unpacked is one byte per value (xtim then `numpy.unpackbits`, as it returns
packed bytes only); packed is 8 values per byte, least significant bit first (`bit_packed=True`).

A cell runs as `python THIS --cell TOOL KIND CODE DISTANCE FORM` in the tool's interpreter and
prints one JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))


def _spec(code: str, distance: int, noise: str, p: float):
    from circuits import Spec
    family = "repetition" if code == "repetition" else "surface"
    return Spec(family=family, L=distance, d=2, rotated=code != "unrotated", noise=noise, p=p)


def _sampler(tool: str, kind: str, ir, form: str, seed: int):
    """draw(n) for one tool."""
    import numpy as np
    from circuits import to_stim_text
    packed = form == "packed"
    if tool == "sdim":
        from sdim import Program
        from sdim_adapter import to_sdim
        np.random.seed(seed)
        program = Program(to_sdim(ir))
        if kind == "detectors":
            return lambda n: program.sample_detectors(n, dtype="auto", bit_packed=packed)
        return lambda n: program.sample_measurements(n, dtype="auto", bit_packed=packed)
    if tool == "stim":
        import stim
        c = stim.Circuit(to_stim_text(ir))
        if kind == "detectors":
            s = c.compile_detector_sampler(seed=seed)
            return lambda n: s.sample(n, separate_observables=True, bit_packed=packed)
        s = c.compile_sampler(seed=seed)
        return lambda n: s.sample(n, bit_packed=packed)
    if tool == "xtim":
        import xtim
        if kind != "detectors":
            raise ValueError("xtim serves no measurement records")
        s = xtim.compile_twirl_sampler(to_stim_text(ir), selfcheck=0, decisions=False)
        seeds = iter(range(seed, 1 << 62))
        nd, no = ir.num_detectors, ir.num_observables

        def packed_draw(n):
            return s.sample(n, seed=next(seeds), threads=1)

        if packed:
            return packed_draw

        def unpacked_draw(n):
            det, obs = packed_draw(n)[:2]
            return (np.unpackbits(det, axis=1, bitorder="little", count=nd),
                    np.unpackbits(obs, axis=1, bitorder="little", count=no))
        return unpacked_draw
    raise ValueError(tool)


def cell(tool: str, kind: str, code: str, distance: int, form: str, noise: str, p: float, seconds: float,
         repeats: int) -> dict:
    from circuits import build
    ir = build(_spec(code, distance, noise, p))
    draw = _sampler(tool, kind, ir, form, 12345)
    draw(1000)
    m = 1024
    while True:
        # The second call of a size: the first may hold one-time work for that size.
        dt = float("inf")
        for _ in range(2):
            t = time.perf_counter()
            draw(m)
            dt = min(dt, time.perf_counter() - t)
        if dt > 0.05 or m >= 1 << 22:
            break
        m *= 4
    n = int(min(max(seconds * m / max(dt, 1e-7), 1024), 1 << 22))
    draw(n)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        draw(n)
        times.append(time.perf_counter() - t)
    us = [1e6 * x / n for x in times]
    return {"tool": tool, "kind": kind, "code": code, "distance": distance, "form": form, "noise": noise,
            "shots": n, "us_per_shot": statistics.median(us), "min": min(us), "max": max(us)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cell", nargs=5, metavar=("TOOL", "KIND", "CODE", "DISTANCE", "FORM"))
    ap.add_argument("--tools", default="sdim,stim,xtim")
    ap.add_argument("--kinds", default="detectors,measurements")
    ap.add_argument("--codes", default="repetition,rotated,unrotated")
    ap.add_argument("--distances", default="3,5,7,11,17")
    ap.add_argument("--forms", default="unpacked,packed")
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--seconds", type=float, default=0.2, help="target seconds per timed call")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--json", help="append the results to this JSON-lines file")
    args = ap.parse_args(argv)
    if args.cell:
        tool, kind, code, distance, form = args.cell
        print(json.dumps(cell(tool, kind, code, int(distance), form, args.noise, args.p, args.seconds,
                              args.repeats)))
        return 0
    pythons = dict(x.split("=", 1) for x in args.python)
    for kind in args.kinds.split(","):
        for code in args.codes.split(","):
            for distance in map(int, args.distances.split(",")):
                for form in args.forms.split(","):
                    for tool in args.tools.split(","):
                        if tool == "xtim" and kind != "detectors":
                            continue
                        cmd = [pythons.get(tool, sys.executable), os.path.abspath(__file__), "--cell", tool, kind,
                               code, str(distance), form, "--noise", args.noise, "--p", str(args.p),
                               "--seconds", str(args.seconds), "--repeats", str(args.repeats)]
                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        if proc.returncode:
                            print(f"{tool} {kind} {code} {distance} {form}: FAILED\n{proc.stderr[-2000:]}",
                                  file=sys.stderr)
                            continue
                        r = json.loads(proc.stdout.strip().splitlines()[-1])
                        print(f"{tool:5s} {kind:12s} {code:10s} d={distance:<3d} {form:8s} "
                              f"{r['us_per_shot']:9.4f} us/shot  ({r['min']:.4f}..{r['max']:.4f}, n={r['shots']})",
                              flush=True)
                        if args.json:
                            with open(args.json, "a") as f:
                                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
