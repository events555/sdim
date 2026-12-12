"""Per-shot frame (circuit) sampling time of sdim, stim and xtim on the comparison's memory circuits.

    python benchmarks/bench_frame_scale.py --runs 5 --codes rotated,unrotated,repetition \
        --distances 3,5,11,17,25 --qs 2 --tools sdim,stim,xtim \
        --python sdim=/path/bin/python --python stim=/root/venv-stim/bin/python \
        --python xtim=/root/venv-xtim/bin/python

Every cell runs `--runs` times, each in a fresh process (one tool, one circuit). A process warms
the sampler, grows the batch until two calls in a row at the same size take `--target` seconds
(a first call may build caches), and reports the median of five more calls in microseconds per
shot. The table gives the median over the processes. Here q is the
qudit dimension and d the code distance (rounds = d).

Output forms, timed separately because they cost differently:

- unpacked: one byte per detector and per observable (sdim `dtype="auto"` uint8, stim's
  `sample(n, separate_observables=True)` bool, xtim's packed sample followed by
  `numpy.unpackbits`).
- packed: stim's b8 form, ceil(n / 8) bytes per shot (sdim and stim `bit_packed=True`, xtim's
  native output). sdim packs at q = 2 only.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _spec(code, distance, q):
    sys.path.insert(0, str(HERE / "compare"))
    from circuits import Spec, build
    family = "repetition" if code == "repetition" else "surface"
    return build(Spec(family, distance, d=q, p=0.001, rotated=(code != "unrotated")))


def _sampler(tool, ir, form, seed):
    import numpy as np
    if tool == "sdim":
        sys.path.insert(0, str(HERE / "compare"))
        import random

        from adapters.sdim_adapter import to_sdim

        from sdim import Program
        program = Program(to_sdim(ir))
        random.seed(seed)
        np.random.seed(seed)
        packed = form == "packed"
        return lambda n: program.sample_detectors(n, dtype="auto", bit_packed=packed)
    from circuits import to_stim_text
    text = to_stim_text(ir)
    if tool == "stim":
        import stim
        sampler = stim.Circuit(text).compile_detector_sampler(seed=seed)
        packed = form == "packed"
        return lambda n: sampler.sample(n, separate_observables=True, bit_packed=packed)
    import xtim
    sampler = xtim.compile_twirl_sampler(text, selfcheck=0, decisions=False)
    state = {"seed": seed}
    dets, obs = ir.num_detectors, ir.num_observables

    def run(n):
        state["seed"] += 1
        out = sampler.sample(n, seed=state["seed"], threads=1)
        if form == "unpacked":
            out = (np.unpackbits(out[0], axis=1, bitorder="little", count=dets),
                   np.unpackbits(out[1], axis=1, bitorder="little", count=obs))
        return out
    return run


def cell(tool, code, distance, q, form, target, seed):
    ir = _spec(code, distance, q)
    sample = _sampler(tool, ir, form, seed)
    sample(256)
    n, last = 256, None
    while True:
        t = time.perf_counter()
        sample(n)
        elapsed = time.perf_counter() - t
        if n >= 1 << 20 or (elapsed >= target and n == last):
            break
        last = n
        if elapsed >= target:
            continue            # once more: a first call at a size may build caches
        n = min(1 << 20, max(2 * n, int(n * min(target / max(elapsed, 1e-6), 16))))
    values = []
    for _ in range(5):
        t = time.perf_counter()
        sample(n)
        values.append((time.perf_counter() - t) / n * 1e6)
    return {"us_per_shot": statistics.median(values), "shots": n, "dets": ir.num_detectors}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", help=argparse.SUPPRESS)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--codes", default="rotated,unrotated,repetition")
    ap.add_argument("--distances", default="3,5,11,17,25")
    ap.add_argument("--qs", default="2")
    ap.add_argument("--tools", default="sdim,stim,xtim")
    ap.add_argument("--forms", default="unpacked,packed")
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--json", help="append every process result to this file")
    args = ap.parse_args()
    if args.cell:
        tool, code, distance, q, form = args.cell.split(":")
        print(json.dumps(cell(tool, code, int(distance), int(q), form, args.target, args.seed)))
        return
    pythons = dict(p.split("=", 1) for p in args.python)
    rows = []
    for q in map(int, args.qs.split(",")):
        for code in args.codes.split(","):
            for distance in map(int, args.distances.split(",")):
                for tool in args.tools.split(","):
                    if tool != "sdim" and q != 2:
                        continue
                    for form in args.forms.split(","):
                        if tool == "sdim" and form == "packed" and q != 2:
                            continue
                        values = []
                        for _ in range(args.runs):
                            env = dict(os.environ)
                            env.setdefault("OMP_NUM_THREADS", "1")
                            env.setdefault("NUMBA_NUM_THREADS", "1")
                            out = subprocess.run(
                                [pythons.get(tool, sys.executable), "-I", str(Path(__file__).resolve()),
                                 "--cell", f"{tool}:{code}:{distance}:{q}:{form}", "--target", str(args.target),
                                 "--seed", str(args.seed)],
                                check=False, capture_output=True, text=True, env=env, cwd="/")
                            if out.returncode:
                                raise RuntimeError(out.stderr[-2000:])
                            values.append(json.loads(out.stdout.strip().splitlines()[-1])["us_per_shot"])
                        row = {"tool": tool, "code": code, "d": distance, "q": q, "form": form,
                               "median_us": statistics.median(values), "runs": values}
                        rows.append(row)
                        print(f"{code:10s} d={distance:<3d} q={q} {tool:5s} {form:8s} "
                              f"{row['median_us']:10.3f} us/shot  {[round(v, 3) for v in values]}", flush=True)
                        if args.json:
                            with open(args.json, "a") as f:
                                f.write(json.dumps(row) + "\n")
    for q in map(int, args.qs.split(",")):
        for code in args.codes.split(","):
            for tool in args.tools.split(","):
                for form in args.forms.split(","):
                    pts = [(r["d"], r["median_us"]) for r in rows
                           if (r["q"], r["code"], r["tool"], r["form"]) == (q, code, tool, form)]
                    big = [(math.log(a), math.log(b)) for a, b in pts if a >= 11]
                    if len(big) >= 2:
                        n = len(big)
                        mx, my = sum(x for x, _ in big) / n, sum(y for _, y in big) / n
                        slope = sum((x - mx) * (y - my) for x, y in big) / sum((x - mx) ** 2 for x, _ in big)
                        print(f"exponent q={q} {code:10s} {tool:5s} {form:8s} d^{slope:.2f} (fit over d >= 11)")


if __name__ == "__main__":
    main()
