"""
DEM sampling speed of sdim, stim and xtim (and QuickQudits at q > 2), one fresh process per cell.

    python benchmarks/bench_dem_sampling.py --tools sdim,stim,xtim --codes repetition,rotated,unrotated \
        --distances 3,5,11,17,25 --q 2 --python stim=/root/venv-stim/bin/python \
        --python xtim=/root/venv-xtim/bin/python

Each cell builds the memory circuit of `benchmarks/compare/circuits.py` (noise "dep", d rounds at
code distance d, p = 0.001 unless --p), its detector error model in the tool, and the tool's
compiled DEM sampler, then times `sample(n)` after a warm-up: the median of --repeats calls of
about --seconds each, in microseconds per shot. Forms, like for like:

* unpacked: one byte per detector and observable. sdim `sample(n)` with dtype="auto" (uint8 at
  q = 2), stim `sample(n)` (bool), xtim `sample(n)` then `numpy.unpackbits` (xtim returns packed
  bytes only).
* packed: 8 detectors per byte, least significant bit first. sdim `sample(n, bit_packed=True)`,
  stim `sample(n, bit_packed=True)`, xtim `sample(n)`.

QuickQudits (tool "quickqudits", q > 2, unpacked only) has no detector error model: it times
QuickQudits' Pauli frame sampler `Tableau.sample_measurements_noisy_pf` on the circuit plus
`circuits.detector_values` (as benchmarks/compare's quickqudits adapter does), which is not like for
like. It needs the circuit form QuickQudits runs, `--noise dep1 --fresh`; give the other tools the
same options to time them on that circuit.

A cell runs as `python THIS --cell TOOL CODE DISTANCE Q FORM` in the tool's interpreter and prints
one JSON line.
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


def _spec(code: str, distance: int, q: int, p: float, noise: str = "dep", fresh: bool = False):
    from circuits import Spec
    family = "repetition" if code == "repetition" else "surface"
    return Spec(family=family, L=distance, d=q, rotated=code != "unrotated", noise=noise, p=p,
                fresh_ancillas=fresh)


def _sampler(tool: str, ir, form: str, seed: int):
    """(draw(n), detectors, observables) for one tool."""
    import numpy as np
    from circuits import to_stim_text
    if tool == "sdim":
        from sdim_adapter import to_sdim
        from sdim.dem import DetectorErrorModel
        dem = DetectorErrorModel.from_circuit(to_sdim(ir))
        s = dem.compile_sampler(seed, dtype="auto")
        packed = form == "packed"
        return (lambda n: s.sample(n, bit_packed=packed)), dem.num_detectors, dem.num_observables
    if tool == "stim":
        import stim
        dem = stim.Circuit(to_stim_text(ir)).detector_error_model()
        s = dem.compile_sampler(seed=seed)
        packed = form == "packed"
        return (lambda n: s.sample(n, bit_packed=packed)), dem.num_detectors, dem.num_observables
    if tool == "xtim":
        import xtim
        s = xtim.XdemSampler(xtim.Circuit(to_stim_text(ir)).detector_error_model_text())
        seeds = iter(range(seed, 1 << 62))
        nd, no = ir.num_detectors, ir.num_observables

        def packed_draw(n):
            return s.sample(n, seed=next(seeds), threads=1, status=False, compute_cspace=False)

        if form == "packed":
            return packed_draw, nd, no

        def unpacked_draw(n):
            det, obs = packed_draw(n)[:2]
            return (np.unpackbits(det, axis=1, bitorder="little", count=nd),
                    np.unpackbits(obs, axis=1, bitorder="little", count=no))
        return unpacked_draw, nd, no
    if tool == "quickqudits":
        if form != "unpacked":
            raise ValueError("quickqudits: unpacked only")
        import quickqudits as qq
        from circuits import detector_values
        from quickqudits_adapter import check_translation, to_qq
        qc = to_qq(ir)
        check_translation(ir, qc)
        rng = np.random.default_rng(seed)
        rec = np.asarray(ir.record_qudit)

        def qq_draw(n):
            out = qq.Tableau(ir.num_qudits, ir.d).sample_measurements_noisy_pf(qc, n, rng=rng)
            return detector_values(ir, out[:, rec])
        return qq_draw, ir.num_detectors, ir.num_observables
    raise ValueError(tool)


def cell(tool: str, code: str, distance: int, q: int, form: str, p: float, seconds: float, repeats: int,
         noise: str = "dep", fresh: bool = False) -> dict:
    from circuits import build
    ir = build(_spec(code, distance, q, p, noise, fresh))
    draw, _, _ = _sampler(tool, ir, form, 12345)
    draw(1000)
    t = time.perf_counter()
    draw(1024)
    per = max(time.perf_counter() - t, 1e-7) / 1024
    n = int(min(max(seconds / per, 1024), 1 << 22))
    draw(n)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        draw(n)
        times.append(time.perf_counter() - t)
    us = [1e6 * x / n for x in times]
    return {"tool": tool, "code": code, "distance": distance, "q": q, "form": form, "noise": noise,
            "fresh": fresh, "shots": n,
            "us_per_shot": statistics.median(us), "min": min(us), "max": max(us)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cell", nargs=5, metavar=("TOOL", "CODE", "DISTANCE", "Q", "FORM"))
    ap.add_argument("--tools", default="sdim,stim,xtim")
    ap.add_argument("--codes", default="repetition,rotated,unrotated")
    ap.add_argument("--distances", default="3,5,11,17,25")
    ap.add_argument("--q", default="2")
    ap.add_argument("--forms", default="unpacked,packed")
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--noise", default="dep", help="noise model of benchmarks/compare/circuits.py")
    ap.add_argument("--fresh", action="store_true", help="the fresh_ancillas=True circuit form")
    ap.add_argument("--seconds", type=float, default=0.2, help="target seconds per timed call")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--json", help="append the results to this JSON-lines file")
    args = ap.parse_args(argv)
    if args.cell:
        tool, code, distance, q, form = args.cell
        print(json.dumps(cell(tool, code, int(distance), int(q), form, args.p, args.seconds, args.repeats,
                              args.noise, args.fresh)))
        return 0
    pythons = dict(x.split("=", 1) for x in args.python)
    rows = []
    for q in map(int, args.q.split(",")):
        for code in args.codes.split(","):
            for distance in map(int, args.distances.split(",")):
                for form in args.forms.split(","):
                    for tool in args.tools.split(","):
                        if tool in ("stim", "xtim") and q != 2:
                            continue
                        if tool == "quickqudits" and (q == 2 or form != "unpacked"):
                            continue
                        cmd = [pythons.get(tool, sys.executable), os.path.abspath(__file__), "--cell", tool, code,
                               str(distance), str(q), form, "--p", str(args.p), "--seconds", str(args.seconds),
                               "--repeats", str(args.repeats), "--noise", args.noise] + (["--fresh"] if args.fresh else [])
                        proc = subprocess.run(cmd, capture_output=True, text=True)
                        if proc.returncode:
                            print(f"{tool} {code} {distance} {q} {form}: FAILED\n{proc.stderr[-2000:]}",
                                  file=sys.stderr)
                            continue
                        r = json.loads(proc.stdout.strip().splitlines()[-1])
                        rows.append(r)
                        print(f"{tool:5s} {code:10s} d={distance:<3d} q={q:<3d} {form:8s} "
                              f"{r['us_per_shot']:9.4f} us/shot  ({r['min']:.4f}..{r['max']:.4f}, n={r['shots']})",
                              flush=True)
                        if args.json:
                            with open(args.json, "a") as f:
                                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
