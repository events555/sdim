"""
Checks that the frame sampler's two streams (sdim.frame_chain's chain stream and the stream it
replaced, SDIM_FRAME_CHAIN=1 and =0) sample the same distribution, by the two-proportion z-tests
of `harness.compare_stats`: every detector's and observable's non-zero rate, every pair's joint
rate and, for q > 2, every value's rate (q <= 16) and the rate of D_i + c D_j != 0 (mod q).

    python benchmarks/compare/frame_stream_check.py --shots 1000000

Each side runs in its own process with the stream chosen by SDIM_FRAME_CHAIN, sampling every
circuit of the grid with `Program.sample_detectors` from its own seed, so the two samples are
independent. All the tests of all the circuits form one family: the verdict is "agree" when no
|z| passes the Bonferroni threshold for the total number of tests at family-wise level --alpha
(default 1e-3).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

CODES = ("repetition", "rotated", "unrotated")


def grid(distances, dims, noises, p):
    sys.path.insert(0, str(HERE))
    from circuits import Spec
    for code in CODES:
        for L in distances:
            for d in dims:
                for noise in noises:
                    yield Spec(family="repetition" if code == "repetition" else "surface", L=L, d=d,
                               rotated=code != "unrotated", noise=noise, p=p)


def worker(args) -> None:
    sys.path.insert(0, args.root)
    sys.path[1:1] = [str(HERE), str(HERE / "adapters")]
    import numpy as np
    from circuits import Spec, build
    from harness import StatsAccumulator
    from sdim_adapter import to_sdim
    from sdim import Program
    import sdim
    out = {"sdim": sdim.__file__, "stream": os.environ.get("SDIM_FRAME_CHAIN", ""), "stats": {}}
    np.random.seed(args.seed)
    for spec in (Spec.from_dict(s) for s in json.loads(args.specs)):
        program = Program(to_sdim(build(spec)))
        acc = None
        left = args.shots
        t = time.perf_counter()
        while left:
            n = min(left, args.chunk)
            det, obs = program.sample_detectors(n, dtype="auto")
            if acc is None:
                acc = StatsAccumulator(det.shape[1], obs.shape[1], spec.d)
            acc.add(np.asarray(det), np.asarray(obs))
            left -= n
        out["stats"][spec.key()] = acc.to_dict()
        print(f"  {spec.key()}: {time.perf_counter() - t:.1f}s", file=sys.stderr, flush=True)
    Path(args.out).write_text(json.dumps(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO), help="the sdim checkout (default: this one)")
    ap.add_argument("--shots", type=int, default=1_000_000, help="shots per circuit and side")
    ap.add_argument("--chunk", type=int, default=1 << 16, help="shots per sample call")
    ap.add_argument("--distances", default="3,5")
    ap.add_argument("--dims", default="2,3,5,65537")
    ap.add_argument("--noises", default="dep,biased,dep1")
    ap.add_argument("-p", type=float, default=0.005, help="noise strength")
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--out", default=str(HERE / "results" / "raw" / "frame_stream_check"),
                    help="directory for the two sides' statistics (not kept in the repository)")
    ap.add_argument("--report", default=str(HERE / "results" / "frame_stream_check.json"),
                    help="the verdict and every circuit's test summary")
    # Internal: one side.
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--specs", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        worker(args)
        return 0

    sys.path.insert(0, str(HERE))
    from harness import compare_stats, z_threshold
    specs = list(grid([int(x) for x in args.distances.split(",")], [int(x) for x in args.dims.split(",")],
                      args.noises.split(","), args.p))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sides = {}
    for name, flag, seed in (("chain", "1", 20261217), ("previous", "0", 777)):
        path = out / f"{name}.json"
        print(f"{name}: SDIM_FRAME_CHAIN={flag}", file=sys.stderr, flush=True)
        env = dict(os.environ, SDIM_FRAME_CHAIN=flag)
        subprocess.run([sys.executable, "-I", __file__, "--worker", "--root", str(Path(args.root).resolve()),
                        "--specs", json.dumps([s.to_dict() for s in specs]), "--seed", str(seed),
                        "--shots", str(args.shots), "--chunk", str(args.chunk), "--out", str(path)],
                       check=True, env=env)
        sides[name] = json.loads(path.read_text())
    rows = {}
    for spec in specs:
        k = spec.key()
        rows[k] = compare_stats(sides["chain"]["stats"][k], sides["previous"]["stats"][k], args.alpha)
    total = sum(r["tests"] for r in rows.values())
    threshold = z_threshold(total, args.alpha)
    worst_key = max(rows, key=lambda k: rows[k]["max_abs_z"])
    by_kind = {}
    for r in rows.values():
        for kind, m in r["tests_by_kind"].items():
            by_kind[kind] = by_kind.get(kind, 0) + m
    failures = [(k, r["max_abs_z"], r["where"]) for k, r in rows.items() if r["max_abs_z"] > threshold]
    report = {
        "verdict": "agree" if not failures else "differ",
        "circuits": len(rows), "shots_per_side": args.shots, "tests": total, "tests_by_kind": by_kind,
        "alpha": args.alpha, "threshold": threshold, "max_abs_z": rows[worst_key]["max_abs_z"],
        "where": f"{worst_key}: {rows[worst_key]['where']}", "failures": failures,
        "mean_z2": sum(r["mean_z2"] * r["tests"] for r in rows.values()) / max(total, 1),
        "streams": {name: s["stream"] for name, s in sides.items()}, "per_circuit": rows,
    }
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    for k, r in rows.items():
        print(f"{k:42s} tests {r['tests']:7d}  max|z| {r['max_abs_z']:.2f}  mean z2 {r['mean_z2']:.3f}")
    print(f"{report['verdict']}: {len(rows)} circuits, {args.shots} shots per side, {total} tests {by_kind}, "
          f"max |z| {report['max_abs_z']:.3f} ({report['where']}) vs threshold {threshold:.3f} "
          f"(family-wise {args.alpha:g}), mean z2 {report['mean_z2']:.4f}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
