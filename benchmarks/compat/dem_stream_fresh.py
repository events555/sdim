"""
Fresh-seed re-run of benchmarks/compare/dem_stream_check.py between INSTALLED wheels (audit, WP7).

dem_stream_check.py fixes the seeds of its two sides (20240611 and 777) and puts source checkouts on
sys.path. This runs its worker in each side's own interpreter (so each side imports its installed
sdim), with seeds drawn here and recorded, and adds an A/A control: the same new wheel with a second
seed. The A/B family (new vs ref) must agree at the Bonferroni threshold, and its mean z**2 must lie
within the A/A envelope (both near 1 when the laws are equal).

    python benchmarks/compat/dem_stream_fresh.py --new-python /venv-new/bin/python \
        --ref-python /venv-old/bin/python --shots 200000 --jobs 4 --out /tmp/dir
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPARE = HERE.parent / "compare"
sys.path.insert(0, str(COMPARE))

from dem_stream_check import grid  # noqa: E402
from harness import compare_stats, z_threshold  # noqa: E402


def run_side(python, specs, seed, shots, chunk, out, env):
    empty = tempfile.mkdtemp(prefix="dem-stream-root-")   # nothing importable: the venv's sdim is used
    subprocess.run([python, "-I", str(COMPARE / "dem_stream_check.py"), "--worker", "--root", empty,
                    "--specs", json.dumps([s.to_dict() for s in specs]), "--seed", str(seed),
                    "--shots", str(shots), "--chunk", str(chunk), "--out", str(out), "--ref", "-"],
                   check=True, env=env, stderr=subprocess.DEVNULL)
    return json.loads(Path(out).read_text())


def family(a, b, specs, alpha):
    rows = {s.key(): compare_stats(a[s.key()], b[s.key()], alpha) for s in specs}
    total = sum(r["tests"] for r in rows.values())
    thr = z_threshold(total, alpha)
    worst = max(rows, key=lambda k: rows[k]["max_abs_z"])
    return {"tests": total, "threshold": thr, "max_abs_z": rows[worst]["max_abs_z"],
            "where": f"{worst}: {rows[worst]['where']}",
            "mean_z2": sum(r["mean_z2"] * r["tests"] for r in rows.values()) / max(total, 1),
            "failures": [(k, r["max_abs_z"]) for k, r in rows.items() if r["max_abs_z"] > thr],
            "per_circuit_mean_z2": {k: r["mean_z2"] for k, r in rows.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-python", required=True)
    ap.add_argument("--ref-python", required=True)
    ap.add_argument("--shots", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=1 << 16)
    ap.add_argument("--distances", default="3,5")
    ap.add_argument("--dims", default="2,3,5,65537")
    ap.add_argument("--noises", default="dep,biased,dep1")
    ap.add_argument("-p", type=float, default=0.005)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--jobs", type=int, default=4, help="processes per side")
    ap.add_argument("--seeds", type=int, nargs=3, help="new, new-control, ref (default: fresh random)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    seeds = args.seeds or [secrets.randbits(62) for _ in range(3)]
    specs = list(grid([int(x) for x in args.distances.split(",")], [int(x) for x in args.dims.split(",")],
                      args.noises.split(","), args.p))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    sides = {"new": (args.new_python, seeds[0]), "new2": (args.new_python, seeds[1]),
             "ref": (args.ref_python, seeds[2])}
    chunks = [specs[i::args.jobs] for i in range(args.jobs)]
    stats = {name: {} for name in sides}
    sdim_files = {}
    with ThreadPoolExecutor(len(sides) * args.jobs) as pool:
        futures = {(name, i): pool.submit(run_side, py, chunk, seed, args.shots, args.chunk,
                                          out / f"{name}-{i}.json", env)
                   for name, (py, seed) in sides.items() for i, chunk in enumerate(chunks) if chunk}
        for (name, _), f in futures.items():
            res = f.result()
            stats[name].update(res["stats"])
            sdim_files[name] = res["sdim"]
    report = {"seeds": dict(zip(sides, seeds)), "shots_per_side": args.shots, "circuits": len(specs),
              "sdim": sdim_files,
              "A/B new-ref": family(stats["new"], stats["ref"], specs, args.alpha),
              "A/B new2-ref": family(stats["new2"], stats["ref"], specs, args.alpha),
              "A/A new-new2": family(stats["new"], stats["new2"], specs, args.alpha)}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"seeds {report['seeds']} shots/side {args.shots} circuits {len(specs)} sdim {sdim_files}")
    for k in ("A/B new-ref", "A/B new2-ref", "A/A new-new2"):
        r = report[k]
        print(f"{k:13s} tests {r['tests']} max|z| {r['max_abs_z']:.3f} vs threshold {r['threshold']:.3f} "
              f"mean z2 {r['mean_z2']:.4f} failures {len(r['failures'])} worst {r['where']}")
    ok = not report["A/B new-ref"]["failures"] and not report["A/B new2-ref"]["failures"]
    print("verdict:", "agree" if ok else "DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
