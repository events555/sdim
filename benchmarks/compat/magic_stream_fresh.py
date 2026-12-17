"""
Fresh-seed check that sdim.magic's sampler draws the same law in two installed wheels (audit, WP7).

43ab3c2 changed the seeded stream of sdim.magic's sampler. Its evidence (q = 3, 5; 360 tests) has
no committed script. This one samples the verification circuits of tests/test_magic_chains.py (the
circuits of the frozen digests, more rounds too) in each side's interpreter with fresh seeds, and
compares them with benchmarks/compare/harness.compare_stats: A/B (new vs ref) and an A/A control.

    python benchmarks/compat/magic_stream_fresh.py --new-python NEW/bin/python --ref-python OLD/bin/python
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
REPO = HERE.parent.parent
COMPARE = HERE.parent / "compare"
CASES = [(d, rounds) for d in (3, 5, 7, 65537) for rounds in (3, 6)]


def worker(seed: int, shots: int, out: str) -> None:
    root = tempfile.mkdtemp()
    os.symlink(REPO / "tests", Path(root) / "tests")    # the circuit helpers, without the source tree's sdim
    sys.path[:0] = [root, str(COMPARE)]
    import numpy as np
    import sdim
    from sdim import magic
    from harness import StatsAccumulator
    from tests.test_magic_chains import verification
    res = {"sdim": sdim.__file__, "stats": {}}
    for d, rounds in CASES:
        sampler = magic.compile_sampler(verification(d, rounds), seed=seed + d * 7 + rounds)
        acc = None
        left = shots
        while left:
            n = min(left, 1 << 15)
            det, obs = sampler.sample(n)
            det, obs = np.asarray(det), np.asarray(obs)
            if acc is None:
                acc = StatsAccumulator(det.shape[1], obs.shape[1], d)
            acc.add(det, obs)
            left -= n
        res["stats"][f"d{d}-r{rounds}"] = acc.to_dict()
    Path(out).write_text(json.dumps(res))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-python")
    ap.add_argument("--ref-python")
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs=3)
    ap.add_argument("--out", default=tempfile.mkdtemp(prefix="magic-stream-"))
    ap.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        worker(int(args.worker[0]), int(args.worker[1]), args.worker[2])
        return 0
    sys.path.insert(0, str(COMPARE))
    from harness import compare_stats, z_threshold
    seeds = args.seeds or [secrets.randbits(40) for _ in range(3)]
    sides = {"new": (args.new_python, seeds[0]), "new2": (args.new_python, seeds[1]), "ref": (args.ref_python, seeds[2])}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    def run(name):
        py, seed = sides[name]
        subprocess.run([py, "-P", __file__, "--worker", str(seed), str(args.shots), str(out / f"{name}.json")],
                       check=True, env=env)
        return json.loads((out / f"{name}.json").read_text())

    with ThreadPoolExecutor(3) as pool:
        data = dict(zip(sides, pool.map(run, sides)))
    report = {"seeds": dict(zip(sides, seeds)), "shots": args.shots, "sdim": {k: v["sdim"] for k, v in data.items()}}
    ok = True
    for a, b in (("new", "ref"), ("new2", "ref"), ("new", "new2")):
        rows = {k: compare_stats(data[a]["stats"][k], data[b]["stats"][k], args.alpha) for k in data[a]["stats"]}
        total = sum(r["tests"] for r in rows.values())
        thr = z_threshold(total, args.alpha)
        worst = max(rows, key=lambda k: rows[k]["max_abs_z"])
        mz2 = sum(r["mean_z2"] * r["tests"] for r in rows.values()) / max(total, 1)
        fails = [k for k, r in rows.items() if r["max_abs_z"] > thr]
        report[f"{a}-{b}"] = {"tests": total, "threshold": thr, "max_abs_z": rows[worst]["max_abs_z"],
                              "where": f"{worst}: {rows[worst]['where']}", "mean_z2": mz2, "failures": fails}
        print(f"{a}-{b}: tests {total} max|z| {rows[worst]['max_abs_z']:.3f} vs {thr:.3f} mean z2 {mz2:.4f} "
              f"failures {fails} worst {worst}: {rows[worst]['where']}")
        if "ref" in (a, b) and fails:
            ok = False
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print("seeds", report["seeds"], "sdim", report["sdim"])
    print("verdict:", "agree" if ok else "DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
