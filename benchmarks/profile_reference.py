"""
Times the comparison's steps of one tool on this machine, through that tool's adapter.

`profile_steps.py` splits sdim's time on one machine. The factors against another tool need
that tool's time on the same machine, which this script gives: it runs the adapter's own step
functions (the same calls, the same `time_call` and `time_per_shot` rules) in one process, in the
harness order, single-threaded, and prints one JSON object with the median, minimum, maximum and
first call of each step.

Example:
    python benchmarks/profile_reference.py stim --q 2 --d 11
    python benchmarks/profile_reference.py sdim --q 3 --d 5 --noise biased
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))

STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
         "decoder_compile", "decode"]
EXTRA = {"stim": ["frame_sample_unpacked", "dem_sample_unpacked"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tool", choices=("stim", "sdim"))
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--family", default="surface")
    ap.add_argument("--unrotated", action="store_true")
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--p", type=float, default=0.001)
    args = ap.parse_args()
    from circuits import Spec
    from harness import Context, Settings
    adapter = importlib.import_module(f"{args.tool}_adapter")
    spec = Spec(args.family, args.d, d=args.q, rotated=not args.unrotated, noise=args.noise, p=args.p)
    ctx = Context(spec, Settings())
    out = {"tool": args.tool, "q": args.q, "d": args.d, "family": args.family, "noise": args.noise,
           "steps": {}}
    for step in STEPS + EXTRA.get(args.tool, []):
        r = adapter.STEPS[step].run(ctx)
        v = r["values"]
        out["steps"][step] = {"first": r.get("first"), "median": statistics.median(v), "min": min(v),
                              "max": max(v), "shots": r.get("shots"), "unit": r["unit"]}
    json.dump(out, sys.stdout)
    print()


if __name__ == "__main__":
    main()
