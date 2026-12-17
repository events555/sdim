"""
Times the comparison's build step for one tool on one circuit, as the harness times it.

The first call, one untimed warm-up and `--repeats` timed calls run in this process, and one JSON
line is printed with the first call, the median, the minimum and the maximum in seconds. Run it in
a fresh process per cell, so that the first call is the process's first.

The sdim tool is imported from `--root`, a checkout of sdim (this repository by default), so two
checkouts can be timed against each other. stim, xtim and QuickQudits are imported from the Python
that runs this script, and the circuit and its writers come from `--root`'s benchmarks/compare.

Example:
    python benchmarks/build_campaign/cell.py sdim surface 5 --q 2 --noise dep
    /path/to/venv-qq/bin/python benchmarks/build_campaign/cell.py quickqudits repetition 3 --q 3 \
        --noise dep1 --fresh-ancillas
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tool", choices=("sdim", "stim", "xtim", "quickqudits"))
    ap.add_argument("family", choices=("surface", "repetition"))
    ap.add_argument("distance", type=int)
    ap.add_argument("--q", type=int, default=2, help="the qudit dimension")
    ap.add_argument("--unrotated", action="store_true")
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--fresh-ancillas", action="store_true")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--root", default=REPOSITORY, help="the sdim checkout to time (default: this one)")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    sys.path.insert(0, os.path.join(root, "benchmarks", "compare"))
    sys.path.insert(0, os.path.join(root, "benchmarks", "compare", "adapters"))
    if args.tool == "sdim":
        sys.path.insert(0, root)
    from circuits import Spec, build, to_stim_text

    ir = build(Spec(args.family, args.distance, d=args.q, rotated=not args.unrotated, noise=args.noise,
                    p=0.001, fresh_ancillas=args.fresh_ancillas))
    if args.tool == "sdim":
        import sdim
        if not os.path.abspath(sdim.__file__).startswith(root):
            raise SystemExit(f"sdim was imported from {sdim.__file__}, not from {root}")
        from sdim_adapter import to_sdim

        def call():
            return to_sdim(ir)
    elif args.tool == "stim":
        import stim

        def call():
            return stim.Circuit(to_stim_text(ir))
    elif args.tool == "xtim":
        import xtim

        def call():
            return xtim.Circuit(to_stim_text(ir))
    else:
        from quickqudits_adapter import to_qq

        def call():
            return to_qq(ir, True)

    start = time.perf_counter()
    call()
    first = time.perf_counter() - start
    call()
    values = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        call()
        values.append(time.perf_counter() - start)
    print(json.dumps({
        "tool": args.tool, "root": os.path.basename(root), "python": sys.version.split()[0],
        "family": args.family, "distance": args.distance, "q": args.q, "rotated": not args.unrotated,
        "noise": args.noise, "fresh_ancillas": args.fresh_ancillas, "first": first,
        "median": statistics.median(values), "min": min(values), "max": max(values), "repeats": args.repeats}))


if __name__ == "__main__":
    main()
