"""
Measures how much of the comparison's `build` time is Python's garbage collector.

Each call of the sdim adapter's `to_sdim` is timed as the harness times it (one process, the IR
held, a first call, one warm-up and the timed repeats), with a `gc.callbacks` hook that records
the generation and duration of every collection inside the call. Then the same calls run with
the collector disabled. Prints one JSON line per distance.

Example:
    python benchmarks/profile_build_gc.py --q 2 --d 9 13 15 21 --repeats 15
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--d", type=int, nargs="+", default=[13])
    ap.add_argument("--family", default="surface")
    ap.add_argument("--unrotated", action="store_true")
    ap.add_argument("--repeats", type=int, default=15)
    args = ap.parse_args()
    from circuits import Spec, build
    from sdim_adapter import to_sdim
    events = []
    start = [0.0]

    def hook(phase, info):
        if phase == "start":
            start[0] = time.perf_counter()
        else:
            events.append((info["generation"], time.perf_counter() - start[0]))

    for d in args.d:
        ir = build(Spec(args.family, d, d=args.q, rotated=not args.unrotated, noise="dep", p=0.001))
        gc.callbacks.append(hook)
        calls = []
        for _ in range(args.repeats + 2):
            del events[:]
            t = time.perf_counter()
            to_sdim(ir)
            wall = time.perf_counter() - t
            calls.append({"wall": wall, "gc": [sum(e[1] for e in events if e[0] == g) for g in (0, 1, 2)],
                          "n": [sum(1 for e in events if e[0] == g) for g in (0, 1, 2)]})
        gc.callbacks.remove(hook)
        timed = calls[2:]
        gc.disable()
        off = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            to_sdim(ir)
            off.append(time.perf_counter() - t)
        gc.enable()
        walls = [c["wall"] for c in timed]
        full = [c for c in timed if c["n"][2]]
        print(json.dumps({
            "python": sys.version.split()[0], "q": args.q, "d": d, "thresholds": gc.get_threshold(),
            "median": statistics.median(walls), "min": min(walls), "max": max(walls),
            "calls_with_full_collection": len(full), "of": len(timed),
            "full_collection_s": statistics.median([c["gc"][2] for c in full]) if full else 0.0,
            "young_collections_s": statistics.median([c["gc"][0] + c["gc"][1] for c in timed]),
            "gc_off_median": statistics.median(off), "gc_off_min": min(off), "gc_off_max": max(off),
            "first": calls[0]["wall"]}))


if __name__ == "__main__":
    main()
