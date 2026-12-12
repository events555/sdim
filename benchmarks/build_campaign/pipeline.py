"""
Times circuit building and the steps that first read the circuit, for one sdim checkout.

In one fresh process, for one memory circuit of benchmarks/compare, it prints one JSON line with:

- build: the comparison's `to_sdim` (first call, then the median, minimum and maximum of 15).
- build_and_read: the same followed by a read of `circuit.operations`. add_gate makes the
  instructions in the call, so this equals build; a change that made them later would show here.
- first_read: that read alone, on a circuit built and not yet read.
- dem: `DetectorErrorModel.from_circuit` on a circuit already read (first and warm).
- dem_on_unread_circuit: the same on a circuit not yet read, once.
- frame_compile: `Program(circuit).sample_detectors(1)` (first and warm).

Times are in seconds. Comparing two checkouts (`--root`) on the same machine shows whether a
change moved cost from the build into a later step.

Example:
    python benchmarks/build_campaign/pipeline.py --q 2 --distance 11
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def timed(fn, repeats: int) -> dict:
    start = time.perf_counter()
    fn()
    first = time.perf_counter() - start
    fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append(time.perf_counter() - start)
    return {"first": first, "median": statistics.median(values), "min": min(values), "max": max(values),
            "repeats": repeats}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--q", type=int, default=2, help="the qudit dimension")
    ap.add_argument("--distance", type=int, default=5)
    ap.add_argument("--family", default="surface", choices=("surface", "repetition"))
    ap.add_argument("--unrotated", action="store_true")
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--root", default=REPOSITORY, help="the sdim checkout to time (default: this one)")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "benchmarks", "compare"))
    sys.path.insert(0, os.path.join(root, "benchmarks", "compare", "adapters"))
    import sdim
    if not os.path.abspath(sdim.__file__).startswith(root):
        raise SystemExit(f"sdim was imported from {sdim.__file__}, not from {root}")
    from circuits import Spec, build
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from sdim_adapter import to_sdim

    ir = build(Spec(args.family, args.distance, d=args.q, rotated=not args.unrotated, noise=args.noise, p=0.001))
    out = {"root": os.path.basename(root), "python": sys.version.split()[0], "q": args.q,
           "distance": args.distance, "family": args.family, "rotated": not args.unrotated, "noise": args.noise}
    out["build"] = timed(lambda: to_sdim(ir), 15)
    out["build_and_read"] = timed(lambda: to_sdim(ir).operations, 15)
    circuit = to_sdim(ir)
    start = time.perf_counter()
    out["operations"] = len(circuit.operations)
    out["first_read"] = time.perf_counter() - start
    repeats = 5 if args.distance <= 11 else 3
    out["dem"] = timed(lambda: DetectorErrorModel.from_circuit(circuit), repeats)
    unread = to_sdim(ir)
    start = time.perf_counter()
    DetectorErrorModel.from_circuit(unread)
    out["dem_on_unread_circuit"] = time.perf_counter() - start
    out["frame_compile"] = timed(lambda: Program(circuit).sample_detectors(1, dtype="auto"), repeats)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
