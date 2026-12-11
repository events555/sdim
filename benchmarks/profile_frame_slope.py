"""
Splits the frame sampler's time into a fixed cost per `sample_detectors` call and a cost per shot.

The comparison times `program.sample_detectors(n, dtype="auto")` on one `Program` (the sdim
adapter's frame_sample). Each call runs the reference shot and the frame set-up again, so the
time per shot of a batch depends on the batch. This script times the call at several batch sizes
(median of `--repeats`) and fits time = fixed + slope * shots by least squares.

Example:
    python benchmarks/profile_frame_slope.py --q 2 --d 5 11 21
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--d", type=int, nargs="+", default=[5])
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-values", type=int, default=1 << 27)
    args = ap.parse_args()
    import numpy as np
    from circuits import Spec, build
    from sdim import Program
    from sdim_adapter import to_sdim
    for d in args.d:
        ir = build(Spec("surface", d, d=args.q, noise=args.noise, p=0.001))
        program = Program(to_sdim(ir))
        top = max(1024, min(1 << 20, args.max_values // max(ir.num_detectors, 1)))
        sizes = sorted({max(64, top >> k) for k in range(0, 7, 2)})
        program.sample_detectors(16, dtype="auto")
        rows = []
        for n in sizes:
            program.sample_detectors(n, dtype="auto")
            vals = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                program.sample_detectors(n, dtype="auto")
                vals.append(time.perf_counter() - t)
            rows.append([n, statistics.median(vals), min(vals), max(vals)])
        x = np.array([r[0] for r in rows], float)
        y = np.array([r[1] for r in rows], float)
        slope, fixed = np.polyfit(x, y, 1)
        print(json.dumps({"q": args.q, "d": d, "noise": args.noise, "detectors": ir.num_detectors,
                          "fixed_s": fixed, "per_shot_s": slope,
                          "per_detector_shot_s": slope / ir.num_detectors, "rows": rows}))


if __name__ == "__main__":
    main()
