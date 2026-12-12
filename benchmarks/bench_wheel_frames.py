"""Compare installed wheels on the same seeded surface-memory detector sampling workload.

    python benchmarks/bench_wheel_frames.py /old/venv/bin/python /new/venv/bin/python

Both Pythons must have an sdim wheel (not an editable checkout). The candidate must load the
C++ extension. Timings cover the public sampler call, not imports or circuit construction.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import sysconfig
import time


def measure(q, distance, shots, repeats):
    import numba
    import numpy as np
    import sdim
    from sdim import Program

    if not Path(sdim.__file__).resolve().is_relative_to(Path(sysconfig.get_path("platlib")).resolve()):
        raise RuntimeError(f"expected an installed wheel, got {sdim.__file__}")
    try:
        from sdim import _backend
    except ImportError:
        isa = None
    else:
        isa = _backend.native_isa()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "compare"))
    from adapters.sdim_adapter import to_sdim
    from circuits import Spec, build

    program = Program(to_sdim(build(Spec("surface", distance, d=q, p=0.001))))
    random.seed(12345)
    np.random.seed(12345)
    for _ in range(3):
        program.sample_detectors(shots, dtype="auto")
    times, digest = [], hashlib.sha256()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        arrays = program.sample_detectors(shots, dtype="auto")
        times.append((time.perf_counter_ns() - start) / (1000 * shots))
        for array in arrays:
            digest.update(str((array.dtype.str, array.shape)).encode("ascii"))
            digest.update(array.tobytes())
    return dict(times=times, sha256=digest.hexdigest(), native=isa,
                versions=[sys.version.split()[0], np.__version__, numba.__version__])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pythons", nargs="*", help="baseline and candidate wheel Pythons")
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--min-speedup", type=float, help="fail if the measured median ratio is below this value")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shots < 1 or args.repeats < 5:
        parser.error("use positive shots and at least five repeats")
    if args.min_speedup is not None and not (math.isfinite(args.min_speedup) and args.min_speedup > 0):
        parser.error("--min-speedup must be finite and positive")
    if args.worker:
        print(json.dumps(measure(args.q, args.distance, args.shots, args.repeats)))
        return
    if len(args.pythons) != 2:
        parser.error("pass the Python executables of the baseline and candidate installations")
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    results = [json.loads(subprocess.check_output(
        [exe, "-I", __file__, "--worker", "--q", str(args.q), "--distance", str(args.distance),
         "--shots", str(args.shots), "--repeats", str(args.repeats)], env=env, text=True))
        for exe in args.pythons]
    before, after = results
    if not after["native"]:
        raise RuntimeError("candidate did not load the native extension")
    if before["versions"] != after["versions"] or before["sha256"] != after["sha256"]:
        raise RuntimeError(f"different environments or different seeded outputs: {before}, {after}")
    for label, result in zip(("baseline", "candidate"), results):
        t = result["times"]
        print(f"{label}: {statistics.median(t):.3f} us/shot [{min(t):.3f}, {max(t):.3f}] "
              f"native={result['native']}")
    ratio = statistics.median(before["times"]) / statistics.median(after["times"])
    print(f"q={args.q} distance={args.distance} shots={args.shots} repeats={args.repeats} "
          f"speedup={ratio:.2f}x sha256={after['sha256']}")
    if args.min_speedup is not None and ratio < args.min_speedup:
        raise SystemExit(f"measured speedup {ratio:.2f}x is below the requested {args.min_speedup:g}x")


if __name__ == "__main__":
    main()
