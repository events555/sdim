"""Compare installed wheels on seeded frame sampling or the native sparse-row workload.

    python benchmarks/bench_wheel_frames.py /old/venv/bin/python /new/venv/bin/python

Both Pythons must have an sdim wheel (not an editable checkout). The candidate must load the
C++ extension. Timings cover the public sampler or sparse-to-dense call, not setup or imports.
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


def measure(q, distance, shots, repeats, sparse_width):
    import numba
    import numpy as np
    import sdim
    from sdim import Program

    if not Path(sdim.__file__).resolve().is_relative_to(Path(sysconfig.get_path("platlib")).resolve()):
        raise RuntimeError(f"expected an installed wheel, got {sdim.__file__}")
    try:
        from sdim import _backend
    except ImportError:
        isa, native_scatter = None, False
    else:
        isa = _backend.native_isa()
        native_scatter = bool(isa and hasattr(_backend._native(), "scatter_rows"))
    if sparse_width is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "compare"))
        from adapters.sdim_adapter import to_sdim
        from circuits import Spec, build

        program = Program(to_sdim(build(Spec("surface", distance, d=q, p=0.001))))
        random.seed(12345)
        np.random.seed(12345)

        def run():
            return program.sample_detectors(shots, dtype="auto")
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bench_sparse_rows import checked_sparse_rows

        sparse = checked_sparse_rows(q, sparse_width, shots)

        def run():
            return (sparse.to_dense(sparse_width),)

    for _ in range(3):
        run()
    times, digest = [], hashlib.sha256()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        arrays = run()
        times.append((time.perf_counter_ns() - start) / (1000 * shots))
        for array in arrays:
            digest.update(str((array.dtype.str, array.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        del array, arrays  # release the previous output outside either timed call
    return dict(times=times, sha256=digest.hexdigest(), native=isa, native_scatter=native_scatter,
                versions=[sys.version.split()[0], np.__version__, numba.__version__])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pythons", nargs="*", help="baseline and candidate wheel Pythons")
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--sparse-width", type=int, metavar="DETECTORS",
                        help="time SparseDetectors.to_dense instead of frame sampling (at least 1024 shots)")
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--min-speedup", type=float, help="fail if the measured median ratio is below this value")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shots < 1 or args.repeats < 5:
        parser.error("use positive shots and at least five repeats")
    if args.sparse_width is not None and (args.sparse_width < 1 or args.shots < 1024):
        parser.error("the native scatter workload needs a positive width and at least 1024 shots")
    if args.min_speedup is not None and not (math.isfinite(args.min_speedup) and args.min_speedup > 0):
        parser.error("--min-speedup must be finite and positive")
    if args.worker:
        print(json.dumps(measure(args.q, args.distance, args.shots, args.repeats, args.sparse_width)))
        return
    if len(args.pythons) != 2:
        parser.error("pass the Python executables of the baseline and candidate installations")
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    sparse_args = ["--sparse-width", str(args.sparse_width)] if args.sparse_width is not None else []
    results = [json.loads(subprocess.check_output(
        [exe, "-I", __file__, "--worker", "--q", str(args.q), "--distance", str(args.distance),
         "--shots", str(args.shots), "--repeats", str(args.repeats), *sparse_args], env=env, text=True))
        for exe in args.pythons]
    before, after = results
    if not after["native"]:
        raise RuntimeError("candidate did not load the native extension")
    if args.sparse_width is not None and not after["native_scatter"]:
        raise RuntimeError("candidate did not load the native scatter kernel")
    if before["versions"] != after["versions"] or before["sha256"] != after["sha256"]:
        raise RuntimeError(f"different environments or different seeded outputs: {before}, {after}")
    for label, result in zip(("baseline", "candidate"), results):
        t = result["times"]
        print(f"{label}: {statistics.median(t):.3f} us/shot [{min(t):.3f}, {max(t):.3f}] "
              f"native={result['native']}")
    ratio = statistics.median(before["times"]) / statistics.median(after["times"])
    workload = f"distance={args.distance}" if args.sparse_width is None else f"sparse_width={args.sparse_width}"
    print(f"q={args.q} {workload} shots={args.shots} repeats={args.repeats} "
          f"speedup={ratio:.2f}x sha256={after['sha256']}")
    if args.min_speedup is not None and ratio < args.min_speedup:
        raise SystemExit(f"measured speedup {ratio:.2f}x is below the requested {args.min_speedup:g}x")


if __name__ == "__main__":
    main()
