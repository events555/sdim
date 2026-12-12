"""Time SparseDetectors.to_dense on seeded sampler output, including allocation of the dense array.

Run with the installed wheel's Python, then with SDIM_NO_NATIVE=1 and the same arguments.
The NumPy path is the implementation used before the native scatter. Times do not include sampling.
"""

import argparse
import statistics
import time

import numpy as np

from sdim.dem import DetectorErrorModel, ErrorMechanism


def checked_sparse_rows(q, width, shots):
    dem = DetectorErrorModel(q, width, 0, [ErrorMechanism(0.03, [{j: 1}]) for j in range(width)])
    sparse, _ = dem.compile_sampler(2026, dtype="auto").sample_sparse(shots)
    dense, _ = dem.compile_sampler(2026, dtype="auto").sample(shots)
    np.testing.assert_array_equal(sparse.to_dense(width), dense)
    return sparse


def main():
    from sdim import _backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=131072)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--q", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if min(args.shots, args.width, args.repeats) < 1:
        parser.error("shots, width and repeats must be positive")
    sparse = checked_sparse_rows(args.q, args.width, args.shots)
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        sparse.to_dense(args.width)
        times.append((time.perf_counter_ns() - start) / 1e6)
    print(_backend.report())
    print(f"q={args.q} shots={args.shots} detectors={args.width} entries={len(sparse.value)} "
          f"repeats={args.repeats} median_ms={statistics.median(times):.3f} "
          f"range_ms={min(times):.3f}..{max(times):.3f}")


if __name__ == "__main__":
    main()
