"""
The union-find decoder with sdim's native kernel (native/src/decode_growth.cpp) and with the numba
kernel it stands in for, on the comparison's rotated surface code memory.

    python benchmarks/bench_union_find_kernels.py [--cells 3,11 5,11] [--p 0.001] [--runs 5]

A cell is q,d. Each one decodes the same shots with both kernels, native first and then numba first,
and prints the median time per shot of each order. The predictions must be equal: the script stops
where they are not. `left` counts the shots that the native kernel hands to the numba kernel.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "compare"), str(HERE / "compare" / "adapters")]

from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import union_find  # noqa: E402

CELLS = ("2,11", "3,3", "3,5", "3,11", "3,21", "5,11", "7,11", "65537,11", "2147483629,11")
SECONDS = 0.15      # what one run of the numba kernel should take


def by_numba(decoder, detections):
    with mock.patch.object(union_find, "sdim_native", lambda: None):
        return decoder.decode_shots(detections)


def by_native(decoder, detections):
    return decoder.decode_shots(detections)


def seconds(run, *args) -> float:
    began = time.perf_counter()
    run(*args)
    return time.perf_counter() - began


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", nargs="+", default=CELLS)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    native = union_find.sdim_native()
    if getattr(native, "decode_growth", None) is None:
        sys.exit("sdim's native module has no decode_growth here")
    print("| q | d | fired | native, us | numba, us | native second, us | numba first, us | left | logical error rate |\n"
          "| --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for cell in args.cells:
        q, d = (int(part) for part in cell.split(","))
        dem = DetectorErrorModel.from_circuit(to_sdim(build(Spec("surface", d, d=q, p=args.p))))
        decoder = Decoder.create("union_find").compile_decoder_for_dem(dem)
        sampler = dem.compile_sampler(3, dtype="auto")
        probe = np.asarray(sampler.sample(200)[0])
        by_numba(decoder, probe)
        shots = int(min(200_000, max(200, SECONDS / (seconds(by_numba, decoder, probe) / 200))))
        detections, observables = (np.asarray(a) for a in sampler.sample(shots))
        expected, got = by_numba(decoder, detections), by_native(decoder, detections)
        if not np.array_equal(expected, got):
            sys.exit(f"the kernels differ at q = {q}, d = {d}")
        ptr, at, value = decoder._fired(detections)
        left = native.decode_growth(decoder._native_growth(), ptr, at, value, decoder.max_cluster_cells,
                                    union_find.DENSE_FALLBACK_MAX_CELLS, union_find.ENUM_CAP, np.zeros_like(got),
                                    np.empty(shots, dtype=np.int64), np.zeros(shots, dtype=np.bool_))
        times = []
        for order in ((by_native, by_numba), (by_numba, by_native)):
            runs = [[seconds(run, decoder, detections) for run in order] for _ in range(args.runs)]
            times.append(np.median(runs, axis=0) / shots * 1e6)
        wrong = (got != observables).any(axis=1).mean()
        print(f"| {q} | {d} | {ptr[-1] / shots:.1f} | {times[0][0]:.2f} | {times[0][1]:.2f} | {times[1][1]:.2f} | "
              f"{times[1][0]:.2f} | {left} of {shots:,} | {wrong:.5f} |", flush=True)


if __name__ == "__main__":
    main()
