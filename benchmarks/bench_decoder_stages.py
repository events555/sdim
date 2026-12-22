"""
Where the default matching decoder of shepherd spends its time at q = 2, next to PyMatching.

    python benchmarks/bench_decoder_stages.py [cell[:shots] ...] [--reps 5] [--reverse]

Both decoders get the same shots, drawn from sdim's detector error model: sdim as uint8 rows, and
PyMatching (on stim's decomposed model) as bit-packed rows, its fastest input. The environment needs
sdim, shepherd, stim and pymatching. Pin the process to one core. Each cell prints one JSON line:

    fired       the mean and the largest number of fired detectors of a shot
    sdim_us     the median of `reps` calls of `decode_shots`, in us per shot
    match_us    the same for PyMatching's `decode_batch`
    ratio       sdim_us / match_us, below 0.97 for a win
    wins        whether that holds in both halves: sdim timed first, and PyMatching timed first
    solved      the fraction of shots that sdim's own solver predicts
    again       the fraction of shots that are matched a second time for their path
    stages_us   sdim's time in its solver, in PyMatching's graph, in the certificate and in the rest
    differ      shots where the two predictions differ (ties, or weights that differ in the last digit)
"""
import argparse
import json
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(REPO, "benchmarks", "compare"), os.path.join(REPO, "benchmarks", "compare", "adapters")]

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402
from circuits import Spec, build, to_stim_text  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

from sdim.dem import DetectorErrorModel  # noqa: E402
from shepherd.decoders import pymatching_binarized_qudit_syndromes as decoder_module  # noqa: E402

# Name: the circuit, and the shots of a call.
CELLS = {
    "rep9": (dict(family="repetition", L=9), 200_000),
    "d3": (dict(L=3), 200_000),
    "d5": (dict(L=5), 200_000),
    "d11": (dict(L=11), 50_000),
    "d21": (dict(L=21), 8_000),
    "r1000": (dict(L=5, rounds=1000), 2_000),
    "r5000": (dict(L=3, rounds=5000), 1_500),
    "biased": (dict(L=11, noise="biased"), 50_000),
    "p01": (dict(L=11, p=0.01), 5_000),
}


def median_us(call, shots, reps):
    times = []
    for _ in range(reps):
        began = time.perf_counter()
        call()
        times.append(time.perf_counter() - began)
    return statistics.median(times) / shots * 1e6


class Stages:
    """Sums the seconds and the shots of the wrapped calls by name."""

    def __init__(self):
        self.seconds, self.shots = {}, {}

    def wrap(self, name, call):
        def timed(*args, **kwargs):
            began = time.perf_counter()
            result = call(*args, **kwargs)
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - began
            self.shots[name] = self.shots.get(name, 0) + (len(args[0]) if name.startswith("graph") else 0)
            return result
        return timed


class Graph:
    """A `pymatching.Matching` whose decode_batch is timed."""

    def __init__(self, matching, stages, name):
        self.decode_batch = stages.wrap(name, matching.decode_batch)


def split(dem, dets):
    """The stages of one call that decodes every block with the certified path."""
    module = decoder_module
    scale, module._BUILD_SCALE = module._BUILD_SCALE, 0
    names = [n for n in ("_native_match", "_native_presolve", "_native_certify") if hasattr(module, n)]
    kernels = {n: getattr(module, n) for n in names}
    stages = Stages()
    try:
        decoder = module.MatchingDecoder().compile_decoder_for_dem(dem)
        for _ in range(2):
            decoder.decode_shots(dets)
        for name, get in kernels.items():
            kernel = get()
            if kernel is not None:
                timed = stages.wrap("certify" if name == "_native_certify" else "solver", kernel)
                setattr(module, name, lambda timed=timed: timed)
        decoder._certified[0] = Graph(decoder._certified[0], stages, "graph")
        decoder._matching = Graph(decoder._matching, stages, "graph again")
        decoder._costs[0] = None
        began = time.perf_counter()
        decoder.decode_shots(dets)
        total = time.perf_counter() - began
    finally:
        module._BUILD_SCALE = scale
        for name, get in kernels.items():
            setattr(module, name, get)
    shots = dets.shape[0]
    out = {name: round(s / shots * 1e6, 2) for name, s in stages.seconds.items()}
    out["rest"] = round((total - sum(stages.seconds.values())) / shots * 1e6, 2)
    return out, 1 - stages.shots.get("graph", 0) / shots, stages.shots.get("graph again", 0) / shots


def measure(name, shots, reps, reverse):
    fields, default = CELLS[name]
    shots = shots or default
    ir = build(Spec(**{"family": "surface", "d": 2, "noise": "dep", "p": 0.001, **fields}))
    model = stim.Circuit(to_stim_text(ir)).detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(model)
    dem = DetectorErrorModel.from_circuit(to_sdim(ir))
    dets = np.ascontiguousarray(dem.compile_sampler(3, dtype="auto").sample(shots)[0])
    packed = np.packbits(dets.astype(np.uint8) & 1, axis=1, bitorder="little")
    decoder = decoder_module.MatchingDecoder().compile_decoder_for_dem(dem)

    def ours():
        return decoder.decode_shots(dets)

    def theirs():
        return matching.decode_batch(packed, bit_packed_shots=True, bit_packed_predictions=True)

    for _ in range(3):
        mine = ours()
        other = theirs()
    order = (theirs, ours) if reverse else (ours, theirs)
    halves = []
    for first, second in (order, order[::-1]):
        times = {first: median_us(first, shots, reps)}
        times[second] = median_us(second, shots, reps)
        halves.append((times[ours], times[theirs]))
    a, b = (statistics.mean(h[i] for h in halves) for i in range(2))
    fired = (dets & 1).sum(axis=1)
    stages, solved, again = split(dem, dets)
    return {"cell": name, "detectors": dets.shape[1], "shots": shots,
            "fired": [round(float(fired.mean()), 1), int(fired.max())],
            "sdim_us": round(a, 3), "match_us": round(b, 3), "ratio": round(a / b, 3),
            "wins": all(x < 0.97 * y for x, y in halves), "solved": round(solved, 4), "again": round(again, 4),
            "stages_us": stages, "differ": int((mine[:, 0] != other[:, 0]).sum())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cells", nargs="*", default=list(CELLS))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--reverse", action="store_true")
    options = parser.parse_args()
    for cell in options.cells:
        name, _, count = cell.partition(":")
        print(json.dumps(measure(name, int(count or 0), options.reps, options.reverse)), flush=True)
