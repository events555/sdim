"""
Window decoding (`shepherd.decoders._window`, a prototype) against decoding all rounds at once.

    python benchmarks/bench_window_decoding.py time   [--distance 3] [--rounds 100 1000 10000 100000]
    python benchmarks/bench_window_decoding.py errors [--distance 3] [--rounds 100] [--shots 100000]

Both modes sample a rotated surface code memory with circuit-level noise. `time` prints the time
per round and shot of the window decoder and what its first call costs. `errors` decodes the same
shots both ways and prints both logical error rates with their standard errors, the shots on which
the two disagree, and the difference of the rates with the standard error of that paired
difference.

The error model of an experiment of any length is put together from the rounds of a short one
(`_window.Rounds`), and it is sampled in blocks of rounds, so no circuit of 100,000 rounds is built.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "compare"), str(HERE / "compare" / "adapters")]

from circuits import Spec, build  # noqa: E402
from sdim_adapter import to_sdim  # noqa: E402

from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders._window import Rounds, WindowDecoder  # noqa: E402

BLOCK = 500     # rounds sampled at a time


class Memory:
    """The error model of a surface code memory at any number of rounds."""

    def __init__(self, distance: int, q: int, p: float, short: int = 12):
        checks = distance * distance - 1
        self.layout = (checks // 2, checks, checks // 2)
        self.short = DetectorErrorModel.from_circuit(
            to_sdim(build(Spec("surface", distance, d=q, rounds=short, p=p))))
        self.faults = Rounds(((m.probability, m.generators) for m in self.short.mechanisms), self.layout,
                             self.short.num_detectors)
        self._samplers = {}

    def model(self, begin: int, end: int, rounds: int) -> DetectorErrorModel:
        """The mechanisms that start in rounds [begin, end), on the detectors from round `begin` on."""
        faults = self.faults
        offset = faults.start(begin, rounds)
        nd = faults.start(min(end + faults.span, rounds), rounds) - offset
        mechanisms = [
            ErrorMechanism(probability, [{(nd + at if dt is None else faults.start(r + dt, rounds) + at - offset): c
                                          for dt, at, c in vector} for vector in vectors])
            for r, probability, vectors in faults.items(begin, end, rounds)]
        return DetectorErrorModel(dimension=self.short.dimension, num_detectors=nd,
                                  num_observables=self.short.num_observables, mechanisms=mechanisms)

    def sample(self, rounds: int, shots: int, seed: int) -> tuple:
        """(detections, observables) of `shots` shots of `rounds` detector rounds."""
        faults, q = self.faults, self.short.dimension
        detections = np.zeros((shots, faults.start(rounds, rounds)), dtype=np.uint8 if q < 128 else np.int64)
        observables = np.zeros((shots, self.short.num_observables), dtype=np.int64)
        for begin in range(0, rounds, BLOCK):
            end = min(begin + BLOCK, rounds)
            key = (begin == 0, min(rounds - end, faults.span + faults.tail + 1), end - begin)
            if key not in self._samplers:
                self._samplers[key] = self.model(begin, end, rounds).compile_sampler([seed, *key])
            fired, moved = self._samplers[key].sample(shots)
            at = faults.start(begin, rounds)
            part = detections[:, at:at + fired.shape[1]]
            part[:] = (part + fired) % q
            observables += moved
        return detections, observables % q


def decoder_of(memory: Memory, name: str, commit: int, buffer: int) -> WindowDecoder:
    return WindowDecoder(Decoder.create(name).compile_decoder_for_dem(memory.short), memory.layout, commit, buffer)


def timing(args, memory: Memory) -> None:
    print("| rounds | shots | first call, s | us per round and shot | fired per round |\n| --: | --: | --: | --: | --: |")
    for r in args.rounds:
        shots = args.shots               # the same at every r: a batch pays the steps of a window once
        detections, _ = memory.sample(r + 1, shots, args.seed)
        decoder = decoder_of(memory, args.decoder, args.commit, args.buffer)
        began = time.perf_counter()
        decoder.decode_shots(detections[:1])
        first = time.perf_counter() - began
        seconds = []
        for _ in range(3):
            began = time.perf_counter()
            decoder.decode_shots(detections)
            seconds.append(time.perf_counter() - began)
        print(f"| {r:,} | {shots:,} | {first:.3f} | {np.median(seconds) / shots / r * 1e6:.3f} | "
              f"{np.count_nonzero(detections) / shots / r:.3f} |", flush=True)


def errors(args, memory: Memory) -> None:
    print("| rounds | shots | window | whole | disagree | window - whole |\n| --: | --: | --: | --: | --: | --: |")
    for r in args.rounds:
        decoder = decoder_of(memory, args.decoder, args.commit, args.buffer)
        whole = decoder.whole(r + 1)
        block = max(1, min(args.shots, args.budget // r))
        n = differ = 0
        wrong = np.zeros(2, dtype=np.int64)
        gain = square = 0
        while n < args.shots:
            detections, observables = memory.sample(r + 1, block, args.seed)
            a, b = decoder.decode_shots(detections), whole.decode_shots(detections)
            bad_a, bad_b = (a != observables).any(axis=1), (b != observables).any(axis=1)
            wrong += bad_a.sum(), bad_b.sum()
            differ += int((a != b).any(axis=1).sum())
            step = bad_a.astype(np.int64) - bad_b
            gain, square, n = gain + int(step.sum()), square + int((step ** 2).sum()), n + block
        rate = wrong / n
        error = np.sqrt(rate * (1 - rate) / n)
        paired = math.sqrt(max(square / n - (gain / n) ** 2, 0) / n)
        print(f"| {r:,} | {n:,} | {rate[0]:.5f} +- {error[0]:.5f} | {rate[1]:.5f} +- {error[1]:.5f} | {differ:,} | "
              f"{gain / n:+.6f} +- {paired:.6f} |", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("time", "errors"))
    parser.add_argument("--decoder", default="pymatching", choices=("pymatching", "union_find"))
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--rounds", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    parser.add_argument("--shots", type=int, help="200 for time and 100,000 for errors by default")
    parser.add_argument("--commit", type=int, help="rounds a window keeps, 4 times the distance by default")
    parser.add_argument("--buffer", type=int, help="rounds a window looks ahead, the distance by default")
    parser.add_argument("--budget", type=int, default=2_000_000, help="the most rounds that errors decodes in one batch")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.commit = 4 * args.distance if args.commit is None else args.commit
    args.buffer = args.distance if args.buffer is None else args.buffer
    args.shots = args.shots or {"time": 200, "errors": 100_000}[args.mode]
    memory = Memory(args.distance, args.dimension, args.p)
    print(f"{args.decoder}, distance {args.distance}, q = {args.dimension}, p = {args.p}, windows of "
          f"{args.commit} + {args.buffer} rounds")
    {"time": timing, "errors": errors}[args.mode](args, memory)


if __name__ == "__main__":
    main()
