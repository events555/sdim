"""
Errors of the union-find decoder with edges="lines" against edges="generators": the table in the
docstring of `QuditUnionFindDecoder` (src/shepherd/decoders/union_find.py).

    python benchmarks/union_find_edges_table.py                     # the table, seeds 1 to 8
    python benchmarks/union_find_edges_table.py 7 7 --seeds 1 2 3   # one row, other seeds
    python benchmarks/union_find_edges_table.py --time              # with decode times

The model is the L x L surface code memory circuit with d rounds (`LogicalErrorRate(q,
rounds="d")`), circuit-level noise p = 0.006 with two_qudit="N2", and its detector error model.
For each seed the script samples 40,000 shots from the model (`dem.compile_sampler(seed)`) and
decodes the same shots with both edge models. A shot is an error when any predicted observable
differs from the sampled one mod q; "no decoding" counts the shots with any non-zero observable.
It prints one line per seed, then one line per (L, q) as the table gives it: the mean and, in
parentheses, the range over the seeds, the edge counts of both models, the ratio of the total
errors (lines / generators) and whether generators made fewer errors on every seed.

The error counts depend only on the seeds. With --time the script also prints the wall-clock time
per shot of `decode_shots` on one core, after a warm-up call that compiles the kernel; these
depend on the machine and its load, so measure them on a quiet machine. The whole table takes
about 8 minutes on two idle cores and about 20 on two busy ones.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from sdim.dem import DetectorErrorModel
from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.codes.css import surface_code
from shepherd.decoders.union_find import QuditUnionFindDecoder
from shepherd.noise_model import NoiseModel

P = 0.006
EDGES = ("lines", "generators")
TABLE = ((7, 3), (7, 5), (7, 7), (9, 3), (9, 5), (9, 7))


def measure(L: int, q: int, seeds: list[int], shots: int) -> tuple[dict, list[dict]]:
    """
    Error counts and decode times of both edge models on the same shots, per seed.

    Args:
        L: Distance of the surface code.
        q: Prime dimension.
        seeds: Seeds of the DEM sampler, one batch of shots each.
        shots: Shots per seed.

    Returns:
        The edge count of each model, and one dict per seed with the keys "seed", "none"
        (errors without decoding), each edge model (errors) and "<model>_us" (time per shot).
    """
    circuit = NoiseModel.circuit_level(q, P, two_qudit="N2").apply(
        LogicalErrorRate(q, rounds="d").build(surface_code(L, q)))
    dem = DetectorErrorModel.from_circuit(circuit)
    decoders = {e: QuditUnionFindDecoder(edges=e).compile_decoder_for_dem(dem) for e in EDGES}
    warm_up = dem.compile_sampler(seed=12345).sample(64)[0]
    for compiled in decoders.values():
        compiled.decode_shots(warm_up)
    rows = []
    for seed in seeds:
        detections, observables = dem.compile_sampler(seed=seed).sample(shots)[:2]
        observables = np.asarray(observables, dtype=np.int64) % q
        row = {"seed": seed, "none": int(np.any(observables != 0, axis=1).sum())}
        for e, compiled in decoders.items():
            start = time.perf_counter()
            predictions = compiled.decode_shots(detections)
            row[e + "_us"] = (time.perf_counter() - start) / shots * 1e6
            row[e] = int(np.any(predictions % q != observables, axis=1).sum())
        rows.append(row)
    return {e: len(compiled.edge_dets) for e, compiled in decoders.items()}, rows


def _spread(values: list[float]) -> str:
    return f"{round(float(np.mean(values)))} ({min(values)}-{max(values)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("L", type=int, nargs="?", help="one row: the distance (default: the table)")
    parser.add_argument("q", type=int, nargs="?", help="one row: the dimension")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--shots", type=int, default=40_000)
    parser.add_argument("--time", action="store_true", help="also print decode times per shot")
    args = parser.parse_args()
    if (args.L is None) != (args.q is None):
        parser.error("give both L and q, or neither")
    table = TABLE if args.L is None else ((args.L, args.q),)

    print(f"p = {P}, {args.shots} shots per seed, seeds {args.seeds}", flush=True)
    summary = []
    for L, q in table:
        edges, rows = measure(L, q, args.seeds, args.shots)
        for row in rows:
            times = (f"   {row['lines_us']:.1f} / {row['generators_us']:.1f} us"
                     if args.time else "")
            print(f"L={L} q={q} seed={row['seed']}: none {row['none']}, lines {row['lines']}, "
                  f"generators {row['generators']}{times}", flush=True)
        columns = {key: [row[key] for row in rows] for key in rows[0] if key != "seed"}
        ratio = sum(columns["lines"]) / max(1, sum(columns["generators"]))
        fewer = all(row["generators"] < row["lines"] for row in rows)
        line = (f"{L}  {q}   {_spread(columns['none']):22} {_spread(columns['lines']):16} "
                f"{_spread(columns['generators']):14} edges {edges['lines']} / "
                f"{edges['generators']}, ratio {ratio:.2f}, fewer on every seed: {fewer}")
        if args.time:
            line += (f", {np.median(columns['lines_us']):.0f} / "
                     f"{np.median(columns['generators_us']):.0f} us (median)")
        summary.append(line)

    print("\nL  q   no decoding            lines            generators")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
