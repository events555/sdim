"""
Cost of `sdim.magic` against the number of rounds of T gates on one qudit, and against copies.

The circuit is the magic state verification of examples/magic_state_verification.ipynb: a qudit
in |T> = T|+> is checked `rounds` times with an ancilla (`T_INV` on the data, `CNOT` from the
ancilla, `T` on the data, `M_X` of the ancilla, `RESET`), and the output is read by an ideal
`T_INV` and `M_X`. Every gate of the checks has noise at rate p (0.001 by default), as in the
notebook. Detector r compares check r with check r - 1. With `--copies`, the sweep places that
many independent copies of 2 rounds side by side instead.

For each size and each d the script measures:

- entries: the stored entries of the fault table on the axes (`tau_value`) plus the gauge rows
  of the axes (`kappa_value`), the table a rotating fault reads;
- model s: `sdim.magic.model(circuit)`, the analysis and the fault table, first call;
- sample us: the time per attempted shot of `MagicSampler.sample` with post-selection on every
  detector, the best of `--repeats` calls of `--shots` shots, one thread;
- correct us: the time per shot of `ExactCorrector.correct` on hypotheses read from union-find
  (shepherd's `QuditUnionFindDecoder` on the first-order lines, `decode_shots_with_lines`, then
  `read_lines`), the best of `--repeats` calls; build s is `compile_corrector` plus its lines;
- drawn us: the same on hypotheses drawn from the model itself, each mechanism firing in a shot
  with its probability and uniform coefficients, with zero syndromes. Union-find names few
  rotating rows on this circuit, and these hypotheses hold every fault, rotating ones included.

The last lines fit a power law in the size (rounds or copies) over the last 4 sizes. Times are
CPU times of the process, so that other processes of a shared machine count less.

    python benchmarks/bench_magic_rounds.py --rounds 8 16 32 64 128 256 512 --d 3 2147483629
    python benchmarks/bench_magic_rounds.py --copies 1 4 16 64 256 --d 3 2147483629
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def checks(d, rounds, copies=1):
    """The prepared states and `rounds` checks of each, without the read-out."""
    from sdim import Circuit

    data = list(range(copies))
    anc = list(range(copies, 2 * copies))
    c = Circuit(2 * copies, d)
    c.add_gates("H", data)
    c.add_gates("T", data)
    c.add_gate("TICK")
    for r in range(rounds):
        c.add_gates("H", anc)
        c.add_gates("T_INV", data)
        c.add_gate("TICK")
        for a, q in zip(anc, data):
            c.add_gate("CNOT", a, q)
        c.add_gate("TICK")
        c.add_gates("T", data)
        c.add_gates("M_X", anc)
        c.add_gates("RESET", anc)
        c.add_gate("TICK")
        for i in range(copies):
            now = f"rec[{i - copies}]"
            c.add_gate("DETECTOR", expr=f"{now} - rec[{i - 2 * copies}]" if r else now)
    return c


def read_out(c, copies=1):
    """The ideal read-out of the outputs: undo T and read X. Added after the noise."""
    data = list(range(copies))
    c.add_gates("T_INV", data)
    c.add_gates("M_X", data)
    for i in range(copies):
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{i - copies}]")
    return c


def verification(d, p, rounds, copies=1):
    """The noisy verification circuit of the notebook."""
    from shepherd.noise_model import NoiseModel

    noise = NoiseModel.standard(d, p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=p,
                                single_qudit_gates=("H", "T", "T_INV"), measurements={"M_X": "X"},
                                resets={"RESET": "Z"})
    return read_out(noise.apply(checks(d, rounds, copies)), copies)


def best_cpu(step, repeats):
    best = float("inf")
    for _ in range(repeats):
        start = time.process_time()
        step()
        best = min(best, time.process_time() - start)
    return best


def measure(d, circuit, shots, repeats):
    from sdim import magic
    from shepherd.decoders.union_find import QuditUnionFindDecoder

    start = time.process_time()
    model = magic.model(circuit)
    build = time.process_time() - start
    entries = len(model.tau_value) + len(model.analysis.kappa_value)
    sampler = model.compile_sampler(seed=1)
    mask = np.arange(sampler.num_detectors)
    t_sample = best_cpu(lambda: sampler.sample(shots, postselect=mask), repeats) / shots

    dem = model.to_dem()
    start = time.process_time()
    corrector = magic.compile_corrector(dem)
    corrector.line_rows(0) if len(corrector.lines.mechanisms) else None
    t_build = time.process_time() - start
    decoder = QuditUnionFindDecoder(edges="generators").compile_decoder_for_dem(corrector.lines)
    det, _ = dem.sample(shots, seed=23)
    predictions, ptr, line, power = decoder.decode_shots_with_lines(det)
    hyp = corrector.read_lines(ptr, line, power)
    t_correct = best_cpu(lambda: corrector.correct(det, hyp, first_order=predictions), repeats) / shots
    drawn = drawn_hypotheses(model, shots, np.random.default_rng(7))
    zeros = np.zeros((shots, model.analysis.num_detectors), dtype=np.int64)
    t_drawn = best_cpu(lambda: corrector.correct(zeros, drawn), repeats) / shots
    return dict(ops=len(circuit.operations), entries=entries, model=build, sample=t_sample, build=t_build,
                correct=t_correct, drawn=t_drawn)


def drawn_hypotheses(model, shots, rng):
    """Hypotheses of the faults of `shots` shots: each subgroup mechanism fires with its probability."""
    from sdim import magic

    d = model.dimension
    subgroup = np.flatnonzero(model.table_index < 0)
    counts = rng.binomial(shots, np.minimum(model.probability[subgroup], 1.0))
    mech = np.repeat(subgroup, counts)
    shot = rng.integers(shots, size=len(mech))
    rows_per = np.diff(model.generator_ptr)[mech]
    row = np.concatenate([np.arange(model.generator_ptr[m], model.generator_ptr[m + 1]) for m in mech]) \
        if len(mech) else np.zeros(0, dtype=np.int64)
    row_shot = np.repeat(shot, rows_per)
    coef = rng.integers(d, size=len(row))
    order = np.lexsort((row, row_shot))
    row_shot, row, coef = row_shot[order], row[order], coef[order]
    # A mechanism that fires twice in a shot adds its rows: merge equal (shot, row) pairs.
    key = row_shot * max(model.num_rows, 1) + row
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, dtype=np.int64)
    coef = np.add.reduceat(coef, starts) % d if len(key) else coef
    row_shot, row = row_shot[starts], row[starts]
    keep = coef != 0
    row_shot, row, coef = row_shot[keep], row[keep], coef[keep]
    ptr = np.zeros(shots + 1, dtype=np.int64)
    np.cumsum(np.bincount(row_shot, minlength=shots), out=ptr[1:])
    return magic.Hypothesis(ptr, row.astype(np.int64), coef.astype(np.int64))


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rounds", type=int, nargs="*", default=None)
    parser.add_argument("--copies", type=int, nargs="*", default=None)
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.rounds is None and args.copies is None:
        args.rounds = [8, 16, 32, 64, 128, 256, 512]
    from sdim import magic

    magic.model(verification(3, args.p, 2)).compile_sampler(seed=0).sample(1000)   # compile the kernels
    for kind, sizes in (("rounds", args.rounds), ("copies", args.copies)):
        if not sizes:
            continue
        for d in args.d:
            print(f"d = {d}, sweep in {kind}, p = {args.p}, {args.shots} shots")
            print(f"{kind:>7} {'ops':>7} {'entries':>9} {'model s':>8} {'sample us':>10} {'build s':>8} "
                  f"{'correct us':>11} {'drawn us':>9}")
            rows = []
            for size in sizes:
                circuit = verification(d, args.p, size) if kind == "rounds" else verification(d, args.p, 2, size)
                r = measure(d, circuit, args.shots, args.repeats)
                rows.append((size, r))
                print(f"{size:>7} {r['ops']:>7} {r['entries']:>9} {r['model']:>8.3f} {r['sample'] * 1e6:>10.3f} "
                      f"{r['build']:>8.3f} {r['correct'] * 1e6:>11.3f} {r['drawn'] * 1e6:>9.3f}", flush=True)
            last = rows[-4:]
            xs = [s for s, _ in last]
            fit = {key: slope(xs, [r[key] for _, r in last]) for key in ("entries", "model", "sample", "build",
                                                                         "correct", "drawn")}
            print("  exponents in " + kind + " (last 4 sizes): "
                  + ", ".join(f"{key} {value:.2f}" for key, value in fit.items()))
            print()


if __name__ == "__main__":
    main()
