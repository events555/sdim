"""
Size and dimension sweep of the exact export and the first-order decoder model of `sdim.magic`.

The circuits are the two memory families of bench_magic_sampler.py at rate p (0.001 by
default): `--code rep`, the X-basis repetition memory of distance L with L rounds,
round-difference detectors and a layer of T gadgets, and `--code surface`, the Z-basis surface
code memory of shepherd with an X-axis T gadget on every data qudit after the middle round.

For each L and d the script builds the model (`sdim.magic.model`, not timed here, see
bench_magic_sampler.py) and times four steps on it:

- export: `MagicModel.to_dem()`,
- text: `str()` of the export, whose size in bytes is the column "text MB",
- parse: `MagicDetectorErrorModel.from_text` of that text, checked equal to the export,
- lines: `to_generator_lines(approximate=True)` of the export, the first-order decoder model.

"entries" is the size of the export: its mechanisms plus the entries of its rows f and tau and of
the rows img and kappa of its axes. The times come from a first call of each step. Each column
"MiB" is the peak of the memory that a second call of the step allocates, measured by tracemalloc
(which also counts NumPy arrays), since tracemalloc slows Python's allocation several times over.
The last lines are the exponents of a power-law fit of each time and peak against the entries.

    python benchmarks/bench_magic_dem.py --code rep --distances 11 21 41 81 --d 3 2147483629
    python benchmarks/bench_magic_dem.py --code surface --distances 3 5 7 9 11 --d 3 2147483629

With `--ler`, the script measures instead the logical error rate of shepherd's union-find
decoder on exact samples of one small circuit at d = 3, 5, 7 (`--distances` gives its L, 3 by
default, and `--shots` the shots). The samples come from `sdim.magic.compile_sampler` on the
circuit with its T gadgets. The same samples are decoded with two models: the first-order
decoder model of the circuit (`to_generator_lines`), and the detector error model of the
circuit without its T gadgets (the Clifford-only model). The columns are the fraction of shots
whose observables are not zero without decoding ("raw"), and the fraction whose prediction
differs from the observables, and the fraction of shots on which the two predictions differ
("differ"). The last column decodes samples of the circuit without its T gadgets with its own
detector error model, for reference. `--decoder pymatching` uses shepherd's matching decoder in
place of union-find, both on generator edges.

    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 --p 0.003 --shots 200000
"""

import argparse
import math
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build(code, d, length, p):
    """(circuit with the T gadgets, circuit without them), both noisy."""
    from bench_magic_sampler import rep_circuits, surface_circuits

    return (rep_circuits if code == "rep" else surface_circuits)(d, length, p)


def measured(step):
    """
    (result, seconds, peak MiB) of `step`: the time of a first call without tracemalloc, which
    slows Python's allocation several times over, and the peak of a second call under it.
    """
    start = time.perf_counter()
    result = step()
    seconds = time.perf_counter() - start
    tracemalloc.start()
    tracemalloc.reset_peak()
    step()
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    return result, seconds, peak


def entries(dem):
    """Mechanisms plus the entries of f, tau, img and kappa."""
    return dem.num_mechanisms + len(dem.f_target) + len(dem.tau_axis) + len(dem.img_target) + len(dem.kappa_column)


def slope(xs, ys):
    """Least-squares exponent of ys against xs on log-log axes."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(max(y, 1e-12)) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def sweep(code, dims, distances, p):
    from sdim import magic

    warm, _ = build(code, 3, 3, p)
    magic.MagicDetectorErrorModel.from_text(str(magic.to_dem(warm))).to_generator_lines(approximate=True)
    for d in dims:
        print(f"{code} memory, d = {d}, p = {p}")
        print(f"{'L':>4} {'mechs':>8} {'axes':>6} {'entries':>9} {'text MB':>8} {'export s':>9} {'MiB':>7} "
              f"{'text s':>8} {'MiB':>7} {'parse s':>8} {'MiB':>7} {'lines s':>8} {'MiB':>7} {'lines':>8}")
        rows = []
        for length in distances:
            circuit, _ = build(code, d, length, p)
            model = magic.model(circuit)
            dem, t_export, m_export = measured(model.to_dem)
            text, t_text, m_text = measured(lambda: str(dem))
            back, t_parse, m_parse = measured(lambda: magic.MagicDetectorErrorModel.from_text(text))
            assert back == dem
            lines, t_lines, m_lines = measured(lambda: dem.to_generator_lines(approximate=True))
            row = dict(L=length, entries=entries(dem), export=t_export, text=t_text, parse=t_parse, lines=t_lines,
                       m_export=m_export, m_text=m_text, m_parse=m_parse, m_lines=m_lines)
            rows.append(row)
            print(f"{length:>4} {dem.num_mechanisms:>8} {dem.num_axes:>6} {row['entries']:>9} "
                  f"{len(text) / 1e6:>8.2f} {t_export:>9.4f} {m_export:>7.2f} {t_text:>8.3f} {m_text:>7.1f} "
                  f"{t_parse:>8.3f} {m_parse:>7.1f} {t_lines:>8.3f} {m_lines:>7.1f} {len(lines.mechanisms):>8}")
            del circuit, model, dem, text, back, lines
        if len(rows) >= 3:
            xs = [r["entries"] for r in rows]
            fits = " ".join(f"{key} {slope(xs, [r[key] for r in rows]):.2f}"
                            for key in ("export", "text", "parse", "lines", "m_text", "m_parse", "m_lines"))
            print(f"  exponent against entries: {fits}")
        print()


def logical_error_rates(code, length, p, shots, decoder_name, dims=(3, 5, 7)):
    import numpy as np

    from sdim import magic
    from sdim.dem import DetectorErrorModel

    if decoder_name == "union_find":
        from shepherd.decoders.union_find import QuditUnionFindDecoder as Decoder
    else:
        from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder as Decoder

    print(f"{code} memory, L = {length}, p = {p}, {shots} shots, {decoder_name} decoder on generator edges")
    print(f"{'d':>3} {'raw':>9} {'first-order':>12} {'Clifford-only':>14} {'differ':>9} {'T-free ref.':>12}  "
          f"(rotating mechanisms, live axes, edges first-order / Clifford-only)")
    for d in dims:
        circuit, free = build(code, d, length, p)
        model = magic.model(circuit)
        det, obs = magic.compile_sampler(model, seed=17).sample(shots)
        decoder = Decoder(edges="generators")
        first_order = decoder.compile_decoder_for_dem(model.to_generator_lines(approximate=True))
        free_dem = DetectorErrorModel.from_circuit(free)
        clifford = decoder.compile_decoder_for_dem(free_dem)
        assert free_dem.num_detectors == model.analysis.num_detectors
        guess_first = first_order.decode_shots(det) % d
        guess_clifford = clifford.decode_shots(det) % d
        free_det, free_obs = free_dem.compile_sampler(seed=17).sample(shots)
        dem = model.to_dem()
        rotating = sum(any(dem.img(g) for r in dem.rows(m) for g in dem.tau(r)) for m in range(dem.num_mechanisms))
        live = sum(bool(dem.img(g)) for g in range(dem.num_axes))
        edges = [getattr(c, "num_edges", None) for c in (first_order, clifford)]
        edges = "" if None in edges else f", {edges[0]} / {edges[1]}"
        print(f"{d:>3} {float(np.any(obs % d != 0, axis=1).mean()):>9.5f} "
              f"{float(np.any(guess_first != obs % d, axis=1).mean()):>12.5f} "
              f"{float(np.any(guess_clifford != obs % d, axis=1).mean()):>14.5f} "
              f"{float(np.any(guess_first != guess_clifford, axis=1).mean()):>9.5f} "
              f"{float(np.any(clifford.decode_shots(free_det) % d != free_obs % d, axis=1).mean()):>12.5f}  "
              f"({rotating}, {live}{edges})")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--code", choices=("rep", "surface"), default="rep")
    parser.add_argument("--distances", type=int, nargs="+", default=None)
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--ler", action="store_true", help="measure logical error rates at d = 3, 5, 7")
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--decoder", choices=("union_find", "pymatching"), default="union_find")
    args = parser.parse_args()
    if args.ler:
        for length in args.distances or [3]:
            logical_error_rates(args.code, length, args.p, args.shots, args.decoder)
        return
    distances = args.distances or ([11, 21, 41, 81] if args.code == "rep" else [3, 5, 7, 9, 11])
    sweep(args.code, args.d, distances, args.p)


if __name__ == "__main__":
    main()
