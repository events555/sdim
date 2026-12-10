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
place of union-find, both on generator edges. The columns "exact", "lossy" and "outside" correct
the first-order decoder after decoding (`sdim.magic.ExactCorrector`): the lines it fired, read as
a hypothesis, give the prediction of largest probability given the hypothesis and the syndrome.
"exact" is its logical error rate, "lossy" the fraction of shots whose readout the hypothesis
leaves undetermined, and "outside" the fraction whose syndrome it does not explain.

    python benchmarks/bench_magic_dem.py --ler --code surface --distances 3 --p 0.003 --shots 200000

With `--correction`, the script times that exact correction on the circuit of each L (`--distances`,
7 by default) at each d, for each rate of `--rates`. The shots are decoded by the first-order
decoder with the lines behind its correction (`decode_shots_with_lines`), the lines read as
hypotheses (`read_lines`), and the hypotheses corrected (`correct`). The first table gives, per
rate, the time per shot of plain decoding (`decode_shots`), of decoding with lines, of reading
and of correcting, and the overhead of the last three over plain decoding. The second table
sorts the shots of every rate by the number of rows in their hypothesis (the fired mechanisms),
in bins of powers of 2, and times `correct` on each bin alone, repeated to at least 10000 shots
so that the fixed cost of a call is spread out. The last line fits its time per shot against the
mean number of rows of the bin: the exponent, overall and on the upper half of the bins, and a
fixed cost per shot plus a cost per row. The fixed cost is mostly reading the dense syndrome,
which has one entry per detector. Times are the CPU time of the process, the best of five
calls, so that the other processes of a shared machine do not count. "build s" is the one-off time of
the corrector: its first-order model and the reading of its lines. On these memories no coin
row survives (every shot is determined), so the third table times the case that eliminates:
64 copies of the two-qudit magic state protocol of the tests (T on a Bell pair, a check of
(T X T^-1) x (T X T^-1) and of Z Z^-1, read in X), with depolarizing noise after every gate.
Its hypotheses are k distinct rows drawn at random among the rows that rotate a live axis, with
random coefficients, and its syndromes are drawn from their exact law (`MagicAnalysis.law`).
Each k has 400 such shots, timed repeated to 10000. "rank" is the mean rank of `correct`,
"lossy" the fraction of shots with rank > 0, and the last line fits the time as above.

    python benchmarks/bench_magic_dem.py --correction --code surface --distances 7 --d 3 2147483629 \
        --rates 0.002 0.005 0.01 0.02 --shots 20000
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


def affine(xs, ys):
    """Least-squares fit ys = a + b xs, as (a, b)."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def fits(xs, ys, what):
    """The exponent of ys against xs, overall and on the upper half, and the affine fit, in us."""
    half = len(xs) // 2
    a, b = affine(xs, ys)
    return (f"  time per shot against {what}: exponent {slope(xs, ys):.2f}, from {what} = {xs[half]:.3g} on "
            f"{slope(xs[half:], ys[half:]):.2f}; fit {a * 1e6:.2f} us + {b * 1e6:.3f} us per {what[:-1]}")


def tiled(syndromes, hyp, p0, at_least=10_000):
    """The batch repeated until it has at least `at_least` shots, so the cost of a call is spread out."""
    import numpy as np

    from sdim import magic

    reps = max(1, -(-at_least // len(syndromes)))
    counts = np.tile(np.diff(hyp.shot_ptr), reps)
    ptr = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    hyp = magic.Hypothesis(ptr, np.tile(hyp.row, reps), np.tile(hyp.coefficient, reps))
    return np.tile(syndromes, (reps, 1)), hyp, None if p0 is None else np.tile(p0, (reps, 1))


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
    print(f"{'d':>3} {'raw':>9} {'first-order':>12} {'Clifford-only':>14} {'differ':>9} {'T-free ref.':>12} "
          f"{'exact':>9} {'lossy':>9} {'outside':>9}  "
          f"(rotating mechanisms, live axes, edges first-order / Clifford-only)")
    for d in dims:
        circuit, free = build(code, d, length, p)
        model = magic.model(circuit)
        det, obs = magic.compile_sampler(model, seed=17).sample(shots)
        decoder = Decoder(edges="generators")
        corrector = magic.compile_corrector(model)
        first_order = decoder.compile_decoder_for_dem(corrector.lines)
        free_dem = DetectorErrorModel.from_circuit(free)
        clifford = decoder.compile_decoder_for_dem(free_dem)
        assert free_dem.num_detectors == model.analysis.num_detectors
        guess_first, ptr, line, power = first_order.decode_shots_with_lines(det)
        exact = corrector.correct(det, corrector.read_lines(ptr, line, power), first_order=guess_first)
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
              f"{float(np.any(clifford.decode_shots(free_det) % d != free_obs % d, axis=1).mean()):>12.5f} "
              f"{float(np.any(exact.predictions != obs % d, axis=1).mean()):>9.5f} "
              f"{float(exact.lossy.mean()):>9.5f} {float(exact.outside.mean()):>9.5f}  "
              f"({rotating}, {live}{edges})")
    print()


def best_time(step, repeats=5):
    """
    The best of `repeats` timed calls of step, in CPU seconds of this process, after one untimed call.

    CPU time and not wall time, so that the time the scheduler gives other processes on a shared
    machine is not counted: wall time jumps by the load factor once a call outlasts a time slice.
    """
    step()
    best = math.inf
    for _ in range(repeats):
        start = time.process_time()
        step()
        best = min(best, time.process_time() - start)
    return best


def correction_cost(code, length, rates, dims, shots, decoder_name):
    import numpy as np

    from sdim import magic

    if decoder_name == "union_find":
        from shepherd.decoders.union_find import QuditUnionFindDecoder as Decoder
    else:
        from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder as Decoder

    for d in dims:
        print(f"{code} memory, L = {length}, d = {d}, {shots} shots per rate, {decoder_name} decoder on generator edges")
        print(f"{'p':>7} {'build s':>8} {'rows/shot':>10} {'decode us':>10} {'w. lines us':>12} {'read us':>8} "
              f"{'correct us':>11} {'overhead':>9} {'lossy':>8} {'outside':>8}")
        print("  (overhead: decoding with lines, reading and correcting, over plain decoding, less 1)")
        bins: dict = {}
        for p in rates:
            circuit, _ = build(code, d, length, p)
            model = magic.model(circuit)
            dem = model.to_dem()
            start = time.perf_counter()
            corrector = magic.compile_corrector(dem)
            corrector.line_rows(0)
            build_s = time.perf_counter() - start
            compiled = Decoder(edges="generators").compile_decoder_for_dem(corrector.lines)
            det, _ = dem.sample(shots, seed=23)
            t_decode = best_time(lambda: compiled.decode_shots(det))
            t_lines = best_time(lambda: compiled.decode_shots_with_lines(det))
            predictions, ptr, line, power = compiled.decode_shots_with_lines(det)
            t_read = best_time(lambda: corrector.read_lines(ptr, line, power))
            hyp = corrector.read_lines(ptr, line, power)
            t_correct = best_time(lambda: corrector.correct(det, hyp, first_order=predictions))
            result = corrector.correct(det, hyp, first_order=predictions)
            rows = np.diff(hyp.shot_ptr)
            overhead = (t_lines + t_read + t_correct) / t_decode - 1
            print(f"{p:>7} {build_s:>8.3f} {rows.mean():>10.2f} {t_decode / shots * 1e6:>10.2f} "
                  f"{t_lines / shots * 1e6:>12.2f} {t_read / shots * 1e6:>8.2f} {t_correct / shots * 1e6:>11.2f} "
                  f"{overhead:>8.1%} {float(result.lossy.mean()):>8.4f} {float(result.outside.mean()):>8.4f}")
            for b in np.unique(np.ceil(np.log2(np.maximum(rows, 1))).astype(int)):
                keep = np.flatnonzero(np.ceil(np.log2(np.maximum(rows, 1))).astype(int) == b)
                entries = [(det[r], hyp.row[hyp.shot_ptr[r]:hyp.shot_ptr[r + 1]],
                            hyp.coefficient[hyp.shot_ptr[r]:hyp.shot_ptr[r + 1]], predictions[r]) for r in keep]
                bins.setdefault(int(b), []).extend(entries)
        print(f"{'rows':>9} {'shots':>8} {'mean rows':>10} {'correct us/shot':>16}")
        xs, ys = [], []
        for b in sorted(bins):
            shots_b = bins[b]
            if len(shots_b) < 50:
                continue
            syn = np.array([e[0] for e in shots_b])
            counts = np.array([len(e[1]) for e in shots_b])
            ptr_b = np.zeros(len(shots_b) + 1, dtype=np.int64)
            np.cumsum(counts, out=ptr_b[1:])
            hyp_b = magic.Hypothesis(ptr_b, np.concatenate([e[1] for e in shots_b]),
                                     np.concatenate([e[2] for e in shots_b]))
            p0 = np.array([e[3] for e in shots_b])
            syn, hyp_b, p0 = tiled(syn, hyp_b, p0)
            t = best_time(lambda: corrector.correct(syn, hyp_b, first_order=p0)) / len(syn)
            lo = 0 if b == 0 else 2 ** (b - 1) + 1
            print(f"{f'{lo}-{2 ** b}':>9} {len(shots_b):>8} {counts.mean():>10.2f} {t * 1e6:>16.3f}")
            if counts.mean() > 0:
                xs.append(counts.mean())
                ys.append(t)
        if len(xs) >= 3:
            print(fits(xs, ys, "rows"))
        worst_case(d)
        print()


def protocol_circuit(d, copies, p):
    """`copies` disjoint copies of the magic state protocol, with N1 or N2 after every gate."""
    from sdim import Circuit

    ops = [("H", 0), ("CNOT", 0, 1), ("H", 2), ("T", 0), ("T", 1), ("T_INV", 0), ("T_INV", 1), ("CNOT", 2, 0),
           ("CNOT", 2, 1), ("M_X", 2), ("T", 0), ("T", 1), ("CNOT", 0, 3), ("CNOT_INV", 1, 3), ("M", 3),
           ("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]
    circuit = Circuit(4 * copies, d)
    record = {}
    for name, *qs in ops:
        for b in range(copies):
            qudits = [4 * b + q for q in qs]
            if name in ("M", "M_X"):
                record[(b, qs[0])] = len(record)
            circuit.add_gate(name, *qudits)
            if name not in ("M", "M_X"):
                circuit.add_gate("N2" if len(qudits) == 2 else "N1", *qudits, prob=p)
    n = len(record)
    for b in range(copies):
        circuit.add_gate("DETECTOR", expr=f"rec[{record[(b, 2)] - n}]")
        circuit.add_gate("DETECTOR", expr=f"rec[{record[(b, 3)] - n}]")
    for b in range(copies):
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{record[(b, 0)] - n}] + rec[{record[(b, 1)] - n}]")
    return circuit


def worst_case(d, ks=(1, 2, 4, 8, 16, 32, 64), shots=400):
    """The third table of `--correction`: hypotheses of k rotating rows, syndromes from their law."""
    import numpy as np

    from sdim import magic

    model = magic.model(protocol_circuit(d, max(ks), 0.01))
    corrector = magic.compile_corrector(model)
    print(f"magic state protocol, {max(ks)} copies, d = {d}")
    rng = np.random.default_rng(5)
    nd = model.analysis.num_detectors
    rotating = [r for r in range(model.num_rows) if any(model.analysis.img(g) for g in model.tau(r))]
    print(f"{'k':>4} {'shots':>6} {'rank':>6} {'lossy':>6} {'outside':>8} {'correct us/shot':>16}   "
          f"({len(rotating)} rotating rows)")
    xs, ys = [], []
    for k in ks:
        if k > len(rotating):
            break
        rows, coefs, syndromes = [], [], np.zeros((shots, nd), dtype=np.int64)
        for i in range(shots):
            chosen = sorted(rng.choice(len(rotating), size=k, replace=False).tolist())
            r_i = [rotating[j] for j in chosen]
            c_i = [int(c) for c in rng.integers(1, d, size=k)]
            F, T = {}, {}
            for r, c in zip(r_i, c_i):
                for t, v in model.f(r).items():
                    F[t] = (F.get(t, 0) + c * v) % d
                for g, v in model.tau(r).items():
                    T[g] = (T.get(g, 0) + c * v) % d
            law = model.analysis.law(F, T)
            x = dict(law.offset)
            for vector in law.basis:
                a = int(rng.integers(0, d))
                for t, v in vector.items():
                    x[t] = (x.get(t, 0) + a * v) % d
            for t, v in x.items():
                if t < nd:
                    syndromes[i, t] = v
            rows.append(r_i)
            coefs.append(c_i)
        ptr = np.arange(shots + 1, dtype=np.int64) * k
        hyp = magic.Hypothesis(ptr, np.array(rows, dtype=np.int64).ravel(), np.array(coefs, dtype=np.int64).ravel())
        result = corrector.correct(syndromes, hyp)
        many, many_hyp, _ = tiled(syndromes, hyp, None)
        t = best_time(lambda: corrector.correct(many, many_hyp)) / len(many)
        print(f"{k:>4} {shots:>6} {float(result.rank.mean()):>6.2f} {float(result.lossy.mean()):>6.2f} "
              f"{float(result.outside.mean()):>8.3f} {t * 1e6:>16.3f}")
        xs.append(k)
        ys.append(t)
    if len(xs) >= 3:
        print(fits(xs, ys, "rows"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--code", choices=("rep", "surface"), default="rep")
    parser.add_argument("--distances", type=int, nargs="+", default=None)
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--ler", action="store_true", help="measure logical error rates at d = 3, 5, 7")
    parser.add_argument("--shots", type=int, default=100_000)
    parser.add_argument("--decoder", choices=("union_find", "pymatching"), default="union_find")
    parser.add_argument("--correction", action="store_true", help="time the exact correction after decoding")
    parser.add_argument("--rates", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02])
    args = parser.parse_args()
    if args.correction:
        for length in args.distances or [7]:
            correction_cost(args.code, length, args.rates, args.d, args.shots, args.decoder)
        return
    if args.ler:
        for length in args.distances or [3]:
            logical_error_rates(args.code, length, args.p, args.shots, args.decoder)
        return
    distances = args.distances or ([11, 21, 41, 81] if args.code == "rep" else [3, 5, 7, 9, 11])
    sweep(args.code, args.d, distances, args.p)


if __name__ == "__main__":
    main()
