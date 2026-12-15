"""
Case generator of the fuzz-dem harness (stdlib only: no sdim, no NumPy).

`make_case(seed)` draws one case with `random.Random(seed)` alone, so every environment runs the
same case.  A case is a list of BLOCKS of Python source.  The worker executes the blocks one after
another in one namespace (the preamble of `helpers.py` defines `np`, `sdim`, the DEM classes and a
few pure helpers), and records what each block leaves in `_`, what it raises, prints and warns, and
the state of `random` and NumPy's global generator after it.  The same source, concatenated, is the
standalone reproducer.

Block modes (how the driver compares a block between OLD and NEW):
  exact   every recorded field must be equal.
  round   equal, except floats in the value within 8 ulps (EXPECTED_ROUNDING of diff_corpus.py:
          merged probabilities and line probabilities changed in their last bits, CHANGELOG).
  stream  a documented DEM / magic sampler stream change (EXPECTED_STREAM): array bytes and
          random-sized shapes are masked between OLD and NEW, everything else (types, dtypes,
          flags, exceptions, warnings, random consumption) must agree; new-native and new-pure
          must agree exactly.  Dense rows also feed the exact-marginal test (`_law`).
  nondet  unseeded (fresh entropy) draws: bytes masked in every pair.
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import diff_corpus as _dc  # noqa: E402  (stdlib only at import time; reused circuit pieces)

SMALL_QS = (2, 3, 5, 7)
BIG_QS = (11, 65537, 2147483629)
COMPOSITE_QS = (4, 6, 9)

SHOTS_OK = (0, 1, 2, 3, 7, 17, 64, 100, 255, 256, 257, 300, 511, 513, 1000, 1024)
SHOTS_BAD = ("-1", "1.5", "'3'", "None", "True", "False", "2 ** 63", "2 ** 64", "-2 ** 63", "np.int64(7)",
             "np.int32(5)", "np.uint64(3)", "np.float64(3.0)", "np.bool_(True)", "[3]", "float('nan')",
             "2 ** 62", "np.int64(-1)", "(3,)")
SEEDS_OK = ("0", "1", "5", "12345", "2 ** 32 - 1", "2 ** 32", "2 ** 63 - 1", "2 ** 64 - 1", "[1, 2, 3]",
            "np.random.SeedSequence(7)", "np.int64(9)", "np.uint32(11)")
SEEDS_BAD = ("-1", "'x'", "1.0", "2 ** 70", "True", "[-1]", "[1.5]", "np.float64(2.0)", "b'ab'", "{}",
             "np.random.default_rng(3)", "np.random.SeedSequence(-1) if False else -5")
DTYPES_OK = ("np.int64", "np.uint8", "np.int8", "np.int16", "np.uint16", "np.int32", "np.uint32", "np.uint64",
             "'auto'", "'int64'", "'uint8'", "np.dtype('int64')", "int")
DTYPES_BAD = ("np.float32", "np.float64", "bool", "np.bool_", "object", "None", "np.dtype('>i8')", "'u1'", "'x'",
              "np.complex64", "str", "np.dtype('<i2')", "3")
CHANNELS = ("f", "p", "d")


def _rep(x):
    return repr(x)


# --------------------------------------------------------------------------------------------
# Models


def _circuit_lines_from_ops(n, q, ops):
    lines = [f"c = Circuit({n}, {q})"]
    for method, gate, control, target, kwargs in ops:
        lines.append(f"c.{method}({gate!r}, {control!r}, {target!r}, **{kwargs!r})")
    return lines


def corpus_circuit(rng):
    """A circuit from diff_corpus.spec (mirror, free or magic), its q and n."""
    s = _dc.spec(rng.randrange(10 ** 9))
    return s["q"], s["n"], s["kind"], _circuit_lines_from_ops(s["n"], s["q"], s["ops"])


def _noise_prob(rng):
    r = rng.random()
    if r < 0.04:
        return 0.0
    if r < 0.045:
        return 1.0
    return round(rng.uniform(0.001, 0.2), rng.choice((2, 3, 6, 17)))


def _n1(rng, q, qudits):
    r = rng.random()
    if r < 0.7:
        kw = {"noise_channel": rng.choice(CHANNELS + ("f", "d")), "prob": _noise_prob(rng)}
    elif r < 0.9:
        # Most multi-key channels have no exact split into independent mechanisms (from_circuit raises),
        # so mostly one key.
        words = ["X", "Z", "XZ"] + (["X2", "Z2", "X2Z", "XZ2"] if q > 2 else [])
        keys = rng.sample(words, 1 if rng.random() < 0.85 else rng.randint(2, min(3, len(words))))
        kw = {"pauli_probs": {k: round(rng.uniform(0, 0.08), 4) for k in keys}}
    else:
        keys = rng.sample(["X*", "Z*", "X*Z*"], 1 if rng.random() < 0.7 else rng.randint(2, 3))
        kw = {"pauli_probs": {k: round(rng.uniform(0, 0.08), 4) for k in keys}}
    if len(qudits) == 1:
        return f"c.add_gate('N1', {qudits[0]}, **{kw!r})"
    return f"c.add_gates('N1', {sorted(qudits)!r}, **{kw!r})"


def rep_circuit(rng, q):
    """
    A repetition-code memory: nd data qudits, nd - 1 ancillas measuring x_i - x_{i+1}, R rounds,
    RESET of the ancillas, N1 noise on data and ancillas, N2 after the CNOTs, a final data
    measurement with boundary detectors and one observable.  The model is graph-like (every
    mechanism flips at most two detectors) at q = 2, which the matching decoders accept.
    """
    nd = rng.randint(2, 7 if rng.random() < 0.8 else 13)
    na = nd - 1
    n = nd + na
    rounds = rng.randint(1, 4 if rng.random() < 0.8 else 8)
    lines = [f"c = Circuit({n}, {q})"]
    recs = 0
    last = [None] * na
    pn1, pn2 = rng.random(), rng.random()
    for r in range(rounds):
        for i in range(nd):
            if rng.random() < pn1:
                lines.append(_n1(rng, q, [i]))
        for i in range(na):
            lines.append(f"c.add_gate('CNOT', {i}, {nd + i})")
            if rng.random() < pn2 * 0.5:
                lines.append(f"c.add_gate('N2', {i}, {nd + i}, prob={_noise_prob(rng)!r})")
            lines.append(f"c.add_gate('CNOT_INV', {i + 1}, {nd + i})")
        for i in range(na):
            if rng.random() < pn1 * 0.5:
                lines.append(_n1(rng, q, [nd + i]))
        lines.append(f"c.add_gates('M', {list(range(nd, n))!r})")
        for i in range(na):
            idx = recs + i
            cur = f"rec[{idx - (recs + na)}]"
            if last[i] is None:
                expr = cur
            else:
                expr = f"{cur} - rec[{last[i] - (recs + na)}]"
            lines.append(f"c.add_gate('DETECTOR', expr={expr!r})")
            last[i] = idx
        recs += na
        lines.append(f"c.add_gates('RESET', {list(range(nd, n))!r})")
    for i in range(nd):
        if rng.random() < pn1 * 0.5:
            lines.append(_n1(rng, q, [i]))
    lines.append(f"c.add_gates('M', {list(range(nd))!r})")
    total = recs + nd
    for i in range(na):
        e = f"rec[{recs + i - total}] - rec[{recs + i + 1 - total}] - rec[{last[i] - total}]"
        lines.append(f"c.add_gate('DETECTOR', expr={e!r})")
    lines.append(f"c.add_gate('LOGICAL_OBSERVABLE', expr={'rec[%d]' % (recs - total)!r})")
    return n, lines


def _mech_prob(rng, invalid):
    if invalid and rng.random() < 0.3:
        return rng.choice(("-0.1", "1.5", "float('nan')", "float('inf')", "-0.0", "2.0", "1e-320", "np.float32(0.1)",
                           "'0.1'", "None", "1 + 1e-16", "-1e-300"))
    r = rng.random()
    if r < 0.05:
        return "0.0"
    if r < 0.08:
        return "1.0"
    if r < 0.1:
        return repr(rng.choice((1e-12, 0.5, 0.999999, 5e-324, 1 - 2 ** -53)))
    return repr(round(rng.uniform(1e-4, 0.3), rng.choice((2, 4, 17))))


def _coef(rng, q, invalid):
    r = rng.random()
    if invalid and r < 0.08:
        return rng.choice(("0", f"{q}", f"-{q}", "2 ** 64", "-1", "np.int64(-3)", "True", "1.0", "np.uint8(255)"))
    if r < 0.85:
        return str(rng.randrange(1, q) if q < 2 ** 31 else rng.choice((1, 2, q - 1, rng.randrange(1, q))))
    return rng.choice((f"np.int64({rng.randrange(1, min(q, 2 ** 31))})", f"{rng.randrange(1, 50) * q + 1}",
                       f"-{rng.randrange(1, min(q, 10**6))}", "np.int32(1)", "np.uint64(1)"))


def _gen_dict(rng, q, nt, invalid, max_w=4):
    if nt == 0:
        return "{}"
    w = rng.randint(1, min(max_w, nt))
    targets = rng.sample(range(nt), w)
    if invalid and rng.random() < 0.1:
        targets[0] = rng.choice((nt, nt + 5, -1, 2 ** 40))
    return "{" + ", ".join(f"{t}: {_coef(rng, q, invalid)}" for t in targets) + "}"


def mech_model(rng, q, invalid):
    """Source of a DetectorErrorModel built from generated ErrorMechanisms (subgroup and table)."""
    nd = rng.choice((0, 1, 1, 2, 3, 4, 5, 6, 8, 12, 20))
    no = rng.choice((0, 0, 1, 1, 2, 3))
    nt = nd + no
    count = rng.choice((0, 1, 2, 3, 5, 8, 13, 20, 40))
    mechs = []
    for i in range(count):
        p = _mech_prob(rng, invalid)
        if rng.random() < 0.2 and nt and q <= 7:
            k = rng.choice((2, 2, 4)) if not (invalid and rng.random() < 0.2) else rng.randint(1, 5)
            rows = rng.randint(1, 4)
            coeffs = [[rng.randrange(q) for _ in range(k)] for _ in range(rows)]
            probs = [round(rng.uniform(0.001, 0.05), 4) for _ in range(rows)]
            gens = "[" + ", ".join(_gen_dict(rng, q, nt, invalid) if rng.random() < 0.8 else "{}" for _ in range(k)) + "]"
            tab = f"PauliTable(num_coords={k}, coefficients=np.array({coeffs!r}, dtype=np.int64), probabilities=np.array({probs!r}))"
            tp = f"math.fsum({probs!r})" if not (invalid and rng.random() < 0.2) else p
            mechs.append(f"ErrorMechanism({tp}, {gens}, 'm{i}', {tab})")
        else:
            rank = rng.choice((1, 1, 1, 1, 2, 3)) if q < 2 ** 20 else 1
            gens = "[" + ", ".join(_gen_dict(rng, q, nt, invalid) for _ in range(rank)) + "]"
            if rng.random() < 0.03:
                gens = "[{}]"
            mechs.append(f"ErrorMechanism({p}, {gens}, 'm{i}')")
    labels = ""
    if nd and rng.random() < 0.3:
        labels = f", detector_labels={['d%d' % i if rng.random() < 0.5 else '' for i in range(rng.randint(0, nd))]!r}"
    if no and rng.random() < 0.2:
        labels += f", observable_labels={['L%d' % i for i in range(rng.randint(0, no))]!r}"
    approx = ", approximate=True" if rng.random() < 0.05 else ""
    lines = ["dem = DetectorErrorModel(dimension=%d, num_detectors=%d, num_observables=%d, mechanisms=[" % (q, nd, no)]
    lines += ["    " + m + "," for m in mechs]
    lines.append("]" + labels + approx + ")")
    return ["\n".join(lines)]


def text_model(rng, q, invalid):
    """Source of a DEM text (header, labels, tables, errors) written to a file and read back."""
    nd = rng.choice((0, 1, 2, 3, 4, 6, 9))
    no = rng.choice((0, 1, 2))
    lines = [f"DIMENSION {q}", f"DETECTORS {nd}", f"OBSERVABLES {no}"]
    if rng.random() < 0.1:
        lines.insert(0, "APPROXIMATE")
    if nd and rng.random() < 0.3:
        lines.append(f'DETECTOR D{rng.randrange(nd)} "lab{rng.randrange(9)}"')
    if no and rng.random() < 0.2:
        lines.append(f'OBSERVABLE L{rng.randrange(no)} "obs"')
    ntab = 0
    if q <= 7 and nd and rng.random() < 0.3:
        k = rng.choice((2, 2, 4)) if not (invalid and rng.random() < 0.2) else rng.randint(1, 5)
        rows = " ".join(f"{round(rng.uniform(0.001, 0.05), 4)}:" + ",".join(str(rng.randrange(q)) for _ in range(k))
                        for _ in range(rng.randint(1, 3)))
        lines.append(f"TABLE T0 {k} {rows}")
        ntab = k

    def target():
        t = rng.randrange(nd + no)
        return f"D{t}" if t < nd else f"L{t - nd}"

    for i in range(rng.randint(0, 10) if nd + no else 0):
        if ntab and rng.random() < 0.2:
            gens = " | ".join(" ".join(f"{target()}={rng.randrange(1, q)}" for _ in range(rng.randint(0, 2))) or "0"
                              for _ in range(ntab))
            lines.append(f"ERROR[T0] {gens} # t{i}")
            continue
        p = round(rng.uniform(1e-4, 0.3), rng.choice((2, 5, 17)))
        gens = " | ".join(" ".join(f"{target()}={rng.randrange(1, q) if q < 2 ** 20 else rng.randrange(1, 9)}"
                                   for _ in range(rng.randint(1, 3))) for _ in range(rng.choice((1, 1, 1, 2))))
        lines.append(f"ERROR({p}) {gens}" + (f" # e{i}" if rng.random() < 0.5 else ""))
    text = "\n".join(lines) + "\n"
    if invalid:
        text = corrupt(rng, text)
    cdp = rng.random() < 0.9
    return [f"_p = os.path.join(_tmp, 'in.dem')",
            f"open(_p, 'w', encoding='utf-8', newline='').write({text!r})",
            f"dem = DetectorErrorModel.read_from_file(_p, check_dimension_prime={cdp!r})"]


def corrupt(rng, text):
    """One or two random edits of a DEM text."""
    for _ in range(rng.randint(1, 2)):
        r = rng.random()
        lines = text.split("\n")
        i = rng.randrange(len(lines))
        if r < 0.15:
            del lines[i]
        elif r < 0.3:
            lines.insert(i, lines[rng.randrange(len(lines))])
        elif r < 0.45 and lines[i]:
            j = rng.randrange(len(lines[i]))
            lines[i] = lines[i][:j] + rng.choice(("", " ", "-", "=", "|", "#", "0", "9" * 20, "\t", "(", ")", "\u0661",
                                                  "e", ".", "nan", "D", "L", "T9", '"')) + lines[i][j + 1:]
        elif r < 0.6:
            lines[i] = lines[i].replace("=", rng.choice(("==", "=-", "=0", "= ", "=99999999999999999999")), 1)
        elif r < 0.7:
            lines.insert(i, rng.choice(("ERROR(0.1) D0=1 D0=2", "ERROR(-0.1) D0=1", "ERROR(nan) D0=1", "ERROR(1e999) D0=1",
                                        "ERROR(0.1)", "ERROR(0.1) D99=1", "ERROR(0.1) L9=1", "ERROR(0.1) D0=1 |",
                                        "DIMENSION 4", "DETECTORS -1", "OBSERVABLES 2.5", "UNKNOWN 1", "ERROR[T7] D0=1",
                                        "TABLE T0 0", "ERROR(0x1p-3) D0=1", "ERROR(1/2) D0=1", "  ", "\r", "APPROXIMATE")))
        else:
            lines[i] = lines[i].upper() if rng.random() < 0.5 else lines[i].lower()
        text = "\n".join(lines)
    return text


# --------------------------------------------------------------------------------------------
# Calls on a model


def _arg(rng, ok, bad, p_bad):
    return rng.choice(bad) if rng.random() < p_bad else (rng.choice(ok) if not isinstance(ok[0], int) else str(rng.choice(ok)))


def _postselect(rng):
    r = rng.random()
    if r < 0.6:
        return "None"
    return rng.choice(("[0]", "[0, 1]", "np.arange(dem.num_detectors) % 2 == 0", "np.zeros(dem.num_detectors, bool)",
                       "[dem.num_detectors]", "[0, 0]", "[-1]", "np.array([[0]])", "[True]", "'x'", "[]",
                       "np.zeros(dem.num_detectors + 1, bool)", "np.array([0], dtype=np.uint8)", "(0,)",
                       "list(range(dem.num_detectors))", "np.ones(dem.num_detectors, bool)", "[1.0]", "{0}"))


def _fcd_args(rng):
    return rng.choice(("3", "0", "1, 4", "kmax=2", "kmin=1, kmax=3", "-1", "5, 2", "kmin=2", "", "2.5", "True",
                       "np.int64(3)", "1", "0, 0", "2, kmax=3", "kmax=0", "40", "1, 2, 3"))


def model_blocks(rng, q, has_circuit, magic, p_bad):
    """The calls of one case, as (key, mode, source) blocks."""
    out = []
    budget = rng.choice((3, 6, 10, 16, 24))
    has_sampler = False
    has_dec = False
    has_fired = False
    if rng.random() < 0.45:
        out.append(("dem/compile", "exact",
                    f"sampler = dem.compile_sampler(seed={rng.choice(SEEDS_OK)}, dtype={_arg(rng, DTYPES_OK, DTYPES_BAD, p_bad * 0.5)})\n"
                    "_slaw = _exact(dem)\n_ = (sampler.num_detectors, sampler.num_observables, sampler.dtype)"))
        has_sampler = True
    for _ in range(budget):
        r = rng.random()
        shots = _arg(rng, SHOTS_OK, SHOTS_BAD, p_bad)
        seed = _arg(rng, SEEDS_OK, SEEDS_BAD, p_bad)
        dtype = _arg(rng, DTYPES_OK, DTYPES_BAD, p_bad * 0.5)
        ps = _postselect(rng) if rng.random() < 0.3 else "None"
        if magic and rng.random() < 0.35:
            r = 0.93
        if r < 0.05:
            out.append(("dem/str", "round", "_ = str(dem)"))
        elif r < 0.08:
            out.append(("dem/fields", "exact", "_ = (dem.dimension, dem.num_detectors, dem.num_observables, dem.approximate, "
                        "list(dem.detector_labels), list(dem.observable_labels), len(dem.mechanisms))"))
        elif r < 0.10:
            out.append(("dem/mechs", "round", "_ = _mechs(dem)"))
        elif r < 0.12:
            out.append(("dem/merge_lines", "round", "dem.merge_lines()\n_ = str(dem)"))
        elif r < 0.16:
            ml = rng.choice(("", "1", "2", "10", "0", "-1", "10 ** 6", "1.5", "None", "np.int64(3)"))
            ap = rng.choice(("", ", approximate=True", ", approximate=False"))
            sep = ", " if ml and ap else ""
            args = ml + (sep + ap.lstrip(", ") if ap else "")
            out.append(("dem/to_lines", "round", f"_l = dem.to_lines({args})\n_ = (str(_l), _l.approximate, type(_l).__name__)"))
        elif r < 0.18:
            out.append(("dem/to_lines_alias", "round",
                        "_a = dem.to_lines(approximate=True)\n_s1 = str(_a)\n"
                        "for _m in _a.mechanisms[:2]:\n    _m.probability = 0.25\n    _m.generators[0].clear()\n"
                        "_ = (_s1 == str(dem.to_lines(approximate=True)), str(dem))"))
        elif r < 0.21:
            ap = rng.choice(("", "approximate=True", "approximate=False"))
            out.append(("dem/to_generator_lines", "round",
                        f"_g = dem.to_generator_lines({ap})\n_ = (str(_g), _g.approximate, type(_g).__name__)"))
        elif r < 0.24:
            com = rng.choice(("", "audit", "two\nlines", "é", "# x", "\r\n"))
            cdp = rng.choice(("True", "False"))
            out.append(("dem/file", "round",
                        f"_p = os.path.join(_tmp, 'm.dem')\ndem.write_to_file(_p, comment={com!r})\n"
                        f"_t = open(_p, 'rb').read().decode('utf-8', 'replace')\n"
                        f"_d2 = DetectorErrorModel.read_from_file(_p, check_dimension_prime={cdp})\n"
                        "_ = (_t, str(_d2), _d2 == dem, _d2.approximate)"))
        elif r < 0.26:
            out.append(("dem/copy", "round",
                        "_c1, _c2, _c3 = copy.copy(dem), copy.deepcopy(dem), pickle.loads(pickle.dumps(dem))\n"
                        "_ = (str(_c1) == str(dem), _c2 == dem, _c3 == dem, str(_c3), _c1.mechanisms is dem.mechanisms, "
                        "type(_c3).__name__)"))
        elif r < 0.29:
            out.append(("dem/fcd", "round", f"_ = dem.fault_count_distribution({_fcd_args(rng)})"))
        elif r < 0.38:
            stats = ps == "None" and rng.random() < 0.5
            if stats:
                shots = str(rng.choice((2000, 4000, 10000)))
                seed = rng.choice(SEEDS_OK)
            out.append(("dem/sample", "stream" if seed != "None" else "nondet",
                        ("_law = _exact(dem)\n" if stats else "") +
                        f"_ = dem.sample({shots}, seed={seed}, dtype={dtype}, postselect={ps})"))
        elif r < 0.43:
            out.append(("dem/compile", "exact",
                        f"sampler = dem.compile_sampler(seed={seed}, dtype={dtype})\n_slaw = _exact(dem)\n"
                        "_ = (sampler.num_detectors, sampler.num_observables, sampler.dtype)"))
            has_sampler = True
        elif r < 0.53 and has_sampler:
            rf = rng.choice(("False", "True"))
            which = rng.random()
            stats = ps == "None" and rf == "False" and rng.random() < 0.3
            if stats:
                shots = str(rng.choice((2000, 5000)))
            if which < 0.5:
                out.append(("s/sample", "stream", f"_ = sampler.sample({shots}, return_fired={rf}, postselect={ps})"))
                if rf == "True":
                    has_fired = True
                    out[-1] = ("s/sample", "stream", f"_ = sampler.sample({shots}, return_fired={rf}, postselect={ps})\n_fired = _[-1]")
            elif which < 0.7:
                out.append(("s/sample_sparse", "stream", f"_ = sampler.sample_sparse({shots}, return_fired={rf}, postselect={ps})"))
            elif which < 0.85:
                cs = rng.choice(("1", "7", "256", "4096", "0", "-1"))
                out.append(("s/iter_sample", "stream",
                            f"_ = list(sampler.iter_sample({shots}, chunk_size={cs}, return_fired={rf}, postselect={ps}))"))
            else:
                cs = rng.choice(("1", "100", "4096", "0"))
                out.append(("s/iter_sample_sparse", "stream",
                            f"_ = list(sampler.iter_sample_sparse({shots}, chunk_size={cs}, return_fired={rf}, postselect={ps}))"))
        elif r < 0.58:
            k = rng.choice(("0", "1", "1", "2", "3", "5", "-1", "1.0", "np.int64(2)", "100", "True"))
            rf = rng.choice(("False", "True"))
            fresh = rng.random() < 0.6 or not has_sampler
            tgt = f"dem.compile_sampler(seed={rng.choice(SEEDS_OK)}, dtype={dtype})" if fresh else "sampler"
            out.append(("fc/sample_with_fault_count", "exact",
                        f"_ = {tgt}.sample_with_fault_count({k}, {shots}, return_fired={rf}, postselect={ps})"))
        elif r < 0.60 and has_sampler:
            out.append(("s/fcd", "round", f"_ = sampler.fault_count_distribution({_fcd_args(rng)})"))
        elif r < 0.63:
            s = rng.choice(SEEDS_OK)
            sizes = [rng.choice((0, 1, 5, 255, 256, 257, 300)) for _ in range(rng.randint(2, 4))]
            out.append(("claim/split", "exact",
                        f"_s = dem.compile_sampler(seed={s}, dtype={dtype})\n_parts = [_s.sample(_n) for _n in {sizes!r}]\n"
                        f"_whole = dem.sample({sum(sizes)}, seed={s}, dtype={dtype})\n"
                        "_ = all(np.array_equal(np.concatenate([p[i] for p in _parts]), _whole[i]) for i in range(2))"))
        elif r < 0.65:
            s = rng.choice(SEEDS_OK)
            n = rng.choice((0, 1, 33, 256, 700))
            cs = rng.choice((1, 5, 64, 256, 4096))
            out.append(("claim/iter", "exact",
                        f"_it = list(dem.compile_sampler(seed={s}).iter_sample({n}, chunk_size={cs}))\n"
                        f"_whole = dem.compile_sampler(seed={s}).sample({n})\n"
                        "_ = (len(_it), all(np.array_equal(np.concatenate([p[i] for p in _it]) if _it else _whole[i][:0], _whole[i]) "
                        "for i in range(2)))"))
        elif r < 0.67:
            s = rng.choice(SEEDS_OK)
            n = rng.choice((0, 1, 33, 256, 700))
            out.append(("claim/sparse_dense", "exact",
                        f"_sp = dem.compile_sampler(seed={s}).sample_sparse({n})\n_de = dem.compile_sampler(seed={s}).sample({n})\n"
                        "_ = (type(_sp).__name__, len(_sp), np.array_equal(_sp[0].to_dense(dem.num_detectors), _de[0]), "
                        "np.array_equal(_sp[1], _de[1]))"))
        elif r < 0.70:
            s = rng.choice(SEEDS_OK)
            out.append(("claim/apply_fired", "exact",
                        f"_r = dem.compile_sampler(seed={s}, dtype={dtype}).sample({shots}, return_fired=True)\n"
                        f"_a = dem.apply_fired(_r[2], dtype={rng.choice(('np.int64', 'np.uint8', 'np.int32'))})\n"
                        "_ = (np.array_equal(_a[0], _r[0]), np.array_equal(_a[1], _r[1]), _a[0].dtype, _a[0].shape, "
                        "_r[2].num_shots)"))
        elif r < 0.72 and has_fired:
            out.append(("s/apply_fired", "stream", f"_ = (sampler.apply_fired(_fired), dem.apply_fired(_fired, dtype={dtype}))"))
        elif r < 0.75:
            what = rng.random()
            if what < 0.3:
                src = f"if dem.mechanisms:\n    dem.mechanisms[{rng.randrange(50)} % len(dem.mechanisms)].probability = {_mech_prob(rng, rng.random() < 0.3)}"
            elif what < 0.5:
                src = (f"if dem.mechanisms and dem.mechanisms[0].generators and dem.num_detectors:\n"
                       f"    dem.mechanisms[0].generators[0][{rng.randrange(4)} % dem.num_detectors] = {_coef(rng, q, False)}")
            elif what < 0.65:
                src = "if dem.mechanisms:\n    dem.mechanisms.pop()"
            elif what < 0.8:
                src = f"dem.mechanisms.append(ErrorMechanism({_mech_prob(rng, False)}, [{{0: 1}}] if dem.num_detectors else [{{}}], 'new'))"
            elif what < 0.9:
                src = "dem.detector_labels.append('extra')"
            else:
                src = rng.choice(("dem.num_detectors += 1", "dem.num_observables += 1", "dem.approximate = not dem.approximate",
                                  "dem.mechanisms.reverse()", "dem.mechanisms = list(dem.mechanisms)"))
            out.append(("mut", "exact", src + "\n_ = None"))
        elif r < 0.77 and has_circuit and not magic and q < 100:
            out.append(("legacy/from_circuit", "exact",
                        "from sdim import dem_legacy\n_ = str(dem_legacy.DetectorErrorModel.from_circuit(c))"))
        elif r < 0.80:
            p = rng.choice(("0.1", "0.0", "1.0", "0.5", "1e-300", "-0.1", "1.5", "float('nan')", "0.999", "np.float64(0.2)",
                            "0.12948431274539846", "1 - 2 ** -53"))
            fn = rng.random()
            if fn < 0.4:
                src = f"_ = sdim.dem.line_probability({p}, {rng.choice((2, 3, 5, 7, 65537, 4, 1))}, {rng.choice((1, 2, 3, 0, -1))})"
            elif fn < 0.7:
                ps2 = ", ".join(rng.choice(("0.1", "0.2", "0.0", "1.0", "0.3", "1e-9", "0.5")) for _ in range(rng.randint(0, 4)))
                src = f"_ = sdim.dem.merge_subgroup_probabilities({ps2})"
            else:
                src = f"_ = sdim.dem.depolarizing_subgroup_probability({p}, {rng.choice((2, 3, 5, 7, 4, 65537))}, {rng.choice((1, 2, 0, 3))})"
            out.append(("dem/funcs", "round", src))
        elif r < 0.92:
            out.extend(decoder_blocks(rng, q, has_dec))
            has_dec = True
        elif r < 0.95 and has_circuit and magic:
            m = rng.random()
            if m < 0.4:
                out.append(("magic/to_dem", "round", "import sdim.magic as _mg\n_ = str(_mg.to_dem(c))"))
            elif m < 0.6:
                out.append(("magic/analyze", "exact", "import sdim.magic as _mg\n_ = _strip(repr(_mg.analyze(c)))[:3000]"))
            else:
                out.append(("magic/sample", "stream" if seed != "None" else "nondet",
                            f"import sdim.magic as _mg\n_ = _mg.compile_sampler(c, seed={seed}).sample({shots})"))
        else:
            out.append(("dem/eq", "exact", "_ = (dem == dem, dem == copy.deepcopy(dem), dem != None)"))
    return out


def new_blocks(rng, q, has_circuit, magic):
    """
    Calls only NEW has (bit_packed=, fast=True, Program.sample_detectors(method="dem")), mode "new":
    OLD is not compared, new-native and new-pure must agree exactly, and dense rows feed the exact-law test.
    """
    out = []
    for _ in range(rng.choice((1, 1, 2, 3))):
        s = rng.choice(SEEDS_OK)
        n = rng.choice((0, 1, 7, 64, 255, 256, 257, 1000, 3000))
        fast = rng.choice(("", ", fast=True"))
        ps = _postselect(rng) if rng.random() < 0.25 else "None"
        k = rng.random()
        if k < 0.3:
            how = rng.random()
            if how < 0.5:
                a = f"dem.sample({n}, seed={s}, bit_packed=True, postselect={ps}{fast})"
                b = f"dem.sample({n}, seed={s}, dtype=np.uint8, postselect={ps}{fast})"
            else:
                a = f"dem.compile_sampler(seed={s}{fast}).sample({n}, bit_packed=True, postselect={ps})"
                b = f"dem.compile_sampler(seed={s}{fast}, dtype=np.uint8).sample({n}, postselect={ps})"
            out.append(("new/bit_packed", "new",
                        f"_a = {a}\n_b = {b}\n_pk = lambda v: np.packbits(v.astype(bool), axis=1, bitorder='little')\n"
                        "_ = (_a, _a[0].dtype, _a[0].shape, np.array_equal(_a[0], _pk(_b[0])), np.array_equal(_a[1], _pk(_b[1])), "
                        "str(_a[2:]) == str(_b[2:]))"))
        elif k < 0.5:
            out.append(("new/fast_sample", "new",
                        f"_law = _exact(dem)\n_ = dem.sample({rng.choice((2000, 5000, 20000))}, seed={s}, fast=True, "
                        f"dtype={rng.choice(('np.int64', 'np.uint8', 'np.int32'))})"))
        elif k < 0.62:
            sizes = [rng.choice((0, 1, 5, 255, 256, 257, 300, 1000)) for _ in range(rng.randint(2, 4))]
            dt = rng.choice(("np.int64", "np.uint8", "np.int16"))
            out.append(("new/fast_split", "new",
                        f"_s = dem.compile_sampler(seed={s}, fast=True, dtype={dt})\n_parts = [_s.sample(_n, postselect={ps}) for _n in {sizes!r}]\n"
                        f"_whole = dem.sample({sum(sizes)}, seed={s}, fast=True, dtype={dt}, postselect={ps})\n"
                        "_ = (_whole, all(np.array_equal(np.concatenate([p[i] for p in _parts]), _whole[i]) for i in range(2)))"))
        elif k < 0.7:
            out.append(("new/fast_refuses", "new",
                        f"_s = dem.compile_sampler(seed={s}, fast=True)\n_r = []\n"
                        "for _f in (lambda: _s.sample(5, return_fired=True), lambda: _s.sample_sparse(5), "
                        "lambda: _s.sample_with_fault_count(1, 5), lambda: list(_s.iter_sample(5, chunk_size=2)), "
                        "lambda: _s.fault_count_distribution(2)):\n"
                        "    try:\n        _v = _f()\n        _r.append(('ok', _v))\n"
                        "    except Exception as _e:\n        _r.append((type(_e).__name__, str(_e)))\n_ = _r"))
        elif k < 0.8:
            d1, d2 = rng.sample(("np.int64", "np.uint8", "np.int32", "np.uint64", "np.int8"), 2)
            out.append(("new/fast_dtype", "new",
                        f"_a = dem.sample({n}, seed={s}, fast=True, dtype={d1}, postselect={ps})\n"
                        f"_b = dem.sample({n}, seed={s}, fast=True, dtype={d2}, postselect={ps})\n"
                        "_ = (_a, all(np.array_equal(x, y) for x, y in zip(_a[:2], _b[:2])), str(_a[2:]) == str(_b[2:]))"))
        elif has_circuit and not magic:
            sd = rng.randrange(10 ** 6)
            bp = rng.random() < 0.2 and q == 2
            dt = "np.uint8" if bp else rng.choice(("np.int64", "np.uint8", "np.int32"))
            nn = rng.choice((0, 1, 300, 2000, 5000))
            cs = rng.choice(("None", "None", "1", "100", "4096"))
            out.append(("new/program_dem", "new",
                        "from sdim import Program\n_P = Program(c)\n"
                        + ("" if bp else "_law = _exact(DetectorErrorModel.from_circuit(c))\n")
                        + f"np.random.seed({sd})\n_a = _P.sample_detectors({nn}, method='dem', dtype={dt}, chunk_size={cs}, bit_packed={bp})\n"
                        f"np.random.seed({sd})\n_b = _P.sample_detectors({nn}, method='dem', dtype={dt}, chunk_size={cs}, bit_packed={bp})\n"
                        "_ = tuple(_a) + (all(np.array_equal(x, y) for x, y in zip(_a, _b)),)"))
        else:
            d1, d2 = rng.sample(("np.int64", "np.uint8", "np.int32", "np.uint64", "np.int8"), 2)
            out.append(("claim/dtype", "exact",
                        f"_a = dem.sample({n}, seed={s}, dtype={d1}, postselect={ps})\n"
                        f"_b = dem.sample({n}, seed={s}, dtype={d2}, postselect={ps})\n"
                        "_ = (all(np.array_equal(x, y) for x, y in zip(_a[:2], _b[:2])), str(_a[2:]) == str(_b[2:]))"))
    return out


DECODERS = ("pymatching", "pymatching", "union_find", "trellis", "perfect", "genie", "none", "pymatching_keppens")


def decoder_blocks(rng, q, has_dec):
    out = []
    if not has_dec or rng.random() < 0.3:
        name = rng.choice(DECODERS)
        params = {}
        if name == "pymatching" and rng.random() < 0.5:
            params = rng.choice(({"hyperedges": "decompose"}, {"hyperedges": "drop"}, {"matching_passes": 1},
                                 {"matching_passes": 0}, {"edges": "lines"}, {"edges": "generators"}, {"hyperedges": "x"},
                                 {"edges": "auto", "matching_passes": 2}))
        out.append(("dec/compile", "exact",
                    "from shepherd.decoder import Decoder\nimport shepherd.decoders\n"
                    f"dec = Decoder.create({name!r}, **{params!r}).compile_decoder_for_dem(dem)\n"
                    "_ = (type(dec).__name__, dec.deduplicate_syndromes, dec.takes_narrow_detections)"))
        out.append(("fallback", "exact",
                    "try:\n    dec\nexcept NameError:\n"
                    "    from shepherd.decoder import Decoder\n    import shepherd.decoders\n"
                    "    dec = Decoder.create('union_find').compile_decoder_for_dem(dem)\n_ = type(dec).__name__"))
    shots = rng.choice((0, 1, 2, 5, 31, 64, 200))
    src_kind = rng.random()
    if src_kind < 0.4:
        syn = f"_x = _syn({rng.randrange(10**6)}, {shots}, dem.num_detectors, dem.dimension, {rng.choice((0.0, 0.05, 0.2, 0.5))})"
    elif src_kind < 0.75:
        syn = f"_x = _fsyn(dem, {rng.randrange(10**6)}, {shots}, {rng.choice((0, 1, 1, 2, 3, 5))})"
    else:
        syn = (f"_x = dem.compile_sampler(seed={rng.randrange(10**6)}).sample_with_fault_count("
               f"{rng.choice((0, 1, 2, 3))}, {shots})[0]")
    lay = rng.choice(("", "", "_x = _x.astype(np.uint8)", "_x = _x.astype(np.int32)", "_x = np.asfortranarray(_x)",
                      "_x = np.repeat(_x, 2, axis=1)[:, ::2]", "_x.flags.writeable = False", "_x = _x.astype(np.uint64)",
                      "_x = _x.astype(np.int8)", "_x = _x.tolist()", "_x = _x.astype(np.float64)", "_x = _x[:, :-1]",
                      "_x = _x.astype('>i8')", "_x = _x + dem.dimension", "_x = -_x"))
    out.append(("dec/decode", "exact",
                f"{syn}\n{lay}\n_x0 = copy.deepcopy(_x)\n_y = dec.decode_shots(_x)\n"
                "_ = (_y, _same(_x, _x0))"))
    if rng.random() < 0.3:
        out.append(("dec/lines", "exact", "_ = dec.decode_shots_with_lines(_x) if hasattr(dec, 'decode_shots_with_lines') else None"))
    if rng.random() < 0.2:
        out.append(("dec/pickle", "exact",
                    "_d2 = pickle.loads(pickle.dumps(dec))\n_ = (type(_d2).__name__, _same(_d2.decode_shots(_x), dec.decode_shots(_x)))"))
    if rng.random() < 0.15:
        out.append(("dec/save_load", "exact",
                    "import pathlib\n_dd = pathlib.Path(_tmp) / 'dec'\n_dd.mkdir(exist_ok=True)\ndec.save(_dd)\n"
                    "_d3 = type(dec).load(_dd)\n_ = _same(_d3.decode_shots(_x), dec.decode_shots(_x))"))
    return out


# --------------------------------------------------------------------------------------------


def _prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


SHAPES = ("corpus", "corpus", "rep", "rep", "mech", "mech", "text", "rep_big", "magic", "rep")


def legacy_blocks(rng, q):
    """Build directly, without enumerating q**4 Pauli errors at large q."""
    d, l = rng.randrange(6), rng.randrange(3)
    a, b = rng.randrange(1, q), rng.randrange(1, q)
    p = rng.choice(("0.0", "1.0", _mech_prob(rng, False)))
    invalid = rng.choice(("-0.25", "1.25", "float('nan')"))
    shots = rng.choice((0, 1, 3, 17))
    coord = rng.choice((None, (d, l, 0, 1)))
    label = rng.choice(("DETECTOR", "LOGICAL_OBSERVABLE"))
    target = rng.choice(("DETECTOR", "LOGICAL_OBSERVABLE"))
    blocks = [
        ("legacy/build", "from sdim import dem_legacy as dl\n"
         f"legacy = dl.DetectorErrorModel(dimension={q})\n"
         f"dp, lp = [({d}, {a})], [({l}, {b})]\n_ = (legacy, dp, lp)"),
        ("legacy/add_error_mechanism",
         f"err = legacy.add_error_mechanism({p}, dp, lp)\n"
         "_ = (err, err is legacy.instructions[-1], dp, lp, legacy, str(legacy))"),
        ("legacy/add_error_mechanism",
         f"other = legacy.add_error_mechanism({_mech_prob(rng, False)}, dp, lp)\n"
         "_ = (other, other == err, other is err, dp, lp, legacy)"),
        ("legacy/add_detector_label",
         f"label = legacy.add_detector_label(dl.DEMInstructionType.{label}, coord={coord!r}, id_num={d})\n"
         "_ = (label, label is legacy.instructions[-1], str(legacy))"),
        ("legacy/add_packed_pair",
         f"_ = (err.add_packed_pair(dl.DEMTargetType.{target}, 0, 1), err, legacy)"),
        ("legacy/get_unpacked_pairs",
         "_ = (err.get_unpacked_pairs(dl.DEMTargetType.DETECTOR), "
         "err.get_unpacked_pairs(dl.DEMTargetType.LOGICAL_OBSERVABLE), list(err))"),
        ("legacy/bad_pair", "_ = err.add_packed_pair(dl.DEMTargetType.SEPARATOR, 0, 1)"),
        ("legacy/merge_errors", "_ = (legacy.merge_errors(), legacy, str(legacy), err, other)"),
        ("legacy/update_sampler", "_ = (legacy.update_sampler(), legacy.shift_list)"),
        ("legacy/sample", f"_ = legacy.sample({shots})"),
        ("legacy/sample", "_ = legacy.sample(2)"),
        ("legacy/copy", "_ = (copy.copy(legacy), copy.deepcopy(legacy), pickle.loads(pickle.dumps(legacy)))"),
        ("legacy/write_to_file",
         "path = os.path.join(_tmp, 'legacy.sdem')\n"
         "written = legacy.write_to_file(_tmp, 'legacy.sdem', comment='seeded')\n"
         "with open(path, 'rb') as f:\n    _ = (written, f.read())"),
        ("legacy/read_from_file", "loaded = dl.DetectorErrorModel()\n"
         "_ = (loaded.read_from_file(path), loaded, str(loaded))"),
        ("legacy/overwrite_refused", "_ = loaded.read_from_file(path, overwrite=False)"),
        ("legacy/overwrite", "_ = (loaded.read_from_file(path, overwrite=True), loaded, loaded.flatten())"),
        ("legacy/bad_probability", "bad = dl.DetectorErrorModel(dimension=3)\n"
         f"bad.add_error_mechanism({invalid}, [(0, 1)], [])\n"
         "_ = bad.sample(1)"),
    ]
    # Probe width and error semantics apart from the model that is sampled. A rejected
    # input must not turn the rest of the case into a cascade of missing-object errors.
    if rng.randrange(4) == 0:
        value = rng.choice(("np.uint8(1)", "np.int32(1)", "np.int64(1)", "1.0", "None", "-1", "2 ** 32"))
        blocks.append(("legacy/scalar",
                       f"probe = dl.DetectorErrorModel(dimension={q})\n"
                       f"event = probe.add_error_mechanism(0.5, [({value}, 1)], [])\n"
                       "_ = (probe.num_detectors, event.get_unpacked_pairs(dl.DEMTargetType.DETECTOR), str(probe))"))
    return [[key, "exact", src] for key, src in blocks]


def make_case(seed: int) -> dict:
    rng = random.Random(seed)
    # Negative seeds select the legacy-only corpus for quick, independent replay.
    if seed < 0:
        q = rng.choice(SMALL_QS + BIG_QS)
        return {"seed": seed, "shape": "legacy", "q": q, "p_bad": 0.0,
                "blocks": [[i, *b] for i, b in enumerate(legacy_blocks(rng, q))]}
    shape = SHAPES[seed % len(SHAPES)]
    p_bad = rng.choice((0.0, 0.0, 0.05, 0.15, 0.4))
    blocks = []
    has_circuit = False
    magic = False
    if shape in ("corpus", "magic"):
        q, n, kind, lines = corpus_circuit(rng)
        for _ in range(60 if shape == "magic" else 0):
            if kind == "magic":
                break
            q, n, kind, lines = corpus_circuit(rng)
        magic = kind == "magic"
        has_circuit = True
    elif shape in ("rep", "rep_big"):
        q = rng.choice(SMALL_QS + SMALL_QS + (2, 2, 2) + BIG_QS) if shape == "rep" else rng.choice((2, 3))
        n, lines = rep_circuit(rng, q)
        has_circuit = True
    elif shape == "mech":
        q = rng.choice(SMALL_QS + SMALL_QS + BIG_QS + (COMPOSITE_QS if rng.random() < 0.1 else ()))
        lines = mech_model(rng, q, rng.random() < 0.3)
    else:
        q = rng.choice(SMALL_QS + BIG_QS + (COMPOSITE_QS if rng.random() < 0.1 else ()))
        lines = text_model(rng, q, rng.random() < 0.3)
    if has_circuit:
        blocks.append(["build", "exact", "\n".join(lines) + "\n_ = None"])
        merge = rng.choice(("True", "True", "False"))
        cdp = "True" if rng.random() < 0.95 else "False"
        if magic:
            blocks.append(["dem/from_circuit", "round",
                           "import sdim.magic as _mg\ndem = _mg.to_dem(c)\n_ = (type(dem).__name__, str(dem))"])
        else:
            blocks.append(["dem/from_circuit", "round",
                           f"dem = DetectorErrorModel.from_circuit(c, merge={merge}, check_dimension_prime={cdp})\n_ = str(dem)"])
    else:
        blocks.append(["dem/build", "round", "\n".join(lines) + "\n_ = str(dem)"])
    # If the generated model was rejected (in both versions, else that is the finding), go on with a
    # small valid chain model so the rest of the case still runs.
    fq = q if _prime(q) else 5  # noqa
    blocks.append(["fallback", "round",
                   "try:\n    dem\nexcept NameError:\n"
                   f"    dem = DetectorErrorModel(dimension={fq}, num_detectors=3, num_observables=1, mechanisms=[\n"
                   f"        ErrorMechanism(0.05, [{{0: 1}}], 'f0'), ErrorMechanism(0.04, [{{0: 1, 1: {fq - 1}}}], 'f1'),\n"
                   f"        ErrorMechanism(0.03, [{{1: 1, 2: 1}}], 'f2'), ErrorMechanism(0.02, [{{2: 1, 3: 1}}], 'f3')])\n"
                   "_ = str(dem)"])
    for key, mode, src in model_blocks(rng, q, has_circuit, magic, p_bad):
        blocks.append([key, mode, src])
    if rng.random() < 0.4:
        blocks.extend(list(b) for b in new_blocks(rng, q, has_circuit, magic))
    if shape == "rep_big":
        # Large shots on a graph-like model: the multi-block, multi-chunk and cache-hit paths.
        s = rng.choice(SEEDS_OK)
        blocks.append(["dem/sample", "stream", f"_law = _exact(dem)\n_ = dem.sample({rng.choice((20000, 50000))}, seed={s})"])
        blocks.append(["fc/sample_with_fault_count", "exact",
                       f"_ = dem.compile_sampler(seed={s}).sample_with_fault_count({rng.randint(0, 4)}, {rng.choice((5000, 20000))})"])
    if shape == "mech":
        # Append only: keep all previous block indices, inputs and RNG seeds stable.
        blocks.extend(legacy_blocks(rng, q))
    for i, b in enumerate(blocks):
        b.insert(0, i)
    return {"seed": seed, "shape": shape, "q": q, "p_bad": p_bad, "blocks": blocks}


if __name__ == "__main__":
    import json
    for s in sys.argv[1:]:
        c = make_case(int(s))
        print(json.dumps({k: v for k, v in c.items() if k != "blocks"}))
        for b in c["blocks"]:
            print(f"# --- [{b[0]}] {b[1]} ({b[2]})\n{b[3]}")
