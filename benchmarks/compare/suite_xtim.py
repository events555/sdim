"""
Suite "xtim": sdim against xtim at d = 2.

Correctness. On the repetition, rotated and unrotated surface code memories at p = 0.01, with
biased one-qubit Pauli channels (PAULI_CHANNEL_1 with Z bias 10) and with stim-style
depolarizing noise, the detector and observable statistics of four samplers are compared by
two-proportion z-tests (harness.compare_stats): xtim's twirl record sampler, which draws every
noise channel as one mechanism with its disjoint alternatives, xtim's DEM sampler, sdim's frame
sampler and sdim's DEM sampler. The DEM of each tool is then compared line by line: lines are
grouped by symptom and the lines of a group combined as independent events, p + q - 2pq.

Speed. The steps that both tools have (build, dem, frame_compile, frame_sample, dem_compile,
dem_sample) against L at p = 0.001, both noise models, one thread per tool.

d > 2: xtim is a qubit simulator; one job per dimension shows its cells as not supported.

T gates: a fixed text (T_GATES) that states what each tool supports and how its extended DEM is
built. It has no numbers, because the two tools run T gates at different d.
"""

from __future__ import annotations

from collections import OrderedDict

from circuits import Spec
from harness import compare_stats
from report import cell, exponent_table, fmt_seconds, index, markdown_table, plot, reasons

TITLE = "xtim at d = 2: per-Pauli and biased channels, DEM lines, speed"
ORDER = 30

TOOLS = ["sdim", "xtim"]
CODES = (("repetition", True), ("surface", True), ("surface", False))
NOISES = ("biased", "dep")
SPEED_STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample"]
STATS_STEPS = ["stats_frame", "stats_dem", "dem_lines"]
LOADED = "Timings measured on a loaded machine; to be re-run."

# (family, rotated) -> distances of the speed sweep (full size)
SPEED_L = {("surface", True): (3, 5, 7, 9, 11, 13, 15, 17, 19),
           ("surface", False): (3, 5, 7, 9, 11, 13),
           ("repetition", True): (3, 9, 27, 81)}


# The smoke run (--quick) covers every code path with few jobs: each job starts a fresh process.
QUICK_STATS = (("surface", True, "biased"), ("surface", False, "dep"), ("repetition", True, "biased"))
QUICK_SPEED = (("surface", True, "biased"), ("repetition", True, "dep"))


def jobs(quick: bool):
    from run import Job
    out = []
    # Correctness: frequent events (p = 0.01), a million shots per sampler detect differences of about 2e-3 in a rate.
    for L in ((3,) if quick else (3, 5)):
        shots = 20_000 if quick else 1_000_000
        for family, rotated in CODES:
            for noise in NOISES:
                if quick and (family, rotated, noise) not in QUICK_STATS:
                    continue
                spec = Spec(family, L, rotated=rotated, noise=noise, p=0.01)
                for tool in TOOLS:
                    out.append(Job(tool, spec, STATS_STEPS, {"shots": shots, "chunk": 1 << 15}, group="stats"))
    # Speed against L.
    timing = {"repeats": 2, "warmups": 0, "target": 0.05, "min_batch": 1024, "max_shots": 1 << 14} if quick else {}
    for noise in NOISES:
        for (family, rotated), sizes in SPEED_L.items():
            if quick and (family, rotated, noise) not in QUICK_SPEED:
                continue
            for L in (sizes[:2] if quick else sizes):
                spec = Spec(family, L, rotated=rotated, noise=noise, p=0.001)
                for tool in TOOLS:
                    out.append(Job(tool, spec, SPEED_STEPS, timing, group="speed"))
    # Steps xtim has no equivalent of, and d > 2.
    out.append(Job("xtim", Spec("surface", 3, noise="dep", p=0.001),
                   ["measure_sample", "stats_measure", "decoder_compile", "decode", "ler"], {}, group="support"))
    for d in ((3,) if quick else (3, 2147483629)):
        out.append(Job("xtim", Spec("surface", 3, d=d, noise="dep", p=0.001), SPEED_STEPS + ["stats_frame"],
                       {}, group="qudits"))
    return out


# --------------------------------------------------------------------------------------------
# Analysis


def _xor(p: float, q: float) -> float:
    """Probability that exactly one of two independent events happens."""
    return p * (1 - q) + q * (1 - p)


def merge_lines(lines) -> tuple[dict, float]:
    """
    Lines [p, [[det, c], ...], [[obs, c], ...]] grouped by symptom (the targets with odd c), the
    lines of a symptom combined as independent events. Returns (symptom -> p, p of the empty
    symptom).
    """
    out: dict = {}
    empty = 0.0
    for p, dets, obs in lines:
        key = (tuple(sorted(k for k, c in dets if c % 2)), tuple(sorted(k for k, c in obs if c % 2)))
        if not key[0] and not key[1]:
            empty = _xor(empty, p)
            continue
        out[key] = _xor(out.get(key, 0.0), p)
    return out, empty


def compare_lines(a, b) -> dict:
    """Two line lists (a: sdim, b: xtim), merged by symptom and compared."""
    ma, ea = merge_lines(a)
    mb, eb = merge_lines(b)
    common = ma.keys() & mb.keys()
    only_a, only_b = ma.keys() - mb.keys(), mb.keys() - ma.keys()
    diffs = [(abs(ma[k] - mb[k]), abs(ma[k] - mb[k]) / max(mb[k], 1e-300), k) for k in common]
    worst = max(diffs, default=(0.0, 0.0, None))
    worst_rel = max(diffs, key=lambda t: t[1], default=(0.0, 0.0, None))
    out = {
        "lines": [len(a), len(b)],
        "symptoms": [len(ma), len(mb)],
        "common": len(common),
        "only": [len(only_a), len(only_b)],
        "only_mass": [sum(ma[k] for k in only_a), sum(mb[k] for k in only_b)],
        "only_max": [max((ma[k] for k in only_a), default=0.0), max((mb[k] for k in only_b), default=0.0)],
        "empty": [ea, eb],
        "max_abs": worst[0],
        "max_rel": worst_rel[1],
        "where": _symptom(worst_rel[2]),
        "total": [sum(ma.values()), sum(mb.values())],
    }
    out["verdict"] = "equal" if not only_a and not only_b and out["max_rel"] < 1e-9 else "differ"
    return out


def _symptom(key) -> str:
    if key is None:
        return ""
    dets, obs = key
    return " ".join([f"D{k}" for k in dets] + [f"L{k}" for k in obs])


def _decomposition(plain, decomposed) -> dict:
    """Whether the lines of the decomposed DEM, each its parts XORed, give the plain DEM's symptoms."""
    if "error" in decomposed:
        return {"error": decomposed["error"]}
    c = compare_lines(decomposed["lines"], plain)
    return {"lines": len(decomposed["lines"]), "split": decomposed["split"], "max_parts": decomposed["max_parts"],
            "verdict": c["verdict"], "max_rel": c["max_rel"], "only": c["only"]}


STATS_PAIRS = (
    ("xtim twirl / sdim frame", ("xtim", "stats_frame"), ("sdim", "stats_frame")),
    ("xtim twirl / sdim DEM", ("xtim", "stats_frame"), ("sdim", "stats_dem")),
    ("xtim DEM / sdim DEM", ("xtim", "stats_dem"), ("sdim", "stats_dem")),
    ("xtim twirl / xtim DEM", ("xtim", "stats_frame"), ("xtim", "stats_dem")),
)


def analyse(records, quick):
    idx = {}
    for r in records:
        if r.get("status") == "ok" and r.get("group") == "stats":
            idx[(r["tool"], r["key"], r["step"])] = r
    keys = list(OrderedDict.fromkeys(r["key"] for r in records if r.get("group") == "stats"))
    stats, lines, decomposition = [], [], []
    for key in keys:
        for name, a, b in STATS_PAIRS:
            ra, rb = idx.get((a[0], key, a[1])), idx.get((b[0], key, b[1]))
            if ra and rb:
                stats.append({"key": key, "pair": name, **compare_stats(ra["extra"]["stats"], rb["extra"]["stats"])})
        ls, lx = idx.get(("sdim", key, "dem_lines")), idx.get(("xtim", key, "dem_lines"))
        if ls and lx:
            lines.append({"key": key, **compare_lines(ls["extra"]["lines"], lx["extra"]["lines"])})
        if lx and "decomposed" in lx["extra"]:
            decomposition.append({"key": key, **_decomposition(lx["extra"]["lines"], lx["extra"]["decomposed"])})
    return {"stats": stats, "lines": lines, "decomposition": decomposition}


# --------------------------------------------------------------------------------------------
# Report


def _label(spec: dict) -> str:
    code = Spec.from_dict(spec).code
    return f"{code} L={spec['L']}"


def _speed_rows(records):
    rows = [r for r in records if r.get("group") == "speed"]
    order = OrderedDict()
    for r in rows:
        order.setdefault((r["spec"]["noise"], Spec.from_dict(r["spec"]).code, r["spec"]["L"]), r["key"])
    return [order[k] for k in sorted(order, key=lambda k: (k[0], ["repetition", "rotated", "unrotated"].index(k[1]), k[2]))]


def _ratio(a: dict | None, b: dict | None, key: str = "median") -> str:
    if not a or not b or a.get("status") != "ok" or b.get("status") != "ok" or a.get(key) is None or b.get(key) is None:
        return "-"
    r = a[key] / b[key]
    return f"{r:.3g}"


def speed_table(records, step: str, *, first: bool = False) -> str:
    idx = index(records)
    specs = {r["key"]: r["spec"] for r in records}
    unpack = step in ("frame_sample", "dem_sample") and not first
    head = ["noise", "circuit", "sdim", "xtim"] + (["xtim + unpack"] if unpack else []) + ["sdim / xtim"]
    body = []
    for key in _speed_rows(records):
        s, x = idx.get(("sdim", key, step)), idx.get(("xtim", key, step))
        if s is None and x is None:
            continue
        row = [specs[key]["noise"], _label(specs[key]), cell(s, first=first), cell(x, first=first)]
        if unpack:
            u = (x or {}).get("extra", {}).get("unpack_s_per_shot")
            row.append(fmt_seconds(x["median"] + u) if x and x.get("status") == "ok" and u is not None else "-")
        row.append(_ratio(s, x, "first" if first else "median"))
        body.append(row)
    return markdown_table(head, body)


def speed_summary(records) -> str:
    """Per step: on how many circuits each tool is faster, and the range of the ratio sdim / xtim."""
    idx = index(records)
    out = []
    for step in SPEED_STEPS:
        ratios = []
        for key in _speed_rows(records):
            s, x = idx.get(("sdim", key, step)), idx.get(("xtim", key, step))
            if s and x and s.get("status") == "ok" and x.get("status") == "ok" and s.get("median") and x.get("median"):
                ratios.append(s["median"] / x["median"])
        if not ratios:
            continue
        fast = sum(r > 1 for r in ratios)
        out.append(f"- `{step}`: xtim faster on {fast} of {len(ratios)} circuits, sdim on {len(ratios) - fast}; "
                   f"sdim / xtim from {min(ratios):.3g} to {max(ratios):.3g}.")
    return "\n".join(out)


def _verdicts(rows, key: str = "verdict") -> str:
    counts = OrderedDict()
    for c in rows:
        counts[c.get(key, "error")] = counts.get(c.get(key, "error"), 0) + 1
    return ", ".join(f"{n} {v}" for v, n in counts.items()) or "none"


def _stats_table(rows) -> str:
    body = [[c["key"], c["pair"], c["verdict"], f"{c['tests']:,}", f"{c['max_abs_z']:.2f}", f"{c['threshold']:.2f}",
             f"{c['mean_z2']:.2f}", f"{c['shots'][0]:,} / {c['shots'][1]:,}", f"{c['median_rate']:.4f}",
             f"{c['resolution']:.1e}"] for c in rows]
    return markdown_table(["circuit", "samplers", "verdict", "tests", "max abs z", "threshold", "mean z^2",
                           "shots", "median rate", "resolution"], body)


def _lines_table(rows) -> str:
    body = [[c["key"], c["verdict"], f"{c['lines'][0]} / {c['lines'][1]}", f"{c['symptoms'][0]} / {c['symptoms'][1]}",
             str(c["common"]), f"{c['only'][0]} / {c['only'][1]}", f"{c['only_max'][0]:.2e} / {c['only_max'][1]:.2e}",
             f"{c['max_abs']:.2e}", f"{c['max_rel']:.2e}", f"{c['empty'][0]:.2e}"] for c in rows]
    return markdown_table(["circuit", "verdict", "lines sdim / xtim", "symptoms sdim / xtim", "common",
                           "only sdim / only xtim", "largest p only in sdim / xtim", "max abs diff",
                           "max rel diff", "sdim empty-symptom p"], body)


def _decomposition_table(rows) -> str:
    body = []
    for c in rows:
        if "error" in c:
            body.append([c["key"], "error", "-", "-", "-", c["error"][:120]])
        else:
            body.append([c["key"], c["verdict"], str(c["lines"]), str(c["split"]), str(c["max_parts"]),
                         f"{c['max_rel']:.2e}"])
    return markdown_table(["circuit", "composed parts = plain DEM", "lines", "lines split by ^", "most parts",
                           "max rel diff"], body)


def _qudit_table(records) -> str:
    rows = [r for r in records if r.get("group") in ("qudits", "support")]
    body = [[r["key"], r["step"], r["status"], (r.get("reason") or "").splitlines()[0][:140] if r.get("reason") else ""]
            for r in rows]
    return markdown_table(["circuit", "step", "xtim", "reason"], body)


T_GATES = """\
### T gates

Neither tool's T-gate route is timed here: xtim runs T gates on qubits and sdim runs them at odd
prime d >= 3, so no circuit runs in both, and a timing would not compare like with like. This
section states what each tool supports and how its extended DEM is built, from the two tools'
documentation and code (xtim `docs/xdem.md`, `docs/xtim_simulable_class.md`, `docs/usage.md`;
sdim `sdim/magic.py`, `sdim/tableau/MAGIC.md`).

What each tool supports:

| | xtim | sdim |
|---|---|---|
| Dimension | qubits only | odd prime d >= 3 below 2^31; d = 2 and composite d are refused (`UNSUPPORTED_DIMENSION`) |
| Non-Clifford gates | `T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, and `TPP` / `TPP_DAG` (Pauli-product pi/8 rotations), on top of stim's gates | `T` and `T_INV` on top of sdim's qudit Clifford gates: T = diag(omega^(k^3/6)) for d >= 5 and diag(1, xi, xi^-1) with xi = e^(2 pi i/9) at d = 3 |
| Accepted circuits | the pi/8 rotations, folded back through the Cliffords, mutually commute ("generalized T-depth 1"); a same-axis pair that multiplies to a Clifford merges (`T; H; T; T` is accepted). Otherwise refused by class: `OUTSIDE_T_DEPTH_1`, `NONCOMMUTING_MAGIC`, `LAW_LIMITATION_PROPAGATION` | the axes of all `T` / `T_INV` gates commute pairwise as written, with no merging (`T; H; T; T_INV` is refused), and every detector and observable is deterministic without noise. Otherwise `NONCOMMUTING_T_GATES` or `NONDETERMINISTIC_DETECTOR`, naming the gates or the detector |
| Circuit sampler | the twirl record sampler: the exact joint law of the records; its cost grows with chi = 2^(rank of the folded layer) | `sdim.magic.compile_sampler`: the exact law (offset plus coin space, `MAGIC.md` 6.4); the faults come from the walk of `sdim.dem`'s sampler |
| Extended DEM | `detector_error_model_text(format="xdem")`, sampled by `xtim.XdemSampler` | `sdim.magic.to_dem` (a `MagicDetectorErrorModel`), sampled by `compile_sampler`, with a text form that reads back to an equal object |
| Model for a decoder | the stim DEM, in which a fault before a T or CCZ gate that leaves a Clifford error (an S or CZ residue) is written as its own independent pattern lines `error[clifford:f<id>]` on at most `clifford_cutoff` detectors (2 by default, graphlike; `math.inf` keeps every pattern, exact, for v <= 12 coins), or with `erasure=True` as one `erasure[...]` line (a research option that no decoder reads) | `to_generator_lines(approximate=True)`: per mechanism, lines spanning the smallest subspace that holds all its outcomes (the first-order decoder model, `MAGIC.md` 6.6); it keeps the support of each mechanism, not its law |
| Decoder in the loop | `XdemSampler.score` / `infidelity` with the user's decoder and a correction (`r2b` by default, or `optimal`) | not implemented (corrections that depend on measured detectors are an open point of `MAGIC.md`) |

How the extended DEM is built. xtim defines the extended detector error model in `docs/xdem.md`
(sections 1 to 3); sdim's `MAGIC.md` gives its qudit version, after that definition and I. H. Kim,
"Extended detector error model" (arXiv 2612.09313). In both, the outcome of a set of fired faults
is uniform on an offset plus a span of coins, over GF(2) in xtim and over Z_d in sdim. The
objects:

| Object | xtim (xdem version 1) | sdim (`MagicDetectorErrorModel`) |
|---|---|---|
| Model register | n readout, r gauge and m hidden-syndrome qubits | one readout qudit per detector and observable and the gauge columns that the compression of the gauge rows keeps; no hidden qudits: they belong to the operator form of `MAGIC.md` 5.4, which `sdim.magic` does not build (its law needs only the rows tau) |
| One axis per T location | `axis Q<a> [sign -] img <D.. L..> gauge <g..> hidden <h..>` | `AXIS A<g> T|T_INV b img | kappa`: the gate's sign, a phase b_g in Z_d, the image over the targets and the gauge row |
| A fault | `error(p) <targets> x <Q..> rot <+-Q..> late <+-Q..>`: the flips, the axes its X part anticommutes with (tau), and its pi/4 rotations E in Z_4, folded to +-1, split at t_c | `ERROR(p)` (a subgroup of faults) or `ERROR[T<k>]` (a table of faults) with rows `D<j>=v A<g>=v`: the symptom f and the axis shifts tau, in Z_d |
| What a fault does to later T gates | it leaves a pi/4 rotation about each axis it shifts, and its X part negates every later rotation about the axes in `x`, so the lines act in file (time) order | it leaves a quadratic phase gate with exponent e = lambda sigma tau, linear in the fault, and a Pauli quadratic in the fault; an X part adds a Pauli instead of negating, so the composite depends only on the summed rows (F, T) and the order of the faults does not enter |
| Clifford circuit | the text is the stim DEM, byte for byte | the mechanisms are those of `sdim.dem` with no axis entries |

Cost per shot: xtim's DEM sampler composes the fired lines in file order; sdim's adds up the
fired rows and then draws one coin per gauge column of the rotated axes, in O(sum over rotated
axes of (|kappa_g| + |img_g|)), with nothing that depends on d (`MAGIC.md` section 11)."""


def report(data, out_dir) -> str:
    from pathlib import Path
    records = data["records"]
    a = data.get("analysis", {})
    text = []
    text.append(
        "Correctness at p = 0.01. Two-proportion z-tests of the detector and observable statistics of two samplers: "
        "every column's non-zero rate, every pair's joint non-zero rate and every histogram cell, with a Bonferroni "
        "threshold at family-wise level 1e-3. `xtim twirl` is xtim's twirl record sampler, which draws each noise "
        "channel as one mechanism with its disjoint alternatives; `sdim frame` is sdim's circuit sampler "
        "(`Program.sample_detectors`); `DEM` is each tool's DEM sampler. `resolution` is the standard error of the "
        "difference of a rate at the median rate, so differences of a few times it are detected. `dep` is "
        "stim-style circuit noise "
        "(DEPOLARIZE1(p) on the data at the start of each round and after every H, DEPOLARIZE2(p) after every CX, "
        "X_ERROR(p) after every reset and before every measurement). `biased10` is the same with every "
        "DEPOLARIZE1(p) replaced by PAULI_CHANNEL_1(p / 22, p / 22, 10 p / 11), a Z bias of 10; sdim gets that "
        "channel as N1 with per-class probabilities, which its DEM splits exactly into subgroup mechanisms.\n")
    text.append(f"Verdicts: {_verdicts(a.get('stats', []))} (of {len(a.get('stats', []))} comparisons).\n")
    text.append(_stats_table(a.get("stats", [])))
    text.append(
        "\nDEM lines. sdim's lines are `DetectorErrorModel.to_lines()` (each with the probability that it moves "
        "the outcome); xtim's are the `error(p)` lines of `detector_error_model_text()` (exact: no approximation of "
        "disjoint errors, no decomposition). The lines of each tool are grouped by symptom and the lines of a "
        "group combined as independent events (p + q - 2pq). `only` counts symptoms that one tool has and the "
        "other does not; the differences are over the common symptoms, relative to xtim's probability.\n")
    text.append(f"Verdicts: {_verdicts(a.get('lines', []))} (of {len(a.get('lines', []))} circuits).\n")
    text.append(_lines_table(a.get("lines", [])))
    text.append(
        "\nBoth DEMs are exact, so after merging by symptom the probabilities should agree to rounding. A "
        "mechanism that is uniform on a group of 2^k Paulis and fires with probability pi is exactly 2^k - 1 "
        "independent lines, one per non-identity element, each with probability q where (1 - 2q)^(2^(k-1)) = "
        "1 - pi. stim's format, which xtim writes, splits DEPOLARIZE1, DEPOLARIZE2 and PAULI_CHANNEL_1 into "
        "such independent lines. sdim splits the biased channel into subgroup mechanisms by a Moebius inversion "
        "of the channel's Fourier transform (xtim also solves each channel exactly from its Fourier "
        "coefficients): here one uniform on {I, Z} and one uniform on the whole group, and none on {I, X}, whose "
        "rate is 0 because px = py. `to_lines` writes each as its independent lines.\n")
    text.append(
        "\nxtim's decomposed DEM (`decompose_errors=True`, the form a matching decoder reads): each line's "
        "`^`-separated parts are XORed back into one symptom and compared with the plain DEM the same way.\n")
    text.append(_decomposition_table(a.get("decomposition", [])))

    text.append(
        f"\nSpeed at p = 0.001, {data.get('threads', 1)} thread per tool. Each cell is the median of the timed "
        "runs after a warm-up, with the minimum and maximum. `sdim / xtim` is the ratio of the medians: above 1 "
        "xtim is faster, below 1 sdim is faster. xtim's samplers return bit-packed bytes (stim's b8 order); sdim's "
        "return one byte per value. `xtim + unpack` adds the time of `numpy.unpackbits` to one byte per value. "
        "xtim's `build` is `xtim.Circuit(to_stim_text(ir))` (writing the text and parsing it); sdim's builds an "
        "`sdim.Circuit` from the IR. `dem` is xtim's `detector_error_model_text()` (the stim-format text) and "
        "sdim's `DetectorErrorModel.from_circuit`. xtim's frame sampler is its twirl record sampler (self-check "
        "off), sdim's its compiled `Program`; xtim's DEM sampler is `XdemSampler` with `status=False, "
        "compute_cspace=False`, sdim's `DetectorErrorModel.compile_sampler`. The compile steps include one "
        "sampled shot.\n")
    summary = speed_summary(records)
    if summary:
        text.append(f"{LOADED}\n\n{summary}\n")
    for step in SPEED_STEPS:
        text.append(f"\n#### {step}\n\n{LOADED}\n")
        text.append(speed_table(records, step))
    text.append(f"\n#### First calls\n\nThe first call of each set-up step, which holds sdim's JIT compilation "
                f"(numba, cached on disk after the first process) and xtim's first parse.\n\n{LOADED}\n")
    for step in ("frame_compile", "dem_compile"):
        text.append(f"\n{step}, first call:\n")
        text.append(speed_table(records, step, first=True))
    text.append(f"\n#### Fitted exponents\n\nb in time ~ L^b, a least-squares fit over the distances of each "
                f"family.\n\n{LOADED}\n")
    speed = [r for r in records if r.get("group") == "speed"]
    text.append(exponent_table(speed, SPEED_STEPS, TOOLS))
    plots = []
    for name, where, title in (
            ("rotated", lambda s: s["family"] == "surface" and s["rotated"], "rotated surface code"),
            ("repetition", lambda s: s["family"] == "repetition", "repetition code")):
        for noise in NOISES:
            path = Path(out_dir) / f"xtim_{name}_{noise}.png"
            if plot(speed, ["frame_sample", "dem_sample", "dem"], TOOLS, path,
                    where=lambda s, w=where, n=noise: w(s) and s["noise"] == n,
                    title=f"sdim and xtim, {title}, {noise}, p = 0.001"):
                plots.append(f"![{name} {noise}]({path.name})")
    if plots:
        text.append(f"\n{LOADED}\n\n" + "\n".join(plots))

    text.append("\n### Steps xtim has no equivalent of, and d > 2\n")
    text.append(_qudit_table(records))
    failed = reasons([r for r in records if r.get("group") in ("stats", "speed")])
    if failed:
        text.append("\nOther cells that are not numbers:\n\n" + failed)
    text.append("\n" + T_GATES)
    return "\n".join(text)
