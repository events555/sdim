"""
Suite "quickqudits": sdim against QuickQudits at prime d.

QuickQudits (QUICK-JKU/QuickQudits) has a stabilizer tableau and a Pauli frame sampler for prime d,
with single-qudit Weyl noise channels, and measures every qudit once at the end of the circuit. It
has no reset, no two-qudit noise, no detectors and no detector error model. Both tools therefore
run the `fresh_ancillas=True` circuits with the single-qudit noise models "dep1" and "biased" (see
adapters/quickqudits_adapter.py for the translation and its op-by-op check).

* Correctness: the detector / observable statistics (`stats_frame`) and the measurement record
  statistics (`stats_measure`, the same record order on both sides) of the two frame samplers, by
  two-proportion z-tests (harness.compare_stats), at d = 3, 5, 7 and at the larger primes where
  QuickQudits' dense noise tables fit; and noiseless determinism (every detector 0 on the tableau
  and in the sampler) at d up to 2147483629.
* Speed against L and against q: circuit build, one noiseless shot on the tableau, sampler set-up,
  detector sampling (QuickQudits: its sampler plus `circuits.detector_values`) and raw measurement
  sampling, and sdim's DEM steps (QuickQudits has none).
"""

from __future__ import annotations

from collections import OrderedDict

from circuits import Spec
from harness import compare_stats
from report import cell, exponent_table, fmt_seconds, index, markdown_table, plot, reasons

TITLE = "sdim against QuickQudits at prime d"
ORDER = 40
TOOLS = ["sdim", "quickqudits"]

# Set to False once the full suite has been re-run on a quiet machine.
PROVISIONAL = True
LOADED = "Timings measured on a loaded machine; to be re-run."

CODES = (("repetition", True), ("surface", True), ("surface", False))
LARGE = (65537, 1000003, 2147483629)
SPEED_STEPS = ["build", "tableau_run", "frame_compile", "frame_sample", "measure_sample",
               "dem", "dem_compile", "dem_sample"]
STATS_STEPS = ["stats_frame", "stats_measure"]


def _spec(family, L, d, rotated=True, noise="dep1"):
    return Spec(family, L, d=d, rotated=rotated, noise=noise, p=0.01 if noise != "none" else 0.001,
                fresh_ancillas=True)


def _speed_spec(family, L, d, rotated=True, noise="dep1"):
    return Spec(family, L, d=d, rotated=rotated, noise=noise, p=0.001, fresh_ancillas=True)


def _q_L(quick: bool) -> int:
    """The distance of the sweep against q."""
    return 3 if quick else 5


def _in_q_sweep(record, quick: bool, noise: str = "dep1") -> bool:
    spec = record.get("spec", {})
    return (record.get("group", "").startswith("speed") and spec.get("family") == "surface" and spec.get("rotated")
            and spec.get("L") == _q_L(quick) and spec.get("noise") == noise and spec.get("p") == 0.001)


def jobs(quick: bool):
    from run import Job
    out = []

    def both(spec, steps, settings, group):
        for tool in TOOLS:
            out.append(Job(tool, spec, list(steps), dict(settings), group=group))

    # Correctness: statistics of the two frame samplers with frequent errors (p = 0.01).
    if quick:
        stats = [(_spec("surface", 3, 3), 20_000), (_spec("repetition", 3, 5, noise="biased"), 20_000),
                 (_spec("surface", 3, 257, rotated=False), 10_000)]
    else:
        stats = []
        for d in (3, 5, 7):   # most shots at d = 3, where a wrong noise normalisation (8/9) would show most
            for family, rotated in CODES:
                for noise in ("dep1", "biased"):
                    stats.append((_spec(family, 3, d, rotated, noise), 300_000 if d == 3 else 100_000))
        stats += [(_spec("surface", 5, 3), 100_000), (_spec("surface", 5, 5, noise="biased"), 100_000),
                  (_spec("surface", 5, 7, rotated=False), 100_000), (_spec("repetition", 5, 3, noise="biased"), 100_000)]
        for d in (257, 1031):
            for noise in ("dep1", "biased"):
                stats.append((_spec("surface", 3, d, noise=noise), 100_000))
    for spec, shots in stats:
        both(spec, ["build"] + STATS_STEPS, {"shots": shots, "chunk": 1 << 15, "repeats": 1, "warmups": 0},
             "stats")

    # Determinism without noise, up to the largest prime below 2**31.
    det = [(_spec("surface", 3, d, noise="none")) for d in ((3, 2147483629) if quick else (3,) + LARGE)]
    if not quick:
        det += [_spec(f, 3, d, r, noise="none") for d in LARGE for f, r in CODES if (f, r) != ("surface", True)]
        det += [_spec("surface", 7, d, noise="none") for d in LARGE]
    for spec in det:
        both(spec, ["tableau_run"] + STATS_STEPS, {"shots": 2_000 if quick else 20_000, "chunk": 1 << 13},
             "determinism")

    # Speed against L at d = 3.
    if quick:
        sweep_L = [("surface", True, (3, 5))]
    else:
        sweep_L = [("surface", True, (3, 5, 7, 9, 11, 13)), ("repetition", True, (3, 5, 9, 13, 17, 25)),
                   ("surface", False, (3, 5, 7))]
    for family, rotated, Ls in sweep_L:
        for L in Ls:
            both(_speed_spec(family, L, 3, rotated), SPEED_STEPS, {}, "speed-L")

    # Speed against q at L = 5 (L = 3 for --quick); the d = 3 circuit is the one of the sweep in L.
    L = _q_L(quick)
    qs = (3, 257, 65537) if quick else (3, 5, 7, 11, 13, 31, 127, 257, 1031) + LARGE
    seen = {j.spec.key() for j in out}
    for q in qs:
        spec = _speed_spec("surface", L, q)
        if spec.key() not in seen:
            both(spec, SPEED_STEPS, {}, "speed-q")
    # QuickQudits' sampler without noise, where its noise tables do not fit.
    for q in ((3, 65537) if quick else (3, 257) + LARGE):
        both(_speed_spec("surface", L, q, noise="none"), ["frame_sample", "measure_sample"], {}, "speed-q-noiseless")
    return out


# --------------------------------------------------------------------------------------------
# Analysis


def analyse(records, quick):
    by = {}
    for r in records:
        if r.get("status") == "ok" and r["step"] in STATS_STEPS and r.get("group") in ("stats", "determinism"):
            by.setdefault((r["key"], r["step"]), {})[r["tool"]] = r
    stats = []
    for (key, step), per in by.items():
        if len(per) == 2:
            c = compare_stats(per["sdim"]["extra"]["stats"], per["quickqudits"]["extra"]["stats"])
            stats.append({"key": key, "step": step, "group": per["sdim"]["group"], "spec": per["sdim"]["spec"], **c})
    determinism = []
    for r in records:
        spec = r.get("spec", {})
        if spec.get("noise") == "none" and r.get("status") == "ok" and r["step"] in ("tableau_run", "stats_frame"):
            ex = r.get("extra", {})
            if r["step"] == "tableau_run":
                bad = ex.get("nonzero_detectors", 0) + ex.get("nonzero_observables", 0)
                shots = 1
            else:
                bad = sum(ex["stats"]["nonzero"])
                shots = ex["stats"]["shots"]
            determinism.append({"key": r["key"], "tool": r["tool"], "step": r["step"], "spec": spec,
                                "shots": shots, "nonzero": bad})
    for r in records:   # the tableau runs of the speed sweeps are noiseless too
        if r.get("status") == "ok" and r["step"] == "tableau_run" and r.get("spec", {}).get("noise") != "none":
            ex = r.get("extra", {})
            determinism.append({"key": r["key"], "tool": r["tool"], "step": "tableau_run", "spec": r["spec"],
                                "shots": 1, "nonzero": ex.get("nonzero_detectors", 0) + ex.get("nonzero_observables", 0)})
    translation = [{"key": r["key"], **{k: v for k, v in r.get("extra", {}).items()}}
                   for r in records if r["tool"] == "quickqudits" and r["step"] == "build" and r.get("status") == "ok"]
    return {"stats": stats, "determinism": determinism, "translation": translation}


# --------------------------------------------------------------------------------------------
# Report


def _label(spec: dict) -> str:
    s = Spec.from_dict(spec)
    text = f"{s.code} L={s.L} d={s.d} {s.noise}"
    if s.noise == "biased":
        text += f"({s.bias:g})"
    if s.noise != "none":
        text += f" p={s.p:g}"
    return text


def _select(records, group, quick):
    """The records of a table: a group, or for the sweeps in q every circuit of the sweep (d = 3 is in speed-L)."""
    if group == "speed-q":
        out = [r for r in records if _in_q_sweep(r, quick)]
    elif group == "speed-q-noiseless":
        out = [r for r in records if _in_q_sweep(r, quick, "none")]
    else:
        out = [r for r in records if r.get("group") == group]
    if group.startswith("speed-q"):
        out.sort(key=lambda r: r["spec"]["d"])
    return out


def _keys(records, step=None):
    return list(OrderedDict.fromkeys(r["key"] for r in records if step is None or r["step"] == step))


def _specs(records):
    return {r["key"]: r["spec"] for r in records if r.get("spec")}


def _ratio(a, b) -> str:
    if not a or not b or a.get("status") != "ok" or b.get("status") != "ok" or "median" not in a or "median" not in b:
        return "-"
    x = b["median"] / a["median"]
    return f"{x:.3g}"


def _step_rows(records, step, first=False):
    idx = index(records)
    specs = _specs(records)
    rows = []
    for key in _keys(records, step):
        a, b = idx.get(("sdim", key, step)), idx.get(("quickqudits", key, step))
        row = [_label(specs[key]), cell(a, first=first), cell(b, first=first)]
        if not first:
            row.append(_ratio(a, b))
        rows.append(row)
    return rows


def _timing_tables(records, steps, threads) -> str:
    parts = []
    for step in steps:
        rows = _step_rows(records, step)
        if not rows:
            continue
        unit = next((r.get("unit") for r in records if r["step"] == step and r.get("unit")), "s")
        parts.append(f"**{step}** ({'per shot' if unit == 's/shot' else 'per call'}; median (min - max) of "
                     f"the repeats; {threads} thread(s) per tool)\n")
        if PROVISIONAL:
            parts.append(LOADED + "\n")
        parts.append(markdown_table(["circuit", "sdim", "quickqudits", "quickqudits / sdim"], rows) + "\n")
    return "\n".join(parts)


def _first_tables(records, steps, threads) -> str:
    parts = []
    for step in steps:
        rows = [r for r in _step_rows(records, step, first=True) if r[1] not in ("-", "not supported")
                or r[2] not in ("-", "not supported")]
        if not rows:
            continue
        parts.append(f"**{step}**, first call ({threads} thread(s) per tool)\n")
        if PROVISIONAL:
            parts.append(LOADED + "\n")
        parts.append(markdown_table(["circuit", "sdim", "quickqudits"], rows) + "\n")
    return "\n".join(parts)


def _stats_section(data) -> str:
    rows = []
    for c in data["analysis"].get("stats", []):
        if c["group"] != "stats":
            continue
        rows.append([_label(c["spec"]), "detectors" if c["step"] == "stats_frame" else "measurements",
                     c["verdict"], f"{c['tests']:,}", f"{c['max_abs_z']:.2f}", f"{c['threshold']:.2f}",
                     f"{c['mean_z2']:.2f}", f"{c['shots'][0]:,}", f"{c['median_rate']:.4f}", f"{c['resolution']:.1e}"])
    text = ("Two-proportion z-tests of sdim's frame sampler against QuickQudits' Pauli frame sampler on the "
            "same circuits: for detectors and the observable (`stats_frame`) and for the measurement records "
            "(`stats_measure`, record k is the k-th M of the circuit on both sides), every column's non-zero "
            "rate, every pair's joint non-zero rate and, for d <= 16, every non-zero value of every column. "
            "`threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over all `tests`; `mean z^2` "
            "is near 1 when the two agree (it is lower when many tests are on rates near 0 or 1). "
            "`resolution` is the standard error of the difference of a rate at the median rate, so a "
            "difference of about threshold x resolution would be detected.\n\n")
    text += markdown_table(["circuit", "statistics", "verdict", "tests", "max abs z", "threshold", "mean z^2",
                            "shots each", "median rate", "resolution"], rows)
    return text


def _determinism_section(data) -> str:
    agg = OrderedDict()
    for row in data["analysis"].get("determinism", []):
        key = (_label(row["spec"]), row["step"])
        a = agg.setdefault(key, {})
        a[row["tool"]] = (row["nonzero"], row["shots"])
    rows = []
    for (label, step), per in agg.items():
        cells = []
        for tool in TOOLS:
            if tool in per:
                bad, shots = per[tool]
                cells.append(f"{'all 0' if bad == 0 else f'{bad:,} non-zero'} ({shots:,} shot{'s' if shots > 1 else ''})")
            else:
                cells.append("not run")
        rows.append([label, "tableau run" if step == "tableau_run" else "frame sampler"] + cells)
    meas = [c for c in data["analysis"].get("stats", []) if c["group"] == "determinism" and c["step"] == "stats_measure"]
    text = ("Detectors and the observable of the noiseless circuits must all be 0. `tableau run` is one shot "
            "of `tableau_run` (also the noiseless tableau runs of the speed sweeps), `frame sampler` the "
            "shots of `stats_frame`.\n\n")
    text += markdown_table(["circuit", "path"] + TOOLS, rows)
    if meas:
        text += ("\n\nMeasurement records of the noiseless circuits (which outcomes are random, and their "
                 "pairwise correlations; histograms for d <= 16), sdim against QuickQudits:\n\n")
        text += markdown_table(["circuit", "verdict", "tests", "max abs z", "threshold", "shots each"],
                               [[_label(c["spec"]), c["verdict"], f"{c['tests']:,}", f"{c['max_abs_z']:.2f}",
                                 f"{c['threshold']:.2f}", f"{c['shots'][0]:,}"] for c in meas])
    return text


def _tableau_split(records) -> str:
    sdim = {r["key"]: r for r in records if r["tool"] == "sdim" and r["step"] == "tableau_run" and r.get("status") == "ok"}
    rows = []
    for r in records:
        if r["tool"] != "quickqudits" or r["step"] != "tableau_run" or r.get("status") != "ok":
            continue
        ex = r.get("extra", {})
        s = sdim.get(r["key"])
        rows.append([_label(r["spec"]), f"{ex.get('qudits', 0):,}", ex.get("tableau_dtype", "?"),
                     fmt_seconds(ex.get("apply_circuit_s")), fmt_seconds(ex.get("measure_all_s")),
                     fmt_seconds(s["extra"].get("with_resets_s")) if s else "-"])
    return markdown_table(["circuit", "qudits", "QuickQudits tableau dtype", "QuickQudits apply_circuit",
                           "QuickQudits measure_all", "sdim with the R ops kept"], rows)


NOTES = """\
Modelling differences, all forced by what QuickQudits 1.0.1 supports:

- Both tools run the `fresh_ancillas=True` circuits: every round has its own ancillas, every qudit starts
  in |0> with an R right before its first use and is never touched after its measurement. QuickQudits
  has no reset, so its circuit leaves out R (the qudit is in |0> there) and keeps the noise after it.
  sdim runs the circuit with its RESETs (each one a measurement and a correction in its tableau and
  frame sampler), except in `tableau_run`, where both run the same gate list without R; the last column
  of the tableau table below is sdim's one run with the R ops kept.
- QuickQudits' samplers measure every qudit once, at the end (an M gate is a placeholder they skip).
  Since no qudit is used after its M, this gives the same distribution; record k is the final value of
  qudit `record_qudit[k]`.
- Noise "dep" (DEP2 after two-qudit gates) has no QuickQudits equivalent, so both tools run "dep1"
  (DEP1 on each qudit of a two-qudit gate instead) and "biased" (PAULI1). DEP1(p) is QuickQudits'
  scalar `add_noise_channel(q, p)` (1 - p for the identity, p / (d^2 - 1) for each other Weyl
  operator), XERR and PAULI1 are (d, d) tables of the probability of X^a Z^b.
- QuickQudits stores every noise channel as a dense table of d^2 probabilities and samples it with
  `rng.choice(d * d, p=table)` at every noise location of every sampling call, so noisy circuits at
  q >= 65537 need tens of GB or more: those cells are "memory", decided before trying (the reason gives
  the estimate). Without noise QuickQudits runs at every prime d up to 2147483629.
- QuickQudits has no detectors: its detector values are computed from its records by
  `circuits.detector_values` (NumPy), which is inside the timed `frame_sample` and `frame_compile` calls.
  `measure_sample` is its sampler alone. It has no detector error model, so the DEM steps are sdim only.
- Each QuickQudits sampling call runs the circuit on a fresh tableau and measures it for its reference
  (as each sdim call runs a reference shot), and returns int64 (shots, qudits) arrays; shots per call
  are capped so that a call stays within about 40% of the memory limit. For both tools the per-shot
  times therefore hold that reference run spread over the batch (at least `min_batch` = 4096 shots
  and 1 s per call), which is a large part of the per-shot time at the largest L.
- The QuickQudits circuit is built with its public API, creating each distinct noise model once with
  `add_noise_channel` and appending the same NoiseChannel gate elsewhere with `QuantumCircuit.append`;
  `add_noise_channel` at every location would rebuild and hash a d^2 table each time. The build step
  checks the translation op by op (gate, qudits, dagger flag, stored noise table) and checks the gate
  conventions on a small circuit at the job's d on QuickQudits' Python engine (the one its Pauli frame
  sampler uses); `tableau_run` checks them on its Numba engine after its timing.
- QuickQudits' `tableau_run` is `Tableau(n, d)`, `apply_circuit` (its Numba engine) and
  `measure_all`; sdim's is `Program(circuit).simulate(shots=1)` (its compiled tableau runner). Both
  include building the tableau.
"""


def report(data, out_dir) -> str:
    records = data["records"]
    quick = data.get("quick", False)
    threads = data.get("threads", 1)
    parts = [NOTES]

    parts.append("### Correctness: noisy statistics\n\n" + _stats_section(data))
    parts.append("### Correctness: noiseless determinism\n\n" + _determinism_section(data))
    tr = data["analysis"].get("translation", [])
    if tr:
        ok = sum(1 for t in tr if t.get("translation") == "checked op by op" and t.get("conventions") == "ok")
        parts.append(f"The QuickQudits build step checked the translation op by op and the gate conventions in "
                     f"{ok} of {len(tr)} circuits it built.")

    Lq = _q_L(quick)
    for group, title in (("speed-L", "Speed against L (d = 3, noise dep1, p = 0.001)"),
                         ("speed-q", f"Speed against q (rotated surface code, L = {Lq}, noise dep1, p = 0.001)"),
                         ("speed-q-noiseless", f"Sampling against q without noise (rotated, L = {Lq})")):
        steps = SPEED_STEPS if group != "speed-q-noiseless" else ["frame_sample", "measure_sample"]
        body = _timing_tables(_select(records, group, quick), steps, threads)
        if body:
            parts.append(f"### {title}\n\n" + body)

    parts.append("### First calls\n\nThe first call of each step, timed alone: it holds Numba compilation "
                 "(or loading Numba's on-disk cache), lazy imports (QuickQudits imports Matplotlib in its "
                 "first `add_noise_channel`) and first-touch allocation.\n\n"
                 + _first_tables(_select(records, "speed-L", quick), SPEED_STEPS, threads)
                 + "\n" + _first_tables([r for r in _select(records, "speed-q", quick) if r["spec"]["d"] != 3],
                                         SPEED_STEPS, threads))

    parts.append("### Tableau run in detail\n\n" + (LOADED + "\n\n" if PROVISIONAL else "") + _tableau_split(records))

    exp = ["### Fitted exponents\n\nLeast-squares b in median time ~ x^b over the sizes that ran.\n"]
    if PROVISIONAL:
        exp.append(LOADED + "\n")
    exp.append(exponent_table([r for r in records if r.get("group") == "speed-L"], SPEED_STEPS, TOOLS, x="L",
                              group=("family", "rotated", "d", "noise")) + "\n")
    if PROVISIONAL:
        exp.append(LOADED + "\n")
    exp.append(exponent_table(_select(records, "speed-q", quick) + _select(records, "speed-q-noiseless", quick),
                              SPEED_STEPS, TOOLS, x="d", group=("family", "rotated", "L", "noise")))
    exp.append("\nQuickQudits' noisy fits against q leave out q >= 65537, where its noise tables do not fit in "
               "memory.")
    parts.append("\n".join(exp))

    from pathlib import Path
    out_dir = Path(out_dir)
    plots = []
    if plot([r for r in records if r.get("group") == "speed-L"], ["tableau_run", "frame_sample", "measure_sample"],
            TOOLS, out_dir / "quickqudits_L.png", x="L",
            where=lambda s: s["family"] == "surface" and s["rotated"],
            title="rotated surface code, d = 3, fresh ancillas"):
        plots.append("![time against L](quickqudits_L.png)")
    if plot(_select(records, "speed-q", quick), ["tableau_run", "frame_sample", "measure_sample"], TOOLS,
            out_dir / "quickqudits_q.png", x="d", title=f"rotated surface code, L = {Lq}, fresh ancillas"):
        plots.append("![time against q](quickqudits_q.png)")
    if plots:
        parts.append("### Plots\n\n" + ("" if not PROVISIONAL else LOADED + "\n\n") + "\n\n".join(plots))

    why = reasons(records)
    if why:
        parts.append("### Cells that are not numbers\n\n" + why)
    return "\n\n".join(parts)
