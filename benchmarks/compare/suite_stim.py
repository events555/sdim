"""
Suite "stim": sdim against stim at d = 2, for correctness and for speed.

Correctness, on the same circuits in both tools:

(a) Statistics. Detector and observable marginals and pairwise joint rates of stim's circuit
    sampler against sdim's, and of stim's DEM sampler against sdim's, plus sdim's DEM sampler
    against stim's circuit sampler, by `harness.compare_stats` (two-proportion z-tests with a
    Bonferroni threshold). Rotated, unrotated and repetition codes at L = 3 (10**7 shots) and
    L = 5 (10**6 shots), noise dep, dep1 and biased, p = 0.01.
(b) DEMs mechanism by mechanism. sdim's line mechanisms (`dem_lines`, from `to_lines`) against
    stim's undecomposed model, flattened. Both are grouped by symptom (the detectors and
    observables flipped), the probabilities in a group are combined as independent events
    (p + q - 2pq), and the groups are matched; the table gives the counts and the largest
    absolute and relative difference of matched probabilities.
(c) Logical error rate with PyMatching (2.4.0 in both environments), 10**6 shots each, compared
    by Wilson intervals and z-scores. stim's circuit sampler is decoded by
    `pymatching.Matching.from_detector_error_model` on stim's model with `decompose_errors=True`;
    the stim job also writes that model to the runner's exchange directory. sdim's circuit
    sampler is decoded twice, shot by shot: by shepherd's "pymatching" decoder built from sdim's
    DEM (each tool with its own decoder), and by PyMatching built from stim's file (the same
    decoder as stim's, so that a difference in rate is the samplers'). The verdict uses the
    second; McNemar's z on the shots where the two decoders of sdim's shots disagree measures
    the decoders' difference. The stim job runs first, so that its model is there.

Speed: the steps build, dem, frame_compile, frame_sample, dem_compile, dem_sample,
decoder_compile and decode of both tools against L, at p = 0.001 with noise dep, one thread
each; stim's jobs end with its samplers' unpacked output (frame_sample_unpacked,
dem_sample_unpacked). stim simulates qubits only: a few stim jobs at d > 2 record "not supported".

`analyse` keeps its verdicts in the records ("compare" in the extra of sdim's records) and
drops the raw counts (pair counts, histograms, DEM lines), so that the saved JSON stays small;
`--report-only` reuses the stored verdicts.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

from circuits import Spec
from harness import compare_rates, compare_stats, z_threshold
from report import (STATS_COLUMNS, STATS_TESTS, cell, detectable_cell, exponent_table, fmt_seconds, loaded,
                    markdown_table, plot, reasons)

TITLE = "stim at d = 2: sdim against stim"
ORDER = 20

TOOLS = ["sdim", "stim"]
CODES = (("rotated", "surface", True), ("unrotated", "surface", False), ("repetition", "repetition", True))
NOISES = ("dep", "dep1", "biased")
STATS_P = 0.01
LER_P = {"surface": 0.005, "repetition": 0.01}
SPEED_P = 0.001
# Bounded by sdim's per-call steps (dem, frame_compile, decoder_compile), which take seconds
# each at rotated L = 21 and unrotated L = 17.
SPEED_L = {"rotated": (3, 5, 7, 9, 11, 13, 15, 17, 21),
           "unrotated": (3, 5, 7, 9, 11, 13, 15, 17),
           "repetition": (3, 5, 9, 17, 33, 65, 101)}
SPEED_STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
               "decoder_compile", "decode"]
PER_SHOT = ("frame_sample", "dem_sample", "decode")
# stim's samplers with bit_packed=False, run after the other steps (see the stim adapter).
UNPACKED = {"frame_sample": "frame_sample_unpacked", "dem_sample": "dem_sample_unpacked"}
QUDIT_D = (3, 5, 65537, 2147483629)


def _spec(code: str, L: int, **kw) -> Spec:
    family, rotated = {c: (f, r) for c, f, r in CODES}[code]
    return Spec(family, L, rotated=rotated, **kw)


def jobs(quick: bool):
    from run import Job
    out = []
    # (a) and (b): statistics and DEM lines.
    sizes = ((3, 20_000),) if quick else ((3, 10_000_000), (5, 1_000_000))
    noises = ("dep", "biased") if quick else NOISES
    for L, shots in sizes:
        for code, _, _ in CODES:
            for noise in noises:
                spec = _spec(code, L, noise=noise, p=STATS_P)
                for tool in TOOLS:
                    out.append(Job(tool, spec, ["dem_lines", "stats_frame", "stats_dem"],
                                   {"shots": shots, "chunk": 1 << 16}, group="stats"))
    # (c): logical error rates.
    for L in ((3,) if quick else (3, 5)):
        for code, family, _ in CODES:
            spec = _spec(code, L, noise="dep", p=LER_P[family])
            # stim first: its job writes the decomposed model that sdim's shots are also decoded with.
            for tool, option in (("stim", "export_dem"), ("sdim", "stim_graph")):
                out.append(Job(tool, spec, ["ler"],
                               {"shots": 20_000 if quick else 1_000_000, "chunk": 1 << 15,
                                "options": {"ler_sampler": "frame", option: True}}, group="ler"))
    # Speed against L.
    for code, _, _ in CODES:
        for L in ((3, 5) if quick else SPEED_L[code]):
            spec = _spec(code, L, noise="dep", p=SPEED_P)
            settings = {"target": 0.05, "repeats": 3, "min_batch": 1024} if quick else {}
            for tool in TOOLS:
                steps = SPEED_STEPS + (list(UNPACKED.values()) if tool == "stim" else [])
                out.append(Job(tool, spec, steps, settings, group="speed"))
            out.append(Job("sdim", spec, ["decoder_compile", "decode"],
                           {**settings, "options": {"decoder_settings": {"fast": True}}},
                           group="speed_fast_decode"))
    # stim at d > 2.
    for d in ((3,) if quick else QUDIT_D):
        out.append(Job("stim", _spec("rotated", 3, d=d, noise="dep", p=SPEED_P), ["build"], {}, group="qudit"))
    return out


# --------------------------------------------------------------------------------------------
# Analysis


def _by_key(records, group):
    out = OrderedDict()
    for r in records:
        if r.get("group") == group and r.get("step"):
            out.setdefault(r["key"], {})[(r["tool"], r["step"])] = r
    return out


def _symptoms(lines) -> dict:
    """{(detectors, observables): probability}, lines with one symptom combined as independent."""
    groups: dict = {}
    for p, dets, obs in lines:
        key = (tuple(sorted(t for t, c in dets if c % 2)), tuple(sorted(t for t, c in obs if c % 2)))
        if key == ((), ()):
            continue
        q = groups.get(key, 0.0)
        groups[key] = q + p - 2 * q * p
    return groups


def compare_dem_lines(sdim_lines, stim_lines) -> dict:
    """Matches two DEMs by symptom (see the module docstring)."""
    a, b = _symptoms(sdim_lines), _symptoms(stim_lines)
    both = a.keys() & b.keys()
    abs_diff = max((abs(a[k] - b[k]) for k in both), default=0.0)
    rel_diff = max((abs(a[k] - b[k]) / max(a[k], b[k]) for k in both if max(a[k], b[k]) > 0), default=0.0)
    only_a = [a[k] for k in a.keys() - both]
    only_b = [b[k] for k in b.keys() - both]
    return {"sdim_lines": len(sdim_lines), "stim_errors": len(stim_lines), "sdim_symptoms": len(a),
            "stim_symptoms": len(b), "matched": len(both), "only_sdim": len(only_a), "only_stim": len(only_b),
            "only_max_p": max(only_a + only_b, default=0.0), "max_abs_diff": abs_diff,
            "max_rel_diff": rel_diff, "max_p": max(list(a.values()) + list(b.values()), default=0.0),
            "verdict": "agree" if not only_a and not only_b and rel_diff < 1e-9 else "differ"}


STATS_PAIRS = (("frame vs frame", "stats_frame", "stats_frame"),
               ("DEM vs DEM", "stats_dem", "stats_dem"),
               ("sdim DEM vs stim frame", "stats_dem", "stats_frame"))


def analyse(records, quick):
    stats_rows, dem_rows, ler_rows = [], [], []
    for key, recs in _by_key(records, "stats").items():
        anchor = next((recs[("sdim", s)] for s in ("dem_lines", "stats_frame", "stats_dem")
                       if recs.get(("sdim", s), {}).get("status") == "ok"), None)
        stored = (anchor or {}).get("extra", {}).get("compare", {})
        row = {"key": key, "spec": next(iter(recs.values()))["spec"]}
        for name, a_step, b_step in STATS_PAIRS:
            a, b = recs.get(("sdim", a_step)), recs.get(("stim", b_step))
            if a and b and a.get("status") == "ok" and b.get("status") == "ok" and "pairs" in a["extra"]["stats"]:
                row[name] = compare_stats(a["extra"]["stats"], b["extra"]["stats"])
            elif name in stored:
                row[name] = stored[name]
        a, b = recs.get(("sdim", "dem_lines")), recs.get(("stim", "dem_lines"))
        if a and b and a.get("status") == "ok" and b.get("status") == "ok" and "lines" in a["extra"]:
            row["dem"] = compare_dem_lines(a["extra"]["lines"], b["extra"]["lines"])
        elif "dem" in stored:
            row["dem"] = stored["dem"]
        if anchor is not None:
            anchor.setdefault("extra", {})["compare"] = {k: v for k, v in row.items() if k not in ("key", "spec")}
        for r in recs.values():
            extra = r.get("extra", {})
            extra.pop("lines", None)
            if "stats" in extra:
                extra["stats"].pop("pairs", None)
                extra["stats"].pop("hist", None)
        if any(name in row for name, _, _ in STATS_PAIRS):
            stats_rows.append(row)
        if "dem" in row:
            dem_rows.append({"key": key, "spec": row["spec"], **row["dem"]})
    pairs = []
    for key, recs in _by_key(records, "ler").items():
        a, b = recs.get(("sdim", "ler")), recs.get(("stim", "ler"))
        if a and b and a.get("status") == "ok" and b.get("status") == "ok":
            ea, eb = a["extra"], b["extra"]
            pairs.append((key, a["spec"], ea, eb, compare_rates(ea["errors"], ea["shots"], eb["errors"], eb["shots"])))
    threshold = z_threshold(len(pairs)) if pairs else 0.0
    for key, spec, ea, eb, c in pairs:
        row = {"key": key, "spec": spec, "sdim": [ea["errors"], ea["shots"]], "stim": [eb["errors"], eb["shots"]],
               **c, "threshold": threshold}
        z = c["z"]
        if "errors_stim_graph" in ea:
            same = compare_rates(ea["errors_stim_graph"], ea["shots"], eb["errors"], eb["shots"])
            n10, n01 = ea["discordant"]
            row["same_graph"] = {"sdim": [ea["errors_stim_graph"], ea["shots"]], "rate": same["rate"][0],
                                 "interval": same["interval"][0], "z": same["z"]}
            row["decoders"] = {"discordant": [n10, n01],
                               "mcnemar_z": (n10 - n01) / math.sqrt(n10 + n01) if n10 + n01 else 0.0}
            z = same["z"]
        row["verdict"] = "agree" if abs(z) <= threshold else "differ"
        ler_rows.append(row)
    return {"stats": stats_rows, "dem": dem_rows, "ler": ler_rows}


# --------------------------------------------------------------------------------------------
# Report


def _label(spec: dict) -> str:
    s = Spec.from_dict(spec)
    text = f"{s.code} L={s.L}"
    if s.noise != "dep" or s.p != SPEED_P:
        text += f" {s.noise if s.noise != 'biased' else f'biased eta={s.bias:g}'} p={s.p:g}"
    return text


def _span(values, fmt: str) -> str:
    """One value, or "min - max" of sorted values."""
    return fmt.format(values[0]) if len(values) == 1 else f"{fmt.format(values[0])} - {fmt.format(values[-1])}"


def _stats_section(rows) -> str:
    if not rows:
        return "No statistics."
    out = []
    total_tests, worst, verdicts = 0, 0.0, []
    for row in rows:
        cells = [_label(row["spec"])]
        first = next(row[n] for n, _, _ in STATS_PAIRS if n in row)
        present = [row[n] for n, _, _ in STATS_PAIRS if n in row]
        tests = sorted({c["tests"] for c in present})
        thresholds = sorted({round(c["threshold"], 2) for c in present})
        # Pairs of samplers can test different numbers of pairs (those zero on both sides are skipped).
        cells += [f"{first['shots'][0]:,} / {first['shots'][1]:,}", _span(tests, "{:,}"), _span(thresholds, "{:.2f}")]
        for name, _, _ in STATS_PAIRS:
            c = row.get(name)
            if c is None:
                cells.append("-")
                continue
            total_tests += c["tests"]
            worst = max(worst, c["max_abs_z"])
            verdicts.append(c["verdict"])
            mark = "" if c["verdict"] == "agree" else " **differ**"
            cells.append(f"{c['max_abs_z']:.2f} ({c['mean_z2']:.2f}){mark}")
        cells += [f"{first['median_rate']:.4f}", f"{first['resolution']:.1e}", detectable_cell(first)]
        out.append(cells)
    head = ["circuit", "shots sdim / stim", "tests", "threshold"] + \
           [f"{n}: max abs z (mean z^2)" for n, _, _ in STATS_PAIRS] + \
           ["median rate", "resolution", "detectable"]
    agree = verdicts.count("agree")
    text = (f"Two-proportion z-tests, sdim against stim, of {STATS_TESTS}. At d = 2 only the rates and "
            f"joint rates apply: the value 1 is the non-zero rate, and D_i + D_j != 0 follows from the "
            f"rates and the joint rate. {STATS_COLUMNS}. frame is the circuit (Pauli frame) sampler, DEM the "
            "detector-error-model sampler.\n\n")
    text += markdown_table(head, out)
    text += (f"\n\n{agree} of {len(verdicts)} comparisons agree. The largest |z| over all "
             f"{total_tests:,} tests is {worst:.2f}; the Bonferroni threshold for all of them at "
             f"family-wise level 1e-3 is {z_threshold(total_tests):.2f}.")
    return text


def _dem_section(rows) -> str:
    if not rows:
        return "No DEMs."
    out = []
    for r in rows:
        out.append([_label(r["spec"]), f"{r['sdim_lines']:,}", f"{r['stim_errors']:,}", f"{r['matched']:,}",
                    f"{r['only_sdim']:,}", f"{r['only_stim']:,}", f"{r['max_p']:.3g}",
                    f"{r['max_abs_diff']:.1e}", f"{r['max_rel_diff']:.1e}", r["verdict"]])
    head = ["circuit", "sdim lines", "stim errors", "symptoms matched", "only sdim", "only stim",
            "largest p", "max abs diff", "max rel diff", "verdict"]
    text = ("sdim's model expanded into independent lines (`to_lines`) against stim's "
            "`detector_error_model()` without decomposition, flattened. Each side is grouped by "
            "symptom (the set of detectors and observables a mechanism flips), probabilities in "
            "a group combined as independent events (p + q - 2pq), and the groups matched. "
            "`only sdim` / `only stim` count symptoms that one model has and the other has not; "
            "the differences are over the matched symptoms. The verdict is \"agree\" when every "
            "symptom matches and the relative differences are below 1e-9.\n\n")
    return text + markdown_table(head, out)


def _ler_section(rows) -> str:
    if not rows:
        return "No logical error rates."
    out = []
    same = all("same_graph" in r for r in rows)

    def rate(k, n, interval):
        return f"{k / n:.5f} [{interval[0]:.5f}, {interval[1]:.5f}]"

    for r in rows:
        (ka, na), (kb, nb) = r["sdim"], r["stim"]
        ia, ib = r["interval"]
        cells = [_label(r["spec"]), f"{na:,}", rate(kb, nb, ib), rate(ka, na, ia), f"{r['z']:+.2f}"]
        if same:
            g, dec = r["same_graph"], r["decoders"]
            k = g["sdim"][0]
            cells += [rate(k, na, g["interval"]), f"{g['z']:+.2f}",
                      f"{dec['discordant'][0]:,} / {dec['discordant'][1]:,}", f"{dec['mcnemar_z']:+.2f}"]
        out.append(cells + [r["verdict"]])
    head = ["circuit", "shots each", "stim [95%]", "sdim, shepherd's decoder [95%]", "z"]
    if same:
        head += ["sdim, stim's graph [95%]", "z (same decoder)",
                 "sdim shots: only shepherd fails / only stim's graph fails", "McNemar z"]
    head.append("verdict")
    text = ("Both tools sample the circuit (frame sampler) and decode with PyMatching 2.4.0; a shot fails when "
            "the predicted observable differs from the sampled one. stim's shots: "
            "`pymatching.Matching.from_detector_error_model` on `detector_error_model(decompose_errors=True)`, "
            "`decode_batch` on bit-packed shots. sdim's shots: shepherd's \"pymatching\" decoder compiled from "
            "sdim's DEM (`Decoder.create(\"pymatching\").compile_decoder_for_dem`), which decomposes sdim's "
            "hyperedges into edges itself, so its matching graph is not stim's. ")
    if same:
        text += ("Every sdim shot is also decoded by PyMatching built from stim's decomposed model (the file "
                 "the stim job wrote, `Matching.from_detector_error_model_file`), the same decoder as stim's "
                 "shots get: `z (same decoder)` compares the samplers alone and gives the verdict. `McNemar z` "
                 "compares the two decoders on the same sdim shots, (b - c) / sqrt(b + c) over the shots where "
                 "exactly one of them fails; `z` with shepherd's decoder mixes both differences. ")
    else:
        text += ("The two matching graphs are built differently, so part of a difference in rate can be the "
                 "decoders' rather than the samplers'. ")
    text += ("Intervals are Wilson 95%; `z` is the two-proportion z-score, and the verdict uses the Bonferroni "
             f"threshold over the {len(rows)} comparisons at family-wise level 1e-3 "
             f"(|z| <= {rows[0]['threshold']:.2f}).\n\n")
    return text + markdown_table(head, out)


def _ratio(a, b) -> str:
    if not a or not b or a.get("status") != "ok" or b.get("status") != "ok" or "median" not in a or "median" not in b:
        return "-"
    return f"{a['median'] / b['median']:.3g}"


def _speed_rows(records):
    keys = OrderedDict()
    for r in records:
        if r.get("group") == "speed":
            keys.setdefault(r["key"], r["spec"])
    return keys


def _extra_cell(rec, name: str) -> str:
    if not rec or rec.get("status") != "ok":
        return "-"
    x = rec.get("extra", {}).get(name)
    if not x or "median" not in x:
        return "-"
    return f"{fmt_seconds(x['median'])} ({fmt_seconds(x['min'])} - {fmt_seconds(x['max'])})"


def _ok(rec) -> bool:
    return bool(rec) and rec.get("status") == "ok" and "median" in rec


def _stim_best(idx, key, step):
    """stim's record of `step`, or of its unpacked variant when that is faster."""
    recs = [r for r in (idx.get(("stim", key, step)), idx.get(("stim", key, UNPACKED.get(step)))) if _ok(r)]
    return min(recs, key=lambda r: r["median"]) if recs else idx.get(("stim", key, step))


def _step_section(records, step: str) -> str:
    idx = {(r["tool"], r["key"], r["step"]): r for r in records if r.get("group") == "speed" and r.get("step")}
    keys = _speed_rows(records)
    extra_col = {"build": ("stim parse only", "parse"),
                 "dem": ("stim with decompose_errors=True", "decomposed")}.get(step)
    fast = _by_key(records, "speed_fast_decode") if step in ("decoder_compile", "decode") else {}
    head = ["circuit", "sdim"] + (["sdim fast"] if fast else []) + ["stim", "sdim / stim"]
    if extra_col:
        head.append(extra_col[0])
    if step in UNPACKED:
        head += ["stim unpacked", "sdim / stim (faster form)"]
    rows = []
    for key, spec in keys.items():
        a, b = idx.get(("sdim", key, step)), idx.get(("stim", key, step))
        if a is None and b is None:
            continue
        row = [_label(spec), cell(a)]
        if fast:
            row.append(cell(fast.get(key, {}).get(("sdim", step))))
        row += [cell(b), _ratio(a, b)]
        if extra_col:
            row.append(_extra_cell(b, extra_col[1]))
        if step in UNPACKED:
            row += [cell(idx.get(("stim", key, UNPACKED[step]))), _ratio(a, _stim_best(idx, key, step))]
        rows.append(row)
    return markdown_table(head, rows)


def _first_section(records) -> str:
    idx = {(r["tool"], r["key"], r["step"]): r for r in records if r.get("group") == "speed" and r.get("step")}
    fast = _by_key(records, "speed_fast_decode")
    rows = []
    for key, spec in _speed_rows(records).items():
        for tool in TOOLS:
            rows.append([_label(spec), tool] + [cell(idx.get((tool, key, s)), first=True) for s in SPEED_STEPS])
            if tool == "sdim" and key in fast:
                rows.append([_label(spec), "sdim fast"] +
                            [cell(fast[key].get((tool, s)), first=True) for s in SPEED_STEPS])
    return markdown_table(["circuit", "tool"] + SPEED_STEPS, rows)


def _who_is_faster(records) -> str:
    idx = {(r["tool"], r["key"], r["step"]): r for r in records if r.get("group") == "speed" and r.get("step")}
    keys = _speed_rows(records)
    lines = []
    for step in SPEED_STEPS:
        ratios = []
        for key, spec in keys.items():
            a, b = idx.get(("sdim", key, step)), _stim_best(idx, key, step)
            if _ok(a) and _ok(b):
                ratios.append((a["median"] / b["median"], _label(spec)))
        if not ratios:
            continue
        stim_faster = [r for r in ratios if r[0] > 1]
        sdim_faster = [r for r in ratios if r[0] < 1]
        lo, hi = min(ratios), max(ratios)
        text = f"- {step}{' (stim in its faster output form)' if step in UNPACKED else ''}: "
        text += f"stim faster in {len(stim_faster)} of {len(ratios)} circuits"
        text += f" (sdim / stim from {lo[0]:.3g} at {lo[1]} to {hi[0]:.3g} at {hi[1]})"
        if sdim_faster:
            text += "; sdim faster at " + ", ".join(f"{lab} ({1 / x:.3g}x)" for x, lab in sorted(sdim_faster))
        lines.append(text + ".")
    return "\n".join(lines)


def _qudit_section(records) -> str:
    rows = []
    for r in records:
        if r.get("group") == "qudit":
            rows.append([f"rotated L=3 d={r['spec']['d']}", r["step"], r["status"], (r.get("reason") or "")[:120]])
    if not rows:
        return ""
    return markdown_table(["circuit", "step", "stim", "reason"], rows)


def report(data, out_dir) -> str:
    records = data["records"]
    analysis = data.get("analysis", {})
    threads = data.get("threads", 1)
    parts = []
    parts.append("### Correctness\n")
    parts.append("#### Detector and observable statistics\n\n" + _stats_section(analysis.get("stats", [])))
    parts.append("#### Detector error models, mechanism by mechanism\n\n" + _dem_section(analysis.get("dem", [])))
    parts.append("#### Logical error rate\n\n" + _ler_section(analysis.get("ler", [])))
    speed = [r for r in records if r.get("group") == "speed"]
    if speed:
        parts.append("### Speed\n")
        parts.append(
            f"Noise dep at p = {SPEED_P:g}, L rounds at distance L, {threads} thread(s) per tool. "
            "Each cell is the median of the timed calls after a warm-up, with the minimum and maximum "
            "in parentheses; per-shot steps are in seconds per shot. `sdim / stim` above 1 means stim "
            "is faster by that factor. stim's samplers are timed with bit-packed output "
            "(`bit_packed=True`, 8 detectors per byte). The `stim unpacked` column times the same "
            "sampler with one bool per detector, the form sdim returns (sdim returns uint8 arrays, "
            "`dtype=\"auto\"`); neither form is faster at every size, so `sdim / stim (faster form)` "
            "and the summary below compare sdim with the faster of the two. The unpacked cells are "
            "timed after every other step of the stim job, because freeing an unpacked batch of "
            "about 10**6 shots raises glibc's dynamic mmap threshold, after which bit-packed "
            "sampling in the same process ran 3 to 5 times slower. "
            "sdim's DEM step does not decompose errors, so stim's `dem` column is "
            "`detector_error_model()` without `decompose_errors`; the decomposed model that "
            "PyMatching needs is in its own column. sdim's `decoder_compile` builds shepherd's "
            "matching graph from the undecomposed model (it decomposes hyperedges itself); stim's is "
            "`pymatching.Matching.from_detector_error_model` on the decomposed model. `decode` "
            "decodes detection events of the DEM sampler: " +
            ("shepherd's default `decode_shots` and its opt-in `fast=True` setting against stim's "
             "`decode_batch` on bit-packed shots. The fast decoder may break minimum-weight ties "
             "differently; ratios and the summary use the default, not the faster of the two."
             if _by_key(records, "speed_fast_decode") else
             "shepherd's `decode_shots` (one `decode_batch` call per block at q = 2) against "
             "`decode_batch` on bit-packed shots."))
        note = loaded(data)
        parts.append(f"{note}Who is faster, by step:\n\n" + _who_is_faster(records))
        for step in SPEED_STEPS:
            caveat = ("**Different matching graphs.** Shepherd decomposes hyperedges inside its decoder "
                      "build; Stim's graph is already decomposed. Predictions can differ on identical "
                      "syndromes. See the same-decoder logical error rates above.\n\n"
                      if step in ("decoder_compile", "decode") else "")
            parts.append(f"#### {step}\n\n{note}{caveat}" + _step_section(records, step))
        parts.append(f"#### First call in a warm process (compile or JIT included)\n\n{note}"
                     "Per-call steps: the first call alone. Per-shot steps: the first call of "
                     f"{16} shots, which holds any JIT compilation.\n\n" + _first_section(records))
        parts.append(f"#### Fitted exponents\n\n{note}Least-squares slope b of log(time) "
                     "against log(L), over the circuits of one code (at least 3 points).\n\n"
                     + exponent_table(speed, SPEED_STEPS, TOOLS))
        images = []
        for code, family, rotated in CODES:
            per_call = [s for s in SPEED_STEPS if s not in PER_SHOT]
            for kind, steps in (("per_shot", list(PER_SHOT)), ("per_call", per_call)):
                name = f"stim_{code}_{kind}.png"
                where = (lambda spec, f=family, r=rotated: spec["family"] == f and spec["rotated"] == r)
                if plot(speed, steps, TOOLS, Path(out_dir) / name, where=where,
                        title=f"{code}, noise dep p={SPEED_P:g}, {kind.replace('_', ' ')}"):
                    images.append(f"![{code} {kind}]({name})")
        if images:
            parts.append(f"#### Plots\n\n{note}" + "\n".join(images))
    qudit = _qudit_section(records)
    if qudit:
        parts.append("### d > 2\n\nstim simulates qubits only. At d > 2 its adapter reports the circuit "
                     "itself (`build`) as \"not supported\", and every other step needs it. The sdim suite "
                     "covers sdim at d > 2.\n\n" + qudit)
    why = reasons([r for r in records if r.get("group") != "qudit"])
    if why:
        parts.append("### Cells that are not numbers\n\n" + why)
    return "\n\n".join(parts)
