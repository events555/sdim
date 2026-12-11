"""
The scoreboard of the comparison: every timing cell of `benchmarks/compare/results/<suite>.json`
where sdim and another tool both ran, as won, tied or lost, with the factor.

A cell is one (suite, circuit, step, call) where call is "warm" (the median of the timed calls)
or "first" (the first call, which holds any JIT or cache load). The factor is sdim's time over
the other tool's: below 1 - TIE sdim has won, above 1 + TIE it has lost, tied otherwise. For
stim's samplers the warm call uses the faster of stim's bit-packed and unpacked forms, as
COMPARISON.md does. Only the speed groups of each suite are counted (the timings in its tables);
the build timings of the statistics jobs (one call each) are left out.

Standard library only.

Example:
    python benchmarks/profile_scoreboard.py          # totals and the summary table
    python benchmarks/profile_scoreboard.py --full   # also every cell
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "compare", "results")

# A factor within 1 +- TIE is a tie: a quiet rerun of the comparison matched within 10% in 98%
# of its timing cells (COMPARISON.md).
TIE = 0.10
SUITES = ("stim", "xtim", "quickqudits")
SPEED_GROUPS = ("speed", "speed-L", "speed-q", "speed-q-noiseless")
UNPACKED = {"frame_sample": "frame_sample_unpacked", "dem_sample": "dem_sample_unpacked"}
STEP_ORDER = ["build", "tableau_run", "dem", "frame_compile", "frame_sample", "measure_sample",
              "dem_compile", "dem_sample", "decoder_compile", "decode"]


def _records(suite: str) -> tuple[list[dict], dict]:
    with open(os.path.join(RESULTS, f"{suite}.json")) as f:
        data = json.load(f)
    cols = data["columns"]
    return [dict(zip(cols, r)) for r in data["records"]], data["circuits"]


def verdict(factor: float) -> str:
    """"won", "tied" or "lost" for sdim's time over the other tool's."""
    if factor < 1 - TIE:
        return "won"
    if factor > 1 + TIE:
        return "lost"
    return "tied"


def cells() -> list[dict]:
    """One dict per timing cell: suite, other, key, spec, step, call, sdim, other_time, factor, verdict."""
    out = []
    for suite in SUITES:
        records, circuits = _records(suite)
        by = {(r["tool"], r["key"], r["step"]): r for r in records if r["group"] in SPEED_GROUPS}
        for (tool, key, step), r in sorted(by.items()):
            if tool != "sdim" or step not in STEP_ORDER:
                continue
            o = by.get((suite, key, step))
            if o is None:
                continue
            for call in ("warm", "first"):
                field = "median" if call == "warm" else "first"
                s, t = r.get(field), o.get(field)
                if call == "warm" and step in UNPACKED and t is not None:
                    u = by.get((suite, key, UNPACKED[step]))
                    if u is not None and u.get("median") is not None:
                        t = min(t, u["median"])
                if r["status"] != "ok" or s is None:
                    v, f = f"sdim {r['status']}", None
                elif o["status"] != "ok" or t is None:
                    v, f = "sdim only", None
                else:
                    f = s / t
                    v = verdict(f)
                out.append({"other": suite, "key": key, "spec": circuits.get(key, {}), "step": step,
                            "call": call, "unit": r["unit"], "sdim": s, "other_time": t, "factor": f,
                            "verdict": v})
    return out


def label(spec: dict) -> str:
    """"rotated q=2 d=5" (q the dimension, d the distance)."""
    code = "repetition" if spec.get("family") == "repetition" else (
        "rotated" if spec.get("rotated") else "unrotated")
    return f"{code} q={spec.get('d')} d={spec.get('L')}"


def _range(xs: list[dict]) -> str:
    if not xs:
        return ""
    lo = min(xs, key=lambda c: c["factor"])
    hi = max(xs, key=lambda c: c["factor"])
    return f"{lo['factor']:.3g} ({label(lo['spec'])}) to {hi['factor']:.3g} ({label(hi['spec'])})"


def summary_table(rows: list[dict]) -> str:
    """Counts per (other tool, step, call) with the factor range of the lost and the won cells."""
    groups = defaultdict(list)
    for c in rows:
        groups[(c["other"], c["step"], c["call"])].append(c)
    lines = ["| against | step | call | cells | won | tied | lost | lost: sdim / other | won: sdim / other |",
             "|---|---|---|---|---|---|---|---|---|"]
    for other in SUITES:
        for step in STEP_ORDER:
            for call in ("warm", "first"):
                cs = groups.get((other, step, call))
                if not cs:
                    continue
                n = {k: sum(c["verdict"] == k for c in cs) for k in ("won", "tied", "lost")}
                rest = len(cs) - sum(n.values())
                count = f"{len(cs)}" + (f" ({rest} sdim only)" if rest else "")
                lines.append(f"| {other} | {step} | {call} | {count} | {n['won']} | {n['tied']} | {n['lost']} | "
                             f"{_range([c for c in cs if c['verdict'] == 'lost'])} | "
                             f"{_range([c for c in cs if c['verdict'] == 'won'])} |")
    return "\n".join(lines)


def totals(rows: list[dict]) -> dict:
    """Cells per verdict."""
    t = defaultdict(int)
    for c in rows:
        t[c["verdict"]] += 1
    return dict(t)


def _fmt(x) -> str:
    if x is None:
        return "-"
    for scale, name in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
        if abs(x) >= scale:
            return f"{x / scale:.3g} {name}"
    return f"{x / 1e-9:.3g} ns"


def full_table(rows: list[dict]) -> str:
    """Every cell, one line each, by tool, step and circuit."""
    order = {s: i for i, s in enumerate(STEP_ORDER)}

    def key(c):
        s = c["spec"]
        return (SUITES.index(c["other"]), order[c["step"]], s.get("family", ""), not s.get("rotated"),
                s.get("noise", ""), s.get("d", 0), s.get("L", 0), c["call"] != "warm")
    lines = ["| against | step | circuit | noise | call | sdim | other | sdim / other | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(rows, key=key):
        f = f"{c['factor']:.3g}" if c["factor"] is not None else "-"
        unit = "/shot" if c["unit"] == "s/shot" else ""
        lines.append(f"| {c['other']} | {c['step']} | {label(c['spec'])} | {c['spec'].get('noise', '')} | "
                     f"{c['call']} | {_fmt(c['sdim'])}{unit} | {_fmt(c['other_time'])}{unit} | {f} | {c['verdict']} |")
    return "\n".join(lines)


def report(full: bool = False) -> str:
    """The totals line, the summary table and, with full, every cell."""
    rows = cells()
    t = totals(rows)
    out = [f"{len(rows)} cells: {t.get('won', 0)} won, {t.get('tied', 0)} tied, {t.get('lost', 0)} lost, "
           f"{t.get('sdim only', 0)} where only sdim has a number (the other tool has no such step or "
           f"refused the circuit).", "", summary_table(rows)]
    if full:
        out += ["", full_table(rows)]
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    print(report("--full" in sys.argv[1:]))
