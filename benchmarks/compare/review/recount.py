"""
Review script: recompute the win/loss table of benchmarks/COMPARISON.md ("Summary / Speed") from the
committed summaries benchmarks/compare/results/{stim,xtim,quickqudits}.json.

Rules (as the narrative states them): ratio = sdim median / other median on the default sdim API,
per circuit; "win" = ratio < 1; stim frame_sample and dem_sample use the faster of stim's packed and
unpacked forms; stim decode / decoder_compile use sdim's default decoder (group "speed", not
"speed_fast_decode"); first-call loss = sdim first call > other's first call. Cells where either side
is not "ok" are listed, never dropped silently.

    python recount.py [results_dir]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def load(name):
    d = json.loads((RES / f"{name}.json").read_text())
    cols = d["columns"]
    return [dict(zip(cols, r)) for r in d["records"]]


def table(rows, other, groups, steps, fast_alt=False):
    rows_alt = {(r["step"], r["key"]): r for r in rows if r["tool"] == other and r["group"] in groups
                and r["step"].endswith("_unpacked")}
    cells = defaultdict(dict)
    for r in rows:
        if r["group"] in groups and r["step"] in steps:
            cells[(r["step"], r["key"])][r["tool"]] = r
    out = {}
    for step in steps:
        items = []
        for (s, key), c in cells.items():
            if s != step or "sdim" not in c or other not in c:
                continue
            a, b = c["sdim"], c[other]
            if a["status"] != "ok" or b["status"] != "ok":
                items.append((key, None, a["status"], b["status"], None, None))
                continue
            med_o = b["median"]
            alt = rows_alt.get((step + "_unpacked", key)) if fast_alt else None
            if alt and alt["status"] == "ok":
                med_o = min(med_o, alt["median"])
            first_o = b["first"]
            items.append((key, a["median"] / med_o, "ok", "ok", a["first"], first_o))
        out[step] = items
    return out


def report(other, groups, steps, fast_alt=False):
    for step, items in table(load(other), other, groups, steps, fast_alt).items():
        ok = [i for i in items if i[1] is not None]
        wins = sum(i[1] < 1 for i in ok)
        fl = sum(i[4] > i[5] for i in ok if i[4] is not None and i[5] is not None)
        skipped = [(i[0], i[2], i[3]) for i in items if i[1] is None]
        if skipped:
            print(other, step, "not-ok cells:", skipped, file=sys.stderr)
        ratios = [i[1] for i in ok]
        span = f"{min(ratios):.4g}-{max(ratios):.4g}" if ratios else "-"
        yield f"| {other} | {step} | {wins}/{len(ok)} | {span} | {fl} |"


def headline():
    common = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample"]
    rows = ["| Other | Step | Default wins / compared | Ratio range | First-call losses |",
            "|---|---|---:|---:|---:|"]
    rows.extend(report("stim", {"speed"}, common + ["decoder_compile", "decode"], fast_alt=True))
    rows.extend(report("xtim", {"speed"}, common))
    rows.extend(report("quickqudits", {"speed-L", "speed-q", "speed-q-noiseless"},
                       ["build", "tableau_run", "frame_compile", "frame_sample", "measure_sample"]))
    return "\n".join(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        RES = Path(sys.argv[1])
    print(headline())
