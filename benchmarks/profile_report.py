"""
Writes the tables of `benchmarks/PROFILE.md` from the JSON that the profiling scripts printed.

The folder holds, per configuration TAG (for example q2-d11-dep):

* ``warm-TAG.json``: `profile_steps.py warm`.
* ``firstwarm-TAG-R.json`` and ``firstcold-TAG-R.json``: `profile_steps.py first` in fresh
  processes, with a filled and with an empty numba cache.
* ``ref-stim-q2-dD-dep.json``: `profile_reference.py stim`.
* ``slope-*.jsonl``: `profile_frame_slope.py`. ``gc312.jsonl``: `profile_build_gc.py`.

Example:
    python benchmarks/profile_report.py benchmarks/profile_results > tables.md
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import sys

STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
         "decoder_compile", "decode"]
PER_SHOT = ("frame_sample", "dem_sample", "decode")


def fmt(x):
    """Seconds with three significant digits and a unit."""
    if x is None:
        return "-"
    a = abs(x)
    if a >= 1:
        return f"{x:.2f} s"
    if a >= 1e-3:
        return f"{x * 1e3:.3g} ms"
    if a >= 1e-6:
        return f"{x * 1e6:.3g} us"
    return f"{x * 1e9:.3g} ns"


def load(path):
    with open(path) as f:
        return json.load(f)


def short(where):
    return where.split("/")[-1].replace("~:0", "builtin")


def warm_table(folder, tag):
    w = load(os.path.join(folder, f"warm-{tag}.json"))
    lines = [f"Warm calls, {w['detectors']} detectors, {w['mechanisms']} mechanisms "
             f"(median of 7 with min - max, per-shot steps per shot).", "",
             "| step | warm | numba kernels | Python and libraries | kernel share | top functions by own time |",
             "|---|---|---|---|---|---|"]
    for s in STEPS:
        r = w["steps"][s]
        n = r.get("shots") or 1
        med = r["median"] / n
        kern = min(r["kernel_profiled"] / n, med)
        tot = r["top"]["total"]
        top = ", ".join(f"`{t['func']}` {short(t['where'])} {100 * t['tottime'] / tot:.0f}%"
                        for t in r["top"]["rows"][:3])
        lines.append(f"| {s} | {fmt(med)} ({fmt(r['min'] / n)} - {fmt(r['max'] / n)}) | {fmt(kern)} | "
                     f"{fmt(med - kern)} | {100 * kern / med:.0f}% | {top} |")
    return "\n".join(lines)


def first_table(folder, tag):
    out = []
    for kind, title in (("firstwarm", "filled numba cache"), ("firstcold", "empty numba cache")):
        runs = [load(p) for p in sorted(glob.glob(os.path.join(folder, f"{kind}-{tag}-*.json")))]
        if not runs:
            continue
        imp = [r["import"]["sdim"] for r in runs]
        out += ["", f"First calls in {len(runs)} fresh processes, {title}. `import sdim`: "
                f"{fmt(statistics.median(imp))} ({fmt(min(imp))} - {fmt(max(imp))}).", "",
                "| step | first call | numba compile or load | rest | kernels (from cache) | largest (median over runs) |",
                "|---|---|---|---|---|---|"]
        for s in STEPS:
            wl = [r["steps"][s]["wall"] for r in runs]
            cp = [r["steps"][s]["compile"] for r in runs]
            r0 = runs[0]["steps"][s]
            # Each kernel's median over the runs in which it is among the five largest.
            per = {}
            for r in runs:
                for name, sec, _ in r["steps"][s]["top_compile"]:
                    per.setdefault(name, []).append(sec)
            largest = sorted(((statistics.median(v), k) for k, v in per.items()), reverse=True)[:2]
            top = ", ".join(f"`{k}` {fmt(v)}" for v, k in largest)
            out.append(f"| {s} | {fmt(statistics.median(wl))} ({fmt(min(wl))} - {fmt(max(wl))}) | "
                       f"{fmt(statistics.median(cp))} | {fmt(statistics.median(wl) - statistics.median(cp))} | "
                       f"{r0['kernels']} ({r0['loaded']}) | {top} |")
    return "\n".join(out)


def stim_table(folder):
    rows = ["| d | step | sdim warm | stim warm | sdim / stim | sdim first | stim first |", "|---|---|---|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(folder, "ref-stim-q2-d*-dep.json")),
                    key=lambda p: int(p.split("-d")[1].split("-")[0])):
        st = load(p)
        tag = f"q2-d{st['d']}-dep"
        w = os.path.join(folder, f"warm-{tag}.json")
        if not os.path.exists(w):
            continue
        sd = load(w)
        fw = [load(q) for q in glob.glob(os.path.join(folder, f"firstwarm-{tag}-*.json"))]
        for s in STEPS:
            a = sd["steps"][s]
            n = a.get("shots") or 1
            b = st["steps"][s]
            first = statistics.median(r["steps"][s]["wall"] for r in fw) if fw else None
            rows.append(f"| {st['d']} | {s} | {fmt(a['median'] / n)} | {fmt(b['median'])} | "
                        f"{a['median'] / n / b['median']:.3g} | {fmt(first)} | {fmt(b['first'])} |")
    return "\n".join(rows)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "profile_results")
    tags = sorted(os.path.basename(p)[5:-5] for p in glob.glob(os.path.join(folder, "warm-*.json")))
    for tag in tags:
        print(f"\n#### {tag}\n")
        print(warm_table(folder, tag))
        print(first_table(folder, tag))
    print("\n#### stim on the same machine\n")
    print(stim_table(folder))


if __name__ == "__main__":
    main()
