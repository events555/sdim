"""
Win counts and ratio tables of speed_grid.py runs, against the fastest xtim build of each cell.

    python benchmarks/compare/review/speed_grid_report.py RUN.jsonl [MORE.jsonl ...] [--md OUT.md]
    python benchmarks/compare/review/speed_grid_report.py --before BASE.jsonl --after HEAD.jsonl

Later files replace the steps that they ran of the same job and circuit (a rerun of some cells). A cell
compares sdim's median with the smallest median of the xtim builds; it is a win when sdim's is
smaller. A cell where either side is not "ok" (unsupported, refused, memory, timeout) is not a win
and is counted apart. `packed` rows compare sdim's bit-packed samplers with xtim's (bit-packed)
output, `default` rows sdim's default output (one byte per value) with xtim's default (bit-packed).
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict

STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample"]
SAMPLE_STEPS = {"frame_sample", "dem_sample"}


def load(paths):
    jobs = {}
    meta = {}
    for path in paths:
        for line in (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)):
            row = json.loads(line)
            old = jobs.get((row["key"], row["job"]))
            if old is not None:
                # A rerun replaces the steps it ran and keeps the others.
                steps = {rec["step"] for rec in row["records"]}
                row = dict(row, records=[r for r in old["records"] if r["step"] not in steps] + row["records"])
            jobs[(row["key"], row["job"])] = row
            meta[row["key"]] = row["spec"]
    return jobs, meta


# The field of a record that the tables compare: "median" (warm), or "first" with --first (the
# first call of the step in the job's adapter process).
FIELD = "median"


def cells(jobs, meta):
    """{(key, step, kind): (sdim FIELD or status, xtim min FIELD or status, xtim build)}."""
    out = {}
    by_key = defaultdict(dict)
    for (key, job), row in jobs.items():
        by_key[key][job] = row
    for key, rows in by_key.items():
        xtim = defaultdict(dict)
        for job, row in rows.items():
            if job.startswith("xtim-"):
                for rec in row["records"]:
                    xtim[rec["step"]][job[5:]] = rec
        sdim = {rec["step"]: rec for rec in rows.get("sdim", {}).get("records", [])}
        packed = {}
        for job, row in rows.items():
            if job.startswith("sdim-packed-"):
                for rec in row["records"]:
                    packed[rec["step"]] = rec
        for step in STEPS:
            xs = {b: r for b, r in xtim.get(step, {}).items()}
            ok = {b: r[FIELD] for b, r in xs.items() if r["status"] == "ok" and r.get(FIELD) is not None}
            if ok:
                best = min(ok, key=ok.get)
                x = (ok[best], best)
            elif xs:
                x = (next(iter(xs.values()))["status"], None)
            else:
                x = None
            for kind, src in (("default", sdim), ("packed", packed)):
                if kind == "packed" and step not in SAMPLE_STEPS:
                    continue
                rec = src.get(step)
                if rec is None or x is None:
                    continue
                s = rec[FIELD] if rec["status"] == "ok" and rec.get(FIELD) is not None else rec["status"]
                out[(key, step, kind)] = (s, x[0], x[1])
    return out


def sdim_cells(jobs):
    """{(key, step, kind): sdim's median or status} of every sdim job (no xtim needed)."""
    out = {}
    for (key, job), row in jobs.items():
        kind = "default" if job == "sdim" else ("packed" if job.startswith("sdim-packed-") else None)
        if kind is None:
            continue
        for rec in row["records"]:
            out[(key, rec["step"], kind)] = rec[FIELD] if rec["status"] == "ok" else rec["status"]
    return out


def label(spec):
    fam = spec["family"]
    name = "repetition" if fam == "repetition" else ("rotated" if spec["rotated"] else "unrotated")
    if spec.get("d", 2) != 2:
        name = f"{name} q={spec['d']}"
    return name, spec["L"], spec["noise"], spec["p"]


def fmt_time(v, step):
    if isinstance(v, str):
        return v
    if step in SAMPLE_STEPS:
        return f"{v * 1e9:.4g} ns"
    return f"{v * 1e3:.4g} ms" if v >= 1e-3 else f"{v * 1e6:.4g} us"


def summary(table, meta):
    counts = defaultdict(lambda: [0, 0, 0])   # wins, compared, not numbers
    for (key, step, kind), (s, x, _) in table.items():
        p = meta[key]["p"]
        c = counts[(step, kind, p)]
        if isinstance(s, str) or isinstance(x, str):
            c[2] += 1
            continue
        c[1] += 1
        c[0] += s < x
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--before", nargs="*", default=[])
    ap.add_argument("--after", nargs="*", default=[])
    ap.add_argument("--md")
    ap.add_argument("--first", action="store_true",
                    help="compare first calls (each record's 'first') instead of warm medians")
    ap.add_argument("--sdim-only", action="store_true",
                    help="with --before and --after: sdim after / sdim before for every sdim cell")
    args = ap.parse_args()
    global FIELD
    if args.first:
        FIELD = "first"
    lines = []
    if args.runs:
        jobs, meta = load(args.runs)
        table = cells(jobs, meta)
        counts = summary(table, meta)
        lines.append("| Step | Output | p = 0.001 wins | p = 0.01 wins |")
        lines.append("|---|---|---:|---:|")
        for step in STEPS:
            for kind in ("default", "packed"):
                if (step, kind, 0.001) not in counts and (step, kind, 0.01) not in counts:
                    continue
                row = []
                for p in (0.001, 0.01):
                    w, n, bad = counts.get((step, kind, p), [0, 0, 0])
                    row.append(f"{w}/{n + bad}" + (f" ({bad} not numbers)" if bad else ""))
                lines.append(f"| {step} | {kind} | {row[0]} | {row[1]} |")
        lines.append("")
        for step in STEPS:
            for kind in ("default", "packed"):
                rows = [(label(meta[k]), s, x, b) for (k, st, kd), (s, x, b) in table.items() if st == step and kd == kind]
                if not rows:
                    continue
                rows.sort(key=lambda r: (r[0][3], r[0][2], ["rotated", "unrotated", "repetition"].index(r[0][0].split()[0]),
                                         r[0][0], r[0][1]))
                lines.append(f"#### {step}, {kind}")
                lines.append("")
                lines.append("| p | noise | circuit | sdim | fastest xtim | build | sdim / xtim |")
                lines.append("|---|---|---|---:|---:|---|---:|")
                for (fam, L, noise, p), s, x, b in rows:
                    ratio = "-" if isinstance(s, str) or isinstance(x, str) else f"{s / x:.3g}"
                    lines.append(f"| {p} | {noise} | {fam} d={L} | {fmt_time(s, step)} | {fmt_time(x, step)} | "
                                 f"{b or '-'} | {ratio} |")
                lines.append("")
    if args.before and args.after and args.sdim_only:
        bj, bm = load(args.before)
        aj, am = load(args.after)
        bs, as_ = sdim_cells(bj), sdim_cells(aj)
        lines.append("| step | output | p | noise | circuit | before | after | after / before |")
        lines.append("|---|---|---|---|---|---:|---:|---:|")
        keys = sorted(set(bs) & set(as_), key=lambda k: (k[1], k[2], label(am[k[0]])[3], label(am[k[0]])[2],
                                                          label(am[k[0]])[0], label(am[k[0]])[1]))
        for k in keys:
            fam, L, noise, p = label(am[k[0]])
            b, a = bs[k], as_[k]
            ratio = "-" if isinstance(a, str) or isinstance(b, str) else f"{a / b:.3g}"
            lines.append(f"| {k[1]} | {k[2]} | {p} | {noise} | {fam} d={L} | {fmt_time(b, k[1])} | "
                         f"{fmt_time(a, k[1])} | {ratio} |")
        lines.append("")
    elif args.before and args.after:
        bj, bm = load(args.before)
        aj, am = load(args.after)
        bt, at = cells(bj, bm), cells(aj, am)
        bc, ac = summary(bt, bm), summary(at, am)
        lines.append("| Step | Output | p | wins before | wins after |")
        lines.append("|---|---|---|---:|---:|")
        for step in STEPS:
            for kind in ("default", "packed"):
                for p in (0.001, 0.01):
                    if (step, kind, p) not in bc and (step, kind, p) not in ac:
                        continue
                    b = bc.get((step, kind, p), [0, 0, 0])
                    a = ac.get((step, kind, p), [0, 0, 0])
                    lines.append(f"| {step} | {kind} | {p} | {b[0]}/{b[1] + b[2]} | {a[0]}/{a[1] + a[2]} |")
        lines.append("")
    text = "\n".join(lines)
    if args.md:
        open(args.md, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
