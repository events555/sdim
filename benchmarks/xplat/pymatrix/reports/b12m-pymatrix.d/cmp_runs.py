#!/usr/bin/env python3
"""Per-job comparison of two pymatrix runs (e.g. b12a vs b12m): rc, pytest counts, duration ratio.

usage: cmp_runs.py RUN_A RUN_B [RATIO]   (RUN_* = $HOME/sdim-wp7-val/pymatrix/runs/<name>)
"""
import re
import sys
from pathlib import Path

LINE = re.compile(r"rc=(\S+) host=(\S+) secs=(\d+) job=(.*?) :: ?(.*)")


def counts(last):
    out = {}
    for n, k in re.findall(r"(\d+) (passed|failed|skipped|xfailed|xpassed|errors?|deselected)", last):
        out["error" if k.startswith("error") else k] = int(n)
    return out


def load(run):
    res = {}
    for f in Path(run, "cells").glob("*/results/*"):
        m = LINE.match(f.read_text().strip())
        if m:
            res[(f.parent.parent.name, m.group(4))] = dict(rc=m.group(1), host=m.group(2), secs=int(m.group(3)),
                                                         last=m.group(5), c=counts(m.group(5)))
    return res


a, b = load(sys.argv[1]), load(sys.argv[2])
ratio_min = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
print(f"jobs: A {len(a)}, B {len(b)}; only in A {len(a.keys() - b.keys())}, only in B {len(b.keys() - a.keys())}")
for k in sorted(b.keys() - a.keys()):
    print("  new job:", k, b[k]["rc"], b[k]["last"][:100])
for k in sorted(a.keys() - b.keys()):
    print("  missing job:", k)
rc_changes, count_changes, slow = [], [], []
for k in sorted(a.keys() & b.keys()):
    x, y = a[k], b[k]
    if x["rc"] != y["rc"]:
        rc_changes.append((k, x["rc"], y["rc"], y["last"][:120]))
    if k[1].startswith("t:") and x["c"] != y["c"]:
        count_changes.append((k, x["c"], y["c"]))
    if y["secs"] >= 60 and y["secs"] > ratio_min * max(x["secs"], 1):
        slow.append((k, x["secs"], y["secs"], x["host"], y["host"]))
print(f"rc changes: {len(rc_changes)}")
for r in rc_changes:
    print("  ", r)
print(f"count changes (test jobs): {len(count_changes)}")
agg = {}
for (cell, job), x, y in count_changes:
    mode, f = job.split(":", 2)[1:]
    d = {k: y.get(k, 0) - x.get(k, 0) for k in set(x) | set(y) if y.get(k, 0) != x.get(k, 0)}
    agg.setdefault((f, mode, tuple(sorted(d.items()))), []).append(cell)
for (f, mode, d), cells in sorted(agg.items()):
    print(f"   {f} [{mode}] {dict(d)} in {len(cells)} cells: {' '.join(sorted(cells))}")
print(f"duration outliers (B >= 60 s and > {ratio_min}x A): {len(slow)}")
for s in sorted(slow, key=lambda s: -s[2] / max(s[1], 1)):
    print("  ", s)
tot = lambda r: sum(v["secs"] for v in r.values())
print(f"job-seconds: A {tot(a)}, B {tot(b)} (ratio {tot(b) / max(tot(a), 1):.2f})")
