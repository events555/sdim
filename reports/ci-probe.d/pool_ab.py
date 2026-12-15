"""python pool_ab.py RUNDIR[=NEWNAME]... : the A/B of the real pytest invocations pooled over runs, per leg and version: invocations
with a test not passed, failed test cases (of 3 per invocation) and the failing rounds. RUNDIR holds timing-LEG.json or .json.gz.
In runs 1 and 2 the version called `new` is the first fix: give RUNDIR=v1 to rename it."""
import collections
import glob
import gzip
import json
import os
import sys

pool = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0, []]))  # leg -> version -> [inv, bad, cases, bad cases, rounds]
for run_no, arg in enumerate(sys.argv[1:], 1):
    d, _, rename = arg.partition("=")
    for path in sorted(glob.glob(os.path.join(d, "timing-*.json")) + glob.glob(os.path.join(d, "timing-*.json.gz"))):
        rec = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
        for r in (rec.get("ab") or {}).get("runs", []):
            version = rename if rename and r["version"] == "new" else r["version"]
            row = pool[rec["leg"]][version]
            cases = r["outcomes"] or {}
            bad = sum(o != "PASSED" for o in cases.values()) + max(0, 3 - len(cases))  # a missing test counts as failed
            row[0] += 1
            row[2] += 3
            row[3] += bad
            if bad or r["rc"] != 0:
                row[1] += 1
                row[4].append(f"run{run_no}.r{r['round']}")
for leg in sorted(pool):
    for version in ("old", "v1", "new"):
        if version in pool[leg]:
            inv, bad, cases, badcases, rounds = pool[leg][version]
            print(f"{leg:14} {version:4} invocations {bad}/{inv}  cases {badcases}/{cases}  failing: {' '.join(rounds) or '-'}")
