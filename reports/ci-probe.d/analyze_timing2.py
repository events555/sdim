"""python analyze_timing2.py DIR... : per leg of a PROBE_MODE=timing2 run (DIR holds timing-LEG.json or .json.gz), the variants of the two
timing tests: over-limit counts of the fresh trial and of the warm trials, max, the A/B of the real pytest invocations and
the fork repeats. Over limit = the value is not below the limit (exponent 1.35, law time_budget(1.0))."""
import glob
import gzip
import json
import os
import sys


def table(rec, series):
    rows = {q["name"]: q for q in rec["quantities"]}
    out = []
    for name in sorted(rows):
        if not name.startswith(series) or name.endswith("_warm"):
            continue
        cold, warm = rows[name], rows.get(name + "_warm")
        over = cold["over_limit"] + (warm["over_limit"] if warm else 0)
        n = cold["n"] + (warm["n"] if warm else 0)
        mx = max(cold["max"], warm["max"] if warm else 0)
        out.append((name, f"{cold['over_limit']}/{cold['n']}", f"{warm['over_limit']}/{warm['n']}" if warm else "-",
                    f"{over}/{n}", f"{mx:.4g}", f"{cold['median']:.4g}"))
    return out


for d in sys.argv[1:]:
    for path in sorted(glob.glob(os.path.join(d, "timing-*.json")) + glob.glob(os.path.join(d, "timing-*.json.gz"))):
        rec = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
        print(f"== {rec['leg']}: rounds={rec['rounds']} (target {rec['runs_requested']}) cut={rec['cut']} "
              f"seconds={rec['seconds']} variants={rec.get('variant_seconds')} python={rec.get('python')}")
        for series in ("expo_plain_", "expo_tables_", "law_"):
            for row in table(rec, series):
                print("   {:<34} fresh {:>7} warm {:>8} all {:>8} max {:>8} median {:>8}".format(*row))
        ab = rec.get("ab") or {}
        runs = ab.get("runs", [])
        for version in ("old", "v1", "new"):
            mine = [r for r in runs if r["version"] == version]
            bad = [r for r in mine if any(o != "PASSED" for o in r["outcomes"].values()) or r["rc"] != 0]
            failing = {}
            for r in bad:
                for test, outcome in r["outcomes"].items():
                    if outcome != "PASSED":
                        failing[test.split("::", 1)[1]] = failing.get(test.split("::", 1)[1], 0) + 1
            secs = sorted(r["seconds"] for r in mine)
            print(f"   A/B {version}: {len(mine)} invocations, {len(bad)} with a test not passed {failing or ''} "
                  f"seconds min/median/max {secs[0] if secs else '-'}/{secs[len(secs) // 2] if secs else '-'}/{secs[-1] if secs else '-'}")
        fork = rec.get("fork") or {}
        if fork:
            print(f"   fork: skipped={fork.get('skipped')} n={fork.get('n')} failures={fork.get('failures')} min={fork.get('min')} "
                  f"median={fork.get('median')} max={fork.get('max')} cut={fork.get('cut')}")
            for r in fork.get("runs", []):
                if r["rc"] != 0:
                    print(f"     run {r['run']} rc={r['rc']} {r['seconds']} s: {r.get('last', '')}")
