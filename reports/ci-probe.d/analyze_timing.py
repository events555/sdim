"""python analyze_timing.py DIR... : per leg, how many rounds would fail the real exponent test (any of its 4 cases over
1.35) at N=3 and N=7, from the raw values of timing-LEG.json (round r = the r-th fresh process of each series)."""
import glob
import json
import math
import os
import statistics
import sys


def exponent(trial, ratio, n):
    return math.log(min(trial["large"][:n]) / min(trial["small"][:n])) / math.log(ratio)


for d in sys.argv[1:]:
    for path in glob.glob(os.path.join(d, "timing-*.json")):
        rec = json.load(open(path))
        raw = rec["raw"]
        expo = {k: v for k, v in raw.items() if k != "law"}
        rounds = rec["rounds"]
        print(f"== {rec['leg']}: {rounds} rounds, {rec['seconds']} s, round seconds median {statistics.median(rec['round_seconds'])} "
              f"max {max(rec['round_seconds'])}")
        for n in (3, 7):
            fresh = [[exponent(expo[k][r]["trials"][0], expo[k][r]["ratio"], n) for k in sorted(expo)] for r in range(rounds)]
            bad = [r + 1 for r, row in enumerate(fresh) if any(not e < 1.35 for e in row)]
            warm_bad = 0
            warm_n = 0
            for r in range(rounds):
                for t in range(1, len(expo[sorted(expo)[0]][r]["trials"])):
                    warm_n += 1
                    warm_bad += any(not exponent(expo[k][r]["trials"][t], expo[k][r]["ratio"], n) < 1.35 for k in sorted(expo))
            per_case = {k: sum(not exponent(expo[k][r]["trials"][0], expo[k][r]["ratio"], n) < 1.35 for r in range(rounds)) for k in sorted(expo)}
            print(f"  N={n}: runs of the whole test (4 cases) that fail: {len(bad)}/{rounds} (rounds {bad}); "
                  f"warm trials that fail: {warm_bad}/{warm_n}; per case {per_case}")
        # the two sizes behind the exponent: fresh trial 1, best of 3
        for k in sorted(expo):
            ts = [min(expo[k][r]["trials"][0]["small"][:3]) for r in range(rounds)]
            tl = [min(expo[k][r]["trials"][0]["large"][:3]) for r in range(rounds)]
            print(f"  {k}: tsmall median {statistics.median(ts):.6f} max {max(ts):.6f}; tlarge median {statistics.median(tl):.6f} max {max(tl):.6f}")
        law = raw["law"]
        c = [r["times"][0] for r in law]
        w = [t for r in law for t in r["times"][1:]]
        print(f"  law: cold median {statistics.median(c):.4f} max {max(c):.4f}; warm median {statistics.median(w):.4f} max {max(w):.4f}; "
              f"correct {all(r['correct'] for r in law)}")
