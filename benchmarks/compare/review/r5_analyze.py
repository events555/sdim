"""r5_analyze.py OUT.jsonl... : my ratios (sdim/competitor, <1 = sdim faster) against the published cells.json ratios."""
import json, sys, collections, statistics
PUB = json.load(open("/pscratch/sd/s/sohan100/sdim-wp7/wp76/b12m/cells.json"))
pub = {(r["suite"], r["step"], r["key"], r["group"], r["kind"]): r for r in PUB}
varied = collections.defaultdict(list)
runs = collections.defaultdict(list)   # (tool, step, key, packed, same, fast) -> [result]
for f in sys.argv[1:]:
    for line in open(f):
        if not line.startswith("{"): continue
        c = json.loads(line)
        if c.get("vary"):
            varied[(c["tool"], c["step"], c["key"])].append(c["result"]); continue
        runs[(c["tool"], c["step"], c["key"], c["packed"], c["same"], c["fast"])].append(c["result"])
def med(k, field="median"):
    rs = runs.get(k)
    return (statistics.median(r[field] for r in rs), len(rs), [r[field] for r in rs]) if rs else (None, 0, [])
def f(x): return "-" if x is None else f"{x:.3g}"
# (sdim step, sdim packed, other tool, other step, other packed, pub suite, pub step, pub group-hint, label)
PAIRS = [("frame_setup", 0, "stim", "frame_setup", 0, "stim", "frame_compile", "speed", "Stim fresh frame setup"),
 ("frame_setup", 0, "xtim", "frame_setup", 0, "xtim", "frame_compile", "speed", "xtim fresh frame setup"),
 ("frame_setup", 0, "qq", "frame_setup", 0, "quickqudits", "frame_compile", None, "QQ frame setup"),
 ("frame_sample", 0, "stim", "frame_sample", 0, "stim", "frame_sample", "speed", "Stim default frame (vs stim unpacked)"),
 ("frame_sample", 0, "stim", "frame_sample", 1, "stim", "frame_sample", "speed", "Stim default frame (vs stim packed)"),
 ("frame_sample", 1, "stim", "frame_sample", 1, "stim", "frame_sample", "packed", "Stim packed frame"),
 ("frame_sample", 0, "xtim", "frame_sample", 0, "xtim", "frame_sample", "speed", "xtim default frame"),
 ("frame_sample", 1, "xtim", "frame_sample", 0, "xtim", "frame_sample", "packed", "xtim packed frame"),
 ("dem_sample", 0, "stim", "dem_sample", 0, "stim", "dem_sample", "speed", "Stim default DEM (vs unpacked)"),
 ("dem_sample", 0, "stim", "dem_sample", 1, "stim", "dem_sample", "speed", "Stim default DEM (vs packed)"),
 ("dem_sample", 0, "xtim", "dem_sample", 0, "xtim", "dem_sample", "speed", "xtim default DEM"),
 ("dem_sample", 1, "xtim", "dem_sample", 0, "xtim", "dem_sample", "packed", "xtim packed DEM"),
 ("measure_sample", 0, "qq", "measure_sample", 0, "quickqudits", "measure_sample", None, "QQ measurement sampling"),
 ("tableau_sim", 0, "stim", "tableau", 0, "stim", "tableau_run", "tableau", "Stim default tableau (fresh circuit)"),
 ("tableau_array", 0, "stim", "tableau", 0, "stim", "array", "tableau", "Stim array tableau (fresh circuit)"),
 ("tableau_sim", 0, "qq", "tableau", 0, "quickqudits", "tableau_run", None, "QQ default tableau"),
 ("tableau_array", 0, "qq", "tableau", 0, "quickqudits", "array", None, "QQ array tableau"),
 ("decode", 0, "stim", "decode", 0, "stim", "decode", "speed", "Stim decode"),
 ("decoder_setup", 0, "stim", "decoder_setup", 0, "stim", "decoder_compile", "speed", "Stim decoder setup"),
 ("dem_setup", 0, "stim", "dem_setup", 0, "stim", "dem_compile", "speed", "Stim DEM-sampler setup"),
 ("dem_setup", 0, "xtim", "dem_setup", 0, "xtim", "dem_compile", "speed", "xtim DEM-sampler setup"),
 ("dem", 0, "stim", "dem", 0, "stim", "dem", "speed", "Stim DEM build"),
 ]
keys = sorted({k[2] for k in runs})
print("| cell | claim (step) | my sdim | my other | my ratio | published ratio (b12m) | runs | verdict |")
print("|---|---|---|---|---|---|---|---|")
for key in keys:
    for (ss, sp, ot, os_, op, psuite, pstep, grp, label) in PAIRS:
        a, na, _ = med(("sdim", ss, key, bool(sp), False, False)); b, nb, _ = med((ot, os_, key, bool(op), False, False))
        if a is None or b is None: continue
        mine = a / b
        cands = [r for k, r in pub.items() if k[0] == psuite and k[1] == pstep and k[2] == key and k[4] == "median" and (grp is None or k[3] == grp)]
        p = cands[0]["ratio"] if cands else None
        if p is None: verdict = "no published cell"
        else:
            rel = mine / p
            same = (mine < 1) == (p < 1)
            verdict = ("REPRODUCED" if same and 0.8 <= rel <= 1.25 else "SAME SIDE, %.2fx" % rel if same else "FLIPPED (mine %.2f vs pub %.2f)" % (mine, p))
        print(f"| {key} | {label} | {f(a)} | {f(b)} | {mine:.3g} | {f(p)} | {na}/{nb} | {verdict} |")
print()
print("cached vs fresh (sdim, same object / fresh object):")
for (tool, step, key, packed, same, fast), rs in sorted(runs.items()):
    if tool == "sdim" and same:
        fr, _, _ = med(("sdim", step, key, packed, False, fast)); sm, _, _ = med(("sdim", step, key, packed, True, fast))
        print(f"  {key} {step}: fresh {f(fr)} s, same object {f(sm)} s, fresh/same {fr/sm:.2f}x")
print("\nfirst call (warm numba cache, fresh process), median over runs:")
for (tool, step, key, packed, same, fast), rs in sorted(runs.items()):
    if same: continue
    fld = "first" if "first" in rs[0] else "first16"
    print(f"  {tool:5s} {step:14s} {key} packed={int(packed)}: {fld} {statistics.median(r[fld] for r in rs):.3g}")

print("\nequal-content fresh object vs varied-content object (cache check), median s:")
for (tool, step, key), rs in sorted(varied.items()):
    eq = runs.get((tool, step, key, False, False, False))
    v = statistics.median(r["median"] for r in rs)
    if eq: e = statistics.median(r["median"] for r in eq); print(f"  {tool:5s} {step:14s} {key}: equal-content {e:.3g}  varied {v:.3g}  varied/equal {v/e:.2f}x")
