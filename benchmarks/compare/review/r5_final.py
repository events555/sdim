"""Aggregate r5_cells3 output: median over repeated fresh-process runs per (tool, venv, step, key, flags); table of sdim t31 vs competitor vs b17."""
import json, sys, statistics as S, collections
D = collections.defaultdict(list)
for l in open(sys.argv[1]):
    if not l.startswith("{"): continue
    r = json.loads(l); res = r["result"]
    if "median" not in res: continue
    fl = ("P" if r.get("packed") else "") + ("S" if r.get("same") else "") + ("V" if r.get("vary") else "") + ("F" if r.get("fast") else "")
    D[(r["step"], r["key"], fl, r["tool"], r.get("venv") or ("t31" if r["tool"] == "sdim" else "comp"))].append(res["median"])
def m(step, key, fl, tool, venv):
    v = D.get((step, key, fl, tool, venv)); return (S.median(v), len(v)) if v else None
alias = {"tableau_sim": "tableau", "tableau_array": "tableau"}
print("step | key | flags | sdim t31 | b17 ctl | t31/b17 | vs stim | vs xtim | vs qq   (ratio >1 = sdim slower; competitor value in brackets)")
for c in sorted({k[:3] for k in D if k[3] == "sdim"}):
    t = m(*c, "sdim", "t31"); b = m(*c, "sdim", "b17")
    # A cell with a b17 result and no t31 result keeps its row, marked "missing", and the ratios stay empty.
    out = [f"{c[0]} | {c[1].replace('-d2-dep','').replace('-p0.001','')} | {c[2] or '-'} | {t[0]:.4g}" if t else
           f"{c[0]} | {c[1].replace('-d2-dep','').replace('-p0.001','')} | {c[2] or '-'} | missing",
           f"{b[0]:.4g}" if b else "-", f"{t[0]/b[0]:.3f}" if t and b else "-"]
    for tool in ("stim", "xtim", "qq"):
        # F (sdim's fast option) has no competitor counterpart, and only stim has packed (P) cells.
        own = c[2].replace("F", "")
        fl = own if tool == "stim" else own.replace("P", "")
        x = m(alias.get(c[0], c[0]), c[1], fl, tool, "comp") or (m(alias.get(c[0], c[0]), c[1], own, tool, "comp"))
        out.append(f"{t[0]/x[0]:.3f} [{x[0]:.3g}]" if t and x else f"- [{x[0]:.3g}]" if x else "-")
    print(" | ".join(out))
