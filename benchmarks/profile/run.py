"""
Profiles sdim's steps of the comparison and writes the tables of `benchmarks/PROFILE.md`.

    python benchmarks/profile/run.py              # every part, about 25 minutes on 2 cores
    python benchmarks/profile/run.py --quick      # one point per dimension, a few minutes
    python benchmarks/profile/run.py --parts cold # only some parts (merged into the saved results)
    python benchmarks/profile/run.py --report-only

Run it from the repository root with the sdim environment and the checkout on the path
(`export PYTHONPATH=$PWD:$PWD/shepherd/src`). stim and PyMatching must be importable for the
`stim` part (they are in sdim's development environment).

Parts, each in fresh processes started by this script (see worker.py for what one process does):

- imports: `import sdim`, `import shepherd`, `import stim` and `import pymatching` alone in a
  fresh process, wall time (median of `--runs`), and the slowest modules of `python -X importtime`.
- cold: the first call of every step with an empty numba cache (`NUMBA_CACHE_DIR` pointed at a
  new empty directory), so every kernel compiles: what a fresh install, or the first run after
  a source change, sees. Each run wipes the directory first.
- disk: the first call of every step in a fresh process with the cache filled, which is what the
  comparison's first-call cells measured.
- warm: one process per point: warm calls (median of `--repeats`), the kernel time and the
  cProfile of one warm call.
- stim: the same steps with stim and PyMatching at q = 2, warm calls, as a reference measured on
  the same machine at the same time.

Every process runs with NUMBA_NUM_THREADS=1. The numba cache used here lives in
`benchmarks/profile/.numba-cache` (ignored by git), so no cache left by another checkout or an
earlier run is read, and the package's own `__pycache__` is not touched.

Results go to `benchmarks/profile/results.json` (`results_quick.json` with --quick, ignored by
git), and the marked sections of `benchmarks/PROFILE.md` are rewritten from them (not with
--quick, unless --update-report is given).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "compare"))

import scoreboard  # noqa: E402

CACHE = os.path.join(HERE, ".numba-cache")
PROFILE_MD = os.path.join(os.path.dirname(HERE), "PROFILE.md")
STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
         "decoder_compile", "decode"]
PER_SHOT = ("frame_sample", "dem_sample", "decode")
PARTS = ("imports", "cold", "disk", "warm", "stim")


def spec_of(q: int, d: int) -> dict:
    """The circuit of point (q, d): the rotated surface code memory of the comparison's speed sweeps.

    q = 2: the stim and xtim suites' circuit (noise dep, p = 0.001, reset ancillas).
    q > 2: the QuickQudits suite's circuit (noise dep1, p = 0.001, fresh ancillas).
    """
    from circuits import Spec
    if q == 2:
        s = Spec("surface", d, d=2, noise="dep", p=0.001)
    else:
        s = Spec("surface", d, d=q, noise="dep1", p=0.001, fresh_ancillas=True)
    return s.to_dict()


def point_key(q: int, d: int) -> str:
    return f"q{q}-d{d}"


def env(cache_dir: str | None = CACHE) -> dict:
    e = dict(os.environ)
    e["NUMBA_NUM_THREADS"] = "1"
    e["OMP_NUM_THREADS"] = "1"
    e["PYTHONPATH"] = os.pathsep.join([ROOT, os.path.join(ROOT, "shepherd", "src")])
    if cache_dir:
        e["NUMBA_CACHE_DIR"] = cache_dir
    return e


def load_avg() -> list[float]:
    return [round(x, 2) for x in os.getloadavg()]


def run_worker(args: list[str], cache_dir: str = CACHE, timeout: float = 900) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "worker.py")] + args
    p = subprocess.run(cmd, capture_output=True, text=True, env=env(cache_dir), timeout=timeout, cwd=ROOT)
    if p.returncode != 0:
        raise RuntimeError(f"worker failed ({p.returncode}): {' '.join(args)}\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} load {load_avg()}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# Parts


def part_imports(runs: int) -> dict:
    out = {}
    for mod in ("sdim", "shepherd", "shepherd.decoder", "stim", "pymatching", "numba", "numpy"):
        walls = []
        for _ in range(runs):
            t = time.perf_counter()
            subprocess.run([sys.executable, "-c", f"import {mod}"], env=env(), check=True, cwd=ROOT)
            walls.append(time.perf_counter() - t)
        base = []
        for _ in range(runs if mod == "sdim" else 0):
            t = time.perf_counter()
            subprocess.run([sys.executable, "-c", "pass"], env=env(), check=True, cwd=ROOT)
            base.append(time.perf_counter() - t)
        p = subprocess.run([sys.executable, "-X", "importtime", "-c", f"import {mod}"], env=env(),
                           capture_output=True, text=True, cwd=ROOT)
        rows = []
        for line in p.stderr.splitlines():
            m = re.match(r"import time:\s+(\d+)\s+\|\s+(\d+)\s+\|(\s*)(\S+)", line)
            if m:
                rows.append((m.group(4).strip(), int(m.group(1)), int(m.group(2)), len(m.group(3)) // 2))
        total = next((r[2] for r in rows if r[0] == mod.split(".")[0] and r[3] <= 1), None)
        if mod == "shepherd.decoder":
            total = next((r[2] for r in rows if r[0] == mod), total)
        top_level = sorted([r for r in rows if r[3] <= 1], key=lambda r: -r[2])[:8]
        own = sorted(rows, key=lambda r: -r[1])[:8]
        out[mod] = {"wall": walls, "median": statistics.median(walls),
                    "python_startup": statistics.median(base) if base else None,
                    "importtime_total_us": total, "top_cumulative_us": [[r[0], r[2]] for r in top_level],
                    "top_self_us": [[r[0], r[1]] for r in own]}
        log(f"import {mod}: {statistics.median(walls):.3f} s")
    return out


def part_cold(points, runs_at) -> dict:
    out = {}
    for q, d in points:
        res = []
        for i in range(runs_at(q, d)):
            shutil.rmtree(CACHE, ignore_errors=True)
            os.makedirs(CACHE)
            load = load_avg()
            r = run_worker(["--spec", json.dumps(spec_of(q, d)), "--first-only"])
            r["load"] = load
            res.append(r)
            log(f"cold {point_key(q, d)} run {i + 1}: {r['total_s']:.1f} s")
        out[point_key(q, d)] = res
    return out


def part_disk(points, runs: int) -> dict:
    out = {}
    for q, d in points:
        run_worker(["--spec", json.dumps(spec_of(q, d)), "--first-only"])   # fills the cache
        res = []
        for i in range(runs):
            load = load_avg()
            r = run_worker(["--spec", json.dumps(spec_of(q, d)), "--first-only"])
            r["load"] = load
            res.append(r)
        log(f"disk {point_key(q, d)}: {runs} runs")
        out[point_key(q, d)] = res
    return out


def part_warm(points, repeats: int, target: float) -> dict:
    out = {}
    for q, d in points:
        run_worker(["--spec", json.dumps(spec_of(q, d)), "--first-only"])
        load = load_avg()
        r = run_worker(["--spec", json.dumps(spec_of(q, d)), "--repeats", str(repeats), "--target", str(target)])
        r["load"] = [load, load_avg()]
        out[point_key(q, d)] = r
        log(f"warm {point_key(q, d)}: {r['total_s']:.1f} s")
    return out


def part_stim(points, repeats: int, target: float) -> dict:
    out = {}
    for q, d in points:
        if q != 2:
            continue
        r = run_worker(["--tool", "stim", "--spec", json.dumps(spec_of(q, d)), "--repeats", str(repeats),
                        "--target", str(target)])
        out[point_key(q, d)] = r
        log(f"stim {point_key(q, d)}")
    return out


# --------------------------------------------------------------------------------------------
# Report


def fmt(x, digits: int = 3) -> str:
    if x is None:
        return "-"
    if x == 0:
        return "0"
    for scale, name in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
        if abs(x) >= scale:
            return f"{x / scale:.{digits}g} {name}"
    return f"{x:.{digits}g} s"


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def spread(xs) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1:
        return fmt(xs[0])
    return f"{fmt(statistics.median(xs))} ({fmt(min(xs))} - {fmt(max(xs))})"


def split_rows(res: dict, q: int, d: int) -> list[dict]:
    """One dict per step of point (q, d) with every number of the split."""
    key = point_key(q, d)
    warm = res.get("warm", {}).get(key, {}).get("steps", {})
    disk = res.get("disk", {}).get(key, [])
    cold = res.get("cold", {}).get(key, [])
    stim = res.get("stim", {}).get(key, {}).get("steps", {})
    rows = []
    for step in STEPS:
        w = warm.get(step, {})
        per_shot = step in PER_SHOT
        shots = w.get("shots") or 1
        warm_call = w.get("median")                      # seconds of one warm call (of `shots` shots)
        kfrac = None
        if w.get("kernel_pass_s"):
            kfrac = min(1.0, w["kernel_s"] / w["kernel_pass_s"])
        warm_unit = warm_call / shots if (warm_call is not None and per_shot) else warm_call
        first_call_warm = warm_unit * 16 if (per_shot and warm_unit is not None) else warm_unit
        dfirst = [r["steps"][step]["first"] for r in disk if r["steps"].get(step, {}).get("status") == "ok"]
        cfirst = [r["steps"][step]["first"] for r in cold if r["steps"].get(step, {}).get("status") == "ok"]
        ccomp = [r["steps"][step]["numba"]["compile_s"] for r in cold if "numba" in r["steps"].get(step, {})]
        cload = [r["steps"][step]["numba"]["load_s"] for r in cold if "numba" in r["steps"].get(step, {})]
        dload = [r["steps"][step]["numba"]["load_s"] for r in disk if "numba" in r["steps"].get(step, {})]
        dcomp = [r["steps"][step]["numba"]["compile_s"] for r in disk if "numba" in r["steps"].get(step, {})]
        compiled = cold[0]["steps"].get(step, {}).get("numba", {}).get("compiled", {}) if cold else {}
        loaded = disk[0]["steps"].get(step, {}).get("numba", {}).get("loaded", {}) if disk else {}
        s = stim.get(step, {})
        stim_unit = None
        if s.get("median") is not None:
            stim_unit = s["median"] / (s.get("shots") or 1) if per_shot else s["median"]
            u = stim.get(step + "_unpacked")
            if u and u.get("median") is not None:
                stim_unit = min(stim_unit, u["median"] / (u.get("shots") or 1))
        rows.append({
            "step": step, "per_shot": per_shot, "shots": w.get("shots"), "status": w.get("status"),
            "warm": warm_unit, "warm_min": (w.get("min") / shots) if w.get("min") is not None else None,
            "warm_max": (w.get("max") / shots) if w.get("max") is not None else None,
            "kernel_frac": kfrac,
            "kernel": warm_unit * kfrac if (kfrac is not None and warm_unit is not None) else None,
            "python": warm_unit * (1 - kfrac) if (kfrac is not None and warm_unit is not None) else None,
            "first_disk": med(dfirst), "first_disk_all": dfirst, "load_disk": med(dload), "compile_disk": med(dcomp),
            "first_cold": med(cfirst), "first_cold_all": cfirst, "compile_cold": med(ccomp), "load_cold": med(cload),
            "first_call_warm": first_call_warm,
            "compiled": compiled, "loaded": loaded,
            "stim": stim_unit, "kernels": w.get("kernels", []), "top_tottime": w.get("top_tottime", []),
            "top_cumtime": w.get("top_cumtime", []),
        })
    return rows


def table_split(res: dict, points) -> str:
    out = []
    for q, d in points:
        if point_key(q, d) not in res.get("warm", {}):
            continue
        rows = split_rows(res, q, d)
        w = res["warm"][point_key(q, d)]
        out.append(f"#### q = {q}, d = {d} ({w['num_qudits']} qudits, {w['num_detectors']} detectors; "
                   f"load {w['load'][0]} at start, {w['load'][1]} at end)\n")
        out.append("| step | warm (min - max) | kernel | Python | first, disk cache | first - warm | "
                   "of which cache load | first, cold cache | numba compile (cold) | signatures compiled (cold) | "
                   "stim warm | sdim / stim |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            unit = "/shot" if r["per_shot"] else ""
            first_minus = (r["first_disk"] - r["first_call_warm"]) if (r["first_disk"] is not None and
                                                                       r["first_call_warm"] is not None) else None
            ratio = f"{r['warm'] / r['stim']:.3g}" if (r["warm"] and r["stim"]) else "-"
            ksh = f" ({100 * r['kernel_frac']:.0f}%)" if r["kernel_frac"] is not None else ""
            out.append(
                f"| {r['step']} | {fmt(r['warm'])}{unit} ({fmt(r['warm_min'])} - {fmt(r['warm_max'])}) | "
                f"{fmt(r['kernel'])}{unit}{ksh} | {fmt(r['python'])}{unit} | {spread(r['first_disk_all'])} | "
                f"{fmt(first_minus)} | {fmt(r['load_disk'])} | {spread(r['first_cold_all'])} | "
                f"{fmt(r['compile_cold'])} | {sum(r['compiled'].values()) if r['compiled'] else 0} | "
                f"{fmt(r['stim'])}{unit if r['stim'] else ''} | {ratio} |")
        out.append("")
    return "\n".join(out)


def table_top(res: dict, points, n_cum: int = 8) -> str:
    out = []
    for q, d in points:
        if point_key(q, d) not in res.get("warm", {}):
            continue
        out.append(f"#### q = {q}, d = {d}\n")
        for r in split_rows(res, q, d):
            if r["status"] != "ok":
                continue
            unit = f", {r['shots']} shots" if r["per_shot"] else ""
            out.append(f"- **{r['step']}** (one warm call{unit}; cumulative seconds under cProfile, which slows "
                       f"Python code more than kernels)")
            cum = [f for f in r["top_cumtime"] if "cProfile" not in f[0] and "<lambda>" not in f[0]
                   and "worker.py" not in f[0]][:n_cum]
            out.append("  - cumulative: " + "; ".join(f"`{f[0]}` {fmt(f[2])} ({f[3]} calls)" for f in cum))
            own = r["top_tottime"][:5]
            out.append("  - own time: " + "; ".join(f"`{f[0]}` {fmt(f[1])} ({f[3]} calls)" for f in own))
            if r["kernels"]:
                out.append("  - kernels: " + "; ".join(f"`{k[0].split('.')[-1]}` {fmt(k[2])} ({k[1]} calls)"
                                                     for k in r["kernels"][:5]))
        out.append("")
    return "\n".join(out)


def table_compiled(res: dict, points) -> str:
    """The kernels each step compiles in a cold process, at every point (they do not depend on d)."""
    out = ["| q | step | numba compile (cold, median) | sdim and shepherd kernels | compiled (signatures) |",
           "|---|---|---|---|---|"]
    for q in sorted({q for q, _ in points}):
        ds = [d for qq, d in points if qq == q and point_key(qq, d) in res.get("cold", {})]
        if not ds:
            continue
        rows = split_rows(res, q, ds[0])
        for r in rows:
            own = sorted((k, v) for k, v in r["compiled"].items() if k.startswith(("sdim.", "shepherd.")))
            internal = sum(v for k, v in r["compiled"].items() if not k.startswith(("sdim.", "shepherd.")))
            text = ", ".join(f"`{k.split('.')[-1]}`" + (f" x{v}" if v > 1 else "") for k, v in own)
            if internal:
                text += f"{', ' if text else ''}{internal} numba library overloads"
            out.append(f"| {q} | {r['step']} | {fmt(r['compile_cold'])} | {sum(v for _, v in own)} | "
                       f"{text or 'none'} |")
    return "\n".join(out)


def table_imports(res: dict) -> str:
    imp = res.get("imports", {})
    if not imp:
        return ""
    base = imp.get("sdim", {}).get("python_startup")
    out = [f"Wall time of `python -c \"import X\"` in a fresh process (median of {len(imp['sdim']['wall'])}, "
           f"Python start-up alone: {fmt(base)}), and the module's cumulative time from `python -X importtime`.\n",
           "| module | fresh process (min - max) | -X importtime | slowest imports inside (cumulative) |",
           "|---|---|---|---|"]
    for mod, r in imp.items():
        inner = "; ".join(f"`{m}` {fmt(us * 1e-6)}" for m, us in r["top_cumulative_us"][:5] if m != mod)
        out.append(f"| {mod} | {spread(r['wall'])} | {fmt((r['importtime_total_us'] or 0) * 1e-6)} | {inner} |")
    return "\n".join(out)


def header(res: dict) -> str:
    h = res.get("header", {})
    lines = [f"- Command: `{h.get('command', '')}`",
             f"- Started {h.get('started', '')}, finished {h.get('finished', '')}; checkout {h.get('commit', '')}.",
             f"- Machine: {h.get('machine', '')}; Python {h.get('python', '')}, numba {h.get('numba', '')}, "
             f"numpy {h.get('numpy', '')}, stim {h.get('stim', '')}, pymatching {h.get('pymatching', '')}.",
             f"- Load average (1, 5, 15 min) per part: " + "; ".join(
                 f"{k} {v[0]} to {v[1]}" for k, v in h.get("loads", {}).items()),
             f"- Uptime output at start: `{h.get('uptime', '')}`"]
    return "\n".join(lines)


def replace_section(text: str, name: str, body: str) -> str:
    begin, end = f"<!-- BEGIN profile:{name} -->", f"<!-- END profile:{name} -->"
    pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        raise KeyError(f"PROFILE.md has no section {name}")
    return pattern.sub(lambda _: f"{begin}\n{body.strip()}\n{end}", text)


def write_report(res: dict, points) -> None:
    rows = scoreboard.cells()
    t = scoreboard.totals(rows)
    totals = (f"{len(rows)} cells: {t.get('won', 0)} won, {t.get('tied', 0)} tied, {t.get('lost', 0)} lost, "
              f"{t.get('sdim only', 0)} where only sdim has a number (the other tool has no such step or "
              f"refused the circuit).")
    with open(PROFILE_MD) as f:
        text = f.read()
    text = replace_section(text, "scoreboard", totals + "\n\n" + scoreboard.summary_table(rows))
    text = replace_section(text, "scoreboard-full", scoreboard.full_table(rows))
    text = replace_section(text, "header", header(res))
    text = replace_section(text, "imports", table_imports(res))
    text = replace_section(text, "split", table_split(res, points))
    text = replace_section(text, "compiled", table_compiled(res, points))
    text = replace_section(text, "top", table_top(res, points))
    with open(PROFILE_MD, "w") as f:
        f.write(text)


# --------------------------------------------------------------------------------------------


def versions() -> dict:
    code = ("import json, numba, numpy, stim, pymatching, platform; print(json.dumps({'numba': numba.__version__, "
            "'numpy': numpy.__version__, 'stim': stim.__version__, 'pymatching': pymatching.__version__, "
            "'python': platform.python_version()}))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env(), cwd=ROOT)
    return json.loads(p.stdout) if p.returncode == 0 else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="d = 5 only, fewer runs; results_quick.json")
    ap.add_argument("--parts", default=",".join(PARTS), help=f"comma-separated subset of {PARTS}")
    ap.add_argument("--q", default="2,3", help="dimensions")
    ap.add_argument("--d", default=None, help="distances (default 5,11,21; 5 with --quick)")
    ap.add_argument("--runs", type=int, default=None, help="fresh processes per first-call number (default 5)")
    ap.add_argument("--cold-runs", type=int, default=None,
                    help="cold processes at the smallest d (default 5; 1 at the other d)")
    ap.add_argument("--repeats", type=int, default=None, help="timed warm calls (default 5)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--update-report", action="store_true", help="also rewrite PROFILE.md with --quick")
    args = ap.parse_args()

    qs = [int(x) for x in args.q.split(",")]
    ds = [int(x) for x in (args.d or ("5" if args.quick else "5,11,21")).split(",")]
    points = [(q, d) for q in qs for d in ds]
    runs = args.runs or (2 if args.quick else 5)
    cold_runs = args.cold_runs or (1 if args.quick else 5)
    repeats = args.repeats or (3 if args.quick else 5)
    target = 0.2 if args.quick else 0.5
    path = os.path.join(HERE, "results_quick.json" if args.quick else "results.json")
    res = {}
    if os.path.exists(path):
        with open(path) as f:
            res = json.load(f)
    all_points = [(q, d) for q in (2, 3) for d in (5, 11, 21)]
    if not args.report_only:
        parts = [p for p in args.parts.split(",") if p]
        h = res.setdefault("header", {})
        h.update({"command": "python benchmarks/profile/run.py " + " ".join(sys.argv[1:]),
                  "started": h.get("started") if set(parts) != set(PARTS) and h.get("started") else time.strftime("%Y-%m-%d %H:%M:%S"),
                  "machine": f"{platform.machine()}, {os.cpu_count()} cores, {platform.platform()}",
                  "uptime": subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip(),
                  **versions()})
        h["commit"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
        h.setdefault("loads", {})
        for part in parts:
            start = load_avg()
            if part == "imports":
                res["imports"] = part_imports(runs)
            elif part == "cold":
                min_d = min(ds)
                res.setdefault("cold", {}).update(part_cold(points, lambda q, d: cold_runs if d == min_d else 1))
            elif part == "disk":
                res.setdefault("disk", {}).update(part_disk(points, runs))
            elif part == "warm":
                res.setdefault("warm", {}).update(part_warm(points, repeats, target))
            elif part == "stim":
                res.setdefault("stim", {}).update(part_stim(points, repeats, target))
            else:
                raise SystemExit(f"unknown part {part}")
            h["loads"][part] = [start, load_avg()]
            h["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(path, "w") as f:
                json.dump(res, f, indent=1)
    if (not args.quick or args.update_report) and os.path.exists(PROFILE_MD):
        write_report(res, all_points if not args.quick else points)
        print(f"wrote {PROFILE_MD}")
    else:
        print(table_split(res, points))
        print(table_compiled(res, points))


if __name__ == "__main__":
    main()
