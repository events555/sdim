"""
Per-call latency of the setup steps (build, dem, frame_compile, dem_compile, decoder_compile) against
stim and xtim.

Each (tool, circuit) job runs in `--processes` fresh adapter processes (benchmarks/compare/adapters,
the same steps as the comparison suites, one warm-up and `--repeats` timed calls each). decoder_compile is
PyMatching from the DEM (shepherd's decoder for sdim; xtim has none, shown as "-"). A cell is
the median over processes of each process's median, in milliseconds.

    python benchmarks/bench_compile_latency.py --python sdim=.venv/bin/python \
        --python stim=/root/venv-stim/bin/python --python xtim=/root/venv-xtim/bin/python
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTERS = os.path.join(HERE, "compare", "adapters")
STEPS = ["build", "dem", "frame_compile", "dem_compile", "decoder_compile"]
# (code, L, qudit dimension)
CELLS = [(code, L, 2) for code in ("repetition", "rotated", "unrotated") for L in (3, 5, 11)]
CELLS += [("rotated", 5, 3), ("unrotated", 5, 3), ("repetition", 5, 3)]


def spec(code: str, L: int, q: int) -> dict:
    family = "repetition" if code == "repetition" else "surface"
    return {"family": family, "L": L, "d": q, "rotated": code != "unrotated", "noise": "dep", "p": 0.001}


def run_job(python: str, tool: str, cell, repeats: int) -> dict:
    job = {"spec": spec(*cell), "steps": STEPS, "settings": {"repeats": repeats, "warmups": 1}}
    env = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    out = subprocess.run([python, "-I", os.path.join(ADAPTERS, f"{tool}_adapter.py")], input=json.dumps(job),
                         capture_output=True, text=True, env=env, check=False)
    res = {}
    for line in out.stdout.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("event") == "result":
            res[rec["step"]] = statistics.median(rec["values"]) * 1e3 if rec.get("status") == "ok" else None
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=" ".join(__doc__.strip().split("\n\n")[0].split()))
    ap.add_argument("--python", action="append", default=[], help="TOOL=PATH")
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--filter", default="")
    ap.add_argument("--json", help="write the cells to this file")
    args = ap.parse_args()
    pythons = dict(p.split("=", 1) for p in args.python) or {"sdim": sys.executable}
    table = {}
    for cell in CELLS:
        key = f"{cell[0]}-L{cell[1]}-q{cell[2]}"
        if args.filter not in key:
            continue
        for tool, python in pythons.items():
            runs = [run_job(python, tool, cell, args.repeats) for _ in range(args.processes)]
            row = {}
            for step in STEPS:
                vals = [r.get(step) for r in runs]
                row[step] = None if any(v is None for v in vals) else statistics.median(vals)
            table.setdefault(key, {})[tool] = row
            print(key, tool, " ".join(f"{s}={'-' if v is None else f'{v:.3f}'}" for s, v in row.items()),
                  flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(table, f, indent=1)


if __name__ == "__main__":
    main()
