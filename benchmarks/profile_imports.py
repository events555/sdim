"""
Times the imports behind the first call of every step: each module alone in a fresh process.

For every module, `--runs` fresh processes run `import <module>` and report its wall time, and
one more process with `python -X importtime` gives the slowest packages that `import sdim`
pulls in (cumulative microseconds). Prints one JSON object.

Example:
    python benchmarks/profile_imports.py > benchmarks/profile_results/imports.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys

MODULES = ("sdim", "shepherd.decoder", "stim", "pymatching", "numba", "cirq", "sympy",
           "matplotlib.pyplot", "numpy")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    code = "import time; t = time.perf_counter(); import {m}; print(time.perf_counter() - t)"
    out = {"python": sys.version.split()[0], "runs": args.runs, "modules": {}}
    for m in MODULES:
        vals = [float(subprocess.run([sys.executable, "-c", code.format(m=m)], capture_output=True,
                                     text=True, check=True).stdout) for _ in range(args.runs)]
        out["modules"][m] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    err = subprocess.run([sys.executable, "-X", "importtime", "-c", "import sdim"], capture_output=True,
                         text=True).stderr
    rows = []
    for line in err.splitlines():
        parts = line.split("|")
        if len(parts) == 3 and parts[1].strip().isdigit():
            name = parts[2].strip()
            if "." not in name or name.startswith("sdim"):
                rows.append([name, int(parts[1])])
    rows.sort(key=lambda r: -r[1])
    out["sdim_importtime_top"] = rows[:15]
    json.dump(out, sys.stdout)
    print()


if __name__ == "__main__":
    main()
