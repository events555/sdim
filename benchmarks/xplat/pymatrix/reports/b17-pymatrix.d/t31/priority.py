#!/usr/bin/env python3
"""Move the jobs of the files under review to the top of a cell's jobs.txt (native, then numba, per file).

usage: priority.py JOBS_TXT   (rewrites the file through a new path and os.replace)
"""
import os
import sys
from pathlib import Path

FIRST = [
    "tests/test_lazy_imports.py",
    "tests/test_fork_resolution.py",
    "tests/test_circuit_bulk.py",
    "tests/test_jit_modes.py",
    "tests/test_dem_robustness.py",
    "tests/test_native.py",
    "tests/test_native_dem_args.py",
]


def main(path):
    jobs = [j for j in path.read_text().splitlines() if j.strip()]
    files = {j.split(":", 2)[2] for j in jobs if j.startswith("t:")}
    order = FIRST + sorted(f for f in files if f.startswith("tests/test_dem") and f not in FIRST)
    missing = [f for f in order if f not in files]
    if missing:
        sys.exit(f"not in the job list: {missing}")
    head = [f"t:{mode}:{f}" for f in order for mode in ("native", "numba")]
    rest = [j for j in jobs if j not in head]
    assert len(head) + len(rest) == len(jobs)
    new = path.with_name(path.name + ".new")
    new.write_text("\n".join(head + rest) + "\n")
    os.replace(new, path)
    print(f"{path}: {len(head)} priority jobs first, {len(rest)} after")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
