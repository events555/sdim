#!/usr/bin/env python3
"""Job lists of a matrix run (matrix.sh).  usage: mjobs.py MDIR CELL...

Writes MDIR/cells/CELL/jobs.txt for each test cell (named pyXY-DEPS) and for the packaging cell "pkg",
and MDIR/CIBW_FILES. The test files come from the candidate's checkout (MDIR/src), so new and deleted
test files are followed; the cibuildwheel test files and the dependencies come from its pyproject.toml.
Jobs are ordered longest-first by timings-b10.txt (a full Linux sweep), jobs without a timing first.
"""
import re
import sys
import tomllib
from pathlib import Path

here = Path(__file__).resolve().parent
mdir = Path(sys.argv[1])
cells = sys.argv[2:]
src = mdir / "src"

secs = {}
for line in (here / "timings-b10.txt").read_text().splitlines():
    if line.strip():
        job, s = line.rsplit(" ", 1)
        secs[job] = int(s)

pyproject = tomllib.loads((src / "pyproject.toml").read_text())
command = next(c for c in pyproject["tool"]["cibuildwheel"]["test-command"] if "pytest" in c)
cibw_files = re.findall(r"\{project\}/(tests/\S+\.py)", command)
(mdir / "CIBW_FILES").write_text(",".join(cibw_files) + "\n")

tests = sorted(str(p.relative_to(src)) for p in [*src.glob("tests/test_*.py"), *src.glob("shepherd/tests/test_*.py")])
Q = (2, 3, 5, 7, 65537, 1000003, 2147483629)
Q_ISA = (2, 3, 65537, 2147483629)

pre = [f"t:{mode}:{f}" for f in tests for mode in ("native", "numba")]
# The two other ways to run without the extension: the pure wheel with no SDIM_* variable (the extension is
# missing, so sdim falls back to numba) and the native wheel with SDIM_NO_NATIVE=1.
pre += [f"cibw:{mode}:{','.join(cibw_files)}" for mode in ("pure", "nonative")]
pre += [f"big:fp:{mode}:none|none|3" for mode in ("pure", "nonative")]
pre += [f"stress:native:{s}" for s in (1, 2, 3, 4)] + [f"stress:numba:{s}" for s in (1, 2)]
pre += [f"sstress:{mode}:{s}" for mode in ("native", "numba") for s in (1234, 7, 99)]
pre += [f"race:{mode}:x" for mode in ("native", "numba")]
pre += [f"pc:{mode}:x" for mode in ("native", "numba")]
pre += [f"big:fp:native:avx2|none|{q}" for q in Q] + [f"big:fp:numba:none|none|{q}" for q in Q]
pre += [f"big:fp:native:{isa}|none|{q}" for isa in ("sse2", "scalar") for q in Q_ISA]
post = [f"big:fp:{m}|{xl}|{q}" for xl in (1, 2) for m in ("native:avx2", "numba:none") for q in Q]


def longest_first(jobs):
    return sorted(jobs, key=lambda j: -secs.get(j, 10**9))


for cell in cells:
    d = mdir / "cells" / cell
    d.mkdir(parents=True, exist_ok=True)
    if cell == "pkg":
        pys = [p.name[3:] for p in sorted(mdir.glob("PY_*"))]
        jobs = [f"pkg:sdist:{p}" for p in pys if not p.endswith("t")] + ["pkg:twine:all"]
        jobs += [f"pkg:ft:{p}" for p in pys if p.endswith("t")]
    else:
        jobs = longest_first(pre) + ["barrier"] + longest_first(post)
    (d / "jobs.txt").write_text("\n".join(jobs) + "\n")
    print(f"{cell}: {sum(j != 'barrier' for j in jobs)} jobs")
print(f"{len(tests)} test files; cibuildwheel files: {' '.join(cibw_files)}")
