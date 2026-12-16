#!/usr/bin/env python3
"""Write val/BATCH/jobs.txt for a new candidate.  usage: mkjobs.py BATCH PREV

Keeps PREV's fingerprint, stress and race jobs, regenerates the pytest jobs from BATCH's repo.tar.gz (so new
test files are included and deleted ones are not) and orders everything longest-first from PREV's timings.
Jobs without a timing go first. The barrier keeps its place: the XLIBM fingerprint jobs run after every clean job."""
import os
import re
import sys
import tarfile
from pathlib import Path

root = Path(os.environ.get("SDIM_VAL_ROOT", Path.home() / "sdim-wp7-val"))
batch, prev = sys.argv[1:3]

secs = {}
for f in (root / "val" / prev / "results").iterdir():
    m = re.search(r"secs=(\d+) job=(\S+)", f.read_text())
    if m:
        secs[m.group(2)] = int(m.group(1))

old = [line.strip() for line in (root / "val" / prev / "jobs.txt").read_text().splitlines() if line.strip()]
cut = old.index("barrier")
kept = [j for j in old[:cut] if not j.startswith("t:")]
# Shared-Program stress (STRESS_SHARED=1, in-place mutation), 3 seeds x native/numba.
kept += [f"sstress:{mode}:{seed}" for mode in ("native", "numba") for seed in (1234, 7, 99)
         if f"sstress:{mode}:{seed}" not in kept]
after = old[cut + 1:]

with tarfile.open(root / "dist" / batch / "repo.tar.gz") as tar:
    files = sorted(n for n in tar.getnames() if re.fullmatch(r"(shepherd/)?tests/test_[^/]+\.py", n))
tests = [f"t:{mode}:{n}" for n in files for mode in ("native", "numba")]


def longest_first(jobs):
    return sorted(jobs, key=lambda j: -secs.get(j, 10**9))


new = longest_first(kept + tests) + ["barrier"] + longest_first(after)
out = root / "val" / batch / "jobs.txt"
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    sys.exit(f"{out} already exists")
out.write_text("\n".join(new) + "\n")

old_tests = {j for j in old if j.startswith("t:")}
print(f"{out}: {len(new) - 1} jobs, {len(tests)} test jobs from {len(files)} files")
print(f"  new test jobs vs {prev}: {sorted(set(tests) - old_tests)}")
print(f"  dropped test jobs vs {prev}: {sorted(old_tests - set(tests))}")
print(f"  without a timing in {prev}: {sum(1 for j in new if j != 'barrier' and j not in secs)}")
