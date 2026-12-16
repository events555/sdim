#!/usr/bin/env python3
"""Compare one t31 matrix cell with the same b17 cell, job by job.

usage: t31cmp.py B17_CELL_DIR T31_CELL_DIR [priority]
With "priority" only the jobs of the files under review (priority.py) are compared.
Prints: jobs with a result, nonzero rc (rc=5 of the empty tests/test_dem_sampler.py is expected),
summed pytest counts, per-file count changes, warning signatures absent from the b17 log of the
same job, Numba warnings, tracebacks, and jobs at least 2x and 60 s slower than in b17.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from priority import FIRST  # noqa: E402

ref, new = Path(sys.argv[1]), Path(sys.argv[2])
only_priority = len(sys.argv) > 3 and sys.argv[3] == "priority"
WARN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*Warning):\s*(.*)")
COUNT = re.compile(r"\b(\d+) (passed|skipped|failed|errors?|warnings?|xfailed|xpassed|deselected)\b")
EXPECTED_RC5 = {"t:native:tests/test_dem_sampler.py", "t:numba:tests/test_dem_sampler.py"}


def jname(job):
    return job.replace("/", "_").replace(":", "__")


def priority_jobs(jobs):
    files = {j.split(":", 2)[2] for j in jobs if j.startswith("t:")}
    order = FIRST + sorted(f for f in files if f.startswith("tests/test_dem") and f not in FIRST)
    return [f"t:{m}:{f}" for f in order for m in ("native", "numba")]


def result(cell, job):
    path = cell / "results" / jname(job)
    if not path.is_file():
        return None
    m = re.match(r"rc=(\S+) host=(\S+) secs=(\d+) job=(\S+) :: ?(.*)", path.read_text(errors="replace").strip())
    if not m:
        return {"rc": "MALFORMED", "secs": 0, "last": path.read_text(errors="replace").strip()}
    return {"rc": m.group(1), "secs": int(m.group(3)), "last": m.group(5)}


def log_text(cell, job):
    path = cell / "logs" / (jname(job) + ".log")
    return path.read_text(errors="replace") if path.is_file() else None


def counts(text):
    if text is None:
        return {}
    last = [line for line in text.splitlines() if COUNT.search(line) and re.search(r" in [\d.]+s", line)]
    if not last:
        return {}
    out = {}
    for n, kind in COUNT.findall(last[-1]):
        kind = {"error": "errors", "warning": "warnings"}.get(kind, kind)
        out[kind] = out.get(kind, 0) + int(n)
    return out


def signatures(text):
    if text is None:
        return set()
    return {(m.group(1), m.group(2).strip()) for line in text.splitlines() if (m := WARN.search(line))}


jobs = [j for j in (new / "jobs.txt").read_text().split() if j != "barrier"]
if only_priority:
    jobs = priority_jobs(jobs)
done = nonzero = 0
total = {}
problems = []
for job in jobs:
    r = result(new, job)
    if r is None:
        continue
    done += 1
    text = log_text(new, job)
    if text is None:
        problems.append(f"MISSING_LOG {job}")
        text = ""
    c = counts(text)
    if job.startswith(("t:", "cibw:")):
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    if r["rc"] != "0" and not (r["rc"] == "5" and job in EXPECTED_RC5):
        nonzero += 1
        problems.append(f"NONZERO rc={r['rc']} {job} :: {r['last']}")
        problems += [f"    {line}" for line in text.splitlines() if re.match(r"^(FAILED|ERROR) ", line)][:20]
    if re.search(r"Numba(?:PendingDeprecation|Deprecation)?Warning", text):
        problems.append(f"NUMBA_WARNING {job}")
    if "Traceback" in text and r["rc"] == "0":
        problems.append(f"TRACEBACK_IN_PASSING_LOG {job}")
    b = result(ref, job)
    if b is None:
        problems.append(f"NEW_JOB {job} rc={r['rc']} :: {r['last']}")
        continue
    bc = counts(log_text(ref, job))
    if job.startswith("t:") and (c.get("passed", 0), c.get("skipped", 0)) != (bc.get("passed", 0), bc.get("skipped", 0)):
        problems.append(f"COUNT {job}: b17 {bc.get('passed', 0)}p/{bc.get('skipped', 0)}s -> "
                        f"t31 {c.get('passed', 0)}p/{c.get('skipped', 0)}s")
    if r["rc"] != b["rc"]:
        problems.append(f"RC_CHANGE {job}: b17 rc={b['rc']} -> t31 rc={r['rc']}")
    fresh = signatures(text) - signatures(log_text(ref, job))
    for cat, msg in sorted(fresh):
        problems.append(f"NEW_WARNING {job}: {cat}: {msg[:300]}")
    if r["secs"] >= 2 * b["secs"] and r["secs"] - b["secs"] >= 60:
        problems.append(f"SLOWER {job}: b17 {b['secs']} s -> t31 {r['secs']} s (shared host, unverified)")

print(f"{new.name}: {done}/{len(jobs)} {'priority ' if only_priority else ''}jobs with a result, "
      f"{nonzero} unexpected nonzero; pytest totals "
      + " ".join(f"{k}={v}" for k, v in sorted(total.items())))
for p in problems:
    print(p)
