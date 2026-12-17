#!/usr/bin/env python3
"""Job list for the AVX-512 sweep under Intel SDE (tools/worker-sde.sh).
usage: mkjobs-sde.py BATCH      reads val/BATCH/results for the native test durations, writes val/BATCH-avx512/jobs.txt
Fingerprint jobs run first (the longest ones), then every native test file; files that took more than 45 s
natively are split into chunks of the collected tests (tools/plug/chunkplug.py)."""
import math, os, re, sys

root = os.path.expanduser(os.environ.get("SDIM_VAL_ROOT", "~/sdim-wp7-val"))
batch = sys.argv[1]
secs = {}
for name in os.listdir(f"{root}/val/{batch}/results"):
    if name.startswith("t__native__"):
        m = re.search(r"secs=(\d+) job=(\S+)", open(f"{root}/val/{batch}/results/{name}").read())
        secs[m.group(2)] = int(m.group(1))
tests = [l.strip() for l in open(f"{root}/val/{batch}/jobs.txt") if l.strip().startswith("t:native:")]
jobs = [f"big:fp:native:avx512|none|{q}" for q in (7, 65537, 2147483629, 1000003, 5, 3, 2)]
for job in sorted(tests, key=lambda j: -secs.get(j, 0)):
    n = min(16, max(1, math.ceil(secs.get(job, 30) / 45)))
    jobs += [job] if n == 1 else [f"{job}#{i}/{n}" for i in range(n)]
os.makedirs(f"{root}/val/{batch}-avx512", exist_ok=True)
open(f"{root}/val/{batch}-avx512/jobs.txt", "w").write("\n".join(jobs) + "\n")
print(len(jobs), "jobs,", sum("#" in j for j in jobs), "chunked")
