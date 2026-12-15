"""Per job (cell-independent name): median over cells of b12m secs / b12a secs, for jobs whose b12m median >= 20 s."""
import glob, os, re, statistics, sys
def load(run):
    d = {}
    for f in glob.glob(f"{run}/cells/*/results/*"):
        m = re.match(r"rc=(\S+) host=(\S+) secs=(\d+) job=(.*?) :: ", open(f).read())
        if m:
            d.setdefault(m.group(4), {})[f.split("/")[-3]] = int(m.group(3))
    return d
A, B = load(sys.argv[1]), load(sys.argv[2])
rows = []
for job, cells in B.items():
    if job.startswith("big:fp") or job not in A:
        continue
    common = [c for c in cells if c in A[job]]
    if not common:
        continue
    mb = statistics.median(cells[c] for c in common); ma = statistics.median(A[job][c] for c in common)
    if mb >= 20 and mb > 1.5 * ma:
        rows.append((mb / max(ma, 1), job, ma, mb, len(common)))
for r in sorted(rows, reverse=True):
    print(f"{r[0]:5.2f}x  median {r[2]:.0f} -> {r[3]:.0f} s over {r[4]} cells  {r[1]}")
