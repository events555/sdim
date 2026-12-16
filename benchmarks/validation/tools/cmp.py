"""Compare two validation batches.  usage: cmp.py NEW REF   (each a name under $SDIM_VAL_ROOT/val)

Lists the jobs of NEW that failed, the pytest counts that differ from REF, the fingerprint and stress result
lines that differ, and the time per class of job."""
import os, re, glob, sys
root = os.path.expanduser(os.environ.get('SDIM_VAL_ROOT', '~/sdim-wp7-val'))
if len(sys.argv) != 3:
    sys.exit(__doc__)
NEW, REF = sys.argv[1], sys.argv[2]
def load(batch):
    d = {}
    for f in glob.glob(f'{root}/val/{batch}/results/*'):
        line = open(f).read().strip()
        m = re.match(r'rc=(\S+) host=(\S+) secs=(\d+) job=(\S+) :: ?(.*)', line)
        if m: d[m.group(4)] = dict(rc=m.group(1), host=m.group(2), secs=int(m.group(3)), last=m.group(5), name=os.path.basename(f))
    return d
new, ref = load(NEW), load(REF)
def cls(j):
    p = j.split(':')
    if p[0] == 'big':
        isa, xl, q = p[3].split('|')
        return f"fp-{'xlibm' if xl != 'none' else 'clean'} {p[2]}{'' if isa == 'none' else '/' + isa}"
    if p[0] == 't':
        return f"t {'shepherd' if p[2].startswith('shepherd/') else 'sdim'} {p[1]}"
    return f"{p[0]} {p[1]}"
jobs = [l.strip() for l in open(f'{root}/val/{NEW}/jobs.txt') if l.strip() and l.strip() != 'barrier' and not l.startswith('#')]
missing = [j for j in jobs if j not in new]
print(f"{NEW}: {len(jobs)} jobs in jobs.txt, {len(new)} results, missing: {missing}")
rows = {}
for j, r in new.items():
    rows.setdefault(cls(j), []).append((j, r))
print(f"\n{'class':28} {'n':>4} {'rc=0':>5} {'rc!=0':>6}")
for c in sorted(rows):
    rs = rows[c]; ok = sum(r['rc'] == '0' for _, r in rs)
    print(f"{c:28} {len(rs):>4} {ok:>5} {len(rs)-ok:>6}")
print("\nnon-zero rc:")
for j, r in sorted(new.items()):
    if r['rc'] != '0': print(' ', r['rc'], r['host'], r['secs'], j, '::', r['last'])
SUMRE = re.compile(r'^=*\s*((?:\d+ (?:passed|failed|skipped|deselected|errors?|xfailed|xpassed|warnings?),? ?)+)(?:in [\d.]+s.*)?=*\s*$')
def summary(batch, name):
    p = f'{root}/val/{batch}/logs/{name}.log'
    if not os.path.exists(p): return None
    last = None
    for l in open(p, errors='replace'):
        l = l.strip()
        if SUMRE.match(l) or re.match(r'^=*\s*no tests ran', l): last = l
    return last
def counts(s):
    return {k.rstrip('s') if k.startswith('error') else k: int(v) for v, k in re.findall(r'(\d+) (passed|failed|skipped|deselected|errors?|xfailed|xpassed)', s or '')}
tot = {}
print(f"\npytest counts that differ from {REF} (from log summary lines):")
for j, r in sorted(new.items()):
    if not (j.startswith('t:') or j.startswith('race')): continue
    a = counts(summary(REF, r['name'])) if j in ref else None
    b = counts(summary(NEW, r['name']))
    mode = j.split(':')[1] + ('' if j.startswith('t:') else '-race')
    for k, v in b.items(): tot.setdefault((NEW, mode, k), 0); tot[(NEW, mode, k)] += v
    if a is not None:
        for k, v in a.items(): tot.setdefault((REF, mode, k), 0); tot[(REF, mode, k)] += v
    if a != b: print(f"  {j}: {REF} {a} -> {NEW} {b}")
print("\ntotals (t: + race jobs):")
for mode in ('native', 'numba', 'native-race', 'numba-race'):
    for batch in (REF, NEW):
        print(f"  {batch:4} {mode:6} " + ', '.join(f"{k}={tot[(batch, mode, k)]}" for k in ('passed', 'skipped', 'failed', 'error', 'xfailed', 'xpassed') if (batch, mode, k) in tot))
print(f"\nfp/stress/sstress result lines that differ from {REF}:")
nd = 0
for j, r in sorted(new.items()):
    if j.startswith(('big:', 'stress:')):
        if j not in ref: print(f"  {j}: not in {REF}"); continue
        if ref[j]['last'] != r['last']: nd += 1; print(f"  {j}: {REF} '{ref[j]['last']}' -> {NEW} '{r['last']}'")
print(f"  ({nd} differing)")
print("\nnew-only jobs:", sorted(j for j in new if j not in ref))
print(f"\ndurations by class (sum secs {REF} -> {NEW}; all hosts / same host only):")
agg = {}
for j, r in new.items():
    if j not in ref: continue
    c = cls(j); t = agg.setdefault(c, [0, 0, 0, 0, 0, 0])
    t[0] += ref[j]['secs']; t[1] += r['secs']; t[2] += 1
    if ref[j]['host'] == r['host']: t[3] += ref[j]['secs']; t[4] += r['secs']; t[5] += 1
for c, (a, b, n, sa, sb, sn) in sorted(agg.items()):
    print(f"  {c:28} n={n:3} {a:6}s -> {b:6}s ({b/max(a,1):.2f})   same-host n={sn:3} {sa:6}s -> {sb:6}s ({sb/max(sa,1):.2f})")
print(f"\nlargest per-job changes (|delta|>=30s and ratio outside [0.67,1.5]):")
for j, r in sorted(new.items()):
    if j in ref:
        a, b = ref[j]['secs'], r['secs']
        if abs(b - a) >= 30 and not (0.67 <= b / max(a, 1) <= 1.5): print(f"  {j}: {a}s ({ref[j]['host']}) -> {b}s ({r['host']})")
