# Compare CI's real-Windows fingerprint dump (51c7348) with a dump made under Wine at 51c7348.
import collections, os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); wn = sys.argv[2]
ci = {n: z.read(n) for n in z.namelist()}
crlf = sum(b"\r\n" in v for v in ci.values())
print("CI dump files:", len(ci), "with CRLF:", crlf)
qs = {f.split("__")[0] for f in os.listdir(wn)}
common = sorted(set(ci) & set(os.listdir(wn)))
print("Wine dump files:", len(os.listdir(wn)), "q:", sorted(qs), "| common:", len(common),
      "| CI-only in these q:", len([n for n in ci if n.split("__")[0] in qs and n not in common]))
diff, kinds, ex = collections.Counter(), collections.Counter(), {}
for f in common:
    a = ci[f].replace(b"\r\n", b"\n"); b = open(os.path.join(wn, f), "rb").read().replace(b"\r\n", b"\n")
    if a != b:
        diff[f.split("__")[0]] += 1; k = f.split("__")[-1]; kinds[k] += 1; ex.setdefault(k, f)
print("differing files by q:", dict(diff)); print("by artefact:", dict(kinds))
for k, f in ex.items():
    a = ci[f].replace(b"\r\n", b"\n").decode().splitlines(); b = open(os.path.join(wn, f)).read().splitlines()
    nd = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    print(f"  e.g. {f}: lines {len(a)} vs {len(b)}, differing lines {len(nd)}, first at {nd[:3]}")
    if nd:
        i = nd[0]; print("     CI  :", a[i][:160]); print("     Wine:", b[i][:160])
