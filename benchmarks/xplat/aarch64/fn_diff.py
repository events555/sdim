"""Per-function diff of two `objdump -d` outputs of a shared object, ignoring layout: mnemonics, and operands with
addresses (branch targets, adrp pages, page offsets, <symbol+offset>) normalized.
  fn_diff.py <a dis.txt> <b dis.txt> [function-name substring to print the differing middle of] [lines]
"""
import re
import sys

if len(sys.argv) < 3:
    sys.exit(__doc__)

INS = re.compile(r"^\s*([0-9a-f]+):\t(?:[0-9a-f]{8} \t)?(\S+)\s*(.*)$")


def norm(ops):
    ops = re.sub(r"<[^>]*>", "", ops)
    ops = re.sub(r"//.*", "", ops)
    ops = re.sub(r"#0x[0-9a-f]+", "#H", ops)
    ops = re.sub(r"\b[0-9a-f]{4,}\b", "A", ops)
    return ops.strip()


def funcs(path):
    d, cur, body = {}, None, []
    for line in open(path, errors="replace"):
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line.strip())
        if m:
            if cur:
                d[cur] = body
            cur, body = m.group(1), []
            continue
        m = INS.match(line.rstrip("\n"))
        if cur and m:
            body.append((m.group(1), m.group(2), norm(m.group(3)), m.group(3)))
    if cur:
        d[cur] = body
    return d


fa, fb = funcs(sys.argv[1]), funcs(sys.argv[2])
na = sum(len(v) for v in fa.values())
nb = sum(len(v) for v in fb.values())
print(f"functions a {len(fa)} b {len(fb)} (only in a {len(set(fa) - set(fb))}, only in b {len(set(fb) - set(fa))}); "
      f"instructions a {na} b {nb}")
for key, label in ((lambda t: t[1], "mnemonics"), (lambda t: (t[1], t[2]), "mnemonics + normalized operands")):
    diff = [n for n in set(fa) & set(fb) if [key(t) for t in fa[n]] != [key(t) for t in fb[n]]]
    print(f"{label}: {len(diff)} of {len(set(fa) & set(fb))} common functions differ")
    for n in sorted(diff, key=lambda n: -len(fb[n])):
        x, y = [key(t) for t in fa[n]], [key(t) for t in fb[n]]
        p = 0
        while p < min(len(x), len(y)) and x[p] == y[p]:
            p += 1
        q = 0
        while q < min(len(x), len(y)) - p and x[-1 - q] == y[-1 - q]:
            q += 1
        print(f"  {n[:100]}: {len(x)} -> {len(y)} instructions, differing middle a {len(x) - p - q} b {len(y) - p - q}"
              f" (from a {fa[n][p][0] if p < len(x) else '-'}, b {fb[n][p][0] if p < len(y) else '-'})")
        if len(sys.argv) > 3 and sys.argv[3] in n and label != "mnemonics":
            k = int(sys.argv[4]) if len(sys.argv) > 4 else 12
            for t in fa[n][max(p - 2, 0):min(len(x) - q + 2, p + k)]:
                print("     a", t[0], t[1], t[3][:90])
            for t in fb[n][max(p - 2, 0):min(len(y) - q + 2, p + k)]:
                print("     b", t[0], t[1], t[3][:90])
