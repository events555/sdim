# Compare two probe_libm.py outputs (e.g. Linux glibc vs Wine ucrtbase): differing results and max ulp.
import struct, sys
def load(path):
    d, b, i = {}, open(path, "rb").read(), 0
    while i < len(b):
        n = struct.unpack_from("<I", b, i)[0]; i += 4
        name = b[i:i + n].decode(); i += n
        d[name] = b[i:i + 8 * 200_000]; i += 8 * 200_000
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
for k in a:
    xa = struct.unpack(f"<{len(a[k]) // 8}q", a[k]); xb = struct.unpack(f"<{len(b[k]) // 8}q", b[k])
    diffs = [abs(x - y) for x, y in zip(xa, xb) if x != y]
    print(f"{k:12s} differ {len(diffs):6d}/200000  max ulp {max(diffs) if diffs else 0}")
