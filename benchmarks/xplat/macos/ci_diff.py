"""
Classifies the fingerprint keys that differ between two fingerprint dumps (fingerprints.py --dump).

Usage: python benchmarks/xplat/macos/ci_diff.py <dump A> <dump B> <keys file> [--json OUT]

The keys file holds one key per line.  For each key both dumps hold `key.replace('/', '__') + '.txt'`.
Every part of a dumped value (parts of tuples are separated by a line "--") is compared: float64
arrays element by element in units in the last place, everything else line by line, with the
floats in DEM text lines (`error(0.0123...)`) compared in ulps too.  Prints one line per key and a
summary per operation.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from collections import Counter, defaultdict

FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def ordinal(x: float) -> int:
    i = struct.unpack("<q", struct.pack("<d", x))[0]
    return i if i >= 0 else -(i & 0x7FFFFFFFFFFFFFFF)


def ulps(a: float, b: float) -> int:
    if math.isnan(a) or math.isnan(b):
        return 0 if math.isnan(a) and math.isnan(b) else 1 << 62
    return abs(ordinal(a) - ordinal(b))


def parts(text: str) -> list[str]:
    return text.split("\n--\n")


def compare_part(a: str, b: str) -> dict:
    if a == b:
        return {"same": True}
    la, lb = a.split("\n"), b.split("\n")
    head = la[0]
    if head.startswith("float") and head == lb[0] and len(la) == len(lb):
        d = [ulps(float.fromhex(x), float.fromhex(y)) for x, y in zip(la[1:], lb[1:]) if x != y]
        return {"same": False, "kind": "float", "n": len(la) - 1, "diff": len(d), "max_ulp": max(d) if d else 0}
    if len(la) != len(lb):
        return {"same": False, "kind": "structure", "lines": (len(la), len(lb))}
    diff_lines = [(x, y) for x, y in zip(la, lb) if x != y]
    max_ulp, structural = 0, 0
    for x, y in diff_lines:
        fx, fy = FLOAT.findall(x), FLOAT.findall(y)
        if FLOAT.sub("#", x) != FLOAT.sub("#", y) or len(fx) != len(fy):
            structural += 1
            continue
        for u, v in zip(fx, fy):
            if u != v:
                if "." in u or "e" in u.lower() or "." in v or "e" in v.lower():
                    max_ulp = max(max_ulp, ulps(float(u), float(v)))
                else:
                    structural += 1
    kind = "text-float" if structural == 0 else "values"
    return {"same": False, "kind": kind, "n": len(la), "diff": len(diff_lines), "max_ulp": max_ulp,
            "other": structural}


def compare(path_a: str, path_b: str) -> list[dict]:
    with open(path_a, encoding="utf-8") as fa, open(path_b, encoding="utf-8") as fb:
        pa, pb = parts(fa.read()), parts(fb.read())
    if len(pa) != len(pb):
        return [{"same": False, "kind": "parts", "lines": (len(pa), len(pb))}]
    return [compare_part(x, y) for x, y in zip(pa, pb)]


def op_of(key: str) -> str:
    bits = key.split("/")
    for i, b in enumerate(bits):
        if b in ("dem", "decoder", "task_id", "task_id_exact", "frame", "tableau"):
            return "/".join(bits[i:i + 2]) if b in ("dem", "frame", "tableau") else b + "/" + bits[-1]
    return bits[-1]


def short(res: list[dict]) -> str:
    out = []
    for i, r in enumerate(res):
        if r["same"]:
            continue
        if r["kind"] in ("float", "text-float"):
            out.append(f"p{i}:{r['kind']} {r['diff']}/{r['n']} max {r['max_ulp']}ulp")
        elif r["kind"] == "values":
            out.append(f"p{i}:values {r['diff']}/{r['n']} lines (max {r['max_ulp']}ulp, {r['other']} other)")
        else:
            out.append(f"p{i}:{r['kind']} {r.get('lines')}")
    return "; ".join(out) or "identical"


def main() -> None:
    a, b, keys_file = sys.argv[1:4]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    keys = [k.strip() for k in open(keys_file) if k.strip()]
    result = {}
    per_op = defaultdict(Counter)
    for k in keys:
        name = k.replace("/", "__") + ".txt"
        try:
            res = compare(f"{a}/{name}", f"{b}/{name}")
        except FileNotFoundError as e:
            res = [{"same": False, "kind": "missing", "lines": str(e.filename)}]
        result[k] = res
        s = short(res)
        print(f"{k}  {s}")
        per_op[op_of(k)][re.sub(r"\d+", "N", s)] += 1
    print("\n== per operation ==")
    for op, c in sorted(per_op.items()):
        print(f"{op}: {sum(c.values())}  " + " | ".join(f"{n}x {s}" for s, n in c.most_common(4)))
    if out_json:
        json.dump(result, open(out_json, "w"))


if __name__ == "__main__":
    main()
