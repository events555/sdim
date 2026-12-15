#!/usr/bin/env python3
"""Compare isa_digest.py outputs: compare_digests.py <reference.json> <other.json>...
Prints, per file, the number of cases, how many differ from the reference, and the first that differs."""
import json, sys

ref = json.load(open(sys.argv[1]))
print(f"reference {sys.argv[1]}: {ref['info']['backend']} ({ref['info']['cases']} cases)")
bad = 0
for f in sys.argv[2:]:
    o = json.load(open(f))
    keys = sorted(set(ref["digests"]) | set(o["digests"]))
    diff = [k for k in keys if ref["digests"].get(k) != o["digests"].get(k)]
    bad += bool(diff)
    print(f"{f}: {o['info']['backend']}; {len(o['digests'])} cases, {len(diff)} differ"
          + (f"; first: {diff[0]}" if diff else ""))
    cpu = o["info"].get("cpu", {})
    if cpu:
        sve = sorted(x for x in cpu.get("llvm_features", "").split(",") if "sve" in x)
        npf = sorted(x for x in cpu.get("numpy_features", "").split(",") if x.startswith(("SVE", "ASIMD", "NEON")))
        print(f"    llvm cpu {cpu.get('llvm_cpu')} sve {sve or '-'}; numpy {npf or '-'}")
sys.exit(1 if bad else 0)
