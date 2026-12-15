#!/usr/bin/env python3
"""Per-file pytest counts of an aarch64 run (run_tests.sh summary.txt) against the x86_64 b9 sweep results.

    compare_tests.py <summary.txt> <x86 results dir> <prefix: tests_ | shepherd_tests_> [--mode native|numba]
"""
import pathlib, re, sys

KEYS = ("passed", "failed", "skipped", "error")


def counts(line):
    c = dict.fromkeys(KEYS, 0)
    for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", line):
        c["error" if k.startswith("error") else k] += int(n)
    return c


def main():
    summary, xdir, prefix = sys.argv[1:4]
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "native"
    arm = {}
    for line in open(summary):
        if line.startswith("TIME"):
            continue
        name = line.split()[0]
        arm[name] = counts(line)
    tot_a, tot_x = dict.fromkeys(KEYS, 0), dict.fromkeys(KEYS, 0)
    rows = []
    for name, a in sorted(arm.items()):
        f = pathlib.Path(xdir) / f"t__{mode}__{prefix}{name}.py"
        x = counts(f.read_text().split("::", 1)[-1]) if f.exists() else None
        for k in KEYS:
            tot_a[k] += a[k]
            if x:
                tot_x[k] += x[k]
        total = lambda c: sum(c[k] for k in KEYS)
        if x is None or total(a) != total(x) or a != x:
            rows.append(f"  {name}: aarch64 {a}  x86 {x}")
    print(f"files {len(arm)}; aarch64 {tot_a}; x86 (same files) {tot_x}")
    print("files that differ:" if rows else "no file differs", *rows, sep="\n")


main()
