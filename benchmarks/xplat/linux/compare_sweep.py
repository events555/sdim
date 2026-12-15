#!/usr/bin/env python3
"""Compare the per-file pytest results of pinned_sweep.sh with a validation sweep's results.

    compare_sweep.py <pinned log dir> <sweep results dir> [mode]

Each log `t__<mode>__<file>.log` (pinned_sweep.sh) is matched with the sweep's result file of the
same name (one line: `rc=... secs=... job=t:<mode>:<file> :: <pytest summary>`). Prints the files whose
counts differ, then the totals of tests/ (without test_tomography.py), test_tomography.py and
shepherd/tests/ for both. Exits 1 if any count differs.
"""
import re
import sys
from collections import Counter
from pathlib import Path

KINDS = ("passed", "failed", "skipped", "xfailed", "xpassed", "error", "errors", "deselected")


def counts(line: str) -> Counter:
    c = Counter()
    for n, kind in re.findall(r"(\d+) (passed|failed|skipped|xfailed|xpassed|errors?|deselected)", line):
        c["error" if kind == "errors" else kind] += int(n)
    if "no tests ran" in line:
        c["no tests ran"] = 1
    return c


def summary_line(text: str) -> str:
    lines = [l for l in text.splitlines()
             if re.search(r"\d+ (passed|failed|skipped|xfailed|errors?)|no tests ran", l)]
    return lines[-1] if lines else ""


def group(name: str) -> str:
    if "shepherd_tests_" in name:
        return "shepherd/tests"
    if name.endswith("tests_test_tomography.py"):
        return "tests/test_tomography.py"
    return "tests/ (without tomography)"


def fmt(c: Counter) -> str:
    return ", ".join(f"{c[k]:,} {k}" for k in ("passed", "failed", "skipped", "xfailed", "xpassed", "error", "no tests ran") if c[k])


def main() -> int:
    logdir, sweepdir = Path(sys.argv[1]), Path(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "native"
    ours, theirs = {}, {}
    for log in sorted(logdir.glob(f"t__{mode}__*.log")):
        ours[log.stem] = counts(summary_line(log.read_text(errors="replace")))
    for res in sorted(sweepdir.glob(f"t__{mode}__*")):
        theirs[res.name] = counts(res.read_text(errors="replace").split(" :: ", 1)[-1])
    diff = 0
    for name in sorted(set(ours) | set(theirs)):
        a, b = ours.get(name), theirs.get(name)
        if a != b:
            diff += 1
            print(f"DIFF {name}: here [{fmt(a) if a is not None else 'missing'}] sweep [{fmt(b) if b is not None else 'missing'}]")
    tot_a, tot_b = {}, {}
    for d, tot in ((ours, tot_a), (theirs, tot_b)):
        for name, c in d.items():
            tot.setdefault(group(name), Counter()).update(c)
    print(f"files: {len(ours)} here, {len(theirs)} in the sweep, {diff} with different counts")
    for g in ("tests/ (without tomography)", "tests/test_tomography.py", "shepherd/tests"):
        print(f"{g}: here {fmt(tot_a.get(g, Counter()))} | sweep {fmt(tot_b.get(g, Counter()))}")
    all_a = sum(tot_a.values(), Counter())
    all_b = sum(tot_b.values(), Counter())
    print(f"total: here {fmt(all_a)} | sweep {fmt(all_b)}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
