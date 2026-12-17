#!/usr/bin/env python3
"""Compare warning categories and messages in matching per-job pytest logs."""
import re
import sys
from pathlib import Path

old, new = map(Path, sys.argv[1:])
pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*Warning):\s*(.*)")


def warnings(path):
    return {
        (match.group(1), match.group(2).strip())
        for line in path.read_text(errors="replace").splitlines()
        if (match := pattern.search(line))
    }


changed = 0
for log in sorted((new / "logs").glob("t__*.log")):
    previous = old / "logs" / log.name
    before = warnings(previous) if previous.is_file() else set()
    after = warnings(log)
    if after - before:
        changed += 1
        print(log.name)
        for category, message in sorted(after - before):
            print(f"  NEW {category}: {message}")
print(f"jobs with new warning signatures: {changed}")
