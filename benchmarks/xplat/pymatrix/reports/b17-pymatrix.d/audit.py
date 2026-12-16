#!/usr/bin/env python3
"""List unsuccessful jobs and pytest warning summaries in a completed matrix run."""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
for build_log in sorted((root / "logs").glob("build-*.log")):
    for line in build_log.read_text(errors="replace").splitlines():
        if re.search(r"\bwarning\b", line, re.IGNORECASE):
            print(f"BUILD_WARNING {build_log.name}: {line}")

for cell in sorted((root / "cells").iterdir()):
    results = cell / "results"
    if not results.is_dir():
        continue
    for result in sorted(results.iterdir()):
        record = result.read_text(errors="replace").strip()
        match = re.match(r"rc=(\S+) host=(\S+) secs=(\d+) job=(\S+)", record)
        if not match:
            print(f"MALFORMED {cell.name} {result.name}: {record}")
            continue
        rc, _, _, job = match.groups()
        log_path = cell / "logs" / (result.name + ".log")
        if not log_path.is_file():
            print(f"MISSING_LOG {cell.name} {job}: {log_path}")
            continue
        log = log_path.read_text(errors="replace")
        if rc != "0":
            print(f"NONZERO {cell.name} {record}")
            for line in log.splitlines():
                if re.match(r"^(FAILED|ERROR) ", line):
                    print(f"  {line}")
        if "warnings summary" in log:
            section = log.split("warnings summary", 1)[1]
            section = section.split("-- Docs:", 1)[0].split("short test summary info", 1)[0]
            print(f"WARNINGS {cell.name} {job}")
            print(section.strip())
        if re.search(r"Numba(?:PendingDeprecation|Deprecation|)Warning", log):
            print(f"NUMBA_WARNING {cell.name} {job}")
