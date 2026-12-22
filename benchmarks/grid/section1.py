"""
Compares a results file with the numbers of where 2.0.0 stands (`cells.SECTION1`).

    python benchmarks/grid/run.py --set section1 --batches grown --out s1.jsonl
    python benchmarks/grid/section1.py s1.jsonl

A value passes when the median over both run orders is within 10 percent of the recorded one.
The recorded numbers are of one machine, so a different CPU fails many of them.
"""

from __future__ import annotations

import statistics
import sys

from cells import GROWN, SECTION1, SHOT_STEPS
from results import load, median

TOLERANCE = 0.10


def measured(data, tool, circuit, step, output, mode="warm", threads=1):
    """The mean of the two orders' medians, None without one."""
    batch = GROWN if step in SHOT_STEPS else None
    found = [median(data["cells"].get((tool, circuit, step, batch, output, mode, order, threads)))
             for order in (0, 1)]
    found = [v for v in found if v is not None]
    return statistics.mean(found) if found else None


def compare(data):
    """Rows of (tool, circuit, step, output, recorded, measured or None)."""
    rows = []
    for circuit, step, output, value, others in SECTION1:
        for tool, recorded in [("sdim", value)] + list(others.items()):
            # Competitors have one recorded number for both output forms: their packed one.
            form = output
            if tool != "sdim" and output is not None:
                form = "packed"
            rows.append((tool, circuit, step, output, recorded, measured(data, tool, circuit, step, form)))
    return rows


def _show(seconds, step):
    return f"{seconds * 1e9:,.0f} ns" if step in SHOT_STEPS else f"{seconds * 1e3:,.3g} ms"


def main(argv) -> int:
    rows = compare(load(argv))
    print("| tool | circuit | step | output | recorded | measured | ratio | |")
    print("|---|---|---|---|---:|---:|---:|---|")
    missing = off = 0
    for tool, circuit, step, output, recorded, got in rows:
        if got is None:
            missing += 1
            verdict, text, ratio = "not measured", "", ""
        else:
            ratio = f"{got / recorded:.2f}"
            within = abs(got / recorded - 1) <= TOLERANCE
            off += not within
            verdict, text = "ok" if within else "off", _show(got, step)
        print(f"| {tool} | {circuit} | {step} | {output or ''} | {_show(recorded, step)} | {text} | {ratio} | "
              f"{verdict} |")
    print(f"\n{len(rows) - missing - off} within {TOLERANCE:.0%}, {off} off, {missing} not measured, "
          f"of {len(rows)}.")
    return 0 if not off and not missing else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
