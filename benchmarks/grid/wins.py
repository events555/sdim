"""
The win table of a results file.

    python benchmarks/grid/wins.py results.jsonl [more.jsonl ...] > wins.md

A row is one cell of sdim against one other tool. sdim wins it when its median is at least
3 percent below the other's in both run orders, and loses it when it is at least 3 percent above
in both, or when sdim has no time where the other tool has one. Anything else is a tie. Every
row that is not a win is listed. A call that is bit-packed is compared with bit-packed calls,
and sdim's default output with the fastest form the other tool has.

Peak memory makes rows of its own, of mode "memory", by the same rule, from the cells of mode
"first", where a process has run nothing else. Runs with more than one thread get rows of their
own, and a table of how much faster each tool is with them.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter

from results import load, median

MARGIN = 0.03
ORDERS = (0, 1)
REFERENCE = "sdim"
# Verdicts in the order a summary shows them. Only "win" is a won row.
VERDICTS = ("win", "tie", "loss", "failed", "one order")


def verdict(ours: list, theirs: list) -> str:
    """
    The verdict of one row from the medians of each run order, None where an order has no time.
    "failed": the other tool has a time and sdim has none. "one order": only one order to compare.
    """
    pairs = [(a, b) for a, b in zip(ours, theirs) if b is not None]
    if any(a is None for a, _ in pairs):
        return "failed"
    if len(pairs) < len(ORDERS):
        return "one order"
    if all(a <= b * (1 - MARGIN) for a, b in pairs):
        return "win"
    if all(a >= b * (1 + MARGIN) for a, b in pairs):
        return "loss"
    return "tie"


def _by_row(data) -> dict:
    """{(circuit, step, batch, output, mode, threads): {tool: {order: cell}}}"""
    rows: dict = {}
    for (tool, circuit, step, batch, output, mode, order, threads), cell in data["cells"].items():
        key = (circuit, step, batch, output, mode, threads)
        rows.setdefault(key, {}).setdefault(tool, {})[order] = cell
    return rows


def _medians(orders: dict) -> list:
    return [median(orders.get(order)) for order in ORDERS]


def _peaks(orders: dict) -> list:
    """For each order the median peak memory in MiB, None where it was not measured."""
    out = []
    for order in ORDERS:
        row = orders.get(order)
        peaks = row.get("peaks") if row and row.get("status") == "ok" else None
        out.append(statistics.median(peaks) if peaks else None)
    return out


def _best(forms: list) -> list:
    """For each order the smallest time of several output forms."""
    return [min((t for t in times if t is not None), default=None) for times in zip(*forms)]


def table(data) -> list[dict]:
    """
    Every row: circuit, step, batch, output, mode, threads, tool, verdict, the medians of both
    orders of each side, and sdim's reason when it has no time. A cell where the other tool has
    no time either is not a row.
    """
    rows = _by_row(data)
    out = []
    for key, tools in sorted(rows.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        circuit, step, batch, output, mode, threads = key
        if REFERENCE not in tools:
            # sdim records only one of the forms a competitor has: handled from sdim's own rows.
            continue
        ours = _medians(tools[REFERENCE])
        forms = [output]
        if output == "default":
            forms.append("packed")
        names = set()
        for form in forms:
            names |= set(rows.get((circuit, step, batch, form, mode, threads), {}))
        for tool in sorted(names - {REFERENCE}):
            theirs = _best([_medians(rows.get((circuit, step, batch, form, mode, threads), {}).get(tool, {}))
                            for form in forms])
            if all(t is None for t in theirs):
                continue
            result = verdict(ours, theirs)
            reason = ""
            if result == "failed":
                reason = next((f"{c['status']}: {c.get('reason', '')}" for c in tools[REFERENCE].values()
                               if c.get("status") != "ok"), "")
            out.append({"circuit": circuit, "step": step, "batch": batch, "output": output, "mode": mode,
                        "threads": threads, "tool": tool, "verdict": result, "ours": ours, "theirs": theirs,
                        "reason": reason})
            if mode != "first":
                continue
            used = _peaks(tools[REFERENCE])
            other = _best([_peaks(rows.get((circuit, step, batch, form, mode, threads), {}).get(tool, {}))
                           for form in forms])
            if all(u is not None for u in used) and any(o is not None for o in other):
                out.append({"circuit": circuit, "step": step, "batch": batch, "output": output,
                            "mode": "memory", "threads": threads, "tool": tool, "verdict": verdict(used, other),
                            "ours": used, "theirs": other, "reason": ""})
    return out


def scaling(data) -> list[tuple]:
    """(circuit, step, batch, output, mode, tool, threads, how many times faster than on one thread)."""
    out = []
    for key, tools in sorted(_by_row(data).items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        circuit, step, batch, output, mode, threads = key
        if threads == 1:
            continue
        one = _by_row(data).get((circuit, step, batch, output, mode, 1), {})
        for tool, orders in sorted(tools.items()):
            many = [t for t in _medians(orders) if t is not None]
            single = [t for t in _medians(one.get(tool, {})) if t is not None]
            if many and single:
                out.append((circuit, step, batch, output, mode, tool, threads,
                            statistics.mean(single) / statistics.mean(many)))
    return out


def not_compared(data) -> list[tuple]:
    """sdim's cells that have no time and that no other tool has either: (row key, status, reason)."""
    compared = {(r["circuit"], r["step"], r["batch"], r["output"], r["mode"], r["threads"]) for r in table(data)}
    out = []
    for key, tools in _by_row(data).items():
        for cell in tools.get(REFERENCE, {}).values():
            if key not in compared and cell.get("status") != "ok":
                out.append((key, cell["status"], cell.get("reason", "")))
                break
    return sorted(out, key=str)


def _time(seconds, shot: bool) -> str:
    if seconds is None:
        return "-"
    if shot:
        return f"{seconds * 1e9:,.1f} ns"
    return f"{seconds * 1e3:,.3g} ms" if seconds < 1 else f"{seconds:,.3g} s"


def _value(value, shot: bool, memory: bool) -> str:
    if memory:
        return "-" if value is None else f"{value:,.0f} MiB"
    return _time(value, shot)


def _line(row) -> str:
    memory = row["mode"] == "memory"
    shot = row["batch"] is not None
    ratios = [a / b for a, b in zip(row["ours"], row["theirs"]) if a is not None and b is not None]
    cells = [row["circuit"], row["step"], str(row["batch"] or ""), row["output"] or "", row["mode"],
             str(row["threads"]), row["tool"],
             " / ".join(_value(t, shot, memory) for t in row["ours"]),
             " / ".join(_value(t, shot, memory) for t in row["theirs"]),
             " / ".join(f"{r:.2f}" for r in ratios),
             row["verdict"] + (f" ({row['reason'][:80]})" if row["reason"] else "")]
    return "| " + " | ".join(cells) + " |"


HEADER = ("| circuit | step | batch | output | mode | threads | against | sdim, both orders | other, both orders "
          "| sdim / other | verdict |\n|---|---|---:|---|---|---:|---|---:|---:|---:|---|")


def report(data, *, every_row: bool = False) -> str:
    rows = table(data)
    lines = ["# Win table", ""]
    for tool, version in sorted(data["versions"].items()):
        lines.append(f"- {tool}: " + ", ".join(f"{k} {v}" for k, v in version.items() if k != "file"))
    for header in data["header"]:
        m = header["machine"]
        lines.append(f"- run of {header['time']} on {m['cpu']}, {m['cores']} cores")
    lines += ["", "## Counts", "", "| against | step | mode | " + " | ".join(VERDICTS) + " |",
              "|---|---|---|" + "---:|" * len(VERDICTS)]
    counts: dict = {}
    for r in rows:
        counts.setdefault((r["tool"], r["step"], r["mode"]), Counter())[r["verdict"]] += 1
    total = Counter()
    for key in sorted(counts):
        total += counts[key]
        lines.append(f"| {' | '.join(key)} | " + " | ".join(str(counts[key][v]) for v in VERDICTS) + " |")
    lines.append("| all | | | " + " | ".join(str(total[v]) for v in VERDICTS) + " |")
    lost = [r for r in rows if r["verdict"] != "win"]
    lines += ["", f"## Rows that are not won ({len(lost)} of {len(rows)})", ""]
    if lost:
        lines += [HEADER] + [_line(r) for r in lost]
    else:
        lines.append("None.")
    missing = not_compared(data)
    if missing:
        lines += ["", f"## sdim cells without a time and without a competitor ({len(missing)})", ""]
        lines += [f"- {' '.join(str(x) for x in key if x is not None)}: {status} {reason}"
                  for key, status, reason in missing]
    if not any(r["mode"] == "memory" for r in rows):
        lines += ["", "Peak memory: not measured. It needs a run of mode first on Linux."]
    faster = scaling(data)
    if faster:
        lines += ["", "## Thread scaling", "", "| circuit | step | batch | output | mode | tool | threads "
                  "| times faster than one thread |", "|---|---|---:|---|---|---|---:|---:|"]
        lines += [f"| {c} | {s} | {b or ''} | {o or ''} | {m} | {t} | {n} | {x:.2f} |"
                  for c, s, b, o, m, t, n, x in faster]
    else:
        lines += ["", "Thread scaling: not measured. It needs a run with --threads 1,N."]
    if every_row:
        lines += ["", "## Every row", "", HEADER] + [_line(r) for r in rows]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The win table of a results file.")
    ap.add_argument("results", nargs="+")
    ap.add_argument("--every-row", action="store_true", help="also list the rows that are won")
    args = ap.parse_args(argv)
    sys.stdout.write(report(load(args.results), every_row=args.every_row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
