"""
Tables, fits and plots of the comparison's results. Used by run.py and the suites.

A record is one result of one step of one job (see harness.py), with the runner's additions:
"suite", "tool", "key", "spec" and "group".
"""

from __future__ import annotations

import io
import math
from collections import OrderedDict

from harness import detectable, fit_exponent

TIME_UNITS = ("s", "s/shot")
# Under every timing table while the run's "provisional" flag is set (run.py --quiet-machine clears it).
LOADED = "Provisional timings: measured on a shared machine; to be re-run."

# What `harness.compare_stats` tests and what the columns of its tables mean.
STATS_TESTS = ("every column's non-zero rate, every pair's joint non-zero rate, for 2 < q <= 16 every "
               "non-zero value of every column, and for q > 2 the joint values: the rate of "
               "D_i + c D_j != 0 (mod q) for every pair that is non-zero together on either side, with "
               "every c in 1..q-1 at q <= 16 and c = 1, -1, 2 at larger q. Columns and pairs that are "
               "zero on both sides are not tested")
STATS_COLUMNS = ("`threshold` is the Bonferroni |z| for a family-wise level of 1e-3 over the `tests` of one "
                 "comparison; a comparison agrees when its largest |z| stays below it. `mean z^2` is near 1 "
                 "when the two agree (lower when many tests are on rates near 0 or 1). `resolution` is the "
                 "standard error of the difference of two rates at the median rate of the tested columns, "
                 "and `detectable` = (threshold + 1.96) x resolution is the difference of a rate near that "
                 "median that its own test detects with probability about 97.5% (a rate further from 1/2 "
                 "has a smaller standard error)")


def provisional(data: dict) -> bool:
    """Whether the run's timings are marked provisional (the default)."""
    return data.get("provisional", True)


def loaded(data: dict, sep: str = "\n\n") -> str:
    """LOADED and `sep` when the run's timings are provisional, else nothing."""
    return LOADED + sep if provisional(data) else ""


def detectable_cell(c: dict) -> str:
    """The `detectable` difference of a `compare_stats` result."""
    value = c.get("detectable")
    if value is None:
        value = detectable(c["threshold"], c["resolution"])
    return f"{value:.1e}"


# When False, `plot` decides whether there is something to plot but draws and writes nothing (tests).
WRITE_PLOTS = True
PLOT_DPI = 90
PLOT_COLORS = 32


def fmt_seconds(x: float) -> str:
    """A time in s, ms, us or ns with 3 significant digits."""
    if x is None or not math.isfinite(x):
        return "-"
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
        if abs(x) >= scale or unit == "ns":
            return f"{x / scale:.3g} {unit}"
    return f"{x:.3g} s"


def fmt_number(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:.3g}"


def cell(record: dict | None, *, first: bool = False) -> str:
    """
    The table entry of a record: "median (min - max)" for a time, its status otherwise.

    With first=True, the time of the first call (compile or JIT included) instead.
    """
    if record is None:
        return "not run"
    status = record.get("status")
    if status != "ok":
        return status
    unit = record.get("unit")
    if first:
        return fmt_seconds(record.get("first")) if record.get("first") is not None else "-"
    if unit in TIME_UNITS and "median" in record:
        text = f"{fmt_seconds(record['median'])} ({fmt_seconds(record['min'])} - {fmt_seconds(record['max'])})"
        return text
    return "ok"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """A GitHub markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def index(records: list[dict]) -> dict:
    """{(tool, key, step): record}, the last record winning."""
    return {(r["tool"], r["key"], r["step"]): r for r in records if r.get("step")}


def step_table(records: list[dict], step: str, tools: list[str], *, rows=None, first: bool = False,
               label=None) -> str:
    """
    One step's results: a row per circuit, a column per tool.

    Args:
        records: The records.
        step (str): The step.
        tools (list[str]): The columns.
        rows (list[str] or None): Circuit keys in order; by default every key that has the step,
            in order of appearance.
        first (bool): Show the first-call times instead of the steady-state medians.
        label: A function from a record's spec dict to the row label; the key by default.
    """
    idx = index(records)
    if rows is None:
        rows = list(OrderedDict.fromkeys(r["key"] for r in records if r.get("step") == step))
    specs = {r["key"]: r["spec"] for r in records if r.get("spec")}
    body = []
    for key in rows:
        name = label(specs[key]) if label and key in specs else key
        body.append([name] + [cell(idx.get((tool, key, step)), first=first) for tool in tools])
    return markdown_table(["circuit"] + list(tools), body)


def reasons(records: list[dict], tools=None) -> str:
    """A list of the distinct reasons for cells that are not numbers."""
    seen = OrderedDict()
    for r in records:
        if r.get("status", "ok") == "ok" or (tools and r["tool"] not in tools):
            continue
        text = (r.get("reason") or "").strip().splitlines()[0] if r.get("reason") else ""
        seen.setdefault((r["tool"], r["status"], text[:200]), []).append(r["step"])
    lines = []
    for (tool, status, text), steps in seen.items():
        steps = ", ".join(OrderedDict.fromkeys(steps))
        lines.append(f"- {tool}, {status} ({steps}){': ' + text if text else ''}")
    return "\n".join(lines)


# How the tables name the fields of a Spec: L is the code distance, written d, and d the qudit
# dimension, written q (the fields and circuit keys keep their names).
FIELD_NAMES = {"L": "d", "d": "q"}


def field_name(key: str) -> str:
    """The name the report gives the Spec field `key`."""
    return FIELD_NAMES.get(key, key)


def exponent_rows(records: list[dict], steps: list[str], tools: list[str], *, x: str = "L",
                  group=("family", "rotated", "d", "noise")) -> list[list[str]]:
    """
    Fitted exponents b of time ~ x**b, per tool, step and group of circuits that differ only in
    `x`. Rows: [group, step, exponent per tool].
    """
    groups: dict = OrderedDict()
    for r in records:
        if r.get("status") != "ok" or r.get("step") not in steps or "median" not in r:
            continue
        spec = r["spec"]
        g = tuple(spec.get(k) for k in group)
        groups.setdefault((g, r["step"]), {}).setdefault(r["tool"], []).append((spec[x], r["median"]))
    rows = []
    for (g, step), per_tool in groups.items():
        cells = []
        for tool in tools:
            pts = sorted(per_tool.get(tool, []))
            b = fit_exponent([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 3 else None
            cells.append(f"{b:.2f} ({len(pts)} pts)" if b is not None else "-")
        label = ", ".join(f"{field_name(k)}={v}" for k, v in zip(group, g))
        rows.append([label, step] + cells)
    return rows


def exponent_table(records, steps, tools, *, x: str = "L", group=("family", "rotated", "d", "noise")) -> str:
    rows = exponent_rows(records, steps, tools, x=x, group=group)
    return markdown_table(["circuits", "step"] + [f"{t}: b in t ~ {field_name(x)}^b" for t in tools], rows)


def plot(records: list[dict], steps: list[str], tools: list[str], path, *, x: str = "L",
         where=None, title: str = "") -> bool:
    """
    Log-log plot of the median time of each step against `x`, one line per tool and step.
    Returns False when matplotlib is missing or there is nothing to plot.
    """
    lines = []
    for step in steps:
        for tool in tools:
            pts = sorted((r["spec"][x], r["median"]) for r in records
                         if r.get("status") == "ok" and r.get("step") == step and r["tool"] == tool
                         and "median" in r and (where is None or where(r["spec"])))
            if len(pts) >= 2:
                lines.append((f"{tool} {step}", pts))
    if not lines or not WRITE_PLOTS:
        return bool(lines)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, pts in lines:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(field_name(x))
    ax.set_ylabel("seconds (per call or per shot)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save_png(fig, path)
    plt.close(fig)
    return True


def _save_png(fig, path) -> None:
    """Saves a figure as a PNG with a palette of PLOT_COLORS colours (a quarter of the size)."""
    try:
        from PIL import Image
    except ImportError:
        fig.savefig(path, dpi=PLOT_DPI)
        return
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=PLOT_DPI)
    buf.seek(0)
    with Image.open(buf) as im:
        im.convert("RGB").quantize(colors=PLOT_COLORS).save(path, format="png", optimize=True)
