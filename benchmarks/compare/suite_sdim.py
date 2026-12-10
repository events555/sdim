"""
Suite "sdim": sdim's circuit (Pauli frame) sampler against its own DEM sampler.

Every comparison with another tool rests on these two samplers agreeing, so this suite checks
them first, on the same circuits and statistics the other suites use: per-detector and
per-observable non-zero rates, joint non-zero rates of every pair, and at small d the full value
histogram of every detector, by two-proportion z-tests with a Bonferroni threshold.

It is also the template of a suite. A suite module has:

    TITLE: str                      the heading of its tables
    ORDER: int                      position among the suites (lower first)
    jobs(quick) -> list[run.Job]    what to run
    analyse(records, quick) -> dict optional: verdicts computed from the records
    report(data, out_dir) -> str    markdown tables (data: the suite's results JSON)
"""

from __future__ import annotations

from circuits import Spec
from harness import compare_stats
from report import markdown_table

TITLE = "sdim: circuit sampler against DEM sampler"
ORDER = 10

CODES = (("repetition", True), ("surface", True), ("surface", False))


def jobs(quick: bool):
    from run import Job
    out = []
    dims = (2, 3, 5) if quick else (2, 3, 5, 7, 65537, 2147483629)
    noises = ("dep", "biased") if quick else ("dep", "biased", "dep1")
    shots = 20_000 if quick else 1_000_000
    for family, rotated in CODES:
        for d in dims:
            for noise in noises:
                spec = Spec(family, 3, d=d, rotated=rotated, noise=noise, p=0.01)
                out.append(Job("sdim", spec, ["stats_frame", "stats_dem"],
                               {"shots": shots, "chunk": 1 << 15}, group="stats"))
    return out


def analyse(records, quick):
    by = {}
    for r in records:
        if r.get("status") == "ok" and r["step"] in ("stats_frame", "stats_dem"):
            by.setdefault(r["key"], {})[r["step"]] = r["extra"]["stats"]
    rows = []
    for key, s in by.items():
        if len(s) == 2:
            c = compare_stats(s["stats_frame"], s["stats_dem"])
            rows.append({"key": key, **c})
    return {"stats": rows}


def report(data, out_dir) -> str:
    rows = []
    for c in data["analysis"].get("stats", []):
        rows.append([c["key"], c["verdict"], f"{c['tests']:,}", f"{c['max_abs_z']:.2f}", f"{c['threshold']:.2f}",
                     f"{c['mean_z2']:.2f}", f"{c['shots'][0]:,}", f"{c['median_rate']:.4f}", f"{c['resolution']:.1e}"])
    failed = [r for r in data["records"] if r.get("status") != "ok"]
    text = ("Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler: every "
            "detector's and observable's non-zero rate, every pair's joint non-zero rate and, for "
            "d <= 16, every non-zero value of every detector. `threshold` is the Bonferroni |z| "
            "for a family-wise level of 1e-3 over all `tests`; `mean z^2` is near 1 when the "
            "samplers agree. `resolution` is the standard error of the difference of a rate at the "
            "median rate, so differences of a few times it are detected.\n\n")
    text += markdown_table(["circuit", "verdict", "tests", "max abs z", "threshold", "mean z^2",
                            "shots each", "median rate", "resolution"], rows)
    if failed:
        text += "\n\nCells that did not run:\n\n" + "\n".join(
            f"- {r['key']} {r['step']}: {r['status']} {r.get('reason', '')}" for r in failed)
    return text
