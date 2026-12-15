"""
Suite "sdim": sdim's circuit (Pauli frame) sampler against its own DEM sampler.

Every comparison with another tool rests on these two samplers agreeing, so this suite checks
them first, on the same circuits and statistics the other suites use: per-detector and
per-observable non-zero rates, joint non-zero rates of every pair, at small d the full value
histogram of every detector, and at d > 2 the joint values (D_i + c D_j != 0), by two-proportion
z-tests with a Bonferroni threshold.

The full run also re-runs its closest comparison, repetition L = 3, d = 2, biased, at 4 x 10**6
shots each with the original seed and RECHECK_SEEDS (group "recheck"), to tell a fluctuation from
a difference.

It is also the template of a suite. A suite module has:

    TITLE: str                      the heading of its tables
    ORDER: int                      position among the suites (lower first)
    jobs(quick) -> list[run.Job]    what to run
    analyse(records, quick) -> dict optional: verdicts computed from the records
    report(data, out_dir) -> str    markdown tables (data: the suite's results JSON)
"""

from __future__ import annotations

from circuits import Spec
from harness import Settings, compare_stats
from report import STATS_COLUMNS, STATS_TESTS, detectable_cell, markdown_table

TITLE = "sdim: circuit sampler against DEM sampler"
ORDER = 10

CODES = (("repetition", True), ("surface", True), ("surface", False))
# The seeds of the re-run (group "recheck") besides the default seed.
RECHECK_SEEDS = tuple(range(1, 11))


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
    spec = Spec("repetition", 3, d=2, rotated=True, noise="biased", p=0.01)
    seeds = (Settings.seed,) + (RECHECK_SEEDS[:1] if quick else RECHECK_SEEDS)
    for seed in seeds:
        out.append(Job("sdim", spec, ["stats_frame", "stats_dem"],
                       {"shots": shots if quick else 4_000_000, "chunk": 1 << 15, "seed": seed}, group="recheck"))
    return out


def analyse(records, quick):
    by = {}
    for r in records:
        if r.get("status") == "ok" and r["step"] in ("stats_frame", "stats_dem"):
            group = r.get("group") or "stats"
            by.setdefault((group, r["key"], r.get("seed")), {})[r["step"]] = r["extra"]["stats"]
    out = {"stats": [], "recheck": []}
    for (group, key, seed), s in by.items():
        if len(s) == 2:
            c = compare_stats(s["stats_frame"], s["stats_dem"])
            out.setdefault(group, []).append({"key": key, "seed": seed, **c})
    return out


def _row(c, first: str) -> list:
    return [first, c["verdict"], f"{c['tests']:,}", f"{c['max_abs_z']:.2f}", f"{c['threshold']:.2f}",
            f"{c['mean_z2']:.2f}", f"{c['shots'][0]:,}", f"{c['median_rate']:.4f}", f"{c['resolution']:.1e}",
            detectable_cell(c)]


HEAD = ["verdict", "tests", "max abs z", "threshold", "mean z^2", "shots each", "median rate", "resolution",
        "detectable"]


def report(data, out_dir) -> str:
    a = data["analysis"]
    rows = [_row(c, c["key"]) for c in a.get("stats", [])]
    failed = [r for r in data["records"] if r.get("status") != "ok"]
    text = (f"Two-proportion z-tests of the circuit sampler (frame) against the DEM sampler, of {STATS_TESTS}. "
            f"{STATS_COLUMNS}.\n\n")
    text += markdown_table(["circuit"] + HEAD, rows)
    recheck = a.get("recheck", [])
    if recheck:
        agree = sum(c["verdict"] == "agree" for c in recheck)
        text += (f"\n\nThe closest comparison of the first full run, {recheck[0]['key']}, run again with the "
                 f"default seed and {len(recheck) - 1} other seed(s) at {recheck[0]['shots'][0]:,} shots each "
                 f"(the seed is the base seed of both samplers): {agree} of {len(recheck)} agree.\n\n")
        text += markdown_table(["seed"] + HEAD, [_row(c, str(c["seed"])) for c in recheck])
    if failed:
        text += "\n\nCells that did not run:\n\n" + "\n".join(
            f"- {r['key']} {r['step']}: {r['status']} {r.get('reason', '')}" for r in failed)
    return text
