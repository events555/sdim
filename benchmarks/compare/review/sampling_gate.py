"""Check complete warm sampling grids, not just the cells that happened to finish."""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review.speed_grid import PACKED_STEPS, STEPS, specs  # noqa: E402
from run import load_summary  # noqa: E402
from suite_stim import STATS_PAIRS  # noqa: E402

RATES = (0.001, 0.01)
Q_SIZES = {"rotated": (5, 9), "unrotated": (5,), "repetition": (9, 27)}
Q_DIMS = (2, 3, 5, 7, 65537, 1000003, 2147483629)
LARGE_SIZES = {"rotated": (21, 23, 25), "repetition": (121, 161)}
PER_SHOT = (*PACKED_STEPS, "measure_sample", "decode")
FRESH = ("dem", "frame_compile", "dem_compile", "decoder_compile")
CHECKS = {
    "sdim": {"stats": 54, "recheck": 11},
    "stim": {"stats": 18, "dem": 18, "ler": 6},
    "xtim": {"stats": 48, "lines": 12, "decomposition": 12},
    "quickqudits": {"stats": 78, "determinism": 104, "translation": 49},
}


def read_grid(path, revision):
    """A single run per input. Do not silently splice partial reruns from other builds."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(f"expected a full git SHA, got {revision!r}")
    jobs = {}
    machines = set()
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        for line in stream:
            row = json.loads(line)
            key = row["key"], row["job"]
            if key in jobs:
                raise ValueError(f"{path}: duplicate job {key}")
            hello = row["hello"]
            if not hello or hello["threads"] != 1 or hello["tool"] != row["tool"]:
                raise ValueError(f"{path}: missing or incompatible adapter header for {key}")
            machine = hello["machine"]
            machines.add((machine["cpu"], machine["platform"], machine["python"]))
            if row["tool"] == "sdim":
                sha = hello["versions"]["sdim_commit"]
                if not sha or len(sha) < 7 or not revision.startswith(sha):
                    raise ValueError(f"{path}: expected {revision}, got {sha!r} for {key}")
            elif row["tool"] == "xtim":
                versions = hello["versions"]
                if versions["xtim"] != "4.4.0" or versions["engine"] != "xtim-engine-19":
                    raise ValueError(f"{path}: wrong xtim version for {key}")
            jobs[key] = row
    if len(machines) != 1:
        raise ValueError(f"{path}: expected one machine and Python version, got {machines}")
    return jobs, machines.pop()


def check_timing(rec, key, tool, step):
    per_shot = step in PER_SHOT
    if (rec["status"] != "ok" or rec["unit"] != ("s/shot" if per_shot else "s")
            or (per_shot and (type(rec["shots"]) is not int or rec["shots"] <= 0))
            or not math.isfinite(rec["median"]) or rec["median"] <= 0):
        raise ValueError(f"{key} {step}: invalid {tool} timing")
    if tool == "sdim" and step in FRESH and rec.get("extra", {}).get("fresh_object") is not True:
        raise ValueError(f"{key} {step}: expected a fresh sdim input")


def measurement(jobs, spec, job, step):
    key = spec.key(), job
    row = jobs.get(key)
    tool = "xtim" if job.startswith("xtim-") else "sdim"
    if not row or row["tool"] != tool or row["spec"] != spec.to_dict():
        raise ValueError(f"{key}: missing job or wrong tool/circuit")
    records = [r for r in row["records"] if r["step"] == step]
    if len(records) != 1 or records[0]["status"] != "ok":
        raise ValueError(f"{key}: missing, failed or repeated {step}")
    rec = records[0]
    check_timing(rec, key, tool, step)
    values = rec["values"]
    if (len(values) != rec["repeats"] or len(values) < 5
            or not all(math.isfinite(v) and v > 0 for v in values)
            or statistics.median(values) != rec["median"]):
        raise ValueError(f"{key}: invalid {step} timing")
    if step not in PER_SHOT:
        return rec
    extra = rec.get("extra", {})
    packed = extra.get("output", "").startswith("bit-packed")
    if packed != (job != "sdim"):
        raise ValueError(f"{key}: wrong output format for {step}")
    expected = "compile_sampler()" if step == "dem_sample" else "frame simulator"
    if tool == "sdim" and extra.get("sampler", expected) != expected:
        raise ValueError(f"{key}: wrong sampler for {step}")
    return rec


def qubit_losses(jobs, circuits, builds, *, all_steps=False):
    for spec in circuits:
        for step in STEPS if all_steps else PACKED_STEPS:
            refs = [measurement(jobs, spec, "xtim-" + build, step) for build in builds]
            fastest = min(r["median"] for r in refs)
            variants = ("sdim", "sdim-packed-" + step) if step in PACKED_STEPS else ("sdim",)
            for job in variants:
                rec = measurement(jobs, spec, job, step)
                if job != "sdim" and rec["shots"] != refs[0]["shots"]:
                    raise ValueError(f"{spec.key()} {job}: packed batch differs from first xtim build")
                if rec["median"] >= fastest:
                    yield f"{spec.key()} {job} {step}: {rec['median'] / fastest:.4f}x xtim time"


def qudit_regressions(before, after, circuits):
    for spec in circuits:
        for step in (*PACKED_STEPS, "measure_sample"):
            old = measurement(before, spec, "sdim", step)
            new = measurement(after, spec, "sdim", step)
            if new["median"] > 1.05 * old["median"]:
                yield f"{spec.key()} {step}: {new['median'] / old['median']:.4f}x baseline time"


def check_correctness(suite, analysis):
    for group, count in CHECKS[suite].items():
        rows = analysis[group]
        keys = {(r["key"], r.get("pair"), r.get("tool"), r.get("step"), r.get("seed")) for r in rows}
        if len(rows) != count or len(keys) != count:
            raise ValueError(f"{suite} {group}: expected {count} distinct checks, got {len(keys)}")
        for row in rows:
            if group == "determinism":
                ok = row["nonzero"] == 0
            elif group == "translation":
                ok = row["translation"] == "checked op by op"
            elif suite == "stim" and group == "stats":
                ok = all(row[name]["verdict"] == "agree" for name, _, _ in STATS_PAIRS)
            elif group in ("lines", "decomposition"):
                ok = row["verdict"] == "equal"
            else:
                ok = row["verdict"] == "agree"
            if not ok:
                raise ValueError(f"{suite} {group}: failed check at {row['key']}")


def competitor_losses(suite, records, *, all_steps=False):
    """Compare the default APIs, using the faster of both Stim sampler output forms."""
    import suite_quickqudits
    import suite_stim

    stim = suite == "stim"
    module = suite_stim if stim else suite_quickqudits
    steps = PACKED_STEPS if stim else ("frame_sample", "measure_sample")
    if all_steps:
        steps = tuple(module.SPEED_STEPS) if stim else (*steps, "build", "tableau_run", "frame_compile")
    selected = [r for r in records if r["step"] in steps or (stim and r["step"] in suite_stim.UNPACKED.values())]
    cells = {(r["group"], r["key"], r["tool"], r["step"]): r for r in selected}
    if len(cells) != len(selected):
        raise ValueError(f"{suite}: repeated timing records")
    for job in module.jobs(False):
        if job.tool != suite or job.group not in ("speed", "speed-L", "speed-q", "speed-q-noiseless"):
            continue
        key = job.spec.key()
        for step in job.steps:
            if step not in steps:
                continue
            ours = cells[job.group, key, "sdim", step]
            other = cells[job.group, key, suite, step]
            excluded = (not stim and job.group == "speed-q" and job.spec.d >= 65537
                        and step != "tableau_run"
                        and other["status"] == "memory" and "not attempted" in other["reason"])
            refs = [] if excluded else [other]
            if stim and step in suite_stim.UNPACKED:
                refs.append(cells[job.group, key, suite, suite_stim.UNPACKED[step]])
            for rec in [ours, *refs]:
                check_timing(rec, key, rec["tool"], step)
            if excluded:
                print(f"{key} {step}: QuickQudits memory pre-check, excluded")
                continue
            fastest = min(r["median"] for r in refs)
            if ours["median"] >= fastest:
                yield f"{key} {step}: {ours['median'] / fastest:.4f}x {suite} time"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-steps", action="store_true",
                        help="also require wins on comparable build, setup, tableau and decode steps")
    parser.add_argument("revision", help="full candidate git SHA")
    parser.add_argument("grid", type=Path, help="candidate speed_grid.py output at q = 2")
    parser.add_argument("large", type=Path, help="candidate extended distance grid at q = 2")
    parser.add_argument("qudits", type=Path, help="candidate high-q grid")
    parser.add_argument("baseline_revision", help="full baseline git SHA")
    parser.add_argument("baseline", type=Path, help="baseline high-q grid on the same machine")
    parser.add_argument("results", type=Path, help="directory with the four full run.py summaries")
    args = parser.parse_args()
    try:
        if args.revision == args.baseline_revision:
            raise ValueError("the high-q baseline must be a different revision")
        jobs, machine = read_grid(args.grid, args.revision)
        large, large_machine = read_grid(args.large, args.revision)
        after, candidate_machine = read_grid(args.qudits, args.revision)
        before, baseline_machine = read_grid(args.baseline, args.baseline_revision)
        if not machine == large_machine == candidate_machine == baseline_machine:
            raise ValueError("run all grids on the same machine and Python version")
        builds = ("clang", "gcc", "lto")
        losses = list(qubit_losses(jobs, specs(RATES, [], {}), builds, all_steps=args.all_steps))
        losses.extend(qubit_losses(large, specs(RATES, list(LARGE_SIZES), LARGE_SIZES), builds,
                                   all_steps=args.all_steps))
        regressions = list(qudit_regressions(before, after, specs(RATES, [], Q_SIZES, Q_DIMS)))
        for suite in CHECKS:
            data = load_summary(args.results / f"{suite}.json")
            if (data["suite"] != suite or data["quick"] or data["provisional"] or data["threads"] != 1
                    or data["sdim_dirty"] or data["sdim_commit"] != args.revision):
                raise ValueError(f"{suite}: need a full, clean, single-thread, idle run at {args.revision}")
            check_correctness(suite, data["analysis"])
            if suite in ("stim", "quickqudits"):
                losses.extend(competitor_losses(suite, data["records"], all_steps=args.all_steps))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(f"incomplete or invalid sampling evidence: {error}")
    for problem in losses + regressions:
        print(problem)
    label = "Warm workload" if args.all_steps else "Warm sampling"
    print(f"{label}: {len(losses)} ties or losses to competitors, "
          f"{len(regressions)} qudit regressions above 5%.")
    return int(bool(losses or regressions))


if __name__ == "__main__":
    sys.exit(main())
