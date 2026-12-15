"""First-call latency in a fresh adapter process for each side of every default speed cell.

Run after the full comparison, with the same interpreters, affinity and thread limits:
    python benchmarks/compare/first_process.py > first.jsonl
"""

import json
import sys
from statistics import median
from types import SimpleNamespace

from circuits import Spec
from run import HERE, Job, Settings, load_summary, run_job


def comparable(suite):
    records = load_summary(HERE / "results" / f"{suite}.json")["records"]
    speed = [r for r in records if r["group"].startswith("speed") and r["group"] != "speed_fast_decode"]
    references = {(r["key"], r["step"]): r for r in speed if r["tool"] == suite}
    for row in speed:
        if row["tool"] != "sdim":
            continue
        key, step = row["key"], row["step"]
        other = references[key, step]
        if row["status"] != "ok" or other["status"] != "ok":
            print("not comparable:", suite, key, step, row["status"], other["status"], file=sys.stderr)
            continue
        yield Spec.from_dict(row["spec"]), step


def measure(suite, spec, step):
    # Keep the normal first call (16 shots); minimize only the discarded post-first work.
    settings = Settings(timeout=600, repeats=1, warmups=0, min_batch=16, target=0)
    args = SimpleNamespace(python={})
    values = {"sdim": [], suite: []}
    for _ in range(5):
        for tool in values:
            _, records = run_job(Job(tool, spec, [step]), settings, args, sys.stderr)
            result, = records
            if result["status"] != "ok":
                raise RuntimeError((spec.key(), tool, result))
            values[tool].append(result["first"])
    medians = {tool: median(v) for tool, v in values.items()}
    return dict(suite=suite, key=spec.key(), step=step, first_s=values, medians=medians,
                ratio=medians["sdim"] / medians[suite])


if __name__ == "__main__":
    from contextlib import redirect_stdout

    for suite in ("stim", "xtim", "quickqudits"):
        for spec, step in comparable(suite):
            with redirect_stdout(sys.stderr):
                row = measure(suite, spec, step)
            print(json.dumps(row), flush=True)
