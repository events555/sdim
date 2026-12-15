"""Matched packed sampling and noiseless Stim tableau timings, separate from run.py's suites.

Run from the checkout under the same lock, CPU affinity and environments as the full run:
    python benchmarks/compare/supplement.py
"""

import json
import sys
from types import SimpleNamespace

from harness import Settings, summarize
from run import HERE, Job, load_suites, run_job


def measure(tool, spec, step, shots=None, **options):
    settings = {"options": {"sampler_settings": options}}
    if shots is not None:
        settings.update(min_batch=shots, max_shots=shots)
    job = Job(tool, spec, [step], settings)
    _, records = run_job(job, Settings(timeout=600), SimpleNamespace(python={}), sys.stderr)
    record, = records
    if record["status"] != "ok":
        raise RuntimeError((tool, spec.key(), record))
    if shots is not None and (record["shots"] != shots or record["extra"]["output"] != "bit-packed uint8"):
        raise ValueError((tool, spec.key(), record))
    if step == "tableau_run":
        extra = record["extra"]
        if extra["nonzero_detectors"] or extra["nonzero_observables"]:
            raise ValueError((tool, spec.key(), extra))
    return {k: record[k] for k in ("first", "median", "min", "max")}, record


def compare(other, spec):
    row = {"other": other, "key": spec.key(), "spec": spec.to_dict()}
    for step in ("frame_sample", "dem_sample"):
        reference, record = measure(other, spec, step)
        shots = record["shots"]
        packed, _ = measure("sdim", spec, step, shots, bit_packed=True)
        row[step] = {"shots": shots, "other": reference, "packed": packed}
        if step == "frame_sample":
            via_dem, _ = measure("sdim", spec, step, shots, bit_packed=True, frame_method="dem")
            row[step]["via_dem"] = via_dem
    if other == "stim":
        reference, _ = measure(other, spec, "tableau_run")
        default, record = measure("sdim", spec, "tableau_run")
        extra = record["extra"]
        if not extra["array_matches"] or len(extra["array_values_s"]) != record["repeats"]:
            raise ValueError((spec.key(), extra))
        array = dict(summarize(extra["array_values_s"]), first=extra["array_first_s"])
        row["tableau_run"] = {"other": reference, "default": default, "array": array}
    return row


if __name__ == "__main__":
    rows = []
    for suite in load_suites(["stim", "xtim"]):
        other = suite.__name__.removeprefix("suite_")
        for job in suite.jobs(False):
            if job.group == "speed" and job.tool == other:
                rows.append(compare(other, job.spec))
    (HERE / "results" / "supplement.json").write_text("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")
