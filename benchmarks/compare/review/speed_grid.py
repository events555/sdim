"""
The xtim speed grid at two noise strengths, with every xtim build and sdim's packed samplers.

    taskset -c 3 python benchmarks/compare/review/speed_grid.py OUT.jsonl \
        --xtim clang=/root/venv-xtim-clang/bin/python --xtim gcc=/root/venv-xtim-gcc/bin/python

For each circuit of suite_xtim's speed sweep (38 circuits) and each p of --p, the jobs run one
after the other in this order: the first xtim build, sdim's six steps, the next xtim build, sdim's
packed frame and DEM samplers, the remaining xtim builds. Every job is a fresh adapter process
under run.py's rules (harness.Settings defaults, one thread). The packed sdim samplers use the
batch that the first xtim build's growth rule chose for the same step, as supplement.py does.
Each job's records are appended to OUT as one JSON line, so an interrupted run resumes where it
stopped (jobs already in OUT are skipped). `--sizes` replaces the code distances of the sweep,
for the larger circuits past the published grid, and `--q` runs sdim alone at other prime
dimensions (xtim and the bit-packed samplers serve q = 2 only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from circuits import Spec  # noqa: E402
from harness import Settings  # noqa: E402
from run import Job, run_job  # noqa: E402
import suite_xtim  # noqa: E402

STEPS = suite_xtim.SPEED_STEPS
PACKED_STEPS = ("frame_sample", "dem_sample")


def specs(ps, families, sizes, qs=(2,)):
    for q in qs:
        for p in ps:
            for noise in suite_xtim.NOISES:
                for (family, rotated), default_sizes in suite_xtim.SPEED_L.items():
                    name = "repetition" if family == "repetition" else ("rotated" if rotated else "unrotated")
                    if families and name not in families:
                        continue
                    for L in (sizes.get(name, default_sizes) if sizes else default_sizes):
                        yield Spec(family, L, d=q, rotated=rotated, noise=noise, p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--xtim", action="append", default=[], help="NAME=PYTHON of an xtim build, first one sets batches")
    ap.add_argument("--p", type=float, nargs="+", default=[0.001, 0.01])
    ap.add_argument("--families", nargs="*", default=[], help="repetition, rotated, unrotated")
    ap.add_argument("--sizes", default="", help='e.g. "rotated=21,23,25;repetition=121,161"')
    ap.add_argument("--steps", nargs="*", default=STEPS)
    ap.add_argument("--no-packed", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--memory-mb", type=int, default=2048,
                    help="resident memory per adapter process, as in run.py")
    ap.add_argument("--label", default="", help="written into every line")
    ap.add_argument("--q", type=int, nargs="+", default=[2],
                    help="qudit dimensions; xtim and the packed samplers run at q = 2 only")
    args = ap.parse_args()
    builds = [tuple(x.split("=", 1)) for x in args.xtim]
    sizes = {}
    for part in filter(None, args.sizes.split(";")):
        name, values = part.split("=")
        sizes[name] = tuple(int(v) for v in values.split(","))
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done.add((row["key"], row["job"]))
    base = Settings(timeout=args.timeout, memory_mb=args.memory_mb)
    log = sys.stderr

    def run(spec, job_name, tool, steps, settings, python):
        if (spec.key(), job_name) in done:
            return None
        job = Job(tool, spec, list(steps), settings)
        t0 = time.time()
        hello, records = run_job(job, base, SimpleNamespace(python=python), log)
        row = {"label": args.label, "key": spec.key(), "spec": spec.to_dict(), "job": job_name, "tool": tool,
               "hello": hello, "records": records, "started": t0, "seconds": time.time() - t0}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {spec.key()} {job_name} {row['seconds']:.0f}s", flush=True)
        return row

    def batches(spec):
        """The batches the first xtim build chose, from OUT."""
        name = f"xtim-{builds[0][0]}"
        for line in out.read_text().splitlines():
            row = json.loads(line)
            if row["key"] == spec.key() and row["job"] == name:
                return {r["step"]: r.get("shots") for r in row["records"] if r["status"] == "ok"}
        return {}

    for spec in specs(args.p, args.families, sizes, args.q):
        qubits = spec.d == 2
        order = []
        if builds and qubits:
            order.append(builds[0])
        order.append(("sdim", None))
        if len(builds) > 1 and qubits:
            order.append(builds[1])
        if not args.no_packed and qubits:
            order.append(("sdim-packed", None))
        if qubits:
            order.extend(builds[2:])
        for name, python in order:
            if name == "sdim":
                run(spec, "sdim", "sdim", args.steps, {}, {})
            elif name == "sdim-packed":
                shots = batches(spec)
                for step in PACKED_STEPS:
                    if step not in args.steps:
                        continue
                    settings = {"options": {"sampler_settings": {"bit_packed": True}}}
                    if shots.get(step):
                        settings.update(min_batch=shots[step], max_shots=shots[step])
                    run(spec, f"sdim-packed-{step}", "sdim", [step], settings, {})
            else:
                run(spec, f"xtim-{name}", "xtim", args.steps, {}, {"xtim": python})


if __name__ == "__main__":
    main()
