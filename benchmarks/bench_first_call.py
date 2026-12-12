"""
Import time and the first call of every comparison step, each run in a fresh process.

Each run starts a new interpreter of the tool's own Python and runs one speed job of a comparison
suite (compare/suite_*.py) through the tool's adapter (compare/adapters), as the comparison's
runner does: it imports the tool, calls the adapter's `versions()`, builds the circuit and runs the
job's steps in order. Every step is called with one timed call after its first one, so a run takes
seconds, and the first call of each step is timed exactly as the comparison's first-call cells
time it (`harness.time_call` and `harness.time_per_shot`, 16 shots for a sampler).

Each run reports:

    import      `import <tool>` at the start of the fresh process
    <step>      the step's first call, the cell of the comparison's first-call tables
    to end      from the start of the process (before the import) to the end of the last step

The comparison's runner starts one fresh process per tool and circuit, imports the tool and its
decoder library in `versions()` before the first step, and does not set NUMBA_CACHE_DIR, so its
first-call cells hold neither the import nor `versions()`, and a numba tool (sdim, QuickQudits)
loads its kernels from the cache that earlier jobs filled. That is the `warm` mode here:

    warm    NUMBA_CACHE_DIR is a directory that one untimed run of the same job filled
    cold    NUMBA_CACHE_DIR is a new empty directory for every run, as after installing the tool
            or changing its source (every kernel compiles)
    precompiled  (sdim only) NUMBA_CACHE_DIR is a directory that `python -m sdim.precompile`
            filled once, as after installing sdim and running it; a kernel it missed compiles

stim and xtim have no JIT, so their runs have no cache mode ("none").

The other tools run under the Python of `--python TOOL=PATH` or COMPARE_PYTHON_<TOOL>, as in
compare/run.py. `--sdim-root` names the checkout whose sdim and shepherd the sdim runs import, so
two commits can be measured on one machine in one session.

Usage:
    python benchmarks/bench_first_call.py [--suites stim xtim quickqudits] [--filter rotated-L3 ...]
        [--runs 5] [--modes warm cold] [--tools sdim stim] [--sdim-root PATH] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMPARE = os.path.join(HERE, "compare")
SUITES = ("stim", "xtim", "quickqudits")
NUMBA_TOOLS = ("sdim", "quickqudits")
# The module each tool's process imports first (what `import` times).
TOOL_MODULE = {"sdim": "sdim", "stim": "stim", "xtim": "xtim", "quickqudits": "quickqudits"}
# One timed call after the first: enough to run each step as the adapter does, and fast.
FIRST_CALL_SETTINGS = {"repeats": 1, "warmups": 0, "target": 0.0, "min_batch": 16, "max_shots": 1024}


def _child() -> None:
    start = time.perf_counter()
    job = json.loads(sys.stdin.read())
    tool = job["tool"]
    __import__(TOOL_MODULE[tool])
    imported = time.perf_counter()
    sys.path.insert(0, COMPARE)
    sys.path.insert(0, os.path.join(COMPARE, "adapters"))
    from circuits import Spec
    from harness import Context, NotSupported, Refused, Settings
    adapter = __import__(f"{tool}_adapter")
    adapter.versions()
    versions = time.perf_counter()
    settings = Settings.from_dict(job["settings"])
    ctx = Context(Spec.from_dict(job["spec"]), settings)
    steps = {}
    for name in job["steps"]:
        step = adapter.STEPS.get(name)
        if step is None:
            steps[name] = {"status": "not supported"}
            continue
        try:
            result = step.run(ctx) or {}
            steps[name] = {"status": "ok", "first": result["first"]}
        except (NotSupported, Refused) as error:
            steps[name] = {"status": type(error).__name__, "reason": str(error)[:200]}
        steps[name]["since_start"] = time.perf_counter() - start
    module = sys.modules[TOOL_MODULE[tool]]
    print(json.dumps({"import": imported - start, "versions": versions - imported,
                      "to_end": time.perf_counter() - start, "steps": steps,
                      "module_file": getattr(module, "__file__", None)}))


def _jobs(suites, filters, tools) -> list[dict]:
    """The speed jobs of the suites, as dicts, without stim's unpacked steps (which run last)."""
    import importlib
    out = []
    for suite in suites:
        module = importlib.import_module(f"suite_{suite}")
        for job in module.jobs(False):
            if not job.group.startswith("speed") or job.tool not in tools:
                continue
            key = job.spec.key()
            if filters and not any(f in key for f in filters):
                continue
            steps = [s for s in job.steps if not s.endswith("_unpacked")]
            out.append({"suite": suite, "tool": job.tool, "key": key, "group": job.group,
                        "spec": job.spec.to_dict(), "steps": steps,
                        "settings": {**job.settings, **FIRST_CALL_SETTINGS}})
    return out


def _python(tool: str, overrides: dict) -> str | None:
    if tool in overrides:
        return overrides[tool]
    if tool == "sdim":
        return sys.executable
    return os.environ.get(f"COMPARE_PYTHON_{tool.upper()}")


def _env(tool: str, sdim_root: str, cache_dir: str | None) -> dict:
    from harness import THREAD_ENV
    env = dict(os.environ)
    paths = [COMPARE]
    if tool == "sdim":
        paths += [sdim_root, os.path.join(sdim_root, "shepherd", "src")]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    for name in THREAD_ENV:
        env[name] = "1"
    env["PYTHONHASHSEED"] = "0"
    env.pop("NUMBA_CACHE_DIR", None)
    if cache_dir is not None:
        env["NUMBA_CACHE_DIR"] = cache_dir
    return env


def _run(job: dict, python: str, sdim_root: str, cache_dir: str | None) -> dict:
    payload = json.dumps({k: job[k] for k in ("tool", "spec", "steps", "settings")})
    t = time.perf_counter()
    out = subprocess.run([python, os.path.abspath(__file__), "--child"], input=payload, capture_output=True,
                         text=True, env=_env(job["tool"], sdim_root, cache_dir), cwd=ROOT)
    wall = time.perf_counter() - t
    if out.returncode != 0:
        raise RuntimeError(f"{job['tool']} {job['key']}: {out.stderr[-2000:]}")
    data = json.loads(out.stdout.strip().splitlines()[-1])
    data["process"] = wall
    return data


def _precompiled_cache(scratch: str, python: str, sdim_root: str) -> str:
    """A numba cache that `python -m sdim.precompile` filled, made on first use."""
    path = os.path.join(scratch, "precompiled")
    if not os.path.isdir(path):
        # `python -m` puts the working directory first on the path: sdim_root, the measured checkout.
        out = subprocess.run([python, "-m", "sdim.precompile"], capture_output=True, text=True,
                             env=_env("sdim", sdim_root, path), cwd=sdim_root)
        if out.returncode != 0:
            raise RuntimeError(f"python -m sdim.precompile failed: {out.stderr[-2000:]}")
    return path


def _fmt(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds * 1e6:.3g} us"


def _cell(values: list) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return _fmt(values[0])
    return f"{_fmt(statistics.median(values))} ({_fmt(min(values))} - {_fmt(max(values))})"


def _step_values(runs: list, step: str) -> list:
    return [r["steps"][step]["first"] for r in runs if r["steps"].get(step, {}).get("status") == "ok"]


def table(results: list) -> str:
    """One markdown table per suite: median (min - max) of every run of a job and cache mode."""
    lines = []
    for suite in dict.fromkeys(r["suite"] for r in results):
        rows = [r for r in results if r["suite"] == suite]
        steps = list(dict.fromkeys(s for r in rows for s in r["steps"]))
        head = ["circuit", "tool", "cache", "import"] + steps + ["to end"]
        lines += [f"### {suite} suite", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in rows:
            cells = [r["key"], r["tool"], r["mode"], _cell([x["import"] for x in r["runs"]])]
            for s in steps:
                status = {x["steps"].get(s, {}).get("status") for x in r["runs"]}
                cells.append(_cell(_step_values(r["runs"], s)) if "ok" in status else "/".join(sorted(map(str, status))))
            cells.append(_cell([x["to_end"] for x in r["runs"]]))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child()
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    parser.add_argument("--filter", nargs="+", default=[], help="keep circuits whose key contains one of these")
    parser.add_argument("--tools", nargs="+", default=["sdim", "stim", "xtim", "quickqudits"])
    parser.add_argument("--runs", type=int, default=5, help="fresh processes per job and cache mode")
    parser.add_argument("--modes", nargs="+", default=["warm", "cold"], choices=["warm", "cold", "precompiled"],
                        help="numba cache modes of sdim and QuickQudits (precompiled: sdim only)")
    parser.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    parser.add_argument("--sdim-root", default=ROOT, help="checkout whose sdim and shepherd the sdim runs import")
    parser.add_argument("--json", default=None, help="write every run to this file")
    args = parser.parse_args(argv)
    sys.path.insert(0, COMPARE)
    overrides = dict(item.split("=", 1) for item in args.python)
    sdim_root = os.path.abspath(args.sdim_root)
    results = []
    scratch = tempfile.mkdtemp(prefix="sdim-first-call-")
    try:
        for job in _jobs(args.suites, args.filter, args.tools):
            python = _python(job["tool"], overrides)
            if python is None or not os.path.exists(python):
                print(f"skip {job['tool']} {job['key']}: no Python (--python {job['tool']}=PATH)", file=sys.stderr)
                continue
            modes = args.modes if job["tool"] in NUMBA_TOOLS else ["none"]
            if job["tool"] != "sdim":
                modes = [m for m in modes if m != "precompiled"]
            for mode in modes:
                runs = []
                warm_cache = os.path.join(scratch, "warm")
                if mode == "warm":
                    shutil.rmtree(warm_cache, ignore_errors=True)
                    _run(job, python, sdim_root, warm_cache)
                for k in range(args.runs):
                    cache = None
                    if mode == "warm":
                        cache = warm_cache
                    elif mode == "precompiled":
                        cache = _precompiled_cache(scratch, python, sdim_root)
                    elif mode == "cold":
                        cache = os.path.join(scratch, f"cold-{k}")
                        shutil.rmtree(cache, ignore_errors=True)
                    runs.append(_run(job, python, sdim_root, cache))
                    if mode == "cold":
                        shutil.rmtree(cache, ignore_errors=True)
                results.append({**{k: job[k] for k in ("suite", "tool", "key", "group", "steps")},
                                "mode": mode, "runs": runs})
                print(f"{job['tool']:12s} {job['key']:50s} {mode:5s} import {_cell([x['import'] for x in runs])}"
                      f"  to end {_cell([x['to_end'] for x in runs])}", file=sys.stderr, flush=True)
                if args.json:
                    with open(args.json, "w") as f:
                        json.dump({"sdim_root": sdim_root, "runs": args.runs, "results": results}, f, indent=1)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"First calls, median (min - max) of {args.runs} fresh processes per row, 1 thread per tool, "
          f"sdim from {sdim_root}\n")
    print(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
