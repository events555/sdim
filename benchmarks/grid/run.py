"""
Times the grid and appends one JSON line per cell to a results file.

    python benchmarks/grid/run.py --set quick --out quick.jsonl
    python benchmarks/grid/run.py --set section1 --out s1.jsonl
    python benchmarks/grid/run.py --set full --mode first --out first.jsonl

Each tool runs in its own Python, given by its environment variable or by --python TOOL=PATH; a
tool without one gets "unavailable" records. For every circuit and every run order one process
per tool runs that tool's cells (mode "warm"), in the order sdim first, then the others, and in
the second order the reverse. Mode "first" starts a new process for every call, so each time is
the first one of its process.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "compare"))

from cells import CIRCUITS, GROWN, OUTPUTS, SETS, cells, circuits_of  # noqa: E402
from worker import load_tool  # noqa: E402

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")
PROTOCOL = 1


def tools() -> dict:
    """The tool modules in tools/, the reference one first, then by name."""
    found = [(path, load_tool(path)) for path in sorted((HERE / "tools").glob("*.py"))]
    found.sort(key=lambda item: (not item[1].REFERENCE, item[1].NAME))
    return {module.NAME: (path, module) for path, module in found}


def python_of(module, given: dict) -> str | None:
    if module.NAME in given:
        return given[module.NAME]
    for name in module.PYTHON_ENV:
        if os.environ.get(name):
            return os.environ[name]
    return sys.executable if module.REFERENCE else None


def run_order(names, order: int) -> list:
    """Order 0 is as given (the reference tool first), order 1 the reverse."""
    return list(names) if order % 2 == 0 else list(names)[::-1]


def machine() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {"cpu": cpu, "cores": os.cpu_count(), "platform": platform.platform(), "load": load}


def run_worker(python: str, tool_path: Path, job: dict, timeout: float):
    """
    The records of one worker, one per cell of the job, and its hello. A cell that runs past
    `timeout` seconds gets "timeout", a process that dies gets "crashed", and the cells after
    either one run in a new process.
    """
    env = dict(os.environ)
    for name in THREAD_ENV:
        env[name] = str(job["threads"])
    env.pop("PYTHONPATH", None)
    todo = [tuple(c) for c in job["cells"]]
    hello, records = None, []
    while todo:
        proc = subprocess.Popen([python, str(HERE / "worker.py"), str(tool_path)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        lines, errors = queue.Queue(), []
        reader = threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout] + [lines.put(None)],
                                  daemon=True)
        drain = threading.Thread(target=lambda: errors.extend(proc.stderr), daemon=True)
        reader.start()
        drain.start()
        proc.stdin.write(json.dumps({**job, "cells": todo}))
        proc.stdin.close()
        failed = None
        while True:
            try:
                line = lines.get(timeout=timeout)
            except queue.Empty:
                proc.kill()
                failed = ("timeout", f"no result within {timeout:g} s")
                break
            if line is None:
                break
            event = json.loads(line)
            if event["event"] == "hello":
                hello = hello or event
            elif event["event"] == "result":
                records.append(event)
                todo.pop(0)
            elif event["event"] == "done":
                break
        proc.wait()
        drain.join(timeout=5)
        if todo:
            status, reason = failed or ("crashed", f"exit {proc.returncode}: " + "".join(errors[-3:])[-400:])
            step, batch, output = todo.pop(0)
            records.append({"event": "result", "step": step, "batch": batch, "output": output,
                            "status": status, "reason": reason})
    return records, hello


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", dest="set_name", choices=SETS, default="quick")
    ap.add_argument("--circuits", help="names from cells.py, comma separated, instead of --set")
    ap.add_argument("--steps", help="comma separated")
    ap.add_argument("--batches", help=f"comma separated shot counts, or '{GROWN}'")
    ap.add_argument("--outputs", default=",".join(OUTPUTS))
    ap.add_argument("--tools", help="comma separated; the default is every file in tools/")
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH")
    ap.add_argument("--mode", choices=("warm", "first"), default="warm")
    ap.add_argument("--orders", type=int, default=2, choices=(1, 2))
    ap.add_argument("--repeats", type=int, default=5, help="timed samples, or processes in mode first")
    ap.add_argument("--threads", default="1", help="comma separated thread counts")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-gb", type=float, default=2.0, help="largest output of a call")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds for a cell, set-up included")
    ap.add_argument("--sdim-repo", default=str(HERE.parents[1]), help="the sdim checkout to time")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    names = args.circuits.split(",") if args.circuits else circuits_of(args.set_name)
    unknown = [n for n in names if n not in CIRCUITS]
    if unknown:
        raise SystemExit(f"unknown circuits {unknown}")
    batches = None
    if args.batches:
        batches = [b if b == GROWN else int(b) for b in args.batches.split(",")]
    found = tools()
    chosen = args.tools.split(",") if args.tools else list(found)
    chosen = [n for n in found if n in chosen]
    given = dict(item.split("=", 1) for item in args.python)
    repo = str(Path(args.sdim_repo).resolve())
    hellos: dict = {}

    out = open(args.out, "a")

    def write(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    write({"event": "header", "protocol": PROTOCOL, "machine": machine(), "mode": args.mode,
           "argv": sys.argv[1:], "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    def store(tool, circuit, order, threads, records, hello):
        if hello and tool not in hellos:
            hellos[tool] = hello
            write({"event": "versions", "tool": tool, "python": hello.get("python"),
                   "versions": hello.get("versions")})
        for r in records:
            r.pop("event", None)
            write({"event": "cell", "tool": tool, "circuit": circuit, "order": order, "threads": threads,
                   "mode": args.mode, **r})

    for threads in (int(t) for t in args.threads.split(",")):
        for circuit in names:
            todo = cells([circuit], steps=args.steps.split(",") if args.steps else None, batches=batches,
                         outputs=args.outputs.split(","))
            todo = [(step, batch, output) for _, step, batch, output in todo]
            job = {"spec": CIRCUITS[circuit]["spec"], "mode": args.mode, "repeats": args.repeats,
                   "seed": args.seed, "threads": threads, "max_gb": args.max_gb, "repo": repo}
            available = [n for n in chosen if python_of(found[n][1], given)]
            for name in chosen:
                if name not in available:
                    store(name, circuit, 0, threads, [
                        {"step": s, "batch": b, "output": o, "status": "unavailable",
                         "reason": f"set {found[name][1].PYTHON_ENV[0]} or --python {name}=PATH"}
                        for s, b, o in todo], None)
            for order in range(args.orders):
                print(f"{circuit} threads={threads} order={order}", file=sys.stderr, flush=True)
                if args.mode == "warm":
                    for name in run_order(available, order):
                        path, module = found[name]
                        records, hello = run_worker(python_of(module, given), path, {**job, "cells": todo},
                                                    args.timeout)
                        store(name, circuit, order, threads, records, hello)
                    continue
                for cell in todo:
                    values = {name: {"values": [], "peaks": [], "added": []} for name in available}
                    last = {}
                    for _ in range(args.repeats):
                        for name in run_order(available, order):
                            if name in last and last[name]["status"] != "ok":
                                continue
                            path, module = found[name]
                            records, hello = run_worker(python_of(module, given), path,
                                                        {**job, "cells": [cell]}, args.timeout)
                            last[name] = records[0]
                            for field, found_so_far in values[name].items():
                                found_so_far += records[0].get(field, [])
                            if hello and name not in hellos:
                                store(name, circuit, order, threads, [], hello)
                    for name, record in last.items():
                        if record["status"] == "ok":
                            record.update({k: v for k, v in values[name].items() if v})
                        store(name, circuit, order, threads, [record], None)
    out.close()


if __name__ == "__main__":
    main()
