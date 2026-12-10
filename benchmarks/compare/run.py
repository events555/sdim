"""
Runs the comparison of sdim with stim, xtim and QuickQudits, and writes its tables.

    nice -n 10 python benchmarks/compare/run.py            # every suite, full size
    nice -n 10 python benchmarks/compare/run.py --quick    # every suite, small and fast
    python benchmarks/compare/run.py --suites stim --report-only   # tables from saved results

A suite is a module suite_<name>.py in this directory (see suite_sdim.py for the interface). It
lists jobs: a tool, a circuit (circuits.Spec), the steps to run and the settings. The runner runs
each job in a fresh process of the tool's adapter (adapters/<tool>_adapter.py) under the tool's own
Python, one job at a time, with the same thread count for every tool, a timeout per cell and a
memory limit per process. A cell that times out, runs out of memory, crashes, is refused or is not
supported becomes a table entry with that status. Results go to <out>/<suite>.json (everything,
including the tool versions and the machine), <suite>.csv (one row per cell) and <suite>.md
(the tables), and with --update-report into the marked sections of benchmarks/COMPARISON.md.

The Python of each tool: sdim runs under this interpreter, with the checkout and shepherd/src on
PYTHONPATH. The others run under /root/venv-<tool>/bin/python unless --python TOOL=PATH or the
environment variable COMPARE_PYTHON_<TOOL> says otherwise. A tool whose Python is missing gets
"unavailable" cells.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import importlib
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

from circuits import Spec  # noqa: E402
from harness import THREAD_ENV, Settings, machine_info  # noqa: E402

REPORT = REPO / "benchmarks" / "COMPARISON.md"
STARTUP_TIMEOUT = 120.0

TOOLS = {
    "sdim": {"python": sys.executable, "pythonpath": [str(REPO), str(REPO / "shepherd" / "src")]},
    "stim": {"python": "/root/venv-stim/bin/python"},
    "xtim": {"python": "/root/venv-xtim/bin/python"},
    "quickqudits": {"python": "/root/venv-qq/bin/python"},
}

CSV_FIELDS = ["suite", "group", "tool", "key", "family", "code", "L", "rounds", "d", "noise", "p", "bias",
              "fresh_ancillas", "step", "status", "unit", "threads", "first", "median", "min", "max", "shots",
              "wall", "rss_mb", "reason"]


@dataclass
class Job:
    """
    One adapter run: `steps` of `tool` on the circuit `spec`.

    Attributes:
        tool (str): A key of TOOLS.
        spec (Spec): The circuit.
        steps (list[str]): Steps in order (see harness.STEP_INFO).
        settings (dict): Overrides of harness.Settings for this job.
        group (str): A label the suite's tables group by.
    """
    tool: str
    spec: Spec
    steps: list
    settings: dict = field(default_factory=dict)
    group: str = ""


def tool_python(tool: str, overrides: dict) -> str:
    if tool in overrides:
        return overrides[tool]
    env = os.environ.get(f"COMPARE_PYTHON_{tool.upper()}")
    return env or TOOLS[tool]["python"]


def _rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _env(tool: str, threads: int) -> dict:
    env = dict(os.environ)
    paths = [str(HERE)] + TOOLS[tool].get("pythonpath", [])
    if tool == "sdim" and env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    for name in THREAD_ENV:
        env[name] = str(threads)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_job(job: Job, base: Settings, args, log) -> tuple[dict | None, list[dict]]:
    """
    Runs one job, restarting the adapter after a step that times out, runs out of memory or
    crashes. Returns the adapter's hello message and one record per step.
    """
    settings = Settings.from_dict({**base.to_dict(), **job.settings})
    python = tool_python(job.tool, args.python)
    adapter = HERE / "adapters" / f"{job.tool}_adapter.py"
    records: list[dict] = []
    hello = None
    if not Path(python).exists() or not adapter.exists():
        missing = python if not Path(python).exists() else str(adapter)
        for step in job.steps:
            records.append({"step": step, "status": "unavailable", "reason": f"{missing} not found"})
        return hello, records
    remaining = list(job.steps)
    while remaining:
        skip = [r["step"] for r in records if r["status"] != "ok"]
        payload = json.dumps({"spec": job.spec.to_dict(), "steps": remaining, "skip": skip,
                              "settings": settings.to_dict()})
        log.write(f"\n=== {job.tool} {job.spec.key()} {remaining} {datetime.datetime.now().isoformat()}\n")
        log.flush()
        proc = subprocess.Popen([python, str(adapter)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, env=_env(job.tool, settings.threads), cwd=str(REPO), text=True)
        proc.stdin.write(payload)
        proc.stdin.close()
        lines: queue.Queue = queue.Queue()

        def read(stream=proc.stdout, q=lines):
            for line in stream:
                q.put(line)
            q.put(None)

        threading.Thread(target=read, daemon=True).start()
        current, failure = None, None
        # Start-up (interpreter, imports, version lookup) is not part of any cell.
        deadline = time.monotonic() + max(settings.timeout, STARTUP_TIMEOUT)
        while True:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                if time.monotonic() > deadline:
                    failure = ("timeout", f"no result within {settings.timeout:g} s")
                elif _rss_mb(proc.pid) > settings.memory_mb:
                    failure = ("memory", f"resident memory above {settings.memory_mb} MB")
                if failure:
                    proc.kill()
                    break
                continue
            if line is None:
                proc.wait()
                if current is not None or remaining:
                    failure = ("crashed", f"adapter exited with code {proc.returncode}")
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                log.write("protocol: " + line)
                continue
            event = msg.pop("event", None)
            if event == "hello":
                hello = msg
                deadline = time.monotonic() + settings.timeout
            elif event == "start":
                current = msg["step"]
                deadline = time.monotonic() + settings.timeout
            elif event == "result":
                records.append(msg)
                if msg["step"] in remaining:
                    remaining.remove(msg["step"])
                current = None
                deadline = time.monotonic() + settings.timeout
                print(f"  {job.tool:12s} {job.spec.key():45s} {msg['step']:16s} {_brief(msg)}", flush=True)
            elif event == "done":
                break
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if failure is None:
            remaining = []
            continue
        status, reason = failure
        if hello is None and current is None:
            reason += " (the adapter did not start)"
        # The step that was running fails; before the first "start" it is the first remaining one.
        step = current if current is not None else (remaining[0] if remaining else None)
        if step is None:
            break
        rec = {"step": step, "status": status, "reason": reason}
        records.append(rec)
        print(f"  {job.tool:12s} {job.spec.key():45s} {step:16s} {status}", flush=True)
        remaining.remove(step)
    return hello, records


def _brief(rec: dict) -> str:
    if rec.get("status") != "ok":
        return f"{rec.get('status')}: {(rec.get('reason') or '')[:80]}"
    if "median" in rec:
        return f"{rec['median']:.3g} {rec.get('unit', '')} (first {rec.get('first', 0):.3g} s)"
    return "ok"


def load_suites(names: list[str] | None) -> list:
    found = sorted(p.stem[len("suite_"):] for p in HERE.glob("suite_*.py"))
    mods = []
    for name in found:
        if names and name not in names:
            continue
        mods.append(importlib.import_module(f"suite_{name}"))
    if names:
        unknown = set(names) - set(found)
        if unknown:
            raise SystemExit(f"unknown suites {sorted(unknown)}; available: {found}")
    mods.sort(key=lambda m: getattr(m, "ORDER", 50))
    return mods


def _csv_row(suite: str, rec: dict) -> dict:
    spec = rec.get("spec", {})
    row = {k: rec.get(k) for k in CSV_FIELDS}
    row.update(suite=suite, family=spec.get("family"), L=spec.get("L"), d=spec.get("d"),
               rounds=spec.get("rounds") or spec.get("L"), noise=spec.get("noise"), p=spec.get("p"),
               bias=spec.get("bias"), fresh_ancillas=spec.get("fresh_ancillas"),
               code=Spec.from_dict(spec).code if spec else None)
    if row.get("reason"):
        row["reason"] = str(row["reason"]).splitlines()[0][:300]
    return row


def write_outputs(out: Path, name: str, data: dict, markdown: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in data["records"]:
            w.writerow(_csv_row(name, rec))
    (out / f"{name}.md").write_text(markdown)


def header(data: dict) -> str:
    """The method line of a suite's tables: machine, load, threads, settings, versions."""
    m = data.get("machine", {})
    load = data.get("load", {})
    lines = [f"Run {data.get('started', '?')} to {data.get('finished', '?')}"
             f"{' (--quick)' if data.get('quick') else ''}: {m.get('cpu', '?')}, {m.get('cores', '?')} cores, "
             f"{m.get('memory_mb', '?')} MB, Python {m.get('python', '?')}; load average "
             f"{_load(load.get('start'))} at the start and {_load(load.get('end'))} at the end; "
             f"{data.get('threads', 1)} thread(s) per tool; timeout {data.get('timeout', '?')} s per cell."]
    for tool, v in sorted(data.get("versions", {}).items()):
        lines.append(f"- {tool}: " + ", ".join(f"{k} {val}" for k, val in sorted(v.items())))
    return "\n".join(lines)


def _load(x) -> str:
    return "/".join(f"{v:.1f}" for v in x) if x else "?"


def relink(body: str, out: Path, report_dir: Path) -> str:
    """Rewrites markdown links to files in `out` (plots) so that they resolve from `report_dir`."""
    def fix(m):
        target = m.group(2)
        if "/" in target or ":" in target or target.startswith("#") or not (out / target).exists():
            return m.group(0)
        return m.group(1) + Path(os.path.relpath(out / target, report_dir)).as_posix() + ")"
    return re.sub(r"(!?\[[^\]]*\]\()([^)\s]+)\)", fix, body)


def fill_sections(text: str, sections: dict[str, str]) -> tuple[str, bool]:
    """Replaces the text between <!-- BEGIN suite:NAME --> and <!-- END suite:NAME --> markers."""
    changed = False
    for name, body in sections.items():
        begin, end = f"<!-- BEGIN suite:{name} -->", f"<!-- END suite:{name} -->"
        i, j = text.find(begin), text.find(end)
        if i < 0 or j < i:
            continue
        text = text[:i + len(begin)] + "\n" + body.strip() + "\n" + text[j:]
        changed = True
    return text, changed


def update_report(sections: dict[str, str], path: Path = REPORT, out: Path | None = None) -> bool:
    """Writes the suites' tables into the marked sections of the report (see `fill_sections`).

    Links to files in `out` (the results directory, e.g. plots) are rewritten relative to the report."""
    if not path.exists():
        return False
    if out is not None:
        sections = {k: relink(v, Path(out).resolve(), path.parent.resolve()) for k, v in sections.items()}
    text, changed = fill_sections(path.read_text(), sections)
    if changed:
        path.write_text(text)
    return changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="small sizes, few shots: a smoke run of every step")
    ap.add_argument("--suites", help="comma-separated suites (default: all)")
    ap.add_argument("--tools", help="comma-separated tools; jobs of other tools are left out")
    ap.add_argument("--filter", help="only circuits whose key contains this text")
    ap.add_argument("--threads", type=int, default=1, help="threads per tool (default 1)")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per cell (default 300)")
    ap.add_argument("--memory-mb", type=int, default=2048, help="resident memory per adapter (default 2048)")
    ap.add_argument("--repeats", type=int, default=None, help="timed repeats per cell (default 5)")
    ap.add_argument("--python", action="append", default=[], metavar="TOOL=PATH",
                    help="the Python of a tool's environment")
    ap.add_argument("--out", help="output directory (default results/, or results/quick/ with --quick)")
    ap.add_argument("--report-only", action="store_true", help="rewrite the tables from saved results")
    ap.add_argument("--update-report", action="store_true",
                    help="also write the tables into benchmarks/COMPARISON.md (default for full runs)")
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    args = ap.parse_args(argv)
    args.python = dict(item.split("=", 1) for item in args.python)
    out = Path(args.out) if args.out else HERE / "results" / ("quick" if args.quick else "")
    suites = load_suites(args.suites.split(",") if args.suites else None)
    tools = set(args.tools.split(",")) if args.tools else None
    try:
        # Benchmarks run niced on this shared machine; children inherit it.
        os.setpriority(os.PRIO_PROCESS, 0, max(10, os.getpriority(os.PRIO_PROCESS, 0)))
    except (AttributeError, OSError):
        pass
    base = Settings(threads=args.threads, timeout=args.timeout, memory_mb=args.memory_mb)
    if args.repeats:
        base.repeats = args.repeats
    sections = {}
    for suite in suites:
        name = suite.__name__[len("suite_"):]
        jobs = [j for j in suite.jobs(args.quick)
                if (tools is None or j.tool in tools) and (not args.filter or args.filter in j.spec.key())]
        if args.list:
            for j in jobs:
                print(f"{name:12s} {j.tool:12s} {j.spec.key():45s} {' '.join(j.steps)}")
            continue
        path = out / f"{name}.json"
        if args.report_only:
            if not path.exists():
                print(f"{name}: no results at {path}")
                continue
            data = json.loads(path.read_text())
        else:
            print(f"suite {name}: {len(jobs)} jobs", flush=True)
            data = {"suite": name, "title": getattr(suite, "TITLE", name), "quick": args.quick,
                    "command": " ".join(shlex.quote(a) for a in [sys.executable] + sys.argv),
                    "started": datetime.datetime.now().isoformat(timespec="seconds"),
                    "machine": machine_info(), "load": {"start": os.getloadavg()},
                    "threads": base.threads, "timeout": base.timeout, "memory_mb": base.memory_mb,
                    "versions": {}, "records": []}
            log_dir = out / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / f"{name}.log", "w") as log:
                for job in jobs:
                    hello, recs = run_job(job, base, args, log)
                    if hello:
                        data["versions"].setdefault(job.tool, hello.get("versions", {}))
                    for rec in recs:
                        rec.update(suite=name, tool=job.tool, key=job.spec.key(), spec=job.spec.to_dict(),
                                   group=job.group, threads=base.threads)
                        data["records"].append(rec)
            data["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
            data["load"]["end"] = os.getloadavg()
        analyse = getattr(suite, "analyse", None)
        data["analysis"] = analyse(data["records"], data.get("quick", False)) if analyse else {}
        body = suite.report(data, out) if hasattr(suite, "report") else ""
        markdown = f"## {data.get('title', name)}\n\n{header(data)}\n\n{body}\n"
        write_outputs(out, name, data, markdown)
        sections[name] = markdown.split("\n", 1)[1]
        print(f"suite {name}: wrote {out / (name + '.md')}", flush=True)
    if sections and (args.update_report or (not args.quick and not args.list and not args.tools and not args.filter)):
        if update_report(sections, out=out):
            print(f"updated {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
