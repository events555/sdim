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
supported becomes a table entry with that status. Everything a run collects (per-repeat times,
per-detector statistics, DEM lines) goes to <out>/raw/<suite>.json, which is not kept in the
repository. The suite's analysis of it (every verdict, rate and z value) and one row per cell (status,
median, minimum, maximum, first call) go to the summary <out>/<suite>.json, with the tool versions,
the machine and the sdim commit. The tables are always made from the summary: <suite>.md, <suite>.csv
(one row per cell) and, with --update-report, the marked sections of benchmarks/COMPARISON.md.
--report-only remakes them from the raw file when it exists (analysing it again) and from the
summary otherwise.

The Python of each tool: sdim runs under this interpreter, with the checkout and shepherd/src on
PYTHONPATH. Each other tool runs under the Python of its own environment, given by --python
TOOL=PATH or the environment variable COMPARE_PYTHON_<TOOL> (for example
COMPARE_PYTHON_STIM=/root/venv-stim/bin/python). A tool with no Python given, or whose Python is
missing, gets "unavailable" cells.

Adapters of later jobs can read files that earlier jobs left in <out>/raw/exchange (the
environment variable COMPARE_EXCHANGE): the stim suite decodes sdim's shots with stim's matching
graph that way.

Timing tables carry a line saying they are provisional (measured on a shared machine) unless the
run was made with --quiet-machine (the flag "provisional" of the summary).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import importlib
import json
import math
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
from harness import THREAD_ENV, Settings, load_average, machine_info  # noqa: E402

REPORT = REPO / "benchmarks" / "COMPARISON.md"
STARTUP_TIMEOUT = 120.0

# Only sdim has a default Python; the others need --python TOOL=PATH or COMPARE_PYTHON_<TOOL>.
TOOLS = {
    "sdim": {"python": sys.executable, "pythonpath": [str(REPO), str(REPO / "shepherd" / "src")]},
    "stim": {},
    "xtim": {},
    "quickqudits": {},
}
# How often the runner checks a running adapter's time and memory.
POLL_SECONDS = 0.5

CSV_FIELDS = ["suite", "group", "tool", "key", "family", "code", "L", "rounds", "d", "noise", "p", "bias",
              "fresh_ancillas", "step", "status", "unit", "threads", "first", "median", "min", "max", "shots",
              "rss_mb", "reason"]

# The fields of a cell in a summary; "extra" keeps only scalars, short lists and dicts of scalars.
SUMMARY_COLUMNS = ["tool", "key", "step", "group", "status", "unit", "shots", "first", "median", "min", "max",
                   "rss_mb", "seed", "repeats", "target", "reason", "extra"]
# Enough digits that a value printed to 3 digits reads the same from the summary as from the raw data.
SIGNIFICANT_DIGITS = 10
_SCALARS = (str, int, float, bool, type(None))
_DROP = object()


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


def tool_python(tool: str, overrides: dict) -> str | None:
    """The Python of a tool: --python, else COMPARE_PYTHON_<TOOL>, else the default (sdim only)."""
    if tool in overrides:
        return overrides[tool]
    return os.environ.get(f"COMPARE_PYTHON_{tool.upper()}") or TOOLS[tool].get("python")


def _rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _env(tool: str, threads: int, exchange: Path | None = None) -> dict:
    env = dict(os.environ)
    if exchange is not None:
        env["COMPARE_EXCHANGE"] = str(exchange)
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
    stamp = {"seed": settings.seed, "repeats": settings.repeats, "target": settings.target}
    if python is None or not Path(python).exists() or not adapter.exists():
        if python is None:
            why = (f"no Python for {job.tool}: pass --python {job.tool}=PATH or set "
                   f"COMPARE_PYTHON_{job.tool.upper()}")
        else:
            why = f"{python if not Path(python).exists() else adapter} not found"
        for step in job.steps:
            records.append({"step": step, "status": "unavailable", "reason": why, **stamp})
        return hello, records
    remaining = list(job.steps)
    while remaining:
        skip = [r["step"] for r in records if r["status"] != "ok"]
        payload = json.dumps({"spec": job.spec.to_dict(), "steps": remaining, "skip": skip,
                              "settings": settings.to_dict()})
        log.write(f"\n=== {job.tool} {job.spec.key()} {remaining} {datetime.datetime.now().isoformat()}\n")
        log.flush()
        proc = subprocess.Popen([python, str(adapter)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, env=_env(job.tool, settings.threads, getattr(args, "exchange", None)),
                                cwd=str(REPO), text=True)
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
        next_check = time.monotonic()
        while True:
            try:
                line = lines.get(timeout=POLL_SECONDS)
            except queue.Empty:
                line = ""
            # Time and memory are checked every POLL_SECONDS, also while the adapter is writing lines.
            now = time.monotonic()
            if now >= next_check:
                next_check = now + POLL_SECONDS
                if now > deadline:
                    failure = ("timeout", f"no result within {settings.timeout:g} s")
                elif _rss_mb(proc.pid) > settings.memory_mb:
                    failure = ("memory", f"resident memory above {settings.memory_mb} MB")
                if failure:
                    proc.kill()
                    break
            if line == "":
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
            if event == "result":
                msg.update(stamp)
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
        rec = {"step": step, "status": status, "reason": reason, **stamp}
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


def write_outputs(out: Path, name: str, summary: dict, data: dict, markdown: str) -> None:
    """Writes the summary, the cells as CSV (from `data`, the expanded summary) and the tables."""
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(dump_summary(summary) + "\n")
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in data["records"]:
            w.writerow(_csv_row(name, rec))
    (out / f"{name}.md").write_text(markdown)


def write_raw(out: Path, name: str, data: dict) -> Path:
    path = out / "raw" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return path


def _sig(x):
    """A float rounded to SIGNIFICANT_DIGITS significant digits; anything else unchanged."""
    if isinstance(x, float) and math.isfinite(x):
        return float(f"{x:.{SIGNIFICANT_DIGITS}g}")
    return x


def _rounded(x):
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return _sig(x)


def _small(v):
    """`v` rounded if it is a scalar, a list of at most 4 scalars or a dict of scalars (its per-repeat
    "values" left out); _DROP otherwise (per-detector statistics, DEM lines and the like)."""
    if isinstance(v, _SCALARS):
        return _sig(v)
    if isinstance(v, (list, tuple)) and len(v) <= 4 and all(isinstance(x, _SCALARS) for x in v):
        return [_sig(x) for x in v]
    if isinstance(v, dict):
        kept = {k: x for k, x in v.items() if k != "values"}
        if all(isinstance(x, _SCALARS) for x in kept.values()):
            return {k: _sig(x) for k, x in kept.items()}
    return _DROP


def summarize(data: dict) -> dict:
    """
    The compact form of a suite's results that is kept in the repository: the run's header, the
    analysis (every verdict, rate and z value), the circuits by key, and one row per cell (columns
    SUMMARY_COLUMNS, null for a field the cell does not have). Per-repeat times, per-detector
    statistics and DEM lines are left out; floats keep SIGNIFICANT_DIGITS digits.
    """
    circuits, rows = {}, []
    for r in data["records"]:
        circuits.setdefault(r["key"], r.get("spec", {}))
        row = []
        for col in SUMMARY_COLUMNS:
            v = r.get(col)
            if col == "extra":
                v = {k: s for k, x in (v or {}).items() if (s := _small(x)) is not _DROP} or None
            elif col == "reason" and v is not None:
                v = str(v)[:300]
            elif col == "rss_mb" and isinstance(v, (int, float)):
                v = round(v, 1)
            else:
                v = _small(v)
                v = None if v is _DROP else v
            row.append(v)
        rows.append(row)
    head = {k: v for k, v in data.items() if k not in ("records", "analysis")}
    return {**_rounded(head), "analysis": _rounded(data.get("analysis", {})), "circuits": circuits,
            "columns": SUMMARY_COLUMNS, "records": rows}


def expand(summary: dict) -> dict:
    """The data of a summary in the form the suites' `report` reads: one dict per cell."""
    data = {k: v for k, v in summary.items() if k not in ("circuits", "columns", "records")}
    data["records"] = []
    for row in summary["records"]:
        r = {c: v for c, v in zip(summary["columns"], row) if v is not None}
        r.update(suite=summary["suite"], threads=summary.get("threads", 1),
                 spec=dict(summary["circuits"].get(r["key"], {})))
        data["records"].append(r)
    return data


def dump_summary(x) -> str:
    """JSON with one line per header field, analysis row, circuit and cell, so that diffs stay small."""
    text = json.dumps(x, separators=(",", ":"))
    if len(text) <= 1000 or not isinstance(x, (dict, list)):
        return text
    if isinstance(x, dict):
        return "{\n" + ",\n".join(json.dumps(k) + ":" + dump_summary(v) for k, v in x.items()) + "\n}"
    return "[\n" + ",\n".join(dump_summary(v) for v in x) + "\n]"


def load_summary(path: Path) -> dict:
    return expand(json.loads(path.read_text()))


def sdim_commit() -> dict:
    """
    The commit of the checkout that sdim and this harness run from, and whether sdim/, shepherd/
    or the harness (results/ aside) differ from it.
    """
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, timeout=30).stdout
    try:
        head = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--", "sdim", "shepherd/src", "benchmarks/compare",
                         ":(exclude)benchmarks/compare/results").strip())
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"sdim_commit": head, "sdim_dirty": dirty} if head else {}


def suite_markdown(suite, data: dict, out: Path) -> str:
    """A suite's section: its title, the run's header and the suite's tables of `data`."""
    from report import cell, markdown_table

    body = suite.report(data, out) if hasattr(suite, "report") else ""
    rows = []
    for r in data["records"]:
        cached = r.get("extra", {}).get("warm_cached")
        if cached and r["group"].startswith("speed"):
            variant = " fast" if r["group"] == "speed_fast_decode" else ""
            rows.append([r["key"], r["step"] + variant, cell(r, first=True), cell(r), cell({**r, **cached})])
    if rows:
        body = ("**Setup comparisons use fresh sdim inputs.** The first call of a step is in a warm "
                "adapter process, not a fresh interpreter. Reused inputs are shown separately below.\n\n"
                + body + "\n\n### sdim setup by input lifetime\n\n"
                + markdown_table(["circuit", "step", "cold input (first call in warm process)",
                                  "fresh object (headline)", "warm-cached (same object)"], rows))
    if provenance := data.get("table_provenance"):
        body = re.sub(r"(?m)^(?=\|[^\n]*\n\|[-:])", lambda _: f"{provenance}\n\n", body)
    return f"## {data.get('title', data.get('suite'))}\n\n{header(data)}\n\n{body}\n"


def header(data: dict) -> str:
    """The method line of a suite's tables: machine, load, threads, settings, sdim commit, versions."""
    m = data.get("machine", {})
    load = data.get("load", {})
    lines = [f"Run {data.get('started', '?')} to {data.get('finished', '?')}"
             f"{' (--quick)' if data.get('quick') else ''}: {m.get('cpu', '?')}, {m.get('cores', '?')} cores, "
             f"{m.get('memory_mb', '?')} MB, Python {m.get('python', '?')}; load average "
             f"{_load(load.get('start'))} at the start and {_load(load.get('end'))} at the end; "
             f"{data.get('threads', 1)} thread(s) per tool; timeout {data.get('timeout', '?')} s per cell."]
    commit = data.get("sdim_commit") or data.get("versions", {}).get("sdim", {}).get("sdim_commit")
    if commit:
        dirty = " with uncommitted changes" if data.get("sdim_dirty") else ""
        code = "Code (sdim and this harness)" if data.get("sdim_commit") else "sdim"
        lines[0] += f" {code} from commit {commit[:12]}{dirty}."
    if data.get("provisional", True):
        lines[0] += " Timings provisional: measured on a shared machine, to be re-run."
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
    ap.add_argument("--report-only", action="store_true",
                    help="remake the summaries and tables from saved results (raw if present, else the summary)")
    ap.add_argument("--update-report", action="store_true",
                    help="also write the tables into benchmarks/COMPARISON.md (default for full runs)")
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    ap.add_argument("--quiet-machine", action="store_true",
                    help="the machine was otherwise idle: timing tables are not marked provisional")
    args = ap.parse_args(argv)
    args.python = dict(item.split("=", 1) for item in args.python)
    out = Path(args.out) if args.out else HERE / "results" / ("quick" if args.quick else "")
    args.exchange = (out / "raw" / "exchange").resolve()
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
        raw = out / "raw" / f"{name}.json"
        if args.report_only:
            if raw.exists():
                data = json.loads(raw.read_text())
            elif path.exists():
                data = None
            else:
                print(f"{name}: no results at {path}")
                continue
        else:
            print(f"suite {name}: {len(jobs)} jobs", flush=True)
            machine = machine_info()
            data = {"suite": name, "title": getattr(suite, "TITLE", name), "quick": args.quick,
                    "command": " ".join(shlex.quote(a) for a in [sys.executable] + sys.argv),
                    "started": datetime.datetime.now().isoformat(timespec="seconds"),
                    "machine": machine, "load": {"start": machine["load"]},
                    "threads": base.threads, "timeout": base.timeout, "memory_mb": base.memory_mb,
                    "provisional": not args.quiet_machine, **sdim_commit(), "versions": {}, "records": []}
            args.exchange.mkdir(parents=True, exist_ok=True)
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
            data["load"]["end"] = load_average()
            write_raw(out, name, data)
        if data is None:
            summary = json.loads(path.read_text())
        else:
            analyse = getattr(suite, "analyse", None)
            data["analysis"] = analyse(data["records"], data.get("quick", False)) if analyse else {}
            # Through JSON, so that the tables are the same as those made later from the saved summary.
            summary = json.loads(json.dumps(summarize(data)))
        view = expand(summary)
        markdown = suite_markdown(suite, view, out)
        write_outputs(out, name, summary, view, markdown)
        sections[name] = markdown.split("\n", 1)[1]
        print(f"suite {name}: wrote {out / (name + '.md')}", flush=True)
    if sections and (args.update_report or (not args.quick and not args.list and not args.tools and not args.filter)):
        if update_report(sections, out=out):
            print(f"updated {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
