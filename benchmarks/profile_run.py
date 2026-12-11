"""
Runs the whole profile of `benchmarks/PROFILE.md` in one command and rewrites its tables.

It starts the profiling scripts in fresh processes, one configuration at a time, and saves what
each prints in the results folder under the names that `profile_report.py` reads:

* ``warm-TAG.json``: `profile_steps.py warm`.
* ``firstwarm-TAG-R.json``: `profile_steps.py first` with a filled numba cache (the cache is
  filled by one untimed run first), R = 1 .. --runs.
* ``firstcold-TAG-R.json``: the same with an empty cache, deleted before every run.
* ``firstprof-TAG.json``: `profile_steps.py first --cprofile` with a filled cache.
* ``ref-stim-q2-dD-dep.json``: `profile_reference.py stim`.
* ``slope-q2.jsonl``: `profile_frame_slope.py`. ``gcXY.jsonl``: `profile_build_gc.py` under
  Python X.Y.

The numba caches live in `benchmarks/.profile-numba-cache` (ignored by git), so no cache of
another checkout is read. A process that passes 2.5 GiB of resident memory or 15 minutes is
stopped and reported. Then the tables of PROFILE.md (between its `BEGIN profile:` and
`END profile:` markers) are rewritten from the folder, together with the scoreboard of
`compare/results` (`profile_scoreboard.py`).

Run from the repository root with sdim's environment active and the checkout on the path
(`PYTHONPATH=$PWD:$PWD/shepherd/src`):

    python benchmarks/profile_run.py            # the full profile, about 25 min on 2 cores
    python benchmarks/profile_run.py --quick    # d = 5 only, 1 run each, into profile_results_quick
    python benchmarks/profile_run.py --report-only
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROFILE_MD = os.path.join(HERE, "PROFILE.md")
CACHE = os.path.join(HERE, ".profile-numba-cache")
MAX_RSS = int(2.5 * 2**30)
TIMEOUT = 900.0

# (q, d, noise): the dep circuit of the stim suite and of xtim's dep and qudit rows, and the
# biased circuit of the xtim suite at q = 2 (its largest distance is 19).
FULL = [(2, 5, "dep"), (2, 11, "dep"), (2, 21, "dep"), (3, 5, "dep"), (3, 11, "dep"), (3, 21, "dep"),
        (2, 5, "biased"), (2, 11, "biased"), (2, 19, "biased")]
QUICK = [(2, 5, "dep"), (3, 5, "dep")]


def env(cache_dir: str | None = None) -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join([ROOT, os.path.join(ROOT, "shepherd", "src")])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        e[name] = "1"
    if cache_dir:
        e["NUMBA_CACHE_DIR"] = cache_dir
    return e


def rss_bytes(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return 0


def run(script: str, args: list[str], cache_dir: str | None = None) -> str | None:
    """stdout of `python benchmarks/<script> <args>`, or None (logged) if it failed or was stopped."""
    cmd = [sys.executable, os.path.join(HERE, script)] + args
    with open(os.path.join(CACHE + ".out"), "w+") as out, open(os.path.join(CACHE + ".err"), "w+") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, text=True, env=env(cache_dir), cwd=ROOT)
        start, reason = time.monotonic(), None
        while p.poll() is None:
            if rss_bytes(p.pid) > MAX_RSS:
                reason = f"resident memory passed {MAX_RSS / 2**30:.1f} GiB"
            elif time.monotonic() - start > TIMEOUT:
                reason = f"no result after {TIMEOUT:.0f} s"
            if reason:
                p.kill()
                p.wait()
                break
            time.sleep(0.1)
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if reason or p.returncode != 0:
        log(f"stopped ({reason or f'exit {p.returncode}'}): {script} {' '.join(args)}\n{stderr[-1500:]}")
        return None
    return stdout


def save(folder: str, name: str, text: str | None) -> None:
    if text is not None:
        with open(os.path.join(folder, name), "w") as f:
            f.write(text.strip() + "\n")


def log(msg: str) -> None:
    load = ", ".join(f"{x:.2f}" for x in os.getloadavg())
    print(f"[{time.strftime('%H:%M:%S')} load {load}] {msg}", flush=True)


def tag_of(q: int, d: int, noise: str) -> str:
    return f"q{q}-d{d}-{noise}"


def profile(folder: str, configs: list, runs: int, repeats: int) -> None:
    warm_cache, cold_cache = CACHE + "-warm", CACHE + "-cold"
    for q, d, noise in configs:
        tag = tag_of(q, d, noise)
        point = ["--q", str(q), "--d", str(d), "--noise", noise]
        run("profile_steps.py", ["first"] + point, warm_cache)  # fills the cache
        for r in range(1, runs + 1):
            save(folder, f"firstwarm-{tag}-{r}.json", run("profile_steps.py", ["first"] + point, warm_cache))
            shutil.rmtree(cold_cache, ignore_errors=True)
            save(folder, f"firstcold-{tag}-{r}.json", run("profile_steps.py", ["first"] + point, cold_cache))
        save(folder, f"firstprof-{tag}.json", run("profile_steps.py", ["first", "--cprofile"] + point, warm_cache))
        save(folder, f"warm-{tag}.json",
             run("profile_steps.py", ["warm", "--repeats", str(repeats)] + point, warm_cache))
        log(f"{tag}: done")
    dep2 = sorted(d for q, d, noise in configs if q == 2 and noise == "dep")
    for d in dep2:
        save(folder, f"ref-stim-q2-d{d}-dep.json",
             run("profile_reference.py", ["stim", "--q", "2", "--d", str(d)], warm_cache))
    if dep2:
        save(folder, "slope-q2.jsonl", run("profile_frame_slope.py", ["--q", "2", "--d"] + [str(d) for d in dep2],
                                           warm_cache))
        py = f"{sys.version_info.major}{sys.version_info.minor}"
        save(folder, f"gc{py}.jsonl", run("profile_build_gc.py", ["--q", "2", "--d"] + [str(d) for d in dep2]))
    log("stim reference, frame slope and gc probe: done")


def replace_section(text: str, name: str, body: str) -> str:
    begin, end = f"<!-- BEGIN profile:{name} -->", f"<!-- END profile:{name} -->"
    if begin not in text or end not in text:
        raise SystemExit(f"PROFILE.md has no {begin} ... {end} section")
    head, rest = text.split(begin, 1)
    return head + begin + "\n" + body.strip() + "\n" + end + rest.split(end, 1)[1]


def report(folder: str, write: bool) -> None:
    sys.path.insert(0, HERE)
    import profile_report
    import profile_scoreboard
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        argv, sys.argv = sys.argv, ["profile_report.py", folder]
        try:
            profile_report.main()
        finally:
            sys.argv = argv
    sections = {"scoreboard": profile_scoreboard.report(), "tables": buf.getvalue(),
                "scoreboard-full": profile_scoreboard.report(full=True).split("\n\n", 2)[-1]}
    if not write:
        print(sections["scoreboard"] + "\n" + sections["tables"])
        return
    with open(PROFILE_MD) as f:
        text = f.read()
    for name, body in sections.items():
        text = replace_section(text, name, body)
    with open(PROFILE_MD, "w") as f:
        f.write(text)
    print(f"wrote {PROFILE_MD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="d = 5 at q = 2 and 3, one run each")
    ap.add_argument("--runs", type=int, default=None, help="fresh processes per first-call number (5)")
    ap.add_argument("--repeats", type=int, default=None, help="timed warm calls (7)")
    ap.add_argument("--only", default=None, help="comma-separated tags to run, for example q2-d5-dep")
    ap.add_argument("--report-only", action="store_true", help="rewrite PROFILE.md from the saved results")
    ap.add_argument("--write", action="store_true", help="with --quick, write PROFILE.md anyway")
    args = ap.parse_args()
    folder = os.path.join(HERE, "profile_results_quick" if args.quick else "profile_results")
    os.makedirs(folder, exist_ok=True)
    if not args.report_only:
        configs = QUICK if args.quick else FULL
        if args.only:
            configs = [c for c in configs if tag_of(*c) in args.only.split(",")]
        log(f"uptime: {subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()}")
        profile(folder, configs, args.runs or (1 if args.quick else 5), args.repeats or (3 if args.quick else 7))
    report(folder, write=not args.quick or args.write)


if __name__ == "__main__":
    main()
