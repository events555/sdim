#!/usr/bin/env python3
"""
Hosted series for wp7-import-order: does `sdim.tableau` still fail with a _DeadlockError when
threads import different parts of sdim for the first time at the same moment?

Two trees of sdim run the script of tests/test_lazy_imports.py::test_concurrent_first_import_and_first_kernel
in fresh processes:
  fixed    this checkout (wp7-import-order);
  unfixed  the same sdim/ with the sdim/tableau/__init__.py of b25 (3d1e0e6), the only file of sdim/
           that wp7-import-order changes. A failure here is the positive control.
Each series has warm bytecode (the tree stays in place) and cold bytecode (a fresh copy of the tree
for each process), and runs the processes one at a time or as many at a time as the runner has CPUs
(more contention). Interleaved: one process of each variant in turn, so that a deadline cuts both alike.

Then the two committed tests of the cycle run with pytest on both trees: the concurrent test, and the
deterministic one, which must FAIL on the unfixed tree and PASS on the fixed one on every Python.

Prints PROBE-LAZY lines and a table for the job summary. Exit status 1 if the fixed tree failed
anywhere or a deterministic test did not behave as stated (the unfixed tree failing the concurrent
test by chance is the point of the series, not a failure).
"""

import concurrent.futures
import os
import pathlib
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEG = os.environ.get("LEG", platform.platform())
BUDGET_SECONDS = float(os.environ.get("LAZY_BUDGET_MINUTES", "24")) * 60
START = time.monotonic()
CPUS = max(2, min(8, os.cpu_count() or 2))
SCALE = float(os.environ.get("LAZY_SCALE", "1"))
VARIANTS = ("unfixed", "fixed")
# (mode, processes at a time, processes of each variant): the most contended series first.
PLAN = tuple((mode, parallel, max(2, int(runs * SCALE)))
             for mode, parallel, runs in (("cold", CPUS, 50), ("warm", CPUS, 50), ("cold", 1, 30), ("warm", 1, 40)))
TESTS = ("test_concurrent_first_import_and_first_kernel", "test_first_imports_of_two_submodules_in_two_threads_do_not_deadlock")

BARRIER = r'''
import faulthandler
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError

faulthandler.dump_traceback_later(100, exit=True)
barrier = Barrier(8, timeout=40)
stages = {}


def first(i):
    stages[i] = "start"
    try:
        barrier.wait()
        stages[i] = "import"
        import sdim
        if i % 3 == 0:
            from sdim import Program
        elif i % 3 == 1:
            import sdim.dem
        else:
            import sdim.tableau.tableau_prime
        stages[i] = "names"
        from sdim import _backend
        import numpy as np
        names = (sdim.Circuit, sdim.Program, sdim.ExtendedTableau, sdim.dem.DetectorErrorModel)
        pending = _backend._axpy_mod_numba
        assert 'numba' not in sys.modules and 'sdim._jit' not in sys.modules
        stages[i] = "barrier2"
        barrier.wait()
        stages[i] = "kernel"
        y = np.array([1, 2], dtype=np.int64)
        _backend.axpy_mod(y, y, 1, 3, backend='numba')
        assert y.tolist() == [2, 1]
        assert 'numba' in sys.modules
        assert pending.resolve() is _backend._axpy_mod_numba
        return names, _backend._axpy_mod_numba
    except BaseException:
        barrier.abort()
        raise


with ThreadPoolExecutor(8) as pool:
    futures = [pool.submit(first, i) for i in range(8)]
    errors = [future.exception() for future in futures]
bad = [(i, e) for i, e in enumerate(errors) if e is not None]
for i, e in bad:
    if not isinstance(e, BrokenBarrierError):
        print("THREAD-ERROR", i, stages[i], type(e).__name__, flush=True)
        print("".join(traceback.format_exception(e)), flush=True)
if not bad and len({future.result() for future in futures}) != 1:
    print("THREAD-ERROR -1 results MISMATCH", flush=True)
    bad = [(-1, None)]
print("RESULT bad=%d" % len(bad), flush=True)
sys.exit(1 if bad else 0)
'''


def say(*words):
    print("PROBE-LAZY", *words, flush=True)


def ignore_bytecode(_directory, names):
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))]


def prepare(work):
    """Pristine trees of both variants, each holding sdim/ (and for pytest the tests it needs)."""
    for variant in VARIANTS:
        tree = work / "pristine" / variant
        shutil.copytree(ROOT / "sdim", tree / "sdim", ignore=ignore_bytecode)
        (tree / "tests").mkdir()
        shutil.copy2(ROOT / "tests" / "__init__.py", tree / "tests" / "__init__.py")
        shutil.copy2(ROOT / "tests" / "test_lazy_imports.py", tree / "tests" / "test_lazy_imports.py")
    shutil.copy2(HERE / "unfixed_tableau_init.py", work / "pristine" / "unfixed" / "sdim" / "tableau" / "__init__.py")
    (work / "barrier.py").write_text(BARRIER, encoding="utf-8")
    fixed = (ROOT / "sdim" / "tableau" / "__init__.py").read_text(encoding="utf-8")
    unfixed = (work / "pristine" / "unfixed" / "sdim" / "tableau" / "__init__.py").read_text(encoding="utf-8")
    say("trees", "fixed_eager_submodule_imports=%d" % fixed.count("from .tableau_composite import"),
        "unfixed_eager_submodule_imports=%d" % unfixed.count("from .tableau_composite import"))


def place(work, variant, mode, slot):
    """The directory (holding sdim/) a process of this series runs from."""
    where = work / "loc" / ("%s-%s-%d" % (variant, mode, slot if mode == "cold" else 0))
    if mode == "cold" or not (where / "sdim").exists():
        shutil.rmtree(where, ignore_errors=True)
        shutil.copytree(work / "pristine" / variant / "sdim", where / "sdim", ignore=ignore_bytecode)
    return where


def environment(work, where, mode):
    env = dict(os.environ, PYTHONPATH=str(where), NUMBA_CACHE_DIR=str(work / "numba-cache"), PYTHONUNBUFFERED="1",
               PYTHONUTF8="1")
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    if mode == "cold":
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_once(work, variant, mode, slot):
    where = place(work, variant, mode, slot)
    command = [sys.executable, "-P"] + (["-B"] if mode == "cold" else []) + [str(work / "barrier.py")]
    begin = time.monotonic()
    try:
        done = subprocess.run(command, cwd=str(work), env=environment(work, where, mode), capture_output=True,
                              encoding="utf-8", errors="replace", timeout=150)
    except subprocess.TimeoutExpired as expired:
        output = ((expired.stdout or b"").decode(errors="replace") if isinstance(expired.stdout, bytes)
                  else (expired.stdout or ""))
        return {"kind": "timeout", "seconds": time.monotonic() - begin, "text": output[-1500:]}
    text = done.stdout + done.stderr
    if done.returncode == 0:
        kind = "ok"
    elif "_DeadlockError" in text:
        kind = "deadlock"
    elif "THREAD-ERROR" in text:
        kind = "error"
    else:
        kind = "other"
    return {"kind": kind, "seconds": time.monotonic() - begin, "text": text[-2500:] if kind != "ok" else ""}


def series(work, mode, parallel, runs, results):
    slots = queue.Queue()
    for slot in range(parallel):
        slots.put(slot)
    counts = {v: {"ok": 0, "deadlock": 0, "error": 0, "timeout": 0, "other": 0, "skipped": 0, "seconds": 0.0}
              for v in VARIANTS}
    failures = []

    def task(variant, index):
        if time.monotonic() - START > BUDGET_SECONDS:
            return variant, index, None
        slot = slots.get()
        try:
            return variant, index, run_once(work, variant, mode, slot)
        except Exception as error:
            return variant, index, {"kind": "other", "seconds": 0.0, "text": "driver error: %r" % (error,)}
        finally:
            slots.put(slot)

    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        futures = [pool.submit(task, variant, index) for index in range(runs) for variant in VARIANTS]
        for future in futures:
            variant, index, result = future.result()
            if result is None:
                counts[variant]["skipped"] += 1
                continue
            counts[variant][result["kind"]] += 1
            counts[variant]["seconds"] += result["seconds"]
            if result["kind"] != "ok":
                failures.append((variant, index, result))
    for variant in VARIANTS:
        c = counts[variant]
        total = c["ok"] + c["deadlock"] + c["error"] + c["timeout"] + c["other"]
        say("series", "leg=%s" % LEG, "mode=%s" % mode, "parallel=%d" % parallel, "variant=%s" % variant,
            "runs=%d" % total, "failed=%d" % (total - c["ok"]), "deadlock=%d" % c["deadlock"],
            "error=%d" % c["error"], "timeout=%d" % c["timeout"], "other=%d" % c["other"],
            "skipped=%d" % c["skipped"], "avg_seconds=%.1f" % (c["seconds"] / total if total else 0.0))
        results.append({"mode": mode, "parallel": parallel, "variant": variant, "runs": total,
                        "failed": total - c["ok"], "deadlock": c["deadlock"]})
    for variant, index, result in failures[:6]:
        say("failure", "variant=%s" % variant, "mode=%s" % mode, "parallel=%d" % parallel, "run=%d" % index,
            "kind=%s" % result["kind"])
        for line in result["text"].splitlines()[-14:]:
            say("  |", line)


def prime(work):
    """One process in each place, outside the counts: numba compiles its kernel and caches it, sdim's bytecode is written."""
    for variant in VARIANTS:
        for mode, slots in (("warm", 1), ("cold", CPUS)):
            for slot in range(slots):
                result = run_once(work, variant, mode, slot)
                say("prime", "variant=%s" % variant, "mode=%s" % mode, "slot=%d" % slot, "kind=%s" % result["kind"],
                    "seconds=%.1f" % result["seconds"])


def pytest_run(work, variant):
    if variant == "fixed":
        where = ROOT
    else:
        where = work / "pristine" / "unfixed"
    command = [sys.executable, "-P", "-m", "pytest", "tests/test_lazy_imports.py", "-k", " or ".join(TESTS),
               "-q", "-p", "no:cacheprovider", "--import-mode=append", "-rA", "--no-header"]
    env = dict(os.environ, PYTHONPATH=str(where), NUMBA_CACHE_DIR=str(work / "numba-cache"), PYTHONUTF8="1")
    done = subprocess.run(command, cwd=str(where), env=env, capture_output=True, encoding="utf-8", errors="replace",
                          timeout=900)
    outcome = {}
    for line in (done.stdout + done.stderr).splitlines():
        for word in ("PASSED", "FAILED", "ERROR"):
            if line.startswith(word + " ") and "::" in line:
                outcome[line.split("::", 1)[1].split(" ")[0]] = word
    for name in TESTS:
        say("pytest", "leg=%s" % LEG, "variant=%s" % variant, "test=%s" % name, "result=%s" % outcome.get(name, "MISSING"))
    if any(outcome.get(name) != "PASSED" for name in TESTS):
        for line in (done.stdout + done.stderr).splitlines()[-40:]:
            if "_DeadlockError" in line or "Error" in line or line.startswith(("FAILED", "ERROR")):
                say("  |", line[:300])
    return outcome


def main():
    say("env", "leg=%s" % LEG, "python=%s" % platform.python_version(), "machine=%s" % platform.machine(),
        "system=%s" % platform.system(), "cpus=%s" % os.cpu_count(), "budget_minutes=%.0f" % (BUDGET_SECONDS / 60))
    try:
        import numba
        import numpy
        say("env", "numpy=%s" % numpy.__version__, "numba=%s" % numba.__version__)
    except ImportError as error:
        say("env", "import-error=%s" % error)
    work = pathlib.Path(tempfile.mkdtemp(prefix="wp7-lazy-"))
    prepare(work)
    outcomes = {variant: pytest_run(work, variant) for variant in VARIANTS}
    prime(work)
    results = []
    for mode, parallel, runs in PLAN:
        series(work, mode, parallel, runs, results)
    unfixed_total = sum(r["runs"] for r in results if r["variant"] == "unfixed")
    unfixed_failed = sum(r["failed"] for r in results if r["variant"] == "unfixed")
    fixed_total = sum(r["runs"] for r in results if r["variant"] == "fixed")
    fixed_failed = sum(r["failed"] for r in results if r["variant"] == "fixed")
    deterministic = TESTS[1]
    controls_hold = (outcomes["unfixed"].get(deterministic) == "FAILED"
                     and outcomes["fixed"].get(deterministic) == "PASSED"
                     and outcomes["fixed"].get(TESTS[0]) == "PASSED")
    say("SUMMARY", "leg=%s" % LEG, "python=%s" % platform.python_version(),
        "unfixed_failed=%d/%d" % (unfixed_failed, unfixed_total), "fixed_failed=%d/%d" % (fixed_failed, fixed_total),
        "deterministic_unfixed=%s" % outcomes["unfixed"].get(deterministic),
        "deterministic_fixed=%s" % outcomes["fixed"].get(deterministic),
        "concurrent_unfixed=%s" % outcomes["unfixed"].get(TESTS[0]),
        "concurrent_fixed=%s" % outcomes["fixed"].get(TESTS[0]),
        "elapsed_minutes=%.1f" % ((time.monotonic() - START) / 60))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        lines = ["### wp7-import-order series: %s (Python %s)" % (LEG, platform.python_version()), "",
                 "| series | variant | runs | failed | _DeadlockError |", "|---|---|---|---|---|"]
        for r in results:
            lines.append("| %s, %d at a time | %s | %d | %d | %d |" % (r["mode"], r["parallel"], r["variant"], r["runs"],
                                                                      r["failed"], r["deadlock"]))
        lines += ["", "| pytest | unfixed (b25 tableau/__init__.py) | fixed |", "|---|---|---|"]
        for name in TESTS:
            lines.append("| %s | %s | %s |" % (name, outcomes["unfixed"].get(name), outcomes["fixed"].get(name)))
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return 0 if fixed_failed == 0 and controls_hold else 1


if __name__ == "__main__":
    sys.exit(main())
