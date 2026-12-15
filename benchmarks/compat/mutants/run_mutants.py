"""
Mutation checks of the audit's replacement tests (WP7).

    python benchmarks/compat/mutants/run_mutants.py --python VENV/bin/python --mode native|pure \
        --out DIR [--relaxed CHECKOUT] [--jobs 3]

For each row of the audit, the replacement test runs on the installed sdim (it must pass) and under each
deliberately broken implementation (it must fail). With --relaxed, a checkout of the integration branch,
that branch's relaxed form runs under the same mutants, which shows what the relaxed form misses.
Mutants are pytest plugins in this directory, except "parallel_small_batches", a patched copy of the
installed sdim put first on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

ROWS = [
    ("A2 line probabilities",
     ["tests/test_audit_restored.py::test_higher_ranks_are_the_correctly_rounded_steps",
      "tests/test_audit_restored.py::test_higher_ranks_are_the_correctly_rounded_steps_on_random_inputs"],
     ["tests/test_line_probability_rank1.py::test_higher_ranks_keep_the_formula"],
     [("glibc formula", "mutants.line_probability", {"MUTANT": "glibc"}),
      ("pow formula", "mutants.line_probability", {"MUTANT": "pow"})]),
    ("row 9 compile time linear in rounds",
     ["tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds"],
     ["tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds"],
     [("quadratic x=4/3", "mutants.quadratic_compile", {"MUTANT_X": "1.3333333333333333"}),
      ("quadratic x=1/2", "mutants.quadratic_compile", {"MUTANT_X": "0.5"})]),
    ("row 15 add_gates leaves gc as found",
     ["tests/test_circuit_bulk.py::test_add_gates_leaves_the_collector_as_it_found_it"],
     ["tests/test_circuit_bulk.py::test_large_calls_leave_the_collector_as_they_found_it",
      "tests/test_circuit_bulk.py::test_interrupted_bulk_allocation_leaves_gc_under_caller_control"],
     [("gc re-enabled after add_gates", "mutants.gc_reenable", {})]),
    ("row 16 small table batches on one thread",
     ["tests/test_dem_table_sampler.py::test_threads_do_not_change_the_samples_of_a_table_model"],
     ["tests/test_dem_table_sampler.py::test_threads_do_not_change_the_samples_of_a_table_model"],
     [("every batch on all threads", "copy:parallel_small_batches", {})]),
]

# Small batches on all threads: the native core's one-call path and numba's thread choice ignore the size.
PARALLEL_SMALL_BATCHES = [
    ("if n_chunks <= 1 or shots * core.cost <= _SAMPLE_PARALLEL_WORK or _thread_count() <= 1:",
     "if _thread_count() <= 1:", 1),
    ("n_threads = _thread_count() if n_chunks > 1 and shots * cost > _SAMPLE_PARALLEL_WORK else 1",
     "n_threads = _thread_count()", 3),
]


def _site_sdim(python, env):
    out = subprocess.run([python, "-P", "-c", "import os, sdim; print(os.path.dirname(sdim.__file__))"],
                         capture_output=True, text=True, env=env, cwd="/tmp", check=True)
    return Path(out.stdout.strip())


def make_copy(python, env, out):
    target = Path(out) / "parallel_small_batches"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(_site_sdim(python, env), target / "sdim", ignore=shutil.ignore_patterns("__pycache__"))
    dem = target / "sdim" / "dem.py"
    text = dem.read_text()
    for old, new, count in PARALLEL_SMALL_BATCHES:
        assert text.count(old) == count, (old, text.count(old))
        text = text.replace(old, new)
    dem.write_text(text)
    env = dict(env, PYTHONPATH=f"{target}:{env['PYTHONPATH']}")
    assert _site_sdim(python, env) == target / "sdim"
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True)
    ap.add_argument("--mode", choices=("native", "pure"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relaxed")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE")}
    env.update(OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=str(REPO / "benchmarks" / "compat"),
               NUMBA_CACHE_DIR=str(out / "numba"))
    env["SDIM_NO_NATIVE" if args.mode == "pure" else "SDIM_REQUIRE_NATIVE"] = "1"
    copy = make_copy(args.python, env, out)

    runs = []
    for row, tests, relaxed, mutants in ROWS:
        runs.append((row, "replacement", "none", str(REPO), tests, None, {}))
        for name, plugin, extra in mutants:
            runs.append((row, "replacement", name, str(REPO), tests, plugin, extra))
            if args.relaxed:
                runs.append((row, "relaxed (integration branch)", name, args.relaxed, relaxed, plugin, extra))
        if args.relaxed:
            runs.append((row, "relaxed (integration branch)", "none", args.relaxed, relaxed, None, {}))

    def run(index_and_item):
        index, (row, which, mutant, checkout, tests, plugin, extra) = index_and_item
        run_env = dict(env, **extra)
        cmd = [args.python, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=append"]
        if plugin and plugin.startswith("copy:"):
            run_env["PYTHONPATH"] = f"{copy}:{env['PYTHONPATH']}"
        elif plugin:
            cmd += ["-p", plugin]
        log = out / f"{index:02d}.log"
        with open(log, "w") as fh:
            rc = subprocess.run(["nice", "-n", "19"] + cmd + tests, cwd=checkout, env=run_env, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        last = [line for line in log.read_text().splitlines() if line.strip()][-1]
        return {"row": row, "tests": which, "mutant": mutant, "rc": rc, "summary": last, "log": str(log)}

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, enumerate(runs)))
    json.dump(results, open(out / "results.json", "w"), indent=1)
    for r in results:
        verdict = "PASS" if r["rc"] == 0 else "FAIL"
        print(f"{r['row']:42s} {r['tests']:30s} mutant={r['mutant']:30s} {verdict:4s}  {r['summary']}")


if __name__ == "__main__":
    main()
