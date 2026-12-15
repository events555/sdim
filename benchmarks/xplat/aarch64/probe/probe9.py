"""
Measured version of shepherd's tests/test_benchmarks.py::test_parent_stops_a_slow_stage: runs the test's two
bench_sampling.py commands (the warm-up with --time-limit 300, then the --time-limit 2 run whose cells the test checks)
and the second row again with --time-limit 300, and prints every cell and each command's wall time. An optional
second argument replaces the test's limit of 2 s in the second command.

    python -P probe9.py <checkout> [limit]
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path(sys.argv[1]) / "benchmarks" / "bench_sampling.py"
ARGS = ["--sweeps", "dimension", "--dimensions", "65537", "--dimension-L", "3"]
LIMIT = sys.argv[2] if len(sys.argv) > 2 else "2"


def run(*extra):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.json"
        start = time.perf_counter()
        r = subprocess.run([sys.executable, str(SCRIPT), *ARGS, *extra, "--json", str(out)],
                           capture_output=True, text=True)
        print(f"{' '.join(extra)}: rc={r.returncode} wall={time.perf_counter() - start:.1f} s", flush=True)
        if not out.exists():
            print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
            return
        for key, row in json.loads(out.read_text())["sweeps"][0]["rows"].items():
            for cell in row["cells"]:
                print(f"  {key}: {json.dumps(cell, sort_keys=True)}", flush=True)
        for line in r.stderr.splitlines()[-12:]:
            print(f"  stderr: {line}", flush=True)


run("--rows", "to_generator_lines", "--time-limit", "300")
run("--rows", "to_lines", "to_generator_lines", "--time-limit", LIMIT)
run("--rows", "to_generator_lines", "--time-limit", "300")
