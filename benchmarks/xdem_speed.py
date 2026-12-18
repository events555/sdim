"""
The speed of sdim's xdem reader and sampler against xtim's `XdemSampler`, file by file, at q = 2.

For each file the script times, best of `--repeats`, on one pinned core:

- the reader: `XdemModel.from_file(path, sampler_only=True)` against
  `XdemSampler.from_file(path, sampler_only=True)`, and the full reads `XdemModel.from_file(path)`
  against `XdemSampler.from_file(path)`;
- the sampler: `XdemModel.sample(shots, seed=1, bit_packed=True)` (when sdim offers it, else
  `sample(shots, seed=1)`) against `XdemSampler.sample(shots, seed=1, status=False)`, xtim's fastest
  call, which returns the detectors and observables packed as Stim's b8.

The files are xtim's 17 example files (tests/testdata/xtim/xdem) and the DEM of Stim's rotated surface
code memory at distance 11 with 100 rounds under an `xdem 1` header (260,772 plain lines), which the
script writes with stim. xtim runs in its own Python (SDIM_XTIM_PYTHON or --xtim-python).

It prints the times and the ratio sdim / xtim per file and step, and exits with status 1 when sdim is
slower than xtim on any of them (`--check`, the default), so it is a gate: it passes only when sdim is
at least as fast as xtim everywhere.

    SDIM_XTIM_PYTHON=/path/to/xtim/python python benchmarks/xdem_speed.py [--cpu 3] [--repeats 3] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
EXAMPLES = REPO / "tests" / "testdata" / "xtim" / "xdem"

# Shots per file: enough that a call takes milliseconds in both tools.
SHOTS_SMALL = 100_000
SHOTS_LARGE = 10_000      # files of more than 100,000 lines
STEPS = ("read", "read_full", "sample")

_XTIM_SNIPPET = r"""
import json, os, sys, time
cpu = int(sys.argv[3])
if cpu >= 0:
    os.sched_setaffinity(0, {cpu})
import xtim
jobs = json.loads(sys.argv[1])
repeats = int(sys.argv[2])
out = {}
for path, shots in jobs:
    times = {}
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter(); s = xtim.XdemSampler.from_file(path, sampler_only=True)
        best = min(best, time.perf_counter() - t)
    times["read"] = best
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter(); full = xtim.XdemSampler.from_file(path)
        best = min(best, time.perf_counter() - t)
    times["read_full"] = best
    s.sample(min(shots, 1000), seed=1, status=False)
    best = float("inf")
    for _ in range(repeats):
        t = time.perf_counter(); s.sample(shots, seed=1, status=False)
        best = min(best, time.perf_counter() - t)
    times["sample"] = best
    out[path] = times
print(json.dumps(out))
"""


def surface_file(directory: Path) -> Path:
    """The DEM of a distance 11 rotated surface code memory with 100 rounds under an `xdem 1` header."""
    import stim

    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=11, rounds=100,
                                     after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3,
                                     after_reset_flip_probability=1e-3)
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    lines = [str(x) for x in dem if x.type == "error"]
    path = directory / "surface_d11_r100.xdem"
    path.write_text(f"xdem 1 detectors {dem.num_detectors} observables {dem.num_observables} gauge 0 hidden 0 "
                    f"tc {len(lines)}\n" + "\n".join(lines) + "\n")
    return path


def time_sdim(jobs, repeats: int) -> dict:
    """Best-of times of sdim's reader and sampler per file."""
    import inspect

    from sdim._magic_xdem import XdemModel

    packed = "bit_packed" in inspect.signature(XdemModel.sample).parameters
    out = {}
    for path, shots in jobs:
        times = {}
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            lean = XdemModel.from_file(path, sampler_only=True)
            best = min(best, time.perf_counter() - t)
        times["read"] = best
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            XdemModel.from_file(path)
            best = min(best, time.perf_counter() - t)
        times["read_full"] = best
        kwargs = {"bit_packed": True} if packed else {}
        lean.sample(min(shots, 1000), seed=1, **kwargs)          # compile and warm the caches
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            lean.sample(shots, seed=1, **kwargs)
            best = min(best, time.perf_counter() - t)
        times["sample"] = best
        out[path] = times
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--xtim-python", default=os.environ.get("SDIM_XTIM_PYTHON"))
    parser.add_argument("--cpu", type=int, default=-1, help="pin both tools to this core (default: no pinning)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", help="also write the times to this file")
    parser.add_argument("--no-check", action="store_true", help="print the ratios and exit 0")
    args = parser.parse_args(argv)
    if not args.xtim_python:
        print("set SDIM_XTIM_PYTHON or --xtim-python to xtim's python", file=sys.stderr)
        return 2
    if args.cpu >= 0:
        os.sched_setaffinity(0, {args.cpu})
    with tempfile.TemporaryDirectory() as directory:
        files = sorted(str(p) for p in EXAMPLES.glob("*.xdem")) + [str(surface_file(Path(directory)))]
        jobs = []
        for path in files:
            n_lines = sum(1 for line in open(path, encoding="utf-8") if line.startswith("error"))
            jobs.append((path, SHOTS_LARGE if n_lines > 100_000 else SHOTS_SMALL))
        result = subprocess.run([args.xtim_python, "-c", _XTIM_SNIPPET, json.dumps(jobs), str(args.repeats),
                                 str(args.cpu)], capture_output=True, text=True, cwd=directory, check=True)
        theirs = json.loads(result.stdout)
        ours = time_sdim(jobs, args.repeats)
    slower = []
    rows = []
    print(f"{'file':34} {'step':10} {'shots':>8} {'sdim s':>10} {'xtim s':>10} {'sdim/xtim':>10}")
    for path, shots in jobs:
        name = Path(path).stem
        for step in STEPS:
            a, b = ours[path][step], theirs[path][step]
            ratio = a / b if b > 0 else float("inf")
            rows.append({"file": name, "step": step, "shots": shots if step == "sample" else None,
                         "sdim": a, "xtim": b, "ratio": ratio})
            print(f"{name:34} {step:10} {shots if step == 'sample' else '':>8} {a:10.5f} {b:10.5f} {ratio:10.2f}")
            if a > b:
                slower.append(f"{name} {step}")
    if args.json:
        Path(args.json).write_text(json.dumps({"cpu": args.cpu, "repeats": args.repeats, "rows": rows}, indent=1))
    if slower and not args.no_check:
        print(f"\nsdim is slower than xtim on {len(slower)} of {len(rows)}: " + ", ".join(slower), file=sys.stderr)
        return 1
    print("\nsdim is at least as fast as xtim on every file and step" if not slower else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
