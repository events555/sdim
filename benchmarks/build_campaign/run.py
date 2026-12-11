"""
Runs cell.py over every build cell of benchmarks/COMPARISON.md, and pipeline.py over a grid.

Each cell runs in a fresh process and appends one JSON line to `--out`. sdim is timed in each
checkout given with `--root` (this repository by default), so a checkout of the integration branch
and a working copy can be compared on one machine in one run. Each tool runs under the Python of
its own environment. A tool without one is left out.

The cells are those of COMPARISON.md:

- stim: dep noise, rotated distances 3 to 21, unrotated 3 to 17, repetition 3 to 101, at q = 2.
- xtim: dep and biased noise, rotated 3 to 19, unrotated 3 to 13, repetition 3 to 81, at q = 2.
- QuickQudits: dep1 noise with fresh ancillas, at q = 3 for rotated 3 to 13, repetition 3 to 25 and
  unrotated 3 to 7, and at rotated distance 5 for q = 5 to 2147483629. QuickQudits is not run at
  q >= 65537, where its dense noise tables do not fit in memory.

Example:
    python benchmarks/build_campaign/run.py cells --root ../sdim-test --root . \\
        --python-sdim python3.12 --python-stim python3.12 \\
        --python-xtim /path/to/venv-xtim/bin/python --python-quickqudits /path/to/venv-qq/bin/python
    python benchmarks/build_campaign/run.py pipeline --root ../sdim-test --root . \\
        --python-sdim python3.12 --python-sdim python3.13
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPOSITORY = os.path.dirname(os.path.dirname(HERE))


def stim_cells():
    cells = [("surface", n, 2, [], "dep") for n in (3, 5, 7, 9, 11, 13, 15, 17, 21)]
    cells += [("surface", n, 2, ["--unrotated"], "dep") for n in (3, 5, 7, 9, 11, 13, 15, 17)]
    cells += [("repetition", n, 2, [], "dep") for n in (3, 5, 9, 17, 33, 65, 101)]
    return cells


def xtim_cells():
    cells = []
    for noise in ("dep", "biased"):
        cells += [("surface", n, 2, [], noise) for n in (3, 5, 7, 9, 11, 13, 15, 17, 19)]
        cells += [("surface", n, 2, ["--unrotated"], noise) for n in (3, 5, 7, 9, 11, 13)]
        cells += [("repetition", n, 2, [], noise) for n in (3, 9, 27, 81)]
    return cells


def quickqudits_cells():
    fresh = ["--fresh-ancillas"]
    cells = [("surface", n, 3, fresh, "dep1") for n in (3, 5, 7, 9, 11, 13)]
    cells += [("repetition", n, 3, fresh, "dep1") for n in (3, 5, 9, 13, 17, 25)]
    cells += [("surface", n, 3, fresh + ["--unrotated"], "dep1") for n in (3, 5, 7)]
    cells += [("surface", 5, q, fresh, "dep1")
              for q in (5, 7, 11, 13, 31, 127, 257, 1031, 65537, 1000003, 2147483629)]
    return cells


def run(command, out):
    result = subprocess.run(command, capture_output=True, text=True)
    line = result.stdout.strip().splitlines()[-1] if result.returncode == 0 and result.stdout.strip() else None
    if line is None:
        line = '{"failed": %r, "stderr": %r}' % (" ".join(command), result.stderr[-500:])
    with open(out, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("cells", "pipeline"))
    ap.add_argument("--root", action="append", help="an sdim checkout to time (repeatable; default: this one)")
    ap.add_argument("--python-sdim", action="append", help="Python with sdim's dependencies (repeatable)")
    ap.add_argument("--python-stim", action="append", default=[], help="Python with stim (repeatable)")
    ap.add_argument("--python-xtim")
    ap.add_argument("--python-quickqudits")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--out", default="build_campaign.jsonl")
    args = ap.parse_args()
    roots = [os.path.abspath(r) for r in (args.root or [REPOSITORY])]
    sdim_pythons = args.python_sdim or [sys.executable]
    cell = os.path.join(HERE, "cell.py")

    if args.what == "pipeline":
        for python in sdim_pythons:
            for q in (2, 3):
                for distance in (5, 11, 21):
                    for root in roots:
                        run([python, os.path.join(HERE, "pipeline.py"), "--root", root, "--q", str(q),
                             "--distance", str(distance)], args.out)
        return

    def cell_command(python, tool, family, distance, q, flags, noise, root=REPOSITORY):
        return [python, cell, tool, family, str(distance), "--q", str(q), "--noise", noise,
                "--repeats", str(args.repeats), "--root", root] + flags

    groups = [(stim_cells(), [("stim", p) for p in args.python_stim], sdim_pythons)]
    if args.python_xtim:
        groups.append((xtim_cells(), [("xtim", args.python_xtim)], sdim_pythons))
    if args.python_quickqudits:
        groups.append((quickqudits_cells(), [("quickqudits", args.python_quickqudits)], sdim_pythons))
    for cells, others, pythons in groups:
        for family, distance, q, flags, noise in cells:
            for python in pythons:
                for root in roots:
                    run(cell_command(python, "sdim", family, distance, q, flags, noise, root), args.out)
            for tool, python in others:
                if tool == "quickqudits" and q >= 65537:
                    continue
                run(cell_command(python, tool, family, distance, q, flags, noise), args.out)


if __name__ == "__main__":
    main()
