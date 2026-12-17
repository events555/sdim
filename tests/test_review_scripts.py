"""
benchmarks/compare/review/run_cells.sh times single cells through bench_cells.py. Every cell it lists
must be a circuit that the comparison's Spec accepts, and the sweep must stop when a cell is refused
or a run fails, rather than leave the cell out of its output.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REVIEW = Path(__file__).resolve().parent.parent / "benchmarks" / "compare" / "review"

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="bash scripts for Linux hosts"),
    pytest.mark.skipif(not REVIEW.is_dir(), reason="needs the benchmarks directory of a checkout"),
    pytest.mark.skipif(shutil.which("bash") is None or shutil.which("taskset") is None
                       or not hasattr(os, "sched_getaffinity"), reason="needs bash, taskset and os.sched_getaffinity"),
]


def _cells():
    text = (REVIEW / "run_cells.sh").read_text()
    match = re.search(r"^CELLS=\((.*)\)$", text, re.M)
    assert match, "run_cells.sh lists its cells in CELLS=(...)"
    return re.findall(r'"([^"]+)"', match.group(1))


def _check(code, L):
    return subprocess.run([sys.executable, "-P", str(REVIEW / "bench_cells.py"), "--check", code, str(L)],
                          capture_output=True, text=True)


def test_every_listed_cell_is_a_valid_spec():
    cells = _cells()
    assert cells
    for cell in cells:
        code, L = cell.split()
        result = _check(code, L)
        assert result.returncode == 0, f"{cell}: {result.stderr}"
        family = "repetition" if code == "repetition" else "surface"
        assert f"family='{family}'" in result.stdout and f"L={L}," in result.stdout
        assert ("rotated=False" in result.stdout) == (code == "unrotated")


def test_unknown_code_is_refused():
    result = _check("hexagonal", 3)
    assert result.returncode != 0
    assert "unknown code 'hexagonal'" in result.stderr


def _stub(path, fail_runs):
    """A python stand-in: --check goes to the real interpreter, a timed run prints a line or fails."""
    run = "exit 1" if fail_runs else 'echo "{\\"tool\\": \\"$3\\"}"'
    path.write_text("#!/bin/bash\n"
                    f'if [ "$3" = "--check" ]; then exec "{sys.executable}" "$@"; fi\n'
                    + run + "\n")
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize("fail_runs", [False, True])
def test_sweep_stops_on_a_failed_run(tmp_path, fail_runs):
    py = _stub(tmp_path / "python", fail_runs)
    out = tmp_path / "out.jsonl"
    cpu = str(min(os.sched_getaffinity(0)))  # run_cells.sh pins core 2 by default, which may not exist here
    result = subprocess.run(["bash", str(REVIEW / "run_cells.sh"), str(out)], capture_output=True, text=True,
                            env={"PATH": "/usr/bin:/bin", "SDIM_PY": py, "XTIM_PY": py, "STIM_PY": py,
                                 "CELLS_CPU": cpu})
    if fail_runs:
        assert result.returncode == 1
        assert "run_cells.sh: failed: sdim frame_sample rotated 9" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        # 19 runs per repetition, two repetitions per cell.
        assert len(out.read_text().splitlines()) == 19 * 2 * len(_cells())
