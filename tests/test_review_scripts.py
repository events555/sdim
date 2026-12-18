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


def test_r5_final_reports_a_cell_without_a_t31_result(tmp_path):
    """r5_final.py keeps a cell that has a b17 result and no t31 result, marked missing, and the rest of the table."""
    import json
    rows = [
        {"tool": "sdim", "venv": "b17", "step": "frame_sample", "key": "rotated-L3", "result": {"median": 2.0}},
        {"tool": "sdim", "venv": "t31", "step": "dem_sample", "key": "rotated-L3", "result": {"median": 1.0}},
        {"tool": "sdim", "venv": "b17", "step": "dem_sample", "key": "rotated-L3", "result": {"median": 2.0}},
        {"tool": "stim", "step": "frame_sample", "key": "rotated-L3", "result": {"median": 0.5}},
    ]
    path = tmp_path / "cells.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = subprocess.run([sys.executable, str(REVIEW / "r5_final.py"), str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(line.startswith("frame_sample | rotated-L3 | - | missing | 2 | - | - [0.5]") for line in lines), lines
    assert any(line.startswith("dem_sample | rotated-L3 | - | 1 | 2 | 0.500") for line in lines), lines


def test_r5_final_matches_fast_cells_with_the_competitors(tmp_path):
    """r5_final.py: sdim's fast option (flag F) has no competitor counterpart, so a fast cell is compared
    with the competitors' cell of the same step and key."""
    import json
    rows = [
        {"tool": "sdim", "venv": "t31", "step": "dem_sample", "key": "k", "fast": True, "result": {"median": 1.0}},
        {"tool": "sdim", "venv": "t31", "step": "dem_sample", "key": "k", "result": {"median": 3.0}},
        {"tool": "stim", "step": "dem_sample", "key": "k", "result": {"median": 2.0}},
        {"tool": "xtim", "step": "dem_sample", "key": "k", "result": {"median": 2.0}},
    ]
    path = tmp_path / "cells.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = subprocess.run([sys.executable, str(REVIEW / "r5_final.py"), str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(line.startswith("dem_sample | k | F | 1 | - | - | 0.500 [2] | 0.500 [2] | -") for line in lines), lines
    assert any(line.startswith("dem_sample | k | - | 3 | - | - | 1.500 [2] | 1.500 [2] | -") for line in lines), lines
