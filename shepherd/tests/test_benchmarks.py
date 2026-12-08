"""
Smoke test for benchmarks/bench_sampling.py.

The script lives in the sdim repository around shepherd/, so these tests skip when shepherd is
used outside that checkout. They run the script in a new process, in its quick mode with a few
shots, and check that every registered row gets a value or a stated reason for n/a.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "bench_sampling.py"

pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="needs the sdim repository checkout around shepherd/")


def _load_script():
    """The script as a module. Loading it registers the rows and imports neither sdim nor numba."""
    spec = importlib.util.spec_from_file_location("_bench_sampling_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up in sys.modules while the script defines its dataclasses.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, timeout=900)


def test_quick_run_fills_every_row():
    bench = _load_script()
    result = _run("--quick", "--pairs", "3,3", "2,3", "--sampler-shots", "300", "--frame-shots", "20",
                  "--decoder-shots", "20", "--threads", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert "numba threads 1" in out
    lines = out.splitlines()
    head = next(line for line in lines if line.startswith("row "))
    assert head.split()[-4:] == ["q=3", "L=3", "q=2", "L=3"]
    notes = out.split("\n\n")[-1]
    for r in bench.ROWS:
        line = next(line for line in lines if line.startswith(r.label + " "))
        cells = line[len(r.label):].split()
        assert cells[0] == r.unit
        assert len(cells) == 3, line
        for cell, pair in zip(cells[1:], ("q=3 L=3", "q=2 L=3")):
            # n/a is allowed (a few frame shots can fall below the timing noise, pymatching may be
            # missing), but it must come with a reason under the table.
            if cell == "n/a":
                assert f"n/a in {r.label}, {pair}: " in notes
            else:
                assert cell != "error"


def test_rows_option_and_errors():
    result = _run("--quick", "--pairs", "3,3", "--rows", "detectors", "dem_sampler", "--sampler-shots", "300")
    assert result.returncode == 0, result.stdout + result.stderr
    labels = [line.split("  ")[0] for line in result.stdout.splitlines()]
    assert "detectors" in labels and "DEM sampler (compile_sampler, int64)" in labels
    assert "union-find decoder" not in labels

    result = _run("--rows", "no_such_row")
    assert result.returncode == 2
    assert "unknown row key no_such_row" in result.stderr

    # q = 4 is not prime, so the DEM rows fail: the table shows error and the script exits with 1.
    result = _run("--quick", "--pairs", "4,3", "--rows", "detectors")
    assert result.returncode == 1
    assert "error in detectors, q=4 L=3: " in result.stdout


def test_registry_rejects_a_duplicate_key():
    bench = _load_script()
    keys = [r.key for r in bench.ROWS]
    assert len(keys) == len(set(keys))
    with pytest.raises(ValueError, match="already registered"):
        bench.row(keys[0], "duplicate", "s")(lambda case: 0.0)
