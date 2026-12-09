"""
Tests for benchmarks/bench_sampling.py.

The script lives in the sdim repository around shepherd/, so these tests skip when shepherd is
used outside that checkout. One test runs the script in a new process on small points of both
sweeps, including dimensions where dem.to_lines() refuses. The others load the script as a module
and check how a stage reports a timeout, a MemoryError, a refusal and a blocked value, and the
exponent fit.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import signal
import subprocess
import sys
import time
from dataclasses import replace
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


def test_small_sweeps_fill_every_row(tmp_path):
    bench = _load_script()
    out = tmp_path / "results.json"
    result = _run("--quick", "--distances", "3", "5", "--dimensions", "3", "1000003", "2147483629",
                  "--dimension-L", "3", "--threads", "1", "--json", str(out))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "numba threads 1" in result.stdout
    assert "exponent in L" in result.stdout and "exponent in q" in result.stdout
    results = json.loads(out.read_text())
    assert results["versions"]["numba_threads"] == 1
    distance, dimension = results["sweeps"]
    assert [distance["name"], dimension["name"]] == ["distance", "dimension"]
    assert list(distance["rows"]) == [r.key for r in bench.ROWS]

    def allowed(cell):
        # n/a is allowed (pymatching may be missing, a few frame shots can fall below the timing
        # noise), but it must say why.
        return cell["status"] == "ok" or (cell["status"] == "n/a" and cell["message"])

    for key, row in distance["rows"].items():
        assert all(allowed(c) for c in row["cells"]), (key, row["cells"])
        assert all(c["peak_rss_mb"] > 0 and c["seconds"] >= 0 for c in row["cells"])
    for key in ("operations", "detectors", "mechanisms"):
        assert distance["rows"][key]["exponent"] > 2
        assert dimension["rows"][key]["exponent"] == pytest.approx(0, abs=1e-12)
    assert distance["rows"]["dem_sampler"]["cells"][0]["shots"] > 0

    # Every row but the ones behind dem.to_lines() works at the largest dimensions. to_lines refuses
    # there, and the decoder rows are blocked by it, without running.
    rows = dimension["rows"]
    for key, row in rows.items():
        q3, *large = row["cells"]
        assert allowed(q3), (key, q3)
        if key == "to_lines":
            assert [c["status"] for c in large] == ["refused", "refused"]
            assert all("ValueError" in c["message"] for c in large)
        elif key in ("union_find", "pymatching"):
            assert all(c["status"] in ("blocked", "n/a") for c in large), (key, large)
            assert all("to_lines" in c["message"] or "not installed" in c["message"] for c in large)
        else:
            assert all(allowed(c) for c in large), (key, large)
    assert "refused: ValueError" in result.stdout


@pytest.fixture
def stage_alarm():
    """Installs the script's stage alarm for an in-process stage, and undoes the stage's gc.freeze."""
    if not hasattr(signal, "setitimer"):
        pytest.skip("needs signal.setitimer")
    bench = _load_script()
    previous = signal.signal(signal.SIGALRM, bench._on_alarm)
    try:
        yield bench
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        gc.unfreeze()


def test_stage_statuses(stage_alarm):
    bench = stage_alarm
    case = bench.Case(3, 3, replace(bench.QUICK, time_limit=0.3))

    def stage(measure):
        return bench.run_stage(bench.Row("test", "test row", "s", measure), case)

    start = time.perf_counter()
    cell = stage(lambda c: time.sleep(30))
    assert time.perf_counter() - start < 5
    assert cell["status"] == "timeout" and cell["message"] == "timeout after 0.3 s"

    def raises(error):
        def measure(c):
            raise error
        return measure

    assert stage(raises(MemoryError()))["status"] == "MemoryError"
    cell = stage(raises(ValueError("too many lines")))
    assert (cell["status"], cell["message"]) == ("refused", "ValueError: too many lines")
    assert stage(raises(bench.Skip("nothing to do")))["status"] == "n/a"
    assert stage(raises(KeyError("x")))["status"] == "error"

    cell = stage(lambda c: bench.Measured(2.5, 64))
    assert (cell["status"], cell["value"], cell["shots"]) == ("ok", 2.5, 64)
    assert cell["peak_rss_mb"] > 0

    # A shared value that failed blocks every later row that needs it, and names the first failure.
    cell = stage(lambda c: c.shared("slow step", lambda: time.sleep(30)))
    assert cell["status"] == "timeout"
    for measure in (lambda c: c.shared("slow step", lambda: 1.0),
                    lambda c: c.shared("next step", lambda: c.shared("slow step", lambda: 1.0)),
                    lambda c: c.check("slow step")):
        cell = stage(measure)
        assert cell["status"] == "blocked"
        assert cell["message"] == "needs slow step, which failed in an earlier stage (timeout after 0.3 s)"
    assert stage(lambda c: c.check("other step") or 1.0)["status"] == "ok"


def test_fit_exponent():
    bench = _load_script()
    assert bench.fit_exponent([5, 10, 20], [2, 16, 128]) == pytest.approx(3)
    assert bench.fit_exponent([3, 65537, 2147483629], [1.0, 1.0, 1.0]) == pytest.approx(0)
    assert bench.fit_exponent([5], [1.0]) is None
    assert bench.fit_exponent([5, 5], [1.0, 2.0]) is None
    assert math.isclose(bench.fit_exponent([1, 10, 100], [1, 100, 1000]), 1.5)


def test_time_per_shot_sizes_the_shots():
    bench = _load_script()
    settings = replace(bench.QUICK, target=0.02, repeats=2)
    calls = []

    def run(shots):
        calls.append(shots)
        time.sleep(shots * 1e-4)

    measured = bench.time_per_shot(run, 10_000, settings)
    assert calls[:2] == [8, 8]
    assert measured.shots == calls[-1] and 100 <= measured.shots <= 10_000
    assert measured.value == pytest.approx(100, rel=0.5)
    assert bench.time_per_shot(run, 5, settings).shots == 5
    assert bench.shots_in_budget(replace(settings, budget_mb=1), 8 * 1024) == 128


def test_command_line_errors():
    result = _run("--rows", "no_such_row")
    assert result.returncode == 2
    assert "unknown row key no_such_row" in result.stderr
    result = _run("--list-rows")
    assert result.returncode == 0
    assert [line.split()[0] for line in result.stdout.splitlines()] == [r.key for r in _load_script().ROWS]


def test_registry_rejects_a_duplicate_key():
    bench = _load_script()
    keys = [r.key for r in bench.ROWS]
    assert len(keys) == len(set(keys))
    with pytest.raises(ValueError, match="already registered"):
        bench.row(keys[0], "duplicate", "s")(lambda case: 0.0)
