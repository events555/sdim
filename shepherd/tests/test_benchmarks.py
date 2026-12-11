"""
Tests for benchmarks/bench_sampling.py.

The script lives in the sdim repository around shepherd/, so these tests skip when shepherd is
used outside that checkout. Two tests run the script in a new process: on small points of both
sweeps, including dimensions where dem.to_lines() refuses, and on a stage that runs past its time
limit. The others load the script as a module and check how a stage reports a MemoryError, a
refusal and a blocked value, how shots are sized, and the exponent fit.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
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
    # The first run after an install compiles numba kernels, which can take longer than --quick's
    # 5 s per stage, so this run allows 300 s.
    result = _run("--quick", "--distances", "3", "5", "--dimensions", "3", "1000003", "2147483629",
                  "--dimension-L", "3", "--threads", "1", "--time-limit", "300", "--above-threshold",
                  "--json", str(out))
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

    # Every row but dem.to_lines(), union-find on lines and pymatching_keppens works at the
    # largest dimensions: the other decoders resolve their edges to "generators" there and do not
    # need to_lines, which refuses. pymatching_keppens has a node per detector and value, and its
    # cap refuses.
    rows = dimension["rows"]
    has_pymatching = importlib.util.find_spec("pymatching") is not None
    for key, row in rows.items():
        q3, *large = row["cells"]
        assert allowed(q3), (key, q3)
        if key == "pymatching_keppens" and not has_pymatching:
            # Without PyMatching the row has nothing to measure, so it never gets to refuse.
            assert [c["status"] for c in large] == ["n/a", "n/a"]
        elif key in ("to_lines", "pymatching_keppens"):
            assert [c["status"] for c in large] == ["refused", "refused"]
            assert all("ValueError" in c["message"] for c in large)
        elif key == "union_find_lines":
            assert [c["status"] for c in large] == ["blocked", "blocked"]
            assert all(c["message"].startswith("needs dem.to_lines()") for c in large)
        else:
            assert all(allowed(c) for c in large), (key, large)
    assert "refused: ValueError" in result.stdout


def test_parent_stops_a_slow_stage(tmp_path):
    # dem.to_lines() at q = 65537 runs for tens of seconds in a numba kernel. The parent stops the
    # process at the time limit, and the next row runs in a new process. The first run fills
    # numba's cache, so that building the DEM fits in the short limit of the second.
    args = ("--sweeps", "dimension", "--dimensions", "65537", "--dimension-L", "3")
    assert _run(*args, "--rows", "to_generator_lines", "--time-limit", "300").returncode == 0
    out = tmp_path / "results.json"
    start = time.perf_counter()
    result = _run(*args, "--rows", "to_lines", "to_generator_lines", "--time-limit", "2", "--json", str(out))
    assert result.returncode == 0, result.stdout + result.stderr
    assert time.perf_counter() - start < 60
    rows = json.loads(out.read_text())["sweeps"][0]["rows"]
    (lines,) = rows["to_lines"]["cells"]
    assert (lines["status"], lines["message"]) == ("timeout", "timeout after 2 s")
    assert 1.9 < lines["seconds"] < 10 and lines["peak_rss_mb"] > 0
    (generator_lines,) = rows["to_generator_lines"]["cells"]
    assert generator_lines["status"] == "ok"


@pytest.fixture
def bench():
    """The script as a module. Undoes the gc.freeze of the stages run in this process."""
    try:
        yield _load_script()
    finally:
        gc.unfreeze()


def test_stage_statuses(bench):
    events = []
    case = bench.Case(3, 3, bench.QUICK, failures={"old step": ["first step", "timeout after 5 s"]},
                      events=lambda event, name: events.append((event, name)))

    def stage(measure):
        return bench.run_stage(bench.Row("test", "test row", "s", measure), case)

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
    assert cell["peak_rss_mb"] > 0 and cell["seconds"] >= 0
    assert stage(lambda c: c.shared("value", lambda: 7.0))["value"] == 7.0
    assert stage(lambda c: c.shared("value", lambda: 8.0))["value"] == 7.0

    # A shared value that failed blocks every later row that needs it, and names the first failure.
    cell = stage(lambda c: c.shared("slow step", lambda: raises(ValueError("too slow"))(c)))
    assert cell["status"] == "refused"
    for measure in (lambda c: c.shared("slow step", lambda: 1.0),
                    lambda c: c.shared("next step", lambda: c.shared("slow step", lambda: 1.0)),
                    lambda c: c.check("slow step"),
                    lambda c: c.check("next step")):
        cell = stage(measure)
        assert cell["status"] == "blocked"
        assert cell["message"] == "needs slow step, which failed in an earlier stage (ValueError: too slow)"
    assert stage(lambda c: c.check("other step") or 1.0)["status"] == "ok"

    # Failures from an earlier process of the point block in the same way.
    cell = stage(lambda c: c.shared("old step", lambda: 1.0))
    assert cell["message"] == "needs first step, which failed in an earlier stage (timeout after 5 s)"
    # The parent learns from the events which values a stage it stops was building.
    assert events[:2] == [("building", "value"), ("built", "value")]
    assert ("building", "next step") in events and ("built", "next step") in events


def test_run_point_restarts_after_a_stopped_stage(bench, monkeypatch):
    calls = []

    def ok(key):
        return {"key": key, "status": "ok", "value": 1.0, "shots": None, "seconds": 0.1, "peak_rss_mb": 300.0}

    def fake_run_process(q, L, settings, rows, failures, env, label):
        calls.append(([r.key for r in rows], {k: list(v) for k, v in failures.items()}))
        if len(calls) == 1:
            # Stopped in the to_lines stage while it built the DEM inside dem.to_lines().
            return bench.ProcessRun({"numba_threads": 4}, {"circuit": ok("circuit")}, stage="to_lines",
                                    building=["dem.to_lines()", "DEM build"], timed_out=True, seconds=5.0,
                                    peak_rss_mb=900.0)
        if len(calls) == 2:
            # Ended on its own in the next stage.
            return bench.ProcessRun({}, {}, stage="union_find", building=[], returncode=-11, seconds=0.5)
        # Ended before its first stage.
        return bench.ProcessRun({}, {}, building=[], returncode=1)

    monkeypatch.setattr(bench, "run_process", fake_run_process)
    rows = [r for r in bench.ROWS if r.key in ("circuit", "to_lines", "union_find", "pymatching")]
    hello, cells = bench.run_point(3, 5, replace(bench.QUICK, time_limit=5), rows, {}, "[test]")
    assert hello == {"numba_threads": 4}
    reason = "timeout after 5 s"
    assert calls == [(["circuit", "to_lines", "union_find", "pymatching"], {}),
                     (["union_find", "pymatching"], {"dem.to_lines()": ["DEM build", reason],
                                                    "DEM build": ["DEM build", reason]}),
                     (["pymatching"], {"dem.to_lines()": ["DEM build", reason],
                                       "DEM build": ["DEM build", reason]})]
    assert cells["circuit"]["status"] == "ok"
    assert cells["to_lines"] == {"key": "to_lines", "status": "timeout", "message": reason, "seconds": 5.0,
                                 "peak_rss_mb": 900.0}
    assert (cells["union_find"]["status"], cells["union_find"]["message"]) == (
        "crashed", "the process ended with status -11")
    assert cells["pymatching"] == {"key": "pymatching", "status": "not run",
                                   "message": "the point's process ended with status 1 before this stage"}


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


def test_auto_itemsize_matches_the_sampler():
    bench = _load_script()
    np = pytest.importorskip("numpy")
    from sdim.dem import DetectorErrorModel
    from sdim.circuit import Circuit
    for q in (3, 256, 257, 65536, 65537, 2147483629):
        circuit = Circuit(2, q)
        circuit.add_gate("N1", 0, prob=0.5)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        sampler = DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False).compile_sampler(
            seed=1, dtype="auto")
        assert bench.auto_itemsize(q) == np.dtype(sampler.dtype).itemsize, q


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
