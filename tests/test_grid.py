"""Tests of the benchmark grid's data, runner and results, which need no other simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

GRID = Path(__file__).resolve().parents[1] / "benchmarks" / "grid"
if not GRID.is_dir():
    pytest.skip("the benchmark grid is not part of this install", allow_module_level=True)
sys.path.append(str(GRID))
sys.path.append(str(GRID.parent / "compare"))

import cells  # noqa: E402
from circuits import Spec  # noqa: E402


@pytest.fixture(autouse=True)
def grid_first(monkeypatch):
    """benchmarks/compare has a run.py too, and other tests leave that folder first on the path."""
    monkeypatch.syspath_prepend(str(GRID))
    sys.modules.pop("run", None)
    yield
    sys.modules.pop("run", None)


def test_cells_cover_every_step_batch_and_output_once():
    got = cells.cells(["rot-d5"])
    assert len(got) == len(set(got))
    steps = [s for _, s, _, _ in got]
    assert set(steps) == set(cells.STEPS) - set(cells.LOOP_STEPS)
    for step in cells.SHOT_STEPS:
        sizes = {b for _, s, b, _ in got if s == step}
        assert sizes == set(cells.BATCHES)
    for step in cells.OUTPUT_STEPS:
        assert [o for _, s, b, o in got if s == step and b == 1] == ["packed", "default"]


def test_loop_steps_are_on_loop_circuits_only():
    for name, circuit in cells.CIRCUITS.items():
        steps = {s for _, s, _, _ in cells.cells([name])}
        assert bool(steps & set(cells.LOOP_STEPS)) == ("loop" in circuit["sets"]), name
        Spec(**circuit["spec"])


def test_section1_names_cells_that_exist():
    for name, step, output, value, others in cells.SECTION1:
        assert name in cells.circuits_of("section1")
        assert step in cells.CIRCUITS[name]["steps"]
        assert (output is not None) == (step in cells.OUTPUT_STEPS)
        assert value > 0 and all(v > 0 for v in others.values())


def test_loop_text_is_the_flat_circuit():
    stim = pytest.importorskip("stim")
    from circuits import build, to_stim_text
    from loops import loop_text
    for spec in (Spec("surface", 3, rounds=100), Spec("surface", 3, rounds=4, noise="biased"),
                 Spec("surface", 5, rounds=7, noise="dep1"), Spec("repetition", 9)):
        text = loop_text(spec)
        assert "REPEAT" in text
        assert stim.Circuit(text).flattened() == stim.Circuit(to_stim_text(build(spec))).flattened()
    assert "REPEAT" not in loop_text(Spec("surface", 3, rounds=3))


FAKE_TOOL = '''
from api import Case, NotSupported
NAME, PYTHON_ENV, REFERENCE = "fake", ("GRID_PYTHON_FAKE",), False

def versions(args):
    return {"fake": "1"}

class Runner:
    def __init__(self, ir, spec, args):
        self.prepared = 0

    def build(self, batch, output):
        return Case(lambda: None)

    def dem(self, batch, output):
        seen = set()

        def prepare():
            self.prepared += 1
            return self.prepared

        def run(n):
            assert n not in seen, "an input was used twice"
            seen.add(n)

        return Case(run, prepare)

    def frame_sample(self, batch, output):
        if output != "default":
            raise NotSupported("one form only")
        return Case(lambda: b"x" * batch)

    def decode(self, batch, output):
        raise ValueError("broken")

    def one_shot(self, batch, output):
        import os
        os._exit(3)
'''


def _job(steps, **kw):
    spec = cells.CIRCUITS["quick-rot-d3"]["spec"]
    return {"spec": spec, "mode": "warm", "repeats": 3, "seed": 1, "threads": 1, "max_gb": 1.0,
            "repo": str(GRID.parents[1]), "cells": steps, **kw}


@pytest.fixture
def fake_tool(tmp_path):
    path = tmp_path / "fake.py"
    path.write_text(FAKE_TOOL)
    return path


def test_a_new_tool_is_one_file(fake_tool):
    import run
    steps = [("build", None, None), ("dem", None, None), ("frame_sample", 64, "default"),
             ("frame_sample", 64, "packed"), ("read", None, None), ("decode", 64, None),
             ("one_shot", None, None), ("build", None, None)]
    records, hello = run.run_worker(sys.executable, fake_tool, _job(steps), timeout=60)
    assert hello["versions"] == {"fake": "1"}
    status = [r["status"] for r in records]
    assert status == ["ok", "ok", "ok", "not supported", "not supported", "error", "crashed", "ok"]
    build, dem, sample = records[:3]
    assert build["unit"] == "s/call" and len(build["values"]) == 3 and build["calls"] > 1
    assert dem["calls"] > 1
    assert sample["unit"] == "s/shot" and sample["shots"] == 64


def test_first_mode_times_one_call_and_large_outputs_are_left_out(fake_tool):
    import run
    steps = [("frame_sample", 1024, "default")]
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, mode="first"), timeout=60)
    assert records[0]["status"] == "ok" and len(records[0]["values"]) == 1
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, max_gb=1e-9), timeout=60)
    assert records[0]["status"] == "too large"


def test_the_second_order_is_the_reverse():
    import run
    names = list(run.tools())
    assert names[0] == "sdim" and {"stim", "pymatching", "xtim", "quickqudits"} <= set(names)
    assert run.run_order(names, 0) == names
    assert run.run_order(names, 1) == names[::-1]


def _results(path, rows):
    """A results file of made-up timings: (tool, step, batch, output, order, values or a status)."""
    lines = [{"event": "versions", "tool": "sdim", "versions": {"sdim": "x"}}]
    for tool, step, batch, output, order, values in rows:
        cell = {"event": "cell", "tool": tool, "circuit": "rot-d5", "step": step, "batch": batch,
                "output": output, "mode": "warm", "order": order, "threads": 1}
        if isinstance(values, str):
            cell.update(status=values, reason="made up")
        else:
            cell.update(status="ok", values=values)
        lines.append(cell)
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    return str(path)


def _both(tool, step, values, other_order=None, batch=None, output=None):
    return [(tool, step, batch, output, 0, values), (tool, step, batch, output, 1, other_order or values)]


def test_win_table_rule(tmp_path):
    import results
    import wins
    rows = (
        # A median 3 percent faster in both orders is a win; the outlier does not count.
        _both("sdim", "build", [0.97, 0.9, 0.97, 0.97, 9.0]) + _both("stim", "build", [1.0] * 5)
        # 2 percent faster is a tie.
        + _both("sdim", "dem", [0.98]) + _both("stim", "dem", [1.0])
        # Won in one order only: a tie.
        + _both("sdim", "frame_setup", [0.5], [1.5]) + _both("stim", "frame_setup", [1.0])
        # Slower in both orders.
        + _both("sdim", "dem_setup", [2.0]) + _both("stim", "dem_setup", [1.0])
        # sdim fails where the other tool has a time.
        + _both("sdim", "decoder_setup", "timeout") + _both("pymatching", "decoder_setup", [1.0])
        # Neither a tool that cannot run a cell nor one that failed makes a row.
        + _both("sdim", "one_shot", [1.0]) + _both("stim", "one_shot", "not supported")
        # One order only.
        + [("sdim", "read", None, None, 0, [1.0]), ("stim", "read", None, None, 0, [9.0])]
        # sdim's default output is held against the other's fastest form, its packed one against packed.
        + _both("sdim", "frame_sample", [3.0], batch=64, output="default")
        + _both("sdim", "frame_sample", [1.0], batch=64, output="packed")
        + _both("stim", "frame_sample", [4.0], batch=64, output="default")
        + _both("stim", "frame_sample", [2.0], batch=64, output="packed")
        + _both("xtim", "frame_sample", "not supported", batch=64, output="default")
        + _both("xtim", "frame_sample", [5.0], batch=64, output="packed")
    )
    data = results.load(_results(tmp_path / "r.jsonl", rows))
    got = {(r["step"], r["output"], r["tool"]): r["verdict"] for r in wins.table(data)}
    assert got == {
        ("build", None, "stim"): "win",
        ("dem", None, "stim"): "tie",
        ("frame_setup", None, "stim"): "tie",
        ("dem_setup", None, "stim"): "loss",
        ("decoder_setup", None, "pymatching"): "failed",
        ("read", None, "stim"): "one order",
        ("frame_sample", "default", "stim"): "loss",
        ("frame_sample", "default", "xtim"): "win",
        ("frame_sample", "packed", "stim"): "win",
        ("frame_sample", "packed", "xtim"): "win",
    }
    text = wins.report(data)
    assert "## Rows that are not won (6 of 10)" in text
    assert "timeout: made up" in text


def test_later_lines_replace_earlier_ones(tmp_path):
    import results
    rows = [("sdim", "build", None, None, 0, [1.0]), ("sdim", "build", None, None, 0, [2.0])]
    data = results.load(_results(tmp_path / "r.jsonl", rows))
    assert [results.median(c) for c in data["cells"].values()] == [2.0]


def test_memory_rows_and_thread_scaling(tmp_path):
    import results
    import wins
    lines = []
    for tool, mode, threads, seconds, peak in (
            ("sdim", "first", 1, 1.0, 200.0), ("stim", "first", 1, 2.0, 100.0),
            ("sdim", "warm", 1, 4.0, 900.0), ("sdim", "warm", 4, 1.0, 900.0)):
        for order in (0, 1):
            lines.append({"event": "cell", "tool": tool, "circuit": "rot-d5", "step": "dem", "batch": None,
                          "output": None, "mode": mode, "order": order, "threads": threads, "status": "ok",
                          "values": [seconds], "peaks": [peak]})
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    data = results.load(str(path))
    got = {(r["mode"], r["tool"]): r["verdict"] for r in wins.table(data)}
    assert got == {("first", "stim"): "win", ("memory", "stim"): "loss"}
    assert [row[-2:] for row in wins.scaling(data)] == [(4, 4.0)]
    text = wins.report(data)
    assert "200 MiB" in text and "## Thread scaling" in text
    none = wins.report(results.load(str(_results(tmp_path / "n.jsonl", _both("sdim", "build", [1.0])))))
    assert "Peak memory: not measured" in none and "Thread scaling: not measured" in none


def test_peak_memory_is_recorded_on_linux(fake_tool):
    import run
    records, _ = run.run_worker(sys.executable, fake_tool, _job([("frame_sample", 1 << 25, "default")]),
                                timeout=60)
    if sys.platform != "linux":
        assert "peaks" not in records[0]
    else:
        assert records[0]["added"][0] > 25


def test_speed_check_flags_a_planted_slowdown():
    import speedcheck
    cell = ("rot-d11", "dem_sample", 1024, "packed", "stim")
    assert speedcheck.name_of(cell) == "rot-d11/dem_sample/1024/packed"
    data = {"cells": {}}
    for order in (0, 1):
        for tool, seconds in (("sdim", 1.5), ("stim", 4.0)):
            data["cells"][(tool, "rot-d11", "dem_sample", 1024, "packed", "warm", order, 1)] = {
                "status": "ok", "values": [seconds]}
    now = speedcheck.ratios(data, cell)
    assert now == [0.375, 0.375]
    # The baseline was 0.25: sdim is now 1.5 times slower against the same Stim.
    assert speedcheck.judge(now, 0.25) == "slow"
    assert speedcheck.judge(now, 0.35) == "ok"
    # One order alone is noise, a runner that slows both tools changes no ratio.
    assert speedcheck.judge([0.375, 0.26], 0.25) == "ok"
    assert speedcheck.judge([0.25, 0.25], 0.25) == "ok"
    assert speedcheck.judge([None, 0.375], 0.25) == "not measured"
    assert speedcheck.judge(now, None) == "new"


def test_speed_baseline_covers_the_checked_cells():
    import speedcheck
    ratios = json.loads(speedcheck.BASELINE.read_text())["ratios"]
    assert set(ratios) == {speedcheck.name_of(c) for c in speedcheck.CELLS}
