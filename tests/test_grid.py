"""Tests of the benchmark grid's data, runner and results, which need no other simulator."""

from __future__ import annotations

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
