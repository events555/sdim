"""
The decoder in the loop on the operator model of an xdem file (`operator_model(read_xdem(text))`, q = 2).

tests/testdata/xtim/xdem_loop.json (tests/testdata/xtim/make_xdem_loop.py) holds xtim's loop on stored xdem
files: 1000 shots per file with their fired lines, a hypothesis per shot (the genie, or the genie with a
line added or dropped), xtim's status, its score under "none", "r2b" and "optimal" for the genie and the
hypothesis, and the counters of each call. The checks, per file:

  * `r2b_available`, `num_gauge`, `num_hidden` and `invisible_residues` of the operator model read from the
    file are xtim's,
  * the shots run through `MagicLoop`: the status (the space of observable values left open given the
    detectors) is xtim's on every shot, and so are the score of every shot and the counters of every call,
  * where sdim builds the operator model of the file's circuit (no FEEDBACK at q = 2 yet), the same shots,
    mapped to its rows through xtim's provenance, give the same status, scores and counters there too.
"""
from __future__ import annotations

import itertools
import json
import pathlib

import numpy as np
import pytest

from sdim import magic
from sdim.magic import Hypothesis

from .test_magic_corrections_xtim import rows_of_lines

XDEM = pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem"
DATA = json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem_loop.json").read_text())
FILES = sorted(DATA["files"])
RULES = {"none": "frame", "r2b": "r2b", "optimal": "optimal"}
COUNTERS = ("lines_applied", "lines_withheld", "lines_coin_after", "lines_lossy", "lines_outside")


def hypothesis(per_shot: list) -> Hypothesis:
    """A `Hypothesis` from per-shot dicts {row: coefficient}."""
    ptr, row, coef = [0], [], []
    for rows in per_shot:
        for r, c in sorted(rows.items()):
            row.append(r)
            coef.append(c)
        ptr.append(len(row))
    return Hypothesis(np.array(ptr, dtype=np.int64), np.array(row, dtype=np.int64), np.array(coef, dtype=np.int64))


def span(rows, n: int) -> set:
    """The span over GF(2) of vectors of length n, as tuples."""
    out = set()
    for picks in itertools.product((0, 1), repeat=len(rows)):
        v = [0] * n
        for pick, row in zip(picks, rows):
            if pick:
                v = [(a + b) % 2 for a, b in zip(v, row)]
        out.add(tuple(v))
    return out


def check_loop(loop, stored: dict, true_rows: list, hyp_rows: list) -> None:
    """Scores the stored shots on `loop` and compares the status, the scores and the counters with xtim's."""
    det = np.array(stored["dets"], dtype=np.int64).reshape(len(true_rows), loop.num_detectors)
    obs = np.array(stored["obs"], dtype=np.int64).reshape(len(true_rows), loop.num_observables)
    status = loop._status_of(det, obs, hypothesis(true_rows))
    no = loop.num_observables
    for k in range(len(det)):
        mine = [[row.get(j, 0) % 2 for j in range(no)] for row in (status.open[k] or [])]
        assert span(mine, no) == span(stored["cspaces"][stored["cspace"][k]], no), k
    for key, theirs in stored["scores"].items():
        corr, name = key.split("/")
        before = loop.counters()
        got = loop.score(status, hypothesis=hypothesis(true_rows if name == "genie" else hyp_rows),
                         correction=RULES[corr])
        after = loop.counters()
        wrong = np.flatnonzero(np.abs(got - np.array(theirs)) > 1e-12)
        assert not len(wrong), (key, wrong[:5].tolist())
        assert {c: after[c] - before[c] for c in COUNTERS} == stored["counters"][key], key


@pytest.mark.parametrize("name", FILES)
def test_the_loop_of_an_xdem_file_is_xtims(name):
    stored = DATA["files"][name]
    op = magic.operator_model(magic.read_xdem((XDEM / f"{name}.xdem").read_text()))
    assert op.r2b_available[0] == stored["r2b"][0]
    assert (op.num_gauge, op.num_hidden, op.invisible_residues) == (
        stored["num_gauge"], stored["num_hidden"], stored["invisible_residues"])
    loop = magic.compile_loop(op, seed=1)
    check_loop(loop, stored, [{j: 1 for j in f} for f in stored["fired"]], [{j: 1 for j in h} for h in stored["hyps"]])


@pytest.mark.parametrize("name", FILES)
def test_the_loop_of_the_circuit_agrees_on_the_same_shots(name):
    from sdim.stim_io import from_stim

    stored = DATA["files"][name]
    text = (XDEM / f"{name}.stim").read_text()
    try:
        op = magic.operator_model(from_stim(text), merge=False)
    except magic.MagicCircuitError as exc:
        pytest.skip(f"sdim has no operator model of this circuit yet: {exc}")
    assert stored["prov"] is not None
    assert op.r2b_available[0] == stored["r2b"][0]
    rows_of = rows_of_lines(text, op, stored["prov"])
    check_loop(magic.compile_loop(op, seed=1), stored, [rows_of(f) for f in stored["fired"]],
               [rows_of(h) for h in stored["hyps"]])


def test_a_loop_from_a_file_samples_scores_and_corrects():
    """compile_loop takes the operator model of a file: the sampler, the genie and the export all run."""
    op = magic.operator_model(magic.read_xdem((XDEM / "toy2obs.xdem").read_text()))
    assert op.canonical[0] is None and op.tc == magic.read_xdem((XDEM / "toy2obs.xdem").read_text()).tc
    loop = magic.compile_loop(op, seed=3)
    det, obs, status = loop.sample(3000)
    genie = loop.score(status, hypothesis=status.faults, correction="optimal")
    assert genie.min() == 1.0
    frame = loop.score(status, hypothesis=status.faults, correction="frame")
    assert frame.mean() < 1.0
    export = loop.correction(status, hypothesis=status.faults, correction="optimal")
    assert export.predictions.shape == (3000, loop.num_observables)
