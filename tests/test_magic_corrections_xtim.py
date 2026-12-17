"""
The decoder in the loop at q = 2 against xtim's `XdemSampler` (section 20.6 of `sdim/tableau/MAGIC.md`).

tests/testdata/xtim/corrections.json holds, for small noisy qubit circuits with T gates, xtim's
infidelity of the zero decoder (with and without post-selection on every detector) and the mean pass
of the genie under each correction ("none", "r2b", "optimal"), each with its standard error, from
4 000 000 shots (tests/testdata/xtim/make_corrections.py). sdim reads the same Stim text with
`sdim.stim_io.from_stim`, samples its own shots with `MagicLoop` and must agree within 5 standard
errors. Where xtim's genie passes every shot, sdim's must too.

`r2b_available` agrees except on "check_late". There a depolarizing channel sits between t_c and a
T layer that its T_DAG layer undoes. xtim multiplies the diagonal gates on each qubit before it
makes axes, so in its file that layer is gone and the late faults shift no late axis. sdim keeps
both layers as axes, the late faults shift them, and r2b is refused. The scores do not depend on it.

With `SDIM_XTIM_PYTHON` set, the live test samples xtim again with another seed.
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from sdim import magic
from sdim.stim_io import from_stim

from ._xtim import run_xtim

DATA = json.loads((pathlib.Path(__file__).parent / "testdata" / "xtim" / "corrections.json").read_text())
CIRCUITS = sorted(DATA["circuits"])
RULES = {"none": "frame", "r2b": "r2b", "optimal": "optimal"}
SHOTS = 60_000


def agree(mine: tuple, theirs, z: float = 5.0) -> bool:
    """Whether two (mean, standard error) pairs agree within z combined standard errors (exactly at 0)."""
    se = math.hypot(mine[1], theirs[1])
    return mine[0] == theirs[0] if se == 0 else abs(mine[0] - theirs[0]) <= z * se


def sdim_values(text: str, seed: int) -> dict:
    """sdim's values of the stored quantities for one circuit: (mean, standard error) pairs."""
    loop = magic.compile_loop(from_stim(text), seed=seed)
    zero = loop.infidelity(SHOTS, None, seed=seed + 1)
    kept = loop.infidelity(SHOTS, None, seed=seed + 2, postselect=range(loop.num_detectors))
    _, _, status = loop.sample(SHOTS)
    genie = {}
    for theirs, ours in RULES.items():
        if ours == "r2b" and not loop.r2b_available[0]:
            continue
        p = loop.score(status, hypothesis=status.faults, correction=ours)
        genie[theirs] = (float(p.mean()), float(p.std(ddof=1) / math.sqrt(len(p))))
    return {"r2b_available": loop.r2b_available, "zero": (zero.mean, zero.stderr),
            "zero_postselected": (kept.mean, kept.stderr), "genie": genie}


@pytest.mark.parametrize("name", CIRCUITS)
def test_the_loop_agrees_with_stored_xtim(name):
    stored = DATA["circuits"][name]
    mine = sdim_values(stored["text"], seed=3)
    assert mine["r2b_available"][0] == (stored["r2b_available"] and name != "check_late")
    assert agree(mine["zero"], stored["zero"]), (mine["zero"], stored["zero"])
    assert agree(mine["zero_postselected"], stored["zero_postselected"][:2])
    for rule, value in stored["genie"].items():
        if rule in mine["genie"]:
            assert agree(mine["genie"][rule], value), (rule, mine["genie"][rule], value)
    # The genie under "optimal" never fails on these circuits, and under r2b at most as often as under "none".
    assert mine["genie"]["optimal"] == (1.0, 0.0)
    if "r2b" in mine["genie"]:
        assert mine["genie"]["r2b"][0] >= mine["genie"]["none"][0] - 5 * mine["genie"]["none"][1]


LIVE = """
s = xtim.XdemSampler(xtim.Circuit(_args['text']).detector_error_model_text(format='xdem'))
shots, seed = _args['shots'], _args['seed']
zero = s.infidelity(shots, None, seed=seed)
dets, status = s.sample(shots, seed=seed, fired=True)
genie = {}
for rule in ('none', 'optimal'):
    p = np.asarray(s.score(status, lines=status.fired, correction=rule), dtype=float)
    genie[rule] = [float(p.mean()), float(p.std(ddof=1) / math.sqrt(len(p)))]
_out({'zero': [zero.mean, zero.stderr], 'genie': genie, 'r2b_available': bool(s.r2b_available[0])})
"""


@pytest.mark.parametrize("name", ["protocol", "protocol_late"])
def test_the_loop_agrees_with_live_xtim(name):
    text = DATA["circuits"][name]["text"]
    theirs = run_xtim(LIVE, text=text, shots=1_000_000, seed=123)
    mine = sdim_values(text, seed=17)
    assert mine["r2b_available"][0] == theirs["r2b_available"]
    assert agree(mine["zero"], theirs["zero"])
    for rule, value in theirs["genie"].items():
        assert agree(mine["genie"][rule], value)
    assert np.isclose(mine["genie"]["optimal"][0], 1.0)
