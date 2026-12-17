"""
Tests of xtim's xdem files at q = 2 (section 23 of `sdim/tableau/MAGIC.md`, `sdim._magic_xdem`).

The files and xtim's laws of sets of their lines are stored under `tests/testdata/xtim/` with the script
that wrote them (`make_xdem.py`). sdim reads each file, writes it back byte for byte, and computes the law
of every stored set of lines from the file alone, by Theorem 19.1 of the note, exactly as xtim's
`XdemSampler.law` does. With SDIM_XTIM_PYTHON set, the same runs live against xtim.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from sdim import _magic_xdem as mx

TESTDATA = Path(__file__).parent / "testdata" / "xtim"


def _laws():
    path = TESTDATA / "xdem_laws.json"
    return json.loads(path.read_text())["files"] if path.exists() else {}


LAWS = _laws()


def _bits(row) -> int:
    return sum(1 << j for j, b in enumerate(row) if b)


def canonical(offset, coins) -> tuple:
    """A law as (offset reduced modulo the coins, RREF basis), with lowest-bit pivots."""
    basis = mx._rref_bits([_bits(c) for c in coins])
    return mx._reduce_into({c & -c: c for c in basis}, _bits(offset)), basis


@pytest.mark.parametrize("name", sorted(LAWS))
def test_files_read_back_byte_for_byte(name):
    """read_xdem then to_text gives xtim's file back, byte for byte."""
    text = (TESTDATA / "xdem" / f"{name}.xdem").read_text()
    model = mx.read_xdem(text)
    assert model.to_text() == text
    assert model.extended == text.startswith("xdem 1")


@pytest.mark.parametrize("name", sorted(LAWS))
def test_law_of_lines_is_xtims(name):
    """
    The law of every stored set of lines (single lines and sets of 2 to 6 with repeats, a random
    post-selection mask) is xtim's: the same coset, acceptance, observable marginals and
    probability that every observable is 0.
    """
    model = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    for case in LAWS[name]:
        law = model.law(case["lines"], postselect=np.array(case["mask"], dtype=bool))
        assert canonical(law.offset, law.coins) == canonical(case["offset"], case["coins"]), case["lines"]
        assert law.acceptance == case["acceptance"]
        if case["acceptance"] > 0:
            assert law.observable_marginals.tolist() == case["marginals"]
            assert law.p_observables_all_zero == case["all_zero"]
        else:
            assert np.isnan(law.p_observables_all_zero)


def test_repeated_lines_cancel_and_order_does_not_matter():
    """A hypothesis may list its lines in any order, and a line listed twice cancels, as in xtim."""
    model = mx.read_xdem((TESTDATA / "xdem" / "toy2obs.xdem").read_text())
    rng = random.Random(3)
    for _ in range(30):
        lines = [rng.randrange(model.num_lines) for _ in range(5)]
        a = model.law(lines)
        b = model.law(list(reversed(lines)) + [lines[0], lines[0]])
        assert canonical(a.offset, a.coins) == canonical(b.offset, b.coins)


def test_plain_dem_reads_as_lines():
    """A plain Stim DEM reads as its lines, with repeat blocks, shift_detectors, ^ and declarations."""
    text = ("error(0.1) D0 ^ D1 L0\nrepeat 2 {\n  error(0.2) D0\n  shift_detectors 1\n}\n"
            "detector(1, 2) D3\nlogical_observable L1\n")
    model = mx.read_xdem(text)
    assert not model.extended
    # As in Stim: the shift of the repeat block stays, so the declared detector is D5.
    assert (model.num_detectors, model.num_observables, model.num_lines) == (6, 2, 3)
    assert model.detector_coords == {5: "1, 2"}
    assert [sorted(line.targets) for line in model.lines] == [[0, 1, 6], [0], [1]]   # L0 is target 6
    law = model.law([1, 2])
    assert canonical(law.offset, law.coins) == (0b11, [])


@pytest.mark.parametrize("bad, message", [
    ("xdem 2 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n", "version"),
    ("xdem 1 detectors 1 observables 0 gauge 0 hidden 0\n", "header"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 0\naxis Q1 img D0 gauge g0\n", "expected axis Q0"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 0\naxis Q0 gauge g1\n", "gauge qubit"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 0\naxis Q0\n", "no qubit"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 2\naxis Q0 gauge g0\nerror(0.1) D0\n", "tc 2"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\nerror(0.1) D0 x Q1\n", "Q1"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\nerror(0.1) D0 rot Q0\n", "rotation"),
    ("xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 gauge g0\nerror(0.1) D2\n", "D2"),
])
def test_reader_refuses_what_is_not_an_xdem_file(bad, message):
    with pytest.raises(ValueError, match=message):
        mx.read_xdem(bad)


def test_live_laws_are_xtims():
    """With SDIM_XTIM_PYTHON set: xtim writes the file of each stored circuit again, and the laws of new random sets agree."""
    from . import _xtim

    _xtim.require_xtim()
    for name in ("ccz_toy_obs", "toy2obs", "rm15rep"):
        circuit = (TESTDATA / "xdem" / f"{name}.stim").read_text()
        text = _xtim.xtim_xdem(circuit)
        model = mx.read_xdem(text)
        rng = random.Random(11)
        for _ in range(10):
            lines = [rng.randrange(model.num_lines) for _ in range(rng.randint(1, 5))]
            got = _xtim.xtim_law(text, lines)
            law = model.law(lines)
            assert canonical(law.offset, law.coins) == canonical(got["offset"], got["coins"])


@pytest.mark.parametrize("name", ["ccz_toy_obs", "ex422_obs", "ch_cultivation", "tdag_cycle"])
def test_sampler_draws_the_exact_law(name):
    """
    The sampler of a file against the file's exact law over every subset of its lines (each line's
    probability raised to 0.2 so that every outcome is seen): no outcome outside the support, and a
    z-test per outcome. With at most 32 outcomes per file and the bound |z| <= 5, the chance of a
    false alarm is below 32 * 5.8e-7 per file.
    """
    model = mx.read_xdem((TESTDATA / "xdem" / f"{name}.xdem").read_text())
    for line in model.lines:
        line.p = 0.2
    exact = model.exact_law()
    assert len(exact) <= 32
    shots = 60_000
    dets, obs = model.sample(shots, seed=5)
    rows = np.concatenate([dets, obs], axis=1).astype(np.int64)
    keys = (rows << np.arange(rows.shape[1])).sum(axis=1)
    values, counts = np.unique(keys, return_counts=True)
    got = dict(zip(values.tolist(), counts.tolist()))
    assert set(got) <= set(exact)
    for x, p in exact.items():
        z = (got.get(x, 0) - shots * p) / np.sqrt(shots * p * (1 - p))
        assert abs(z) < 5, (x, p, got.get(x, 0))
    kept_dets, kept_obs, counts = model.sample(1000, seed=6, postselect=range(model.num_detectors))
    assert counts["attempts"] == 1000 and counts["passed"] == len(kept_dets) and not kept_dets.any()
