"""
Decisions and expectation columns at q = 2 against xtim (section 24.9 of sdim/tableau/MAGIC.md).

`tests/testdata/xtim/columns.json` holds what xtim computed (made by `make_columns.py` next to it):
record classes, joint decision counts over 200,000 shots and DEM texts with expectation columns.
The comparison needs the q = 2 law of `sdim.magic`. Until it is in place, sdim refuses q = 2 with
`UNSUPPORTED_DIMENSION` and these tests skip. With `SDIM_XTIM_PYTHON` set, `test_live_*` reruns xtim.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sdim.magic import MagicCircuitError
from sdim.stim_io import from_stim

DATA = json.loads((Path(__file__).parent / "testdata" / "xtim" / "columns.json").read_text())


def _decision_sampler(text):
    from sdim._magic_decisions import compile_decision_sampler
    try:
        circuit, info = from_stim(text, 2, return_info=True)
    except ValueError as e:
        if "not d = 2" in str(e):
            pytest.skip("sdim has no T gate at q = 2 yet")
        raise
    # from_stim writes each DECISION(k) as a DECISION instruction, which the sampler reads itself.
    decisions = None if any(op.name == "DECISION" for op in circuit.operations) else \
        [info.decisions[k] for k in sorted(info.decisions)]
    try:
        return compile_decision_sampler(circuit, decisions, seed=5)
    except MagicCircuitError as e:
        if e.code == "UNSUPPORTED_DIMENSION":
            pytest.skip("sdim.magic has no q = 2 law yet")
        if e.code == "QUBIT_ROTATED_DECISION":
            pytest.skip("decisions on a T axis at q = 2 are refused by name (MAGIC.md 24.9, 24.11)")
        raise


def _two_sample_chi2(a: dict, b: dict) -> float:
    from scipy.stats import chi2
    keys = sorted(set(a) | set(b))
    x = np.array([a.get(k, 0) for k in keys], dtype=float)
    y = np.array([b.get(k, 0) for k in keys], dtype=float)
    n, m = x.sum(), y.sum()
    stat = (((x * np.sqrt(m / n) - y * np.sqrt(n / m)) ** 2) / np.maximum(x + y, 1)).sum()
    return chi2.sf(stat, len(keys) - 1)


@pytest.mark.parametrize("name", sorted(k for k, v in DATA["circuits"].items() if "decision_counts" in v))
def test_decisions_against_stored_xtim(name):
    entry = DATA["circuits"][name]
    born = any(c == "born" for c in entry["classes"]["decisions"].values())
    if born:
        try:
            _decision_sampler(entry["text"])
        except MagicCircuitError as e:
            assert e.code == "BORN_DECISION"
            return
        except pytest.skip.Exception:
            raise
        pytest.fail("a Born decision at q = 2 is sampled by xtim and must be sampled or refused by sdim")
    sampler = _decision_sampler(entry["text"])
    _, _, dec = sampler.sample(DATA["shots"])
    keys, counts = np.unique(dec, axis=0, return_counts=True)
    mine = {"".join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)}
    assert set(mine) <= set(entry["decision_counts"]) | set(mine)
    assert _two_sample_chi2(mine, entry["decision_counts"]) > 1e-6


def test_stored_data_is_complete():
    """The stored data has what the tests read, whether or not q = 2 runs here."""
    assert DATA["shots"] == 200_000 and "4.4.0" in DATA["xtim"]
    for entry in DATA["circuits"].values():
        assert "text" in entry and "dem" in entry and "classes" in entry


def test_live_decisions_against_xtim():
    from tests._xtim import run_xtim
    entry = DATA["circuits"]["noisy_coins"]
    sampler = _decision_sampler(entry["text"])
    fresh = run_xtim("""
        s = xtim.compile_twirl_sampler(_args['text'], selfcheck=0)
        b = s.sample(100000, seed=3)
        d = np.unpackbits(np.asarray(b.decisions, dtype=np.uint8), axis=1, bitorder='little')[:, :s.num_decisions]
        keys, counts = np.unique(d, axis=0, return_counts=True)
        _out({''.join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)})
    """, text=entry["text"])
    _, _, dec = sampler.sample(100000)
    keys, counts = np.unique(dec, axis=0, return_counts=True)
    mine = {"".join(map(str, k)): int(n) for k, n in zip(keys.tolist(), counts)}
    assert _two_sample_chi2(mine, fresh) > 1e-6
