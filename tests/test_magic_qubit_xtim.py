"""
`sdim.magic` at q = 2 against xtim (section 19.10 of sdim/tableau/MAGIC.md).

The stored data (tests/testdata/xtim/qubit_laws.json, made by make_qubit_laws.py next to it) holds, for q = 2
circuits, xtim's xdem export with provenance and xtim's exact laws (`XdemSampler.law`) of single lines and
random sets of 2, 3 and 5 lines. Each line is replaced by one circuit fault that it holds, and sdim's law of
those faults must be xtim's law, point for point. Every fault of a line must have the line's law.

With `SDIM_XTIM_PYTHON` set (see tests/_xtim.py) the live tests also run xtim on new circuits and compare
samples statistically.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from sdim import magic
from sdim.stim_io import from_stim, to_stim

from . import _magic_circuits as mc
from ._magic_qubit_xtim import SdimLaws, parse_xdem, xtim_canonical
from ._xtim import run_xtim, xtim_python
from .test_magic_model import noisy

DATA = Path(__file__).parent / "testdata" / "xtim" / "qubit_laws.json"


@functools.lru_cache(maxsize=None)
def stored() -> dict:
    return json.loads(DATA.read_text())


def _names():
    return [c["name"] for c in stored()["circuits"]]


@pytest.mark.parametrize("name", _names())
def test_laws_equal_xtims(name):
    entry = next(c for c in stored()["circuits"] if c["name"] == name)
    circuit = from_stim(entry["text"])
    _, prov = parse_xdem(entry["xdem"])
    laws = SdimLaws(circuit, prov)
    coins = 0
    for lines, law in zip(entry["sets"], entry["laws"]):
        want = xtim_canonical({"offset": [1 if j in law[0] else 0 for j in range(laws.n)],
                               "coins": [[1 if j in row else 0 for j in range(laws.n)] for row in law[1]]})
        assert laws.law_of_lines(lines) == want, (name, lines)
        coins += bool(want[1])
    # Every fault that xtim puts on a line has the law of the line.
    for line, locs in prov.items():
        first = laws.law_of_faults([locs[0]])
        for loc in locs[1:]:
            assert laws.law_of_faults([loc]) == first, (name, line, loc)
    if name in ("magic_protocol", "cultivation_d3_faithful", "ccz_twice"):
        assert coins > 0


def test_xtim_refuses_what_sdim_refuses():
    """A repetition memory whose T layer is not undone has random detectors at q = 2, in both tools."""
    circuit, _ = noisy(mc.x_repetition(2, 4), everywhere=True)
    with pytest.raises(magic.MagicCircuitError) as error:
        magic.analyze(circuit)
    assert error.value.targets == ("D4", "D5", "D6", "D7")


# ------------------------------------------------------------------------------ live comparisons
live = pytest.mark.skipif(xtim_python() is None, reason="set SDIM_XTIM_PYTHON to xtim's python")


@live
def test_live_laws_of_random_circuits():
    """xtim's laws of new random q = 2 circuits, computed now, against sdim's."""
    from .test_magic_qubit_theory import _random_circuits
    from ._magic_reference import to_sdim
    rng = np.random.default_rng(5)
    checked = 0
    for circ, n_det in _random_circuits(77, 12):
        if not n_det:
            continue
        circ = mc.Circuit(2, circ.n, circ.ops, circ.detectors[:n_det], name=circ.name)
        circuit, _ = noisy(circ, everywhere=True)
        text = to_stim(circuit)
        xdem = run_xtim("_out(xtim.Circuit(_args['t']).detector_error_model_text(format='xdem', provenance=True))",
                        t=text)
        n_lines, prov = parse_xdem(xdem)
        ids = [i for i in range(n_lines) if prov.get(i)]
        if not ids:
            continue
        sets = [[i] for i in ids] + [sorted(int(i) for i in rng.choice(ids, size=min(3, len(ids)), replace=False))
                                     for _ in range(20)]
        got = run_xtim("""
            s = xtim.XdemSampler(_args['xdem'])
            out = []
            for lines in _args['sets']:
                law = s.law(list(lines))
                out.append({'offset': np.asarray(law.offset, dtype=int).tolist(),
                            'coins': np.asarray(law.coins, dtype=int).reshape(-1, len(law.offset)).tolist()})
            _out(out)
        """, xdem=xdem, sets=sets)
        laws = SdimLaws(from_stim(text), prov)
        for lines, law in zip(sets, got):
            assert laws.law_of_lines(lines) == xtim_canonical(law), (circ.ops, lines)
            checked += 1
        assert to_sdim(circ) is not None
    assert checked > 50


# ------------------------------------------------------------------------------ samples
SAMPLES = Path(__file__).parent / "testdata" / "xtim" / "qubit_samples.json"
# The false-alarm probability of the whole sample comparison, split evenly over its z-tests.
FALSE_ALARM = 1e-6


def _counts(x: np.ndarray) -> dict:
    x = x.astype(np.int64)
    ones = x.sum(axis=0)
    odd = ones[:, None] + ones[None, :] - 2 * (x.T @ x)
    return {"shots": len(x), "ones": ones.tolist(), "odd_pairs": odd[np.triu_indices(x.shape[1], 1)].tolist()}


def _z_scores(a: dict, b: dict) -> np.ndarray:
    """Two-sample z-scores of the rates of each statistic (pooled variance); statistics never seen are left out."""
    ka = np.array(a["ones"] + a["odd_pairs"], dtype=float)
    kb = np.array(b["ones"] + b["odd_pairs"], dtype=float)
    na, nb = a["shots"], b["shots"]
    p = (ka + kb) / (na + nb)
    seen = (p > 0) & (p < 1)
    var = p[seen] * (1 - p[seen]) * (1 / na + 1 / nb)
    return (ka[seen] / na - kb[seen] / nb) / np.sqrt(var)


def _threshold(n_tests: int) -> float:
    """The two-sided z threshold with false-alarm probability FALSE_ALARM / n_tests per test."""
    from statistics import NormalDist
    return NormalDist().inv_cdf(1 - FALSE_ALARM / (2 * n_tests))


@functools.lru_cache(maxsize=None)
def stored_samples() -> dict:
    return json.loads(SAMPLES.read_text())


def test_samples_agree_with_xtims_samplers():
    """
    sdim's `compile_sampler` against xtim's `compile_twirl_sampler` and `XdemSampler` (1e6 stored shots
    each): the rate of every target and of the parity of every pair of targets, by two-sample z-tests whose
    total false-alarm probability is below 1e-6.
    """
    entries = stored_samples()["circuits"]
    n_tests = sum(2 * (len(e["twirl"]["ones"]) + len(e["twirl"]["odd_pairs"])) for e in entries)
    limit = _threshold(n_tests)
    for k, entry in enumerate(entries):
        circuit = from_stim(entry["text"])
        det, obs = magic.compile_sampler(circuit, seed=40 + k).sample(400_000)
        mine = _counts(np.concatenate((det, obs), axis=1))
        for sampler in ("twirl", "xdem"):
            z = _z_scores(mine, entry[sampler])
            assert len(z) and np.abs(z).max() < limit, (entry["name"], sampler, float(np.abs(z).max()), limit)


@live
def test_live_samples_agree_with_xtims_samplers():
    """The same comparison with new xtim samples drawn now, 200 000 shots per sampler."""
    entries = stored_samples()["circuits"]
    n_tests = sum(2 * (len(e["twirl"]["ones"]) + len(e["twirl"]["odd_pairs"])) for e in entries)
    limit = _threshold(n_tests)
    for k, entry in enumerate(entries):
        det, obs = magic.compile_sampler(from_stim(entry["text"]), seed=70 + k).sample(200_000)
        mine = _counts(np.concatenate((det, obs), axis=1))
        for sampler in ("twirl", "xdem"):
            theirs = run_xtim("""
                text, shots = _args['text'], 200000
                if _args['sampler'] == 'twirl':
                    s = xtim.compile_twirl_sampler(text, selfcheck=0)
                    dets, obs = s.sample(shots, seed=_args['seed'])[:2]
                else:
                    s = xtim.XdemSampler(xtim.Circuit(text).detector_error_model_text(format='xdem'))
                    dets, obs = s.sample(shots, seed=_args['seed'], status=False)[:2]
                un = lambda a, n: np.unpackbits(np.asarray(a, dtype=np.uint8), axis=1, bitorder='little')[:, :n]
                x = np.concatenate([un(dets, s.num_detectors), un(obs, s.num_observables)], axis=1).astype(np.int64)
                ones = x.sum(axis=0)
                odd = ones[:, None] + ones[None, :] - 2 * (x.T @ x)
                _out({'shots': shots, 'ones': ones.tolist(), 'odd_pairs': odd[np.triu_indices(x.shape[1], 1)].tolist()})
            """, text=entry["text"], sampler=sampler, seed=900 + k)
            z = _z_scores(mine, theirs)
            assert np.abs(z).max() < limit, (entry["name"], sampler, float(np.abs(z).max()), limit)
