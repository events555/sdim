"""
Tests of the chains of the DEM sampler's walk: the chain arrays that sdim._native builds when it
packs a model equal those of `sdim.dem_chain.ChainPlan`, for exact and binned chains, ranks past
11 at q = 2, probabilities of 1 and above, and odd q.
"""

import numpy as np
import pytest

from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism

_native = _backend._native()
pytestmark = pytest.mark.skipif(_native is None, reason="needs sdim._native")


def _random_model(q, seed, n_det=60, n_mech=1500, n_probs=80, max_rank=4, always=0):
    rng = np.random.default_rng(seed)
    probs = rng.uniform(1e-5, 0.02, n_probs)
    mechs = []
    for _ in range(n_mech):
        rank = int(rng.integers(1, max_rank + 1))
        gens = []
        for _ in range(rank):
            targets = rng.choice(n_det + 2, size=int(rng.integers(1, 4)), replace=False)
            gens.append({int(t): int(rng.integers(1, q)) for t in targets})
        mechs.append(ErrorMechanism(float(rng.choice(probs)), gens))
    for k in range(always):
        mechs.insert(int(rng.integers(0, len(mechs))), ErrorMechanism(1.0 + k, [{int(k % n_det): 1}]))
    return DetectorErrorModel(q, n_det, 2, mechs)


def _cases():
    yield "q2 few groups", _random_model(2, 1, n_probs=4)
    yield "q2 binned", _random_model(2, 2, n_probs=300, n_mech=4000)
    yield "q2 always", _random_model(2, 3, n_probs=50, always=3)
    yield "q2 wide", _random_model(2, 4, n_probs=40, max_rank=14, n_mech=500)
    yield "q3 binned", _random_model(3, 5, n_probs=200, n_mech=3000)
    yield "q5", _random_model(5, 6, n_probs=10)
    yield "q65537 binned", _random_model(65537, 7, n_probs=120, n_mech=2500, always=2)


@pytest.mark.parametrize("name, dem", list(_cases()), ids=[c[0] for c in _cases()])
def test_native_chains_are_the_chain_plan(name, dem):
    sampler = dem.compile_sampler(3)
    core = sampler._core
    assert core is not None and core.chain() is not None
    walk = sampler._chain()
    plan = walk.plan
    native = core.chain_arrays()
    python = (plan.ch_first, plan.ch_n, plan.ch_kind, plan.ch_rank, plan.ch_p, plan.ch_lk, plan.ch_binned,
              plan.rec_off, plan.rec_mech, plan.rec_thr)
    names = ("ch_first", "ch_n", "ch_kind", "ch_rank", "ch_p", "ch_lk", "ch_binned", "rec_off", "rec_mech",
             "rec_thr")
    for label, a, b in zip(names, native, python):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, label
        if a.dtype.kind == "f":
            assert np.array_equal(a.view(np.int64), b.astype(np.float64).view(np.int64)), label
        else:
            assert np.array_equal(a, b.astype(np.int64)), label
    if "binned" in name:
        assert np.any(np.asarray(native[6]) == 1)
