"""
Tests of the chains of the DEM sampler's walk: the chain arrays that sdim._native builds when it
packs a model equal those of `sdim.dem_chain.ChainPlan`, for exact and binned chains, ranks past
11 at q = 2, probabilities of 1 and above, and odd q.
"""

import numpy as np
import pytest

from sdim import _backend
from sdim.dem import DetectorErrorModel, ErrorMechanism
from tests._streams import dem_chain_only

_native = _backend._native()
pytestmark = [dem_chain_only, pytest.mark.skipif(_native is None, reason="needs sdim._native")]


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
    for n in (31, 32, 33):
        # Interleave identical probabilities across a wide range of sort bins,
        # including an always-on group. The mechanism order inside each chain matters.
        groups = [list(range(n)), list(reversed(range(n)))]
        mechs = [ErrorMechanism(1.0 if i == 0 else 2.0 ** (-2 * i), [{j % 7: 1}])
                 for j, i in enumerate(groups[0] + groups[1])]
        yield f"q2 {n} groups", DetectorErrorModel(2, 7, 0, mechs)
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


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_direct_sample_uses_one_native_plan_and_reads_fresh_edits(monkeypatch, q):
    from sdim import dem_chain

    model = DetectorErrorModel(q, 3, 1, [ErrorMechanism(0.25, [{0: 1, 3: 1}])])
    expected = model.compile_sampler(7).sample(513)
    with monkeypatch.context() as patch:
        patch.setattr(dem_chain, "ChainPlan", lambda *args: pytest.fail("rebuilt the native plan in Python"))
        actual = model.sample(513, seed=7)
        model.mechanisms[0].generators[0] = {2: 1, 3: 1}
        moved, obs = model.sample(513, seed=7)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert np.any(moved[:, 2]) and not moved[:, :2].any()
    np.testing.assert_array_equal(moved[:, 2], expected[0][:, 0])
    np.testing.assert_array_equal(obs, expected[1])


@pytest.mark.parametrize("p", [5e-324, 1.3e-318])
def test_direct_walk_preserves_numpy_underflow(monkeypatch, p):
    from sdim import dem, dem_chain

    model = DetectorErrorModel(2, 3, 1, [ErrorMechanism(p, [{0: 1}])])
    monkeypatch.setattr(dem, "_LOG_KEEP_CACHE", {})
    with np.errstate(under="raise"), pytest.raises(FloatingPointError, match="underflow encountered in multiply"):
        dem_chain.ChainWalk.of_model(model)
    assert list(dem._LOG_KEEP_CACHE) == [p]
    with np.errstate(under="warn"), pytest.warns(RuntimeWarning, match="underflow encountered in multiply"):
        model.sample(0)


@pytest.mark.parametrize("p", [0.3, 0.5])
def test_direct_walk_logs_bins_before_chains(monkeypatch, p):
    from sdim import dem, dem_chain

    model = DetectorErrorModel(2, 3, 1, [ErrorMechanism(p, [{0: 1}])])
    calls = []
    log, cached = dem._log_keep, dem._cached_log_keep

    def trace(x):
        calls.append(("log", x))
        return log(x)

    def chain(x):
        calls.append(("chain", x))
        return cached(x)

    monkeypatch.setattr(dem, "_LOG_KEEP_CACHE", {})
    monkeypatch.setattr(dem, "_log_keep", trace)
    monkeypatch.setattr(dem, "_cached_log_keep", chain)
    for _ in range(2):
        walk = dem_chain.ChainWalk.of_model(model)
        assert walk.plan.ch_lk.tolist() == [log(p / 2)]
        assert list(dem._LOG_KEEP_CACHE) == [p, p / 2]
    assert calls == [("log", p), ("chain", p / 2), ("log", p / 2), ("chain", p / 2)]


def test_direct_walk_stops_at_bin_log_error(monkeypatch):
    from sdim import dem, dem_chain

    model = DetectorErrorModel(2, 3, 1, [ErrorMechanism(0.5, [{0: 1}])])

    def fail(p):
        raise ArithmeticError(f"bin {p}")

    monkeypatch.setattr(dem, "_LOG_KEEP_CACHE", {})
    monkeypatch.setattr(dem, "_log_keep", fail)
    with pytest.raises(ArithmeticError, match=r"bin 0\.5"):
        dem_chain.ChainWalk.of_model(model)
    assert not dem._LOG_KEEP_CACHE
