"""Tests for fault-count sampling: `DetectorErrorModel.fault_count_distribution`,
`CompiledDemSampler.sample_with_fault_count` and `sdim.fault_count.stratified_logical_error_rate`.

The oracles are brute force. The law of K is summed over all fired sets with exact fractions, the
conditional law of a shot is summed over all fired sets of size k and all their coefficients, and the
stratified estimate is compared with direct sampling under a maximum-likelihood lookup decoder.
"""

from fractions import Fraction
import itertools
import math

import numpy as np
import pytest

import sdim.dem as dem_module
import sdim.fault_count as fc
from sdim.dem import DetectorErrorModel, ErrorMechanism
from sdim.fault_count import FaultCountEstimate, stratified_logical_error_rate
from tests.test_dem_fast_paths import _exact_distribution

stats = pytest.importorskip("scipy.stats")

# Probabilities that stress the recursion: tiny, a half, close to 1, exactly 1 and exactly 0.
_HARD = [1e-9, 0.5, 0.999, 1.0, 0.0, 0.25, 1e-9, 0.999, 0.03, 0.5, 0.7, 1e-3, 0.999, 0.11]


def _hard_model(n):
    """n mechanisms with the probabilities of _HARD, one of them (index 5, pi = 0.25) without entries."""
    mechs = [ErrorMechanism(_HARD[i], [{i % 3: 1 + i % 2}], f"m{i}") for i in range(n)]
    mechs[5] = ErrorMechanism(0.25, [{}], "empty")
    return DetectorErrorModel(3, 3, 0, mechs)


def _counted(dem):
    """Indices of the mechanisms K counts, by the definition in the docstrings."""
    return [i for i, m in enumerate(dem.mechanisms)
            if 0.0 < m.probability < 1.0 and any(len(g) for g in m.generators)]


def _brute_force_counts(dem):
    """P(K = k) for every k as exact fractions, summed over all 2**n fired sets of the counted mechanisms."""
    probs = [Fraction(dem.mechanisms[i].probability) for i in _counted(dem)]
    out = [Fraction(0)] * (len(probs) + 1)
    for fired in itertools.product((0, 1), repeat=len(probs)):
        weight = Fraction(1)
        for f, p in zip(fired, probs):
            weight *= p if f else 1 - p
        out[sum(fired)] += weight
    return out


def _close(value, want, rel):
    """Whether the float `value` is within the relative error `rel` (a Fraction) of the exact `want`."""
    return abs(Fraction(float(value)) - want) <= rel * want


@pytest.mark.parametrize("n", [10, 11, 12, 13, 14])
def test_distribution_matches_enumeration_of_all_fired_sets(n):
    dem = _hard_model(n)
    exact = _brute_force_counts(dem)
    n_counted = len(exact) - 1
    assert n_counted == n - 3  # pi = 1, pi = 0 and the mechanism without entries are not counted
    rel = Fraction(1, 10 ** 12)
    windows = [(0, kmax) for kmax in (0, 1, 3, n_counted - 1, n_counted, n_counted + 4)]
    windows += [(1, 1), (2, 5), (3, n_counted), (n_counted, n_counted + 2), (n_counted + 1, n_counted + 3)]
    for kmin, kmax in windows:
        for source in (dem, dem.compile_sampler(seed=1)):
            result = source.fault_count_distribution(kmin, kmax)
            dist, below, above = result
            assert isinstance(result, fc.FaultCountDistribution)
            assert result.probabilities is dist and result.below == below and result.above == above
            assert dist.shape == (kmax - kmin + 1,) and dist.dtype == np.float64
            for k in range(kmin, kmax + 1):
                want = exact[k] if k <= n_counted else Fraction(0)
                assert _close(dist[k - kmin], want, rel), (kmin, kmax, k)
            assert _close(below, sum(exact[:kmin], Fraction(0)), rel), (kmin, kmax)
            assert _close(above, sum(exact[kmax + 1:], Fraction(0)), rel), (kmin, kmax)
            if kmin == 0:
                # The one-argument form is the window 0 .. kmax.
                for short in (source.fault_count_distribution(kmax), source.fault_count_distribution(kmax=kmax)):
                    assert np.array_equal(short.probabilities, dist) and short[1:] == (0.0, above)


def test_distribution_of_groups_matches_the_recursion_over_mechanisms():
    """About 10**5 mechanisms in five groups against the plain Poisson-binomial update, one mechanism at a time."""
    sizes = {0.001: 40_000, 0.003: 30_000, 0.0005: 20_000, 0.01: 9_990, 0.4: 10}
    probs = np.repeat(list(sizes), list(sizes.values()))
    np.random.default_rng(0).shuffle(probs)
    dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(float(p), [{i % 3: 1}], "") for i, p in enumerate(probs)])
    kmin, kmax = 150, 330
    plain = np.zeros(kmax + 1)
    plain[0] = 1.0
    plain_above = 0.0
    for p in probs.tolist():
        plain_above += plain[kmax] * p
        plain[1:] = plain[1:] * (1.0 - p) + plain[:-1] * p
        plain[0] *= 1.0 - p
    for source in (dem, dem.compile_sampler(seed=0)):
        dist, below, above = source.fault_count_distribution(kmin, kmax)
        assert plain[kmin:].min() > 1e-30
        np.testing.assert_allclose(dist, plain[kmin:], rtol=1e-10, atol=0.0)
        assert below == pytest.approx(plain[:kmin].sum(), rel=1e-10)
        assert above == pytest.approx(plain_above, rel=1e-10)
    assert 1e-12 < below < 1e-3 and 1e-12 < above < 1e-3
    assert len(dem.compile_sampler(seed=0)._fault_count._counted()[3].n) == 5


def test_distribution_is_stable_for_many_mechanisms_close_to_one():
    """300 mechanisms, a third of them within 1e-3 of 1, against the same recursion in exact fractions."""
    probs = [1.0 - 10.0 ** -(3 + i % 4) if i % 3 == 0 else (0.02 + 0.001 * (i % 17) if i % 3 == 1 else 0.6)
             for i in range(300)]
    dem = DetectorErrorModel(5, 2, 1, [ErrorMechanism(p, [{i % 3: 1}], "") for i, p in enumerate(probs)])
    kmax = 110
    exact = [Fraction(1)] + [Fraction(0)] * kmax
    exact_tail = Fraction(0)
    for p in map(Fraction, probs):
        exact_tail += exact[kmax] * p
        for k in range(kmax, 0, -1):
            exact[k] = exact[k] * (1 - p) + exact[k - 1] * p
        exact[0] *= 1 - p
    dist, below, tail = dem.fault_count_distribution(kmax)
    assert sum(exact) + exact_tail == 1 and below == 0.0
    for k in range(kmax + 1):
        if exact[k] > Fraction(1, 10 ** 300):
            assert abs(Fraction(float(dist[k])) - exact[k]) <= Fraction(1, 10 ** 11) * exact[k], k
        else:
            assert dist[k] < 1e-299
    assert abs(Fraction(tail) - exact_tail) <= Fraction(1, 10 ** 11) * exact_tail
    assert np.all(dist >= 0.0) and 0.0 <= tail <= 1.0


def test_distribution_with_thousands_of_mechanisms_close_to_one_has_no_overflow():
    probs = [1.0 - 2.0 ** -40] * 4000 + [0.999] * 4000 + [1e-12] * 2000
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(p, [{0: 1}], "") for p in probs])
    dist, _, tail = dem.fault_count_distribution(7990)
    assert np.all(np.isfinite(dist)) and np.all(dist >= 0.0)
    # K is 8000 minus the misses of the 0.999 mechanisms, a Binomial(4000, 0.001), up to about 6e-9
    # from the other two groups. K > 7990 means at most 9 misses.
    assert abs(tail - stats.binom.cdf(9, 4000, 0.001)) < 1e-7
    for misses in (10, 12, 20):
        assert dist[8000 - misses] == pytest.approx(stats.binom.pmf(misses, 4000, 0.001), rel=1e-6)
    assert dist[:3000].max() == 0.0  # true values far below the smallest double
    full, _, full_tail = dem.fault_count_distribution(10_000)
    assert full_tail == 0.0
    assert abs(full.sum() - 1.0) < 1e-9
    assert abs(full[7991:].sum() - tail) < 1e-9
    # A window in the bulk: both tails are sums of non-negative terms, not one minus a sum.
    window, below, above = dem.fault_count_distribution(7994, 7997)
    assert np.array_equal(window, full[7994:7998])
    assert below == pytest.approx(full[:7994].sum(), rel=1e-12) and above == pytest.approx(full[7998:].sum(), rel=1e-12)


def test_distribution_of_models_without_counted_mechanisms():
    for mechs in ([], [ErrorMechanism(1.0, [{0: 1}], ""), ErrorMechanism(0.0, [{0: 1}], ""),
                       ErrorMechanism(0.4, [{}], "")]):
        dem = DetectorErrorModel(3, 1, 0, mechs)
        for source in (dem, dem.compile_sampler(seed=0)):
            dist, below, tail = source.fault_count_distribution(2)
            assert dist.tolist() == [1.0, 0.0, 0.0] and tail == 0.0 and below == 0.0
            dist, below, tail = source.fault_count_distribution(1, 2)
            assert dist.tolist() == [0.0, 0.0] and below == 1.0 and tail == 0.0


def test_distribution_refusals():
    dem = _hard_model(10)
    for source in (dem, dem.compile_sampler(seed=0)):
        with pytest.raises(ValueError, match="kmax must be at least 0"):
            source.fault_count_distribution(-1)
        with pytest.raises(ValueError, match="kmin must be at least 0"):
            source.fault_count_distribution(-1, 3)
        with pytest.raises(ValueError, match="kmin = 4 is above kmax = 3"):
            source.fault_count_distribution(4, 3)
        with pytest.raises(TypeError):
            source.fault_count_distribution(1.5)
        with pytest.raises(TypeError):
            source.fault_count_distribution(1, 2.5)
        with pytest.raises(TypeError, match="needs kmax"):
            source.fault_count_distribution()
        # kmin alone is not read as kmax.
        with pytest.raises(ValueError, match="kmin = 2 was given without kmax"):
            source.fault_count_distribution(kmin=2)
        with pytest.raises(TypeError, match="either by position or by keyword"):
            source.fault_count_distribution(1, kmax=3)
        with pytest.raises(TypeError, match="either by position or by keyword"):
            source.fault_count_distribution(1, 2, 3)
        by_keyword = source.fault_count_distribution(kmin=1, kmax=3)
        assert np.array_equal(by_keyword.probabilities, source.fault_count_distribution(1, 3).probabilities)
    bad = DetectorErrorModel(3, 1, 0, [ErrorMechanism(float("nan"), [{0: 1}], "")])
    with pytest.raises(ValueError, match="NaN"):
        bad.fault_count_distribution(1)


# ---------------------------------------------------------------------------
# The conditional law

def _ten_mechanisms(with_always=False, grouped=False):
    """Ten counted mechanisms at d = 3, ranks 1 and 2, on 3 detectors and 1 observable.

    With `with_always`, a pi = 1 mechanism, a pi = 0 mechanism and one without entries are mixed in,
    so indices into `dem.mechanisms` differ from positions among the counted mechanisms. With
    `grouped` the probabilities repeat, in groups of 4, 3, 2 and 1 mechanisms that are interleaved;
    otherwise all ten differ and every group is a single mechanism.
    """
    probs = ([0.3, 0.05, 0.3, 0.12, 0.05, 0.3, 0.6, 0.05, 0.12, 0.3] if grouped
             else [0.05, 0.3, 0.12, 0.6, 0.02, 0.45, 0.2, 0.08, 0.33, 0.15])
    mechs = []
    for i, p in enumerate(probs):
        gens = [{i % 4: 1 + i % 2, (i + 1) % 4: 1}]
        if i % 3 == 0:
            gens.append({(i + 2) % 4: 2, (2 * i + 1) % 4: 1})
        mechs.append(ErrorMechanism(p, gens, f"m{i}"))
    if with_always:
        mechs.insert(2, ErrorMechanism(1.0, [{0: 1, 3: 2}, {1: 1}], "always"))
        mechs.insert(5, ErrorMechanism(0.0, [{1: 1}], "never"))
        mechs.insert(9, ErrorMechanism(0.4, [{}], "empty"))
    return DetectorErrorModel(3, 3, 1, mechs)


def _set_law(dem, k):
    """{fired set (tuple of indices into dem.mechanisms): probability given K = k}, by enumeration."""
    counted = _counted(dem)
    weights = {}
    for chosen in itertools.combinations(counted, k):
        w = 1.0
        for i in chosen:
            p = dem.mechanisms[i].probability
            w *= p / (1.0 - p)
        weights[chosen] = w
    total = sum(weights.values())
    return {chosen: w / total for chosen, w in weights.items()}


def _fired_distribution(dem, mech):
    """The law of what one fired mechanism adds, over all its coefficients, as a (d,) * n array."""
    d, n = dem.dimension, dem.num_detectors + dem.num_observables
    out = np.zeros((d,) * n)
    for coeffs in itertools.product(range(d), repeat=len(mech.generators)):
        v = [0] * n
        for a, g in zip(coeffs, mech.generators):
            for t, c in g.items():
                v[t] = (v[t] + a * c) % d
        out[tuple(v)] += 1.0 / d ** len(mech.generators)
    return out


def _conditional_law(dem, k):
    """The law of (detectors, observables) given K = k, summed over fired sets and coefficients."""
    d, n = dem.dimension, dem.num_detectors + dem.num_observables
    transforms = [np.fft.fftn(_fired_distribution(dem, m)) for m in dem.mechanisms]
    always = [i for i, m in enumerate(dem.mechanisms)
              if m.probability >= 1.0 and any(len(g) for g in m.generators)]
    total = np.zeros((d,) * n, dtype=complex)
    for chosen, weight in _set_law(dem, k).items():
        product = np.ones((d,) * n, dtype=complex)
        for i in itertools.chain(chosen, always):
            product = product * transforms[i]
        total += weight * product
    return np.clip(np.real(np.fft.ifftn(total)), 0.0, None).ravel()


def _chi2_p(counts, expected):
    """p-value of observed counts against expected counts, after checking that impossible outcomes have none."""
    counts, expected = np.asarray(counts, dtype=float), np.asarray(expected, dtype=float)
    assert counts[expected < 1e-9].sum() == 0
    big = expected >= 5
    assert big.sum() >= 2
    chi2 = ((counts[big] - expected[big]) ** 2 / expected[big]).sum()
    return stats.chi2.sf(chi2, big.sum() - 1)


def _fired_sets(sampler, k, shots):
    """The fired sets of `shots` shots with fault count k, through the internal selection step."""
    offsets, index = sampler._fault_count.draw(sampler._arrays, k, shots, fire=False)
    assert offsets.dtype == np.int64 and index.dtype == np.int64
    assert offsets.shape == (shots + 1,) and offsets[0] == 0 and offsets[-1] == len(index)
    return [tuple(index[a:b].tolist()) for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist())]


def _check_fired_sets(dem, sampler, k, shots):
    counted = set(_counted(dem))
    always = tuple(i for i, m in enumerate(dem.mechanisms)
                   if m.probability >= 1.0 and any(len(g) for g in m.generators))
    law = _set_law(dem, k)
    tally = dict.fromkeys(law, 0)
    for fired in _fired_sets(sampler, k, shots):
        # Increasing indices into dem.mechanisms: the k chosen ones and every always-on mechanism.
        assert list(fired) == sorted(set(fired))
        assert tuple(i for i in fired if i not in counted) == always
        tally[tuple(i for i in fired if i in counted)] += 1
    if len(law) == 1:
        assert list(tally.values()) == [shots]
        return
    keys = list(law)
    assert _chi2_p([tally[key] for key in keys], [law[key] * shots for key in keys]) > 1e-4


_BRANCHES = ["rejection", "groups", "poisson"]


def _force(monkeypatch, branch):
    """Makes every k > 0 start on one branch."""
    monkeypatch.setattr(fc, "_FORCE_BRANCH", branch)


def _outcome_counts(dem, det, obs):
    d, n = dem.dimension, dem.num_detectors + dem.num_observables
    values = np.concatenate([det, obs], axis=1)
    assert values.min() >= 0 and values.max() < d
    return np.bincount(np.ravel_multi_index(tuple(values.T), (d,) * n), minlength=d ** n)


# Forced rejection stops at k = 4: seven or ten distinct draws out of ten are accepted too rarely.
@pytest.mark.parametrize("branch,k", [("rejection", k) for k in (0, 1, 2, 3, 4)]
                         + [("groups", k) for k in (0, 1, 2, 3, 4, 7, 10)]
                         + [("poisson", k) for k in (0, 1, 2, 3, 4, 7, 10)])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("with_always", [False, True])
def test_fired_sets_follow_the_conditional_law(monkeypatch, branch, k, grouped, with_always):
    _force(monkeypatch, branch)
    dem = _ten_mechanisms(with_always, grouped)
    sampler = dem.compile_sampler(seed=100 + k)
    _check_fired_sets(dem, sampler, k, 200_000)
    plan = sampler._fault_count._plan
    if k or with_always:
        assert plan.branch == (branch if k else "rejection")


@pytest.mark.parametrize("branch", _BRANCHES)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("with_always", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
def test_shots_follow_the_conditional_law(monkeypatch, branch, grouped, with_always, k):
    _force(monkeypatch, branch)
    dem = _ten_mechanisms(with_always, grouped)
    shots = 300_000
    det, obs = dem.compile_sampler(seed=200 + k).sample_with_fault_count(k, shots)
    assert det.shape == (shots, 3) and obs.shape == (shots, 1) and det.dtype == obs.dtype == np.int64
    counts = _outcome_counts(dem, det, obs)
    if k == 0 and not with_always:
        assert counts[0] == shots
        return
    assert _chi2_p(counts, _conditional_law(dem, k) * shots) > 1e-4


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_three_branches_sample_the_same_law(monkeypatch, grouped, k):
    """Each pair of branches: a two-sample chi-square on the fired sets and on the outcomes."""
    dem = _ten_mechanisms(True, grouped)
    shots = 200_000
    sets, outcomes = {}, {}
    for branch in _BRANCHES:
        _force(monkeypatch, branch)
        sampler = dem.compile_sampler(seed=400 + k)
        fired = _fired_sets(sampler, k, shots)
        assert sampler._fault_count._plan.branch == branch
        tally = {}
        for chosen in fired:
            tally[chosen] = tally.get(chosen, 0) + 1
        sets[branch] = tally
        outcomes[branch] = _outcome_counts(dem, *sampler.sample_with_fault_count(k, shots))
    for one, two in itertools.combinations(_BRANCHES, 2):
        keys = sorted(set(sets[one]) | set(sets[two]))
        for a, b in ((np.array([sets[one].get(key, 0) for key in keys]),
                      np.array([sets[two].get(key, 0) for key in keys])), (outcomes[one], outcomes[two])):
            both = a + b
            keep = both >= 10
            chi2 = ((a[keep] - b[keep]) ** 2 / both[keep]).sum()
            assert stats.chi2.sf(chi2, keep.sum() - 1) > 1e-4, (one, two)


def test_conditional_laws_add_up_to_the_law_of_sample():
    """sum_k P(K = k) * (law given K = k) is the model's law, which checks the oracle and what K counts."""
    for with_always in (False, True):
        for grouped in (False, True):
            dem = _ten_mechanisms(with_always, grouped)
            dist, below, tail = dem.fault_count_distribution(10)
            assert tail == 0.0 and below == 0.0
            mixed = sum(dist[k] * _conditional_law(dem, k) for k in range(11))
            np.testing.assert_allclose(mixed, _exact_distribution(dem), atol=1e-12)


def _lopsided_model():
    """One mechanism holds almost all of the odds, so two independent draws nearly always coincide."""
    probs = [1.0 - 1e-9, 0.3, 0.2, 0.25, 0.1, 0.35, 0.15, 0.4, 0.05, 0.45]
    return DetectorErrorModel(3, 3, 1, [ErrorMechanism(p, [{i % 4: 1, (i + 1) % 4: 2}], "")
                                         for i, p in enumerate(probs)])


@pytest.mark.parametrize("k", [2, 3])
def test_low_acceptance_probability_takes_the_exact_group_draw(k):
    dem = _lopsided_model()
    sampler = dem.compile_sampler(seed=7)
    _check_fired_sets(dem, sampler, k, 200_000)
    draws = sampler._fault_count
    assert draws._plan.branch in ("groups", "poisson") and "rejection" not in draws._plan.order
    assert draws.acceptance(k) < 1e-6
    det, obs = sampler.sample_with_fault_count(k, 1000)
    assert det.shape == (1000, 3)


def _acceptance_by_enumeration(dem, k):
    """k! e_k(q) for the odds q of the counted mechanisms, normalized to sum 1."""
    odds = [Fraction(m.probability) / (1 - Fraction(m.probability)) for m in dem.mechanisms
            if 0.0 < m.probability < 1.0 and any(len(g) for g in m.generators)]
    total = sum(odds)
    e_k = sum(math.prod(c) for c in itertools.combinations([w / total for w in odds], k))
    return float(math.factorial(k) * e_k)


@pytest.mark.parametrize("model", ["distinct", "grouped", "always", "lopsided"])
def test_acceptance_probability_matches_enumeration(model):
    dem = {"distinct": _ten_mechanisms(), "grouped": _ten_mechanisms(grouped=True),
           "always": _ten_mechanisms(True, True), "lopsided": _lopsided_model()}[model]
    draws = dem.compile_sampler(seed=0)._fault_count
    for k in range(11):
        assert draws.acceptance(k) == pytest.approx(_acceptance_by_enumeration(dem, k), rel=1e-9), k
    assert draws.acceptance(11) == 0.0


def test_too_large_a_group_table_leaves_the_poisson_draw(monkeypatch):
    """Nothing is refused: without the group table, Poisson rejection draws the same law."""
    dem = _lopsided_model()
    monkeypatch.setattr(fc, "_MAX_TABLE_ENTRIES", 20)
    for k in (2, 3):
        sampler = dem.compile_sampler(seed=7)
        _check_fired_sets(dem, sampler, k, 200_000)
        plan = sampler._fault_count._plan
        # 10 distinct probabilities times k + 1 counts is more than 20 entries.
        assert plan.branch == "poisson" and "groups" not in plan.order and "groups" not in plan.costs
        assert plan.count_probability == pytest.approx(1.0 / plan.costs["poisson"] * (k + 2 * 10), rel=0.5)
    monkeypatch.setattr(fc, "_FORCE_BRANCH", "groups")
    with pytest.raises(ValueError, match="the groups branch cannot draw 2 of 10 mechanisms"):
        dem.compile_sampler(seed=7).sample_with_fault_count(2, 10)


def test_the_cheapest_branch_is_chosen():
    """Draws per shot: rejection k / acceptance, groups k plus a few steps per group, Poisson (k + 2 bins) / P_c."""
    n = 3000
    # One group per mechanism: the group draw walks 3000 groups per shot.
    dem = DetectorErrorModel(5, 4, 0, [ErrorMechanism(0.001 + 1e-7 * i, [{i % 4: 1}], "") for i in range(n)])
    sampler = dem.compile_sampler(seed=1)
    draws = sampler._fault_count
    sampler.sample_with_fault_count(100, 300)       # acceptance about exp(-100**2 / 6000) = 0.19
    plan = draws._plan
    assert 0.1 < plan.acceptance < 0.3 and plan.branch == "rejection"
    assert plan.costs["rejection"] == pytest.approx(100 / plan.acceptance)
    assert plan.costs["groups"] > n and plan.costs["poisson"] == pytest.approx(
        (100 + 2 * len(draws._plan.data("poisson")[1])) / plan.count_probability)
    # P_c(K = k) is about 1 / sqrt(2 pi k) at the tilt whose mean is k.
    assert plan.count_probability == pytest.approx(1 / math.sqrt(2 * math.pi * 100), rel=0.05)
    sampler.sample_with_fault_count(300, 300)       # acceptance about exp(-15)
    assert draws._plan.acceptance < 1e-5 and draws._plan.branch != "rejection"
    assert draws._plan.branch == min(draws._plan.costs, key=draws._plan.costs.get)
    # The same counts in one group: the group draw costs k and a few steps.
    same = DetectorErrorModel(5, 4, 0, [ErrorMechanism(0.001, [{i % 4: 1}], "") for i in range(n)])
    sampler = same.compile_sampler(seed=1)
    sampler.sample_with_fault_count(100, 300)
    assert sampler._fault_count._plan.branch == "groups"
    assert sampler._fault_count._plan.costs["groups"] < 100 + 50
    sampler.sample_with_fault_count(2, 300)
    assert sampler._fault_count._plan.branch == "rejection"
    # A block that gives up on a branch goes to the next cheapest, and the group draw ends every chain.
    assert sampler._fault_count._plan.order[-1] == "groups"
    assert sampler._fault_count._plan.limits["groups"] == fc._NO_LIMIT


def test_many_distinct_probabilities_draw_at_the_mean_by_poisson_rejection():
    """40,000 distinct small probabilities and 100 at 0.3: no refusal, and no table of groups times counts."""
    rng = np.random.default_rng(3)
    probs = np.concatenate([rng.uniform(1e-4, 2e-4, 40_000), np.full(100, 0.3)])
    dem = DetectorErrorModel(3, 50, 1, [ErrorMechanism(float(p), [{i % 51: 1 + i % 2}], "")
                                        for i, p in enumerate(probs)])
    sampler = dem.compile_sampler(seed=2)
    draws = sampler._fault_count
    mean = round(float(probs.sum()))
    assert mean == 36
    for k in (20, mean, 60, 90):
        offsets, index = draws.draw(sampler._arrays, k, 4000, fire=False)
        plan = draws._plan
        # Below the mean the heavy mechanisms rarely repeat and plain rejection is cheapest. From the
        # mean on it is Poisson rejection, at about sqrt(2 pi Var) tries per shot.
        assert plan.branch == ("rejection" if k == 20 else "poisson") and "groups" not in plan._data
        assert plan.costs["groups"] > 40_000 and 0.04 < plan.count_probability < 0.12
        rows = index.reshape(4000, k)
        assert np.all(np.diff(rows, axis=1) > 0) and rows.min() >= 0 and rows.max() < len(probs)
        # Given K = k the 100 heavy mechanisms hold most of the firings; the tilted model gives the mean.
        heavy = (rows >= 40_000).sum(axis=1).mean()
        shift = draws._analysis(k)["shift"]
        tilted = 1.0 / (1.0 + np.exp(-(shift + np.log(probs / (1.0 - probs)))))
        # The count of heavy firings given K = k is close to its tilted mean (they differ by O(1/k)).
        assert abs(heavy - tilted[40_000:].sum()) < 0.5
        det, obs = sampler.sample_with_fault_count(k, 500)
        assert det.shape == (500, 50)


@pytest.mark.parametrize("branch,k", [("rejection", 3), ("rejection", 4), ("rejection", 7), ("poisson", 3),
                                      ("poisson", 7)])
@pytest.mark.parametrize("factor", [1e-9, "half"])
def test_a_block_that_runs_out_of_tries_is_drawn_by_the_next_branch(monkeypatch, branch, k, factor):
    """With the retry limit cut down, blocks leave the forced branch for the next one, and the law still holds."""
    dem = _ten_mechanisms(True, True)
    _force(monkeypatch, branch)
    probe = dem.compile_sampler(seed=0)
    probe.sample_with_fault_count(k, 1)
    plan = probe._fault_count._plan
    accept = plan.acceptance if branch == "rejection" else plan.count_probability
    if factor == "half":
        # A limit of t tries per shot: a block of 256 shots survives with probability (1 - (1 - a)**t)**256.
        tries = math.log(1 - 0.5 ** (1 / 256)) / math.log(1 - accept)
        factor = tries * accept
    monkeypatch.setattr(fc, "_RETRY_FACTOR", factor)
    sampler = dem.compile_sampler(seed=500 + k)
    plan_limit = max(1, math.ceil(factor / accept))
    _check_fired_sets(dem, sampler, k, 200_000)
    plan = sampler._fault_count._plan
    assert plan.branch == branch and plan.limits[branch] == plan_limit and len(plan.order) >= 2
    # The fallback was needed: its arrays were built.
    assert plan.order[1] in plan._data
    det, obs = sampler.sample_with_fault_count(k, 200_000)
    assert _chi2_p(_outcome_counts(dem, det, obs), _conditional_law(dem, k) * 200_000) > 1e-4


@pytest.mark.parametrize("branch", ["rejection", "poisson"])
def test_a_redrawn_block_uses_bits_the_first_attempt_did_not_read(monkeypatch, branch):
    """One-shot calls with the retry limit at one try: the fallback must not see the bits that made the try fail.

    A redraw from the same block state is conditioned on the failure. On this model it gave
    P(both p = 0.5 mechanisms fire) = 0.285 against an exact 0.275.
    """
    dem = DetectorErrorModel(3, 4, 0, [ErrorMechanism(0.05, [{i % 4: 1}], "") for i in range(20)]
                             + [ErrorMechanism(0.5, [{i: 1}], "") for i in range(2)])
    _force(monkeypatch, branch)
    monkeypatch.setattr(fc, "_RETRY_FACTOR", 1e-9)
    sampler = dem.compile_sampler(seed=12)
    draws = sampler._fault_count
    law = _set_law(dem, 2)
    tally = dict.fromkeys(law, 0)
    calls = 40_000
    for _ in range(calls):
        _, index = draws.draw(sampler._arrays, 2, 1, fire=False)
        tally[tuple(index.tolist())] += 1
    assert draws._plan.order == [branch, "groups"] and draws._plan.limits[branch] == 1
    assert "groups" in draws._plan._data and 1 in draws._retry_streams
    keys = list(law)
    assert _chi2_p([tally[key] for key in keys], [law[key] * calls for key in keys]) > 1e-4
    both = tally[(20, 21)] / calls
    assert abs(both - law[(20, 21)]) < 4 * math.sqrt(law[(20, 21)] * (1 - law[(20, 21)]) / calls)
    # The same seed gives the same sets again, and the stream of `sample` is not involved.
    again = dem.compile_sampler(seed=12)
    first = [again._fault_count.draw(again._arrays, 2, 1, fire=False)[1].tolist() for _ in range(50)]
    fresh = dem.compile_sampler(seed=12)
    assert first == [fresh._fault_count.draw(fresh._arrays, 2, 1, fire=False)[1].tolist() for _ in range(50)]


def test_a_chain_without_the_group_draw_gives_up_after_a_fixed_number_of_attempts(monkeypatch):
    """No branch is left to spin: fallbacks that expect too many tries are dropped, and attempts are counted."""
    dem = _lopsided_model()
    monkeypatch.setattr(fc, "_MAX_TABLE_ENTRIES", 20)   # no group table
    sampler = dem.compile_sampler(seed=7)
    sampler.sample_with_fault_count(2, 10)
    plan = sampler._fault_count._plan
    # Rejection is accepted about once in 1e8 tries here, far above the Poisson limit, so it is not a fallback.
    assert plan.order == ["poisson"] and plan.limits["poisson"] < 10 ** 5 and 1 / plan.acceptance > 10 ** 6
    assert all(limit < fc._NO_LIMIT for limit in plan.limits.values())
    # With one try per shot allowed, a block of 256 shots never ends, and the call stops after 64 attempts.
    monkeypatch.setattr(fc, "_RETRY_FACTOR", 1e-9)
    stuck = dem.compile_sampler(seed=7)
    before = stuck.sample_with_fault_count(1, 300)
    with pytest.raises(RuntimeError, match="was not drawn in 64 attempts"):
        stuck.sample_with_fault_count(2, 256)
    assert len(stuck._fault_count._retry_streams) == 64
    # The failed call left the stream where it was.
    monkeypatch.setattr(fc, "_RETRY_FACTOR", 1000.0)
    stuck._fault_count._plan = None
    twin = dem.compile_sampler(seed=7)
    twin.sample_with_fault_count(1, 300)
    for a, b in zip(stuck.sample_with_fault_count(2, 300), twin.sample_with_fault_count(2, 300)):
        assert np.array_equal(a, b)
    assert before[0].shape == (300, 3)


def test_forced_rejection_at_a_tiny_acceptance_finishes(monkeypatch):
    """Ten distinct draws out of ten: about 3e-5 per try. The default guard hands the blocks to the group draw."""
    dem = _ten_mechanisms()
    _force(monkeypatch, "rejection")
    monkeypatch.setattr(fc, "_RETRY_FACTOR", 0.01)
    sampler = dem.compile_sampler(seed=9)
    sets = _fired_sets(sampler, 10, 3000)
    assert set(sets) == {tuple(range(10))}
    plan = sampler._fault_count._plan
    assert plan.acceptance < 1e-3 and plan.order[:1] == ["rejection"] and plan.order[-1] == "groups"
    _check_fired_sets(dem, sampler, 7, 100_000)


def test_all_counted_mechanisms_firing_and_extreme_probabilities():
    """k = n needs no table, and odds from 1e-300 to 1e15 neither overflow nor leave the support."""
    probs = [1e-300, 2.0 ** -1000, 1.0 - 1e-15, 0.5, 1e-12, 0.999999]
    dem = DetectorErrorModel(2, 6, 0, [ErrorMechanism(p, [{i: 1}], "") for i, p in enumerate(probs)])
    sampler = dem.compile_sampler(seed=3)
    for k in range(7):
        sets = _fired_sets(sampler, k, 2000)
        assert all(len(s) == k and list(s) == sorted(set(s)) for s in sets)
    assert set(_fired_sets(sampler, 6, 10)) == {(0, 1, 2, 3, 4, 5)}
    # Given K = 2, the two heaviest mechanisms (indices 2 and 5) fire in all but about 1e-6 of the shots.
    sets = _fired_sets(sampler, 2, 20_000)
    assert sum(s == (2, 5) for s in sets) > 19_900
    assert sampler._fault_count._plan.branch != "rejection"


def test_the_branches_agree_on_a_wide_model(monkeypatch):
    """300 counted mechanisms in 23 groups and k = 30: all draws give sorted sets with the same inclusion rates."""
    dem = _wide_model()
    k, shots = 30, 40_000
    counts = []
    for branch in _BRANCHES:
        _force(monkeypatch, branch)
        sampler = dem.compile_sampler(seed=21)
        offsets, index = sampler._fault_count.draw(sampler._arrays, k, shots, fire=False)
        assert sampler._fault_count._plan.branch == branch
        rows = index.reshape(shots, k + 1)
        assert np.all(np.diff(rows, axis=1) > 0) and np.all(rows[:, -1] == 300)  # 300 is the pi = 1 mechanism
        assert np.array_equal(offsets, np.arange(shots + 1) * (k + 1))
        counts.append(np.bincount(rows[:, :-1].ravel(), minlength=300)[:300])
    a = counts[0]
    assert a.min() > 500
    for b in counts[1:]:
        # Two independent samples of the same inclusion probabilities.
        z = (a - b) / np.sqrt(a + b)
        assert np.abs(z).max() < 4.5 and abs(z.mean()) < 0.3
    # Odds ratios between mechanisms of different probability show in the inclusion rates.
    probs = np.array([m.probability for m in dem.mechanisms[:300]])
    assert a[probs > 0.1].mean() > 2.5 * a[probs < 0.03].mean()


def test_rows_only_move_the_targets_of_the_fired_mechanisms():
    """Mechanism i owns detector i, so a row's support lies in the fired set of the same blocks."""
    n = 40
    dem = DetectorErrorModel(5, n, 0, [ErrorMechanism(0.01 + 0.002 * i, [{i: 1 + i % 4}], "") for i in range(n)])
    for k in (1, 3, 7):
        det, _ = dem.compile_sampler(seed=11).sample_with_fault_count(k, 5000)
        sets = _fired_sets(dem.compile_sampler(seed=11), k, 5000)
        fired = np.zeros((5000, n), dtype=bool)
        for s, chosen in enumerate(sets):
            fired[s, list(chosen)] = True
        assert not det[~fired].any()
        # A fired mechanism draws a uniform coefficient on Z_5, so it shows in 4/5 of its shots.
        share = np.count_nonzero(det[fired]) / (5000 * k)
        assert abs(share - 0.8) < 5 * math.sqrt(0.16 / (5000 * k))


# ---------------------------------------------------------------------------
# Large dimensions: no enumeration, checks that hold for any d

_LARGE_DIMENSIONS = [65537, 1000003, 2147483629]
_MASK64 = (1 << 64) - 1


def _xoshiro_next(state):
    """One step of xoshiro256** on a list of four Python ints. Returns the output and updates the list."""
    s0, s1, s2, s3 = state
    x = (s1 * 5) & _MASK64
    result = ((((x << 7) | (x >> 57)) & _MASK64) * 9) & _MASK64
    t = (s1 << 17) & _MASK64
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = ((s3 << 45) | (s3 >> 19)) & _MASK64
    state[:] = [s0, s1, s2, s3]
    return result


def _reference_rows(dem, offsets, index, states, shots):
    """Fires a fired list in plain Python integers: the rows `sample_with_fault_count` must return.

    Block c of 256 shots draws from states[c]. Each generator of each listed mechanism takes one
    coefficient, the top 32 bits of a draw times d shifted down by 32, after rejecting draws whose
    low half falls below 2**32 mod d (Lemire's method). The products are exact Python integers.
    """
    d = dem.dimension
    width = dem.num_detectors + dem.num_observables
    reject_below = (1 << 32) % d
    rows = np.zeros((shots, width), dtype=np.int64)
    for c in range(-(-shots // 256)):
        state = [int(x) for x in states[c]]
        for s in range(c * 256, min((c + 1) * 256, shots)):
            row = [0] * width
            for e in range(int(offsets[s]), int(offsets[s + 1])):
                for gen in dem.mechanisms[int(index[e])].generators:
                    while True:
                        prod = (_xoshiro_next(state) >> 32) * d
                        if prod & 0xFFFFFFFF >= reject_below:
                            break
                    a = prod >> 32
                    for t, v in gen.items():
                        row[t] = (row[t] + a * v) % d
            rows[s] = row
    return rows


def _large_model(d):
    """60 mechanisms of ranks 1 to 3 with coefficients up to d - 1, in a few probability groups."""
    mechs = []
    for i in range(60):
        gens = [{(3 * i + 5 * j + 7 * t) % 22: (d - 1 - 977 * i - 31 * j - t) % d or 1 for t in range(1 + (i + j) % 4)}
                for j in range(1 + i % 3)]
        mechs.append(ErrorMechanism([0.02, 0.05, 0.02, 0.3, 1.0, 0.05, 0.0][i % 7], gens, f"m{i}"))
    return DetectorErrorModel(d, 20, 2, mechs)


@pytest.mark.parametrize("d", _LARGE_DIMENSIONS)
@pytest.mark.parametrize("branch", _BRANCHES)
def test_large_dimension_rows_match_a_python_reference_on_the_same_stream(monkeypatch, d, branch):
    _force(monkeypatch, branch)
    dem = _large_model(d)
    stream = dem_module._BlockStream(fc._fault_count_seed(np.random.SeedSequence(31)))
    first_block = 0
    sampler, twin = dem.compile_sampler(seed=31), dem.compile_sampler(seed=31)
    # Forced rejection only suits a small k: 24 distinct draws among 43 mechanisms are almost never accepted.
    for k, shots in ((5, 600), (0, 10), (3 if branch == "rejection" else 24, 300)):
        det, obs = sampler.sample_with_fault_count(k, shots)
        offsets, index = twin._fault_count.draw(twin._arrays, k, shots, fire=False)
        assert sampler._fault_count._plan.branch == (branch if k else "rejection")
        n_blocks = -(-shots // 256)
        # A call takes two stream blocks per block of shots: the even ones choose, the odd ones fire.
        states = stream.states(first_block, 2 * n_blocks)[1::2]
        first_block += 2 * n_blocks
        want = _reference_rows(dem, offsets, index, states, shots)
        assert np.array_equal(np.concatenate([det, obs], axis=1), want)
        assert want.max() > d // 2  # the values use the whole range


@pytest.mark.parametrize("d", _LARGE_DIMENSIONS)
def test_large_dimension_law_of_a_single_mechanism(d):
    """With one mechanism and k = 1, every row is a uniform multiple of its generator (or pair of generators)."""
    shots = 40_000
    gen = {0: d - 2, 1: 12345 % d, 3: d // 3}
    det, obs = DetectorErrorModel(d, 3, 1, [ErrorMechanism(0.01, [gen], "")]).compile_sampler(
        seed=d).sample_with_fault_count(1, shots)
    rows = np.concatenate([det, obs], axis=1)
    assert rows.min() >= 0 and rows.max() < d and not rows[:, 2].any()
    # row = a * gen, so a = row[0] / gen[0], and the other entries follow from it.
    a = [int(x) * pow(gen[0], -1, d) % d for x in rows[:, 0].tolist()]
    assert rows[:, 1].tolist() == [x * gen[1] % d for x in a]
    assert rows[:, 3].tolist() == [x * gen[3] % d for x in a]
    # a is uniform on Z_d: sixteen equal ranges get equal shares.
    counts = np.bincount(np.array(a) * 16 // d, minlength=16)
    assert stats.chisquare(counts).pvalue > 1e-4
    # Two generators on separate targets get independent uniform coefficients.
    pair = DetectorErrorModel(d, 2, 0, [ErrorMechanism(0.5, [{0: 1}, {1: d - 1}], "")])
    det, _ = pair.compile_sampler(seed=d + 1).sample_with_fault_count(1, shots)
    table = np.zeros((4, 4))
    np.add.at(table, (det[:, 0] * 4 // d, (-det[:, 1] % d) * 4 // d), 1)
    assert stats.chisquare(table.ravel()).pvalue > 1e-4


@pytest.mark.parametrize("d", _LARGE_DIMENSIONS)
@pytest.mark.parametrize("branch", _BRANCHES)
def test_large_dimension_rows_keep_to_the_fired_mechanisms(monkeypatch, d, branch):
    """Mechanism i owns detector i: a row has a non-zero entry exactly where a fired coefficient is non-zero."""
    _force(monkeypatch, branch)
    n, k, shots = 400, 12, 3000
    dem = DetectorErrorModel(d, n, 0, [ErrorMechanism([0.01, 0.02, 0.05][i % 3], [{i: d - 1 - i}], "")
                                       for i in range(n)])
    det, _ = dem.compile_sampler(seed=3).sample_with_fault_count(k, shots)
    twin = dem.compile_sampler(seed=3)
    offsets, index = twin._fault_count.draw(twin._arrays, k, shots, fire=False)
    assert np.array_equal(offsets, np.arange(shots + 1) * k)
    fired = np.zeros((shots, n), dtype=bool)
    fired[np.repeat(np.arange(shots), k), index] = True
    assert fired.sum() == shots * k  # k different mechanisms in every shot
    assert det.min() >= 0 and det.max() < d and not det[~fired].any()
    # A coefficient is 0 with probability 1/d, so at most a handful of the 36000 fired entries are 0.
    assert shots * k - np.count_nonzero(det) <= 5 + 10 * shots * k // d
    # Mechanisms of probability 0.05 are chosen about five times as often as those of 0.01.
    per_class = [fired[:, c::3].sum() for c in range(3)]
    assert 4.0 < per_class[2] / per_class[0] < 6.5


@pytest.mark.parametrize("d,dtypes", [
    (3, [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64, int, "auto"]),
    (65537, [np.int32, np.uint32, np.int64, np.uint64, "auto"]),
    (2147483629, [np.int32, np.uint32, np.int64, np.uint64, int, "auto"])])
def test_rows_come_in_the_dtype_of_the_sampler_with_the_same_values(monkeypatch, d, dtypes):
    dem = _large_model(d)
    for branch in _BRANCHES:
        _force(monkeypatch, branch)
        want = dem.compile_sampler(seed=8).sample_with_fault_count(4, 700)
        assert want[0].dtype == want[1].dtype == np.int64
        for dtype in dtypes:
            sampler = dem.compile_sampler(seed=8, dtype=dtype)
            det, obs = sampler.sample_with_fault_count(4, 700)
            assert det.dtype == obs.dtype == sampler.dtype
            assert np.array_equal(det, want[0]) and np.array_equal(obs, want[1])
    # The estimator compares in int64, whatever the dtype of the rows and of the predictions.
    small = _code_model(0.04)
    decode = _lookup_decoder(small)
    plain = stratified_logical_error_rate(small, decode, 4, 2000, seed=3)
    narrow = stratified_logical_error_rate(small.compile_sampler(seed=3, dtype=np.uint8),
                                           lambda x: decode(x).astype(np.uint8), 4, 2000)
    assert narrow.failures.tolist() == plain.failures.tolist()
    # The estimator's own dtype argument, for a model.
    seen = []
    by_argument = stratified_logical_error_rate(small, lambda x: seen.append(x.dtype) or decode(x), 4, 2000, seed=3,
                                                dtype="auto")
    assert by_argument.failures.tolist() == plain.failures.tolist() and set(seen) == {np.dtype(np.uint8)}
    with pytest.raises(ValueError, match="a compiled sampler has its own dtype"):
        stratified_logical_error_rate(small.compile_sampler(seed=3), decode, 1, 10, dtype=np.uint8)
    with pytest.raises(ValueError, match="cannot hold the residues mod 65537"):
        stratified_logical_error_rate(_large_model(65537), decode, 1, 10, dtype=np.uint8)
    with pytest.raises(ValueError, match="cannot hold the residues mod 65537"):
        _large_model(65537).compile_sampler(seed=1, dtype=np.uint16)


def test_sampling_refusals():
    dem = _ten_mechanisms(with_always=True)
    sampler = dem.compile_sampler(seed=0)
    with pytest.raises(ValueError, match="at least 0"):
        sampler.sample_with_fault_count(-1, 10)
    with pytest.raises(ValueError, match="cannot make 11 mechanisms fire: the model has 10 mechanisms"):
        sampler.sample_with_fault_count(11, 10)
    with pytest.raises(ValueError, match="cannot draw -1 shots"):
        sampler.sample_with_fault_count(1, -1)
    with pytest.raises(TypeError):
        sampler.sample_with_fault_count(1.0, 10)
    with pytest.raises(TypeError):
        sampler.sample_with_fault_count(1, 2.5)
    det, obs = sampler.sample_with_fault_count(np.int64(3), np.int32(0))
    assert det.shape == (0, 3) and obs.shape == (0, 1)
    empty = DetectorErrorModel(3, 2, 1).compile_sampler(seed=0)
    det, obs = empty.sample_with_fault_count(0, 5)
    assert not det.any() and det.shape == (5, 2) and obs.shape == (5, 1)
    with pytest.raises(ValueError, match="cannot make 1 mechanisms fire"):
        empty.sample_with_fault_count(1, 5)


# ---------------------------------------------------------------------------
# The random stream

def _wide_model():
    probs = [0.02 + 0.004 * (i % 23) for i in range(300)] + [1.0, 0.0]
    return DetectorErrorModel(7, 12, 2, [ErrorMechanism(p, [{i % 14: 1 + i % 6, (3 * i + 1) % 14: 2}] +
                                                        ([{(5 * i) % 14: 3}] if i % 4 == 0 else []), "")
                                         for i, p in enumerate(probs)])


def test_sample_rows_do_not_change_when_fault_count_calls_come_in_between():
    dem = _wide_model()
    want = dem.sample(3000, seed=42)
    sampler = dem.compile_sampler(seed=42)
    parts = []
    for i, shots in enumerate((1, 255, 300, 1000, 1444)):
        sampler.sample_with_fault_count(i % 5, 100 * i + 1)
        parts.append(sampler.sample(shots))
        sampler.fault_count_distribution(4)
    assert np.array_equal(np.concatenate([p[0] for p in parts]), want[0])
    assert np.array_equal(np.concatenate([p[1] for p in parts]), want[1])


def test_fault_count_rows_do_not_depend_on_sample_calls():
    dem = _wide_model()
    plain = dem.compile_sampler(seed=9)
    mixed = dem.compile_sampler(seed=9)
    for k, shots in ((2, 700), (0, 10), (5, 256), (1, 1)):
        mixed.sample(shots + 3)
        a, b = plain.sample_with_fault_count(k, shots), mixed.sample_with_fault_count(k, shots)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_fault_count_rows_differ_between_calls_seeds_and_from_sample():
    dem = _wide_model()
    sampler = dem.compile_sampler(seed=9)
    first, second = sampler.sample_with_fault_count(4, 512), sampler.sample_with_fault_count(4, 512)
    assert not np.array_equal(first[0], second[0])
    other = dem.compile_sampler(seed=10).sample_with_fault_count(4, 512)
    assert not np.array_equal(first[0], other[0])
    # A call of n shots takes whole blocks: 300 shots are the first 300 of 512.
    again = dem.compile_sampler(seed=9).sample_with_fault_count(4, 300)
    assert np.array_equal(again[0], first[0][:300]) and np.array_equal(again[1], first[1][:300])


@pytest.mark.parametrize("threads", [2, 3, 16])
def test_fault_count_rows_do_not_depend_on_thread_count(monkeypatch, threads):
    dem = _wide_model()

    def rows(branch):
        sampler = dem.compile_sampler(seed=77)
        out = [sampler.sample_with_fault_count(k, shots) for k, shots in ((3, 5000), (0, 300), (40, 2500))]
        assert sampler._fault_count._plan.branch == branch
        fired = sampler._fault_count.draw(sampler._arrays, 6, 3000, fire=False)
        return [x for pair in out for x in pair] + list(fired)

    for branch in _BRANCHES:
        _force(monkeypatch, branch)
        # A low retry limit on the last pass, so that blocks change branch in the middle of a batch.
        for factor in (1000.0, 2.0):
            monkeypatch.setattr(fc, "_RETRY_FACTOR", factor)
            monkeypatch.setattr(fc, "_thread_count", lambda: 1)
            monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 200_000)
            monkeypatch.setattr(fc, "_SAMPLE_TASKS_PER_THREAD", 8)
            monkeypatch.setattr(fc, "_BATCH_BLOCKS", 64)
            want = rows(branch)
            monkeypatch.setattr(fc, "_thread_count", lambda: threads)
            monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
            for tasks_per_thread in (1, 3, 100):
                monkeypatch.setattr(fc, "_SAMPLE_TASKS_PER_THREAD", tasks_per_thread)
                for batch in (1, 5, 64):
                    monkeypatch.setattr(fc, "_BATCH_BLOCKS", batch)
                    for a, b in zip(rows(branch), want):
                        assert np.array_equal(a, b)


def test_fired_list_buffer_of_a_task_is_bounded_in_bytes(monkeypatch):
    """A task holds the fired list of its batch of blocks: at most _BATCH_BYTES, or one block if that is more."""
    for per in (1, 7, 100, 4000, 16_384, 10 ** 6):
        for n_chunks in (1, 3, 64, 2048, 10 ** 6):
            for n_threads in (1, 4, 64):
                batch = fc._batch_blocks(n_chunks, n_threads, per)
                assert 1 <= batch <= fc._BATCH_BLOCKS
                assert batch == 1 or batch * 256 * per * 8 <= fc._BATCH_BYTES
                assert batch == 1 or batch * n_threads * fc._SAMPLE_TASKS_PER_THREAD <= n_chunks
    assert fc._batch_blocks(10 ** 6, 1, 4000) == fc._BATCH_BYTES // (256 * 8 * 4000) == 4
    # Measured: 300 fired mechanisms per shot and 32768 shots on one thread, with a budget of 1 MiB.
    import tracemalloc
    dem = DetectorErrorModel(3, 4, 1, [ErrorMechanism(0.02, [{i % 5: 1}], "") for i in range(20_000)])
    monkeypatch.setattr(fc, "_thread_count", lambda: 1)
    sampler = dem.compile_sampler(seed=1)
    sampler.sample_with_fault_count(300, 256)
    want = dem.compile_sampler(seed=1)
    want.sample_with_fault_count(300, 256)
    want = want.sample_with_fault_count(300, 32_768)
    monkeypatch.setattr(fc, "_BATCH_BYTES", 1 << 20)
    tracemalloc.start()
    det, obs = sampler.sample_with_fault_count(300, 32_768)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(det, want[0]) and np.array_equal(obs, want[1])  # the batch size changes no value
    # The rows, one fired list of at most 1 MiB, the block states and small change. Uncapped it is 39 MiB.
    assert peak - det.nbytes - obs.nbytes < 3 * (1 << 20)


def test_marker_arrays_are_kept_by_the_sampler(monkeypatch):
    """The arrays over all counted mechanisms are made once per thread, not once per call."""
    dem = _wide_model()
    for branch in ("rejection", "groups"):
        _force(monkeypatch, branch)
        monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 200_000)
        monkeypatch.setattr(fc, "_thread_count", lambda: 1)
        sampler = dem.compile_sampler(seed=5)
        draws = sampler._fault_count
        assert draws._scratch == []
        sampler.sample_with_fault_count(5, 1)
        (mark, epoch), = draws._scratch
        assert mark.shape == (300,) and mark.dtype == np.int64 and epoch[0] >= 1
        before = int(epoch[0])
        for k, shots in ((5, 1), (9, 700), (0, 3), (5, 1)):
            sampler.sample_with_fault_count(k, shots)
        assert len(draws._scratch) == 1 and draws._scratch[0][0] is mark
        # The stamps go on: one per try (rejection) or per shot (groups), and none for k = 0.
        assert int(epoch[0]) >= before + 702 and int(mark.max()) <= int(epoch[0])
        # With several threads there is one array per thread at most.
        monkeypatch.setattr(fc, "_thread_count", lambda: 3)
        monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
        for _ in range(4):
            sampler.sample_with_fault_count(9, 5000)
        assert 1 <= len(draws._scratch) <= 3 and any(m is mark for m, _ in draws._scratch)


def test_both_streams_come_from_the_seed_and_the_callers_seed_sequence_is_not_changed():
    dem = _wide_model()
    seq = np.random.SeedSequence(123, spawn_key=(4,))
    a = dem.compile_sampler(seed=seq)
    rows = a.sample_with_fault_count(3, 400)
    assert seq.n_children_spawned == 0
    b = dem.compile_sampler(seed=np.random.SeedSequence(123, spawn_key=(4,)))
    assert np.array_equal(rows[0], b.sample_with_fault_count(3, 400)[0])
    assert np.array_equal(a.sample(100)[0], b.sample(100)[0])
    # A seed given as an int and as its SeedSequence are the same seed, for both streams.
    c, e = dem.compile_sampler(seed=5), dem.compile_sampler(seed=np.random.SeedSequence(5))
    assert np.array_equal(c.sample_with_fault_count(2, 300)[0], e.sample_with_fault_count(2, 300)[0])
    # The fault-count seed is a child of the sampler's seed that `spawn` would not hand out soon.
    child = fc._fault_count_seed(seq)
    assert child.entropy == seq.entropy and child.spawn_key == (4, fc._FAULT_COUNT_SPAWN_WORD)
    assert child.pool_size == seq.pool_size
    # With seed=None both streams hang off one fresh entropy value.
    fresh = dem.compile_sampler()
    entropy = fresh._fault_count._seed.entropy
    replay = dem.compile_sampler(seed=np.random.SeedSequence(entropy))
    assert np.array_equal(fresh.sample(300)[0], replay.sample(300)[0])
    assert np.array_equal(fresh.sample_with_fault_count(3, 300)[0], replay.sample_with_fault_count(3, 300)[0])
    assert dem.compile_sampler()._fault_count._seed.entropy != entropy


def test_fixed_seed_values_of_sample_with_fault_count():
    """The rows for a fixed seed, so that a change to the fault-count stream shows up."""
    dem = DetectorErrorModel(3, 3, 1, [ErrorMechanism(0.1 + 0.05 * i, [{i % 4: 1, (i + 1) % 4: 2}], "")
                                       for i in range(6)])
    det, obs = dem.compile_sampler(seed=2024).sample_with_fault_count(2, 4)
    again = dem.compile_sampler(seed=2024).sample_with_fault_count(2, 4)
    assert np.array_equal(det, again[0]) and np.array_equal(obs, again[1])
    assert np.concatenate([det, obs], axis=1).tolist() == [[2, 1, 2, 1], [0, 2, 2, 2], [2, 0, 1, 0], [2, 2, 2, 0]]


# ---------------------------------------------------------------------------
# The stratified estimator

def _code_model(p, with_always=False):
    """A small d = 3 model: 4 detectors, 1 observable, 14 mechanisms of ranks 1 and 2."""
    mechs = []
    for i in range(5):
        # A chain of data errors, each seen by two neighbouring detectors (one at the ends).
        gen = {t: v for t, v in ((i - 1, 2), (i, 1)) if 0 <= t < 4}
        if i == 0:
            gen[4] = 1
        mechs.append(ErrorMechanism(p * (1 + 0.2 * i), [dict(sorted(gen.items()))], f"data{i}"))
    for i in range(4):
        mechs.append(ErrorMechanism(p * 0.7, [{i: 1}], f"meas{i}"))
    for i in range(3):
        mechs.append(ErrorMechanism(p * 0.5, [{i: 1, i + 1: 1}, {i + 1: 2, 4: 1}], f"pair{i}"))
    mechs.append(ErrorMechanism(p * 0.3, [{0: 1, 3: 1, 4: 2}], "long"))
    mechs.append(ErrorMechanism(p * 0.4, [{1: 1, 2: 2}, {4: 1}], "obs"))
    if with_always:
        mechs.insert(3, ErrorMechanism(1.0, [{2: 1, 4: 1}], "always"))
    return DetectorErrorModel(3, 4, 1, mechs)


def _lookup_decoder(dem):
    """Maximum-likelihood decoding by table: the most likely observable value for each syndrome."""
    d, nd = dem.dimension, dem.num_detectors
    joint = _exact_distribution(dem).reshape((d,) * (nd + dem.num_observables))
    best = joint.reshape(d ** nd, d).argmax(axis=1)
    calls = []

    def decode(detections):
        calls.append(len(detections))
        flat = np.ravel_multi_index(tuple(np.asarray(detections).T), (d,) * nd)
        return best[flat].reshape(-1, 1)

    decode.calls = calls
    return decode


@pytest.mark.parametrize("with_always", [False, True])
def test_stratified_estimate_agrees_with_direct_sampling(with_always):
    dem = _code_model(0.04, with_always)
    decode = _lookup_decoder(dem)
    shots = 400_000
    det, obs = dem.sample(shots, seed=1)
    direct = np.count_nonzero((decode(det) != obs).any(axis=1)) / shots
    direct_error = math.sqrt(direct * (1 - direct) / shots)
    assert 0.005 < direct < 0.2
    # Every stratum: the tail is 0 and the estimate is unbiased.
    decode.calls.clear()
    full = stratified_logical_error_rate(dem, decode, 14, 60_000, seed=2)
    assert isinstance(full, FaultCountEstimate)
    assert full.tail == 0.0 and full.below == 0.0 and full.unsampled == 0.0 and full.kmin == 0
    assert full.upper_bound == full.estimate + full.zero_failure_bound
    z = (full.estimate - direct) / math.hypot(full.standard_error, direct_error)
    assert abs(z) < 4, (full.estimate, direct, z)
    dist, _, _ = dem.fault_count_distribution(14)
    assert np.array_equal(full.probabilities, dist)
    assert full.rates.tolist() == (full.failures / full.shots).tolist()
    assert full.estimate == pytest.approx(float((dist * full.rates).sum()), rel=1e-12)
    if with_always:
        assert full.shots.tolist() == [60_000] * 15
    else:
        # K = 0 is the zero shot: one decoded shot gives f_0 exactly.
        assert full.shots.tolist() == [1] + [60_000] * 14
        assert full.failures[0] == 0 and full.rate_errors[0] == 0.0 and decode.calls[0] == 1
    # A truncated sum brackets the direct estimate.
    cut = stratified_logical_error_rate(dem.compile_sampler(seed=3), decode, 3, [1000, 50_000, 50_000, 50_000])
    assert cut.tail == pytest.approx(float(dist[4:].sum()), rel=1e-9)
    assert cut.estimate - 4 * math.hypot(cut.standard_error, direct_error) < direct
    assert direct < cut.upper_bound + 4 * math.hypot(cut.standard_error, direct_error)
    assert cut.upper_bound == cut.estimate + cut.tail + cut.zero_failure_bound
    assert 0 < cut.tail < 0.05
    # A window that starts above 0: the strata below it are a second bound.
    window = stratified_logical_error_rate(dem.compile_sampler(seed=4), decode, 4, 50_000, kmin=1)
    assert window.kmin == 1 and window.shots.tolist() == [50_000] * 4
    assert np.array_equal(window.probabilities, dist[1:5])
    assert window.below == pytest.approx(float(dist[0]), rel=1e-12)
    assert window.tail == pytest.approx(float(dist[5:].sum()), rel=1e-9)
    assert window.upper_bound == window.estimate + window.tail + window.below + window.zero_failure_bound
    slack = 4 * math.hypot(window.standard_error, direct_error)
    assert window.estimate - slack < direct < window.upper_bound + slack


def test_stratified_estimate_does_not_assume_the_zero_syndrome_decodes_to_zero():
    dem = _code_model(0.04)
    good = _lookup_decoder(dem)

    def bad(detections):
        out = good(detections).copy()
        out[~np.asarray(detections).any(axis=1)] = 1
        return out

    result = stratified_logical_error_rate(dem, bad, 2, 2000, seed=0)
    assert result.shots[0] == 1 and result.failures[0] == 1 and result.rates[0] == 1.0
    assert result.estimate >= result.probabilities[0]


def test_stratified_estimate_bookkeeping():
    dem = _code_model(0.04)
    decode = _lookup_decoder(dem)
    # Strata above the number of counted mechanisms have probability 0 and are not sampled.
    result = stratified_logical_error_rate(dem, decode, 16, 300, seed=0)
    assert result.probabilities[15:].tolist() == [0.0, 0.0] and result.shots[15:].tolist() == [0, 0]
    assert result.unsampled == 0.0 and result.tail == 0.0
    # A stratum given 0 shots is reported as unsampled mass.
    skipped = stratified_logical_error_rate(dem, decode, 3, [5, 0, 400, 400], seed=0)
    assert skipped.shots.tolist() == [1, 0, 400, 400] and skipped.rates[1] == 0.0
    assert skipped.unsampled == skipped.probabilities[1]
    assert skipped.upper_bound == (skipped.estimate + skipped.tail + skipped.unsampled
                                   + skipped.zero_failure_bound)
    # Strata without a failure add the rule-of-three bound P(K = k) * 3 / shots. The exact K = 0 stratum adds none.
    quiet = DetectorErrorModel(3, 6, 1, [ErrorMechanism(0.1, [{i: 1}], "") for i in range(6)])
    never = stratified_logical_error_rate(quiet, lambda x: x[:, :1] * 0, 3, [7, 2, 40, 1000], seed=1)
    assert never.failures.tolist() == [0, 0, 0, 0] and never.shots.tolist() == [1, 2, 40, 1000]
    assert never.estimate == 0.0 and never.standard_error == 0.0
    want = never.probabilities[1] * 1.0 + never.probabilities[2] * 3 / 40 + never.probabilities[3] * 3 / 1000
    assert never.zero_failure_bound == pytest.approx(want, rel=1e-12)
    assert never.upper_bound == pytest.approx(want + never.tail, rel=1e-12)
    always_wrong = stratified_logical_error_rate(quiet, lambda x: x[:, :1] * 0 + 1, 3, 50, seed=1)
    assert always_wrong.zero_failure_bound == 0.0 and always_wrong.estimate == pytest.approx(1 - always_wrong.tail)
    # With a pi = 1 mechanism the K = 0 stratum is sampled like the others, so it counts.
    quiet.mechanisms.append(ErrorMechanism(1.0, [{0: 1}], ""))
    sampled = stratified_logical_error_rate(quiet, lambda x: x[:, :1] * 0, 1, 50, seed=1)
    assert sampled.shots.tolist() == [50, 50]
    assert sampled.zero_failure_bound == pytest.approx(sampled.probabilities.sum() * 3 / 50, rel=1e-12)
    # Batches that are multiples of 256 draw the same shots as one batch.
    one = stratified_logical_error_rate(dem, decode, 4, 3000, seed=8)
    decode.calls.clear()
    many = stratified_logical_error_rate(dem, decode, 4, 3000, seed=8, batch_size=512)
    assert many.failures.tolist() == one.failures.tolist() and max(decode.calls) == 512
    # Predictions may be any representatives mod d, in any integer dtype.
    shifted = stratified_logical_error_rate(dem, lambda x: (decode(x) + 3).astype(np.int16), 4, 3000, seed=8)
    assert shifted.failures.tolist() == one.failures.tolist()
    # A compiled sampler goes on with its own fault-count stream.
    sampler = dem.compile_sampler(seed=8)
    assert stratified_logical_error_rate(sampler, decode, 4, 3000).failures.tolist() == one.failures.tolist()
    assert stratified_logical_error_rate(sampler, decode, 4, 3000).failures.tolist() != one.failures.tolist()


def test_stratified_estimate_refusals():
    dem = _code_model(0.04)
    decode = _lookup_decoder(dem)
    with pytest.raises(ValueError, match="kmax must be at least 0"):
        stratified_logical_error_rate(dem, decode, -1, 10)
    with pytest.raises(ValueError, match="kmin = 3 is above kmax = 2"):
        stratified_logical_error_rate(dem, decode, 2, 10, kmin=3)
    with pytest.raises(ValueError, match=r"shots has 2 entries, but the window 0 \.\. 2 needs 3"):
        stratified_logical_error_rate(dem, decode, 2, [10, 10])
    with pytest.raises(ValueError, match="cannot draw -5 shots"):
        stratified_logical_error_rate(dem, decode, 1, [10, -5])
    with pytest.raises(ValueError, match="batch_size must be positive"):
        stratified_logical_error_rate(dem, decode, 1, 10, batch_size=0)
    with pytest.raises(ValueError, match="a compiled sampler has its own seed"):
        stratified_logical_error_rate(dem.compile_sampler(seed=1), decode, 1, 10, seed=1)
    with pytest.raises(ValueError, match="decode returned an array of shape"):
        stratified_logical_error_rate(dem, lambda x: np.zeros(len(x), dtype=np.int64), 1, 10)
    with pytest.raises(TypeError):
        stratified_logical_error_rate(dem, decode, 1.5, 10)
    with pytest.raises(TypeError):
        stratified_logical_error_rate(dem, decode, 1, 10.0)


@pytest.mark.parametrize("with_always", [False, True])
def test_post_selected_counts_agree_with_direct_sampling(with_always):
    """The ratio form of estimate_from_counts against the kept-shot rate of plain post-selected shots."""
    from sdim.fault_count import estimate_from_counts
    dem = _code_model(0.04, with_always)
    decode = _lookup_decoder(dem)
    mask = np.array([0], dtype=np.int64)
    shots = 400_000
    det, obs, discarded = dem.compile_sampler(1).sample(shots, postselect=mask)
    kept = shots - discarded
    direct = np.count_nonzero((decode(det) != obs).any(axis=1)) / kept
    direct_error = math.sqrt(direct * (1 - direct) / kept)
    assert 0.05 < discarded / shots < 0.95 and 0.002 < direct < 0.2
    sampler = dem.compile_sampler(2)
    dist = sampler.fault_count_distribution(14)
    n = np.zeros(15, dtype=np.int64)
    fails, discards = n.copy(), n.copy()
    for k in range(15):
        if dist.probabilities[k] == 0.0:
            continue
        d, o, gone = sampler.sample_with_fault_count(k, 40_000, postselect=mask)
        n[k], discards[k] = 40_000, gone
        fails[k] = np.count_nonzero((decode(d) != o).any(axis=1))
    e = estimate_from_counts(dist.probabilities, n, fails, discards, tail=dist.above)
    assert abs(e.estimate - direct) < 4 * math.hypot(e.standard_error, direct_error), (e.estimate, direct)
    assert abs((1 - e.kept_probability) - discarded / shots) < 0.01
    assert e.upper_bound >= e.estimate


def test_upper_bound_when_every_shot_is_discarded():
    """With every sampled shot discarded and nothing outside them, nothing bounds the rate."""
    e = fc.estimate_from_counts([0.5, 0.5], [10, 20], [0, 0], [10, 20])
    assert e.kept_probability == 0.0 and math.isnan(e.estimate)
    assert e.upper_bound == 1.0
