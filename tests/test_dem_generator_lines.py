"""
Tests for `DetectorErrorModel.to_generator_lines`.

The oracles are independent of the method. At small d the subgroup of a mechanism is
enumerated element by element, `to_lines` gives its lines, and the exact law of one mechanism
is written out value by value. At large d nothing is enumerated: the checks are conservation
laws (each line lies in the subgroup it came from, ranks are kept, the number of lines is the
sum of the ranks) computed with a separate Gaussian elimination in Python ints.
"""

import itertools
import math
import random
import time

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import (DetectorErrorModel, ErrorMechanism, GeneratorLineModel, line_probability,
                      merge_subgroup_probabilities)

SMALL = (3, 5, 7)
LARGE = (65537, 1000003, 2147483629)


# ---------------------------------------------------------------- oracles
def _rank(vectors, d):
    """Rank mod the prime d of sparse vectors {target: value}, by dense elimination in Python ints."""
    targets = sorted({t for v in vectors for t in v})
    rows = [[v.get(t, 0) % d for t in targets] for v in vectors]
    rank = 0
    for col in range(len(targets)):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col], -1, d)
        rows[rank] = [x * inv % d for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col]:
                c = rows[i][col]
                rows[i] = [(x - c * y) % d for x, y in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def _elements(gens, d):
    """Every combination of the generators, with multiplicity: {coefficients: sparse vector}."""
    out = {}
    for coeffs in itertools.product(range(d), repeat=len(gens)):
        vec = {}
        for a, g in zip(coeffs, gens):
            for t, v in g.items():
                vec[t] = (vec.get(t, 0) + a * v) % d
        out[coeffs] = {t: v for t, v in vec.items() if v}
    return out


def _weight(vec, nd):
    return sum(1 for t in vec if t < nd)


def _random_mechanism(rng, d, nd, no, max_rank=4):
    """A mechanism with small supports, sometimes with dependent, zero or observable-only generators."""
    k = rng.randint(1, max_rank)
    pool = rng.sample(range(nd), rng.randint(1, min(nd, 5)))
    gens = []
    for _ in range(k):
        kind = rng.random()
        if kind < 0.1 and gens:
            # A combination of the generators so far: dependent on them.
            g = {}
            for h in gens:
                a = rng.randrange(d)
                for t, v in h.items():
                    g[t] = (g.get(t, 0) + a * v) % d
        elif kind < 0.15:
            g = {}
        elif kind < 0.22 and no:
            g = {nd + rng.randrange(no): rng.randrange(1, d)}
        else:
            g = {t: rng.randrange(1, d) for t in rng.sample(pool, rng.randint(1, min(len(pool), 3)))}
            if no and rng.random() < 0.3:
                g[nd + rng.randrange(no)] = rng.randrange(1, d)
        gens.append(g)
    return ErrorMechanism(rng.uniform(0.001, 0.3), gens, "random")


def _surface_code_circuit(L, d, rounds, p):
    """
    A planar surface code memory experiment (hypergraph product of two repetition codes) with
    circuit-level noise: N1 after resets and before measurements, N2 after every CNOT.
    """
    a = [(i, j) for i in range(L) for j in range(L)]
    b = [(i, j) for i in range(L - 1) for j in range(L - 1)]
    data = {("a", *x): k for k, x in enumerate(a)}
    data.update({("b", *x): len(a) + k for k, x in enumerate(b)})
    # Z checks: I (x) H on block a, -H^T (x) I on block b. X checks: H (x) I and I (x) H^T.
    zchecks, xchecks = [], []
    for i in range(L):
        for j in range(L - 1):
            row = [(data["a", i, j], 1), (data["a", i, j + 1], -1)]
            if i < L - 1:
                row.append((data["b", i, j], -1))
            if i > 0:
                row.append((data["b", i - 1, j], 1))
            zchecks.append(row)
    for i in range(L - 1):
        for j in range(L):
            row = [(data["a", i, j], 1), (data["a", i + 1, j], -1)]
            if j < L - 1:
                row.append((data["b", i, j], 1))
            if j > 0:
                row.append((data["b", i, j - 1], -1))
            xchecks.append(row)
    n_data = len(data)
    zanc = list(range(n_data, n_data + len(zchecks)))
    xanc = list(range(n_data + len(zchecks), n_data + len(zchecks) + len(xchecks)))
    c = Circuit(n_data + len(zanc) + len(xanc), d)
    c.add_gate("RESET", list(range(n_data)))
    c.add_gate("N1", list(range(n_data)), noise_channel="d", prob=p)
    n_rec = 0
    zrec, xrec = {}, {}

    def detector(terms):
        c.add_gate("DETECTOR", expr=" + ".join(f"{s} * rec[{r - n_rec}]" for r, s in terms))

    for r in range(rounds):
        c.add_gate("RESET", zanc + xanc)
        c.add_gate("N1", zanc + xanc, noise_channel="d", prob=p)
        for anc, row in zip(zanc, zchecks):
            for q, s in row:
                c.add_gate("CNOT" if s == 1 else "CNOT_INV", q, anc)
                c.add_gate("N2", q, anc, prob=p)
        c.add_gate("H", xanc)
        for anc, row in zip(xanc, xchecks):
            for q, s in row:
                c.add_gate("CNOT" if s == 1 else "CNOT_INV", anc, q)
                c.add_gate("N2", anc, q, prob=p)
        c.add_gate("H_INV", xanc)
        c.add_gate("N1", zanc + xanc, noise_channel="d", prob=p)
        c.add_gate("M", zanc + xanc)
        for k in range(len(zanc)):
            zrec[r, k] = n_rec + k
        for k in range(len(xanc)):
            xrec[r, k] = n_rec + len(zanc) + k
        n_rec += len(zanc) + len(xanc)
        for k in range(len(zanc)):
            detector([(zrec[r, k], 1)] if r == 0 else [(zrec[r, k], 1), (zrec[r - 1, k], -1)])
        if r > 0:
            for k in range(len(xanc)):
                detector([(xrec[r, k], 1), (xrec[r - 1, k], -1)])
    c.add_gate("N1", list(range(n_data)), noise_channel="d", prob=p)
    c.add_gate("M", list(range(n_data)))
    drec = {q: n_rec + q for q in range(n_data)}
    n_rec += n_data
    for k, row in enumerate(zchecks):
        detector([(drec[q], s) for q, s in row] + [(zrec[rounds - 1, k], -1)])
    c.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"rec[{drec[data['a', i, 0]] - n_rec}]" for i in range(L)))
    return c


@pytest.fixture(scope="module")
def surface_dems():
    return {d: DetectorErrorModel.from_circuit(_surface_code_circuit(3, d, 3, 0.002)) for d in SMALL}


# ------------------------------------------------------------ small d: span
def _check_basis_against_enumeration(mech, lines, d, nd):
    gens = [g for g in mech.generators]
    elements = list(_elements(gens, d).values())
    rank = _rank(gens, d)
    basis = [m.generators[0] for m in lines]
    assert len(basis) == rank
    assert _rank(basis, d) == rank
    # The span of the basis is the whole subgroup: no element raises the rank.
    assert _rank(basis + gens, d) == rank
    for b in basis:
        items = list(b.items())
        assert items == sorted(items) and items[0][1] == 1
        assert all(0 < v < d for v in b.values())
    # As many vectors of weight <= w as any basis can have, w = 0, 1, 2.
    for w in (0, 1, 2):
        light = [e for e in elements if e and _weight(e, nd) <= w]
        assert sum(1 for b in basis if _weight(b, nd) <= w) == _rank(light, d)


@pytest.mark.parametrize("d", SMALL)
def test_random_mechanisms_span_and_weights(d):
    rng = random.Random(100 + d)
    nd, no = 7, 2
    mechs = [_random_mechanism(rng, d, nd, no, max_rank=4 if d < 7 else 3) for _ in range(150)]
    dem = DetectorErrorModel(d, nd, no, mechs)
    out = dem.to_generator_lines()
    assert isinstance(out, GeneratorLineModel)
    assert all(m.rank == 1 for m in out.mechanisms)
    for i, mech in enumerate(mechs):
        lines = [m for m, src in zip(out.mechanisms, out.line_mechanism) if src == i]
        assert all(m.probability == mech.probability and m.source == mech.source for m in lines)
        _check_basis_against_enumeration(mech, lines, d, nd)
    assert len(out.mechanisms) == sum(_rank(m.generators, d) for m in mechs)
    assert out.approximate == any(_rank(m.generators, d) >= 2 for m in mechs)


@pytest.mark.parametrize("d", SMALL)
def test_every_line_of_to_lines_is_in_the_span(d, surface_dems):
    dem = surface_dems[d]
    nd = dem.num_detectors
    out = dem.to_generator_lines()
    assert out.approximate
    assert max(m.rank for m in dem.mechanisms) >= 3
    by_source = {}
    for m, src in zip(out.mechanisms, out.line_mechanism):
        by_source.setdefault(src, []).append(m.generators[0])
    total = 0
    for i, mech in enumerate(dem.mechanisms):
        single = DetectorErrorModel(d, nd, dem.num_observables, [mech])
        exact = [m.generators[0] for m in single.to_lines().mechanisms]
        basis = by_source.get(i, [])
        rank = _rank(mech.generators, d)
        total += rank
        assert len(basis) == _rank(basis, d) == rank
        # Every exact line is a combination of the basis, and the exact lines span no less.
        assert _rank(basis + exact, d) == rank
        assert _rank(exact, d) == rank
    assert len(out.mechanisms) == total


@pytest.mark.parametrize("d", SMALL)
def test_surface_code_basis_weights_are_optimal(d, surface_dems):
    dem = surface_dems[d]
    nd = dem.num_detectors
    out = dem.to_generator_lines()
    for i, mech in enumerate(dem.mechanisms):
        if d ** mech.rank > 2500:
            continue
        lines = [m for m, src in zip(out.mechanisms, out.line_mechanism) if src == i]
        _check_basis_against_enumeration(mech, lines, d, nd)


def test_prefers_two_detector_vectors():
    # Generators of weight 3 whose span has a basis of weight-2 vectors.
    d = 5
    gens = [{0: 1, 1: 1, 2: 1}, {0: 1, 1: 1, 2: 2}, {0: 1, 1: 2, 2: 2}]
    out = DetectorErrorModel(d, 3, 0, [ErrorMechanism(0.1, gens)]).to_generator_lines()
    assert [m.generators[0] for m in out.mechanisms] == [{0: 1}, {1: 1}, {2: 1}]
    # Two rows of the echelon form that are parallel off their pivots: one edge, one triple.
    gens = [{0: 1, 2: 1, 3: 1}, {1: 1, 2: 2, 3: 2}]
    out = DetectorErrorModel(d, 4, 0, [ErrorMechanism(0.1, gens)]).to_generator_lines()
    weights = sorted(len(m.generators[0]) for m in out.mechanisms)
    assert weights == [2, 3]
    assert out.mechanisms[0].generators[0] == {0: 1, 1: 2}
    # Generators that already are edges are kept as they are.
    gens = [{0: 1, 1: 4}, {0: 1, 2: 4}]
    out = DetectorErrorModel(d, 3, 0, [ErrorMechanism(0.1, gens)]).to_generator_lines()
    assert [m.generators[0] for m in out.mechanisms] == gens


# -------------------------------------------------- small d: probability rule
def _coordinates(basis, element, d, cache={}):
    """The coefficients of `element` in `basis`, found by trying every combination."""
    key = (id(basis), d)
    if key not in cache:
        cache.clear()
        cache[key] = {tuple(sorted(v.items())): c for c, v in _elements(basis, d).items()}
    return cache[key][tuple(sorted(element.items()))]


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("gens", [
    [{0: 1, 1: 2}, {1: 1, 2: 1}],
    [{0: 1, 1: 1, 3: 1}, {1: 1, 2: 2}, {0: 2, 2: 1, 4: 1}],
    [{0: 1, 1: 1}, {0: 2, 1: 2}, {2: 1, 5: 1}],          # dependent generators
    [{0: 1}, {1: 1}, {2: 1, 3: 1}, {3: 1, 4: 1}],
])
def test_probability_rule_against_the_exact_law(d, gens):
    if d ** len(gens) > 2500:
        pytest.skip("too many elements to enumerate")
    pi = 0.07
    nd = 5
    dem = DetectorErrorModel(d, nd, 1, [ErrorMechanism(pi, gens)])
    out = dem.to_generator_lines()
    basis = [m.generators[0] for m in out.mechanisms]
    r = len(basis)
    assert all(m.probability == pi for m in out.mechanisms)

    # The exact law of the mechanism: it does not fire, or it adds a uniform combination.
    combos = _elements(gens, d)
    exact = {}
    for vec in combos.values():
        c = _coordinates(basis, vec, d)
        exact[c] = exact.get(c, 0.0) + pi / len(combos)
    zero = (0,) * r
    exact[zero] = exact.get(zero, 0.0) + 1.0 - pi
    assert math.isclose(sum(exact.values()), 1.0, rel_tol=1e-12)
    assert len(exact) == d ** r

    # The law of r independent lines with probability pi each.
    def line_law(a):
        return (1.0 - pi + pi / d) if a == 0 else pi / d
    product = {c: math.prod(line_law(a) for a in c) for c in itertools.product(range(d), repeat=r)}

    for j in range(r):
        # Each coordinate has exactly the law of its line.
        for a in range(d):
            marginal = sum(p for c, p in exact.items() if c[j] == a)
            assert math.isclose(marginal, line_law(a), rel_tol=1e-12)
        # A detector that only line j touches fires with its exact probability.
        own = [t for t in basis[j] if t < nd and not any(t in b for i, b in enumerate(basis) if i != j)]
        for t in own:
            fires = sum(p for c, p in exact.items() if c[j] * basis[j][t] % d)
            assert math.isclose(fires, pi * (1 - 1 / d), rel_tol=1e-12)
    # The expected number of lines with a non-zero shift is exact.
    expected = sum(p * sum(1 for a in c if a) for c, p in exact.items())
    assert math.isclose(expected, sum(p * sum(1 for a in c if a) for c, p in product.items()), rel_tol=1e-12)
    assert math.isclose(expected, r * pi * (1 - 1 / d), rel_tol=1e-12)
    if r >= 2:
        # The joint law is not kept: two coordinates fire together in the mechanism.
        both = sum(p for c, p in exact.items() if c[0] and c[1])
        assert math.isclose(both, pi * (1 - 1 / d) ** 2, rel_tol=1e-12)
        both = sum(p for c, p in product.items() if c[0] and c[1])
        assert math.isclose(both, (pi * (1 - 1 / d)) ** 2, rel_tol=1e-12)
    else:
        assert all(math.isclose(exact[c], product[c], rel_tol=1e-12) for c in exact)


@pytest.mark.parametrize("d", SMALL)
@pytest.mark.parametrize("rank", [1, 2, 3])
def test_probability_rule_is_the_merge_of_the_exact_lines(d, rank):
    # The lines of to_lines with a non-zero j-th coordinate merge to pi.
    pi = 0.013
    gens = [{j: 1} for j in range(rank)]
    dem = DetectorErrorModel(d, rank, 0, [ErrorMechanism(pi, gens)])
    out = dem.to_generator_lines()
    assert [m.generators[0] for m in out.mechanisms] == gens
    exact = dem.to_lines().mechanisms
    assert len(exact) == (d ** rank - 1) // (d - 1)
    assert all(m.probability == line_probability(pi, d, rank) for m in exact)
    for j in range(rank):
        with_j = [m.probability for m in exact if j in m.generators[0]]
        assert len(with_j) == d ** (rank - 1)
        assert math.isclose(merge_subgroup_probabilities(*with_j), pi, rel_tol=1e-9)
        assert out.mechanisms[j].probability == pi


# ------------------------------------------------------------------ large d
@pytest.fixture(scope="module")
def large_results():
    results = {}
    for d in LARGE:
        dem = DetectorErrorModel.from_circuit(_surface_code_circuit(5, d, 5, 0.002))
        start = time.perf_counter()
        out = dem.to_generator_lines()
        results[d] = (dem, out, time.perf_counter() - start)
    return results


@pytest.mark.parametrize("d", LARGE)
def test_large_dimension_runs_in_seconds_and_conserves(d, large_results):
    dem, out, seconds = large_results[d]
    assert seconds < 5.0
    assert out.approximate and out.dimension == d
    assert (out.num_detectors, out.num_observables) == (dem.num_detectors, dem.num_observables)
    assert max(m.rank for m in dem.mechanisms) >= 3
    by_source = {}
    for m, src in zip(out.mechanisms, out.line_mechanism):
        assert m.rank == 1
        assert m.probability == dem.mechanisms[src].probability
        assert m.source == dem.mechanisms[src].source
        g = m.generators[0]
        assert all(type(t) is int and type(v) is int and 0 < v < d for t, v in g.items())
        assert next(iter(g.values())) == 1 and list(g) == sorted(g)
        by_source.setdefault(src, []).append(g)
    total = 0
    for i, mech in enumerate(dem.mechanisms):
        rank = _rank(mech.generators, d)
        basis = by_source.get(i, [])
        total += rank
        assert len(basis) == rank                          # ranks are kept
        assert _rank(basis, d) == rank
        assert _rank(basis + mech.generators, d) == rank   # each line lies in its source subgroup
    assert len(out.mechanisms) == total                    # the number of lines is the sum of the ranks


def test_size_does_not_depend_on_dimension(large_results):
    shapes = set()
    for d in LARGE:
        dem, out, _ = large_results[d]
        nd = dem.num_detectors
        weights = np.bincount([_weight(m.generators[0], nd) for m in out.mechanisms])
        shapes.add((len(dem.mechanisms), len(out.mechanisms), tuple(weights.tolist())))
    assert len(shapes) == 1
    # to_lines cannot build this model: a rank-2 mechanism alone has d + 1 lines.
    dem = large_results[2147483629][0]
    with pytest.raises(ValueError, match="lines for one mechanism"):
        dem.to_lines()


def test_dimension_above_the_sampler_limit():
    d = 2 ** 61 - 1
    gens = [{0: 5, 1: d - 3, 2: 7}, {0: 5, 1: d - 3, 2: 8}, {3: 2 ** 70}]
    out = DetectorErrorModel(d, 4, 0, [ErrorMechanism(0.2, gens)]).to_generator_lines()
    basis = [m.generators[0] for m in out.mechanisms]
    assert len(basis) == 3 and _rank(basis + gens, d) == 3
    assert {2: 1} in basis and {3: 1} in basis


# ---------------------------------------------------------------- edge cases
def test_rank_one_model_is_exact_and_unchanged():
    d = 7
    mechs = [ErrorMechanism(0.1, [{0: 3, 2: 5}], "a"), ErrorMechanism(0.2, [{1: 1, 3: 6}], "b"),
             ErrorMechanism(0.3, [{}], "zero"), ErrorMechanism(0.4, [], "empty"),
             ErrorMechanism(0.5, [{0: 7, 1: 14}], "zero mod d")]
    dem = DetectorErrorModel(d, 3, 1, mechs)
    out = dem.to_generator_lines()
    assert not out.approximate
    assert out.line_mechanism == [0, 1]
    assert [m.generators for m in out.mechanisms] == [[{0: 1, 2: 4}], [{1: 1, 3: 6}]]
    assert [m.probability for m in out.mechanisms] == [0.1, 0.2]
    # The same channel as the source: to_lines agrees line by line.
    assert [(m.probability, m.generators) for m in dem.to_lines().mechanisms] == \
           [(m.probability, m.generators) for m in out.mechanisms]
    # The source model is left as it was.
    assert mechs[0].generators == [{0: 3, 2: 5}]


def test_dependent_generators_and_observable_only_vectors():
    d = 5
    nd = 3
    gens = [{0: 1, 1: 1, 3: 1}, {0: 2, 1: 2, 3: 2}, {0: 1, 1: 1, 3: 2}]
    out = DetectorErrorModel(d, nd, 1, [ErrorMechanism(0.1, gens)]).to_generator_lines()
    basis = [m.generators[0] for m in out.mechanisms]
    # Rank 2, and the subgroup holds a vector that moves the observable only.
    assert basis[0] == {3: 1}
    assert len(basis) == 2 and _rank(basis + gens, d) == 2
    assert out.approximate


def test_numpy_integers_and_bad_entries():
    d = 5
    dem = DetectorErrorModel(d, 3, 0, [])
    dem.mechanisms.append(ErrorMechanism(0.1, [{np.int64(0): np.int64(2), np.int64(1): np.int64(3)},
                                               {np.int64(1): np.int64(1)}]))
    out = dem.to_generator_lines()
    assert sorted(tuple(m.generators[0].items()) for m in out.mechanisms) == [((0, 1),), ((1, 1),)]
    assert all(type(t) is int and type(v) is int for m in out.mechanisms for t, v in m.generators[0].items())
    bad = DetectorErrorModel(d, 3, 0, [ErrorMechanism(0.1, [{0: 1.5}, {1: 1}])])
    with pytest.raises(ValueError, match="not an integer"):
        bad.to_generator_lines()
    bad = DetectorErrorModel(d, 3, 0, [ErrorMechanism(0.1, [{"x": 1}])])
    with pytest.raises(ValueError, match="not an integer"):
        bad.to_generator_lines()


def test_composite_dimension_is_refused():
    dem = DetectorErrorModel(6, 2, 0, [ErrorMechanism(0.1, [{0: 1}, {1: 1}])])
    with pytest.raises(ValueError, match="to_generator_lines needs a prime dimension"):
        dem.to_generator_lines()


def test_result_is_a_detector_error_model():
    d = 5
    dem = DetectorErrorModel(d, 3, 1, [ErrorMechanism(0.1, [{0: 1, 1: 4}, {1: 1, 2: 4}], "x"),
                                       ErrorMechanism(0.2, [{0: 1, 1: 4}], "y")],
                             detector_labels=["a", "b", "c"], observable_labels=["o"])
    out = dem.to_generator_lines()
    assert out.approximate and out.line_mechanism == [0, 0, 1]
    assert out.detector_labels == ["a", "b", "c"] and out.observable_labels == ["o"]
    assert "ERROR(0.1) D0=1 D1=4 # x" in str(out)
    # Lines of different mechanisms that coincide stay apart until merge_lines is called.
    assert len(out.mechanisms) == 3
    out.merge_lines()
    assert len(out.mechanisms) == 2 and out.line_mechanism == [] and out.approximate
    assert math.isclose(out.mechanisms[0].probability, merge_subgroup_probabilities(0.1, 0.2))
    # The plain model is not approximate.
    assert dem.approximate is False


def test_approximate_model_refuses_to_sample():
    d = 5
    dem = DetectorErrorModel(d, 3, 1, [ErrorMechanism(0.1, [{0: 1, 1: 4}, {1: 1, 2: 4}], "x")])
    out = dem.to_generator_lines()
    assert out.approximate
    with pytest.raises(ValueError, match="sample refuses an approximate GeneratorLineModel"):
        out.sample(16, seed=1)
    with pytest.raises(ValueError, match="compile_sampler refuses an approximate GeneratorLineModel"):
        out.compile_sampler(seed=1)
    out.merge_lines()                       # still approximate after merging
    with pytest.raises(ValueError, match="Sample the model that to_generator_lines was called on"):
        out.sample(16)
    # An exact result (rank 1 only) is the same channel, and samples like its source.
    exact_source = DetectorErrorModel(d, 3, 1, [ErrorMechanism(0.3, [{0: 1, 1: 4}], "y"),
                                                ErrorMechanism(0.2, [{2: 1, 3: 1}], "z")])
    exact = exact_source.to_generator_lines()
    assert not exact.approximate
    det, obs = exact.sample(512, seed=3)
    ref_det, ref_obs = exact_source.sample(512, seed=3)
    assert np.array_equal(det, ref_det) and np.array_equal(obs, ref_obs)
    sampler = exact.compile_sampler(seed=3)
    assert np.array_equal(sampler.sample(256)[0], ref_det[:256])


# ------------------------------------------------- the numba kernel against the Python path
def _python_lines(dem):
    """The lines of the Python path (`_generator_lines`), as plain tuples."""
    from sdim.dem import _generator_lines
    mechs, line_mechanism, approximate = _generator_lines(dem.mechanisms, dem.dimension, dem.num_detectors)
    return ([(m.probability, list(m.generators[0].items()), m.source) for m in mechs], line_mechanism,
            bool(dem.approximate) or approximate)


def _random_model(rng, d):
    nd = rng.randint(1, 9)
    no = rng.randint(0, 3)
    mechs = []
    for i in range(rng.randint(1, 8)):
        gens = []
        for _ in range(rng.randint(1, 6)):
            gen = {}
            for t in rng.sample(range(nd + no), rng.randint(0, min(5, nd + no))):
                gen[t] = rng.choice([0, 1, d - 1, rng.randrange(d), rng.randrange(-3 * d, 3 * d)])
            gens.append(gen)
        if len(gens) > 1 and rng.random() < 0.4:
            # A generator that depends on the first two.
            a, b = rng.randrange(d), rng.randrange(d)
            gens.append({t: (a * gens[0].get(t, 0) + b * gens[1].get(t, 0)) % d
                         for t in set(gens[0]) | set(gens[1])})
        mechs.append(ErrorMechanism(rng.random() * 0.1, gens, f"m{i}"))
    return DetectorErrorModel(d, nd, no, mechs)


@pytest.mark.parametrize("d", (2, 3, 5, 7, 11) + LARGE)
def test_numba_lines_equal_the_python_lines(d):
    """The numba kernel gives the lines, sources, line_mechanism and approximate flag of the Python path."""
    from sdim.dem import _generator_line_arrays
    rng = random.Random(1000 + d)
    for _ in range(300):
        dem = _random_model(rng, d)
        nd, no = dem.num_detectors, dem.num_observables
        assert _generator_line_arrays(dem.mechanisms, d, nd, nd + no) is not None
        model = dem.to_generator_lines()
        got = ([(m.probability, list(m.generators[0].items()), m.source) for m in model.mechanisms],
               model.line_mechanism, model.approximate)
        assert got == _python_lines(dem)
        assert all(type(t) is int and type(v) is int for m in model.mechanisms for t, v in m.generators[0].items())


@pytest.mark.parametrize("d", (2, 3) + LARGE)
def test_numba_lines_equal_the_python_lines_on_circuits(d):
    """Surface code circuits with depolarizing noise: the same lines on both paths."""
    from sdim.dem import _generator_line_arrays
    dem = DetectorErrorModel.from_circuit(_surface_code_circuit(3, d, 2, 0.01))
    nd, no = dem.num_detectors, dem.num_observables
    assert _generator_line_arrays(dem.mechanisms, d, nd, nd + no) is not None
    model = dem.to_generator_lines()
    got = ([(m.probability, list(m.generators[0].items()), m.source) for m in model.mechanisms],
           model.line_mechanism, model.approximate)
    assert got == _python_lines(dem)


def test_python_path_where_the_kernel_does_not_apply():
    """NumPy integers, targets outside the model and very large mechanisms take the Python path."""
    from sdim.dem import _DENSE_MECHANISM_LIMIT, _generator_line_arrays
    dem = DetectorErrorModel(3, 3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 2}, {1: 1}])])
    dem.mechanisms.append(ErrorMechanism(0.2, [{np.int64(1): np.int64(2)}, {2: 1}]))
    assert _generator_line_arrays(dem.mechanisms, 3, 3, 3) is None
    expected = _python_lines(DetectorErrorModel(3, 3, 0, [ErrorMechanism(0.1, [{0: 1, 1: 2}, {1: 1}]),
                                                         ErrorMechanism(0.2, [{1: 2}, {2: 1}])]))
    model = dem.to_generator_lines()
    assert ([(m.probability, list(m.generators[0].items()), m.source) for m in model.mechanisms],
            model.line_mechanism, model.approximate) == expected
    # The Python path also turns the NumPy integers of the model into Python ints, as before.
    assert all(type(t) is int for m in dem.mechanisms for g in m.generators for t in g)
    outside = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.1, [{0: 1}, {1: 1}])])
    outside.mechanisms.append(ErrorMechanism(0.1, [{5: 1}, {1: 1}]))
    assert _generator_line_arrays(outside.mechanisms, 3, 2, 2) is None
    assert len(outside.to_generator_lines().mechanisms) == 4
    side = int(math.isqrt(_DENSE_MECHANISM_LIMIT)) + 2
    big = DetectorErrorModel(3, side, 0, [ErrorMechanism(0.1, [{t: 1 for t in range(side)} for _ in range(side)])])
    assert _generator_line_arrays(big.mechanisms, 3, side, side) is None
    assert len(big.to_generator_lines().mechanisms) == 1


@pytest.mark.parametrize("d", (2, 3, 7, 2147483629))
def test_relabelled_basis_matches_the_direct_one(d):
    # Mechanisms of one shape at different targets share a cached basis, which must be the basis
    # `_reduced_basis` gives at those targets, entry order included.
    from sdim.dem import _reduced_basis, _reduced_basis_relabelled
    rng = random.Random(d)
    bases = {}
    nd = 100
    for _ in range(400):
        shape = [{t: rng.randrange(1, min(d, 5)) for t in rng.sample(range(6), rng.randint(1, 4))}
                 for _ in range(rng.randint(2, 4))]
        shape = [dict(sorted(g.items(), key=lambda kv: rng.random())) for g in shape]
        for offset in (0, rng.randrange(1, 50)):
            gens = [{t + offset if t < 4 else nd + t + offset: v for t, v in g.items()} for g in shape]
            got = _reduced_basis_relabelled(gens, d, nd, bases)
            want = _reduced_basis(gens, d, nd)
            assert [list(b.items()) for b in got] == [list(b.items()) for b in want]
    assert len(bases) <= 400
