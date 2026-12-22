"""
`sdim._native.decode_match`, the exact matching solver of the "pymatching" decoder at q = 2.

It may predict a shot only when every correction of minimum weight, in PyMatching's integer
weights, moves the same observables, and must leave every other shot, packed, to PyMatching. The
oracles are a sum over all corrections on small graphs, and PyMatching's own matchings, their
weights included, on larger graphs and on circuits.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders import pymatching_binarized_qudit_syndromes as _decoders
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

from test_pymatching_batch import compare_decoder, per_shot

pytestmark = pytest.mark.skipif(_decoders._native_match() is None, reason="sdim._native has no decode_match")

AMBIGUOUS = -3


@pytest.fixture(autouse=True)
def certify_at_once(monkeypatch):
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 0)
    # Without numba's JIT the decoder makes no tables, but the solver is native and works there too.
    monkeypatch.setattr(_decoders, "jit_enabled", lambda: True)


def decoder_of(nodes, u, v, weight, obs) -> CompiledMatchingDecoder:
    ones = np.ones(len(u), dtype=np.int64)
    return CompiledMatchingDecoder(dimension=2, num_detectors=nodes, num_observables=obs.shape[1], edge_u=u,
                                   edge_cu=ones, edge_v=v, edge_cv=ones, edge_obs=obs, edge_weight=weight)


def random_graph(rng, nodes: int, edges: int, observables: int = 1, coboundary: bool = False):
    """Edges between near nodes and to the boundary, with few different weights, so that ties are common."""
    u = rng.integers(0, nodes, size=edges)
    v = np.clip(u + rng.integers(-3, 4, size=edges), 0, nodes - 1)
    v = np.where(rng.random(edges) < rng.choice([0.0, 0.1, 0.4]), -1, v)
    u, v = u[u != v], v[u != v]
    pairs = np.unique(np.stack([np.where(v < 0, u, np.minimum(u, v)), np.where(v < 0, -1, np.maximum(u, v))], 1), axis=0)
    u, v = pairs[:, 0], pairs[:, 1]
    weight = rng.integers(1, rng.choice([2, 4, 50]), size=len(u)).astype(np.float64)
    if rng.random() < 0.3:
        weight = weight * 0.37 + 0.01
    obs = (rng.random((len(u), observables)) < rng.choice([0.05, 0.5])).astype(np.int64)
    if coboundary:
        obs[v >= 0] = 0
    return u, v, weight, obs


def checks(nodes, u, v) -> np.ndarray:
    h = np.zeros((len(u), nodes), dtype=np.int64)
    h[np.arange(len(u)), u] = 1
    h[np.flatnonzero(v >= 0), v[v >= 0]] = 1
    return h


def solve(compiled, detections):
    """decode_match on uint8 `detections`: (solved, predictions, twice the integer weights or the reasons)."""
    compiled._build_lift()
    made = _decoders._masks_and_tables(compiled)
    near = _decoders._match_tables(compiled, made[1])
    assert near is not None
    keep = made[4]
    shots, width = len(detections), keep.shape[0]
    src = np.zeros((shots, 8 * width), dtype=np.uint8)
    cols = min(8 * width, detections.shape[1])
    src[:, :cols] = detections[:, :cols]
    src |= 254                                      # only bit 0 counts
    packed = np.zeros((shots, -(-width // 8)), dtype=np.uint64)
    out = np.zeros((shots, compiled.num_observables), dtype=np.int64)
    rest, weights = np.zeros(shots, dtype=np.int64), np.zeros(shots, dtype=np.int64)
    left = _decoders._native_match()(near, src.view(np.uint64), keep, packed, out, rest, weights)
    solved = weights >= 0
    assert np.array_equal(rest[:left], np.flatnonzero(~solved))
    fired = (src & keep.view(np.uint8))[rest[:left]]
    assert np.array_equal(packed[:left].view(np.uint8)[:, :width], np.packbits(fired, axis=1, bitorder="little"))
    return solved, out, weights


def assert_exact(compiled, detections) -> np.ndarray:
    """Solved shots have PyMatching's weight and the predictions of its graph with the paths' fault ids."""
    solved, out, weights = solve(compiled, detections)
    fired = np.zeros((len(detections), compiled._num_nodes), dtype=np.uint8)
    fired[:] = detections[:, :compiled._num_nodes] & compiled._matchable
    # A shot that cannot be matched raises here, so none of those is solved.
    expected, weight = compiled._matching.decode_batch(fired[solved], return_weights=True)
    scale = _decoders.integer_weights(compiled.edge_weight)[1]
    assert np.array_equal(out[solved], expected[:, :compiled.num_observables])
    assert np.array_equal(weights[solved], np.rint(2 * scale * weight).astype(np.int64))
    return weights


@pytest.mark.parametrize("seed", range(60))
def test_it_solves_no_shot_with_two_best_predictions(seed):
    """Every set of at most 11 edges is a correction: their least weight, and the predictions that reach it."""
    rng = np.random.default_rng(seed)
    nodes = int(rng.integers(2, 7))
    u, v, weight, obs = random_graph(rng, nodes, 11, observables=2, coboundary=seed % 2 == 0)
    if len(u) == 0:
        pytest.skip("no edge")
    compiled = decoder_of(nodes, u, v, weight, obs)
    exact = _decoders.integer_weights(weight)[0]
    sets = (np.arange(1 << len(u))[:, None] >> np.arange(len(u))) & 1
    syndrome = (sets @ checks(nodes, u, v) % 2) @ (1 << np.arange(nodes))
    moved = (sets @ obs % 2) @ np.array([1, 2])
    total = sets @ exact
    detections = ((np.arange(1 << nodes)[:, None] >> np.arange(nodes)) & 1).astype(np.uint8)
    solved, out, weights = solve(compiled, detections)
    for s in range(1 << nodes):
        fired = detections[s, :compiled._num_nodes] & compiled._matchable
        mine = np.flatnonzero(syndrome == fired @ (1 << np.arange(compiled._num_nodes)))
        if len(mine) == 0:
            assert not solved[s]
            continue
        best = mine[total[mine] == total[mine].min()]
        if len(set(moved[best])) > 1:
            assert not solved[s]
        if solved[s]:
            assert weights[s] == 2 * total[best[0]]
            assert out[s] @ np.array([1, 2]) == moved[best[0]]
    assert solved[0] and weights[0] == 0


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs_with_ties(seed):
    rng = np.random.default_rng(1000 + seed)
    nodes = int(rng.integers(8, 70))
    u, v, weight, obs = random_graph(rng, nodes, 3 * nodes, observables=int(rng.integers(1, 4)), coboundary=seed % 2 == 0)
    compiled = decoder_of(nodes, u, v, weight, obs)
    faults = (rng.random((800, len(u))) < rng.choice([0.03, 0.15, 0.4])).astype(np.int64)
    assert_exact(compiled, (faults @ checks(nodes, u, v) % 2).astype(np.uint8))


@pytest.mark.parametrize("family, rotated, L, noise, p, share", [
    ("surface", True, 11, "dep", 0.01, 0.99), ("surface", True, 7, "biased", 0.01, 0.99),
    ("surface", False, 7, "dep1", 0.01, 0.99), ("surface", True, 6, "dep", 0.03, 0.8),
    ("repetition", True, 9, "dep", 0.05, 0.9), ("surface", True, 5, "dep", 0.1, 0.8)])
def test_circuits(family, rotated, L, noise, p, share):
    """Large clusters, blossoms, pairs beyond the first lists, and observables that are no coboundary."""
    compiled, dem = compare_decoder(family, rotated, L, 2, noise, p)
    detections = np.asarray(dem.sample(1000, seed=L)[0], dtype=np.uint8)
    weights = assert_exact(compiled, detections)
    assert (weights >= 0).mean() > share
    assert set(weights[weights < 0]) <= {AMBIGUOUS}
    assert compiled.decode_shots(detections).tobytes() == per_shot(compiled).decode_shots(detections).tobytes()


def test_a_long_chain_has_more_events_than_presolve_takes():
    """A chain of 20,000 nodes with some 2,000 events a shot, matched by hand from the left."""
    nodes = 20_000
    u = np.concatenate([np.arange(nodes), [0]])
    v = np.concatenate([np.arange(1, nodes), [-1, -1]])
    weight = np.ones(nodes + 1)
    obs = np.zeros((nodes + 1, 1), dtype=np.int64)
    obs[-1] = 1
    compiled = decoder_of(nodes, u, v, weight, obs)
    faults = (np.random.default_rng(1).random((20, nodes + 1)) < 0.05).astype(np.int64)
    faults[:, -1] = 0
    fired = faults[:, :nodes].copy()
    fired[:, 1:] ^= faults[:, :nodes - 1]
    weights = assert_exact(compiled, fired.astype(np.uint8))
    assert np.array_equal(weights, 4 * faults.sum(axis=1))      # the faults are the lighter correction
    assert (fired.sum(axis=1) > 1500).all()


def test_threads_share_one_set_of_tables():
    compiled, dem = compare_decoder("surface", True, 9, 2, "dep", 0.012)
    detections = np.asarray(dem.sample(2000, seed=3)[0], dtype=np.uint8)
    expected = per_shot(compiled).decode_shots(detections)
    compiled.decode_shots(detections[:10])
    assert compiled._near is not None
    results = [None] * 4

    def run(t):
        results[t] = compiled.decode_shots(detections)

    threads = [threading.Thread(target=run, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r is not None and r.tobytes() == expected.tobytes() for r in results)


def test_it_refuses_arrays_that_do_not_fit():
    compiled, _ = compare_decoder("surface", True, 3, 2, "dep", 0.01)
    compiled._build_lift()
    made = _decoders._masks_and_tables(compiled)
    near, keep = _decoders._match_tables(compiled, made[1]), made[4]
    width = keep.shape[0]
    good = [np.zeros((4, width), np.uint64), keep, np.zeros((4, 1), np.uint64), np.zeros((4, 1), np.int64),
            np.zeros(4, np.int64), np.zeros(0, np.int64)]
    match = _decoders._native_match()
    assert match(near, *good) == 0
    for at, bad in [(0, np.zeros((4, width - 1), np.uint64)), (1, keep[:-1]), (1, keep | np.uint64(2)),
                    (2, np.zeros((3, 1), np.uint64)), (3, np.zeros((3, 1), np.int64)),
                    (3, np.zeros((4, 65), np.int64)), (4, np.zeros(3, np.int64)), (5, np.zeros(3, np.int64))]:
        with pytest.raises(ValueError):
            match(near, *[bad if i == at else a for i, a in enumerate(good)])


def test_zero_weights_give_no_tables():
    """An edge of weight 0 could close a cycle that costs nothing; the solver then takes no shot."""
    u, v = np.array([0, 1, 1]), np.array([1, -1, 2])
    compiled = decoder_of(3, u, v, np.array([1.0, 2.0, 3.0]), np.zeros((3, 1), np.int64))
    compiled._build_lift()
    found = _decoders._masks_and_tables(compiled)[1]
    assert _decoders._match_tables(compiled, found) is not None
    compiled.edge_weight = np.array([1.0, 0.0, 3.0])
    assert _decoders._match_tables(compiled, found) is None
