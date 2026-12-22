"""
Batch decoding in the "pymatching" decoder.

`decode_shots` decodes each distinct set of detection events once and reuses its matched edges for
every shot that has it, and it hands PyMatching's compiled graph the events directly. The oracle is
`reference_decode` from test_pymatching_lift, which decodes one shot at a time through the public
`decode_to_edges_array` and lifts in Python. The predictions must be equal bit for bit at every q
and for every number of shots.

At q = 2 a block that PyMatching can match goes through one `decode_batch` call instead
(see test_pymatching_lift), and a refused block through the path above, so the shot counts here
cover both.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import sys

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    _CHECK_MATRIX_MIN_EDGES, CompiledMatchingDecoder, MatchingDecoder, _batch_applies, _graph_edge_by_edge,
    _graph_from_check_matrix, _graph_from_columns, _distinct_events, _edges_call, _event_hashes, _fired_mod2, _fired_rows, _first_equal, _residuals)

from shepherd.decoders import _certify
from shepherd.decoders import pymatching_binarized_qudit_syndromes as _decoders
from shepherd.decoders._certify import _BUCKET, _INF, _MAX_PRESOLVED, _odd_cycle, certify, coboundary, presolve, tables

from test_pymatching_lift import (PASSES, decoder_for, hand_built, hand_built_faults, injected_faults,
                                  reference_decode)

SHOT_COUNTS = (0, 1, 2, 7, 333, 2001)


@pytest.fixture(autouse=True)
def certify_at_once(monkeypatch):
    """The certified decoding from the first block on, whatever its tables cost to make."""
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 0)


@pytest.fixture
def without_match(monkeypatch):
    """The shots go to `presolve`, as with a native module that has no `decode_match` (test_match_kernel.py
    has the tests of that kernel)."""
    monkeypatch.setattr(_decoders, "_native_match", lambda: None)


def with_repeats(detections: np.ndarray, seed: int) -> np.ndarray:
    """`detections` with each row repeated a random number of times (0 to 3), shuffled."""
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(len(detections)), rng.integers(0, 4, size=len(detections)))
    return detections[rng.permutation(rows)]


# -- the kernels -----------------------------------------------------------------------------------

@pytest.mark.parametrize("collide", [False, True])
def test_first_equal_finds_the_first_row_with_the_same_events(collide):
    rng = np.random.default_rng(5)
    pool = [np.unique(rng.integers(0, 12, size=rng.integers(1, 5))) for _ in range(40)]
    pool.append(pool[0][:1])          # a prefix of another row: equal start, different length
    rows = [pool[i] for i in rng.integers(0, len(pool), size=3000)]
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(r) for r in rows])
    events = np.concatenate(rows).astype(np.int64)
    hashes = _event_hashes(ptr, events)
    if collide:
        hashes = hashes % np.uint64(3)    # many unequal rows share a hash
    rep = _first_equal(ptr, events, hashes)

    first: dict[bytes, int] = {}
    expected = [first.setdefault(r.tobytes(), i) for i, r in enumerate(rows)]
    np.testing.assert_array_equal(rep, expected)


def test_distinct_events_are_the_fired_matchable_detectors():
    rng = np.random.default_rng(8)
    residuals = (rng.random((500, 9)) < 0.15) * rng.integers(1, 5, size=(500, 9))
    residuals = np.ascontiguousarray(residuals[rng.integers(0, 500, size=2000)], dtype=np.int64)
    matchable = rng.random(7) < 0.8              # two detectors past the matching nodes
    active = np.flatnonzero(rng.random(2000) < 0.9).astype(np.int64)
    kept, ptr, events, rep = _distinct_events(residuals, active, matchable)
    rows = [np.flatnonzero((residuals[s, :7] != 0) & matchable) for s in active]
    expected_kept = [s for s, r in zip(active, rows) if len(r)]
    np.testing.assert_array_equal(kept, expected_kept)
    got = [events[ptr[i]:ptr[i + 1]] for i in range(len(kept))]
    np.testing.assert_array_equal(np.concatenate(got), np.concatenate([r for r in rows if len(r)]))
    first: dict[bytes, int] = {}
    np.testing.assert_array_equal(rep, [first.setdefault(g.tobytes(), i) for i, g in enumerate(got)])
    empty = _distinct_events(residuals, active[:0], matchable)
    assert [len(x) for x in empty] == [0, 1, 0, 0]


def test_edges_call_without_the_compiled_graph_gives_the_same_edges():
    compiled, dem = decoder_for("surface", 2)
    detections, _ = dem.sample(500, seed=3)

    class Public:
        """A Matching seen only through its public methods."""
        num_detectors = compiled._matching.num_detectors
        decode_to_edges_array = staticmethod(compiled._matching.decode_to_edges_array)

    raw, public = _edges_call(compiled._matching), _edges_call(Public())
    assert raw is not None and raw.__self__ is compiled._matching._matching_graph
    for row in np.asarray(detections, dtype=np.int64)[:, :compiled._num_nodes] % 2:
        events = np.flatnonzero(row * compiled._matchable).astype(np.int64)
        if len(events):
            try:
                expected = compiled._matching.decode_to_edges_array(row * compiled._matchable)
            except ValueError:
                continue
            np.testing.assert_array_equal(raw(events), expected)
            np.testing.assert_array_equal(public(events), expected)


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int8, np.uint16, np.int32, np.int64, np.uint64])
def test_fired_mod2_is_the_binarized_residual(dtype):
    rng = np.random.default_rng(9)
    info = np.iinfo(dtype) if dtype is not np.bool_ else None
    if info is None:
        values = rng.random((400, 11)) < 0.3
    else:
        values = rng.integers(max(info.min, -1000), min(info.max, 1000), size=(400, 11), endpoint=True)
        values[rng.random((400, 11)) < 0.6] = 0
    block = np.asarray(values).astype(dtype)
    if info is not None:
        block[0, 0] = info.min
        block[0, 1] = info.max
    matchable = rng.random(9) < 0.7
    fired = _fired_mod2(block, matchable)
    kept, expected = _fired_rows(_residuals(block, 2), np.arange(400, dtype=np.int64), matchable)
    assert fired.dtype == np.uint8 and fired.shape == (400, 9)
    np.testing.assert_array_equal(np.flatnonzero(fired.any(axis=1)), kept)
    np.testing.assert_array_equal(fired[kept], expected)
    assert not np.shares_memory(fired, block)
    assert _fired_mod2(block.astype(np.float64), matchable) is None
    assert _fired_mod2(block.tolist(), matchable) is None


# -- the default path against the one-shot-at-a-time reference -------------------------------------

@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_every_shot_count_matches_the_reference(code, q):
    compiled, dem = decoder_for(code, q)
    sampled, _ = dem.sample(1500, seed=q)
    detections = with_repeats(np.concatenate([np.asarray(sampled, dtype=np.int64),
                                              injected_faults(dem, 1500, seed=q + 1)]), seed=q)
    assert len(detections) > max(SHOT_COUNTS)
    expected = reference_decode(compiled, detections, PASSES)[0][PASSES - 1]
    for n in SHOT_COUNTS:
        got = compiled.decode_shots(detections[:n])
        assert got.shape == (n, compiled.num_observables) and got.dtype == np.int64
        np.testing.assert_array_equal(got, expected[:n], err_msg=f"{n} shots")
    # Odd strides and a narrow dtype go through the same path.
    np.testing.assert_array_equal(compiled.decode_shots(detections[1::3].astype(np.uint8)),
                                  expected[1::3])


@pytest.mark.parametrize("q", [2, 65537, 1000003, 2147483629])
def test_every_shot_count_matches_the_reference_on_hand_built_graphs(q):
    # Integer weights tie often, which at q = 2 tests the decode_batch path on ties.
    compiled = hand_built("surface", q, seed=q % 1000)
    detections = with_repeats(hand_built_faults(compiled, 1500, seed=q % 997), seed=q % 991)
    expected = reference_decode(compiled, detections, PASSES)[0][PASSES - 1]
    for n in SHOT_COUNTS:
        np.testing.assert_array_equal(compiled.decode_shots(detections[:n]), expected[:n],
                                      err_msg=f"{n} shots")


def test_repeated_shots_that_cannot_be_matched_all_predict_zero():
    compiled, dem = decoder_for("repetition", 3)
    nd = dem.num_detectors
    odd = np.zeros((5, nd), dtype=np.int64)
    odd[:, nd - 1] = 1                    # a single value on the chain without a boundary
    np.testing.assert_array_equal(compiled.decode_shots(odd), 0)


def shortest_nonzero_closed_walk(n, edges, weights, masks) -> int:
    """By Dijkstra over (node, XOR of the observables so far), from every node back to itself."""
    import heapq
    adj = [[] for _ in range(n)]
    # Python ints: under NumPy 1.x, `0 ^ np.uint64(m)` promotes to float64 and raises TypeError.
    for (u, v), w, m in zip(edges, weights.tolist(), masks.tolist()):
        adj[u].append((v, w, m))
        adj[v].append((u, w, m))
    best = _INF
    for r in range(n):
        dist = {(r, 0): 0}
        heap = [(0, r, 0)]
        while heap:
            d, x, c = heapq.heappop(heap)
            if d > dist[x, c]:
                continue
            if x == r and c:
                best = min(best, d)
                break
            for y, w, m in adj[x]:
                if d + w < dist.get((y, c ^ m), _INF):
                    dist[y, c ^ m] = d + w
                    heapq.heappush(heap, (d + w, y, c ^ m))
    return best


@pytest.mark.parametrize("seed", range(40))
def test_odd_cycle_is_the_shortest_cycle_of_nonzero_observables(seed):
    """`_odd_cycle` against a search over (node, observables) pairs, on small random graphs."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 14))
    pairs = [(int(u), int(v)) for u, v in rng.integers(0, n, size=(int(rng.integers(1, 3 * n)), 2)) if u != v]
    weights = rng.integers(0, 6, size=len(pairs)).astype(np.int64)
    masks = (rng.integers(0, 8, size=len(pairs)) * (rng.random(len(pairs)) < 0.3)).astype(np.uint64)
    # Boundary edges (other end -1) are no part of any cycle.
    ends = [(u, v) for u, v in pairs] + [(int(u), -1) for u in rng.integers(0, n, size=3)]
    weights = np.concatenate([weights, np.zeros(3, dtype=np.int64)])
    masks = np.concatenate([masks, np.full(3, 5, dtype=np.uint64)])
    adj = [[] for _ in range(n)]
    for e, (u, v) in enumerate(ends):
        adj[u].append((v, e))
        if v >= 0:
            adj[v].append((u, e))
    adj_start = np.cumsum([0] + [len(a) for a in adj]).astype(np.int64)
    adj_other = np.array([y for a in adj for y, _ in a], dtype=np.int64)
    adj_edge = np.array([e for a in adj for _, e in a], dtype=np.int64)
    expected = shortest_nonzero_closed_walk(n, pairs, weights[:len(pairs)], masks[:len(pairs)])
    assert _odd_cycle(n, weights, masks, adj_start, adj_other, adj_edge, np.int64(_INF)) == expected
    for cap in (0, 3, 7):
        assert _odd_cycle(n, weights, masks, adj_start, adj_other, adj_edge, np.int64(cap)) == min(cap, expected)


# -- the batch path against the per-shot path, on the comparison's circuits ------------------------

_COMPARE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "benchmarks",
                        "compare")
_CIRCUIT_DECODERS: dict = {}


def circuit_decoder(family: str, rotated: bool, L: int, q: int) -> CompiledMatchingDecoder:
    """The default decoder of a memory circuit of benchmarks/compare (dep noise, d rounds)."""
    key = family, rotated, L, q
    if key not in _CIRCUIT_DECODERS:
        if not os.path.isdir(_COMPARE):
            pytest.skip("benchmarks/compare is not in this checkout")
        sys.path[:0] = [os.path.join(_COMPARE, "adapters"), _COMPARE]
        try:
            from circuits import Spec, build
            from sdim_adapter import to_sdim
        finally:
            del sys.path[:2]
        from sdim.dem import DetectorErrorModel
        spec = Spec(family=family, L=L, d=q, rotated=rotated, noise="dep", p=0.01)
        dem = DetectorErrorModel.from_circuit(to_sdim(build(spec)))
        _CIRCUIT_DECODERS[key] = MatchingDecoder(matching_passes=PASSES).compile_decoder_for_dem(dem), dem
    return _CIRCUIT_DECODERS[key]


def per_shot(compiled: CompiledMatchingDecoder) -> CompiledMatchingDecoder:
    """A copy of `compiled` that never takes the decode_batch path, only `_match_and_lift`."""
    copy = pickle.loads(pickle.dumps(compiled))
    copy._batch = False
    return copy


def random_syndromes(compiled: CompiledMatchingDecoder, dem, shots: int, seed: int) -> np.ndarray:
    """
    Sampled shots, syndromes of injected faults, uniformly random syndromes at a few densities,
    all-zero shots and repeats of all of these, shuffled.
    """
    rng = np.random.default_rng(seed)
    q, nd = compiled.dimension, compiled.num_detectors
    sampled, _ = dem.sample(shots, seed=seed)
    parts = [np.asarray(sampled, dtype=np.int64), injected_faults(dem, shots, seed=seed + 1),
             np.zeros((shots // 10, nd), dtype=np.int64)]
    for density in (0.01, 0.05, 0.3):
        dense = rng.integers(1, q, size=(shots // 3, nd)) * (rng.random((shots // 3, nd)) < density)
        parts.append(dense.astype(np.int64))
    return with_repeats(np.concatenate(parts), seed=seed)


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("family, rotated", [("repetition", True), ("surface", True), ("surface", False)])
def test_batch_path_matches_the_per_shot_path_on_circuits(family, rotated, q):
    """
    `decode_shots` against the per-shot reference and against `_match_and_lift` alone, byte for
    byte, on every shot. At q = 2 the batch path must be the one taken.
    """
    compiled, dem = circuit_decoder(family, rotated, 3, q)
    assert compiled._batch == (q == 2)
    detections = random_syndromes(compiled, dem, 600, seed=17 * q + rotated)
    expected = reference_decode(compiled, detections, PASSES)[0][PASSES - 1].astype(np.int64)
    got = compiled.decode_shots(detections)
    assert got.dtype == np.int64 and got.shape == (len(detections), compiled.num_observables)
    assert got.tobytes() == expected.tobytes()
    assert per_shot(compiled).decode_shots(detections).tobytes() == got.tobytes()
    assert np.count_nonzero(got) > 0
    for n in (0, 1):
        assert compiled.decode_shots(detections[:n]).tobytes() == expected[:n].tobytes()
    zeros = np.zeros((5, compiled.num_detectors), dtype=np.uint8)
    np.testing.assert_array_equal(compiled.decode_shots(zeros), np.zeros((5, compiled.num_observables)))


@pytest.mark.parametrize("family, rotated", [("repetition", True), ("surface", True), ("surface", False)])
def test_batch_path_matches_the_per_shot_path_on_larger_circuits_at_q2(family, rotated):
    compiled, dem = circuit_decoder(family, rotated, 5, 2)
    assert compiled._batch
    sampled, _ = dem.sample(3000, seed=4)
    detections = np.asarray(sampled)
    expected = per_shot(compiled).decode_shots(detections)
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert np.count_nonzero(expected) > 0


@pytest.mark.parametrize("num_observables", [0, 1, 3, 70])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_batch_path_matches_the_per_shot_path_for_any_number_of_observables(q, num_observables):
    """
    Hand-built graphs with integer weights, which tie often, and 0, 1, 3 or 70 observables (more
    than 64 fault ids, so PyMatching reads the shortest paths whatever the decoder adds).
    """
    base = hand_built("surface", q, seed=num_observables + q)
    rng = np.random.default_rng(num_observables)
    m = len(base.edge_u)
    obs = rng.integers(1, q, size=(m, num_observables)) * (rng.random((m, num_observables)) < 0.2)
    compiled = CompiledMatchingDecoder(
        dimension=q, num_detectors=base.num_detectors, num_observables=num_observables,
        edge_u=base.edge_u, edge_cu=base.edge_cu, edge_v=base.edge_v, edge_cv=base.edge_cv,
        edge_obs=obs.astype(np.int64), edge_weight=base.edge_weight, matching_passes=PASSES)
    assert compiled._batch == (q == 2 and num_observables > 0)
    detections = with_repeats(hand_built_faults(compiled, 1500, seed=q), seed=q)
    detections[::7] = 0
    expected = reference_decode(compiled, detections, PASSES)[0][PASSES - 1].astype(np.int64)
    for n in (0, 1, len(detections)):
        got = compiled.decode_shots(detections[:n])
        assert got.shape == (n, num_observables) and got.dtype == np.int64
        assert got.tobytes() == expected[:n].tobytes(), f"{n} shots"
    assert per_shot(compiled).decode_shots(detections).tobytes() == expected.tobytes()


# -- the certified decoding at q = 2 ---------------------------------------------------------------

def compare_decoder(family: str, rotated: bool, L: int, q: int, noise: str, p: float):
    """The default decoder of a memory circuit of benchmarks/compare, and its model."""
    if not os.path.isdir(_COMPARE):
        pytest.skip("benchmarks/compare is not in this checkout")
    sys.path[:0] = [os.path.join(_COMPARE, "adapters"), _COMPARE]
    try:
        from circuits import Spec, build
        from sdim_adapter import to_sdim
    finally:
        del sys.path[:2]
    from sdim.dem import DetectorErrorModel
    spec = Spec(family=family, L=L, d=q, rotated=rotated, noise=noise, p=p)
    dem = DetectorErrorModel.from_circuit(to_sdim(build(spec)))
    return MatchingDecoder(matching_passes=PASSES).compile_decoder_for_dem(dem), dem


@pytest.mark.parametrize("L", [3, 5, 11])
@pytest.mark.parametrize("family, rotated", [("repetition", True), ("surface", True), ("surface", False)])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_decode_shots_matches_the_per_shot_path_under_several_noise_models(q, family, rotated, L):
    """
    `decode_shots` against `_match_and_lift` alone, byte for byte, on sampled shots of three noise
    models and on random syndromes dense enough that some shots are not certified. At q = 2 with
    dep noise the shots go through `_decode_certified`: `presolve` predicts the shots whose matching
    it proves the only one of least weight, `certify` proves most others, and `_decode_batch`'s graph decodes the rest again. The
    surface codes' graphs under dep1 and biased noise have edges between detectors that carry
    observables, which are not a coboundary there, so the certificates also bound the shots'
    paths by the shortest cycle of nonzero observables (`_certify._odd_cycle`).
    """
    shots = 300 if L < 11 else 60
    rng = np.random.default_rng(1000 * q + 10 * L + rotated)
    for noise, p in (("dep", 0.001), ("dep1", 0.004), ("biased", 0.01)):
        compiled, dem = compare_decoder(family, rotated, L, q, noise, p)
        nd = compiled.num_detectors
        sampled, _ = dem.sample(shots, seed=int(rng.integers(1 << 30)))
        dense = rng.integers(1, q, size=(shots // 3, nd)) * (rng.random((shots // 3, nd)) < 0.03)
        detections = with_repeats(np.concatenate([np.asarray(sampled, dtype=np.int64), dense]), seed=L)
        expected = per_shot(compiled).decode_shots(detections)
        for array in (detections, detections.astype(np.uint8)):
            got = compiled.decode_shots(array)
            assert got.tobytes() == expected.tobytes(), (noise, p)
        if q == 2:
            assert compiled._certified, noise
            coboundary = compiled._certified[1][9] >= _INF
            assert coboundary == (noise == "dep" or family == "repetition"), noise


def test_presolve_reads_byte_arrays_in_place_and_its_gating_changes_no_prediction(without_match):
    """
    The rotated d = 5 code has 120 detectors, so C-contiguous byte arrays are read as 64-bit
    words in place; strided and wider arrays go through `_fired_mod2`. At p = 0.006 many shots
    have more than eight events, and `presolve` must predict some of them. Its gating, which
    skips shot sizes that rarely succeed, must change no prediction either.
    """
    compiled, dem = compare_decoder("surface", True, 5, 2, "dep", 0.006)
    assert compiled.num_detectors % 8 == 0
    sampled, _ = dem.sample(3000, seed=5)
    detections = with_repeats(np.asarray(sampled, dtype=np.uint8), seed=5)
    expected = per_shot(compiled).decode_shots(detections)
    wide = np.zeros((len(detections), compiled.num_detectors + 8), dtype=np.uint8)
    wide[:, :compiled.num_detectors] = detections
    for array in (detections, detections.astype(np.bool_), wide[:, :compiled.num_detectors],
                  detections.astype(np.int32)):
        assert compiled.decode_shots(array).tobytes() == expected.tobytes(), array.dtype
    stats = compiled._certified[3]
    assert stats[1:, 1].sum() > 0, "no shot of eight or more events was presolved"
    stats[:, :2] = [1 << 20, 0]                   # every size measured as never succeeding
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert stats[:, 2].sum() > 0, "the gating skipped no shot"


@pytest.mark.parametrize("rotated, L, p, share", [(True, 17, 0.001, 0.5), (True, 11, 0.004, 0.1),
                                                  (False, 11, 0.002, 0.3), (False, 17, 0.001, 0.5)])
def test_presolve_on_large_codes_gives_the_default_predictions(without_match, rotated, L, p, share):
    """
    At d = 11 and 17 shots have tens of events: `presolve` matches clusters of them exactly or
    greedily, solves the shares' constraints, and widens an event's list to its whole ball when
    a pair beyond it breaks the proof. At least `share` of the shots it tries must be presolved
    (most at p = 0.001), each with the prediction of the decoder without certification.
    """
    compiled, dem = compare_decoder("surface", rotated, L, 2, "dep", p)
    plain, _ = compare_decoder("surface", rotated, L, 2, "dep", p)
    plain._certified = False
    sampled, _ = dem.sample(400, seed=L)
    detections = with_repeats(np.asarray(sampled, dtype=np.uint8), seed=L)
    assert compiled.decode_shots(detections).tobytes() == plain.decode_shots(detections).tobytes()
    stats = compiled._certified[3]
    assert stats[:, 1].sum() > share * stats[:, 0].sum(), "presolve proved too few of the shots it tried"


def _presolve_rows(detections, width, pad):
    """`_decode_certified`'s `src` for uint8 `detections` and `width` words of nodes, with `pad`
    more words per row (a row stride above the width when pad > 0)."""
    raw = np.zeros((len(detections), 8 * (width + pad)), dtype=np.uint8)
    cols = min(detections.shape[1], 8 * width)
    raw[:, :cols] = detections[:, :cols]
    return raw.view(np.uint64)[:, :width]


@pytest.mark.parametrize("case", ["repetition-3", "repetition-5", "repetition-11", "rotated-5", "rotated-5-dep1",
                                  "unrotated-5", "rotated-11", "unrotated-11", "hand-repetition", "hand-surface"])
def test_native_presolve_gives_numba_presolve_bit_for_bit(case):
    """
    `sdim._native.decode_presolve` against `_certify.presolve` on the same shots: sampled ones,
    uniformly random ones from sparse to dense (big clusters, greedy matching, Bellman-Ford,
    retries with whole balls), with rows read in place and with a wider row stride, from fresh
    and from random bucket counts (half the buckets gated). The shots left to PyMatching, their order
    and bit-packed rows, the predictions and the counts must all be equal. dep1 and the
    hand-built graphs have observables that are not a coboundary.
    """
    native = _decoders._native_presolve()
    if native is None:
        pytest.skip("sdim._native has no decode_presolve")
    rng = np.random.default_rng(len(case))
    if case.startswith("hand"):
        compiled = hand_built(case.split("-")[1], 2, seed=4)
        parts = [hand_built_faults(compiled, 1500, seed=4) % 2]
    else:
        name, L, *noise = case.split("-")
        family = "repetition" if name == "repetition" else "surface"
        compiled, dem = compare_decoder(family, name != "unrotated", int(L), 2, (noise or ["dep"])[0], 0.004)
        parts = [np.asarray(dem.sample(1500, seed=4)[0])]
    nd = compiled.num_detectors
    parts += [rng.random((300, nd)) < density for density in (0.003, 0.01, 0.03, 0.1, 0.3)]
    detections = np.concatenate(parts).astype(np.uint8)[rng.permutation(sum(map(len, parts)))]
    no = compiled.num_observables
    _, found, _, _, keep = _decoders._masks_and_tables(compiled)
    n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, _ = found
    for initial in ("zero", "random"):
        counts = np.zeros((_MAX_PRESOLVED // _BUCKET + 1, 3), dtype=np.int64)
        if initial == "random":
            counts[:] = rng.integers(0, 64, size=counts.shape) + [32, 0, 0]
            counts[::2, :2] = [64, 0]                   # the even buckets gated
        stats = [counts.copy(), counts.copy()]
        for b, block in enumerate(np.array_split(detections, 4)):
            src = _presolve_rows(block, keep.shape[0], pad=b % 2)
            src[-1].view(np.uint8)[:] = 254  # empty mod 2, including the final scratch row
            outs = []
            for k, kernel in enumerate(("numba", "native")):
                packed = np.full((len(block), (keep.shape[0] + 7) // 8 + 1), 7, dtype=np.uint64)
                predicted = np.zeros((len(block), no), dtype=np.int64)
                rest = np.full(len(block), -1, dtype=np.int64)
                if kernel == "numba":
                    left = presolve(src, keep, packed, head, wide, shift, ball_ptr, ball_node, ball_dist, radius,
                                    cycle, p, to_boundary, predicted, rest, stats[k])
                else:
                    left = native(src, keep, packed, wide, shift, ball_ptr, ball_node, ball_dist, radius, int(cycle),
                                  p, to_boundary, predicted, rest, stats[k])
                outs.append((left, rest.tobytes(), packed.tobytes(), predicted.tobytes(), stats[k].tobytes()))
            assert outs[0] == outs[1], (case, initial, b)
            assert 0 < outs[0][0] < len(block), "every shot was presolved, or none"
        assert initial == "zero" or stats[0][:, 2].sum() > counts[:, 2].sum(), "no shot was gated"


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_predictions_with_and_without_the_native_presolve_are_the_default_ones(q, code, monkeypatch):
    """
    `decode_shots` with sdim's native kernels (presolve, the tables, certify and the inverses),
    with numba's, and one shot at a time, on the hand-built graphs at every q (only q = 2
    presolves).
    """
    compiled = hand_built(code, q, seed=q % 101)
    detections = with_repeats(hand_built_faults(compiled, 2000, seed=q % 103), seed=q % 107)
    detections = detections[detections[:, -3:].sum(axis=1) % q == 0]       # all can be matched
    expected = per_shot(compiled).decode_shots(detections)
    numba_only = pickle.loads(pickle.dumps(compiled))
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    with numba_kernels():
        assert numba_only.decode_shots(detections).tobytes() == expected.tobytes()
    assert bool(compiled._certified) == bool(numba_only._certified) == (q == 2)


# -- sdim's native tables, certificates and inverses against numba's ------------------------------
# benchmarks/compat/decode_tables_native.py runs the same comparisons on many more graphs and shots.

@contextlib.contextmanager
def numba_kernels():
    """`_certify` and the decoder with numba's kernels alone, as without sdim's native module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_certify, "_native", lambda name: None)
        for name in ("_native_match", "_native_presolve", "_native_certify", "_native_inverses", "_native_lift"):
            patch.setattr(_decoders, name, lambda: None)
        yield


def native_kernels() -> dict:
    """sdim's native decoder kernels by name, or a skip when the installed sdim lacks one."""
    native = _decoders._sdim_native()
    names = ("decode_tables", "decode_coboundary", "decode_certify", "decode_inverses")
    kernels = {name: getattr(native, name, None) for name in names}
    if None in kernels.values():
        pytest.skip("sdim._native has no native decoder tables")
    return kernels


def assert_identical(a, b, where: str = "") -> None:
    """a and b of the same types and values, tuples element by element and arrays of the same
    dtype, shape, layout and bytes (NaN equals NaN)."""
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            assert_identical(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray):
        assert (a.dtype, a.shape, a.flags.c_contiguous) == (b.dtype, b.shape, b.flags.c_contiguous), where
        assert a.tobytes() == b.tobytes(), where
    else:
        assert a == b or (a != a and b != b), (where, a, b)


# The degenerate graphs of `random_graph`, besides plain random ones.
GRAPH_KINDS = ("random", "coboundary", "empty", "single", "single-boundary", "boundary-only", "isolated",
               "disconnected", "parallel", "self-loops", "zero-weights", "fractional", "negative", "nan-weights",
               "huge", "beyond-inf", "no-boundary", "no-observables", "64-observables", "65-observables")


def random_graph(kind: str, seed: int) -> tuple:
    """
    The arguments of `_certify.tables` for a random graph of the given kind, its adjacency made
    as `_build_lift` makes it. The observables are a coboundary of G for "coboundary" and for
    about half of the other kinds; the weights are small integers unless the kind says otherwise
    ("huge" ones wrap the int64 sums around, "beyond-inf" ones make distances above _INF).
    """
    rng = np.random.default_rng(seed)
    n = {"empty": 0, "single": 1, "single-boundary": 1}.get(kind, int(rng.integers(2, 60)))
    no = {"no-observables": 0, "64-observables": 64, "65-observables": 65}.get(kind, int(rng.integers(1, 5)))
    pairs = []
    if n >= 2 and kind != "boundary-only":
        group = rng.integers(0, int(rng.integers(2, 5)), size=n) if kind == "disconnected" else np.zeros(n, int)
        nodes = np.flatnonzero(rng.random(n) < 0.6) if kind == "isolated" else np.arange(n)
        for _ in range(int(rng.integers(0, 3 * n + 1))):
            if len(nodes) < 2:
                break
            u, v = (int(x) for x in rng.choice(nodes, size=2))
            if (u != v or kind == "self-loops") and group[u] == group[v]:
                pairs.append((u, v))
        if kind == "parallel" and pairs:
            pairs += [pairs[int(i)] for i in rng.integers(0, len(pairs), size=len(pairs))]
        if kind == "self-loops":
            pairs += [(int(x), int(x)) for x in rng.integers(0, n, size=3)]
    boundary = []
    if n and kind != "no-boundary":
        count = int(rng.integers(1 if kind in ("single-boundary", "boundary-only") else 0, 2 * n + 1))
        boundary = [(int(x), -1) for x in rng.integers(0, n, size=count)]
        if kind == "parallel" and boundary:
            boundary += boundary[:len(boundary) // 2]
    ends = pairs + boundary
    rng.shuffle(ends)
    m = len(ends)
    edge_u = np.array([u for u, _ in ends], dtype=np.int64)
    edge_v = np.array([v for _, v in ends], dtype=np.int64)
    weight = rng.integers(0, 10, size=m).astype(np.float64)
    if kind == "zero-weights":
        weight[rng.random(m) < 0.5] = 0.0
    elif kind == "fractional":
        weight = rng.random(m) * 7
    elif kind == "negative":
        weight -= 3
    elif kind == "nan-weights" and m:
        weight[rng.integers(0, m, size=2)] = (np.nan, np.inf)
    elif kind == "huge":
        weight = rng.integers(1 << 58, 1 << 61, size=m).astype(np.float64)
    elif kind == "beyond-inf":
        weight = rng.integers(1 << 46, 1 << 48, size=m).astype(np.float64)
    if kind == "coboundary" or rng.random() < 0.5:
        potential = rng.integers(0, 1 << min(no, 62), size=max(n, 1), dtype=np.int64).astype(np.uint64)
        masks = [potential[u] ^ (potential[v] if v >= 0 else np.uint64(rng.integers(0, 1 << min(no, 62))))
                 for u, v in ends]
    else:
        masks = [np.uint64(rng.integers(0, 1 << min(no, 62)) if rng.random() < 0.3 else 0) for _ in ends]
    bits = np.array([[(int(x) >> o) & 1 for o in range(no)] for x in masks], dtype=np.int64).reshape(m, no)
    if no > 62:
        bits[:, 62:] = rng.integers(0, 2, size=(m, no - 62))
    edge_obs = bits + 2 * rng.integers(-2, 3, size=bits.shape)          # read mod 2
    inner = np.flatnonzero(edge_v >= 0)
    order = np.argsort(np.concatenate([edge_u, edge_v[inner]]), kind="stable")
    adj_start = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(np.concatenate([edge_u, edge_v[inner]]), minlength=n), out=adj_start[1:])
    adj_other = np.concatenate([edge_v, edge_u[inner]])[order]
    adj_edge = np.concatenate([np.arange(m, dtype=np.int64), inner])[order]
    return n, edge_u, edge_v, weight, edge_obs, no, adj_start, adj_other, adj_edge


def native_and_numba_tables(graph: tuple) -> tuple:
    """`tables` and `coboundary` of a graph with sdim's native kernels and with numba's: both
    (tables, coboundary or None past 64 observables)."""
    with np.errstate(all="ignore"):
        native = tables(*graph), coboundary(*graph[:3], *graph[4:]) if graph[5] <= 64 else None
        with numba_kernels():
            numba = tables(*graph), coboundary(*graph[:3], *graph[4:]) if graph[5] <= 64 else None
    return native, numba


def synthetic_certify_shots(found: tuple, shots: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    `certify`'s words and weights for random shots on the tables `found`: from no event to every
    node (more than _MAX_EVENTS where there are enough nodes), with weights about those of
    matching every event to the boundary, some off PyMatching's integers by up to half an integer,
    some at exactly half, and some NaN, infinite, huge or negative.
    """
    n, scale, head, ties = found[0], found[1], found[2], found[12]
    rng = np.random.default_rng(seed)
    bits = np.zeros((shots, 64 * len(ties)), dtype=np.uint8)
    sizes = [0, 1, 2, 3, 4, 6, 10, 30, n] + ([1100] if n > 1100 else [])
    for s in range(shots):
        k = min(n, int(rng.choice(sizes)))
        if k:
            bits[s, rng.choice(n, size=k, replace=False)] = 1
    words = np.packbits(bits, axis=1, bitorder="little").view(np.uint64)
    m1 = np.minimum(head[:, 0], 1 << 40) if n else np.zeros(0, dtype=np.int64)
    total = bits[:, :n].astype(np.int64) @ np.maximum(m1, 0)
    total = np.round(total * rng.choice([0.5, 1, 1, 1, 1.5, 2], size=shots)).astype(np.int64)
    total += rng.integers(-3, 4, size=shots)
    weights = total / scale
    draw = rng.random(shots)
    weights[draw < 0.05] += rng.random(int((draw < 0.05).sum())) * 0.5 / scale
    weights[(0.05 <= draw) & (draw < 0.08)] += 0.5 / scale
    for i, value in enumerate((np.nan, np.inf, -np.inf, 1e300, -5.0, 2.0 ** 63 / scale)):
        weights[(0.08 + 0.01 * i <= draw) & (draw < 0.09 + 0.01 * i)] = value
    return words, weights


def certify_both(found: tuple, words: np.ndarray, weights: np.ndarray, native, tied: bool = False) -> tuple:
    """`certify`'s flags for the same shots, with numba and with sdim's native kernel; with
    `tied`, every node counts as a tie, so that every shot with an event takes the ascent."""
    n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, _, _, ties = found
    if tied:
        ties = np.full_like(ties, np.iinfo(np.uint64).max)
    with np.errstate(all="ignore"):
        ok = certify(words, n, weights, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle,
                     ties)
    return ok, native(words, n, weights, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius,
                      int(cycle), ties)


def pymatching_certify_shots(compiled, detections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`certify`'s words and weights as `_decode_certified` makes them for `detections`: the
    shots `presolve` leaves, bit-packed, and the weights of PyMatching's matchings of them."""
    masks, found, _, stats, keep = _decoders._masks_and_tables(compiled)
    width = keep.shape[0]
    packed = np.zeros((len(detections), (width + 7) // 8), dtype=np.uint64)
    left = presolve(_presolve_rows(detections, width, pad=0), keep, packed, *found[2:12],
                    np.zeros((len(detections), compiled.num_observables), dtype=np.int64),
                    np.empty(len(detections), dtype=np.int64), stats.copy())
    matched = packed[:left].view(np.uint8)[:, :width]
    _, weights = masks.decode_batch(matched, return_weights=True, bit_packed_shots=True)
    return packed[:left], weights


@pytest.mark.parametrize("kind", GRAPH_KINDS)
def test_native_tables_give_numba_tables_bit_for_bit(kind):
    """
    `sdim._native.decode_tables` and `decode_coboundary` (through `_certify.tables` and
    `coboundary`) against numba's kernels on random graphs, degenerate ones included, and
    `decode_certify` against `certify` on random shots of them: every array, scalar and type of
    the results must be equal.
    """
    kernels = native_kernels()
    for seed in range(4):
        graph = random_graph(kind, seed)
        native, numba = native_and_numba_tables(graph)
        assert_identical(native, numba, f"{kind} seed {seed}")
        if kind == "65-observables":
            assert native[0] is None
        elif kind not in ("negative", "nan-weights"):        # None when not a coboundary
            assert native[0] is not None
        if native[0] is not None:
            words, weights = synthetic_certify_shots(native[0], 200, seed)
            for tied in (False, True):
                ok, again = certify_both(native[0], words, weights, kernels["decode_certify"], tied)
                assert_identical(ok, again, f"{kind} seed {seed} certify tied={tied}")


@pytest.mark.parametrize("case", ["repetition-3", "repetition-7", "rotated-5", "rotated-5-dep1", "rotated-3-biased",
                                  "unrotated-5", "hand-repetition", "hand-surface"])
def test_native_certify_gives_numba_certify_bit_for_bit(case):
    """
    The native tables of the comparison's decoders and the hand-built graphs against numba's, and
    `decode_certify` against `certify` on the shots `_decode_certified` hands it (with
    PyMatching's weights) and on random ones, also with every node a tie so that the ascent
    runs where the observables are a coboundary without ties. Both outcomes must occur.
    """
    kernels = native_kernels()
    if case.startswith("hand"):
        compiled = hand_built(case.split("-")[1], 2, seed=4)
        detections = hand_built_faults(compiled, 3000, seed=4) % 2
        detections = detections[detections[:, -3:].sum(axis=1) % 2 == 0]
    else:
        name, L, *noise = case.split("-")
        family = "repetition" if name == "repetition" else "surface"
        compiled, dem = compare_decoder(family, name != "unrotated", int(L), 2, (noise or ["dep"])[0], 0.01)
        detections = np.asarray(dem.sample(3000, seed=4)[0])
    compiled._build_lift()
    graph = (compiled._num_nodes, compiled._edge_u, compiled._edge_v, compiled.edge_weight, compiled.edge_obs,
             compiled.num_observables, compiled._adj_start, compiled._adj_other, compiled._adj_edge)
    native, numba = native_and_numba_tables(graph)
    assert_identical(native, numba, case)
    found = native[0]
    flags = []
    for words, weights in (pymatching_certify_shots(compiled, detections.astype(np.uint8)),
                           synthetic_certify_shots(found, 1000, 5)):
        for tied in (False, True):
            ok, again = certify_both(found, words, weights, kernels["decode_certify"], tied)
            assert_identical(ok, again, f"{case} tied={tied}")
            flags.append(ok)
    assert 0 < np.concatenate(flags).mean() < 1, "every shot was certified, or none"


@pytest.mark.parametrize("d", [1, 2, 3, 4, 6, 9, 12, 65537, 2147483629, 2 ** 61 - 1, 2 ** 62 + 6, 2 ** 63 - 1])
def test_native_inverses_give_numba_inverses(d):
    """`sdim._native.decode_inverses` against `_inverses`: residues mod q and any other int64."""
    kernels = native_kernels()
    rng = np.random.default_rng(d % 1009)
    values = np.concatenate([np.arange(min(d, 64)), rng.integers(0, d, size=500),
                             rng.integers(-2 ** 63, 2 ** 63 - 1, size=500, endpoint=True),
                             [-1, -d + 1, 2 ** 63 - 1, -2 ** 63]]).astype(np.int64)
    assert_identical(kernels["decode_inverses"](values, d), _decoders._inverses(values, d), str(d))
    assert_identical(_decoders._inverses_of(values, d), _decoders._inverses(values, d), str(d))


def lift_outcomes(compiled) -> tuple:
    """
    `_build_lift`'s arrays (in `_LIFT` order) of compiled with sdim's `decode_lift` and with NumPy
    alone, or the exception (type and message) each raises, and whether `decode_lift` gave them.
    """
    found, used = [], []
    real = _decoders._native_lift()

    def spy(*args):
        made = real(*args)
        used.append(made is not None)
        return made

    for native in (True, False):
        for name in _decoders._LIFT:
            compiled.__dict__.pop(name, None)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_decoders, "_native_lift", (lambda: spy) if native else (lambda: None))
            try:
                with np.errstate(all="ignore"):
                    compiled._build_lift()
                found.append(tuple(compiled.__dict__[name] for name in _decoders._LIFT))
            except Exception as error:      # noqa: BLE001 - the type and message are what is compared
                found.append((type(error), str(error)))
    return found[0], found[1], used == [True]


def unbuilt_decoder(d, nd, no, u, cu, v, cv, obs):
    """A CompiledMatchingDecoder with only the fields `_build_lift` reads (no PyMatching graph)."""
    compiled = object.__new__(_decoders.CompiledMatchingDecoder)
    compiled.__dict__.update(dimension=d, num_detectors=nd, num_observables=no, edge_u=u, edge_cu=cu, edge_v=v,
                             edge_cv=cv, edge_obs=obs)
    return compiled


LIFT_KINDS = ("random", "empty", "no-edges", "single", "boundary-only", "far-boundary", "isolated", "parallel",
              "self-loops", "unreduced", "no-observables", "65-observables")


def random_lift(kind: str, d: int, seed: int):
    """An unbuilt decoder of the given kind for `lift_outcomes`, its residues below q."""
    rng = np.random.default_rng(seed)
    nd = {"empty": 0, "single": 1}.get(kind, int(rng.integers(2, 40)))
    m = 0 if kind in ("empty", "no-edges") else int(rng.integers(1, 120))
    no = {"no-observables": 0, "65-observables": 65}.get(kind, int(rng.integers(1, 5)))
    top = nd // 2 if kind == "isolated" else nd
    u = rng.integers(0, max(top, 1), size=m)
    v = rng.integers(-1, max(top, 1), size=m)
    if kind in ("boundary-only", "single"):
        v[:] = -1
    elif kind == "far-boundary":
        far = rng.random(m) < 0.5
        v[far] = -rng.integers(2, 2 ** 62, size=int(far.sum()))
        v[::3] = -(2 ** 63)
    elif kind == "self-loops":
        v[::2] = u[::2]
    elif kind == "parallel":
        u, v = np.repeat(u, 2), np.repeat(v, 2)
        m *= 2
    if kind == "unreduced":
        cu, cv = (rng.integers(-2 ** 63, 2 ** 63 - 1, size=m, endpoint=True) for _ in range(2))
        obs = rng.integers(-2 ** 63, 2 ** 63 - 1, size=(m, no), endpoint=True)
    else:
        cu, cv = (rng.integers(0, d, size=m) for _ in range(2))
        obs = rng.integers(0, d, size=(m, no))
    return unbuilt_decoder(d, nd, no, u, cu, v, cv, obs)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 6, 9, 1024, 1025, 65537, 2 ** 61 - 1, 2 ** 63 - 1])
def test_native_lift_gives_numpy_lift(d):
    """
    `_build_lift` with sdim's `decode_lift` against its NumPy steps, on random edges of every kind
    (no edges, no detectors, boundary-only, boundaries below -1, isolated detectors, parallel
    edges, self-loops, unreduced coefficients, no or 65 observables): the same arrays, and the
    native kernel is the one that made them.
    """
    if _decoders._native_lift() is None:
        pytest.skip("sdim._native has no decode_lift")
    for kind in LIFT_KINDS:
        for seed in range(3):
            native, numpy, used = lift_outcomes(random_lift(kind, d, seed))
            assert_identical(native, numpy, f"{kind} seed {seed}")
            assert used, (kind, seed)


@pytest.mark.parametrize("case", ["repetition-3-2", "rotated-5-2", "rotated-5-2-dep1", "unrotated-3-3", "rotated-3-5",
                                  "hand-repetition-3", "hand-surface-2"])
def test_native_lift_of_built_decoders(case):
    """`decode_lift` against NumPy on the decoders of benchmarks/compare and hand-built ones."""
    if _decoders._native_lift() is None:
        pytest.skip("sdim._native has no decode_lift")
    if case.startswith("hand"):
        _, code, q = case.split("-")
        compiled = hand_built(code, int(q), seed=4)
    else:
        name, L, q, *noise = case.split("-")
        family = "repetition" if name == "repetition" else "surface"
        compiled = compare_decoder(family, name != "unrotated", int(L), int(q), (noise or ["dep"])[0], 0.01)[0]
    native, numpy, used = lift_outcomes(compiled)
    assert_identical(native, numpy, case)
    assert used, case


def test_native_lift_refuses_and_skips_as_numpy_does():
    """
    Edges with an end out of range raise the NumPy steps' exception either way, and fields
    `decode_lift` does not take (lists, other dtypes, strided or misshapen arrays, a NumPy int
    dimension) give the NumPy steps' arrays.
    """
    if _decoders._native_lift() is None:
        pytest.skip("sdim._native has no decode_lift")
    good = random_lift("random", 3, 9)
    f = good.__dict__
    m = len(f["edge_u"])

    def variant(**changes):
        return unbuilt_decoder(**{"d": f["dimension"], "nd": f["num_detectors"], "no": f["num_observables"],
                                  "u": f["edge_u"], "cu": f["edge_cu"], "v": f["edge_v"], "cv": f["edge_cv"],
                                  "obs": f["edge_obs"], **changes})

    bad_u, big_u, big_v = f["edge_u"].copy(), f["edge_u"].copy(), f["edge_v"].copy()
    bad_u[3], big_u[5], big_v[7] = -1, f["num_detectors"], f["num_detectors"]
    for where, compiled in (("u < 0", variant(u=bad_u)), ("u = nd", variant(u=big_u)), ("v = nd", variant(v=big_v))):
        native, numpy, used = lift_outcomes(compiled)
        assert isinstance(numpy[0], type) and issubclass(numpy[0], Exception), (where, numpy)
        assert native == numpy, where
    others = {"list ends": (variant(u=f["edge_u"].tolist(), v=f["edge_v"].astype(np.int32)), True),
              "flat obs": (variant(obs=f["edge_obs"].reshape(-1)), True),
              "list fields": (variant(cu=f["edge_cu"].tolist(), obs=f["edge_obs"].tolist()), False),
              "int32": (variant(cu=f["edge_cu"].astype(np.int32), obs=f["edge_obs"].astype(np.int8)), False),
              "strided": (variant(cv=np.repeat(f["edge_cv"], 2)[::2]), False),
              "fortran obs": (variant(obs=np.asfortranarray(f["edge_obs"])), False),
              "numpy d": (variant(d=np.int64(3)), False),
              "short cu": (variant(cu=f["edge_cu"][: m - 1]), False)}
    for where, (compiled, native_used) in others.items():
        native, numpy, used = lift_outcomes(compiled)
        assert_identical(native, numpy, where)
        assert used == native_used, where


@pytest.mark.parametrize("case", ["repetition-3", "repetition-11", "rotated-5", "rotated-5-dep1", "unrotated-5"])
def test_native_masks_graph_is_the_numba_one(case):
    """
    `_masks_graph`, from `graph_columns` with the native module, is the graph that
    `_matching_graph(masks=True)` builds (edge by edge below `_COLUMNS_MIN_EDGES` edges, else
    from numba's `_check_columns`): the same edges, nodes and fault ids, so the same matchings,
    weights and observable masks.
    """
    native_kernels()
    name, L, *noise = case.split("-")
    family = "repetition" if name == "repetition" else "surface"
    compiled, dem = compare_decoder(family, name != "unrotated", int(L), 2, (noise or ["dep"])[0], 0.01)
    assert compiled._batch and compiled._native_columns() is not None
    fast = _decoders._masks_graph(compiled)
    slow = _decoders._matching_graph(compiled, masks=True)
    assert_same_graph(fast, slow)
    detections = np.asarray(dem.sample(2000, seed=6)[0])
    fired = ((detections[:, :compiled._num_nodes] % 2 != 0) & compiled._matchable).astype(np.uint8)
    for a, b in zip(fast.decode_batch(fired, return_weights=True), slow.decode_batch(fired, return_weights=True)):
        assert_identical(a, b, case)


def test_native_tables_load_no_numba_kernel():
    """
    With sdim's native kernels, a fresh process that has decoded on the PyMatching path then
    makes the certified tables and decodes with them without loading any numba kernel, which is
    why `_NATIVE_BUILD_SECONDS` has no per-process part. The predictions are those of the
    PyMatching path.
    """
    import subprocess
    import textwrap

    import numba
    native_kernels()
    if numba.config.DISABLE_JIT:
        pytest.skip("numba JIT is disabled")
    if not os.path.isdir(_COMPARE):
        pytest.skip("benchmarks/compare is not in this checkout")
    script = textwrap.dedent("""
        import sys
        import numpy as np
        sys.path.insert(0, sys.argv[1])
        from test_pymatching_batch import compare_decoder
        from shepherd.decoders import _certify, pymatching_binarized_qudit_syndromes as D

        def loaded():
            return {f"{m.__name__}.{k}" for m in (D, _certify) for k, v in vars(m).items()
                    if hasattr(v, "py_func") and hasattr(v, "signatures") and v.signatures}

        compiled, dem = compare_decoder("surface", True, 5, 2, "dep", 0.003)
        detections = np.asarray(dem.sample(512, seed=2)[0], dtype=np.uint8)
        expected = compiled.decode_shots(detections)
        assert compiled._certified is None
        before = loaded()
        D._BUILD_SCALE = 0
        assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
        assert compiled._certified
        print(sorted(loaded() - before))
    """)
    # Run from the tests directory: from a source checkout's root, `-c` would import its sdim, which
    # has no native module.
    here = os.path.dirname(os.path.abspath(__file__))
    done = subprocess.run([sys.executable, "-c", script, here], capture_output=True, text=True, timeout=600,
                          cwd=here)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


@pytest.mark.parametrize("coboundary", [True, False])
@pytest.mark.parametrize("code, seed", [("repetition", 1), ("surface", 3)])
def test_certified_decoding_keeps_the_default_ties_on_hand_built_graphs(code, seed, coboundary):
    """
    Integer weights tie often, also between paths to boundary edges of different classes, where
    `fast` changes predictions: the certified decoding must decode such shots again and change
    no prediction, whichever of its two decodings `_certifies` picks for a block. Observable 1
    of the hand-built graphs sits on random edges, so the observables are not a coboundary and
    the certificates need `_odd_cycle`'s bound; with `coboundary` it sits on random boundary
    edges instead.
    """
    base = hand_built(code, 2, seed=seed)
    obs = base.edge_obs.copy()
    if coboundary:
        boundary = base.edge_v < 0
        obs[:, 1] = 0
        obs[boundary, 1] = np.random.default_rng(seed).integers(0, 2, size=int(boundary.sum()))
    edges = dict(dimension=2, num_detectors=base.num_detectors, num_observables=2, edge_u=base.edge_u,
                 edge_cu=base.edge_cu, edge_v=base.edge_v, edge_cv=base.edge_cv, edge_obs=obs,
                 edge_weight=base.edge_weight, matching_passes=PASSES)
    compiled = CompiledMatchingDecoder(**edges)
    detections = hand_built_faults(compiled, 5000, seed=seed)
    detections = with_repeats(detections[detections[:, -3:].sum(axis=1) % 2 == 0], seed=6)   # all can be matched
    expected = per_shot(compiled).decode_shots(detections)
    assert np.any(CompiledMatchingDecoder(**edges, fast=True).decode_shots(detections) != expected)
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified, "the certified decoding was not taken"
    assert (compiled._certified[1][9] >= _INF) == coboundary
    assert 0 < compiled._certified[2] < (0.5 if coboundary else 1)    # the share decoded again
    compiled._costs[:3] = [1.0, 0.0, 1]           # `_decode_batch` alone measured as faster
    assert not compiled._certifies()
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()


def test_small_first_calls_do_not_make_the_certified_tables(monkeypatch):
    """
    The tables cost far more than a few shots of `_decode_batch`, so small calls decode without
    them until `_decode_batch` has taken `_AMORTIZE` times their estimated cost and
    `_SHORT_RUN_SECONDS`; the predictions are the same either way.
    """
    clock = iter(range(1, 1 << 30))
    monkeypatch.setattr(_decoders, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: next(clock) * 1e-4)}))
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 1.0)
    compiled, dem = compare_decoder("surface", True, 5, 2, "dep", 0.003)
    sampled, _ = dem.sample(64, seed=4)
    detections = np.asarray(sampled, dtype=np.uint8)
    expected = per_shot(compiled).decode_shots(detections)
    for _ in range(3):
        assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified is None
    compiled._costs[5] = 0.9 * _decoders._SHORT_RUN_SECONDS     # a short run of many small calls
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified is None
    compiled._costs[5] = 1e6                    # as if `_decode_batch` had taken a long time
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified


def test_a_long_first_call_learns_its_seconds_per_shot_from_small_blocks(monkeypatch):
    """
    With the native kernels, a fresh decoder's call of a whole block or more first decodes
    `_block_shots`' probes of `step >> _PROBE_SHIFT` shots, and then makes the tables when the
    rest of the call pays for them. The timed probe is skipped when the first one's seconds per
    shot say that the tables could not pay, and the numba kernels take whole blocks. The
    predictions are the same for any blocks.
    """
    if not _decoders._native_tables():
        pytest.skip("sdim._native has no native decoder tables")
    clock = iter(range(1, 1 << 30))
    monkeypatch.setattr(_decoders, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: next(clock))}))
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 1.0)
    compiled, dem = compare_decoder("surface", True, 5, 2, "dep", 0.003)
    step = _decoders._BLOCK_ENTRIES // compiled.num_detectors
    probe = step >> _decoders._PROBE_SHIFT
    sampled, _ = dem.sample(3 * step, seed=4)
    detections = np.asarray(sampled, dtype=np.uint8)
    expected = per_shot(compiled).decode_shots(detections)

    def blocks_of(decoder):
        blocks, batch = [], decoder._decode_batch
        monkeypatch.setattr(decoder, "_decode_batch", lambda fired, out: blocks.append(len(fired)) or batch(fired, out))
        assert decoder.decode_shots(detections).tobytes() == expected.tobytes()
        return blocks

    fresh = pickle.loads(pickle.dumps(compiled))
    assert blocks_of(fresh) == [probe, probe]     # the rest of the call decoded with the tables
    assert fresh._certified
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 1e9)     # tables that would never pay
    fresh = pickle.loads(pickle.dumps(compiled))
    assert blocks_of(fresh) == [probe, step, step, step - probe]
    assert fresh._certified is None
    # Blocks that PyMatching refuses are decoded by the lift, each alone, and are not timed: the
    # decoder still gets only two probes.
    monkeypatch.setattr(_decoders, "_BUILD_SCALE", 1.0)
    fresh = pickle.loads(pickle.dumps(compiled))
    refused = []
    monkeypatch.setattr(fresh, "_decode_batch", lambda fired, out: refused.append(len(fired)) or False)
    assert fresh.decode_shots(detections).tobytes() == expected.tobytes()
    assert fresh.decode_shots(detections).tobytes() == expected.tobytes()
    assert refused == [probe, probe, step, step, step - 2 * probe, step, step, step]
    monkeypatch.setattr(_decoders, "_native_tables", lambda: False)
    assert pickle.loads(pickle.dumps(compiled))._block_shots(step, 3 * step) == step


def test_the_short_last_block_of_a_call_does_not_set_the_seconds_per_shot(monkeypatch):
    """
    The short last block of a call of more than one block is mostly the fixed cost of a call,
    so its seconds per shot must not make the next call choose the slower decoding. A clock
    that advances by one second per reading makes every block take one second, whatever its
    shots: 16 shots then take far longer a shot than the whole blocks.
    """
    compiled, dem = compare_decoder("repetition", True, 5, 2, "dep", 0.003)
    wide = _decoders._BLOCK_ENTRIES // compiled.num_detectors * _decoders._CERTIFIED_BLOCK
    sampled, _ = dem.sample(2 * wide + 16, seed=5)
    detections = np.asarray(sampled, dtype=np.uint8)
    expected = per_shot(compiled).decode_shots(detections)
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified and compiled._costs[3]
    clock = iter(range(1, 1 << 30))
    monkeypatch.setattr(_decoders, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: next(clock))}))
    compiled._costs[:3] = [0.0, 1e-3, 1]            # `_decode_certified` measured as faster
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._costs[0] == 1 / wide           # the whole blocks' seconds per shot, not 1/16
    assert compiled._costs[2] == 3                  # the two whole blocks


@pytest.mark.parametrize("noise", ["dep", "dep1"])
def test_threads_that_decode_together_from_the_first_call_get_the_single_threaded_predictions(noise):
    """
    Four threads decode with one fresh decoder from its first call, while the lift's arrays,
    the certified decoding's tables and its timings are made and updated, switching threads
    as often as they can: every thread must get the predictions of a single thread. Under
    dep1 the observables of the surface code are not a coboundary (`_odd_cycle`).
    """
    import threading

    compiled, dem = compare_decoder("surface", True, 3, 2, noise, 0.01)
    sampled, _ = dem.sample(400, seed=9)
    detections = np.asarray(sampled, dtype=np.uint8)
    arrays = (detections, detections.astype(np.int64), detections.astype(np.bool_))
    expected = per_shot(compiled).decode_shots(detections)
    assert compiled.decode_shots(detections).tobytes() == expected.tobytes()
    assert compiled._certified
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(40):
            fresh = MatchingDecoder(matching_passes=PASSES).compile_decoder_for_dem(dem)
            barrier = threading.Barrier(4)
            results, errors = [], []

            def run(k, fresh=fresh, barrier=barrier, results=results, errors=errors):
                barrier.wait()
                try:
                    for j in range(6):
                        results.append(fresh.decode_shots(arrays[(k + j) % 3]).tobytes())
                except Exception as e:      # noqa: BLE001 - reported by the assert below
                    errors.append(e)

            threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors
            assert len(results) == 24 and all(r == expected.tobytes() for r in results)
            assert fresh._certified
    finally:
        sys.setswitchinterval(interval)


@pytest.mark.parametrize("q", [2, 3])
def test_threads_that_make_the_lift_arrays_together_get_the_single_threaded_predictions(q):
    """
    Four threads make the first call of each of many fresh decoders together, right after a
    barrier, switching threads as often as they can: the first one makes the lift's arrays
    (`_build_lift`) while the others may already read them, and every thread must get the
    predictions of a single thread. At q = 3 `decode_shots` lifts; at q = 2
    `decode_shots_with_lines` does.
    """
    import threading

    compiled, dem = compare_decoder("repetition", True, 3, q, "dep", 0.05)
    sampled, _ = dem.sample(24, seed=8)
    detections = np.asarray(sampled, dtype=np.int64)
    if q == 2:
        def call(decoder):
            return decoder.decode_shots_with_lines(detections)[0].tobytes()
    else:
        def call(decoder):
            return decoder.decode_shots(detections).tobytes()
    expected = call(compiled)
    decoders = [MatchingDecoder(matching_passes=PASSES).compile_decoder_for_dem(dem) for _ in range(400)]
    barrier = threading.Barrier(4)
    results, errors = [], []

    def run():
        for fresh in decoders:
            barrier.wait()
            try:
                results.append(call(fresh))
            except Exception as e:      # noqa: BLE001 - reported by the assert below
                errors.append(e)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors[:3]
    assert len(results) == 4 * len(decoders) and all(r == expected for r in results)


# -- the graph from a check matrix -----------------------------------------------------------------

def assert_same_graph(a, b) -> None:
    assert a.edges() == b.edges()
    assert (a.num_detectors, a.num_nodes, a.num_fault_ids) == (b.num_detectors, b.num_nodes, b.num_fault_ids)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("source", ["hand_built", "repetition", "rotated", "unrotated"])
def test_check_matrix_graph_is_the_edge_by_edge_graph(source, q):
    """
    The same edges in the same order, with the same fault ids, on the same nodes, so the same
    matchings: the hand-built graphs write half of their inner edges with the larger node first.
    """
    if source == "hand_built":
        compiled = hand_built("surface", q, seed=5)
        dem = None
    else:
        compiled, dem = circuit_decoder("repetition" if source == "repetition" else "surface",
                                        source != "unrotated", 11 if source == "repetition" else 5, q)
    assert len(compiled.edge_u) >= _CHECK_MATRIX_MIN_EDGES
    m = len(compiled.edge_u)
    with_ids = np.nonzero(np.asarray(compiled.edge_obs, dtype=np.int64).reshape(m, -1) % 2)
    for fault_ids in (None, with_ids):
        fast = _graph_from_check_matrix(compiled, fault_ids)
        slow = _graph_edge_by_edge(compiled, fault_ids)
        assert_same_graph(fast, slow)
    # The decoder's own graph is built from the check matrix.
    own = _graph_edge_by_edge(compiled, with_ids if compiled._batch else None)
    if compiled._batch:
        own.ensure_num_fault_ids(65)
    assert_same_graph(compiled._matching, own)
    detections = (hand_built_faults(compiled, 300, seed=1) if dem is None
                  else np.asarray(dem.sample(300, seed=1)[0]))
    fired = (detections[:, :compiled._num_nodes] % q != 0) & compiled._matchable
    for row in fired.astype(np.uint8)[fired.any(axis=1)]:
        try:
            expected = slow.decode_to_edges_array(row)
        except ValueError:
            with pytest.raises(ValueError):
                fast.decode_to_edges_array(row)
            continue
        np.testing.assert_array_equal(fast.decode_to_edges_array(row), expected)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("source", ["hand_built", "repetition", "rotated"])
def test_numba_columns_give_the_check_matrix_graph(source, q):
    """`_graph_from_columns` makes the matrices of `_graph_from_check_matrix`: the same graph."""
    import numba
    if numba.config.DISABLE_JIT:
        pytest.skip("numba JIT is disabled")
    if source == "hand_built":
        compiled = hand_built("surface", q, seed=5)
    else:
        compiled, _ = circuit_decoder("repetition" if source == "repetition" else "surface", True,
                                      3 if source == "repetition" else 5, q)
    m = len(compiled.edge_u)
    with_ids = np.nonzero(np.asarray(compiled.edge_obs, dtype=np.int64).reshape(m, -1) % 2)
    for faulted, fault_ids in ((False, None), (True, with_ids)):
        fast = _graph_from_columns(compiled, faulted)
        if fast is None:
            # Only a hand-built decoder may hold other dtypes; the compiled ones never do.
            assert source == "hand_built"
            continue
        assert_same_graph(fast, _graph_edge_by_edge(compiled, fault_ids))
        assert_same_graph(fast, _graph_from_check_matrix(compiled, fault_ids))


def _derived(compiled) -> tuple:
    m = compiled._matching
    return (compiled._batch, compiled._num_nodes, compiled._matchable.tobytes(), m.edges(), m.num_detectors,
            m.num_nodes, m.num_fault_ids)


@pytest.mark.parametrize("noise", ["dep", "dep1", "biased"])
@pytest.mark.parametrize("q", [2, 3, 5])
def test_native_build_gives_the_python_build(q, noise, monkeypatch):
    """
    `_build`'s state (batch flag, graph, matchable detectors) three ways: from the columns
    `compile_decoder_for_dem` gets with its native edges, from `graph_columns` on the decoder's
    arrays, and without the native module; for the default and `fast` settings, on circuits and
    on hand-built graphs (which mix dtypes and write inner edges either way round).
    """
    if getattr(_decoders._sdim_native(), "graph_columns", None) is None:
        pytest.skip("sdim._native is not available")
    built = [compare_decoder(family, rotated, L, q, noise, 0.02)[1]
             for family, rotated, L in (("repetition", True, 3), ("repetition", True, 11), ("surface", True, 3),
                                        ("surface", True, 5), ("surface", False, 3))]
    for dem in built:
        for fast in (False, True):
            fused = MatchingDecoder(matching_passes=PASSES, fast=fast).compile_decoder_for_dem(dem)
            arrays = {k: getattr(fused, k) for k in ("dimension", "num_detectors", "num_observables", "edge_u",
                                                     "edge_cu", "edge_v", "edge_cv", "edge_obs", "edge_weight")}
            again = CompiledMatchingDecoder(**arrays, fast=fast)
            with monkeypatch.context() as patch:
                patch.setattr(_decoders, "_sdim_native", lambda: None)
                python = CompiledMatchingDecoder(**arrays, fast=fast)
            assert _derived(fused) == _derived(again) == _derived(python)
    for seed in range(3):
        compiled = hand_built("surface", q, seed=seed)
        arrays = {k: getattr(compiled, k) for k in ("dimension", "num_detectors", "num_observables", "edge_u",
                                                    "edge_cu", "edge_v", "edge_cv", "edge_obs", "edge_weight")}
        with monkeypatch.context() as patch:
            patch.setattr(_decoders, "_sdim_native", lambda: None)
            python = CompiledMatchingDecoder(**arrays)
        assert _derived(CompiledMatchingDecoder(**arrays)) == _derived(python)


def test_numba_columns_refuse_what_the_check_matrix_refuses():
    compiled = hand_built("surface", 2, seed=5)
    edges = dict(dimension=2, num_detectors=compiled.num_detectors, num_observables=compiled.num_observables,
                 edge_u=np.asarray(compiled.edge_u, dtype=np.int64), edge_cu=compiled.edge_cu,
                 edge_v=np.asarray(compiled.edge_v, dtype=np.int64), edge_cv=compiled.edge_cv,
                 edge_obs=np.asarray(compiled.edge_obs, dtype=np.int64),
                 edge_weight=np.asarray(compiled.edge_weight, dtype=np.float64))
    heavy = edges["edge_weight"].copy()
    heavy[3] = 2.0 ** 25
    loop = edges["edge_v"].copy()
    loop[0] = edges["edge_u"][0]
    negative = edges["edge_u"].copy()
    negative[1] = -1
    for change in ({"edge_weight": heavy}, {"edge_v": loop}, {"edge_weight": heavy * np.nan},
                   {"edge_u": negative}, {"edge_u": edges["edge_u"].astype(np.int32)}):
        odd = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
        odd.__dict__.update({**edges, **change})
        assert _graph_from_columns(odd, True) is None
        assert _graph_from_columns(odd, False) is None
        assert odd._build_native() is False


def test_batch_edges_kernel_agrees_with_numpy():
    """The numba test of `_batch_applies` against its numpy one, on edge cases of the weights."""
    rng = np.random.default_rng(3)
    for weights in ([1.0, 2.0, 3.0], [0.5, 2.0], [1e-9, 2.0], [1.0, 0.0], [-1.0, 2.0], [1.0, np.inf],
                    [1.0, np.nan], [2.0 ** 24, 1.0], [7.0, 7.0], [1.5, 2.0 ** 24 - 1], [3.0, 2.0 ** -30]):
        w = np.asarray(weights, dtype=np.float64)
        m = w.shape[0]
        for cu, cv, v in (([1] * m, [1] * m, [1] * m), ([1] * m, [2] * m, [1] * m),
                          ([1] * m, [2] * m, [-1] * m), ([3] * m, [5] * m, [1] * m), ([2] * m, [1] * m, [-1] * m)):
            arrays = dict(dimension=2, num_observables=1, edge_u=np.zeros(m, dtype=np.int64),
                          edge_cu=np.asarray(cu, dtype=np.int64), edge_v=np.asarray(v, dtype=np.int64),
                          edge_cv=np.asarray(cv, dtype=np.int64), edge_weight=w)
            fast = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
            fast.__dict__.update(arrays)
            slow = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
            slow.__dict__.update({**arrays, "edge_weight": list(weights)})     # not an ndarray: numpy
            assert _batch_applies(fast) == _batch_applies(slow), (weights, cu, cv, v)
    w = rng.random(50) * 10
    arrays = dict(dimension=2, num_observables=1, edge_u=np.zeros(50, dtype=np.int64),
                  edge_cu=np.ones(50, dtype=np.int64), edge_v=np.ones(50, dtype=np.int64),
                  edge_cv=np.ones(50, dtype=np.int64), edge_weight=w)
    fast = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
    fast.__dict__.update(arrays)
    slow = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
    slow.__dict__.update({**arrays, "edge_weight": w.tolist()})
    assert _batch_applies(fast) == _batch_applies(slow)


def test_check_matrix_graph_is_refused_where_it_would_differ():
    compiled = hand_built("surface", 2, seed=5)
    edges = dict(dimension=2, num_detectors=compiled.num_detectors, num_observables=2, edge_u=compiled.edge_u,
                 edge_cu=compiled.edge_cu, edge_v=compiled.edge_v, edge_cv=compiled.edge_cv,
                 edge_obs=compiled.edge_obs, edge_weight=compiled.edge_weight)
    assert _graph_from_check_matrix(compiled, None) is not None
    heavy = compiled.edge_weight.copy()
    heavy[3] = 2.0 ** 25                      # add_edge warns and leaves this edge out
    loop = compiled.edge_v.copy()
    loop[0] = compiled.edge_u[0]
    empty = np.zeros(0, dtype=np.int64)
    for change in ({"edge_weight": heavy}, {"edge_v": loop}, {"edge_weight": heavy * np.nan},
                   {"edge_u": empty, "edge_v": empty, "edge_cu": empty, "edge_cv": empty,
                    "edge_obs": np.zeros((0, 2), dtype=np.int64), "edge_weight": empty.astype(float)}):
        odd = CompiledMatchingDecoder.__new__(CompiledMatchingDecoder)
        odd.__dict__.update({**edges, **change})
        assert _graph_from_check_matrix(odd, None) is None
    with pytest.warns(UserWarning):
        heavy_decoder = CompiledMatchingDecoder(**{**edges, "edge_weight": heavy})
    assert len(heavy_decoder._matching.edges()) == len(compiled.edge_u) - 1


@pytest.mark.filterwarnings("ignore:Weight .* exceeds maximum edge weight")
def test_an_edge_pymatching_leaves_out_is_left_out_of_the_certified_tables_too():
    # PyMatching warns about an edge heavier than 2**24 - 1 and leaves it out of its graph: a shot
    # whose only matching uses it gets the prediction of the lift, not one through that edge.
    decoder = _decoders.CompiledMatchingDecoder(
        dimension=2, num_detectors=3, num_observables=1, edge_u=np.array([0, 1, 2], np.int64),
        edge_cu=np.ones(3, np.int64), edge_v=np.array([-1, 0, -1], np.int64), edge_cv=np.ones(3, np.int64),
        edge_obs=np.array([0, 1, 0], np.int64), edge_weight=np.array([1.0, 2.0 ** 25, 1.0]))
    det = np.zeros((4, 3), np.uint8)
    det[:, 1] = 1
    lifted = decoder.decode_shots(det.astype(np.float64))
    assert decoder.decode_shots(det).tolist() == lifted.tolist() == [[0]] * 4
