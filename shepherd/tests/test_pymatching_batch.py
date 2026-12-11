"""
Batch decoding in the "pymatching" decoder.

`decode_shots` decodes each distinct set of detection events once and reuses its matched edges for
every shot that has it, and it hands PyMatching's compiled graph the events directly. The oracle is
`reference_decode` from test_pymatching_lift, which decodes one shot at a time through the public
`decode_to_edges_array` and lifts in Python. The predictions must be equal bit for bit at every q
and for every number of shots.

The opt-in setting decode_batch=True decodes a block of shots at q = 2 in one
`pymatching.Matching.decode_batch` call. It may break ties between matchings of equal weight
differently, so its oracle is weaker: wherever its prediction differs from the default path, both
matchings must have the same weight.
"""

from __future__ import annotations

import pickle

import numpy as np
import pymatching
import pytest

from sdim.dem import DetectorErrorModel

from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    MatchingDecoder, _distinct_events, _edges_call, _event_hashes, _first_equal)

from test_collect import repetition_circuit
from test_pymatching_lift import (PASSES, decoder_for, hand_built, hand_built_faults, injected_faults,
                                  reference_decode)

SHOT_COUNTS = (0, 1, 2, 7, 333, 2001)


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


@pytest.mark.parametrize("q", [65537, 1000003, 2147483629])
def test_every_shot_count_matches_the_reference_at_large_q(q):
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


# -- decode_batch=True -----------------------------------------------------------------------------

def _graph_weight(compiled, edges: np.ndarray) -> float:
    weight = {}
    for u, v, w in zip(compiled.edge_u.tolist(), compiled.edge_v.tolist(), compiled.edge_weight.tolist()):
        weight[compiled._key(u, v)] = w
    return sum(weight[compiled._key(int(a), int(b))] for a, b in edges)


@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_decode_batch_differs_only_on_ties(code):
    compiled = hand_built(code, 2, seed=7 + (code == "surface"))   # integer weights: many ties
    batch = pickle.loads(pickle.dumps(compiled))
    batch.decode_batch = True
    detections = hand_built_faults(compiled, 4000, seed=11)
    default = compiled.decode_shots(detections)
    got = batch.decode_shots(detections)
    assert got.shape == default.shape and got.dtype == np.int64

    # Every shot decodes alone as it does in the block, whatever the other shots are.
    for n in SHOT_COUNTS[:5]:
        np.testing.assert_array_equal(batch.decode_shots(detections[:n]), got[:n])
    np.testing.assert_array_equal(np.concatenate([batch.decode_shots(detections[i:i + 1])
                                                  for i in range(300)]), got[:300])

    differ = np.flatnonzero(np.any(got != default, axis=1))
    assert len(differ) < len(detections) // 10
    matching = batch._batch_matching
    for i in differ:
        fired = ((detections[i, :compiled._num_nodes] % 2 != 0) & compiled._matchable).astype(np.uint8)
        _, weight = matching.decode_batch(fired[None, :], return_weights=True)
        edges = compiled._matching.decode_to_edges_array(fired)
        assert weight[0] == pytest.approx(_graph_weight(compiled, edges), abs=1e-6)


def test_decode_batch_falls_back_to_one_shot_at_a_time():
    compiled, dem = decoder_for("surface", 2)
    batch = pickle.loads(pickle.dumps(compiled))
    batch.decode_batch = True
    detections = injected_faults(dem, 3000, seed=2)    # one shot in 20 cannot be matched
    fired = ((detections[:, :compiled._num_nodes] != 0) & compiled._matchable).astype(np.uint8)
    with pytest.raises(ValueError):
        pymatching.Matching.decode_batch(compiled._matching, fired)
    got = batch.decode_shots(detections)
    alone = np.concatenate([batch.decode_shots(detections[i:i + 1]) for i in range(len(detections))])
    np.testing.assert_array_equal(got, alone)


def test_decode_batch_on_a_sampled_repetition_code_matches_the_default():
    circuit = repetition_circuit(d=2, p=0.03, rounds=5)
    dem = DetectorErrorModel.from_circuit(circuit)
    default = MatchingDecoder().compile_decoder_for_dem(dem)
    batch = MatchingDecoder(decode_batch=True).compile_decoder_for_dem(dem)
    assert batch.decode_batch and not default.decode_batch
    detections, _ = dem.sample(20000, seed=4)
    np.testing.assert_array_equal(batch.decode_shots(detections), default.decode_shots(detections))
    with pytest.raises(ValueError, match="decode_batch"):
        batch.decode_shots_with_lines(detections[:5])


@pytest.mark.parametrize("q", [3, 65537])
def test_decode_batch_has_no_effect_above_two(q):
    circuit = repetition_circuit(d=q, p=0.03, rounds=3)
    dem = DetectorErrorModel.from_circuit(circuit)
    default = MatchingDecoder().compile_decoder_for_dem(dem)
    batch_decoder = MatchingDecoder(decode_batch=True)
    batch = batch_decoder.compile_decoder_for_dem(dem)
    assert not batch.decode_batch
    detections, _ = dem.sample(3000, seed=q % 1000)
    np.testing.assert_array_equal(batch.decode_shots(detections), default.decode_shots(detections))
    assert batch_decoder.resolved_params(dem) == MatchingDecoder().resolved_params(dem)


def test_decode_batch_is_a_setting_only_when_on():
    default = MatchingDecoder()
    assert "decode_batch" not in default.params
    assert MatchingDecoder(decode_batch=False).fingerprint() == default.fingerprint()
    on = MatchingDecoder(decode_batch=True)
    assert on.params["decode_batch"] is True and on.fingerprint() != default.fingerprint()
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=2, p=0.03, rounds=3))
    assert on.resolved_params(dem)["decode_batch"] is True
    with pytest.raises(ValueError, match="decode_batch"):
        MatchingDecoder(decode_batch=1)
    compiled = on.compile_decoder_for_dem(dem)
    again = pickle.loads(pickle.dumps(compiled))
    assert again.decode_batch and "_batch_matching" not in again.__dict__
