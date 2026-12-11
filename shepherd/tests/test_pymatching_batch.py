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

import numpy as np
import pytest

pytest.importorskip("pymatching")

from shepherd.decoders.pymatching_binarized_qudit_syndromes import (
    _distinct_events, _edges_call, _event_hashes, _fired_mod2, _fired_rows, _first_equal, _residuals)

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
