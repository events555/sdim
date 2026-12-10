"""Tests of the "pymatching_keppens" decoder (Keppens et al.'s eigenvalue-node MWPM)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd.collect import collect
from shepherd.decoder import Decoder
from shepherd.decoders.pymatching_keppens import KeppensMatchingDecoder
from shepherd.task import Task

from test_collect import repetition_circuit


def compiled_for(d=3, p=0.01, rounds=2, **settings):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=d, p=p, rounds=rounds))
    return KeppensMatchingDecoder(**settings).compile_decoder_for_dem(dem), dem


def test_registered_under_pymatching_keppens():
    assert Decoder.lookup("pymatching_keppens") is KeppensMatchingDecoder
    with pytest.raises(ValueError, match="hyperedges"):
        KeppensMatchingDecoder(hyperedges="ignore")


@pytest.mark.parametrize("d", [3, 5])
def test_graph_has_d_minus_1_nodes_per_detector(d):
    compiled, dem = compiled_for(d=d)
    nodes = set(compiled.edge_a.tolist()) | set(compiled.edge_b[compiled.edge_b >= 0].tolist())
    assert nodes == set(range(dem.num_detectors * (d - 1)))


def test_fired_nodes():
    compiled, dem = compiled_for(d=5)
    det = np.zeros((1, dem.num_detectors), dtype=np.int64)
    det[0, 0], det[0, 3] = 2, 4
    nodes = compiled.fired_nodes(det)[0]
    assert np.flatnonzero(nodes).tolist() == [0 * 4 + 1, 3 * 4 + 3]


@pytest.mark.parametrize("d", [3, 5, 7])
def test_every_edge_is_decoded_to_its_observable_shift(d):
    compiled, dem = compiled_for(d=d)
    for a, b, obs in zip(compiled.edge_a, compiled.edge_b, compiled.edge_obs):
        det = np.zeros((1, dem.num_detectors), dtype=np.int64)
        for n in (a, b):
            if n >= 0:
                det[0, n // (d - 1)] = n % (d - 1) + 1
        np.testing.assert_array_equal(compiled.decode_shots(det)[0], obs)


def test_values_steer_the_matching():
    """D3=2, D5=2 (d = 3) has no (3,2)-(5,2) edge, so both go to the boundary: L0 = 1 + 1 = 2."""
    compiled, dem = compiled_for(d=3, rounds=3)
    det = np.zeros((1, dem.num_detectors), dtype=np.int64)
    det[0, [3, 5]] = 2
    assert compiled.decode_shots(det)[0, 0] == 2


def test_unmatchable_shots_predict_zero_without_failing_the_batch():
    # Two detectors joined by one edge and no boundary: a single event has no perfect matching.
    dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.01, [{0: 1, 1: 2, 2: 1}])])
    compiled = KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    det = np.array([[1, 0], [1, 2], [0, 0]], dtype=np.int64)
    assert compiled.decode_shots(det)[:, 0].tolist() == [0, 1, 0]


def test_compiled_decoder_survives_pickling():
    compiled, dem = compiled_for(d=5)
    det, _ = dem.sample(500, seed=3)
    again = pickle.loads(pickle.dumps(compiled))
    np.testing.assert_array_equal(again.decode_shots(det), compiled.decode_shots(det))


@pytest.mark.parametrize("d", [3, 5])
def test_keppens_beats_no_decoding(d):
    circuit = repetition_circuit(d=d, p=0.02, rounds=3)
    tasks = [Task(circuit, name, json_metadata={}) for name in ("none", "pymatching_keppens")]
    none, keppens = collect(tasks=tasks, num_workers=0, max_shots=20_000)
    # Measured: about 2.4x fewer errors at d = 5 (the binarized decoder gets 4-5x here; chains
    # through intermediate detectors are what eigenvalue-node matching cannot model).
    assert keppens.errors < 0.6 * none.errors, (none.errors, keppens.errors)


def test_runs_in_worker_processes():
    task = Task(repetition_circuit(p=0.02), "pymatching_keppens", json_metadata={})
    (stats,) = collect(tasks=[task], num_workers=2, max_shots=4_000, start_batch_shots=500)
    assert stats.shots == 4_000


# -- the prediction kernel against the former matrix product ----------------------------------------

def former_decode_shots(compiled, detections):
    """The former decode_shots, which ended with an int64 matrix product."""
    shots = detections.shape[0]
    syndromes = compiled.fired_nodes(detections)
    try:
        chosen = compiled._matching.decode_batch(syndromes)
    except ValueError:
        chosen = np.zeros((shots, len(compiled.edge_a)), dtype=np.uint8)
        for s in range(shots):
            if syndromes[s].any():
                try:
                    chosen[s] = compiled._matching.decode(syndromes[s])
                except ValueError:
                    pass
    return (chosen.astype(np.int64) @ compiled.edge_obs) % compiled.dimension


@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("fallback", [False, True])
def test_predictions_equal_the_former_matrix_product(d, fallback):
    from test_pymatching_lift import with_unbounded_component

    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=d, p=0.05, rounds=3))
    if fallback:
        # Three detectors without a boundary edge: shots with odd parity there make decode_batch
        # raise, and the whole batch is decoded one shot at a time.
        dem = with_unbounded_component(dem)
    compiled = KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    det, _ = dem.sample(20_000, seed=d)
    if fallback:
        det[0, -3:] = [1, 0, 0]
        with pytest.raises(ValueError):
            compiled._matching.decode_batch(compiled.fired_nodes(det))
    np.testing.assert_array_equal(compiled.decode_shots(det), former_decode_shots(compiled, det))


def test_observable_shifts_wrap_like_the_int64_matrix_product():
    from shepherd.decoders.pymatching_keppens import _observable_shifts

    rng = np.random.default_rng(5)
    chosen = (rng.random((200, 300)) < 0.1).astype(np.uint8)
    edge_obs = rng.integers(-2**62, 2**62, size=(300, 3))
    for d in (2, 3, 7, 2**31 - 1):
        np.testing.assert_array_equal(_observable_shifts(chosen, edge_obs, d),
                                      (chosen.astype(np.int64) @ edge_obs) % d)


# -- the node cap ----------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [65537, 2147483629])
def test_large_dimensions_are_refused_before_splitting_into_lines(d):
    import time

    # One rank-4 mechanism: to_lines() would need about d**3 lines (MemoryError at 65537), so the
    # refusal has to come before it.
    nd = 64
    mechs = [ErrorMechanism(0.01, [{0: 1}, {1: 1}, {2: 1}, {3: 1}])]
    mechs += [ErrorMechanism(0.01, [{t: 1, t + 1: 1}]) for t in range(nd - 1)]
    dem = DetectorErrorModel(d, nd, 1, mechs)
    t = time.perf_counter()
    with pytest.raises(ValueError, match=r"above its cap .*'pymatching' or 'union_find'"):
        KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    assert time.perf_counter() - t < 1.0


@pytest.mark.parametrize("d", [65537, 2147483629])
def test_many_line_powers_are_refused_under_the_node_cap(d):
    import time

    # 8 * (d - 1) nodes is under the node cap at 65537, but the rank-2 mechanism splits into d + 1
    # lines of d - 1 powers each: about 4.3e9 (line, power) pairs at 65537.
    nd = 8
    mechs = [ErrorMechanism(0.01, [{0: 1, nd: 1}, {1: 1}])]
    mechs += [ErrorMechanism(0.01, [{t: 1, t + 1: 1}]) for t in range(nd - 1)]
    dem = DetectorErrorModel(d, nd, 1, mechs)
    t = time.perf_counter()
    with pytest.raises(ValueError, match=r"(above|more than) its cap .*'pymatching' or 'union_find'"):
        KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    assert time.perf_counter() - t < 0.5


def test_the_cap_admits_exactly_max_edges(monkeypatch):
    import shepherd.decoders.pymatching_keppens as keppens

    compiled, dem = compiled_for(d=5)
    pairs = sum(5 ** m.rank - 1 for m in dem.mechanisms)
    monkeypatch.setattr(keppens, "MAX_EDGES", pairs)
    KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    monkeypatch.setattr(keppens, "MAX_EDGES", pairs - 1)
    with pytest.raises(ValueError, match="more than its cap of"):
        KeppensMatchingDecoder().compile_decoder_for_dem(dem)


def test_the_cap_admits_exactly_max_nodes(monkeypatch):
    import shepherd.decoders.pymatching_keppens as keppens

    compiled, dem = compiled_for(d=5)
    nodes = dem.num_detectors * 4
    monkeypatch.setattr(keppens, "MAX_NODES", nodes)
    KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    monkeypatch.setattr(keppens, "MAX_NODES", nodes - 1)
    with pytest.raises(ValueError, match=f"{dem.num_detectors} \\* \\(5 - 1\\) = {nodes}"):
        KeppensMatchingDecoder().compile_decoder_for_dem(dem)


def test_blocks_give_the_same_predictions_as_one_batch(monkeypatch):
    import shepherd.decoders.pymatching_keppens as keppens
    from test_pymatching_lift import with_unbounded_component

    dem = with_unbounded_component(DetectorErrorModel.from_circuit(repetition_circuit(d=5, p=0.05)))
    compiled = KeppensMatchingDecoder().compile_decoder_for_dem(dem)
    det, _ = dem.sample(5_000, seed=11)
    whole = former_decode_shots(compiled, det)
    monkeypatch.setattr(keppens, "_BLOCK_ENTRIES", 7 * len(compiled.edge_a))   # blocks of 7 shots
    np.testing.assert_array_equal(compiled.decode_shots(det), whole)


def test_detections_of_the_wrong_shape_are_refused():
    compiled, dem = compiled_for(d=3)
    nd = dem.num_detectors
    for shape in [(5, nd - 1), (5, nd + 1), (5,)]:
        with pytest.raises(ValueError, match=f"shape \\(shots, {nd}\\)"):
            compiled.decode_shots(np.zeros(shape, dtype=np.int64))
