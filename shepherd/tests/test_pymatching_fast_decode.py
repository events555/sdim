"""
Tests of the "pymatching" decoder's `fast` setting on circuits and at large q.

test_pymatching_lift.py checks the setting on hand-built graphs: against every correction of small
grids, and against the shortest paths of tie-heavy graphs. These tests add circuits, where the
edge weights come from a noise model, and the dimensions q = 5, 1000003 and 2147483629.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

pytest.importorskip("pymatching")

from sdim.dem import DetectorErrorModel

from shepherd.benchmarking.ler import LogicalErrorRate
from shepherd.codes.css import surface_code
from shepherd.collect import collect
from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
from shepherd.noise_model import NoiseModel
from shepherd.task import Task

from test_collect import repetition_circuit
from test_pymatching_lift import hand_built, hand_built_faults


def surface_dem(q: int, seed: int | None = None) -> DetectorErrorModel:
    """
    The distance-4 surface code memory with circuit-level noise at q, p = 0.03, 3 rounds. At an
    even distance, d / 2 faults across the code and the d / 2 faults that complete them to a
    logical have equal weight, so ties change predictions (about 50 in 40,000 shots at q = 2).
    At the odd distances 3 and 5, 40,000 shots of this model have no prediction that changes.
    With `seed`, every mechanism gets its own random probability, so that edge weights differ
    and the least-weight correction is unique in practice.
    """
    noise = NoiseModel.circuit_level(q, 0.03, two_qudit="N2")
    dem = DetectorErrorModel.from_circuit(noise.apply(LogicalErrorRate(q, rounds=3).build(surface_code(4, q))))
    if seed is not None:
        rng = np.random.default_rng(seed)
        for mech in dem.mechanisms:
            mech.probability = float(rng.uniform(0.006, 0.06))
    return dem


def both(dem: DetectorErrorModel) -> tuple:
    """The default and the fast decoder compiled for `dem`."""
    return (MatchingDecoder().compile_decoder_for_dem(dem),
            MatchingDecoder(fast=True).compile_decoder_for_dem(dem))


def matching_weights(compiled, fired: np.ndarray) -> np.ndarray:
    """The total weight of the correction PyMatching's decode_batch picks for each shot."""
    return compiled._matching.decode_batch(fired, return_weights=True)[1]


@pytest.mark.parametrize("seed", [5, 6])
def test_distinct_mechanism_probabilities_give_equal_predictions_on_a_circuit(seed):
    """The circuit of the next test, with edge weights that do not tie."""
    dem = surface_dem(2, seed=seed)
    default, fast = both(dem)
    assert default._batch and fast._batch and fast._matching.num_fault_ids == 1
    detections, _ = dem.sample(40_000, seed=9)
    np.testing.assert_array_equal(fast.decode_shots(detections), default.decode_shots(detections))


def test_every_changed_prediction_on_a_circuit_is_a_tie():
    """
    With one probability per kind of fault, the settings disagree on some shots, and on each of
    them PyMatching reports the same matching weight for both.
    """
    dem = surface_dem(2)
    default, fast = both(dem)
    detections, _ = dem.sample(40_000, seed=3)
    changed = np.flatnonzero(np.any(fast.decode_shots(detections) != default.decode_shots(detections), axis=1))
    assert len(changed) > 20
    fired = np.asarray(detections[changed][:, :default._num_nodes] % 2 * default._matchable, dtype=np.uint8)
    np.testing.assert_array_equal(matching_weights(fast, fired), matching_weights(default, fired))


@pytest.mark.parametrize("q", [3, 5, 65537, 1000003, 2147483629])
def test_fast_changes_nothing_above_q_2(q):
    """At q >= 3 every pass lifts the matched edges, shot by shot, so the setting has no effect."""
    default = hand_built("repetition", q, seed=q % 1000)
    fast = hand_built("repetition", q, seed=q % 1000, fast=True)
    assert not fast._batch
    detections = hand_built_faults(default, 5_000, seed=q % 997)
    np.testing.assert_array_equal(fast.decode_shots(detections), default.decode_shots(detections))
    again = pickle.loads(pickle.dumps(fast))
    np.testing.assert_array_equal(again.decode_shots(detections), default.decode_shots(detections))


@pytest.mark.parametrize("q", [3, 5])
def test_fast_changes_nothing_above_q_2_on_a_circuit(q):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=q, p=0.03, rounds=5))
    default_decoder, fast_decoder = MatchingDecoder(), MatchingDecoder(fast=True)
    default = default_decoder.compile_decoder_for_dem(dem)
    fast = fast_decoder.compile_decoder_for_dem(dem)
    detections, _ = dem.sample(5_000, seed=q)
    np.testing.assert_array_equal(fast.decode_shots(detections), default.decode_shots(detections))
    assert fast_decoder.resolved_params(dem) == default_decoder.resolved_params(dem)


@pytest.mark.parametrize("num_observables", [0, 65])
def test_fast_setting_is_omitted_when_observable_count_prevents_fast_path(num_observables):
    dem = DetectorErrorModel(dimension=2, num_observables=num_observables)
    default = MatchingDecoder()
    fast = MatchingDecoder(fast=True)
    assert fast.resolved_params(dem) == default.resolved_params(dem)


def test_q3_fast_rows_do_not_conflict_with_default(tmp_path):
    circuit = repetition_circuit(d=3, p=0.03, rounds=5)
    path = tmp_path / "results.jsonl"
    (stats,) = collect(tasks=[Task(circuit, "pymatching")], num_workers=0, max_shots=64,
                       save_resume_filepath=path)
    (combined,) = collect(
        tasks=[Task(circuit, "pymatching")], num_workers=0, max_shots=128,
        save_resume_filepath=path, custom_decoders={"pymatching": MatchingDecoder(fast=True)})
    assert stats.shots == 64 and combined.shots == 128
    assert combined.decoder_settings == stats.decoder_settings


def test_a_fast_prediction_does_not_depend_on_the_other_shots_of_its_block():
    """
    A block with a shot that PyMatching refuses is decoded shot by shot with the same 64-bit
    masks, not by the lift, which could break the ties of the other shots another way. A float
    array decodes as the integer array.
    """
    fast = hand_built("surface", 2, seed=8, fast=True)
    detections = hand_built_faults(fast, 20_000, seed=11)
    refused = detections[:, -3:].sum(axis=1) % 2 == 1
    assert refused.sum() > 500
    together = fast.decode_shots(detections)
    np.testing.assert_array_equal(together[~refused], fast.decode_shots(detections[~refused]))
    assert not together[refused].any()
    alone = np.concatenate([fast.decode_shots(detections[s:s + 1]) for s in range(0, 2000)])
    np.testing.assert_array_equal(alone, together[:2000])
    np.testing.assert_array_equal(fast.decode_shots(detections[:2000].astype(float)), together[:2000])
