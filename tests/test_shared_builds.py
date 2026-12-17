"""
The builds kept between calls on equal inputs: the last `_compile` of DetectorErrorModel.from_circuit
on a circuit held as a store (`sdim.dem._shared_compile`), the last packed plan of a small model's
sampler (`sdim.dem._shared_sample_plan`) and the gate names of add_gate (`sdim.gatedata._gate_name`).
Each must give what a build from scratch gives, bit for bit, after any change to the circuit or the
model between calls, at q = 2, 3, 5, 7, 65537 and 2147483629.
"""
import contextlib
import random

import numpy as np
import pytest

import sdim.circuit as circuit_module
import sdim.dem as dem_module
from sdim.dem import DetectorErrorModel

from .test_native_dem_build import _key, _noisy_memory

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]


@contextlib.contextmanager
def _unshared():
    dem_module._SHARE_COMPILES = False
    saved = dem_module._SHARED_PLAN_MAX_BYTES
    dem_module._SHARED_PLAN_MAX_BYTES = -1
    try:
        yield
    finally:
        dem_module._SHARE_COMPILES = True
        dem_module._SHARED_PLAN_MAX_BYTES = saved


def _outcome(circuit, merge=True):
    try:
        return _key(DetectorErrorModel.from_circuit(circuit, merge=merge))
    except Exception as error:  # noqa: BLE001 - the error itself is compared
        return type(error), str(error)


def _check(circuit, merge=True):
    got = _outcome(circuit, merge)
    with _unshared():
        assert got == _outcome(circuit, merge)
    return got


def _noise_params(circuit):
    """The params dicts of the noise gates, as the circuit holds them (changing one changes the circuit)."""
    ops = circuit_module.operations_of(circuit)
    if type(ops) is circuit_module._OperationStore:
        return [block[4] for block in ops.blocks if block[2] in (17, 18)]
    return [op.params for op in ops if op.gate_id in (17, 18)]


@pytest.mark.parametrize("d", DIMENSIONS)
def test_repeated_from_circuit_with_changes_between_calls(d):
    for seed, kinds in enumerate([("d", "f", "p", "n2"), ("f", "table", "n2"), ("p", "class", "d"),
                                  ("dist", "f", "n2")]):
        c = _noisy_memory(d, seed, kinds)
        first = _check(c)
        assert _check(c) == first
        assert _check(c, merge=False) == _check(c, merge=False)
        # A model is the caller's: changing it leaves the next one as it was.
        model = DetectorErrorModel.from_circuit(c)
        model.mechanisms.clear()
        model.detector_labels.append("x")
        assert _check(c) == first
        # A params dict changed in place.
        params = next((p for p in _noise_params(c) if "prob" in p and "prob_dist" not in p), None)
        if params is not None:
            params["prob"] = 0.125
            _check(c)
        # More gates.
        c.add_gate("N1", 0, noise_channel="f", prob=0.03)
        c.add_gate("M", 0)
        c.add_gate("DETECTOR", expr="rec[-1]")
        _check(c)
        # An invalid change raises the error of a build from scratch, every time.
        c.add_gate("N1", 1, noise_channel="f", prob=0.03)
        _noise_params(c)[-1]["prob"] = 2.0
        assert _check(c)[0] is ValueError
        assert _check(c)[0] is ValueError
        _noise_params(c)[-1]["prob"] = 0.0
        _check(c)
        # The instructions made: the store is gone, so is what was kept of it.
        c.operations
        _check(c)


def test_two_circuits_in_turn_and_random_states():
    a, b = _noisy_memory(3, 1, ("d", "n2")), _noisy_memory(3, 2, ("p", "f"))
    random.seed(4)
    np.random.seed(4)
    for _ in range(3):
        before = random.getstate(), np.random.get_state()[1].tobytes()
        _check(a)
        _check(b)
        assert (random.getstate(), np.random.get_state()[1].tobytes()) == before


def _sampled(model, shots, seed):
    """The bytes of a seeded sampler's detectors and observables, then of the fired lists of its next call."""
    sampler = model.compile_sampler(seed, dtype="auto")
    plain = [np.asarray(x).tobytes() for x in sampler.sample(shots)]
    fired = sampler.sample(shots, return_fired=True)[2]
    assert isinstance(fired, dem_module.FiredMechanisms)
    return plain, [np.asarray(x).tobytes() for x in fired], int(len(fired.mechanism_index))


@pytest.mark.parametrize("d", DIMENSIONS)
def test_compiled_samplers_of_equal_and_changed_models(d):
    c = _noisy_memory(d, 3, ("d", "f", "p", "n2"))
    model = DetectorErrorModel.from_circuit(c)
    if not model.mechanisms:
        pytest.skip("no mechanisms")
    for _ in range(2):
        got = _sampled(model, 300, 7)
        with _unshared():
            want = _sampled(model, 300, 7)
        assert got == want
        # The fired lists are compared only if some mechanism fired.
        assert got[2] > 0
    # A probability changed in place, and a generator: a different plan.
    model.mechanisms[0].probability = 0.375
    model.mechanisms[-1].generators[0] = {0: 1}
    got = _sampled(model, 300, 7)
    with _unshared():
        assert got == _sampled(model, 300, 7)
    assert got[2] > 0
    # The sampler of another model in between, then this one again.
    other = DetectorErrorModel.from_circuit(_noisy_memory(d, 4, ("f",)))
    if other.mechanisms:
        _sampled(other, 10, 1)
    assert _sampled(model, 300, 7) == got
