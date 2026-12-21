"""
Tests of sdim._magic_tools: scale_noise, without_noise and postselected_logical_error_rate.

The post-selected logical error rate is checked against its exact value, computed from the joint law
of the detectors and observables that the statevector oracle enumerates with every noise branch, at
q = 2, 3 and 5, with a z bound of 5 (a false alarm with probability below 1e-6 per test).
"""
import math
import warnings

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import DetectorErrorModel
from sdim._magic_tools import PostselectedLER, postselected_logical_error_rate, scale_noise, without_noise

from ._statevector import detector_law


def _noisy(d: int) -> Circuit:
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N1", 0, noise_channel="d", prob=0.002)
    c.add_gate("N1", 1, pauli_probs={"X": 0.001, "Z": 0.003})
    c.add_gate("N2", 0, 1, prob=0.004)
    c.add_gate("N2", 2, 3, pauli_probs={"X*,I": 0.002, "Z*,Z*": 0.001})
    c.add_gate("N1", 3, noise_channel="f", prob=0.001)
    c.add_gate("M", [0, 1, 2, 3])
    return c


def test_scale_noise_scales_every_probability():
    c = _noisy(3)
    shared = {"X": 0.001, "Z": 0.002}
    c.add_gate("N1", [0, 1], pauli_probs=shared)
    out = scale_noise(c, 0.01, 0.001)
    params = [op.params for op in out.operations if op.name in ("N1", "N2")]
    assert params[0] == {"noise_channel": "d", "prob": pytest.approx(0.02)}
    assert params[1]["pauli_probs"] == {(0, 1): pytest.approx(0.03), (1, 0): pytest.approx(0.01)}
    assert params[2]["prob"] == pytest.approx(0.04)
    assert sorted(params[3]["pauli_probs"].values()) == [pytest.approx(0.01), pytest.approx(0.02)]
    # Two gates that shared one table share one scaled table.
    assert params[-1]["pauli_probs"] is params[-2]["pauli_probs"]
    # The input is unchanged.
    assert [op.params for op in c.operations if op.name == "N2"][0]["prob"] == 0.004


def test_scale_noise_of_a_full_table():
    d = 2
    c = Circuit(2, d)
    dist = [0.0] * 16
    dist[1], dist[5] = 0.01, 0.02
    dist[0] = 1 - sum(dist[1:])
    c.add_gate("N2", 0, 1, prob_dist=dist)
    out = scale_noise(c, 0.5, 1.0)
    scaled = out.operations[0].params["prob_dist"]
    assert scaled[1] == pytest.approx(0.005) and scaled[5] == pytest.approx(0.01)
    assert math.fsum(scaled) == pytest.approx(1.0)


def test_scale_noise_refuses_bad_strengths():
    with pytest.raises(ValueError):
        scale_noise(_noisy(3), -1)
    with pytest.raises(ValueError):
        scale_noise(_noisy(3), 0.1, 0.0)
    with pytest.raises(ValueError):
        scale_noise(_noisy(3), 1.0, 1e-4)        # depolarizing above full mixing


def test_without_noise():
    out = without_noise(_noisy(5))
    assert [op.name for op in out.operations] == ["RESET"] * 4 + ["M"] * 4
    method = _noisy(5).without_noise()
    assert (method.dimension, method.num_qudits) == (out.dimension, out.num_qudits)
    assert [str(op) for op in method.operations] == [str(op) for op in out.operations]


def test_public_names_in_sdim_magic():
    import sdim.magic
    for name in ("PostselectedLER", "postselected_logical_error_rate", "scale_noise", "without_noise"):
        assert name in sdim.magic.__all__ and getattr(sdim.magic, name) is globals()[name]


def _verification(d: int, p: float) -> Circuit:
    """A magic state checked once, with noise on the data between its T gates."""
    # Depolarizing noise has q^2 - 1 branches: at q >= 5 flips and phases keep the oracle small.
    first, last = ("d", "d") if d == 3 else ("p", "f")
    c = Circuit(3, d)
    for gate, *qs in [("H", 0), ("CNOT", 0, 1), ("H", 2), ("T", 0), ("T", 1)]:
        c.add_gate(gate, *qs)
    c.add_gate("N1", 0, noise_channel=first, prob=p)
    c.add_gate("N1", 1, noise_channel="f", prob=p)
    for gate, *qs in [("T_INV", 0), ("T_INV", 1), ("CNOT", 2, 0), ("CNOT", 2, 1), ("M_X", 2),
                      ("T", 0), ("T", 1)]:
        c.add_gate(gate, *qs)
    c.add_gate("N1", 1, noise_channel=last, prob=p)
    for gate, *qs in [("T_INV", 0), ("T_INV", 1), ("M_X", 0), ("M_X", 1)]:
        c.add_gate(gate, *qs)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1] + rec[2]")
    return c


def _repetition(d: int, p: float) -> Circuit:
    """A three-qudit repetition check with flip noise, Clifford only."""
    c = Circuit(5, d)
    c.add_gate("N1", [0, 1, 2], noise_channel="f", prob=p)
    c.add_gate("CNOT", 0, 3)
    c.add_gate("CNOT_INV", 1, 3)
    c.add_gate("CNOT", 1, 4)
    c.add_gate("CNOT_INV", 2, 4)
    c.add_gate("M", [3, 4, 0])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")
    return c


def _exact(circuit: Circuit, n_det: int) -> tuple:
    law = detector_law(circuit)
    accepted = law[(0,) * n_det]
    ok = accepted.sum()
    flat = accepted.reshape(-1)
    return float(1 - flat[0] / ok), float(ok)


@pytest.mark.parametrize("d, build, n_det", [(3, _verification, 1), (5, _verification, 1), (2, _repetition, 2),
                                             (3, _repetition, 2)])
def test_postselected_rate_matches_the_exact_value(d, build, n_det):
    p = 0.05
    circuit = build(d, p)
    exact, acceptance = _exact(circuit, n_det)
    shots = 200_000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = postselected_logical_error_rate(circuit, p=None, shots=shots, seed=7, chunk=30_000)
    assert isinstance(r, PostselectedLER) and r.shots == shots
    assert abs(r.acceptance - acceptance) < 5 * math.sqrt(acceptance * (1 - acceptance) / shots) + 1e-12
    sigma = math.sqrt(exact * (1 - exact) / r.kept) + 1e-12
    assert abs(r.value - exact) < 5 * sigma
    # The chunk size does not change the result.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = postselected_logical_error_rate(circuit, p=None, shots=shots, seed=7, chunk=77_777)
    assert (again.kept, again.errors) == (r.kept, r.errors)


def test_rescaling_and_warnings():
    circuit = _repetition(3, 1e-3)
    with pytest.warns(UserWarning) as caught:
        r = postselected_logical_error_rate(circuit, p=0.0, shots=1000)
    messages = [str(w.message) for w in caught]
    assert any("no noise" in m for m in messages) and any("rule of three" in m for m in messages)
    assert r.errors == 0 and r.upper_bound == pytest.approx(3 / r.kept) and r.sem == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaled = postselected_logical_error_rate(circuit, p=0.05, p0=1e-3, shots=20_000, seed=1)
        direct = postselected_logical_error_rate(_repetition(3, 0.05), p=None, shots=20_000, seed=1)
    assert (scaled.kept, scaled.errors) == (direct.kept, direct.errors)


def test_refuses_a_circuit_without_observables():
    c = Circuit(1, 3)
    c.add_gate("N1", 0, noise_channel="f", prob=0.1)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    with pytest.raises(ValueError, match="no observable"):
        postselected_logical_error_rate(c, p=None, shots=10)


@pytest.mark.parametrize("d", [65537, 1000003, 2147483629])
def test_large_dimensions(d):
    # A kept shot has an error only when all three data qudits flip by the same non-zero value, which
    # has probability about p^3 / (q - 1)^2, so a short run sees none.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = postselected_logical_error_rate(_repetition(d, 0.01), p=None, shots=20_000, seed=3)
    assert r.errors == 0 and r.kept > 0
    dem = DetectorErrorModel.from_circuit(_repetition(d, 0.01))
    assert dem.dimension == d


def test_spp_circuits_and_a_zero_chunk():
    c = Circuit(1, 2)
    c.add_gate("SPP", "Z0")
    c.add_gate("N1", 0, noise_channel="f", prob=0.1)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = postselected_logical_error_rate(c, p=None, shots=1000, seed=1)
    assert r.errors == 0 and 0.8 < r.acceptance < 1
    with pytest.raises(ValueError, match="chunk"):
        postselected_logical_error_rate(c, p=None, shots=1, chunk=0)


def test_copy_is_independent():
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    d = c.copy()
    d.add_gate("CNOT", 0, 1)
    assert [op.name for op in c.operations] == ["H"] and [op.name for op in d.operations] == ["H", "CNOT"]
    assert (d.dimension, d.num_qudits) == (3, 2)



@pytest.mark.parametrize("d", [2, 3, 5])
def test_compile_sampler_p_factor(d):
    from sdim.magic import compile_sampler, model

    c = Circuit(2, d)
    c.add_gate("H", [0, 1])
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=0.01)
    c.add_gate("T_INV", 0)
    c.add_gate("CNOT", 1, 0)
    c.add_gate("N1", 1, pauli_probs={"X": 0.002, "Z": 0.001})
    c.add_gate("M_X", [1, 0])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("DETECTOR", expr="rec[1]")
    scaled = compile_sampler(c, seed=7, p_factor=3.0).sample(2000)
    by_hand = compile_sampler(scale_noise(c, 3.0, 1.0), seed=7).sample(2000)
    for a, b in zip(scaled, by_hand):
        assert np.array_equal(a, b)
    same = compile_sampler(c, seed=7, p_factor=1.0).sample(2000)
    plain = compile_sampler(c, seed=7).sample(2000)
    for a, b in zip(same, plain):
        assert np.array_equal(a, b)
    with pytest.raises(TypeError, match="p_factor"):
        compile_sampler(model(c), p_factor=2.0)
    with pytest.raises(ValueError):
        compile_sampler(c, p_factor=-1.0)


def test_compile_sampler_validates_the_first_scale_value():
    from sdim.magic import compile_sampler

    class Factor(float):
        def __float__(self):
            if getattr(self, "converted", False):
                raise AssertionError("p_factor was read twice")
            self.converted = True
            return super().__float__()

    with pytest.raises(ValueError, match="finite and not negative"):
        compile_sampler(Circuit(1, 2), p_factor=Factor(-1))
