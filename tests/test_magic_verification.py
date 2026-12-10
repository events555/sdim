"""
Post-selection in the exact magic sampler, checked on a T-state verification circuit.

The circuit prepares the magic state T|+> on qudit 0 and checks it `rounds` times. Each check
measures the stabilizer T X T^dag of the state with an ancilla: T_INV on the data, CNOT from the
ancilla, T on the data, then the ancilla is read in X and reset. Detector r compares check r with
check r - 1 (check 0 alone for r = 0), so the detectors are all zero exactly when every check
passed. At the end T_INV undoes the state and the data is read in X: the observable is zero when
the output is the ideal T|+>.

An X fault on the data between two checks sits on the magic state itself. Pushed through the
next T_INV it leaves a quadratic phase rotation, so the next check is random. These are the
rotating faults that make the circuit a non-trivial test of the sampler.

The checks:
  * the circuit is accepted at d = 3, 5 and at large primes, and a single X fault on the data
    gives a random check (a coin space that touches a detector),
  * `postselect` keeps the rows of the unfiltered call, in order, at every d, however the shots
    are split between calls, and refuses a bad mask by name,
  * at d = 3 and d = 5 the acceptance and the law of the observable after post-selection agree
    with the exact law of tests/_statevector.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdim import Circuit
from sdim import magic

from . import _statevector as sv

LARGE = [65537, 1000003, 2147483629]


def t_state_check(d: int, rounds: int, p: float, channels=("d", "d", "d", "d")) -> Circuit:
    """
    The verification circuit with N1 noise at four kinds of places.

    channels[0] after the T that prepares the state, channels[1] on the ancilla after each CNOT,
    channels[2] on the data after each check (the idle place of the magic state), channels[3]
    after the final T_INV.
    """
    c = Circuit(2, d)
    c.add_gate("H", 0)
    c.add_gate("T", 0)
    c.add_gate("N1", 0, prob=p, noise_channel=channels[0])
    for r in range(rounds):
        c.add_gate("H", 1)
        c.add_gate("T_INV", 0)
        c.add_gate("CNOT", 1, 0)
        c.add_gate("N1", 1, prob=p, noise_channel=channels[1])
        c.add_gate("T", 0)
        c.add_gate("N1", 0, prob=p, noise_channel=channels[2])
        c.add_gate("M_X", 1)
        c.add_gate("RESET", 1)
        c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]" if r else "rec[-1]")
    c.add_gate("T_INV", 0)
    c.add_gate("N1", 0, prob=p, noise_channel=channels[3])
    c.add_gate("M_X", 0)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("d", [3, 5, 7] + LARGE)
@pytest.mark.parametrize("rounds", [1, 4])
def test_circuit_is_accepted(d, rounds):
    analysis = magic.analyze(t_state_check(d, rounds, 0.01))
    assert analysis.num_detectors == rounds and analysis.num_observables == 1
    assert analysis.num_axes == 2 * rounds + 2


@pytest.mark.parametrize("d", [3, 5] + LARGE)
def test_an_x_fault_on_the_stored_state_makes_the_next_check_random(d):
    """The idle place of the magic state: an X fault there rotates the axes of the later T gates."""
    circuit = t_state_check(d, 2, 0.01)
    model = magic.model(circuit)
    num_detectors = magic.analyze(circuit).num_detectors
    random_check = False
    for m in range(model.num_mechanisms):
        rows = model.rows(m)
        for r in rows:
            if not model.tau(r):
                continue
            coefficients = [1 if s == r else 0 for s in rows]
            law = model.law([(m, coefficients)])
            if any(j < num_detectors for vector in law.basis for j in vector):
                random_check = True
    assert random_check


@pytest.mark.parametrize("d", [3, 5] + LARGE)
def test_postselect_keeps_the_rows_of_the_unfiltered_call(d):
    circuit = t_state_check(d, 3, 0.03)
    det, obs = magic.compile_sampler(circuit, seed=7).sample(3000)
    keep = ~np.any(det != 0, axis=1)
    assert 0 < keep.sum() < len(keep)
    for mask in (np.arange(3), np.ones(3, dtype=bool), [2, 0, 1]):
        kept_det, kept_obs, discarded = magic.compile_sampler(circuit, seed=7).sample(3000, postselect=mask)
        assert discarded == len(keep) - keep.sum()
        assert np.array_equal(kept_det, det[keep]) and np.array_equal(kept_obs, obs[keep])
    # One detector only.
    one = det[:, 1] == 0
    kept_det, kept_obs, discarded = magic.compile_sampler(circuit, seed=7).sample(3000, postselect=[1])
    assert discarded == len(one) - one.sum()
    assert np.array_equal(kept_det, det[one]) and np.array_equal(kept_obs, obs[one])
    # An empty mask keeps every shot.
    all_det, all_obs, discarded = magic.compile_sampler(circuit, seed=7).sample(3000, postselect=[])
    assert discarded == 0 and np.array_equal(all_det, det) and np.array_equal(all_obs, obs)


@pytest.mark.parametrize("d", [3, 2147483629])
def test_postselect_continues_the_stream_across_calls(d):
    circuit = t_state_check(d, 2, 0.03)
    det, obs = magic.compile_sampler(circuit, seed=12).sample(1500)
    keep = ~np.any(det != 0, axis=1)
    sampler = magic.compile_sampler(circuit, seed=12, dtype="auto")
    parts, discarded, start = [], 0, 0
    for shots, post in ((100, True), (300, False), (257, True), (843, True)):
        if post:
            kd, ko, n = sampler.sample(shots, postselect=[0, 1])
            discarded += n
        else:
            kd, ko = sampler.sample(shots)
            row_keep = keep[start:start + shots]
            discarded += int((~row_keep).sum())
            kd, ko = kd[row_keep], ko[row_keep]
        start += shots
        assert kd.dtype == sampler.dtype
        parts.append((kd, ko))
    assert discarded == int((~keep).sum())
    assert np.array_equal(np.concatenate([p[0] for p in parts]).astype(np.int64), det[keep])
    assert np.array_equal(np.concatenate([p[1] for p in parts]).astype(np.int64), obs[keep])


def test_model_sample_takes_postselect():
    circuit = t_state_check(5, 2, 0.03)
    expect = magic.compile_sampler(circuit, seed=3).sample(800, postselect=[0, 1])
    got = magic.model(circuit).sample(800, seed=3, postselect=[0, 1])
    exported = magic.to_dem(circuit).sample(800, seed=3, postselect=[0, 1])
    for result in (got, exported):
        assert result[2] == expect[2]
        assert np.array_equal(result[0], expect[0]) and np.array_equal(result[1], expect[1])


@pytest.mark.parametrize("mask, message", [
    (np.zeros((2, 2), dtype=bool), "one-dimensional"),
    (np.ones(2, dtype=bool), "one entry per detector"),
    ([0, 3], "is not a detector"),
    ([1, 1], "appears more than once"),
    (np.array([0.5]), "integer detector indices"),
])
def test_postselect_refuses_a_bad_mask(mask, message):
    sampler = magic.compile_sampler(t_state_check(3, 3, 0.01), seed=1)
    with pytest.raises(ValueError, match=message):
        sampler.sample(10, postselect=mask)


@pytest.mark.parametrize("d, rounds, channels", [
    (3, 1, ("d", "d", "d", "d")),
    (3, 1, ("d", "p", "d", "p")),
    # Two checks: an X fault on the stored state between them makes the second check random.
    (3, 2, ("f", "p", "f", "p")),
    (5, 1, ("d", "p", "f", "p")),
])
def test_acceptance_and_output_law_match_the_statevector(d, rounds, channels):
    """
    Every N1 place enumerated exactly by the statevector oracle, at d = 3 and d = 5.

    The acceptance is P(every detector = 0), the output error is P(observable != 0 | accepted).
    The sampler draws 10**6 attempted shots with post-selection on every detector. The acceptance,
    the output error and P(accepted, observable = v) for every v must agree with the exact law
    within 5 standard errors.
    """
    shots = 1_000_000
    circuit = t_state_check(d, rounds, 0.05, channels)
    law = sv.detector_law(circuit, max_branches=1_000_000)
    accepted_law = law[(0,) * rounds]
    acceptance = accepted_law.sum()
    output_error = 1.0 - accepted_law[0] / acceptance
    _, obs, discarded = magic.compile_sampler(circuit, seed=2024).sample(shots, postselect=range(rounds))
    kept = shots - discarded
    measured_acceptance = kept / shots
    measured_error = np.count_nonzero(obs[:, 0]) / kept
    assert abs(measured_acceptance - acceptance) < 5 * np.sqrt(acceptance * (1 - acceptance) / shots)
    assert abs(measured_error - output_error) < 5 * np.sqrt(output_error * (1 - output_error) / kept)
    counts = np.bincount(obs[:, 0].astype(np.int64), minlength=d)
    for value in range(d):
        expected = accepted_law[value]
        assert abs(counts[value] / shots - expected) < 5 * np.sqrt(expected * (1 - expected) / shots) + 1e-12
    # The noise matters: both numbers are far from their noiseless values.
    assert acceptance < 0.97 and output_error > 0.03
