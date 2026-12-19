"""
DetectorErrorModel.from_circuit with the native passes of sdim._native (dem_build.cpp: the plain
noise gates and the error mechanisms) against the Python path they replace: the same mechanisms,
bit for bit, in the same order, and the same errors, on random circuits at q = 2, 3, 5, 7,
65537 and 2147483629 with every gate, resets, measurement records, detectors, observables and every
kind of noise gate (the ones the native passes leave to Python included).
"""
import math
import random

import numpy as np
import pytest

import sdim._backend as backend
import sdim.circuit as circuit_module
from sdim import Circuit
from sdim.dem import DetectorErrorModel
from sdim._backend import _native

from .test_dem_gates import random_circuit

pytestmark = pytest.mark.skipif(_native() is None, reason="needs sdim._native")

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
ONE = ("H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


def _python(monkeypatch):
    monkeypatch.setattr(backend, "_native", lambda: None)


def _key(model):
    return (model.dimension, model.num_detectors, model.num_observables,
            [(m.probability.hex(), [list(g.items()) for g in m.generators], m.source, m.table)
             for m in model.mechanisms])


def _outcome(circuit, merge, monkeypatch, native):
    with monkeypatch.context() as m:
        if not native:
            _python(m)
        try:
            return _key(DetectorErrorModel.from_circuit(circuit, merge=merge))
        except Exception as error:  # noqa: BLE001 - the error itself is compared
            return type(error), str(error)


def _assert_same(make, monkeypatch):
    """The same from_circuit(make()) from Python, the store's arrays (twice: the second time reads what the
    first kept with them) and the instructions."""
    for merge in (True, False):
        expected = _outcome(make(), merge, monkeypatch, False)
        circuit = make()
        assert type(circuit_module.operations_of(circuit)) is circuit_module._OperationStore
        assert _outcome(circuit, merge, monkeypatch, True) == expected
        assert _outcome(circuit, merge, monkeypatch, True) == expected
        circuit.operations
        assert _outcome(circuit, merge, monkeypatch, True) == expected


def test_split_noise_rows_keep_their_original_gate_positions(monkeypatch):
    from sdim import dem

    c = Circuit(2, 3)
    c.add_gate("N1", [0, 1], pauli_probs={"X*": 0.02, "Z*": 0.02, "X*Z*": 0.01})
    c.add_gate("N2", 0, 1, prob=0.01)
    noise = list(zip(c.operations, (7, 13, 18)))
    rows = _native().noise_rows(noise, dem._N1, 2, 1 - 1 / 3, 1 - 1 / 9, 1 - 1 / 81, dem._class_rows(3))
    assert rows is not None
    _python(monkeypatch)
    assert rows == dem._noise_rows(noise, 3, 2)
    assert rows[-1] == [0, 0, 0, 1, 1, 1, 2]
    assert rows[0] == [7, 7, 7, 13, 13, 13, 18]


INVERSE = {"H": "H_INV", "H_INV": "H", "P": "P_INV", "P_INV": "P", "X": "X_INV", "X_INV": "X", "Z": "Z_INV",
           "Z_INV": "Z", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV", "CZ_INV": "CZ", "SWAP": "SWAP"}


def _noise(c, rng, d, n, kinds):
    kind = rng.choice(kinds)
    q = rng.randrange(n) - (n if rng.random() < 0.2 else 0)
    p = rng.choice([0.0, 1e-3, 0.2, 1e-300, 5e-324, 0]) if rng.random() < 0.3 else 0.01
    if kind == "n2":
        a, b = rng.sample(range(n), 2)
        c.add_gate("N2", [a, b], [b - n if rng.random() < 0.2 else b, a], prob=p)
    elif kind == "channel":
        c.add_gate("N1", [q, q], channel=rng.choice("dfp"), prob=p)
    elif kind == "table":
        c.add_gate("N1", q, pauli_probs={"X": 0.01, "Z": 0.02})
    elif kind == "class":
        c.add_gate("N1", q, pauli_probs={"X*": 0.05, "Z*": 0.1, "X*Z*": 0.02})
    elif kind == "dist" and d ** 4 < 4096:
        a, b = rng.sample(range(n), 2)
        dist = np.zeros(d ** 4)
        dist[0], dist[1], dist[d + 2 if d > 2 else d] = 0.987, 0.01, 0.003
        c.add_gate("N2", a, b, prob_dist=dist)
    else:
        c.add_gate("N1", q, noise_channel=kind if kind in "dfp" else "f", prob=p)


def _noisy_memory(d, seed, kinds):
    """
    Rounds of: RESET, H on the X-basis qudits, random Cliffords and then their inverses with noise
    from `kinds` between them, M or M_X, and a detector per record; an observable after each round.
    """
    rng = random.Random(seed)
    n = rng.randrange(3, 7)
    c = Circuit(n, d)
    x_basis = set(rng.sample(range(n), rng.randrange(n)))
    for _ in range(rng.randrange(2, 4)):
        for q in range(n):
            c.add_gate("RESET", q)
            if q in x_basis:
                c.add_gate("H", q)
        sequence = []
        for _ in range(rng.randrange(4, 12)):
            if rng.random() < 0.5:
                gate = (rng.choice(TWO), *rng.sample(range(n), 2))
            else:
                gate = (rng.choice(ONE), rng.randrange(n))
            sequence.append(gate)
            c.add_gate(*gate)
            _noise(c, rng, d, n, kinds)
        if d > 2:
            scalar = rng.choice([a for a in range(2, min(d, 64)) if math.gcd(a, d) == 1] or [1])
            q = rng.randrange(n)
            c.add_gate("MUL", q, a=scalar)
            _noise(c, rng, d, n, kinds)
            c.add_gate("MUL", q, a=pow(scalar, -1, d))
        for name, *qudits in reversed(sequence):
            c.add_gate(INVERSE[name], *qudits)
            _noise(c, rng, d, n, kinds)
        for q in range(n):
            c.add_gate("M_X" if q in x_basis else "M", q)
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-1]" if rng.random() < 0.2 else "rec[-1]")
        c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + {d - 1}*rec[-2]")
    return c


@pytest.mark.parametrize("d", DIMENSIONS)
def test_random_deterministic_circuits(d, monkeypatch):
    for seed in (11, 23, 37, 41):
        _assert_same(lambda: random_circuit(d, seed, p=0.01), monkeypatch)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("kinds", [("d", "f", "p", "n2"), ("d", "f", "p", "n2", "channel"),
                                   ("f", "table", "n2"), ("p", "class", "d"), ("dist", "f")])
def test_random_noise_kinds(d, kinds, monkeypatch):
    for seed in range(6):
        _assert_same(lambda: _noisy_memory(d, seed, kinds), monkeypatch)


def _many_equal_lines(probabilities):
    c = Circuit(3, 5)
    for q in range(3):
        c.add_gate("RESET", q)
    for p in probabilities:
        c.add_gate("N1", [0, 1, 2, 0], noise_channel="f", prob=p)
        c.add_gate("N1", [0, 1], noise_channel="d", prob=p * 0.8)
        c.add_gate("N2", 0, 2, prob=p * 0.9)
        c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1, 2])
    for k in (1, 2, 3):
        c.add_gate("DETECTOR", expr=f"rec[-{k}]")
    c.add_gate("DETECTOR", expr="2*rec[-1] + rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("count", [32, 33])
def test_small_line_table_boundary(count, monkeypatch):
    def make():
        c = Circuit(count - 1, 2)
        c.add_gate("N1", list(range(count - 1)), noise_channel="f", prob=0.01)
        c.add_gate("N1", 0, noise_channel="f", prob=0.02)
        for q in range(count - 1):
            c.add_gate("M", q)
            c.add_gate("DETECTOR", expr="rec[-1]")
        return c

    assert len(DetectorErrorModel.from_circuit(make()).mechanisms) == count - 1
    _assert_same(make, monkeypatch)


def test_merges_many_equal_lines(monkeypatch):
    # 0.8 is the fully mixing value of the "f" channel at q = 5, the largest probability it accepts.
    # The X flips reach the Z measurements, so every round adds lines, and equal lines of the rounds merge.
    probabilities = (0.1, 0.2, 0.3, 1e-300, 0.8, 0.0)
    make = lambda: _many_equal_lines(probabilities)  # noqa: E731
    # Both builds succeed and merge 35 lines into 12, in groups of up to 10 (the comparison below is of
    # merged models, not of two equal errors).
    for native in (True, False):
        merged = _outcome(make(), True, monkeypatch, native)
        unmerged = _outcome(make(), False, monkeypatch, native)
        assert not isinstance(merged[0], type), merged
        assert (len(unmerged[3]), len(merged[3])) == (35, 12)
        assert max(source.count("+") for _, _, source, _ in merged[3]) == 9
    _assert_same(make, monkeypatch)


def test_noise_above_full_mixing_raises_the_same_error(monkeypatch):
    make = lambda: _many_equal_lines((0.1, 1.0))  # noqa: E731
    for merge in (True, False):
        outcome = _outcome(make(), merge, monkeypatch, False)
        assert outcome[0] is ValueError and "above the fully mixing value 0.8" in outcome[1], outcome
    _assert_same(make, monkeypatch)


@pytest.mark.parametrize("d", [4, 6, 9])
def test_composite_dimension(d, monkeypatch):
    def outcome(circuit, native):
        with monkeypatch.context() as m:
            if not native:
                _python(m)
            return _key(DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False))

    for seed in range(4):
        expected = outcome(_noisy_memory(d, seed, ("d", "f", "p", "n2")), False)
        circuit = _noisy_memory(d, seed, ("d", "f", "p", "n2"))
        assert outcome(circuit, True) == expected
        circuit.operations
        assert outcome(circuit, True) == expected


def _params(circuit, call):
    """The params dict of the add_gate call number `call` (shared by its operations)."""
    return circuit_module.operations_of(circuit).blocks[call][4]


@pytest.mark.parametrize("params", [dict(noise_channel="q", prob=0.1), dict(prob=0.9), dict(prob=1),
                                    dict(prob=None), dict(prob="0.1"), dict(prob=True), dict(prob=10 ** 400),
                                    dict(prob=float("nan")), dict(noise_channel=None, prob=0.1),
                                    dict(channel="f", prob=0.1), dict(noise_channel="p"),
                                    dict(pauli_probs={"X": 0.1}, prob=0.1), {1: 2, "prob": 0.1}])
@pytest.mark.parametrize("d", [2, 3, 7])
def test_invalid_noise_gates_raise_the_same_errors(params, d, monkeypatch):
    def make():
        c = Circuit(2, d)
        c.add_gate("N1", 0, noise_channel="f", prob=0.01)
        c.add_gate("N1", 1, noise_channel="d", prob=0.01)
        c.add_gate("N2", 0, 1, prob=0.01)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("DETECTOR", expr="rec[-2]")
        # add_gate checks its parameters; change them afterwards to reach the checks of from_circuit.
        stored = _params(c, 1)
        stored.clear()
        stored.update(params)
        _params(c, 2)["prob"] = 0.99
        return c

    _assert_same(make, monkeypatch)


def test_two_qudit_gate_on_one_qudit_raises_the_same_error(monkeypatch):
    def make():
        c = Circuit(3, 3)
        c.add_gate("N2", 0, -3, prob=0.01)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c

    _assert_same(make, monkeypatch)


def test_qudit_outside_the_circuit_raises_the_same_error(monkeypatch):
    def make():
        c = Circuit(3, 3)
        c.add_gate("N1", 0, prob=0.01)
        c.add_gate("N2", 1, 2, prob=0.01)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        _params(c, 1)  # the store holds the gates as add_gate took them
        circuit_module.operations_of(c).blocks[1][1][0] = 7
        return c

    _assert_same(make, monkeypatch)


@pytest.mark.parametrize("d", [2, 3, 2147483629])
@pytest.mark.parametrize("n_random", [1, 25])
def test_nondeterministic_targets_raise_the_same_error(d, n_random, monkeypatch):
    def make():
        c = Circuit(n_random + 1, d)
        c.add_gate("N1", 0, prob=0.01)
        c.add_gate("H", list(range(1, n_random + 1)))
        c.add_gate("M", list(range(n_random + 1)))
        c.add_gate("DETECTOR", expr=f"rec[-{n_random + 1}]")
        for k in range(1, n_random + 1):
            c.add_gate("DETECTOR" if k % 3 else "LOGICAL_OBSERVABLE", expr=f"rec[-{k}]")
        return c

    _assert_same(make, monkeypatch)


@pytest.mark.parametrize("gate", ["CNOT", "CZ_INV", "SWAP"])
def test_frame_gate_on_one_qudit_twice_raises_the_same_error(gate, monkeypatch):
    def make():
        c = Circuit(3, 5)
        c.add_gate("N1", 1, prob=0.01)
        c.add_gate(gate, 0, -3)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        return c

    _assert_same(make, monkeypatch)


@pytest.mark.parametrize("call, field", [(1, 0), (1, 1), (2, 0)])
def test_frame_gate_outside_the_circuit_raises_the_same_error(call, field, monkeypatch):
    def make():
        c = Circuit(3, 3)
        c.add_gate("N1", 0, prob=0.01)
        c.add_gate("CNOT", 1, 2)
        c.add_gate("X", 2)
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-1]")
        circuit_module.operations_of(c).blocks[call][field][0] = 7
        return c

    _assert_same(make, monkeypatch)
