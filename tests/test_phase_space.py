"""
The formulas of sdim/tableau/PHASE_SPACE.md against matrices at q = 3, 5, 7, 9 and 15, and the exact law of
whole records against the statevector simulator of tests/_statevector.py.
"""

import functools
import itertools
import math
import random

import numpy as np
import pytest

from sdim import Circuit
from sdim._primes import isprime
from tests import _phase_space, _statevector

DIMENSIONS = (3, 5, 7, 9, 15)
ONE_QUDIT = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
TWO_QUDIT = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


@functools.lru_cache(maxsize=None)
def point_operators(q):
    """A(x, z) of one qudit, indexed [x, z]."""
    parity = np.eye(q)[(-np.arange(q)) % q].astype(complex)
    out = np.empty((q, q, q, q), dtype=complex)
    for x, z in itertools.product(range(q), repeat=2):
        w = _statevector.weyl(q, x, z)
        out[x, z] = w @ parity @ w.conj().T
    return out


def point_operator(q, u):
    a = point_operators(q)
    out = a[u[0], u[1]]
    for i in range(2, len(u), 2):
        out = np.kron(out, a[u[i], u[i + 1]])
    return out


@pytest.mark.parametrize("q", DIMENSIONS)
def test_point_operators(q):
    """A(u) is Hermitian with trace 1, the A(u) are orthogonal, and W(a, b) has the value w^(b x - a z)."""
    a = point_operators(q).reshape(q * q, q, q)
    assert np.allclose(a, a.conj().transpose(0, 2, 1))
    assert np.allclose(np.einsum("uij,vji->uv", a, a), q * np.eye(q * q))
    assert np.allclose(np.einsum("uii->u", a), 1)
    w = np.exp(2j * np.pi / q)
    for s, t, x, z in itertools.product(range(q), repeat=4):
        value = np.trace(_statevector.weyl(q, s, t) @ a[x * q + z])
        assert np.isclose(value, w ** (t * x - s * z)), (s, t, x, z)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_one_qudit_maps(q):
    gates = [(name, None) for name in ONE_QUDIT] + [("MUL", {"a": c}) for c in range(1, q) if math.gcd(c, q) == 1]
    for name, params in gates:
        u = _statevector.gate_matrix(name, q, params)
        linear, offset = _phase_space.gate_map(name, q, (params or {"a": 1})["a"])
        for point in itertools.product(range(q), repeat=2):
            image = (linear @ point + offset) % q
            assert np.allclose(u @ point_operator(q, point) @ u.conj().T, point_operator(q, image)), (name, point)


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("name", TWO_QUDIT)
def test_two_qudit_maps(q, name):
    """Every point at q = 3. At larger q, points that span the space affinely, and random ones."""
    u = _statevector.gate_matrix(name, q)
    linear, offset = _phase_space.gate_map(name, q)
    if q == 3:
        points = list(itertools.product(range(q), repeat=4))
    else:
        rng = random.Random(q)
        points = [(0,) * 4] + [tuple(int(i == j) for j in range(4)) for i in range(4)]
        points += [tuple(rng.randrange(q) for _ in range(4)) for _ in range(40)]
    for point in points:
        image = (linear @ point + offset) % q
        assert np.allclose(u @ point_operator(q, point) @ u.conj().T, point_operator(q, image)), point


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("text,label", [("X0", (1, 0)), ("Z0^2", (0, 2)), ("Y0", (1, 1)), ("X0^2*Z0", (2, 1)),
                                        ("X0*Z1", (1, 0, 0, 1)), ("Y0*X1^2", (1, 1, 2, 0))])
def test_product_phase_maps(q, text, label):
    """SPP moves a point by (v - 1/2) times the label of its product, v the value of the product."""
    label = np.array(label)
    n = label.shape[0] // 2
    rng = random.Random(q)
    points = itertools.product(range(q), repeat=2) if n == 1 else [
        tuple(rng.randrange(q) for _ in range(4)) for _ in range(30)]
    for name, sign in (("SPP", 1), ("SPP_INV", -1)):
        u = _statevector._product_rotation(name, text, q)
        for point in points if n > 1 else itertools.product(range(q), repeat=2):
            point = np.array(point)
            v = int(label[1::2] @ point[0::2] - label[0::2] @ point[1::2])
            image = (point + sign * (v - (q + 1) // 2) * label) % q
            assert np.allclose(u @ point_operator(q, point) @ u.conj().T, point_operator(q, image)), (name, point)


@pytest.mark.parametrize("q", DIMENSIONS)
def test_measurement_and_reset(q):
    """Equation (2) for M and M_X, and what RESET leaves."""
    a = point_operators(q)
    h, h_inv = (_statevector.gate_matrix(name, q) for name in ("H", "H_INV"))
    for x, z in itertools.product(range(q), repeat=2):
        after_reset = np.zeros((q, q), dtype=complex)
        for m in range(q):
            projector = np.zeros((q, q), dtype=complex)
            projector[m, m] = 1
            left = projector @ a[x, z] @ projector
            assert np.allclose(left, (m == x) * a[x].mean(axis=0))
            shift = np.linalg.matrix_power(_statevector.gate_matrix("X_INV", q), m)
            after_reset += shift @ left @ shift.conj().T
            projector_x = h @ projector @ h_inv
            assert np.allclose(projector_x @ a[x, z] @ projector_x, (m == z) * a[:, z].mean(axis=0))
        assert np.allclose(after_reset, a[0].mean(axis=0))


@pytest.mark.parametrize("q", DIMENSIONS)
def test_paulis_move_the_point(q):
    for x, z in itertools.product(range(q), repeat=2):
        pauli = _statevector.pauli_matrix(q, x, z)
        for point in ((0, 0), (1, 2), (q - 1, 1)):
            image = ((point[0] + x) % q, (point[1] + z) % q)
            assert np.allclose(pauli @ point_operator(q, point) @ pauli.conj().T, point_operator(q, image))


def random_circuit(rng, q, n, gates, measurements, *, noise=0, feedback=False):
    """A random circuit of every Clifford gate, with measurements, resets, noise and feedback inside it."""
    c = Circuit(n, q)
    kinds = ["gate"] * gates + ["measure"] * measurements + ["noise"] * noise + ["feedback"] * (2 * feedback)
    rng.shuffle(kinds)
    records = 0
    for kind in kinds:
        a, b = rng.sample(range(n), 2)
        if kind == "gate":
            name = rng.choice(ONE_QUDIT + TWO_QUDIT + ("H", "P", "MUL"))
            if name == "MUL":
                scalar = rng.randrange(1, q)
                while math.gcd(scalar, q) > 1:
                    scalar = rng.randrange(1, q)
                c.add_gate(name, a, a=scalar)
            elif name in TWO_QUDIT:
                c.add_gate(name, a, b)
            else:
                c.add_gate(name, a)
        elif kind == "measure":
            name = rng.choice(("M", "M", "M_X", "RESET"))
            c.add_gate(name, a)
            records += name != "RESET"
        elif kind == "noise":
            if rng.random() < 0.3:
                c.add_gate("N2", a, b, prob=0.3)
            else:
                c.add_gate("N1", a, noise_channel=rng.choice("dfp"), prob=0.3)
        elif records and isprime(q):         # sdim has no FEEDBACK at composite q
            c.add_gate(rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV")), f"rec[-{rng.randrange(1, records + 1)}]", a)
    c.add_gate("M", list(range(n)))
    return c


@pytest.fixture(autouse=True)
def composite_oracle(monkeypatch):
    """The oracle refuses composite q because of its T gate, which no circuit here has."""
    monkeypatch.setattr(_statevector, "_is_prime", lambda n: True)


def assert_same_law(circuit):
    expected = _statevector.record_law(circuit)
    found = _phase_space.record_law(circuit, _statevector._noise_terms, resets=False)
    assert abs(sum(found.values()) - 1) < 1e-9
    for record in set(expected) | set(found):
        assert abs(expected.get(record, 0) - found.get(record, 0)) < 1e-9, record


@pytest.mark.parametrize("q,n,count,measured", [(3, 3, 40, 3), (5, 2, 25, 3), (7, 2, 15, 3), (9, 2, 12, 2),
                                                 (15, 2, 4, 1)])
def test_record_law(q, n, count, measured):
    """Whole records of noiseless random circuits, with feedback in every second one."""
    rng = random.Random(100 + q)
    for k in range(count):
        assert_same_law(random_circuit(rng, q, n, 14, measured, feedback=k % 2 == 1))


@pytest.mark.parametrize("q,count", [(3, 20), (5, 6), (9, 1)])
def test_record_law_with_noise(q, count):
    rng = random.Random(200 + q)
    for _ in range(count):
        assert_same_law(random_circuit(rng, q, 2, 10, 2 if q < 9 else 1, noise=2 if q == 3 else 1))


def test_reset_record_is_the_outcome_before_it():
    """The raw record of a RESET is the one an M in front of it gives."""
    rng = random.Random(7)
    for _ in range(10):
        c = random_circuit(rng, 3, 2, 10, 4)
        measured = Circuit(2, 3)
        for op in c.operations:
            if op.name == "RESET":
                measured.add_gate("M", op.qudit_index)
            measured.add_gate(op.name, op.qudit_index, op.target_index, **(op.params or {}))
        raw = _phase_space.record_law(c, _statevector._noise_terms)
        expected = _statevector.record_law(measured)
        assert raw.keys() == expected.keys()
        assert all(abs(raw[r] - expected[r]) < 1e-9 for r in raw)
