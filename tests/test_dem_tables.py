"""
Tests of table mechanisms in sdim.dem: the exact form of a general Pauli channel.

`DetectorErrorModel.from_circuit` turns an N1 or N2 gate with `pauli_probs`,
and an N2 gate with `prob_dist`, into one mechanism that holds a `PauliTable`.
These tests check the compiled model against the law oracle in tests/_law.py
on small circuits, the file format by exact round trips, the same code path
at large d without enumerating anything, the refusals of the methods that
read subgroup mechanisms only, and the cost of compiling.
"""

import copy
import math
import pickle
import random
import time

import numpy as np
import pytest

from sdim import Circuit
from sdim.dem import (DetectorErrorModel, ErrorMechanism, PauliTable, compile_unit_responses)
import sdim.dem as dem_module

from . import _law as law

TOLERANCE = 1e-12
LARGE_PRIMES = [65537, 1000003, 2147483629]


# --------------------------------------------------------------------------
# Circuits


def random_table(rng, d, num_qudits, entries=None, total=None):
    """A random pauli_probs mapping with tuple keys. `total` scales the entries to that sum."""
    width = 2 * num_qudits
    count = d ** width - 1
    entries = rng.randint(1, min(count, 6)) if entries is None else entries
    keys = set()
    while len(keys) < entries:
        key = tuple(rng.randrange(d) for _ in range(width))
        if any(key):
            keys.add(key)
    weights = [rng.random() + 0.05 for _ in keys]
    scale = (rng.uniform(0.01, 0.6) if total is None else total) / sum(weights)
    return {key: w * scale for key, w in zip(sorted(keys), weights)}


def random_prob_dist(rng, d, dense):
    """A random N2 prob_dist: d**4 entries that sum to 1, sparse or dense."""
    dist = np.zeros(d ** 4)
    support = range(d ** 4) if dense else rng.sample(range(1, d ** 4), 5)
    for index in support:
        dist[index] = rng.random()
    dist *= rng.uniform(0.05, 0.5) / dist.sum()
    dist[0] = 0.0
    dist[0] = 1.0 - dist.sum()
    return dist


class NoiseMix:
    """Adds noise gates of every form, with some tables used many times."""

    def __init__(self, rng, d):
        self.rng = rng
        self.d = d
        self.shared1 = random_table(rng, d, 1)
        self.shared2 = random_table(rng, d, 2)
        self.stored1 = None
        self.stored2 = None

    def n1(self, circuit, qudits):
        rng, d = self.rng, self.d
        kind = rng.randrange(6)
        if kind < 3:
            circuit.add_gate("N1", qudits, noise_channel="dfp"[kind], prob=rng.uniform(0.01, 0.3))
        elif kind == 3:
            circuit.add_gate("N1", qudits, pauli_probs=random_table(rng, d, 1))
        elif kind == 4:
            # An equal table from a separate call, written with fresh keys.
            circuit.add_gate("N1", qudits, pauli_probs=dict(self.shared1))
        else:
            # The stored dict of an earlier gate, given again.
            if self.stored1 is None:
                circuit.add_gate("N1", qudits, pauli_probs=dict(self.shared1))
                self.stored1 = circuit.operations[-1].params["pauli_probs"]
            else:
                circuit.add_gate("N1", qudits, pauli_probs=self.stored1)

    def n2(self, circuit, a, b):
        rng, d = self.rng, self.d
        kind = rng.randrange(6)
        if kind == 0:
            circuit.add_gate("N2", a, b, prob=rng.uniform(0.01, 0.3))
        elif kind == 1:
            circuit.add_gate("N2", a, b, pauli_probs=random_table(rng, d, 2))
        elif kind == 2:
            circuit.add_gate("N2", a, b, pauli_probs=dict(self.shared2))
        elif kind == 3:
            if self.stored2 is None:
                circuit.add_gate("N2", a, b, pauli_probs=dict(self.shared2))
                self.stored2 = circuit.operations[-1].params["pauli_probs"]
            else:
                circuit.add_gate("N2", a, b, pauli_probs=self.stored2)
        else:
            circuit.add_gate("N2", a, b, prob_dist=random_prob_dist(rng, d, dense=kind == 5 and d < 5))


def z_basis_circuit(d, seed):
    """
    Three qudits in computational basis states under gates that keep them there.

    Only X faults reach the final measurements, so the Z generator of every
    table mechanism is empty.
    """
    rng = random.Random(seed)
    noise = NoiseMix(rng, d)
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    for _ in range(8):
        r = rng.random()
        a, b = rng.sample(range(3), 2)
        if r < 0.35:
            c.add_gate(rng.choice(["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]), a, b)
        elif r < 0.5:
            c.add_gate(rng.choice(["P", "P_INV", "X", "Z"]), a)
        elif r < 0.6 and d > 2:
            c.add_gate("MUL", a, a=rng.randrange(1, d))
        elif r < 0.8:
            noise.n1(c, a if rng.random() < 0.5 else [a, b])
        else:
            noise.n2(c, a, b)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3] + rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def x_basis_circuit(d, seed):
    """Three qudits in X basis states, measured with M_X: only Z faults are seen."""
    rng = random.Random(seed)
    noise = NoiseMix(rng, d)
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("H", [0, 1, 2])
    for _ in range(7):
        r = rng.random()
        a, b = rng.sample(range(3), 2)
        if r < 0.4:
            c.add_gate(rng.choice(["CNOT", "CNOT_INV", "SWAP"]), a, b)
        elif r < 0.5:
            c.add_gate(rng.choice(["X", "Z"]), a)
        elif r < 0.75:
            noise.n1(c, a)
        else:
            noise.n2(c, a, b)
    c.add_gate("M_X", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-2] + 2 * rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def two_check_circuit(d, seed, rounds=2):
    """
    Two data qudits with the checks Z Z^-1 (ancilla 2) and X X (ancilla 3), measured `rounds` times.

    Both X and Z faults on the data reach a detector. Noise of a random form
    follows every gate, so most table mechanisms have four non-empty
    generators and some have empty ones.
    """
    rng = random.Random(seed)
    noise = NoiseMix(rng, d)
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])

    def maybe_n2(a, b):
        if rng.random() < 0.45:
            noise.n2(c, a, b)

    for r in range(rounds):
        if rng.random() < 0.7:
            noise.n1(c, [0, 1])
        c.add_gate("CNOT", 0, 2)
        maybe_n2(0, 2)
        c.add_gate("CNOT_INV", 1, 2)
        maybe_n2(1, 2)
        c.add_gate("H", 3)
        c.add_gate("CNOT", 3, 0)
        maybe_n2(3, 0)
        c.add_gate("CNOT", 3, 1)
        maybe_n2(3, 1)
        c.add_gate("H_INV", 3)
        if rng.random() < 0.5:
            noise.n1(c, rng.choice([2, 3, [2, 3]]))
        c.add_gate("M", [2, 3])
        if r == 0:
            c.add_gate("DETECTOR", expr="rec[-2]")
        else:
            c.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
        c.add_gate("RESET", [2, 3])
    c.add_gate("M", [0, 1])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] - rec[-1]")
    return c


BUILDERS = {"z": z_basis_circuit, "x": x_basis_circuit, "checks": two_check_circuit}
ORACLE_CASES = [(name, d, seed) for name in sorted(BUILDERS) for d in (2, 3, 5) for seed in range(12)]


def tv(circuit, dem):
    return law.total_variation(law.dem_law(dem), law.circuit_law(circuit))


# --------------------------------------------------------------------------
# The oracle test


@pytest.mark.parametrize("name,d,seed", ORACLE_CASES)
def test_dem_law_equals_circuit_law(name, d, seed):
    circuit = BUILDERS[name](d, seed)
    exact = law.circuit_law(circuit)
    for merge in (True, False):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        assert law.total_variation(law.dem_law(dem), exact) < TOLERANCE


def test_the_oracle_cases_cover_every_shape_of_table_mechanism():
    """The random circuits above hold shared tables, empty generators, full tables and prob_dist tables."""
    shared = empty = full = two = one = 0
    for name, d, seed in ORACLE_CASES:
        dem = DetectorErrorModel.from_circuit(BUILDERS[name](d, seed))
        tables = [m.table for m in dem.mechanisms if m.table is not None]
        shared += len(tables) - len({id(t) for t in tables})
        for m in dem.mechanisms:
            if m.table is not None:
                assert len(m.generators) == m.table.num_coords and any(m.generators)
                empty += not all(m.generators)
                full += all(m.generators)
                two += m.table.num_coords == 4
                one += m.table.num_coords == 2
    assert min(shared, empty, full, two, one) >= 20


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("basis", ["z", "x"])
def test_x_listed_without_its_square(d, basis):
    """
    The channel that applies X (or Z) with probability p and nothing else has no product form.

    Its law is p on the shift 1 and 1 - p on the shift 0. An independent
    line mechanism on the same generator would put weight on 2, ..., d - 1.
    """
    p = 0.3
    c = Circuit(1, d)
    c.add_gate("RESET", 0)
    if basis == "x":
        c.add_gate("H", 0)
    c.add_gate("N1", 0, pauli_probs={"X" if basis == "z" else "Z": p})
    c.add_gate("M" if basis == "z" else "M_X", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    expected = np.zeros(d)
    expected[0], expected[1] = 1 - p, p
    assert np.abs(law.dem_law(dem) - expected).max() < 1e-15
    assert tv(c, dem) < TOLERANCE
    (mech,) = dem.mechanisms
    assert mech.probability == p and mech.table.coefficients.tolist() == [[1, 0] if basis == "z" else [0, 1]]
    assert mech.generators == ([{0: 1}, {}] if basis == "z" else [{}, {0: 1}])


def test_hand_law_of_a_two_qudit_table():
    """Z,Z and X,I on a pair read by x0 and x1 - x0: only the X part moves the detectors."""
    c = Circuit(2, 5)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, 1, pauli_probs={"Z,Z": 0.2, "X2,I": 0.1, "X,X3": 0.05})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    dem = DetectorErrorModel.from_circuit(c)
    expected = np.zeros((5, 5))
    expected[0, 0] = 0.65 + 0.2
    expected[2, 3] = 0.1          # x0 = 2, x1 - x0 = -2
    expected[1, 2] = 0.05         # x0 = 1, x1 - x0 = 2
    assert np.abs(law.dem_law(dem) - expected).max() < 1e-15
    (mech,) = dem.mechanisms
    assert mech.generators == [{0: 1, 1: 4}, {}, {1: 1}, {}]
    assert mech.source == "N2@2:q0,q1"


def test_prob_dist_and_pauli_probs_give_the_same_mechanism():
    d = 3
    dist = np.zeros(d ** 4)
    table = {(0, 1, 0, 1): 0.125, (1, 0, 2, 2): 0.25, (2, 2, 2, 2): 0.0625}
    for (x1, z1, x2, z2), p in table.items():
        dist[((x1 * d + z1) * d + x2) * d + z2] = p
    dist[0] = 1.0 - dist.sum()
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, 1, prob_dist=dist)
    c.add_gate("N2", 1, 0, pauli_probs=table)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    first, second = dem.mechanisms
    assert first.table is second.table
    assert first.table.coefficients.tolist() == [list(k) for k in table]
    assert first.table.probabilities.tolist() == list(table.values())
    assert tv(c, dem) < TOLERANCE


def test_merge_is_merge_lines_and_leaves_tables_alone():
    for name, d, seed in ORACLE_CASES[::5]:
        circuit = BUILDERS[name](d, seed)
        merged = DetectorErrorModel.from_circuit(circuit)
        unmerged = DetectorErrorModel.from_circuit(circuit, merge=False)
        tables_before = [(m.source, m.generators, m.table) for m in unmerged.mechanisms if m.table is not None]
        unmerged.merge_lines()
        assert str(unmerged) == str(merged)
        assert unmerged == merged
        assert [(m.source, m.generators, m.table) for m in merged.mechanisms if m.table is not None] == tables_before


def test_merge_lines_does_not_merge_a_table_mechanism_on_the_line_of_a_subgroup_mechanism():
    table = PauliTable(2, [[1, 0]], [0.25])
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.25, [{0: 1}, {}], "t", table), ErrorMechanism(0.25, [{0: 1}], "a"),
                                       ErrorMechanism(0.5, [{0: 2}], "b")])
    dem.merge_lines()
    assert [(m.source, m.table is None) for m in dem.mechanisms] == [("a+b", True), ("t", False)]
    expected = law.law_from_alternatives(3, 1, [[(0.75, (0,)), (0.25, (1,))],
                                               [(0.375, (0,)), (0.625 / 3, (0,)), (0.625 / 3, (1,)), (0.625 / 3, (2,))]])
    assert law.total_variation(law.dem_law(dem), expected) < TOLERANCE


def test_gates_that_never_fire_or_are_never_seen_give_no_mechanism():
    c = Circuit(2, 3)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N1", 0, pauli_probs={})                 # never fires
    c.add_gate("N1", 0, pauli_probs={"Z": 0.5})         # fires, but M does not see Z
    c.add_gate("N1", 1, pauli_probs={"Z": 0.5, "X": 0.5})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    assert [m.source for m in dem.mechanisms] == ["N1@4:q1"]
    assert dem.mechanisms[0].probability == 1.0
    assert tv(c, dem) < TOLERANCE
    locations = compile_unit_responses(c).locations
    assert [loc.channel for loc in locations] == ["table"] * 3
    assert [loc.probability for loc in locations] == [0.0, 0.5, 1.0]
    assert locations[0].table.num_alternatives == 0
    assert locations[2].table == dem.mechanisms[0].table
    assert locations[2].responses == [{1: 1}, {}]


def test_tables_are_shared_by_content():
    c = Circuit(4, 5)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N1", [0, 1], pauli_probs={"X": 0.1, "X2Z": 0.2})
    c.add_gate("N1", 2, pauli_probs={(2, 1): 0.2, (1, 0): 0.1})          # the same Paulis, other keys
    c.add_gate("N1", 3, pauli_probs=c.operations[-1].params["pauli_probs"])
    c.add_gate("N1", 3, pauli_probs={"X": 0.1, "X2Z": 0.2000001})
    c.add_gate("N2", 0, 1, pauli_probs={"X,I": 0.1, "X2Z,I": 0.2})        # same numbers, four coordinates
    c.add_gate("M", [0, 1, 2, 3])
    for k in range(1, 5):
        c.add_gate("DETECTOR", expr=f"rec[-{k}]")
    dem = DetectorErrorModel.from_circuit(c)
    tables = [m.table for m in dem.mechanisms]
    assert len(tables) == 6
    assert all(t is tables[0] for t in tables[:4])
    assert tables[4] is not tables[0] and tables[5] is not tables[0] and tables[4] != tables[0]
    assert str(dem).count("TABLE ") == 3
    assert tv(c, dem) < TOLERANCE


# --------------------------------------------------------------------------
# N2 prob_dist


def prob_dist_circuit(d, dist):
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, 1, prob_dist=dist)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


def test_prob_dist_holds_only_its_non_zero_non_identity_entries():
    d = 5
    dist = np.zeros(d ** 4)
    dist[0], dist[7], dist[300], dist[624] = 0.5, 0.25, 0.125, 0.125
    dem = DetectorErrorModel.from_circuit(prob_dist_circuit(d, dist))
    (mech,) = dem.mechanisms
    assert mech.table.coefficients.tolist() == [[0, 0, 1, 2], [2, 2, 0, 0], [4, 4, 4, 4]]
    assert mech.table.probabilities.tolist() == [0.25, 0.125, 0.125]
    assert mech.probability == 0.5
    assert tv(prob_dist_circuit(d, dist), dem) < TOLERANCE


def test_prob_dist_is_divided_by_its_sum_and_stays_at_most_one():
    """NumPy accepts a sum within 1e-8 of 1 and the simulators draw from the normalized distribution."""
    d = 2
    dist = np.full(16, 1 / 16)
    dist[3] += 4e-9
    dem = DetectorErrorModel.from_circuit(prob_dist_circuit(d, dist))
    table = dem.mechanisms[0].table
    assert np.allclose(table.probabilities, dist[1:] / dist.sum(), rtol=1e-15, atol=0)
    # No identity entry and a sum that rounds above 1: the rows still sum to at most 1, exactly.
    for seed in range(50):
        rng = np.random.default_rng(seed)
        dist = np.zeros(81)
        dist[1:] = rng.random(80)
        dist /= dist.sum()
        table = DetectorErrorModel.from_circuit(prob_dist_circuit(3, dist)).mechanisms[0].table
        table.check(3)
        assert math.fsum(table.probabilities.tolist() + [-1.0]) <= 0.0
        assert table.probability > 1.0 - 1e-12
        assert np.allclose(table.probabilities, dist[1:], rtol=1e-13, atol=0)


def test_prob_dist_that_is_all_identity_gives_no_mechanism():
    dist = np.zeros(81)
    dist[0] = 1.0
    assert DetectorErrorModel.from_circuit(prob_dist_circuit(3, dist)).mechanisms == []


def test_prob_dist_above_the_size_limit_is_refused(monkeypatch):
    monkeypatch.setattr(dem_module, "_MAX_PROB_DIST_ENTRIES", 100)
    dist = np.zeros(625)
    dist[0] = 1.0
    with pytest.raises(ValueError, match=r"N2@2:q0,q1: a prob_dist lists all 5\*\*4 = 625 two-qudit Paulis.*"
                                         r"Use pauli_probs"):
        DetectorErrorModel.from_circuit(prob_dist_circuit(5, dist))
    assert dem_module._MAX_PROB_DIST_ENTRIES == 100
    monkeypatch.undo()
    assert dem_module._MAX_PROB_DIST_ENTRIES == 10 ** 7
    DetectorErrorModel.from_circuit(prob_dist_circuit(5, dist))


def test_prob_dist_changed_after_add_gate_is_checked_again():
    dist = np.zeros(81)
    dist[0] = 1.0
    c = prob_dist_circuit(3, dist)
    dist[5] = 0.5
    with pytest.raises(ValueError, match="N2@2:q0,q1: probabilities do not sum to 1"):
        DetectorErrorModel.from_circuit(c)
    c.operations[2].params["prob_dist"] = np.zeros(80)
    with pytest.raises(ValueError, match="N2@2:q0,q1: N2 prob_dist has length 80 instead of the required 81"):
        DetectorErrorModel.from_circuit(c)


# --------------------------------------------------------------------------
# Bad tables in a circuit


def test_a_stored_table_changed_after_add_gate_is_refused():
    c = Circuit(1, 3)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, pauli_probs={"X": 0.5, "Z": 0.5})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    table = c.operations[1].params["pauli_probs"]
    table[(1, 0)] = 0.5000000000000001
    with pytest.raises(ValueError, match=r"N1@1:q0 pauli_probs sums to .* which is more than 1"):
        DetectorErrorModel.from_circuit(c)
    table[(1, 0)] = 0.5
    table[(3, 0)] = 0.0
    with pytest.raises(ValueError, match="N1@1:q0 pauli_probs"):
        DetectorErrorModel.from_circuit(c)
    del table[(3, 0)]
    assert DetectorErrorModel.from_circuit(c).mechanisms[0].probability == 1.0


def test_pauli_probs_with_another_parameter_is_refused():
    for gate, qudits, extra in (("N1", (0,), "prob"), ("N2", (0, 1), "prob_dist")):
        c = Circuit(2, 3)
        c.add_gate("RESET", [0, 1])
        c.add_gate(gate, *qudits, pauli_probs={(1, 0) * len(qudits): 0.5})
        c.add_gate("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-2]")
        c.operations[2].params[extra] = 0.1
        with pytest.raises(ValueError, match=f"{gate}@2.*pauli_probs gives the whole channel.*{extra}"):
            DetectorErrorModel.from_circuit(c)


def test_n2_table_on_one_qudit_twice_is_refused():
    c = Circuit(2, 3)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, -2, pauli_probs={"X,X": 0.5})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    with pytest.raises(ValueError, match="N2@2 acts on qudit 0 twice"):
        DetectorErrorModel.from_circuit(c)


# --------------------------------------------------------------------------
# PauliTable


def test_pauli_table_copies_its_arrays_and_cannot_be_changed():
    coefficients = np.array([[1, 0], [2, 1]])
    probabilities = np.array([0.1, 0.2])
    table = PauliTable(2, coefficients, probabilities)
    coefficients[0, 0] = 2
    probabilities[0] = 0.9
    assert table.coefficients.tolist() == [[1, 0], [2, 1]] and table.probabilities.tolist() == [0.1, 0.2]
    assert table.coefficients.dtype == np.int64 and table.probabilities.dtype == np.float64
    with pytest.raises(ValueError):
        table.coefficients[0, 0] = 2
    with pytest.raises(ValueError):
        table.probabilities[0] = 0.5
    with pytest.raises(AttributeError):
        table.num_coords = 4
    assert table.num_alternatives == 2
    assert table.probability == math.fsum([0.1, 0.2])


def test_pauli_table_equality_hash_copy_and_pickle():
    a = PauliTable(2, [[1, 0], [2, 1]], [0.1, 0.2])
    b = PauliTable(np.int64(2), np.array([[1, 0], [2, 1]], dtype=np.uint8), (0.1, 0.2))
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
    for other in (PauliTable(2, [[1, 0], [2, 1]], [0.1, 0.2000000000000001]), PauliTable(2, [[2, 1], [1, 0]], [0.2, 0.1]),
                  PauliTable(2, [[1, 0]], [0.1]), PauliTable(4, [[1, 0, 2, 1]], [0.1]), PauliTable(2, [], [])):
        assert a != other and other != a
    assert a != "table" and a != None  # noqa: E711
    for clone in (copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a))):
        assert clone == a and not clone.coefficients.flags.writeable
    empty = PauliTable(4, [], [])
    assert empty.coefficients.shape == (0, 4) and empty.probability == 0.0
    empty.check(3)


@pytest.mark.parametrize("args,message", [
    ((0, [], []), "num_coords = 2 .one qudit. or 4 .two qudits., not 0"),
    ((1, [[1]], [0.1]), "num_coords = 2 .one qudit. or 4"),
    ((3, [], []), "num_coords = 2 .one qudit. or 4"),
    ((10 ** 8, [], []), "num_coords = 2 .one qudit. or 4"),
    ((2.0, [], []), "num_coords = 2 .one qudit. or 4"),
    ((2, [[1, 0, 0]], [0.1]), r"must have shape \(alternatives, 2\)"),
    ((2, [1, 0], [0.1]), r"must have shape \(alternatives, 2\)"),
    ((2, [[1.0, 0.0]], [0.1]), "must be integers that fit in int64"),
    ((2, [[2 ** 63, 0]], [0.1]), "must be integers that fit in int64"),
    ((2, [[2 ** 70, 0]], [0.1]), "must be integers that fit in int64"),
    ((2, [[1, 0], [1]], [0.1, 0.1]), "rectangular array of integers|must be integers"),
    ((2, [[1, 0]], [0.1, 0.2]), "needs 1 probabilities"),
    ((2, [[1, 0]], ["x"]), "must be real numbers"),
])
def test_pauli_table_refuses_arrays_of_the_wrong_shape_or_type(args, message):
    with pytest.raises(ValueError, match=message):
        PauliTable(*args)


@pytest.mark.parametrize("rows,probabilities,message", [
    ([[3, 0]], [0.1], r"row 0 of the table is \[3, 0\], with a coefficient outside 0 .. 2"),
    ([[1, 0], [0, -1]], [0.1, 0.1], r"row 1 of the table is \[0, -1\]"),
    ([[1, 0], [0, 0]], [0.1, 0.1], "row 1 of the table is the identity"),
    ([[1, 0], [0, 1]], [0.1, 0.0], "row 1 of the table has probability 0.0"),
    ([[1, 0]], [-0.1], "row 0 of the table has probability -0.1"),
    ([[1, 0]], [math.nan], "row 0 of the table has probability nan"),
    ([[1, 0]], [math.inf], "row 0 of the table has probability inf"),
    ([[1, 0], [0, 1]], [0.5, 0.5000000000000001], "sum to .* which is more than 1 by"),
    ([[1, 0], [0, 1]], [1.0, 5e-324], "more than 1 by 5e-324"),
])
def test_pauli_table_check_refuses(rows, probabilities, message):
    with pytest.raises(ValueError, match=message):
        PauliTable(2, rows, probabilities).check(3)


def test_pauli_table_check_allows_a_sum_of_exactly_one_and_repeated_rows():
    PauliTable(2, [[1, 0], [0, 1]], [0.5, 0.5]).check(3)
    PauliTable(2, [[1, 0], [1, 0]], [0.25, 0.25]).check(3)
    PauliTable(2, [[2147483628, 2147483628]], [1.0]).check(2147483629)


# --------------------------------------------------------------------------
# File format


def format_example():
    table = PauliTable(2, [[1, 0], [2, 0], [0, 1], [2, 1]], [0.001, 0.001, 0.01, 0.0005])
    return DetectorErrorModel(3, 5, 1, [
        ErrorMechanism(table.probability, [{0: 1, 5: 2}, {1: 1}], "N1@3:q0", table),
        ErrorMechanism(table.probability, [{4: 1}, {}], "", table),
    ])


def test_str_format():
    assert str(format_example()) == (
        "DIMENSION 3\nDETECTORS 5\nOBSERVABLES 1\n"
        "TABLE T0 2 0.001:1,0 0.001:2,0 0.01:0,1 0.0005:2,1\n"
        "ERROR[T0] D0=1 L0=2 | D1=1 # N1@3:q0\n"
        "ERROR[T0] D4=1 | 0\n")


def test_tables_are_written_before_the_first_error_line_in_order_of_first_use():
    t0 = PauliTable(2, [[1, 0]], [0.5])
    t1 = PauliTable(4, [[1, 0, 0, 2]], [0.25])
    dem = DetectorErrorModel(3, 2, 0, [
        ErrorMechanism(0.1, [{0: 1}], "line"),
        ErrorMechanism(0.25, [{}, {}, {1: 2}, {}], "b", t1),
        ErrorMechanism(0.5, [{0: 1}, {}], "a", t0),
        ErrorMechanism(0.25, [{0: 1}, {}, {}, {}], "c", t1),
        ErrorMechanism(0.5, [{}, {}], "unseen", PauliTable(2, [[1, 0]], [0.5])),
    ])
    lines = str(dem).splitlines()
    assert lines[3:] == [
        "TABLE T0 4 0.25:1,0,0,2",
        "TABLE T1 2 0.5:1,0",
        "TABLE T2 2 0.5:1,0",
        "ERROR(0.1) D0=1 # line",
        "ERROR[T0] 0 | 0 | D1=2 | 0 # b",
        "ERROR[T1] D0=1 | 0 # a",
        "ERROR[T0] D0=1 | 0 | 0 | 0 # c",
        "ERROR[T2] 0 | 0 # unseen",
    ]


def round_trip(dem, tmp_path, **kwargs):
    first, second = tmp_path / "first.dem", tmp_path / "second.dem"
    dem.write_to_file(first, comment="round trip")
    read = DetectorErrorModel.read_from_file(first, **kwargs)
    read.write_to_file(second, comment="round trip")
    assert first.read_bytes() == second.read_bytes()
    assert str(read) == str(dem)
    assert read == dem
    return read


def test_round_trip_of_a_hand_built_model(tmp_path):
    read = round_trip(format_example(), tmp_path)
    assert read.mechanisms[0].table is read.mechanisms[1].table
    assert read.mechanisms[1].generators == [{4: 1}, {}]
    text = (tmp_path / "first.dem").read_text()
    assert "# TABLE Tk n" in text and text.index("\nTABLE T0") < text.index("\nERROR[")


@pytest.mark.parametrize("name,d,seed", ORACLE_CASES[::4])
def test_round_trip_of_compiled_models(name, d, seed, tmp_path):
    circuit = BUILDERS[name](d, seed)
    for merge in (True, False):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        read = round_trip(dem, tmp_path)
        assert law.total_variation(law.dem_law(read), law.dem_law(dem)) == 0.0
        written = [m.table for m in dem.mechanisms if m.table is not None]
        back = [m.table for m in read.mechanisms if m.table is not None]
        # The same mechanisms share a table before and after.
        assert [[a is b for b in written] for a in written] == [[a is b for b in back] for a in back]


def test_round_trip_keeps_every_float_exactly(tmp_path):
    probabilities = [0.1 + 0.2, 5e-324, 1e-300, 2.0 ** -52, 1 / 3, 0.1, 1.2345678901234567e-05]
    table = PauliTable(2, [[1, k] for k in range(len(probabilities))], probabilities)
    dem = DetectorErrorModel(11, 2, 1, [ErrorMechanism(table.probability, [{0: 10, 2: 3}, {1: 7}], "floats", table)])
    read = round_trip(dem, tmp_path)
    assert read.mechanisms[0].table.probabilities.tolist() == probabilities
    assert read.mechanisms[0].probability == table.probability


def test_round_trip_of_an_empty_table_and_a_mechanism_nothing_sees(tmp_path):
    empty = PauliTable(2, [], [])
    table = PauliTable(2, [[1, 1]], [0.5])
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.0, [{0: 1}, {}], "never", empty),
                                       ErrorMechanism(0.5, [{}, {}], "unseen", table)])
    assert "TABLE T0 2\n" in str(dem) and "ERROR[T1] 0 | 0 # unseen" in str(dem)
    read = round_trip(dem, tmp_path)
    assert len(read.mechanisms) == 2
    assert law.dem_law(read).tolist() == [1.0, 0.0, 0.0]


def test_composite_dimension_follows_check_dimension_prime(tmp_path):
    table = PauliTable(2, [[1, 0], [3, 5]], [0.25, 0.125])
    dem = DetectorErrorModel(6, 2, 0, [ErrorMechanism(0.375, [{0: 2, 1: 3}, {1: 4}], "composite", table)])
    path = tmp_path / "composite.dem"
    dem.write_to_file(path)
    with pytest.raises(ValueError, match="DIMENSION 6 is not prime"):
        DetectorErrorModel.read_from_file(path)
    read = round_trip(dem, tmp_path, check_dimension_prime=False)
    assert read.mechanisms[0].table == table
    # A table mechanism is exact at composite d too: the law is that of its rows.
    expected = np.zeros((6, 6))
    expected[0, 0], expected[2, 3], expected[0, 5] = 0.625, 0.25, 0.125
    assert np.abs(law.dem_law(read) - expected).max() < 1e-15

    c = Circuit(2, 6)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, 1, pauli_probs={"X2,X3": 0.25, "X3Z,Z5": 0.125})
    c.add_gate("N1", 1, pauli_probs={"X3": 0.5})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    with pytest.raises(ValueError, match="prime dimension"):
        DetectorErrorModel.from_circuit(c)
    compiled = DetectorErrorModel.from_circuit(c, check_dimension_prime=False)
    assert tv(c, compiled) < TOLERANCE
    round_trip(compiled, tmp_path, check_dimension_prime=False)


HEADER = "DIMENSION 3\nDETECTORS 2\nOBSERVABLES 1\n"


@pytest.mark.parametrize("body,message", [
    ('DETECTOR D０ "label"', "line 4: expected DETECTOR"),
    ("LOGICAL_OBSERVABLE L⁰ label", "line 4: expected LOGICAL_OBSERVABLE"),
    ("ERROR(0.١) D0=1", "line 4: expected ERROR"),
    ("TABLE T0 2 1e-２:1,0", "line 4: bad table row"),
    ("ERROR(0.1) D0=1\nTABLE T0 2 0.5:1,0\n", "line 5: TABLE lines must come before the first ERROR line"),
    ("TABLE T0 2 0.5:1,0\nTABLE T0 2 0.5:1,0\n", "line 5: table T0 is given twice"),
    ("TABLE X0 2 0.5:1,0\n", "line 4: expected TABLE T<index>"),
    ("TABLE T0\n", "line 4: expected TABLE T<index>"),
    ("TABLE T0 two 0.5:1,0\n", "line 4: expected TABLE T<index>"),
    ("TABLE T0 0\n", "line 4: table T0 has 0 coordinates; a table has 2 .one qudit. or 4"),
    ("TABLE T0 3 0.5:1,0,0\n", "line 4: table T0 has 3 coordinates"),
    ("TABLE T0 100000000 0.1:1\n", "line 4: table T0 has 100000000 coordinates"),
    ("TABLE T0 " + "9" * 5000 + " 0.1:1\n", "line 4: table T0 has 99999999999999999999 coordinates;"),
    ("TABLE T0 4 0.5:" + "1," * 5000 + "1\n", "line 4: bad table row .{1,90}; expected <probability>:<c_1>,...,<c_4> "),
    ("TABLE T0 2 0.5:1\n", "line 4: bad table row '0.5:1'"),
    ("TABLE T0 2 0.5:1,0,0\n", "line 4: bad table row '0.5:1,0,0'"),
    ("TABLE T0 2 0.5\n", "line 4: bad table row '0.5'"),
    ("TABLE T0 2 half:1,0\n", "line 4: bad table row 'half:1,0'"),
    ("TABLE T0 2 0.5:1,-1\n", "line 4: bad table row '0.5:1,-1'"),
    ("TABLE T0 2 0.5:1,x\n", "line 4: bad table row '0.5:1,x'"),
    ("TABLE T0 2 0.5:1,3\n", "line 4: table T0: a coefficient is outside 0 .. 2"),
    ("TABLE T0 2 0.5:1,99999999999999999999999\n", "line 4: table T0: a coefficient is outside 0 .. 2"),
    ("TABLE T0 2 0.5:0,0\n", "line 4: table T0: row 0 of the table is the identity"),
    ("TABLE T0 2 0.0:1,0\n", "line 4: table T0: row 0 of the table has probability 0.0"),
    ("TABLE T0 2 nan:1,0\n", "line 4: table T0: row 0 of the table has probability nan"),
    ("TABLE T0 2 0.75:1,0 0.5:0,1\n", "line 4: table T0: the probabilities of the table sum to 1.25"),
    ("ERROR[T0] D0=1 | 0\n", "line 4: expected ERROR\\[<table>\\] with a table from an earlier TABLE line"),
    ("TABLE T0 2 0.5:1,0\nERROR[T1] D0=1 | 0\n", "line 5: expected ERROR\\[<table>\\]"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0 D0=1 | 0\n", "line 5: expected ERROR\\[<table>\\]"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0] D0=1\n", "line 5: table T0 has 2 coordinates, but the line has 1 generators"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0] D0=1 | 0 | 0\n", "line 5: table T0 has 2 coordinates, but the line has 3"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0] D0=1 | D5=1\n", "line 5: D5 is out of range"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0] D0=1 | 0 D1=1\n", "line 5: bad target '0'"),
    ("TABLE T0 2 0.5:1,0\nERROR[T0](0.5) D0=1 | 0\n", "line 5: bad target"),
])
def test_reader_refuses(body, message, tmp_path):
    path = tmp_path / "bad.dem"
    path.write_text(HEADER + body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        DetectorErrorModel.read_from_file(path)


def test_reader_accepts_what_a_person_might_write(tmp_path):
    path = tmp_path / "hand.dem"
    path.write_text(HEADER + "TABLE T7 2 1e-3:1,0   5E-1:02,1 # a comment\n"
                    "TABLE T3 2\n"
                    "ERROR[T7]   D0=1 D0=1 L0=-1 |   # empty second generator\n"
                    "ERROR[T7] 0|D1=3 D1=1\n"
                    "ERROR[T3] 0 | 0\n")
    dem = DetectorErrorModel.read_from_file(path)
    first, second, third = dem.mechanisms
    assert first.table is second.table and first.table.probabilities.tolist() == [0.001, 0.5]
    assert first.table.coefficients.tolist() == [[1, 0], [2, 1]]
    assert first.generators == [{0: 2, 2: 2}, {}] and first.source == "empty second generator"
    assert second.generators == [{}, {1: 1}]
    assert third.probability == 0.0 and third.table.num_alternatives == 0
    # Names are given again in order of first use.
    assert str(dem).splitlines()[3:5] == ["TABLE T0 2 0.001:1,0 0.5:2,1", "TABLE T1 2"]


@pytest.mark.parametrize("mechanism,message", [
    (ErrorMechanism(0.5, [{0: 1}], "short", PauliTable(2, [[1, 0]], [0.5])),
     r"mechanism 0 \(short\) has 1 generators, but its table has 2 coordinates"),
    (ErrorMechanism(0.25, [{0: 1}, {}], "other total", PauliTable(2, [[1, 0]], [0.5])),
     r"mechanism 0 \(other total\) has probability 0.25, but its table sums to 0.5"),
    (ErrorMechanism(0.5, [{0: 1}, {}], "big", PauliTable(2, [[1, 3]], [0.5])),
     r"mechanism 0 \(big\): row 0 of the table is \[1, 3\]"),
    (ErrorMechanism(0.5, [{0: 1}, {}], "", {(1, 0): 0.5}), "mechanism 0 has a table of type dict, not a PauliTable"),
])
def test_writing_refuses_a_table_mechanism_that_is_not_consistent(mechanism, message, tmp_path):
    dem = DetectorErrorModel(3, 1, 0, [mechanism])
    with pytest.raises(ValueError, match=message):
        str(dem)
    with pytest.raises(ValueError, match=message):
        dem.write_to_file(tmp_path / "never.dem")


def test_models_without_tables_are_written_as_before(tmp_path):
    dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 2: 2}, {1: 1}], "N1[d]@1:q0")], ["a", ""], ["o"])
    assert str(dem) == ('DIMENSION 3\nDETECTORS 2\nOBSERVABLES 1\nDETECTOR D0 "a"\nLOGICAL_OBSERVABLE L0 "o"\n'
                        "ERROR(0.1) D0=1 L0=2 | D1=1 # N1[d]@1:q0\n")
    path = tmp_path / "plain.dem"
    dem.write_to_file(path)
    text = path.read_text()
    assert "TABLE" not in text and text.count("\n#") == 5
    assert DetectorErrorModel.read_from_file(path) == dem


# --------------------------------------------------------------------------
# Refusals


def table_models():
    c = Circuit(2, 3)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N1", 0, prob=0.1)
    c.add_gate("N2", 0, 1, pauli_probs={"X,X": 0.25})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    dist = np.zeros(81)
    dist[0], dist[80] = 0.5, 0.5
    return [format_example(), DetectorErrorModel.from_circuit(c), DetectorErrorModel.from_circuit(prob_dist_circuit(3, dist))]


@pytest.mark.parametrize("index", range(3))
def test_to_lines_refuse_a_model_with_a_table_and_the_sampler_draws_it(index):
    dem = table_models()[index]
    which = next(i for i, m in enumerate(dem.mechanisms) if m.table is not None)
    detectors, observables = dem.sample(10, seed=1)
    assert detectors.shape == (10, dem.num_detectors) and observables.shape == (10, dem.num_observables)
    batch = dem.compile_sampler(seed=1).sample(10)
    assert (batch[0] == detectors).all() and (batch[1] == observables).all()
    for name, call in (("to_lines", dem.to_lines), ("to_lines", lambda: dem.to_lines(max_lines_per_mechanism=1)),
                       ("to_generator_lines", dem.to_generator_lines)):
        with pytest.raises(ValueError, match=f"^{name} does not support table mechanisms, and mechanism {which}"):
            call()


def test_generator_lines_do_not_read_a_table_as_a_subgroup():
    """X with probability 0.2 at d = 5 moves the detector by 1, never by 2, 3 or 4, so it has no line form."""
    c = Circuit(1, 5)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, pauli_probs={"X": 0.2})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    dem = DetectorErrorModel.from_circuit(c)
    assert law.dem_law(dem).tolist() == [0.8, 0.2, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match=r"to_generator_lines does not support table mechanisms.*N1@1:q0"):
        dem.to_generator_lines()


def test_refusals_name_the_gate_and_say_where_tables_come_from():
    dem = table_models()[1]
    with pytest.raises(ValueError, match=r"mechanism 1 \(N2@3:q0,q1\) is one.*pauli_probs.*prob_dist"):
        dem.to_lines()


def test_no_shots_and_the_other_methods_still_work_with_a_table():
    dem = table_models()[1]
    det, obs = dem.sample(0)
    assert det.shape == (0, 2) and obs.shape == (0, 0)
    assert [m.rank for m in dem.mechanisms] == [1, 4]
    dem.merge_lines()
    assert dem.mechanisms[1].table is not None
    assert copy.deepcopy(dem) == dem and pickle.loads(pickle.dumps(dem)) == dem


# --------------------------------------------------------------------------
# Large dimensions: the same code path, with checks that do not enumerate


def large_circuit(d, tables=True):
    """Two rounds of the two-check circuit with a noise gate after every gate, with large exponents."""
    one = {(1, 0): 1e-3, (d - 1, 0): 2e-3, (d // 2, d - 2): 5e-4, (0, d - 1): 1e-2, (d - 3, d // 3): 1e-4}
    two = {(0, 1, 0, d - 1): 2e-3, (d - 1, d - 2, 0, 0): 1e-4, (0, 0, 0, d // 2): 1e-4,
           (d // 2, d // 3, d // 5, d // 7): 3e-4, (1, 0, d - 1, 0): 1e-3, (d - 1, d - 1, d - 1, d - 1): 0.25}
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    positions = []

    def n1(qudits):
        positions.extend((len(c.operations) + k, (q,)) for k, q in enumerate(qudits))
        if tables:
            c.add_gate("N1", qudits, pauli_probs=one)
        else:
            c.add_gate("N1", qudits, noise_channel="d", prob=0.01)

    def n2(a, b):
        positions.append((len(c.operations), (a, b)))
        if tables:
            c.add_gate("N2", a, b, pauli_probs=two)
        else:
            c.add_gate("N2", a, b, prob=0.01)

    for r in range(2):
        n1([0, 1])
        for gate, a, b in (("CNOT", 0, 2), ("CNOT_INV", 1, 2)):
            c.add_gate(gate, a, b)
            n2(a, b)
        c.add_gate("H", 3)
        for a, b in ((3, 0), (3, 1)):
            c.add_gate("CNOT", a, b)
            n2(a, b)
        c.add_gate("H_INV", 3)
        n1([2, 3])
        c.add_gate("M", [2, 3])
        if r == 0:
            c.add_gate("DETECTOR", expr="rec[-2]")
        else:
            c.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
        c.add_gate("RESET", [2, 3])
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1] - rec[-4]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="2 * rec[-2] - 2 * rec[-1]")
    return c, positions, one, two


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_generators_are_the_unit_responses(d):
    start = time.perf_counter()
    circuit, positions, one, two = large_circuit(d)
    dem = DetectorErrorModel.from_circuit(circuit, merge=False)
    elapsed = time.perf_counter() - start
    # The same circuit with depolarizing gates in the same places takes the subgroup path.
    plain, plain_positions, _, _ = large_circuit(d, tables=False)
    assert plain_positions == positions
    reference = {loc.ir_index: loc for loc in compile_unit_responses(plain).locations}
    assert len(reference) == len(positions)

    by_source = {m.source: m for m in dem.mechanisms}
    seen = 0
    for position, qudits in positions:
        source = f"N1@{position}:q{qudits[0]}" if len(qudits) == 1 else f"N2@{position}:q{qudits[0]},q{qudits[1]}"
        responses = reference[position].responses
        mech = by_source.get(source)
        if mech is None:
            assert not any(responses)
            continue
        seen += 1
        # Positional generators: all the unit responses, the empty ones included.
        assert mech.generators == responses
        table = mech.table
        listed = one if len(qudits) == 1 else two
        assert table.coefficients.tolist() == [list(key) for key in sorted(listed)]
        assert table.probabilities.tolist() == [listed[key] for key in sorted(listed)]
        assert mech.probability == math.fsum(listed.values())
    assert seen == len(dem.mechanisms) >= 15
    assert len({id(m.table) for m in dem.mechanisms}) == 2
    assert elapsed < 5.0


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_rows_act_as_the_propagated_paulis(d):
    """
    Each row of each table, applied through the generators, is the change that the oracle's own
    propagator finds for that Pauli at that gate. Nothing is enumerated: the cost is the number of
    listed entries.
    """
    circuit, positions, one, two = large_circuit(d)
    dem = DetectorErrorModel.from_circuit(circuit)
    num_targets = dem.num_detectors + dem.num_observables
    by_source = {m.source: m for m in dem.mechanisms}
    checked = 0
    for position, qudits in positions:
        source = f"N1@{position}:q{qudits[0]}" if len(qudits) == 1 else f"N2@{position}:q{qudits[0]},q{qudits[1]}"
        mech = by_source.get(source)
        for key in (one if len(qudits) == 1 else two):
            fault = {q: (key[2 * j], key[2 * j + 1]) for j, q in enumerate(qudits)}
            expected = law.propagate_fault(circuit, position + 1, fault)
            if mech is None:
                assert not any(expected)
                continue
            shift = [0] * num_targets
            for coefficient, generator in zip(key, mech.generators):
                for target, value in generator.items():
                    shift[target] = (shift[target] + coefficient * value) % d
            assert tuple(shift) == expected
            checked += 1
    assert checked >= 80


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_round_trip(d, tmp_path):
    circuit, _, _, _ = large_circuit(d)
    start = time.perf_counter()
    for merge in (True, False):
        dem = DetectorErrorModel.from_circuit(circuit, merge=merge)
        read = round_trip(dem, tmp_path)
        assert len({id(m.table) for m in read.mechanisms if m.table is not None}) == 2
    assert time.perf_counter() - start < 5.0
    assert f"0.25:{d - 1},{d - 1},{d - 1},{d - 1}" in str(dem)


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_refusals_cost_nothing(d):
    dem = DetectorErrorModel.from_circuit(large_circuit(d)[0])
    start = time.perf_counter()
    with pytest.raises(ValueError, match="to_lines does not support table mechanisms"):
        dem.to_lines()
    with pytest.raises(ValueError, match="to_generator_lines does not support table mechanisms"):
        dem.to_generator_lines()
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_table_with_many_entries(d):
    """A table of 20000 listed Paulis costs its entries: nothing is expanded to d**2 or d**4."""
    rng = random.Random(d)
    entries = {}
    while len(entries) < 20000:
        entries[(rng.randrange(d), rng.randrange(1, d), rng.randrange(d), rng.randrange(d))] = 1e-6 * rng.random()
    c = Circuit(2, d)
    c.add_gate("RESET", [0, 1])
    c.add_gate("N2", 0, 1, pauli_probs=entries)
    c.add_gate("N2", 1, 0, pauli_probs=c.operations[-1].params["pauli_probs"])
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    start = time.perf_counter()
    dem = DetectorErrorModel.from_circuit(c)
    text = str(dem)
    elapsed = time.perf_counter() - start
    first, second = dem.mechanisms
    assert first.table is second.table and first.table.num_alternatives == 20000
    assert first.table.coefficients.nbytes == 20000 * 4 * 8
    assert first.table.coefficients.tolist() == [list(key) for key in sorted(entries)]
    assert first.generators == [{0: 1}, {}, {1: 1}, {}] and second.generators == [{1: 1}, {}, {0: 1}, {}]
    assert text.count("TABLE ") == 1
    assert elapsed < 5.0


# --------------------------------------------------------------------------
# Compile cost


def chain_circuit(d, rounds, tables, n=8):
    """A repetition code memory circuit with noise after every gate: about 7 * n gates per round."""
    one = {(1, 0): 1e-3, (2 % d, 1): 5e-4, (0, 1): 1e-2}
    two = {(0, 1, 0, 1): 2e-3, (1, 0, 0, 0): 1e-4, (1, 1, 1, 1): 1e-4, (0, 0, 1, 0): 1e-3}
    c = Circuit(2 * n - 1, d)
    c.add_gate("RESET", list(range(2 * n - 1)))
    for r in range(rounds):
        if tables:
            c.add_gate("N1", list(range(n)), pauli_probs=one)
        else:
            c.add_gate("N1", list(range(n)), prob=0.01)
        for i in range(n - 1):
            for gate, a in (("CNOT", i), ("CNOT_INV", i + 1)):
                c.add_gate(gate, a, n + i)
                if tables:
                    c.add_gate("N2", a, n + i, pauli_probs=two)
                else:
                    c.add_gate("N2", a, n + i, prob=0.002)
        c.add_gate("M", list(range(n, 2 * n - 1)))
        for i in range(n - 1):
            c.add_gate("DETECTOR", expr=f"rec[{-(n - 1) + i}]" + (f" - rec[{-2 * (n - 1) + i}]" if r else ""))
        c.add_gate("RESET", list(range(n, 2 * n - 1)))
    c.add_gate("M", list(range(n)))
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def test_chain_circuit_law_small():
    """The circuit of the cost sweep is checked against the oracle at a size the oracle can hold."""
    for d, rounds in ((2, 3), (3, 2)):
        c = chain_circuit(d, rounds, tables=True, n=3)
        assert tv(c, DetectorErrorModel.from_circuit(c)) < TOLERANCE


def _best_times(small, large, ratio, limit, rounds=11, batches=4):
    """
    The best time of each circuit over `rounds` rounds of one call each, so that a slow phase of the machine hits both.

    A batch whose exponent is not below `limit` is followed by another after a pause, as a stall can outlast
    one batch; the best times are kept. A quadratic step fails every batch.
    """
    best = [math.inf, math.inf]
    for batch in range(batches):
        if batch:
            time.sleep(1)
        for _ in range(rounds):
            for i, circuit in enumerate((small, large)):
                start = time.perf_counter()
                DetectorErrorModel.from_circuit(circuit)
                best[i] = min(best[i], time.perf_counter() - start)
        if math.log(best[1] / best[0]) / math.log(ratio) < limit:
            break
    return best


@pytest.mark.parametrize("tables", [True, False])
@pytest.mark.parametrize("d", [3, 2147483629])
def test_compile_time_is_near_linear_in_the_circuit_size(tables, d):
    """
    Eight times the rounds takes about eight times as long, with tables and without.

    The fitted exponent of the time against the number of gates must stay
    below 1.35. A quadratic step would give 2.
    """
    small, large = chain_circuit(d, 60, tables), chain_circuit(d, 480, tables)
    DetectorErrorModel.from_circuit(chain_circuit(d, 2, tables))      # compile the kernels first
    ratio = len(large.operations) / len(small.operations)
    t_small, t_large = _best_times(small, large, ratio, 1.35)
    exponent = math.log(t_large / t_small) / math.log(ratio)
    assert exponent < 1.35, (t_small, t_large, exponent)
    if tables:
        dem = DetectorErrorModel.from_circuit(large)
        assert len({id(m.table) for m in dem.mechanisms if m.table is not None}) == 2
        assert sum(m.table is not None for m in dem.mechanisms) > 5000
