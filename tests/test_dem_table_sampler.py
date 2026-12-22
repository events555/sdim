"""
Tests of the DEM sampler on table mechanisms, the exact form of a general Pauli channel.

`DetectorErrorModel.sample` and `compile_sampler` draw a table mechanism with
the total of its table and then one row from the table's alias table. These
tests check the alias table by exact arithmetic, the sampled law against the
law oracle in tests/_law.py at q = 2, 3 and 5, the frame simulator against the
DEM sampler, the q = 2 law against stim, and the same code path at large q
with checks that do not enumerate anything.
"""

import hashlib
import itertools
import math
import random
import time
from fractions import Fraction

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
import sdim.dem as dem_module

from . import _law as law
from tests._streams import dem_chain_only, dem_default_only

LARGE_PRIMES = [65537, 1000003, 2147483629]
TWO_64 = 1 << 64


# --------------------------------------------------------------------------
# The alias table


def alias_law(table):
    """The exact law of the rows that the alias table draws, as Fractions."""
    keep, alias = table.alias_table()
    n = len(keep)
    mass = [Fraction(0)] * n
    for i, (k, a) in enumerate(zip(keep.tolist(), alias.tolist())):
        if a == i:
            mass[i] += Fraction(1, n)
        else:
            mass[i] += Fraction(k, TWO_64) / n
            mass[a] += (1 - Fraction(k, TWO_64)) / n
    return mass


@pytest.mark.parametrize("probabilities", [
    [0.3],
    [1.0],
    [0.25, 0.5],
    [0.1, 0.1, 0.1, 0.1],
    [1e-3, 1e-3, 1e-2, 5e-4],
    [0.5, 1e-9, 0.25, 1e-12, 0.2],
    [1e-300, 1e-20, 0.5],
    [5e-324, 0.9],
    [2.0 ** -70, 0.5, 0.25],
    [0.01 * (k + 1) for k in range(37)],
])
def test_alias_table_draws_the_conditional_law(probabilities):
    table = PauliTable(2, [[1 + k, 0] for k in range(len(probabilities))], probabilities)
    keep, alias = table.alias_table()
    assert keep.dtype == np.uint64 and alias.dtype == np.int64
    assert keep.shape == alias.shape == (len(probabilities),)
    assert not keep.flags.writeable and not alias.flags.writeable
    assert ((alias >= 0) & (alias < len(probabilities))).all()
    mass = alias_law(table)
    assert sum(mass) == 1
    total = sum(Fraction(p) for p in probabilities)
    for p, m in zip(probabilities, mass):
        assert m > 0, "every row can be drawn"
        assert abs(m - Fraction(p) / total) <= Fraction(1, 10 ** 15)
    assert table.alias_table() is table.alias_table()


def test_alias_table_of_one_row_always_keeps_it():
    keep, alias = PauliTable(4, [[1, 2, 3, 4]], [1e-9]).alias_table()
    assert alias.tolist() == [0]


def test_alias_table_of_100000_rows_is_exact_and_linear():
    rng = np.random.default_rng(5)
    n = 10 ** 5
    probabilities = rng.random(n) ** 6 / n + 1e-300
    table = PauliTable(2, np.column_stack([np.arange(1, n + 1), np.zeros(n, dtype=np.int64)]), probabilities)
    table.alias_table()   # compiles the kernel on a first run
    start = time.perf_counter()
    keep, alias = PauliTable(2, table.coefficients, probabilities).alias_table()
    assert time.perf_counter() - start < 1.0
    own = np.arange(n) == alias
    kept = np.where(own, 1.0, keep / 2.0 ** 64)
    mass = kept.copy()
    np.add.at(mass, alias[~own], 1.0 - kept[~own])
    mass /= n
    assert (keep > 0).all()
    assert (mass > 0).all()
    assert abs(mass.sum() - 1.0) < 1e-12
    assert np.abs(mass - probabilities / math.fsum(probabilities.tolist())).max() < 1e-15


def test_alias_table_draws_tiny_rows_at_their_rate():
    """A row of conditional probability 1e-4 among 10**5 shots of a table that always fires."""
    table = PauliTable(2, [[1, 0], [2, 0], [3, 0]], [0.6, 0.4 - 4e-4, 4e-4])
    dem = DetectorErrorModel(5, 1, 0, [ErrorMechanism(table.probability, [{0: 1}, {}], table=table)])
    det, _ = dem.sample(4_000_000, seed=8)
    counts = np.bincount(det[:, 0], minlength=5)
    assert counts[0] == counts[4] == 0
    for value, p in ((1, 0.6), (2, 0.4 - 4e-4), (3, 4e-4)):
        sigma = math.sqrt(4_000_000 * p * (1 - p))
        assert abs(counts[value] - 4_000_000 * p) < 5 * sigma


@pytest.mark.parametrize("rows, probabilities", [([], []), ([[1, 0]], [0.0]), ([[1, 0]], [math.nan]),
                                                 ([[1, 0], [0, 1]], [0.5, -0.1]), ([[1, 0]], [math.inf])])
def test_alias_table_refuses_a_table_it_cannot_normalise(rows, probabilities):
    with pytest.raises(ValueError, match="alias table"):
        PauliTable(2, rows, probabilities).alias_table()


# --------------------------------------------------------------------------
# The sampled law against the oracle, q = 2, 3, 5


def mixed_circuit(d):
    """
    Two data qudits and a check, with table gates mixed with the old noise forms.

    It has a table with X and not X**2, a table shared by two gates, rows
    that shift nothing (Z before a Z measurement, and an N2 row whose two X
    faults cancel on the detector), a gate with empty generators, and an
    N2 prob_dist.
    """
    x_only = {"X": 0.06, "Z": 0.11} if d == 2 else {"X": 0.06, "XZ2": 0.03, "Z": 0.11}
    two = {(1, 0, d - 1, 0): 0.04, (0, 1, 0, 1): 0.05, (1, 1, 0, 0): 0.02, (0, 0, 1, 0): 0.03}
    dist = np.zeros(d ** 4)
    dist[0] = 0.9
    dist[d ** 3] = 0.06          # X on the first qudit
    dist[1 + d ** 2] = 0.04      # Z on both
    c = Circuit(3, d)
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("N1", [0, 1], pauli_probs=x_only)
    c.add_gate("N1", 0, noise_channel="d", prob=0.05)
    c.add_gate("N2", 0, 1, pauli_probs=two)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("N2", 0, 2, prob=0.04)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 2, prob_dist=dist)
    c.add_gate("N1", 2, pauli_probs=x_only)
    c.add_gate("N1", 1, noise_channel="f", prob=0.03)
    c.add_gate("M", 2)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("N1", 2, pauli_probs={"Z": 0.2})
    c.add_gate("N1", 0, noise_channel="p", prob=0.07)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1] - rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("d", [2, 3, 5])
def test_sampled_law_matches_the_oracle(d):
    circuit = mixed_circuit(d)
    dem = DetectorErrorModel.from_circuit(circuit)
    tables = [m for m in dem.mechanisms if m.table is not None]
    assert len(tables) >= 5 and len({id(m.table) for m in tables}) < len(tables)
    assert any(not g for m in tables for g in m.generators)
    assert any(len(m.generators) != 0 and m.table is None for m in dem.mechanisms)
    exact = law.dem_law(dem)
    assert law.total_variation(exact, law.circuit_law(circuit)) < 1e-12
    det, obs = dem.sample(4_000_000, seed=d)
    result = law.chi_square_test(det, obs, exact)
    assert result.passed, result
    assert result.impossible == 0


@pytest.mark.parametrize("d", [3, 5])
def test_x_listed_without_x_squared_is_never_x_squared(d):
    c = Circuit(1, d)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, pauli_probs={"X": 0.2})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    det, _ = DetectorErrorModel.from_circuit(c).sample(1_000_000, seed=1)
    counts = np.bincount(det[:, 0], minlength=d)
    assert counts[2:].sum() == 0
    assert abs(counts[1] - 200_000) < 5 * math.sqrt(1_000_000 * 0.2 * 0.8)


def test_a_law_that_is_two_percent_off_on_one_gate_fails():
    """The power of the comparison: the same samples against a table with 0.02 moved between two rows."""
    def model(p):
        table = PauliTable(2, [[1, 0], [2, 0], [0, 1]], [p, 0.15 - p, 0.1])
        other = PauliTable(2, [[1, 1]], [0.3])
        return DetectorErrorModel(3, 2, 0, [ErrorMechanism(table.probability, [{0: 1}, {1: 1}], table=table),
                                            ErrorMechanism(0.3, [{0: 1, 1: 2}, {1: 1}], table=other),
                                            ErrorMechanism(0.2, [{0: 1}, {1: 1}])])
    det, obs = model(0.05).sample(2_000_000, seed=4)
    assert law.chi_square_test(det, obs, law.dem_law(model(0.05))).passed
    assert not law.chi_square_test(det, obs, law.dem_law(model(0.07))).passed


def hand_model(d, shared=True):
    """Tables of 1, 2 and 6 rows, one always firing, one with an empty generator, next to subgroup mechanisms."""
    def table_a():
        return PauliTable(2, [[1, 0], [d - 1, 1], [0, 1], [1, 1], [d - 1, 0], [1, d - 1]],
                          [0.05, 0.02, 0.1, 0.01, 0.04, 0.03])
    a = table_a()
    b = PauliTable(4, [[1, 0, d - 1, 1], [0, 1, 1, 0]], [0.5, 0.5])
    one = PauliTable(2, [[1, 1]], [0.3])
    mechanisms = [
        ErrorMechanism(a.probability, [{0: 1, 2: 1}, {1: 1}], table=a),
        ErrorMechanism(0.1, [{0: 1}, {1: 1, 2: d - 1}]),
        ErrorMechanism(1.0, [{0: 1}, {1: 1}, {0: 1}, {}], table=b),
        ErrorMechanism(a.probability, [{1: d - 1}, {}], table=a if shared else table_a()),
        ErrorMechanism(0.3, [{2: 1}, {0: 1, 1: 1}], table=one),
        ErrorMechanism(0.25, [{2: 1}]),
        ErrorMechanism(a.probability, [{}, {}], table=a),
    ]
    return DetectorErrorModel(d, 2, 1, mechanisms)


@pytest.mark.parametrize("d", [2, 3, 4, 5])
def test_hand_built_tables_match_the_oracle(d):
    dem = hand_model(d)
    det, obs = dem.sample(2_000_000, seed=17)
    result = law.chi_square_test(det, obs, law.dem_law(dem))
    assert result.passed, result


@pytest.mark.parametrize("d", [3, 5])
def test_fault_count_sampling_draws_the_rows_of_a_table(d):
    """Given that exactly one mechanism fires, the law is the mixture of the single firings by their odds."""
    a = PauliTable(2, [[1, 0], [2, 1], [0, 2]], [0.1, 0.05, 0.05])
    b = PauliTable(2, [[1, 1]], [0.3])
    mechanisms = [ErrorMechanism(0.2, [{0: 1}, {1: 1}], table=a), ErrorMechanism(0.3, [{0: 2}, {1: 1}], table=b),
                  ErrorMechanism(0.1, [{1: 1}])]
    dem = DetectorErrorModel(d, 2, 0, mechanisms)
    odds = [m.probability / (1 - m.probability) for m in mechanisms]
    exact = np.zeros((d, d))
    for m, weight in zip(mechanisms, odds):
        single = law.dem_law(DetectorErrorModel(d, 2, 0, [ErrorMechanism(1.0, m.generators, table=None)
                                                          if m.table is None else
                                                          ErrorMechanism(1.0, m.generators, table=PauliTable(
                                                              2, m.table.coefficients,
                                                              m.table.probabilities / m.table.probability))]))
        exact += weight / sum(odds) * single
    det, obs = dem.compile_sampler(seed=2).sample_with_fault_count(1, 1_000_000)
    result = law.chi_square_test(det, obs, exact)
    assert result.passed, result


# --------------------------------------------------------------------------
# The frame simulator against the DEM sampler


def repetition_circuit(d):
    """Two rounds of a three-qudit repetition code with table noise on every qudit and after every CNOT."""
    one = {"X": 0.03, "Z": 0.05} if d == 2 else {"X": 0.03, "X2": 0.01, "Z": 0.05, "XZ": 0.02}
    two = {(1, 0, 1, 0): 0.02, (0, 1, 0, 0): 0.03, (1, 0, 0, 1): 0.01, (d - 1, 0, 0, 0): 0.02}
    c = Circuit(5, d)
    c.add_gate("RESET", [0, 1, 2, 3, 4])
    for r in range(2):
        c.add_gate("N1", [0, 2, 4], pauli_probs=one)
        for a, b in ((0, 1), (2, 3)):
            c.add_gate("CNOT", a, b)
            c.add_gate("N2", a, b, pauli_probs=two)
        for a, b in ((2, 1), (4, 3)):
            c.add_gate("CNOT_INV", a, b)
            c.add_gate("N2", a, b, pauli_probs=two)
        c.add_gate("N1", [1, 3], noise_channel="f", prob=0.02)
        c.add_gate("M", [1, 3])
        if r == 0:
            c.add_gate("DETECTOR", expr="rec[-2]")
            c.add_gate("DETECTOR", expr="rec[-1]")
        else:
            c.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
        c.add_gate("RESET", [1, 3])
    c.add_gate("M", [0, 2, 4])
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2] - rec[-5]")
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1] - rec[-4]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3]")
    return c


@pytest.mark.parametrize("d", [2, 3])
def test_frame_simulator_and_dem_sampler_have_the_same_detector_statistics(d):
    circuit = repetition_circuit(d)
    dem = DetectorErrorModel.from_circuit(circuit)
    exact = law.dem_law(dem)
    shots = 300_000
    random.seed(d)
    np.random.seed(d)
    _, (frame_det, frame_obs) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
    frame_det, frame_obs = np.ascontiguousarray(frame_det.T), np.ascontiguousarray(frame_obs.T)
    det, obs = dem.sample(shots, seed=d)
    assert frame_det.shape == det.shape and frame_obs.shape == obs.shape
    for sampled in ((frame_det, frame_obs), (det, obs)):
        result = law.chi_square_test(*sampled, exact)
        assert result.passed, result
    # The two samples against each other, one target at a time.
    both = (np.hstack([frame_det, frame_obs]), np.hstack([det, obs]))
    for target in range(both[0].shape[1]):
        counts = [np.bincount(values[:, target], minlength=d) for values in both]
        pooled = (counts[0] + counts[1]) / (2 * shots)
        for value in range(d):
            sigma = math.sqrt(2 * shots * pooled[value] * (1 - pooled[value])) + 1.0
            assert abs(int(counts[0][value]) - int(counts[1][value])) < 5.5 * sigma


# --------------------------------------------------------------------------
# q = 2 against stim

PAULIS = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
PAIRS = ["".join(p) for p in itertools.product("IXYZ", repeat=2)][1:]


def qubit_circuits(one, two):
    """The same q = 2 circuit for sdim and stim, with PAULI_CHANNEL_1 `one` and PAULI_CHANNEL_2 `two`."""
    c = Circuit(4, 2)
    lines = []

    def gate(name, stim_name, *qubits):
        c.add_gate(name, *qubits)
        lines.append(f"{stim_name} {' '.join(map(str, qubits))}")

    def n1(q):
        if one:
            c.add_gate("N1", q, pauli_probs={PAULIS[k]: p for k, p in one.items()})
            lines.append(f"PAULI_CHANNEL_1({one.get('X', 0)},{one.get('Y', 0)},{one.get('Z', 0)}) {q}")

    def n2(a, b):
        if two:
            c.add_gate("N2", a, b, pauli_probs={PAULIS[k[0]] + PAULIS[k[1]]: p for k, p in two.items()})
            lines.append(f"PAULI_CHANNEL_2({','.join(str(two.get(k, 0)) for k in PAIRS)}) {a} {b}")

    c.add_gate("RESET", [0, 1, 2, 3])
    lines.append("R 0 1 2 3")
    gate("H", "H", 0)
    n1(0)
    gate("CNOT", "CX", 0, 1)
    n2(0, 1)
    gate("CNOT", "CX", 0, 2)
    n2(0, 2)
    gate("CNOT", "CX", 1, 3)
    n1(1)
    gate("CNOT", "CX", 2, 3)
    n2(2, 3)
    n1(3)
    c.add_gate("M", 3)
    lines.append("M 3")
    c.add_gate("DETECTOR", expr="rec[-1]")
    lines.append("DETECTOR rec[-1]")
    gate("CNOT", "CX", 0, 1)
    gate("CNOT", "CX", 0, 2)
    n2(1, 2)
    gate("H", "H", 0)
    n1(0)
    c.add_gate("M", [0, 1, 2])
    lines.append("M 0 1 2")
    for k, expr in enumerate(("rec[-3]", "rec[-2]", "rec[-1]")):
        c.add_gate("DETECTOR", expr=expr)
        lines.append(f"DETECTOR {expr}")
    return c, "\n".join(lines)


def stim_dem_law(stim_dem, num_targets):
    """The exact law of a stim DEM without loops: the convolution of its independent flips."""
    out = np.zeros((2,) * num_targets)
    out[(0,) * num_targets] = 1.0
    for instruction in stim_dem:
        if instruction.type != "error":
            continue
        p = instruction.args_copy()[0]
        axes = [t.val for t in instruction.targets_copy() if t.is_relative_detector_id()]
        assert len(axes) == len(instruction.targets_copy())
        out = (1 - p) * out + p * np.flip(out, axis=tuple(axes))
    return out


@pytest.mark.parametrize("one, two", [
    ({"X": 0.1}, {"XX": 0.07}),
    ({"Z": 0.2}, {"ZI": 0.05}),
    ({"Y": 0.15}, {"YZ": 0.11}),
    ({"X": 0.02}, {"IX": 0.3}),
])
def test_law_equals_the_law_of_stims_dem_for_channels_stim_takes_exactly(one, two):
    stim = pytest.importorskip("stim")
    circuit, text = qubit_circuits(one, two)
    dem = DetectorErrorModel.from_circuit(circuit)
    assert sum(m.table is not None for m in dem.mechanisms) >= 5
    stim_law = stim_dem_law(stim.Circuit(text).detector_error_model(), 4)
    assert law.total_variation(law.dem_law(dem), stim_law) < 1e-12
    det, obs = dem.sample(2_000_000, seed=6)
    assert law.chi_square_test(det, obs, stim_law).passed


@pytest.mark.parametrize("one, two", [
    ({"X": 0.05, "Y": 0.02, "Z": 0.1}, {"XX": 0.03, "ZI": 0.04, "YZ": 0.02, "IX": 0.05}),
    ({"X": 0.2, "Z": 0.2}, {k: 0.01 for k in PAIRS}),
])
def test_samples_match_stims_circuit_sampler_for_channels_stims_dem_refuses(one, two):
    """stim builds no exact DEM for these channels, so its circuit samples are compared with the exact law."""
    stim = pytest.importorskip("stim")
    circuit, text = qubit_circuits(one, two)
    stim_circuit = stim.Circuit(text)
    with pytest.raises(ValueError, match="approximate_disjoint_errors"):
        stim_circuit.detector_error_model()
    dem = DetectorErrorModel.from_circuit(circuit)
    exact = law.dem_law(dem)
    shots = 2_000_000
    stim_det = stim_circuit.compile_detector_sampler(seed=3).sample(shots).astype(np.int64)
    det, obs = dem.sample(shots, seed=3)
    for sampled in (stim_det, det):
        result = law.chi_square_test(sampled, None, exact)
        assert result.passed, result
    counts = [np.bincount(values @ (1 << np.arange(4)), minlength=16) for values in (stim_det, det)]
    pooled = (counts[0] + counts[1]) / (2 * shots)
    sigma = np.sqrt(2 * shots * pooled * (1 - pooled)) + 1.0
    assert (np.abs(counts[0] - counts[1]) < 5.5 * sigma).all()


# --------------------------------------------------------------------------
# Large q, without enumeration


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


@dem_chain_only
@pytest.mark.parametrize("d", [4, 65537, 2147483629])
def test_constant_table_draw_keeps_block_continuation_without_residue_walk(d, monkeypatch):
    from sdim import _backend, dem_chain

    table = PauliTable(2, [[d - 1, 2]], [1.0])
    model = DetectorErrorModel(d, 1, 1, [
        ErrorMechanism(1.0, [{0: d - 1}, {1: 1}], table=table),
        ErrorMechanism(1.0, [{1: 1}, {0: 1}], table=table),
    ])
    with _backend._without_native():
        sampler = model.compile_sampler(seed=19, dtype="auto")
        with monkeypatch.context() as patch:
            patch.setattr(dem_chain, "_walk_residues", lambda *args: pytest.fail("constant table used random walk"))
            det, obs = sampler.sample(257)
        assert (det == 3).all() and (obs == 1).all()
        det, obs, fired = sampler.sample(256, return_fired=True)
        assert (det == 3).all() and (obs == 1).all()
        np.testing.assert_array_equal(np.diff(fired.offsets), 2)


@dem_chain_only
def test_single_table_draw_keeps_the_general_walk_stream(monkeypatch):
    from sdim import _backend, dem_chain

    def unexpected(*args):
        pytest.fail("single small table should not need general residue entries")

    def sample():
        table = PauliTable(2, [[65536, 3], [7, 1]], [0.25, 0.5])
        model = DetectorErrorModel(65537, 1, 1, [ErrorMechanism(0.75, [{0: 2}, {1: 5}], table=table)])
        return model.sample(513, seed=191, dtype="auto")

    with _backend._without_native():
        with monkeypatch.context() as patch:
            patch.setattr(dem_chain, "_qn_arrays", unexpected)
            det, obs = sample()
        monkeypatch.setattr(dem_chain.ChainWalk, "_small_table_rows", lambda self, dtype: None)
        expected_det, expected_obs = sample()
    np.testing.assert_array_equal(det, expected_det)
    np.testing.assert_array_equal(obs, expected_obs)
    assert set(zip(det[:, 0], obs[:, 0])) == {(0, 0), (65535, 15), (14, 5)}


@pytest.mark.parametrize("d", LARGE_PRIMES + [4, 2 ** 31 - 2])
def test_one_row_with_probability_one_adds_exactly_its_combination(d):
    rng = np.random.default_rng(d % 9973)
    num_targets = 12
    expected = [0] * num_targets
    mechanisms = []
    for _ in range(40):
        coords = int(rng.choice([2, 4]))
        row = [int(rng.integers(0, d)) for _ in range(coords)]
        row[0] = max(row[0], 1)
        generators = []
        for j in range(coords):
            size = int(rng.integers(0, 4))
            generator = {int(t): int(rng.integers(1, d)) for t in rng.choice(num_targets, size=size, replace=False)}
            generators.append(generator)
            for t, v in generator.items():
                expected[t] = (expected[t] + row[j] * v) % d
        mechanisms.append(ErrorMechanism(1.0, generators, table=PauliTable(coords, [row], [1.0])))
    mechanisms.append(ErrorMechanism(1.0, [{0: d - 1}, {11: d - 1}], table=PauliTable(2, [[d - 1, d - 1]], [1.0])))
    expected[0] = (expected[0] + (d - 1) * (d - 1)) % d
    expected[11] = (expected[11] + (d - 1) * (d - 1)) % d
    dem = DetectorErrorModel(d, 9, 3, mechanisms)
    start = time.perf_counter()
    det, obs = dem.sample(1000, seed=1)
    assert time.perf_counter() - start < 5.0
    assert (np.hstack([det, obs]) == np.array(expected, dtype=np.int64)).all()
    narrow = dem.sample(1000, seed=1, dtype="auto")
    assert (narrow[0] == det).all() and (narrow[1] == obs).all()


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_two_rows_give_exactly_the_two_listed_shifts(d):
    table = PauliTable(2, [[d - 1, 5], [3, 0]], [0.25, 0.5])
    dem = DetectorErrorModel(d, 2, 1, [ErrorMechanism(0.75, [{0: d - 2, 2: 7}, {1: d - 11}], table=table)])
    shots = 400_000
    start = time.perf_counter()
    det, obs = dem.sample(shots, seed=d)
    assert time.perf_counter() - start < 5.0
    rows, counts = np.unique(np.hstack([det, obs]), axis=0, return_counts=True)
    seen = {tuple(row): int(count) for row, count in zip(rows.tolist(), counts.tolist())}
    first = ((d - 1) * (d - 2) % d, 5 * (d - 11) % d, (d - 1) * 7 % d)
    second = (3 * (d - 2) % d, 0, 21)
    assert set(seen) == {(0, 0, 0), first, second}
    for outcome, p in (((0, 0, 0), 0.25), (first, 0.25), (second, 0.5)):
        assert abs(seen[outcome] - shots * p) < 5 * math.sqrt(shots * p * (1 - p))


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_equal_tables_copied_draw_the_same_stream_as_one_shared_table(d):
    shared, copied = hand_model(d, shared=True), hand_model(d, shared=False)
    assert copied.mechanisms[0].table is not copied.mechanisms[3].table
    assert digest(*shared.sample(5000, seed=3)) == digest(*copied.sample(5000, seed=3))
    arrays = copied._table_arrays()
    assert len(arrays[1]) == 3, "equal tables are packed once"


@pytest.mark.parametrize("d", [3] + LARGE_PRIMES)
def test_compiled_batches_equal_one_sample_call_in_every_dtype(d):
    dem = hand_model(d)
    det, obs = dem.sample(1500, seed=[7, 1])
    assert det.dtype == np.int64
    dtypes = [np.int64, "auto", np.uint32] + ([np.uint8, np.int8] if d < 128 else [])
    for dtype in dtypes:
        sampler = dem.compile_sampler(seed=[7, 1], dtype=dtype)
        parts = [sampler.sample(n) for n in (1, 255, 300, 700, 244)]
        assert (np.concatenate([p[0] for p in parts]) == det).all()
        assert (np.concatenate([p[1] for p in parts]) == obs).all()
        whole = dem.sample(1500, seed=[7, 1], dtype=dtype)
        assert whole[0].dtype == parts[0][0].dtype
        assert (whole[0] == det).all() and (whole[1] == obs).all()


@pytest.mark.parametrize("threads", [2, 4])
def test_threads_do_not_change_the_samples_of_a_table_model(monkeypatch, threads):
    """One call on one thread against compiled batches on several, one batch above the parallel threshold.
    The small batches (1000 and 7 shots) run on one thread, whether they reach `_run_tasks` (numba) or not
    (the native walk runs a one-task call without it), so the threads of each call are recorded."""
    dem = hand_model(1000003)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    whole = dem.sample(300_000, seed=5)
    used = []

    def run_tasks(task, n_tasks, n_threads):
        used[-1].append(n_threads)
        return real_run_tasks(task, n_tasks, n_threads)

    real_run_tasks = dem_module._run_tasks
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_run_tasks", run_tasks)
    sampler = dem.compile_sampler(seed=5)
    parts = []
    for n in (1000, 250_000, 7, 48_993):
        used.append([])
        parts.append(sampler.sample(n))
    assert max(used[0] + used[2], default=1) == 1, used
    assert threads in used[1] and set(sum(used, [])) <= {1, threads}, used
    assert (np.concatenate([p[0] for p in parts]) == whole[0]).all()
    assert (np.concatenate([p[1] for p in parts]) == whole[1]).all()
    used.append([])
    again = dem.sample(300_000, seed=5)
    assert used[-1] and used[-1][-1] == threads, used
    assert (again[0] == whole[0]).all() and (again[1] == whole[1]).all()


def large_circuit(d):
    """Two checks on two data qudits, with table gates that list large exponents."""
    one = {(1, 0): 1e-3, (d - 1, 0): 2e-3, (d // 2, d - 2): 5e-4, (0, d - 1): 1e-2, (d - 3, d // 3): 1e-4}
    two = {(0, 1, 0, d - 1): 2e-3, (d - 1, d - 2, 0, 0): 1e-4, (0, 0, 0, d // 2): 1e-4,
           (d // 2, d // 3, d // 5, d // 7): 3e-4, (1, 0, d - 1, 0): 1e-3, (d - 1, d - 1, d - 1, d - 1): 0.25}
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    for r in range(2):
        c.add_gate("N1", [0, 1], pauli_probs=one)
        for gate, a, b in (("CNOT", 0, 2), ("CNOT_INV", 1, 2)):
            c.add_gate(gate, a, b)
            c.add_gate("N2", a, b, pauli_probs=two)
        c.add_gate("N1", [2, 3], pauli_probs=one)
        c.add_gate("N1", 2, noise_channel="d", prob=0.01)
        c.add_gate("M", [2, 3])
        c.add_gate("DETECTOR", expr="rec[-2]" if r == 0 else "rec[-2] - rec[-4]")
        c.add_gate("RESET", [2, 3])
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2] - rec[-1] - rec[-4]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="2 * rec[-2] - 2 * rec[-1]")
    return c


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_large_dimension_circuit_samples_in_seconds_and_fires_at_the_listed_rate(d):
    circuit = large_circuit(d)
    dem = DetectorErrorModel.from_circuit(circuit)
    assert sum(m.table is not None for m in dem.mechanisms) == 10
    shots = 200_000
    start = time.perf_counter()
    det, obs = dem.sample(shots, seed=1)
    assert time.perf_counter() - start < 5.0
    assert det.min() >= 0 and det.max() < d and obs.min() >= 0 and obs.max() < d
    # The N1 gates on qudit 3 reach no detector and give no mechanism. A row counts when a coordinate that a
    # generator answers is not zero.
    quiet = 1.0
    for m in dem.mechanisms:
        if m.table is None:
            quiet *= 1 - m.probability * (1 - 1 / d)
            continue
        moved = math.fsum(p for row, p in zip(m.table.coefficients.tolist(), m.table.probabilities.tolist())
                          if any(c and g for c, g in zip(row, m.generators)))
        quiet *= 1 - moved
    # Rows of one mechanism never cancel here unless all their seen coordinates are zero, and two mechanisms
    # cancel with probability of order 1/q, so P(all targets zero) is the product above up to 1e-4.
    zero = int((~np.hstack([det, obs]).any(axis=1)).sum())
    assert abs(zero - shots * quiet) < 5 * math.sqrt(shots * quiet * (1 - quiet)) + 1e-4 * shots


# --------------------------------------------------------------------------
# What the packing checks, and what it leaves alone


def test_models_without_tables_pack_no_table_arrays():
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}])])
    assert dem._table_arrays() is None


def test_a_table_mechanism_without_entries_draws_nothing():
    """It is left out like a subgroup mechanism without entries, so the others keep their stream."""
    table = PauliTable(2, [[1, 0], [0, 1]], [0.2, 0.3])
    rest = [ErrorMechanism(0.3, [{0: 1}, {1: 2}]), ErrorMechanism(0.5, [{0: 1}, {1: 1}], table=table)]
    plain = DetectorErrorModel(5, 2, 0, rest)
    padded = DetectorErrorModel(5, 2, 0, [ErrorMechanism(0.5, [{}, {}], table=table)] + rest
                                + [ErrorMechanism(0.0, [{0: 1}, {}], table=PauliTable(2, [], []))])
    assert digest(*plain.sample(3000, seed=2)) == digest(*padded.sample(3000, seed=2))


@pytest.mark.parametrize("mechanism, message", [
    (ErrorMechanism(0.4, [{0: 1}, {}], table=PauliTable(2, [[1, 0]], [0.5])), "its table sums to 0.5"),
    (ErrorMechanism(0.5, [{0: 1}], table=PauliTable(2, [[1, 0]], [0.5])), "1 generators, but its table has 2"),
    (ErrorMechanism(0.5, [{0: 1}, {}], table=PauliTable(2, [[3, 0]], [0.5])), "coefficient outside"),
    (ErrorMechanism(1.5, [{0: 1}, {}], table=PauliTable(2, [[1, 0], [2, 0]], [0.75, 0.75])), "more than 1"),
    (ErrorMechanism(0.5, [{0: 1}, {}], table=PauliTable(2, [[0, 0]], [0.5])), "identity"),
    (ErrorMechanism(0.5, [{0: 1}, {7: 1}], table=PauliTable(2, [[1, 0]], [0.5])), "refers to target 7"),
])
def test_sampler_refuses_a_table_mechanism_that_is_not_consistent(mechanism, message):
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}]), mechanism])
    for call in (lambda: dem.sample(10, seed=1), dem.compile_sampler):
        with pytest.raises(ValueError, match=message):
            call()


def test_firing_cost_does_not_grow_with_the_rows_of_the_table():
    """The same mechanism with 4 rows and with 100000 rows samples at the same speed."""
    rng = np.random.default_rng(1)
    d = 1000003
    times = []
    for rows in (4, 100_000):
        coefficients = rng.integers(1, d, size=(rows, 2))
        probabilities = np.full(rows, 0.5 / rows)
        table = PauliTable(2, coefficients, probabilities)
        dem = DetectorErrorModel(d, 4, 0, [ErrorMechanism(table.probability, [{0: 1, 1: 2}, {2: 3, 3: 4}],
                                                          table=table) for _ in range(20)])
        sampler = dem.compile_sampler(seed=1)
        sampler.sample(1000)
        best = math.inf
        for _ in range(5):
            start = time.perf_counter()
            sampler.sample(100_000)
            best = min(best, time.perf_counter() - start)
        times.append(best)
    assert times[1] < 4 * times[0] + 0.05


@dem_default_only
@pytest.mark.parametrize("d, probabilities, dtype", [
    (4, [1.0], "auto"),
    (257, [0.12948431274539846], np.int64),
    (1000003, [0.125, 0.25, 0.5], "auto"),
    (2 ** 31 - 2, [0.25, 0.75], np.int64),
])
def test_small_table_matches_legacy_blocks_without_general_walk(d, probabilities, dtype, monkeypatch):
    from sdim import _backend

    # Include cancellation and a one-row bin that hits a skip boundary at this seed.
    table = PauliTable(2, [[1, 1], [d - 1, 2], [0, 1]][:len(probabilities)], probabilities)
    second = {0: 1} if len(probabilities) == 1 else {0: 1, 1: d - 1}
    mechs = [ErrorMechanism(table.probability, [{0: d - 1, 1: 1}, second], table=table)]
    if probabilities == [1.0]:
        mechs.append(ErrorMechanism(1.0, [{0: d - 1}, {1: 2}], table=table))
    model = DetectorErrorModel(d, 1, 1, mechs)

    def unexpected(*args):
        pytest.fail("small table entered the general dense walk")

    monkeypatch.setattr(dem_module, "_native_walk", lambda: None)
    with _backend._without_native():
        sampler = model.compile_sampler(seed=19100, dtype=dtype)
        with monkeypatch.context() as patch:
            patch.setattr(dem_module, "_sample_chunks", unexpected)
            parts = [sampler.sample(n) for n in (1, 0, 254, 2, 256, 17)]
            direct = model.sample(530, seed=19100, dtype=dtype)
        det, obs = (np.zeros((530, 1), dtype=sampler.dtype) for _ in range(2))
        states = dem_module._BlockStream(19100).states(0, 3)
        dem_module._sample_chunks(0, 3, det, obs, 256, states, *dem_module._sampler_arrays(model)[1])
        for pieces, rows, expected in zip(zip(*parts), direct, (det, obs)):
            assert rows.dtype == expected.dtype
            np.testing.assert_array_equal(rows, expected)
            np.testing.assert_array_equal(np.concatenate(pieces), expected)
