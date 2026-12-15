"""
Sampled laws of N1 and N2 gates with pauli_probs in Program.simulate.

The paths are the frame simulator (noise sampled while the frame runs), the pre-sampled noise of
Program._build_ir with simulate_frame, the tableau (one shot or force_tableau), and the enumeration
of building_error_mechanism.  The oracles are the tables themselves, read through a Bell-pair
circuit whose detectors are the exponents of the Pauli the gate applied, and tests/_law.py, which
propagates every listed Pauli through the gates by its own rules.

At the large primes nothing is enumerated: the checks are exact laws of single gates (a table with
one entry of probability 1 applies that Pauli on every shot) and fixed-seed agreement (tables of
equal content give the same stream as one shared table).
"""

import math
import random
import time

import numpy as np
import pytest

from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel
from sdim.program import NoiseModel, Program, SimulationOptions, simulate_frame, _NOISE_PAULI_TABLE

from . import _law as law

LARGE_PRIMES = [65537, 1000003, 2147483629]


def _bell_readout(d, gate, table):
    """
    A circuit whose detectors are the exponents of the Pauli one noise gate applies.

    Each noisy qudit q (qudit 0 for N1, qudits 0 and 2 for N2) starts in a Bell pair with qudit
    q + 1, made by H(q) and CNOT(q, q + 1).  After the noise, CNOT_INV(q, q + 1) and H_INV(q) undo
    them and take the frame (x, z) of qudit q to the records z on qudit q and -x on qudit q + 1
    (CNOT_INV subtracts x on q from x on q + 1).  The detectors read (x, z) for N1 and
    (x1, z1, x2, z2) for N2, the order of the table's keys.  Without noise every record is 0.
    """
    n = 2 if gate == "N1" else 4
    noisy = [0] if gate == "N1" else [0, 2]
    c = Circuit(n, d)
    for q in noisy:
        c.add_gate("H", q)
        c.add_gate("CNOT", q, q + 1)
    if gate == "N1":
        c.add_gate("N1", 0, pauli_probs=table)
    else:
        c.add_gate("N2", 0, 2, pauli_probs=table)
    for q in noisy:
        c.add_gate("CNOT_INV", q, q + 1)
        c.add_gate("H_INV", q)
    c.add_gate("M", list(range(n)))
    for q in noisy:
        c.add_gate("DETECTOR", expr=f"-rec[{q + 1 - n}]")  # x, recorded as -x on qudit q + 1
        c.add_gate("DETECTOR", expr=f"rec[{q - n}]")       # z, on qudit q
    return c


def _table(d, gate, seed=0, total=0.7, entries=6):
    """A table of `entries` distinct non-identity Paulis with unequal probabilities summing to total."""
    rng = np.random.default_rng([d, len(gate), seed])
    width = 2 if gate == "N1" else 4
    keys = set()
    while len(keys) < min(entries, d ** width - 1):
        key = tuple(int(v) for v in rng.integers(0, d, size=width))
        if any(key):
            keys.add(key)
    weights = rng.random(len(keys)) + 0.2
    weights *= total / weights.sum()
    return {key: float(w) for key, w in zip(sorted(keys), weights)}


def _law_of_table(d, table, width):
    """The law of the Bell readout's detectors: each key with its probability, 0 with the rest."""
    expected = np.zeros((d,) * width)
    for key, p in table.items():
        expected[key] = p
    expected[(0,) * width] = 1.0 - math.fsum(table.values())
    return expected


def _shifted(expected, table, shift):
    """The law with `shift` of probability moved from the largest entry to the smallest."""
    keys = sorted(table, key=table.get)
    wrong = expected.copy()
    wrong[keys[-1]] -= shift
    wrong[keys[0]] += shift
    return wrong


def _frame_detectors(circuit, shots, seed):
    """The detectors of `shots` frame shots, shape (shots, detectors)."""
    random.seed(seed)
    np.random.seed(seed)
    _, (detectors, _) = Program(circuit).simulate(shots=shots + 1, raw_detector_output=True)
    return np.asarray(detectors).T


def _tableau_readout(circuit, shots, seed):
    """The Bell readout of `shots` tableau shots, shape (shots, detectors), from the measurements."""
    random.seed(seed)
    np.random.seed(seed)
    results = Program(circuit).simulate(shots=shots, force_tableau=True)
    values = np.array([[m.measurement_value for m in rounds[0]] for rounds in results])  # (qudits, shots)
    d = circuit.dimension
    columns = []
    for q in range(0, circuit.num_qudits, 2):
        columns += [(-values[q + 1]) % d, values[q]]
    return np.stack(columns, axis=1)


def _presampled_detectors(circuit, shots, seed):
    """The detectors of `shots` shots from Program._build_ir's pre-sampled noise and simulate_frame."""
    random.seed(seed)
    np.random.seed(seed)
    prog = Program(circuit)
    prog._tableau_noise_enabled = False
    prog._simulate_tableau(SimulationOptions(shots=1))
    reference = prog._results_to_array(prog.measurement_results)
    ir, noise, info = Program._build_ir([circuit], shots)
    _, results = simulate_frame(ir, reference, circuit.num_qudits, circuit.dimension, shots, noise, info)
    return np.asarray(results.detection_events).T


# --------------------------------------------------------------------------
# The Pauli distribution of one gate, against its table


@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("gate", ["N1", "N2"])
@pytest.mark.parametrize("path", ["frame", "presampled"])
def test_sampled_pauli_distribution_matches_the_table(d, gate, path):
    table = _table(d, gate)
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(d, gate, table)
    shots = 200_000
    run = _frame_detectors if path == "frame" else _presampled_detectors
    detectors = run(circuit, shots, seed=11)
    expected = _law_of_table(d, table, width)
    result = law.chi_square_test(detectors, None, expected)
    assert result.passed, result
    # The same shots tell a law that is off by 3% of its largest entry apart.
    largest = max(table.values())
    wrong = law.chi_square_test(detectors, None, _shifted(expected, table, 0.03 * largest))
    assert not wrong.passed, wrong


@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_tableau_pauli_distribution_matches_the_table(d, gate):
    table = _table(d, gate)
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(d, gate, table)
    readout = _tableau_readout(circuit, 20_000, seed=12)
    expected = _law_of_table(d, table, width)
    result = law.chi_square_test(readout, None, expected)
    assert result.passed, result
    wrong = law.chi_square_test(readout, None, _shifted(expected, table, 0.03))
    assert not wrong.passed, wrong


@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_single_shot_tableau_pauli_distribution(gate):
    """Program.simulate(shots=1) applies the channel on its one shot."""
    d = 3
    table = _table(d, gate, seed=3)
    width = 2 if gate == "N1" else 4
    circuit = _bell_readout(d, gate, table)
    random.seed(5)
    np.random.seed(5)
    readout = []
    for _ in range(3000):
        values = [m.measurement_value for m in Program(circuit).simulate(shots=1)]
        row = []
        for q in range(0, circuit.num_qudits, 2):
            row += [-values[q + 1] % d, values[q]]
        readout.append(row)
    expected = _law_of_table(d, table, width)
    assert law.chi_square_test(np.array(readout), None, expected).passed


@pytest.mark.parametrize("d", [4, 6])
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_composite_dimension(d, gate):
    """At a composite d the tableau is a WeylTableau, and every path still follows the table."""
    width = 2 if gate == "N1" else 4
    table = _table(d, gate)
    circuit = _bell_readout(d, gate, table)
    expected = _law_of_table(d, table, width)
    for run, shots in ((_frame_detectors, 50_000), (_presampled_detectors, 50_000), (_tableau_readout, 5000)):
        result = law.chi_square_test(run(circuit, shots, seed=6), None, expected)
        assert result.passed, (run.__name__, result)


def test_full_probability_and_a_single_entry():
    """With a total of exactly 1 the gate fires on every shot and never applies the identity."""
    table = {(1, 2): 0.25, (2, 0): 0.75}
    circuit = _bell_readout(3, "N1", table)
    for run in (_frame_detectors, _presampled_detectors, _tableau_readout):
        detectors = run(circuit, 2000, seed=4)
        assert not (detectors == 0).all(axis=1).any()
        assert law.chi_square_test(detectors, None, _law_of_table(3, table, 2)).passed


def test_tiny_total_probability():
    """A table of total 1e-300 never fires in a run of this length, on every path."""
    circuit = _bell_readout(5, "N2", {(1, 0, 0, 1): 1e-300})
    for run in (_frame_detectors, _presampled_detectors, _tableau_readout):
        assert not run(circuit, 2000, seed=4).any()


# --------------------------------------------------------------------------
# Detector laws of whole circuits, against tests/_law.py


def _noisy_repetition(d, tables):
    """Three data qudits and two ancillas, two rounds, with pauli_probs gates and old noise forms."""
    n1, n2 = tables
    c = Circuit(5, d)
    c.add_gate("N1", [0, 1, 2], pauli_probs=n1)
    c.add_gate("CNOT", 0, 3)
    c.add_gate("N2", 0, 3, pauli_probs=n2)
    c.add_gate("CNOT", 1, 3)
    c.add_gate("CNOT", 1, 4)
    c.add_gate("N1", 4, channel="p", prob=0.05)
    c.add_gate("CNOT", 2, 4)
    c.add_gate("N2", 2, 4, prob=0.02)
    c.add_gate("M", [3, 4])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("RESET", [3, 4])
    c.add_gate("H", 1)
    c.add_gate("N1", [0, 1], pauli_probs=n1)
    c.add_gate("H_INV", 1)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] - rec[-2]")
    return c


@pytest.mark.parametrize("d", [2, 3, 5])
def test_circuit_detector_law_matches_the_oracle(d):
    tables = (_table(d, "N1", seed=1, total=0.3, entries=4), _table(d, "N2", seed=2, total=0.25, entries=5))
    circuit = _noisy_repetition(d, tables)
    expected = law.circuit_law(circuit)
    random.seed(8)
    np.random.seed(8)
    _, (detectors, observables) = Program(circuit).simulate(shots=300_001, raw_detector_output=True)
    result = law.chi_square_test(np.asarray(detectors).T, np.asarray(observables).T, expected)
    assert result.passed, result


def test_circuit_detector_law_matches_the_dem():
    """The frame simulator's sample follows the law of the DEM that sdim.dem compiles from the same circuit."""
    d = 3
    tables = (_table(d, "N1", seed=4, total=0.3, entries=4), _table(d, "N2", seed=5, total=0.25, entries=5))
    circuit = _noisy_repetition(d, tables)
    expected = law.dem_law(DetectorErrorModel.from_circuit(circuit))
    random.seed(9)
    np.random.seed(9)
    _, (detectors, observables) = Program(circuit).simulate(shots=300_001, raw_detector_output=True)
    result = law.chi_square_test(np.asarray(detectors).T, np.asarray(observables).T, expected)
    assert result.passed, result


def test_oracle_lists_the_table_entries():
    """tests/_law.py reads the stored tuples of a table, one alternative per listed entry."""
    c = Circuit(2, 7)
    c.add_gate("N2", 0, 1, pauli_probs={"X3,Z6": 0.1, "I,X": 0.2})
    instruction = c.operations[0]
    assert law.alternative_count(instruction, 7) == 2
    assert law.channel_alternatives(instruction, 7) == [(0.2, (0, 0, 1, 0)), (0.1, (3, 0, 0, 6))]


# --------------------------------------------------------------------------
# Enumeration for building_error_mechanism: the listed entries only


@pytest.mark.parametrize("d", [3] + LARGE_PRIMES)
def test_error_mechanisms_enumerate_the_listed_entries(d):
    width = 4
    table = {(d - 1, 1, 0, 0): 0.01, (0, 0, 2, d - 2): 0.02, (1, d - 1, d - 1, 1): 0.03}
    circuit = _bell_readout(d, "N2", table)
    _, (detectors, _) = Program(circuit).simulate(shots=6, building_error_mechanism=True,
                                                  raw_detector_output=True)
    detectors = np.asarray(detectors).T
    assert detectors.shape == (6, width)
    np.testing.assert_array_equal(detectors[:3], sorted(table))
    assert not detectors[3:].any()


def test_error_mechanisms_count_shots_across_forms():
    """Earlier gates take their own events first, and running out of shots is refused."""
    d = 3
    circuit = Circuit(2, d)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("N1", 0, channel="f", prob=0.1)  # 2 events
    circuit.add_gate("N1", 0, pauli_probs={"Z": 0.1, "X2Z2": 0.2})
    circuit.add_gate("CNOT_INV", 0, 1)
    circuit.add_gate("H_INV", 0)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="-rec[-1]")
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    _, (detectors, _) = Program(circuit).simulate(shots=5, building_error_mechanism=True, raw_detector_output=True)
    np.testing.assert_array_equal(np.asarray(detectors).T, [[1, 0], [2, 0], [0, 1], [2, 2], [0, 0]])
    with pytest.raises(ValueError, match="shots run out at the N1 pauli_probs gate after 2 events"):
        Program(circuit).simulate(shots=3, building_error_mechanism=True)


# --------------------------------------------------------------------------
# Large dimensions: exact laws of single gates and fixed-seed agreement


def _large_tables(q):
    return {
        "N1": {(q - 1, q - 2): 1.0},
        "N2": {(q - 1, 1, 0, q - 3): 1.0},
    }


@pytest.mark.parametrize("q", LARGE_PRIMES)
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_large_dimension_single_entry_applies_on_every_shot(q, gate):
    table = _large_tables(q)[gate]
    (key,) = table
    circuit = _bell_readout(q, gate, table)
    start = time.perf_counter()
    for run, shots in ((_frame_detectors, 50_000), (_presampled_detectors, 20_000), (_tableau_readout, 50)):
        detectors = run(circuit, shots, seed=9)
        assert detectors.shape == (shots, len(key))
        assert (detectors == np.array(key)).all(), run.__name__
    single = [m.measurement_value for m in Program(circuit).simulate(shots=1)]
    readout = [-single[1] % q, single[0]] + ([-single[3] % q, single[2]] if gate == "N2" else [])
    assert readout == list(key)
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize("q", LARGE_PRIMES)
@pytest.mark.parametrize("gate", ["N1", "N2"])
def test_large_dimension_table_law(q, gate):
    """The listed outcomes, and only those, with their probabilities, without a law over q**n outcomes."""
    width = 2 if gate == "N1" else 4
    rng = np.random.default_rng(q)
    keys = sorted({tuple(int(v) for v in rng.integers(1, q, size=width)) for _ in range(5)})
    probabilities = [0.05, 0.1, 0.15, 0.2, 0.25][:len(keys)]
    table = dict(zip(keys, probabilities))
    circuit = _bell_readout(q, gate, table)
    shots = 100_000
    start = time.perf_counter()
    for run in (_frame_detectors, _presampled_detectors):
        detectors = run(circuit, shots, seed=10)
        outcomes = [(0,) * width] + keys
        index = {key: i for i, key in enumerate(outcomes)}
        found = [index.get(tuple(row), -1) for row in detectors.tolist()]
        assert -1 not in found, "an outcome outside the table"
        counts = np.bincount(found, minlength=len(outcomes))
        expected = shots * np.array([1.0 - sum(probabilities)] + probabilities)
        statistic = float(((counts - expected) ** 2 / expected).sum())
        assert law.chi_square_survival(statistic, len(outcomes) - 1) > 1e-6, (run.__name__, counts, expected)
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize("q", [5] + LARGE_PRIMES)
def test_equal_tables_give_the_same_stream_as_one_shared_table(q):
    """Tables are deduplicated by content: copies give the same samples, and the model stores them once."""
    n1 = {(0, q - 1): 0.1, (1, 3): 0.1, (q - 2, 2): 0.1}
    n2 = {(0, 0, 1, q - 1): 0.05, (0, 4, 0, 0): 0.05, (2, 0, q - 3, 1): 0.05, (q - 1, q - 1, q - 1, q - 1): 0.05}

    def build(copy):
        c = Circuit(4, q)
        for layer in range(20):
            c.add_gate("CNOT", layer % 4, (layer + 1) % 4)
            c.add_gate("N1", [0, 1, 2, 3], pauli_probs=dict(n1) if copy else n1)
            c.add_gate("N2", 0, 2, pauli_probs=dict(n2) if copy else n2)
            c.add_gate("H", layer % 4)
        c.add_gate("M", [0, 1, 2, 3])
        c.add_gate("DETECTOR", expr="rec[-1] + rec[-4]")
        c.add_gate("DETECTOR", expr="rec[-2] - rec[-3]")
        return c

    shared, copied = build(False), build(True)
    # Each layer is CNOT, four N1, N2 and H, so operations 1 and 8 are N1 gates of two calls.
    assert shared.operations[1].params["pauli_probs"] is shared.operations[8].params["pauli_probs"]
    assert copied.operations[1].params["pauli_probs"] is not copied.operations[8].params["pauli_probs"]
    assert copied.operations[1].params["pauli_probs"] == copied.operations[8].params["pauli_probs"]
    for circuit in (shared, copied):
        model = Program._build_ir([circuit], 10, sample_noise=False)[3]
        assert model.table_cdf.shape == (len(n1) + len(n2),)
        assert (model.kind == _NOISE_PAULI_TABLE).all()
    for shots, force_tableau in ((20_000, False), (5, True)):
        outputs = []
        for circuit in (shared, copied):
            random.seed(2)
            np.random.seed(3)
            result = Program(circuit).simulate(shots=shots, force_tableau=force_tableau,
                                               raw_detector_output=True)
            measurements, detectors = (result, None) if force_tableau else result
            values = [m.measurement_value for qudit in measurements for rounds in qudit for m in rounds]
            outputs.append((values, None if detectors is None else np.asarray(detectors[0]).tobytes()))
        assert outputs[0] == outputs[1]


# --------------------------------------------------------------------------
# A table changed after add_gate is checked again


@pytest.mark.parametrize("run", ["frame", "presampled", "tableau", "force_tableau"])
def test_a_table_changed_to_sum_above_one_is_refused(run):
    table = {(0, 1): 0.25, (1, 0): 0.5}  # in the stored form, so the circuit keeps this dict itself
    circuit = _bell_readout(3, "N1", table)
    assert circuit.operations[2].params["pauli_probs"] is table
    table[(1, 1)] = 0.5
    runs = {
        "frame": lambda: Program(circuit).simulate(shots=10),
        "presampled": lambda: Program._build_ir([circuit], 10),
        "tableau": lambda: Program(circuit).simulate(shots=1),
        "force_tableau": lambda: Program(circuit).simulate(shots=3, force_tableau=True),
    }
    with pytest.raises(ValueError, match="N1 pauli_probs sums to 1.25"):
        runs[run]()


def test_a_table_changed_between_runs_is_read_again():
    """The tableau keeps a table's sampling form only while one simulation runs."""
    table = {(1, 0): 1.0}
    circuit = _bell_readout(5, "N1", table)
    program = Program(circuit)
    assert [m.measurement_value for m in program.simulate(shots=1)] == [0, 4]  # z = 0, -x = -1
    del table[(1, 0)]
    table[(0, 3)] = 1.0
    assert [m.measurement_value for m in program.simulate(shots=1)] == [3, 0]
    _, (detectors, _) = program.simulate(shots=4, raw_detector_output=True)
    np.testing.assert_array_equal(np.asarray(detectors).T, [[0, 3]] * 3)


def test_apply_gate_outside_a_simulation():
    """Program.apply_gate checks and prepares the table for the one call."""
    circuit = _bell_readout(5, "N2", {(0, 0, 4, 1): 1.0})
    program = Program(circuit)
    for instruction in circuit.operations[:5]:
        program.apply_gate(instruction)
    assert program._pauli_samplers is None
    results = [program.apply_gate(instruction) for instruction in circuit.operations[5:]]
    assert [r.measurement_value for r in results if r is not None] == [0, 0, 1, 1]  # z1, -x1, z2, -x2


def test_noise_model_tables_are_checked_before_the_kernel():
    circuit = _bell_readout(3, "N1", {(1, 0): 0.5})
    prog = Program(circuit)
    prog._tableau_noise_enabled = False
    prog._simulate_tableau(SimulationOptions(shots=1))
    reference = prog._results_to_array(prog.measurement_results)
    ir, _, info, model = Program._build_ir([circuit], 10, sample_noise=False)
    simulate_frame(ir, reference, 2, 3, 10, None, info, model)

    def two_entries(cdf):
        return dict(table_size=np.array([2]), table_cdf=np.array(cdf),
                    table_exponents=np.array([[1, 0, 0, 0], [2, 0, 0, 0]]))

    # A valid two-entry table passes, a cumulative distribution with a flat step included.
    fields = dict(model.__dict__, **two_entries([0.5, 1.0]))
    simulate_frame(ir, reference, 2, 3, 10, None, info, NoiseModel(**fields))
    fields = dict(model.__dict__, **two_entries([1.0, 1.0]))
    simulate_frame(ir, reference, 2, 3, 10, None, info, NoiseModel(**fields))
    bad = [
        (dict(table_offset=None), "empty or outside"),
        (dict(table_offset=np.array([1])), "empty or outside"),
        (dict(table_size=np.array([0])), "empty or outside"),
        (dict(table_exponents=np.array([[3, 0, 0, 0]])), "table_exponents must be in 0 .. 2"),
        (dict(table_exponents=np.zeros((2, 4), dtype=np.int64)), "has shape"),
        (dict(table_size=np.array([1, 1])), "one entry per noise gate"),
        (dict(mode=np.array([3])), "which is for prob_dist"),
        # start + size wraps around int64 to a small number, so the slice must be tested without the sum.
        (dict(table_offset=np.array([2 ** 62 + 10 ** 6]), table_size=np.array([2 ** 62])), "empty or outside"),
        (dict(table_offset=np.array([-1])), "empty or outside"),
        (dict(table_cdf=np.array([0.5])), "not finite, non-decreasing and ending at 1.0"),
        (dict(table_cdf=np.array([np.nan])), "not finite, non-decreasing and ending at 1.0"),
        (two_entries([1.5, 1.0]), "not finite, non-decreasing and ending at 1.0"),
        (two_entries([np.inf, 1.0]), "not finite, non-decreasing and ending at 1.0"),
        (two_entries([0.25, np.nextafter(1.0, 0.0)]), "not finite, non-decreasing and ending at 1.0"),
    ]
    for change, message in bad:
        fields = dict(model.__dict__, **change)
        with pytest.raises(ValueError, match=message):
            simulate_frame(ir, reference, 2, 3, 10, None, info, NoiseModel(**fields))


# --------------------------------------------------------------------------
# Cost: linear in the number of noisy gates, and nothing grows with q


def _chain(num_gates, q, table):
    c = Circuit(8, q)
    for i in range(num_gates):
        c.add_gate("CNOT", i % 8, (i + 3) % 8)
        c.add_gate("N1", i % 8, pauli_probs=table)
    c.add_gate("M", list(range(8)))
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-8]")
    return c


def _seconds(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


def _frame_without_reference(circuit, shots):
    """Building the IR and running the frame simulator, without the reference tableau shot."""
    prog = Program(circuit)
    prog._tableau_noise_enabled = False
    prog._simulate_tableau(SimulationOptions(shots=1))
    reference = prog._results_to_array(prog.measurement_results)

    def run():
        ir, _, info, model = Program._build_ir([circuit], shots, sample_noise=False)
        simulate_frame(ir, reference, circuit.num_qudits, circuit.dimension, shots, None, info, model)

    return run


@pytest.mark.parametrize("q", [3, 2147483629])
def test_cost_is_near_linear_in_the_number_of_noisy_gates(q):
    """
    16 times the gates costs about 16 times the time (an exponent of 1), well below the 256 times a
    quadratic cost would take.  The bound of 40 times leaves room for a loaded machine.  The table
    arrays do not grow with the gates.
    """
    table = {(1, 0): 0.01, (0, q - 1): 0.02, (q - 1, 2): 0.005}
    small, large = _chain(500, q, table), _chain(8000, q, table)
    for circuit in (small, large):
        model = Program._build_ir([circuit], 1, sample_noise=False)[3]
        assert model.table_cdf.shape == (3,) and model.table_exponents.shape == (3, 4)
    runs = {"small": _frame_without_reference(small, 2000), "large": _frame_without_reference(large, 2000)}
    runs["small"]()  # compiles the kernels
    times = {name: min(_seconds(run) for _ in range(3)) for name, run in runs.items()}
    assert times["large"] < 40 * times["small"] + 0.05, times
