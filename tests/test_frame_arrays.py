"""
Tests for Program.sample_detectors and Program.sample_measurements, the array output of the
Pauli frame simulator.

The oracle is Program.simulate: under the same seeds of np.random and random, the arrays must
hold, value for value, what simulate(shots=shots + 1, raw_detector_output=True) returns for the
frame shots after the noiseless reference shot.  Programs cover prime and composite dimensions,
RESET, M_X, MUL, both noise gates, appended circuits and initial states that are not
computational basis states.
"""

import random

import numpy as np
import pytest
from sympy import isprime

from sdim.circuit import Circuit
from sdim.program import Program, _records_by_shot
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau

DIMENSIONS = [2, 3, 5, 4, 6, 9]
ONE_QUDIT = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def _seeded(seed, run):
    random.seed(seed)
    np.random.seed(seed)
    return run()


def _random_circuit(d, n, seed, length=40, detectors=True, observables=True):
    """A random circuit with every Clifford gate, MUL, N1, N2, M, M_X, RESET, detectors and observables."""
    rng = random.Random(seed)
    c = Circuit(n, d)
    units = [a for a in range(1, d) if np.gcd(a, d) == 1]
    measured = 0
    for _ in range(length):
        r = rng.random()
        if r < 0.45:
            gate = rng.choice(ONE_QUDIT)
            c.add_gate(gate, rng.randrange(n))
            measured += gate in ("M", "M_X")
        elif r < 0.7:
            gate, (a, b) = rng.choice(TWO_QUDIT), rng.sample(range(n), 2)
            c.add_gate(gate, a, b)
        elif r < 0.75:
            c.add_gate("MUL", rng.randrange(n), a=rng.choice(units))
        elif r < 0.85:
            c.add_gate("N1", rng.randrange(n), noise_channel=rng.choice("dfp"), prob=0.2)
        elif r < 0.9:
            c.add_gate("N2", *rng.sample(range(n), 2), prob=0.2)
        elif measured:
            k = rng.randrange(1, measured + 1)
            if detectors:
                c.add_gate("DETECTOR", expr=f"rec[-{k}] + {rng.randrange(d)}*rec[0]")
            if observables:
                c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] - rec[-{k}]")
    c.add_gate("M", list(range(n)))
    if detectors:
        c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    if observables:
        c.add_gate("LOGICAL_OBSERVABLE", expr="2*rec[-1]")
    return c


def _plus_tableau(n, d):
    """Qudit 0 in |+>, so the program does not start in a computational basis state."""
    t = ExtendedTableau(n, d) if isprime(d) else WeylTableau(n, d)
    t.hadamard(0)
    return t


def _record_slots(program):
    """(qudit, round) of each M, M_X and RESET of the program, in circuit order."""
    n = program.stabilizer_tableau.num_qudits
    seen = [0] * n
    slots = []
    for circuit in program.circuits:
        for instruction in circuit.operations:
            if instruction.gate_id in (14, 15, 16):
                q = instruction.qudit_index % n
                slots.append((q, seen[q]))
                seen[q] += 1
    return slots


def _simulate_arrays(make_program, shots, seed):
    """What simulate(shots=shots + 1) returns for the frame shots, in the layout of the array methods."""
    program = make_program()
    measurements, (detectors, observables) = _seeded(
        seed, lambda: program.simulate(shots=shots + 1, raw_detector_output=True))
    slots = _record_slots(program)
    values = np.array([[measurements[q][m][s + 1].measurement_value for q, m in slots] for s in range(shots)],
                      dtype=np.int64).reshape(shots, len(slots))
    reference = [[[r.measurement_value for r in shots_list[:1]] for shots_list in rounds] for rounds in measurements]
    return detectors.T, observables.T, values, reference


def _check_against_simulate(make_program, shots, seed):
    detectors, observables, values, reference = _simulate_arrays(make_program, shots, seed)

    program = make_program()
    sampled_detectors, sampled_observables = _seeded(seed, lambda: program.sample_detectors(shots))
    for got, expected in ((sampled_detectors, detectors), (sampled_observables, observables)):
        assert got.dtype == np.int64 and got.flags.c_contiguous
        assert got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)
    # The program keeps the reference shot alone, which is simulate's shot 0.
    assert [[[r.measurement_value for r in shots_list] for shots_list in rounds]
            for rounds in program.measurement_results] == reference

    program = make_program()
    sampled_values = _seeded(seed, lambda: program.sample_measurements(shots))
    assert sampled_values.dtype == np.int64 and sampled_values.flags.c_contiguous
    assert sampled_values.shape == values.shape
    np.testing.assert_array_equal(sampled_values, values)
    return sampled_detectors, sampled_observables, sampled_values


# --------------------------------------------------------------------------
# Value for value against simulate


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("seed", range(4))
def test_random_programs_match_simulate(d, seed):
    circuit = _random_circuit(d, 4, seed)
    _check_against_simulate(lambda: Program(circuit), 50, seed)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_reset_and_measure_x_match_simulate(d):
    """M_X, RESET between measurements, noise before and after, and detectors that read across the RESET."""
    c = Circuit(3, d)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.3)
    c.add_gate("M", 1)
    c.add_gate("RESET", 1)
    c.add_gate("X", 2)
    c.add_gate("N2", 1, 2, prob=0.3)
    c.add_gate("M_X", 0)
    c.add_gate("M", [1, 2])
    c.add_gate("RESET", 2)
    c.add_gate("N1", 2, noise_channel="f", prob=0.4)
    c.add_gate("M", 2)
    c.add_gate("DETECTOR", expr="rec[0] - rec[2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1] + rec[3]")
    detectors, observables, values = _check_against_simulate(lambda: Program(c), 200, 7)
    # Two RESETs among the seven records: columns 1 and 5.
    assert values.shape == (200, 7)
    assert detectors.shape == (200, 2) and observables.shape == (200, 1)
    # The noise reaches every record, so a frame shot must differ from the noiseless one somewhere.
    assert len({tuple(row) for row in values}) > 1


@pytest.mark.parametrize("d", [2, 3, 6])
def test_appended_circuits_continue_the_record_order(d):
    """Columns run over the program's circuits in order, including a wider appended circuit."""
    first = _random_circuit(d, 2, 3, length=20)
    second = _random_circuit(d, 4, 4, length=20)

    def make_program():
        program = Program(first)
        program.append_circuit(second)
        return program

    _check_against_simulate(make_program, 30, 3)


@pytest.mark.parametrize("d", [2, 3, 4, 6])
@pytest.mark.parametrize("seed", range(2))
def test_initial_state_that_is_not_a_basis_state_matches_simulate(d, seed):
    """These shots run on the tableau, as in simulate, and give simulate's values."""
    circuit = _random_circuit(d, 4, seed, length=25)
    _check_against_simulate(lambda: Program(circuit, tableau=_plus_tableau(4, d)), 12, seed)


def test_largest_dimension_matches_simulate():
    """At d = 2**31 - 1, reference value plus shift reaches 2**32 - 4 and must not wrap in int32."""
    d = 2 ** 31 - 1
    c = Circuit(2, d)
    c.add_gate("X_INV", [0, 1])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.5)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[0] + rec[1]")
    _, _, values = _check_against_simulate(lambda: Program(c), 100, 1)
    assert values.min() >= 0 and values.max() < d
    assert (values == d - 1).any() and (values != d - 1).any()


# --------------------------------------------------------------------------
# Shapes of the edge cases


@pytest.mark.parametrize("d", [2, 3, 6])
@pytest.mark.parametrize("shots", [0, 1])
def test_zero_and_one_shot(d, shots):
    circuit = _random_circuit(d, 3, 5, length=20)
    if shots:
        _check_against_simulate(lambda: Program(circuit), shots, 5)
    num_detectors = sum(op.gate_id == 19 for op in circuit.operations)
    num_observables = sum(op.gate_id == 20 for op in circuit.operations)
    detectors, observables = Program(circuit).sample_detectors(shots)
    values = Program(circuit).sample_measurements(shots)
    assert detectors.shape == (shots, num_detectors) and detectors.dtype == np.int64
    assert observables.shape == (shots, num_observables) and observables.dtype == np.int64
    assert values.shape == (shots, len(_record_slots(Program(circuit)))) and values.dtype == np.int64


@pytest.mark.parametrize("d", [2, 5, 4])
def test_program_without_detectors(d):
    circuit = _random_circuit(d, 3, 2, detectors=False)
    detectors, observables, _ = _check_against_simulate(lambda: Program(circuit), 20, 2)
    assert detectors.shape == (20, 0)
    assert observables.shape[1] > 0


@pytest.mark.parametrize("d", [2, 5, 4])
def test_program_without_observables(d):
    circuit = _random_circuit(d, 3, 2, observables=False)
    detectors, observables, _ = _check_against_simulate(lambda: Program(circuit), 20, 2)
    assert observables.shape == (20, 0)
    assert detectors.shape[1] > 0


def test_program_without_measurements():
    c = Circuit(2, 3)
    c.add_gate("H", 0)
    c.add_gate("N1", 1, noise_channel="d", prob=0.5)
    detectors, observables = Program(c).sample_detectors(5)
    assert detectors.shape == (5, 0) and observables.shape == (5, 0)
    assert Program(c).sample_measurements(5).shape == (5, 0)


# --------------------------------------------------------------------------
# Values known without simulating


@pytest.mark.parametrize("d", [2, 3, 4, 7])
def test_noiseless_outcomes_are_the_prepared_values(d):
    """X^k then M gives k on every shot, RESET records the value it removes, and M after RESET gives 0."""
    c = Circuit(3, d)
    for q in range(3):
        for _ in range(q + 1):
            c.add_gate("X", q)
    c.add_gate("M", [0, 1, 2])
    c.add_gate("RESET", 1)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[1] - rec[0]")
    c.add_gate("DETECTOR", expr="rec[3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[2]")
    values = Program(c).sample_measurements(10)
    expected = np.array([1 % d, 2 % d, 3 % d, 2 % d, 0], dtype=np.int64)
    np.testing.assert_array_equal(values, np.tile(expected, (10, 1)))
    detectors, observables = Program(c).sample_detectors(10)
    # Detectors and observables are evaluated on the shifts from the reference shot, which are all 0.
    np.testing.assert_array_equal(detectors, np.zeros((10, 2), dtype=np.int64))
    np.testing.assert_array_equal(observables, np.zeros((10, 1), dtype=np.int64))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_record_kernel_without_the_jit_matches_the_formula(dtype):
    """The kernel's Python body, which NUMBA_DISABLE_JIT=1 runs, against (reference + shift) % d."""
    rng = np.random.default_rng(0)
    for d in (2, 3, 6, 2 ** 31 - 1):
        shifts = rng.integers(0, d, size=(5, 150)).astype(dtype)
        reference = rng.integers(0, d, size=5).astype(np.int64)
        expected = ((reference[:, None] + shifts.astype(np.int64)) % d).T
        for kernel in (_records_by_shot, getattr(_records_by_shot, "py_func", _records_by_shot)):
            out = np.empty((150, 5), dtype=np.int64)
            with np.errstate(over="raise"):
                kernel(shifts, reference, d, out)
            np.testing.assert_array_equal(out, expected)


# --------------------------------------------------------------------------
# Arguments, reproducibility and errors


def test_shots_must_be_a_non_negative_integer():
    circuit = _random_circuit(3, 2, 0, length=10)
    for method in (Program(circuit).sample_detectors, Program(circuit).sample_measurements):
        with pytest.raises(ValueError, match="negative"):
            method(-1)
        with pytest.raises(TypeError):
            method(2.0)
    detectors, _ = Program(circuit).sample_detectors(np.int64(3))
    assert detectors.shape[0] == 3
    assert Program(circuit).sample_measurements(np.uint8(4)).shape[0] == 4


def test_same_seeds_give_the_same_arrays():
    circuit = _random_circuit(5, 4, 9)
    first = _seeded(11, lambda: Program(circuit).sample_detectors(64))
    second = _seeded(11, lambda: Program(circuit).sample_detectors(64))
    other = _seeded(12, lambda: Program(circuit).sample_detectors(64))
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other))
    np.testing.assert_array_equal(_seeded(11, lambda: Program(circuit).sample_measurements(64)),
                                  _seeded(11, lambda: Program(circuit).sample_measurements(64)))


def test_bad_detector_reference_raises_as_simulate_does():
    c = Circuit(1, 3)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-2]")
    with pytest.raises(ValueError) as expected:
        Program(c).simulate(shots=3, raw_detector_output=True)
    for method in (Program(c).sample_detectors, Program(c).sample_measurements):
        with pytest.raises(ValueError) as got:
            method(2)
        assert str(got.value) == str(expected.value)


def test_simulate_is_unchanged_by_the_array_methods():
    """Calling an array method first does not change what simulate returns afterwards on the same program."""
    circuit = _random_circuit(3, 3, 1)
    fresh = _seeded(4, lambda: Program(circuit).simulate(shots=6, raw_detector_output=True))
    program = Program(circuit)
    program.sample_detectors(5)
    program.sample_measurements(5)
    again = _seeded(4, lambda: program.simulate(shots=6, raw_detector_output=True))
    assert ([[[(r.qudit_index, r.deterministic, r.measurement_value) for r in s] for s in rounds] for rounds in fresh[0]]
            == [[[(r.qudit_index, r.deterministic, r.measurement_value) for r in s] for s in rounds] for rounds in again[0]])
    for a, b in zip(fresh[1], again[1]):
        np.testing.assert_array_equal(a, b)
