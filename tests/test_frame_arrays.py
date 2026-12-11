"""
Tests for Program.sample_detectors, Program.sample_measurements and their iterator forms
iter_detectors and iter_measurements, the array output of the Pauli frame simulator.

The oracle is Program.simulate: under the same seeds of np.random and random, the arrays must
hold, value for value, what simulate(shots=shots + 1, raw_detector_output=True) returns for the
frame shots after the noiseless reference shot, for every chunk_size and dtype.  Programs cover
prime and composite dimensions, RESET, M_X, MUL, both noise gates, appended circuits, initial
states that are not computational basis states, linear and non-linear detector expressions, and
the large dimensions 65537, 1000003 and 2147483629.  The linear detector forms are also checked
against the compiled detector functions on random records.
"""

import ast
import random
import tracemalloc

import numpy as np
import pytest
from sympy import isprime

from sdim.circuit import Circuit
from sdim.program import (Program, _compile_detector, _detector_value, _DetectorProgram, _linear_form,
                          _records_by_shot)
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau

DIMENSIONS = [2, 3, 5, 4, 6, 9]
ONE_QUDIT = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]


def _seeded(seed, run):
    random.seed(seed)
    np.random.seed(seed)
    return run()


def _random_circuit(d, n, seed, length=40, detectors=True, observables=True, width=None):
    """
    A random circuit with every Clifford gate, MUL, N1, N2, M, M_X, RESET, detectors and
    observables on qudits 0 .. n - 1 of a circuit of `width` qudits (n by default).  A wide
    circuit makes the frame simulator's blocks short.
    """
    rng = random.Random(seed)
    c = Circuit(width or n, d)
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


# --------------------------------------------------------------------------
# chunk_size and the iterator forms


def _iterated(make_program, shots, seed, chunk_size, dtype=np.int64):
    """The chunks of both iterators under the given seeds, and their lengths."""
    chunks = _seeded(seed, lambda: list(make_program().iter_detectors(shots, chunk_size=chunk_size, dtype=dtype)))
    measured = _seeded(seed, lambda: list(make_program().iter_measurements(shots, chunk_size=chunk_size, dtype=dtype)))
    lengths = [len(c[0]) for c in chunks]
    assert lengths == [len(m) for m in measured]
    assert sum(lengths) == shots
    if chunks:
        assert all(n == chunk_size for n in lengths[:-1]) and 0 < lengths[-1] <= chunk_size
    for det, obs in chunks:
        assert det.dtype == dtype and obs.dtype == dtype and det.flags.c_contiguous and obs.flags.c_contiguous
    detectors = np.concatenate([c[0] for c in chunks]) if chunks else None
    observables = np.concatenate([c[1] for c in chunks]) if chunks else None
    values = np.concatenate(measured) if measured else None
    return detectors, observables, values


@pytest.mark.parametrize("d", [2, 3, 6])
def test_chunks_match_simulate_across_frame_blocks(d):
    """
    300 qudits make the frame simulator's blocks 128 or 256 shots long, so these chunk sizes start
    and end inside blocks, on block boundaries, and span several blocks.  Every chunk size gives
    simulate's values, through both the iterators and the chunk_size of the one-call methods.
    """
    circuit = _random_circuit(d, 6, d, length=60, width=300)
    make_program = lambda: Program(circuit)
    shots = 700
    detectors, observables, values, _ = _simulate_arrays(make_program, shots, 3)
    assert len({tuple(row) for row in values}) > 1
    for chunk_size in (1, 5, 127, 128, 129, 256, 300, 699, 700, 701, 5000):
        got = _iterated(make_program, shots, 3, chunk_size)
        for a, b in zip(got, (detectors, observables, values)):
            np.testing.assert_array_equal(a, b)
        got_det, got_obs = _seeded(3, lambda: make_program().sample_detectors(shots, chunk_size=chunk_size))
        np.testing.assert_array_equal(got_det, detectors)
        np.testing.assert_array_equal(got_obs, observables)
        np.testing.assert_array_equal(
            _seeded(3, lambda: make_program().sample_measurements(shots, chunk_size=chunk_size)), values)


@pytest.mark.parametrize("d", [3, 4])
def test_chunks_match_simulate_on_the_tableau(d):
    """An initial state that is not a basis state: the iterators run the tableau shots chunk by chunk."""
    circuit = _random_circuit(d, 4, 1, length=25)
    make_program = lambda: Program(circuit, tableau=_plus_tableau(4, d))
    detectors, observables, values, reference = _simulate_arrays(make_program, 9, 1)
    for chunk_size in (1, 2, 4, 9, 20):
        got = _iterated(make_program, 9, 1, chunk_size)
        for a, b in zip(got, (detectors, observables, values)):
            np.testing.assert_array_equal(a, b)
    program = make_program()
    _seeded(1, lambda: list(program.iter_measurements(9, chunk_size=2)))
    # Between and after the chunks, the program holds the reference shot.
    assert [[[r.measurement_value for r in shots_list] for shots_list in rounds]
            for rounds in program.measurement_results] == reference


def test_iterator_draws_its_seed_when_it_is_created():
    """
    The call runs the reference shot and seeds the frame simulator at once, so draws from the
    global generators after the call and between chunks do not change the frame shots.
    """
    circuit = _random_circuit(3, 6, 4, length=60, width=300)
    expected = _seeded(8, lambda: Program(circuit).sample_detectors(600))
    random.seed(8)
    np.random.seed(8)
    chunks = Program(circuit).iter_detectors(600, chunk_size=100)
    after_call = np.random.random()
    got = []
    for det, obs in chunks:
        np.random.random()
        random.random()
        got.append((det, obs))
    np.testing.assert_array_equal(np.concatenate([g[0] for g in got]), expected[0])
    np.testing.assert_array_equal(np.concatenate([g[1] for g in got]), expected[1])
    _seeded(8, lambda: Program(circuit).sample_detectors(600))
    assert np.random.random() == after_call


def test_iterator_checks_its_arguments_when_it_is_created():
    circuit = _random_circuit(3, 2, 0, length=10)
    for method in (Program(circuit).iter_detectors, Program(circuit).iter_measurements,
                   Program(circuit).sample_detectors, Program(circuit).sample_measurements):
        with pytest.raises(ValueError, match="chunk_size"):
            method(5, chunk_size=0)
        with pytest.raises(TypeError):
            method(5, chunk_size=2.5)
        with pytest.raises(ValueError, match="negative"):
            method(-1)
        with pytest.raises(ValueError, match="dtype"):
            method(5, dtype=np.float64)
    assert list(Program(circuit).iter_detectors(0)) == []
    assert list(Program(circuit).iter_measurements(0, chunk_size=3)) == []
    detectors, _ = Program(circuit).sample_detectors(4, chunk_size=np.int16(1))
    assert detectors.shape[0] == 4


def test_iterator_memory_follows_the_chunk():
    """
    The peak traced memory of iterating in chunks of 2000 shots is the same for 40000 and
    400000 shots, and far below the 400000-shot output.
    """
    circuit = _random_circuit(3, 8, 6, length=80)
    num_columns = sum(op.gate_id in (19, 20) for op in circuit.operations)
    Program(circuit).sample_detectors(10)  # compiles the kernels outside the traced part

    def peak(shots):
        tracemalloc.start()
        try:
            rows = 0
            for det, obs in Program(circuit).iter_detectors(shots, chunk_size=2000):
                rows += len(det)
            return rows, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    small_rows, small = peak(40_000)
    large_rows, large = peak(400_000)
    assert (small_rows, large_rows) == (40_000, 400_000)
    assert large < 1.1 * small + 65536
    assert large < 400_000 * num_columns * 8 / 4


# --------------------------------------------------------------------------
# dtype


@pytest.mark.parametrize("d, auto", [(2, np.uint8), (3, np.uint8), (256, np.uint8), (257, np.uint16), (6, np.uint8),
                                     (65536, np.uint16), (65537, np.uint32), (1000003, np.uint32)])
def test_auto_dtype_is_the_narrowest_unsigned_type_that_holds_d_minus_1(d, auto):
    c = Circuit(2, d)
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.5)
    c.add_gate("X_INV", 1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[0] - rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]")
    detectors, observables = _seeded(2, lambda: Program(c).sample_detectors(40, dtype="auto"))
    values = _seeded(2, lambda: Program(c).sample_measurements(40, dtype="auto"))
    assert detectors.dtype == auto and observables.dtype == auto and values.dtype == auto
    wide = _seeded(2, lambda: Program(c).sample_detectors(40))
    np.testing.assert_array_equal(detectors, wide[0])
    np.testing.assert_array_equal(observables, wide[1])
    np.testing.assert_array_equal(values, _seeded(2, lambda: Program(c).sample_measurements(40)))
    assert values[:, 1].max() == d - 1


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint64, "uint16", "i4"])
def test_every_integer_dtype_that_holds_d_minus_1_gives_the_same_values(dtype):
    circuit = _random_circuit(5, 4, 3)
    expected = _check_against_simulate(lambda: Program(circuit), 30, 3)
    det, obs = _seeded(3, lambda: Program(circuit).sample_detectors(30, dtype=dtype))
    values = _seeded(3, lambda: Program(circuit).sample_measurements(30, dtype=dtype))
    assert det.dtype == np.dtype(dtype) and values.dtype == np.dtype(dtype)
    for got, want in zip((det, obs, values), expected):
        np.testing.assert_array_equal(got.astype(np.int64), want)


@pytest.mark.parametrize("d, dtype", [(257, np.uint8), (257, np.int8), (129, np.int8), (65537, np.uint16),
                                      (2 ** 31 - 1, np.int16), (3, np.float32), (3, np.bool_), (3, object),
                                      (3, np.dtype(">i8")), (3, "Auto"), (3, "not a dtype"), (3, None)])
def test_dtype_that_cannot_hold_d_minus_1_is_refused(d, dtype):
    c = Circuit(1, d)
    c.add_gate("M", 0)
    for method in (Program(c).sample_detectors, Program(c).sample_measurements,
                   Program(c).iter_detectors, Program(c).iter_measurements):
        with pytest.raises(ValueError, match="dtype"):
            method(3, dtype=dtype)


def test_non_linear_value_outside_a_narrow_dtype_is_refused():
    """A float expression can give d itself after % d; int64 keeps it as simulate does, uint8 refuses it."""
    c = Circuit(1, 256)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0] * 0.0 - 1e-20")
    detectors, _ = Program(c).sample_detectors(3)
    _, (expected, _) = Program(c).simulate(shots=4, raw_detector_output=True)
    np.testing.assert_array_equal(detectors, expected.T)
    assert detectors[0, 0] == 256
    with pytest.raises(ValueError, match="DETECTOR 0 has a value outside the range of dtype uint8"):
        Program(c).sample_detectors(3, dtype=np.uint8)


# --------------------------------------------------------------------------
# Linear and non-linear detector expressions


LINEAR_SOURCES = [
    "rec[0]", "rec[0] - rec[1]", "-rec[0]", "+rec[1] - -rec[0]", "2*rec[0] + 3*rec[1] - 7", "5", "0", "-12",
    "10**30 * rec[0] - (3 - 2**70) * rec[1]", "rec[0] % {d}", "(rec[0] - rec[1]) % -{d2}", "(3*rec[1]) % {d0}",
    "rec[0] ** 1 + rec[1] ** 0", "2 ** 100 * rec[0]", "(-3) ** 5 * rec[1] + 0 ** 0", "rec[0] * 4 * 5 - rec[0] * 20",
    "(((rec[0])))", "rec[0] - (rec[1] - (rec[0] - (rec[1] - rec[0])))", "0x1F * rec[1] + 0b101",
    "rec[0] + rec[1]\n - rec[0]", "1 - (2 - (3 - (4 - rec[1])))", "7 * (rec[0] + 2 * (rec[1] - 3 * (rec[0] + 1)))",
]

NON_LINEAR_SOURCES = [
    "rec[0] * rec[1]", "rec[0] ** 2", "rec[0] % ({d} + 1)", "rec[0] // 2", "(rec[0] + rec[1]) % ({d} + 1)",
    "(rec[0] - rec[1]) % (-2*{d})",
    "rec[0] if rec[1] else 1", "abs(rec[0] - rec[1])", "rec[0] ** (1 + 0)", "rec[0] % rec[1] if 0 else rec[1]",
    "rec[0] * 1.0", "rec[0] + True",
]

# Not a complete expression: its function is (rec[0]) + (rec[1]) % d, which only the function itself evaluates.
INCOMPLETE_SOURCE = "rec[0]) + (rec[1]"


def _sources(templates, d):
    return [t.format(d=d, d0=3 * d, d2=2 * d) for t in templates]


@pytest.mark.parametrize("d", [2, 3, 4, 6, 7, 65537, 1000003, 2147483629])
def test_linear_forms_match_the_compiled_functions(d):
    """_linear_form against the compiled detector function on random records, the frame sampler's evaluation."""
    rng = np.random.default_rng(d)
    rows = [rng.integers(0, d, size=200).astype(np.int64) for _ in range(2)]
    rows[0][:2] = [0, d - 1]
    rows[1][:2] = [d - 1, 0]
    for source in _sources(LINEAR_SOURCES, d):
        form = _linear_form(source, d)
        assert form is not None, source
        constant, terms = form
        expected = _detector_value(_compile_detector(source, d), rows)
        got = (constant + sum(c * rows[j] for j, c in terms.items())) % d
        np.testing.assert_array_equal(np.broadcast_to(got, (200,)), np.broadcast_to(expected, (200,)), err_msg=source)
        assert all(0 < c < d for c in terms.values()) and 0 <= constant < d
    for source in _sources(NON_LINEAR_SOURCES, d):
        assert _linear_form(source, d) is None, source


def _long_sum(terms):
    return " + ".join(f"{k}*rec[{k % 50}]" for k in range(terms))


def _longest_sum_python_handles(candidates):
    """
    The first of `candidates` (numbers of terms) that this Python parses and compiles as a chain of
    operators: Python 3.11 stops at about 3000, and Python 3.13 on Windows at about 3000 too (a
    RecursionError), while 3.12 on Linux and macOS and 3.14 take 5000 and more.
    """
    for terms in candidates:
        source = _long_sum(terms)
        try:
            ast.parse("(" + source + ")", mode="eval")
            compile("lambda rec: (" + source + ")", "<sum>", "eval")
        except RecursionError:
            continue
        return terms
    raise AssertionError("no candidate length of sum compiles")


def test_long_and_deep_linear_sources():
    """A long sum and a right-nested difference as deep as Python parses (200 parentheses)."""
    d = 1000003
    # Longer than the default recursion limit of 1000 in any case: the form is built without recursion.
    terms = _longest_sum_python_handles((5000, 2500, 1500))
    long_sum = _long_sum(terms)
    deep = "rec[0]" + "".join(f" - (rec[{k % 50}]" for k in range(1, 150)) + ")" * 149
    rng = np.random.default_rng(0)
    rows = [rng.integers(0, d, size=50).astype(np.int64) for _ in range(50)]
    for source in (long_sum, deep):
        constant, terms = _linear_form(source, d)
        got = (constant + sum(c * rows[j] % d for j, c in terms.items())) % d
        np.testing.assert_array_equal(got, _detector_value(_compile_detector(source, d), rows))


@pytest.mark.parametrize("d", [2, 3, 6, 65537])
def test_linear_and_non_linear_detectors_match_simulate(d):
    """Every source above as a detector and an observable: the linear ones go through the kernel, the rest through their functions."""
    c = Circuit(3, d)
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.4)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("N2", 1, 2, prob=0.4)
    c.add_gate("M_X", 2)
    c.add_gate("RESET", 1)
    c.add_gate("M", 1)
    linear = _sources(LINEAR_SOURCES, d)
    # Sources that simulate itself cannot evaluate on rows (the truth value of a row) are left out.
    non_linear = [s for s in _sources(NON_LINEAR_SOURCES, d) if s != "rec[0] if rec[1] else 1"] + [INCOMPLETE_SOURCE]
    for k, source in enumerate(linear + non_linear):
        shifted = source.replace("rec[0]", f"rec[{k % 4}]").replace("rec[1]", f"rec[-{1 + k % 3}]")
        c.add_gate("DETECTOR", expr=shifted)
        c.add_gate("LOGICAL_OBSERVABLE", expr=shifted)
    detectors, observables, _ = _check_against_simulate(lambda: Program(c), 300, 5)
    # The sources really took both paths.
    info = Program._build_ir([c], 1, sample_noise=False, num_qudits=3)[2]
    rows = np.arange(4)
    split = _DetectorProgram(info, rows, d)
    assert len(split.other[False]) == len(non_linear) and len(split.other[True]) == len(non_linear)
    assert split.linear[False][4].shape[0] == len(linear)
    assert detectors.shape == (300, len(linear) + len(non_linear))
    assert (detectors != 0).any() and (observables != 0).any()


# --------------------------------------------------------------------------
# Large dimensions


@pytest.mark.parametrize("d", [65537, 1000003, 2147483629])
def test_large_dimensions_match_simulate_through_the_chunked_path(d):
    """Fixed-seed agreement with simulate at large prime d, with auto dtype (uint32) and several chunks."""
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.3)
    c.add_gate("X_INV", 2)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("MUL", 1, a=d - 2)
    c.add_gate("CNOT_INV", 1, 2)
    c.add_gate("N2", 1, 3, prob=0.3)
    c.add_gate("H", 3)
    c.add_gate("N1", 3, noise_channel="d", prob=0.3)
    c.add_gate("M", [2, 0, 1])
    c.add_gate("M_X", 3)
    c.add_gate("DETECTOR", expr="rec[-4] - rec[-3] + rec[-2]")
    c.add_gate("DETECTOR", expr=f"{d - 1} * rec[-1] + {10 ** 20} * rec[0]")
    c.add_gate("DETECTOR", expr="rec[-4] * rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] + rec[-2] ** 1")
    make_program = lambda: Program(c)
    detectors, observables, values, _ = _simulate_arrays(make_program, 500, 9)
    # Columns 0 to 3 are the RESETs at the start, always 0.  Column 4 (M of qudit 2) varies.
    assert values.max() > 2 ** 15 and len(np.unique(values[:, 4])) > 10
    for chunk_size in (1, 77, 500):
        got = _iterated(make_program, 500, 9, chunk_size, dtype=np.uint32)
        for a, b in zip(got, (detectors, observables, values)):
            np.testing.assert_array_equal(a, b)
    det, obs = _seeded(9, lambda: make_program().sample_detectors(500, dtype="auto", chunk_size=64))
    assert det.dtype == np.uint32
    np.testing.assert_array_equal(det, detectors)
    np.testing.assert_array_equal(obs, observables)
    np.testing.assert_array_equal(_seeded(9, lambda: make_program().sample_measurements(500, dtype="auto")), values)


# --------------------------------------------------------------------------
# Pauli-table noise (N1 and N2 with pauli_probs)


@pytest.mark.parametrize("d", [2, 3, 6, 2147483629])
def test_pauli_table_noise_matches_simulate_chunked_and_unchunked(d):
    """N1 and N2 with pauli_probs go through the frame kernel's table noise in every method, as in simulate."""
    top = d - 1
    c = Circuit(4, d)
    c.add_gate("RESET", [0, 1, 2, 3])
    c.add_gate("N1", [0, 1], pauli_probs={"X": 0.2, f"X{top}Z": 0.1, "Z": 0.05})
    c.add_gate("H", 2)
    c.add_gate("N2", 1, 2, pauli_probs={"X,Z": 0.15, f"I,X{top}": 0.1, (1, 1, top, 1): 0.05})
    c.add_gate("CNOT", 0, 3)
    c.add_gate("N1", 3, pauli_probs={(top, 0): 0.3})
    c.add_gate("H_INV", 2)
    c.add_gate("M", [3, 0, 1])
    c.add_gate("M_X", 2)
    c.add_gate("DETECTOR", expr="rec[-4] - rec[-3]")
    c.add_gate("DETECTOR", expr="rec[-2] + 2*rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-3] * rec[-2]")
    make_program = lambda: Program(c)
    detectors, observables, values = _check_against_simulate(make_program, 600, 4)
    # Columns 4 and 5 (M of qudits 3 and 0) are 0 without noise, so the tables fired.
    assert (values[:, 4] != 0).any() and (values[:, 5] != 0).any()
    for chunk_size in (1, 77, 600):
        got = _iterated(make_program, 600, 4, chunk_size)
        for a, b in zip(got, (detectors, observables, values)):
            np.testing.assert_array_equal(a, b)
        det, obs = _seeded(4, lambda: make_program().sample_detectors(600, chunk_size=chunk_size, dtype="auto"))
        np.testing.assert_array_equal(det, detectors)
        np.testing.assert_array_equal(obs, observables)
