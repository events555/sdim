"""
The phase space engine behind Program: sample_measurements(method="phase_space") and the frame
samplers' reference="phase_space", with the results and the tableau that they leave to be read.
"""

import copy
import pickle
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _phase_shots
from sdim.tableau import _draws
from sdim.tableau._draws import private_draws
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau
from tests import _phase_space as reference_law
from tests.test_phase_space import random_circuit
from tests.test_phase_space_engine import BIG, COMPOSITE, chi_squared, counts_of, noise_terms

DIMENSIONS = (3, 5, 7, *BIG, *COMPOSITE)


def noisy_circuit(q, seed=0, n=4, noise=3):
    return random_circuit(random.Random(seed), q, n, 40, 8, noise=noise)


def with_detectors(q):
    """A small memory circuit with noise, detectors and an observable."""
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("M", 0)
    for _ in range(3):
        c.add_gate("N1", [0, 1], noise_channel="d", prob=0.2)
        c.add_gate("CNOT", 0, 2)
        c.add_gate("CNOT_INV", 1, 2)
        c.add_gate("M", 2)
        c.add_gate("RESET", 2)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[2] - rec[1]")
    c.add_gate("DETECTOR", expr="rec[3] - rec[2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[4] - rec[0]")
    return c


class Outcomes:
    """A generator whose random measurements give the listed outcomes."""

    def __init__(self, values):
        self.values = list(values)

    def choice(self, options):
        value = self.values.pop(0)
        assert value in options
        return value


@pytest.fixture(autouse=True)
def weyl_outcomes(monkeypatch):
    """A WeylTableau takes an outcome of `Outcomes` too, if it is one of kappa + eta k."""
    draw = WeylTableau._generate_measurement_outcome

    def outcome(kappa, eta, dimension):
        source = _draws.outcome_generator()
        if type(source) is not Outcomes:
            return draw(kappa, eta, dimension)
        value = source.values.pop(0)
        assert (value - kappa) % eta == 0
        return value

    monkeypatch.setattr(WeylTableau, "_generate_measurement_outcome", staticmethod(outcome))


def in_order(program):
    """The results of the last shot in circuit order."""
    rounds = [0] * len(program.measurement_results)
    out = []
    for circuit in program.circuits:
        for op in circuit.operations:
            if op.name in ("M", "M_X", "RESET"):
                out.append(program.measurement_results[op.qudit_index][rounds[op.qudit_index]][0])
                rounds[op.qudit_index] += 1
    return out


def without_noise(circuits):
    out = []
    for c in circuits:
        kept = Circuit(c.num_qudits, c.dimension)
        kept.operations = [op for op in c.operations if op.name not in ("N1", "N2")]
        out.append(kept)
    return out


def assert_state(program, row, initial=None):
    """
    The kept results are `row`, and the kept flags and tableau those of a tableau shot that gives the
    same outcomes.  With noise only the flags and the X and Z blocks are compared.
    """
    results = in_order(program)
    assert [r.measurement_value for r in results] == row.tolist()
    drawn = [r.measurement_value for r in results if not r.deterministic]
    circuits = without_noise(program.circuits)
    noisy = any(len(a.operations) != len(b.operations) for a, b in zip(circuits, program.circuits))
    other = Program(circuits[0]) if initial is None else Program(circuits[0], tableau=copy.deepcopy(initial))
    for c in circuits[1:]:
        other.append_circuit(c)
    with private_draws(Outcomes(drawn)):
        other.sample_measurements(1, method="tableau")
    assert [r.deterministic for r in in_order(other)] == [r.deterministic for r in results]
    ours, theirs = program.stabilizer_tableau, other.stabilizer_tableau
    names = ["x_block", "z_block"] + ["phase_vector"] * (not noisy)
    if type(ours) is ExtendedTableau:
        names += ["destab_x_block", "destab_z_block"]
    for name in names:
        assert np.array_equal(getattr(ours, name), getattr(theirs, name)), name
    if noisy:
        # Measuring again gives the outcomes that the shot left behind.
        last = {}
        for circuit in program.circuits:
            for op in circuit.operations:
                last[op.qudit_index] = op.name
                if op.target_index is not None:
                    last[op.target_index] = op.name
        final = [r[-1][0].measurement_value if r else None for r in program.measurement_results]
        again = Circuit(ours.num_qudits, ours.dimension)
        measured = sorted(a for a, name in last.items() if name == "M")
        again.add_gate("M", measured)
        repeated = Program(again, tableau=copy.deepcopy(ours)).simulate(shots=1)
        assert measured and all(r.deterministic for r in repeated)
        assert [r.measurement_value for r in repeated] == [final[a] for a in measured]


@pytest.mark.parametrize("q", (3, 5))
def test_law_of_raw_records(q):
    statistic, freedom = 0.0, 0
    random.seed(q)
    np.random.seed(q)
    for seed in range(12):
        c = random_circuit(random.Random(seed), q, 2, 14, 3, noise=2 if q == 3 else 1)
        rows = Program(c).sample_measurements(8000, method="phase_space", dtype="auto")
        assert rows.dtype == np.uint8 and rows.flags.c_contiguous
        s, f = chi_squared(counts_of(rows), reference_law.record_law(c, noise_terms), 8000)
        statistic, freedom = statistic + s, freedom + f
    assert abs(statistic - freedom) < 5 * np.sqrt(2 * freedom) + 1


@pytest.mark.parametrize("q", DIMENSIONS)
@pytest.mark.parametrize("noise", (0, 3))
def test_last_shot(q, noise):
    """measurement_results and stabilizer_tableau hold the last shot."""
    for seed in range(6):
        program = Program(noisy_circuit(q, seed, noise=noise))
        rows = program.sample_measurements(1 + 40 * (seed % 2), method="phase_space")
        assert rows.dtype == np.int64
        assert_state(program, rows[-1])


@pytest.mark.parametrize("q", (3, 65537))
def test_other_initial_tableaus(q):
    first = Program(noisy_circuit(q, 1, noise=0))
    first.simulate(shots=1)
    basis = ExtendedTableau(4, q)
    basis.phase_vector[:] = (1, 0, 2, 1)
    for tableau in (first.stabilizer_tableau, basis):
        program = Program(noisy_circuit(q, 2, noise=0), tableau=copy.deepcopy(tableau))
        rows = program.sample_measurements(30, method="phase_space")
        assert_state(program, rows[-1], tableau)
    c = Circuit(4, q)
    c.add_gate("M", [0, 1, 2, 3])
    rows = Program(c, tableau=basis).sample_measurements(3, method="phase_space")
    assert (rows == Program(c, tableau=basis).sample_measurements(1, method="tableau")).all()


def test_two_circuits():
    program = Program(noisy_circuit(5, 1, noise=0))
    program.append_circuit(noisy_circuit(5, 2, noise=0))
    rows = program.sample_measurements(3, method="phase_space")
    assert_state(program, rows[-1])


def test_seeds():
    program = Program(noisy_circuit(3))

    def rows(a, b):
        random.seed(a)
        np.random.seed(b)
        return program.sample_measurements(100, method="phase_space")

    one = rows(1, 1)
    assert np.array_equal(one, rows(1, 1))
    assert not np.array_equal(one, rows(2, 1)) and not np.array_equal(one, rows(1, 2))
    random.seed(1)
    np.random.seed(1)
    state = random.getstate(), np.random.get_state()[2]
    assert program.sample_measurements(0, method="phase_space").shape == (0, one.shape[1])
    assert state == (random.getstate(), np.random.get_state()[2])


@pytest.mark.parametrize("q", DIMENSIONS)
def test_reference_shot(q):
    """The frame shots with the other reference shot: the same shifts and detectors, another reference."""
    c = with_detectors(q)
    for repeat in range(3):         # the later calls run from the caches
        ours, theirs = Program(c), Program(c)
        for shots in (0, 1, 70):
            np.random.seed(repeat)
            random.seed(repeat)
            a = ours.sample_measurements(shots, reference="phase_space")
            after = random.getstate()
            random.seed(repeat)
            random.getrandbits(64)
            assert after == random.getstate()
            np.random.seed(repeat)
            b = theirs.sample_measurements(shots)
            first, second = ([r.measurement_value for r in in_order(p)] for p in (ours, theirs))
            assert np.array_equal((a - np.array(first)) % q, (b - np.array(second)) % q)
            assert ((a >= 0) & (a < q)).all()
            assert np.random.randint(2 ** 40, dtype=np.int64) == _after(repeat, shots, theirs)
            assert_state_of_reference(ours, c)

            np.random.seed(repeat)
            pairs = [ours.sample_detectors(shots, reference="phase_space")]
            np.random.seed(repeat)
            pairs.append(theirs.sample_detectors(shots))
            for x, y in zip(*pairs):
                assert np.array_equal(x, y) and x.dtype == y.dtype
            assert_state_of_reference(ours, c)
    np.random.seed(3)
    chunks = list(ours.iter_detectors(70, chunk_size=20, reference="phase_space"))
    np.random.seed(3)
    whole = theirs.sample_detectors(70)
    assert np.array_equal(np.concatenate([d for d, _ in chunks]), whole[0])
    random.seed(4)
    np.random.seed(4)
    chunks = list(ours.iter_measurements(70, chunk_size=20, reference="phase_space"))
    random.seed(4)
    np.random.seed(4)
    assert np.array_equal(np.concatenate(chunks), ours.sample_measurements(70, reference="phase_space"))


def _after(seed, shots, program):
    """NumPy's next number after a default call from this seed."""
    np.random.seed(seed)
    program.sample_measurements(shots)
    return np.random.randint(2 ** 40, dtype=np.int64)


def assert_state_of_reference(program, circuit):
    clean = without_noise([circuit])[0]
    values = [r.measurement_value for r in in_order(program)]
    drawn = [r.measurement_value for r in in_order(program) if not r.deterministic]
    check = Program(clean)
    with private_draws(Outcomes(drawn)):
        row = check.sample_measurements(1, method="tableau")[0]
    assert row.tolist() == values
    for name in ("x_block", "z_block", "phase_vector"):
        assert np.array_equal(getattr(program.stabilizer_tableau, name), getattr(check.stabilizer_tableau, name))


def test_nothing_runs_on_the_tableau_before_it_is_read(monkeypatch):
    program = Program(with_detectors(3))
    run = Program._simulate_tableau

    def refuse(*args, **kwargs):
        raise AssertionError("ran a tableau shot")

    monkeypatch.setattr(Program, "_simulate_tableau", refuse)
    program.sample_measurements(5, method="phase_space")
    program.sample_measurements(5, reference="phase_space")
    program.sample_detectors(5, reference="phase_space")
    monkeypatch.setattr(Program, "_simulate_tableau", run)
    state = random.getstate()
    assert len(in_order(program)) == 9
    assert random.getstate() == state


def test_setting_one_of_the_two_keeps_the_other():
    program = Program(with_detectors(3))
    rows = program.sample_measurements(4, method="phase_space")
    program.stabilizer_tableau = mine = ExtendedTableau(3, 3)
    assert [r.measurement_value for r in in_order(program)] == rows[-1].tolist()
    assert program.stabilizer_tableau is mine


def test_cache(monkeypatch):
    """One build for calls on the same circuit, and a new one after each kind of change."""
    built = []
    init = _phase_shots.PointCache.__init__
    monkeypatch.setattr(_phase_shots.PointCache, "__init__", lambda self, p: (built.append(1), init(self, p))[1])
    c = with_detectors(3)
    program = Program(c)
    for _ in range(2):
        rows = program.sample_measurements(4, method="phase_space")
        program.sample_detectors(4, reference="phase_space")
    assert len(built) == 1
    program.sample_measurements(4, method="phase_space")
    kept = program._pending_reference.values.tolist()
    c.add_gate("H", 0)          # after the call: its shot is still that of the circuit before
    c.add_gate("M_X", 0)
    assert sum(len(rounds) for rounds in program.measurement_results) == len(kept) == rows.shape[1]
    rows = program.sample_measurements(4, method="phase_space")
    assert len(built) == 2 and rows.shape[1] == len(kept) + 1
    next(op for op in c.operations if op.name == "N1").params["prob"] = 1.0
    program.sample_measurements(4, method="phase_space")
    assert len(built) == 3
    tableau = ExtendedTableau(3, 3)
    tableau.phase_vector[:] = 1
    program.initial_tableau = tableau
    program.sample_measurements(4, method="phase_space")
    assert len(built) == 4


def test_starts_at_composite_dimensions():
    c = Circuit(2, 9)
    c.add_gate("H", 0)
    c.add_gate("M", [0, 1])
    assert not Program(c, tableau=WeylTableau(2, 9)).sample_measurements(9, method="phase_space")[:, 1].any()
    used = Program(c)
    used.simulate(shots=1)
    used.stabilizer_tableau.x(1)
    with pytest.raises(ValueError, match="starts a WeylTableau"):
        Program(c, tableau=used.stabilizer_tableau).sample_measurements(1, method="phase_space")


def test_reading_a_composite_shot_leaves_random_alone():
    program = Program(noisy_circuit(9))
    program.sample_measurements(2, method="phase_space")
    state = random.getstate()
    assert program.stabilizer_tableau.num_qudits == 4
    assert random.getstate() == state


def test_params_that_cannot_be_copied():
    class Probability(float):
        def __deepcopy__(self, memo):
            raise TypeError("no copies")

    c = with_detectors(3)
    next(op for op in c.operations if op.name == "N1").params["prob"] = Probability(0.5)
    program = Program(c)
    for options in ({"method": "phase_space"}, {"reference": "phase_space"}):
        rows = program.sample_measurements(4, **options)
        assert program.__dict__.get("_point_cache") is None and program._pending_reference is None
        assert len(in_order(program)) == rows.shape[1]
    program.sample_measurements(4, method="phase_space")
    start = ExtendedTableau(3, 3)
    start.hadamard(0)
    program = Program(c, tableau=start)
    rows = program.sample_measurements(4, method="phase_space")
    assert [r.measurement_value for r in in_order(program)] == rows[-1].tolist()


def test_numpy_dimension():
    c = Circuit(2, np.int64(5))
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    rows = Program(c).sample_measurements(20, method="phase_space")
    assert (rows[:, 0] == rows[:, 1]).all() and rows.max() < 5
    assert Program(c).sample_measurements(20, reference="phase_space").shape == (20, 2)


@pytest.mark.parametrize("make", (copy.copy, copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p))))
def test_copies(make):
    program = Program(with_detectors(5))
    rows = program.sample_measurements(4, method="phase_space")
    other = make(program)
    assert [r.measurement_value for r in in_order(other)] == rows[-1].tolist()
    assert other.sample_measurements(2, method="phase_space").shape == (2, rows.shape[1])


@pytest.mark.parametrize("dtype", (np.uint8, np.int16, np.int32, "auto", np.uint64))
def test_dtypes(dtype):
    program = Program(with_detectors(3))
    random.seed(1)
    np.random.seed(1)
    expected = program.sample_measurements(80, method="phase_space")
    random.seed(1)
    np.random.seed(1)
    rows = program.sample_measurements(80, method="phase_space", dtype=dtype)
    assert np.array_equal(rows, expected)
    assert rows.dtype == (np.uint8 if dtype == "auto" else np.dtype(dtype))


def test_refusals():
    for q in (2, 4, 18, 6):
        c = Circuit(1, q)
        c.add_gate("M", 0)
        for options in ({"method": "phase_space"}, {"reference": "phase_space"}):
            with pytest.raises(ValueError, match="odd dimension"):
                Program(c).sample_measurements(2, **options)
    program = Program(with_detectors(3))
    with pytest.raises(ValueError, match="method must be"):
        program.sample_measurements(1, method="point")
    with pytest.raises(ValueError, match="reference must be"):
        program.sample_measurements(1, reference="point")
    with pytest.raises(ValueError, match="reference must be"):
        program.iter_detectors(1, reference=None)
    for call in (lambda: program.sample_measurements(1, method="tableau", reference="phase_space"),
                 lambda: program.sample_measurements(1, method="phase_space", reference="phase_space"),
                 lambda: program.sample_detectors(1, method="dem", reference="phase_space")):
        with pytest.raises(ValueError, match="runs no reference shot"):
            call()
    with pytest.raises(ValueError, match="negative"):
        program.sample_measurements(-1, method="phase_space")
    with pytest.raises(ValueError, match="chunk_size"):
        program.sample_measurements(1, method="phase_space", chunk_size=0)
    with pytest.raises(ValueError):
        program.sample_measurements(1, method="phase_space", bit_packed=True)
    with pytest.raises(TypeError):
        program.sample_measurements(1.5, method="phase_space")
    c = Circuit(4, 3)
    c.add_gate("M", 0)
    tableau = ExtendedTableau(4, 3)
    tableau.hadamard(0)
    with pytest.raises(ValueError, match="basis state"):
        Program(c, tableau=tableau).sample_measurements(1, reference="phase_space")
    c.add_gate("DETECTOR", expr="rec[4]")
    for options in ({"method": "phase_space"}, {"reference": "phase_space"}):
        with pytest.raises(ValueError):
            Program(c).sample_measurements(1, **options)
