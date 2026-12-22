"""
Tests for the compiled gate loop of the tableau shots (sdim/tableau/tableau_runner.py).

The oracle is the gate-by-gate loop of `Program._simulate_tableau`, which is still there and still
runs when `TableauRunner.compile` returns None, plus records that the code before the compiled
loop produced (tests/testdata/tableau_runner_records.json).  For fixed seeds of `random` and
`np.random`, both loops must give the same measurement record, value for value, the same final
tableau, and leave both generators in the same state.
"""

import contextlib
import copy
import json
import math
import os
import pickle
import random
import time

import numpy as np
import pytest

from sdim.circuit import Circuit, CircuitInstruction
from sdim.program import Program
from sdim.tableau import tableau_runner
from sdim.tableau.tableau_optimized import _det_measure_kernel, _first_x_kernel
from sdim.tableau.tableau_runner import TableauRunner, _count_x_kernel, _det_phase_counted


TABLEAU_ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block",
                  "destab_phase_vector")
ONE_QUDIT = ["H", "H_INV", "P", "P_INV", "X", "X_INV", "Z", "Z_INV", "I", "M", "M_X", "RESET"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
LARGE_PRIMES = [65537, 1000003, 2147483629]
FIXTURE = os.path.join(os.path.dirname(__file__), "testdata", "tableau_runner_records.json")


def build_circuit(d, n, depth, seed, noise=True):
    """
    A random circuit with every gate the tableau runs: Cliffords, Paulis, MUL, M, M_X, RESET,
    noise, detectors and TICKs, some on negative qudit indices.  Deterministic for a seed.
    """
    rng = random.Random(seed)
    circuit = Circuit(n, d)
    for _ in range(depth):
        r = rng.random()
        if r < 0.35 and n > 1:
            a, b = rng.sample(range(n), 2)
            if rng.random() < 0.2:
                a -= n
            circuit.add_gate(rng.choice(TWO_QUDIT), a, b)
        elif r < 0.75:
            q = rng.randrange(n)
            if rng.random() < 0.2:
                q -= n
            circuit.add_gate(rng.choice(ONE_QUDIT), q)
        elif r < 0.8 and d > 2:
            scalar = rng.randrange(1, d)
            while math.gcd(scalar, d) != 1:
                scalar = rng.randrange(1, d)
            circuit.add_gate("MUL", rng.randrange(n), a=scalar)
        elif r < 0.9 and noise:
            if rng.random() < 0.5 or n < 2:
                circuit.add_gate("N1", rng.randrange(n), prob=0.4, noise_channel=rng.choice("dfp"))
            else:
                circuit.add_gate("N2", *rng.sample(range(n), 2), prob=0.4)
        elif r < 0.95:
            circuit.add_gate("TICK")
        else:
            circuit.add_gate("M", rng.randrange(n))
            circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("M", list(range(n)))
    return circuit


def memory_circuit(d, data, rounds, noise=0.01):
    """
    A repetition code memory circuit with data qudits 0 .. data - 1 and ancillas after them, the
    shape of the surface code circuits whose reference shot this loop is for: only Z checks, so
    every stabilizer stays free of X powers and every measurement is deterministic.
    """
    n = 2 * data - 1
    circuit = Circuit(n, d)
    ancillas = list(range(data, n))
    circuit.add_gate("RESET", list(range(n)))
    for round_index in range(rounds):
        for k, a in enumerate(ancillas):
            circuit.add_gate("CNOT", k, a)
            circuit.add_gate("N2", k, a, prob=noise)
        for k, a in enumerate(ancillas):
            circuit.add_gate("CNOT_INV", k + 1, a)
            circuit.add_gate("N2", k + 1, a, prob=noise)
        circuit.add_gate("N1", list(range(data)), prob=noise)
        circuit.add_gate("M", ancillas)
        for k in range(len(ancillas)):
            back = len(ancillas) - k
            if round_index == 0:
                circuit.add_gate("DETECTOR", expr=f"rec[-{back}]")
            else:
                circuit.add_gate("DETECTOR", expr=f"rec[-{back}] - rec[-{back + len(ancillas)}]")
        circuit.add_gate("RESET", ancillas)
        circuit.add_gate("TICK")
    circuit.add_gate("M", list(range(data)))
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{data}]")
    return circuit


@contextlib.contextmanager
def gate_by_gate():
    """Runs `Program._simulate_tableau` on its gate-by-gate loop, the oracle."""
    original = TableauRunner.__dict__["compile"]
    TableauRunner.compile = classmethod(lambda cls, *args, **kwargs: None)
    try:
        yield
    finally:
        TableauRunner.compile = original


@contextlib.contextmanager
def counting_runs():
    """Counts the shots that the compiled loop runs (`run`, or one shot in sdim._native)."""
    original = TableauRunner.run
    count = [0]

    def run(self, *args, **kwargs):
        count[0] += 1
        yield from original(self, *args, **kwargs)

    def counted(name):
        method = getattr(TableauRunner, name)

        def call(self, *args, **kwargs):
            shot = name in ("run_lazy_shot", "run_lazy_results")
            count[0] += shot
            try:
                out = method(self, *args, **kwargs)
            except BaseException:
                count[0] += not shot
                raise
            count[0] += out is not None and not shot
            return out
        return method, call

    natives = {name: counted(name) for name in ("_native_records", "run_lazy_shot", "run_lazy_results")}
    TableauRunner.run = run
    for name, (_, call) in natives.items():
        setattr(TableauRunner, name, call)
    try:
        yield count
    finally:
        TableauRunner.run = original
        for name, (method, _) in natives.items():
            setattr(TableauRunner, name, method)


@pytest.fixture(params=["narrow", "int64"])
def always_compile(monkeypatch, request):
    """
    The compiled loop for every size of circuit, not only where it is the faster one, with noiseless
    shots on the narrow copy of the tableau or on its own int64 arrays.
    """
    monkeypatch.setattr(tableau_runner, "_MIN_WORK", 0)
    monkeypatch.setattr(tableau_runner, "_MIN_WORK_NOISY", 0)
    monkeypatch.setattr(tableau_runner, "_MIN_PER_SHOT", 0)
    monkeypatch.setattr(tableau_runner, "_QUDITS_SQUARED_PER_OPERATION", 2**62)
    monkeypatch.setattr(tableau_runner, "_NARROW_OPERATIONS_PER_QUDIT", 0 if request.param == "narrow" else 2**62)


def _results(out):
    """The returned measurements and detectors as plain, comparable values."""
    def one(r):
        return (type(r.qudit_index).__name__, r.qudit_index, r.deterministic,
                type(r.measurement_value).__name__, r.measurement_value)

    def nested(m):
        return [[[one(r) for r in shots] for shots in rounds] for rounds in m]

    if isinstance(out, tuple):
        measurements, detectors = out
        if isinstance(detectors, tuple):
            detectors = [np.asarray(a).tolist() for a in detectors]
        else:
            detectors = {key: [(e["label"], np.asarray(e["data"]).tolist()) for e in entries]
                         for key, entries in detectors.items()}
        return nested(measurements), detectors
    if out and isinstance(out[0], list):
        return nested(out)
    return [one(r) for r in out]


def _simulate(circuit, seed, use_runner, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    program = Program(circuit)
    with (contextlib.nullcontext() if use_runner else gate_by_gate()):
        out = program.simulate(**kwargs)
    tableau = program.stabilizer_tableau
    arrays = [getattr(tableau, name).tolist() for name in TABLEAU_ARRAYS if hasattr(tableau, name)]
    return _results(out), arrays, (random.random(), float(np.random.random()))


MODES = [
    pytest.param(dict(shots=1), id="one-shot"),
    pytest.param(dict(shots=4, raw_detector_output=True), id="frame"),
    pytest.param(dict(shots=3), id="frame-dicts"),
    pytest.param(dict(shots=3, force_tableau=True), id="tableau-shots"),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("d", [2, 3, 5, 7, 11])
def test_matches_gate_loop_on_random_circuits(always_compile, d, mode):
    with counting_runs() as runs:
        for seed in range(12):
            circuit = build_circuit(d, 1 + seed % 6, 40 + 5 * seed, seed)
            new = _simulate(circuit, seed, True, **mode)
            old = _simulate(circuit, seed, False, **mode)
            assert new == old, (d, seed)
    assert runs[0] > 0


def _compile_seconds(buffer):
    """The wall time of the compiles in a numba "numba:compile" recorder's buffer, nested ones counted once."""
    total, depth, begin = 0.0, 0, None
    for stamp, event in buffer:
        if event.is_start:
            if depth == 0:
                begin = stamp
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                total += stamp - begin
    return total


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_matches_gate_loop_at_large_dimension(always_compile, d, mode):
    from numba.core import event
    # numba compiles the kernels for the int32 copy of the tableau on their first call, 15 to 30 s on
    # a cold cache, so the time bound leaves out the compiles (not the loads from numba's cache).
    with event.install_recorder("numba:compile") as compiles:
        start = time.time()
        with counting_runs() as runs:
            for seed in range(6):
                circuit = build_circuit(d, 2 + seed % 5, 60, 100 + seed)
                assert _simulate(circuit, seed, True, **mode) == _simulate(circuit, seed, False, **mode)
        elapsed = time.time() - start
    assert runs[0] > 0
    assert elapsed - _compile_seconds(compiles.buffer) < 20


@pytest.mark.parametrize("d", [2, 3] + LARGE_PRIMES)
def test_memory_circuit_matches_gate_loop(d):
    # Large enough for the compiled loop without lowering its thresholds.
    circuit = memory_circuit(d, 25, 6)
    for mode in (dict(shots=1), dict(shots=20, raw_detector_output=True),
                 dict(shots=2, force_tableau=True)):
        with counting_runs() as runs:
            new = _simulate(circuit, 7, True, **mode)
        assert runs[0] > 0
        assert new == _simulate(circuit, 7, False, **mode)


def test_records_match_the_code_before_the_compiled_loop(always_compile, monkeypatch):
    from sdim import frame_chain

    # The saved detector rows use the original stream. Check the chain against the
    # gate-by-gate loop on the same circuits without replacing the saved records.
    monkeypatch.setattr(frame_chain, "ENABLED", False)
    with open(FIXTURE) as f:
        cases = json.load(f)
    assert len(cases) >= 20
    with counting_runs() as runs:
        for case in cases:
            if case["kind"] == "memory":
                circuit = memory_circuit(case["d"], case["data"], case["rounds"])
            else:
                circuit = build_circuit(case["d"], case["n"], case["depth"], case["circuit_seed"])
            random.seed(case["seed"])
            np.random.seed(case["seed"])
            program = Program(circuit)
            if case["shots"] == 1:
                out = program.simulate(shots=1)
                values = [[r.deterministic, r.measurement_value] for r in out]
            else:
                measurements, (detectors, observables) = program.simulate(
                    shots=case["shots"], raw_detector_output=True)
                values = [[shots[0].deterministic, shots[0].measurement_value]
                          for rounds in measurements for shots in rounds]
                assert detectors.tolist() == case["detectors"]
                assert observables.tolist() == case["observables"]
            assert values == case["values"], case
            assert random.random() == case["next_random"]
            assert float(np.random.random()) == case["next_numpy"]
            if case["shots"] > 1:
                with monkeypatch.context() as modes:
                    modes.setattr(frame_chain, "ENABLED", True)
                    opts = dict(shots=case["shots"], raw_detector_output=True)
                    assert _simulate(circuit, case["seed"], True, **opts) == _simulate(
                        circuit, case["seed"], False, **opts), case
    assert runs[0] > 0


@pytest.mark.parametrize("d", [4, 6, 9, 10])
def test_composite_dimension_keeps_the_gate_loop(always_compile, d):
    circuit = build_circuit(d, 4, 60, d)
    program = Program(circuit)
    assert TableauRunner.compile(program.circuits, program.initial_tableau,
                                 program._qudit_positions) is None
    for mode in (dict(shots=1), dict(shots=3, raw_detector_output=True)):
        with counting_runs() as runs:
            new = _simulate(circuit, 3, True, **mode)
        assert runs[0] == 0
        assert new == _simulate(circuit, 3, False, **mode)


@pytest.mark.parametrize("d", [2, 3, 7] + LARGE_PRIMES)
def test_det_phase_shortcut_matches_the_kernel(d):
    # Stabilizers with and without X powers, so both branches of _det_phase_counted run.
    checked = 0
    for seed in range(30):
        circuit = build_circuit(d, 5, 30, 1000 + seed, noise=False)
        if seed % 2:
            circuit = memory_circuit(d, 3, 2, noise=0.0)
        program = Program(circuit)
        program.simulate(shots=1)
        t = program.stabilizer_tableau
        xcount = np.zeros(t.num_qudits, dtype=np.int64)
        _count_x_kernel(t.x_block, xcount)
        d_, order, po = t._fast_params()
        for q in range(t.num_qudits):
            first, _ = _first_x_kernel(t.x_block, q, d)
            if first >= 0:
                continue
            expected = _det_measure_kernel(t.x_block, t.z_block, t.phase_vector, t.destab_x_block,
                                           q, d, order, po)
            assert _det_phase_counted(t.x_block, t.z_block, t.phase_vector, t.destab_x_block,
                                      xcount, q, d, order, po) == expected
            checked += 1
    assert checked > 50


def test_counts_follow_every_gate(always_compile):
    # After each shot, the X counts the runner kept must equal a fresh count.
    kept = []
    original = TableauRunner.run

    def run(self, tableau, apply_gate, noise_on):
        results = list(original(self, tableau, apply_gate, noise_on))
        fresh = np.zeros(tableau.num_qudits, dtype=np.int64)
        _count_x_kernel(tableau.x_block, fresh)
        kept.append((self._last_xcount.copy(), fresh))
        yield from results

    TableauRunner.run = run
    try:
        for seed in range(20):
            Program(build_circuit(5, 4, 80, 500 + seed)).simulate(shots=1)
    finally:
        TableauRunner.run = original
    assert len(kept) == 20
    for xcount, fresh in kept:
        assert xcount.tolist() == fresh.tolist()


def _bad_instructions(gate_data):
    return [
        CircuitInstruction(gate_data, "H", 7),                  # out of range
        CircuitInstruction(gate_data, "CNOT", 1, -2),           # the same qudit twice
        CircuitInstruction(gate_data, "H", True),               # a bool index
        CircuitInstruction(gate_data, "MUL", 0, params={}),     # no scalar
        CircuitInstruction(gate_data, "N2", 0, 1, params={}),   # no noise parameter
    ]


@pytest.mark.parametrize("d", [3, 65537])
def test_errors_and_partial_records_match(always_compile, d):
    for bad in _bad_instructions(Circuit(3, d).gate_data):
        circuit = build_circuit(d, 3, 70, 9)
        circuit.operations.insert(50, bad)
        circuit.operations.append(bad)
        outcomes = []
        for use_runner in (True, False):
            random.seed(2)
            np.random.seed(2)
            program = Program(circuit)
            with (contextlib.nullcontext() if use_runner else gate_by_gate()):
                try:
                    program.simulate(shots=1)
                    error = None
                except Exception as e:  # noqa: BLE001 - the oracle decides what is raised
                    error = (type(e), str(e))
            outcomes.append((error, _results(
                [r for rounds in program.measurement_results for shots in rounds for r in shots])))
        assert outcomes[0] == outcomes[1], bad.name


def test_small_circuits_stay_on_the_gate_loop(monkeypatch):
    # One shot of one store runs natively at any size (compiled once, kept in the store).
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", False)
    circuit = build_circuit(3, 3, 20, 1)
    program = Program(circuit)
    args = (program.circuits, program.initial_tableau, program._qudit_positions)
    assert TableauRunner.compile(*args) is None
    assert TableauRunner.compile(*args, shots=100) is not None
    # Many shots of a circuit with few operations each: the set up of every shot costs more than
    # the loop saves (the review's case: H, CNOT, M on two qudits, 200 shots).
    tiny = Circuit(2, 3)
    tiny.add_gate("H", 0)
    tiny.add_gate("CNOT", 0, 1)
    tiny.add_gate("M", 0)
    program = Program(tiny)
    assert TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions,
                                 shots=200) is None
    # Few operations per shot on many qudits: counting the X powers reads n**2 entries per shot.
    wide = Circuit(1000, 3)
    wide.add_gate("H", list(range(100)))
    program = Program(wide)
    assert TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions,
                                 shots=100) is None
    noisy = build_circuit(3, 3, 200, 1)
    program = Program(noisy)
    args = (program.circuits, program.initial_tableau, program._qudit_positions)
    assert TableauRunner.compile(*args, noise_on=False) is not None
    assert TableauRunner.compile(*args, noise_on=True) is None


def test_printing_options_keep_the_gate_loop(always_compile, capsys):
    circuit = build_circuit(3, 3, 80, 4)
    for kwargs in (dict(show_gate=True), dict(verbose=True), dict(record_tableau=True)):
        with counting_runs() as runs:
            new = _simulate(circuit, 1, True, shots=1, **kwargs)
        assert runs[0] == 0
        assert new == _simulate(circuit, 1, False, shots=1, **kwargs)
    capsys.readouterr()


def test_run_refuses_another_tableau(always_compile):
    program = Program(build_circuit(5, 3, 80, 4))
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
    other = Program(build_circuit(7, 3, 80, 4)).initial_tableau
    with pytest.raises(ValueError, match="does not match the compiled operations"):
        list(runner.run(other, None, False))


class _NineArguments(TableauRunner):
    """A subclass with the constructor of daa2041."""

    def __init__(self, instructions, codes, qs, ts, args_a, args_b, measured, dimension, num_qudits):
        super().__init__(instructions, codes, qs, ts, args_a, args_b, measured, dimension, num_qudits)


class _TenArguments(TableauRunner):
    """A subclass that takes the trailing program but not has_noise."""

    def __init__(self, instructions, codes, qs, ts, args_a, args_b, measured, dimension, num_qudits,
                 program=None):
        super().__init__(instructions, codes, qs, ts, args_a, args_b, measured, dimension, num_qudits,
                         program)


class _Inherited(TableauRunner):
    """A subclass with the stock constructor."""


@pytest.mark.parametrize("cls", [_NineArguments, _TenArguments, _Inherited])
@pytest.mark.parametrize("read_operations", [False, True])
@pytest.mark.parametrize("plain", [False, True])
def test_subclasses_compile_and_run_as_the_stock_class(always_compile, cls, read_operations, plain):
    # compile gives a subclass with its own constructor the nine arguments of daa2041, with or
    # without sdim._native, from a store or from the list the circuit's operations returned, and
    # the subclass's shot is the stock class's.  sdim._native compiles that list in one pass when
    # the circuit is plain, without MUL or negative qudit indices, noisy or not.
    if plain:
        rng = random.Random(3)
        circuit = Circuit(4, 3)
        for _ in range(120):
            r = rng.random()
            if r < 0.35:
                circuit.add_gate(rng.choice(TWO_QUDIT), *rng.sample(range(4), 2))
            elif r < 0.85:
                circuit.add_gate(rng.choice(ONE_QUDIT), rng.randrange(4))
            else:
                circuit.add_gate("N1", rng.randrange(4), prob=0.4, noise_channel=rng.choice("dfp"))
        circuit.add_gate("M", list(range(4)))
    else:
        circuit = build_circuit(3, 4, 120, 3)
    if read_operations:
        circuit.operations
    program = Program(circuit)
    args = (program.circuits, program.initial_tableau, program._qudit_positions)
    runner = cls.compile(*args)
    stock = TableauRunner.compile(*args)
    assert type(runner) is cls and type(stock) is TableauRunner
    shots = []
    for compiled in (runner, stock):
        random.seed(3)
        np.random.seed(3)
        tableau = copy.deepcopy(program.initial_tableau)
        results = _results([result for _, result in compiled.run(tableau, None, False)])
        arrays = [getattr(tableau, name).tolist() for name in TABLEAU_ARRAYS if hasattr(tableau, name)]
        shots.append((results, arrays, random.random(), float(np.random.random())))
    assert shots[0] == shots[1]


@pytest.mark.parametrize("d", LARGE_PRIMES)
def test_reference_shot_cost_does_not_grow_with_dimension(d):
    # The same memory circuit at q = 3 and at large q: the compiled loop's time must not follow q.
    times = {}
    for q in (3, d):
        program = Program(memory_circuit(q, 41, 20))
        program.simulate(shots=2, raw_detector_output=True)
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            program.simulate(shots=2, raw_detector_output=True)
            best = min(best, time.perf_counter() - start)
        times[q] = best
    assert times[d] < 3 * times[3] + 0.05


@pytest.mark.parametrize("d, width", [(2, np.int8), (127, np.int8), (131, np.int16), (32749, np.int16),
                                      (32771, np.int32), (2147483629, np.int32)])
def test_narrow_copy_at_each_width(always_compile, d, width):
    # The noiseless shots run on the narrowest copy that holds every residue, at both edges of
    # each width, and give what the gate loop gives on the int64 tableau.
    program = Program(build_circuit(d, 4, 80, d % 1000, noise=False))
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
    assert runner._narrow_dtype is width
    with counting_runs() as runs:
        for seed in range(4):
            circuit = build_circuit(d, 2 + seed, 80, d % 1000 + seed)
            for mode in (dict(shots=3, raw_detector_output=True), dict(shots=1)):
                assert _simulate(circuit, seed, True, **mode) == _simulate(circuit, seed, False, **mode)
    assert runs[0] > 0


def _pauli_table(d, width, seed):
    """A few distinct non-identity Paulis (tuples of `width` exponents) with probabilities summing to 0.4."""
    rng = random.Random(seed)
    keys = set()
    while len(keys) < min(4, d ** width - 1):
        key = tuple(rng.randrange(d) for _ in range(width))
        if any(key):
            keys.add(key)
    return {key: 0.1 for key in sorted(keys)}


@pytest.mark.parametrize("d", [2, 3, 5] + LARGE_PRIMES)
def test_pauli_table_noise_matches_gate_loop(always_compile, d):
    # N1 and N2 with pauli_probs go through Program.apply_gate while noise is on, and are skipped in
    # the reference shot, as in the gate loop.
    with counting_runs() as runs:
        for seed in range(4):
            circuit = build_circuit(d, 4, 60, 3000 + seed)
            circuit.add_gate("N1", [0, 1], pauli_probs=_pauli_table(d, 2, seed))
            circuit.add_gate("CNOT", 0, 2)
            circuit.add_gate("N2", 0, 2, pauli_probs=_pauli_table(d, 4, seed))
            circuit.add_gate("M", [0, 1, 2, 3])
            for mode in (dict(shots=1), dict(shots=4, raw_detector_output=True),
                         dict(shots=2, force_tableau=True)):
                assert _simulate(circuit, seed, True, **mode) == _simulate(circuit, seed, False, **mode)
    assert runs[0] > 0


def test_one_native_shot_compiles_small_circuits():
    from sdim._backend import _native
    circuit = build_circuit(3, 3, 20, 1)
    program = Program(circuit)
    args = (program.circuits, program.initial_tableau, program._qudit_positions)
    assert (TableauRunner.compile(*args) is not None) == (_native() is not None)
    # Not for more shots, nor for several circuits.
    assert TableauRunner.compile(*args, shots=2) is None
    assert TableauRunner.compile([circuit, circuit], *args[1:]) is None


@pytest.mark.parametrize("d", [2, 3, 5, 65537, 2147483629])
def test_native_tableau_reduce_matches_the_kernel(d):
    from sdim._backend import _native
    from sdim.tableau.tableau_optimized import _reduce_kernel
    native = _native()
    if native is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(d)
    n = 7
    extremes = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max, -1, 0, d - 1, d, -d, 2 * d + 1])
    for order in (d, 2 * d):
        shapes = [(n, n), (n, n), (n,), (n, n), (n, n), (n,)]
        arrays = [rng.integers(-3 * order, 3 * order, size=s, dtype=np.int64) for s in shapes]
        arrays[0].flat[:extremes.size] = extremes
        arrays[2][:extremes.size - 1] = extremes[:-1]
        expected = [a.copy() for a in arrays]
        _reduce_kernel(*expected, d, order)
        native.tableau_reduce(*arrays, d, order)
        for got, want in zip(arrays, expected):
            assert got.tolist() == want.tolist()
    with pytest.raises(ValueError):
        native.tableau_reduce(*arrays, 1, order)


@pytest.mark.parametrize("d", [2, 3])
def test_one_shot_after_reading_operations_follows_edits(d):
    from sdim._backend import native_available

    circuit = Circuit(2, d)
    circuit.add_gate("X", 0)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-2]")
    program = Program(circuit)
    assert [m.measurement_value for m in program.simulate()] == [1, 0]
    ops = circuit.operations
    with counting_runs() as runs:
        assert [m.measurement_value for m in program.simulate()] == [1, 0]
        assert program.sample_measurements(1, method="tableau").tolist() == [[1, 0]]
    assert runs[0] == (2 if native_available() else 0)
    ops[0].qudit_index = 1
    assert [m.measurement_value for m in program.simulate()] == [0, 1]
    ops[1], ops[2] = ops[2], ops[1]
    assert program.sample_measurements(1, method="tableau").tolist() == [[1, 0]]
    ops[-1].params["expr"] = "rec[-3]"
    with pytest.raises(ValueError, match=r"DETECTOR 0 refers to rec\[-3\]"):
        program.simulate()
    ops[-1].params["expr"] = "rec[-1]"
    ops[0] = CircuitInstruction(circuit.gate_data, "I", 0)
    circuit.add_gate("M", 0)
    assert program.sample_measurements(1, method="tableau").tolist() == [[0, 0, 0]]
    ops[-1].gate_id = circuit.gate_data.get_gate_id("T")
    with pytest.raises(ValueError, match="Clifford"):
        program.simulate()


def test_flat_results_share_objects_but_not_grouping():
    circuit = Circuit(3, 2)
    circuit.add_gate("M", [2, 0, 2])
    program = Program(circuit)
    flat = program.simulate()
    assert type(flat) is list
    first, second, third = flat
    second.qudit_index = 1
    second.measurement_value = 7
    flat.clear()
    nested = program.measurement_results
    assert nested == [[[first]], [], [[second], [third]]]
    assert nested[2][0][0] is second
    assert program.measurement_results is nested
    assert pickle.loads(pickle.dumps(program)).measurement_results == nested


def test_packed_projection_with_multiple_words_matches_gate_loop():
    circuit = Circuit(131, 2)
    for i in range(3):
        circuit.add_gate("H", [0, 64, 130])
        circuit.add_gate("P", 64)
        for q in (0, 64, 130):
            circuit.add_gate("CNOT", q, 3 + i)
        circuit.add_gate("M", [3 + i, 64, 64])
        circuit.add_gate("RESET", [130, 0])
    circuit.add_gate("M", list(range(131)))
    assert _simulate(circuit, 271, True) == _simulate(circuit, 271, False)


def test_repeated_z_readout_after_projections_and_basis_changes():
    circuit = Circuit(4, 2)
    circuit.add_gate("H", [0, 2])
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", [0, 2, 1])
    circuit.add_gate("P", 0)
    circuit.add_gate("CNOT", 0, 3)
    circuit.add_gate("RESET", [0, 3, 0])
    circuit.add_gate("X", 0)
    circuit.add_gate("M", 0)
    circuit.add_gate("M_X", 1)
    circuit.add_gate("SWAP", 2, 3)
    circuit.add_gate("M", [1, 0, 2, 3])
    for seed in range(6):
        assert _simulate(circuit, seed, True) == _simulate(circuit, seed, False)


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_small_circuits_give_the_gate_loops_shot(d):
    # The small circuits that now take the compiled (native) shot: the same results, tableau,
    # draws and pickles as the gate-by-gate loop.
    for seed in range(8):
        circuit = build_circuit(d, 1 + seed % 4, 6 + 7 * seed, 50 * d % 997 + seed, noise=seed % 2 == 0)
        outs = []
        for oracle in (False, True):
            program = Program(circuit)
            random.seed(seed)
            np.random.seed(seed)
            with (gate_by_gate() if oracle else contextlib.nullcontext()):
                try:
                    flat = program.simulate(shots=1)
                    error = None
                except Exception as e:  # noqa: BLE001 - both loops must raise the same
                    flat, error = None, (type(e), str(e))
            outs.append((pickle.dumps(flat), error, random.getstate(), np.random.get_state()[1].tobytes(),
                         pickle.dumps(program), list(vars(program))))
        assert outs[0] == outs[1], seed


# The default tableau of a Program is made when it is first read (see Program.initial_tableau):
# everything must be as when Program made ExtendedTableau(n, d) and its copy at once, which
# Program(circuit, ExtendedTableau(n, d)) still does.

def _eager(circuit):
    from sdim.tableau.tableau_prime import ExtendedTableau
    return Program(circuit, ExtendedTableau(circuit.num_qudits, circuit.dimension))


def _program_state(program):
    return (pickle.dumps(program), list(vars(program)), list(vars(program.stabilizer_tableau)),
            list(vars(program.initial_tableau)),
            program.initial_tableau.x_block is program.stabilizer_tableau.x_block)


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_the_default_tableau_is_made_as_before(d):
    import copy
    circuit = memory_circuit(d, 3, 2)
    for read in (lambda p: p.initial_tableau, lambda p: p.stabilizer_tableau, pickle.dumps,
                 copy.copy, copy.deepcopy, lambda p: p.initial_tableau.x_block):
        lazy, eager = Program(circuit), _eager(circuit)
        read(lazy)
        read(eager)
        assert _program_state(lazy) == _program_state(eager)
    assert pickle.dumps(Program(circuit)) == pickle.dumps(_eager(circuit))
    assert pickle.dumps(copy.deepcopy(Program(circuit))) == pickle.dumps(copy.deepcopy(_eager(circuit)))


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_the_default_tableau_simulates_as_before(d):
    circuits = [memory_circuit(d, 3, 2), memory_circuit(d, 4, 3, noise=0)]
    circuits += [build_circuit(d, n, depth, 31 * d % 1009 + n, noise=n % 2 == 0)
                 for n, depth in ((1, 12), (3, 40), (6, 150), (9, 400))]
    changes = [
        None,
        lambda p: p.stabilizer_tableau.phase_vector.__setitem__(0, 1),   # shared with the initial one
        lambda p: p.initial_tableau.x_block.__setitem__((0, 0), 1),
        lambda p: setattr(p, "stabilizer_tableau", copy.deepcopy(p.stabilizer_tableau)),
        lambda p: setattr(p, "initial_tableau", copy.deepcopy(p.initial_tableau)),
        lambda p: p.append_circuit(Circuit(p.circuits[0].num_qudits + 1, d)),
    ]
    import copy
    for seed, circuit in enumerate(circuits):
        for change in changes:
            for shots in (1, 3):
                outs = []
                for make in (Program, _eager):
                    program = make(circuit)
                    if change is not None:
                        change(program)
                    random.seed(seed)
                    np.random.seed(seed)
                    try:
                        result = program.simulate(shots=shots)
                        error = None
                    except Exception as e:  # noqa: BLE001 - both must raise the same
                        result, error = None, (type(e), str(e))
                    outs.append((pickle.dumps(result), error, random.getstate(),
                                 np.random.get_state()[1].tobytes(), _program_state(program)))
                assert outs[0] == outs[1], (seed, changes.index(change), shots)


def test_the_default_tableau_samples_detectors_as_before():
    for d in (2, 3):
        circuit = memory_circuit(d, 3, 3)
        outs = []
        for make in (Program, _eager):
            program = make(circuit)
            random.seed(7)
            np.random.seed(7)
            detectors, observables = program.sample_detectors(5)
            outs.append((detectors.tobytes(), observables.tobytes(), random.getstate(),
                         np.random.get_state()[1].tobytes(), _program_state(program)))
        assert outs[0] == outs[1]


# The one native shot at q = 2 draws in sdim._native (with the generator's getrandbits, as
# random.Random._randbelow does) and makes the results there: whatever the generator, the same
# results, draws and generator state as the gate-by-gate loop.

class _Subclass(random.Random):
    pass


class _OwnRandom(random.Random):
    def random(self):
        return super().random()


class _OwnChoice(random.Random):
    def choice(self, seq):
        return seq[-1 - self._randbelow(len(seq))]


def _draw_setups():
    from sdim.tableau._draws import private_draws
    yield "module", contextlib.nullcontext
    for kind in (random.Random, _Subclass, _OwnRandom, _OwnChoice):
        yield kind.__name__, lambda kind=kind: private_draws(kind(7))
    patched = random.Random(5)
    patched.getrandbits = lambda k, bits=patched.getrandbits: bits(k) ^ 1
    yield "instance getrandbits", lambda: private_draws(patched)

    @contextlib.contextmanager
    def other_choice():
        original = random.choice
        random.choice = lambda seq: seq[0]
        try:
            yield
        finally:
            random.choice = original
    yield "patched random.choice", other_choice


@pytest.mark.parametrize("d", [2, 3])
def test_native_draws_match_the_gate_loop(d):
    from sdim.tableau._draws import measurement_outcome, stock_getrandbits
    circuit = memory_circuit(d, 9, 4, noise=0)
    for name, setup in _draw_setups():
        outs = []
        for oracle in (False, True):
            random.seed(11)
            program = Program(circuit)
            with setup(), (gate_by_gate() if oracle else contextlib.nullcontext()):
                flat = program.simulate(shots=1)
                stock = stock_getrandbits(measurement_outcome) is not None
            outs.append((pickle.dumps(flat), random.getstate(), pickle.dumps(program)))
        assert outs[0] == outs[1], name
        assert stock == (name in ("module", "Random", "_Subclass")), name


@pytest.mark.parametrize("d,n", [(2, 8), (2, 70), (3, 8), (2147483629, 8)])
def test_one_shot_keeps_what_a_patched_choice_returns(monkeypatch, d, n):
    # The native shot keeps outcomes as int64s, so a generator that is not stock runs the gate loop,
    # which keeps the drawn objects as they are, raises their own TypeError, and draws as before.
    circuit = Circuit(n, d)
    for q in range(n):
        circuit.add_gate("H", q)
    circuit.add_gate("M", list(range(n)))
    original = random.choice
    for wrap in (float, np.int64, lambda v: v + 2 ** 64, lambda v: "x"):
        outs = []
        for oracle in (False, True):
            random.seed(1)
            program = Program(circuit)
            monkeypatch.setattr(random, "choice", lambda seq: wrap(original(seq)))
            with gate_by_gate() if oracle else contextlib.nullcontext():
                try:
                    program.simulate()
                    error = None
                except TypeError as exc:
                    error = str(exc)
            monkeypatch.setattr(random, "choice", original)
            values = [r.measurement_value for rounds in program.measurement_results for shots in rounds for r in shots]
            outs.append((error, [(type(v), v) for v in values], random.getstate()))
        assert outs[0] == outs[1]
        assert (outs[0][0] is None) == (wrap(0) != "x")


@pytest.mark.parametrize("d", [2, 3])
def test_frame_reference_takes_what_a_patched_choice_returns(monkeypatch, d):
    # sample_detectors runs its reference shot in sdim._native in one pass (Program._fused_reference),
    # whose loop keeps each draw as an int64; a generator that is not stock takes the other path,
    # which samples and draws as the stock one does for draws of the same values.
    from sdim._backend import _native

    def circuit():                  # a new one per call: no shared frame cache
        c = Circuit(8, d)
        for r in range(40):
            for q in range(8):
                c.add_gate("H", q)
            for q in range(0, 7, 2):
                c.add_gate("CNOT", q, q + 1)
            c.add_gate("N1", list(range(8)), noise_channel="d", prob=0.01)
            c.add_gate("M", list(range(8)))
            if r:
                c.add_gate("DETECTOR", expr="rec[-1] - rec[-9]")
        return c

    fused = Program._fused_reference
    taken = []

    def spy(self, shots):
        result = fused(self, shots)
        taken.append(result is not None)
        return result

    monkeypatch.setattr(Program, "_fused_reference", spy)
    original = random.choice
    outs = []
    for wrap in (None, float, np.int64, lambda v: v):
        random.seed(7)
        np.random.seed(7)
        if wrap is not None:
            monkeypatch.setattr(random, "choice", lambda seq: wrap(original(seq)))
        try:
            detectors, observables = Program(circuit()).sample_detectors(20)
        finally:
            monkeypatch.setattr(random, "choice", original)
        outs.append((detectors.tolist(), observables.tolist(), random.getstate()))
    assert taken == [_native() is not None, False, False, False]
    assert all(out == outs[0] for out in outs[1:])


def test_qubit_bit_rows_take_what_a_patched_choice_returns(monkeypatch, always_compile):
    # The bit-packed loop hands numba the phase bit, not the drawn object, which the gate loop keeps.
    n = 8
    circuit = Circuit(n, 2)
    for q in range(n):
        circuit.add_gate("H", q)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gate("M", list(range(n)))
    circuit.add_gate("RESET", list(range(n)))
    circuit.add_gate("M", list(range(n)))
    original = random.choice
    for wrap in (float, np.int64, lambda v: v + 2 ** 64, lambda v: "x"):
        outs = []
        for oracle in (False, True):
            random.seed(1)
            program = Program(circuit)
            monkeypatch.setattr(random, "choice", lambda seq: wrap(original(seq)))
            with gate_by_gate() if oracle else contextlib.nullcontext():
                try:
                    program.simulate(shots=3, force_tableau=True)
                    error = None
                except TypeError as exc:
                    error = str(exc)
            monkeypatch.setattr(random, "choice", original)
            values = [r.measurement_value for rounds in program.measurement_results for shots in rounds for r in shots]
            outs.append((error, [(type(v), v) for v in values], random.getstate()))
        assert outs[0] == outs[1]
        assert (outs[0][0] is None) == (wrap(0) != "x")


@pytest.mark.parametrize("hook", ["__deepcopy__", "__setstate__"])
@pytest.mark.parametrize("d", [2, 3])
def test_copy_hooks_on_the_class_run_once_per_shot(monkeypatch, hook, d):
    # Each shot deep-copies its initial tableau (the default one included), so a hook installed on
    # ExtendedTableau runs once per shot, and once more for __setstate__ when Program makes its tableau.
    from sdim.tableau.tableau_prime import ExtendedTableau

    calls = []
    own = ExtendedTableau.__deepcopy__

    def deepcopy_hook(self, memo):
        calls.append(random.random())
        return own(self, memo)

    def setstate_hook(self, state):
        calls.append(random.random())
        self.__dict__.update(state)

    if hook == "__deepcopy__":
        monkeypatch.setattr(ExtendedTableau, "__deepcopy__", deepcopy_hook)
    else:
        monkeypatch.setattr(ExtendedTableau, "__setstate__", setstate_hook, raising=False)
    circuit = Circuit(8, d)
    for q in range(8):
        circuit.add_gate("H", q)
    circuit.add_gate("M", list(range(8)))
    for explicit in (False, True):
        for shots in (1, 3):
            calls.clear()
            program = Program(circuit, ExtendedTableau(8, d) if explicit else None)
            random.seed(5)
            program.simulate(shots=shots, force_tableau=shots > 1)
            assert len(calls) == shots + (hook == "__setstate__"), (explicit, shots)


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("raise_at", [1, 4, 9])
@pytest.mark.parametrize("native_run", [True, False])
def test_a_draw_that_raises_keeps_the_results_and_tableau_before(monkeypatch, always_compile, d, raise_at,
                                                                  native_run):
    # The results, the generator and the tableau (phases included) where the shot stopped, as in
    # the gate-by-gate loop.
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", native_run)
    circuit = build_circuit(d, 4, 120, 1 + raise_at, noise=False)
    outs = []
    # The compiled loop, sample_measurements(method="tableau") and the gate-by-gate loop.
    for mode in ("compiled", "array", "oracle"):
        oracle = mode == "oracle"
        calls = [0]
        original = random.choice

        def choice(seq):
            calls[0] += 1
            if calls[0] == raise_at:
                raise RuntimeError("draw")
            return original(seq)
        random.seed(3)
        program = Program(circuit)
        monkeypatch.setattr(random, "choice", choice)
        with (gate_by_gate() if oracle else counting_runs()) as runs, pytest.raises(RuntimeError, match="draw"):
            if mode == "array":
                program.sample_measurements(1, method="tableau")
            else:
                program.simulate(shots=1)
        monkeypatch.setattr(random, "choice", original)
        assert mode != "compiled" or runs[0] == 1
        tableau = program.stabilizer_tableau
        outs.append((_results([r for rounds in program.measurement_results for shots in rounds for r in shots]),
                     random.getstate(), [getattr(tableau, name).tolist() for name in TABLEAU_ARRAYS]))
    assert outs[0] == outs[2]
    assert outs[1] == outs[2]


def _circuit_order(circuit, results) -> list:
    """The outcomes of simulate(shots=1)'s measurement_results in circuit order (M, M_X and RESET)."""
    seen = {}
    values = []
    for instruction in circuit.operations:
        if instruction.gate_id in (14, 15, 16):
            q = instruction.qudit_index % circuit.num_qudits
            k = seen.get(q, 0)
            seen[q] = k + 1
            values.append(results[q][k][0].measurement_value % circuit.dimension)
    return values


@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("path", ["compiled", "python", "gate_by_gate"])
def test_tableau_sample_measurements_match_simulate(monkeypatch, d, noise, path):
    # sample_measurements(shots, method="tableau") holds the values of `shots` simulate(shots=1)
    # calls, with the same draws from both generators, and leaves the same results and tableau.
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", path == "compiled")
    loop = gate_by_gate if path == "gate_by_gate" else contextlib.nullcontext
    circuits = [build_circuit(d, 5, 150, 40 + seed, noise=noise) for seed in range(3)]
    circuits.append(memory_circuit(d, 5, 30, noise=0.05 if noise else 0))
    for seed, circuit in enumerate(circuits):
        random.seed(seed)
        np.random.seed(seed)
        program = Program(circuit)
        with loop():
            rows = []
            for _ in range(3):
                program.simulate(shots=1)
                rows.append(_circuit_order(circuit, program.measurement_results))
        expected = (rows, random.getstate(), pickle.dumps(np.random.get_state()), pickle.dumps(program))
        random.seed(seed)
        np.random.seed(seed)
        program = Program(circuit)
        with loop():
            array = program.sample_measurements(3, method="tableau")
        assert array.dtype == np.int64 and array.flags.c_contiguous
        got = (array.tolist(), random.getstate(), pickle.dumps(np.random.get_state()), pickle.dumps(program))
        assert got == expected
        assert program.sample_measurements(0, method="tableau").shape == (0, len(rows[0]))
        if d == 2:
            random.seed(seed)
            np.random.seed(seed)
            packed = Program(circuit).sample_measurements(3, method="tableau", bit_packed=True)
            assert packed.tolist() == np.packbits(np.array(rows, dtype=np.uint8), axis=1,
                                                  bitorder="little").tolist()


@pytest.mark.parametrize("mode", ["default", "custom", "declined"])
@pytest.mark.parametrize("shots", [1, 2, 3])
def test_tableau_array_copies_once_per_shot(monkeypatch, mode, shots):
    from sdim.tableau.tableau_prime import ExtendedTableau

    calls = []
    deepcopy = ExtendedTableau.__deepcopy__

    class Custom(ExtendedTableau):
        def __deepcopy__(self, memo):
            calls.append((random.random(), np.random.random()))
            if shots == 3 and len(calls) == 2:
                raise RuntimeError("copy of shot two")
            return deepcopy(self, memo)

    circuit = Circuit(1, 2)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    if mode == "declined":
        # Compile for an ordinary initial tableau, but decline its copy.
        monkeypatch.setattr(tableau_runner, "_MIN_PER_SHOT", 0)
        monkeypatch.setattr(tableau_runner, "_MIN_WORK", 0)
        monkeypatch.setattr(tableau_runner, "_BIT_ROWS", False)
        monkeypatch.setattr(ExtendedTableau, "__deepcopy__", lambda self, memo: Custom(1, 2).__deepcopy__(memo))

    def run(array):
        initial = None if mode == "default" else Custom(1, 2) if mode == "custom" else ExtendedTableau(1, 2)
        program = Program(circuit, initial)
        calls.clear()
        random.seed(3)
        np.random.seed(3)
        try:
            if array:
                rows = program.sample_measurements(shots, method="tableau").tolist()
            else:
                rows = [[program.simulate()[0].measurement_value] for _ in range(shots)]
            outcome = rows
        except RuntimeError as exc:
            outcome = type(exc), str(exc)
        return (outcome, calls.copy(), random.getstate(), pickle.dumps(np.random.get_state()),
                program.measurement_results)

    expected = run(False)
    assert run(True) == expected
    if mode != "default":
        assert len(expected[1]) == min(shots, 2)
        if shots == 3:
            assert expected[0] == (RuntimeError, "copy of shot two")


def test_tableau_qubit_residues_do_not_overwrite_raw_draws(monkeypatch):
    circuit = Circuit(1)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    monkeypatch.setattr(random, "choice", lambda seq: -3)
    for kwargs in ({}, {"dtype": np.int16}, {"bit_packed": True}):
        program = Program(circuit)
        row = program.sample_measurements(1, method="tableau", **kwargs)
        assert row.tolist() == [[1]]
        row.fill(0)
        assert program.measurement_results[0][0][0].measurement_value == -3


def test_tableau_sample_measurements_checks_its_arguments():
    program = Program(build_circuit(3, 3, 20, 1))
    with pytest.raises(ValueError, match="method"):
        program.sample_measurements(1, method="tabl")
    with pytest.raises(ValueError, match="negative"):
        program.sample_measurements(-1, method="tableau")
    with pytest.raises(ValueError, match="bit_packed"):
        program.sample_measurements(1, method="tableau", bit_packed=True)
    assert program.sample_measurements(2, method="tableau", dtype="auto").dtype == np.uint8
