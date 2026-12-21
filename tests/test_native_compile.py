"""
The compile pipeline of the frame samplers in sdim._native against the Python and numba path it
replaces (SDIM_NO_NATIVE=1 runs only the latter): the same arrays, the same reference shot, the
same final tableau and the same draws from `random`, on random circuits at q = 2, 3, 5, 7, 65537
and 2147483629 with every gate the parser takes, resets, measurements and noise.
"""

import copy
import gc
import math
import os
import pickle
import random
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim._backend import _native
from sdim.tableau import tableau_runner
from sdim.tableau.tableau_optimized import JIT_ENABLED
from sdim.tableau.tableau_runner import TableauRunner, _count_x_kernel

from .test_tableau_runner import build_circuit, memory_circuit

pytestmark = [pytest.mark.skipif(_native() is None, reason="needs sdim._native"),
              pytest.mark.skipif(not JIT_ENABLED, reason="the oracle is the numba loop")]

DIMENSIONS = [2, 3, 5, 7, 65537, 2147483629]
ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")


def _shot(circuit, seed, native, monkeypatch, bits=True, start=None):
    """run_records on a copy of the initial tableau (or `start`): (ops, values, det, tableau, xcount, state)."""
    program = Program(circuit)
    initial = program.initial_tableau if start is None else start
    runner = TableauRunner.compile(program.circuits, initial, program._qudit_positions, False, 1)
    assert runner is not None
    tableau = copy.deepcopy(initial)
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", native)
    monkeypatch.setattr(tableau_runner, "_BIT_ROWS", bits)
    random.seed(seed)
    ops, values, det = runner.run_records(tableau, program.apply_gate, False)
    return ops, values, det, tableau, runner._last_xcount.copy(), random.getstate()


def _assert_same_shot(circuit, seed, monkeypatch, bits=True, start=None):
    a = _shot(circuit, seed, False, monkeypatch, bits, start)
    b = _shot(circuit, seed, True, monkeypatch, bits, start)
    for x, y in zip(a[:3], b[:3]):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(a[3], name), getattr(b[3], name), err_msg=name)
    np.testing.assert_array_equal(a[4], b[4])
    assert a[5] == b[5]
    fresh = np.zeros(b[3].num_qudits, dtype=np.int64)
    _count_x_kernel(b[3].x_block, fresh)
    assert b[4].tolist() == fresh.tolist()


def _measurement_heavy(d, n, depth, seed):
    """Random and deterministic M, M_X and RESET between Cliffords, Paulis and MUL."""
    rng = random.Random(seed)
    c = Circuit(n, d)
    for _ in range(depth):
        r = rng.random()
        a, b = rng.sample(range(n), 2)
        if r < 0.25:
            c.add_gate(rng.choice(["CNOT", "CZ", "SWAP", "CNOT_INV", "CZ_INV"]), a, b)
        elif r < 0.5:
            c.add_gate(rng.choice(["H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV"]), a)
        elif r < 0.55 and d > 2:
            scalar = rng.randrange(1, d)
            c.add_gate("MUL", a, a=scalar)
        else:
            c.add_gate(rng.choice(["M", "M_X", "RESET"]), a)
    return c


def test_projection_batches_cross_row_groups_and_rebuild_after_cnot(monkeypatch):
    circuit = Circuit(259, 2)
    rng = random.Random(412)
    for _ in range(2):
        circuit.add_gate("H", list(range(0, 259, 2)))
        for _ in range(370):
            a, b = rng.sample(range(259), 2)
            circuit.add_gate("CNOT", a, b)
        for q in rng.sample(range(259), 180):
            circuit.add_gate(rng.choice(["H", "P", "Z"]), q)
            circuit.add_gate(rng.choice(["M", "M_X", "RESET"]), q)
    _assert_same_shot(circuit, 19, monkeypatch)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_reference_shot_on_random_circuits(d, monkeypatch):
    for seed in range(8):
        n = [2, 3, 7, 65, 130][seed % 5]
        circuit = build_circuit(d, n, 150 + 40 * seed, 9100 + 13 * d % 1000 + seed)
        _assert_same_shot(circuit, seed, monkeypatch)
        if d == 2:
            _assert_same_shot(circuit, seed, monkeypatch, bits=False)


@pytest.mark.parametrize("d", DIMENSIONS)
def test_reference_shot_on_measurement_heavy_circuits(d, monkeypatch):
    for seed in range(10):
        n = [4, 9, 70][seed % 3]
        circuit = _measurement_heavy(d, n, 250, 100 * d % 977 + seed)
        _assert_same_shot(circuit, seed, monkeypatch)
        if d == 2:
            _assert_same_shot(circuit, seed, monkeypatch, bits=False)


@pytest.mark.parametrize("d", [2, 3, 65537])
def test_reference_shot_from_an_entangled_tableau(d, monkeypatch):
    """A start other than |0...0>: the tableau after a random Clifford circuit, with its phases."""
    for seed in range(4):
        prep = Program(build_circuit(d, 9, 80, 500 + seed, noise=False))
        random.seed(seed)
        prep.simulate()
        start = prep.stabilizer_tableau
        _assert_same_shot(_measurement_heavy(d, 9, 200, 700 + seed), seed, monkeypatch, start=start)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_reference_shot_of_memory_circuits(d, monkeypatch):
    _assert_same_shot(memory_circuit(d, 6, 5), 3, monkeypatch)


def test_a_draw_that_raises_leaves_the_tableau_where_it_stopped(monkeypatch):
    for d, bits in ((2, True), (2, False), (5, True)):
        circuit = _measurement_heavy(d, 9, 200, 31)
        results = []
        for native in (False, True):
            program = Program(circuit)
            runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
            tableau = copy.deepcopy(program.initial_tableau)
            monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", native)
            monkeypatch.setattr(tableau_runner, "_BIT_ROWS", bits)
            calls = []

            def draw(dimension):
                calls.append(dimension)
                if len(calls) == 3:
                    raise KeyboardInterrupt
                return len(calls) % dimension

            monkeypatch.setattr(tableau_runner, "measurement_outcome", draw)
            with pytest.raises(KeyboardInterrupt):
                runner.run_records(tableau, program.apply_gate, False)
            results.append([getattr(tableau, name).copy() for name in ARRAYS])
        for a, b in zip(*results):
            np.testing.assert_array_equal(a, b)


def _simulate_once(circuit, seed, native, monkeypatch, draw=None):
    """Program(circuit).simulate(shots=1) through the native shot or the numba loop."""
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", native)
    if draw is not None:
        monkeypatch.setattr(tableau_runner, "measurement_outcome", draw)
    program = Program(circuit)
    random.seed(seed)
    try:
        flat = program.simulate(shots=1)
        error = None
    except KeyboardInterrupt as e:
        flat, error = None, e
    return program, flat, error, random.getstate()


def _assert_same_simulation(circuit, seed, monkeypatch, draw=None):
    outs = []
    for native in (False, True):
        program, flat, error, state = _simulate_once(circuit, seed, native, monkeypatch, draw and draw())
        outs.append((pickle.dumps(flat), pickle.dumps(program.measurement_results), type(error), state,
                     list(vars(program.stabilizer_tableau)), pickle.dumps(program), list(vars(program))))
    assert outs[0] == outs[1]


@pytest.mark.parametrize("d", DIMENSIONS)
def test_simulate_one_shot_matches_the_numba_loop(d, monkeypatch):
    """The whole of simulate(shots=1): its results, the program's state and pickle, and the draws."""
    for seed in range(6):
        n = [3, 9, 70][seed % 3]
        circuit = _measurement_heavy(d, n, 220, 300 * d % 991 + seed)
        _assert_same_simulation(circuit, seed, monkeypatch)
        _assert_same_simulation(memory_circuit(d, 5, 3, noise=0), seed, monkeypatch)


@pytest.mark.parametrize("seed", range(4))
def test_simulate_one_shot_on_many_words_at_d2(seed, monkeypatch):
    """The packed q=2 engine past one and two 64-bit words, where det_phase skips empty words."""
    n = [65, 129, 200, 140][seed]
    _assert_same_simulation(_measurement_heavy(2, n, 1500, 77 + seed), seed, monkeypatch)
    _assert_same_simulation(build_circuit(2, n, 1200, 91 + seed, noise=False), seed, monkeypatch)


@pytest.mark.parametrize("d", [2, 3])
def test_simulate_one_shot_keeps_the_results_before_a_draw_that_raises(d, monkeypatch):
    def draw():
        calls = []

        def outcome(dimension):
            calls.append(dimension)
            if len(calls) == 4:
                raise KeyboardInterrupt
            return len(calls) % dimension
        return outcome

    _assert_same_simulation(_measurement_heavy(d, 9, 200, 77), 1, monkeypatch, draw)


@pytest.mark.parametrize("d", [2, 3, 65537])
def test_simulate_one_shot_lazy_tableau_is_read_like_the_tableau(monkeypatch, d):
    """Every way of reading the private native state gives the loop's tableau."""
    circuit = _measurement_heavy(d, 9, 200, 5)
    reads = (lambda p: p.stabilizer_tableau, lambda p: pickle.loads(pickle.dumps(p)).stabilizer_tableau,
             lambda p: copy.deepcopy(p).stabilizer_tableau, lambda p: p.__getstate__()["stabilizer_tableau"],
             lambda p: copy.copy(p).stabilizer_tableau)
    for read in reads:
        oracle = read(_simulate_once(circuit, 2, False, monkeypatch)[0])
        program = _simulate_once(circuit, 2, True, monkeypatch)[0]
        assert program.__dict__["_lazy_tableau"] is not None
        assert program._tableau_size() == (9, d)
        tableau = read(program)
        assert "_lazy_tableau" not in vars(program)
        assert list(vars(tableau)) == list(vars(oracle))
        for name in ARRAYS:
            assert getattr(tableau, name).dtype == getattr(oracle, name).dtype
            np.testing.assert_array_equal(getattr(tableau, name), getattr(oracle, name))
    # A tableau set after the shot replaces the private one.
    program = _simulate_once(circuit, 2, True, monkeypatch)[0]
    program.stabilizer_tableau = oracle
    assert program.stabilizer_tableau is oracle and "_lazy_tableau" not in vars(program)


def test_dense_shots_keep_independent_state_across_threads_and_reuse(monkeypatch):
    circuit = _measurement_heavy(3, 9, 200, 5)
    oracle = _simulate_once(circuit, 2, False, monkeypatch)[0].stabilizer_tableau
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", True)

    def shot(seed):
        random.seed(seed)
        program = Program(circuit)
        program.sample_measurements(1, method="tableau")
        assert "_lazy_tableau" in vars(program)
        return program

    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(shot, 2).result()
        worker.submit(shot, 3).result()
    # Read outside the creating thread, after it exits. Its storage can now be
    # recycled on this thread, but none of the materialized arrays can be.
    saved = first.stabilizer_tableau
    other = shot(4)
    shot(5)
    again = shot(2)
    other.stabilizer_tableau.x_block.fill(-1)
    for name in ARRAYS:
        expected = getattr(oracle, name)
        np.testing.assert_array_equal(getattr(saved, name), expected)
        np.testing.assert_array_equal(getattr(again.stabilizer_tableau, name), expected)


@pytest.mark.parametrize("d", [2, 5])
def test_simulate_one_shot_calls_a_replaced_result_class(d, monkeypatch):
    """A MeasurementResult that is not the dataclass is called as the loop calls it."""
    import sdim.program as program_module
    from sdim.tableau.dataclasses import MeasurementResult

    made = []

    class Result(MeasurementResult):
        def __init__(self, *args):
            made.append(args)
            super().__init__(*args)

    circuit = _measurement_heavy(d, 9, 200, 9)
    monkeypatch.setattr(program_module, "MeasurementResult", Result)
    flat = _simulate_once(circuit, 4, True, monkeypatch)[1]
    assert all(type(r) is Result for r in flat) and len(made) == len(flat)
    monkeypatch.setattr(program_module, "MeasurementResult", MeasurementResult)
    oracle = _simulate_once(circuit, 4, False, monkeypatch)[1]
    assert [vars(r) for r in flat] == [vars(r) for r in oracle]


def test_one_shot_respects_result_initializer_default(monkeypatch):
    from sdim.tableau.dataclasses import MeasurementResult

    marker = object()
    monkeypatch.setattr(MeasurementResult.__init__, "__defaults__", (marker,))
    program, flat, _, _ = _simulate_once(_measurement_heavy(65537, 9, 200, 9), 4, True, monkeypatch)
    assert len(flat) > 1 and all(r.stabilizer_tableau is marker for r in flat)
    nested = [group[0] for q in program.measurement_results for group in q]
    assert all(a is b for a, b in zip(flat, nested, strict=True))


def _marking_init(self, qudit_index, deterministic, measurement_value, stabilizer_tableau=None):
    self.qudit_index = qudit_index
    self.deterministic = deterministic
    self.measurement_value = measurement_value
    self.stabilizer_tableau = stabilizer_tableau
    self.marked = True


def test_simulate_one_shot_runs_a_replaced_initializer_body(monkeypatch):
    """Code swapped into the dataclass's own __init__ still runs for every result."""
    from sdim.tableau.dataclasses import MeasurementResult

    circuit = _measurement_heavy(2, 9, 200, 9)
    monkeypatch.setattr(MeasurementResult.__init__, "__code__", _marking_init.__code__)
    flat = _simulate_once(circuit, 4, True, monkeypatch)[1]
    assert flat and all(vars(r).pop("marked") for r in flat)
    monkeypatch.undo()
    oracle = _simulate_once(circuit, 4, False, monkeypatch)[1]
    assert [vars(r) for r in flat] == [vars(r) for r in oracle]


_REPLACED_BEFORE_PROGRAM = """
import random, sys
import sdim.tableau.dataclasses as dataclasses_module
assert "sdim.program" not in sys.modules
stock = dataclasses_module.MeasurementResult.__init__

def marking(self, *args, **kwargs):
    stock(self, *args, **kwargs)
    self.marked = True

dataclasses_module.MeasurementResult.__init__ = marking
from sdim import Circuit, Program
rng = random.Random(9)
c = Circuit(9, 2)
for _ in range(200):
    a, b = rng.sample(range(9), 2)
    r = rng.random()
    c.add_gate("CNOT", a, b) if r < 0.3 else c.add_gate("H", a) if r < 0.6 else c.add_gate("M", a)
random.seed(4)
flat = Program(c).simulate(shots=1)
marked = [vars(r).pop("marked", False) for r in flat]
dataclasses_module.MeasurementResult.__init__ = stock
random.seed(4)
print(len(flat), sum(marked), [vars(r) for r in flat] == [vars(r) for r in Program(c).simulate(shots=1)])
"""


def test_simulate_one_shot_runs_an_initializer_replaced_before_program_is_imported():
    """sdim.program is imported lazily, so it must not take a replaced __init__ for the stock one."""
    import sdim
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    out = subprocess.run([sys.executable, "-c", _REPLACED_BEFORE_PROGRAM], env=env, capture_output=True,
                         text=True, timeout=600, cwd=os.path.dirname(root))
    assert out.returncode == 0, out.stderr
    count, marked, same = out.stdout.split()
    assert int(count) > 0 and marked == count and same == "True"


_FIRST_RESULTS = """
import gc, random, sys
from sdim import Circuit, Program
from sdim.tableau.dataclasses import MeasurementResult
rng = random.Random(9)
c = Circuit(9, 2)
for _ in range(400):
    a, b = rng.sample(range(9), 2)
    r = rng.random()
    c.add_gate("CNOT", a, b) if r < 0.3 else c.add_gate("H", a) if r < 0.6 else c.add_gate("M", a)
random.seed(4)
flat = [MeasurementResult(0, True, 0)] if sys.argv[1] == "constructed" else Program(c).simulate(shots=1)
print(len(flat), sorted({type(o).__name__ for r in flat for o in gc.get_referents(r)}))
"""


def test_the_first_results_of_a_process_hold_their_fields_like_a_constructed_one():
    """Results made before any other in the process must not use up the class's shared attribute
    keys, after which every instance (any later one too) would hold a dict of its own."""
    import sdim
    root = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    seen = {}
    for how in ("constructed", "simulated"):
        out = subprocess.run([sys.executable, "-c", _FIRST_RESULTS, how], env=env, capture_output=True,
                             text=True, timeout=600, cwd=os.path.dirname(root))
        assert out.returncode == 0, out.stderr
        count, kinds = out.stdout.split(" ", 1)
        seen[how] = kinds.strip()
    assert int(count) > 64
    assert seen["simulated"] == seen["constructed"]


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("replaced", ["subclass", "class property"])
def test_one_shot_calls_replaced_result_and_tableau_setters(array, replaced, monkeypatch):
    """A Program subclass, or a property replaced on Program, sees the shot set its results and tableau."""
    circuit = _measurement_heavy(2, 9, 200, 11)
    monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", True)
    calls = []

    def recording(name, prop):
        def setter(self, value):
            # The results container is filled by the shot; record what was set.
            calls.append((name, [list(group) for group in value] if name == "results" and value else value))
            prop.fset(self, value)
        return property(prop.fget, setter)

    def run(cls):
        program = cls(circuit)
        del calls[:]
        random.seed(5)
        out = program.sample_measurements(1, method="tableau") if array else program.simulate(shots=1)
        assert "_lazy_tableau" in vars(program)
        return out, pickle.dumps(program) if cls is Program else None, random.getstate()

    expected = run(Program)
    results = recording("results", Program.measurement_results)
    tableau = recording("tableau", Program.stabilizer_tableau)
    if replaced == "subclass":
        cls = type("Sub", (Program,), {"measurement_results": results, "stabilizer_tableau": tableau})
    else:
        cls = Program
        monkeypatch.setattr(Program, "measurement_results", results)
        monkeypatch.setattr(Program, "stabilizer_tableau", tableau)
    out = run(cls)
    assert calls == [("results", [[]] * 9), ("tableau", None)]
    if array:
        np.testing.assert_array_equal(out[0], expected[0])
    else:
        assert [vars(r) for r in out[0]] == [vars(r) for r in expected[0]]
    assert out[2] == expected[2]
    if replaced != "subclass":
        assert out[1] == expected[1]


def test_simulate_builds_a_replaced_options_class_by_keyword(monkeypatch):
    import dataclasses
    import sdim.program as program_module

    stock = program_module.SimulationOptions
    fields = [(f.name, f.type, dataclasses.field(default=f.default)) for f in dataclasses.fields(stock)]
    keyword_only = dataclasses.make_dataclass("KeywordOptions", fields, kw_only=True)
    circuit = _measurement_heavy(2, 9, 200, 11)
    random.seed(5)
    expected = Program(circuit).simulate(shots=1)
    monkeypatch.setattr(program_module, "SimulationOptions", keyword_only)
    random.seed(5)
    flat = Program(circuit).simulate(shots=1)
    assert [vars(r) for r in flat] == [vars(r) for r in expected]


@pytest.mark.parametrize("default", [None, "changed"])
def test_fill_results_without_the_extension_matches(monkeypatch, default):
    import sdim._backend
    import sdim.program as program_module

    monkeypatch.setattr(program_module.MeasurementResult.__init__, "__defaults__", (default,))
    circuit = _measurement_heavy(3, 9, 200, 13)
    program = Program(circuit)
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
    random.seed(0)
    ops, values, det = runner.run_records(copy.deepcopy(program.initial_tableau), program.apply_gate, False)
    outs = []
    for native in (True, False):
        if not native:
            monkeypatch.setattr(sdim._backend, "_native", lambda: None)
        results = [[] for _ in range(9)]
        flat = program_module._fill_results(results, runner._measured, ops, values, det, ops.shape[0] - 3)
        outs.append((pickle.dumps(results), pickle.dumps(flat)))
    assert outs[0] == outs[1]


class _Rounds(list):
    pass


def _plain(results):
    return [[list(rounds) for rounds in per_qudit] for per_qudit in results]


@pytest.mark.skipif(_native() is None, reason="needs sdim._native")
@pytest.mark.parametrize("d", DIMENSIONS)
def test_fill_results_reads_other_containers_as_python(d):
    # The direct appends and the presized flat list against containers that are not plain lists.
    import sdim.program as program_module
    from sdim.tableau.dataclasses import MeasurementResult

    circuit = _measurement_heavy(d, 7, 150, 21)
    program = Program(circuit)
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
    random.seed(d % 1000)
    ops, values, det = runner.run_records(copy.deepcopy(program.initial_tableau), program.apply_gate, False)
    fast = program_module._fast_result_class(MeasurementResult)
    outs = []
    for make in (list, _Rounds):
        results = make([_Rounds() if make is _Rounds else [] for _ in range(7)])
        flat = _native().fill_results(MeasurementResult, fast, runner._measured, ops, values, det,
                                      ops.shape[0], results)
        outs.append(pickle.dumps((_plain(results), flat)))
    assert outs[0] == outs[1]


@pytest.mark.skipif(_native() is None, reason="needs sdim._native")
def test_native_shot_results_match_with_and_without_the_table():
    from sdim.tableau.dataclasses import MeasurementResult

    class Result(MeasurementResult):
        pass

    circuit = memory_circuit(2, 11, 5, noise=0)
    program = Program(circuit)
    runner = TableauRunner.compile(program.circuits, program.initial_tableau, program._qudit_positions)
    outs = []
    for cls, fast, table in ((MeasurementResult, True, None), (MeasurementResult, True, "table"),
                             (Result, False, "table"), (MeasurementResult, False, [None])):
        program = Program(circuit)
        lazy = runner.lazy_shot(program._shot_initial(), False)
        if table == "table":
            runner.run_lazy_results(lazy, cls, fast, [[] for _ in range(lazy.num_qudits)])
            lazy = runner.lazy_shot(program._shot_initial(), False)
            table = runner._measured_table
        random.seed(4)
        results = [[] for _ in range(lazy.num_qudits)]
        flat = lazy.shot.run_results(runner._program, tableau_runner._BIT_CODES, tableau_runner.measurement_outcome,
                                     None, cls, fast, runner._measured, table, results, 0)
        outs.append(([[[(type(r).__name__, r.qudit_index, r.deterministic, r.measurement_value, r.stabilizer_tableau)
                        for r in rounds] for rounds in per] for per in results],
                     [(r.qudit_index, r.measurement_value) for r in flat], random.getstate(), lazy.shot.count))
    assert outs[0] == outs[1] == outs[3]
    assert outs[2][1:] == outs[0][1:]
    assert {r[0] for per in outs[2][0] for rounds in per for r in rounds} == {"Result"}


@pytest.mark.parametrize("d", DIMENSIONS)
def test_frame_sampler_outputs_match(d, monkeypatch):
    """The whole sampler: detectors, observables and measurements, and the program's state after."""
    for seed in range(3):
        circuit = build_circuit(d, 8, 200, 4200 + seed)
        outs = []
        for native in (False, True):
            monkeypatch.setattr(tableau_runner, "_NATIVE_RUN", native)
            random.seed(seed)
            np.random.seed(seed)
            program = Program(circuit)
            det, obs = program.sample_detectors(40)
            meas = Program(circuit).sample_measurements(40)
            results = [[[(r.qudit_index, r.deterministic, r.measurement_value) for r in shots] for shots in rounds]
                       for rounds in program.measurement_results]
            outs.append((det, obs, meas, results, [getattr(program.stabilizer_tableau, a).copy() for a in ARRAYS],
                         random.getstate(), np.random.get_state()[1].copy()))
        a, b = outs
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)
        assert a[3] == b[3]
        for x, y in zip(a[4], b[4]):
            np.testing.assert_array_equal(x, y)
        assert a[5] == b[5]
        np.testing.assert_array_equal(a[6], b[6])


def _python_only(monkeypatch):
    """Every sdim._native kernel off, as with SDIM_NO_NATIVE=1."""
    from sdim import _backend
    monkeypatch.setattr(_backend, "_native_module", False)


def _detector_circuit(d, n, rounds, seed, labels=True, logical=True):
    """
    Rounds of noise, Cliffords and measurements, each followed by detectors of several shapes
    (rec[-k], differences, multiples, rec[k] from the start, labels), enough of them for
    _detector_batch, and observables.
    """
    rng = random.Random(seed)
    c = Circuit(n, d)
    measured = 0
    shapes = ["rec[-{a}]", "rec[-{a}] - rec[-{b}]", "2*rec[-{a}] + rec[-{b}]", "rec[{c}]", "rec[-{a}]+rec[-{b}]-rec[-{a}]"]
    for _ in range(rounds):
        for q in range(n):
            if rng.random() < 0.5:
                c.add_gate(rng.choice(["H", "P", "X", "Z"]), q)
            c.add_gate("N1", q, prob=0.01, noise_channel=rng.choice("dfp"))
        for _ in range(n // 2):
            a, b = rng.sample(range(n), 2)
            c.add_gate("CNOT", a, b)
            c.add_gate("N2", a, b, prob=0.02)
        if d > 2 and rng.random() < 0.3:
            c.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, d))
        c.add_gate(rng.choice(["M", "M_X"]), list(range(n)))
        measured += n
        for _ in range(n):
            shape = rng.choice(shapes)
            expr = shape.format(a=rng.randint(1, n), b=rng.randint(1, min(measured, 2 * n)), c=rng.randrange(measured))
            kwargs = {"label": rng.choice(["", "x", 5])} if labels and rng.random() < 0.3 else {}
            c.add_gate("DETECTOR", expr=expr, **kwargs)
        if logical and rng.random() < 0.3:
            c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{rng.randint(1, n)}]")
        if rng.random() < 0.5:
            c.add_gate("RESET", list(range(n)))
    return c


def _ir(circuit, shots=5):
    program = Program(circuit)
    ir_array, _, info, noise = Program._build_ir(program.circuits, shots, sample_noise=False,
                                                 num_qudits=circuit.num_qudits)
    from sdim.program import _prepare_frame
    plan = _prepare_frame(ir_array, 10 ** 6, circuit.num_qudits, circuit.dimension, shots)
    return ir_array, info, plan


@pytest.mark.parametrize("d", DIMENSIONS)
def test_ir_and_plan_match_the_python_path(d, monkeypatch):
    import dataclasses
    for seed in range(3):
        circuit = _detector_circuit(d, 24, 14, 50 + seed)
        native = _ir(circuit)
        with monkeypatch.context() as m:
            _python_only(m)
            python = _ir(circuit)
        assert native[0].dtype == python[0].dtype
        assert native[0].tobytes() == python[0].tobytes()
        assert native[1].detector_data == python[1].detector_data
        assert [type(x) for e in native[1].detector_data for x in e] == [type(x) for e in python[1].detector_data for x in e]
        assert native[1].detector_functions == python[1].detector_functions
        for name in ("total_measurements", "num_detector_events", "num_logical_operators"):
            assert getattr(native[1], name) == getattr(python[1], name)
        for field in dataclasses.fields(native[2]):
            a, b = getattr(native[2], field.name), getattr(python[2], field.name)
            if isinstance(a, np.ndarray):
                assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), field.name
            else:
                assert a == b, field.name


def _expressions_reference(items, labels):
    """What params_expressions gives on the params objects `items`, in Python: (out, expression_of) or None."""
    if any(type(p) is not dict for p in items):
        return None
    ids = {}
    of = []
    for p in items:
        expr = p.get("expr")
        if type(expr) is not str:
            return None
        of.append(ids.setdefault(expr, len(ids)))
    return (list(ids), [p.get("label", "") for p in items] if labels else None), of


def test_params_expressions_at_reads_the_blocks_params():
    """
    params_expressions_at(params, blocks, ...) is params_expressions on [params[b] for b in blocks]
    without that list (the same expressions, labels and indices, equal strings sharing an index),
    and None for a block outside params or params that is not a list.
    """
    native = _native()
    rng = random.Random(17)
    odd = [None, [], {"expr": 5}, {"label": "x"}, {"expr": b"rec[-1]"}]
    seen_none = seen_value = 0
    for _ in range(300):
        params = []
        for _ in range(rng.randint(1, 10)):
            if rng.random() < 0.03:
                params.append(rng.choice(odd))
                continue
            p = {"expr": "".join(["rec[-", str(rng.randint(1, 4)), "]"])}    # equal strings, new objects
            if rng.random() < 0.4:
                p["label"] = rng.choice(["", "x", 5])
            params.append(p)
        blocks = np.array([rng.randrange(len(params)) for _ in range(rng.randint(1, 25))], dtype=np.int64)
        items = [params[b] for b in blocks.tolist()]
        for labels in (False, True):
            want = _expressions_reference(items, labels)
            for call in (lambda of: native.params_expressions_at(params, blocks, of, labels),
                         lambda of: native.params_expressions(items, of, labels)):
                of = np.full(blocks.shape[0], -7, dtype=np.int64)
                assert call(of) == (None if want is None else want[0])
                if want is not None:
                    assert of.tolist() == want[1]
            seen_none += want is None
            seen_value += want is not None
    assert seen_none > 10 and seen_value > 100
    one = [{"expr": "rec[-1]"}]
    for blocks, params in (([1], one), ([-1], one), ([0], tuple(one))):
        assert native.params_expressions_at(params, np.array(blocks, dtype=np.int64),
                                            np.empty(1, dtype=np.int64), True) is None


def test_detector_errors_match_the_python_path(monkeypatch):
    """A reference out of range, and a params object that is not a plain dict, among many detectors."""
    circuit = _detector_circuit(3, 24, 14, 7)
    bad = copy.deepcopy(circuit)
    positions = [i for i, op in enumerate(bad.operations) if op.gate_id == 19]
    bad.operations[positions[300]].params = dict(bad.operations[positions[300]].params, expr="rec[-100000]")
    messages = []
    for python in (False, True):
        with monkeypatch.context() as m:
            if python:
                _python_only(m)
            with pytest.raises(ValueError) as error:
                Program(bad).sample_detectors(2)
            messages.append(str(error.value))
    assert messages[0] == messages[1]

    class Params(dict):
        pass

    odd = copy.deepcopy(circuit)
    positions = [i for i, op in enumerate(odd.operations) if op.gate_id == 19]
    odd.operations[positions[5]].params = Params(odd.operations[positions[5]].params)
    outs = []
    for python in (False, True):
        with monkeypatch.context() as m:
            if python:
                _python_only(m)
            np.random.seed(3)
            random.seed(3)
            outs.append(Program(odd).sample_detectors(30))
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)


def _plan_or_error(ir_array, max_rounds, n, d, shots=3):
    import dataclasses
    from sdim.program import _prepare_frame
    try:
        plan = _prepare_frame(ir_array, max_rounds, n, d, shots)
    except Exception as e:
        return type(e), str(e)
    return [(a.dtype, a.shape, a.tobytes()) if isinstance(a, np.ndarray) else a
            for a in (getattr(plan, f.name) for f in dataclasses.fields(plan))]


@pytest.mark.parametrize("d", DIMENSIONS)
def test_prepare_frame_matches_the_python_path_on_random_ir(d, monkeypatch):
    """Random IR rows, valid or not (T, unknown ids, indices out of range, MUL without an inverse, too few rounds)."""
    ir_dtype = np.dtype([('gate_id', np.int64), ('qudit_index', np.int64), ('target_index', np.int64),
                         ('scalar', np.int64)])
    rng = random.Random(d)
    gates = list(range(-1, 26)) + [99] + [5, 9, 11, 13, 14, 15, 16, 17, 18, 22] * 3
    errors = 0
    for trial in range(300):
        n = rng.randint(0, 6)
        count = rng.randint(0, 40)
        spread = 1 if trial % 3 else n + 2      # mostly in range, so the later checks are reached
        rows = np.zeros(count, dtype=ir_dtype)
        for i in range(count):
            g = rng.choice(gates)
            if trial % 5 and g in (23, 24):
                g = 5
            rows[i] = (g, rng.randint(-n - spread + 1, n + spread - 2) if n else rng.randint(-2, 1),
                       rng.randint(-n - 2, n + 1) if trial % 7 == 1 else
                       rng.randint(-n - spread + 1, n + spread - 2) if n else -1,
                       rng.choice([-1, 0, 1, 2, d, d + 1, 2 * d, -d - 1, 2 ** 62]))
        max_rounds = rng.randint(0, 6)
        native = _plan_or_error(rows, max_rounds, n, d)
        with monkeypatch.context() as m:
            _python_only(m)
            python = _plan_or_error(rows, max_rounds, n, d)
        assert native == python
        errors += type(native) is tuple
    assert 30 < errors < 270


def test_cached_runner_does_not_retain_a_later_operations_list():
    c = Circuit(2, 2)
    c.add_gate("X", 1)
    c.add_gate("M", [0, 1])
    program = Program(c)
    args = (program.circuits, program.initial_tableau, program._qudit_positions)
    runner = TableauRunner.compile(*args)
    assert runner is not None and TableauRunner.compile(*args) is runner
    exposed = weakref.ref(c.operations[0])
    del args, program, c
    gc.collect()
    assert exposed() is None
    other = Program(Circuit(2, 2))
    shot = runner.run(other.initial_tableau, other.apply_gate, False)
    assert [(op.qudit_index, result.measurement_value) for op, result in shot] == [(0, 0), (1, 1)]


def test_direct_list_program_preserves_indices_and_declines_unusual_rows():
    from sdim.circuit import CircuitInstruction

    c = Circuit(300, 3)
    c.add_gate("CNOT", 0, 298)
    c.add_gate("M", 298)
    c.add_gate("M_X", 298)
    c.add_gate("RESET", 298)
    c.add_gate("N1", 1, prob=0.1)
    ops = c.operations

    def compile_list():
        return _native().list_runner_program(ops, CircuitInstruction, 300, 3, *tableau_runner._runner_tables())

    program, measured, noise = compile_list()
    assert noise and list(measured) == [1, 2, 3]
    assert all(index is ops[i].qudit_index for i, index in measured.items())
    assert program[0, 2] == 298
    ops[0].target_index = 299
    assert compile_list()[0][0, 2] == 299
    for target in (-1, 0, 300, 2 ** 70, True, np.int64(1)):
        ops[0].target_index = target
        assert compile_list() is None
    ops[0].target_index = 299
    c.add_gate("MUL", 0, a=2)
    assert compile_list() is None


def test_store_runner_metadata_rejects_partial_program():
    from sdim.tableau import tableau_runner as tr

    rows = np.zeros((5, 5), dtype=np.int64)
    rows[:, 0] = [tr._MEASURE_X, tr._RESET, tr._NOISE, tr._MEASURE, tr._SKIP]
    rows[:, 1] = [300, 2, 1, 300, 0]
    args = (tr._MEASURE, tr._MEASURE_X, tr._RESET, tr._NOISE)
    assert _native().store_runner_metadata(rows, *args) == ({0: 300, 1: 2, 3: 300}, True)
    rows[-1, 0] = -1
    assert _native().store_runner_metadata(rows, *args) is None


@pytest.mark.parametrize("expose", [False, True])
@pytest.mark.parametrize("d", [2, 3, 5, 65537])
def test_tableau_runner_compiles_like_the_python_path(d, expose, monkeypatch):
    """runner_codes gives the codes, rows and measured indices of the mask path, unusual operations included."""
    from sdim.tableau.tableau_prime import ExtendedTableau
    rng = random.Random(d + 1)
    one = ["I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET"]
    two = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
    for trial in range(40):
        n = rng.randint(2, 7)
        c = Circuit(n, d)
        for _ in range(rng.randint(20, 120)):
            r = rng.random()
            if r < 0.5:
                c.add_gate(rng.choice(one), rng.randrange(-n, n))
            elif r < 0.85:
                a, b = rng.sample(range(-n, n), 2)
                c.add_gate(rng.choice(two), a, b)
            elif r < 0.9:
                c.add_gate("N1", rng.randrange(n), prob=0.1)
            elif r < 0.95 and d > 2:
                c.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, d))
            else:
                c.add_gate("TICK")
        if trial % 4 == 0:
            c.add_gate("M", n - 1)
            c.add_gate("DETECTOR", expr="rec[-1]")
        if expose:
            _ = c.operations
        tableau = ExtendedTableau(n, d)
        program = Program(c)
        compiled = TableauRunner.compile([c], tableau, program._qudit_positions, False, 4)
        with monkeypatch.context() as m:
            _python_only(m)
            expected = TableauRunner.compile([c], tableau, program._qudit_positions, False, 4)
        assert (compiled is None) == (expected is None)
        if compiled is not None:
            assert compiled._program.tobytes() == expected._program.tobytes()
            assert compiled._measured == expected._measured
            assert [type(v) for v in compiled._measured.values()] == [type(v) for v in expected._measured.values()]
            assert (compiled._num_measurements, compiled._has_noise) == (expected._num_measurements, expected._has_noise)


@pytest.mark.parametrize("seed", range(4))
def test_sample_plan_layout_matches_the_python_path(seed, monkeypatch):
    """sample_layout lays out _sample_plan as NumPy does: bins, order, blocks, cost, for any probabilities."""
    from sdim.dem import _sample_plan
    rng = np.random.default_rng(seed)
    special = np.array([0.0, -0.25, 1.0, 1.5, np.inf, 0.5, 2.0 ** -1074, 1e-300, 0.999999, 0.125, 0.1406])
    for _ in range(60):
        n_mech = int(rng.integers(0, 40))
        prob = np.where(rng.random(n_mech) < 0.3, rng.choice(special, n_mech), rng.random(n_mech) ** 3)
        n_gens = rng.integers(0, 4, n_mech).astype(np.int64)
        sizes = rng.integers(0, 4, int(n_gens.sum())).astype(np.int64)
        n_ent = int(sizes.sum())
        tgt = rng.integers(0, 50, n_ent).astype(np.int64)
        val = rng.integers(0, 7, n_ent).astype(np.int64)
        for d, montgomery, dtype in ((7, True, np.int32), (8, False, np.int64)):
            native = _sample_plan(prob, n_gens, sizes, tgt, val, d, montgomery, dtype)
            with monkeypatch.context() as m:
                _python_only(m)
                python = _sample_plan(prob, n_gens, sizes, tgt, val, d, montgomery, dtype)
            for a, b in zip(native, python):
                if isinstance(a, np.ndarray):
                    assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
                else:
                    assert type(a) is type(b) and a == b
