"""
Audit (WP7): the bc3bd5d form of a test that the integration branch replaced, made exact, the
accuracy of rank >= 2 line probabilities against mpmath (audit finding A2), and the errors of deleting
`Circuit.operations` and `Program.initial_tableau`, which became properties (audit finding B4-2).

The replacements for the relaxed tests of test_dem_backward.py, test_dem_table_sampler.py and the removed
gc test of test_circuit_bulk.py are in those files.
"""

import math
import pickle
import random
import sys
import threading

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim.tableau.tableau_prime import ExtendedTableau
from sdim.dem import line_probability

from .test_frame_cache_threads import _memory


def _is_ordered_subsequence(draws, expected):
    position = 0
    for value in draws:
        while position < len(expected) and expected[position] != value:
            position += 1
        if position == len(expected):
            return False
        position += 1
    return True


# tests/test_frame_cache_threads.py::test_reading_the_reference_shot_does_not_rewind_random_in_another_thread
# in its bc3bd5d form (10 programs, an unbounded concurrent draw loop over the whole read), with the
# uniqueness check, which a 53-bit draw may fail by chance (d2ba5d7), replaced by an exact one: the other
# thread's draws are, in order, a subsequence of the generator's stream from the state before the reads
# (the main thread may draw too). A rewind repeats an earlier value and breaks the order.
def test_reading_the_reference_shot_does_not_rewind_random_in_another_thread_draw_loop():
    c = _memory(3)
    programs = [Program(c) for _ in range(10)]
    for program in programs:
        for _ in range(3):
            program.sample_detectors(10)
    start = random.getstate()
    draws, stop = [], threading.Event()
    cap = 1_000_000

    def draw():
        while not stop.is_set() and len(draws) < cap:
            draws.append(random.random())

    thread = threading.Thread(target=draw)
    thread.start()
    try:
        for program in programs:
            program.sample_detectors(10)
            program.measurement_results
    finally:
        stop.set()
        thread.join()
    end = random.getstate()
    reference = random.Random()
    reference.setstate(start)
    expected = []
    while reference.getstate() != end:
        expected.append(reference.random())
        assert len(expected) <= 4 * cap + 10_000, "the generator was not advanced to its final state by draws"
    assert draws and _is_ordered_subsequence(draws, expected)


# tests/test_line_probability_rank1.py::test_higher_ranks_keep_the_formula asserted equality with glibc's
# -expm1(q ** (1 - k) * log1p(-p)) until b1459c8, which made each step of rank >= 2 lines round once
# (audit finding A2): glibc's log1p and expm1 are not correctly rounded, so on Linux 242 of the 3,018
# inputs of benchmarks/compat/line_probability_sweep.py change, by 1 or 2 ulp. The relaxed test only
# checks 2 ulp from the C library; this pins the new rule against mpmath instead: the result is exactly
# the stepwise correctly rounded value, within 2 ulp of the exact value on the old test's inputs, and
# within 3.5 ulp everywhere (0.5 for the last rounding plus at most 3 for the three before it, since
# the condition number of 1 - exp(x) is below 1). The worst seen is 2.34 ulp, as for glibc's formula.
def _nearest(x):
    from mpmath.libmp import round_nearest, to_float
    return to_float(x._mpf_, rnd=round_nearest)


def _stepwise_and_exact(p, q, k):
    import mpmath
    with mpmath.workprec(300):
        log_keep = _nearest(mpmath.log1p(-mpmath.mpf(p)))
        w = _nearest(mpmath.mpf(1) / mpmath.mpf(q) ** (k - 1))
        x = _nearest(mpmath.mpf(w) * mpmath.mpf(log_keep))
        stepwise = _nearest(-mpmath.expm1(mpmath.mpf(x)))
        exact = -mpmath.expm1(mpmath.mpf(q) ** (1 - k) * mpmath.log1p(-mpmath.mpf(p)))
        return stepwise, exact


def _ulps(value, exact):
    return abs(float((value - exact) / math.ulp(_nearest(exact))))


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_higher_ranks_are_the_correctly_rounded_steps(q):
    for p in (0.43276706790505337, 0.01, 0.3):
        for k in (2, 3):
            stepwise, exact = _stepwise_and_exact(p, q, k)
            assert line_probability(p, q, k) == stepwise, (p, q, k)
            assert _ulps(line_probability(p, q, k), exact) <= 2, (p, q, k)


def test_higher_ranks_are_the_correctly_rounded_steps_on_random_inputs():
    rng = random.Random(20261214)
    for _ in range(300):
        p = rng.random() * (0.999 if rng.random() < 0.2 else 0.5)
        q = rng.choice((2, 3, 5, 7, 65537, 1000003, 2147483629))
        k = rng.choice((2, 3, 4))
        stepwise, exact = _stepwise_and_exact(p, q, k)
        assert line_probability(p, q, k) == stepwise, (p, q, k)
        assert _ulps(line_probability(p, q, k), exact) <= 3.5, (p, q, k)


class _SubCircuit(Circuit):
    pass


class _SubProgram(Program):
    pass


def _raised(call):
    with pytest.raises(Exception) as info:
        call()
    return type(info.value), str(info.value)


@pytest.mark.parametrize("cls", [Circuit, _SubCircuit])
def test_deleted_operations_fail_as_a_deleted_dataclass_field(cls):
    """bc3bd5d's `operations` was a dataclass field with the class default None: deleting it again raised
    AttributeError, and code that iterates the operations raised TypeError on the None."""
    circuit = cls(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    del circuit.operations
    assert circuit.operations is None

    def delete():
        del circuit.operations

    assert _raised(delete) == (AttributeError, f"'{cls.__name__}' object has no attribute 'operations'")
    assert _raised(lambda: str(circuit))[0] is TypeError


@pytest.mark.parametrize("cls", [Circuit, _SubCircuit])
def test_program_of_a_circuit_with_deleted_operations_fails_as_at_bc3bd5d(cls):
    """bc3bd5d iterated the None that a deleted `operations` reads as: TypeError from Program and
    Program.append_circuit, with or without sdim._native (whose gate scan refused None)."""
    circuit = cls(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    good = Circuit(2, 3)
    good.add_gate("M", 0)
    program = Program(good)
    del circuit.operations
    error = (TypeError, "'NoneType' object is not iterable")
    assert _raised(lambda: Program(circuit)) == error
    assert _raised(lambda: program.append_circuit(circuit)) == error


@pytest.mark.parametrize("dimension", [3, 6])
def test_simulate_with_a_float_shot_count_fails_as_at_bc3bd5d(dimension):
    """bc3bd5d's TableauRunner.compile converted shots with int() before anything else and its shot
    loop called range(shots): NaN and infinity raised ValueError and OverflowError, also at the
    composite dimensions the compiled loop skips, and 1.0 raised TypeError, also with sdim._native,
    whose lazy single shot skips the loop."""
    circuit = Circuit(1, dimension)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", 0)
    for options in ({}, {"force_tableau": True}):
        assert _raised(lambda: Program(circuit).simulate(shots=float("nan"), **options)) == (
            ValueError, "cannot convert float NaN to integer")
        assert _raised(lambda: Program(circuit).simulate(shots=1.0, **options)) == (
            TypeError, "'float' object cannot be interpreted as an integer")
    assert _raised(lambda: Program(circuit).simulate(shots=float("inf"), force_tableau=True)) == (
        OverflowError, "cannot convert float infinity to integer")


@pytest.mark.parametrize("dimension", [2, 3])
def test_shot_counts_near_int64_max_stream_as_at_bc3bd5d(dimension):
    """bc3bd5d streamed iter_measurements(sys.maxsize) chunk by chunk and left sample_measurements to
    NumPy's refusal of the whole array.  The packed frame setup of sdim._native (q = 2, 3) rounded the
    shot count up to whole words in int64, which overflowed above INT64_MAX - 63 (std::bad_alloc)."""

    def program():
        circuit = Circuit(1, dimension)
        circuit.add_gate("H", 0)
        circuit.add_gate("M", 0)
        return Program(circuit)

    chunk = next(iter(program().iter_measurements(sys.maxsize)))
    assert chunk.shape == (4194304, 1)
    error = _raised(lambda: program().sample_measurements(sys.maxsize))
    assert error[0] is ValueError and error[1].startswith("array is too big")


@pytest.mark.parametrize("materialized", [False, True])
def test_program_of_deleted_operations_fails_as_at_bc3bd5d(materialized):
    """bc3bd5d iterated the None of a deleted `operations`; the extension's gate scan refused the None
    with its own message instead."""
    circuit = Circuit(2, 3)
    circuit.add_gate("M", [0, 1])
    if materialized:
        circuit.operations
    del circuit.operations
    assert _raised(lambda: Program(circuit)) == (TypeError, "'NoneType' object is not iterable")
    assert _raised(lambda: Program(Circuit(2, 3)).append_circuit(circuit)) == (
        TypeError, "'NoneType' object is not iterable")


class _NoCircuitInit(Circuit):
    def __init__(self, source):         # does not call Circuit.__init__
        self.num_qudits, self.dimension, self.gate_data = source.num_qudits, source.dimension, source.gate_data
        self.operations = list(source.operations)


class _Slotted:
    __slots__ = ("num_qudits", "dimension", "operations", "gate_data")

    def __init__(self, source):
        self.num_qudits, self.dimension, self.gate_data = source.num_qudits, source.dimension, source.gate_data
        self.operations = list(source.operations)


def _without_init(source):
    circuit = object.__new__(Circuit)
    circuit.num_qudits, circuit.dimension, circuit.gate_data = source.num_qudits, source.dimension, source.gate_data
    circuit.operations = list(source.operations)
    return circuit


def _namespace(source):
    import types
    return types.SimpleNamespace(num_qudits=source.num_qudits, dimension=source.dimension,
                                 gate_data=source.gate_data, operations=list(source.operations))


def _circuit_fields():
    circuit = Circuit(3, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("CNOT", 0, 1)
    circuit.add_gates("N1", [0, 1, 2], prob=0.1)
    circuit.add_gate("M", [0, 1, 2])
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return circuit


def _samples(program):
    random.seed(5)
    np.random.seed(5)
    out = [program.sample_measurements(100), program.sample_detectors(100)[0], program.sample_measurements(100)]
    results, _ = program.simulate(shots=20)
    return out, [[[(m.qudit_index, m.measurement_value) for m in s] for s in shot] for shot in results]


@pytest.mark.parametrize("make", [_NoCircuitInit, _without_init, _namespace, _Slotted],
                         ids=["subclass-without-super-init", "object-new", "namespace", "slotted"])
def test_program_runs_circuits_made_without_circuit_init(make):
    """bc3bd5d's Program read only the fields of its circuit: a Circuit made without __post_init__ (by
    object.__new__, or a subclass whose __init__ does not call Circuit's), and an object with the
    same fields, ran as the Circuit.  They have no _run_lock, which Program took."""
    expected = _samples(Program(_circuit_fields()))
    got = _samples(Program(make(_circuit_fields())))
    assert all(np.array_equal(a, b) for a, b in zip(got[0], expected[0])) and got[1] == expected[1]
    if isinstance(make, type) and issubclass(make, Circuit):
        circuit = make(_circuit_fields())
        circuit.add_gate("M", 2)            # add_gate took the lock as well
        assert len(circuit.operations) == len(_circuit_fields().operations) + 1
    assert _raised(lambda: Program([_circuit_fields()])) == (
        AttributeError, "'list' object has no attribute 'operations'")


@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
def test_a_loaded_circuit_pickles_as_at_bc3bd5d(protocol):
    """bc3bd5d's Circuit had no __setstate__, so pickle interned the attribute names of a loaded
    circuit and a pickle of it (or of a Program holding it) wrote each name once, sharing
    "dimension" with its GateData.  The added __setstate__ kept the unpickler's own strings, and
    such a pickle grew by a copy of the name."""
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    circuit.add_gate("M", [0, 1])
    first = pickle.dumps(circuit, protocol=protocol)
    again = pickle.dumps(pickle.loads(first), protocol=protocol)
    assert first.count(b"dimension") == again.count(b"dimension") == 1
    assert str(pickle.loads(again)) == str(circuit)
    program = pickle.loads(pickle.dumps(Program(circuit), protocol=protocol))
    assert pickle.dumps(program, protocol=protocol).count(b"dimension") == 1


@pytest.mark.parametrize("bad", ["0.2", [0.2]], ids=["str", "list"])
@pytest.mark.parametrize("bad_first", [False, True])
def test_merge_lines_with_a_probability_that_cannot_be_ordered_raises_bc3bd5ds_message(bad, bad_first):
    """
    bc3bd5d's merge_lines compared 0.0 < a < 1.0 and 0.0 < b < 1.0 first, so a probability set
    after construction that cannot be compared with a float failed with "'<' not supported ...".
    b17 compared it with <= first and said "'<=' not supported ...".
    """
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    dem = DetectorErrorModel(3, 2, 1, [ErrorMechanism(0.1, [{0: 1, 1: 2}], "a")])
    dem.mechanisms.append(ErrorMechanism(0.2, [{0: 2, 1: 1}], "b"))
    dem.mechanisms.append(ErrorMechanism(0.05, [{1: 1, 2: 1}], "c"))
    dem.mechanisms[0 if bad_first else 1].probability = bad
    with pytest.raises(TypeError, match=f"^'<' not supported between instances of 'float' and '{type(bad).__name__}'$"):
        dem.merge_lines()


@pytest.mark.parametrize("where", ["class", "table"])
@pytest.mark.parametrize("which", ["get_gate_id", "get_gate_name"])
def test_a_replaced_gate_lookup_is_asked_for_every_instruction(where, which, monkeypatch):
    """bc3bd5d's CircuitInstruction.__post_init__ asked gate_data.get_gate_id and get_gate_name for
    every instruction, so a replaced lookup (on GateData or on the table) that answers each call in
    its own way made each instruction of add_gate("X", [0, 1, 2]) from its own answer.  add_gate's
    full path asked once per call and gave all three the first answer (audit b17, gate_hooks.py)."""
    from sdim.gatedata import GateData
    original = getattr(GateData, which)
    with monkeypatch.context() as m:
        circuit = Circuit(3, 3)
        table = circuit.gate_data
        calls = []

        def answer(gate_data, value):
            calls.append(value)
            if which == "get_gate_id":
                return original(gate_data, "XZ"[len(calls) % 2] if value == "X" else value)
            return f"{original(gate_data, value)}#{len(calls)}"

        if where == "class":
            m.setattr(GateData, which, answer)
        else:
            m.setattr(table, which, lambda value: answer(table, value), raising=False)
        circuit.add_gate("X", [0, 1, 2])
        circuit.add_gate("CNOT", [0, 1], [1, 2])
        names = [op.name for op in circuit.operations]
        if which == "get_gate_id":
            assert calls == ["X", "X", "X", "CNOT", "CNOT"]
            assert names == ["Z", "X", "Z", "CNOT", "CNOT"]
        else:
            x, cnot = table.get_gate_id("X"), table.get_gate_id("CNOT")
            assert calls[:5] == [x, x, x, cnot, cnot]
            assert names == ["X#1", "X#2", "X#3", "CNOT#4", "CNOT#5"]
    # Nothing of those calls is kept for the stock lookups.
    circuit = Circuit(3, 3)
    circuit.add_gate("X", [0, 1, 2])
    circuit.add_gate("CNOT", [0, 1], [1, 2])
    assert [op.name for op in circuit.operations] == ["X", "X", "X", "CNOT", "CNOT"]


def test_a_program_too_large_for_its_tableau_fails_in_program_as_at_bc3bd5d():
    """bc3bd5d's Program() made the default tableau, so a size whose blocks cannot be allocated raised
    there at once.  With the tableau pending, Program(Circuit(2**40, 2)) returned, and its first shot
    built a result list per qudit for about a minute, until memory ran out, before making it."""
    n = 2 ** 40
    with pytest.raises((MemoryError, ValueError)) as eager:
        ExtendedTableau(n, 2)
    with pytest.raises(type(eager.value)) as lazy:
        Program(Circuit(n, 2))
    assert str(lazy.value) == str(eager.value)


@pytest.mark.parametrize("cls", [Program, _SubProgram])
def test_deleted_initial_tableau_fails_as_a_deleted_attribute(cls):
    """bc3bd5d's `initial_tableau` was an instance attribute: reading or deleting it after `del` raised
    AttributeError with the message Python gives, which names the instance's class."""
    circuit = Circuit(2, 3)
    circuit.add_gate("H", 0)
    program = cls(circuit)
    del program.initial_tableau
    message = f"'{cls.__name__}' object has no attribute 'initial_tableau'"
    assert _raised(lambda: program.initial_tableau) == (AttributeError, message)

    def delete():
        del program.initial_tableau

    assert _raised(delete) == (AttributeError, message)


# Audit finding B4-3. For a shot count outside int64 the extension raised other errors than the
# fallback (a TypeError of a binding, or no numba error). Without the extension the error depends on
# whether the numba kernel that seeds the noise has run in the process (a NumPy ValueError, an
# OverflowError or a numba TypingError before, OverflowError after). The script samples first in a fresh
# process, then again after a warm-up, and prints what each call raised and whether NumPy's and Python's
# generators were left as after the one draw that seeds the noise. With and without the extension it
# must print the same lines (q = 2 and 3, three counts, every frame sampler; tests/test_frame_packed.py
# pins the q = 2 messages).
_BEYOND_INT64_SCRIPT = r"""
import hashlib, pickle, random, re, sys
import numpy as np
import sdim
from sdim import Circuit, Program

assert sdim.__file__ == sys.argv[1], (sdim.__file__, sys.argv[1])

def circuit(d):
    c = Circuit(2, d)
    c.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
    c.add_gates("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    return c

def state():
    return hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()))).hexdigest()

random.seed(3); np.random.seed(3); np.random.randint(0, 2 ** 64, dtype=np.uint64)
seeded = state()
for phase in ("cold", "warm"):
    for d in (2, 3):
        if phase == "warm":
            Program(circuit(d)).sample_detectors(4)
        for method in ("sample_detectors", "sample_measurements", "iter_detectors", "iter_measurements"):
            for shots in (2 ** 63, np.uint64(2 ** 63), 2 ** 64 - 1, 2 ** 64):
                random.seed(3); np.random.seed(3)
                try:
                    out = getattr(Program(circuit(d)), method)(shots)
                    if method.startswith("iter"):
                        next(iter(out), None)
                    result = "no error"
                except Exception as error:
                    result = f"{type(error).__name__}: {error}".splitlines()[0]
                    # CPUDispatcher reprs in numba's messages carry addresses.
                    result = re.sub(r" at 0x[0-9a-fA-F]+>", " at ADDR>", result)
                print(phase, d, method, repr(shots), result, state() == seeded)
"""


def test_shot_counts_beyond_int64_raise_alike_with_or_without_the_extension(tmp_path):
    import os
    import subprocess
    import sys
    import sdim
    outputs = []
    for no_native in ("", "1"):
        env = dict(os.environ, SDIM_NO_NATIVE=no_native)
        env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(sdim.__file__)),
                                             env.get("PYTHONPATH", "")])
        # In tmp_path, so that the script imports this sdim and not one in the working directory.
        proc = subprocess.run([sys.executable, "-P", "-c", _BEYOND_INT64_SCRIPT, sdim.__file__], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0, proc.stderr
        lines = proc.stdout.splitlines()
        assert len(lines) == 2 * 2 * 4 * 4
        assert all(line.endswith(" True") and " no error " not in line for line in lines), proc.stdout
        assert all(line.endswith(" OverflowError: int too big to convert True")
                   for line in lines if line.startswith("warm")), proc.stdout
        outputs.append(lines)
    assert outputs[0] == outputs[1]


# Audit B4-4: next(iter_detectors(2**63)) at q = 2 on a circuit whose detectors no random measurement
# reaches, which the event sampler (sdim.frame_events) would take. Prints the error's first line or
# the chunk's types, dtypes and shapes.
_EVENT_SAMPLER_BEYOND_INT64 = r"""
import sys
import sdim
from sdim import Circuit, Program
assert sdim.__file__ == sys.argv[1], sdim.__file__
circuit = Circuit(1, 2)
circuit.add_gate("M", 0)
circuit.add_gate("DETECTOR", expr="rec[-1]")
try:
    chunk = next(iter(Program(circuit).iter_detectors(2 ** 63)))
except Exception as e:
    print(f"{type(e).__module__}.{type(e).__qualname__}: {e}".splitlines()[0])
else:
    print(type(chunk).__name__, [(str(a.dtype), a.shape) for a in chunk])
"""


@pytest.mark.parametrize("jit", [True, False])
def test_event_sampler_leaves_counts_beyond_int64_to_the_frame_kernels(tmp_path, jit):
    # As at bc3bd5d, in a fresh process: numba's TypingError with the JIT, and the first chunk
    # without it (b10..b12a raised OverflowError from frame_events' np.int64(shots) in both).
    import os
    import subprocess
    import sys
    import sdim
    env = dict(os.environ)
    env.pop("NUMBA_DISABLE_JIT", None)
    if not jit:
        env["NUMBA_DISABLE_JIT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(sdim.__file__)),
                                         env.get("PYTHONPATH", "")])
    proc = subprocess.run([sys.executable, "-P", "-c", _EVENT_SAMPLER_BEYOND_INT64, sdim.__file__], env=env,
                          cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr
    expected = ("numba.core.errors.TypingError: Failed in nopython mode pipeline (step: nopython frontend)"
                if jit else "tuple [('int64', (4194304, 1)), ('int64', (4194304, 0))]")
    assert proc.stdout.strip() == expected


def test_legacy_dem_takes_numpy_bool_targets_as_at_bc3bd5d():
    # bc3bd5d packed targets and flips with `&`, which takes NumPy booleans; operator.index (03327bb)
    # refuses them under NumPy 2. Integers, narrow NumPy integers included, and floats keep the
    # behaviour of 03327bb.
    from sdim.dem_legacy import DetectorErrorModel as LegacyDetectorErrorModel
    dem = LegacyDetectorErrorModel()
    dem.add_error_mechanism(0.1, [(np.True_, np.True_)], [(np.False_, np.True_)])
    (error,) = dem.instructions
    assert error.detector_packed_target_flip_pairs == {(1 << 32) | 1}
    assert error.logical_observable_packed_target_flip_pairs == {1 << 32}
    assert (dem.num_detectors, dem.num_logicals) == (2, 1)
    dem.add_error_mechanism(0.1, [(np.uint8(200), np.uint8(3))], [])
    assert dem.instructions[1].detector_packed_target_flip_pairs == {(3 << 32) | 200}
    with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
        dem.add_error_mechanism(0.1, [(2.0, 1)], [])
    assert (len(dem.instructions), dem.num_detectors) == (2, 201)
