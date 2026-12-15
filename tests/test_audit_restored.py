"""
Audit (WP7): the bc3bd5d form of a test that the integration branch replaced, made exact, the
accuracy of rank >= 2 line probabilities against mpmath (audit finding A2), and the errors of deleting
`Circuit.operations` and `Program.initial_tableau`, which became properties (audit finding B4-2).

The replacements for the relaxed tests of test_dem_backward.py, test_dem_table_sampler.py and the removed
gc test of test_circuit_bulk.py are in those files.
"""

import math
import random
import threading

import pytest

from sdim import Circuit, Program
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
