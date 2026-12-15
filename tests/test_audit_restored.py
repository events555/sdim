"""
Audit (WP7 Part A): the bc3bd5d forms of tests that the integration branch removed or relaxed,
and equal-or-stronger replacements where the original assumed something that no longer holds.

Each test names the test it restores. Where the original is kept verbatim, only imports changed.
"""

import gc
import math
import random
import sys
import threading
import time

import numpy as np
import pytest

import sdim.dem as dem_module
from sdim import Circuit, Program
from sdim.dem import line_probability

from ._timing import cpu_clock
from .test_dem_backward import rep_code
from .test_dem_table_sampler import hand_model
from .test_frame_cache_threads import _memory


# tests/test_circuit_bulk.py::test_add_gates_leaves_the_collector_as_it_found_it (removed by 3eba530),
# verbatim: add_gates leaves the collector enabled after a call and after a refused call, and leaves it
# disabled when the caller disabled it.
def test_add_gates_leaves_the_collector_as_it_found_it():
    c = Circuit(4, 3)
    assert gc.isenabled()
    c.add_gates("H", [0, 1, 2])
    assert gc.isenabled()
    with pytest.raises(ValueError):
        c.add_gates("CNOT", [0, 1], [0, 2])
    assert gc.isenabled()
    gc.disable()
    try:
        c.add_gates("H", [0, 1, 2])
        assert not gc.isenabled()
    finally:
        gc.enable()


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


# tests/test_line_probability_rank1.py::test_higher_ranks_keep_the_formula, bc3bd5d form (exact
# equality with libm's formula). b1459c8 relaxed it to 2 ulp for other platforms' libm and says the
# bits are "the same as before on Linux": this checks that claim where it was made. It fails on b10
# (audit finding A2): rank >= 2 lines round each step once, and p = 0.43276706790505337 at k = 2
# changes in the last bit for q = 2, 3 and 65537 (about 7.5% of random inputs change on Linux).
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the claim is about glibc's libm")
@pytest.mark.xfail(strict=True, reason="audit finding A2: rank >= 2 line probabilities changed on Linux")
@pytest.mark.parametrize("q", [2, 3, 65537])
def test_higher_ranks_keep_the_formula_exactly_on_linux(q):
    for p in (0.43276706790505337, 0.01, 0.3):
        for k in (2, 3):
            assert line_probability(p, q, k) == -math.expm1(float(q) ** (1 - k) * math.log1p(-p))


# tests/test_dem_table_sampler.py::test_threads_do_not_change_the_samples_of_a_table_model asserted
# min(used) == 1 (small batches on one thread); f47488d relaxed it to set(used) <= {1, threads}, which
# no longer checks the small batches. This records the threads of each call: the small batches
# (1000 and 7 shots) use at most one thread, whether they reach `_run_tasks` (numba) or not (native).
@pytest.mark.parametrize("threads", [2, 4])
def test_small_batches_of_a_table_model_stay_on_one_thread(monkeypatch, threads):
    dem = hand_model(1000003)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    whole = dem.sample(300_000, seed=5)
    real_run_tasks = dem_module._run_tasks
    used = []

    def run_tasks(task, n_tasks, n_threads):
        used[-1].append(n_threads)
        return real_run_tasks(task, n_tasks, n_threads)

    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_run_tasks", run_tasks)
    sampler = dem.compile_sampler(seed=5)
    parts = []
    for n in (1000, 250_000, 7, 48_993):
        used.append([])
        parts.append(sampler.sample(n))
    assert max(used[0] + used[2], default=1) == 1, used
    assert threads in used[1], used
    assert (np.concatenate([p[0] for p in parts]) == whole[0]).all()
    assert (np.concatenate([p[1] for p in parts]) == whole[1]).all()


# tests/test_dem_backward.py::test_compile_time_is_linear_in_rounds: 97a0c92 raised the bound on
# t(1200)/t(150) from 20 to 35 ("runner variance") while quadratic work measured about 40. A wider
# range separates the two: 16 times the rounds gives about 16 for linear work and over 100 for the
# quadratic one, so a bound of 48 keeps CI margin and still rejects quadratic work.
def test_compile_time_is_linear_in_rounds_over_a_wide_range():
    def best(rounds):
        c = rep_code(rounds, n_data=8, observables="overlap")
        times = []
        for _ in range(3):
            t = cpu_clock()
            dem_module._compile(c).mechanisms(True)
            times.append(cpu_clock() - t)
        return min(times)

    best(20)
    for _ in range(3):
        small, large = best(150), best(2400)
        if large / small < 48:
            break
    assert large / small < 48, (small, large)
