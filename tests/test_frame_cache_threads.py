"""
Concurrent access to a Program, its lazy results, and its circuits during cache publication.

Before the cache, reading the attribute did not touch `random`. A draw by another thread
during a read must still see and advance the module's generator normally.
"""

import pickle
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from sdim import Circuit, Program
from sdim import program as sdim_program


@pytest.fixture(autouse=True)
def _first_call_caches(monkeypatch):
    """The first-call cache ships off (_FIRST_CALL_CACHE_BYTES = 0); these tests pin it at its cap,
    with no floor on the size of the circuits."""
    monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", sdim_program._FIRST_CALL_CACHE_CAP)
    monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_MIN_ITEMS", 0)


def _memory(d, rounds=8, n=12):
    """A repetition code memory with X-basis checks, so the reference shot has random outcomes."""
    data, anc = list(range(n)), list(range(n, 2 * n - 1))
    c = Circuit(2 * n - 1, d)
    c.add_gates("H", data)
    for _ in range(rounds):
        c.add_gates("RESET", anc)
        c.add_gates("N1", data, prob=0.05)
        for i, a in enumerate(anc):
            c.add_gate("CZ", data[i], a)
            c.add_gate("CZ_INV", data[i + 1], a)
        c.add_gates("M", anc)
        for i in range(n - 1):
            c.add_gate("DETECTOR", expr=f"rec[{-(n - 1) + i}]")
    c.add_gates("M_X", data)
    return c


def test_reading_the_reference_shot_does_not_rewind_random_in_another_thread(monkeypatch):
    program = Program(_memory(3))
    for _ in range(3):
        program.sample_detectors(10)

    expected = random.Random()
    expected.setstate(random.getstate())
    simulate = Program._simulate_tableau
    draws = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        def draw_during_reference(self, *args, **kwargs):
            draws.append(worker.submit(random.random).result())
            return simulate(self, *args, **kwargs)

        monkeypatch.setattr(Program, "_simulate_tableau", draw_during_reference)
        program.measurement_results

    assert draws == [expected.random()]
    assert random.getstate() == expected.getstate()


def test_read_during_reference_replay(monkeypatch):
    program = Program(_memory(3))
    for _ in range(3):
        program.sample_detectors(10)

    started, finished = Event(), Event()
    simulate = Program._simulate_tableau

    def read():
        started.set()
        try:
            return program.stabilizer_tableau
        finally:
            finished.set()

    def replay(self, *args, **kwargs):
        nonlocal reader
        reader = worker.submit(read)
        assert started.wait(10)
        finished.wait(0.1)
        return simulate(self, *args, **kwargs)

    reader = None
    monkeypatch.setattr(Program, "_simulate_tableau", replay)
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert program.measurement_results
    assert reader.result() is program.stabilizer_tableau
    assert program.stabilizer_tableau is not None


@pytest.mark.parametrize("first_call", [True, False])
@pytest.mark.parametrize("listed", [False, True])
def test_append_during_cache_publication(monkeypatch, listed, first_call):
    """An append in another thread while a call publishes its cache: the first call's, or (with
    first-call caches off) the second call's.  The next call sees the appended gate."""
    circuit = Circuit(1)
    circuit.add_gate("M", 0)
    if listed:
        circuit.operations
    program = Program(circuit)
    if not first_call:
        monkeypatch.setattr(sdim_program, "_FIRST_CALL_CACHE_BYTES", 0)
        program.sample_measurements(3)
    started, finished = Event(), Event()
    build = Program._new_frame_cache

    def append():
        started.set()
        circuit.add_gate("M", 0)
        finished.set()

    def publish(self, *args, **kwargs):
        nonlocal writer
        writer = worker.submit(append)
        assert started.wait(10)
        finished.wait(0.1)
        return build(self, *args, **kwargs)

    writer = None
    with ThreadPoolExecutor(max_workers=1) as worker, monkeypatch.context() as patch:
        patch.setattr(Program, "_new_frame_cache", publish)
        assert program.sample_measurements(3).shape == (3, 1)
    writer.result()
    assert program.sample_measurements(3).shape == (3, 2)


@pytest.mark.parametrize("method", ["frame", "tableau", "simulate"])
def test_shared_calls_equal_serial_calls(method):
    def sample(program):
        if method == "simulate":
            return pickle.dumps(program.simulate())
        return program.sample_measurements(7, method=method).tobytes()

    def run(threaded):
        program = pickle.loads(pickle.dumps(Program(_memory(2, rounds=3, n=5))))
        random.seed(7)
        np.random.seed(8)
        if threaded:
            ready = Barrier(4)

            def call(_):
                ready.wait(timeout=60)
                return sample(program)

            with ThreadPoolExecutor(max_workers=4) as workers:
                rows = list(workers.map(call, range(8)))
        else:
            rows = [sample(program) for _ in range(8)]
        return sorted(rows), random.getstate(), pickle.dumps(np.random.get_state()), pickle.dumps(program)

    assert run(False) == run(True)


@pytest.mark.parametrize("method", ["sample_measurements", "sample_detectors"])
def test_first_calls_of_new_programs_of_one_circuit(method, monkeypatch):
    """A new Program of one circuit per call, called in threads: the first call makes the cache and, for
    a circuit held as a store, publishes it whole for the programs after it.  The calls equal serial
    calls, with as many caches made."""
    made = []
    build = Program._new_frame_cache

    def count(self, *args, **kwargs):
        cache = build(self, *args, **kwargs)
        made.append(cache is not None)
        return cache

    monkeypatch.setattr(Program, "_new_frame_cache", count)

    def sample(circuit):
        out = getattr(Program(circuit), method)(7)
        return b"".join(a.tobytes() for a in (out if isinstance(out, tuple) else (out,)))

    def run(threaded):
        circuit = _memory(3, rounds=3, n=5)
        made.clear()
        random.seed(7)
        np.random.seed(8)
        if threaded:
            ready = Barrier(4)

            def call(_):
                ready.wait(timeout=60)
                return sample(circuit)

            with ThreadPoolExecutor(max_workers=4) as workers:
                rows = list(workers.map(call, range(8)))
        else:
            rows = [sample(circuit) for _ in range(8)]
        return sorted(rows), random.getstate(), pickle.dumps(np.random.get_state()), sum(made)

    serial = run(False)
    assert serial[3] >= 1
    assert run(True) == serial
