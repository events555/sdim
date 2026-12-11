"""
Reading `measurement_results` after a frame sampler call that reused its cache, while another
thread draws from Python's `random` module.

Before the cache, reading the attribute did not touch `random`. A read must still leave every
draw of the other thread distinct: no state of `random` may be set back while it runs.
"""

import random
import threading

from sdim import Circuit, Program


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


def test_reading_the_reference_shot_does_not_rewind_random_in_another_thread():
    c = _memory(3)
    programs = [Program(c) for _ in range(10)]
    for program in programs:
        for _ in range(3):
            program.sample_detectors(10)
    draws, stop = [], threading.Event()

    def draw():
        while not stop.is_set():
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
    assert len(set(draws)) == len(draws)
