"""
Reading `measurement_results` after a frame sampler call that reused its cache, while another
thread draws from Python's `random` module.

Before the cache, reading the attribute did not touch `random`. A draw by another thread
during a read must still see and advance the module's generator normally.
"""

import random
from concurrent.futures import ThreadPoolExecutor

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
