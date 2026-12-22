"""State that all threads of a process share: NumPy's global generator and the cache of detector sources."""

import numpy as np
import pytest

from sdim import Circuit, _backend, _random, program
from sdim._magic_reject import _sdim_instructions
from sdim.dem import DetectorErrorModel
from sdim.magic import to_dem
from sdim.program import Program
from sdim.stim_io import to_stim


def noisy(q, t=False):
    c = Circuit(2, q)
    c.add_gate("H", 0)
    if t:
        c.add_gate("T", 0)
        c.add_gate("T_INV", 0)
    c.add_gate("H_INV", 0)
    c.add_gate("N1", 0, prob=0.1)
    c.add_gate("N2", 0, 1, prob=0.1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


BUILDS = {
    "dem": lambda: DetectorErrorModel.from_circuit(noisy(3)),
    "t_gates": lambda: to_dem(noisy(3, t=True)),
    "to_stim": lambda: to_stim(noisy(2)),
    "reject": lambda: _sdim_instructions(noisy(2)),
}


@pytest.mark.parametrize("name", BUILDS)
def test_a_build_does_not_rewind_the_draws_of_another_thread(name, monkeypatch):
    """
    A build samples noise that nobody reads. It once saved NumPy's global state and put it back, so
    a draw that another thread made meanwhile came again as that thread's next one.
    """
    inner, meanwhile = Program._build_ir, []

    def build_ir(*args, **kwargs):
        meanwhile.append(np.random.random())        # as another thread would
        return inner(*args, **kwargs)

    monkeypatch.setattr(Program, "_build_ir", staticmethod(build_ir))
    saved = np.random.get_state()
    try:
        np.random.seed(5)
        with _backend._without_native():
            BUILDS[name]()
        after = np.random.random()
        np.random.seed(5)
        assert meanwhile and [*meanwhile, after] == np.random.random(len(meanwhile) + 1).tolist()
    finally:
        np.random.set_state(saved)


def test_the_build_with_sampled_noise_draws_from_the_generator_it_is_given():
    c = noisy(5)
    saved = np.random.get_state()
    try:
        np.random.seed(11)
        default = Program._build_ir([c], 50)[1]
        np.random.seed(12)
        given = Program._build_ir([c], 50, rng=np.random.RandomState(11))[1]
        assert np.array_equal(given, default)
        assert np.random.random() == np.random.RandomState(12).random_sample()
    finally:
        np.random.set_state(saved)
    assert _random.unread_draws() is _random.unread_draws()


@pytest.mark.parametrize("q", [2, 3])
def test_a_redrawn_two_qudit_error_comes_from_the_generator_it_is_given(q):
    """N2 draws its four exponents again when all are 0, 1 time in q**4. The second draw once came from NumPy's global generator."""
    c = Circuit(2, q)
    c.add_gate("N2", 0, 1, prob=1.0)
    first = np.random.RandomState(11).randint(0, q, size=(1000, 4), dtype=np.int64)
    assert (~first.any(axis=1)).any(), "no row to draw again"
    saved = np.random.get_state()
    try:
        np.random.seed(11)
        default = Program._build_ir([c], 1000)[1]
        np.random.seed(12)
        given = Program._build_ir([c], 1000, rng=np.random.RandomState(11))[1]
        assert np.array_equal(given, default)
        assert np.random.random() == np.random.RandomState(12).random_sample()
    finally:
        np.random.set_state(saved)


def test_two_threads_may_empty_the_cache_of_detector_sources_at_once(monkeypatch):
    """Both list the same oldest entries, and the second one finds them gone."""

    class EmptiedMeanwhile(dict):
        def __iter__(self):
            keys = list(self.keys())
            self.clear()
            return iter(keys)

    monkeypatch.setattr(program, "_LINEAR_FORMS_LIMIT", 4)
    monkeypatch.setattr(program, "_LINEAR_FORMS", EmptiedMeanwhile())
    for i in range(9):
        assert program._cached_linear_form(f"rec[0]+{i}", 5) == (i % 5, {0: 1})
