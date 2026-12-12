"""
Tests for sdim.frame_events, the q = 2 event sampler of the frame's detectors and observables.

The oracle is the frame kernels themselves, which the module flag sdim.program._EVENT_FRAME turns
back on: under the same seeds both routes must return the same bytes (values, dtypes, shapes), for
dense and sparse noise of every form, unpacked and bit-packed, at shot counts that fill no block,
part of one and several, through both ways the kernel writes its output (toggles written into the
rows, or the bit-sliced scratch) and when its toggle buffer overflows within a block.
"""

import random

import numpy as np
import pytest

import sdim.program as program_module
from sdim import frame_events
from sdim.circuit import Circuit
from sdim.program import Program

from .test_frame_packed import _noise, _random_circuit


def _memory(rounds, n, p, cliffords=True, seed=None):
    """
    A repetition-code memory: CNOT parity checks, every noise form, detectors between rounds.  With
    a seed, also noise gates of random forms and Cliffords that cancel at random places.
    """
    c = Circuit(2 * n - 1, 2)
    data = list(range(n))
    rng = random.Random(seed)
    for r in range(rounds):
        for a in range(n - 1):
            if seed is not None:
                _noise(c, 2, 2 * n - 1, rng)
                x, y = rng.sample(range(2 * n - 1), 2)
                pair = rng.choice([("H", "H", (x,)), ("P", "P_INV", (x,)), ("CZ", "CZ_INV", (x, y)),
                                   ("SWAP", "SWAP", (x, y)), ("X", "Z", (x,))])
                c.add_gate(pair[0], *pair[2])
                c.add_gate(pair[1], *pair[2])
            c.add_gate("N1", data, noise_channel="dfp"[r % 3], prob=p)
            if cliffords:
                c.add_gate("CNOT", a, n + a)
                c.add_gate("CNOT", a + 1, n + a)
            c.add_gate("N2", a, n + a, prob=p)
        c.add_gate("N1", n - 1, pauli_probs={"X": p, "XZ": p / 2, "Z": p / 3})
        c.add_gate("M", list(range(n, 2 * n - 1)))
        c.add_gate("RESET", list(range(n, 2 * n - 1)))
        for a in range(n - 1):
            if r:
                c.add_gate("DETECTOR", expr=f"rec[-{n - 1 - a}] + rec[-{2 * (n - 1) - a}]")
            else:
                c.add_gate("DETECTOR", expr=f"rec[-{n - 1 - a}]")
    c.add_gate("M", data)
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2] + 1")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def _spy(monkeypatch):
    """The results of event_frame, in a list (None where the event sampler did not apply)."""
    built = []
    original = frame_events.event_frame

    def spy(*args):
        built.append(original(*args))
        return built[-1]

    monkeypatch.setattr(frame_events, "event_frame", spy)
    return built


def _sample(circuit, events, seed, monkeypatch, method="sample_detectors", **kwargs):
    monkeypatch.setattr(program_module, "_EVENT_FRAME", events)
    random.seed(seed)
    np.random.seed(seed)
    result = getattr(Program(circuit), method)(**kwargs)
    if method == "iter_detectors":
        return tuple(np.concatenate(parts) for parts in zip(*result))
    return result


def _check(circuit, monkeypatch, seed=3, **kwargs):
    expected = _sample(circuit, False, seed, monkeypatch, **kwargs)
    got = _sample(circuit, True, seed, monkeypatch, **kwargs)
    assert len(expected) == len(got)
    for a, b in zip(expected, got):
        assert a.dtype == b.dtype and a.shape == b.shape and b.flags.c_contiguous
        np.testing.assert_array_equal(a, b)


def test_jump_equals_steps():
    """A jump by x**n mod P is n steps of xoshiro256**, for n across and beyond a word of the poly."""
    rng = np.random.default_rng(7)
    for n in (0, 1, 2, 63, 64, 65, 255, 256, 1000, 4097):
        state = rng.integers(0, 1 << 63, size=4, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        stepped = tuple(int(s) for s in state)
        for _ in range(n):
            stepped = frame_events._xoshiro_step(stepped)
        jumped = state.copy()
        frame_events._jump(jumped, frame_events.jump_polys(np.array([n]))[0])
        assert tuple(int(s) for s in jumped) == stepped


@pytest.mark.parametrize("p", [0.001, 0.05, 0.5])
@pytest.mark.parametrize("kwargs", [dict(shots=1000), dict(shots=777, dtype="auto"), dict(shots=513, bit_packed=True),
                                    dict(shots=1, dtype="auto"), dict(shots=4099, dtype=np.int32)])
@pytest.mark.parametrize("write", ["by rows", "bit-sliced"])
def test_values_equal_frame_kernels(p, kwargs, write, monkeypatch):
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_DIRECT_TOGGLES", 0 if write == "by rows" else 1e30)
    built = _spy(monkeypatch)
    _check(_memory(4, 5, p), monkeypatch, **kwargs)
    assert built and built[-1] is not None


def test_iterators_and_cached_calls(monkeypatch):
    """Chunks of an iterator, and later calls on a program whose model (and scratch) is cached."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    circuit = _memory(3, 6, 0.02)
    _check(circuit, monkeypatch, method="iter_detectors", shots=3000, chunk_size=700)
    results = []
    for events in (False, True):
        monkeypatch.setattr(program_module, "_EVENT_FRAME", events)
        random.seed(4)
        np.random.seed(4)
        program = Program(circuit)
        results.append([program.sample_detectors(n, dtype="auto") for n in (900, 5000, 900, 70)])
    for a, b in zip(*results):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_toggle_buffer_overflow(monkeypatch):
    """A toggle buffer that fills many times within a block, in both ways of writing the rows."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    original = frame_events._Layout.__init__

    def small(self, *args):
        original(self, *args)
        for name in ("tog", "order"):
            _, dtype, fill = self.scratch_shape[name]
            self.scratch_shape[name] = (frame_events._MAX_ENDS + 200, dtype, fill)

    monkeypatch.setattr(frame_events._Layout, "__init__", small)
    built = _spy(monkeypatch)
    for direct in (0, 1e30):
        monkeypatch.setattr(frame_events, "_DIRECT_TOGGLES", direct)
        _check(_memory(5, 8, 0.4), monkeypatch, shots=5000, dtype="auto")
        _check(_memory(5, 8, 0.4), monkeypatch, shots=3000, bit_packed=True)
    assert built and all(b is not None for b in built)


@pytest.mark.parametrize("seed", range(6))
def test_random_noise(seed, monkeypatch):
    """Noise of random forms at random places, and Cliffords between them."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    built = _spy(monkeypatch)
    circuit = _memory(3, 5, 0.01, seed=seed)
    for kwargs in (dict(shots=1000), dict(shots=333, bit_packed=True)):
        _check(circuit, monkeypatch, seed=seed, **kwargs)
    assert built[-1] is not None


@pytest.mark.parametrize("seed", range(4))
def test_random_circuits_fall_back(seed, monkeypatch):
    """Random circuits, whose fills reach their detectors: the frame kernels, the same values."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    built = _spy(monkeypatch)
    circuit = _random_circuit(2, 6, seed)
    _check(circuit, monkeypatch, seed=seed, shots=1000)
    assert built == [None]


def _native_runner():
    from sdim._backend import _native
    module = _native()
    return module is not None and hasattr(module, "EventRunner")


@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
@pytest.mark.parametrize("dense", [None, True, False])
@pytest.mark.parametrize("p", [0.002, 0.3])
def test_native_runner_equals_kernel(dense, p, monkeypatch):
    """The C++ runner (`EventRunner`), with its gates scanned or scheduled, against the numba kernel."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    original = frame_events._Layout.native
    used = []

    def native(self):
        runner = original(self)
        if runner is not None and dense is not None:
            runner.dense = dense
        used.append(runner is not None)
        return runner

    circuit = _memory(3, 9, p, seed=11)
    cases = [dict(shots=n, dtype=dt) for n in (0, 1, 63, 64, 65, 2100) for dt in (np.int64, np.uint8, np.int32)]
    cases += [dict(shots=n, bit_packed=True) for n in (1, 63, 64, 65, 4111)]
    for kwargs in cases:
        results = []
        for runner in (lambda self: None, native):
            monkeypatch.setattr(frame_events._Layout, "native", runner)
            random.seed(8)
            np.random.seed(8)
            results.append(Program(circuit).sample_detectors(**kwargs))
        for a, b in zip(*results):
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)
    chunks = []
    for runner in (lambda self: None, native):
        monkeypatch.setattr(frame_events._Layout, "native", runner)
        random.seed(9)
        np.random.seed(9)
        chunks.append([np.concatenate(part) for part in
                       zip(*Program(circuit).iter_detectors(3000, chunk_size=700, bit_packed=True))])
    for a, b in zip(*chunks):
        np.testing.assert_array_equal(a, b)
    assert any(used)
