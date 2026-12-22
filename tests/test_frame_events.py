"""
Tests for sdim.frame_events, the event sampler of the frame's detectors and observables (q = 2, and
q > 2 with the C++ extension).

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
from sdim import _backend, frame_chain, frame_events
from sdim.circuit import Circuit
from sdim.program import Program

from .test_frame_packed import _noise, _random_circuit


@pytest.fixture
def previous_stream(monkeypatch):
    """The stream before sdim.frame_chain's (SDIM_FRAME_CHAIN=0), whose runners EventRunner and
    EventRunnerQ draw it: the tests of those runners run on it."""
    from sdim import frame_chain
    monkeypatch.setattr(frame_chain, "ENABLED", False)


@pytest.fixture(params=["chain", "previous"])
def either_stream(request, monkeypatch):
    """Each stream in turn: the event sampler gives the frame kernels' bytes on both."""
    from sdim import frame_chain
    monkeypatch.setattr(frame_chain, "ENABLED", request.param == "chain")
    return request.param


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


def test_kept_polynomial_is_the_characteristic_polynomial():
    """The words of P kept in the module are those Berlekamp-Massey finds."""
    p = frame_events._charpoly()
    assert p >> 256 == 1
    assert frame_events._P_LOW_WORDS == tuple((p >> (64 * w)) & ((1 << 64) - 1) for w in range(4))
    low = frame_events._poly_low()
    assert low.dtype == np.uint64 and low.tolist() == list(frame_events._P_LOW_WORDS)


def test_native_jump_polynomials_match_fallback(monkeypatch):
    from sdim import _backend
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    steps = np.array([0, 1, 64, 256, 65537, 1 << 48, 2 ** 63 - 1, 512], dtype=np.int64)
    native = frame_events.jump_polys(steps)
    monkeypatch.setattr(_backend, "_native_module", False)
    np.testing.assert_array_equal(native, frame_events.jump_polys(steps))


def test_native_gate_columns_match_fallback():
    from sdim import _backend
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(2026)
    lengths = rng.integers(0, 4, size=(64, 4))
    lengths[:8] = [[0, 0, 0, 0], [8, 0, 0, 0], [0, 0, 0, 8], [2, 2, 2, 2], [0, 9, 0, 0], [3, 0, 3, 3],
                   [1, 1, 1, 6], [0x7FFF, 0, 0, 0]]
    off = np.zeros(lengths.size + 1, dtype=np.int64)
    np.cumsum(lengths.reshape(-1), out=off[1:])
    comp_cols = rng.integers(-2 ** 31, 2 ** 31, size=int(off[-1]), dtype=np.int32)
    for inline in (True, False):
        for g in (0, 1, lengths.shape[0]):
            want = np.zeros((g, 8), dtype=np.int64)
            want[:, :3] = rng.integers(-2 ** 62, 2 ** 62, size=(g, 3))
            got = want.copy()
            frame_events._gate_columns(off[:4 * g + 1], comp_cols, inline, want, want.view(np.int32))
            native.frame_events_gate_columns(off[:4 * g + 1], comp_cols, inline, got)
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("p", [0.001, 0.05, 0.5])
@pytest.mark.parametrize("kwargs", [dict(shots=1000), dict(shots=777, dtype="auto"), dict(shots=513, bit_packed=True),
                                    dict(shots=1, dtype="auto"), dict(shots=4099, dtype=np.int32)])
@pytest.mark.parametrize("write", ["by rows", "bit-sliced"])
def test_values_equal_frame_kernels(p, kwargs, write, either_stream, monkeypatch):
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_DIRECT_TOGGLES", 0 if write == "by rows" else 1e30)
    built = _spy(monkeypatch)
    _check(_memory(4, 5, p), monkeypatch, **kwargs)
    assert built and built[-1] is not None


def test_repeated_small_calls_amortize_event_analysis(monkeypatch):
    from sdim import _backend, frame_chain
    if _backend._native() is None:
        pytest.skip("needs sdim._native")
    monkeypatch.setattr(frame_chain, "ENABLED", True)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 128)
    circuit = _memory(3, 5, 0.01)
    built = _spy(monkeypatch)
    program = Program(circuit)
    for i in range(5):
        packed = i % 2 == 1
        want = _sample(circuit, False, 30 + i, monkeypatch, shots=65, dtype="auto", bit_packed=packed)
        monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
        random.seed(30 + i)
        np.random.seed(30 + i)
        got = program.sample_detectors(65, dtype="auto", bit_packed=packed)
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a, b)
    assert built[0] is None and built[-1] is not None
    assert built[-2][0].model is built[-1][0].model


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


@pytest.mark.usefixtures("previous_stream")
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


def test_analysis_runs_again_with_more_room(monkeypatch):
    """Noise whose effects reach more columns than the analysis first makes room for: it runs again
    (twice here) with more, and the values are those of the frame kernels."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_ANALYZE_ROOM", 1)
    calls = []
    original = frame_events._analyze

    def spy(*args):
        calls.append(original(*args))
        return calls[-1]

    monkeypatch.setattr(frame_events, "_analyze", spy)
    built = _spy(monkeypatch)
    circuit = _memory(2, 3, 0.2)
    for _ in range(60):
        circuit.add_gate("DETECTOR", expr="rec[-1] + rec[-3]")
    _check(circuit, monkeypatch, shots=1000, dtype="auto")
    _check(circuit, monkeypatch, shots=333, bit_packed=True)
    assert built and all(b is not None for b in built)
    assert calls.count(-2) >= 2 and calls[-1] > 0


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


@pytest.mark.usefixtures("previous_stream")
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


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
def test_native_runner_isas(monkeypatch):
    """Each instruction set's generator and logarithm batches (scalar, AVX2, AVX-512) give the kernel's bytes."""
    from sdim import _backend
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    original = frame_events._Layout.native
    built = []

    def native(self):
        fresh = self._native is None
        runner = original(self)
        if fresh and runner is not None:
            built.append(_backend.native_isa())
        return runner

    isas = _backend.native_supported_isas()
    cases = [dict(shots=n, dtype=np.uint8) for n in (1, 65, 5003)] + [dict(shots=n, bit_packed=True) for n in (63, 4111)]
    for isa in isas:
        monkeypatch.setattr(_backend, "_default_isa", isa)
        for p in (0.002, 0.3):
            circuit = _memory(3, 9, p, seed=11)
            for kwargs in cases:
                results = []
                for runner in (lambda self: None, native):
                    monkeypatch.setattr(frame_events._Layout, "native", runner)
                    random.seed(8)
                    np.random.seed(8)
                    results.append(Program(circuit).sample_detectors(**kwargs))
                _same(*results)
    assert sorted(set(built)) == sorted(isas)


@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
@pytest.mark.parametrize("packed", [False, True])
def test_chain_runner_switches_backend_on_warm_program(packed, monkeypatch):
    """Exercise each native ISA and the Numba chain kernel on the same cached model."""
    monkeypatch.setattr(frame_chain, "ENABLED", True)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    module = _backend._native()
    original = module.ChainRunner
    kernel = frame_chain.event_run
    calls = []

    class TracedRunner:
        def __init__(self, *args):
            self.runner = original(*args)
            self.isa = args[-1]

        def run(self, *args):
            calls.append(self.isa)
            return self.runner.run(*args)

    def traced_kernel(*args):
        calls.append("numba")
        return kernel(*args)

    monkeypatch.setattr(module, "ChainRunner", TracedRunner)
    monkeypatch.setattr(frame_chain, "event_run", traced_kernel)
    program = Program(_memory(3, 9, 0.002, seed=11))

    def sample():
        calls.clear()
        random.seed(8)
        np.random.seed(8)
        return program.sample_detectors(5003, bit_packed=packed, dtype="auto")

    expected = sample()
    for isa in _backend.native_supported_isas():
        monkeypatch.setattr(_backend, "_default_isa", isa)
        _same(expected, sample())
        assert set(calls) == {isa}
    with _backend._without_native():
        _same(expected, sample())
        assert set(calls) == {"numba"}
    _same(expected, sample())
    assert set(calls) == {_backend.native_isa()}


@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
def test_fallback_rebuilds_a_native_parameter_snapshot(monkeypatch):
    monkeypatch.setattr(frame_chain, "ENABLED", True)
    c = Circuit(2, 2)
    c.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
    c.add_gates("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    program = Program(c)
    program.sample_detectors(4097)
    random.seed(5)
    np.random.seed(5)
    expected = program.sample_detectors(4097)
    assert program._frame_cache.store_params
    with _backend._without_native():
        random.seed(5)
        np.random.seed(5)
        _same(expected, program.sample_detectors(4097))


@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
def test_chain_runner_rejects_invalid_spans_before_writing(monkeypatch):
    monkeypatch.setattr(frame_chain, "ENABLED", True)
    source = _event_source(_memory(3, 5, 0.01), 4096, monkeypatch)
    det = np.full((4, source.model.n_det), 17, dtype=np.uint8)
    obs = np.full((4, source.model.n_obs), 17, dtype=np.uint8)
    for first, last, shots in ((1, 4, 4), (0, 5, 4), (0, 5, 5)):
        with pytest.raises(ValueError):
            source._runner.run(first, last, shots, 7, det, obs, False)
        assert (det == 17).all() and (obs == 17).all()


# --------------------------------------------------------------------------
# q > 2 (EventRunnerQ)

def _native_runner_q():
    from sdim._backend import _native
    module = _native()
    return module is not None and hasattr(module, "EventRunnerQ")


@pytest.mark.skipif(not _native_runner_q(), reason="needs the C++ extension")
@pytest.mark.parametrize("chain", [False, True])
def test_qudit_iterator_keeps_runner_across_backend_contexts(chain, monkeypatch):
    monkeypatch.setattr(frame_chain, "ENABLED", chain)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    built = _spy(monkeypatch)
    circuit = _memory_q(3, 3, 4, seed=1)
    expected = _sample(circuit, False, 7, monkeypatch, shots=4200, dtype="auto")
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    random.seed(7)
    np.random.seed(7)
    it = Program(circuit).iter_detectors(4200, chunk_size=4096, dtype="auto")
    first = next(it)
    assert built[-1] is not None
    with _backend._without_native():
        tail = next(it)
    _same(expected, tuple(np.concatenate(parts) for parts in zip(first, tail, strict=True)))


def _memory_q(q, rounds, n, seed):
    """
    A repetition-code memory at q > 2 with noise of random forms (prob_dist up to q = 7), Clifford
    and MUL pairs that cancel with noise between their halves, and an M_X then RESET on an extra
    qudit, whose fills reach no detector.
    """
    w = 2 * n
    c = Circuit(w, q)
    data = list(range(n))
    rng = random.Random(seed)
    for r in range(rounds):
        for a in range(n - 1):
            x, y = rng.sample(range(w - 1), 2)
            first, second, targets = rng.choice([("H", "H_INV", (x,)), ("P", "P_INV", (x,)),
                                                 ("CZ", "CZ_INV", (x, y)), ("SWAP", "SWAP", (x, y)),
                                                 ("CNOT", "CNOT_INV", (x, y)), ("X", "Z", (x,))])
            c.add_gate(first, *targets)
            if q <= 7:
                _noise(c, q, w - 1, rng)
            else:
                rng.choice([lambda: c.add_gate("N1", x, noise_channel="d", prob=0.2),
                            lambda: c.add_gate("N2", x, y, pauli_probs={"X*,Z*": 0.05, "I,X*Z*": 0.1}),
                            lambda: c.add_gate("N1", x, pauli_probs={"X*": 0.05, "Z*": 0.1, "X*Z*": 0.02}),
                            lambda: c.add_gate("N1", y, pauli_probs={"Z*": 1.0})])()
            c.add_gate(second, *targets)
            c.add_gate("MUL", x, a=2)
            c.add_gate("N2", x, y, prob=0.05)
            c.add_gate("MUL", x, a=pow(2, -1, q))
            c.add_gate("N1", data, noise_channel="dfp"[r % 3], prob=0.02)
            c.add_gate("CNOT", a, n + a)
            c.add_gate("CNOT_INV", a + 1, n + a)
            c.add_gate("N2", a, n + a, prob=0.02)
        c.add_gate("M_X", w - 1)
        c.add_gate("N2", w - 1, 0, prob=0.3)
        c.add_gate("RESET", w - 1)
        c.add_gate("M", list(range(n, 2 * n - 1)))
        c.add_gate("RESET", list(range(n, 2 * n - 1)))
        for a in range(n - 1):
            if r:
                c.add_gate("DETECTOR", expr=f"rec[-{n - 1 - a}] - rec[-{2 * n - 1 - a}]")
            else:
                c.add_gate("DETECTOR", expr=f"2*rec[-{n - 1 - a}] + 1")
    c.add_gate("M", data)
    c.add_gate("DETECTOR", expr="rec[-1] - 3*rec[-2] + rec[-2] + 2")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-1]")
    return c


def _same(expected, got):
    assert len(expected) == len(got)
    for a, b in zip(expected, got):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", [3, 5, 7, 65537, 2147483629])
def test_qudit_values_equal_frame_kernels(q, either_stream, monkeypatch):
    """At q > 2 the C++ runner gives the frame kernels' bytes (and without it they run)."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    built = _spy(monkeypatch)
    circuit = _memory_q(q, 3, 4, seed=q % 11)
    for kwargs in [dict(shots=n, dtype=dt) for n in (0, 1, 63, 64, 65, 2100) for dt in (np.int64, "auto")]:
        _check(circuit, monkeypatch, seed=5, **kwargs)
    _check(circuit, monkeypatch, seed=6, method="iter_detectors", shots=3000, chunk_size=700, dtype="auto")
    routed = [b is not None for b in built]
    # The two shots=0 calls never reach the runner (nothing to sample).
    assert routed[:2] == [False] * 2 and routed[2:] and all(r == _native_runner_q() for r in routed[2:])


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(not _native_runner_q(), reason="needs the C++ extension")
@pytest.mark.parametrize("dense", [True, False])
def test_qudit_runner_isas_and_schedules(dense, monkeypatch):
    """The fill windows of every instruction set, with the gates scanned or scheduled, and cached calls."""
    from sdim import _backend
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    original = frame_events.EventModelQ.runner

    def runner(self, *args):
        r = original(self, *args)
        r.dense = dense
        return r

    monkeypatch.setattr(frame_events.EventModelQ, "runner", runner)
    circuit = _memory_q(3, 4, 5, seed=1)
    for isa in _backend.native_supported_isas():
        monkeypatch.setattr(_backend, "_default_isa", isa)
        results = []
        for events in (False, True):
            monkeypatch.setattr(program_module, "_EVENT_FRAME", events)
            random.seed(2)
            np.random.seed(2)
            program = Program(circuit)
            results.append([program.sample_detectors(n, dtype="auto") for n in (900, 4100, 1)])
        for a, b in zip(*results):
            _same(a, b)


@pytest.mark.skipif(not (_native_runner() and _native_runner_q()), reason="needs the C++ extension")
@pytest.mark.parametrize("q", [2, 3])
def test_unsupported_sdim_native_isa_raises_on_the_event_path(q, monkeypatch):
    """
    An SDIM_NATIVE_ISA that the CPU does not support raises ValueError here as from every other
    native kernel.  At q > 2 the runner's ValueError for noise it cannot read fell back to the frame
    kernels, and that hid the error.
    """
    from sdim import _backend
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "sse9")
    monkeypatch.setattr(_backend, "_default_isa", None)
    circuit = _memory(3, 5, 0.01) if q == 2 else _memory_q(q, 3, 4, seed=1)
    with pytest.raises(ValueError, match="SDIM_NATIVE_ISA='sse9' is not supported"):
        Program(circuit).sample_detectors(500)


@pytest.mark.parametrize("seed", range(3))
def test_qudit_random_circuits_fall_back(seed, monkeypatch):
    """Random circuits at q = 3, whose fills reach their detectors: the frame kernels, the same values."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    built = _spy(monkeypatch)
    _check(_random_circuit(3, 6, seed), monkeypatch, seed=seed, shots=1000)
    assert built == [None]


# --------------------------------------------------------------------------
# The native runners' checks of arguments that sdim itself always passes in range

def _event_source(circuit, shots, monkeypatch):
    """The shot source (EventFrameShots or EventFrameShotsQ) of a sample_detectors call."""
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", True)
    built = _spy(monkeypatch)
    random.seed(1)
    np.random.seed(1)
    Program(circuit).sample_detectors(shots)
    assert built[-1] is not None
    return built[-1][0]


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(not (_native_runner() and _native_runner_q()), reason="needs the C++ extension")
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("below", [1, 1 << 40])
def test_native_runners_refuse_a_next_hit_before_the_first_shot(q, below, monkeypatch):
    """A geometric gate's next hit before `first` (a stale stream) is refused, not taken as row h - first < 0."""
    circuit = _memory(3, 5, 0.01) if q == 2 else _memory_q(3, 3, 5, seed=1)
    source = _event_source(circuit, 3 * 4096, monkeypatch)
    stream, model = source.stream, source.model
    block, shots = stream.block, 3 * stream.block
    modes = np.asarray(stream.modes[:source.num_gates])
    assert (modes == 2).any()
    first = 2 * block
    det = np.zeros((shots - first, model.n_det), dtype=np.uint8)
    obs = np.zeros((shots - first, model.n_obs), dtype=np.uint8)
    next_hit = np.where(modes == 2, first - below, shots).astype(np.int64)
    with pytest.raises(ValueError, match="next hit is before"):
        if q == 2:
            source._layout.native().run(first, shots, shots, stream.rng.copy(), next_hit, model.polys(block),
                                        det, obs, False)
        else:
            source.runner.run(first, shots, shots, stream.rng.copy(), next_hit, det, obs)
    assert not det.any() and not obs.any()


def _q2_runner(source, gate, **changes):
    """sdim._native.EventRunner on the arrays of the source's layout, with `gate` and `changes`."""
    from sdim import _backend
    from sdim import _geometric as geo
    from sdim.dem_fast import _INV_C, _LN2, _LN_C
    layout, model, block = source._layout, source.model, source.stream.block
    names = ("cdf_offset", "cdf_data", "cdf_len", "table_offset", "table_size", "table_cdf", "table_exponents")
    arrays = dict(zip(names, layout._stream_arrays))
    arrays.update(changes)
    return _backend._native().EventRunner(
        gate, np.ascontiguousarray(model.comp_cols, dtype=np.int32), np.ascontiguousarray(layout.every, dtype=np.int64),
        np.ascontiguousarray(arrays["cdf_offset"], dtype=np.int64),
        np.ascontiguousarray(arrays["cdf_data"], dtype=np.float64), int(arrays["cdf_len"]),
        np.ascontiguousarray(arrays["table_offset"], dtype=np.int64),
        np.ascontiguousarray(arrays["table_size"], dtype=np.int64),
        np.ascontiguousarray(arrays["table_cdf"], dtype=np.float64),
        np.ascontiguousarray(np.asarray(arrays["table_exponents"], dtype=np.int64).reshape(-1, 4)),
        model.polys(block), model.consts, model.n_det, model.n_obs, block,
        np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
        np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2), float(geo._LN2_LO),
        "scalar")


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
def test_native_runner_checks_every_end_of_a_column_list(monkeypatch):
    """Gate 0 made an always-firing X flip with its own column list: ends that fall, or a start that wraps
    the list's end around 2**64, are refused; a list that ends at the end of the column list is taken."""
    source = _event_source(_memory(3, 5, 0.01), 4096, monkeypatch)
    n_list = int(np.asarray(source.model.comp_cols).shape[0])
    gate = source._layout.gate.copy()
    gate[0, 2] = 1 | (1 << 8) | ((int(gate[0, 2]) >> 16) << 16)
    eights = 8 | (8 << 16) | (8 << 32) | (8 << 48)
    for ends, start in ((0xFFFF, 0), (eights, -8)):
        gate[0, 3], gate[0, 4] = ends, start
        with pytest.raises(ValueError):
            _q2_runner(source, gate)
    gate[0, 3], gate[0, 4] = eights, n_list - 8
    _q2_runner(source, gate)


@pytest.mark.usefixtures("previous_stream")
@pytest.mark.skipif(not _native_runner(), reason="needs the C++ extension")
@pytest.mark.parametrize("which", ["table", "distribution"])
def test_native_runner_range_checks_do_not_overflow(which, monkeypatch):
    """A table or distribution offset near 2**63, whose end overflows int64, is refused."""
    source = _event_source(_memory(3, 5, 0.01), 4096, monkeypatch)
    gate = source._layout.gate.copy()
    g = gate.shape[0]
    gate[:, 2] &= ~0xFF00                                   # no gate fires but gate 0
    runs = (int(gate[0, 2]) >> 16) << 16
    arrays = dict(cdf_offset=np.zeros(g, dtype=np.int64), cdf_data=np.linspace(0.5, 1.0, 16), cdf_len=16,
                  table_offset=np.full(g, -1, dtype=np.int64), table_size=np.zeros(g, dtype=np.int64),
                  table_cdf=np.array([1.0]), table_exponents=np.array([[1, 0, 0, 0]]))
    if which == "table":
        gate[0, 2] = 5 | (1 << 8) | runs                    # a Pauli table, always
        arrays["table_offset"][0], arrays["table_size"][0] = 2 ** 63 - 1, 1
    else:
        gate[0, 2] = 0 | (3 << 8) | runs                    # a depolarizing gate, per shot
        arrays["cdf_offset"][0] = 2 ** 63 - 9
    with pytest.raises(ValueError):
        _q2_runner(source, gate, **arrays)
    if which == "table":
        arrays["table_offset"][0] = 0
    else:
        arrays["cdf_offset"][0] = 0
    _q2_runner(source, gate, **arrays)
