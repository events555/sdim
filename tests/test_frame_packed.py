"""
Tests for the packed frame kernels of sdim.frame_packed and the bit_packed output of the array
samplers.

At dimensions 2 and 3 the array samplers run the frame simulator on words of 64 shots.  The
oracle is the int64 kernel, which the module flag sdim.program._PACKED_FRAME turns back on: under
the same seeds both must return the same values, dtypes and shapes, for every gate and noise form,
chunk size, dtype and number of shots, including shots that do not fill a word and circuits wide
enough that a block holds 64 shots.  bit_packed=True must equal numpy.packbits of the unpacked
values, on the packed kernels and on the fallbacks (non-linear detectors, the tableau path), and is
refused at every other dimension.  The other dimensions keep the int64 kernel, and so do circuits
whose noise is dense enough that packing does not pay.  The noise events of the packed kernel stay
in buffers of a fixed size, whatever the noise.
"""

import random

import numba
import numpy as np
import pytest
from sympy import isprime

import sdim.frame_packed as frame_packed
from sdim import _backend
import sdim.program as program_module
from sdim.circuit import Circuit
from sdim.program import Program, _rng_fill_below
from sdim.tableau.tableau_composite import WeylTableau
from sdim.tableau.tableau_prime import ExtendedTableau

ONE_QUDIT = ["X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV", "M", "M_X", "RESET"]
TWO_QUDIT = ["CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP"]
# Selects 64-shot blocks even when only X rows are live, without a multi-gigabyte tableau.
WIDE_FRAME = 1025


def _noise(c, q, n, rng):
    """One noise gate of a random form: every kind and mode of the frame kernel."""
    a, b = rng.sample(range(n), 2)
    form = rng.randrange(9)
    if form < 3:
        c.add_gate("N1", a, noise_channel="dfp"[form], prob=rng.choice((0.2, 0.0, 0.03)))
    elif form == 3:
        c.add_gate("N2", a, b, prob=0.2)
    elif form == 4:
        weights = np.array([rng.random() for _ in range(q ** 4)])
        weights[0] = 3 * weights.sum()
        c.add_gate("N2", a, b, prob_dist=list(weights / weights.sum()))
    elif form == 5:
        c.add_gate("N1", a, pauli_probs={"X": 0.1, "XZ": 0.05, "Z": 0.02})
    elif form == 6:
        c.add_gate("N2", a, b, pauli_probs={"Z,Z": 0.1, "X,I": 0.05, "I,XZ": 0.1})
    elif form == 7:
        c.add_gate("N1", a, pauli_probs={"X*": 0.05, "Z*": 0.1, "X*Z*": 0.02})
    else:
        c.add_gate("N1", a, pauli_probs={"Z*": 1.0})


def _random_circuit(q, n, seed, length=80, width=None):
    """
    A random circuit with every Clifford gate, MUL, every noise form, M, M_X, RESET, detectors and
    observables on qudits 0 .. n - 1 of a circuit of `width` qudits (n by default).
    """
    rng = random.Random(seed)
    c = Circuit(width or n, q)
    measured = 0
    for _ in range(length):
        r = rng.random()
        if r < 0.45:
            gate = rng.choice(ONE_QUDIT)
            c.add_gate(gate, rng.randrange(n))
            measured += gate in ("M", "M_X")
        elif r < 0.65:
            gate, (a, b) = rng.choice(TWO_QUDIT), rng.sample(range(n), 2)
            c.add_gate(gate, a, b)
        elif r < 0.7:
            c.add_gate("MUL", rng.randrange(n), a=rng.randrange(1, q))
        elif r < 0.9:
            _noise(c, q, n, rng)
        elif measured:
            k = rng.randrange(1, measured + 1)
            c.add_gate("DETECTOR", expr=f"rec[-{k}] + {rng.randrange(q)}*rec[0] + {rng.randrange(q)}")
            c.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] - rec[-{k}]")
    c.add_gate("M", list(range(n)))
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="2*rec[-1]")
    return c


def _sample(make_program, method, seed, packed, monkeypatch, **kwargs):
    monkeypatch.setattr(program_module, "_PACKED_FRAME", packed)
    # Every circuit runs on the packed kernel, however dense its noise (see test_routing_by_noise_density).
    monkeypatch.setattr(frame_packed, "_EVENTS_PER_OP", {2: float("inf"), 3: float("inf")})
    random.seed(seed)
    np.random.seed(seed)
    result = getattr(make_program(), method)(**kwargs)
    if method.startswith("iter_"):
        chunks = list(result)
        if method == "iter_measurements":
            return (np.concatenate(chunks) if chunks else None,)
        return tuple(np.concatenate(parts) for parts in zip(*chunks)) if chunks else (None,)
    return result if isinstance(result, tuple) else (result,)


def _assert_same(expected, got):
    assert len(expected) == len(got)
    for a, b in zip(expected, got):
        if a is None:
            assert b is None
            continue
        assert a.dtype == b.dtype and a.shape == b.shape and b.flags.c_contiguous
        np.testing.assert_array_equal(a, b)


def _check(make_program, monkeypatch, seed, method="sample_detectors", **kwargs):
    expected = _sample(make_program, method, seed, False, monkeypatch, **kwargs)
    got = _sample(make_program, method, seed, True, monkeypatch, **kwargs)
    _assert_same(expected, got)
    return expected


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("method", ["sample_detectors", "sample_measurements"])
def test_values_equal_int64_kernel(q, seed, method, monkeypatch):
    """Every gate and noise form, at shots that fill no word, part of one, several and many."""
    circuit = _random_circuit(q, 6, seed)
    for shots in (0, 1, 63, 64, 65, 130, 3000):
        _check(lambda: Program(circuit), monkeypatch, seed, method, shots=shots, dtype="auto")


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("dtype", [np.int64, np.int8, np.uint16, "auto"])
@pytest.mark.parametrize("chunk_size", [None, 1, 100, 4096])
def test_dtypes_and_chunks(q, dtype, chunk_size, monkeypatch):
    circuit = _random_circuit(q, 5, 11)
    for method in ("sample_detectors", "sample_measurements"):
        _check(lambda: Program(circuit), monkeypatch, 3, method, shots=777, chunk_size=chunk_size, dtype=dtype)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("method", ["iter_detectors", "iter_measurements"])
def test_iterators(q, method, monkeypatch):
    circuit = _random_circuit(q, 5, 12)
    for shots, chunk_size in ((1000, 64), (1000, 333), (65, 1), (0, 10)):
        _check(lambda: Program(circuit), monkeypatch, 4, method, shots=shots, chunk_size=chunk_size)


@pytest.mark.parametrize("q", [2, 3])
def test_wide_circuit(q, monkeypatch):
    """Enough qudits that a block of the frame simulator holds 64 shots and a piece several blocks."""
    circuit = _random_circuit(q, 40, 5, length=400, width=WIDE_FRAME)
    assert program_module._frame_block_size(circuit.num_qudits, False) == 64
    for shots, chunk_size in ((200, None), (1000, 130)):
        _check(lambda: Program(circuit), monkeypatch, 6, shots=shots, chunk_size=chunk_size, dtype="auto")


@pytest.mark.parametrize("q", [2, 3])
def test_zero_detectors_and_observables(q, monkeypatch):
    c = Circuit(2, q)
    c.add_gate("H", 0)
    c.add_gate("N1", 1, prob=0.3)
    c.add_gate("M", [0, 1])
    for shots in (0, 65):
        detectors, observables = _check(lambda: Program(c), monkeypatch, 1, shots=shots)
        assert detectors.shape == (shots, 0) and observables.shape == (shots, 0)
        packed = Program(c).sample_detectors(shots, bit_packed=True) if q == 2 else None
        if packed is not None:
            assert packed[0].shape == (shots, 0) and packed[0].dtype == np.uint8


def _packbits(values):
    return np.packbits(values.astype(np.uint8), axis=1, bitorder="little")


def _plus_tableau(n, q):
    t = ExtendedTableau(n, q) if isprime(q) else WeylTableau(n, q)
    t.hadamard(0)
    return t


@pytest.mark.parametrize("seed", range(3))
def test_bit_packed(seed, monkeypatch):
    """bit_packed=True is numpy.packbits(..., bitorder="little") of the values, row by row."""
    circuit = _random_circuit(2, 7, seed, length=150)
    nonlinear = _random_circuit(2, 4, seed)
    nonlinear.add_gate("DETECTOR", expr="rec[-1] * rec[-2]")
    makers = (lambda: Program(circuit), lambda: Program(nonlinear),
              lambda: Program(circuit, tableau=_plus_tableau(7, 2)))
    for make in makers:
        for method in ("sample_detectors", "sample_measurements"):
            for shots, chunk_size in ((0, None), (1, None), (63, None), (65, 64), (500, 100)):
                values = _sample(make, method, seed, True, monkeypatch, shots=shots, chunk_size=chunk_size)
                for packed in (True, False):
                    got = _sample(make, method, seed, packed, monkeypatch, shots=shots, chunk_size=chunk_size,
                                  bit_packed=True)
                    for a, b in zip(values, got):
                        assert b.dtype == np.uint8 and b.flags.c_contiguous
                        assert b.shape == (shots, (a.shape[1] + 7) // 8)
                        np.testing.assert_array_equal(b, _packbits(a))
        values = _sample(make, "iter_detectors", seed, True, monkeypatch, shots=300, chunk_size=70)
        got = _sample(make, "iter_detectors", seed, True, monkeypatch, shots=300, chunk_size=70, bit_packed=True)
        for a, b in zip(values, got):
            np.testing.assert_array_equal(b, _packbits(a))


@pytest.mark.parametrize("q", [3, 4, 5, 65537, 2147483629])
def test_bit_packed_refused_above_qubits(q):
    c = Circuit(1, q)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    program = Program(c)
    state = np.random.get_state()
    for method in ("sample_detectors", "iter_detectors", "sample_measurements", "iter_measurements"):
        with pytest.raises(ValueError, match=f"bit_packed=True needs qubits .*not dimension {q}"):
            getattr(program, method)(10, bit_packed=True)
    # Refused before the frame simulator is seeded.
    assert np.array_equal(np.random.get_state()[1], state[1])


@pytest.mark.parametrize("q", [5, 7, 2147483629])
def test_other_dimensions_keep_int64_kernel(q, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the packed kernels ran")

    monkeypatch.setattr(frame_packed, "PackedFrameShots", refuse)
    c = Circuit(2, q)
    c.add_gate("N1", 0, prob=0.5)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    detectors, _ = Program(c).sample_detectors(100)
    assert detectors.shape == (100, 1) and detectors.any()


@pytest.mark.parametrize("q", [2, 3])
def test_fill_planes_matches_fill_below(q):
    """Both word paths of _fill_planes, including a rejected output at q = 3 (state word 1 = 0)."""
    for state in ([1, 0, 2, 3], [5, 6, 7, 8], [0, 0, 0, 1]):
        for width in (1, 63, 64, 65, 200):
            a = np.array(state, dtype=np.uint64)
            b = a.copy()
            lo = np.zeros(4, dtype=np.uint64)
            hi = np.zeros(4, dtype=np.uint64)
            frame_packed._fill_planes(a, q, lo, hi, 0, width, np.empty(64, dtype=np.uint64))
            row = np.zeros(width, dtype=np.int64)
            _rng_fill_below(b, q, row, width)
            np.testing.assert_array_equal(a, b)
            lanes = np.arange(width)
            words, bits = lanes >> 6, (lanes & 63).astype(np.uint64)
            values = ((lo[words] >> bits) & np.uint64(1)).astype(np.int64)
            if q == 3:
                values += 2 * ((hi[words] >> bits) & np.uint64(1)).astype(np.int64)
            np.testing.assert_array_equal(values, row)
            past = np.uint64(width & 63)
            if past:
                assert lo[width >> 6] >> past == 0 and hi[width >> 6] >> past == 0


def _dense_circuit(q, p, gates=300, cliffords=0):
    """A noise gate of probability p after every few Cliffords on 4 qudits, then M and a detector."""
    c = Circuit(4, q)
    for i in range(gates):
        c.add_gate("N1", i % 4, prob=p)
        for _ in range(cliffords):
            c.add_gate("CNOT", i % 4, (i + 1) % 4)
    c.add_gate("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    return c


def _spy_packed(monkeypatch):
    """The PackedFrameShots the samplers build, by the class or by native_setup, in a list (with the
    q = 2 event sampler off, which would take the linear circuits here; see tests/test_frame_events.py)."""
    monkeypatch.setattr(program_module, "_EVENT_FRAME", False)
    built = []
    original = frame_packed.PackedFrameShots

    def spy(*args):
        built.append(original(*args))
        return built[-1]

    monkeypatch.setattr(frame_packed, "PackedFrameShots", spy)
    setup = frame_packed.native_setup

    def native_spy(*args):
        out = setup(*args)
        if out:
            built.append(out[0])
        return out

    monkeypatch.setattr(frame_packed, "native_setup", native_spy)
    return built


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("cap", [1, 40, 1000])
@pytest.mark.parametrize("sizing", ["by events", "by bytes only"])
def test_event_cap_keeps_values(q, cap, sizing, monkeypatch):
    """
    A tiny event cap: a block that reaches it runs in pieces of ops, and (with super-blocks sized
    without the events) later blocks of a super-block are undone and drawn again.  The values stay
    those of the int64 kernel.
    """
    monkeypatch.setattr(frame_packed, "_EVENT_CAP", cap)
    if sizing == "by bytes only":
        monkeypatch.setattr(frame_packed, "expected_events_per_shot", lambda stream: 0.0)
    built = _spy_packed(monkeypatch)
    wide = _random_circuit(q, 40, 5, length=400, width=WIDE_FRAME)
    _check(lambda: Program(wide), monkeypatch, 2, shots=1000, chunk_size=130, dtype="auto")
    assert built[-1].super_block > built[-1].alignment or sizing == "by events"
    for seed in range(3):
        circuit = _random_circuit(q, 6, seed)
        _check(lambda: Program(circuit), monkeypatch, seed, "sample_measurements", shots=3000)
    dense = _dense_circuit(q, 0.5, cliffords=1)
    _check(lambda: Program(dense), monkeypatch, 4, shots=5000)


@pytest.mark.parametrize("q", [2, 3])
def test_event_cap_rolls_back_later_blocks(q, monkeypatch):
    """
    Super-blocks of many blocks sized without the events, and a cap a first block stays under: a
    later block that reaches the cap is undone (generator and geometric skips) and drawn again.
    """
    monkeypatch.setattr(frame_packed, "_EVENT_CAP", 3000)
    monkeypatch.setattr(frame_packed, "expected_events_per_shot", lambda stream: 0.0)
    built = _spy_packed(monkeypatch)
    wide = _random_circuit(q, 40, 5, length=400, width=WIDE_FRAME)
    _check(lambda: Program(wide), monkeypatch, 2, shots=1000)
    assert built[-1].super_block >= 4 * built[-1].alignment


@pytest.mark.parametrize("q", [2, 3])
def test_event_buffers_do_not_depend_on_noise(q, monkeypatch):
    """The event buffers hold _EVENT_CAP + one block entries and the frame a fixed budget, at any p."""
    monkeypatch.setattr(frame_packed, "_EVENTS_PER_OP", {2: float("inf"), 3: float("inf")})
    built = _spy_packed(monkeypatch)
    sizes = []
    for p in (0.001, 0.5, 1.0):
        Program(_dense_circuit(q, p, gates=2000)).sample_detectors(20000)
        source = built[-1]
        block = source.alignment
        assert source.events.shape == source.order.shape == (frame_packed._EVENT_CAP + block,)
        frame = sum(a.nbytes for a in (source.xl, source.zl, source.xh, source.zh, source.fill_lo, source.fill_hi))
        assert frame <= 2 * frame_packed._SUPER_BLOCK_BYTES
        expected = frame_packed.expected_events_per_shot(source.stream)
        assert source.super_block == block or source.super_block * expected <= frame_packed._EVENT_CAP / 2
        # About 12 MB at most: two event buffers of 2 MB, and the frame and fills.
        assert (source.events.nbytes + source.order.nbytes + frame
                <= 16 * (frame_packed._EVENT_CAP + block) + 2 * frame_packed._SUPER_BLOCK_BYTES)
        sizes.append(source.events.nbytes)
    assert len(set(sizes)) == 1


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("cap", [None, 50, 64, 100])
@pytest.mark.parametrize("shots", [1, 7, 64, 65])
def test_event_buffers_fit_small_calls(q, cap, shots, monkeypatch):
    """
    A call whose noise gates cannot reach the cap gets event buffers of one entry per gate and shot,
    which noise that always fires fills exactly; caps just below, at and above that still give the
    int64 kernel's values.
    """
    if cap is not None:
        monkeypatch.setattr(frame_packed, "_EVENT_CAP", cap)
    monkeypatch.setattr(frame_packed, "_EVENTS_PER_OP", {2: float("inf"), 3: float("inf")})
    built = _spy_packed(monkeypatch)
    for p in (1.0, 0.5):
        circuit = _dense_circuit(q, p, gates=12, cliffords=1)
        _check(lambda: Program(circuit), monkeypatch, 4, shots=shots, dtype="auto")
        source = built[-1]
        full = frame_packed._EVENT_CAP + source.alignment
        assert source.events.shape == source.order.shape == (min(full, 12 * min(source.super_block, shots)),)


@pytest.mark.parametrize("q", [2, 3])
def test_routing_by_noise_density(q, monkeypatch):
    """Dense noise on few Cliffords runs on the int64 kernel; sparse noise on the packed one."""
    built = _spy_packed(monkeypatch)
    Program(_dense_circuit(q, 0.5)).sample_detectors(100)
    assert not built
    sparse = _dense_circuit(q, 0.001, cliffords=4)
    Program(sparse).sample_detectors(100)
    assert len(built) == 1
    random.seed(1)
    np.random.seed(1)
    dense = Program(_dense_circuit(q, 0.5)).sample_detectors(100)
    monkeypatch.setattr(program_module, "_PACKED_FRAME", False)
    random.seed(1)
    np.random.seed(1)
    np.testing.assert_array_equal(dense[0], Program(_dense_circuit(q, 0.5)).sample_detectors(100)[0])


@pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")
def test_native_packed_outputs_match_the_numba_kernels(monkeypatch):
    # PackedTargets.fill and write through sdim._native against the numba kernels, on random record
    # words: q = 2 and 3, every integer dtype, bit-packed rows, shot counts around words and many
    # columns, and outputs that are slices of a larger array.
    rng = np.random.default_rng(20260514)
    dtypes = [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64]
    runs = 0
    for case in range(60):
        q = (2, 3)[case % 2]
        count = int(rng.choice([1, 5, 63, 64, 65, 130, 257]))
        nw = (count + 63) >> 6
        num_records = int(rng.integers(1, 150))
        rec_lo = rng.integers(0, 2 ** 63, size=(num_records, nw + case % 3), dtype=np.uint64)
        rec_hi = (rng.integers(0, 2 ** 63, size=rec_lo.shape, dtype=np.uint64) & ~rec_lo if q == 3
                  else np.zeros((1, 1), dtype=np.uint64))
        num_columns = int(rng.integers(1, 140))
        sizes = rng.integers(0, 5, size=num_columns)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        rows = rng.integers(0, num_records, size=int(offsets[-1])).astype(np.int64)
        coefs = rng.integers(1, q, size=rows.shape[0]).astype(np.int64)
        consts = rng.integers(0, q, size=num_columns).astype(np.int64)
        linear = (offsets, rows, coefs, consts, np.arange(num_columns))
        bit_packed = q == 2 and case % 3 == 0
        dtype = np.uint8 if bit_packed else dtypes[case % len(dtypes)]
        width = (num_columns + 7) // 8 if bit_packed else num_columns
        flip = rng.integers(0, q, size=num_records).astype(np.int64)
        record_width = (num_records + 7) // 8 if bit_packed else num_records
        outputs = []
        for native in (True, False):
            with monkeypatch.context() as m:
                if not native:
                    m.setattr(_backend, "_native_module", False)
                else:
                    def unused(*args):
                        raise AssertionError("the native call fell back to the numba kernels")
                    for name in ("_packed_targets", "_spread", "_spread_bytes", "_pack_rows"):
                        m.setattr(frame_packed, name, unused)
                targets = frame_packed.PackedTargets(linear, num_columns, q)
                out = np.full((count + 3, width), 7, dtype=dtype)
                targets.fill(rec_lo, rec_hi, count, out[1:count + 1], bit_packed)
                records = np.full((count + 2, record_width), 5, dtype=dtype)
                frame_packed.write(rec_lo, rec_hi, q, flip, count, records[:count], bit_packed)
                outputs.append((out, records))
        (a, b), (c, d) = outputs
        assert a.dtype == c.dtype and np.array_equal(a, c), case
        assert b.dtype == d.dtype and np.array_equal(b, d), case
        runs += 1
    assert runs == 60


@pytest.mark.skipif(getattr(_backend._native(), "init_sampled_noise", None) is None, reason="needs sdim._native")
def test_native_noise_seeding_matches_the_numba_kernel():
    # sdim._native's init_sampled_noise against program._init_sampled_noise: the generator state and
    # the first hit of every geometric gate, with the other gates' entries left as they were.  Tiny p
    # with 2**62 shots puts the quotient within the margin of an integer, so the exact skip runs.
    native = _backend._native()
    constants = frame_packed._draw_constants()
    rng = np.random.default_rng(20261214)
    for case in range(240):
        g = int(rng.choice([0, 1, 2, 7, 64, 300]))
        modes = rng.choice(np.array([0, 1, 2, 3], dtype=np.int64), size=g, p=[0.1, 0.1, 0.7, 0.1])
        p = 10.0 ** rng.uniform(-18, -0.001, size=g)
        if case % 4 == 1:
            p = np.full(g, 0.5)
        log_q = np.log1p(-p)
        shots = int(rng.choice([1, 2, 63, 64, 1000, 2 ** 40, 2 ** 62]))
        seed = rng.integers(0, 2 ** 64, dtype=np.uint64)
        filler = rng.integers(-5, 5, size=g).astype(np.int64)
        state = [np.full(4, 3, dtype=np.uint64) for _ in range(2)]
        hits = [filler.copy(), filler.copy()]
        assert native.init_sampled_noise(state[0], int(seed), modes, log_q, shots, hits[0], constants) is True
        program_module._init_sampled_noise(state[1], seed, modes, log_q, shots, hits[1])
        assert np.array_equal(state[0], state[1]), case
        assert np.array_equal(hits[0], hits[1]), case
    # Anything else is left to the kernel, with nothing changed: a geometric gate whose log_q is not
    # finite and negative, arrays of other dtypes or lengths, and outputs that share memory.
    modes = np.array([2, 2], dtype=np.int64)
    for bad in (0.0, -0.0, 1.0, np.inf, -np.inf, np.nan):
        state, hits = np.zeros(4, dtype=np.uint64), np.full(2, 9, dtype=np.int64)
        log_q = np.array([-0.1, bad])
        assert native.init_sampled_noise(state, 5, modes, log_q, 10, hits, constants) is None
        assert not state.any() and (hits == 9).all()
    log_q = np.array([-0.1, -0.2])
    both = np.zeros(6, dtype=np.int64)
    shared = modes.copy()
    for args in ((np.zeros(4, dtype=np.int64), modes, log_q, np.zeros(2, dtype=np.int64)),
                 (np.zeros(3, dtype=np.uint64), modes, log_q, np.zeros(2, dtype=np.int64)),
                 (np.zeros(4, dtype=np.uint64), modes.astype(np.int32), log_q, np.zeros(2, dtype=np.int64)),
                 (np.zeros(4, dtype=np.uint64), modes, log_q, np.zeros(3, dtype=np.int64)),
                 (both.view(np.uint64)[:4], modes, log_q, both[3:5]),
                 (both.view(np.uint64)[2:], modes, log_q, both[1:3]),
                 (np.zeros(4, dtype=np.uint64), shared, log_q, shared)):
        before = [a.copy() for a in args]
        assert native.init_sampled_noise(args[0], 5, args[1], args[2], 10, args[3], constants) is None
        assert all(np.array_equal(a, b) for a, b in zip(args, before))
    # An integer outside int64 raises the OverflowError of the kernel's compiled int64 argument, with
    # nothing changed, rather than nanobind's TypeError; other shot counts that are not an int64 are
    # declined.
    for shots in (2 ** 63, 2 ** 64, -(2 ** 63) - 1, np.uint64(2 ** 63)):
        state, hits = np.zeros(4, dtype=np.uint64), np.full(2, 9, dtype=np.int64)
        with pytest.raises(OverflowError, match="^int too big to convert$"):
            native.init_sampled_noise(state, 5, modes, log_q, shots, hits, constants)
        assert not state.any() and (hits == 9).all()
    for shots in (-1, 10.0, "10"):
        state, hits = np.zeros(4, dtype=np.uint64), np.full(2, 9, dtype=np.int64)
        assert native.init_sampled_noise(state, 5, modes, log_q, shots, hits, constants) is None
        assert not state.any() and (hits == 9).all()
    state, hits = np.zeros(4, dtype=np.uint64), np.full(2, 9, dtype=np.int64)
    assert native.init_sampled_noise(state, 5, modes, log_q, np.int64(10), hits, constants) is True


@pytest.mark.skipif(getattr(_backend._native(), "init_sampled_noise", None) is None, reason="needs sdim._native")
@pytest.mark.parametrize("shots", [2 ** 63, 2 ** 64, np.uint64(2 ** 63)])
def test_shot_counts_beyond_int64_raise_as_without_the_extension(shots, monkeypatch):
    # The four frame samplers raise the OverflowError of the compiled numba kernel that seeds the
    # noise, with the extension or without it, after the same draws.  The extension's error does not
    # depend on what ran before, so it is taken first; the kernels, which raise other errors for such
    # counts before their first compilation, are compiled before the fallback's.  With
    # NUMBA_DISABLE_JIT=1 the kernel's Python body words the error differently.
    circuit = Circuit(2, 2)
    circuit.add_gates("N1", [0, 1], prob=0.1, noise_channel="d")
    circuit.add_gates("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    runs = (lambda p, n: p.sample_detectors(n), lambda p, n: p.sample_measurements(n),
            lambda p, n: list(p.iter_detectors(n)), lambda p, n: list(p.iter_measurements(n)))

    def outcome(run):
        random.seed(3)
        np.random.seed(3)
        with pytest.raises(Exception) as info:
            run(Program(circuit), shots)
        return (type(info.value), str(info.value), random.getstate(),
                np.random.get_state()[1].tobytes(), np.random.get_state()[2])

    native = [outcome(run) for run in runs]
    with monkeypatch.context() as m:
        m.setattr(_backend, "_native_module", False)
        for run in runs:
            run(Program(circuit), 2)
        fallback = [outcome(run) for run in runs]
    if numba.config.DISABLE_JIT:
        native = [(o[0],) + o[2:] for o in native]
        fallback = [(o[0],) + o[2:] for o in fallback]
    assert native == fallback
    assert all(o[0] is OverflowError for o in native)
    assert numba.config.DISABLE_JIT or all(o[1] == "int too big to convert" for o in native)
