"""
Tests for the chain stream of sdim.frame_chain.

The oracle is a plain Python reading of the stream as the module docstring defines it: the block
words and generators, the walks of the groups, the vectors, rows and distribution draws of the
mechanisms, the fills, and the frame ops, with Python integers.  The kernels must give its records
exactly, at q = 2, 3 and 5, for every gate and noise form.  The split of one-qudit tables into
subgroup mechanisms must give the table's channel back, exactly in rational arithmetic before the
rates are rounded.
"""

import itertools
import random
from fractions import Fraction

import numpy as np
import pytest

import sdim.frame_chain as frame_chain
from sdim._geometric import log_unit
from sdim.circuit import Circuit
from sdim.program import Program, _NOISE_GEOMETRIC, _NOISE_PAULI_CLASS

from tests.test_frame_packed import _random_circuit

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
G = 0x9E3779B97F4A7C15


def _mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


class _Xoshiro:
    def __init__(self, state):
        self.s = list(state)

    def next(self):
        s0, s1, s2, s3 = self.s
        result = (_rotl((s1 * 5) & M64, 7) * 9) & M64
        t = (s1 << 17) & M64
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 45)
        self.s = [s0, s1, s2, s3]
        return result


def _words(seed, c):
    base = (seed + 4 * c * G) & M64
    return [_mix((base + (j + 1) * G) & M64) for j in range(4)]


def _generator(words, i):
    state = [_mix((w + i * G) & M64) for w in words]
    if not any(state):
        state[0] = 1
    return _Xoshiro(state)


def _below(g, n):
    if n == 1:
        return 0
    if n <= M32:
        threshold = (1 << 32) % n
        while True:
            m = (g.next() >> 32) * n
            if (m & M32) >= threshold:
                return m >> 32
    limit = ((1 << 63) - 1) // n * n
    while True:
        r = g.next() >> 1
        if r < limit:
            return r % n


def _fill(g, n, width):
    threshold = ((1 << 32) - n) % n
    row = []
    for _ in range(width):
        while True:
            m = (g.next() >> 32) * n
            if (m & M32) >= threshold:
                break
        row.append(m >> 32)
    return row


def _unit(g):
    return (g.next() >> 11) * 2.0 ** -53


def _vector(q, coords, low, aux):
    places = [j for j in range(4) if coords >> j & 1]
    out = [0, 0, 0, 0]
    n = q ** len(places) - 1
    if n + 1 > 1 << 62:
        while True:
            for j in places:
                out[j] = _below(aux, q)
            if any(out):
                return out
    if n == 1:
        v = 0
    elif q == 2 and low is not None and (low * n) % 2048 >= 2048 % n:
        v = (low * n) >> 11
    else:
        v = _below(aux, n)
    v += 1
    for j in places:
        out[j] = v % q
        v //= q
    return out


def _table_row(stream, kind, toff, tsize, aux):
    u = _unit(aux)
    cdf = stream.table_cdf
    row = next(i for i in range(toff, toff + tsize) if cdf[i] > u or i == toff + tsize - 1)
    out = [int(v) for v in stream.table_exponents[row]]
    if kind == _NOISE_PAULI_CLASS:
        out = [1 + _below(aux, stream.plan.dimension - 1) if v else 0 for v in out]
    return out


def _walk(stream, groups, words, width):
    """The events (gate, shot, exponents) of a block, every group's in turn."""
    q = stream.plan.dimension
    events = []
    for gi in range(groups.mode.shape[0]):
        lanes = [_generator(words, frame_chain.PER_GROUP * gi + i + 1) for i in range(4)]
        aux = _generator(words, frame_chain.PER_GROUP * gi + 5)
        members = groups.gate[groups.start[gi]:groups.start[gi + 1]].tolist()
        npos = len(members) * width
        typ, coords, kind = int(groups.typ[gi]), int(groups.coords[gi]), int(groups.kind[gi])

        def fire(low):
            if typ == frame_chain.SUBGROUP:
                return _vector(q, coords, low, aux)
            return _table_row(stream, kind, int(groups.toff[gi]), int(groups.tsize[gi]), aux)

        if groups.mode[gi] == _NOISE_GEOMETRIC:
            lk = float(groups.lq[gi])
            x, n = -1, 0
            while True:
                r = lanes[n % 4].next()
                n += 1
                u = ((1 << 54) - 2 * (r >> 11)) * 2.0 ** -54
                gap = int(np.floor(log_unit(u) / lk))
                if x + 1 + gap >= npos:
                    break
                x += 1 + gap
                events.append((members[x // width], x % width, fire(r & 2047)))
        elif typ == frame_chain.DISTRIBUTION:
            cdf = stream.cdf_data[int(groups.coff[gi]):int(groups.coff[gi]) + stream.cdf_len]
            for x in range(npos):
                u = _unit(aux)
                if u < cdf[0]:
                    continue
                idx = next(i for i in range(1, len(cdf)) if cdf[i] > u or i == len(cdf) - 1)
                digits = [idx // q ** 3, idx // q ** 2 % q, idx // q % q, idx % q]
                events.append((members[x // width], x % width, digits))
        else:
            for x in range(npos):
                events.append((members[x // width], x % width, fire(None)))
    return events


def _reference_records(stream, shots):
    """The records (num_records, shots) of the stream's plan, read from the module docstring."""
    plan = stream.plan
    q = plan.dimension
    groups = frame_chain.groups_of(stream)
    seed = int(stream.seed)
    records = np.zeros((plan.num_records, shots), dtype=np.int64)
    for c, col0 in enumerate(range(0, shots, stream.block)):
        width = min(stream.block, shots - col0)
        words = _words(seed, c)
        fill = _generator(words, 0)
        by_gate = {}
        for k, s, e in _walk(stream, groups, words, width):
            by_gate.setdefault(k, []).append((s, e))
        x = [[0] * width for _ in range(plan.n_qudits)]
        z = [[0] * width for _ in range(plan.n_qudits)]
        for i in range(plan.n_qudits):
            if plan.z_live0[i]:
                z[i] = _fill(fill, q, width)
        for i in range(plan.op.shape[0]):
            g, a, b, f = int(plan.op[i]), int(plan.qa[i]), int(plan.qb[i]), int(plan.zf[i])
            za, zb = f & 1, f & 2
            if g in (9, 10):
                sign = 1 if g == 9 else -1
                x[b] = [(u + sign * v) % q for u, v in zip(x[b], x[a])]
                if za:
                    z[a] = [(u - sign * v) % q for u, v in zip(z[a], z[b])]
            elif g in (17, 18):
                for s, e in by_gate.get(int(plan.pa[i]), ()):
                    x[a][s] = (x[a][s] + e[0]) % q
                    if za:
                        z[a][s] = (z[a][s] + e[1]) % q
                    if g == 18 or e[2] or e[3]:
                        x[b][s] = (x[b][s] + e[2]) % q
                        if zb:
                            z[b][s] = (z[b][s] + e[3]) % q
            elif g == 15:
                records[plan.pa[i], col0:col0 + width] = z[a]
                x[a] = _fill(fill, q, width)
            elif g in (14, 16):
                records[plan.pa[i], col0:col0 + width] = x[a]
                if g == 16:
                    x[a] = [0] * width
                if za:
                    z[a] = _fill(fill, q, width)
            elif g == 5:
                x[a], z[a] = [(-v) % q for v in z[a]], x[a]
            elif g == 6:
                x[a], z[a] = z[a], [(-v) % q for v in x[a]]
            elif g in (7, 8):
                if za:
                    sign = 1 if g == 7 else -1
                    z[a] = [(u + sign * v) % q for u, v in zip(z[a], x[a])]
            elif g in (11, 12):
                sign = 1 if g == 11 else -1
                if zb:
                    z[b] = [(u + sign * v) % q for u, v in zip(z[b], x[a])]
                if za:
                    z[a] = [(u + sign * v) % q for u, v in zip(z[a], x[b])]
            elif g == 13:
                x[a], x[b] = x[b], x[a]
                z[a], z[b] = z[b], z[a]
            elif g == 22:
                x[a] = [v * int(plan.pa[i]) % q for v in x[a]]
                if za:
                    z[a] = [v * int(plan.pb[i]) % q for v in z[a]]
    return records


def _stream(program, shots):
    frames, _ = program._frame_shots(shots)
    return frames.stream


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.setattr(frame_chain, "ENABLED", True)


@pytest.mark.parametrize("q", [2, 3])
def test_dense_noise_stream_does_not_depend_on_table_sharing(q, chain):
    dist = np.zeros(q ** 4)
    dist[0] = dist[q ** 3] = 0.5
    other = np.zeros_like(dist)
    other[q] = 1

    def draw(last):
        circuit = Circuit(3, q)
        circuit.add_gate("N2", 0, 1, prob_dist=dist)
        circuit.add_gate("N2", 1, 2, prob_dist=other)
        circuit.add_gate("N2", 1, 2, prob_dist=last)
        circuit.add_gate("M", [0, 1, 2])
        random.seed(7)
        np.random.seed(7)
        return Program(circuit).sample_measurements(513)

    shared = draw(dist)
    np.testing.assert_array_equal(draw(dist.tolist()), shared)
    np.testing.assert_array_equal(shared[:, 2], 1)


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("seed", range(4))
def test_frame_kernel_matches_the_reference(q, seed, chain):
    random.seed(seed)
    np.random.seed(seed)
    program = Program(_random_circuit(q, 5, seed, length=60))
    shots = 150
    stream = _stream(program, shots)
    stream.block = 64       # several blocks, the last one cut short
    expected = _reference_records(stream, shots)
    got = stream.run(shots)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("q", [2, 3])
def test_runs_over_ranges_draw_the_same(q, chain):
    random.seed(7)
    np.random.seed(7)
    program = Program(_random_circuit(q, 4, 7, length=50))
    stream = _stream(program, 300)
    stream.block = 64
    whole = stream.run(300)
    stream.position = 0
    parts = np.concatenate([stream.run(128), stream.run(256), stream.run(300)], axis=1)
    np.testing.assert_array_equal(whole, parts)


def _biased(q, rate):
    c = Circuit(3, q)
    for _ in range(4):
        c.add_gate("N1", [0, 1, 2], pauli_probs={"X*": rate / 22, "X*Z*": rate / 22, "Z*": 10 * rate / 11})
        c.add_gate("CNOT", 0, 1)
        c.add_gate("M", 1)
        c.add_gate("DETECTOR", expr="rec[-1]")
    return c


@pytest.mark.parametrize("q", [2, 3, 7])
def test_biased_tables_split_and_match_the_reference(q, chain):
    random.seed(3)
    np.random.seed(3)
    program = Program(_biased(q, 0.3))
    stream = _stream(program, 200)
    groups = frame_chain.groups_of(stream)
    assert (groups.typ == frame_chain.SUBGROUP).all()
    if q == 2:
        # The X and Y weights are equal, so no mechanism on {x1} alone.
        assert sorted(groups.coords.tolist()) == [2, 3]
    stream.block = 64
    np.testing.assert_array_equal(stream.run(200), _reference_records(stream, 200))


def _channel(q, mechanisms):
    """The distribution over (x, z) of independent subgroup mechanisms (mask, p), exactly."""
    dist = {(0, 0): Fraction(1)}
    for mask, p in mechanisms:
        p = Fraction(p)
        places = [j for j in range(2) if mask >> j & 1]
        support = [v for v in itertools.product(range(q), repeat=len(places)) if any(v)]
        new = {}
        for (a, b), w in dist.items():
            new[(a, b)] = new.get((a, b), 0) + w * (1 - p)
            for v in support:
                e = [0, 0]
                for j, value in zip(places, v):
                    e[j] = value
                key = ((a + e[0]) % q, (b + e[1]) % q)
                new[key] = new.get(key, 0) + w * p / len(support)
        dist = new
    return dist


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("weights", [(0.01, 0.002, 0.03), (0.001 / 22, 0.001 / 22, 0.01 / 11), (0.02, 0.01, 0.03),
                                     (0.0, 0.0, 0.2)])
def test_split_gives_the_channel(q, weights):
    px, pxz, pz = weights
    rows = [(1, 0, 0, 0), (1, 1, 0, 0), (0, 1, 0, 0)]
    split = frame_chain.split_one_qudit(q, rows, [px, pxz, pz])
    assert split is not None
    got = _channel(q, split)
    want = {}
    for (a, b) in itertools.product(range(q), repeat=2):
        if a and b:
            want[(a, b)] = Fraction(pxz) / (q - 1) ** 2
        elif a:
            want[(a, b)] = Fraction(px) / (q - 1)
        elif b:
            want[(a, b)] = Fraction(pz) / (q - 1)
    want[(0, 0)] = 1 - sum(want.values())
    for key in want:
        # Each rate is the exact one rounded once, so within a few units of 2**-53 of it.
        assert abs(got.get(key, 0) - want[key]) <= 8 * Fraction(1, 2 ** 53) * max(px, pxz, pz, 2 ** -60)


def test_split_refused_without_a_product():
    # Y alone at q = 2 is no product of independent subgroup mechanisms on X, Z and XZ.
    assert frame_chain.split_one_qudit(2, [(1, 1, 0, 0)], [0.1]) is None
    # Nor X and Z with no Y: independent X and Z mechanisms would make some Y.
    assert frame_chain.split_one_qudit(2, [(1, 0, 0, 0), (0, 1, 0, 0)], [0.1, 0.05]) is None
    # Nor is a channel on the second qudit.
    assert frame_chain.split_one_qudit(2, [(0, 0, 1, 0)], [0.1]) is None


@pytest.mark.parametrize("q", [2, 3, 2147483629])
def test_split_rows_match_key_bits_after_table_edits(q):
    from sdim.program import _event_probability_mode

    rows = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.int64)
    probs = np.array([0.02, 0.01, 0.001, 0.001])
    for rate in (0.01, 1e-300, 0.0):
        probs[1:] = [rate, rate / 20, rate / 20]
        split = frame_chain.split_one_qudit(q, rows[1:], probs[1:])
        expected = []
        for mask, p in split:
            mode, log_q = _event_probability_mode(p)
            bits = int(np.float64(log_q).view(np.int64))
            expected.append((mode, frame_chain.SUBGROUP, mask, 0, bits, -1, 0, -1))
        got = frame_chain._split_rows(q, _NOISE_PAULI_CLASS, 1, 3, rows, probs)
        np.testing.assert_array_equal(got, np.array(expected, dtype=np.int64).reshape(-1, 8))
    rows[1, 2] = 1
    assert frame_chain._split_rows(q, _NOISE_PAULI_CLASS, 1, 3, rows, probs) is None


def _detectors(circuit, seed, route, shots, packed, monkeypatch):
    import sdim.program as program_module
    from sdim import _backend, frame_events
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(program_module, "_EVENT_FRAME", route != "frame")
    monkeypatch.setattr(program_module, "_PACKED_FRAME", False)
    with monkeypatch.context() as m:
        if route == "numba":
            m.setattr(_backend, "_native_module", False)
        random.seed(seed)
        np.random.seed(seed)
        return Program(circuit).sample_detectors(shots, dtype="auto", bit_packed=packed)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shots", [1, 70, 300, 5000])
@pytest.mark.parametrize("packed", [False, True])
def test_event_samplers_match_the_frame_kernel(seed, shots, packed, chain, monkeypatch):
    from tests.test_frame_events import _memory
    circuit = _memory(4, 5, 0.05, seed=seed)
    expected = _detectors(circuit, seed, "frame", shots, packed, monkeypatch)
    for route in ("native", "numba"):
        got = _detectors(circuit, seed, route, shots, packed, monkeypatch)
        for a, b in zip(expected, got):
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("packed", [False, True])
def test_mixed_geometric_windows_keep_group_streams(packed, chain, monkeypatch):
    if not _native_isas():
        pytest.skip("needs the C++ extension")
    circuit = Circuit(6, 2)
    for qudit, rate in enumerate((0.01, 0.01, 0.02, 0.03, 0.04, 0.05)):
        circuit.add_gate("N1", qudit, noise_channel="f", prob=rate)
    circuit.add_gate("M", list(range(6)))
    # A two-window group, an invisible group, a wide mask, a detector/observable
    # pair, and an out-of-line record must keep their original generator indices.
    columns = {0: 0, 80: 0, 1: 1, 2: 3, 34: 3, 81: 3, 3: 4}
    columns.update({i: 5 for i in (4, 68, 132, 196, 260)})
    for i in range(261):
        circuit.add_gate("DETECTOR", expr=f"rec[{columns[i]}]" if i in columns else "rec[0] + rec[0]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[4]")
    expected = _detectors(circuit, 17, "frame", 4103, packed, monkeypatch)
    got = _detectors(circuit, 17, "native", 4103, packed, monkeypatch)
    for a, b in zip(expected, got):
        np.testing.assert_array_equal(a, b)


def _fourier(q, px, pz, pxz):
    """F(x), F(z), F(xz) of the one-qudit class channel, exactly: at q = 2 summed over the four Paulis
    with signs (-1)**(u . P), at q > 2 from the class formula F(U) = sum_S p_S (-1/(q - 1))**|S and U|."""
    px, pz, pxz = Fraction(px), Fraction(pz), Fraction(pxz)
    if q == 2:
        weights = {(0, 0): 1 - px - pz - pxz, (1, 0): px, (0, 1): pz, (1, 1): pxz}
        # A character of support U on (x, z) is (-1)**(a x + b z) for the indicator (a, b) of U.
        return tuple(sum(w * (-1) ** (a * x + b * z) for (x, z), w in weights.items())
                     for a, b in ((1, 0), (0, 1), (1, 1)))
    c = Fraction(-1, q - 1)
    p0 = 1 - px - pz - pxz
    return (p0 + pz + (px + pxz) * c, p0 + px + (pz + pxz) * c, p0 + (px + pz) * c + pxz * c * c)


@pytest.mark.parametrize("q", [2, 3, 5, 7, 2147483629])
@pytest.mark.parametrize("weights", [(0.01, 0.002, 0.03), (0.001 / 22, 10 * 0.001 / 11, 0.001 / 22),
                                     (0.0, 0.2, 0.0), (0.02, 0.0, 0.07), (1e-300, 1e-12, 3e-5)])
def test_split_rates_are_the_exact_rates_rounded_once(q, weights):
    px, pz, pxz = weights
    rows = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0)]
    split = frame_chain.split_one_qudit(q, rows, [px, pz, pxz])
    fx, fz, fxz = _fourier(q, px, pz, pxz)
    pi = {0b01: 1 - fxz / fz, 0b10: 1 - fxz / fx, 0b11: 1 - fx * fz / fxz}
    if min(pi.values()) < 0:
        assert split is None
        return
    want = [(mask, float(pi[mask] * Fraction(q ** bin(mask).count("1") - 1, q ** bin(mask).count("1"))))
            for mask in (0b01, 0b10, 0b11)]
    assert split == [(mask, p) for mask, p in want if p > 0.0]
    # The rates rounded once give the channel back within their rounding: each moves an entry by
    # at most its rounding error, about 2**-53 of the rate.
    got = _channel(q, split) if q < 100 else None
    if got is not None:
        bound = sum(Fraction(p) for _, p in split) * Fraction(1, 2 ** 52) + Fraction(1, 2 ** 1074)
        for (a, b), w in got.items():
            exact = (Fraction(pxz) / (q - 1) ** 2 if a and b else Fraction(px) / (q - 1) if a
                     else Fraction(pz) / (q - 1) if b else 1 - Fraction(px) - Fraction(pz) - Fraction(pxz))
            assert abs(w - exact) <= bound


def test_a_zero_rate_drops_its_mechanism():
    # pX = pXZ at q = 2 (the biased model): no mechanism on {x1} alone.
    split = frame_chain.split_one_qudit(2, [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0)], [0.001 / 22, 0.01 / 11, 0.001 / 22])
    assert [mask for mask, _ in split] == [0b10, 0b11]


def _native_isas():
    from sdim import _backend
    if _backend._native() is None:
        return []
    return list(_backend.native_supported_isas())


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
def test_native_chain_gap_at_integer_boundary(chain, monkeypatch):
    from sdim import _backend

    # At the higher rate the first draw of seed 1 gives a quotient just
    # below 255 by division, but 255.0 by multiplication by the reciprocal.
    p = 0.005063404632143307
    for isa in _native_isas():
        monkeypatch.setattr(_backend, "_default_isa", isa)
        for rate, first in ((p, 255), (float(np.nextafter(p, 1.0)), 254)):
            c = Circuit(1, 2)
            c.add_gate("N1", 0, noise_channel="f", prob=rate)
            c.add_gate("M", 0)
            c.add_gate("DETECTOR", expr="rec[-1]")
            source = Program(c)._array_sampler(513, None, "auto", True).source
            det = np.empty((513, 1), np.uint8)
            obs = np.empty((513, 0), np.uint8)
            source._runner.run(0, 513, 513, 1, det, obs, False)
            assert np.flatnonzero(det)[0] == first


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
@pytest.mark.parametrize("q", [2, 3])
def test_native_kernels_give_the_same_bytes_on_every_isa(q, chain, monkeypatch):
    from sdim import _backend, frame_events
    from tests.test_frame_events import _memory, _memory_q
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD", 0)
    monkeypatch.setattr(frame_events, "_MIN_SHOTS_PER_WORD_Q", 0)
    circuit = _memory(3, 9, 0.05, seed=11) if q == 2 else _memory_q(3, 4, 5, seed=1)
    runners = set()
    original = frame_events.EventFrameShots._chain_setup

    def setup(self):
        original(self)
        runners.add((_backend.native_isa(), id(self._runner)))

    monkeypatch.setattr(frame_events.EventFrameShots, "_chain_setup", setup)
    results = {}
    for isa in _native_isas():
        monkeypatch.setattr(_backend, "_default_isa", isa)
        out = []
        for method, kwargs in (("sample_detectors", dict(shots=5003, dtype=np.uint8)),
                               ("sample_detectors", dict(shots=4111, bit_packed=q == 2)),
                               ("sample_measurements", dict(shots=3001, dtype=np.uint8))):
            random.seed(8)
            np.random.seed(8)
            got = getattr(Program(circuit), method)(**kwargs)
            out.extend(got if isinstance(got, tuple) else (got,))
        results[isa] = out
    if q == 2:
        # Each instruction set built its own runner.
        assert len({isa for isa, _ in runners}) == len(_native_isas()) and len(runners) >= len(_native_isas())
    first = results[_native_isas()[0]]
    for isa, out in results.items():
        for a, b in zip(first, out):
            np.testing.assert_array_equal(a, b, err_msg=isa)


@pytest.mark.parametrize("q,word", [(2, "X"), (3, "X*")])
@pytest.mark.parametrize("rates", [(0.01, 0.2, 0.01, 0.8), (0.8, 0.2, 0.01, 0.8)])
def test_equal_conditional_tables_split_at_their_own_rates(q, word, rates, chain):
    from sdim import _backend

    circuit = Circuit(4, q)
    for i, p in enumerate(rates):
        circuit.add_gate("N1", i, pauli_probs={word: p})
    circuit.add_gate("M", [0, 1, 2, 3])
    stream = _stream(Program(circuit), 256)
    native = frame_chain.groups_of(stream)
    with _backend._without_native():
        fallback = frame_chain.groups_of(_stream(Program(circuit), 256))
    for groups in (native, fallback):
        # All four tables have CDF [1]. Only the 80% channel cannot split.
        distinct = list(dict.fromkeys(rates))
        np.testing.assert_allclose(-np.expm1(groups.lq), distinct, rtol=1e-14)
        assert groups.typ.tolist() == [frame_chain.TABLE if p == 0.8 else frame_chain.SUBGROUP for p in distinct]
        assert groups.gate.tolist() == [i for p in distinct for i, rate in enumerate(rates) if rate == p]


@pytest.mark.parametrize("q", [2, 3])
def test_the_native_and_python_builds_split_the_same_tables(q, chain):
    from sdim import _backend
    circuit = _biased(q, 0.03)
    arrays = []
    for native in (True, False):
        random.seed(1)
        np.random.seed(1)
        if native:
            stream = _stream(Program(circuit), 100)
        else:
            with _backend._without_native():
                stream = _stream(Program(circuit), 100)
        arrays.append(frame_chain.groups_of(stream).arrays)
    for a, b in zip(*arrays):
        np.testing.assert_array_equal(a, b)
    # Split: subgroup mechanisms only.
    assert (arrays[0][3] == frame_chain.SUBGROUP).all()


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
def test_geometric_runs_keep_table_and_probability_boundaries(chain):
    from sdim import _backend

    circuit = Circuit(3, 2)
    for word in ("X", "Z", "X"):
        circuit.add_gate("N1", [0, 1, 2], pauli_probs={word: 0.03})
    for p in (0.01, 0.0, 0.02, 0.01):
        circuit.add_gate("N1", [0, 1, 2], prob=p)
    circuit.add_gate("M", [0, 1, 2])
    stream = _stream(Program(circuit), 100)
    native = frame_chain.groups_of(stream)
    with _backend._without_native():
        reference = frame_chain.groups_of(_stream(Program(circuit), 100))
    for actual, expected in zip(native.arrays, reference.arrays):
        np.testing.assert_array_equal(actual, expected)


def test_equal_noise_draws_the_same_however_it_is_held(chain):
    # Two equal prob_dist lists (and pauli_probs dicts) held apart or shared: the groups go by
    # content, so the stream is the same.
    weights = [0.0] * 16
    weights[0], weights[5], weights[10] = 0.9, 0.06, 0.04
    table = {"X": 0.01, "Z": 0.02, "XZ": 0.005}

    def circuit(shared):
        c = Circuit(3, 2)
        for i in range(3):
            c.add_gate("N2", 0, 1, prob_dist=weights if shared else list(weights))
            c.add_gate("N1", 2, pauli_probs=table if shared else dict(table))
            c.add_gate("CNOT", 0, 2)
            c.add_gate("M", [0, 2])
            c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
        return c

    from sdim import _backend
    results = []
    for shared in (True, False):
        for native in (True, False):
            random.seed(4)
            np.random.seed(4)
            if native:
                results.append(Program(circuit(shared)).sample_detectors(3000))
            else:
                with _backend._without_native():
                    results.append(Program(circuit(shared)).sample_detectors(3000))
    for other in results[1:]:
        for a, b in zip(results[0], other):
            np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
def test_native_split_tables_without_candidates():
    from sdim import _backend

    empty = np.zeros(0, dtype=np.int64)
    ordinary = np.zeros(3, dtype=np.int64)
    for rows in (empty, ordinary):
        found = _backend._native().chain_split_tables(rows, rows, rows, rows, len(rows), 2)
        assert found.shape == (0, 3) and found.dtype == np.int64


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
def test_grouping_skips_split_scan_only_without_table_entries(chain, monkeypatch):
    from sdim import _backend

    native = _backend._native()
    scan = native.chain_split_tables
    calls = []

    def observe(*args):
        calls.append(args[4])
        return scan(*args)

    monkeypatch.setattr(native, "chain_split_tables", observe)
    circuit = Circuit(2, 2)
    circuit.add_gate("N1", [0, 1], prob=0.01)
    circuit.add_gate("M", [0, 1])
    program = Program(circuit)
    plain = frame_chain.groups_of(_stream(program, 1))
    assert plain.gate.tolist() == [0, 1]
    assert not calls
    circuit.add_gate("N1", 0, pauli_probs={"X": 0.2})
    circuit.add_gate("M", 0)
    edited = frame_chain.groups_of(_stream(program, 1))
    assert calls == [3]
    np.testing.assert_allclose(-np.expm1(edited.lq), [0.01, 0.2])


@pytest.mark.skipif(not _native_isas(), reason="needs the C++ extension")
def test_native_runners_refuse_inconsistent_groups(chain):
    from sdim import _backend
    from sdim import _geometric as geo
    from sdim.dem_fast import _INV_C, _LN2, _LN_C
    module = _backend._native()
    i64 = lambda *v: np.array(v, dtype=np.int64)  # noqa: E731
    f64 = lambda *v: np.array(v, dtype=np.float64)  # noqa: E731
    tables = (np.zeros(0), np.zeros((0, 4), dtype=np.int64), np.zeros(0), 0)
    logs = (np.ascontiguousarray(_LN_C), np.ascontiguousarray(_INV_C), np.ascontiguousarray(geo._LN_C_LO),
            np.ascontiguousarray(geo._INV_K_HI), np.ascontiguousarray(geo._INV_K_LO), float(_LN2), float(geo._LN2_LO),
            _backend.native_isa())
    comp_off = i64(0, 1, 1, 1, 1)
    good = (i64(0, 1), i64(0), i64(2), i64(0), i64(1), i64(0), f64(-0.01), i64(-1), i64(0), i64(-1))
    module.ChainRunner(*good, *tables, comp_off, np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.uint8), 1, 0, 64,
                       *logs)
    bad = [
        (i64(0, 1), i64(1), *good[2:]),                       # a mechanism's gate past the gates
        (i64(0, 2), *good[1:]),                               # start past the mechanisms
        (i64(0, np.iinfo(np.int64).max, 1), good[1], *(a.repeat(2) for a in good[2:])),  # interior boundary
        (*good[:4], i64(0), *good[5:]),                       # no coordinates
        (*good[:2], i64(3), *good[3:]),                       # mode 3 without a distribution
        (*good[:3], i64(1), *good[4:7], i64(0), i64(5), *good[9:]),  # a table past the tables
    ]
    for args in bad:
        with pytest.raises(ValueError, match="^ChainRunner:"):
            module.ChainRunner(*args, *tables, comp_off, np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.uint8), 1,
                               0, 64, *logs)
    with pytest.raises(ValueError):          # a column past the columns
        module.ChainRunner(*good, *tables, comp_off, np.full(1, 3, dtype=np.int32), np.zeros(1, dtype=np.uint8), 1, 0,
                           64, *logs)
    # Even a cancelling pair must be validated before it can disappear.
    with pytest.raises(ValueError, match="a column is out of range"):
        module.ChainRunner(*good, *tables, i64(0, 2, 2, 2, 2), np.array([1, 1], np.int32),
                           np.zeros(1, np.uint8), 1, 0, 64, *logs)

    def draw(columns):
        args = (i64(0, 2), i64(0, 1), *good[2:])
        offsets = i64(0, 2, 2, 2, 2, 4, 4, 4, 4)
        runner = module.ChainRunner(*args, *tables, offsets, np.array(columns, np.int32),
                                    np.zeros(2, np.uint8), 1, 1, 64, *logs)
        det, obs = np.empty((2, 1025, 1), np.uint8)
        runner.run(0, 1025, 1025, 173, det, obs, False)
        return det, obs

    # The invisible prefix still takes its original place in the geometric stream.
    det, obs = draw([1, 1, 1, 0])
    assert det.any()
    np.testing.assert_array_equal(det, obs)
    np.testing.assert_array_equal(det, draw([0, 0, 0, 1])[0])
