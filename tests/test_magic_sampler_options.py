"""
Tests of the options of `sdim.magic.MagicSampler.sample`: fired faults, coins, counts with
post-selection, threads and bit packing.

The rows with any option are those of the default call for the same seed. Every shot's values lie
in the support of the exact law of the faults the sampler reports for it, and a shot whose faults
rotate no axis is exactly their summed shift. With the coins it reports, the faults give each
shot's values exactly.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from sdim import magic
from sdim._magic_sample import fired_hypothesis, fired_rows

from . import _magic_circuits as circuits
from .test_magic_model import LARGE, SMALL, noisy
from .test_magic_operator import with_observable
from .test_magic_sampler import rows_dem


def noisy_protocol(d, seed=3):
    circ = circuits.magic_protocol(d if d <= 7 else 5)
    if d > 7:
        circ = circuits.magic_protocol(5).__class__(d, circ.n, circ.ops, circ.detectors, name=circ.name)
    circuit, _ = noisy(circ, rng=np.random.default_rng(seed))
    return circuit


@pytest.mark.parametrize("dtype", ["auto", np.int64])
def test_native_rotations_keep_the_stream_across_block_boundaries(dtype, monkeypatch):
    from sdim import _backend, dem
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    circuit = from_stim("RX 0 1\nT 0 1\nX_ERROR(0.4) 1 0\nX_ERROR(0.3) 0\nT_DAG 0 1\nMX 0 1\n"
                        "DETECTOR rec[-2]\nDETECTOR rec[-1]\n")
    sampler = magic.compile_sampler(circuit, seed=11, dtype=dtype, merge=False)
    reference = magic.compile_sampler(circuit, seed=11, dtype=dtype, merge=False)
    assert sampler.num_rotating
    expected = reference.sample(4609, threads=1)
    with monkeypatch.context() as patch:
        patch.setattr(dem, "_sample_chunks_magic", lambda *args: pytest.fail("unexpected JIT walk"))
        parts = sampler.sample(255), sampler.sample(4354)
    for rows, want in zip(zip(*parts), expected):
        np.testing.assert_array_equal(np.concatenate(rows), want)
    for got, want in zip(sampler.sample(260, return_fired=True, return_coins=True),
                         reference.sample(260, return_fired=True, return_coins=True, threads=1)):
        if isinstance(got, tuple):
            for a, b in zip(got, want):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rotate", [False, True])
def test_native_packed_blocks_keep_dense_remainders(rotate, monkeypatch):
    from sdim import _backend
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    text = "RX 0 1\nT 0 1\nX_ERROR(0.4) 1 0\nT_DAG 0 1\nMX 0 1\n"
    if not rotate:
        text = "RX 0 1\nZ_ERROR(0.4) 1 0\nMX 0 1\n"
    circuit = from_stim(text + "DETECTOR rec[-2]\n" * 9 + "OBSERVABLE_INCLUDE(0) rec[-1]\n")
    sampler, reference = [magic.compile_sampler(circuit, seed=53, dtype="auto", merge=False) for _ in range(2)]
    assert bool(sampler.num_rotating) == rotate
    pack = magic._bit_packed_rows

    def partial_only(rows):
        assert len(rows) < 256, "packed via dense output"
        return pack(rows)

    monkeypatch.setattr(magic, "_bit_packed_rows", partial_only)
    for n, packed in [(4353, True), (511, False), (17, False), (1027, True), (255, False)]:
        got = sampler.sample(n, bit_packed=packed)
        want = reference.sample(n, threads=1)
        for rows, dense in zip(got, want, strict=True):
            np.testing.assert_array_equal(rows, pack(dense) if packed else dense)


@pytest.mark.parametrize("pairs,nd", [(33, 1), (1, 64), (128, 127)])
def test_native_rotations_cross_word_boundaries(pairs, nd, monkeypatch):
    from sdim import _backend, dem
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    text = ("RX 0\n" + "T 0\nX_ERROR(0.35) 0\nT_DAG 0\n" * pairs + "MX 0\n"
            + "DETECTOR rec[-1]\n" * nd + "OBSERVABLE_INCLUDE(0) rec[-1]\n")
    model = magic.model(from_stim(text), merge=False)
    sampler, reference = [magic.compile_sampler(model, seed=53, dtype="auto") for _ in range(2)]
    assert sampler.num_rotating and sampler.num_gauge == 1
    for n, packed in [(257, True), (512, False), (255, True)]:
        want = reference.sample(n, threads=1, bit_packed=packed)
        with monkeypatch.context() as patch:
            patch.setattr(dem, "_sample_chunks_magic", lambda *args: pytest.fail("unexpected JIT walk"))
            got = sampler.sample(n, bit_packed=packed)
        for rows, expected in zip(got, want, strict=True):
            np.testing.assert_array_equal(rows, expected)


@pytest.mark.parametrize("gauges,width,packed", [(8, 16, False), (9, 16, True), (4, 128, False), (5, 128, True)])
def test_native_rotations_preserve_coin_order(gauges, width, packed, monkeypatch):
    from sdim import _backend, dem
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    sites = " ".join(map(str, range(gauges + 1)))
    axes = [f"Z0*Z{i}" for i in range(1, gauges + 1)]
    text = "\n".join([
        f"RX {sites}", *(f"TPP {p}" for p in axes),
        "X_ERROR(0.125) 0", "X_ERROR(0.13) 1", "Y_ERROR(0.03125) 0",
        "X_ERROR(0.015625) 1", "Z_ERROR(0.0625) 2",
        *(f"TPP_DAG {p}" for p in reversed(axes)), f"MX {sites}",
        *(["DETECTOR rec[-1]"] * (width - gauges - 2)),
        *(f"DETECTOR rec[-{i + 1}]" for i in range(gauges + 1)), "OBSERVABLE_INCLUDE(0) rec[-2]",
    ])
    model = magic.model(from_stim(text), merge=False)
    sampler, reference = [magic.compile_sampler(model, seed=5, dtype="auto") for _ in range(2)]
    # X on 0 draws every gauge coin. Cross the eight- and four-coin map limits.
    count = 4096 if width == 16 else 65536
    det, obs, fired, coins = reference.sample(count, return_fired=True, return_coins=True, threads=1)
    assert np.any((np.diff(fired.offsets) == 1) & (np.diff(coins.offsets) == gauges))
    assert np.any(np.diff(fired.offsets) > 1)
    assert obs.any() and det[:, width // 2:].any()
    monkeypatch.setattr(dem, "_thread_count", lambda: 1)
    monkeypatch.setattr(dem, "_sample_chunks_magic", lambda *args: pytest.fail("unexpected JIT walk"))
    for got, dense in zip(sampler.sample(count, bit_packed=packed), (det, obs), strict=True):
        want = np.packbits(dense, axis=1, bitorder="little") if packed else dense
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    for got, want in zip(sampler.sample(513), reference.sample(513, threads=1), strict=True):
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


def test_native_rotation_corrects_more_than_64_simultaneous_odd_terms(monkeypatch):
    from sdim import _backend, dem
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    axes = ["Z0*Z1", "Z0*Z2"] * 34
    text = "\n".join([
        "H 0 1 2", *(f"TPP {q}" for q in axes), "X_ERROR(0.03125) 0",
        *(f"TPP_DAG {q}" for q in reversed(axes)), "H 0 1 2", "M 0 1 2",
        "DETECTOR rec[-1]", "DETECTOR rec[-2]", "DETECTOR rec[-3]",
        *(["DETECTOR rec[-1]"] * 62), "OBSERVABLE_INCLUDE(0) rec[-2]",
    ])
    model = magic.model(from_stim(text))
    sampler, reference = [magic.compile_sampler(model, seed=1, dtype="auto") for _ in range(2)]
    # Each gauge class has 34 terms. Both half-weights are odd, so an
    # active fault flips both images; truncating at 32 + 32 would flip neither.
    for n, packed in [(256, False), (4096, True)]:
        det, obs = reference.sample(n, threads=1)
        assert obs.any()
        expected = np.repeat(obs, 65, axis=1)
        expected[:, 2] = 0
        np.testing.assert_array_equal(det, expected)
        with monkeypatch.context() as patch:
            patch.setattr(dem, "_sample_chunks_magic", lambda *args: pytest.fail("unexpected JIT walk"))
            got = sampler.sample(n, bit_packed=packed)
        for actual, dense in zip(got, (det, obs), strict=True):
            want = np.packbits(dense, axis=1, bitorder="little") if packed else dense
            np.testing.assert_array_equal(actual, want)


def test_native_rotations_mix_bins_and_overlapping_touches(monkeypatch):
    from sdim import _backend, dem
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    sites = " ".join(map(str, range(12)))
    rates = (0.1, 0.101, 0.0625, 0.025)
    # Two probabilities share a bin. X and Y can cancel a rotation without
    # cancelling the direct readout, and positions 7 and 23 collide in the map.
    text = "\n".join([
        f"RX {sites}", f"T {sites}", *(f"X_ERROR({rates[i % 4]}) {i}" for i in range(12)),
        "Y_ERROR(0.125) 3 11", f"T_DAG {sites}", f"MX {sites}",
        *(f"DETECTOR rec[-{i + 1}]" for i in range(12)), "OBSERVABLE_INCLUDE(0) rec[-1]",
    ])
    model = magic.model(from_stim(text), merge=False)
    sampler, reference = [magic.compile_sampler(model, seed=5, dtype="auto") for _ in range(2)]
    for n, packed in [(4096, True), (4353, False), (255, True)]:
        want = reference.sample(n, threads=1, bit_packed=packed)
        with monkeypatch.context() as patch:
            patch.setattr(dem, "_sample_chunks_magic", lambda *args: pytest.fail("unexpected JIT walk"))
            got = sampler.sample(n, bit_packed=packed)
        for actual, expected in zip(got, want, strict=True):
            np.testing.assert_array_equal(actual, expected)


def test_declined_native_rotation_preserves_output_and_stream(monkeypatch):
    from sdim import _backend
    from sdim.stim_io import from_stim

    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    circuit = from_stim("RX 0\nT 0\nX_ERROR(0.5) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n")
    sampler, reference = [magic.compile_sampler(circuit, seed=93, dtype="auto") for _ in range(2)]
    walk = native.magic_walk
    declined = []

    def truncated_prefix(*args):
        axes, isa, bits = args[-3:]
        dets, obs = args[3:5]
        bad = axes[:7] + (axes[7][:-1],) + axes[8:]
        before = dets.tobytes(), obs.tobytes()
        assert not walk(*args[:-3], bad, isa, bits)
        assert (dets.tobytes(), obs.tobytes()) == before
        declined.append(True)
        return False

    with monkeypatch.context() as patch:
        patch.setattr(native, "magic_walk", truncated_prefix)
        first = sampler.sample(513)
    assert declined
    for a, b, want in zip(first, sampler.sample(513), reference.sample(1026, threads=1), strict=True):
        np.testing.assert_array_equal(np.concatenate((a, b)), want)


def in_support(law, x: dict, d: int) -> bool:
    diff = dict(x)
    for j, y in law.offset.items():
        diff[j] = (diff.get(j, 0) - y) % d
    diff = {j: y for j, y in diff.items() if y}
    for row in law.basis:
        p = min(row)
        if p in diff:
            f = diff[p]
            for t, y in row.items():
                diff[t] = (diff.get(t, 0) - f * y) % d
            diff = {j: y for j, y in diff.items() if y}
    return not diff


@pytest.mark.parametrize("d", SMALL + LARGE[-1:])
def test_fired_rows_are_the_default_rows_and_explain_each_shot(d):
    model = magic.model(noisy_protocol(d))
    plain = magic.compile_sampler(model, seed=11).sample(1000)
    s = magic.compile_sampler(model, seed=11)
    # Mix calls with and without fired lists, and split inside a block.
    parts = [s.sample(100), s.sample(300, return_fired=True), s.sample(77), s.sample(523, return_fired=True)]
    det = np.concatenate([p[0] for p in parts])
    obs = np.concatenate([p[1] for p in parts])
    assert np.array_equal(det, plain[0]) and np.array_equal(obs, plain[1])
    for det, obs, fired in (parts[1], parts[3]):
        assert fired.num_shots == len(det)
        for shot in range(len(det)):
            faults = fired_rows(model, fired, shot)
            law = model.law(faults)
            x = {j: int(v) for j, v in enumerate(list(det[shot]) + list(obs[shot])) if v}
            assert in_support(law, x, d)
            if not law.basis:
                assert x == law.offset
        hyp = fired_hypothesis(model, fired)
        for shot in range(len(det)):
            a, b = int(hyp.shot_ptr[shot]), int(hyp.shot_ptr[shot + 1])
            rows = dict(zip(hyp.row[a:b].tolist(), hyp.coefficient[a:b].tolist()))
            F, T = model.totals(fired_rows(model, fired, shot))
            F2, T2 = {}, {}
            for r, c in rows.items():
                for j, y in model.f(r).items():
                    F2[j] = (F2.get(j, 0) + c * y) % d
                for g, y in model.tau(r).items():
                    T2[g] = (T2.get(g, 0) + c * y) % d
            assert F == {j: y for j, y in F2.items() if y} and T == {g: y for g, y in T2.items() if y}


@pytest.mark.parametrize("d", SMALL + LARGE[-1:])
def test_fired_faults_and_coins_give_each_shot(d):
    model = magic.model(noisy(circuits.shared_gauge(d), everywhere=True)[0])
    plain = magic.compile_sampler(model, seed=12).sample(1200)
    s = magic.compile_sampler(model, seed=12)
    # Mix the options, split calls inside a block, and use two threads.
    parts = [s.sample(100), s.sample(300, return_fired=True, return_coins=True, threads=2),
             s.sample(77, return_coins=True), s.sample(723, return_fired=True, return_coins=True)]
    assert np.array_equal(np.concatenate([p[0] for p in parts]), plain[0])
    assert np.array_equal(np.concatenate([p[1] for p in parts]), plain[1])
    assert isinstance(parts[2][2], magic.MagicCoins) and parts[2][2].num_shots == 77
    drawn = 0
    for det, obs, fired, coins in (parts[1], parts[3]):
        assert coins.num_shots == len(det)
        for shot in range(len(det)):
            faults = fired_rows(model, fired, shot)
            u = coins.of_shot(shot)
            x, columns = s._shot(faults, u)
            # The shot drew exactly the coins its terms read, and they give its values.
            assert sorted(u) == columns and all(0 <= v < d for v in u.values())
            assert np.array_equal(x, np.concatenate((det[shot], obs[shot])))
            drawn += len(u)
    assert drawn > 0
    # Post-selection keeps the coins of the kept shots.
    nd = model.analysis.num_detectors
    full_det, _, full_coins = magic.compile_sampler(model, seed=12).sample(1200, return_coins=True)
    det, obs, coins, discarded = magic.compile_sampler(model, seed=12).sample(1200, postselect=range(nd),
                                                                              return_coins=True)
    kept = np.flatnonzero(~(full_det != 0).any(axis=1))
    assert discarded == 1200 - len(kept) and coins.num_shots == len(kept)
    assert [coins.of_shot(i) for i in range(len(kept))] == [full_coins.of_shot(k) for k in kept.tolist()]


@pytest.mark.parametrize("d", (3, 5))
def test_threads_do_not_change_the_rows(d):
    model = magic.model(noisy_protocol(d))
    want = magic.compile_sampler(model, seed=4).sample(3000)
    for threads in (1, 2, 4):
        got = magic.compile_sampler(model, seed=4).sample(3000, threads=threads)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    with pytest.raises(ValueError):
        magic.compile_sampler(model, seed=4).sample(10, threads=0)
    with pytest.raises(TypeError):
        magic.compile_sampler(model, seed=4).sample(10, threads=1.5)


@pytest.mark.parametrize("d", (3, 7))
def test_counts_with_postselection(d):
    model = magic.model(noisy_protocol(d))
    nd = model.analysis.num_detectors
    det, obs, discarded = magic.compile_sampler(model, seed=8).sample(2000, postselect=range(nd))
    det2, obs2, fired, tally = magic.compile_sampler(model, seed=8).sample(2000, postselect=range(nd), counts=True,
                                                                          return_fired=True)
    assert np.array_equal(det, det2) and np.array_equal(obs, obs2)
    assert tally["attempts"] == 2000 and tally["discarded"] == discarded and tally["passed"] == len(det)
    assert fired.num_shots == len(det)
    # early: the rejected shots whose masked detectors no coin value could have set to 0.
    full_det, _, full_fired = magic.compile_sampler(model, seed=8).sample(2000, return_fired=True)
    rejected = np.flatnonzero((full_det != 0).any(axis=1))
    early = 0
    for shot in rejected.tolist():
        law = model.law(fired_rows(model, full_fired, shot))
        zero = {j: (-v) % d for j, v in law.offset.items() if j < nd}
        can = in_support(magic.CosetLaw({}, [{j: y for j, y in row.items() if j < nd} for row in law.basis
                                             if any(j < nd for j in row)]), zero, d)
        early += not can
    assert tally["early"] == early <= tally["discarded"]
    plain = magic.compile_sampler(model, seed=8).sample(10, counts=True)
    assert plain[-1] == {"attempts": 10, "passed": 10, "discarded": 0, "early": 0}


def test_bit_packed_needs_q_2():
    model = magic.model(noisy_protocol(3))
    with pytest.raises(ValueError, match="q = 2"):
        magic.compile_sampler(model, seed=1).sample(8, bit_packed=True)


def test_bit_packed_rows_at_q_2():
    """At q = 2 the packed rows are stim's packing of the rows of the plain call, with every other option."""
    model = magic.model(with_observable(dataclasses.replace(circuits.magic_protocol(5), d=2)))
    nd, no = model.analysis.num_detectors, model.analysis.num_observables
    det, obs = magic.compile_sampler(model, seed=6).sample(1000)
    assert det.any() and obs.any()
    packed = magic.compile_sampler(model, seed=6).sample(1000, bit_packed=True, return_fired=True)
    assert packed[0].dtype == np.uint8 and packed[0].shape == (1000, (nd + 7) // 8)
    assert np.array_equal(packed[0], np.packbits(det.astype(np.uint8), axis=1, bitorder="little"))
    assert np.array_equal(packed[1], np.packbits(obs.astype(np.uint8), axis=1, bitorder="little"))
    assert packed[2].num_shots == 1000
    kept_det, kept_obs, discarded = magic.compile_sampler(model, seed=6).sample(1000, postselect=[0], bit_packed=True)
    keep = det[:, 0] == 0
    assert discarded == int((~keep).sum())
    assert np.array_equal(kept_det, np.packbits(det[keep].astype(np.uint8), axis=1, bitorder="little"))


@pytest.mark.parametrize("width", [0, 1, 16, 20, 63])
def test_packed_magic_rows_keep_row_boundaries(width):
    rows = np.random.default_rng(9).integers(2, size=(16387, width), dtype=np.uint8)
    for part in (rows[:0], rows):
        actual = magic._pack_magic_rows(part)
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, np.packbits(part, axis=1, bitorder="little"))


def test_counters():
    model = magic.model(noisy_protocol(5))
    s = magic.compile_sampler(model, seed=1)
    s.sample(10)
    s.sample(20, return_fired=True)
    s.sample(30, postselect=[0], counts=True)
    c = s.counters()
    assert c["shots"] == 50 and c["fired_shots"] == 20 and c["postselected"] == 30


def enumerate_law(law, d, n):
    span = [{}]
    for row in law.basis:
        span = [{t: (x.get(t, 0) + a * row.get(t, 0)) % d for t in set(x) | set(row)} for x in span for a in range(d)]
    return [tuple((law.offset.get(j, 0) + x.get(j, 0)) % d for j in range(n)) for x in span]


@pytest.mark.parametrize("d", (3, 5))
def test_postselected_law_matches_enumeration(d):
    model = magic.model(noisy_protocol(d))
    an = model.analysis
    nd, no = an.num_detectors, an.num_observables
    rng = np.random.default_rng(d)
    s = magic.compile_sampler(model, seed=2)
    _, _, fired = s.sample(400, return_fired=True)
    for shot in range(400):
        faults = fired_rows(model, fired, shot)
        for mask in ([], [0], list(range(nd)), [int(rng.integers(nd))]):
            law = model.law(faults, postselect=mask)
            plain = model.law(faults)
            assert (law.offset, law.basis) == (plain.offset, plain.basis)
            points = enumerate_law(plain, d, nd + no)
            kept = [x for x in points if all(x[j] == 0 for j in mask)]
            assert law.acceptance == pytest.approx(len(kept) / len(points))
            if not kept:
                assert np.isnan(law.p_observables_all_zero) and law.accepted_rank == -1
                continue
            for k in range(no):
                assert law.observable_marginals[k] == pytest.approx(sum(x[nd + k] != 0 for x in kept) / len(kept))
            assert law.p_observables_all_zero == pytest.approx(
                sum(all(x[nd + k] == 0 for k in range(no)) for x in kept) / len(kept))


def test_postselected_law_at_a_large_prime():
    d = 2147483629
    model = magic.model(noisy_protocol(d))
    nd = model.analysis.num_detectors
    _, _, fired = magic.compile_sampler(model, seed=3).sample(300, return_fired=True)
    for shot in range(300):
        law = model.law(fired_rows(model, fired, shot), postselect=np.ones(nd, dtype=bool))
        if law.accepted_rank >= 0:
            assert law.acceptance == float(d) ** -law.accepted_rank
            assert set(law.observable_marginals.tolist()) <= {0.0, 1.0, 1.0 - 1.0 / d}
        else:
            assert law.acceptance == 0.0


def test_sampler_properties():
    model = magic.model(noisy_protocol(5))
    s = magic.compile_sampler(model, seed=1)
    assert s.num_axes == model.analysis.num_axes and s.num_lines == model.num_mechanisms
    assert s.num_gauge == model.analysis.num_gauge_columns
    assert 0 < s.num_rotating <= s.num_lines


@pytest.mark.parametrize("d", (2, 3, 2147483629))
def test_appended_observables_are_the_rows_joined(d):
    """append_observables=True gives the detectors and then the observables of each row in one array."""
    circ = dataclasses.replace(circuits.magic_protocol(5), d=d)
    model = magic.model(with_observable(circ))
    nd = model.analysis.num_detectors
    det, obs = magic.compile_sampler(model, seed=3).sample(1500)
    both = magic.compile_sampler(model, seed=3).sample(1500, append_observables=True)
    assert len(both) == 1 and np.array_equal(both[0], np.concatenate((det, obs), axis=1))
    # With post-selection, counts and fired lists, the other items follow the joined array.
    joined, fired, tally = magic.compile_sampler(model, seed=3).sample(
        1500, postselect=range(nd), counts=True, return_fired=True, append_observables=True)
    keep = ~(det != 0).any(axis=1)
    assert np.array_equal(joined, np.concatenate((det, obs), axis=1)[keep])
    assert fired.num_shots == len(joined) and tally["passed"] == len(joined)
    loop = magic.compile_loop(with_observable(circ), seed=3)
    rows, status = loop.sample(500, append_observables=True)
    assert np.array_equal(rows, np.concatenate((status.detectors, status.observables), axis=1))
    if d == 2:
        packed = magic.compile_sampler(model, seed=3).sample(1500, append_observables=True, bit_packed=True)[0]
        assert np.array_equal(packed, np.packbits(np.concatenate((det, obs), axis=1).astype(np.uint8), axis=1,
                                                  bitorder="little"))


def test_appended_bit_packed_rows_have_stims_layout(tmp_path):
    """
    At q = 2 the joined and packed rows are stim's: stim writes the unpacked joined rows as its b8 shot
    data, detectors then observables, and the bytes are the packed rows, row by row.
    """
    stim = pytest.importorskip("stim")
    from sdim.stim_io import from_stim

    # 10 detectors and 3 observables, so that a row takes two bytes, with T gates on the way.
    text = ("RX " + " ".join(map(str, range(13))) + "\nT 0 5 11\nX_ERROR(0.3) " + " ".join(map(str, range(13)))
            + "\nZ_ERROR(0.2) 0 5 11\nT_DAG 0 5 11\nMX " + " ".join(map(str, range(13))) + "\n"
            + "".join(f"DETECTOR rec[{k - 13}]\n" for k in range(10))
            + "".join(f"OBSERVABLE_INCLUDE({k}) rec[{k - 3}]\n" for k in range(3)))
    model = magic.model(from_stim(text))
    nd, no = model.analysis.num_detectors, model.analysis.num_observables
    assert (nd, no) == (10, 3)
    rows = magic.compile_sampler(model, seed=4).sample(300, append_observables=True)[0]
    packed = magic.compile_sampler(model, seed=4).sample(300, append_observables=True, bit_packed=True)[0]
    assert rows.any()
    path = tmp_path / "shots.b8"
    stim.write_shot_data_file(data=rows.astype(bool), path=str(path), format="b8", num_detectors=nd,
                              num_observables=no)
    assert path.read_bytes() == packed.tobytes()
    back = stim.read_shot_data_file(path=str(path), format="b8", bit_packed=True, num_detectors=nd,
                                    num_observables=no)
    assert np.array_equal(back, packed)


@pytest.mark.parametrize("d", (2, 3, 2147483629))
def test_the_seed_repeats_the_stream(d):
    """With seed=None the sampler reports the seed it drew, and a sampler compiled with it draws the same rows."""
    model = magic.model(with_observable(dataclasses.replace(circuits.magic_protocol(5), d=d)))
    first = magic.compile_sampler(model)
    assert isinstance(first.seed, int) and first.seed >= 0
    again = magic.compile_sampler(model, seed=first.seed)
    for a, b in zip(first.sample(1000), again.sample(1000)):
        assert np.array_equal(a, b)
    assert magic.compile_sampler(model, seed=7).seed == 7
    assert magic.compile_sampler(model, seed=[1, 2]).seed == [1, 2]
    loop = magic.compile_loop(with_observable(dataclasses.replace(circuits.magic_protocol(5), d=d)))
    repeat = magic.compile_loop(loop.operator_model, seed=loop.seed)
    assert np.array_equal(loop.sample(300)[0], repeat.sample(300)[0])


def spp_circuit(d: int, n: int = 8, layers: int = 4):
    """Products of P gates about two-qudit Paulis, each undone after noise: a model without a live axis."""
    import sdim

    c = sdim.Circuit(n, d)
    c.add_gate("H", list(range(n)))
    for layer in range(layers):
        products = [f"X{i}*Z{i + 1}" if layer % 2 == 0 else f"Z{i}*X{i + 1}" for i in range(0, n - 1, 2)]
        for p in products:
            c.add_gate("SPP", p)
        c.add_gate("N1", list(range(n)), noise_channel="d", prob=0.02)
        for p in products:
            c.add_gate("SPP_INV", p)
    c.add_gate("M_X", list(range(n)))
    for i in range(n - 1):
        c.add_gate("DETECTOR", expr=f"rec[{i - n}]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("d", (2, 3, 2147483629))
def test_a_model_without_live_axes_is_drawn_by_the_walk_of_sdim_dem(d):
    """
    Without a fault that rotates a live axis, the default call runs the walk of sdim.dem (natively when it
    can), and its rows are those of the magic walk, which the calls with threads or fired lists run.
    """
    model = magic.model(spp_circuit(d))
    s = magic.compile_sampler(model, seed=9)
    assert s._axis_free
    walk = s.sample(3000)
    assert walk[0].any()
    magic_walk = magic.compile_sampler(model, seed=9).sample(3000, threads=1)
    fired = magic.compile_sampler(model, seed=9).sample(3000, return_fired=True)
    for a, b, c in zip(walk, magic_walk, fired):
        assert np.array_equal(a, b) and np.array_equal(a, c)
    # A model with a live axis, or the loop's sampler with its extra chain position, keeps the magic walk.
    assert not magic.compile_sampler(magic.model(with_observable(dataclasses.replace(
        circuits.magic_protocol(5), d=d))), seed=1)._axis_free


@pytest.mark.parametrize("threads", (None, 1, 2))
def test_axis_free_partial_blocks_keep_compiled_rows_and_fired_layout(threads):
    model = magic.model(spp_circuit(2, n=10))
    sampler = magic.compile_sampler(model, seed=53, dtype="auto")
    expected = rows_dem(model).compile_sampler(seed=53, dtype="auto").sample(800)
    # Request fired replay inside both a short initial block and a packed draw's dense tail.
    first = sampler.sample(5)
    short = sampler.sample(24, return_fired=True, return_coins=True, threads=threads)
    packed = sampler.sample(500, bit_packed=True, threads=threads)
    tail = sampler.sample(271, return_fired=True, return_coins=True, threads=threads)
    for i, rows in enumerate(expected):
        np.testing.assert_array_equal(first[i], rows[:5])
        np.testing.assert_array_equal(short[i], rows[5:29])
        np.testing.assert_array_equal(packed[i], np.packbits(rows[29:529], axis=1, bitorder="little"))
        np.testing.assert_array_equal(tail[i], rows[529:])
    for det, obs, fired, coins in (short, tail):
        assert fired.num_shots == coins.num_shots == len(det)
        assert not coins.offsets.any()
        for shot in range(len(det)):
            values, columns = sampler._shot(fired_rows(model, fired, shot))
            assert not columns
            np.testing.assert_array_equal(values, np.concatenate((det[shot], obs[shot])))
