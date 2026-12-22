"""
Tests of `sdim.magic.MagicSampler.sample(shots, postselect=mask)`.

The sampler leaves out most of the work of a shot that a masked detector rejects whatever the gauge
coins are. The kept rows must still be those of the full call for the same seed, filtered on the
mask, with the extension and with the compiled Python walk, and the stream must stand at the same
place after the call. The law of the kept shots is checked against the exact state vector.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import sdim
from sdim import _backend, magic
from sdim.stim_io import from_stim

from .test_magic_model import noisy_memory
from .test_magic_sampler import noisy_law
from .test_magic_sampler_options import noisy_protocol, spp_circuit

XDEM = Path(__file__).parent / "testdata" / "xtim" / "xdem"
SIZES = (100, 700, 256, 1, 2048, 37, 0, 1500)


def cultivation(name: str):
    lines = (XDEM / f"{name}.stim").read_text().splitlines()
    return from_stim("\n".join(line for line in lines if not line.startswith("OUTPUT_QUBITS")))


def filtered(rows, mask):
    keep = ~(rows[0][:, mask] != 0).any(axis=1)
    return rows[0][keep], rows[1][keep], int((~keep).sum())


def assert_same(got, want):
    assert len(got) == len(want) == 3 and got[2] == want[2]
    for a, b in zip(got[:2], want[:2]):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def masks(sampler):
    """All detectors, those no axis touches, those an axis touches, and a random part."""
    nd = sampler.num_detectors
    touched = np.intersect1d(np.arange(nd), sampler._arrays.axes[12])
    fixed = np.setdiff1d(np.arange(nd), touched)
    some = np.sort(np.random.default_rng(3).permutation(nd)[:(nd + 1) // 2])
    return [m for m in (np.arange(nd), fixed, touched, some) if len(m)]


def check(model, dtype="auto", sizes=SIZES, threads=(None,)):
    """Compares calls of several sizes on one stream with the filtered full call. Returns the kinds of plan."""
    kinds = set()
    for mask in masks(magic.compile_sampler(model)):
        for n_threads in threads:
            sampler, reference = [magic.compile_sampler(model, seed=17, dtype=dtype) for _ in range(2)]
            for shots in sizes:
                extra = {} if n_threads is None else {"threads": n_threads}
                assert_same(sampler.sample(shots, postselect=mask, **extra), filtered(reference.sample(shots), mask))
            # A call without a mask goes on from the same place.
            for a, b in zip(sampler.sample(300), reference.sample(300)):
                np.testing.assert_array_equal(a, b)
            plan = sampler._kept_plan(mask)
            kinds.add("rows" if isinstance(plan, np.ndarray) else "none" if plan is None else "native")
    return kinds


@pytest.fixture(params=["native", "python"])
def walk(request, monkeypatch):
    """Runs a test with the extension's walk and with the compiled Python walk."""
    if request.param == "native":
        if not _backend.native_available():
            pytest.skip("needs sdim._native")
    else:
        monkeypatch.setattr(magic, "_native_magic_walk", lambda *args: None)
    return request.param


@pytest.mark.parametrize("dtype", ["auto", np.int64])
@pytest.mark.parametrize("d", [2, 3, 5, 7, 65537, 2147483629])
def test_kept_rows_are_the_filtered_rows(d, dtype):
    kinds = check(magic.model(noisy_memory(d, 5, 4)), dtype) | check(magic.model(noisy_protocol(d)), dtype)
    if d > 2:
        assert "rows" in kinds


@pytest.mark.parametrize("name", ["cultivation_d5", "color5_cultivation", "ch_cultivation"])
def test_kept_rows_of_the_cultivation_circuits(name, walk):
    kinds = check(magic.model(cultivation(name)), sizes=(100, 9000, 256, 3000), threads=(None, 1, 3))
    # An axis touches every detector of ch_cultivation, so the Python walk has no shot to reject early.
    assert ("native" if walk == "native" else "none" if name == "ch_cultivation" else "rows") in kinds


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
def test_every_instruction_set_keeps_the_same_rows(isa, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    assert "native" in check(magic.model(cultivation("cultivation_d5")), sizes=(20_000,))


@pytest.mark.parametrize("pairs", [1, 33, 100])
def test_kept_rows_with_many_chain_positions(pairs, walk):
    """One, two and four words of chain positions, with faults that cancel on a chain and faults that only cut it."""
    text = ("RX 0 1 2\n" + "T 0\nX_ERROR(0.05) 0\nT_DAG 0\n" * pairs + "T 1\nX_ERROR(0.3) 1\nY_ERROR(0.2) 1\nT_DAG 1\n"
            "Z_ERROR(0.1) 2\nMX 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2]\n")
    model = magic.model(from_stim(text), merge=False)
    assert len(magic.compile_sampler(model)._arrays.axes[3]) >= 2 * pairs
    assert ("native" if walk == "native" else "rows") in check(model)


@pytest.mark.parametrize("gauges", [3, 9])
def test_a_rejected_shot_takes_its_coins(gauges, walk):
    """Faults with several coins, in shots that a detector without an axis rejects."""
    sites = " ".join(map(str, range(gauges + 2)))
    axes = [f"Z0*Z{i}" for i in range(1, gauges + 1)]
    text = "\n".join([
        f"RX {sites}", *(f"TPP {p}" for p in axes), "X_ERROR(0.125) 0", "X_ERROR(0.13) 1", "Y_ERROR(0.03) 0 2",
        *(f"TPP_DAG {p}" for p in reversed(axes)), f"Z_ERROR(0.4) {gauges + 1}", f"MX {sites}",
        "DETECTOR rec[-1]", "DETECTOR rec[-2]", *(f"OBSERVABLE_INCLUDE({i}) rec[-{i + 3}]" for i in range(gauges)),
    ])
    model = magic.model(from_stim(text), merge=False)
    coins = magic.compile_sampler(model, seed=17).sample(2000, return_coins=True)[2]
    assert np.diff(coins.offsets).max() >= gauges
    assert ("native" if walk == "native" else "rows") in check(model)


@pytest.mark.parametrize("d", [2, 3])
def test_kept_rows_of_a_model_without_live_axes(d):
    check(magic.model(spp_circuit(d)))


def test_kept_rows_with_the_other_options(walk):
    model = magic.model(cultivation("cultivation_d5"))
    full = magic.compile_sampler(model, seed=4).sample(5000)
    mask = np.arange(full[0].shape[1])
    det, obs, gone = filtered(full, mask)
    bits = [np.packbits(rows, axis=1, bitorder="little") for rows in (det, obs)]

    def call(**options):
        return magic.compile_sampler(model, seed=4).sample(5000, postselect=mask, **options)

    assert_same(call(bit_packed=True), (*bits, gone))
    joined, discarded = call(append_observables=True)
    np.testing.assert_array_equal(joined, np.concatenate((det, obs), axis=1))
    assert discarded == gone
    got = call(counts=True)
    assert got[2]["attempts"] == 5000 and got[2]["discarded"] == gone
    np.testing.assert_array_equal(got[1], obs)
    got = call(return_fired=True)
    np.testing.assert_array_equal(got[1], obs)
    sampler = magic.compile_sampler(model, seed=4)
    sampler.sample(5000, postselect=mask, threads=1)
    assert sampler.counters()["discarded"] == gone


def test_a_failed_call_leaves_the_stream(walk, monkeypatch):
    model = magic.model(cultivation("cultivation_d5"))
    sampler, reference = [magic.compile_sampler(model, seed=4) for _ in range(2)]
    mask = np.arange(sampler.num_detectors)
    for s in (sampler, reference):
        s.sample(100)

    def fail(*args):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr("sdim._magic_sample.draw_kept", fail)
        patch.setattr("sdim._magic_sample.draw_kept_rows", fail)
        with pytest.raises(MemoryError):
            sampler.sample(3000, postselect=mask)
    assert_same(sampler.sample(3000, postselect=mask), filtered(reference.sample(3000), mask))


def postselected_circuit(d: int):
    """
    A T layer on three qudits between two noise layers, with one detector that no axis touches
    (qudit 2) and one that an axis touches (qudit 0).
    """
    c = sdim.Circuit(3, d)
    c.add_gate("H", [0, 1, 2])
    c.add_gate("T", [0, 1])
    c.add_gate("N1", [0], noise_channel="f", prob=0.3)
    c.add_gate("N1", [1], noise_channel="f", prob=0.25)
    c.add_gate("N1", [2], noise_channel="p", prob=0.4)
    c.add_gate("T_INV", [0, 1])
    c.add_gate("H_INV", [0, 1, 2])
    c.add_gate("M", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    return c


@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_law_of_the_kept_shots_is_that_of_the_state_vector(d):
    circuit = postselected_circuit(d)
    law = noisy_law(circuit)
    assert law.shape == (d,) * 3 and abs(law.sum() - 1) < 1e-9
    sampler = magic.compile_sampler(circuit, seed=8)
    shots = 200_000
    det, obs, gone = sampler.sample(shots, postselect=[0, 1])
    assert sampler._kept[1] is not None and not det.any()
    reference = np.asarray(sampler._model.analysis.reference)
    assert not reference.any()
    want = np.append(law[0, 0], 1 - law[0, 0].sum()) * shots
    seen = np.append(np.bincount(obs[:, 0], minlength=d), gone)
    assert not seen[want < 1e-6].any()
    big = want > 1e-6
    assert big.sum() >= 3 and want[big].min() > 5
    assert stats.chisquare(seen[big], want[big] * shots / want[big].sum()).pvalue > 1e-4
