"""
Tests of the whole blocks that `sdim.magic.MagicSampler.sample` draws eight at a time.

Once a sampler has drawn enough shots it makes a plan for this. The rows must be those of the compiled
Python walk for the same seed, dense and bit-packed, for every instruction set and thread count, and
the calls before and after the plan is made must continue one stream.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend, magic
from sdim.stim_io import from_stim

from .test_magic_model import noisy_memory
from .test_magic_postselect import cultivation
from .test_magic_sampler_options import noisy_protocol, spp_circuit

SIZES = (100, 300, 20_000, 1, 257, 9000)


def chain(pairs: int):
    """Two chain positions per pair, with faults that cancel on a chain and faults that only cut it."""
    text = ("RX 0 1 2\n" + "T 0\nX_ERROR(0.05) 0\nT_DAG 0\n" * pairs + "T 1\nX_ERROR(0.3) 1\nY_ERROR(0.2) 1\nT_DAG 1\n"
            "Z_ERROR(0.1) 2\nMX 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2]\n")
    return magic.model(from_stim(text), merge=False)


def gauges(n: int):
    """Faults with up to n coins that several axes share."""
    sites = " ".join(map(str, range(n + 1)))
    axes = [f"Z{i}*Z{j}" for i in range(n + 1) for j in range(i)]
    text = "\n".join([
        f"RX {sites}", *(f"TPP {p}" for p in axes), f"X_ERROR(0.1) {sites}", "Y_ERROR(0.03) 0 2",
        *(f"TPP_DAG {p}" for p in reversed(axes)), f"MX {sites}",
        "DETECTOR rec[-1]", *(f"OBSERVABLE_INCLUDE({i}) rec[-{i + 2}]" for i in range(n)),
    ])
    return magic.model(from_stim(text), merge=False)


def wide(n: int, detectors: int):
    """n targets, of which the first ones are detectors. A row then starts its observables anywhere in two words."""
    sites, axes = " ".join(map(str, range(n))), " ".join(map(str, range(0, n, 5)))
    text = "\n".join([f"RX {sites}", f"T {axes}", f"X_ERROR(0.02) {sites}", f"T_DAG {axes}", f"Z_ERROR(0.03) {sites}",
                      f"MX {sites}", *(f"DETECTOR rec[-{i + 1}]" for i in range(detectors)),
                      *(f"OBSERVABLE_INCLUDE({i}) rec[-{detectors + i + 1}]" for i in range(n - detectors))])
    return magic.model(from_stim(text), merge=False)


MODELS = {
    "memory": lambda: magic.model(noisy_memory(2, 5, 4)),
    "protocol": lambda: magic.model(noisy_protocol(2)),
    "no axes": lambda: magic.model(spp_circuit(2)),
    "one word": lambda: chain(10),
    "two words": lambda: chain(50),
    "four words": lambda: chain(100),
    "three gauges": lambda: gauges(3),
    "six gauges": lambda: gauges(6),
    "64 detectors": lambda: wide(67, 64),
    "128 detectors": lambda: wide(128, 128),
    "no detectors": lambda: wide(70, 0),
    "60 detectors": lambda: wide(128, 60),
    "100 detectors": lambda: wide(128, 100),
    "cultivation_d5": lambda: magic.model(cultivation("cultivation_d5")),
    "color5_cultivation": lambda: magic.model(cultivation("color5_cultivation")),
    "ch_cultivation": lambda: magic.model(cultivation("ch_cultivation")),
}


@pytest.fixture
def lanes(monkeypatch):
    """Makes the plan at the first call, for every model and instruction set the extension has a kernel for."""
    if not _backend.native_available():
        pytest.skip("needs sdim._native")

    def plan(self, shots):
        if self._lanes is None:
            self._lanes = self._make_kept_plan(np.zeros(0, dtype=np.int64)) or False
        return self._lanes or None

    monkeypatch.setattr(magic.MagicSampler, "_lane_plan", plan)


def python_rows(model, dtype, sizes, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(magic, "_native_magic_walk", lambda *args: None)
        patch.setattr(magic.MagicSampler, "_lane_plan", lambda self, shots: None)
        sampler = magic.compile_sampler(model, seed=11, dtype=dtype)
        return [sampler.sample(shots) for shots in sizes]


def assert_rows(got, want, packed=False):
    for a, b in zip(got, want, strict=True):
        if packed:
            b = np.packbits(b != 0, axis=1, bitorder="little")
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("name", MODELS)
def test_blocks_are_the_rows_of_the_python_walk(name, isa, lanes, monkeypatch):
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    model = MODELS[name]()
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    for dtype in ("auto", np.int64):
        want = python_rows(model, dtype, SIZES, monkeypatch)
        for threads in (1, 3):
            dense, packed = [magic.compile_sampler(model, seed=11, dtype=dtype) for _ in range(2)]
            for shots, rows in zip(SIZES, want):
                assert_rows(dense.sample(shots, threads=threads), rows)
                assert_rows(packed.sample(shots, bit_packed=True, threads=threads), rows, packed=True)
            # The kernel does not take the outcome tables of the protocol.
            assert bool(dense._lanes) == bool(packed._lanes) == (name != "protocol")


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
def test_the_plan_continues_the_stream(isa, monkeypatch):
    """The first calls come from the older walk, and the later ones from the plan where one is faster."""
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    model = magic.model(noisy_memory(2, 5, 4))
    n = magic._LANE_SHOTS * model.num_mechanisms
    sizes = (1000, n, 777, n)
    want = python_rows(model, "auto", sizes, monkeypatch)
    sampler = magic.compile_sampler(model, seed=11, dtype="auto")
    assert_rows(sampler.sample(sizes[0]), want[0])
    assert sampler._lanes is None
    for shots, rows in zip(sizes[1:], want[1:]):
        assert_rows(sampler.sample(shots), rows)
    assert sampler._lanes is not None and (isa != "avx512" or sampler._lanes)


def test_the_other_calls_share_the_stream(lanes):
    """Calls that list the faults or keep some shots take turns with block draws."""
    model = magic.model(cultivation("cultivation_d5"))
    a, b = [magic.compile_sampler(model, seed=3) for _ in range(2)]
    full = a.sample(9000)
    first = b.sample(3000)
    fired = b.sample(1000, return_fired=True)
    mask = np.arange(b.num_detectors)
    kept = b.sample(2000, postselect=mask)
    last = b.sample(3000)
    assert_rows(first, [rows[:3000] for rows in full])
    assert_rows(fired[:2], [rows[3000:4000] for rows in full])
    keep = ~full[0][4000:6000].any(axis=1)
    assert_rows(kept[:2], [rows[4000:6000][keep] for rows in full])
    assert_rows(last, [rows[6000:] for rows in full])


@pytest.mark.parametrize("packed", [False, True])
def test_the_rows_do_not_depend_on_what_the_memory_held(packed, lanes):
    """The arrays come from a pool of used buffers. The kernel and the partial blocks must write all of them."""
    model = magic.model(cultivation("cultivation_d5"))
    used, clean = [magic.compile_sampler(model, seed=5) for _ in range(2)]
    clean._lanes = False
    clean._lane_plan = lambda shots: None
    for shots in (5000, 5001, 4999, 256, 5100):
        for rows in used.sample(shots, bit_packed=packed):
            rows[...] = 255 if packed else 1  # goes back to the pool like this
        del rows
        clean.sample(shots, bit_packed=packed)
        assert_rows(used.sample(shots, bit_packed=packed), clean.sample(shots, bit_packed=packed))
