"""Tests for `bit_packed=True` in `DetectorErrorModel.sample` and `CompiledDemSampler.sample`.

The packed rows are `np.packbits(rows, axis=1, bitorder="little")` of the rows the call draws without the
flag, on the same stream, so calls with and without it continue one stream.
"""

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism
from tests.test_dem_sampler_compiled import _MIXED, _model


def _pack(a):
    return np.packbits(a.astype(bool), axis=1, bitorder="little")


def _assert_packed(dense, packed):
    for u, v in zip(dense, packed):
        assert v.dtype == np.uint8
        assert v.shape == (u.shape[0], (u.shape[1] + 7) // 8)
        assert np.array_equal(_pack(u), v)


@pytest.mark.parametrize("n_det, n_obs", [(0, 0), (0, 3), (1, 1), (8, 0), (9, 2), (70, 17)])
@pytest.mark.parametrize("shots", [0, 1, 63, 64, 65, 255, 257, 1000])
def test_sample_bit_packed_is_packbits_of_the_rows(n_det, n_obs, shots):
    n_mech = 30 if n_det + n_obs else 0
    dem = _model(2, n_det, n_obs, n_mech, _MIXED)
    _assert_packed(dem.sample(shots, 11), dem.sample(shots, 11, bit_packed=True))


def test_sample_bit_packed_without_mechanisms():
    dem = DetectorErrorModel(2, 13, 2, [])
    det, obs = dem.sample(40, 3, bit_packed=True)
    assert det.shape == (40, 2) and obs.shape == (40, 1)
    assert not det.any() and not obs.any()


@pytest.mark.parametrize("split", [[0, 1, 255, 256, 257, 100, 3000], [700, 13, 513, 64, 65]])
def test_compiled_calls_of_every_kind_continue_one_stream(split):
    dem = _model(2, 70, 5, 40, _MIXED)
    ref = dem.compile_sampler(9)
    got = dem.compile_sampler(9)
    for i, n in enumerate(split):
        rows = ref.sample(n)
        kind = i % 4
        if kind == 0:
            _assert_packed(rows, got.sample(n, bit_packed=True))
        elif kind == 1:
            assert all(np.array_equal(u, v) for u, v in zip(rows, got.sample(n)))
        elif kind == 2:
            got.sample_sparse(n)
        else:
            det, obs, fired = got.sample(n, True, bit_packed=True)
            _assert_packed(rows, (det, obs))
            assert len(fired.offsets) == n + 1


def test_compiled_bit_packed_with_postselect():
    dem = _model(2, 20, 3, 25, _MIXED)
    mask = [0, 5, 19]
    rows = dem.compile_sampler(4).sample(500, postselect=mask)
    packed = dem.compile_sampler(4).sample(500, postselect=mask, bit_packed=True)
    _assert_packed(rows[:2], packed[:2])
    assert rows[2] == packed[2]
    rows = dem.sample(500, 4, postselect=mask)
    packed = dem.sample(500, 4, postselect=mask, bit_packed=True)
    _assert_packed(rows[:2], packed[:2])
    assert rows[2] == packed[2]


def test_packed_remainder_to_sparse_does_not_allocate_dense_detector_rows():
    import tracemalloc

    width = 16_387
    dem = DetectorErrorModel(2, width, 1, [ErrorMechanism(0.5, [{0: 1, width - 1: 1, width: 1}])])
    ref, sampler = (dem.compile_sampler(7) for _ in range(2))
    for s in (ref, sampler):
        s.sample(1, bit_packed=True)
        s.sample_sparse(1)  # warm the conversion before measuring its allocations
        s.sample(255, bit_packed=True)
    # ref resumes the same stream but keeps its detector rows packed for the oracle.
    det, obs = ref.sample(255, bit_packed=True)
    tracemalloc.start()
    try:
        sparse, got_obs = sampler.sample_sparse(255)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    fired = det[:, 0] & 1
    expected_offsets = np.cumsum(np.r_[0, 2 * fired])
    np.testing.assert_array_equal(sparse.offsets, expected_offsets)
    np.testing.assert_array_equal(sparse.detector_index, np.tile([0, width - 1], int(fired.sum())))
    np.testing.assert_array_equal(sparse.value, np.ones(expected_offsets[-1], dtype=np.int64))
    np.testing.assert_array_equal(_pack(got_obs), obs)
    assert sparse.value.dtype == np.int64
    assert peak < 4 << 20  # a dense int64 temporary would be over 31 MiB


@pytest.mark.parametrize("d", [3, 5, 4])
def test_bit_packed_needs_qubits(d):
    dem = _model(d, 4, 1, 5, _MIXED)
    with pytest.raises(ValueError, match="bit_packed=True needs qubits"):
        dem.sample(10, 1, bit_packed=True)
    with pytest.raises(ValueError, match="bit_packed=True needs qubits"):
        dem.compile_sampler(1).sample(10, bit_packed=True)


@pytest.mark.parametrize("n_mech", [0, 5])
@pytest.mark.parametrize("bit_packed", [False, True])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("postselect", [None, [0]])
def test_every_sample_call_refuses_a_negative_shot_count_alike(n_mech, bit_packed, fast, postselect):
    """DetectorErrorModel.sample raised NumPy's 'negative dimensions' unless fast, the sampler's message elsewhere."""
    dem = _model(2, 4, 1, n_mech, _MIXED)
    for shots in (-1, np.int64(-1)):
        with pytest.raises(ValueError, match=r"^cannot draw -1 shots$"):
            dem.sample(shots, 1, bit_packed=bit_packed, fast=fast, postselect=postselect)
        with pytest.raises(ValueError, match=r"^cannot draw -1 shots$"):
            dem.compile_sampler(1, fast=fast).sample(shots, bit_packed=bit_packed, postselect=postselect)
