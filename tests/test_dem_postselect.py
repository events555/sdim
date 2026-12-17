"""
Tests of post-selection in the DEM samplers.

`sample(shots, postselect=mask)` keeps the shots in which every detector of the
mask is 0 and returns how many it discarded. The oracle is the plain call on the
same seed with the discarded rows dropped by a NumPy filter, and, for the fired
lists, the lists of the plain call at the kept shots and their replay.
"""

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
import sdim.dem as dem_module
import sdim.fault_count as fc

from .test_dem_fired import check_layout, lists_of, model_of

DIMENSIONS = [2, 3, 6, 65537, 1000003, 2147483629]
SPLITS = (1, 7, 255, 256, 257, 513)


def masks(nd, seed=0):
    """Masks of every form: name -> (mask, the indices it names)."""
    rng = np.random.default_rng(seed)
    some = np.sort(rng.choice(nd, size=nd // 3, replace=False))
    as_bool = np.zeros(nd, dtype=bool)
    as_bool[some] = True
    return {
        "bool": (as_bool, some),
        "indices": (rng.permutation(some), some),
        "list": ([int(i) for i in some[::-1]], some),
        "uint8": (some.astype(np.uint8), some),
        "single": (np.array([nd // 2]), np.array([nd // 2])),
        "all": (np.ones(nd, dtype=bool), np.arange(nd)),
        "empty_bool": (np.zeros(nd, dtype=bool), np.arange(0)),
        "empty_list": ([], np.arange(0)),
    }


def filtered(rows, indices):
    """The NumPy filter that post-selection replaces: the bool array of the rows to keep."""
    return ~rows[:, indices].any(axis=1) if len(indices) else np.ones(len(rows), dtype=bool)


def kept_lists(fired, keep):
    lists = lists_of(fired)
    return [lists[s] for s in np.flatnonzero(keep)]


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_kept_rows_are_the_plain_rows_filtered(d, kind):
    dem = model_of(d, kind)
    shots = 700
    det, obs, fired = dem.compile_sampler(seed=5, dtype="auto").sample(shots, return_fired=True)
    mixed = []
    cases = masks(dem.num_detectors, d % 101)
    # The detector that is 0 in the share of shots closest to a half, so that some mask surely mixes.
    half = int(np.argmin(np.abs((det == 0).mean(axis=0) - 0.5)))
    cases["half"] = (np.array([half]), np.array([half]))
    for name, (mask, indices) in cases.items():
        keep = filtered(det, indices)
        for return_fired in (False, True):
            sampler = dem.compile_sampler(seed=5, dtype="auto")
            out = sampler.sample(shots, return_fired, postselect=mask)
            assert len(out) == 3 + return_fired and type(out[-1]) is int
            assert out[-1] == shots - keep.sum(), name
            assert out[0].dtype == det.dtype and out[1].dtype == obs.dtype
            assert np.array_equal(out[0], det[keep]) and np.array_equal(out[1], obs[keep]), name
            if return_fired:
                check_layout(dem, out[2], int(keep.sum()))
                assert lists_of(out[2]) == kept_lists(fired, keep)
                again = sampler.apply_fired(out[2])
                assert np.array_equal(again[0], out[0]) and np.array_equal(again[1], out[1])
            if not len(indices):
                assert out[-1] == 0
        mixed.append(0 < keep.sum() < shots)
    assert any(mixed), "some mask keeps some shots and drops others"
    model_rows = dem.sample(shots, seed=5, dtype="auto")
    got = dem.sample(shots, seed=5, dtype="auto", postselect=masks(dem.num_detectors)["bool"][0])
    keep = filtered(model_rows[0], masks(dem.num_detectors)["bool"][1])
    assert np.array_equal(got[0], model_rows[0][keep]) and np.array_equal(got[1], model_rows[1][keep])
    assert got[2] == shots - keep.sum()


@pytest.mark.parametrize("d", [3, 2147483629])
def test_masks_that_discard_everything_or_nothing(d):
    # Detector 0 is 1 in every shot, detector 3 is touched by no mechanism.
    always = ErrorMechanism(1.0, [{0: 1}, {}], "always", PauliTable(2, [[1, 0]], [1.0]))
    noise = ErrorMechanism(0.3, [{1: 1, 2: d - 1, 4: 1}], "noise")
    dem = DetectorErrorModel(d, 4, 1, [always, noise])
    for return_fired in (False, True):
        out = dem.compile_sampler(seed=1).sample(600, return_fired, postselect=[0, 3])
        assert out[0].shape == (0, 4) and out[1].shape == (0, 1) and out[-1] == 600
        assert out[0].base is None, "no full buffer is kept behind an empty result"
        if return_fired:
            assert out[2].num_shots == 0 and len(out[2].mechanism_index) == 0
        plain = dem.compile_sampler(seed=1).sample(600, return_fired)
        out = dem.compile_sampler(seed=1).sample(600, return_fired, postselect=[3])
        assert out[-1] == 0 and np.array_equal(out[0], plain[0]) and np.array_equal(out[1], plain[1])
        if return_fired:
            assert lists_of(out[2]) == lists_of(plain[2])
    empty = DetectorErrorModel(d, 4, 1, [])
    det, obs, discarded = empty.compile_sampler(seed=1).sample(10, postselect=[0])
    assert det.shape == (10, 4) and discarded == 0
    for model in (dem, empty):
        det, obs, discarded = model.compile_sampler(seed=1).sample(0, postselect=[0])
        assert det.shape == (0, 4) and obs.shape == (0, 1) and discarded == 0


def test_kept_rows_are_the_shrunk_buffer_and_own_their_data():
    dem = model_of(3, "mixed")
    plain = dem.compile_sampler(seed=2).sample(3000)[0]
    most = int(np.argmax((plain == 0).mean(axis=0)))
    for mask in (np.ones(dem.num_detectors, dtype=bool), [most]):
        det, obs, discarded = dem.compile_sampler(seed=2).sample(3000, postselect=mask)
        assert len(det) < 3000 and discarded == 3000 - len(det)
        for array in (det, obs):
            assert array.base is None and array.flags.owndata and array.flags.c_contiguous
            assert array.nbytes == len(det) * array.shape[1] * array.itemsize


def test_arrays_that_do_not_own_their_data_are_sliced_or_copied():
    rows = np.zeros((10, 6), dtype=np.int64)
    rows[[1, 3, 5, 7, 9], 2] = 1
    obs = np.arange(10, dtype=np.int64)[:, None] * np.ones((1, 2), dtype=np.int64)
    det, kept_obs, keep = dem_module._postselect(rows[:, :5], obs.copy(), np.array([2]))
    assert np.array_equal(keep, np.arange(10) % 2 == 0) and det.shape == (5, 5) and det.base is not None
    assert np.array_equal(kept_obs[:, 0], [0, 2, 4, 6, 8])
    rows[[1, 2, 3, 5, 7, 9], 2] = 1
    det, kept_obs, keep = dem_module._postselect(rows[:, :5], obs.copy(), np.array([2]))
    assert det.shape == (4, 5) and det.base is None, "fewer than half kept: copied out"


def _peak_rss_kb() -> int:
    """The peak resident memory of this process, from /proc, in kB."""
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmHWM"))


def test_peak_memory_stays_at_one_call_of_rows():
    # tracemalloc cannot measure this: it counts a realloc that shrinks a block in place as a second
    # block. The resident-memory peak of the process, reset through /proc/self/clear_refs, can.
    try:
        with open("/proc/self/clear_refs", "w") as refs:
            refs.write("5")
        _peak_rss_kb()
    except (OSError, StopIteration):
        pytest.skip("needs Linux's /proc/self/clear_refs to reset the peak resident memory")
    nd, shots = 2000, 20_000
    # Detector i changes with probability 0.02 * 2 / 3, so 60 post-selected detectors keep about 45% of the shots.
    dem = DetectorErrorModel(3, nd, 1, [ErrorMechanism(0.02, [{i: 1}], f"m{i}") for i in range(nd)])
    sampler = dem.compile_sampler(seed=1, dtype=np.uint8)
    sampler.sample(300, postselect=np.arange(60))
    buffer_kb = shots * (nd + 1) / 1024
    with open("/proc/self/clear_refs", "w") as refs:
        refs.write("5")
    start = _peak_rss_kb()
    det, obs, discarded = sampler.sample(shots, postselect=np.arange(60))
    grown = _peak_rss_kb() - start
    assert 0.3 * shots < len(det) < 0.5 * shots
    # Copying the kept rows out would add about 0.45 of the buffer.
    assert grown < 1.15 * buffer_kb, f"the peak grew by {grown} kB for a buffer of {buffer_kb:.0f} kB"


@pytest.mark.parametrize("d", [3, 2147483629])
def test_calls_split_anywhere_give_the_kept_rows_of_one_call(d):
    dem = model_of(d, "mixed")
    mask, indices = masks(dem.num_detectors)["bool"]
    order = SPLITS + SPLITS[::-1] + (100,) * 5
    total = sum(order)
    det, obs, fired = dem.compile_sampler(seed=9).sample(total, return_fired=True)
    whole = lists_of(fired)
    for pattern in range(4):
        sampler = dem.compile_sampler(seed=9)
        row = 0
        for i, n in enumerate(order):
            post = (i + pattern) % 2 == 0
            want_fired = (i + pattern) % 3 == 0
            out = sampler.sample(n, want_fired, **({"postselect": mask} if post else {}))
            keep = filtered(det[row:row + n], indices) if post else np.ones(n, dtype=bool)
            assert np.array_equal(out[0], det[row:row + n][keep]) and np.array_equal(out[1], obs[row:row + n][keep])
            if post:
                assert out[-1] == n - keep.sum()
            if want_fired:
                check_layout(dem, out[2], int(keep.sum()))
                assert lists_of(out[2]) == [whole[row + s] for s in np.flatnonzero(keep)]
            row += n
        assert row == total


@pytest.mark.parametrize("threads", [1, 2, 5])
def test_kept_rows_do_not_depend_on_the_thread_count(monkeypatch, threads):
    dem = model_of(1000003, "mixed")
    mask = masks(dem.num_detectors)["bool"][0]
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    monkeypatch.setattr(fc, "_thread_count", lambda: 1)
    one = dem.compile_sampler(seed=2)
    want = one.sample(40_000, True, postselect=mask)
    want_k = one.sample_with_fault_count(6, 40_000, True, postselect=mask)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(fc, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
    many = dem.compile_sampler(seed=2)
    got = many.sample(40_000, True, postselect=mask)
    got_k = many.sample_with_fault_count(6, 40_000, True, postselect=mask)
    for a, b in ((want, got), (want_k, got_k)):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[3] == b[3]
        assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2]))


@pytest.mark.parametrize("d", [3, 65537, 2147483629])
def test_fault_count_shots_are_post_selected_the_same_way(d):
    dem = model_of(d, "mixed")
    rows = dem.compile_sampler(seed=3).sample_with_fault_count(4, 900)[0]
    mask = indices = np.array([int(np.argmin(np.abs((rows == 0).mean(axis=0) - 0.5)))])
    for return_fired in (False, True):
        plain = dem.compile_sampler(seed=3).sample_with_fault_count(4, 900, return_fired)
        out = dem.compile_sampler(seed=3).sample_with_fault_count(4, 900, return_fired, postselect=mask)
        keep = filtered(plain[0], indices)
        assert 0 < keep.sum() < 900 and out[-1] == 900 - keep.sum()
        assert np.array_equal(out[0], plain[0][keep]) and np.array_equal(out[1], plain[1][keep])
        if return_fired:
            assert lists_of(out[2]) == kept_lists(plain[2], keep)
    sampler = dem.compile_sampler(seed=3)
    first = sampler.sample_with_fault_count(4, 300, postselect=mask)
    second = sampler.sample_with_fault_count(4, 300)
    again = dem.compile_sampler(seed=3)
    again.sample_with_fault_count(4, 300)
    assert np.array_equal(second[0], again.sample_with_fault_count(4, 300)[0]), "the stream moves on as without"
    assert first[-1] + len(first[0]) == 300


def test_refusals_name_the_problem_and_leave_the_stream_alone():
    dem = model_of(3, "mixed")
    nd = dem.num_detectors
    bad = {
        "appears more than once": [1, 4, 1],
        "is not a detector": [0, nd],
        "is not a detector: the model": [-1],
        "one entry per detector": np.ones(nd + 1, dtype=bool),
        "one-dimensional": np.zeros((2, 2), dtype=np.int64),
        "dtype float64": np.array([0.0, 1.0]),
    }
    sampler = dem.compile_sampler(seed=4)
    for message, mask in bad.items():
        for call in (lambda: sampler.sample(10, postselect=mask),
                     lambda: sampler.sample(10, True, postselect=mask),
                     lambda: sampler.sample_with_fault_count(2, 10, postselect=mask),
                     lambda: dem.sample(10, seed=1, postselect=mask)):
            with pytest.raises(ValueError, match=message):
                call()
    with pytest.raises(ValueError, match="is not a detector"):
        sampler.sample(10, postselect=np.array([2**64 - 1], dtype=np.uint64))
    assert np.array_equal(sampler.sample(50)[0], dem.compile_sampler(seed=4).sample(50)[0])
    with pytest.raises(ValueError, match="a mask of 0s and 1s must be a bool array"):
        sampler.sample(10, postselect=np.array([0, 1] * (nd // 2)))
    with pytest.raises(TypeError):
        sampler.sample(10, False, [0])


def test_default_call_never_runs_the_post_selection(monkeypatch):
    dem = model_of(5, "mixed")
    want = dem.compile_sampler(seed=6).sample(500)

    def refuse(*args):
        raise AssertionError("post-selection ran in a call without a mask")

    monkeypatch.setattr(dem_module, "_postselect", refuse)
    sampler = dem.compile_sampler(seed=6)
    got = sampler.sample(500)
    assert len(got) == 2 and np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    assert len(sampler.sample(10, True)) == 3 and len(dem.sample(10, seed=1)) == 2
