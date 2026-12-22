"""
Sparse detector rows of `CompiledDemSampler.sample_sparse` and the iterator forms of the sampler.

The oracle is the dense sampler on the same seed: `sample_sparse` must list exactly the non-zero
entries of the rows `sample` returns, in increasing detector order, through any split of the
shots between calls of either kind, with and without the fired lists and post-selection, at any
thread count. The fired lists of a sparse call are also replayed with `apply_fired`, which is an
independent computation of the rows from the lists.
"""

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism, SparseDetectors
import sdim.dem as dem_module
import sdim.fault_count as fc

from .test_dem_fired import RECORDED, SPLITS as FINGERPRINT_SPLITS, digest, lists_of, model_of
from tests._streams import dem_chain_only, dem_default_only

DIMENSIONS = [2, 3, 6, 65537, 1000003, 2147483629]
SPLITS = (1, 7, 255, 256, 257, 513)


def dtypes_for(d):
    """Every dtype a sampler of dimension q accepts, and "auto"."""
    out = ["auto"]
    for dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
        if np.iinfo(dt).max >= d - 1:
            out.append(np.dtype(dt))
    return out


def nonzeros(rows):
    """The sparse form of dense rows, computed with NumPy: (offsets, indices, values)."""
    r, c = np.nonzero(rows)
    offsets = np.zeros(rows.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=rows.shape[0]), out=offsets[1:])
    return offsets, c.astype(np.int64), rows[r, c]


def check_sparse(sparse, rows, d, dtype):
    """sparse lists exactly the non-zero entries of rows, in the promised layout."""
    assert isinstance(sparse, SparseDetectors)
    offsets, indices, values = nonzeros(rows)
    assert sparse.offsets.dtype == np.int64 and sparse.detector_index.dtype == np.int64
    assert sparse.value.dtype == dtype
    assert np.array_equal(sparse.offsets, offsets)
    assert np.array_equal(sparse.detector_index, indices)
    assert np.array_equal(sparse.value, values)
    v = sparse.value.astype(np.int64)
    assert ((v >= 1) & (v <= d - 1)).all()
    # Strictly increasing within each shot.
    step = np.diff(sparse.detector_index)
    inside = np.ones(len(step), dtype=bool)
    starts = sparse.offsets[1:-1]
    inside[starts[(starts > 0) & (starts < len(sparse.detector_index))] - 1] = False
    assert (step[inside] > 0).all()
    assert np.array_equal(sparse.to_dense(rows.shape[1]), rows)


@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_sparse_rows_are_the_nonzeros_of_the_dense_rows(d, kind):
    dem = model_of(d, kind)
    for dtype in dtypes_for(d):
        dense = dem.compile_sampler(seed=3, dtype=dtype)
        sparse = dem.compile_sampler(seed=3, dtype=dtype)
        rows, obs = dense.sample(1500)
        got, got_obs = sparse.sample_sparse(1500)
        check_sparse(got, rows, d, dense.dtype)
        assert got_obs.dtype == dense.dtype and np.array_equal(got_obs, obs)


def test_sparse_stream_across_accumulator_widths():
    # Same output dtype, different scratch dtypes (uint8 and uint32). Both sparse kernels
    # must select the right overload when switching between models in the same process.
    # To reproduce the original collision reliably on glibc, start Python with
    # GLIBC_TUNABLES=glibc.malloc.tcache_count=0 MALLOC_PERTURB_=42.
    for d in (3, 65537, 3):
        dem = model_of(d, "mixed")
        sampler = dem.compile_sampler(seed=5, dtype=np.int64)
        parts = []
        for i, n in enumerate(FINGERPRINT_SPLITS):
            sparse, obs, *_ = sampler.sample_sparse(n, return_fired=bool(i % 2))
            parts.extend((sparse.to_dense(dem.num_detectors), obs))
        assert digest(*parts) == RECORDED[f"{d}/mixed/5/int64"]


def call(sampler, kind, n, mask):
    """One call of the given kind, as (dense rows, obs, fired or None, kept or None)."""
    nd = sampler.num_detectors
    sparse = kind.startswith("sparse")
    fired = "fired" in kind
    post = "post" in kind
    method = sampler.sample_sparse if sparse else sampler.sample
    out = method(n, fired, postselect=mask) if post else method(n, fired)
    rows = out[0].to_dense(nd) if sparse else out[0]
    if sparse:
        assert np.array_equal(out[0].to_dense(nd), rows)
    return rows, out[1], out[2] if fired else None, out[-1] if post else None


KINDS = ["dense", "dense_fired", "dense_post", "dense_fired_post", "sparse", "sparse_fired", "sparse_post",
         "sparse_fired_post"]


@dem_default_only
@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_mixed_calls_split_anywhere_give_one_call(d, kind):
    dem = model_of(d, kind)
    nd = dem.num_detectors
    rng = np.random.default_rng(d % 1009)
    mask = np.array([1, 5])
    total = 3000
    want_rows, want_obs, want_fired = dem.compile_sampler(seed=9).sample(total, True)
    want_lists = lists_of(want_fired)
    sampler = dem.compile_sampler(seed=9)
    done = 0
    while done < total:
        n = min(total - done, int(rng.choice(SPLITS)))
        k = KINDS[int(rng.integers(len(KINDS)))]
        rows, obs, fired, discarded = call(sampler, k, n, mask)
        part_rows, part_obs = want_rows[done:done + n], want_obs[done:done + n]
        part_lists = want_lists[done:done + n]
        if discarded is not None:
            keep = ~part_rows[:, mask].any(axis=1)
            assert discarded == n - int(keep.sum())
            part_rows, part_obs = part_rows[keep], part_obs[keep]
            part_lists = [x for x, k_ in zip(part_lists, keep) if k_]
        assert np.array_equal(rows, part_rows) and np.array_equal(obs, part_obs)
        if fired is not None:
            assert lists_of(fired) == part_lists
            replay_rows, replay_obs = sampler.apply_fired(fired)
            assert np.array_equal(replay_rows, rows) and np.array_equal(replay_obs, obs)
        done += n
    assert sampler._scratch.count <= 1
    assert nd == sampler.num_detectors


@dem_chain_only
@pytest.mark.parametrize("d", DIMENSIONS)
@pytest.mark.parametrize("kind", ["sub", "tab", "mixed"])
def test_mixed_calls_split_anywhere_give_one_call_on_the_chain(d, kind):
    dem = model_of(d, kind)
    nd = dem.num_detectors
    rng = np.random.default_rng(d % 1009)
    mask = np.array([1, 5])
    total = 3000
    want_rows, want_obs, want_fired = dem.compile_sampler(seed=9).sample(total, True)
    want_lists = lists_of(want_fired)
    sampler = dem.compile_sampler(seed=9)
    done = 0
    while done < total:
        n = min(total - done, int(rng.choice(SPLITS)))
        k = KINDS[int(rng.integers(len(KINDS)))]
        rows, obs, fired, discarded = call(sampler, k, n, mask)
        part_rows, part_obs = want_rows[done:done + n], want_obs[done:done + n]
        part_lists = want_lists[done:done + n]
        if discarded is not None:
            keep = ~part_rows[:, mask].any(axis=1)
            assert discarded == n - int(keep.sum())
            part_rows, part_obs = part_rows[keep], part_obs[keep]
            part_lists = [x for x, k_ in zip(part_lists, keep) if k_]
        assert np.array_equal(rows, part_rows) and np.array_equal(obs, part_obs)
        if fired is not None:
            assert lists_of(fired) == part_lists
            replay_rows, replay_obs = sampler.apply_fired(fired)
            assert np.array_equal(replay_rows, rows) and np.array_equal(replay_obs, obs)
        done += n
    assert nd == sampler.num_detectors


@pytest.mark.parametrize("d", [3, 1000003])
def test_fired_lists_of_a_sparse_call_replay_to_its_rows(d):
    dem = model_of(d, "mixed")
    sampler = dem.compile_sampler(seed=4, dtype="auto")
    sparse, obs, fired = sampler.sample_sparse(2000, True)
    rows, replay_obs = dem.apply_fired(fired, dtype=sampler.dtype)
    assert np.array_equal(rows, sparse.to_dense(dem.num_detectors)) and np.array_equal(replay_obs, obs)


@dem_default_only
@pytest.mark.parametrize("threads", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [3, 2147483629])
def test_sparse_rows_do_not_depend_on_the_thread_count(monkeypatch, threads, d):
    dem = model_of(d, "mixed")
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    want_rows, want_obs, want_fired = dem.compile_sampler(seed=2).sample(20_000, True)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
    sampler = dem.compile_sampler(seed=2)
    got = []
    for n in (300, 12_000, 7700):
        got.append(sampler.sample_sparse(n, True))
    rows = np.concatenate([g[0].to_dense(dem.num_detectors) for g in got])
    assert np.array_equal(rows, want_rows)
    assert np.array_equal(np.concatenate([g[1] for g in got]), want_obs)
    assert sum((lists_of(g[2]) for g in got), []) == lists_of(want_fired)
    assert 1 <= sampler._scratch.count <= threads


@dem_chain_only
@pytest.mark.parametrize("threads", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [3, 2147483629])
def test_sparse_rows_do_not_depend_on_the_thread_count_on_the_chain(monkeypatch, threads, d):
    dem = model_of(d, "mixed")
    monkeypatch.setattr(dem_module, "_thread_count", lambda: 1)
    want_rows, want_obs, want_fired = dem.compile_sampler(seed=2).sample(20_000, True)
    monkeypatch.setattr(dem_module, "_thread_count", lambda: threads)
    monkeypatch.setattr(dem_module, "_SAMPLE_PARALLEL_WORK", 0)
    monkeypatch.setattr(fc, "_SAMPLE_PARALLEL_WORK", 0)
    sampler = dem.compile_sampler(seed=2)
    got = []
    for n in (300, 12_000, 7700):
        got.append(sampler.sample_sparse(n, True))
    rows = np.concatenate([g[0].to_dense(dem.num_detectors) for g in got])
    assert np.array_equal(rows, want_rows)
    assert np.array_equal(np.concatenate([g[1] for g in got]), want_obs)
    assert sum((lists_of(g[2]) for g in got), []) == lists_of(want_fired)


@pytest.mark.parametrize("chunk_size", [1, 100, 256, 1000, 5000])
@pytest.mark.parametrize("d", [3, 65537])
def test_iterator_chunks_put_together_are_one_call(chunk_size, d):
    dem = model_of(d, "mixed")
    nd = dem.num_detectors
    shots = 3001 if chunk_size > 1 else 300
    for fired in (False, True):
        for post in (None, [2, 3]):
            kw = {} if post is None else {"postselect": post}
            want = dem.compile_sampler(seed=6).sample(shots, fired, **kw)
            dense = list(dem.compile_sampler(seed=6).iter_sample(shots, chunk_size=chunk_size,
                                                                  return_fired=fired, **kw))
            sparse = list(dem.compile_sampler(seed=6).iter_sample_sparse(shots, chunk_size=chunk_size,
                                                                         return_fired=fired, **kw))
            assert len(dense) == len(sparse) == -(-shots // chunk_size)
            for parts in (dense, [(p[0].to_dense(nd),) + tuple(p[1:]) for p in sparse]):
                assert np.array_equal(np.concatenate([p[0] for p in parts]), want[0])
                assert np.array_equal(np.concatenate([p[1] for p in parts]), want[1])
                if fired:
                    assert sum((lists_of(p[2]) for p in parts), []) == lists_of(want[2])
                if post is not None:
                    assert sum(p[-1] for p in parts) == want[-1]


def test_iterators_check_their_arguments_when_called():
    sampler = model_of(3, "mixed").compile_sampler(seed=1)
    for method in (sampler.iter_sample, sampler.iter_sample_sparse):
        with pytest.raises(ValueError, match="chunk_size"):
            method(10, chunk_size=0)
        with pytest.raises(ValueError, match="cannot draw"):
            method(-1)
        with pytest.raises(TypeError):
            method(10, chunk_size=2.5)
        with pytest.raises(ValueError, match="postselect"):
            method(10, postselect=[99])
        assert list(method(0)) == []
    # Nothing was drawn by the refused calls or the empty iterators.
    want = model_of(3, "mixed").compile_sampler(seed=1).sample(10)[0]
    assert np.array_equal(sampler.sample(10)[0], want)


def test_postselection_check_stops_at_the_first_masked_detector():
    offsets = np.array([0, 3, 3, 5], dtype=np.int64)
    detectors = np.array([0, 4, 7, 2, 9], dtype=np.int64)
    masked = np.zeros(10, dtype=bool)
    masked[[4, 9]] = True
    keep = np.empty(3, dtype=bool)
    dem_module._postselect_sparse_check(offsets, detectors, masked, keep)
    assert keep.tolist() == [False, True, False]


def test_models_and_calls_with_nothing_to_list():
    empty = DetectorErrorModel(5, 4, 1, [])
    sparse, obs, fired, discarded = empty.compile_sampler(seed=0).sample_sparse(7, True, postselect=[0])
    assert sparse.offsets.tolist() == [0] * 8 and len(sparse.value) == 0 and obs.shape == (7, 1)
    assert discarded == 0 and fired.num_shots == 7
    no_detectors = DetectorErrorModel(3, 0, 1, [ErrorMechanism(0.5, [{0: 1}])])
    sparse, obs = no_detectors.compile_sampler(seed=0).sample_sparse(300)
    assert sparse.num_shots == 300 and len(sparse.detector_index) == 0
    assert np.array_equal(obs, no_detectors.compile_sampler(seed=0).sample(300)[1])
    sampler = model_of(3, "mixed").compile_sampler(seed=0)
    sparse, obs = sampler.sample_sparse(0)
    assert sparse.num_shots == 0 and obs.shape == (0, sampler.num_observables)
    with pytest.raises(ValueError, match="cannot draw"):
        sampler.sample_sparse(-1)
    with pytest.raises(ValueError, match="does not fit"):
        sampler.sample_sparse(50)[0].to_dense(1)


def test_output_memory_follows_the_nonzero_count():
    dem = model_of(65537, "sub")
    sparse, obs = dem.compile_sampler(seed=5, dtype="auto").sample_sparse(10_000)
    nnz = len(sparse.value)
    assert sparse.value.dtype == np.uint32
    assert sparse.offsets.nbytes + sparse.detector_index.nbytes + sparse.value.nbytes == 8 * 10_001 + 12 * nnz
    assert sparse.value.base is None and sparse.detector_index.base is None


def sort_case(nd, n, seed):
    """touched, spare, digit_count, passes and marks for n distinct random detectors below nd."""
    rng = np.random.default_rng(seed)
    keys = rng.choice(nd, size=n, replace=False).astype(np.int32)
    marks = np.zeros((nd + 63) // 64, dtype=np.uint64)
    for t in keys.tolist():
        marks[t >> 6] |= np.uint64(1) << np.uint64(t & 63)
    passes = 1
    while passes < 8 and (nd - 1) >> (8 * passes) > 0:
        passes += 1
    touched = np.zeros(nd + 1, dtype=np.int32)
    touched[:n] = keys
    return keys, touched, np.zeros(nd + 1, dtype=np.int32), np.zeros(257, dtype=np.int64), passes, marks


@pytest.mark.parametrize("nd, n, branch", [
    (70_000, 20, "insertion"), (70_000, 33, "radix"), (70_000, 40, "radix"), (2_000_000, 5000, "radix"),
    (300, 40, "bitmap"), (70_000, 4000, "bitmap"), (70_000, 70_000, "bitmap"), (200, 200, "bitmap"),
])
def test_each_sort_branch_matches_np_sort(nd, n, branch):
    for seed in range(3):
        keys, touched, spare, digit_count, passes, marks = sort_case(nd, n, seed)
        radix_steps = passes * (2 * n + 256)
        taken = "insertion" if n <= 32 else ("bitmap" if radix_steps > len(marks) else "radix")
        assert taken == branch
        before = marks.copy()
        dem_module._sort_touched(touched, n, spare, digit_count, passes, marks)
        assert np.array_equal(touched[:n], np.sort(keys))
        assert np.array_equal(marks, before)


@pytest.mark.parametrize("p", [0.002, 0.3])
def test_many_detectors_take_the_radix_and_bitmap_sorts_through_the_sampler(p):
    # 70,000 detectors need three radix passes. At p = 0.002 a shot touches about 50 of them, which
    # the radix sort handles; at p = 0.3 it touches thousands and the bitmap walk is cheaper.
    rng = np.random.default_rng(1)
    nd = 70_000
    mechs = [ErrorMechanism(p, [{int(t): int(rng.integers(1, 3)) for t in rng.choice(nd + 1, 3, replace=False)}])
             for _ in range(nd // 3)]
    dem = DetectorErrorModel(3, nd, 1, mechs)
    rows, obs = dem.compile_sampler(seed=8, dtype="auto").sample(300)
    sparse, sparse_obs = dem.compile_sampler(seed=8, dtype="auto").sample_sparse(300)
    check_sparse(sparse, rows, 3, rows.dtype)
    assert np.array_equal(sparse_obs, obs)
    touched = np.diff(sparse.offsets).mean()
    assert (touched > 2000) == (p > 0.1) and touched > 20
