"""
sdim's native union-find kernel (native/src/decode_growth.cpp) against the numba kernel and the
Python reference: the same predictions, bit for bit, on codes, random graphs with gains, loops and
boundary edges, at primes from 2 to 2147483629. `test_union_find_kernel.py` runs through it too
where the native module is built.
"""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel  # noqa: E402

import shepherd.decoders.union_find as uf  # noqa: E402
from shepherd.benchmarking.ler import z_memory_circuit  # noqa: E402
from shepherd.codes.css import repetition_code, surface_code  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder  # noqa: E402

native = sdim_native()
pytestmark = pytest.mark.skipif(getattr(native, "decode_growth", None) is None,
                                reason="sdim._native without decode_growth")

PRIMES = (2, 3, 5, 7, 65537, 2147483629)


def _by_numba(decoder, det):
    """The numba kernel's predictions and statistics."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(uf, "sdim_native", lambda: None)
        return decoder.decode_shots(det), _statistics(decoder)


def _statistics(decoder):
    return decoder.last_sparse_rows.tolist(), decoder.last_sparse_fill, decoder.last_dense_fallbacks


def _random_graph(rng, q, nd, ne, boundary, balanced, observables=2):
    """
    Random edges on one or two of nd detectors. With `balanced` every loop has gain 1: the
    coefficients come from a factor per detector.
    """
    factor = rng.integers(1, q, size=nd)
    dets, coefs = [], []
    for _ in range(ne):
        if nd == 1 or rng.random() < boundary:
            dets.append((int(rng.integers(nd)),))
            coefs.append((int(rng.integers(1, q)),))
            continue
        u, v = (int(t) for t in rng.choice(nd, size=2, replace=False))
        a = int(rng.integers(1, q))
        if balanced:                           # y(u) c(u) + y(v) c(v) = 0
            c = -a * int(factor[u]) * pow(int(factor[v]), -1, q) % q
        else:
            c = int(rng.integers(1, q))
        dets.append((u, v))
        coefs.append((a, c))
    return CompiledUnionFind(
        dimension=q, num_detectors=nd, num_observables=observables, edge_dets=dets, edge_coefs=coefs,
        edge_obs=rng.integers(0, q, size=(ne, observables)), edge_prob=np.full(ne, 0.01))


def _syndromes(rng, q, nd, shots):
    mask = rng.random((shots, nd)) < rng.choice([0.1, 0.3, 0.8], size=(shots, 1))
    return rng.integers(0, q, size=(shots, nd)) * mask


def _left(decoder, det):
    """How many shots the native kernel leaves."""
    ptr, at, value = decoder._fired(det)
    out = np.zeros((len(det), decoder.num_observables), dtype=np.int64)
    return native.decode_growth(decoder._native_growth(), ptr, at, value, decoder.max_cluster_cells,
                                uf.DENSE_FALLBACK_MAX_CELLS, uf.ENUM_CAP, out, np.empty(len(det), dtype=np.int64),
                                np.zeros(len(det), dtype=np.bool_))


@pytest.mark.parametrize("balanced", (True, False))
@pytest.mark.parametrize("q", PRIMES)
def test_random_graphs_match_the_reference(q, balanced):
    rng = np.random.default_rng([q, balanced])
    decoded = shots = 0
    for _ in range(60):
        nd = int(rng.integers(1, 14))
        graph = _random_graph(rng, q, nd, int(rng.integers(1, 3 * nd + 2)), rng.choice([0.0, 0.1, 0.4]), balanced)
        det = _syndromes(rng, q, nd, 25)
        predicted = graph.decode_shots(det)
        assert np.array_equal(predicted, graph.decode_shots_reference(det))
        kernel = _by_numba(graph, det)[0]
        assert np.array_equal(predicted, kernel)
        shots += len(det)
        decoded += len(det) - _left(graph, det)
        graph.max_cluster_cells = int(rng.integers(1, 60))
        assert np.array_equal(graph.decode_shots(det), predicted)
        seen = _statistics(graph)
        assert seen == _by_numba(graph, det)[1]
    # With loops of gain 1 the native kernel takes every shot, and without them most.
    assert decoded == shots if balanced else decoded > shots // 4


@pytest.mark.parametrize("cap", (1, 9, 4096))
@pytest.mark.parametrize("q", (2, 3, 5))
def test_every_way_to_choose_a_solution(q, cap, monkeypatch):
    # cap 1 sends every cluster with a free column to the greedy descent.
    monkeypatch.setattr(uf, "ENUM_CAP", cap)
    rng = np.random.default_rng([q, cap])
    for _ in range(40):
        nd = int(rng.integers(3, 12))
        graph = _random_graph(rng, q, nd, 3 * nd, 0.2, True)
        det = _syndromes(rng, q, nd, 30)
        assert np.array_equal(graph.decode_shots(det), _by_numba(graph, det)[0])


@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("code, rounds, p", ((repetition_code, 5, 0.05), (surface_code, 3, 0.01),
                                             (surface_code, 3, 0.05)))
def test_circuits_match_the_numba_kernel(q, code, rounds, p):
    dem = DetectorErrorModel.from_circuit(z_memory_circuit(code(5, q), p=p, rounds=rounds))
    decoder = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
    det = np.asarray(dem.compile_sampler(5).sample(400)[0])
    predicted = decoder.decode_shots(det)
    seen = _statistics(decoder)
    kernel, statistics = _by_numba(decoder, det)
    assert np.array_equal(predicted, kernel) and seen == statistics
    # No cluster size sends a shot back, and the reports on large clusters stay right.
    assert _left(decoder, det) == 0
    assert np.array_equal(predicted, pickle.loads(pickle.dumps(decoder)).decode_shots(det))
    lines, _, _, _ = decoder.decode_shots_with_lines(det)
    assert np.array_equal(lines, predicted)


def test_clusters_past_the_dense_fallback_are_left(monkeypatch):
    # The numba kernel may have to refuse those, so it has to see them.
    rng = np.random.default_rng(12)
    graph = _random_graph(rng, 3, 30, 60, 0.1, True)
    graph.max_cluster_cells = 20
    det = _syndromes(rng, 3, 30, 200)
    expected, statistics = _by_numba(graph, det)
    assert _left(graph, det) == 0 and graph.last_sparse_fill == statistics[1]
    monkeypatch.setattr(uf, "DENSE_FALLBACK_MAX_CELLS", 100)
    assert 0 < _left(graph, det) < len(det)
    assert np.array_equal(graph.decode_shots(det), expected)
    assert _statistics(graph) == _by_numba(graph, det)[1]


def test_hyperedges_stay_with_the_numba_kernel():
    three = CompiledUnionFind(dimension=3, num_detectors=3, num_observables=1, edge_dets=[(0, 1, 2), (1,)],
                              edge_coefs=[(1, 2, 1), (1,)], edge_obs=np.array([[1], [2]]),
                              edge_prob=np.array([0.1, 0.1]))
    assert three._native_growth() is None
    det = np.array([[1, 2, 1], [0, 1, 0], [1, 0, 0]])
    assert np.array_equal(three.decode_shots(det), three.decode_shots_reference(det))


def test_threads_share_a_decoder():
    rng = np.random.default_rng(8)
    graph = _random_graph(rng, 3, 40, 90, 0.1, True)
    det = _syndromes(rng, 3, 40, 2000)
    expected = _by_numba(graph, det)[0]
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(graph.decode_shots, [det] * 8):
            assert np.array_equal(got, expected)


@pytest.mark.parametrize("q", (2, 3, 65537))
@pytest.mark.parametrize("dtype", (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
                                   np.int64, np.uint64))
def test_fired_detectors_reads_every_integer_type(dtype, q):
    rng = np.random.default_rng(3)
    high = 2 if dtype is np.bool_ else np.iinfo(dtype).max
    low = 0 if dtype is np.bool_ else np.iinfo(dtype).min
    for shape in ((0, 5), (3, 0), (4, 1), (7, 63), (7, 64), (5, 131)):
        if dtype is np.bool_:
            det = rng.random(shape) < 0.1
        else:
            det = rng.integers(low, high, size=shape, dtype=dtype, endpoint=True) * (rng.random(shape) < 0.2)
            det = det.astype(dtype)
            det[:, ::7] = q if q <= high else 0
        got = native.fired_detectors(det, q)
        for a, b in zip(got, uf._dense_to_sparse(np.ascontiguousarray(det, dtype=np.int64), q)):
            assert a.dtype == np.int64 and np.array_equal(a, b)


def test_layouts_of_the_batch():
    rng = np.random.default_rng(4)
    graph = _random_graph(rng, 5, 20, 50, 0.1, True)
    det = _syndromes(rng, 5, 20, 50)
    expected = graph.decode_shots_reference(det)
    for form in (np.asfortranarray(det), det.astype(">i4"), det.tolist(), det.astype(object),
                 det.astype(np.float64), np.repeat(det, 2, axis=1)[:, ::2]):
        assert np.array_equal(graph.decode_shots(form), expected)
    with pytest.raises(ValueError, match="detections has shape"):
        graph.decode_shots(det[:, :-1])
    with pytest.raises(ValueError, match="detections has shape"):
        graph.decode_shots(det[0])


def test_arguments_are_checked():
    rng = np.random.default_rng(6)
    graph = _random_graph(rng, 3, 6, 12, 0.2, True)
    tables = graph._native_growth()
    ptr, at, value = graph._fired(_syndromes(rng, 3, 6, 4))
    out, rest = np.zeros((4, 2), dtype=np.int64), np.empty(4, dtype=np.int64)

    def run(*args):
        shot_ptr, det, val, cells, cap, *arrays = args
        return native.decode_growth(tables, shot_ptr, det, val, cells, cells, cap, *arrays, np.zeros(4, dtype=np.bool_))

    assert run(ptr, at, value, 1 << 14, 4096, out, rest) == 0
    for bad in ((ptr[:-1], at, value, 1, 1, out, rest), (ptr, at[:-1], value, 1, 1, out, rest),
                (ptr, at + 6, value, 1, 1, out, rest), (ptr, at - 6, value, 1, 1, out, rest),
                (ptr[::-1].copy(), at, value, 1, 1, out, rest), (ptr, at, value, 1, 1, out[:, :1].copy(), rest),
                (ptr, at, value, 1, 1, out, rest[:3])):
        with pytest.raises(ValueError):
            run(*bad)
