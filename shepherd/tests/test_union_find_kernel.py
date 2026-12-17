"""
The numba kernel of the union-find decoder against its Python reference.

`CompiledUnionFind.decode_shots` (the kernel) must return the predictions of
`CompiledUnionFind.decode_shots_reference` (`decode_correction` on each shot) exactly, ties
included. The main test compares them on a mix of syndromes for a repetition code, a surface code
and a LaCross code at q = 2, 3 and 5:
  * syndromes sampled from the detector error model at several p,
  * injected faults of several weights (lines of `dem.to_lines()` at random powers),
  * random syndromes, sparse and dense,
  * the same on a second decoder for the same code with every boundary edge removed and two
    detectors without edges added. Its syndromes are mostly ones that no fault set produces, so
    clusters stay invalid through many growth steps and to the end (`complete` is False).
The test counts, on the reference, the syndromes with a cluster that is still invalid after a
growth step, the syndromes that end incomplete, and the clusters solved by each branch of
`min_weight_solution`, and requires all four counts to be positive.

Every comparison runs the kernel three times: with the default `max_cluster_cells`, with a
budget that sends every cluster to the dense elimination, and with a budget of 1 cell, which
sends every cluster with a grown edge to the sparse elimination. All three must equal the
reference. Further down, the sparse elimination is held to `gf_q` on random sparse systems
(the chosen solution itself, not only its observables), and a distance 21 surface code is
decoded above threshold.

The reference is slow, so it runs once per distinct syndrome. The number of syndromes per
(code, q) is 3,000 by default. Set SHEPHERD_UF_EQUIVALENCE_SHOTS=100000 for the full run:

    SHEPHERD_UF_EQUIVALENCE_SHOTS=100000 python -m pytest tests/test_union_find_kernel.py -s
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim.dem import DetectorErrorModel  # noqa: E402

import shepherd.decoders.union_find as uf  # noqa: E402
from shepherd import gf_q  # noqa: E402
from shepherd.benchmarking.ler import z_memory_circuit  # noqa: E402
from shepherd.codes.css import lacross_code, repetition_code, surface_code  # noqa: E402
from shepherd.decoders.union_find import CompiledUnionFind, QuditUnionFindDecoder  # noqa: E402

SHOTS = int(os.environ.get("SHEPHERD_UF_EQUIVALENCE_SHOTS", "3000"))

# name -> (code constructor, rounds). Small on purpose: the reference decodes every distinct
# syndrome, and a dense random syndrome puts the whole model into one cluster.
CASES = {
    "repetition": (lambda q: repetition_code(5, q), 3),
    "surface": (lambda q: surface_code(3, q), 2),
    "lacross": (lambda q: lacross_code(7, 3, q), 0),
}
SAMPLE_PS = (0.02, 0.08, 0.2)
FAULT_WEIGHTS = (1, 2, 3, 4, 6, 9)
DENSITIES = (0.05, 0.15, 0.4, 1.0)
ALL_DENSE = 1 << 28     # a max_cluster_cells that no cluster of these tests reaches


def _compile(code, rounds, p=0.05):
    dem = DetectorErrorModel.from_circuit(z_memory_circuit(code, p=p, rounds=rounds))
    return dem, QuditUnionFindDecoder().compile_decoder_for_dem(dem)


def _without_boundary(compiled: CompiledUnionFind) -> CompiledUnionFind:
    """
    The same edges without the ones on a single detector, and two more detectors that no edge
    touches. A syndrome is producible only if each connected component can cancel its own
    charge, and never when one of the two new detectors fired.
    """
    keep = [e for e, dets in enumerate(compiled.edge_dets) if len(dets) > 1]
    return CompiledUnionFind(
        dimension=compiled.dimension, num_detectors=compiled.num_detectors + 2,
        num_observables=compiled.num_observables,
        edge_dets=[compiled.edge_dets[e] for e in keep],
        edge_coefs=[compiled.edge_coefs[e] for e in keep],
        edge_obs=compiled.edge_obs[keep], edge_prob=compiled.edge_prob[keep])


def _edge_vectors(compiled: CompiledUnionFind) -> np.ndarray:
    v = np.zeros((compiled.num_edges, compiled.num_detectors), dtype=np.int64)
    for e, (dets, coefs) in enumerate(zip(compiled.edge_dets, compiled.edge_coefs)):
        v[e, list(dets)] = coefs
    return v


def _fault_syndromes(vectors, q, rng, count):
    """Syndromes of `count` faults: w edges (repeats allowed) at powers in 1..q-1, several w."""
    parts = []
    for w, n in zip(FAULT_WEIGHTS, _split(count, len(FAULT_WEIGHTS))):
        idx = rng.integers(0, len(vectors), size=(n, w))
        powers = rng.integers(1, q, size=(n, w))
        # Reduced before the sum: at q near 2**31 one product of residues takes 62 bits.
        parts.append((powers[:, :, None] * vectors[idx] % q).sum(axis=1) % q)
    return np.vstack(parts)


def _random_syndromes(num_detectors, q, rng, count):
    """Random values on a random subset of the detectors, at several densities."""
    parts = []
    for density, n in zip(DENSITIES, _split(count, len(DENSITIES))):
        mask = rng.random((n, num_detectors)) < density
        parts.append(rng.integers(0, q, size=(n, num_detectors)) * mask)
    return np.vstack(parts)


def _open_syndromes(opened: CompiledUnionFind, rng, count):
    """
    Syndromes for a decoder made by `_without_boundary`: a third are faults on its edges, a
    third are faults plus a value on one or both of the detectors without edges, and a third are
    random.
    """
    q, nd = opened.dimension, opened.num_detectors - 2
    thirds = _split(count, 3)
    faults = np.zeros((thirds[0] + thirds[1], nd + 2), dtype=np.int64)
    faults[:, :nd] = _fault_syndromes(_edge_vectors(opened)[:, :nd], q, rng, len(faults))
    extra = rng.integers(0, q, size=(thirds[1], 2))
    extra[extra.sum(axis=1) == 0, 0] = 1
    faults[thirds[0]:, nd:] = extra
    det = np.vstack([faults, _random_syndromes(nd + 2, q, rng, thirds[2])])
    assert det.shape == (count, nd + 2)
    return det


def _split(count, parts):
    return [count // parts + (i < count % parts) for i in range(parts)]


def _compare(compiled: CompiledUnionFind, det: np.ndarray, monkeypatch) -> dict[str, int]:
    """
    Asserts that the kernel and the reference agree on every row of det. Returns what the
    reference met on the distinct rows: syndromes with a cluster that failed a validity test
    after a growth step, syndromes that ended incomplete, and clusters solved by enumeration and
    by the greedy descent.
    """
    q = compiled.dimension
    seen = {"distinct": 0, "invalid_during_growth": 0, "incomplete": 0, "enumerated": 0,
            "greedy": 0, "nonzero_incomplete": 0}
    failed_tests = [0]

    solve_cluster = compiled._solve_cluster
    decode_correction = compiled.decode_correction
    min_weight_solution = uf.min_weight_solution

    def counting_solve_cluster(dets, edges, s):
        x = solve_cluster(dets, edges, s)
        failed_tests[0] += x is None
        return x

    def counting_decode_correction(syndrome):
        failed_tests[0] = 0
        edges, powers, complete = decode_correction(syndrome)
        seen["invalid_during_growth"] += failed_tests[0] > 0
        seen["incomplete"] += not complete
        seen["nonzero_incomplete"] += (not complete) and len(edges) > 0
        return edges, powers, complete

    def counting_min_weight_solution(x0, kernel, q_):
        if kernel.shape[0]:
            seen["enumerated" if q_ ** kernel.shape[0] <= uf.ENUM_CAP else "greedy"] += 1
        return min_weight_solution(x0, kernel, q_)

    monkeypatch.setattr(compiled, "_solve_cluster", counting_solve_cluster, raising=False)
    monkeypatch.setattr(compiled, "decode_correction", counting_decode_correction, raising=False)
    monkeypatch.setattr(uf, "min_weight_solution", counting_min_weight_solution)

    unique, inverse = np.unique(det, axis=0, return_inverse=True)
    seen["distinct"] = len(unique)
    reference = compiled.decode_shots_reference(unique)[inverse.reshape(-1)]
    monkeypatch.undo()

    predicted = compiled.decode_shots(det)
    assert predicted.dtype == np.int64 and predicted.shape == reference.shape
    wrong = np.nonzero((predicted != reference).any(axis=1))[0]
    assert wrong.size == 0, (f"{wrong.size} of {len(det)} predictions differ, first at syndrome "
                             f"{det[wrong[0]].tolist()}: kernel {predicted[wrong[0]].tolist()}, "
                             f"reference {reference[wrong[0]].tolist()}")
    assert predicted.min(initial=0) >= 0 and predicted.max(initial=0) < q

    # The same predictions from the dense elimination alone and from the sparse one alone.
    budget = compiled.max_cluster_cells
    try:
        compiled.max_cluster_cells = ALL_DENSE
        assert np.array_equal(compiled.decode_shots(det), reference)
        assert not compiled.last_sparse_rows.any()
        compiled.max_cluster_cells = 1
        by_sparse = compiled.decode_shots(det)
        wrong = np.nonzero((by_sparse != reference).any(axis=1))[0]
        assert wrong.size == 0, (f"sparse path: {wrong.size} of {len(det)} predictions differ, "
                                 f"first at syndrome {det[wrong[0]].tolist()}")
        # A cluster with a grown edge has at least 2 cells. Only a syndrome whose defects all
        # sit on detectors without edges grows none.
        nonzero = (det % q != 0).any(axis=1)
        assert not compiled.last_sparse_rows[~nonzero].any()
        assert compiled.last_sparse_rows.sum() > 0.9 * nonzero.sum()
    finally:
        compiled.max_cluster_cells = budget
    return seen


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("name", CASES)
def test_kernel_matches_reference(name, q, monkeypatch):
    make, rounds = CASES[name]
    code = make(q)
    dem, compiled = _compile(code, rounds)
    nd = dem.num_detectors
    rng = np.random.default_rng([q, len(name), SHOTS])

    # 70% on the decoder of the DEM: sampled, injected faults, random.
    n_sampled = 3 * SHOTS // 10
    n_faults = 25 * SHOTS // 100
    n_random = 15 * SHOTS // 100
    n_open = SHOTS - n_sampled - n_faults - n_random
    sampled = []
    for k, (p, n) in enumerate(zip(SAMPLE_PS, _split(n_sampled, len(SAMPLE_PS)))):
        other = DetectorErrorModel.from_circuit(z_memory_circuit(code, p=p, rounds=rounds))
        assert other.num_detectors == nd
        sampled.append(np.asarray(other.sample(n, seed=1000 * q + k)[0], dtype=np.int64) % q)
    det = np.vstack(sampled + [_fault_syndromes(_edge_vectors(compiled), q, rng, n_faults),
                               _random_syndromes(nd, q, rng, n_random)])
    assert det.shape == (n_sampled + n_faults + n_random, nd)
    closed = _compare(compiled, det, monkeypatch)

    # 30% on the decoder without boundary edges and with two isolated detectors.
    opened = _without_boundary(compiled)
    assert 0 < opened.num_edges < compiled.num_edges
    det_open = _open_syndromes(opened, rng, n_open)
    open_ = _compare(opened, det_open, monkeypatch)

    total = {k: closed[k] + open_[k] for k in closed}
    print(f"\n{name} q={q}: {len(det) + len(det_open)} syndromes, {total['distinct']} distinct, "
          f"all identical. Reference: {total['invalid_during_growth']} with a cluster invalid "
          f"after a growth step, {total['incomplete']} incomplete "
          f"({total['nonzero_incomplete']} of them with a correction from other clusters), "
          f"{total['enumerated']} clusters enumerated, {total['greedy']} by greedy descent")
    assert total["invalid_during_growth"] > 0
    assert total["incomplete"] > 0 and total["nonzero_incomplete"] > 0
    assert closed["incomplete"] == 0          # with boundary edges every syndrome is producible
    assert total["enumerated"] > 0 and total["greedy"] > 0


# -- large q -----------------------------------------------------------------------------------------

LARGE_QS = (257, 65537, 1000003, 2147483629)   # primes. The last is just below 2**31.


def _hand_built(kind: str, q: int, rng) -> CompiledUnionFind:
    """
    A decoder from a hand-built edge list with random non-zero coefficients mod q.
    `dem.to_lines()` lists (q**r - 1) / (q - 1) lines for a rank r mechanism, so it cannot give
    the edges at large q.

    "repetition": 3 rounds of the 5 checks of a length 6 chain. Edges join neighbours in space
    and in time, and the two ends of each round have a boundary edge.
    "surface": a 4 x 5 grid of detectors. Edges join neighbours, the left and right columns have
    boundary edges, and every second cell has a hyperedge on three of its corners.
    """
    rows, cols = (3, 5) if kind == "repetition" else (4, 5)
    edges = []
    for r in range(rows):
        edges += [(r * cols,), (r * cols + cols - 1,)]
        edges += [(r * cols + c, r * cols + c + 1) for c in range(cols - 1)]
        if r + 1 < rows:
            edges += [(r * cols + c, (r + 1) * cols + c) for c in range(cols)]
    if kind == "surface":
        edges += [(r * cols + c, r * cols + c + 1, (r + 1) * cols + c)
                  for r in range(rows - 1) for c in range(cols - 1) if (r + c) % 2 == 0]
    return CompiledUnionFind(
        dimension=q, num_detectors=rows * cols, num_observables=2, edge_dets=edges,
        edge_coefs=[tuple(int(v) for v in rng.integers(1, q, size=len(e))) for e in edges],
        edge_obs=rng.integers(0, q, size=(len(edges), 2)), edge_prob=np.full(len(edges), 0.01))


@pytest.mark.parametrize("q", LARGE_QS)
@pytest.mark.parametrize("kind", ("repetition", "surface"))
def test_kernel_matches_reference_at_large_q(kind, q, monkeypatch):
    rng = np.random.default_rng([q, len(kind)])
    compiled = _hand_built(kind, q, rng)
    nd = compiled.num_detectors
    det = np.vstack([_fault_syndromes(_edge_vectors(compiled), q, rng, 450),
                     _random_syndromes(nd, q, rng, 250)])
    closed = _compare(compiled, det, monkeypatch)
    opened = _without_boundary(compiled)
    open_ = _compare(opened, _open_syndromes(opened, rng, 300), monkeypatch)
    total = {k: closed[k] + open_[k] for k in closed}
    assert total["distinct"] > 900
    assert total["invalid_during_growth"] > 0 and total["nonzero_incomplete"] > 0
    assert closed["incomplete"] == 0
    assert total["greedy"] > 0
    assert (total["enumerated"] > 0) == (q == 257)      # q**1 > ENUM_CAP for the larger q

    # An exact law that needs no oracle: one fault on an edge between two or three detectors
    # grows to a cluster of that edge alone, and the prediction is power * (its observables).
    inner = [e for e, dets in enumerate(compiled.edge_dets) if len(dets) > 1]
    powers = rng.integers(1, q, size=len(inner))
    single = powers[:, None] * _edge_vectors(compiled)[inner] % q
    expected = powers[:, None] * compiled.edge_obs[inner] % q
    assert np.array_equal(compiled.decode_shots(single), expected)
    assert np.array_equal(compiled.decode_shots_reference(single), expected)


def test_large_q_costs_no_more_than_small_q():
    # The same graph and the same fault positions at q = 5 and at q = 2147483629. A loop over
    # the residues would make the second run take hours. The bound is loose on purpose.
    import time
    times = {}
    for q in (5, 2147483629):
        rng = np.random.default_rng(77)
        compiled = _hand_built("surface", q, rng)
        det = _fault_syndromes(_edge_vectors(compiled), q, np.random.default_rng(78), 3000)
        compiled.decode_shots(det[:10])
        start = time.perf_counter()
        compiled.decode_shots(det)
        times[q] = time.perf_counter() - start
    assert times[2147483629] < 20 * times[5] + 1.0, times


# -- sparse input ------------------------------------------------------------------------------------

def _to_sparse(det, q):
    rows, cols = np.nonzero(det % q)
    ptr = np.zeros(det.shape[0] + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(rows, minlength=det.shape[0]))
    return ptr, cols, det[rows, cols]


@pytest.mark.parametrize("q", (3, 2147483629))
def test_sparse_input_matches_dense(q):
    rng = np.random.default_rng(q)
    compiled = _hand_built("surface", q, rng)
    nd = compiled.num_detectors
    det = np.vstack([_fault_syndromes(_edge_vectors(compiled), q, rng, 600),
                     np.zeros((3, nd), dtype=np.int64),
                     _random_syndromes(nd, q, rng, 300)])
    expected = compiled.decode_shots(det)
    assert expected.any()
    ptr, idx, val = _to_sparse(det, q)
    assert np.array_equal(compiled.decode_shots_sparse(ptr, idx, val), expected)
    # Other dtypes, values that are not reduced, and listed defects whose value is 0 mod q.
    assert np.array_equal(compiled.decode_shots_sparse(ptr.astype(np.int32), idx.astype(np.uint16),
                                                       val - q), expected)
    full_ptr = np.arange(len(det) + 1) * nd
    full_idx = np.tile(np.arange(nd), len(det))
    assert np.array_equal(compiled.decode_shots_sparse(full_ptr, full_idx, det.reshape(-1)),
                          expected)
    assert compiled.decode_shots_sparse([0], [], []).shape == (0, 2)
    assert not compiled.decode_shots_sparse([0, 0, 0], [], []).any()


def test_sparse_input_is_checked():
    compiled = _hand_built("repetition", 3, np.random.default_rng(1))
    nd = compiled.num_detectors
    good = ([0, 2, 3], [1, 4, 0], [1, 2, 1])
    assert compiled.decode_shots_sparse(*good).shape == (2, 2)
    for ptr, idx, val, message in [
        ([0, 2, 3], [4, 1, 0], [1, 2, 1], "strictly increasing"),
        ([0, 2, 3], [1, 1, 0], [1, 2, 1], "strictly increasing"),
        ([0, 2, 3], [1, nd, 0], [1, 2, 1], "detector indices"),
        ([0, 2, 3], [-1, 4, 0], [1, 2, 1], "detector indices"),
        ([1, 2, 3], [1, 4, 0], [1, 2, 1], "shot_ptr"),
        ([0, 2, 2], [1, 4, 0], [1, 2, 1], "shot_ptr"),
        ([0, 3, 2, 3], [1, 4, 5], [1, 2, 1], "shot_ptr"),
        ([], [], [], "shot_ptr"),
        ([0, 2, 3], [1, 4, 0], [1, 2], "values has"),
        ([[0, 2, 3]], [1, 4, 0], [1, 2, 1], "1-D"),
    ]:
        with pytest.raises(ValueError, match=message):
            compiled.decode_shots_sparse(ptr, idx, val)


# -- the linear algebra of the kernel against gf_q and min_weight_solution -------------------------

def _kernel_solution(a, b, q, cap):
    """What the kernel computes for H = a, s = b: the chosen solution, or None."""
    m, n = a.shape
    buf = np.hstack([a % q, (b % q).reshape(-1, 1)]).astype(np.int32).reshape(-1).copy()
    pivots = np.empty(m + 1, dtype=np.int64)
    forward = uf._eliminate(buf.copy(), m, n, q, pivots, False)
    rank = uf._eliminate(buf, m, n, q, pivots, True)
    assert (forward < 0) == (rank < 0) and (rank < 0 or forward == rank)
    if rank < 0:
        return None
    x = np.empty(max(n, 1), dtype=np.int64)
    scratch = [np.empty(n + 1, dtype=np.int64) for _ in range(5)]
    uf._min_weight_from_rref(buf, n, rank, q, pivots, cap, x, *scratch)
    return x[:n]


def _sparse_solution(a, b, q, cap):
    """
    What `_sparse_cluster` computes for H = a, s = b: the chosen solution, or None. The cluster
    is every row of a in order, and its grown edges are the columns of a in order.
    """
    m, n = a.shape
    if n == 0:
        return None if (b % q).any() else np.zeros(0, dtype=np.int64)
    a = a % q
    mnext = np.append(np.arange(1, m), -1).astype(np.int64)
    gnext = np.append(np.arange(1, n), -1).astype(np.int64)
    ghead = np.zeros(m, dtype=np.int64)
    columns = [np.nonzero(a[:, j])[0] for j in range(n)]
    edge_ptr = np.zeros(n + 1, dtype=np.int64)
    edge_ptr[1:] = np.cumsum([len(c) for c in columns])
    edge_det = np.concatenate(columns).astype(np.int64)
    edge_coef = np.concatenate([a[c, j] for j, c in enumerate(columns)]).astype(np.int64)
    sval = (b % q).astype(np.int64)
    row_of, col_edge = np.empty(m, dtype=np.int64), np.empty(n, dtype=np.int64)
    x, info = np.full(n, -1, dtype=np.int64), np.zeros(3, dtype=np.int64)
    args = (mnext, sval, row_of, ghead, gnext, edge_ptr, edge_det, edge_coef, col_edge, x, info)
    # No fallback to dense (0 cells), and the full node range.
    solvable = uf._sparse_cluster(0, m, n, q, cap, False, 0, uf.MAX_SPARSE_NODES, *args)
    assert solvable in (0, 1)
    assert (x == -1).all()                                  # a validity test writes no solution
    assert uf._sparse_cluster(0, m, n, q, cap, True, 0, uf.MAX_SPARSE_NODES, *args) == solvable
    # With m nodes allowed, the identity alone: either no pivot needs fill, or it reports 3.
    tight = uf._sparse_cluster(0, m, n, q, cap, True, 0, m, mnext, sval, row_of, ghead, gnext,
                               edge_ptr, edge_det, edge_coef, col_edge, x.copy(), info.copy())
    assert tight in (solvable, 3)
    if not solvable:
        return None
    assert np.array_equal(col_edge, np.arange(n)) and info[0] >= m
    return x


def _residual(a, x, b, q):
    """(a @ x - b) mod q in Python integers: at q near 2**31 the sum overflows int64."""
    return (a.astype(object) @ x.astype(object) - b.astype(object)) % q


@pytest.mark.parametrize("q", (2, 3, 5, 7))
@pytest.mark.parametrize("cap", (uf.ENUM_CAP, 30, 1))
def test_elimination_and_min_weight_match_reference(q, cap):
    # cap = 1 sends every non-trivial kernel to the greedy descent, 30 splits them, and ENUM_CAP
    # enumerates up to q**m <= 4096.
    rng = np.random.default_rng([q, cap])
    solvable = unsolvable = 0
    for _ in range(600):
        m, n = int(rng.integers(1, 8)), int(rng.integers(0, 12))
        a = rng.integers(0, q, size=(m, n)) * (rng.random((m, n)) < rng.choice([0.2, 0.5, 1.0]))
        if rng.random() < 0.7:
            b = a @ (rng.integers(0, q, size=n) * (rng.random(n) < 0.5)) % q
        else:
            b = rng.integers(0, q, size=m)
        expected = gf_q.solve_with_kernel(a, b, q)
        got = _kernel_solution(a, b, q, cap)
        if expected is None:
            unsolvable += 1
            assert got is None
            assert _sparse_solution(a, b, q, cap) is None
        else:
            solvable += 1
            assert np.array_equal(got, uf.min_weight_solution(*expected, q, cap)), (a, b)
            assert np.array_equal(_sparse_solution(a, b, q, cap), got), (a, b)
    assert solvable > 100 and unsolvable > 20


@pytest.mark.parametrize("q", (2, 3, 5, 7, 65537, 1000003, 2147483629))
@pytest.mark.parametrize("cap", (uf.ENUM_CAP, 1))
def test_sparse_elimination_matches_gf_q_on_sparse_systems(q, cap):
    # Larger systems than above, with columns on 1 to 4 rows as the edges of a decoder have.
    # The sparse elimination must return a correction that reproduces the right-hand side, and
    # the very solution `min_weight_solution` picks from what `gf_q` returns, whether the
    # kernel is trivial or not. An unsolvable system must be reported as such.
    rng = np.random.default_rng([q, cap, 5])
    solvable = unsolvable = trivial_kernel = large_kernel = 0
    for _ in range(150):
        m = int(rng.integers(2, 40))
        # A third of the systems have fewer columns than rows, so some have no solution.
        n = int(rng.integers(1, m)) if rng.random() < 0.33 else int(rng.integers(1, 80))
        a = np.zeros((m, n), dtype=np.int64)
        for j in range(n):
            rows = rng.choice(m, size=min(m, int(rng.integers(1, 5))), replace=False)
            a[rows, j] = rng.integers(1, q, size=len(rows))
        if rng.random() < 0.75:
            b = _residual(a, rng.integers(0, q, size=n) * (rng.random(n) < 0.3),
                          np.zeros(m, dtype=np.int64), q).astype(np.int64)
        else:
            b = rng.integers(0, q, size=m)
        expected = gf_q.solve_with_kernel(a, b, q)
        got = _sparse_solution(a, b, q, cap)
        if expected is None:
            unsolvable += 1
            assert got is None
            continue
        solvable += 1
        trivial_kernel += expected[1].shape[0] == 0
        large_kernel += expected[1].shape[0] > 12
        assert got.min() >= 0 and got.max() < q
        assert not _residual(a, got, b, q).any()            # the correction reproduces s
        assert np.array_equal(got, uf.min_weight_solution(*expected, q, cap)), (a, b)
    assert solvable > 60 and unsolvable > 5 and trivial_kernel > 5 and large_kernel > 20


# -- the greedy descent of the reference against the loop over every a it replaced ----------------

def _greedy_by_full_scan(x0, kernel, q):
    """The greedy branch of `min_weight_solution` as it was: every a in 1..q-1 for every row."""
    x = x0 % q
    weight = int(np.count_nonzero(x))
    steps_per_row = []
    improved = True
    while improved:
        improved = False
        for k in kernel:
            accepted = 0
            for a in range(1, q):
                y = (x + a * k) % q
                wy = int(np.count_nonzero(y))
                if wy < weight:
                    x, weight, improved = y, wy, True
                    accepted += 1
            steps_per_row.append(accepted)
    return x, max(steps_per_row, default=0)


@pytest.mark.parametrize("q", (2, 3, 5, 7, 17))
def test_greedy_descent_matches_full_scan(q):
    # cap = 0 sends every kernel to the greedy branch. Half of the inputs come from a linear
    # system, as in the decoder. The other half are arbitrary x0 and kernel rows, dense and
    # sparse, where one row often accepts several steps one after another.
    rng = np.random.default_rng(900 + q)
    most_steps = several_rows = 0
    for trial in range(1500):
        n = int(rng.integers(1, 14))
        if trial % 2:
            m = int(rng.integers(1, 6))
            a = rng.integers(0, q, size=(m, n)) * (rng.random((m, n)) < 0.5)
            x0, kernel = gf_q.solve_with_kernel(a, a @ rng.integers(0, q, size=n) % q, q)
        else:
            rows = int(rng.integers(1, 6))
            kernel = rng.integers(0, q, size=(rows, n)) * (rng.random((rows, n)) < rng.choice([0.3, 0.7, 1.0]))
            x0 = rng.integers(0, q, size=n) * (rng.random(n) < rng.choice([0.5, 1.0]))
        expected, steps = _greedy_by_full_scan(x0, kernel, q)
        most_steps = max(most_steps, steps)
        several_rows += kernel.shape[0] > 1
        got = uf.min_weight_solution(x0, kernel, q, cap=0)
        if kernel.shape[0]:
            assert np.array_equal(got, expected), (x0, kernel)
    assert several_rows > 500
    # Some row accepted more than one step in a pass. At q = 3 none can: a second step at a = 2
    # after one at a = 1 would return to the x the first step improved on.
    if q > 3:
        assert most_steps > 1


# -- the entry point --------------------------------------------------------------------------------

def test_input_dtypes_and_unreduced_values():
    for q, dtypes in ((2, (np.bool_, np.uint8, np.int8, np.int32, np.uint64)),
                      (5, (np.uint8, np.int16, np.int64))):
        dem, compiled = _compile(surface_code(3, q), 2, 0.08)
        det = np.asarray(dem.sample(400, seed=3)[0], dtype=np.int64) % q
        expected = compiled.decode_shots_reference(det)
        assert expected.any()
        for dtype in dtypes:
            assert np.array_equal(compiled.decode_shots(det.astype(dtype)), expected), dtype
        shift = np.random.default_rng(q).integers(-3, 4, size=det.shape) * q
        assert np.array_equal(compiled.decode_shots(det + shift), expected)
        assert np.array_equal(compiled.decode_shots_reference(det + shift), expected)
        assert np.array_equal(compiled.decode_shots(np.asfortranarray(det)), expected)
        assert np.array_equal(compiled.decode_shots(det.tolist()), expected)


def test_no_state_between_shots_and_pickling():
    dem, compiled = _compile(lacross_code(7, 3, 3), 0, 0.1)
    rng = np.random.default_rng(8)
    det = np.vstack([np.asarray(dem.sample(1500, seed=4)[0], dtype=np.int64) % 3,
                     _random_syndromes(dem.num_detectors, 3, rng, 500)])
    first = compiled.decode_shots(det)
    order = rng.permutation(len(det))
    assert np.array_equal(compiled.decode_shots(det[order]), first[order])
    assert np.array_equal(compiled.decode_shots(det), first)
    for row in (0, 700, 1999):                # a shot alone decodes as it does inside the batch
        assert np.array_equal(compiled.decode_shots(det[row:row + 1])[0], first[row])
    reloaded = pickle.loads(pickle.dumps(compiled))
    assert not any(name in compiled.__getstate__() for name in CompiledUnionFind._DERIVED)
    assert np.array_equal(reloaded.decode_shots(det), first)
    assert np.array_equal(reloaded.decode_shots_reference(det[:50]), first[:50])


def test_shapes_and_empty_models():
    dem, compiled = _compile(repetition_code(3, 3), 0)
    nd, no = compiled.num_detectors, compiled.num_observables
    assert compiled.decode_shots(np.zeros((0, nd), dtype=np.int64)).shape == (0, no)
    assert not compiled.decode_shots(np.zeros((4, nd), dtype=np.int64)).any()
    for bad in (np.zeros(nd, dtype=np.int64), np.zeros((2, nd + 1), dtype=np.int64),
                np.zeros((2, nd - 1), dtype=np.int64)):
        with pytest.raises(ValueError, match="detections has shape"):
            compiled.decode_shots(bad)
        with pytest.raises(ValueError, match="detections has shape"):
            compiled.decode_shots_reference(bad)

    # No edges at all: every non-zero syndrome is an invalid cluster that cannot grow.
    bare = CompiledUnionFind(dimension=3, num_detectors=3, num_observables=2, edge_dets=[],
                             edge_coefs=[], edge_obs=np.zeros((0, 2), dtype=np.int64),
                             edge_prob=np.zeros(0))
    det = np.array([[0, 0, 0], [1, 2, 0], [0, 0, 2]])
    assert np.array_equal(bare.decode_shots(det), np.zeros((3, 2), dtype=np.int64))
    assert np.array_equal(bare.decode_shots_reference(det), np.zeros((3, 2), dtype=np.int64))
    assert bare.decode_correction(det[1])[2] is False

    # No observables.
    blind = CompiledUnionFind(dimension=3, num_detectors=2, num_observables=0,
                              edge_dets=[(0, 1), (0,)], edge_coefs=[(1, 2), (1,)],
                              edge_obs=np.zeros((2, 0), dtype=np.int64), edge_prob=np.ones(2))
    assert blind.decode_shots(np.array([[1, 1], [0, 2]])).shape == (2, 0)


# -- the cluster size budget -------------------------------------------------------------------------

def test_max_cluster_cells_setting_is_checked():
    assert QuditUnionFindDecoder().params == {"max_cluster_cells": uf.DEFAULT_MAX_CLUSTER_CELLS, "edges": "auto"}
    assert uf.DEFAULT_MAX_CLUSTER_CELLS * 4 == 1 << 16          # int32 cells: 64 KiB
    assert QuditUnionFindDecoder(max_cluster_cells=7).params == {"max_cluster_cells": 7, "edges": "auto"}
    dem, _ = _compile(repetition_code(3, 3), 0)
    compiled = QuditUnionFindDecoder(max_cluster_cells=7).compile_decoder_for_dem(dem)
    assert compiled.max_cluster_cells == 7
    assert pickle.loads(pickle.dumps(compiled)).max_cluster_cells == 7
    for bad in (0, -1, 2.5, "8", None, True):
        with pytest.raises(ValueError, match="max_cluster_cells must be a positive int"):
            QuditUnionFindDecoder(max_cluster_cells=bad)
        with pytest.raises(ValueError, match="max_cluster_cells must be a positive int"):
            _hand_built_with_budget(bad)


def _hand_built_with_budget(budget, q=3, seed=3):
    base = _hand_built("surface", q, np.random.default_rng(seed))
    return CompiledUnionFind(
        dimension=q, num_detectors=base.num_detectors, num_observables=base.num_observables,
        edge_dets=base.edge_dets, edge_coefs=base.edge_coefs, edge_obs=base.edge_obs,
        edge_prob=base.edge_prob, max_cluster_cells=budget)


@pytest.mark.parametrize("q", (3, 65537, 1000003, 2147483629))
def test_cluster_above_the_budget_takes_the_sparse_path(q):
    default = _hand_built_with_budget(ALL_DENSE, q)
    nd, ne = default.num_detectors, default.num_edges
    rng = np.random.default_rng(q)
    spanning = rng.integers(1, q, size=(1, nd))                 # every detector fires
    # 60 single faults. Their clusters need 35 cells at most.
    sparse = (rng.integers(1, q, size=(60, 1))
              * _edge_vectors(default)[rng.integers(0, ne, size=60)] % q)
    det = np.vstack([sparse[:40], spanning, sparse[40:]])
    expected = default.decode_shots_reference(det)
    assert np.array_equal(default.decode_shots(det), expected)
    assert not default.last_sparse_rows.any() and default.last_sparse_fill == (0, 0)

    # The largest matrix the reference builds for the spanning syndrome, in cells.
    sizes = []
    cluster_matrix = default._cluster_matrix
    default._cluster_matrix = lambda dets, edges: (sizes.append(len(dets) * (len(edges) + 1)),
                                                   cluster_matrix(dets, edges))[1]
    assert default.decode_correction(spanning[0])[2]
    del default._cluster_matrix
    cells = max(sizes)
    assert cells > nd * ne // 2
    only_row_40 = np.arange(len(det)) == 40

    exact = _hand_built_with_budget(cells, q)
    assert np.array_equal(exact.decode_shots(det), expected)   # the budget itself is dense
    assert not exact.last_sparse_rows.any()

    # One cell below the need of the spanning cluster, and far below it: only that shot takes
    # the sparse path, nothing is refused and no prediction changes.
    for budget in (cells - 1, 200):
        tight = _hand_built_with_budget(budget, q)
        assert np.array_equal(tight.decode_shots(det), expected)
        assert np.array_equal(tight.last_sparse_rows, only_row_40)
        nodes, entries = tight.last_sparse_fill
        # A cluster this small can fill past its dense size and be redone densely.
        assert nd <= nodes <= nd * nd and 0 <= entries <= nd * ne
        assert np.array_equal(tight.decode_shots_sparse(*_to_sparse(det, q)), expected)
        assert np.array_equal(tight.last_sparse_rows, only_row_40)
        assert np.array_equal(tight.decode_shots(sparse), default.decode_shots(sparse))
        assert not tight.last_sparse_rows.any()
    # Neither attribute is pickled.
    assert pickle.loads(pickle.dumps(tight)).last_sparse_rows is None


def _chain(m: int, q: int, budget: int) -> CompiledUnionFind:
    """m detectors in a row: an edge between neighbours and a boundary edge at each end."""
    rng = np.random.default_rng([m, q])
    edges = [(0,)] + [(t, t + 1) for t in range(m - 1)] + [(m - 1,)]
    return CompiledUnionFind(
        dimension=q, num_detectors=m, num_observables=1, edge_dets=edges,
        edge_coefs=[tuple(int(v) for v in rng.integers(1, q, size=len(e))) for e in edges],
        edge_obs=rng.integers(0, q, size=(len(edges), 1)), edge_prob=np.full(len(edges), 0.01),
        max_cluster_cells=budget)


@pytest.mark.parametrize("q", (3, 2147483629))
def test_chain_cluster_falls_back_to_dense(q, monkeypatch):
    # A chain whose detectors all fire is the worst case of the sparse elimination: E fills
    # to about m**2 / 2 nodes of 28 bytes, more than the 4 * m * (n + 1) bytes of the dense
    # matrix. It must give up before it holds more than that and return the dense result.
    m = 300
    chain = _chain(m, q, 1 << 10)
    det = np.random.default_rng(q).integers(1, q, size=(4, m))
    expected = chain.decode_shots_reference(det)
    assert np.array_equal(chain.decode_shots(det), expected)
    assert chain.last_sparse_rows.all() and chain.last_dense_fallbacks >= 4
    nodes, entries = chain.last_sparse_fill
    dense_bytes = 4 * m * (chain.num_edges + 1)
    assert 28 * nodes <= dense_bytes + 28 * 2 * m            # it stopped at the dense size
    # Without the fallback the same shots decode sparsely, with the same predictions and a
    # fill above the dense size.
    monkeypatch.setattr(uf, "DENSE_FALLBACK_MAX_CELLS", 0)
    assert np.array_equal(chain.decode_shots(det), expected)
    assert chain.last_dense_fallbacks == 0
    assert 28 * chain.last_sparse_fill[0] > dense_bytes


@pytest.mark.parametrize("q", (3, 2147483629))
def test_fill_of_free_columns_falls_back_to_dense(q):
    # [I_m | D]: m boundary edges, then k edges on every detector. The m pivots leave E the
    # identity (28 m bytes), and each later column is free and adds m entries of R (8 m bytes).
    # The fill passes the dense matrix's 4 m (n + 1) bytes only on the free columns after the
    # last pivot, so the elimination must check after those too. The dense path then gives the
    # same solution as the sparse one.
    m, k = 8, 10
    n = m + k
    rng = np.random.default_rng(q % 1000)
    a = np.hstack([np.eye(m, dtype=np.int64), rng.integers(1, q, size=(m, k))])
    b = rng.integers(0, q, size=m)
    columns = [np.nonzero(a[:, j])[0] for j in range(n)]
    edge_ptr = np.zeros(n + 1, dtype=np.int64)
    edge_ptr[1:] = np.cumsum([len(c) for c in columns])

    def run(fallback_cells):
        x, info = np.full(n, -1, dtype=np.int64), np.zeros(3, dtype=np.int64)
        status = uf._sparse_cluster(
            0, m, n, q, 1, True, fallback_cells, uf.MAX_SPARSE_NODES,
            np.append(np.arange(1, m), -1).astype(np.int64), b.astype(np.int64),
            np.empty(m, dtype=np.int64), np.zeros(m, dtype=np.int64),
            np.append(np.arange(1, n), -1).astype(np.int64), edge_ptr,
            np.concatenate(columns).astype(np.int64),
            np.concatenate([a[c, j] for j, c in enumerate(columns)]).astype(np.int64),
            np.empty(n, dtype=np.int64), x, info)
        return status, x, info

    assert 28 * m + 8 * m * k > 4 * m * (n + 1) > 28 * m
    status, x, info = run(1 << 28)
    assert status == 2 and (x == -1).all() and info[0] == m
    status, x, _ = run(0)                                    # no fallback: the sparse solution
    assert status == 1
    assert np.array_equal(x, _kernel_solution(a, b, q, 1))
    assert not _residual(a, x, b, q).any()


def test_sparse_node_limit_is_a_named_error(monkeypatch):
    # The node links are int32. The limit is far out of reach of a test, so it is lowered.
    chain = _chain(300, 3, 1 << 10)
    det = np.random.default_rng(1).integers(1, 3, size=(6, 300))
    det[:3] = 0
    det[:3, 5] = 1                                          # three shots with one small cluster
    monkeypatch.setattr(uf, "DENSE_FALLBACK_MAX_CELLS", 0)
    monkeypatch.setattr(uf, "MAX_SPARSE_NODES", 2000)
    with pytest.raises(ValueError, match=r"row 3 of the detections passed to decode_shots: .*"
                                         r"max_cluster_cells = 1024 needs more than 2000"):
        chain.decode_shots(det)
    assert np.array_equal(chain.decode_shots(det[:3]), chain.decode_shots_reference(det[:3]))


def test_sparse_path_shots_reach_the_results():
    from shepherd import worker
    from shepherd.stats import AnonTaskStats, TaskStats

    compiled = _hand_built_with_budget(200)
    nd, q = compiled.num_detectors, compiled.dimension
    rng = np.random.default_rng(11)
    spanning = rng.integers(1, q, size=nd)
    single = np.asarray(_edge_vectors(compiled)[3])
    det = np.array([single, spanning, single, spanning, spanning, 0 * single])
    assert compiled.deduplicate_syndromes
    # The worker decodes the 3 distinct rows, and the count is over the 6 shots.
    predictions, count = worker._decode_batch_counted(compiled, det, compiled.num_observables)
    assert np.array_equal(predictions, compiled.decode_shots(det)) and count == 3
    assert np.array_equal(worker.decode_batch(compiled, det, compiled.num_observables), predictions)

    class Plain:                                            # a decoder without the attribute
        deduplicate_syndromes = False

        def decode_shots(self, detections):
            return np.zeros((len(detections), 2), dtype=np.int64)

    assert worker._decode_batch_counted(Plain(), det, 2)[1] == 0

    batch = AnonTaskStats(shots=6, errors=1, seconds=0.5, sparse_path_shots=3)
    assert (batch + batch).sparse_path_shots == 6
    total = TaskStats("id", "union_find", shots=6, errors=1, sparse_path_shots=3) + batch
    assert total.sparse_path_shots == 6 and total.to_row()["sparse_path_shots"] == 6
    assert TaskStats.from_row(total.to_row()) == total
    old_row = TaskStats("id", "union_find", shots=6, errors=1).to_row()
    assert "sparse_path_shots" not in old_row               # rows without sparse shots are unchanged
    assert TaskStats.from_row(old_row).sparse_path_shots == 0


def test_distance_21_decodes_above_threshold():
    # A distance 21 surface code memory experiment with circuit-level noise far above threshold.
    # Almost every detector fires and one cluster spans the model: its dense matrix would have
    # more than 10**8 cells. The sparse elimination holds a few megabytes.
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.noise_model import NoiseModel

    q, L = 3, 21
    code = LogicalErrorRate(q, rounds="d").build(surface_code(L, q))
    for p in (0.02, 0.05):
        dem = DetectorErrorModel.from_circuit(NoiseModel.circuit_level(q, p, two_qudit="N2").apply(code))
        compiled = QuditUnionFindDecoder().compile_decoder_for_dem(dem)
        assert compiled.max_cluster_cells == uf.DEFAULT_MAX_CLUSTER_CELLS
        det = np.asarray(dem.sample(3, seed=5)[0], dtype=np.int64)
        predictions = compiled.decode_shots(det)
        assert predictions.shape == (3, dem.num_observables)
        assert compiled.last_sparse_rows.all()
        assert compiled.last_dense_fallbacks == 0           # the fill stays far below dense
        nodes, entries = compiled.last_sparse_fill
        assert nodes > dem.num_detectors                    # a cluster of the size of the model
        assert 28 * nodes + 8 * entries < 64 * 2 ** 20      # bytes held by one elimination
        # The same shots with every cluster on the sparse path.
        compiled.max_cluster_cells = 1
        assert np.array_equal(compiled.decode_shots(det), predictions)


def test_version_is_4():
    # 4: "auto" resolves to "generators" at every q, which changes predictions.
    assert QuditUnionFindDecoder.version == 4
