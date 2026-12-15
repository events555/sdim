"""
The sparse route of CSSCode against the dense one it replaced.

The oracle is the old dense algorithm (`nullspace`, `quotient_basis`, `inverse` on top of `rref`)
written with Python ints, so it is exact at every q. At small q it is also checked against
`gf_q` itself, which is the code that ran before.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from shepherd import gf_q
from shepherd.codes.css import (CSSCode, hgp, lacross_checks, repetition_checks, repetition_code,
                                surface_code)
from shepherd.gf_q_sparse import (SparseMatrix, kernel_rref, pivot_columns,
                                  product_transpose_is_zero)

SMALL = (2, 3, 5)
LARGE = (65537, 1000003, 2147483629)


# -- the dense oracle, exact ------------------------------------------------------------------------

def _rref(a, q):
    m = [[int(x) % q for x in row] for row in a]
    cols = len(m[0]) if m else 0
    pivots, r = [], 0
    for c in range(cols):
        if r == len(m):
            break
        p = next((i for i in range(r, len(m)) if m[i][c]), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        inv = pow(m[r][c], -1, q)
        m[r] = [x * inv % q for x in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c]:
                f = m[i][c]
                m[i] = [(x - f * y) % q for x, y in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
    return m[:r], pivots


def _nullspace(a, n, q):
    r_mat, pivots = _rref(a, q)
    free = [c for c in range(n) if c not in set(pivots)]
    basis = [[0] * n for _ in free]
    for k, f in enumerate(free):
        basis[k][f] = 1
        for i, pc in enumerate(pivots):
            basis[k][pc] = -r_mat[i][f] % q
    return basis


def _quotient_basis(v, w, q):
    rw, pw = _rref(w, q)
    reduced = [[(x - sum(row[p] * rw[i][j] for i, p in enumerate(pw))) % q
                for j, x in enumerate(row)] for row in v]
    return _rref(reduced, q)[0]


def _dense_logicals(hx, hz, q):
    """(L_X, L_Z) as CSSCode.logical_matrices computed them before the sparse route."""
    n = hx.shape[1]
    lz = _quotient_basis(_nullspace(hx.tolist(), n, q), hz.tolist(), q)
    lx0 = _quotient_basis(_nullspace(hz.tolist(), n, q), hx.tolist(), q)
    k = len(lz)
    assert len(lx0) == k
    if not k:
        return np.zeros((0, n), dtype=np.int64), np.zeros((0, n), dtype=np.int64)
    gram = [[sum(a * b for a, b in zip(x, z)) % q for z in lz] for x in lx0]
    aug, pivots = _rref([row + [int(i == j) for j in range(k)] for i, row in enumerate(gram)], q)
    assert pivots[:k] == list(range(k))
    lx = [[sum(aug[i][k + j] * lx0[j][c] for j in range(k)) % q for c in range(n)] for i in range(k)]
    return np.array(lx, dtype=np.int64), np.array(lz, dtype=np.int64)


def _dense_hgp(h1, h2, q):
    """H_X and H_Z of the hypergraph product, by the Kronecker products of the old code."""
    h1, h2 = np.asarray(h1, dtype=np.int64) % q, np.asarray(h2, dtype=np.int64) % q
    (m1, n1), (m2, n2) = h1.shape, h2.shape
    eye = lambda k: np.eye(k, dtype=np.int64)
    hx = np.hstack([np.kron(h1, eye(n2)), np.kron(eye(m1), h2.T)]) % q
    hz = np.hstack([np.kron(eye(n1), h2), -np.kron(h1.T, eye(m2))]) % q
    return hx, hz


def _same(a, b):
    return a.dtype == b.dtype == np.int64 and a.shape == b.shape and np.array_equal(a, b)


def _seeds(q):
    """(label, H1, H2) classical seeds for hypergraph products, small enough for the oracle."""
    rng = np.random.default_rng(q % 1000)
    rand = lambda m, n: rng.integers(0, q, size=(m, n))
    out = [(f"surface_L{L}", repetition_checks(L, q), repetition_checks(L, q)) for L in (2, 3, 4, 6)]
    out += [("rep_3x5", repetition_checks(3, q), repetition_checks(5, q)),
            ("lacross_open", lacross_checks(6, 2), lacross_checks(6, 2)),
            ("lacross_open_mixed", lacross_checks(7, 3), lacross_checks(5, 2)),
            ("lacross_periodic", lacross_checks(5, 2, True), lacross_checks(5, 2, True)),
            ("lacross_periodic_mixed", lacross_checks(6, 3, True), lacross_checks(4, 2)),
            ("random", rand(3, 5), rand(2, 4)),
            ("random_wide", rand(2, 6), rand(4, 3)),
            ("rank_deficient", np.array([[1, 2, 3, 0], [2, 4, 6, 0], [0, 0, 0, 0]]), rand(3, 4))]
    return out


# -- CSSCode against the oracle ---------------------------------------------------------------------

@pytest.mark.parametrize("q", SMALL + LARGE)
def test_hgp_matrices_equal_dense(q):
    for label, h1, h2 in _seeds(q):
        code = hgp(h1, h2, q, distance=None)
        hx, hz = _dense_hgp(h1, h2, q)
        assert _same(code.H_X, hx) and _same(code.H_Z, hz), label
        assert _same(code.H_X_sparse.to_dense(), hx) and _same(code.H_Z_sparse.to_dense(), hz), label
        lx, lz = code.logical_matrices()
        ex, ez = _dense_logicals(hx, hz, q)
        assert _same(lx, ex) and _same(lz, ez), label
        r_x, r_z = len(_rref(hx.tolist(), q)[1]), len(_rref(hz.tolist(), q)[1])
        assert (code.n, code.k) == (hx.shape[1], hx.shape[1] - r_x - r_z), label
        # A code given as dense arrays takes the same route.
        again = CSSCode(q, hx, hz)
        assert again.H_X is not hx and _same(again.H_X, hx) and _same(again.H_Z, hz)
        assert all(_same(a, b) for a, b in zip(again.logical_matrices(), (ex, ez))), label


@pytest.mark.parametrize("q", SMALL + LARGE)
@pytest.mark.parametrize("L", (2, 3, 5, 8))
def test_named_families_equal_dense(q, L):
    rep = repetition_code(L, q)
    hz = repetition_checks(L, q)
    assert _same(rep.H_Z, hz % q) and rep.H_X.shape == (0, L) and rep.H_X.dtype == np.int64
    assert all(_same(a, b) for a, b in zip(rep.logical_matrices(), _dense_logicals(rep.H_X, hz, q)))
    assert (rep.n, rep.k) == (L, 1)
    s = surface_code(L, q)
    hx, hz = _dense_hgp(hz, hz, q)
    assert _same(s.H_X, hx) and _same(s.H_Z, hz)
    assert all(_same(a, b) for a, b in zip(s.logical_matrices(), _dense_logicals(hx, hz, q)))
    assert (s.n, s.k, s.distance) == (L * L + (L - 1) ** 2, 1, L)


@pytest.mark.parametrize("q", SMALL)
def test_matches_gf_q_at_small_q(q):
    """The routines that ran before, themselves: gf_q on dense arrays."""
    for label, h1, h2 in _seeds(q):
        code = hgp(h1, h2, q, distance=None)
        hx, hz = code.H_X, code.H_Z
        lz = gf_q.quotient_basis(gf_q.nullspace(hx, q), hz, q)
        lx0 = gf_q.quotient_basis(gf_q.nullspace(hz, q), hx, q)
        lx = (gf_q.inverse(lx0 @ lz.T % q, q) @ lx0) % q if lz.shape[0] else lx0
        got_x, got_z = code.logical_matrices()
        assert _same(got_x, lx) and _same(got_z, lz), label
        assert code.k == code.n - gf_q.rank(hx, q) - gf_q.rank(hz, q), label


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_general_css_code_equal_dense(q):
    """A CSS code that is not a hypergraph product: H_Z from the kernel of a random H_X."""
    rng = np.random.default_rng(q % 997)
    for _ in range(6):
        n = int(rng.integers(5, 10))
        hx = rng.integers(0, q, size=(int(rng.integers(1, 4)), n))
        kernel = np.array(_nullspace(hx.tolist(), n, q), dtype=np.int64)
        take = int(rng.integers(0, kernel.shape[0]))
        mix = [[int(x) for x in rng.integers(0, q, size=kernel.shape[0])] for _ in range(take)]
        hz = np.array([[sum(c * int(kernel[i, j]) for i, c in enumerate(row)) % q for j in range(n)]
                       for row in mix], dtype=np.int64).reshape(take, n)
        code = CSSCode(q, hx, hz)
        ex, ez = _dense_logicals(hx % q, hz, q)
        lx, lz = code.logical_matrices()
        assert _same(lx, ex) and _same(lz, ez)
        assert _same(code.H_X, hx % q) and _same(code.H_Z, hz)


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_commutation_check(q):
    hx = np.array([[1, 1, 0, 0]])
    with pytest.raises(ValueError, match="do not commute"):
        CSSCode(q, hx, np.array([[1, 0, 0, 0]]))
    assert CSSCode(q, hx, np.array([[1, 0, 0, 0]]), check=False).n == 4
    assert CSSCode(q, hx, np.array([[1, q - 1, 0, 0], [0, 0, 5, 1]])).n == 4
    # Products that fill 62 bits and cancel only mod q.
    a = q - 1
    assert CSSCode(q, [[a, a, 0]], [[a, 1, 0]]).k == 1
    with pytest.raises(ValueError, match="do not commute"):
        CSSCode(q, [[a, a, 0]], [[a, 0, 0]])
    with pytest.raises(ValueError, match="columns"):
        CSSCode(q, SparseMatrix.from_dense(np.ones((1, 3), dtype=int), q),
                SparseMatrix.from_dense(np.ones((1, 4), dtype=int), q), check=False)


def test_sparse_input_and_field_mismatch():
    q = 5
    code = surface_code(3, q)
    again = CSSCode(q, code.H_X_sparse, code.H_Z_sparse, distance=3)
    assert _same(again.H_X, code.H_X) and _same(again.H_Z, code.H_Z)
    mixed = CSSCode(q, code.H_X_sparse, code.H_Z)
    assert all(_same(a, b) for a, b in zip(mixed.logical_matrices(), code.logical_matrices()))
    with pytest.raises(ValueError, match="F_5"):
        CSSCode(7, code.H_X_sparse, code.H_Z_sparse)
    assert code.H_X is code.H_X                       # built once
    assert code.logical_matrices()[0] is code.logical_matrices()[0]


# -- the sparse routines themselves -----------------------------------------------------------------

@pytest.mark.parametrize("q", SMALL + (7,) + LARGE)
def test_pivots_and_kernel_against_dense(q):
    rng = np.random.default_rng(q % 991 + 1)
    for trial in range(40):
        m, n = int(rng.integers(0, 7)), int(rng.integers(1, 9))
        a = rng.integers(0, q, size=(m, n))
        if trial % 2:
            a = a * (rng.random((m, n)) < 0.4)        # sparse, often rank deficient
        sparse = SparseMatrix.from_dense(a, q)
        assert _same(sparse.to_dense(), a % q)
        r_mat, pivots = _rref(a.tolist(), q)
        assert pivot_columns(sparse) == pivots
        zero = sorted(int(c) for c in rng.choice(n, size=int(rng.integers(0, n)), replace=False))
        # The oracle: the kernel of `a` with one more row e_c for every zero column, row reduced.
        stacked = a.tolist() + [[int(j == c) for j in range(n)] for c in zero]
        expected = _rref(_nullspace(stacked, n, q), q)[0]
        got = kernel_rref(sparse, zero)
        assert _same(got, np.array(expected, dtype=np.int64).reshape(len(expected), n))
    with pytest.raises(ValueError, match="outside"):
        kernel_rref(SparseMatrix.from_dense(np.ones((1, 3), dtype=int), q), [3])


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_from_entries(q):
    rows, cols, vals = [1, 0, 1, 1, 0, 2], [2, 0, 2, 0, 3, 1], [q - 1, 5, 1, 7, -1, q]
    m = SparseMatrix.from_entries((3, 4), rows, cols, vals, q)
    dense = np.zeros((3, 4), dtype=object)
    for r, c, v in zip(rows, cols, vals):
        dense[r, c] = (dense[r, c] + v) % q
    assert _same(m.to_dense(), dense.astype(np.int64))
    assert m.nnz == np.count_nonzero(dense) and np.all(np.diff(m.row_indices()) >= 0)
    assert m.rows()[1] == ([0], [7 % q]) and m.shape == (3, 4)
    with pytest.raises(ValueError, match="outside"):
        SparseMatrix.from_entries((3, 4), [3], [0], [1], q)
    with pytest.raises(ValueError, match="lengths"):
        SparseMatrix.from_entries((3, 4), [0, 1], [0], [1], q)
    with pytest.raises(ValueError, match="2-D"):
        SparseMatrix.from_dense(np.ones(3, dtype=int), q)


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_product_transpose_is_zero(q):
    rng = np.random.default_rng(q % 983)
    for _ in range(30):
        n = int(rng.integers(1, 8))
        a = rng.integers(0, q, size=(int(rng.integers(0, 5)), n)) * (rng.random((1, n)) < 0.7)
        b = rng.integers(0, q, size=(int(rng.integers(0, 5)), n)) * (rng.random((1, n)) < 0.7)
        exact = np.array(a.astype(object).dot(b.astype(object).T) % q, dtype=object)
        assert product_transpose_is_zero(SparseMatrix.from_dense(a, q),
                                         SparseMatrix.from_dense(b, q)) == (not exact.any())
    one = SparseMatrix.from_dense(np.ones((1, 3), dtype=int), q)
    with pytest.raises(ValueError, match="columns"):
        product_transpose_is_zero(one, SparseMatrix.from_dense(np.ones((1, 4), dtype=int), q))
    with pytest.raises(ValueError, match="F_"):
        product_transpose_is_zero(one, SparseMatrix.from_dense(np.ones((1, 3), dtype=int), 11))


@pytest.mark.parametrize("q", SMALL + LARGE)
def test_matmul_is_exact(q):
    rng = np.random.default_rng(q % 977)
    for m, n, p in ((3, 5, 2), (1, 40, 1), (2, 1, 3), (0, 4, 2), (2, 70000, 1)):
        a, b = rng.integers(0, q, size=(m, n)), rng.integers(0, q, size=(n, p))
        if n > 1000:                                   # the worst case: every entry is q - 1
            a[:], b[:] = q - 1, q - 1
            exact = np.full((m, p), n % q, dtype=np.int64)
        else:
            exact = np.array(a.astype(object).dot(b.astype(object)) % q, dtype=np.int64).reshape(m, p)
        assert _same(gf_q.matmul(a, b, q), exact)
    with pytest.raises(ValueError, match="rows"):
        gf_q.matmul(np.ones((2, 3), dtype=int), np.ones((2, 3), dtype=int), q)


@pytest.mark.parametrize("q", LARGE)
def test_quotient_basis_is_exact_at_large_q(q):
    """
    quotient_basis summed products of residues in int64. With four pivots and entries near q - 1
    the sum passes 2**63 at q = 2147483629, where the old code returned a wrong basis.
    """
    rng = np.random.default_rng(5)
    for _ in range(5):
        w = q - 1 - rng.integers(0, 1000, size=(4, 9))
        v = q - 1 - rng.integers(0, 1000, size=(7, 9))
        v[:4] = w                                       # span(w) inside span(v)
        expected = _quotient_basis(v.tolist(), w.tolist(), q)
        assert _same(gf_q.quotient_basis(v, w, q), np.array(expected, dtype=np.int64))


def test_dense_checks_are_read_only():
    """The code computes from the sparse form, so an edit of the dense array must not pass silently."""
    given = np.array([[1, 2, 0], [0, 1, 2]])
    for code in (surface_code(3, 3), CSSCode(3, np.zeros((0, 3), dtype=int), given)):
        for h in (code.H_X, code.H_Z):
            with pytest.raises(ValueError, match="read-only"):
                h[...] = 0
        assert code.k == 1
    given[0, 0] = 2                                     # the caller's own array is untouched
    assert given.flags.writeable and code.H_Z[0, 0] == 1


def test_one_sparse_check_matrix_over_another_field():
    other = SparseMatrix.from_dense(repetition_checks(3, 5), 5)
    with pytest.raises(ValueError, match="H_Z is over F_5"):
        CSSCode(3, np.zeros((0, 3), dtype=int), other)
    with pytest.raises(ValueError, match="H_X is over F_5"):
        CSSCode(3, other, repetition_checks(3, 3), check=False)


# -- cost -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q", (3,) + LARGE)
def test_large_distance_in_seconds(q):
    """L = 61 has 7321 qudits. The dense route needed minutes and two 200 MB arrays."""
    L = 61
    start = time.perf_counter()
    code = surface_code(L, q)
    lx, lz = code.logical_matrices()
    elapsed = time.perf_counter() - start
    assert (code.n, code.k) == (L * L + (L - 1) ** 2, 1)
    assert not code._dense                              # no dense check matrix was built
    # The logical Z is the last column of the first block, and the logical X its last row.
    assert np.array_equal(np.flatnonzero(lz[0]), np.arange(L) * L + L - 1) and set(lz[0]) == {0, 1}
    assert np.array_equal(np.flatnonzero(lx[0]), (L - 1) * L + np.arange(L)) and set(lx[0]) == {0, 1}
    assert elapsed < 10
