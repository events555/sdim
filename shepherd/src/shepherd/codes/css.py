"""
css.py -- qudit CSS codes from their check matrices, and the hypergraph product.

A CSS code over F_q (q prime) is given by H_X and H_Z with H_X @ H_Z.T == 0 mod q. Row r of H_X is
the stabilizer X^{H_X[r, 0]} (x) X^{H_X[r, 1]} (x) ..., and likewise for H_Z with Z. The logical
operators are computed here: Z-logicals span ker(H_X) / rowspace(H_Z) and X-logicals span
ker(H_Z) / rowspace(H_X), paired so that L_X @ L_Z.T == I mod q.

Constructors (the parameter `L` gives the distance d):
    repetition_code(L, q)              [[d, 1, d]], Z checks Z_i Z_{i+1}^-1 only
    surface_code(L, q)                 hgp(rep_L, rep_L): planar code [[d^2 + (d-1)^2, 1, d]]
    lacross_code(n, ell, q, periodic)  hgp(H, H) with H the checks of 1 + x + x^ell, length n
    hgp(H1, H2, q)                     any hypergraph product
"""

from __future__ import annotations

import math

import numpy as np

from shepherd import gf_q
from shepherd.gf_q_sparse import (SparseMatrix, kernel_rref, pivot_columns,
                                  product_transpose_is_zero)
from shepherd.qecc import QECC, PauliString


class CSSCode(QECC, name="css"):
    """
    A CSS code from its check matrices.

    The checks are kept in sparse form (`H_X_sparse`, `H_Z_sparse`), and everything computed from
    them (the commutation test, the rank, the logical operators) works on the non-zero entries.
    The dense arrays `H_X` and `H_Z` are built when they are first read.

    Args:
        dimension: Prime q.
        H_X, H_Z: Check matrices, entries mod q, each with n columns. Either may have no rows.
            Each is an integer array or a `shepherd.gf_q_sparse.SparseMatrix` over F_q.
        distance: The code distance if known (None if not). Only recorded, never computed here.
        label: Name used in task metadata, e.g. "surface_L5".
        family: Code family for grouping results, e.g. "surface".
        check: Verify H_X @ H_Z.T == 0 mod q.

    Raises:
        ValueError: If H_X and H_Z differ in their column count, if a sparse matrix is over
            another field, or if `check` is set and H_X @ H_Z.T is not 0 mod q.
    """

    def __init__(self, dimension: int, H_X, H_Z, *, distance: int | None = None,
                 label: str = "css", family: str = "css", check: bool = True):
        super().__init__(dimension)
        q = dimension
        self._dense: dict[str, np.ndarray] = {}
        self._pivots: dict[str, list[int]] = {}
        for name, h in (("H_X", H_X), ("H_Z", H_Z)):
            if isinstance(h, SparseMatrix) and h.q != q:
                raise ValueError(f"{name} is over F_{h.q} but the code has q = {q}")
        if isinstance(H_X, SparseMatrix) and isinstance(H_Z, SparseMatrix):
            sx, sz = H_X, H_Z
        else:
            hx = (H_X.to_dense() if isinstance(H_X, SparseMatrix)
                  else np.asarray(H_X, dtype=np.int64))
            hz = (H_Z.to_dense() if isinstance(H_Z, SparseMatrix)
                  else np.asarray(H_Z, dtype=np.int64))
            n = hx.shape[1] if hx.ndim == 2 and hx.size else hz.shape[1]
            dx = (hx.reshape(-1, n) if hx.size else np.zeros((0, n), dtype=np.int64)) % q
            dz = (hz.reshape(-1, n) if hz.size else np.zeros((0, n), dtype=np.int64)) % q
            dx.flags.writeable = False
            dz.flags.writeable = False
            self._dense = {"X": dx, "Z": dz}
            sx, sz = SparseMatrix.from_dense(dx, q), SparseMatrix.from_dense(dz, q)
        if sx.shape[1] != sz.shape[1]:
            raise ValueError(f"H_X has {sx.shape[1]} columns but H_Z has {sz.shape[1]}")
        self.H_X_sparse = sx
        self.H_Z_sparse = sz
        if check and not product_transpose_is_zero(sx, sz):
            raise ValueError("H_X @ H_Z.T is not 0 mod q: the X and Z checks do not commute")
        self.distance = distance
        self.label = label
        self.family = family
        self._logicals: tuple[np.ndarray, np.ndarray] | None = None
        self._logical_z: np.ndarray | None = None
        self._logical_x_rref: np.ndarray | None = None

    # -- check matrices -------------------------------------------------------------------------

    def _dense_checks(self, which: str) -> np.ndarray:
        if which not in self._dense:
            sparse = self.H_X_sparse if which == "X" else self.H_Z_sparse
            dense = sparse.to_dense()
            dense.flags.writeable = False
            self._dense[which] = dense
        return self._dense[which]

    @property
    def H_X(self) -> np.ndarray:
        """
        The X checks as a dense, read-only int64 array with entries in [0, q), one row per check.

        The array has checks * n entries and is built on first use. Code that only needs the
        non-zero entries should read `H_X_sparse`.

        The array is read-only. The code computes from the sparse form, so an edit of the dense
        array would not reach `k` or the logical operators. To change the checks, copy the array
        and build a new CSSCode.
        """
        return self._dense_checks("X")

    @property
    def H_Z(self) -> np.ndarray:
        """The Z checks as a dense, read-only int64 array with entries in [0, q). See `H_X`."""
        return self._dense_checks("Z")

    def _pivot_columns(self, which: str) -> list[int]:
        """The pivot columns of the row reduced H_X ("X") or H_Z ("Z"), computed once."""
        if which not in self._pivots:
            self._pivots[which] = pivot_columns(self.H_X_sparse if which == "X"
                                                else self.H_Z_sparse)
        return self._pivots[which]

    # -- parameters -----------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self.H_X_sparse.shape[1]

    @property
    def k(self) -> int:
        return self.n - len(self._pivot_columns("X")) - len(self._pivot_columns("Z"))

    def metadata(self) -> dict:
        """What results rows need to be grouped and normalized: JSON values only."""
        return {"code": self.label, "family": self.family, "n": self.n, "k": self.k,
                "d": self.distance, "q": self.dimension}

    # -- logical operators ----------------------------------------------------------------------

    def logical_z_matrix(self) -> np.ndarray:
        """
        L_Z alone: the second matrix of `logical_matrices`, without computing L_X.

        A Z-basis memory circuit needs only the Z logicals. The change of basis on the X side
        costs k**2 * n operations on dense arrays, which is the larger part for a code whose k
        grows with n.

        Returns:
            An int64 array of shape (k, n) with entries in [0, q), equal to
            `logical_matrices()[1]`. It is computed once.
        """
        if self._logical_z is None:
            self._logical_z = kernel_rref(self.H_X_sparse, self._pivot_columns("Z"))
        return self._logical_z

    def logical_x_rref(self) -> np.ndarray:
        """
        A basis of the X logicals in reduced row echelon form, without the change of basis that
        `logical_matrices` applies to it.

        The rows are the vectors of ker(H_Z) that vanish on the pivot columns of H_X, one per
        class of ker(H_Z) / rowspace(H_X). They span the same classes as L_X, and L_X is an
        invertible k x k combination of them. This is `logical_z_matrix` of the code with H_X
        and H_Z exchanged, so an X-basis memory that reads these rows is the Z-basis memory of
        that code. It costs no dense k x k inverse.

        Returns:
            An int64 array of shape (k, n) with entries in [0, q). It is computed once.
        """
        if self._logical_x_rref is None:
            self._logical_x_rref = kernel_rref(self.H_Z_sparse, self._pivot_columns("X"))
        return self._logical_x_rref

    def logical_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The logical operators, by sparse elimination on the checks.

        L_Z is the reduced row echelon basis of the vectors of ker(H_X) that vanish on the pivot
        columns of H_Z. These vectors represent ker(H_X) / rowspace(H_Z), one per class. The
        X side is the same with X and Z exchanged, followed by the change of basis that makes
        L_X @ L_Z.T the identity. Both matrices are unique, so they do not depend on the
        elimination order. They equal what the dense route
        `gf_q.quotient_basis(gf_q.nullspace(H_X, q), H_Z, q)` gives.

        Returns:
            (L_X, L_Z), each an int64 array of shape (k, n) with entries in [0, q), with
            L_X @ L_Z.T == I mod q and both commuting with the checks. The arrays are computed
            once and the same objects are returned on later calls.

        Raises:
            AssertionError: If the X and Z sides give different numbers of logical operators,
                which cannot happen when H_X @ H_Z.T == 0 mod q.
        """
        if self._logicals is None:
            q = self.dimension
            lz = self.logical_z_matrix()
            lx0 = self.logical_x_rref()
            if lz.shape[0] != lx0.shape[0]:
                raise AssertionError(f"found {lx0.shape[0]} X-logicals but {lz.shape[0]} Z-logicals")
            # Change basis on the X side only, so L_Z keeps its (reduced, sparse-ish) form.
            if lz.shape[0]:
                gram = gf_q.matmul(lx0, lz.T, q)
                lx = gf_q.matmul(gf_q.inverse(gram, q), lx0, q)
            else:
                lx = lx0
            self._logicals = (lx, lz)
        return self._logicals

    def stabilizers(self) -> list[PauliString]:
        q, n = self.dimension, self.n
        zeros = [0] * n
        return ([PauliString(q, 0, row.tolist(), zeros) for row in self.H_X]
                + [PauliString(q, 0, zeros, row.tolist()) for row in self.H_Z])

    def logical_operators(self) -> tuple[list[PauliString], list[PauliString]]:
        q, n = self.dimension, self.n
        lx, lz = self.logical_matrices()
        zeros = [0] * n
        return ([PauliString(q, 0, row.tolist(), zeros) for row in lx],
                [PauliString(q, 0, zeros, row.tolist()) for row in lz])

    def __repr__(self) -> str:
        return (f"CSSCode({self.label!r}, q={self.dimension}, n={self.n}, k={self.k}, "
                f"d={self.distance})")


# -- classical seeds -----------------------------------------------------------------------------

def repetition_checks(L: int, q: int) -> np.ndarray:
    """(d-1) x d checks e_i - e_{i+1} mod q."""
    h = np.zeros((L - 1, L), dtype=np.int64)
    for i in range(L - 1):
        h[i, i], h[i, i + 1] = 1, q - 1
    return h


def lacross_checks(n: int, ell: int, periodic: bool = False) -> np.ndarray:
    """
    Checks of the polynomial 1 + x + x^ell on n bits: row i has ones at i, i+1, i+ell.
    Open boundary: n - ell rows (full rank over every field, so the classical code has
    dimension ell for every q). Periodic: n rows, indices mod n (the dimension then depends on q).
    """
    if not 1 < ell < n:
        raise ValueError(f"need 1 < ell < n, got ell={ell}, n={n}")
    rows = n if periodic else n - ell
    h = np.zeros((rows, n), dtype=np.int64)
    for i in range(rows):
        for s in (0, 1, ell):
            h[i, (i + s) % n] = 1
    return h


def classical_distance(h, q: int, max_codewords: int = 1 << 22) -> float:
    """
    Minimum Hamming weight of a non-zero x with h @ x == 0 mod q, by enumerating the code
    (math.inf for the zero code). Refuses codes with more than `max_codewords` codewords.
    """
    basis = gf_q.nullspace(h, q)
    kc, n = basis.shape
    if kc == 0:
        return math.inf
    total = q ** kc
    if total > max_codewords:
        raise ValueError(f"the code has {total} codewords; raise max_codewords to enumerate it")
    best = n
    powers = q ** np.arange(kc, dtype=np.int64)
    chunk = 1 << 16
    for start in range(1, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.int64)
        coeffs = (idx[:, None] // powers) % q
        words = coeffs @ basis % q
        best = min(best, int(np.count_nonzero(words, axis=1).min()))
    return best


# -- hypergraph product --------------------------------------------------------------------------

def hgp(H1, H2, q: int, *, label: str = "hgp", family: str = "hgp",
        distance: int | None | str = "compute") -> CSSCode:
    """
    Hypergraph product over F_q, on n1*n2 + m1*m2 qudits:
        H_X = [ H1 (x) I_n2 | I_m1 (x) H2^T ]
        H_Z = [ I_n1 (x) H2 | -H1^T (x) I_m2 ]
    The minus sign makes H_X @ H_Z.T == 0 for every q (it does nothing at q = 2).

    distance="compute" uses d = min(d(H1), d(H2), d(H1^T), d(H2^T)) over the codes that are not
    zero (Tillich-Zemor), with each classical distance found by enumeration.
    """
    h1 = np.asarray(H1, dtype=np.int64) % q
    h2 = np.asarray(H2, dtype=np.int64) % q
    m1, n1 = h1.shape
    m2, n2 = h2.shape
    n = n1 * n2 + m1 * m2
    # The four Kronecker blocks, entry by entry. (i, a, v1) runs over the non-zeros of H1 and
    # (j, b, v2) over those of H2. Qudit (a, b) of the first block is column a*n2 + b and qudit
    # (i, j) of the second block is column n1*n2 + i*m2 + j.
    i1, a1 = (x.reshape(-1, 1) for x in np.nonzero(h1))
    v1 = h1[i1, a1]
    j2, b2 = (x.reshape(-1, 1) for x in np.nonzero(h2))
    v2 = h2[j2, b2]
    all_n1, all_n2 = np.arange(n1), np.arange(n2)
    all_m1, all_m2 = np.arange(m1), np.arange(m2)

    def block(rows, cols, vals):
        rows, cols, vals = np.broadcast_arrays(rows, cols, vals)
        return rows.reshape(-1), cols.reshape(-1), vals.reshape(-1)

    def stack(shape, *blocks):
        return SparseMatrix.from_entries(shape, *(np.concatenate(part) for part in zip(*blocks)), q)

    hx = stack((m1 * n2, n),
               block(i1 * n2 + all_n2, a1 * n2 + all_n2, v1),                  # H1 (x) I_n2
               block(all_m1 * n2 + b2, n1 * n2 + all_m1 * m2 + j2, v2))        # I_m1 (x) H2^T
    hz = stack((n1 * m2, n),
               block(all_n1 * m2 + j2, all_n1 * n2 + b2, v2),                  # I_n1 (x) H2
               block(a1 * m2 + all_m2, n1 * n2 + i1 * m2 + all_m2, -v1))       # -H1^T (x) I_m2
    if distance == "compute":
        ds = [classical_distance(m, q) for m in (h1, h2, h1.T, h2.T)]
        finite = [x for x in ds if x != math.inf]
        distance = int(min(finite)) if finite else None
    return CSSCode(q, hx, hz, distance=distance, label=label, family=family)


# -- named families ------------------------------------------------------------------------------

def repetition_code(L: int, q: int) -> CSSCode:
    return CSSCode(q, np.zeros((0, L), dtype=np.int64), repetition_checks(L, q), distance=L,
                   label=f"repetition_L{L}", family="repetition")


def surface_code(L: int, q: int) -> CSSCode:
    h = repetition_checks(L, q)
    return hgp(h, h, q, label=f"surface_L{L}", family="surface", distance=L)


def lacross_code(n: int, ell: int, q: int, periodic: bool = False) -> CSSCode:
    h = lacross_checks(n, ell, periodic)
    bc = "periodic" if periodic else "open"
    return hgp(h, h, q, label=f"lacross_n{n}_l{ell}_{bc}", family=f"lacross_{bc}")
