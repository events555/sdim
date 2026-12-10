"""
gf_q_sparse.py -- sparse linear algebra over the prime field F_q.

`gf_q` works on dense arrays and costs the cube of the matrix size. The check matrices of the codes
in `codes/css.py` have a few non-zero entries per row, so this module keeps only the non-zero
entries and eliminates on them. The results are the same matrices `gf_q` returns, entry for entry,
because both modules compute canonical objects:

* `pivot_columns` returns the pivot columns of the reduced row echelon form. They are the columns
  that do not lie in the span of the columns to their left, so they do not depend on how the
  elimination is carried out.
* `kernel_rref` returns the reduced row echelon basis of a subspace, which is unique.

All arithmetic is exact. Entries are Python ints or int64 values in [0, q), every product of two
residues is reduced mod q before it is added to anything, and inverses come from `pow(a, -1, q)`.
No step loops over residues, so the cost does not depend on q.

Cost. Building a `SparseMatrix` and the product test take time and memory linear in the number of
non-zero entries (times a log for the sort). Elimination costs the number of row operations times
the row lengths. Check matrices with distinct leading columns (every open-boundary hypergraph
product in `codes/css.py`) need no row operation for `pivot_columns`. In the worst case, a matrix
that fills in under elimination, the cost is that of dense elimination.
"""

from __future__ import annotations

import numpy as np


class SparseMatrix:
    """
    A matrix over F_q that stores its non-zero entries only, sorted by row and then by column.

    Attributes:
        shape: (rows, columns).
        q: The prime modulus.
        indptr: int64 array of length rows + 1. The entries of row r are at positions
            indptr[r] to indptr[r + 1] of `cols` and `vals`.
        cols: int64 column index of each entry, increasing within a row.
        vals: int64 value of each entry, in [1, q).
    """

    __slots__ = ("shape", "q", "indptr", "cols", "vals")

    def __init__(self, shape: tuple[int, int], q: int, indptr: np.ndarray, cols: np.ndarray,
                 vals: np.ndarray):
        self.shape = (int(shape[0]), int(shape[1]))
        self.q = int(q)
        self.indptr = indptr
        self.cols = cols
        self.vals = vals

    @classmethod
    def from_entries(cls, shape: tuple[int, int], rows, cols, vals, q: int) -> SparseMatrix:
        """
        Builds a matrix from (row, column, value) triples in any order.

        Args:
            shape: (rows, columns) of the matrix.
            rows: Row index of each entry.
            cols: Column index of each entry.
            vals: Value of each entry. Any integers that fit int64. They are reduced mod q.
            q: The prime modulus, below 2**31.

        Returns:
            The matrix. Entries that are 0 mod q are dropped. Entries given more than once for
            the same position are added mod q.

        Raises:
            ValueError: If the three arrays differ in length or an index is outside the shape.
        """
        m, n = int(shape[0]), int(shape[1])
        r = np.asarray(rows, dtype=np.int64).reshape(-1)
        c = np.asarray(cols, dtype=np.int64).reshape(-1)
        v = np.asarray(vals, dtype=np.int64).reshape(-1) % q
        if not r.size == c.size == v.size:
            raise ValueError(f"rows, cols and vals have lengths {r.size}, {c.size} and {v.size}")
        if r.size and (r.min() < 0 or r.max() >= m or c.min() < 0 or c.max() >= n):
            raise ValueError(f"an entry lies outside the shape {(m, n)}")
        order = np.lexsort((c, r))
        r, c, v = r[order], c[order], v[order]
        if r.size > 1 and np.any((r[1:] == r[:-1]) & (c[1:] == c[:-1])):
            # Repeated positions: add their values. Each value is below q < 2**31, so the sum of
            # fewer than 2**32 of them fits int64.
            first = np.ones(r.size, dtype=bool)
            first[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
            starts = np.flatnonzero(first)
            v = np.add.reduceat(v, starts) % q
            r, c = r[starts], c[starts]
        keep = v != 0
        r, c, v = r[keep], c[keep], v[keep]
        indptr = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(np.bincount(r, minlength=m), out=indptr[1:])
        return cls((m, n), q, indptr, c, v)

    @classmethod
    def from_dense(cls, a, q: int) -> SparseMatrix:
        """
        The sparse form of a dense matrix.

        Args:
            a: A 2-D integer array. Its values are reduced mod q.
            q: The prime modulus, below 2**31.

        Returns:
            The matrix with the same shape and the same entries mod q.

        Raises:
            ValueError: If `a` is not 2-D.
        """
        m = np.asarray(a, dtype=np.int64)
        if m.ndim != 2:
            raise ValueError(f"expected a 2-D array, got shape {m.shape}")
        m = m % q
        r, c = np.nonzero(m)                 # row-major order: sorted by row, then by column
        indptr = np.zeros(m.shape[0] + 1, dtype=np.int64)
        np.cumsum(np.bincount(r, minlength=m.shape[0]), out=indptr[1:])
        return cls(m.shape, q, indptr, c.astype(np.int64), m[r, c])

    @property
    def nnz(self) -> int:
        """The number of stored (non-zero) entries."""
        return int(self.cols.size)

    def row_indices(self) -> np.ndarray:
        """
        The row index of each stored entry.

        Returns:
            An int64 array as long as `cols`, non-decreasing.
        """
        return np.repeat(np.arange(self.shape[0], dtype=np.int64), np.diff(self.indptr))

    def to_dense(self) -> np.ndarray:
        """
        The dense form of this matrix.

        Returns:
            An int64 array of this shape with entries in [0, q). It takes rows * columns * 8 bytes.
        """
        out = np.zeros(self.shape, dtype=np.int64)
        out[self.row_indices(), self.cols] = self.vals
        return out

    def rows(self) -> list[tuple[list[int], list[int]]]:
        """
        The rows as Python lists.

        Returns:
            One (columns, values) pair per row, with Python ints, columns increasing.
        """
        ptr = self.indptr.tolist()
        cols, vals = self.cols.tolist(), self.vals.tolist()
        return [(cols[ptr[i]:ptr[i + 1]], vals[ptr[i]:ptr[i + 1]]) for i in range(self.shape[0])]

    def _row_dicts(self, keep: np.ndarray | None = None) -> list[dict[int, int]]:
        """The rows as {column: value} dicts, restricted to the columns where `keep` is True."""
        cols, vals = self.cols, self.vals
        if keep is None:
            ptr = self.indptr
        else:
            sel = keep[cols]
            ptr = np.zeros(self.shape[0] + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.row_indices()[sel], minlength=self.shape[0]), out=ptr[1:])
            cols, vals = cols[sel], vals[sel]
        ptr, cols, vals = ptr.tolist(), cols.tolist(), vals.tolist()
        return [dict(zip(cols[ptr[i]:ptr[i + 1]], vals[ptr[i]:ptr[i + 1]]))
                for i in range(self.shape[0])]

    def __repr__(self) -> str:
        return f"SparseMatrix(shape={self.shape}, q={self.q}, nnz={self.nnz})"


def _echelon(rows: list[dict[int, int]], q: int, last: bool) -> dict[int, dict[int, int]]:
    """
    Row echelon form by inserting the rows one at a time.

    The lead of a row is its first non-zero column, or its last one when `last` is True. A row
    whose lead is already taken is reduced by the row that holds it until its lead is free or the
    row is zero. When two rows share a lead, the shorter one is kept as the pivot, which limits
    fill-in.

    Args:
        rows: The rows as {column: value} dicts with values in [1, q). They are consumed.
        q: The prime modulus.
        last: Use the last non-zero column as the lead instead of the first.

    Returns:
        {lead column: row}, where each row has value 1 at its lead and no entry before it (after
        it, when `last` is True). The rows span the row space of the input.
    """
    lead = max if last else min
    pivots: dict[int, dict[int, int]] = {}
    for row in rows:
        while row:
            c = lead(row)
            a = row[c]
            if a != 1:
                inv = pow(a, -1, q)
                row = {k: v * inv % q for k, v in row.items()}
            pivot = pivots.get(c)
            if pivot is None:
                pivots[c] = row
                break
            if len(row) < len(pivot):
                pivots[c] = row
                row, pivot = pivot, row
            # Both have value 1 at c, so row - pivot has no entry there.
            new = dict(row)
            for k, v in pivot.items():
                w = (new.get(k, 0) - v) % q
                if w:
                    new[k] = w
                else:
                    del new[k]
            row = new
    return pivots


def pivot_columns(a: SparseMatrix) -> list[int]:
    """
    The pivot columns of the reduced row echelon form of `a`, the same list `gf_q.rref` returns.

    Args:
        a: The matrix.

    Returns:
        The pivot columns in increasing order. Their number is the rank of `a`.
    """
    return sorted(_echelon(a._row_dicts(), a.q, last=False))


def kernel_rref(a: SparseMatrix, zero_columns=()) -> np.ndarray:
    """
    The reduced row echelon basis of {x : a @ x == 0 mod q and x[c] == 0 for c in zero_columns}.

    With `zero_columns` the pivot columns of a matrix w whose rows lie in the kernel of `a`, this
    is `gf_q.quotient_basis(gf_q.nullspace(a, q), w, q)`: that function reduces each kernel vector
    by the echelon form of w, which projects the kernel onto its vectors that vanish on the pivot
    columns of w, and then row reduces the result.

    The elimination runs from the last column to the first. Each kernel vector then has its first
    non-zero entry, a 1, in a free column and zeros in the other free columns, which is the reduced
    row echelon form. No second elimination is needed.

    Args:
        a: The matrix whose kernel is wanted.
        zero_columns: Columns on which every returned vector is 0.

    Returns:
        An int64 array of shape (k, columns of a) with entries in [0, q), where k is the dimension
        of the subspace. It is the unique reduced row echelon basis.

    Raises:
        ValueError: If a zero column is outside the matrix.
    """
    q, n = a.q, a.shape[1]
    keep = np.ones(n, dtype=bool)
    zero = np.asarray(list(zero_columns), dtype=np.int64)
    if zero.size:
        if zero.min() < 0 or zero.max() >= n:
            raise ValueError(f"a zero column is outside the {n} columns of the matrix")
        keep[zero] = False
    pivots = _echelon(a._row_dicts(keep), q, last=True)

    # Reduce to the full form: clear each row's entries in the pivot columns of the other rows. A
    # row has no entry after its own pivot column, so the rows it needs come before it in
    # increasing pivot order and are already reduced. A reduced row holds its pivot and free
    # columns only.
    for t in sorted(pivots):
        row = pivots[t]
        for k in [k for k in row if k != t and k in pivots]:
            f = row.pop(k)
            for c, v in pivots[k].items():
                if c == k:
                    continue
                w = (row.get(c, 0) - f * v) % q
                if w:
                    row[c] = w
                else:
                    del row[c]

    keep[list(pivots)] = False
    free = np.flatnonzero(keep)
    index = {f: i for i, f in enumerate(free.tolist())}
    basis = np.zeros((free.size, n), dtype=np.int64)
    basis[np.arange(free.size), free] = 1
    for t, row in pivots.items():
        for c, v in row.items():
            if c != t:
                basis[index[c], t] = q - v
    return basis


def product_transpose_is_zero(a: SparseMatrix, b: SparseMatrix) -> bool:
    """
    Whether a @ b.T == 0 mod q, without forming a dense product.

    Every pair of entries that share a column contributes one product. The products are reduced
    mod q, grouped by (row of a, row of b) and added. The time and memory follow the number of such
    pairs, which for matrices with at most w entries per column is at most w times the number of
    entries of `a`.

    Args:
        a: A matrix with n columns.
        b: A matrix with n columns over the same field.

    Returns:
        True if every entry of a @ b.T is 0 mod q.

    Raises:
        ValueError: If the column counts or the moduli differ.
    """
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"a has {a.shape[1]} columns but b has {b.shape[1]}")
    if a.q != b.q:
        raise ValueError(f"a is over F_{a.q} but b is over F_{b.q}")
    q, n = a.q, a.shape[1]
    if a.nnz == 0 or b.nnz == 0:
        return True
    order = np.argsort(b.cols, kind="stable")
    b_rows, b_vals = b.row_indices()[order], b.vals[order]
    b_count = np.bincount(b.cols, minlength=n)
    b_start = np.cumsum(b_count) - b_count
    reps = b_count[a.cols]                   # partners of each entry of a
    total = int(reps.sum())
    if total == 0:
        return True
    ia = np.repeat(np.arange(a.nnz, dtype=np.int64), reps)
    offset = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(reps) - reps, reps)
    ib = b_start[a.cols[ia]] + offset
    prod = a.vals[ia] * b_vals[ib] % q       # each product is below 2**62 and is reduced here
    key = a.row_indices()[ia] * b.shape[0] + b_rows[ib]
    order = np.argsort(key, kind="stable")
    key, prod = key[order], prod[order]
    starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    return not np.any(np.add.reduceat(prod, starts) % q)
