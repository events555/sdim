"""
union_find.py -- the "union_find" decoder: union-find (cluster growth) decoding over Z_q, for any
detector error model, hyperedges included.

After Delfosse and Nickerson's union-find decoder, with the cluster validity test done by linear
algebra mod q as in Delfosse, Londe and Beverland's union-find for LDPC codes, so it holds for
qudits and for hypergraphs alike.

The model
---------
Every line of `dem.to_generator_lines()` is an edge by default: one line per basis vector of each
mechanism, so the number of edges does not depend on q. With edges="lines" every line of
`dem.to_lines()` is an edge instead (see `QuditUnionFindDecoder` for what differs). When an edge
fires it adds a * v to the detectors and observables, a uniform on Z_q. An edge may touch 1
detector (a boundary edge), 2, or more (a hyperedge). Lines that move the same detectors by the
same vector but the observables differently are the same edge to the decoder; the most likely
one is kept (`num_ambiguous` counts the others). Lines that touch no detector are invisible to
every decoder and are left out.

The algorithm, per syndrome
---------------------------
1. Each detector with a non-zero value starts a cluster.
2. A cluster is valid when its syndrome can be produced by its own edges: H_c x == s_c mod q has
   a solution, where H_c is the columns of the cluster's fully grown edges restricted to the
   cluster's detectors (detectors the cluster has absorbed without firing take part with value
   0). For qubits on a graph this is "an even number of detections, or a boundary edge"; for
   qudits it is "the charges cancel mod q, or a boundary edge, or a loop whose coefficients do
   not multiply to 1"; the linear algebra covers all of these, and hyperedges, at once.
3. While some cluster is invalid, every invalid cluster grows each edge it touches by half an
   edge (an edge touched by two invalid clusters grows a whole edge). A fully grown edge pulls all
   of its detectors into the cluster, merging every cluster it touches. Validity is re-tested for
   every cluster that changed.
4. Each valid cluster is solved for a low-weight x (`min_weight_solution`): the solutions are
   x0 + c @ K over a kernel basis K of H_c; when q**len(K) <= ENUM_CAP every one is tried and the
   one with the fewest non-zero entries kept, otherwise a greedy descent over the kernel basis
   lowers the weight. The prediction is the sum over clusters of x . (observable shifts of the
   cluster's edges).

Why step 4 must not take just any solution: two solutions differ by a kernel element of H_c,
which is a stabilizer or a logical. A cluster that crosses the code (near threshold, on any code)
or a moderately sized LaCross cluster contains logicals, and an arbitrary solution then fails
often. With the exact minimum, if the true fault (weight w <= (d-1)/2) lies inside the cluster,
the chosen x differs from it by weight <= 2w < d, i.e. by a stabilizer. (Growth can still
stop before a cluster contains the true fault, so off topological codes there is no (d-1)/2
guarantee.)

A cluster that is invalid and can no longer grow (its syndrome is outside what the whole model can
produce) contributes no correction; `decode_correction` reports it as incomplete.

Growth is uniform: edge probabilities are not used. Every compiled structure is fixed after
compilation, and equal syndromes always give equal predictions.

Three implementations
---------------------
The reference is the Python code of `CompiledUnionFind.decode_correction`, with
`min_weight_solution` and `gf_q.solve_with_kernel`. It builds dicts and lists for every syndrome.
`CompiledUnionFind.decode_shots_reference` runs it over a batch.

`CompiledUnionFind.decode_shots` runs a numba kernel (`_decode_batch`) over the whole batch. The
kernel takes the syndromes in sparse form, the non-zero detectors of each shot and their values.
`decode_shots` converts a dense array, and `decode_shots_sparse` takes the sparse form as it is.
The kernel works on flat arrays: the detector-to-edges and edge-to-(detectors, coefficients) tables
in CSR form, a union-find forest in arrays, the detectors and the grown edges of each cluster as
linked lists, and one dense buffer for Gaussian elimination mod q. Its scratch arrays are
allocated once per call and marked with an epoch number per shot, so no state passes from one
shot to the next. The elimination buffer is replaced by a larger one when a cluster needs more
room than any cluster before it in the batch. Its cells are int32 (residues are below 2**31)
and every product is taken in int64. A cluster whose matrix has more cells than the setting
`max_cluster_cells` is not written into that buffer. It goes through a sparse elimination
(`_sparse_cluster`, see "Large clusters" below), which allocates its own arrays for that cluster.

The kernel returns the predictions of the reference exactly, ties included. The solution inside a
cluster depends on the column order of H_c, so the kernel visits clusters, detectors and edges
in the order the reference does:
  * clusters in the order in which their root detector entered a cluster (fired detectors by
    index, then absorbed detectors in the order of absorption),
  * the detectors and the grown edges of a cluster in list order, where a merge keeps the larger
    cluster as the root (the first one on a tie) and appends the lists of the smaller one,
  * the edges of a growth step in the order in which the invalid clusters first touch them.
The reduced row echelon form of [H_c | s_c] is unique, so the row order does not matter. The
kernel does not store the kernel basis K. Row k of K is 1 on the k-th free column f and
-R[i, f] on the i-th pivot column, where R is the reduced form, and the kernel reads it from R.

Where sdim's native module is built and every edge touches one or two detectors, which generator
edges on a surface or repetition code do, `decode_shots` runs a third implementation first
(`decode_growth` in native/src/decode_growth.cpp). It visits everything in the same order and
returns the same predictions. The cluster is then a graph with a gain on each edge, so its
validity is a sum over its detectors and the solution comes from a spanning forest, and no matrix
is eliminated. It leaves two kinds of shot to `_decode_batch`: one with a cluster above
`DENSE_FALLBACK_MAX_CELLS`, which may raise the error below, and one whose solution needs a loop
with gain other than 1. It marks the shots with a cluster above `max_cluster_cells` in
`last_sparse_rows`, as `_decode_batch` does, although it eliminates nothing there. What the sparse
elimination would have held (`last_sparse_fill`) is worked out only when it is read.

Cost
----
q is any prime below 2**31. Nothing loops over the residues and no table is indexed by one: the
products of two residues stay below 2**62, inverses come from the extended Euclidean algorithm,
the enumeration of step 4 is bounded by ENUM_CAP, and the greedy descent tries only the
multiples of a kernel row that zero an entry (see `min_weight_solution`).

Compiling takes time and memory linear in the number of (edge, detector) pairs. The kernel's
scratch memory is O(detectors + edges) per call, plus the elimination buffer of at most
`max_cluster_cells` cells, plus what the sparse elimination of one large cluster holds. A shot
costs the sum over its clusters of the elimination work, with one validity test per growth
step that changes the cluster and one solve at the end. Below threshold the clusters stay
small, and the time per shot follows the number of defects.

Small clusters: the dense elimination. A cluster of m detectors and n grown edges of rank r
takes m * (n + 1) int32 cells. A validity test clears the rows below each pivot, r * m row
operations of n + 1 cells at most, so O(r m n) time. The solve clears the rows above as well,
the same bound, and the greedy descent then reads r cells for each of the n - r free columns
on every pass, O(r (n - r)) per pass.

Large clusters
--------------
The dense cost is cubic in the cluster, and a cluster that spans the model (above threshold, or
a syndrome that no fault set produces) has up to detectors * (edges + 1) cells, 2.9 GB for a
distance 21 surface code memory experiment. A cluster with more than `max_cluster_cells` cells
is therefore eliminated in sparse form by `_sparse_cluster`, for its validity tests and for its
solve.

The sparse elimination takes the columns in the same order as the dense one. The reduced row
echelon form of a matrix is unique, so both give the same pivot columns, the same reduced form
R, the same first solution and the same kernel rows, and the same choice among the solutions
follows step for step. The predictions do not depend on `max_cluster_cells`. The setting is a
choice of speed and memory only, and the tests hold the sparse path to the dense path and to
the reference on every cluster, with a non-trivial kernel or not.

What it holds is the matrix E of the row operations (E H_c is the reduced form), one node of
28 bytes per non-zero, and R, 8 bytes per non-zero. Write nnz(E) and nnz(R) for the largest
counts reached, and d for the number of detectors of an edge. Then:
  * Memory is O(m + n) + 28 nnz(E) + 8 nnz(R) bytes of live fill, in arrays of up to about
    twice that size (see below). A validity test does not store R.
  * Forming E h_j for the n columns reads d columns of E each, O(d nnz(E) / m) on average.
  * Each of the r pivots adds a multiple of its pivot row i to the rows where v = E h_j is
    non-zero. For every entry t of row i it walks column t of E and inserts what v adds: the
    sum over those t of (entries of column t of E + entries of v). The pivot row is the
    candidate row with the fewest entries.
  * The greedy descent reads nnz(R) entries per pass, and a row that changes the solution is
    read again.
For edges on at most two detectors E is the inverse of the incidence matrix of a spanning
forest. Column t of E is then the path from detector t to the root of its tree, and a column
of R is the tree path between the two ends of a free edge. So nnz(E) is the sum of the depths
of the detectors, nnz(R) is the sum of those path lengths, and both follow the cluster's size
times its diameter in edges, not its size squared. On a circuit-level surface code memory
experiment at q = 3 with lines as edges (41% of them on three detectors), at p = 0.02 and
0.05 and distance 11 to 21, the largest elimination of a shot held 14 to 54 nodes of E per
detector of the model and 1 to 5 entries of R per edge, 16 MB at distance 21 where the dense
matrix has 2 * 10**8 cells. Fill and time per shot grew as the detector count to the power 1.4
to 1.5, and the time did not grow with q (`benchmarks/bench_union_find.py clusters`).

The fill has no bound better than the dense size. A cluster that is one long chain of m
detectors has nnz(E) near m**2 / 2 nodes, which at 28 bytes a node is more memory than the
dense matrix of an equally long chain, and more time. So the sparse elimination gives up as
soon as its live nodes and entries take more bytes than the dense matrix, 4 * m * (n + 1), and
the cluster is then eliminated densely in a buffer of its own, with the same result. It
compares after every column, since a pivot column adds nodes of E and a free column adds
entries of R. This fallback applies while the dense matrix has at most
`DENSE_FALLBACK_MAX_CELLS` cells (2**28, 1 GiB). For a cluster whose dense matrix is within
that limit, the live fill of one elimination therefore stays at
    min(28 nnz(E) + 8 nnz(R), 4 * m * (n + 1)) bytes plus what one column adds.
That bound counts live nodes and entries, not the arrays that hold them. A node that a row
operation frees is used again, but the node arrays and the arrays of R double in size when
they are full. They take up to about twice the bound, and three times while a full array is
copied into its doubled replacement. The scratch arrays add O(m + n). The sparse arrays are
freed before the dense buffer is allocated. Above the limit only the sparse form is tried, and
its memory is what its fill needs, with the same doubling. Its node links are int32, so past
2**31 - 1 nodes (60 GB) `decode_shots` raises a ValueError that names the row.

`decode_shots` and `decode_shots_sparse` leave in `last_sparse_rows` one boolean per row they
were given, True where a cluster of that row went through the sparse elimination, and `collect`
writes the count per batch into the results as "sparse_path_shots".
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shepherd import gf_q
from shepherd.decoders._jit import _kernel, sdim_native
from shepherd.decoder import CompiledDecoder, Decoder
from shepherd.decoders.edges import check_edges, edge_model, has_tables
from shepherd.decoders.edges import edge_sources

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

ENUM_CAP = 4096     # enumerate every solution of a cluster when there are at most this many

# Default of the `max_cluster_cells` setting: the largest matrix [H_c | s_c] of one cluster, in
# cells, that the kernel eliminates in dense form. A cell is an int32, so this is 64 KiB. Larger
# clusters take the sparse elimination, with the same predictions. Measured on circuit-level
# surface codes at q = 3: below about 1,000 cells the dense form is faster (it allocates
# nothing per cluster), between 1,000 and 10,000 cells the two are equal, and above that the
# sparse form wins by a factor that grows with the cluster.
DEFAULT_MAX_CLUSTER_CELLS = 1 << 14

# A sparse elimination whose fill takes more bytes than the cluster's dense matrix is redone
# densely when that matrix has at most this many cells (1 GiB). See "Large clusters".
DENSE_FALLBACK_MAX_CELLS = 1 << 28

# The most nodes one sparse elimination can hold: its links between nodes are int32.
MAX_SPARSE_NODES = (1 << 31) - 1


def _checked_max_cluster_cells(value) -> int:
    """The `max_cluster_cells` setting as an int. Raises ValueError unless it is a positive int."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"max_cluster_cells must be a positive int, got {value!r}")
    return int(value)


def min_weight_solution(x0: np.ndarray, kernel: np.ndarray, q: int,
                        cap: int = ENUM_CAP) -> np.ndarray:
    """
    A solution x0 + c @ kernel (mod q) with few non-zero entries. Exact (fewest non-zero entries,
    ties to the first c in lexicographic order) when q**len(kernel) <= cap; otherwise a greedy
    descent that adds a * kernel[i], in a fixed order, whenever that lowers the weight. Never
    heavier than x0, and deterministic.

    The greedy descent visits the rows k of the kernel in order, again and again until a full
    pass changes nothing. For one row it goes through a = 1, ..., q - 1 in increasing order and
    replaces x by x + a * k whenever that has fewer non-zero entries, then carries on from a + 1
    with the new x. It does not loop over all a. x + a * k can only be lighter than x when it
    is zero somewhere x is not, that is when a == -x[i] / k[i] mod q for some i with x[i] != 0
    and k[i] != 0: for every other a != 0 each entry on the support of k is non-zero. So only
    these values are tried, in increasing order, and after each accepted step they are computed
    again from the new x and only the ones above the accepted a are kept. The cost of a row is
    its support size squared at most, whatever q is.

    Args:
        x0: One solution, length n. Any integers. They are reduced mod q.
        kernel: (m, n) integer array whose rows span the differences between solutions.
        q: The prime modulus, below 2**31.
        cap: The largest number of solutions that is enumerated.

    Returns:
        The chosen solution as an int64 array with entries in [0, q). When m == 0 this is x0
        itself, unchanged.
    """
    m = kernel.shape[0]
    if m == 0:
        return x0
    if q ** m <= cap:
        coeffs = np.stack(np.meshgrid(*([np.arange(q)] * m), indexing="ij"), axis=-1).reshape(-1, m)
        candidates = (x0 + coeffs @ kernel) % q
        return candidates[int(np.argmin(np.count_nonzero(candidates, axis=1)))]
    x = np.asarray(x0, dtype=np.int64) % q
    weight = int(np.count_nonzero(x))
    rows = []                                  # per row: support, entries, -1 / entries mod q
    for k in np.asarray(kernel, dtype=np.int64) % q:
        support = np.nonzero(k)[0]
        entries = k[support]
        minus_inverse = np.array([-pow(int(v), -1, q) % q for v in entries], dtype=np.int64)
        rows.append((support, entries, minus_inverse))
    improved = True
    while improved:
        improved = False
        for support, entries, minus_inverse in rows:
            last = 0                           # the last accepted a of this row in this pass
            while True:
                xs = x[support]
                steps = np.unique((xs * minus_inverse % q)[xs != 0])
                accepted = False
                for a in steps[steps > last].tolist():
                    ys = (xs + a * entries) % q
                    wy = weight - int(np.count_nonzero(xs)) + int(np.count_nonzero(ys))
                    if wy < weight:
                        x[support] = ys
                        weight, improved, accepted, last = wy, True, True, a
                        break
                if not accepted:
                    break
    return x


# -- the numba kernel ------------------------------------------------------------------------------

@_kernel
def _find(parent, x):
    """Root of x in the union-find forest `parent`, with path compression."""
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@_kernel
def _inverse_mod(a, q):
    """Inverse of a mod the prime q, for 0 < a < q, by the extended Euclidean algorithm."""
    t, new_t = 0, 1
    r, new_r = q, a
    while new_r != 0:
        k = r // new_r
        t, new_t = new_t, t - k * new_t
        r, new_r = new_r, r - k * new_r
    return t % q


@_kernel
def _eliminate(a, m, n, q, pivots, reduce):
    """
    Gaussian elimination mod q of the augmented matrix [H | s], in place.

    Args:
        a: Flat integer buffer (int32 in the decoder). Entry (i, j) of the m x (n + 1) matrix is
            a[i * (n + 1) + j], with values in [0, q). Column n is the right-hand side.
        m: Number of rows.
        n: Number of columns of H.
        q: The prime modulus.
        pivots: Output. pivots[i] is the pivot column of row i, for i below the rank.
        reduce: True for the reduced row echelon form (each pivot column is zero outside its
            pivot row, as `gf_q.rref` returns). False to clear only the rows below each pivot,
            which is enough to tell whether a solution exists.

    Returns:
        The rank of H, or -1 when H x == s has no solution (the right-hand side holds a pivot).
        The buffer is left partly eliminated in that case.
    """
    w = n + 1
    r = 0
    for c in range(w):
        if r == m:
            break
        p = -1
        for i in range(r, m):
            if a[i * w + c] != 0:
                p = i
                break
        if p < 0:
            continue
        if c == n:
            return -1
        # Rows r and below are zero left of column c, so every row operation starts at c.
        rw = r * w
        if p != r:
            pw = p * w
            for j in range(c, w):
                tmp = a[rw + j]
                a[rw + j] = a[pw + j]
                a[pw + j] = tmp
        # Cells are read into int64 before any product: two residues multiply to 62 bits.
        v = np.int64(a[rw + c])
        if v != 1:
            inv = _inverse_mod(v, q)
            for j in range(c, w):
                a[rw + j] = np.int64(a[rw + j]) * inv % q
        for i in range(0 if reduce else r + 1, m):
            if i == r:
                continue
            iw = i * w
            f = np.int64(a[iw + c])
            if f != 0:
                for j in range(c, w):
                    a[iw + j] = (np.int64(a[iw + j]) - f * np.int64(a[rw + j])) % q
        pivots[r] = c
        r += 1
    return r


@_kernel
def _min_weight_from_rref(a, n, rank, q, pivots, cap, x, best, free, digits, steps, inverse):
    """
    `min_weight_solution(x0, K, q, cap)` for the (x0, K) that `gf_q.solve_with_kernel` returns,
    read from the reduced row echelon form instead of from stored arrays.

    Row k of K is 1 on the k-th free column f, (-R[i, f]) % q on the pivot column of row i, and
    0 elsewhere. Adding it to x therefore changes x[f] and the pivot entries only.

    Args:
        a: The buffer `_eliminate(..., reduce=True)` left, with n + 1 columns.
        n: Number of columns of H.
        rank: The rank `_eliminate` returned (not -1).
        q: The prime modulus.
        pivots: The pivot columns `_eliminate` wrote.
        cap: Every solution is tried when q**(n - rank) <= cap, as in `min_weight_solution`.
        x: Output, length at least n. x[:n] is the chosen solution.
        best, free, digits, inverse: Scratch, each of length at least n.
        steps: Scratch of length at least n + 1.

    No step loops over the residues: the enumeration is bounded by cap, and the greedy descent
    tries at most one a per non-zero entry of x on the support of a row.
    """
    w = n + 1
    weight = 0
    for j in range(n):
        x[j] = 0
    for i in range(rank):
        v = np.int64(a[i * w + n])
        x[pivots[i]] = v
        if v != 0:
            weight += 1
    nf = 0
    i = 0
    for j in range(n):
        if i < rank and pivots[i] == j:
            i += 1
        else:
            free[nf] = j
            nf += 1
    if nf == 0:
        return

    exact = True
    total = 1
    for _ in range(nf):
        total *= q
        if total > cap:
            exact = False
            break

    if exact:
        # Every c in lexicographic order, c[0] slowest, as an odometer. One step of digit k adds
        # row k of K. The q-th step of a digit returns it to 0 and x to where it was (q K = 0),
        # so a carry needs no reset. The first minimum wins.
        best_weight = weight
        for j in range(n):
            best[j] = x[j]
        for k in range(nf):
            digits[k] = 0
        while True:
            k = nf - 1
            while k >= 0:
                f = free[k]
                old = x[f]
                new = old + 1
                if new == q:
                    new = 0
                x[f] = new
                weight += int(new != 0) - int(old != 0)
                for i in range(rank):
                    v = np.int64(a[i * w + f])
                    if v != 0:
                        pc = pivots[i]
                        old = x[pc]
                        new = (old - v) % q
                        x[pc] = new
                        weight += int(new != 0) - int(old != 0)
                digits[k] += 1
                if digits[k] < q:
                    break
                digits[k] = 0
                k -= 1
            if k < 0:
                break
            if weight < best_weight:
                best_weight = weight
                for j in range(n):
                    best[j] = x[j]
        for j in range(n):
            x[j] = best[j]
        return

    # The greedy descent of `min_weight_solution`: for each row only the a that zero an entry
    # of x, in increasing order, computed again after every accepted step.
    improved = True
    while improved:
        improved = False
        for k in range(nf):
            f = free[k]
            for i in range(rank):
                v = np.int64(a[i * w + f])
                inverse[i] = _inverse_mod(v, q) if v != 0 else 0
            last = 0
            while True:
                nc = 0
                if x[f] != 0:
                    steps[nc] = q - x[f]
                    nc += 1
                for i in range(rank):
                    if inverse[i] != 0:
                        xp = x[pivots[i]]
                        if xp != 0:
                            steps[nc] = xp * inverse[i] % q
                            nc += 1
                steps[:nc].sort()
                accepted = False
                for ci in range(nc):
                    mult = steps[ci]
                    if mult <= last or (ci > 0 and mult == steps[ci - 1]):
                        continue
                    old = x[f]
                    new = (old + mult) % q
                    wy = weight + int(new != 0) - int(old != 0)
                    for i in range(rank):
                        v = np.int64(a[i * w + f])
                        if v != 0:
                            old = x[pivots[i]]
                            new = (old - mult * v) % q
                            wy += int(new != 0) - int(old != 0)
                    if wy < weight:
                        x[f] = (x[f] + mult) % q
                        for i in range(rank):
                            v = np.int64(a[i * w + f])
                            if v != 0:
                                pc = pivots[i]
                                x[pc] = (x[pc] - mult * v) % q
                        weight = wy
                        improved = True
                        accepted = True
                        last = mult
                        break
                if not accepted:
                    break


@_kernel
def _fill_cluster(a, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr, edge_det, edge_coef,
                  col_edge):
    """
    Writes [H_c | s_c] of the cluster with root `root` into the buffer `a`, with n + 1 columns.
    Rows follow the cluster's detector list and columns its grown-edge list. col_edge[j] is set
    to the edge of column j. Returns the number of rows.
    """
    w = n + 1
    m = 0
    t = root
    while t >= 0:
        row_of[t] = m
        base = m * w
        for j in range(n):
            a[base + j] = 0
        a[base + n] = sval[t]
        m += 1
        t = mnext[t]
    j = 0
    e = ghead[root]
    while e >= 0:
        col_edge[j] = e
        for k in range(edge_ptr[e], edge_ptr[e + 1]):
            a[row_of[edge_det[k]] * w + j] = edge_coef[k]
        j += 1
        e = gnext[e]
    return m


@_kernel
def _grown(a, capacity):
    """A copy of the 1-D array `a` with room for `capacity` entries. The new entries are not set."""
    b = np.empty(capacity, dtype=a.dtype)
    b[:a.size] = a
    return b


@_kernel
def _sparse_cluster(root, m, n, q, cap, solve, fallback_cells, max_nodes, mnext, sval, row_of,
                    ghead, gnext, edge_ptr, edge_det, edge_coef, col_edge, x, info):
    """
    Sparse Gaussian elimination mod q of [H_c | s_c] for the cluster with root `root`, with the
    columns taken in the order of the cluster's grown-edge list. It is the sparse counterpart of
    `_fill_cluster`, `_eliminate` and `_min_weight_from_rref` together and returns what they
    return: the reduced row echelon form of a matrix does not depend on how it is computed, so
    the pivot columns, the reduced form R and the solution chosen from it are those of the dense
    path, ties included.

    The method is left-looking. It keeps the m x m matrix E of the row operations done so far,
    starting from the identity, as a sparse matrix, and never forms E H_c. For column j it
    computes v = E h_j from the columns of E at the detectors of edge j. If v is zero on every
    row that holds no pivot yet, column j is a free column and v is its column of R. Otherwise
    column j is a pivot column: among the rows without a pivot where v is non-zero, the one with
    the fewest entries in E becomes its pivot row i, and E is updated by row i /= v[i] and
    row l -= v[l] * row i for every other l in the support of v. The right-hand side
    z = E s_c gets the same row operations. The rows of E without a pivot span the left kernel
    of the columns seen so far, so H_c x == s_c has a solution exactly when z is zero on all of
    them.

    E is held as one node per non-zero entry. A node is in a singly linked list of its column
    and a doubly linked list of its row, and deleted nodes are used again. The columns of R are
    appended to two flat arrays and never change afterwards: a later row operation uses a pivot
    row on which every earlier v is zero.

    Args:
        root: Root detector of the cluster.
        m: Number of detectors of the cluster.
        n: Number of grown edges of the cluster, at least 1.
        q: The prime modulus, below 2**31.
        cap: Every solution is tried when q**(n - rank) <= cap, as in `min_weight_solution`.
        solve: False to test only whether H_c x == s_c has a solution. The elimination then
            stops at the first column after which it has one, and R is not stored. True to
            also write the chosen solution into x[:n].
        fallback_cells: The elimination gives up (returns 2) once the live nodes of E and the
            entries of R take more bytes than the dense matrix, 4 * m * (n + 1), provided that
            matrix has at most this many cells. The caller then eliminates the cluster densely.
        max_nodes: The largest number of nodes of E, at least m and at most 2**31 - 1: the
            links between nodes are int32. The elimination returns 3 when it needs more.
        mnext, sval, ghead, gnext, edge_ptr, edge_det, edge_coef: As in `_decode_batch`.
        row_of: Scratch by detector. Receives the row of each detector of the cluster.
        col_edge: Output. col_edge[j] is the edge of column j, for the columns that were read
            (all of them when solve is True).
        x: Output when solve is True and the system has a solution, length at least n.
        info: int64 array of length 3. info[0] and info[1] are raised to the largest number of
            nodes of E alive at one time and to the number of stored entries of R. info[2] is
            not touched here.

    Returns:
        1 when H_c x == s_c has a solution, 0 when it has none, 2 when the elimination gave up
        for the dense one (see fallback_cells), 3 when E needs more than max_nodes nodes. After
        2 or 3 nothing was written into x.

    Memory is O(m + n) plus 28 bytes per node of E and, when solve is True, 8 bytes per non-zero
    of R, counted at the largest number alive. The arrays that hold them double when full, so
    they take up to about twice that, and three times during a copy. Time: forming v = E h_j
    reads the columns of E at the detectors of edge j. A pivot with pivot row i then walks
    column t of E for every entry t of row i and inserts what v adds, the sum over those t of
    (entries of column t of E + entries of v). The solution choice reads the non-zeros of R
    once per pass. See the module docstring, "Large clusters".
    """
    dense_bytes = 4 * m * (n + 1)
    may_fall_back = m * (n + 1) <= fallback_cells
    z = np.empty(m, dtype=np.int64)            # E s_c
    prow = np.full(m, -1, dtype=np.int64)      # row -> its pivot column, or -1
    rcount = np.ones(m, dtype=np.int64)        # entries of each row of E
    acc = np.empty(m, dtype=np.int64)          # v, valid where in_v[l] == j + 1
    in_v = np.zeros(m, dtype=np.int64)
    vrows = np.empty(m, dtype=np.int64)
    seen = np.zeros(m, dtype=np.int64)
    chead = np.empty(m, dtype=np.int32)
    rhead = np.empty(m, dtype=np.int32)
    capacity = max(m, min(max(64, 4 * m), max_nodes))
    n_row = np.empty(capacity, dtype=np.int32)
    n_col = np.empty(capacity, dtype=np.int32)
    n_val = np.empty(capacity, dtype=np.int64)
    c_next = np.empty(capacity, dtype=np.int32)
    r_next = np.empty(capacity, dtype=np.int32)
    r_prev = np.empty(capacity, dtype=np.int32)

    bad = 0                                    # rows without a pivot where z is non-zero
    i = 0
    t = root
    while t >= 0:
        row_of[t] = i
        z[i] = sval[t]
        if z[i] != 0:
            bad += 1
        n_row[i] = i
        n_col[i] = i
        n_val[i] = 1
        c_next[i] = -1
        r_next[i] = -1
        r_prev[i] = -1
        chead[i] = i
        rhead[i] = i
        i += 1
        t = mnext[t]
    used = m
    free_head = -1
    live = m
    peak = m

    r_capacity = max(64, 4 * n) if solve else 1
    r_col = np.empty(r_capacity, dtype=np.int32)   # row of the entry, then its pivot column
    r_val = np.empty(r_capacity, dtype=np.int32)
    free = np.empty(n if solve else 1, dtype=np.int64)
    rptr = np.zeros(n + 1 if solve else 1, dtype=np.int64)
    nf = 0
    rn = 0
    stamp = 0

    j = 0
    e = ghead[root]
    while e >= 0:
        if not solve and bad == 0:
            break
        col_edge[j] = e
        mark = j + 1
        nv = 0
        for k in range(edge_ptr[e], edge_ptr[e + 1]):
            c = edge_coef[k]
            node = chead[row_of[edge_det[k]]]
            while node >= 0:
                l = n_row[node]
                if in_v[l] != mark:
                    in_v[l] = mark
                    acc[l] = 0
                    vrows[nv] = l
                    nv += 1
                acc[l] = (acc[l] + c * n_val[node]) % q
                node = c_next[node]
        piv = -1
        for a in range(nv):
            l = vrows[a]
            if acc[l] != 0 and prow[l] < 0 and (piv < 0 or rcount[l] < rcount[piv]):
                piv = l
        if piv < 0:
            if solve:
                free[nf] = j
                for a in range(nv):
                    l = vrows[a]
                    if acc[l] != 0:
                        if rn == r_capacity:
                            r_capacity *= 2
                            r_col = _grown(r_col, r_capacity)
                            r_val = _grown(r_val, r_capacity)
                        r_col[rn] = l
                        r_val[rn] = acc[l]
                        rn += 1
                nf += 1
                rptr[nf] = rn
        else:
            inv = _inverse_mod(acc[piv], q)
            nw = 0
            for a in range(nv):
                l = vrows[a]
                if acc[l] != 0 and l != piv:
                    vrows[nw] = l
                    nw += 1
            if z[piv] != 0:
                bad -= 1
            zp = z[piv] * inv % q
            z[piv] = zp
            if zp != 0:
                for a in range(nw):
                    l = vrows[a]
                    old = z[l]
                    new = (old - acc[l] * zp) % q
                    z[l] = new
                    if prow[l] < 0:
                        bad += int(new != 0) - int(old != 0)
            node = rhead[piv]
            while node >= 0:
                t = n_col[node]
                g = n_val[node] * inv % q
                n_val[node] = g
                stamp += 1
                prev = -1
                cn = chead[t]
                while cn >= 0:
                    nxt = c_next[cn]
                    l = n_row[cn]
                    if l != piv and in_v[l] == mark and acc[l] != 0:
                        seen[l] = stamp
                        val = (n_val[cn] - acc[l] * g) % q
                        if val == 0:
                            if prev < 0:
                                chead[t] = nxt
                            else:
                                c_next[prev] = nxt
                            rp = r_prev[cn]
                            rx = r_next[cn]
                            if rp < 0:
                                rhead[l] = rx
                            else:
                                r_next[rp] = rx
                            if rx >= 0:
                                r_prev[rx] = rp
                            rcount[l] -= 1
                            c_next[cn] = free_head
                            free_head = cn
                            live -= 1
                            cn = nxt
                            continue
                        n_val[cn] = val
                    prev = cn
                    cn = nxt
                for a in range(nw):
                    l = vrows[a]
                    if seen[l] != stamp:
                        if free_head >= 0:
                            nn = free_head
                            free_head = c_next[nn]
                        else:
                            if used == capacity:
                                if capacity >= max_nodes:
                                    return 3
                                capacity = min(2 * capacity, max_nodes)
                                n_row = _grown(n_row, capacity)
                                n_col = _grown(n_col, capacity)
                                n_val = _grown(n_val, capacity)
                                c_next = _grown(c_next, capacity)
                                r_next = _grown(r_next, capacity)
                                r_prev = _grown(r_prev, capacity)
                            nn = used
                            used += 1
                        n_row[nn] = l
                        n_col[nn] = t
                        n_val[nn] = (-(acc[l] * g)) % q
                        c_next[nn] = chead[t]
                        chead[t] = nn
                        r_prev[nn] = -1
                        rx = rhead[l]
                        r_next[nn] = rx
                        if rx >= 0:
                            r_prev[rx] = nn
                        rhead[l] = nn
                        rcount[l] += 1
                        live += 1
                node = r_next[node]
            if live > peak:
                peak = live
            prow[piv] = j
        # A pivot column adds nodes of E and a free column adds entries of R, so the fill is
        # compared with the dense matrix after every column.
        if may_fall_back and 28 * live + 8 * rn > dense_bytes:
            if peak > info[0]:
                info[0] = peak
            return 2
        j += 1
        e = gnext[e]

    if peak > info[0]:
        info[0] = peak
    if rn > info[1]:
        info[1] = rn
    if bad != 0:
        return 0
    if not solve:
        return 1

    # The solution with the free columns at zero, then `min_weight_solution` over the kernel
    # rows read from the columns of R, step for step as in `_min_weight_from_rref`.
    for a in range(rn):
        r_col[a] = prow[r_col[a]]
    weight = 0
    for jj in range(n):
        x[jj] = 0
    for l in range(m):
        if prow[l] >= 0:
            x[prow[l]] = z[l]
            if z[l] != 0:
                weight += 1
    if nf == 0:
        return 1

    exact = True
    total = 1
    for _ in range(nf):
        total *= q
        if total > cap:
            exact = False
            break

    if exact:
        best = np.empty(n, dtype=np.int64)
        digits = np.zeros(nf, dtype=np.int64)
        best_weight = weight
        for jj in range(n):
            best[jj] = x[jj]
        while True:
            k = nf - 1
            while k >= 0:
                f = free[k]
                old = x[f]
                new = old + 1
                if new == q:
                    new = 0
                x[f] = new
                weight += int(new != 0) - int(old != 0)
                for a in range(rptr[k], rptr[k + 1]):
                    pc = r_col[a]
                    old = x[pc]
                    new = (old - np.int64(r_val[a])) % q
                    x[pc] = new
                    weight += int(new != 0) - int(old != 0)
                digits[k] += 1
                if digits[k] < q:
                    break
                digits[k] = 0
                k -= 1
            if k < 0:
                break
            if weight < best_weight:
                best_weight = weight
                for jj in range(n):
                    best[jj] = x[jj]
        for jj in range(n):
            x[jj] = best[jj]
        return 1

    steps = np.empty(m + 1, dtype=np.int64)
    improved = True
    while improved:
        improved = False
        for k in range(nf):
            f = free[k]
            lo = rptr[k]
            hi = rptr[k + 1]
            last = 0
            while True:
                nc = 0
                if x[f] != 0:
                    steps[nc] = q - x[f]
                    nc += 1
                for a in range(lo, hi):
                    xp = x[r_col[a]]
                    if xp != 0:
                        steps[nc] = xp * _inverse_mod(np.int64(r_val[a]), q) % q
                        nc += 1
                steps[:nc].sort()
                accepted = False
                for ci in range(nc):
                    mult = steps[ci]
                    if mult <= last or (ci > 0 and mult == steps[ci - 1]):
                        continue
                    old = x[f]
                    new = (old + mult) % q
                    wy = weight + int(new != 0) - int(old != 0)
                    for a in range(lo, hi):
                        old = x[r_col[a]]
                        new = (old - mult * np.int64(r_val[a])) % q
                        wy += int(new != 0) - int(old != 0)
                    if wy < weight:
                        x[f] = (x[f] + mult) % q
                        for a in range(lo, hi):
                            pc = r_col[a]
                            x[pc] = (x[pc] - mult * np.int64(r_val[a])) % q
                        weight = wy
                        improved = True
                        accepted = True
                        last = mult
                        break
                if not accepted:
                    break
    return 1


@_kernel
def _dense_to_sparse(det, q):
    """
    The non-zero entries mod q of a (shots, num_detectors) int64 array, in CSR form.

    Returns:
        (shot_ptr, defect_det, defect_val) as `_decode_batch` takes them, with the values
        reduced to [1, q).
    """
    shots, nd = det.shape
    shot_ptr = np.zeros(shots + 1, dtype=np.int64)
    for r in range(shots):
        count = 0
        for t in range(nd):
            v = det[r, t]
            if v != 0 and v % q != 0:
                count += 1
        shot_ptr[r + 1] = shot_ptr[r] + count
    defect_det = np.empty(shot_ptr[shots], dtype=np.int64)
    defect_val = np.empty(shot_ptr[shots], dtype=np.int64)
    k = 0
    for r in range(shots):
        for t in range(nd):
            v = det[r, t]
            if v != 0:
                v %= q
                if v != 0:
                    defect_det[k] = t
                    defect_val[k] = v
                    k += 1
    return shot_ptr, defect_det, defect_val


@_kernel
def _decode_batch(shot_ptr, defect_det, defect_val, nd, q, det_ptr, det_edge, edge_ptr, edge_det,
                  edge_coef, edge_obs, cap, max_cells, fallback_cells, max_nodes, out, sparse_rows,
                  info, record=None, record_count=None):
    """
    Union-find decoding of a batch, with the predictions of `decode_correction` (see the module
    docstring, "Three implementations").

    Args:
        shot_ptr, defect_det, defect_val: The syndromes in CSR form. The defects of shot r are
            the detectors defect_det[shot_ptr[r]:shot_ptr[r + 1]], by increasing index, with the
            values defect_val at the same places. Values are reduced mod q, and a defect whose
            value is 0 mod q is skipped.
        nd: The number of detectors.
        q: The prime dimension, below 2**31.
        det_ptr, det_edge: CSR table from a detector to its edges. The edges of detector t are
            det_edge[det_ptr[t]:det_ptr[t + 1]], by increasing index.
        edge_ptr, edge_det, edge_coef: CSR table from an edge to its detectors and coefficients,
            in the order of `edge_dets` and `edge_coefs`.
        edge_obs: (num_edges, num_observables) int64, C-contiguous, entries in [0, q).
        cap: `ENUM_CAP`, passed on to `_min_weight_from_rref`.
        max_cells: The `max_cluster_cells` setting. The elimination buffer never holds more
            cells than this, and a cluster that needs more goes to `_sparse_cluster`.
        out: (shots, num_observables) int64 of zeros. Receives the predictions, in [0, q).
        sparse_rows: (shots,) bool of False. Set to True for each shot with a cluster that went
            to `_sparse_cluster`.
        fallback_cells, max_nodes: Passed on to `_sparse_cluster`. When it gives up on a
            cluster for the dense elimination, that cluster gets a dense buffer of its own,
            of at most fallback_cells cells, which is freed afterwards.
        info: int64 array of length 3. The first two entries are passed on to
            `_sparse_cluster`, and info[2] counts the eliminations that fell back to dense.
        record, record_count: Optional. record is a (capacity, 3) int64 array and record_count
            an int64 array of length 1 holding 0. Every edge of the correction with a non-zero
            power x is counted in record_count[0], and while there is room it is written as the
            row (shot, edge, x) of record, in the order the predictions sum them. Without them
            (the default) nothing is recorded, and numba compiles the kernel without the steps.

    Returns:
        -1 when every shot was decoded. Otherwise the shot in which a sparse elimination
        needed more than max_nodes nodes. Decoding stopped there, and the rows of `out` from
        that shot on are not predictions.

    The scratch arrays take O(detectors + edges) and are allocated once per call. A shot touches
    only the entries of its own clusters, so its cost follows its defects and the size of its
    clusters, not the size of the model. A cluster of m detectors, n grown edges and rank r
    inside the budget costs m * (n + 1) cells and O(r m n) time for each elimination. A larger
    one costs what `_sparse_cluster` states. No step depends on q beyond the O(log q) of a
    modular inverse.
    """
    shots = shot_ptr.size - 1
    ne = edge_ptr.size - 1
    no = out.shape[1]

    # Per detector. An entry is current when det_epoch[t] == epoch.
    det_epoch = np.zeros(nd, dtype=np.int64)
    parent = np.empty(nd, dtype=np.int64)
    size = np.empty(nd, dtype=np.int64)       # root -> number of detectors
    mnext = np.empty(nd, dtype=np.int64)      # detector list of a cluster. Its head is the root.
    mtail = np.empty(nd, dtype=np.int64)
    ghead = np.empty(nd, dtype=np.int64)      # root -> grown-edge list
    gtail = np.empty(nd, dtype=np.int64)
    gcount = np.empty(nd, dtype=np.int64)
    valid = np.empty(nd, dtype=np.bool_)
    sval = np.empty(nd, dtype=np.int64)       # syndrome value, 0 for an absorbed detector
    created = np.empty(nd, dtype=np.int64)    # detectors in the order they entered a cluster
    checked = np.zeros(nd, dtype=np.int64)    # stamp of the last validity test of a root
    row_of = np.empty(nd, dtype=np.int64)
    pivots = np.empty(nd + 1, dtype=np.int64)

    # Per edge. growth[e] is current when growth_epoch[e] == epoch, and 0 otherwise.
    growth_epoch = np.zeros(ne, dtype=np.int64)
    growth = np.empty(ne, dtype=np.int64)
    touched = np.zeros(ne, dtype=np.int64)    # stamp of the last invalid cluster that touched e
    inc_stamp = np.zeros(ne, dtype=np.int64)  # stamp of the last growth step that touched e
    inc = np.empty(ne, dtype=np.int64)
    inc_list = np.empty(ne, dtype=np.int64)
    changed = np.empty(ne, dtype=np.int64)
    gnext = np.empty(ne, dtype=np.int64)
    col_edge = np.empty(ne, dtype=np.int64)
    x = np.empty(ne, dtype=np.int64)
    best = np.empty(ne, dtype=np.int64)
    free = np.empty(ne, dtype=np.int64)
    digits = np.empty(ne, dtype=np.int64)
    steps = np.empty(ne + 1, dtype=np.int64)
    inverse = np.empty(ne, dtype=np.int64)

    buf = np.empty(min(4096, max_cells), dtype=np.int32)
    stamp = 0

    for shot in range(shots):
        epoch = shot + 1
        ncreated = 0
        for k in range(shot_ptr[shot], shot_ptr[shot + 1]):
            v = defect_val[k] % q
            if v != 0:
                t = defect_det[k]
                det_epoch[t] = epoch
                parent[t] = t
                size[t] = 1
                mnext[t] = -1
                mtail[t] = t
                ghead[t] = -1
                gtail[t] = -1
                gcount[t] = 0
                valid[t] = False
                sval[t] = v
                created[ncreated] = t
                ncreated += 1
        if ncreated == 0:
            continue

        while True:
            # How many distinct invalid clusters touch each edge that is not fully grown.
            stamp += 1
            step = stamp
            ninc = 0
            for ci in range(ncreated):
                root = created[ci]
                if parent[root] != root or valid[root]:
                    continue
                stamp += 1
                t = root
                while t >= 0:
                    for k in range(det_ptr[t], det_ptr[t + 1]):
                        e = det_edge[k]
                        if touched[e] != stamp and (growth_epoch[e] != epoch or growth[e] < 2):
                            touched[e] = stamp
                            if inc_stamp[e] != step:
                                inc_stamp[e] = step
                                inc[e] = 1
                                inc_list[ninc] = e
                                ninc += 1
                            else:
                                inc[e] += 1
                    t = mnext[t]
            if ninc == 0:
                break                          # every cluster is valid, or none can grow

            nchanged = 0
            for ii in range(ninc):
                e = inc_list[ii]
                g = inc[e]
                if growth_epoch[e] == epoch:
                    g += growth[e]
                if g > 2:
                    g = 2
                growth[e] = g
                growth_epoch[e] = epoch
                if g < 2:
                    continue
                root = -1
                for k in range(edge_ptr[e], edge_ptr[e + 1]):
                    t = edge_det[k]
                    if det_epoch[t] != epoch:  # a detector that did not fire: valid on its own
                        det_epoch[t] = epoch
                        parent[t] = t
                        size[t] = 1
                        mnext[t] = -1
                        mtail[t] = t
                        ghead[t] = -1
                        gtail[t] = -1
                        gcount[t] = 0
                        valid[t] = True
                        sval[t] = 0
                        created[ncreated] = t
                        ncreated += 1
                    rt = _find(parent, t)
                    if root < 0:
                        root = rt
                    elif root != rt:
                        # root is a root here. The larger cluster stays, the first on a tie.
                        big, small = root, rt
                        if size[big] < size[small]:
                            big, small = small, big
                        parent[small] = big
                        size[big] += size[small]
                        mnext[mtail[big]] = small
                        mtail[big] = mtail[small]
                        if gcount[small] > 0:
                            if gcount[big] == 0:
                                ghead[big] = ghead[small]
                            else:
                                gnext[gtail[big]] = ghead[small]
                            gtail[big] = gtail[small]
                            gcount[big] += gcount[small]
                        root = big
                if root < 0:
                    continue                   # an edge without detectors never gets here
                gnext[e] = -1
                if gcount[root] == 0:
                    ghead[root] = e
                else:
                    gnext[gtail[root]] = e
                gtail[root] = e
                gcount[root] += 1
                changed[nchanged] = root
                nchanged += 1

            for ii in range(nchanged):
                root = _find(parent, changed[ii])
                if checked[root] == step:
                    continue
                checked[root] = step
                n = gcount[root]
                need = size[root] * (n + 1)
                if need > max_cells:
                    sparse_rows[shot] = True
                    status = _sparse_cluster(root, size[root], n, q, cap, False,
                                             fallback_cells, max_nodes, mnext, sval, row_of,
                                             ghead, gnext, edge_ptr, edge_det, edge_coef,
                                             col_edge, x, info)
                    if status == 3:
                        return shot
                    if status == 2:
                        info[2] += 1
                        own = np.empty(need, dtype=np.int32)
                        m = _fill_cluster(own, root, n, mnext, sval, row_of, ghead, gnext,
                                          edge_ptr, edge_det, edge_coef, col_edge)
                        status = int(_eliminate(own, m, n, q, pivots, False) >= 0)
                    valid[root] = status == 1
                    continue
                if need > buf.size:
                    buf = np.empty(min(max(need, 2 * buf.size), max_cells), dtype=np.int32)
                m = _fill_cluster(buf, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                  edge_det, edge_coef, col_edge)
                valid[root] = _eliminate(buf, m, n, q, pivots, False) >= 0

        for ci in range(ncreated):
            root = created[ci]
            if parent[root] != root or not valid[root] or gcount[root] == 0:
                continue
            n = gcount[root]
            need = size[root] * (n + 1)
            if need > max_cells:
                sparse_rows[shot] = True
                status = _sparse_cluster(root, size[root], n, q, cap, True, fallback_cells,
                                         max_nodes, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                         edge_det, edge_coef, col_edge, x, info)
                if status == 3:
                    return shot
                if status == 2:
                    info[2] += 1
                    own = np.empty(need, dtype=np.int32)
                    m = _fill_cluster(own, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                      edge_det, edge_coef, col_edge)
                    rank = _eliminate(own, m, n, q, pivots, True)
                    _min_weight_from_rref(own, n, rank, q, pivots, cap, x, best, free, digits,
                                          steps, inverse)
            else:
                if need > buf.size:
                    buf = np.empty(min(max(need, 2 * buf.size), max_cells), dtype=np.int32)
                m = _fill_cluster(buf, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                  edge_det, edge_coef, col_edge)
                rank = _eliminate(buf, m, n, q, pivots, True)
                _min_weight_from_rref(buf, n, rank, q, pivots, cap, x, best, free, digits, steps,
                                      inverse)
            for j in range(n):
                xj = x[j]
                if xj != 0:
                    e = col_edge[j]
                    for o in range(no):
                        out[shot, o] = (out[shot, o] + xj * edge_obs[e, o]) % q
                    if record is not None:
                        k = record_count[0]
                        if k < record.shape[0]:
                            record[k, 0] = shot
                            record[k, 1] = e
                            record[k, 2] = xj
                        record_count[0] = k + 1
    return -1


def _take_shots(rows, shot_ptr, defect_det, defect_val) -> tuple:
    """The shots `rows` of a batch in the CSR form of `_dense_to_sparse`, in the same form."""
    counts = shot_ptr[rows + 1] - shot_ptr[rows]
    ptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    at = np.repeat(shot_ptr[rows] - ptr[:-1], counts) + np.arange(ptr[-1])
    return ptr, defect_det[at], defect_val[at]


class CompiledUnionFind(CompiledDecoder):
    """
    Edge e touches detectors edge_dets[e] with coefficients edge_coefs[e] (both tuples), and shifts
    the observables by edge_obs[e] (row of a (num_edges, num_observables) array), per unit power.

    `approximate_tables` is True when the DEM had a table mechanism, whose edges are first-order
    lines (see decoders/edges.py).
    """

    # A decoder pickled before the attribute existed was built from a model without tables.
    approximate_tables = False

    # The line of the compiled model behind each edge, and its power per unit power of the edge
    # (see `edges.edge_sources`). `compile_decoder_for_dem` keeps its model in `_lines_model`,
    # and `_find_edge_lines` sets them from it on the first `decode_shots_with_lines` call or
    # when the decoder is pickled, so a decoder that never names its lines never pays for them.
    # None on a decoder built directly or pickled before they existed: `decode_shots_with_lines`
    # then refuses.
    edge_line = None
    edge_line_scale = None
    _lines_model = None

    def __init__(self, *, dimension: int, num_detectors: int, num_observables: int,
                 edge_dets: list[tuple[int, ...]], edge_coefs: list[tuple[int, ...]],
                 edge_obs: np.ndarray, edge_prob: np.ndarray, num_ambiguous: int = 0,
                 num_invisible: int = 0, max_cluster_cells: int = DEFAULT_MAX_CLUSTER_CELLS):
        self.dimension = dimension
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        self.edge_dets = edge_dets
        self.edge_coefs = edge_coefs
        self.edge_obs = edge_obs
        self.edge_prob = edge_prob
        self.num_ambiguous = num_ambiguous     # lines dropped for a likelier one with equal detectors
        self.num_invisible = num_invisible     # lines that touch no detector
        # A cluster whose matrix has more cells is eliminated in sparse form (see the module
        # docstring, "Large clusters").
        self.max_cluster_cells = _checked_max_cluster_cells(max_cluster_cells)
        self._build()

    def _build(self) -> None:
        """
        Builds what decoding needs from the edge lists: `_det_edges` for the reference, and the
        flat int64 arrays of the kernel (`_det_ptr`, `_det_edge`, `_edge_ptr`, `_edge_det`,
        `_edge_coef`, `_edge_obs`). None of them is pickled. `__setstate__` builds them again.
        Also resets what the last decode left: `last_sparse_rows` and `last_sparse_fill`.
        """
        # One boolean per row of the last batch: True when a cluster of that row was above
        # max_cluster_cells and went through the sparse elimination. None before any decode.
        self.last_sparse_rows = None
        # (nodes of E, entries of R): the largest held by one sparse elimination in the last batch.
        # Sparse eliminations of the last batch that gave up and were redone densely:
        # `last_dense_fallbacks`. Both are read through properties: `_last_info` holds what the
        # numba kernel counted, and `_uncounted` the shots with such clusters that the native
        # kernel solved without an elimination, which are counted when one of the two is read.
        self._last_info = (0, 0, 0)
        self._uncounted = None
        det_edges: list[list[int]] = [[] for _ in range(self.num_detectors)]
        for e, dets in enumerate(self.edge_dets):
            for t in dets:
                det_edges[t].append(e)
        self._det_edges = det_edges

        def csr(rows) -> tuple[np.ndarray, np.ndarray]:
            ptr = np.zeros(len(rows) + 1, dtype=np.int64)
            ptr[1:] = np.cumsum([len(row) for row in rows], dtype=np.int64)
            return ptr, np.array([v for row in rows for v in row], dtype=np.int64)

        self._det_ptr, self._det_edge = csr(det_edges)
        self._edge_ptr, self._edge_det = csr(self.edge_dets)
        self._edge_coef = csr(self.edge_coefs)[1] % self.dimension
        self._edge_obs = np.ascontiguousarray(
            np.asarray(self.edge_obs, dtype=np.int64).reshape(len(self.edge_dets),
                                                             self.num_observables)
            % self.dimension)
        # The tables of sdim's native kernel, made on the first decode (`_native_growth`).
        self._growth = False

    _DERIVED = ("_det_edges", "_det_ptr", "_det_edge", "_edge_ptr", "_edge_det", "_edge_coef",
                "_edge_obs", "last_sparse_rows", "last_sparse_fill", "last_dense_fallbacks",
                "_last_info", "_uncounted", "_growth")

    def _counted(self) -> tuple:
        """
        (nodes, entries, dense fallbacks) of the last batch. The native kernel eliminates nothing,
        so its shots with clusters above max_cluster_cells go through the numba kernel here, once.
        """
        if self._uncounted is not None:
            batch, settings = self._uncounted
            shots, info = batch[0].size - 1, np.zeros(3, dtype=np.int64)
            self._run_kernel(*batch, np.zeros((shots, self.num_observables), dtype=np.int64),
                             np.zeros(shots, dtype=np.bool_), info, settings=settings)
            nodes, entries, fallbacks = self._last_info
            self._last_info = (max(nodes, int(info[0])), max(entries, int(info[1])), fallbacks + int(info[2]))
            self._uncounted = None
        return self._last_info

    @property
    def last_sparse_fill(self) -> tuple:
        return self._counted()[:2]

    @property
    def last_dense_fallbacks(self) -> int:
        return self._counted()[2]

    def __getstate__(self) -> dict:
        # The pickle carries the edges' lines, not the model they are read from.
        self._find_edge_lines()
        state = self.__dict__.copy()
        for name in self._DERIVED:
            state.pop(name, None)
        state.pop("_lines_model", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("max_cluster_cells", DEFAULT_MAX_CLUSTER_CELLS)
        self._build()

    def _find_edge_lines(self) -> None:
        """
        Sets `edge_line` and `edge_line_scale` from the model `compile_decoder_for_dem` kept, once,
        and then drops the model. Each edge's key is the one `compile_decoder_for_dem` built it
        from: its detectors with their coefficients (the first is 1), then its observables at
        num_detectors + o. Does nothing when there is no model to read.
        """
        dem = self.__dict__.get("_lines_model")
        if dem is None:
            return
        nd = self.num_detectors
        obs_rows = np.asarray(self.edge_obs, dtype=np.int64).reshape(len(self.edge_dets), self.num_observables)
        keys = [tuple(zip(dets, coefs)) + tuple((nd + o, v) for o, v in enumerate(obs) if v)
                for dets, coefs, obs in zip(self.edge_dets, self.edge_coefs, obs_rows.tolist())]
        line, scale = edge_sources(dem, keys)
        # Threads may make the first call together. Each one that still sees the model reads the
        # same lines, `edge_line` is set after `edge_line_scale` (a reader that sees it sees both),
        # and the model goes last, so no thread finds neither the model nor the lines.
        self.edge_line_scale = scale
        self.edge_line = line
        self.__dict__.pop("_lines_model", None)

    @property
    def num_edges(self) -> int:
        return len(self.edge_dets)

    # -- decoding -------------------------------------------------------------------------------

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """
        Predictions for a batch, from the numba kernel. They equal those of
        `decode_shots_reference` exactly.

        The kernel works on the non-zero detectors of each shot. This method finds them in the
        dense array, which costs two passes over shots * num_detectors entries (one counts the
        defects, one copies them), and the rest of the work follows the number of defects. A
        caller that already has the defects can pass them to `decode_shots_sparse` and skip
        both passes.

        A shot with a cluster above `max_cluster_cells` is decoded by the sparse elimination,
        with the same predictions. Afterwards `last_sparse_rows[r]` says whether row r of
        `detections` had such a cluster.

        Args:
            detections: (shots, num_detectors) array of detector values, of any integer or
                boolean dtype. Values are reduced mod the dimension.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts in [0, dimension).

        Raises:
            ValueError: detections is not 2-D with num_detectors columns. Also when the sparse
                elimination of a cluster needs more than 2**31 - 1 non-zero entries (over
                60 GB) and the cluster's dense matrix is above `DENSE_FALLBACK_MAX_CELLS`.
                The message names the row of `detections`. Under `collect` the worker passes
                the distinct syndromes of a batch, so the row counts those. The error ends
                the run: `collect` raises it, and the rows already written to the results
                file stay.
        """
        return self._decode_sparse(*self._fired(detections))

    def decode_shots_sparse(self, shot_ptr: np.ndarray, detectors: np.ndarray,
                            values: np.ndarray) -> np.ndarray:
        """
        Predictions for a batch given as the non-zero detectors of each shot (CSR form), from the
        numba kernel. `decode_shots` on the dense array of the same syndromes returns the same.

        Args:
            shot_ptr: Integer array of length shots + 1. The defects of shot r are the entries
                shot_ptr[r]:shot_ptr[r + 1] of `detectors` and `values`. shot_ptr[0] is 0, the
                last entry is len(detectors), and the entries do not decrease.
            detectors: Detector index of each defect. Strictly increasing within a shot.
            values: Value of each defect, any integers. They are reduced mod the dimension, and
                a value that is 0 mod the dimension is ignored.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts in [0, dimension).

        Raises:
            ValueError: the three arrays are not a valid CSR description: wrong dimensions or
                lengths, shot_ptr that decreases or does not span the defects, a detector index
                outside [0, num_detectors), or detectors of a shot that are not strictly
                increasing. Also in the case `decode_shots` describes, a sparse elimination
                above 2**31 - 1 entries.
        """
        ptr = np.ascontiguousarray(shot_ptr, dtype=np.int64)
        idx = np.ascontiguousarray(detectors, dtype=np.int64)
        val = np.ascontiguousarray(values, dtype=np.int64)
        if ptr.ndim != 1 or idx.ndim != 1 or val.ndim != 1:
            raise ValueError("shot_ptr, detectors and values must be 1-D")
        if idx.size != val.size:
            raise ValueError(f"detectors has {idx.size} entries but values has {val.size}")
        if ptr.size == 0 or ptr[0] != 0 or ptr[-1] != idx.size or (np.diff(ptr) < 0).any():
            raise ValueError("shot_ptr must start at 0, end at len(detectors) and not decrease")
        if idx.size and (idx.min() < 0 or idx.max() >= self.num_detectors):
            raise ValueError(f"detector indices must lie in [0, {self.num_detectors})")
        if idx.size > 1:
            ordered = np.diff(idx) > 0
            ordered[ptr[1:-1][(ptr[1:-1] > 0) & (ptr[1:-1] < idx.size)] - 1] = True
            if not ordered.all():
                raise ValueError("the detectors of each shot must be strictly increasing")
        return self._decode_sparse(ptr, idx, val)

    def decode_shots_with_lines(self, detections: np.ndarray) -> tuple:
        """
        The predictions of `decode_shots`, with the lines of the compiled model behind them.

        The correction of a shot is a power x_e of a few edges, and its prediction is the sum
        of x_e * edge_obs[e]. Each edge is a line of the model the decoder was compiled on
        (`edges.edge_sources`), and this method names it with its power on that line's
        generator. Over the entries of a shot, the sum of power * generator is the correction:
        its observable part is the prediction, and on every cluster the decoder solved its
        detector part is the syndrome. `sdim.magic.ExactCorrector.read_lines` reads such
        lines, of the model `ExactCorrector.lines`, as a hypothesis.
        The edges' lines are read from the compiled model on the first call (one pass over
        its mechanisms), so that model must not change between compiling and that call.

        The kernel is the one of `decode_shots`, with a step that writes each edge of the
        correction out, so the predictions are equal. The written entries take O(1) each. When
        they do not fit the first guess of their number, the batch is decoded once more with
        room for all of them.

        Args:
            detections: As for `decode_shots`.

        Returns:
            tuple: (predictions, shot_ptr, line, power). predictions is what `decode_shots`
                returns. Shot r has the entries shot_ptr[r]:shot_ptr[r + 1] of line and power
                (int64), in the order the kernel sums them, one per edge with a non-zero power.
                line is an index into the compiled model's `mechanisms`, and power is in
                [1, dimension). An edge without a source line (a line of a mechanism of rank 2
                or more in the compiled model) has line -1 and power 0.

        Raises:
            ValueError: As for `decode_shots`, and when the decoder was not compiled by
                `compile_decoder_for_dem`, so it does not know its lines.
        """
        self._find_edge_lines()
        if self.edge_line is None:
            raise ValueError("this decoder does not know the lines behind its edges: compile it with "
                             "compile_decoder_for_dem")
        shot_ptr, defect_det, defect_val = self._fired(detections)
        shots = shot_ptr.size - 1
        capacity = 2 * defect_det.size + 16
        while True:
            record = np.zeros((capacity, 3), dtype=np.int64)
            count = np.zeros(1, dtype=np.int64)
            out = self._decode_sparse(shot_ptr, defect_det, defect_val, (record, count))
            if count[0] <= capacity:
                break
            capacity = int(count[0])
        record = record[:count[0]]
        ptr = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(np.bincount(record[:, 0], minlength=shots), out=ptr[1:])
        edge = record[:, 1]
        line = np.asarray(self.edge_line, dtype=np.int64)[edge]
        power = record[:, 2] % self.dimension * np.asarray(self.edge_line_scale, dtype=np.int64)[edge]
        return out, ptr, line, power % self.dimension

    def _decode_sparse(self, shot_ptr: np.ndarray, defect_det: np.ndarray,
                       defect_val: np.ndarray, record: tuple = ()) -> np.ndarray:
        shots = shot_ptr.size - 1
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        sparse_rows = np.zeros(shots, dtype=np.bool_)
        info = np.zeros(3, dtype=np.int64)
        settings = (ENUM_CAP, self.max_cluster_cells, DENSE_FALLBACK_MAX_CELLS, MAX_SPARSE_NODES)
        uncounted = None
        growth = None if record else self._native_growth()
        if growth is None:
            failed = self._run_kernel(shot_ptr, defect_det, defect_val, out, sparse_rows, info, record)
        else:
            failed = -1
            rest = np.empty(shots, dtype=np.int64)
            left = sdim_native().decode_growth(growth, shot_ptr, defect_det, defect_val,
                                               self.max_cluster_cells, DENSE_FALLBACK_MAX_CELLS, ENUM_CAP,
                                               out, rest, sparse_rows)
            large = np.flatnonzero(sparse_rows)
            if large.size:
                uncounted = _take_shots(large, shot_ptr, defect_det, defect_val), settings
            if left:
                rows = rest[:left]
                part, part_sparse = np.zeros((left, out.shape[1]), dtype=np.int64), np.zeros(left, dtype=np.bool_)
                failed = self._run_kernel(*_take_shots(rows, shot_ptr, defect_det, defect_val), part,
                                          part_sparse, info)
                out[rows], sparse_rows[rows] = part, part_sparse
                failed = failed if failed < 0 else int(rows[failed])
        self.last_sparse_rows = sparse_rows
        self._last_info = tuple(info.tolist())
        self._uncounted = uncounted
        if failed >= 0:
            raise ValueError(
                f"row {failed} of the detections passed to decode_shots: the sparse elimination "
                f"of a cluster above max_cluster_cells = {self.max_cluster_cells} needs more "
                f"than {MAX_SPARSE_NODES} non-zero entries, the most it can index. The cluster's "
                f"dense matrix is also above the {DENSE_FALLBACK_MAX_CELLS} cells that the "
                f"decoder falls back to. Decode at a lower error rate or a smaller distance.")
        return out

    def _run_kernel(self, shot_ptr, defect_det, defect_val, out, sparse_rows, info, record=(),
                    settings=None) -> int:
        """`_decode_batch` with this decoder's tables and settings, or with the `settings` of a batch."""
        if settings is None:
            settings = ENUM_CAP, self.max_cluster_cells, DENSE_FALLBACK_MAX_CELLS, MAX_SPARSE_NODES
        return _decode_batch(
            shot_ptr, defect_det, defect_val, self.num_detectors, self.dimension, self._det_ptr,
            self._det_edge, self._edge_ptr, self._edge_det, self._edge_coef, self._edge_obs,
            *settings, out, sparse_rows, info, *record)

    def _native_growth(self):
        """
        The tables of `decode_growth` in sdim's native module (native/src/decode_growth.cpp), or
        None: no native module, or an edge on more than two detectors. That kernel takes a batch
        in place of `_decode_batch`, with the same predictions, and lists the shots it leaves.
        """
        native = sdim_native()
        if native is None or not hasattr(native, "decode_growth"):
            return None
        if self._growth is False:
            self._growth = native.growth_tables(self.dimension, self._det_ptr, self._det_edge, self._edge_ptr,
                                                self._edge_det, self._edge_coef, self._edge_obs)
        return self._growth

    def _fired(self, detections: np.ndarray) -> tuple:
        """`_dense_to_sparse` of a batch, after the shape check of `decode_shots`."""
        fired = getattr(sdim_native(), "fired_detectors", None)
        if fired is not None:
            det = np.asarray(detections)
            if det.dtype.kind in "biu" and det.dtype.isnative and det.shape[1:] == (self.num_detectors,):
                return fired(np.ascontiguousarray(det), self.dimension)
        return _dense_to_sparse(self._as_detections(detections), self.dimension)

    def decode_shots_reference(self, detections: np.ndarray) -> np.ndarray:
        """
        Predictions for a batch, from the Python reference (`decode_correction` on each shot).
        Slow. It is the oracle that the tests hold `decode_shots` against. The reference does
        not read `max_cluster_cells`: every cluster gets a dense matrix of whatever size it
        needs.

        Args:
            detections: As for `decode_shots`.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts in [0, dimension).

        Raises:
            ValueError: detections is not 2-D with num_detectors columns.
        """
        detections = self._as_detections(detections) % self.dimension
        out = np.zeros((detections.shape[0], self.num_observables), dtype=np.int64)
        for r in range(detections.shape[0]):
            if detections[r].any():
                edges, powers, _ = self.decode_correction(detections[r])
                if edges:
                    # Each product is reduced before the sum: at q near 2**31 a sum of three
                    # products of residues no longer fits int64.
                    out[r] = (powers[:, None] * self._edge_obs[edges] % self.dimension).sum(axis=0)
        return out % self.dimension

    def _as_detections(self, detections: np.ndarray) -> np.ndarray:
        """The batch as a C-contiguous int64 array, after the shape check of `decode_shots`."""
        det = np.ascontiguousarray(detections, dtype=np.int64)
        if det.ndim != 2 or det.shape[1] != self.num_detectors:
            raise ValueError(f"detections has shape {det.shape}, expected "
                             f"(shots, {self.num_detectors})")
        return det

    def decode_correction(self, syndrome: np.ndarray) -> tuple[list[int], np.ndarray, bool]:
        """
        The correction for one syndrome: edge indices, the power of each, and whether every
        cluster became valid. When it did, sum_k powers[k] * (edge vector of edges[k])
        reproduces the syndrome exactly.
        """
        q = self.dimension
        s = np.asarray(syndrome, dtype=np.int64) % q
        det_edges, edge_dets = self._det_edges, self.edge_dets

        parent: dict[int, int] = {}
        members: dict[int, list[int]] = {}     # root -> detectors of the cluster
        grown: dict[int, list[int]] = {}       # root -> fully grown edges of the cluster
        valid: dict[int, bool] = {}            # root -> validity
        growth: dict[int, int] = {}            # edge -> half-edges grown, 0..2

        def find(x: int) -> int:
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:           # path compression
                parent[x], x = root, parent[x]
            return root

        def new_cluster(t: int, is_valid: bool) -> None:
            parent[t] = t
            members[t] = [t]
            grown[t] = []
            valid[t] = is_valid

        def union(a: int, b: int) -> int:
            if a == b:
                return a
            if len(members[a]) < len(members[b]):
                a, b = b, a
            parent[b] = a
            members[a].extend(members.pop(b))
            grown[a].extend(grown.pop(b))
            valid.pop(b)
            return a

        for t in np.nonzero(s)[0].tolist():
            new_cluster(t, False)

        while True:
            invalid = [r for r, ok in valid.items() if not ok]
            if not invalid:
                break
            # How many distinct invalid clusters touch each edge that is not fully grown.
            increments: dict[int, int] = {}
            for r in invalid:
                touched: set[int] = set()
                for t in members[r]:
                    for e in det_edges[t]:
                        if e not in touched and growth.get(e, 0) < 2:
                            touched.add(e)
                            increments[e] = increments.get(e, 0) + 1
            if not increments:
                break                          # invalid clusters that cannot grow any further
            changed: list[int] = []
            for e, inc in increments.items():
                g = min(2, growth.get(e, 0) + inc)
                growth[e] = g
                if g < 2:
                    continue
                root = None
                for t in edge_dets[e]:
                    if t not in parent:
                        new_cluster(t, True)   # a detector that did not fire: valid on its own
                    rt = find(t)
                    root = rt if root is None else union(find(root), rt)
                root = find(root)
                grown[root].append(e)
                changed.append(root)
            for r in {find(x) for x in changed}:
                valid[r] = self._solve_cluster(members[r], grown[r], s) is not None

        edges: list[int] = []
        powers: list[int] = []
        complete = all(valid.values())
        for r, ok in valid.items():
            if not ok or not grown[r]:
                continue
            x0, kernel = gf_q.solve_with_kernel(self._cluster_matrix(members[r], grown[r]),
                                                s[members[r]], q)
            x = min_weight_solution(x0, kernel, q)
            nz = np.nonzero(x)[0]
            edges.extend(grown[r][k] for k in nz.tolist())
            powers.extend(x[nz].tolist())
        return edges, np.asarray(powers, dtype=np.int64), complete

    def _cluster_matrix(self, dets: list[int], edges: list[int]) -> np.ndarray:
        """H_c: the cluster's edges as columns, restricted to the cluster's detectors."""
        row = {t: i for i, t in enumerate(dets)}
        h = np.zeros((len(dets), len(edges)), dtype=np.int64)
        for j, e in enumerate(edges):
            for t, c in zip(self.edge_dets[e], self.edge_coefs[e]):
                h[row[t], j] = c               # every detector of a grown edge is in the cluster
        return h

    def _solve_cluster(self, dets: list[int], edges: list[int], s: np.ndarray) -> np.ndarray | None:
        """A solution of H_c x == s_c mod q over the cluster's edges, or None (validity test)."""
        return gf_q.solve(self._cluster_matrix(dets, edges), s[dets], self.dimension)


class QuditUnionFindDecoder(Decoder, name="union_find"):
    """
    Union-find over Z_q with linear-algebra cluster validity.

    Settings:
        edges: Where the edges come from (see decoders/edges.py).
            "lines": every line of `dem.to_lines()`. Exact, and it grows with q.
            "generators": one edge per basis vector of each mechanism, from
                `dem.to_generator_lines()`. Its size does not depend on q.
            "auto" (default): "generators", for every model at every q (see "Why generators
                by default" below). "lines" is used only when it is set explicitly.
            The compiled decoder holds the resolved choice in its `edges` attribute.
            Table mechanisms (general Pauli channels) become first-order lines under every
            choice, at most one per row of the table (see decoders/edges.py). The compiled
            decoder then has `approximate_tables = True`, and the results rows of the task have
            `"approximate_tables": true` in their settings.
        max_cluster_cells: The largest cluster matrix, in cells, that `decode_shots` eliminates
            in dense form: (detectors of the cluster) * (grown edges + 1). A cell takes 4
            bytes, and the default of 2**14 cells is 64 KiB. A larger cluster is eliminated in
            sparse form, in memory that follows its non-zeros and their fill-in (see the module
            docstring, "Large clusters"). The setting changes no prediction and nothing is
            refused. It only moves the size at which the kernel changes method. The results
            record the shots that had a cluster above it as "sparse_path_shots". Because it
            changes no prediction, results rows written with different values of it are summed,
            and a run resumes a results file written with another value.

    What "generators" changes. Cluster validity over the whole model loses nothing: every line of
    a mechanism is a combination over Z_q of its basis vectors, so the edges span the same
    syndromes and a syndrome the lines can explain is one the generators can explain. Growth
    changes. A line a * b_1 + c * b_2 is one edge that joins every detector of b_1 and b_2 when it
    is fully grown. With generators a cluster reaches the detectors of b_2 only through b_1 and
    then b_2, one growth step later when they share no detector, so clusters merge later and the
    grown edge sets differ. The solution changes too. `min_weight_solution` counts edges, and a
    fault a * b_1 + c * b_2 that was one edge now costs two. A fault of weight w in mechanisms can
    cost up to w times the largest rank in edges, so the weight up to which correction is
    guaranteed on a topological code falls by that factor in the worst case. That is a bound,
    not what was measured.

    Measured, lines against generators. Surface code, circuit-level noise with N2 after each
    two-qudit gate, p = 0.006, d rounds. Errors out of 40,000 DEM-sampled shots per seed
    (`dem.compile_sampler(seed).sample(40000)`, the same shots for both settings), as the mean
    and, in parentheses, the range over seeds 1 to 8, and the decode time per shot of the kernel
    on one core:

        d  q   no decoding            lines                    generators
        7  3   13376 (13239-13590)    178 (167-189)    55 us    84 (72-93)    24 us
        7  5   15318 (15118-15487)    272 (251-303)   116 us    80 (68-94)    33 us
        7  7   16260 (16083-16353)    337 (298-371)   177 us    88 (71-107)   38 us
        9  3   17999 (17855-18170)     96 (80-118)    133 us    34 (26-42)    55 us
        9  5   20956 (20864-21036)    166 (147-188)   282 us    34 (23-41)    73 us
        9  7   22268 (22156-22459)    199 (180-227)   422 us    38 (29-44)    83 us

    The times are the medians over the eight seeds of `benchmarks/union_find_edges_table.py
    --time` on an otherwise idle 2-core machine (AMD EPYC 9V74); the time per shot hardly changes
    with the seed. The script without --time reproduces the error counts. Generators made 2.1 to
    5.3 times fewer errors (the totals over the eight seeds), fewer on every seed, and decoded 2.3
    to 5.1 times faster. The time with lines
    grows with q (2563, 4747 and 6931 edges at d = 7) and the time with generators almost does not
    (1471 edges at every q). The gap is not a fault of the kernel on lines: in the earlier run
    `decode_shots_reference` gave identical predictions on all 40,000 shots at d = 7 and on the
    first 4,000 at d = 9. With generators every decode was complete and every correction of
    `decode_correction` added up to its syndrome (40,000 shots at d = 7, 4,000 at d = 9). At
    p = 0.003 and distance 3 and 5, q = 3, 5, 7 and 17, generators were equal or better as well.

    At large q, where only generators can be built (p = 0.003, 40,000 shots, errors and time
    per shot): d = 5 gives 5, 8 and 9 errors at q = 65537, 1000003 and 2147483629 against about
    6,140 without decoding, at 4 us. d = 7 gives 4, 1 and 0 errors against about 10,800, at
    10 us. The time per shot does not depend on q.

    Why generators by default. The table above shows fewer errors and a shorter decode at
    every q measured, and generators are the only edges that can be built at large q. So "auto"
    resolves to "generators" for every model. On a model whose mechanisms all have rank 1 the two
    edge models hold the same lines, so only models with mechanisms of rank 2 or more decode
    differently. Results decoded on lines before this default carry decoder version 3, and the
    version is part of the task id, so they are not summed with results of this version.
    """

    # 2: minimum-weight solution inside each cluster (see the module docstring, step 4).
    # 3: decode_shots runs the numba kernel. Predictions are those of version 2.
    # The sparse elimination of large clusters did not bump the version either: it returns the
    # solution of the dense one, and before it existed such clusters raised an error.
    # 4: "auto" resolves to "generators" at every q. Version 3 resolved it to "lines" where no
    # mechanism made more than 8 lines, which covered every built-in study. The task id holds the
    # version and no decoder setting, so results decoded on lines under version 3 keep their own
    # ids. A run with edges="lines" set explicitly writes "lines" in every row's settings, and
    # the results file refuses to sum such rows with rows decoded on generators.
    version = 4

    # Dense and sparse eliminations return the same solution, so results rows written with
    # different budgets belong to the same decoder.
    settings_without_effect_on_predictions = ("max_cluster_cells",)

    # Compiled decoders have decode_shots_with_lines, for correction="exact".
    names_lines = True

    def __init__(self, max_cluster_cells: int = DEFAULT_MAX_CLUSTER_CELLS, edges: str = "auto"):
        """
        Raises:
            ValueError: max_cluster_cells is not a positive int, or edges is not one of
                "auto", "lines", "generators".
        """
        check_edges(edges)
        super().__init__(max_cluster_cells=_checked_max_cluster_cells(max_cluster_cells),
                         edges=edges)
        self.edges = edges

    def resolved_params(self, dem: DetectorErrorModel) -> dict:
        """
        The settings with `edges` resolved for this model ("auto" becomes what it picks), and
        `"approximate_tables": True` when the model has a table mechanism.
        """
        settings = {**self.params, "edges": self.resolved_edges()}
        if has_tables(dem):
            settings["approximate_tables"] = True
        return settings

    def resolved_edges(self) -> str:
        """"generators" for "auto", else the setting itself. No model is needed: "auto" picks
        generators for every model."""
        return "generators" if self.edges == "auto" else self.edges

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledUnionFind:
        q, nd, no = dem.dimension, dem.num_detectors, dem.num_observables
        resolved = self.resolved_edges()
        best: dict[tuple, tuple[float, tuple, np.ndarray]] = {}
        invisible = ambiguous = 0
        for mech in edge_model(dem, resolved).mechanisms:
            for t in mech.generators[0]:
                if t < 0:      # DetectorErrorModel accepts it; as a detector it crashes the decode kernel
                    raise ValueError(f"a generator refers to target {t!r}, but the model has {nd} detectors "
                                     f"and {no} observables (targets 0 to {int(nd) + int(no) - 1})")
            g = {t: v % q for t, v in mech.generators[0].items() if v % q}
            dets = sorted((t, v) for t, v in g.items() if t < nd)
            if not dets:
                invisible += 1
                continue
            inv = pow(dets[0][1], -1, q)       # scale so the first detector coefficient is 1
            key = tuple((t, v * inv % q) for t, v in dets)
            # The observable shift as (observable, non-zero coefficient) pairs: a unit times a
            # non-zero residue is non-zero, so two shifts are equal when their pairs are.
            obs = {t - nd: v * inv % q for t, v in g.items() if t >= nd}
            for o in obs:
                if o >= no:
                    np.zeros(no, dtype=np.int64)[o] = 0     # the IndexError of an observable out of range
            prev = best.get(key)
            if prev is None:
                best[key] = (mech.probability, key, obs)
            else:
                ambiguous += 1
                if prev[2] != obs and mech.probability > prev[0]:
                    best[key] = (mech.probability, key, obs)
        items = list(best.values())
        edge_obs = np.zeros((len(items), no), dtype=np.int64)
        for k, (_, _, obs) in enumerate(items):
            for o, v in obs.items():
                edge_obs[k, o] = v
        compiled = CompiledUnionFind(
            dimension=q, num_detectors=nd, num_observables=no,
            edge_dets=[tuple(t for t, _ in key) for _, key, _ in items],
            edge_coefs=[tuple(c for _, c in key) for _, key, _ in items],
            edge_obs=edge_obs,
            edge_prob=np.array([p for p, _, _ in items], dtype=np.float64),
            num_ambiguous=ambiguous, num_invisible=invisible,
            max_cluster_cells=self.params["max_cluster_cells"])
        compiled.edges = resolved              # "lines" or "generators": what the edges came from
        compiled.approximate_tables = has_tables(dem)
        compiled._lines_model = dem            # read on the first decode_shots_with_lines call
        return compiled
