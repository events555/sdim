"""
The matching edges of the "pymatching" decoder, built from arrays of lines in numba.

`MatchingDecoder.compile_decoder_for_dem` used to walk the line mechanisms of
`edges.edge_model(dem, resolved)` in Python: a canonical key per line, a dict that merges the
lines of one key, and a dict that groups the keys by their pair of detectors. At distance 21
that walk and the line mechanisms it reads took about 1.4 s, nearly all of the compile time.

`matching_edge_arrays` gets the same lines as arrays from sdim (`_generator_line_arrays` for
"generators", `DetectorErrorModel._line_arrays` for "lines") and does the same three steps in
numba kernels: merging the lines of one key, splitting the hyperedges into edges (the search of
`_decompose`, with a stack in place of recursion), and one edge per pair of detectors. The result is the decoder's edge arrays, equal to those of the Python walk
bit for bit: the same edges in the same order, the same coefficients, and weights from the same
floating-point operations in the same order (numba's log is the C library's, as Python's is).
The merge of two lines of one key is exact in both: `sdim.dem._merge_certified` rounds
a + b - a * b once with no libm, and where it cannot be certain it hands the merge to Python.

It returns None wherever the Python walk must run instead, which then gives its usual result or
error:

- a model with a table mechanism, a probability that is not a Python float, or entries that
  sdim's array paths do not take (see `_generator_line_arrays` and `_line_arrays`).
- a line that touches three detectors or more and has no split into edges, when `hyperedges` is
  "raise".
- two lines of one key whose merge has a probability outside [0, 1], where the Python walk
  raises its ValueError, or whose rounding `_merge_certified` cannot certify (a few
  in 10**11 of random ones), which the Python walk merges in exact integers.

Cost: one pass over the lines' entries to find equal keys (a hash table), the search of each
hyperedge over the keys of its detectors (as in Python), one sort of the keys by their detector
pair, and one pass over the keys. Nothing depends on q.
"""

from __future__ import annotations

import math
import operator

import numpy as np
from numba import njit

from sdim._jit import _kernel
from sdim.dem import _merge_certified, _mod_inverse

from shepherd.decoders.edges import _has_tables

_OK = 0
_NOT_CANONICAL = 1
_BAD_MERGE = 2
_CANNOT_SPLIT = 3
_EXACT_MERGE = 4


@njit(inline="always")
def _line_hash(lptr, ltgt, lval, line):
    """A 64-bit hash of the entries of a line. Equal lines get equal hashes."""
    h = np.uint64(0x9E3779B97F4A7C15) * np.uint64(lptr[line + 1] - lptr[line] + 1)
    for e in range(lptr[line], lptr[line + 1]):
        x = np.uint64(ltgt[e]) * np.uint64(0xBF58476D1CE4E5B9) ^ np.uint64(lval[e]) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        h = (h ^ x) * np.uint64(0xD6E8FEB86659FD93)
        h ^= h >> np.uint64(29)
    return h


@njit(inline="always")
def _same_line(lptr, ltgt, lval, a, b):
    """Whether lines a and b have the same entries."""
    if lptr[a + 1] - lptr[a] != lptr[b + 1] - lptr[b]:
        return False
    for k in range(lptr[a + 1] - lptr[a]):
        if ltgt[lptr[a] + k] != ltgt[lptr[b] + k] or lval[lptr[a] + k] != lval[lptr[b] + k]:
            return False
    return True


@_kernel
def _merged_edge_keys(prob, lptr, ltgt, lval, d, nd, rep, merged, hyper, bad):
    """
    Step 1 of the decoder: the distinct keys of the lines on one or two detectors, merged.

    The lines must be canonical: targets strictly increasing, coefficients in [1, q) for the
    dimension q (the argument d), the first one 1. Then a line is its own key. A line on no detector is left out, and a line on three
    detectors or more is a hyperedge: hyper[l] is set to 1 for it. The other lines are edges,
    and their keys are numbered in order of first appearance: key g has its first line in rep[g]
    and the probability merged[g], the probabilities of its lines merged in line order as
    `merge_subgroup_probabilities(prev, p)` merges them.

    The kernel returns only integers (see sdim.dem._expand_lines).

    Returns:
        tuple: (status, n_keys, n_hyper). status is _OK, _NOT_CANONICAL (the caller takes the
            Python walk), or _BAD_MERGE with bad[0] the line whose merge has a probability
            outside [0, 1], or _EXACT_MERGE with bad[0] the line whose merge
            `_merge_certified` cannot round with certainty (the Python walk merges it exactly).
    """
    n_lines = lptr.shape[0] - 1
    size = 1
    while size < 2 * n_lines:
        size *= 2
    table = np.full(size, -1, dtype=np.int64)
    mask = np.uint64(size - 1)
    n_keys = 0
    n_hyper = 0
    for line in range(n_lines):
        start = lptr[line]
        stop = lptr[line + 1]
        if stop == start or lval[start] != 1:
            return _NOT_CANONICAL, 0, 0
        n_det = 0
        for e in range(start, stop):
            if e > start and ltgt[e] <= ltgt[e - 1]:
                return _NOT_CANONICAL, 0, 0
            if lval[e] <= 0 or lval[e] >= d or ltgt[e] < 0:
                return _NOT_CANONICAL, 0, 0
            if ltgt[e] < nd:
                n_det += 1
        if n_det == 0:
            continue
        if n_det > 2:
            hyper[line] = 1
            n_hyper += 1
            continue
        slot = _line_hash(lptr, ltgt, lval, line) & mask
        while True:
            g = table[slot]
            if g < 0:
                table[slot] = n_keys
                rep[n_keys] = line
                merged[n_keys] = prob[line]
                n_keys += 1
                break
            if _same_line(lptr, ltgt, lval, rep[g], line):
                a = merged[g]
                p = prob[line]
                if not (0.0 <= a <= 1.0) or not (0.0 <= p <= 1.0):
                    bad[0] = line
                    return _BAD_MERGE, n_keys, n_hyper
                certified = _merge_certified(a, p)
                if certified != certified:
                    bad[0] = line
                    return _EXACT_MERGE, n_keys, n_hyper
                merged[g] = certified
                break
            slot = (slot + np.uint64(1)) & mask
    return _OK, n_keys, n_hyper


@_kernel
def _split_hyperedges(hyper, prob, lptr, ltgt, lval, d, nd, no, rep, merged, n_keys, raise_mode):
    """
    Step 2 of the decoder: each hyperedge written as a sum of multiples of edge keys, as
    `_decompose` does it, its probability merged into each of those keys.

    The hyperedges go in line order, and the search for each one is `_decompose` turned into a
    loop with an explicit stack: the lowest detector left must be cancelled by a key that touches
    it and no detector outside what is left, the keys of a detector are tried in order of first
    appearance, and the first complete split wins. A hyperedge with no split is dropped.

    Returns:
        tuple: (status, dropped). status is _OK, _BAD_MERGE (a merge with a probability outside
            [0, 1]), _EXACT_MERGE (a merge that `_merge_certified` cannot round with certainty)
            or, when raise_mode is set and a hyperedge has no split, _CANNOT_SPLIT. The
            caller then takes the Python walk, which raises its error or merges exactly.
    """
    # The keys of each detector, in key order (by_detector of the Python walk).
    count = np.zeros(nd + 1, dtype=np.int64)
    for g in range(n_keys):
        line = rep[g]
        for e in range(lptr[line], lptr[line + 1]):
            if ltgt[e] < nd:
                count[ltgt[e] + 1] += 1
    adj_ptr = np.cumsum(count)
    adj = np.empty(adj_ptr[nd], dtype=np.int64)
    fill = adj_ptr[:nd].copy()
    for g in range(n_keys):
        line = rep[g]
        for e in range(lptr[line], lptr[line + 1]):
            t = ltgt[e]
            if t < nd:
                adj[fill[t]] = g
                fill[t] += 1
    dropped = 0
    for h in range(hyper.shape[0]):
        if hyper[h] == 0:
            continue
        # Local coordinates: the hyperedge's detectors in increasing order, then every observable.
        start = lptr[h]
        m = 0
        for e in range(start, lptr[h + 1]):
            if ltgt[e] < nd:
                m += 1
        dets = np.empty(m, dtype=np.int64)
        width = m + no
        depth_max = m + 1
        vecs = np.zeros((depth_max + 1, width), dtype=np.int64)
        for e in range(start, lptr[h + 1]):
            t = ltgt[e]
            if t < nd:
                dets[e - start] = t
                vecs[0, e - start] = lval[e]
            else:
                vecs[0, m + t - nd] = lval[e]
        pos = np.full(depth_max + 1, -1, dtype=np.int64)
        lead = np.zeros(depth_max + 1, dtype=np.int64)
        chosen = np.zeros(depth_max + 1, dtype=np.int64)
        depth = 0
        found = False
        while depth >= 0:
            if pos[depth] < 0:
                # A new level: its lowest detector, or the end of the search.
                first = -1
                for u in range(m):
                    if vecs[depth, u] != 0:
                        first = u
                        break
                if first < 0:
                    zero = True
                    for u in range(m, width):
                        if vecs[depth, u] != 0:
                            zero = False
                            break
                    if zero:
                        found = True
                        break
                    depth -= 1          # an observable change that no edge can explain
                    continue
                lead[depth] = first
                pos[depth] = adj_ptr[dets[first]]
            first = lead[depth]
            stop = adj_ptr[dets[first] + 1]
            moved = False
            while pos[depth] < stop:
                g = adj[pos[depth]]
                pos[depth] += 1
                line = rep[g]
                # The key's detectors must all be left in this level's vector.
                inside = True
                coef_first = 0
                for e in range(lptr[line], lptr[line + 1]):
                    t = ltgt[e]
                    if t >= nd:
                        continue
                    u = -1
                    for w in range(m):
                        if dets[w] == t:
                            u = w
                            break
                    if u < 0 or vecs[depth, u] == 0:
                        inside = False
                        break
                    if u == first:
                        coef_first = lval[e]
                if not inside:
                    continue
                c = (vecs[depth, first] * _mod_inverse(coef_first, d)) % d
                for u in range(width):
                    vecs[depth + 1, u] = vecs[depth, u]
                for e in range(lptr[line], lptr[line + 1]):
                    t = ltgt[e]
                    if t < nd:
                        u = 0
                        while dets[u] != t:
                            u += 1
                    else:
                        u = m + t - nd
                    r = vecs[depth + 1, u] - (c * lval[e]) % d
                    if r < 0:
                        r += d
                    vecs[depth + 1, u] = r
                chosen[depth] = g
                pos[depth + 1] = -1
                depth += 1
                moved = True
                break
            if not moved:
                depth -= 1
        if not found:
            if raise_mode:
                return _CANNOT_SPLIT, dropped
            dropped += 1
            continue
        p = prob[h]
        for level in range(depth):
            g = chosen[level]
            a = merged[g]
            if not (0.0 <= a <= 1.0) or not (0.0 <= p <= 1.0):
                return _BAD_MERGE, dropped
            certified = _merge_certified(a, p)
            if certified != certified:
                return _EXACT_MERGE, dropped
            merged[g] = certified
    return _OK, dropped


@_kernel
def _pair_edges(order, pair_u, pair_v, rep, merged, lptr, ltgt, lval, d, nd, min_q,
                edge_u, edge_v, edge_cu, edge_cv, edge_obs, edge_weight):
    """
    Step 3 of the decoder: one matching edge per pair of detectors.

    order lists the keys sorted by (pair_u, pair_v) and then by key number, so the keys of one
    pair are consecutive and in order of first appearance. Each pair gives one edge, in that
    order: its coefficients come from the key with the largest probability (the first such key
    on ties, as Python's max), and its weight is log((1 - s) / s) with
    s = 1 - prod(1 - p * (q - 1) / q) over the keys of the pair in order, q being the dimension
    (the argument d), and s clipped to [min_q, 1/2] as the Python walk does.

    Returns:
        int: The number of edges written.
    """
    n = order.shape[0]
    k = 0
    i = 0
    while i < n:
        u = pair_u[order[i]]
        v = pair_v[order[i]]
        j = i
        best = order[i]
        keep = 1.0
        while j < n and pair_u[order[j]] == u and pair_v[order[j]] == v:
            g = order[j]
            p = merged[g]
            if p > merged[best]:
                best = g
            keep = keep * (1.0 - p * (d - 1) / d)
            j += 1
        s = 1.0 - keep
        if min_q > s:
            s = min_q
        if 0.5 < s:
            s = 0.5
        edge_weight[k] = math.log((1.0 - s) / s)
        edge_u[k] = u
        edge_v[k] = v
        line = rep[best]
        for e in range(lptr[line], lptr[line + 1]):
            t = ltgt[e]
            if t == u:
                edge_cu[k] = lval[e]
            elif t == v:
                edge_cv[k] = lval[e]
            elif t >= nd:
                edge_obs[k, t - nd] = lval[e]
        k += 1
        i = j
    return k


def _lines(dem, resolved: str):
    """
    (probability, lptr, ltgt, lval) of the lines of `edges.edge_model(dem, resolved)`, or None
    where that model must be built as objects.
    """
    from sdim.dem import _MAX_SAMPLE_DIMENSION, _generator_line_arrays, _is_prime

    mechanisms = dem.mechanisms
    if _has_tables(mechanisms):
        return None
    d = int(dem.dimension)
    if not _is_prime(d) or d > _MAX_SAMPLE_DIMENSION:
        return None
    if resolved == "generators":
        probabilities = list(map(operator.attrgetter("probability"), mechanisms))
        if not set(map(type, probabilities)) <= {float}:
            return None
        nd = int(dem.num_detectors)
        arrays = _generator_line_arrays(mechanisms, d, nd, nd + int(dem.num_observables))
        if arrays is None:
            return None
        line_mech, lptr, ltgt, lval, _ = arrays
        return np.array(probabilities, dtype=np.float64)[line_mech], lptr, ltgt, lval
    if resolved == "lines":
        lines = dem._line_arrays(approximate=True)
        if lines is None:
            return None
        # A target outside the model would be written outside the edge arrays: the Python walk
        # raises its IndexError for it instead.
        ltgt = lines[2]
        n_targets = int(dem.num_detectors) + int(dem.num_observables)
        if ltgt.shape[0] and (int(ltgt.min()) < 0 or int(ltgt.max()) >= n_targets):
            return None
        return lines
    return None


_HYPER_MODE = {"decompose": 0, "drop": 1, "raise": 2}
_FORM = {"lines": 0, "auto": 1, "generators": 2}     # matching_graph's `form`


def native_matching_edges(dem, edges: str, hyperedges: str, min_q: float, auto_max_lines: int,
                          max_weight: float | None = None):
    """
    `matching_edge_arrays(dem, "lines", hyperedges, min_q)` in one call to sdim._native
    (native/src/dem_edges.cpp), for a model whose `edges` setting resolves to "lines" and that has
    no table mechanism, so that the decoder needs neither `resolve_edges` nor `has_tables`. None
    where that call does not apply: no native module, a subclass of DetectorErrorModel, `edges`
    "generators", or anything the native code leaves to this module (see dem_edges.cpp), among
    them a model "auto" resolves to "generators" (a mechanism with more than `auto_max_lines`
    lines). The caller then takes the usual path.

    With a `max_weight`, returns (the edges, the decoder's check-matrix columns of them, the
    resolved setting) instead, the columns as `graph_columns` in dem_edges.cpp gives them (None
    where it refuses the edges), but for their array of ones, which may be longer. There `edges`
    may also resolve to "generators": the edges of `matching_edge_arrays(dem, "generators", ...)`.
    """
    global _SDIM
    if _SDIM is None:
        from sdim._backend import _native
        from sdim.dem import DetectorErrorModel, _line_probability

        _SDIM = (_native, DetectorErrorModel, _line_probability)
    _native, DetectorErrorModel, _line_probability = _SDIM

    if edges == "auto":
        max_lines = auto_max_lines
    elif edges == "lines":
        max_lines = 10 ** 6          # the cap of DetectorErrorModel._line_arrays
    elif edges != "generators" or max_weight is None:
        return None
    else:
        max_lines = 1
    native = _native()
    if native is None or type(dem) is not DetectorErrorModel or hyperedges not in _HYPER_MODE:
        return None
    d, nd, no = dem.dimension, dem.num_detectors, dem.num_observables
    if not (type(d) is int and type(nd) is int and type(no) is int):
        return None
    if not (2 <= d < 2 ** 31 and 0 <= nd < 2 ** 62 and 0 <= no < 2 ** 62):
        return None
    if max_weight is None:
        return native.matching_edges(dem.mechanisms, d, nd, no, max_lines, _line_probability,
                                     _HYPER_MODE[hyperedges], min_q)
    packed = getattr(native, "matching_graph", None)
    if packed is None:
        if edges == "generators":
            return None
        found = native.matching_edges(dem.mechanisms, d, nd, no, max_lines, _line_probability,
                                      _HYPER_MODE[hyperedges], min_q, max_weight)
        return None if found is None else (*found, "lines")
    found = packed(dem.mechanisms, d, nd, no, max_lines, _line_probability, _HYPER_MODE[hyperedges], min_q,
                   max_weight, _FORM[edges])
    if found is None:
        return None
    # The same arrays as matching_edges gives, as views of the three that matching_graph packs
    # them into (see dem_edges.cpp).
    ints, w, flags, dropped, info, generators = found
    resolved = "generators" if generators else "lines"
    m = w.shape[0]
    a = 4 * m + m * no
    edges = (ints[:m], ints[m:2 * m], ints[2 * m:3 * m], ints[3 * m:4 * m], ints[4 * m:a].reshape(m, no), w,
             dropped)
    if info is None:
        return edges, None, resolved
    batch, nodes, rows, ni, nf = info
    b = a + ni
    c = b + m + 1
    e = c + nf
    # `ones` is longer than either column array: CompiledMatchingDecoder cuts it to each.
    return edges, (batch, flags, ints[a:b], ints[b:c], nodes, ints[c:e], ints[e:], rows,
                   flags[max(ni, nf):].view(np.bool_)), resolved


# sdim's (_native, DetectorErrorModel, _line_probability), imported on the first call.
_SDIM = None


def matching_edge_arrays(dem, resolved: str, hyperedges: str, min_q: float):
    """
    The edges of `MatchingDecoder.compile_decoder_for_dem` for `dem`, or None (see the module
    docstring).

    Args:
        dem: The model to decode.
        resolved (str): "lines" or "generators", the resolved `edges` setting.
        hyperedges (str): The decoder's `hyperedges` setting.
        min_q (float): The lower clip of an edge's probability.

    Returns:
        tuple | None: (edge_u, edge_cu, edge_v, edge_cv, edge_obs, edge_weight, dropped), as the
            Python walk computes them, or None.
    """
    lines = _lines(dem, resolved)
    if lines is None:
        return None
    prob, lptr, ltgt, lval = lines
    d = int(dem.dimension)
    nd, no = int(dem.num_detectors), int(dem.num_observables)
    n_lines = lptr.shape[0] - 1
    rep = np.empty(n_lines, dtype=np.int64)
    merged = np.empty(n_lines, dtype=np.float64)
    hyper = np.zeros(n_lines, dtype=np.int8)
    bad = np.zeros(1, dtype=np.int64)
    status, n_keys, n_hyper = _merged_edge_keys(prob, lptr, ltgt, lval, d, nd, rep, merged, hyper, bad)
    if status != _OK:
        return None
    rep, merged = rep[:n_keys], merged[:n_keys]
    dropped = int(n_hyper)
    if n_hyper and hyperedges != "drop":
        status, dropped = _split_hyperedges(hyper, prob, lptr, ltgt, lval, d, nd, no, rep, merged, n_keys,
                                            hyperedges == "raise")
        if status != _OK:
            return None
    first = lptr[rep]
    pair_u = ltgt[first]
    second = np.minimum(first + 1, max(ltgt.shape[0] - 1, 0))
    pair_v = np.where((lptr[rep + 1] - first > 1) & (ltgt[second] < nd), ltgt[second], -1)
    order = np.lexsort((np.arange(n_keys), pair_v, pair_u))
    edge_u = np.empty(n_keys, dtype=np.int64)
    edge_v = np.empty(n_keys, dtype=np.int64)
    edge_cu = np.empty(n_keys, dtype=np.int64)
    edge_cv = np.zeros(n_keys, dtype=np.int64)
    edge_obs = np.zeros((n_keys, no), dtype=np.int64)
    edge_weight = np.empty(n_keys, dtype=np.float64)
    m = _pair_edges(order, pair_u, pair_v, rep, merged, lptr, ltgt, lval, d, nd, min_q,
                    edge_u, edge_v, edge_cu, edge_cv, edge_obs, edge_weight)
    return (edge_u[:m].copy(), edge_cu[:m].copy(), edge_v[:m].copy(), edge_cv[:m].copy(),
            edge_obs[:m].copy(), edge_weight[:m].copy(), int(dropped))
