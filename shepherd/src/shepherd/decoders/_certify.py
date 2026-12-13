"""
Certificates that let the default `pymatching` decoder read its predictions off PyMatching's
64-bit observable masks (the `fast` setting) without changing any of them.

At d = 2 the default decoder gives PyMatching more than 64 fault ids, so that `decode_batch`
XORs the observables of the shortest paths that `decode_to_edges_array` returns (see
`CompiledMatchingDecoder._decode_batch`). With only the observables as fault ids, PyMatching
finds the same matching and the same weight, and XORs instead the observable masks that it
carries along while matching: between two matched detection events they may follow another
path than the one the default reads. That path is slower to find than the matching, so the
default decoder first decodes a block with the masks and keeps the prediction of every shot
for which this module proves that both paths give the same observables. The other shots are
decoded again the default way.

The proof, for one shot. Call the graph without PyMatching's (virtual) boundary G. A path that
PyMatching takes between two detection events never passes through the boundary, so it lies
in G. When the observables of G's edges are a coboundary, that is when every node x of G has
a mask p(x) with mask(e) = p(x) ^ p(y) for every edge e = (x, y) of G (`_potentials`), every
path in G from x to y has the observables p(x) ^ p(y), and the two paths of a pair matched to
each other give the same observables. A path from x to the boundary ends with a boundary edge
e = (z, boundary) and has the observables p(x) ^ c(e), where c(e) = p(z) ^ mask(e) is the
class of e. The shortest such paths from x are m1(x) long, and the shortest ones that end with
a boundary edge of another class than theirs are m2(x) >= m1(x) long (`_boundary_classes`).
The default path is a shortest one, so when it and the mask path are both shorter than m2(x)
they end in the same class and give the same observables.

PyMatching's weight T of the matching (in its integers) is the sum, over the matched pairs,
of the lengths of the mask paths: each one is a tight edge between two regions and crosses
every region or blossom that separates its ends once, and the matching leaves every region
and blossom once. A length is at least the distance between the ends of the pair in G, or
m1(x) for a pair (x, boundary). Given shares s(x), one per detection event, with
s(x) + s(y) <= dist(x, y) and s(x) <= m1(x), the other pairs are at least sum(s) - s(x) long,
so the mask path of a pair (x, boundary) is at most slack + s(x) long, slack = T - sum(s). The
shot is certified when slack + s(x) < m2(x) for every detection event x, whatever PyMatching
matched it to.

The distances come from a ball around every node: its nearest `_BALL` nodes of G with their
exact distances, and the radius R(x) that every node outside it is at least away. Shares start
at half the nearest distance and grow by coordinate ascent, which keeps them feasible.
"""

from __future__ import annotations

import heapq

import numpy as np

from sdim._jit import _kernel

# The nodes, the detection event included, in each node's ball.
_BALL = 48

# The most detection events a certified shot has (the size of the distance matrix).
_MAX_EVENTS = 1024

# The lengths of the rows of `_heads` that `certify` reads first and next: m1, m2, a radius
# and the nearest nodes.
_HEAD = 8
_WIDE = 16

# Coordinate ascent passes over the shares.
_PASSES = 3

_INF = np.int64(1) << np.int64(50)

# The index of the lowest set bit of a 64-bit word w, _DEBRUIJN[(w & -w) * _DEBRUIJN_MUL >> 58].
_DEBRUIJN_MUL = np.uint64(0x03F79D71B4CB0A89)
_DEBRUIJN = np.zeros(64, dtype=np.int64)
for _i in range(64):
    _DEBRUIJN[((((1 << _i) * int(_DEBRUIJN_MUL)) & (2 ** 64 - 1)) >> 58)] = _i
del _i


def integer_weights(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """
    The edge weights as PyMatching's matcher holds them, and the factor that turns the weights
    decode_batch returns into sums of them.

    Returns:
        tuple: (int64 array 2 * round(w * c), 2 * c), where c is 1 when every weight is an
            integer and (2**24 - 1) / max |w| otherwise, and round takes halves away from zero
            (C's round). The factor 2 is PyMatching's too.
    """
    w = np.asarray(weight, dtype=np.float64)
    c = 1.0 if np.all(w == np.round(w)) else float(2 ** 24 - 1) / float(np.max(np.abs(w)))
    x = w * c
    a = np.abs(x)
    f = np.floor(a)
    r = np.where(a - f >= 0.5, f + 1.0, f)
    return (2 * np.copysign(r, x)).astype(np.int64), 2.0 * c


@_kernel
def _potentials(n, edge_u, edge_v, masks, adj_start, adj_other, adj_edge):
    """
    A mask p(x) for every node with masks[e] == p(u) ^ p(v) for every edge e = (u, v) of G (the
    edges with edge_v[e] >= 0), 0 at the first node reached in each component.

    Returns:
        tuple: (ok, p). ok is False when no such masks exist.
    """
    p = np.zeros(n, dtype=np.uint64)
    seen = np.zeros(n, dtype=np.bool_)
    stack = np.empty(n, dtype=np.int64)
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        top = 0
        stack[0] = root
        top = 1
        while top > 0:
            top -= 1
            x = stack[top]
            for a in range(adj_start[x], adj_start[x + 1]):
                y = adj_other[a]
                if y < 0:
                    continue
                q = p[x] ^ masks[adj_edge[a]]
                if seen[y]:
                    if p[y] != q:
                        return False, p
                else:
                    seen[y] = True
                    p[y] = q
                    stack[top] = y
                    top += 1
    return True, p


@_kernel
def _boundary_classes(n, edge_u, edge_v, wint, cls, adj_start, adj_other, adj_edge):
    """
    For every node x, m1(x), the length of a shortest path in G followed by a boundary edge,
    and m2(x), that of a shortest such path that ends with a boundary edge of another class
    (cls[e], edges with edge_v[e] < 0) than the shortest ones. A Dijkstra search from the
    boundary edges that settles each node at most twice, once per class.

    Returns:
        tuple: (m1, m2, c1), int64: _INF where there is no such path, and the class of the
            shortest ones (-1 where there are none).
    """
    m1 = np.full(n, _INF, dtype=np.int64)
    m2 = np.full(n, _INF, dtype=np.int64)
    c1 = np.full(n, -1, dtype=np.int64)
    count = np.zeros(n, dtype=np.int64)
    heap = [(np.int64(0), np.int64(0), np.int64(0))]
    heap.pop()
    for e in range(edge_u.shape[0]):
        if edge_v[e] < 0:
            heapq.heappush(heap, (np.int64(wint[e]), np.int64(edge_u[e]), np.int64(cls[e])))
    while len(heap) > 0:
        dist, x, c = heapq.heappop(heap)
        if count[x] >= 2 or (count[x] == 1 and c1[x] == c):
            continue
        if count[x] == 0:
            m1[x] = dist
            c1[x] = c
        else:
            m2[x] = dist
        count[x] += 1
        for a in range(adj_start[x], adj_start[x + 1]):
            y = adj_other[a]
            if y < 0 or count[y] >= 2 or (count[y] == 1 and c1[y] == c):
                continue
            heapq.heappush(heap, (dist + wint[adj_edge[a]], y, c))
    return m1, m2, c1


@_kernel
def _balls(n, wint, adj_start, adj_other, adj_edge, size):
    """
    For every node x, its `size` nearest nodes in G (x included) with their exact distances,
    as ball_node[ball_ptr[x]:ball_ptr[x + 1]] and ball_dist, and radius[x]: every node of G
    that is not in the ball is at least radius[x] away (_INF when the ball holds x's component).
    """
    ptr = np.zeros(n + 1, dtype=np.int64)
    node = np.empty(n * size, dtype=np.int64)
    dists = np.empty(n * size, dtype=np.int64)
    radius = np.full(n, _INF, dtype=np.int64)
    best = np.full(n, _INF, dtype=np.int64)
    stamp = np.full(n, -1, dtype=np.int64)
    done = np.full(n, -1, dtype=np.int64)
    heap = [(np.int64(0), np.int64(0))]
    k = 0
    for s in range(n):
        heap.clear()
        heapq.heappush(heap, (np.int64(0), np.int64(s)))
        stamp[s] = s
        best[s] = 0
        taken = 0
        while len(heap) > 0:
            dist, x = heapq.heappop(heap)
            if done[x] == s or dist > best[x]:
                continue
            if taken == size:
                radius[s] = dist
                break
            done[x] = s
            node[k] = x
            dists[k] = dist
            k += 1
            taken += 1
            for a in range(adj_start[x], adj_start[x + 1]):
                y = adj_other[a]
                if y < 0 or done[y] == s:
                    continue
                nd = dist + wint[adj_edge[a]]
                if stamp[y] != s or nd < best[y]:
                    stamp[y] = s
                    best[y] = nd
                    heapq.heappush(heap, (nd, y))
        ptr[s + 1] = k
    return ptr, node[:k].copy(), dists[:k].copy(), radius


@_kernel
def _heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, width):
    """
    What `certify` reads about each node x, in one row of `width` int64: m1(x), m2(x), a
    radius r(x), and the nearest other nodes of x's ball, up to width - 3 of them by distance,
    each as (distance << shift) | node, then -1. Every node not listed is at least r(x) away.
    """
    n = m1.shape[0]
    head = np.full((n, width), -1, dtype=np.int64)
    for x in range(n):
        head[x, 0] = m1[x]
        head[x, 1] = m2[x]
        r = radius[x]
        q = 3
        for e in range(ball_ptr[x] + 1, ball_ptr[x + 1]):
            if q == width:
                r = ball_dist[e]
                break
            head[x, q] = (ball_dist[e] << shift) | ball_node[e]
            q += 1
        head[x, 2] = r
    return head


@_kernel
def _proved(total, k, ev, share, head):
    """Whether the shares prove the shot: slack + s(i) < m2(i) for every event i."""
    slack = total
    for i in range(k):
        if share[i] >= _INF // 4:
            return False
        slack -= share[i]
    if slack < 0:
        return False
    for i in range(k):
        if slack + share[i] >= head[ev[i], 1]:
            return False
    return True


@_kernel
def _ascend(full, k, ev, pos, share, head, shift, ball_ptr, ball_node, ball_dist, radius,
            pa, pb, pd, nb, nd, start, fill):
    """
    Raises the shares of the k events ev (pos[ev[i]] == i) by coordinate ascent, keeping
    s(i) <= m1(i) and s(i) + s(j) <= a lower bound on dist(i, j): the exact distance when one
    of the two is among the other's listed nodes, else the larger of their radii. The listed
    nodes and radii are those of the head rows, or with `full` those of the balls. The shares
    must satisfy the same bounds on entry.
    """
    # The pairs of events one of which lists the other, both ways round.
    npair = 0
    mask = (np.int64(1) << shift) - 1
    for i in range(k):
        x = ev[i]
        if full:
            lo = ball_ptr[x] + 1
            hi = ball_ptr[x + 1]
        else:
            lo = 3
            hi = head.shape[1]
        for e in range(lo, hi):
            if full:
                y = ball_node[e]
                dd = ball_dist[e]
            else:
                packed = head[x, e]
                if packed < 0:
                    break
                y = packed & mask
                dd = packed >> shift
            j = pos[y]
            if j >= 0:
                pa[npair] = i
                pb[npair] = j
                pd[npair] = dd
                pa[npair + 1] = j
                pb[npair + 1] = i
                pd[npair + 1] = dd
                npair += 2
    for i in range(k + 1):
        start[i] = 0
    for q in range(npair):
        start[pa[q] + 1] += 1
    for i in range(k):
        start[i + 1] += start[i]
        fill[i] = start[i]
    for q in range(npair):
        f = fill[pa[q]]
        nb[f] = pb[q]
        nd[f] = pd[q]
        fill[pa[q]] = f + 1
    # Every other event j is at least radius(i) away from i unless a pair says otherwise, so
    # s(i) <= radius(i) - s(j) keeps s(i) + s(j) <= dist(i, j). The shares only grow, and
    # top1 (at event arg1) and top2 are the two largest.
    top1 = -_INF
    top2 = -_INF
    arg1 = -1
    for i in range(k):
        if share[i] > top1:
            top2 = top1
            top1 = share[i]
            arg1 = i
        elif share[i] > top2:
            top2 = share[i]
    for _ in range(_PASSES):
        changed = False
        for i in range(k):
            x = ev[i]
            other = top2 if arg1 == i else top1
            r = radius[x] if full else head[x, 2]
            v = min(head[x, 0], r - other)
            for f in range(start[i], start[i + 1]):
                if nd[f] - share[nb[f]] < v:
                    v = nd[f] - share[nb[f]]
            if v > share[i]:
                share[i] = v
                changed = True
                if v > top1:
                    if arg1 != i:
                        top2 = top1
                    top1 = v
                    arg1 = i
                elif v > top2 and arg1 != i:
                    top2 = v
        if not changed:
            break


@_kernel
def certify(words, n, weights, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius):
    """
    Whether each shot of a block is certified (see the module docstring).

    The shares start at s(i) = min(m1(i), half the distance from i to its nearest other
    event), read off i's head row. When they do not prove the shot, coordinate ascent raises
    them with the distances of the head rows, and then with those of the balls.

    Args:
        words: (shots, w) uint64 view of the uint8 syndromes PyMatching decoded, padded with
            zeros to 8 * w >= n bytes per shot.
        n: The number of nodes.
        weights: (shots,) float64 weights decode_batch returned for them.
        scale: 2 * c of `integer_weights`, so that weights * scale are PyMatching's integers.
        head, shift: From `_heads`.
        ball_ptr, ball_node, ball_dist, radius: From `_balls`.

    Returns:
        (shots,) bool array.
    """
    shots = words.shape[0]
    ok = np.zeros(shots, dtype=np.bool_)
    pos = np.full(n, -1, dtype=np.int16)
    ev = np.empty(_MAX_EVENTS, dtype=np.int64)
    share = np.empty(_MAX_EVENTS, dtype=np.int64)
    most = _MAX_EVENTS * 2 * _BALL
    pa = np.empty(most, dtype=np.int64)
    pb = np.empty(most, dtype=np.int64)
    pd = np.empty(most, dtype=np.int64)
    nb = np.empty(most, dtype=np.int64)
    nd = np.empty(most, dtype=np.int64)
    start = np.empty(_MAX_EVENTS + 1, dtype=np.int64)
    fill = np.empty(_MAX_EVENTS, dtype=np.int64)
    mask = (np.int64(1) << shift) - 1
    for s in range(shots):
        k = 0
        for wi in range(words.shape[1]):
            word = words[s, wi]
            while word != 0:
                low = word & (~word + np.uint64(1))
                word ^= low
                if k < _MAX_EVENTS:
                    ev[k] = 8 * wi + (_DEBRUIJN[(low * _DEBRUIJN_MUL) >> np.uint64(58)] >> 3)
                k += 1
        if k == 0:
            ok[s] = True
            continue
        if k > _MAX_EVENTS:
            continue
        for i in range(k):
            pos[ev[i]] = i
        ambiguous = False
        for i in range(k):
            x = ev[i]
            if head[x, 1] < _INF:
                ambiguous = True
            cap = head[x, 0]
            v = head[x, 2] // 2
            for q in range(3, _HEAD):
                e = head[x, q]
                if e < 0:
                    break
                dd = e >> shift
                if dd >= 2 * cap:
                    break
                if pos[e & mask] >= 0:
                    v = dd // 2
                    break
            share[i] = min(v, cap)
        good = not ambiguous
        if not good:
            wt = weights[s] * scale
            total = np.int64(np.round(wt))
            if abs(wt - total) <= 0.25:
                good = _proved(total, k, ev, share, head)
                if not good:
                    _ascend(False, k, ev, pos, share, wide, shift, ball_ptr, ball_node, ball_dist,
                            radius, pa, pb, pd, nb, nd, start, fill)
                    good = _proved(total, k, ev, share, head)
                if not good:
                    _ascend(True, k, ev, pos, share, head, shift, ball_ptr, ball_node, ball_dist,
                            radius, pa, pb, pd, nb, nd, start, fill)
                    good = _proved(total, k, ev, share, head)
        ok[s] = good
        for i in range(k):
            pos[ev[i]] = -1
    return ok


@_kernel
def presolve(words, head, ball_ptr, ball_node, ball_dist, radius, p, to_boundary, out, rest):
    """
    Predicts the shots with at most two detection events whose default prediction does not
    depend on how PyMatching breaks ties, and moves the others to the first rows of `words`.

    PyMatching's matching has the least weight in its integers, and the default decoder XORs
    the observables of shortest paths between the matched events (see the module docstring).
    A shot without events predicts 0. One event x, in a component with a boundary, is matched
    to the boundary, and with m1(x) < m2(x) every shortest path there has the observables
    to_boundary[x]. Two events x and y, both with a boundary, are matched to each other when
    dist(x, y) < m1(x) + m1(y), which predicts p(x) ^ p(y) whatever the path, and each to the
    boundary when dist(x, y) > m1(x) + m1(y), which predicts to_boundary[x] ^ to_boundary[y]
    when m1 < m2 at both. dist(x, y) is read off x's ball, or bounded below by its radius.
    Any other shot is left to PyMatching: one it refuses (an event without a boundary in its
    component) is among those.

    Args:
        words: (shots, w) uint64 view of the padded uint8 syndromes, as for `certify`. The rows
            of the shots left to PyMatching are moved up, in order, over the others.
        head, ball_ptr, ball_node, ball_dist, radius, p, to_boundary: From `tables`.
        out: (shots, num_observables) int64 array of zeros; the rows of predicted shots are set.
        rest: (shots,) int64 array; its first entries are set to the shots left to PyMatching.

    Returns:
        int: The number of shots left to PyMatching.
    """
    shots = words.shape[0]
    no = out.shape[1]
    left = 0
    for s in range(shots):
        k = 0
        x = -1
        y = -1
        for wi in range(words.shape[1]):
            word = words[s, wi]
            while word != 0 and k <= 2:
                low = word & (~word + np.uint64(1))
                word ^= low
                e = 8 * wi + (_DEBRUIJN[(low * _DEBRUIJN_MUL) >> np.uint64(58)] >> 3)
                if k == 0:
                    x = e
                else:
                    y = e
                k += 1
            if k > 2:
                break
        solved = False
        mask = np.uint64(0)
        if k == 0:
            solved = True
        elif k == 1:
            if head[x, 0] < head[x, 1]:
                solved = True
                mask = to_boundary[x]
        elif k == 2 and head[x, 0] < _INF and head[y, 0] < _INF:
            both = head[x, 0] + head[y, 0]
            dist = -1
            for e in range(ball_ptr[x], ball_ptr[x + 1]):
                if ball_node[e] == y:
                    dist = ball_dist[e]
                    break
            if dist >= 0 and dist < both:
                solved = True
                mask = p[x] ^ p[y]
            elif (dist > both or (dist < 0 and radius[x] > both)) and head[x, 0] < head[x, 1] \
                    and head[y, 0] < head[y, 1]:
                solved = True
                mask = to_boundary[x] ^ to_boundary[y]
        if solved:
            for o in range(no):
                out[s, o] = np.int64((mask >> np.uint64(o)) & np.uint64(1))
        else:
            if left != s:
                for wi in range(words.shape[1]):
                    words[left, wi] = words[s, wi]
            rest[left] = s
            left += 1
    return left


def tables(num_nodes, edge_u, edge_v, edge_weight, edge_obs, num_observables, adj_start, adj_other, adj_edge):
    """
    What `certify` reads for a decoder's graph, or None when the observables of G are not a
    coboundary (or there are more than 64 of them), and no shot can be certified this way.

    Args:
        num_nodes: PyMatching's number of detectors; every edge end is below it.
        edge_u, edge_v, edge_weight: The edges (edge_v < 0 for the boundary).
        edge_obs: (edges, num_observables) observables of each edge mod 2.
        adj_start, adj_other, adj_edge: Every node's edges, as `CompiledMatchingDecoder` keeps them.

    Returns:
        tuple: (n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, p,
            to_boundary): the arguments of `certify` after `words` and `weights`, and those of
            `presolve` (p, the masks of `_potentials`, and to_boundary, the observables of a
            shortest path from each node to the boundary).
    """
    if num_observables > 64:
        return None
    m = len(edge_u)
    obs = np.asarray(edge_obs, dtype=np.int64).reshape(m, num_observables) % 2
    masks = (obs.astype(np.uint64) << np.arange(num_observables, dtype=np.uint64)).sum(
        axis=1, dtype=np.uint64) if num_observables else np.zeros(m, dtype=np.uint64)
    masks = np.ascontiguousarray(masks, dtype=np.uint64)
    n = int(num_nodes)
    edge_u = np.ascontiguousarray(edge_u, dtype=np.int64)
    edge_v = np.ascontiguousarray(edge_v, dtype=np.int64)
    ok, p = _potentials(n, edge_u, edge_v, masks, adj_start, adj_other, adj_edge)
    if not ok:
        return None
    wint, scale = integer_weights(edge_weight)
    boundary = edge_v < 0
    cls = np.zeros(m, dtype=np.int64)
    sigma = np.zeros(1, dtype=np.uint64)
    if boundary.any():
        sigma, inverse = np.unique(p[edge_u[boundary]] ^ masks[boundary], return_inverse=True)
        cls[boundary] = inverse.reshape(-1)
    m1, m2, c1 = _boundary_classes(n, edge_u, edge_v, wint, cls, adj_start, adj_other, adj_edge)
    # The observables of a shortest path from each node to the boundary (0 where there is none).
    to_boundary = np.where(c1 >= 0, p ^ sigma[np.maximum(c1, 0)], np.uint64(0)).astype(np.uint64)
    ball_ptr, ball_node, ball_dist, radius = _balls(n, wint, adj_start, adj_other, adj_edge, _BALL)
    shift = max(1, int(n).bit_length())
    head = _heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, _HEAD)
    wide = _heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, _WIDE)
    return n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, p, to_boundary
