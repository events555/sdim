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

When the observables are not a coboundary of G (as with dep1 or biased noise on the surface
codes), and every weight is >= 0, the label of a path is the XOR of its edges' observables.
m1(x) and m2(x) are then the lengths of the shortest paths from x through a boundary edge and
of the shortest ones with another label than theirs (`_boundary_labels`), and the argument
above holds with labels for classes. The two paths of a pair (x, y) are each at most
slack + s(x) + s(y) long, as above, and both shortest, so together they make a closed walk of
length at most 2 (slack + s(x) + s(y)) whose label is the XOR of theirs. A closed walk with a
nonzero label holds a cycle with a nonzero label that is no longer, so the two give the same
observables when 2 (slack + s(x) + s(y)) is below the length of every such cycle of G
(`_odd_cycle`). `presolve` then predicts only the shots it matches wholly to the boundary.

Most shots need no shares (`certify`'s first pass). The mask paths together are T long and
each is at least the distance between its ends (m1(x) for a pair (x, boundary)), whose sum
over the pairs is at least T, the weight of a minimum matching: so every mask path is a
shortest one, and so is every default path (all in PyMatching's integer weights). When no detection event x of the shot has
m1(x) = m2(x) (a `tie`), every pair (x, boundary) is matched along paths of length m1(x) < m2(x)
and so of one class or label. Every pair of detection events gives the same observables both
ways when the observables are a coboundary, and otherwise when 2T is below the shortest cycle
with a nonzero label, since each of its two paths is at most T long. Such a shot is certified
at once; the others go through the shares above.

The distances come from a ball around every node: its nearest `_BALL` nodes of G with their
exact distances, and the radius R(x) that every node outside it is at least away. Shares start
at half the nearest distance and grow by coordinate ascent, which keeps them feasible.
"""

from __future__ import annotations

import heapq

import numpy as np

from numba import njit, types
from numba.extending import intrinsic, overload

from sdim._jit import _kernel

# The nodes, the detection event included, in each node's ball.
_BALL = 48

# The most detection events a certified shot has (the size of the distance matrix).
_MAX_EVENTS = 1024

# The length, in median edges, past which `tables` stops looking for a cycle of nonzero label.
_CYCLE_EDGES = 16
# The lengths of the rows of `_heads` that `certify` reads first and next: m1, m2, a radius
# and the nearest nodes.
_HEAD = 8
_WIDE = 16

# The most detection events a shot that `presolve` predicts has.
_MAX_PRESOLVED = 256

# `presolve` counts its tries by number of events in buckets of this many, tries a bucket while
# at least one try in `_WORTH` succeeds (or it has had fewer than `_PROBE` tries), else one shot
# in `_PROBE`, and halves a bucket's counts at `_FORGET` tries.
_BUCKET = 8
_WORTH = 5
_PROBE = 32
_FORGET = 4096

# Coordinate ascent passes over the shares.
_PASSES = 3

_INF = np.int64(1) << np.int64(50)

# A word of eight bytes, each 0 or 1, times this has those bytes as the bits of its top byte
# (byte i as bit i): every other product of a set bit lands on its own bit below 56, so none carries.
_PACK_MUL = np.uint64(0x0102040810204080)


def _ctz64(x):
    """The index of the lowest set bit of the nonzero uint64 x."""
    x = int(x)
    return (x & -x).bit_length() - 1


@intrinsic
def _cttz(typingctx, x):
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        # True: a zero input is poison, and x is never 0.
        return builder.zext(builder.cttz(args[0], context.get_constant(types.boolean, True)),
                            context.get_value_type(types.int64))

    return sig, codegen


@overload(_ctz64)
def _ctz64_jit(x):
    def impl(x):
        return _cttz(x)
    return impl


@_kernel(inline="always")
def _popcount(v):
    """The number of set bits of a uint64."""
    v = v - ((v >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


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
def _boundary_labels(n, edge_u, edge_v, wint, masks, adj_start, adj_other, adj_edge):
    """
    `_boundary_classes` for observables that are not a coboundary of G: the class of a path in
    G followed by a boundary edge is the XOR of the observables of its edges, its label.

    Returns:
        tuple: (m1, m2, l1): int64 m1(x) and m2(x), the lengths of a shortest such path from x
            and of a shortest one with another label (_INF where there is none), and the uint64
            label of the shortest ones (0 where there are none).
    """
    m1 = np.full(n, _INF, dtype=np.int64)
    m2 = np.full(n, _INF, dtype=np.int64)
    l1 = np.zeros(n, dtype=np.uint64)
    count = np.zeros(n, dtype=np.int64)
    heap = [(np.int64(0), np.int64(0), np.uint64(0))]
    heap.pop()
    for e in range(edge_u.shape[0]):
        if edge_v[e] < 0:
            heapq.heappush(heap, (np.int64(wint[e]), np.int64(edge_u[e]), masks[e]))
    while len(heap) > 0:
        dist, x, c = heapq.heappop(heap)
        if count[x] >= 2 or (count[x] == 1 and l1[x] == c):
            continue
        if count[x] == 0:
            m1[x] = dist
            l1[x] = c
        else:
            m2[x] = dist
        count[x] += 1
        for a in range(adj_start[x], adj_start[x + 1]):
            y = adj_other[a]
            if y < 0:
                continue
            c2 = c ^ masks[adj_edge[a]]
            if count[y] >= 2 or (count[y] == 1 and l1[y] == c2):
                continue
            heapq.heappush(heap, (dist + wint[adj_edge[a]], y, c2))
    return m1, m2, l1


@_kernel
def _odd_cycle(n, wint, masks, adj_start, adj_other, adj_edge, cap):
    """
    A lower bound on the length of every cycle of G whose edges' observables XOR to a nonzero
    mask: the least such length when it is below `cap`, else `cap`. The weights must be >= 0.

    From each node r, a Dijkstra search settles each node at most twice, with two different
    labels (the XOR of the observables along the path from r), up to half the bound found so
    far. A cycle C of length W through r has an edge (a, b) whose two arcs back to r are at
    most W / 2 long; the two shortest labels at a and at b, both within those arcs, make with
    (a, b) a closed walk of length <= W and nonzero label, which holds such a cycle.

    Only some nodes need to be roots: with potentials from a spanning forest, every cycle of
    nonzero label holds an edge whose label differs from its ends' potentials, and the roots
    cover all such edges.
    """
    best = cap
    phi = np.zeros(n, dtype=np.uint64)
    seen = np.zeros(n, dtype=np.bool_)
    root = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        order[0] = s
        head_, tail = 0, 1
        while head_ < tail:
            x = order[head_]
            head_ += 1
            for a in range(adj_start[x], adj_start[x + 1]):
                y = adj_other[a]
                if y >= 0 and not seen[y]:
                    seen[y] = True
                    phi[y] = phi[x] ^ masks[adj_edge[a]]
                    order[tail] = y
                    tail += 1
    for x in range(n):
        for a in range(adj_start[x], adj_start[x + 1]):
            y = adj_other[a]
            if y >= 0 and phi[x] ^ phi[y] != masks[adj_edge[a]] and not root[x] and not root[y]:
                root[x] = True
    count = np.zeros(n, dtype=np.int64)
    d1 = np.zeros(n, dtype=np.int64)
    d2 = np.zeros(n, dtype=np.int64)
    l1 = np.zeros(n, dtype=np.uint64)
    l2 = np.zeros(n, dtype=np.uint64)
    touched = np.empty(n, dtype=np.int64)
    heap = [(np.int64(0), np.int64(0), np.uint64(0))]
    for r in range(n):
        if not root[r]:
            continue
        nt = 0
        heap.clear()
        heap.append((np.int64(0), np.int64(r), np.uint64(0)))
        while len(heap) > 0:
            dist, x, c = heapq.heappop(heap)
            if 2 * dist >= best:
                break
            if count[x] >= 2 or (count[x] == 1 and l1[x] == c):
                continue
            if count[x] == 0:
                d1[x] = dist
                l1[x] = c
                touched[nt] = x
                nt += 1
            else:
                d2[x] = dist
                l2[x] = c
                best = min(best, d1[x] + dist)
            count[x] += 1
            for a in range(adj_start[x], adj_start[x + 1]):
                y = adj_other[a]
                if y < 0:
                    continue
                w = wint[adj_edge[a]]
                c2 = c ^ masks[adj_edge[a]]
                # Closed walks through r with the settled paths to y.
                if count[y] >= 1 and c2 != l1[y]:
                    best = min(best, dist + w + d1[y])
                if count[y] >= 2 and c2 != l2[y]:
                    best = min(best, dist + w + d2[y])
                if count[y] >= 2 or (count[y] == 1 and l1[y] == c2):
                    continue
                heapq.heappush(heap, (dist + w, y, c2))
        for i in range(nt):
            count[touched[i]] = 0
    return best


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
def _proved(total, k, ev, share, head, cycle):
    """
    Whether the shares prove the shot: slack + s(i) < m2(i) for every event i, and when the
    observables are not a coboundary (cycle < _INF), 2 (slack + s(i) + s(j)) < cycle for every
    two events i, j.
    """
    slack = total
    top1 = np.int64(0)
    top2 = np.int64(0)
    for i in range(k):
        if share[i] >= _INF // 4:
            return False
        slack -= share[i]
        if share[i] > top1:
            top2 = top1
            top1 = share[i]
        elif share[i] > top2:
            top2 = share[i]
    if slack < 0:
        return False
    for i in range(k):
        if slack + share[i] >= head[ev[i], 1]:
            return False
    if k >= 2 and cycle < _INF and 2 * (slack + top1 + top2) >= cycle:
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
def certify(words, n, weights, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle,
            ties):
    """
    Whether each shot of a block is certified (see the module docstring).

    A shot with no event in `ties` (m1(x) = m2(x)) is certified at once when the observables
    are a coboundary, and when its weight T has 2 T below `cycle` otherwise.

    The shares start at s(i) = min(m1(i), half the distance from i to its nearest other
    event), read off i's head row. When they do not prove the shot, coordinate ascent raises
    them with the distances of the head rows, and then with those of the balls.

    Args:
        words: (shots, w) uint64 view of the bit-packed syndromes PyMatching decoded (node x
            is bit x % 8 of byte x // 8), padded with zero bits to 64 * w >= n.
        n: The number of nodes.
        weights: (shots,) float64 weights decode_batch returned for them.
        scale: 2 * c of `integer_weights`, so that weights * scale are PyMatching's integers.
        head, shift: From `_heads`.
        ball_ptr, ball_node, ball_dist, radius: From `_balls`.
        cycle: From `tables`.
        ties: (w,) uint64 bit-packed nodes x with m1(x) = m2(x) < _INF (`tie_words`).

    Returns:
        (shots,) bool array.
    """
    shots = words.shape[0]
    ok = np.zeros(shots, dtype=np.bool_)
    for s in range(shots):
        row = words[s]
        t = np.uint64(0)
        for wi in range(words.shape[1]):
            t |= row[wi] & ties[wi]
        if t == 0:
            if cycle >= _INF:
                ok[s] = True
            else:
                wt = weights[s] * scale
                total = np.int64(np.round(wt))
                ok[s] = abs(wt - total) <= 0.25 and 2 * total < cycle
    hard = np.flatnonzero(~ok)
    if hard.size == 0:
        return ok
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
    for s in hard:
        row = words[s]
        k = 0
        for wi in range(words.shape[1]):
            word = row[wi]
            while word != 0:
                if k < _MAX_EVENTS:
                    ev[k] = 64 * wi + _ctz64(word)
                word &= word - np.uint64(1)
                k += 1
        if k == 0:
            ok[s] = True
            continue
        if k > _MAX_EVENTS:
            continue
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
                if _has_bit(row, e & mask):
                    v = dd // 2
                    break
            share[i] = min(v, cap)
        good = not ambiguous and cycle >= _INF
        if not good:
            wt = weights[s] * scale
            total = np.int64(np.round(wt))
            if abs(wt - total) <= 0.25:
                good = _proved(total, k, ev, share, head, cycle)
                if not good:
                    for i in range(k):
                        pos[ev[i]] = i
                    _ascend(False, k, ev, pos, share, wide, shift, ball_ptr, ball_node, ball_dist,
                            radius, pa, pb, pd, nb, nd, start, fill)
                    good = _proved(total, k, ev, share, head, cycle)
                    if not good:
                        _ascend(True, k, ev, pos, share, head, shift, ball_ptr, ball_node, ball_dist,
                                radius, pa, pb, pd, nb, nd, start, fill)
                        good = _proved(total, k, ev, share, head, cycle)
                    for i in range(k):
                        pos[ev[i]] = -1
        ok[s] = good
    return ok


@njit(inline="always")
def _has_bit(row, x):
    """Whether node x is set in a bit-packed row of uint64 words."""
    return (row[x >> 6] >> np.uint64(x & 63)) & np.uint64(1) != 0


@_kernel
def presolve(src, keep, packed, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p,
             to_boundary, out, rest, stats):
    """
    Predicts the shots whose matching of least weight is unique and easy to prove so, and writes
    the bit-packed syndromes of the others to the first rows of `packed`.

    PyMatching's matching has the least weight in its integers, and the default decoder XORs
    the observables of shortest paths between the matched events (see the module docstring).
    For a shot of at most `_MAX_PRESOLVED` events this proposes a matching M: two events that
    are each other's nearest event, at a distance below m1(x) + m1(y), are a pair, and every
    other event goes to the boundary. It then sets a share y(x) for each event, in halves of
    PyMatching's integers: 2 m1(x) for an event matched to the boundary, and for a pair two
    shares below 2 m1 that add up to twice its distance. M has the weight sum(y) / 2, and every
    matching weighs at least that whenever y(x) + y(z) <= 2 dist(x, z) and y(x) <= 2 m1(x)
    (it is a dual solution). When moreover every pair of events that M does not match together
    has y(x) + y(z) < 2 dist(x, z) (read off x's rows of `head` and `wide`, then its ball, which list nodes
    by distance, up to the distance where no share is large enough, or bounded below by their
    radii), M is the only
    matching of least weight: any other one would have to use only the pairs and boundary edges
    where these bounds are equalities, which are those of M. Its
    prediction is then p(x) ^ p(y) for every pair, whatever the path, and to_boundary[x] for
    every event matched to the boundary when m1(x) < m2(x), and so the default prediction.
    Any other shot is left to PyMatching: one it refuses (an event without a boundary in its
    component) is among those.

    Trying costs time, and fewer shots succeed the more events they have, so `stats` counts the
    tries and successes by number of events (in buckets of `_BUCKET`), and a shot of more than
    two events is left to PyMatching untried while its bucket succeeds less than once in
    `_WORTH` tries (after `_PROBE` tries), except every `_PROBE`th such shot. Which shots are
    tried changes only the time: every shot predicted here has the default prediction.

    Args:
        src: (shots, >= w) uint64 view of a C-contiguous array of 1-byte values, one per
            detector: bit 0 of each byte is read, so x & 1 = x mod 2 at d = 2.
        keep: (w,) uint64, the byte 1 at the matchable nodes and 0 elsewhere.
        packed: (shots, >= ceil(w / 8)) uint64 array. The first ceil(w / 8) words of its first
            rows are set to the syndromes (src & keep) of the shots left to PyMatching, in
            order, bit-packed as `decode_batch(bit_packed_shots=True)` and `certify` read them:
            node x is bit x % 8 of byte x // 8, and the bits from n on are 0.
        head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary: From
            `tables`. With cycle < _INF (observables that are not a coboundary), p is 0 and
            only shots that M matches wholly to the boundary are predicted.
        out: (shots, num_observables) int64 array of zeros; the rows of predicted shots are set.
        rest: (shots,) int64 array; its first entries are set to the shots left to PyMatching.
        stats: (_MAX_PRESOLVED // _BUCKET + 1, 3) int64 array, zeros at first and kept from
            call to call: the tries, successes and untried shots of each bucket.

    Returns:
        int: The number of shots left to PyMatching.
    """
    shots = src.shape[0]
    no = out.shape[1]
    n = wide.shape[0]
    width = wide.shape[1]
    low_bits = (np.int64(1) << shift) - 1
    cap = _MAX_PRESOLVED
    slot = np.full(n, -1, dtype=np.int64)
    ev = np.empty(cap, dtype=np.int64)
    near = np.empty(cap, dtype=np.int64)
    gap = np.empty(cap, dtype=np.int64)
    share = np.empty(cap, dtype=np.int64)
    left = 0
    nwords = keep.shape[0]
    pw = (nwords + 7) // 8
    for s in range(shots):
        row = packed[left]
        k = 0
        for j in range(pw):
            acc = np.uint64(0)
            for b in range(min(8, nwords - 8 * j)):
                word = src[s, 8 * j + b] & keep[8 * j + b]
                acc |= ((word * _PACK_MUL) >> np.uint64(56)) << np.uint64(8 * b)
            row[j] = acc
            k += _popcount(acc)
        solved = k <= cap
        if not solved:
            k = cap + 1
        bucket = k // _BUCKET
        if solved and k > 2:
            tries = stats[bucket, 0]
            if tries >= _PROBE and stats[bucket, 1] * _WORTH < tries:
                stats[bucket, 2] += 1
                if stats[bucket, 2] % _PROBE != 0:
                    solved = False
            if solved:
                if tries >= _FORGET:
                    stats[bucket, 0] >>= 1
                    stats[bucket, 1] >>= 1
                stats[bucket, 0] += 1
        mask = np.uint64(0)
        if solved and k > 0:
            i = 0
            for j in range(pw):
                word = row[j]
                while word != 0:
                    ev[i] = 64 * j + _ctz64(word)
                    slot[ev[i]] = i
                    word &= word - np.uint64(1)
                    i += 1
            # Each event's nearest event, from its row of `wide`, then from the rest of its ball
            # (both list nodes by distance).
            for i in range(k):
                near[i] = -1
                x = ev[i]
                for q in range(3, width):
                    v = head[x, q] if q < _HEAD else wide[x, q]
                    if v < 0:
                        break
                    if _has_bit(row, v & low_bits):
                        near[i] = slot[v & low_bits]
                        gap[i] = v >> shift
                        break
                if near[i] < 0:
                    for e in range(ball_ptr[x] + width - 2, ball_ptr[x + 1]):
                        if _has_bit(row, ball_node[e]):
                            near[i] = slot[ball_node[e]]
                            gap[i] = ball_dist[e]
                            break
            for i in range(k):
                x = ev[i]
                j = near[i]
                if j >= 0 and near[j] == i and gap[i] < head[x, 0] + head[ev[j], 0]:
                    if cycle < _INF:
                        solved = False
                        break
                    if j < i:
                        # Two shares below 2 m1 that add up to 2 dist (dist < m1(x) + m1(y)).
                        w = gap[i]
                        y = ev[j]
                        a = min(w, 2 * head[x, 0] - 1)
                        b = 2 * w - a
                        if b > 2 * head[y, 0] - 1:
                            b = 2 * head[y, 0] - 1
                            a = 2 * w - b
                        share[i] = a
                        share[j] = b
                        mask ^= p[x] ^ p[y]
                else:
                    near[i] = -1
                    if head[x, 0] < head[x, 1]:
                        share[i] = 2 * head[x, 0]
                        mask ^= to_boundary[x]
                    else:
                        solved = False
                        break
            # Every two events not paired: share(x) + share(z) < 2 dist(x, z). x's nodes are read
            # up to the distance (share(x) + min(share(x), top)) / 2, top the largest share of
            # the other events (or to a radius), past which every z with share(z) <= share(x)
            # satisfies it; z's own nodes cover the others.
            top1 = np.int64(-_INF)
            top2 = np.int64(-_INF)
            for i in range(k if solved else 0):
                if share[i] > top1:
                    top2 = top1
                    top1 = share[i]
                elif share[i] > top2:
                    top2 = share[i]
            # First the events whose whole ball is within reach and whose radius bound fails.
            for i in range(k if solved else 0):
                x = ev[i]
                top = top2 if share[i] == top1 else top1
                reach = share[i] + min(share[i], top)
                if 2 * radius[x] <= reach and 2 * ball_dist[ball_ptr[x + 1] - 1] <= reach:
                    solved = False
                    break
            i = 0
            while solved and i < k:
                x = ev[i]
                top = top2 if share[i] == top1 else top1
                reach = share[i] + min(share[i], top)
                checked = False
                for q in range(3, width):
                    v = head[x, q] if q < _HEAD else wide[x, q]
                    if v < 0:
                        break
                    d = v >> shift
                    if 2 * d > reach:
                        checked = True
                        break
                    if _has_bit(row, v & low_bits):
                        j = slot[v & low_bits]
                        if j != near[i] and share[i] + share[j] >= 2 * d:
                            solved = False
                            break
                if solved and not checked and 2 * wide[x, 2] > reach:
                    checked = True
                if solved and not checked:
                    for e in range(ball_ptr[x] + width - 2, ball_ptr[x + 1]):
                        d = ball_dist[e]
                        if 2 * d > reach:
                            checked = True
                            break
                        if _has_bit(row, ball_node[e]):
                            j = slot[ball_node[e]]
                            if j != near[i] and share[i] + share[j] >= 2 * d:
                                solved = False
                                break
                    if solved and not checked and 2 * radius[x] <= reach:
                        solved = False
                i += 1
            for i in range(k):
                slot[ev[i]] = -1
            if solved and k > 2:
                stats[bucket, 1] += 1
        if solved:
            for o in range(no):
                out[s, o] = np.int64((mask >> np.uint64(o)) & np.uint64(1))
        else:
            rest[left] = s
            left += 1
    return left


def tables(num_nodes, edge_u, edge_v, edge_weight, edge_obs, num_observables, adj_start, adj_other, adj_edge):
    """
    What `certify` reads for a decoder's graph, or None when there are more than 64 observables,
    or they are not a coboundary of G and some weight is negative, and no shot can be certified
    this way.

    Args:
        num_nodes: PyMatching's number of detectors; every edge end is below it.
        edge_u, edge_v, edge_weight: The edges (edge_v < 0 for the boundary).
        edge_obs: (edges, num_observables) observables of each edge mod 2.
        adj_start, adj_other, adj_edge: Every node's edges, as `CompiledMatchingDecoder` keeps them.

    Returns:
        tuple: (n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p,
            to_boundary, ties): the arguments of `certify` after `words` and `weights`, and those of
            `presolve` (p, the masks of `_potentials`, and to_boundary, the observables of a
            shortest path from each node to the boundary). cycle is _INF when the observables
            are a coboundary; otherwise p is 0, m1 and m2 are those of `_boundary_labels`, and
            cycle is `_odd_cycle`'s bound.
    """
    if num_observables > 64:
        return None
    m = len(edge_u)
    masks = _masks(edge_obs, m, num_observables)
    n = int(num_nodes)
    edge_u = np.ascontiguousarray(edge_u, dtype=np.int64)
    edge_v = np.ascontiguousarray(edge_v, dtype=np.int64)
    ok, p = _potentials(n, edge_u, edge_v, masks, adj_start, adj_other, adj_edge)
    wint, scale = integer_weights(edge_weight)
    if ok:
        cycle = _INF
        boundary = edge_v < 0
        cls = np.zeros(m, dtype=np.int64)
        sigma = np.zeros(1, dtype=np.uint64)
        if boundary.any():
            sigma, inverse = np.unique(p[edge_u[boundary]] ^ masks[boundary], return_inverse=True)
            cls[boundary] = inverse.reshape(-1)
        m1, m2, c1 = _boundary_classes(n, edge_u, edge_v, wint, cls, adj_start, adj_other, adj_edge)
        # The observables of a shortest path from each node to the boundary (0 where there is
        # none).
        to_boundary = np.where(c1 >= 0, p ^ sigma[np.maximum(c1, 0)], np.uint64(0)).astype(np.uint64)
    else:
        # The bounds below need lengths >= 0.
        if m and wint.min() < 0:
            return None
        p = np.zeros(n, dtype=np.uint64)
        m1, m2, to_boundary = _boundary_labels(n, edge_u, edge_v, wint, masks, adj_start, adj_other,
                                               adj_edge)
        # Searching for cycles is costly on large graphs, and the shots' bounds rarely need
        # more than a few typical edges, so the search stops at _CYCLE_EDGES median edges.
        cap = _INF
        if m:
            cap = min(_INF, _CYCLE_EDGES * max(1, int(np.median(wint))))
        cycle = np.int64(_odd_cycle(n, wint, masks, adj_start, adj_other, adj_edge, np.int64(cap)))
    ball_ptr, ball_node, ball_dist, radius = _balls(n, wint, adj_start, adj_other, adj_edge, _BALL)
    shift = max(1, int(n).bit_length())
    head = _heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, _HEAD)
    wide = _heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, _WIDE)
    return (n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary,
            tie_words(m1, m2))


def _masks(edge_obs, m, num_observables):
    """The observables of each edge mod 2 as a uint64 mask (num_observables <= 64)."""
    obs = np.asarray(edge_obs, dtype=np.int64).reshape(m, num_observables) % 2
    masks = (obs.astype(np.uint64) << np.arange(num_observables, dtype=np.uint64)).sum(
        axis=1, dtype=np.uint64) if num_observables else np.zeros(m, dtype=np.uint64)
    return np.ascontiguousarray(masks, dtype=np.uint64)


def coboundary(num_nodes, edge_u, edge_v, edge_obs, num_observables, adj_start, adj_other, adj_edge):
    """Whether the observables of G's edges are a coboundary (see `tables`; num_observables <= 64)."""
    masks = _masks(edge_obs, len(edge_u), num_observables)
    return bool(_potentials(int(num_nodes), np.ascontiguousarray(edge_u, dtype=np.int64),
                            np.ascontiguousarray(edge_v, dtype=np.int64), masks, adj_start, adj_other,
                            adj_edge)[0])


def tie_words(m1, m2):
    """The nodes x with m1(x) = m2(x) < _INF, bit-packed as `certify` reads its words."""
    tied = np.zeros(64 * max(1, -(-len(m1) // 64)), dtype=np.uint8)
    tied[:len(m1)] = (m1 == m2) & (m2 < _INF)
    return np.packbits(tied, bitorder="little").view(np.uint64)
