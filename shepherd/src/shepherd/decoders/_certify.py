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

sdim's C++ extension has the same kernels (native/src/decode_tables.cpp and decode_presolve.cpp):
`tables` and `coboundary` call them when it has them, and the decoder calls its `certify` and
`presolve`. They give the same results; the numba kernels here are the fallback (no extension,
an older one, or SDIM_NO_NATIVE set).
"""

from __future__ import annotations

import heapq

import numpy as np

from shepherd.decoders._jit import _kernel, njit, on_first_kernel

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

# `_try_shot` matches clusters of up to this many events exactly, runs at most `_BF_PASSES`
# passes of Bellman-Ford, and leaves to PyMatching a shot with an m1 or a distance in a ball of
# `_SOLVE_LIMIT` or more (which keeps its sums far from overflowing); `_solve_shot` tries a
# shot again with wider lists at most `_RETRIES` times. `_SMALL_ROWS`: rows of the per-event
# scratch array.
_EXACT_CLUSTER = 8
_BF_PASSES = 24
_RETRIES = 1
_SOLVE_LIMIT = np.int64(1) << np.int64(40)
_SMALL_ROWS = 15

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


def _cttz(typingctx, x):
    from numba import types
    sig = types.int64(types.uint64)

    def codegen(context, builder, signature, args):
        # True: a zero input is poison, and x is never 0.
        return builder.zext(builder.cttz(args[0], context.get_constant(types.boolean, True)),
                            context.get_value_type(types.int64))

    return sig, codegen


def _ctz64_jit(x):
    def impl(x):
        return _cttz(x)
    return impl


def _register_ctz64():
    """`_cttz` as numba's intrinsic and `_ctz64_jit` as `_ctz64`'s overload, before the first kernel."""
    global _cttz
    from numba.extending import intrinsic, overload
    _cttz = intrinsic(_cttz)
    overload(_ctz64)(_ctz64_jit)


on_first_kernel(_register_ctz64)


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


@njit(inline="always")
def _root(parent, i):
    """The representative of i's set, halving the paths on the way."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@_kernel
def _try_shot(k, ev, slot, row, wide, shift, ball_ptr, ball_node, ball_dist, radius, coboundary, p,
              to_boundary, small, near, dp, cost, edges):
    """
    One try of `_solve_shot` at a shot of k events: a matching M and shares that prove it the
    only one of least weight (see `presolve`), and its prediction.

    Two events can be matched together in a matching of least weight only when their distance
    is below m1(x) + m1(y) (else both to the boundary weighs no more). Such pairs among each
    event's nearest nodes (its row of `wide`) join the events into clusters, and M matches each
    cluster on its own: exactly, by dynamic programming over its subsets, up to
    `_EXACT_CLUSTER` events, and greedily, by gain over the boundary, above. The shares split
    each pair's distance evenly, unless that breaks a constraint between two listed events;
    they then come from M's dual constraints over the listed pairs, a system of inequalities of
    two variables with unit coefficients (one variable per pair of M, its split), which the
    shortest paths of its constraint graph solve (Bellman-Ford from a virtual source, after
    which a split is half the difference of its two literals' distances). Strict inequalities
    become integer ones in units of 1 / K, K above the number of literals on any cycle.
    Whatever these steps find, the shares are then checked against every two events, as
    `presolve` describes: exactly for the listed pairs, and for the others against the
    distance that every unlisted node is at least away, or failing that, against the event's
    whole ball and its radius. A pair of that ball that fails flags the event, whose whole ball
    is then listed when `_solve_shot` tries again.

    Args:
        k, ev, slot, row: The events (ev[:k], by increasing node, slot[ev[i]] = i) and the
            bit-packed syndrome.
        wide, shift, ball_ptr, ball_node, ball_dist, radius, p, to_boundary: From `tables`.
        coboundary: Whether the observables are a coboundary (else M may match no pair).
        small, near, dp, cost, edges: Scratch arrays (see `presolve`); small[14] flags the
            events whose whole ball is listed rather than their row of `wide`.

    Returns:
        tuple: (solved, mask, again): the prediction as a mask when solved; again when the
            proof failed only at events whose ball holds an unlisted pair (now flagged).
    """
    nothing = np.uint64(0)
    nb_ptr = small[0]
    parent = small[1]
    partner = small[2]
    lhead = small[3]
    lnext = small[4]
    sgn = small[5]
    base = small[6]
    var = small[7]
    pair_d = small[8]
    z = small[9]
    pi = small[10]
    mark = small[11]
    m1 = small[12]
    reach = small[13]
    full = small[14]
    nb_j = near[0]
    nb_d = near[1]
    low_bits = (np.int64(1) << shift) - 1
    cols = wide.shape[1]
    # Every event's events among its nearest nodes, with their exact distances, and the
    # distance reach[i] that every other node is at least away; the clusters.
    for i in range(k):
        parent[i] = i
    t = 0
    for i in range(k):
        x = ev[i]
        mi = wide[x, 0]
        if mi >= _SOLVE_LIMIT:
            return False, nothing, False
        m1[i] = mi
        partner[i] = -1
        lhead[i] = -1
        mark[i] = -1
        nb_ptr[i] = t
        if full[i]:
            reach[i] = radius[x]
            for e in range(ball_ptr[x], ball_ptr[x + 1]):
                y = ball_node[e]
                if y != x and _has_bit(row, y):
                    d = ball_dist[e]
                    if d >= _SOLVE_LIMIT:
                        return False, nothing, False
                    j = slot[y]
                    nb_j[t] = j
                    nb_d[t] = d
                    t += 1
                    if d < mi + wide[y, 0]:
                        a = _root(parent, i)
                        b = _root(parent, j)
                        if a != b:
                            parent[a] = b
            continue
        reach[i] = wide[x, 2]
        for q in range(3, cols):
            v = wide[x, q]
            if v < 0:
                break
            y = v & low_bits
            if _has_bit(row, y):
                d = v >> shift
                if d >= _SOLVE_LIMIT:
                    return False, nothing, False
                j = slot[y]
                nb_j[t] = j
                nb_d[t] = d
                t += 1
                if d < mi + wide[y, 0]:
                    a = _root(parent, i)
                    b = _root(parent, j)
                    if a != b:
                        parent[a] = b
    nb_ptr[k] = t
    for i in range(k):
        r = _root(parent, i)
        lnext[i] = lhead[r]
        lhead[r] = i
    best = dp[0]
    choice = dp[1]
    for r in range(k):
        i = lhead[r]
        if i < 0 or lnext[i] < 0:
            continue
        j = lnext[i]
        if lnext[j] < 0:
            # Two events: a pair.
            d = -1
            for q in range(nb_ptr[i], nb_ptr[i + 1]):
                if nb_j[q] == j:
                    d = nb_d[q]
            for q in range(nb_ptr[j], nb_ptr[j + 1]):
                if nb_j[q] == i:
                    d = nb_d[q]
            partner[i] = j
            partner[j] = i
            pair_d[i] = d
            pair_d[j] = d
            continue
        c = 0
        e = i
        while e >= 0:
            mark[e] = c
            c += 1
            e = lnext[e]
        if c <= _EXACT_CLUSTER:
            local = edges[0]
            e = i
            for a in range(c):
                local[a] = e
                e = lnext[e]
                for b in range(c):
                    cost[a, b] = -1
            for a in range(c):
                e = local[a]
                for q in range(nb_ptr[e], nb_ptr[e + 1]):
                    j = nb_j[q]
                    if nb_d[q] < m1[e] + m1[j]:
                        b = mark[j]
                        cost[a, b] = nb_d[q]
                        cost[b, a] = nb_d[q]
            best[0] = 0
            for sub in range(1, 1 << c):
                a = 0
                while (sub >> a) & 1 == 0:
                    a += 1
                rest = sub ^ (1 << a)
                top = m1[local[a]] + best[rest]
                pick = -1
                for b in range(a + 1, c):
                    if (rest >> b) & 1 and cost[a, b] >= 0:
                        v = cost[a, b] + best[rest ^ (1 << b)]
                        if v < top:
                            top = v
                            pick = b
                best[sub] = top
                choice[sub] = pick
            sub = (1 << c) - 1
            while sub:
                a = 0
                while (sub >> a) & 1 == 0:
                    a += 1
                b = choice[sub]
                sub ^= 1 << a
                if b >= 0:
                    sub ^= 1 << b
                    e = local[a]
                    j = local[b]
                    partner[e] = j
                    partner[j] = e
                    pair_d[e] = cost[a, b]
                    pair_d[j] = cost[a, b]
        else:
            # Greedily, the pairs of largest gain m1(x) + m1(y) - dist(x, y) first.
            m = 0
            e = i
            while e >= 0:
                for q in range(nb_ptr[e], nb_ptr[e + 1]):
                    j = nb_j[q]
                    if nb_d[q] < m1[e] + m1[j]:
                        edges[0, m] = nb_d[q] - m1[e] - m1[j]
                        edges[1, m] = e
                        edges[2, m] = j
                        m += 1
                e = lnext[e]
            order = np.argsort(edges[0, :m], kind="mergesort")
            for q in order:
                e = edges[1, q]
                j = edges[2, q]
                if partner[e] < 0 and partner[j] < 0:
                    partner[e] = j
                    partner[j] = e
                    d = edges[0, q] + m1[e] + m1[j]
                    pair_d[e] = d
                    pair_d[j] = d
        e = i
        while e >= 0:
            mark[e] = -1
            e = lnext[e]
    # M's prediction, when every event that it matches to the boundary has one class, and the
    # even split of each pair, in units of 1 / K of the doubled shares of `presolve`.
    K = np.int64(k + 2)
    mask = np.uint64(0)
    pairs = 0
    for i in range(k):
        x = ev[i]
        j = partner[i]
        if j < 0:
            if m1[i] >= wide[x, 1]:
                return False, nothing, False
            mask ^= to_boundary[x]
            var[i] = -1
            base[i] = 2 * K * m1[i]
        elif not coboundary:
            return False, nothing, False
        elif j > i:
            mask ^= p[x] ^ p[ev[j]]
            var[i] = pairs
            var[j] = pairs
            sgn[i] = 0
            sgn[j] = 1
            base[i] = K * pair_d[i]
            base[j] = K * pair_d[i]
            pairs += 1
    unit = 4 * K
    split = True
    for i in range(k):
        z[i] = 2 * base[i]
    for i in range(k):
        j = partner[i]
        if j >= 0 and z[i] >= unit * m1[i]:
            split = False
            break
        for q in range(nb_ptr[i], nb_ptr[i + 1]):
            if nb_j[q] != j and z[i] + z[nb_j[q]] >= unit * nb_d[q]:
                split = False
                break
        if not split:
            break
    if not split:
        ne = 0
        for i in range(k):
            for q in range(nb_ptr[i], nb_ptr[i + 1]):
                j = nb_j[q]
                if j == partner[i]:
                    continue
                c = 2 * K * nb_d[q] - 1 - base[i] - base[j]
                if var[i] < 0 and var[j] < 0:
                    if c < 0:
                        return False, nothing, False
                    continue
                if var[i] < 0 or var[j] < 0:
                    lit = 2 * var[j] + sgn[j] if var[i] < 0 else 2 * var[i] + sgn[i]
                    edges[0, ne] = lit ^ 1
                    edges[1, ne] = lit
                    edges[2, ne] = 2 * c
                    ne += 1
                else:
                    li = 2 * var[i] + sgn[i]
                    lj = 2 * var[j] + sgn[j]
                    edges[0, ne] = lj ^ 1
                    edges[1, ne] = li
                    edges[2, ne] = c
                    edges[0, ne + 1] = li ^ 1
                    edges[1, ne + 1] = lj
                    edges[2, ne + 1] = c
                    ne += 2
            if var[i] >= 0:
                lit = 2 * var[i] + sgn[i]
                edges[0, ne] = lit ^ 1
                edges[1, ne] = lit
                edges[2, ne] = 2 * (2 * K * m1[i] - 1 - base[i])
                ne += 1
        for v in range(2 * pairs):
            pi[v] = 0
        changed = True
        for _ in range(_BF_PASSES):
            changed = False
            for e in range(ne):
                v = pi[edges[0, e]] + edges[2, e]
                if v < pi[edges[1, e]]:
                    pi[edges[1, e]] = v
                    changed = True
            if not changed:
                break
        if changed:
            return False, nothing, False
        # The shares z, in units of 1 / (2 K): split + (pi[+] - pi[-]) for the first event
        # of a pair, split - (...) for the second.
        for i in range(k):
            if var[i] >= 0:
                diff = pi[2 * var[i]] - pi[2 * var[i] + 1]
                z[i] = 2 * base[i] + (diff if sgn[i] == 0 else -diff)
    # The proof, from scratch: z(x) = 4 K m1(x) at the events matched to the boundary, below it
    # at the others, the two shares of each pair add up to 4 K times its distance, and every
    # other two events have z(x) + z(y) < 4 K dist(x, y).
    top1 = -_INF
    top2 = -_INF
    for i in range(k):
        if z[i] > top1:
            top2 = top1
            top1 = z[i]
        elif z[i] > top2:
            top2 = z[i]
    far = False
    for i in range(k):
        j = partner[i]
        if j < 0:
            if z[i] != unit * m1[i]:
                return False, nothing, False
        elif z[i] >= unit * m1[i] or z[i] + z[j] != unit * pair_d[i]:
            return False, nothing, False
        for q in range(nb_ptr[i], nb_ptr[i + 1]):
            if nb_j[q] != j and z[i] + z[nb_j[q]] >= unit * nb_d[q]:
                return False, nothing, False
        # Two events that are not listed together: the one with the larger share checks the
        # pair, against the distance that every unlisted node is at least away.
        top = top2 if z[i] == top1 else top1
        if z[i] + min(z[i], top) >= unit * min(reach[i], _SOLVE_LIMIT << 1):
            far = True
            mark[i] = 0
    if not far:
        return True, mask, False
    # The events that list each event (lhead, lnext now hold them).
    rev_ptr = lhead
    rev = near[2]
    for i in range(k + 1):
        rev_ptr[i] = 0
    for q in range(t):
        rev_ptr[nb_j[q] + 1] += 1
    for i in range(k):
        rev_ptr[i + 1] += rev_ptr[i]
        lnext[i] = rev_ptr[i]
    for i in range(k):
        for q in range(nb_ptr[i], nb_ptr[i + 1]):
            rev[lnext[nb_j[q]]] = i
            lnext[nb_j[q]] += 1
    seen = parent
    for i in range(k):
        seen[i] = -1
    again = False
    for i in range(k):
        if mark[i] != 0:
            continue
        mark[i] = -1
        x = ev[i]
        j = partner[i]
        # Every event of i's whole ball, exactly, then the others against its radius. A pair
        # in the ball that breaks the proof joins i's list, and the shot is solved again.
        bad = False
        for e in range(ball_ptr[x], ball_ptr[x + 1]):
            y = ball_node[e]
            if y != x and _has_bit(row, y):
                o = slot[y]
                seen[o] = i
                if o != j and z[i] + z[o] >= unit * ball_dist[e]:
                    if full[i]:
                        return False, nothing, False
                    bad = True
                    break
        if bad:
            full[i] = 1
            again = True
            continue
        far_i = radius[x]
        top = top2 if z[i] == top1 else top1
        if z[i] + min(z[i], top) < unit * min(far_i, _SOLVE_LIMIT << 1):
            continue
        for q in range(rev_ptr[i], rev_ptr[i + 1]):
            seen[rev[q]] = i
        for o in range(k):
            if o == i or o == j or seen[o] == i or z[o] > z[i]:
                continue
            if z[i] + z[o] >= unit * min(max(far_i, reach[o]), _SOLVE_LIMIT << 1):
                return False, nothing, False
    if again:
        return False, nothing, True
    return True, mask, False


@_kernel
def _solve_shot(k, ev, slot, row, wide, shift, ball_ptr, ball_node, ball_dist, radius, coboundary, p,
                to_boundary, small, near, dp, cost, edges):
    """
    `_try_shot`, again with the whole balls of the events whose rows of `wide` listed too few
    nodes, up to `_RETRIES` times: (solved, mask).
    """
    full = small[14]
    for i in range(k):
        full[i] = 0
    nothing = np.uint64(0)
    for _ in range(_RETRIES + 1):
        solved, mask, again = _try_shot(k, ev, slot, row, wide, shift, ball_ptr, ball_node, ball_dist,
                                        radius, coboundary, p, to_boundary, small, near, dp, cost, edges)
        if not again:
            return solved, mask
    return False, nothing


@_kernel
def presolve(src, keep, packed, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p,
             to_boundary, out, rest, stats):
    """
    Predicts the shots whose matching of least weight is unique and easy to prove so, and writes
    the bit-packed syndromes of the others to the first rows of `packed`.

    PyMatching's matching has the least weight in its integers, and the default decoder XORs
    the observables of shortest paths between the matched events (see the module docstring).
    For a shot of at most `_MAX_PRESOLVED` events, `_solve_shot` finds a matching M and sets a
    share y(x) for each event, in halves of PyMatching's integers: 2 m1(x) for an event matched
    to the boundary, and for a pair two shares below 2 m1 that add up to twice its distance. M
    has the weight sum(y) / 2, and every matching weighs at least that whenever
    y(x) + y(z) <= 2 dist(x, z) and y(x) <= 2 m1(x) (it is a dual solution). When moreover
    every pair of events that M does not match together has y(x) + y(z) < 2 dist(x, z)
    (checked exactly for the events listed in each other's row of `wide` or ball, and for the
    others against the distance that every unlisted node is at least away), M is the only
    matching of least weight: any other one would have to use only the pairs and boundary edges
    where these bounds are equalities, which are those of M. Its prediction is then
    p(x) ^ p(y) for every pair, whatever the path, and to_boundary[x] for every event matched
    to the boundary when m1(x) < m2(x), and so the default prediction. How M and y are found
    changes only which shots succeed: each is checked from scratch.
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
    cap = _MAX_PRESOLVED
    slot = np.full(n, -1, dtype=np.int64)
    ev = np.empty(cap, dtype=np.int64)
    size = 1
    for x in range(n):
        size = max(size, ball_ptr[x + 1] - ball_ptr[x])
    small = np.empty((_SMALL_ROWS, cap + 1), dtype=np.int64)
    near = np.empty((3, cap * size), dtype=np.int64)
    dp = np.empty((2, 1 << _EXACT_CLUSTER), dtype=np.int64)
    cost = np.empty((_EXACT_CLUSTER, _EXACT_CLUSTER), dtype=np.int64)
    edges = np.empty((3, 2 * cap * size + cap), dtype=np.int64)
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
            solved, mask = _solve_shot(k, ev, slot, row, wide, shift, ball_ptr, ball_node, ball_dist,
                                       radius, cycle >= _INF, p, to_boundary, small, near, dp, cost, edges)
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
    native = _native("decode_tables")
    adjacency = _int64s(adj_start, adj_other, adj_edge) if native is not None and n >= 0 else None
    wint = None
    if adjacency is not None:
        wint, scale = integer_weights(edge_weight)
        if wint.ndim == 1:
            found = native(n, edge_u, edge_v, wint, masks, *adjacency, _BALL, _HEAD, _WIDE, _CYCLE_EDGES)
            if found is None:
                return None
            head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, ties = found
            return (n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, np.int64(cycle), p,
                    to_boundary, ties)
    ok, p = _potentials(n, edge_u, edge_v, masks, adj_start, adj_other, adj_edge)
    if wint is None:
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
    n = int(num_nodes)
    edge_u = np.ascontiguousarray(edge_u, dtype=np.int64)
    edge_v = np.ascontiguousarray(edge_v, dtype=np.int64)
    native = _native("decode_coboundary")
    adjacency = _int64s(adj_start, adj_other, adj_edge) if native is not None and n >= 0 else None
    if adjacency is not None:
        return native(n, masks, *adjacency)
    return bool(_potentials(n, edge_u, edge_v, masks, adj_start, adj_other, adj_edge)[0])


def _native(name):
    """
    The kernel `name` of sdim's native module (`decode_tables`, `decode_coboundary`), or None: no
    native module, one built before it had the kernel, or SDIM_NO_NATIVE set. The native `tables`
    and `coboundary` take the masks and integer weights made here and give the same results as
    the numba kernels, which stay the fallback.
    """
    from sdim._backend import _native as module

    return getattr(module(), name, None)


def _int64s(*arrays):
    """
    The adjacency arrays as the native kernels take them (C-contiguous), or None unless each is
    a 1-D int64 array, as `_build_lift` makes them: numba then decides, so that other inputs
    behave (and fail) as they did.
    """
    if not all(isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == np.int64 for a in arrays):
        return None
    return tuple(np.ascontiguousarray(a) for a in arrays)


def tie_words(m1, m2):
    """The nodes x with m1(x) = m2(x) < _INF, bit-packed as `certify` reads its words."""
    tied = np.zeros(64 * max(1, -(-len(m1) // 64)), dtype=np.uint8)
    tied[:len(m1)] = (m1 == m2) & (m2 < _INF)
    return np.packbits(tied, bitorder="little").view(np.uint64)
