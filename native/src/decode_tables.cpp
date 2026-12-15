// The tables of shepherd's default "pymatching" decoder at q = 2, in C++: `tables` and `coboundary`
// of shepherd/src/shepherd/decoders/_certify.py with their kernels (`_potentials`,
// `_boundary_classes`, `_boundary_labels`, `_odd_cycle`, `_balls`, `_heads`, `tie_words`), the
// per-shot certificates `certify` (with `_proved` and `_ascend`), and `_inverses` and the
// arrays of `CompiledMatchingDecoder._build_lift` of pymatching_binarized_qudit_syndromes.py.
//
// Each follows its numba kernel step for step, so that for the same inputs every array it returns
// has the same dtype, shape and values: int64 arithmetic that wraps around as numba's does
// (-fwrapv, CMakeLists.txt), Python's floor division and modulo where numba uses them, the same
// order of every loop, and the same order of heap pops. heapq pops the least tuple of its heap,
// compared element by element, so any binary heap with that order pops the same sequence. The only
// floating-point steps are certify's `np.int64(np.round(weight * scale))` and the median of the
// integer weights; they round as numba and NumPy do (llvm.rint, binary64, no contraction:
// -ffp-contract=off). `integer_weights` and the observables' masks stay in NumPy (the caller
// passes them). The numba kernels stay the fallback (no extension, an older one, or
// SDIM_NO_NATIVE). Like them, these hold the GIL and keep no state between calls.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "compile.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// The constants of _certify.py that the kernels read as numba globals (the others are arguments).
constexpr int64_t kInf = int64_t(1) << 50;
constexpr int64_t kMaxEvents = 1024;
constexpr int64_t kHead = 8;
constexpr int kPasses = 3;

// numba's int64 + - * wrap around (LLVM without nsw); so does this file's signed arithmetic under
// -fwrapv, and these say so where a sum can get near 2^63 whatever the compiler's flags.
inline int64_t wadd(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t wsub(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
inline int64_t wmul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}
inline int64_t wshl(int64_t a, int64_t s) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) << s);
}

// Python's (and numba's) floor division and modulo of int64, for b != 0.
inline int64_t floordiv(int64_t a, int64_t b) {
    if (b == -1) return wsub(0, a);
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}
inline int64_t floormod(int64_t a, int64_t b) {
    if (b == -1) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

// numba's np.int64 of a float64: LLVM's fptosi, which is the CPU's conversion. In range it
// truncates; out of range (or NaN) x86-64's cvttsd2si gives INT64_MIN, and AArch64's fcvtzs
// saturates (NaN to 0).
inline int64_t to_int64(double x) {
    if (x >= -9223372036854775808.0 && x < 9223372036854775808.0) return static_cast<int64_t>(x);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (x != x) return 0;
    return x > 0 ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
#else
    return std::numeric_limits<int64_t>::min();
#endif
}

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64Rows = nb::ndarray<const uint64_t, nb::ndim<2>, nb::device::cpu>;
using F64Vec = nb::ndarray<const double, nb::ndim<1>, nb::device::cpu>;

inline int64_t len(const auto& a) { return static_cast<int64_t>(a.shape(0)); }

// A decoder's graph as `tables` reads it: n nodes, m edges (edge_v < 0 for the boundary), their
// integer weights and observable masks, and each node's adjacency (adj_start[x] .. adj_start[x + 1]
// of adj_other, the other end or < 0 for the boundary, and adj_edge).
struct Graph {
    int64_t n = 0, m = 0;
    const int64_t* u = nullptr;
    const int64_t* v = nullptr;
    const int64_t* w = nullptr;
    const uint64_t* masks = nullptr;
    const int64_t* start = nullptr;
    const int64_t* other = nullptr;
    const int64_t* edge = nullptr;
};

// The adjacency checks that keep every read in bounds (the numba kernels assume them): adj_start
// covers the n nodes, each nonempty range lies in adj_other / adj_edge, every listed edge exists
// and every other end is a node or the boundary.
void check_adjacency(const char* name, int64_t n, int64_t m, const I64In1& adj_start, const I64In1& adj_other,
                     const I64In1& adj_edge) {
    const int64_t na = len(adj_other);
    if (n < 0 || len(adj_start) - 1 < n || len(adj_edge) != na)
        throw std::invalid_argument(std::string(name) + ": arrays of the wrong shape");
    const int64_t* start = adj_start.data();
    for (int64_t x = 0; x < n; ++x)
        if (start[x] < start[x + 1] && (start[x] < 0 || start[x + 1] > na))
            throw std::invalid_argument(std::string(name) + ": adjacency ranges past adj_other");
    const int64_t* other = adj_other.data();
    const int64_t* edge = adj_edge.data();
    for (int64_t a = 0; a < na; ++a)
        if (other[a] >= n || edge[a] < 0 || edge[a] >= m)
            throw std::invalid_argument(std::string(name) + ": an adjacency entry past the nodes or edges");
}

// `_potentials`: p(x) with masks[e] == p(u) ^ p(v) on every edge of G, 0 at the first node of each
// component in depth-first order; false (p partly set) when there are none.
bool potentials(const Graph& g, std::vector<uint64_t>& p) {
    const int64_t n = g.n;
    p.assign(static_cast<size_t>(n), 0);
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
    std::vector<int64_t> stack(static_cast<size_t>(n));
    for (int64_t root = 0; root < n; ++root) {
        if (seen[root]) continue;
        seen[root] = 1;
        stack[0] = root;
        int64_t top = 1;
        while (top > 0) {
            const int64_t x = stack[--top];
            for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
                const int64_t y = g.other[a];
                if (y < 0) continue;
                const uint64_t q = p[x] ^ g.masks[g.edge[a]];
                if (seen[y]) {
                    if (p[y] != q) return false;
                } else {
                    seen[y] = 1;
                    p[y] = q;
                    stack[top++] = y;
                }
            }
        }
    }
    return true;
}

// heapq on tuples: a binary min-heap in the tuples' lexicographic order.
template <typename T>
struct MinHeap {
    std::vector<T> items;
    void push(const T& t) {
        items.push_back(t);
        std::push_heap(items.begin(), items.end(), std::greater<T>());
    }
    T pop() {
        std::pop_heap(items.begin(), items.end(), std::greater<T>());
        T t = items.back();
        items.pop_back();
        return t;
    }
    bool empty() const { return items.empty(); }
    void clear() { items.clear(); }
};

// `_boundary_classes` (Label = int64 classes, labels fixed along the path) and `_boundary_labels`
// (Label = uint64 masks, XORed with each edge's): m1, m2 and the class or label of the shortest
// paths from each node through a boundary edge (-1 or 0 where there is none).
template <typename Label, bool kXor>
void boundary_search(const Graph& g, const Label* initial, Label none, std::vector<int64_t>& m1,
                     std::vector<int64_t>& m2, std::vector<Label>& l1) {
    const int64_t n = g.n;
    m1.assign(static_cast<size_t>(n), kInf);
    m2.assign(static_cast<size_t>(n), kInf);
    l1.assign(static_cast<size_t>(n), none);
    std::vector<int64_t> count(static_cast<size_t>(n), 0);
    using T = std::tuple<int64_t, int64_t, Label>;
    MinHeap<T> heap;
    for (int64_t e = 0; e < g.m; ++e)
        if (g.v[e] < 0) heap.push(T(g.w[e], g.u[e], initial[e]));
    while (!heap.empty()) {
        const auto [dist, x, c] = heap.pop();
        if (count[x] >= 2 || (count[x] == 1 && l1[x] == c)) continue;
        if (count[x] == 0) {
            m1[x] = dist;
            l1[x] = c;
        } else {
            m2[x] = dist;
        }
        count[x] += 1;
        for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
            const int64_t y = g.other[a];
            if (y < 0) continue;
            Label c2 = c;
            if constexpr (kXor) c2 = c ^ g.masks[g.edge[a]];
            if (count[y] >= 2 || (count[y] == 1 && l1[y] == c2)) continue;
            heap.push(T(wadd(dist, g.w[g.edge[a]]), y, c2));
        }
    }
}

// `_odd_cycle`: the least length below `cap` of a cycle of G with a nonzero label, else cap.
int64_t odd_cycle(const Graph& g, int64_t cap) {
    const int64_t n = g.n;
    int64_t best = cap;
    std::vector<uint64_t> phi(static_cast<size_t>(n), 0);
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0), root(static_cast<size_t>(n), 0);
    std::vector<int64_t> order(static_cast<size_t>(n));
    for (int64_t s = 0; s < n; ++s) {
        if (seen[s]) continue;
        seen[s] = 1;
        order[0] = s;
        int64_t head = 0, tail = 1;
        while (head < tail) {
            const int64_t x = order[head++];
            for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
                const int64_t y = g.other[a];
                if (y >= 0 && !seen[y]) {
                    seen[y] = 1;
                    phi[y] = phi[x] ^ g.masks[g.edge[a]];
                    order[tail++] = y;
                }
            }
        }
    }
    for (int64_t x = 0; x < n; ++x)
        for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
            const int64_t y = g.other[a];
            if (y >= 0 && (phi[x] ^ phi[y]) != g.masks[g.edge[a]] && !root[x] && !root[y]) root[x] = 1;
        }
    std::vector<int64_t> count(static_cast<size_t>(n), 0), d1(static_cast<size_t>(n), 0),
        d2(static_cast<size_t>(n), 0), touched(static_cast<size_t>(n));
    std::vector<uint64_t> l1(static_cast<size_t>(n), 0), l2(static_cast<size_t>(n), 0);
    using T = std::tuple<int64_t, int64_t, uint64_t>;
    MinHeap<T> heap;
    for (int64_t r = 0; r < n; ++r) {
        if (!root[r]) continue;
        int64_t nt = 0;
        heap.clear();
        heap.push(T(0, r, 0));
        while (!heap.empty()) {
            const auto [dist, x, c] = heap.pop();
            if (wmul(2, dist) >= best) break;
            if (count[x] >= 2 || (count[x] == 1 && l1[x] == c)) continue;
            if (count[x] == 0) {
                d1[x] = dist;
                l1[x] = c;
                touched[nt++] = x;
            } else {
                d2[x] = dist;
                l2[x] = c;
                best = std::min(best, wadd(d1[x], dist));
            }
            count[x] += 1;
            for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
                const int64_t y = g.other[a];
                if (y < 0) continue;
                const int64_t w = g.w[g.edge[a]];
                const uint64_t c2 = c ^ g.masks[g.edge[a]];
                if (count[y] >= 1 && c2 != l1[y]) best = std::min(best, wadd(wadd(dist, w), d1[y]));
                if (count[y] >= 2 && c2 != l2[y]) best = std::min(best, wadd(wadd(dist, w), d2[y]));
                if (count[y] >= 2 || (count[y] == 1 && l1[y] == c2)) continue;
                heap.push(T(wadd(dist, w), y, c2));
            }
        }
        for (int64_t i = 0; i < nt; ++i) count[touched[i]] = 0;
    }
    return best;
}

// `_balls`: each node's `size` nearest nodes of G with their distances, and the radius past them.
void balls(const Graph& g, int64_t size, std::vector<int64_t>& ptr, std::vector<int64_t>& node,
           std::vector<int64_t>& dists, std::vector<int64_t>& radius) {
    const int64_t n = g.n;
    ptr.assign(static_cast<size_t>(n + 1), 0);
    node.clear();
    dists.clear();
    const size_t per_node = static_cast<size_t>(std::min(n, size));
    if (per_node && static_cast<size_t>(n) > node.max_size() / per_node)
        throw std::length_error("decode_tables: ball allocation too large");
    const size_t capacity = static_cast<size_t>(n) * per_node;
    node.reserve(capacity);
    dists.reserve(capacity);
    radius.assign(static_cast<size_t>(n), kInf);
    std::vector<int64_t> best(static_cast<size_t>(n), kInf), stamp(static_cast<size_t>(n), -1),
        done(static_cast<size_t>(n), -1);
    using T = std::pair<int64_t, int64_t>;
    MinHeap<T> heap;
    for (int64_t s = 0; s < n; ++s) {
        heap.clear();
        heap.push(T(0, s));
        stamp[s] = s;
        best[s] = 0;
        int64_t taken = 0;
        while (!heap.empty()) {
            const auto [dist, x] = heap.pop();
            if (done[x] == s || dist > best[x]) continue;
            if (taken == size) {
                radius[s] = dist;
                break;
            }
            done[x] = s;
            node.push_back(x);
            dists.push_back(dist);
            ++taken;
            for (int64_t a = g.start[x]; a < g.start[x + 1]; ++a) {
                const int64_t y = g.other[a];
                if (y < 0 || done[y] == s) continue;
                const int64_t nd = wadd(dist, g.w[g.edge[a]]);
                if (stamp[y] != s || nd < best[y]) {
                    stamp[y] = s;
                    best[y] = nd;
                    heap.push(T(nd, y));
                }
            }
        }
        ptr[s + 1] = static_cast<int64_t>(node.size());
    }
}

// `_heads`: per node m1, m2, a radius and the nearest other nodes of its ball as
// (distance << shift) | node, in rows of `width` (the rest -1).
std::vector<int64_t> heads(const std::vector<int64_t>& m1, const std::vector<int64_t>& m2,
                           const std::vector<int64_t>& ptr, const std::vector<int64_t>& node,
                           const std::vector<int64_t>& dists, const std::vector<int64_t>& radius, int64_t shift,
                           int64_t width) {
    const int64_t n = static_cast<int64_t>(m1.size());
    std::vector<int64_t> head(static_cast<size_t>(n * width), -1);
    for (int64_t x = 0; x < n; ++x) {
        int64_t* row = head.data() + x * width;
        row[0] = m1[x];
        row[1] = m2[x];
        int64_t r = radius[x];
        int64_t q = 3;
        for (int64_t e = ptr[x] + 1; e < ptr[x + 1]; ++e) {
            if (q == width) {
                r = dists[e];
                break;
            }
            row[q++] = wshl(dists[e], shift) | node[e];
        }
        row[2] = r;
    }
    return head;
}

// `tables` after its masks and integer weights: None, or (head, wide, shift, ball_ptr, ball_node,
// ball_dist, radius, cycle, p, to_boundary, ties).
nb::object tables(int64_t n, I64In1 edge_u, I64In1 edge_v, I64In1 wint, U64In1 masks, I64In1 adj_start,
                  I64In1 adj_other, I64In1 adj_edge, int64_t ball, int64_t head_width, int64_t wide_width,
                  int64_t cycle_edges) {
    const int64_t m = len(edge_u);
    if (len(edge_v) != m || len(wint) != m || len(masks) != m || n < 0 || n >= (int64_t(1) << 62) || ball < 1 ||
        head_width < 3 || wide_width < 3 || cycle_edges < 1 ||
        (n > 0 && (head_width > INT64_MAX / n || wide_width > INT64_MAX / n)))
        throw std::invalid_argument("decode_tables: arrays of the wrong shape");
    check_adjacency("decode_tables", n, m, adj_start, adj_other, adj_edge);
    Graph g;
    g.n = n;
    g.m = m;
    g.u = edge_u.data();
    g.v = edge_v.data();
    g.w = wint.data();
    g.masks = masks.data();
    g.start = adj_start.data();
    g.other = adj_other.data();
    g.edge = adj_edge.data();
    for (int64_t e = 0; e < m; ++e)
        if (g.v[e] < 0 && (g.u[e] < 0 || g.u[e] >= n))
            throw nb::index_error("decode_tables: a boundary edge's node is out of bounds");

    std::vector<uint64_t> p;
    std::vector<int64_t> m1, m2;
    std::vector<uint64_t> to_boundary;
    int64_t cycle = kInf;
    if (potentials(g, p)) {
        // The classes c(e) = p(z) ^ mask(e) of the boundary edges, numbered in increasing order
        // (np.unique's), and the class of the shortest paths from each node.
        std::vector<uint64_t> values, sigma;
        for (int64_t e = 0; e < m; ++e)
            if (g.v[e] < 0) values.push_back(p[g.u[e]] ^ g.masks[e]);
        sigma = values;
        std::sort(sigma.begin(), sigma.end());
        sigma.erase(std::unique(sigma.begin(), sigma.end()), sigma.end());
        if (sigma.empty()) sigma.push_back(0);
        std::vector<int64_t> cls(static_cast<size_t>(m), 0);
        for (int64_t e = 0, b = 0; e < m; ++e)
            if (g.v[e] < 0)
                cls[e] = std::lower_bound(sigma.begin(), sigma.end(), values[b++]) - sigma.begin();
        std::vector<int64_t> c1;
        boundary_search<int64_t, false>(g, cls.data(), -1, m1, m2, c1);
        to_boundary.assign(static_cast<size_t>(n), 0);
        for (int64_t x = 0; x < n; ++x)
            if (c1[x] >= 0) to_boundary[x] = p[x] ^ sigma[c1[x]];
    } else {
        if (m > 0 && *std::min_element(g.w, g.w + m) < 0) return nb::none();
        p.assign(static_cast<size_t>(n), 0);
        boundary_search<uint64_t, true>(g, g.masks, 0, m1, m2, to_boundary);
        // min(_INF, _CYCLE_EDGES * max(1, int(np.median(wint)))): NumPy's median of int64 is the
        // binary64 mean of the middle one or two, int() truncates it, and the weights are >= 0.
        int64_t cap = kInf;
        if (m > 0) {
            std::vector<int64_t> sorted(g.w, g.w + m);
            const size_t half = static_cast<size_t>(m / 2);
            std::nth_element(sorted.begin(), sorted.begin() + half, sorted.end());
            double median = static_cast<double>(sorted[half]);
            if (m % 2 == 0) {
                const int64_t low = *std::max_element(sorted.begin(), sorted.begin() + half);
                median = (static_cast<double>(low) + median) / 2.0;
            }
            const double whole = std::trunc(median);
            if (whole < static_cast<double>(kInf)) {
                const int64_t t = std::max<int64_t>(1, static_cast<int64_t>(whole));
                cap = t > kInf / cycle_edges ? kInf : std::min(kInf, cycle_edges * t);
            }
        }
        cycle = odd_cycle(g, cap);
    }
    std::vector<int64_t> ball_ptr, ball_node, ball_dist, radius;
    balls(g, ball, ball_ptr, ball_node, ball_dist, radius);
    const int64_t shift = std::max<int64_t>(1, std::bit_width(static_cast<uint64_t>(n)));
    std::vector<int64_t> head = heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, head_width);
    std::vector<int64_t> wide = heads(m1, m2, ball_ptr, ball_node, ball_dist, radius, shift, wide_width);
    // `tie_words`: the nodes with m1 = m2 < _INF, bit x % 8 of byte x // 8, as uint64 words.
    const int64_t words = std::max<int64_t>(1, (n + 63) / 64);
    std::vector<uint8_t> tied(static_cast<size_t>(8 * words), 0);
    for (int64_t x = 0; x < n; ++x)
        if (m1[x] == m2[x] && m2[x] < kInf) tied[x >> 3] |= static_cast<uint8_t>(1u << (x & 7));
    std::vector<uint64_t> ties(static_cast<size_t>(words));
    std::memcpy(ties.data(), tied.data(), tied.size());
    const size_t rows = static_cast<size_t>(n);
    const size_t kept = ball_node.size();
    return nb::make_tuple(
        sdim_native::numpy_array<int64_t>(std::move(head), rows, static_cast<size_t>(head_width)),
        sdim_native::numpy_array<int64_t>(std::move(wide), rows, static_cast<size_t>(wide_width)), shift,
        sdim_native::numpy_array<int64_t>(std::move(ball_ptr)),
        sdim_native::numpy_array<int64_t>(std::move(ball_node), kept),
        sdim_native::numpy_array<int64_t>(std::move(ball_dist), kept),
        sdim_native::numpy_array<int64_t>(std::move(radius)), cycle, sdim_native::numpy_array<uint64_t>(std::move(p)),
        sdim_native::numpy_array<uint64_t>(std::move(to_boundary)), sdim_native::numpy_array<uint64_t>(std::move(ties)));
}

// `coboundary` after its masks: whether `_potentials` finds potentials.
bool coboundary(int64_t n, U64In1 masks, I64In1 adj_start, I64In1 adj_other, I64In1 adj_edge) {
    const int64_t m = len(masks);
    if (n < 0) throw std::invalid_argument("decode_coboundary: arrays of the wrong shape");
    check_adjacency("decode_coboundary", n, m, adj_start, adj_other, adj_edge);
    Graph g;
    g.n = n;
    g.m = m;
    g.masks = masks.data();
    g.start = adj_start.data();
    g.other = adj_other.data();
    g.edge = adj_edge.data();
    std::vector<uint64_t> p;
    return potentials(g, p);
}

// The tables `certify` reads, and its scratch arrays.
struct Certifier {
    const int64_t* head = nullptr;
    int64_t head_cols = 0;
    const int64_t* wide = nullptr;
    int64_t wide_cols = 0;
    int64_t n = 0;
    int64_t shift = 0;
    int64_t mask = 0;
    const int64_t* ball_ptr = nullptr;
    const int64_t* ball_node = nullptr;
    const int64_t* ball_dist = nullptr;
    int64_t ball_entries = 0;
    const int64_t* radius = nullptr;
    int64_t cycle = 0;
    int64_t widest = 0;
    std::vector<int16_t> pos;
    std::vector<int64_t> pa, pb, pd, peer, peer_dist, start, fill;

    // Room for the pairs of k events, each listing at most `widest` nodes (numba allocates room
    // for _MAX_EVENTS events of _BALL nodes once).
    void make_room(int64_t k) {
        const size_t need = static_cast<size_t>(2 * k * widest);
        if (pa.size() >= need) return;
        for (auto* v : {&pa, &pb, &pd, &peer, &peer_dist}) v->resize(need);
    }

    int64_t node_at(int64_t y) const {
        if (y < 0 || y >= n) throw std::invalid_argument("decode_certify: a listed node past the nodes");
        return y;
    }

    // `_proved`.
    bool proved(int64_t total, int64_t k, const int64_t* ev, const int64_t* share) const {
        int64_t slack = total, top1 = 0, top2 = 0;
        for (int64_t i = 0; i < k; ++i) {
            if (share[i] >= kInf / 4) return false;
            slack = wsub(slack, share[i]);
            if (share[i] > top1) {
                top2 = top1;
                top1 = share[i];
            } else if (share[i] > top2) {
                top2 = share[i];
            }
        }
        if (slack < 0) return false;
        for (int64_t i = 0; i < k; ++i)
            if (wadd(slack, share[i]) >= head[ev[i] * head_cols + 1]) return false;
        if (k >= 2 && cycle < kInf && wmul(2, wadd(wadd(slack, top1), top2)) >= cycle) return false;
        return true;
    }

    // `_ascend` with the rows of `rows` (wide for the first ascent, head with `full`).
    void ascend(bool full, int64_t k, const int64_t* ev, int64_t* share, const int64_t* rows, int64_t cols) {
        int64_t npair = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t x = ev[i];
            int64_t lo, hi;
            if (full) {
                lo = ball_ptr[x] + 1;
                hi = ball_ptr[x + 1];
            } else {
                lo = 3;
                hi = cols;
            }
            for (int64_t e = lo; e < hi; ++e) {
                int64_t y, dd;
                if (full) {
                    y = ball_node[e];
                    dd = ball_dist[e];
                } else {
                    const int64_t packed = rows[x * cols + e];
                    if (packed < 0) break;
                    y = packed & mask;
                    dd = packed >> shift;
                }
                const int64_t j = pos[node_at(y)];
                if (j >= 0) {
                    pa[npair] = i;
                    pb[npair] = j;
                    pd[npair] = dd;
                    pa[npair + 1] = j;
                    pb[npair + 1] = i;
                    pd[npair + 1] = dd;
                    npair += 2;
                }
            }
        }
        for (int64_t i = 0; i < k + 1; ++i) start[i] = 0;
        for (int64_t q = 0; q < npair; ++q) start[pa[q] + 1] += 1;
        for (int64_t i = 0; i < k; ++i) {
            start[i + 1] += start[i];
            fill[i] = start[i];
        }
        for (int64_t q = 0; q < npair; ++q) {
            const int64_t f = fill[pa[q]];
            peer[f] = pb[q];
            peer_dist[f] = pd[q];
            fill[pa[q]] = f + 1;
        }
        int64_t top1 = -kInf, top2 = -kInf, arg1 = -1;
        for (int64_t i = 0; i < k; ++i) {
            if (share[i] > top1) {
                top2 = top1;
                top1 = share[i];
                arg1 = i;
            } else if (share[i] > top2) {
                top2 = share[i];
            }
        }
        for (int pass = 0; pass < kPasses; ++pass) {
            bool changed = false;
            for (int64_t i = 0; i < k; ++i) {
                const int64_t x = ev[i];
                const int64_t other = arg1 == i ? top2 : top1;
                const int64_t r = full ? radius[x] : rows[x * cols + 2];
                int64_t v = std::min(rows[x * cols], wsub(r, other));
                for (int64_t f = start[i]; f < start[i + 1]; ++f) {
                    const int64_t t = wsub(peer_dist[f], share[peer[f]]);
                    if (t < v) v = t;
                }
                if (v > share[i]) {
                    share[i] = v;
                    changed = true;
                    if (v > top1) {
                        if (arg1 != i) top2 = top1;
                        top1 = v;
                        arg1 = i;
                    } else if (v > top2 && arg1 != i) {
                        top2 = v;
                    }
                }
            }
            if (!changed) break;
        }
    }
};

// `certify` (see _certify.py for the arguments): the per-shot ok flags, as a bool array.
nb::object certify(U64Rows words, int64_t n, F64Vec weights, double scale, I64In2 head, I64In2 wide, int64_t shift,
                   I64In1 ball_ptr, I64In1 ball_node, I64In1 ball_dist, I64In1 radius, int64_t cycle, U64In1 ties) {
    const int64_t shots = static_cast<int64_t>(words.shape(0));
    const int64_t nw = static_cast<int64_t>(words.shape(1));
    if (n < 0 || static_cast<int64_t>(head.shape(0)) != n || static_cast<int64_t>(head.shape(1)) < 3 ||
        static_cast<int64_t>(wide.shape(0)) != n || static_cast<int64_t>(wide.shape(1)) < 3 || shift < 1 ||
        shift > 62 || len(ball_ptr) != n + 1 || len(radius) != n || len(ball_dist) != len(ball_node) ||
        len(weights) < shots || len(ties) < nw || n > (int64_t(1) << shift))
        throw std::invalid_argument("decode_certify: arrays of the wrong shape");
    Certifier C;
    C.head = head.data();
    C.head_cols = static_cast<int64_t>(head.shape(1));
    C.wide = wide.data();
    C.wide_cols = static_cast<int64_t>(wide.shape(1));
    C.n = n;
    C.shift = shift;
    C.mask = (int64_t(1) << shift) - 1;
    C.ball_ptr = ball_ptr.data();
    C.ball_node = ball_node.data();
    C.ball_dist = ball_dist.data();
    C.ball_entries = len(ball_node);
    C.radius = radius.data();
    C.cycle = cycle;
    const uint64_t* wp = words.data();
    const int64_t w0 = words.stride(0), w1 = words.stride(1);
    const double* fp = weights.data();
    const int64_t f0 = weights.stride(0);
    const uint64_t* tp = ties.data();
    std::vector<uint8_t> ok(static_cast<size_t>(shots), 0);
    int64_t hard = 0;
    for (int64_t s = 0; s < shots; ++s) {
        const uint64_t* row = wp + s * w0;
        uint64_t t = 0;
        for (int64_t wi = 0; wi < nw; ++wi) t |= row[wi * w1] & tp[wi];
        if (t == 0) {
            if (cycle >= kInf) {
                ok[s] = 1;
            } else {
                const double wt = fp[s * f0] * scale;
                const int64_t total = to_int64(std::nearbyint(wt));
                ok[s] = std::fabs(wt - static_cast<double>(total)) <= 0.25 && wmul(2, total) < cycle;
            }
        }
        hard += !ok[s];
    }
    if (hard == 0) return sdim_native::numpy_bools(std::move(ok));

    // Every ball must lie in ball_node, and every node in the words, so that the shots read only
    // their entries.
    if (nw * 64 < n) throw std::invalid_argument("decode_certify: words narrower than the nodes");
    C.widest = std::max(C.head_cols, C.wide_cols);
    for (int64_t x = 0; x < n; ++x) {
        if (C.ball_ptr[x] < C.ball_ptr[x + 1] && (C.ball_ptr[x] < 0 || C.ball_ptr[x + 1] > C.ball_entries))
            throw std::invalid_argument("decode_certify: ball ranges past ball_node");
        C.widest = std::max(C.widest, C.ball_ptr[x + 1] - C.ball_ptr[x]);
    }
    C.pos.assign(static_cast<size_t>(n), -1);
    C.start.resize(kMaxEvents + 1);
    C.fill.resize(kMaxEvents);
    std::vector<int64_t> ev(kMaxEvents), share(kMaxEvents);
    std::vector<uint64_t> rowbuf(static_cast<size_t>(nw));
    const int64_t hcols = C.head_cols;
    const int64_t listed = std::min(hcols, kHead);
    for (int64_t s = 0; s < shots; ++s) {
        if (ok[s]) continue;
        const uint64_t* src = wp + s * w0;
        for (int64_t wi = 0; wi < nw; ++wi) rowbuf[wi] = src[wi * w1];
        const uint64_t* row = rowbuf.data();
        int64_t k = 0;
        for (int64_t wi = 0; wi < nw; ++wi) {
            uint64_t word = row[wi];
            while (word != 0) {
                if (k < kMaxEvents) ev[k] = 64 * wi + std::countr_zero(word);
                word &= word - 1;
                ++k;
            }
        }
        if (k == 0) {
            ok[s] = 1;
            continue;
        }
        if (k > kMaxEvents) continue;
        for (int64_t i = 0; i < k; ++i)
            if (ev[i] >= n) throw std::invalid_argument("decode_certify: an event past the nodes");
        bool ambiguous = false;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t* hrow = C.head + ev[i] * hcols;
            if (hrow[1] < kInf) ambiguous = true;
            const int64_t cap = hrow[0];
            int64_t v = hrow[2] >> 1;    // floor division by 2
            for (int64_t q = 3; q < listed; ++q) {
                const int64_t e = hrow[q];
                if (e < 0) break;
                const int64_t dd = e >> C.shift;
                if (dd >= wmul(2, cap)) break;
                const int64_t y = C.node_at(e & C.mask);
                if ((row[y >> 6] >> (y & 63)) & 1u) {
                    v = dd >> 1;
                    break;
                }
            }
            share[i] = std::min(v, cap);
        }
        bool good = !ambiguous && cycle >= kInf;
        if (!good) {
            const double wt = fp[s * f0] * scale;
            const int64_t total = to_int64(std::nearbyint(wt));
            if (std::fabs(wt - static_cast<double>(total)) <= 0.25) {
                good = C.proved(total, k, ev.data(), share.data());
                if (!good) {
                    for (int64_t i = 0; i < k; ++i) C.pos[ev[i]] = static_cast<int16_t>(i);
                    C.make_room(k);
                    C.ascend(false, k, ev.data(), share.data(), C.wide, C.wide_cols);
                    good = C.proved(total, k, ev.data(), share.data());
                    if (!good) {
                        C.ascend(true, k, ev.data(), share.data(), C.head, C.head_cols);
                        good = C.proved(total, k, ev.data(), share.data());
                    }
                    for (int64_t i = 0; i < k; ++i) C.pos[ev[i]] = -1;
                }
            }
        }
        ok[s] = good;
    }
    return sdim_native::numpy_bools(std::move(ok));
}

// `_mod_inverse` as `_inverses` takes it, for q >= 1: x ** -1 mod q by extended Euclid, 0 where
// gcd(x, q) != 1.
int64_t inverse_or_zero(int64_t x, int64_t d) {
    int64_t t = 0, new_t = 1, r = d, new_r = floormod(x, d);
    while (new_r != 0) {
        const int64_t q = floordiv(r, new_r);
        const int64_t next_t = wsub(t, wmul(q, new_t));
        t = new_t;
        new_t = next_t;
        const int64_t next_r = wsub(r, wmul(q, new_r));
        r = new_r;
        new_r = next_r;
    }
    return r != 1 ? 0 : std::max<int64_t>(floormod(t, d), 0);
}

// `_inverses` for q >= 1: values[i] ** -1 mod q by `_mod_inverse`'s extended Euclid, 0 where
// gcd(values[i], q) != 1.
nb::object inverses(I64In1 values, int64_t d) {
    if (d < 1) throw std::invalid_argument("decode_inverses: d must be at least 1");
    const int64_t count = len(values);
    const int64_t* in = values.data();
    std::vector<int64_t> out(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) out[i] = inverse_or_zero(in[i], d);
    return sdim_native::numpy_array<int64_t>(std::move(out));
}

// Python's x % q for q >= 1, without a division when x is already a residue.
inline int64_t residue(int64_t x, int64_t d) {
    return static_cast<uint64_t>(x) < static_cast<uint64_t>(d) ? x : floormod(x, d);
}

// The arrays CompiledMatchingDecoder._build_lift makes from its int64 edge_u and edge_v (one entry
// per edge, edge_v < 0 for the boundary) and its int64 coefficients and observables, for q >= 1:
// None when an edge has an end out of range (edge_u outside 0 .. num_detectors - 1 or edge_v at
// num_detectors or above, where its NumPy steps raise), else (adj_start, adj_other, adj_edge,
// coef_u, coef_v, inv_u, inv_v, obs) with the same values, obs flat (the caller gives it its
// shape). The adjacency is the stable argsort by detector of [edge_u, edge_v[edge_v >= 0]],
// here a counting sort: each detector lists its edges as u in edge order, then as v in edge order.
nb::object lift(int64_t num_detectors, int64_t d, I64In1 edge_u, I64In1 edge_v, I64In1 edge_cu, I64In1 edge_cv,
                I64In1 edge_obs) {
    if (d < 1) throw std::invalid_argument("decode_lift: d must be at least 1");
    if (num_detectors < 0 || num_detectors >= (int64_t(1) << 62))
        throw std::invalid_argument("decode_lift: num_detectors must be from 0 to 2**62 - 1");
    const int64_t m = len(edge_u);
    if (len(edge_v) != m || len(edge_cu) != m || len(edge_cv) != m)
        throw std::invalid_argument("decode_lift: edge_u, edge_v, edge_cu and edge_cv differ in length");
    const int64_t* u = edge_u.data();
    const int64_t* v = edge_v.data();
    for (int64_t i = 0; i < m; ++i)
        if (u[i] < 0 || u[i] >= num_detectors || v[i] >= num_detectors) return nb::none();

    const size_t nd = static_cast<size_t>(num_detectors);
    sdim_native::RawArray<int64_t> start(nd + 1);
    std::fill(start.data.get(), start.data.get() + nd + 1, int64_t{0});
    for (int64_t i = 0; i < m; ++i) {
        ++start[static_cast<size_t>(u[i]) + 1];
        if (v[i] >= 0) ++start[static_cast<size_t>(v[i]) + 1];
    }
    for (size_t j = 0; j < nd; ++j) start[j + 1] += start[j];
    const size_t ends = static_cast<size_t>(start[nd]);
    std::vector<int64_t> next(start.data.get(), start.data.get() + nd);
    sdim_native::RawArray<int64_t> other(ends), edge(ends);
    for (int64_t i = 0; i < m; ++i) {
        const size_t k = static_cast<size_t>(next[static_cast<size_t>(u[i])]++);
        other[k] = v[i];
        edge[k] = i;
    }
    for (int64_t i = 0; i < m; ++i) {
        if (v[i] < 0) continue;
        const size_t k = static_cast<size_t>(next[static_cast<size_t>(v[i])]++);
        other[k] = u[i];
        edge[k] = i;
    }

    // Coefficients mod q and their inverses, remembered per residue when q is small.
    const size_t n = static_cast<size_t>(m);
    sdim_native::RawArray<int64_t> coef_u(n), coef_v(n), inv_u(n), inv_v(n);
    std::vector<int64_t> known(d <= 1024 ? static_cast<size_t>(d) : 0, -1);
    auto inverse = [&](int64_t r) {
        if (known.empty()) return inverse_or_zero(r, d);
        int64_t& slot = known[static_cast<size_t>(r)];
        if (slot < 0) slot = inverse_or_zero(r, d);
        return slot;
    };
    const int64_t* cu = edge_cu.data();
    const int64_t* cv = edge_cv.data();
    for (size_t i = 0; i < n; ++i) {
        coef_u[i] = residue(cu[i], d);
        coef_v[i] = residue(cv[i], d);
        inv_u[i] = inverse(coef_u[i]);
        inv_v[i] = inverse(coef_v[i]);
    }
    const size_t no = static_cast<size_t>(len(edge_obs));
    const int64_t* in_obs = edge_obs.data();
    sdim_native::RawArray<int64_t> obs(no);
    for (size_t i = 0; i < no; ++i) obs[i] = residue(in_obs[i], d);

    return nb::make_tuple(sdim_native::numpy_array(std::move(start), nd + 1),
                          sdim_native::numpy_array(std::move(other), ends),
                          sdim_native::numpy_array(std::move(edge), ends),
                          sdim_native::numpy_array(std::move(coef_u), n), sdim_native::numpy_array(std::move(coef_v), n),
                          sdim_native::numpy_array(std::move(inv_u), n), sdim_native::numpy_array(std::move(inv_v), n),
                          sdim_native::numpy_array(std::move(obs), no));
}

}  // namespace

namespace sdim_native {

void bind_decode_tables(nb::module_& m) {
    m.def("decode_tables", &tables, "num_nodes"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "wint"_a.noconvert(), "masks"_a.noconvert(), "adj_start"_a.noconvert(), "adj_other"_a.noconvert(),
          "adj_edge"_a.noconvert(), "ball"_a, "head"_a, "wide"_a, "cycle_edges"_a,
          "shepherd's _certify.tables after its masks and integer weights, with the same results: None, or "
          "(head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, ties).");
    m.def("decode_coboundary", &coboundary, "num_nodes"_a, "masks"_a.noconvert(), "adj_start"_a.noconvert(),
          "adj_other"_a.noconvert(), "adj_edge"_a.noconvert(),
          "shepherd's _certify.coboundary after its masks: whether the observables are a coboundary of G.");
    m.def("decode_certify", &certify, "words"_a.noconvert(), "n"_a, "weights"_a.noconvert(), "scale"_a,
          "head"_a.noconvert(), "wide"_a.noconvert(), "shift"_a, "ball_ptr"_a.noconvert(), "ball_node"_a.noconvert(),
          "ball_dist"_a.noconvert(), "radius"_a.noconvert(), "cycle"_a, "ties"_a.noconvert(),
          "shepherd's _certify.certify, with the same results: whether each shot of a block is certified.");
    m.def("decode_inverses", &inverses, "values"_a.noconvert(), "d"_a,
          "shepherd's _inverses for d >= 1: the inverse of each value mod d, 0 where there is none.");
    m.def("decode_lift", &lift, "num_detectors"_a, "d"_a, "edge_u"_a.noconvert(), "edge_v"_a.noconvert(),
          "edge_cu"_a.noconvert(), "edge_cv"_a.noconvert(), "edge_obs"_a.noconvert(),
          "shepherd's CompiledMatchingDecoder._build_lift for d >= 1, with the same values: None, or (adj_start, "
          "adj_other, adj_edge, coef_u, coef_v, inv_u, inv_v, obs) with obs flat.");
}

}  // namespace sdim_native
