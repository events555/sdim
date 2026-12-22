// Union-find decoding over Z_q for models whose edges touch at most two detectors, with the
// predictions of `_decode_batch` in shepherd/src/shepherd/decoders/union_find.py, ties included.
//
// The clusters grow as they do there: the same steps, the same order of the clusters, detectors
// and edges, the same root of a merge. What differs is the linear algebra. An edge that adds
// a * c(u) to detector u and a * c(v) to detector v makes the cluster a graph with a gain on
// each edge (T. Zaslavsky, "Biased graphs", 1989), and H x = s then needs no elimination:
//
//   * Validity. Give each detector t of a cluster a factor y(t) != 0 with y(u) c(u) + y(v) c(v) = 0
//     on the edges that joined it. The rows of H have at most this one relation, and none once a
//     grown edge breaks it or touches one detector only. So the cluster is valid when it has such
//     an edge or when its charge, the sum of y(t) s(t), is 0. A merge scales the smaller cluster.
//   * The solution. The pivot columns of the reduced row echelon form are the columns that are
//     independent of those before them. In a graph these are the edges that Kruskal's algorithm
//     keeps, a forest in which each tree has at most one boundary edge. The first solution pushes
//     the syndrome along the trees, and the entries of the form in a free column are the powers
//     that push the two ends of that edge along the same trees.
//
// The choice among the solutions is that of `_min_weight_from_rref`. Where it tries all of them, the
// kernel rows that share no column are tried apart: the first of the lightest solutions in
// lexicographic order is the first one of each part.
//
// A shot is marked when a cluster has more than `max_cells` cells there. It is left to the other
// kernel when a cluster has more than `limit` cells, where that kernel may have to give up with an
// error, or when a tree would need an edge that closes a loop as its pivot.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolOut1 = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

uint32_t inverse_mod(uint32_t a, uint32_t q) {
    int64_t t = 0, new_t = 1, r = q, new_r = a;
    while (new_r != 0) {
        const int64_t k = r / new_r;
        t -= k * new_t;
        std::swap(t, new_t);
        r -= k * new_r;
        std::swap(r, new_r);
    }
    return static_cast<uint32_t>(t < 0 ? t + q : t);
}

struct Side {
    int32_t det;         // -1 for the second side of a boundary edge
    uint32_t coef;
    uint32_t inverse;    // of coef
};

struct GrowthEdge {
    Side side[2];
    uint32_t gain;       // -coef[0] / coef[1]: y(1) = gain * y(0)
    uint32_t back;       // its inverse
};

struct GrowthTables {
    uint32_t q = 2;
    int64_t detectors = 0;
    int64_t observables = 0;
    std::vector<int64_t> begin;     // by detector, into `incident`
    std::vector<int32_t> incident;
    std::vector<GrowthEdge> edges;
    std::vector<uint32_t> moved;    // (edges, observables)
    std::vector<uint8_t> moves;     // whether an edge moves any observable
};

// The tables, or None for a model that this kernel does not take.
std::unique_ptr<GrowthTables> growth_tables(int64_t q, I64In1 det_ptr, I64In1 det_edge, I64In1 edge_ptr, I64In1 edge_det,
                                            I64In1 edge_coef, I64In2 edge_obs) {
    const int64_t nd = static_cast<int64_t>(det_ptr.shape(0)) - 1;
    const int64_t ne = static_cast<int64_t>(edge_ptr.shape(0)) - 1;
    const int64_t ends = static_cast<int64_t>(edge_det.shape(0));
    if (nd < 0 || ne < 0 || static_cast<int64_t>(edge_coef.shape(0)) != ends ||
        static_cast<int64_t>(det_edge.shape(0)) != ends || static_cast<int64_t>(edge_obs.shape(0)) != ne)
        throw std::invalid_argument("growth_tables: arrays of the wrong shape");
    if (q < 2 || q >= (int64_t(1) << 31) || nd >= (int64_t(1) << 31) || ne >= (int64_t(1) << 31)) return nullptr;
    const int64_t* dp = det_ptr.data();
    const int64_t* ep = edge_ptr.data();
    if (dp[0] != 0 || dp[nd] != ends || ep[0] != 0 || ep[ne] != ends)
        throw std::invalid_argument("growth_tables: the row pointers do not match");
    auto out = std::make_unique<GrowthTables>();
    out->q = static_cast<uint32_t>(q);
    out->detectors = nd;
    out->observables = static_cast<int64_t>(edge_obs.shape(1));
    out->edges.resize(static_cast<std::size_t>(ne));
    out->moves.assign(static_cast<std::size_t>(ne), 0);
    out->moved.resize(static_cast<std::size_t>(ne * out->observables));
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t size = ep[e + 1] - ep[e];
        if (size < 0 || ep[e] < 0) throw std::invalid_argument("growth_tables: the row pointers do not match");
        if (size == 0 || size > 2) return nullptr;
        GrowthEdge& edge = out->edges[e];
        for (int64_t k = 0; k < 2; ++k) {
            if (k >= size) {
                edge.side[k] = {-1, 0, 0};
                continue;
            }
            const int64_t t = edge_det.data()[ep[e] + k];
            const int64_t c = edge_coef.data()[ep[e] + k];
            if (t < 0 || t >= nd || c <= 0 || c >= q) return nullptr;
            const uint32_t coef = static_cast<uint32_t>(c);
            const uint32_t inverse = inverse_mod(coef, out->q);
            if (static_cast<uint64_t>(inverse) * coef % out->q != 1) return nullptr;
            edge.side[k] = {static_cast<int32_t>(t), coef, inverse};
        }
        if (size == 2) {
            if (edge.side[0].det == edge.side[1].det) return nullptr;
            const uint64_t p = out->q;
            edge.gain = static_cast<uint32_t>((p - static_cast<uint64_t>(edge.side[0].coef) * edge.side[1].inverse % p) % p);
            edge.back = static_cast<uint32_t>((p - static_cast<uint64_t>(edge.side[1].coef) * edge.side[0].inverse % p) % p);
        }
        for (int64_t o = 0; o < out->observables; ++o) {
            const int64_t v = edge_obs.data()[e * out->observables + o];
            if (v < 0 || v >= q) throw std::invalid_argument("growth_tables: an observable that is not reduced");
            out->moved[e * out->observables + o] = static_cast<uint32_t>(v);
            out->moves[e] |= v != 0;
        }
    }
    out->begin.assign(dp, dp + nd + 1);
    out->incident.resize(static_cast<std::size_t>(ends));
    for (int64_t t = 0; t < nd; ++t) {
        if (dp[t + 1] < dp[t]) throw std::invalid_argument("growth_tables: the row pointers do not match");
        for (int64_t k = dp[t]; k < dp[t + 1]; ++k) {
            const int64_t e = det_edge.data()[k];
            if (e < 0 || e >= ne || (out->edges[e].side[0].det != t && out->edges[e].side[1].det != t))
                throw std::invalid_argument("growth_tables: a detector lists an edge that does not touch it");
            out->incident[k] = static_cast<int32_t>(e);
        }
    }
    return out;
}

class Grower {
  public:
    Grower(const GrowthTables& tables, int64_t max_cells, int64_t limit, int64_t cap)
        : T(tables), q_(tables.q), max_cells_(max_cells), limit_(limit), cap_(cap),
          det_(static_cast<std::size_t>(tables.detectors)), edge_(static_cast<std::size_t>(tables.edges.size())) {}

    void begin() {
        created_.clear();
        large_ = false;
        if (epoch_ >= UINT32_MAX - 2 || stamp_ >= UINT32_MAX / 2) {
            std::fill(det_.begin(), det_.end(), Det{});
            std::fill(edge_.begin(), edge_.end(), State{});
            epoch_ = 0;
            stamp_ = 0;
        }
        ++epoch_;
    }

    void fire(int32_t t, uint32_t value) { create(t, value); }

    // Whether a cluster of the shot had more than `max_cells` cells.
    bool large() const { return large_; }

    // Adds the prediction of the fired detectors to `out`, or returns false with `out` untouched.
    bool decode(int64_t* out) {
        if (created_.empty()) return true;
        if (!grow()) return false;
        total_.assign(static_cast<std::size_t>(T.observables), 0);
        for (std::size_t c = 0; c < created_.size(); ++c) {
            const int32_t root = created_[c];
            const Det& d = det_[root];
            if (d.root != root || !(d.full || d.charge == 0) || d.edges == 0) continue;
            if (!solve(root)) return false;
        }
        for (int64_t o = 0; o < T.observables; ++o) out[o] = static_cast<int64_t>(total_[o]);
        return true;
    }

  private:
    struct Det {
        uint32_t epoch = 0;
        int32_t root = -1;
        uint32_t y = 1;         // its factor in the relation of its cluster, and the inverse
        uint32_t y_inverse = 1;
        uint32_t value = 0;
        int32_t next = -1;      // the next detector of the cluster
        // Of a root:
        int32_t size = 1;
        int32_t tail = -1;
        int32_t first_edge = -1;
        int32_t last_edge = -1;
        int32_t edges = 0;
        uint32_t charge = 0;
        bool full = false;      // no relation: every syndrome has a solution
        int32_t local = 0;      // its index in `solve`
    };
    struct State {
        uint32_t epoch = 0;
        uint32_t touched = 0;
        uint32_t step = 0;
        uint8_t growth = 0;
        uint8_t inc = 0;
    };

    const GrowthTables& T;
    const uint64_t q_;
    const int64_t max_cells_;
    const int64_t limit_;
    const int64_t cap_;
    std::vector<Det> det_;
    std::vector<State> edge_;
    std::vector<int32_t> next_edge_;
    bool large_ = false;
    uint32_t epoch_ = 0;
    uint32_t stamp_ = 0;
    std::vector<int32_t> created_, list_;
    std::vector<uint64_t> total_;

    // Scratch of `solve`, by local detector or by column.
    std::vector<int32_t> members_, columns_, degree_, link_, group_, parent_, depth_, order_, head_, chain_, wall_;
    std::vector<uint64_t> rest_, x_, best_;
    std::vector<int32_t> free_, row_begin_, row_col_, part_, digits_;
    std::vector<uint32_t> row_val_, factor_inverse_;
    std::vector<uint8_t> closed_, pivot_;
    std::vector<uint64_t> steps_;
    std::vector<int32_t> emptied_;

    uint32_t mul(uint32_t a, uint32_t b) const {
        if (a == 1) return b;
        if (b == 1) return a;
        return static_cast<uint32_t>(static_cast<uint64_t>(a) * b % q_);
    }
    uint32_t add(uint32_t a, uint32_t b) const {
        const uint64_t s = static_cast<uint64_t>(a) + b;
        return static_cast<uint32_t>(s >= q_ ? s - q_ : s);
    }
    uint32_t minus(uint32_t a) const { return a == 0 ? 0 : static_cast<uint32_t>(q_ - a); }

    void create(int32_t t, uint32_t value) {
        Det& d = det_[t];
        d.epoch = epoch_;
        d.root = t;
        d.y = 1;
        d.y_inverse = 1;
        d.value = value;
        d.next = -1;
        d.size = 1;
        d.tail = t;
        d.first_edge = -1;
        d.last_edge = -1;
        d.edges = 0;
        d.charge = value;
        d.full = false;
        created_.push_back(t);
    }

    // `big` takes in `small`, whose factors are scaled by f.
    void merge(int32_t big, int32_t small, uint32_t f, uint32_t f_inverse) {
        Det& a = det_[big];
        const Det b = det_[small];
        for (int32_t t = small; t >= 0; t = det_[t].next) {
            Det& d = det_[t];
            d.root = big;
            d.y = mul(d.y, f);
            d.y_inverse = mul(d.y_inverse, f_inverse);
        }
        a.charge = add(a.charge, mul(b.charge, f));
        a.full = a.full || b.full;
        a.size += b.size;
        det_[a.tail].next = small;
        a.tail = b.tail;
        if (b.edges > 0) {
            if (a.edges == 0)
                a.first_edge = b.first_edge;
            else
                next_edge_[a.last_edge] = b.first_edge;
            a.last_edge = b.last_edge;
            a.edges += b.edges;
        }
    }

    bool grow() {
        if (next_edge_.size() != edge_.size()) next_edge_.assign(edge_.size(), -1);
        while (true) {
            const uint32_t step = ++stamp_;
            list_.clear();
            for (std::size_t c = 0; c < created_.size(); ++c) {
                const int32_t root = created_[c];
                const Det& r = det_[root];
                if (r.root != root || r.full || r.charge == 0) continue;
                const uint32_t mine = ++stamp_;
                for (int32_t t = root; t >= 0; t = det_[t].next) {
                    for (int64_t k = T.begin[t]; k < T.begin[t + 1]; ++k) {
                        const int32_t e = T.incident[k];
                        State& s = edge_[e];
                        if (s.touched == mine) continue;
                        if (s.epoch != epoch_) {
                            s.epoch = epoch_;
                            s.growth = 0;
                        } else if (s.growth >= 2) {
                            continue;
                        }
                        s.touched = mine;
                        if (s.step != step) {
                            s.step = step;
                            s.inc = 1;
                            list_.push_back(e);
                        } else {
                            s.inc = 2;    // more than two change nothing
                        }
                    }
                }
            }
            if (list_.empty()) return true;
            for (const int32_t e : list_) {
                State& s = edge_[e];
                s.growth = static_cast<uint8_t>(std::min(2, s.growth + s.inc));
                if (s.growth < 2) continue;
                if (!join(e)) return false;
            }
        }
    }

    bool join(int32_t e) {
        const GrowthEdge& edge = T.edges[e];
        const int32_t u = edge.side[0].det;
        const int32_t v = edge.side[1].det;
        if (det_[u].epoch != epoch_) create(u, 0);
        int32_t root = det_[u].root;
        if (v < 0) {
            det_[root].full = true;
        } else {
            if (det_[v].epoch != epoch_) create(v, 0);
            const int32_t other = det_[v].root;
            // The factor of v's side that keeps the relation on this edge: y(v) = gain * y(u).
            const uint32_t want = mul(det_[u].y, edge.gain);
            if (other == root) {
                if (det_[v].y != want) det_[root].full = true;
            } else if (det_[root].size >= det_[other].size) {
                const uint32_t back = mul(det_[u].y_inverse, edge.back);
                merge(root, other, mul(want, det_[v].y_inverse), mul(back, det_[v].y));
            } else {
                const uint32_t mine = mul(det_[v].y, edge.back);
                const uint32_t back = mul(det_[v].y_inverse, edge.gain);
                merge(other, root, mul(mine, det_[u].y_inverse), mul(back, det_[u].y));
                root = other;
            }
        }
        Det& r = det_[root];
        next_edge_[e] = -1;
        if (r.edges == 0)
            r.first_edge = e;
        else
            next_edge_[r.last_edge] = e;
        r.last_edge = e;
        ++r.edges;
        const int64_t cells = static_cast<int64_t>(r.size) * (static_cast<int64_t>(r.edges) + 1);
        large_ = large_ || cells > max_cells_;
        return cells <= max_cells_ || cells <= limit_;
    }

    void use(int32_t e, uint64_t x) {
        if (x == 0 || !T.moves[e]) return;
        const uint32_t* moved = T.moved.data() + static_cast<int64_t>(e) * T.observables;
        for (int64_t o = 0; o < T.observables; ++o) total_[o] = (total_[o] + x * moved[o]) % q_;
    }

    static const Side& side_at(const GrowthEdge& edge, int32_t t) { return edge.side[edge.side[0].det == t ? 0 : 1]; }

    bool solve(int32_t root) {
        const int32_t m = det_[root].size;
        const int32_t n = det_[root].edges;
        if (n == 1) {
            // One edge: its power follows from either end.
            const int32_t e = det_[root].first_edge;
            const Side& s = T.edges[e].side[0];
            use(e, mul(det_[s.det].value, s.inverse));
            return true;
        }
        members_.clear();
        columns_.clear();
        for (int32_t t = root; t >= 0; t = det_[t].next) {
            det_[t].local = static_cast<int32_t>(members_.size());
            members_.push_back(t);
        }
        int32_t walls = 0;
        for (int32_t e = det_[root].first_edge; e >= 0; e = next_edge_[e]) {
            columns_.push_back(e);
            walls += T.edges[e].side[1].det < 0;
        }
        if (n == m - 1 || (n == m && walls == 1)) {
            peel(m, n);
            return true;
        }
        return with_loops(m, n);
    }

    // A tree, with at most one boundary edge: every leaf fixes the power of its edge.
    void peel(int32_t m, int32_t n) {
        degree_.assign(static_cast<std::size_t>(m), 0);
        link_.assign(static_cast<std::size_t>(m), 0);
        for (int32_t j = 0; j < n; ++j) {
            const GrowthEdge& edge = T.edges[columns_[j]];
            for (const Side& s : edge.side) {
                if (s.det < 0) continue;
                const int32_t i = det_[s.det].local;
                ++degree_[i];
                link_[i] ^= j;
            }
        }
        rest_.resize(static_cast<std::size_t>(m));
        for (int32_t i = 0; i < m; ++i) rest_[i] = det_[members_[i]].value;
        for (int32_t start = 0; start < m; ++start) {
            int32_t i = start;
            while (degree_[i] == 1) {
                const int32_t j = link_[i];
                const int32_t e = columns_[j];
                const GrowthEdge& edge = T.edges[e];
                const Side& near = side_at(edge, members_[i]);
                degree_[i] = 0;
                const Side& far = &near == &edge.side[0] ? edge.side[1] : edge.side[0];
                const uint32_t x = mul(static_cast<uint32_t>(rest_[i]), near.inverse);
                use(e, x);
                if (far.det < 0) break;
                i = det_[far.det].local;
                --degree_[i];
                link_[i] ^= j;
                rest_[i] = add(static_cast<uint32_t>(rest_[i]), minus(mul(x, far.coef)));
            }
        }
    }

    int32_t group(int32_t i) {
        while (group_[i] != i) {
            group_[i] = group_[group_[i]];
            i = group_[i];
        }
        return i;
    }

    // Pushes the residual r of detector i to its parent and returns the power of the edge used.
    uint32_t push(int32_t i, uint32_t r, uint32_t& passed) const {
        const GrowthEdge& edge = T.edges[columns_[link_[i]]];
        const Side& near = side_at(edge, members_[i]);
        const Side& far = &near == &edge.side[0] ? edge.side[1] : edge.side[0];
        const uint32_t x = mul(r, near.inverse);
        passed = far.det < 0 ? 0 : minus(mul(x, far.coef));
        return x;
    }

    bool with_loops(int32_t m, int32_t n) {
        // The pivots, by Kruskal's algorithm. A tree is closed once it has a boundary edge.
        // Without a relation in the cluster an edge can also close a tree by a loop of gain
        // other than 1. The factors of the detectors tell: while every loop agrees with them
        // the only edges that break the relation are boundary edges.
        const std::size_t size = static_cast<std::size_t>(m);
        group_.resize(size);
        closed_.assign(size, 0);
        wall_.assign(size, -1);
        head_.assign(size, -1);
        chain_.resize(static_cast<std::size_t>(2 * n));
        pivot_.assign(static_cast<std::size_t>(n), 0);
        for (int32_t i = 0; i < m; ++i) group_[i] = i;
        free_.clear();
        for (int32_t j = 0; j < n; ++j) {
            const GrowthEdge& edge = T.edges[columns_[j]];
            const int32_t u = edge.side[0].det;
            const int32_t a = det_[u].local;
            const int32_t ga = group(a);
            if (edge.side[1].det < 0) {
                if (closed_[ga]) {
                    free_.push_back(j);
                    continue;
                }
                closed_[ga] = 1;
                wall_[a] = j;
                pivot_[j] = 1;
                continue;
            }
            const int32_t v = edge.side[1].det;
            if (det_[v].y != mul(det_[u].y, edge.gain)) return false;
            const int32_t b = det_[v].local;
            const int32_t gb = group(b);
            if (ga == gb || (closed_[ga] && closed_[gb])) {
                free_.push_back(j);
                continue;
            }
            group_[gb] = ga;
            closed_[ga] |= closed_[gb];
            pivot_[j] = 1;
            chain_[2 * j] = head_[a];
            head_[a] = 2 * j;
            chain_[2 * j + 1] = head_[b];
            head_[b] = 2 * j + 1;
        }
        // Each tree hangs from its boundary edge, or from its first detector.
        parent_.assign(size, -2);
        depth_.resize(size);
        link_.resize(size);
        order_.clear();
        auto hang = [&](int32_t top) {
            parent_[top] = -1;
            depth_[top] = 0;
            link_[top] = wall_[top];
            std::size_t at = order_.size();
            order_.push_back(top);
            for (; at < order_.size(); ++at) {
                const int32_t i = order_[at];
                for (int32_t h = head_[i]; h >= 0; h = chain_[h]) {
                    const int32_t j = h >> 1;
                    const int32_t k = det_[T.edges[columns_[j]].side[(h & 1) ^ 1].det].local;
                    if (k == parent_[i]) continue;
                    parent_[k] = i;
                    depth_[k] = depth_[i] + 1;
                    link_[k] = j;
                    order_.push_back(k);
                }
            }
        };
        for (int32_t i = 0; i < m; ++i)
            if (wall_[i] >= 0) hang(i);
        for (int32_t i = 0; i < m; ++i)
            if (parent_[i] == -2) hang(i);

        // The first solution: the syndrome pushed up the trees.
        x_.assign(static_cast<std::size_t>(n), 0);
        rest_.resize(size);
        int64_t fired = 0;
        for (int32_t i = 0; i < m; ++i) {
            rest_[i] = det_[members_[i]].value;
            fired += rest_[i] != 0;
        }
        int64_t weight = 0;
        for (std::size_t at = order_.size(); at-- > 0;) {
            const int32_t i = order_[at];
            if (rest_[i] == 0 || link_[i] < 0) continue;
            uint32_t passed;
            const uint32_t x = push(i, static_cast<uint32_t>(rest_[i]), passed);
            x_[link_[i]] = x;
            ++weight;
            if (parent_[i] >= 0) rest_[parent_[i]] = add(static_cast<uint32_t>(rest_[parent_[i]]), passed);
        }
        // An edge takes at most two detectors, so no solution is lighter than this.
        const int64_t least = (fired + 1) / 2;
        if (weight > least) lighten(n, weight, least);
        for (int32_t j = 0; j < n; ++j) use(columns_[j], x_[j]);
        return true;
    }

    // The kernel row of free column f: 1 there, and minus the powers that make up its edge.
    void kernel_row(int32_t f) {
        row_col_.push_back(f);
        row_val_.push_back(1);
        const GrowthEdge& edge = T.edges[columns_[f]];
        int32_t i = det_[edge.side[0].det].local;
        uint32_t r = edge.side[0].coef;
        int32_t k = edge.side[1].det < 0 ? -1 : det_[edge.side[1].det].local;
        uint32_t s = edge.side[1].coef;
        auto climb = [&](int32_t& at, uint32_t& rest) {
            uint32_t passed;
            const uint32_t x = push(at, rest, passed);
            row_col_.push_back(link_[at]);
            row_val_.push_back(minus(x));
            at = parent_[at];
            rest = passed;
        };
        while (k >= 0) {
            if (i == k) {
                r = add(r, s);
                break;
            }
            if (i < 0) {
                std::swap(i, k);
                std::swap(r, s);
                break;
            }
            if (depth_[i] >= depth_[k])
                climb(i, r);
            else
                climb(k, s);
        }
        while (i >= 0 && r != 0 && link_[i] >= 0) climb(i, r);
    }

    void add_row(int32_t k, uint64_t times, int64_t& weight) {
        for (int32_t p = row_begin_[k]; p < row_begin_[k + 1]; ++p) {
            uint64_t& x = x_[row_col_[p]];
            const uint64_t to = times == 1 ? add(static_cast<uint32_t>(x), row_val_[p]) : (x + times * row_val_[p]) % q_;
            weight += static_cast<int64_t>(to != 0) - static_cast<int64_t>(x != 0);
            x = to;
        }
    }

    void lighten(int32_t n, int64_t weight, int64_t least) {
        const int32_t rows = static_cast<int32_t>(free_.size());
        if (rows == 0) return;
        row_begin_.clear();
        row_col_.clear();
        row_val_.clear();
        for (const int32_t f : free_) {
            row_begin_.push_back(static_cast<int32_t>(row_col_.size()));
            kernel_row(f);
        }
        row_begin_.push_back(static_cast<int32_t>(row_col_.size()));
        bool all = true;
        int64_t total = 1;
        for (int32_t k = 0; k < rows && all; ++k) {
            total *= static_cast<int64_t>(q_);
            all = total <= cap_;
        }
        if (all)
            try_all(n, rows, weight, least);
        else
            descend(rows, weight);
    }

    // The first multiple of row k that leaves x lightest, and that weight in place of `weight`. A
    // multiple other than 0 fills every column of the row where x is 0, and empties those where it
    // is -x over the row's entry. `factor_inverse_` holds the inverses of the entries, and q <= cap.
    uint32_t best_multiple(int32_t k, int64_t& weight) {
        const int32_t begin = row_begin_[k];
        const int32_t end = row_begin_[k + 1];
        if (emptied_.size() < q_) emptied_.assign(static_cast<std::size_t>(q_), 0);
        steps_.clear();
        int64_t filled = 0;
        for (int32_t p = begin; p < end; ++p) {
            const uint32_t x = static_cast<uint32_t>(x_[row_col_[p]]);
            if (x == 0) {
                ++filled;
                continue;
            }
            const uint32_t times = mul(minus(x), factor_inverse_[p - begin]);
            ++emptied_[times];
            steps_.push_back(times);
        }
        int64_t gain = filled;
        uint32_t best = 0;
        for (const uint64_t times : steps_) {
            const int64_t here = emptied_[times];
            if (here > gain || (here == gain && best != 0 && times < best)) {
                gain = here;
                best = static_cast<uint32_t>(times);
            }
        }
        for (const uint64_t times : steps_) emptied_[times] = 0;
        weight -= gain - filled;
        return best;
    }

    // Every combination of the rows of each part, in lexicographic order; the first lightest stays.
    void try_all(int32_t n, int32_t rows, int64_t weight, int64_t least) {
        // Rows that share a column belong together.
        part_.resize(static_cast<std::size_t>(rows));
        head_.assign(static_cast<std::size_t>(n), -1);
        for (int32_t k = 0; k < rows; ++k) part_[k] = k;
        auto top = [&](int32_t k) {
            while (part_[k] != k) k = part_[k] = part_[part_[k]];
            return k;
        };
        for (int32_t k = 0; k < rows; ++k) {
            for (int32_t p = row_begin_[k]; p < row_begin_[k + 1]; ++p) {
                int32_t& owner = head_[row_col_[p]];
                if (owner < 0) {
                    owner = k;
                } else {
                    const int32_t a = top(owner), b = top(k);
                    if (a != b) part_[std::max(a, b)] = std::min(a, b);
                }
            }
        }
        for (int32_t first = 0; first < rows && weight > least; ++first) {
            if (top(first) != first) continue;
            order_.clear();
            for (int32_t k = first; k < rows; ++k)
                if (top(k) == first) order_.push_back(k);
            const std::size_t size = order_.size();
            digits_.assign(size, 0);
            best_.assign(size, 0);
            // The last row is not stepped through: `best_multiple` gives its best multiple.
            const std::size_t outer = size - 1;
            const int32_t inner = order_[outer];
            factor_inverse_.clear();
            for (int32_t p = row_begin_[inner]; p < row_begin_[inner + 1]; ++p)
                factor_inverse_.push_back(row_val_[p] == 1 ? 1 : inverse_mod(row_val_[p], T.q));
            int64_t lightest = weight;
            while (true) {
                int64_t to = weight;
                const uint32_t times = best_multiple(inner, to);
                if (to < lightest) {
                    lightest = to;
                    for (std::size_t k = 0; k < outer; ++k) best_[k] = static_cast<uint64_t>(digits_[k]);
                    best_[outer] = times;
                    if (lightest <= least) break;
                }
                std::size_t at = outer;
                while (at > 0) {
                    --at;
                    add_row(order_[at], 1, weight);
                    if (static_cast<uint64_t>(++digits_[at]) < q_) break;
                    digits_[at] = 0;
                    if (at == 0) at = size;    // every combination was tried
                    if (at == size) break;
                }
                if (outer == 0 || at == size) break;
            }
            for (std::size_t k = 0; k < size; ++k) {
                const uint64_t to = (best_[k] + q_ - static_cast<uint64_t>(digits_[k])) % q_;
                if (to != 0) add_row(order_[k], to, weight);
            }
        }
    }

    // The greedy descent of `_min_weight_from_rref`: for each row the multiples that zero an
    // entry of x, in increasing order, listed again after every step that lowers the weight.
    void descend(int32_t rows, int64_t weight) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (int32_t k = 0; k < rows; ++k) {
                const int32_t begin = row_begin_[k];
                const int32_t end = row_begin_[k + 1];
                factor_inverse_.clear();
                for (int32_t p = begin; p < end; ++p)
                    factor_inverse_.push_back(row_val_[p] == 1 ? 1 : inverse_mod(row_val_[p], T.q));
                uint64_t last = 0;
                while (true) {
                    steps_.clear();
                    for (int32_t p = begin; p < end; ++p) {
                        const uint32_t x = static_cast<uint32_t>(x_[row_col_[p]]);
                        if (x != 0) steps_.push_back(mul(minus(x), factor_inverse_[p - begin]));
                    }
                    std::sort(steps_.begin(), steps_.end());
                    bool accepted = false;
                    for (std::size_t c = 0; c < steps_.size() && !accepted; ++c) {
                        const uint64_t times = steps_[c];
                        if (times <= last || (c > 0 && times == steps_[c - 1])) continue;
                        int64_t to = weight;
                        for (int32_t p = begin; p < end; ++p) {
                            const uint64_t x = x_[row_col_[p]];
                            to += static_cast<int64_t>((x + times * row_val_[p]) % q_ != 0) - static_cast<int64_t>(x != 0);
                        }
                        if (to >= weight) continue;
                        add_row(k, times, weight);
                        improved = accepted = true;
                        last = times;
                    }
                    if (!accepted) break;
                }
            }
        }
    }
};

// Decodes sparse syndromes (`_decode_batch`'s shot_ptr, defect_det, defect_val). The shots it leaves
// are listed in `rest`, with their rows of `out` untouched, and counted in the result. `large` says
// which of the others had a cluster above `max_cells`.
int64_t decode_growth(const GrowthTables& tables, I64In1 shot_ptr, I64In1 defect_det, I64In1 defect_val,
                      int64_t max_cells, int64_t limit, int64_t cap, I64Out2 out, I64Out1 rest, BoolOut1 large) {
    const int64_t shots = static_cast<int64_t>(shot_ptr.shape(0)) - 1;
    const int64_t size = static_cast<int64_t>(defect_det.shape(0));
    if (shots < 0 || static_cast<int64_t>(defect_val.shape(0)) != size || static_cast<int64_t>(out.shape(0)) != shots ||
        static_cast<int64_t>(out.shape(1)) != tables.observables || static_cast<int64_t>(rest.shape(0)) < shots ||
        static_cast<int64_t>(large.shape(0)) < shots)
        throw std::invalid_argument("decode_growth: arrays of the wrong shape");
    const int64_t* ptr = shot_ptr.data();
    if (ptr[0] != 0 || ptr[shots] != size) throw std::invalid_argument("decode_growth: shot_ptr does not match");
    for (int64_t s = 0; s < shots; ++s)
        if (ptr[s + 1] < ptr[s]) throw std::invalid_argument("decode_growth: shot_ptr does not match");
    for (int64_t k = 0; k < size; ++k)
        if (defect_det.data()[k] < 0 || defect_det.data()[k] >= tables.detectors)
            throw std::invalid_argument("decode_growth: a detector past the tables");
    nb::gil_scoped_release release;
    Grower grower(tables, max_cells, limit, cap);
    const int64_t q = tables.q;
    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        grower.begin();
        for (int64_t k = ptr[s]; k < ptr[s + 1]; ++k) {
            int64_t v = defect_val.data()[k];
            if (v < 0 || v >= q) v = (v % q + q) % q;
            if (v != 0) grower.fire(static_cast<int32_t>(defect_det.data()[k]), static_cast<uint32_t>(v));
        }
        if (grower.decode(out.data() + s * tables.observables))
            large.data()[s] = grower.large();
        else
            rest.data()[left++] = s;
    }
    return left;
}

// The non-zero entries mod q of a dense batch, in CSR form (`_dense_to_sparse`).
struct Sparse {
    std::vector<int64_t> ptr, det, val;
};

template <class V>
void scan(const V* rows, int64_t shots, int64_t nd, int64_t q, Sparse& out) {
    constexpr int64_t kChunk = 64 / static_cast<int64_t>(sizeof(V));
    out.ptr.push_back(0);
    for (int64_t s = 0; s < shots; ++s) {
        const V* row = rows + s * nd;
        auto take = [&](int64_t t) {
            if (row[t] == 0) return;
            const int64_t v = static_cast<int64_t>(row[t]);
            const int64_t r = v > 0 && v < q ? v : (v % q + q) % q;
            if (r == 0) return;
            out.det.push_back(t);
            out.val.push_back(r);
        };
        int64_t t = 0;
        for (; t + kChunk <= nd; t += kChunk) {
            V any = 0;
            for (int64_t k = 0; k < kChunk; ++k) any = static_cast<V>(any | row[t + k]);
            if (any != 0)
                for (int64_t k = 0; k < kChunk; ++k) take(t + k);
        }
        for (; t < nd; ++t) take(t);
        out.ptr.push_back(static_cast<int64_t>(out.det.size()));
    }
}

using Owned = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig>;

Owned owned(std::vector<int64_t>&& values) {
    auto held = std::make_unique<std::vector<int64_t>>(std::move(values));
    std::vector<int64_t>* p = held.get();
    nb::capsule owner(p, [](void* q) noexcept { delete static_cast<std::vector<int64_t>*>(q); });
    held.release();
    return Owned(p->data(), {p->size()}, owner);
}

nb::tuple fired_detectors(nb::ndarray<nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu> rows, int64_t q) {
    if (q < 2) throw std::invalid_argument("fired_detectors: q must be at least 2");
    const int64_t shots = static_cast<int64_t>(rows.shape(0));
    const int64_t nd = static_cast<int64_t>(rows.shape(1));
    const nb::dlpack::dtype type = rows.dtype();
    const void* data = rows.data();
    const bool is_signed = type.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int);
    if (!is_signed && type.code != static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) &&
        type.code != static_cast<uint8_t>(nb::dlpack::dtype_code::Bool))
        throw std::invalid_argument("fired_detectors: an integer or boolean array is needed");
    Sparse out;
    {
        nb::gil_scoped_release release;
        out.ptr.reserve(static_cast<std::size_t>(shots) + 1);
        switch (type.bits) {
            case 8:
                if (is_signed) scan(static_cast<const int8_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint8_t*>(data), shots, nd, q, out);
                break;
            case 16:
                if (is_signed) scan(static_cast<const int16_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint16_t*>(data), shots, nd, q, out);
                break;
            case 32:
                if (is_signed) scan(static_cast<const int32_t*>(data), shots, nd, q, out);
                else scan(static_cast<const uint32_t*>(data), shots, nd, q, out);
                break;
            default:    // uint64 values wrap to int64, as NumPy's conversion does
                scan(static_cast<const int64_t*>(data), shots, nd, q, out);
        }
    }
    return nb::make_tuple(owned(std::move(out.ptr)), owned(std::move(out.det)), owned(std::move(out.val)));
}

}  // namespace

namespace sdim_native {

void bind_decode_growth(nb::module_& m) {
    nb::class_<GrowthTables>(m, "GrowthTables");
    m.def("growth_tables", &growth_tables, "q"_a, "det_ptr"_a.noconvert(), "det_edge"_a.noconvert(),
          "edge_ptr"_a.noconvert(), "edge_det"_a.noconvert(), "edge_coef"_a.noconvert(), "edge_obs"_a.noconvert(),
          "The tables of decode_growth for shepherd's union_find decoder, or None when an edge touches more than "
          "two detectors.");
    m.def("decode_growth", &decode_growth, "tables"_a, "shot_ptr"_a.noconvert(), "defect_det"_a.noconvert(),
          "defect_val"_a.noconvert(), "max_cells"_a, "limit"_a, "cap"_a, "out"_a.noconvert(), "rest"_a.noconvert(),
          "large"_a.noconvert(),
          "shepherd's union-find kernel `_decode_batch`, with the same predictions; returns the number of shots "
          "left to that kernel.");
    m.def("fired_detectors", &fired_detectors, "rows"_a.noconvert(), "q"_a,
          "(shot_ptr, detector, value) of the entries of a C-contiguous integer array that are not 0 mod q.");
}

}  // namespace sdim_native
