// Exact minimum-weight matching of a shot's fired detectors, for shepherd's default "pymatching"
// decoder at q = 2 (`_decode_certified` in pymatching_binarized_qudit_syndromes.py).
//
// `decode_match` solves one linear program per shot, by the primal-dual method of Edmonds: each
// event x has a dual y(x), each blossom a radius, and
//     y(x) + y(z) - 2 * (radii of the blossoms that hold both) <= dist(x, z),    y(x) <= m1(x),
// with m1(x) the distance to the boundary. The events start with half the distance to the nearest
// one. Each event that is left without a partner then grows one tree of tight edges until it
// reaches the boundary or another event that can change its partner. All of this is in int64
// with doubled weights: the events of a tree have duals of one parity, as tight edges of even
// length join them, so half of an even slack is an integer.
//
// `MatchTables` lists the nodes around each node in order of distance (the balls of
// `_certify.tables`). An event x reads its list only up to the distance 2 * y(x): of two events that
// are not known to each other the one with the larger dual has read past the sum of both, so the
// pair is not tight. An event that needs more than its list gets a longer one, which is kept.
//
// The matching itself is not needed. By complementary slackness every correction of minimum
// weight uses tight pairs and tight boundary paths only. When the observables of these tight
// edges are the differences of one mask per event in each connected component, with one mask for
// the component's boundary, every perfect matching of the component moves the same observables, and
// so does the correction that PyMatching finds, whichever it is. A shot where this fails is
// left to PyMatching.
//
// The method is that of J. Edmonds, "Paths, trees, and flowers" (1965). Growing regions around
// detection events is due to O. Higgott and C. Gidney, "Sparse Blossom" (arXiv:2303.15933).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr int64_t kInf = int64_t(1) << 50;       // `_certify._INF`
constexpr int64_t kFar = int64_t(1) << 40;       // no sum of a shot's lengths below it overflows
constexpr int64_t kFarthest = int64_t(1) << 30;  // the longest distance of a list
constexpr int64_t kMaxEvents = 8192;             // the most events of a shot that is tried
constexpr int32_t kLevels = 3;                   // a longer list has up to 48 * 4^level nodes
constexpr std::size_t kLongest = std::size_t(1) << 22;    // the most entries of the longer lists
constexpr uint64_t kPackMul = 0x0102040810204080ULL;

using U64In2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64Out2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Why a shot is left to PyMatching (`weights` of decode_match).
constexpr int64_t kNoPartner = -1;    // an event without a boundary or a partner, or a search too long
constexpr int64_t kPastLists = -2;    // a dual that reaches past the longest lists
constexpr int64_t kAmbiguous = -3;    // tight edges whose observables do not agree
constexpr int64_t kTooLarge = -4;     // too many events, or tables that cannot be used

struct Entry {
    uint32_t node;
    uint32_t dist;     // twice the distance
};

struct Node {
    int64_t m1;        // twice the distance to the boundary
    int64_t reach;     // every node that is not listed is at least half this far away
    uint64_t label;    // the observables of a shortest path to the boundary
    uint64_t p;        // with a coboundary: a path from x to y moves p(x) ^ p(y)
    int64_t begin;     // the node's part of `near`
    int32_t size;
    bool tie;          // paths of length m1 may differ in their observables
};

struct Arc {
    int32_t node;
    uint32_t dist;     // twice the weight
    uint64_t mask;
};

// Longer lists for the nodes that needed them. A call borrows one and gives it back.
struct Longer {
    struct List {
        int64_t begin = 0;
        int64_t reach = 0;
        int32_t size = 0;
        int32_t level = 0;
    };
    std::vector<List> lists;
    std::vector<Entry> near;
    std::vector<uint64_t> labels;
    std::vector<int64_t> dist;
    std::vector<uint64_t> label;
    std::vector<int32_t> touched;
    std::vector<std::pair<int64_t, int32_t>> heap;
};

struct MatchTables {
    int64_t n = 0;
    int64_t cycle = 0;    // twice a pair's distance has to stay below this for one label
    bool coboundary = true;
    bool usable = false;
    std::vector<Node> nodes;
    std::vector<Entry> near;
    std::vector<uint64_t> labels;    // those of `near`, without a coboundary
    std::vector<int64_t> arc_start;
    std::vector<Arc> arcs;
    mutable std::mutex lock;
    mutable std::vector<std::unique_ptr<Longer>> spare;

    std::unique_ptr<Longer> borrow() const {
        std::lock_guard<std::mutex> guard(lock);
        if (spare.empty()) return std::make_unique<Longer>();
        auto out = std::move(spare.back());
        spare.pop_back();
        return out;
    }
    void give_back(std::unique_ptr<Longer> longer) const {
        std::lock_guard<std::mutex> guard(lock);
        if (spare.size() < 4) spare.push_back(std::move(longer));
    }
};

MatchTables* make_tables(int64_t n, I64In2 wide, I64In1 ball_ptr, I64In1 ball_node, I64In1 ball_dist,
                         I64In1 radius, int64_t cycle, U64In1 p, U64In1 to_boundary, I64In1 wint, U64In1 masks,
                         I64In1 adj_start, I64In1 adj_other, I64In1 adj_edge) {
    const int64_t entries = static_cast<int64_t>(ball_node.shape(0));
    const int64_t edges = static_cast<int64_t>(wint.shape(0));
    const int64_t arcs = static_cast<int64_t>(adj_other.shape(0));
    if (n < 0 || static_cast<int64_t>(wide.shape(0)) != n || wide.shape(1) < 3 ||
        static_cast<int64_t>(ball_ptr.shape(0)) != n + 1 || static_cast<int64_t>(ball_dist.shape(0)) != entries ||
        static_cast<int64_t>(radius.shape(0)) != n || static_cast<int64_t>(p.shape(0)) != n ||
        static_cast<int64_t>(to_boundary.shape(0)) != n || static_cast<int64_t>(masks.shape(0)) != edges ||
        static_cast<int64_t>(adj_start.shape(0)) < n + 1 || static_cast<int64_t>(adj_edge.shape(0)) != arcs)
        throw std::invalid_argument("match_tables: arrays of the wrong shape");
    const int64_t* bp = ball_ptr.data();
    const int64_t* bn = ball_node.data();
    const int64_t* bd = ball_dist.data();
    const int64_t* as = adj_start.data();
    const int64_t* ao = adj_other.data();
    const int64_t* ae = adj_edge.data();
    if (bp[0] != 0 || bp[n] != entries || as[0] != 0 || as[n] > arcs)
        throw std::invalid_argument("match_tables: the row pointers do not match");
    for (int64_t x = 0; x < n; ++x)
        if (bp[x + 1] < bp[x] || as[x + 1] < as[x])
            throw std::invalid_argument("match_tables: the row pointers do not match");
    for (int64_t e = 0; e < entries; ++e)
        if (bn[e] < 0 || bn[e] >= n) throw std::invalid_argument("match_tables: a ball lists a node past the tables");
    for (int64_t a = 0; a < arcs; ++a)
        if (ao[a] >= n || ae[a] < 0 || ae[a] >= edges)
            throw std::invalid_argument("match_tables: an edge past the tables");

    auto out = std::make_unique<MatchTables>();
    out->n = n;
    out->cycle = cycle;
    out->coboundary = cycle >= kInf;
    if (n >= (int64_t(1) << 31)) return out.release();
    for (int64_t e = 0; e < edges; ++e)
        if (wint.data()[e] <= 0 || wint.data()[e] >= kFarthest) return out.release();
    for (int64_t e = 0; e < entries; ++e)
        if (bd[e] < 0 || bd[e] >= kFarthest) return out.release();

    out->arc_start.resize(static_cast<std::size_t>(n) + 1);
    out->arcs.reserve(static_cast<std::size_t>(arcs));
    for (int64_t x = 0; x < n; ++x) {
        out->arc_start[x] = static_cast<int64_t>(out->arcs.size());
        for (int64_t a = as[x]; a < as[x + 1]; ++a)
            if (ao[a] >= 0)
                out->arcs.push_back({static_cast<int32_t>(ao[a]), static_cast<uint32_t>(2 * wint.data()[ae[a]]),
                                     masks.data()[ae[a]]});
    }
    out->arc_start[n] = static_cast<int64_t>(out->arcs.size());

    const int64_t cols = static_cast<int64_t>(wide.shape(1));
    auto m1 = [&](int64_t x) { return wide.data()[x * cols]; };
    std::vector<uint64_t> label(static_cast<std::size_t>(n), 0);
    std::vector<int64_t> dist(static_cast<std::size_t>(n), -1);
    out->near.reserve(static_cast<std::size_t>(entries));
    if (!out->coboundary) out->labels.reserve(static_cast<std::size_t>(entries));
    out->nodes.resize(static_cast<std::size_t>(n));
    for (int64_t x = 0; x < n; ++x) {
        const int64_t begin = static_cast<int64_t>(out->near.size());
        const int64_t r = radius.data()[x];
        for (int64_t e = bp[x]; e < bp[x + 1]; ++e) {
            const int64_t y = bn[e];
            if (e > bp[x] && bd[e] < bd[e - 1])
                throw std::invalid_argument("match_tables: a ball that is not in order of distance");
            if (!out->coboundary) {
                // A node before y in the ball is the last one of a shortest path to y.
                bool found = y == x;
                uint64_t mask = 0;
                for (int64_t a = out->arc_start[y]; a < out->arc_start[y + 1] && !found; ++a) {
                    const Arc& arc = out->arcs[a];
                    if (dist[arc.node] < 0 || dist[arc.node] + arc.dist != 2 * bd[e]) continue;
                    mask = label[arc.node] ^ arc.mask;
                    found = true;
                }
                if (!found) throw std::invalid_argument("match_tables: a ball without shortest paths");
                label[y] = mask;
                dist[y] = 2 * bd[e];
            }
            // Two paths to the boundary are shorter than the path between a pair left out here,
            // and the ball holds only some of the nodes at the distance r.
            if (y == x || bd[e] >= r || bd[e] > m1(x) + m1(y)) continue;
            out->near.push_back({static_cast<uint32_t>(y), static_cast<uint32_t>(2 * bd[e])});
            if (!out->coboundary) out->labels.push_back(label[y]);
        }
        if (!out->coboundary)
            for (int64_t e = bp[x]; e < bp[x + 1]; ++e) dist[bn[e]] = -1;
        out->nodes[x] = {2 * std::min(m1(x), kInf), 2 * std::min(r, kInf), to_boundary.data()[x], p.data()[x], begin,
                         static_cast<int32_t>(static_cast<int64_t>(out->near.size()) - begin),
                         wide.data()[x * cols + 1] <= m1(x)};
    }
    out->usable = true;
    return out.release();
}

class Matcher {
  public:
    explicit Matcher(const MatchTables& tables)
        : T(tables), fired_(static_cast<std::size_t>(tables.n / 64 + 1), 0),
          slot_(static_cast<std::size_t>(tables.n), 0), longer_(tables.borrow()) {}
    ~Matcher() { T.give_back(std::move(longer_)); }
    Matcher(const Matcher&) = delete;
    Matcher& operator=(const Matcher&) = delete;

    // The prediction of the events ev[0 .. k), or false when it is left to PyMatching. `weight`
    // is then twice the minimum weight.
    bool solve(int32_t k, const int32_t* ev, uint64_t& mask, int64_t& weight) {
        if (k == 0) {
            mask = 0;
            weight = 0;
            return true;
        }
        if (k <= 2 && few(k, ev, mask, weight)) return true;
        if (static_cast<std::size_t>(k) > vertices_.size()) grow_to(k);
        k_ = k;
        ev_ = ev;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t x = ev[i];
            fired_[x >> 6] |= uint64_t(1) << (x & 63);
            slot_[x] = static_cast<int16_t>(i);
        }
        weight = match();
        if (weight >= 0 && !prediction(mask)) weight = kAmbiguous;
        for (int32_t i = 0; i < k; ++i) fired_[ev[i] >> 6] = 0;
        return weight >= 0;
    }

  private:
    static constexpr int32_t kNone = -1;
    static constexpr int32_t kBoundary = -2;
    static constexpr int8_t kFree = 0, kOuter = 1, kInner = 2, kInside = 3;

    struct Link {
        int64_t dist;
        uint64_t label;
        int32_t j;
        int32_t next;
    };
    struct Vertex {
        int64_t y;
        int64_t m1;
        int64_t reach;           // every event that is not linked is at least this far away
        const Entry* at;         // the part of its list that it has not read
        const Entry* end;
        const uint64_t* label;   // the label of `at`, without a coboundary
        int32_t links;           // the last link found, or -1
        int32_t top;             // the outermost blossom that holds it, or itself
        int32_t level;           // 0 with its own list, then the level of the longer one
    };
    struct Edge {
        int32_t from, to;      // events
    };
    struct Blossom {
        int32_t child, children;    // its part of child_ and ring_
        int32_t begin, end;         // its part of held_
        int64_t radius;
    };

    const MatchTables& T;
    std::vector<uint64_t> fired_;
    std::vector<int16_t> slot_;
    std::unique_ptr<Longer> longer_;
    int32_t k_ = 0;
    const int32_t* ev_ = nullptr;
    std::vector<Vertex> vertices_;
    std::vector<Link> links_;
    // By event, then by blossom: the matched edge (from inside, to outside), the edge to the
    // parent of an inner one, the state in the tree, and a mark of the walks to the root.
    std::vector<Edge> mate_, up_;
    std::vector<int8_t> state_;
    std::vector<int32_t> mark_;
    int32_t walk_ = 0;
    std::vector<Blossom> blossoms_;
    std::vector<int32_t> child_, held_, tree_, path_;
    std::vector<Edge> ring_;    // the edge from each child of a blossom to the next one
    std::vector<int32_t> root_;
    std::vector<uint64_t> phase_, wall_;
    std::vector<int8_t> odd_, walled_;
    int64_t total_ = 0;

    void grow_to(int32_t k) {
        const std::size_t size = static_cast<std::size_t>(k) + 64;
        vertices_.resize(size);
        root_.resize(size);
        phase_.resize(size);
        wall_.resize(size);
        odd_.resize(size);
        walled_.resize(size);
    }

    // One or two events, when the first one's list settles it.
    bool few(int32_t k, const int32_t* ev, uint64_t& mask, int64_t& weight) const {
        const Node& x = T.nodes[ev[0]];
        if (k == 1) {
            if (x.tie || x.m1 >= kFar) return false;
            mask = x.label;
            weight = x.m1;
            return true;
        }
        const Node& z = T.nodes[ev[1]];
        const int64_t apart = x.m1 + z.m1;
        const Entry* at = T.near.data() + x.begin;
        const uint32_t other = static_cast<uint32_t>(ev[1]);
        for (int32_t e = 0; e < x.size; ++e) {
            if (at[e].node != other) continue;
            const int64_t dist = at[e].dist;
            if (dist >= apart || dist >= T.cycle) return false;
            mask = T.coboundary ? x.p ^ z.p : T.labels[x.begin + e];
            weight = dist;
            return true;
        }
        // The list leaves out a pair further apart than two paths to the boundary.
        if (x.reach <= apart || x.tie || z.tie || apart >= kFar) return false;
        mask = x.label ^ z.label;
        weight = apart;
        return true;
    }

    int64_t match() {
        start();
        for (int32_t i = 0; i < k_; ++i) {
            if (mate_[i].to != kNone) continue;
            const int64_t failed = search(i);
            if (failed != 0) return failed;
        }
        // A pair at the distance 2 * y may be tight as well.
        for (int32_t i = 0; i < k_; ++i)
            while (2 * vertices_[i].y >= vertices_[i].reach)
                if (!read(i)) return kPastLists;
        return total_;
    }

    // Reads the nodes at the next distance of event i's list and links the events among them,
    // or false at the end of the longest list.
    bool read(int32_t i) {
        Vertex& v = vertices_[i];
        if (v.at == v.end && !lengthen(i)) return false;
        if (v.at == v.end) return true;
        const int64_t dist = v.at->dist;
        do {
            const uint32_t y = v.at->node;
            if ((fired_[y >> 6] >> (y & 63)) & 1u) {
                const int32_t j = slot_[y];
                Vertex& w = vertices_[j];
                // An event that has read past this distance has made the link.
                if (w.reach <= dist) {
                    const uint64_t label = T.coboundary ? T.nodes[ev_[i]].p ^ T.nodes[y].p : *v.label;
                    links_.push_back({dist, label, j, v.links});
                    v.links = static_cast<int32_t>(links_.size()) - 1;
                    links_.push_back({dist, label, i, w.links});
                    w.links = static_cast<int32_t>(links_.size()) - 1;
                }
            }
            ++v.at;
            if (!T.coboundary) ++v.label;
        } while (v.at != v.end && v.at->dist == dist);
        v.reach = v.at != v.end ? v.at->dist : last_reach(i);
        return true;
    }

    int64_t last_reach(int32_t i) const {
        return vertices_[i].level == 0 ? T.nodes[ev_[i]].reach : longer_->lists[ev_[i]].reach;
    }

    // Goes on with the next longer list of event i, from the distance that it has read.
    bool lengthen(int32_t i) {
        Vertex& v = vertices_[i];
        if (v.level >= kLevels) return false;
        const int32_t x = ev_[i];
        if (longer_->lists.empty()) longer_->lists.resize(static_cast<std::size_t>(T.n));
        if (longer_->lists[x].level <= v.level) {
            // Making a list moves the others.
            const Entry* old = longer_->near.data();
            const uint64_t* old_label = longer_->labels.data();
            make_longer(x, v.level + 1);
            for (int32_t j = 0; j < k_; ++j) {
                Vertex& w = vertices_[j];
                if (w.level == 0 || j == i) continue;
                w.at = longer_->near.data() + (w.at - old);
                w.end = longer_->near.data() + (w.end - old);
                if (!T.coboundary) w.label = longer_->labels.data() + (w.label - old_label);
            }
        }
        const Longer::List& list = longer_->lists[x];
        const Entry* begin = longer_->near.data() + list.begin;
        v.level = list.level;
        v.end = begin + list.size;
        v.at = std::partition_point(begin, v.end, [&](const Entry& e) { return e.dist < v.reach; });
        if (!T.coboundary) v.label = longer_->labels.data() + list.begin + (v.at - begin);
        v.reach = v.at != v.end ? v.at->dist : list.reach;
        return true;
    }

    // Dijkstra's algorithm from the node x, up to the distance 2 * m1(x), which no dual needs more of.
    void make_longer(int32_t x, int32_t level) {
        Longer& L = *longer_;
        if (L.dist.empty()) {
            L.dist.assign(static_cast<std::size_t>(T.n), -1);
            L.label.assign(static_cast<std::size_t>(T.n), 0);
        }
        const int64_t size = int64_t(48) << (2 * level);
        const int64_t limit = std::min(2 * T.nodes[x].m1, 2 * kFarthest);
        Longer::List list;
        list.begin = static_cast<int64_t>(L.near.size());
        list.level = level;
        list.reach = limit + 1;
        L.heap.clear();
        L.touched.clear();
        L.heap.push_back({0, x});
        L.dist[x] = 0;
        L.label[x] = 0;
        L.touched.push_back(x);
        const auto later = std::greater<std::pair<int64_t, int32_t>>();
        int64_t taken = 0;
        while (!L.heap.empty()) {
            std::pop_heap(L.heap.begin(), L.heap.end(), later);
            const auto [d, y] = L.heap.back();
            L.heap.pop_back();
            if (d != L.dist[y]) continue;
            if (d > limit) break;
            if (taken >= size && d > 0) {
                list.reach = d;
                break;
            }
            ++taken;
            if (y != x && d <= T.nodes[x].m1 + T.nodes[y].m1) {
                L.near.push_back({static_cast<uint32_t>(y), static_cast<uint32_t>(d)});
                if (!T.coboundary) L.labels.push_back(L.label[y]);
            }
            for (int64_t a = T.arc_start[y]; a < T.arc_start[y + 1]; ++a) {
                const Arc& arc = T.arcs[a];
                const int64_t to = d + arc.dist;
                if (L.dist[arc.node] >= 0 && L.dist[arc.node] <= to) continue;
                if (L.dist[arc.node] < 0) L.touched.push_back(arc.node);
                L.dist[arc.node] = to;
                L.label[arc.node] = L.label[y] ^ arc.mask;
                L.heap.push_back({to, arc.node});
                std::push_heap(L.heap.begin(), L.heap.end(), later);
            }
        }
        for (int32_t y : L.touched) L.dist[y] = -1;
        // The nodes at the distance of the first one left out are not all there.
        while (static_cast<int64_t>(L.near.size()) > list.begin && L.near.back().dist >= list.reach) {
            L.near.pop_back();
            if (!T.coboundary) L.labels.pop_back();
        }
        list.size = static_cast<int32_t>(static_cast<int64_t>(L.near.size()) - list.begin);
        L.lists[x] = list;
    }

    // Gives each event half the distance to its nearest one, raises the free ones as far as their
    // links allow, and matches along the tight links.
    void start() {
        const std::size_t k = static_cast<std::size_t>(k_);
        if (longer_->near.size() > kLongest) {
            longer_->near.clear();
            longer_->labels.clear();
            longer_->lists.clear();
        }
        mate_.assign(k, {kNone, kNone});
        up_.assign(k, {kNone, kNone});
        state_.assign(k, kFree);
        mark_.assign(k, 0);
        walk_ = 0;
        blossoms_.clear();
        child_.clear();
        held_.clear();
        ring_.clear();
        links_.clear();
        total_ = 0;
        for (int32_t i = 0; i < k_; ++i) {
            const Node& x = T.nodes[ev_[i]];
            Vertex& v = vertices_[i];
            v.m1 = x.m1;
            v.at = T.near.data() + x.begin;
            v.end = v.at + x.size;
            if (!T.coboundary) v.label = T.labels.data() + x.begin;
            v.reach = x.size ? v.at->dist : x.reach;
            v.links = kNone;
            v.top = i;
            v.level = 0;
        }
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            v.y = v.m1;
            for (int32_t e = v.links; e >= 0; e = links_[e].next) v.y = std::min(v.y, links_[e].dist >> 1);
            while (2 * v.y > v.reach) {
                if (v.at == v.end) {
                    v.y = v.reach >> 1;    // the search goes on from here
                    break;
                }
                const int64_t dist = v.reach;
                const int32_t before = v.links;
                read(i);
                if (v.links != before) v.y = std::min(v.y, dist >> 1);
            }
        }
        for (int32_t i = 0; i < k_; ++i) {
            Vertex& v = vertices_[i];
            if (mate_[i].to == kNone) {
                int64_t top = std::min(v.m1, v.reach >> 1);
                int32_t by = kNone;
                for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                    const Link& l = links_[e];
                    const int64_t room = l.dist - vertices_[l.j].y;
                    if (room < top || (room == top && mate_[l.j].to == kNone)) {
                        top = room;
                        by = l.j;
                    }
                }
                v.y = top;
                if (by != kNone && mate_[by].to == kNone) {
                    mate_[i] = {i, by};
                    mate_[by] = {by, i};
                } else if (top == v.m1) {
                    mate_[i] = {i, kBoundary};
                }
            }
            total_ += v.y;
        }
    }

    template <class F>
    void each_event(int32_t b, F&& f) {
        if (b < k_) {
            f(b);
            return;
        }
        const Blossom& B = blossoms_[b - k_];
        for (int32_t q = B.begin; q < B.end; ++q) f(held_[q]);
    }

    void enter(int32_t b, int8_t state) {
        state_[b] = state;
        tree_.push_back(b);
    }

    // Grows the tree of the unmatched event (or blossom) that holds `event`. Returns 0, or why the
    // shot is left to PyMatching.
    int64_t search(int32_t event) {
        tree_.clear();
        enter(vertices_[event].top, kOuter);
        int64_t work = 0;
        const int64_t limit = 4096 + 512 * static_cast<int64_t>(k_);
        while (true) {
            int64_t least = kInf;
            Edge at{kNone, kNone};
            bool past = false;
            for (std::size_t t = 0; t < tree_.size() && least > 0; ++t) {
                const int32_t b = tree_[t];
                if (state_[b] == kInner) {
                    if (b >= k_ && blossoms_[b - k_].radius < least) {
                        least = blossoms_[b - k_].radius;
                        at = {b, kNone};
                    }
                    continue;
                }
                if (state_[b] != kOuter) continue;
                each_event(b, [&](int32_t i) {
                    Vertex& v = vertices_[i];
                    if (v.m1 - v.y < least) {
                        least = v.m1 - v.y;
                        at = {i, kBoundary};
                    }
                    ++work;
                    int32_t seen = kNone;
                    while (true) {
                        const int32_t first = v.links;
                        for (int32_t e = first; e != seen; e = links_[e].next) {
                            const Link& l = links_[e];
                            const Vertex& w = vertices_[l.j];
                            int64_t slack = l.dist - v.y - w.y;
                            ++work;
                            if (slack >= 2 * least) continue;
                            const int32_t c = w.top;
                            if (c == b || state_[c] == kInner) continue;
                            if (state_[c] == kOuter) slack >>= 1;
                            if (slack < least) {
                                least = slack;
                                at = {i, l.j};
                            }
                        }
                        seen = first;
                        if ((v.reach >> 1) - v.y >= least) break;
                        if (!read(i)) {
                            past = true;
                            break;
                        }
                    }
                });
                if (past) return kPastLists;
            }
            if (least >= kFar || work > limit) return kNoPartner;
            if (least > 0) raise(least);
            if (at.to == kNone) {
                expand(at.from);
                continue;
            }
            if (at.to == kBoundary) {
                augment(at);
                break;
            }
            const int32_t c = vertices_[at.to].top;
            if (state_[c] == kOuter) {
                contract(at);
                continue;
            }
            if (mate_[c].to < 0) {
                mate_[c] = {at.to, at.from};
                augment(at);
                break;
            }
            up_[c] = {at.to, at.from};
            enter(c, kInner);
            enter(vertices_[mate_[c].to].top, kOuter);
        }
        for (int32_t b : tree_)
            if (state_[b] != kInside) state_[b] = kFree;
        return 0;
    }

    void raise(int64_t by) {
        for (int32_t b : tree_) {
            const int8_t s = state_[b];
            if (s != kOuter && s != kInner) continue;
            const int64_t step = s == kOuter ? by : -by;
            each_event(b, [&](int32_t i) { vertices_[i].y += step; });
            if (b >= k_) blossoms_[b - k_].radius += step;
            total_ += step;
        }
    }

    // Matches `at.from` to `at.to` and passes the partners on up to the root.
    void augment(Edge at) {
        while (true) {
            const int32_t b = vertices_[at.from].top;
            const Edge old = mate_[b];
            mate_[b] = at;
            if (old.to < 0) return;
            const int32_t t = vertices_[old.to].top;
            mate_[t] = up_[t];
            at = {up_[t].to, up_[t].from};
        }
    }

    // The outer blossom above the outer one b, or kNone at the root.
    int32_t above(int32_t b) const {
        if (mate_[b].to < 0) return kNone;
        return vertices_[up_[vertices_[mate_[b].to].top].to].top;
    }

    // The odd cycle that the edge `at` closes between two outer ones becomes a blossom.
    void contract(Edge at) {
        const int32_t left = vertices_[at.from].top;
        const int32_t right = vertices_[at.to].top;
        ++walk_;
        for (int32_t a = left; a != kNone; a = above(a)) mark_[a] = walk_;
        int32_t base = right;
        while (mark_[base] != walk_) base = above(base);

        Blossom B;
        B.child = static_cast<int32_t>(child_.size());
        B.begin = static_cast<int32_t>(held_.size());
        B.radius = 0;
        // From the base down to `left`, over the edge, and from `right` back up.
        path_.clear();
        for (int32_t a = left; a != base; a = above(a)) path_.push_back(a);
        child_.push_back(base);
        for (std::size_t q = path_.size(); q-- > 0;) {
            const int32_t a = path_[q];
            const int32_t t = vertices_[mate_[a].to].top;
            ring_.push_back({up_[t].to, up_[t].from});
            child_.push_back(t);
            ring_.push_back({mate_[a].to, mate_[a].from});
            child_.push_back(a);
        }
        ring_.push_back(at);
        for (int32_t a = right; a != base; a = above(a)) {
            const int32_t t = vertices_[mate_[a].to].top;
            child_.push_back(a);
            ring_.push_back(mate_[a]);
            child_.push_back(t);
            ring_.push_back(up_[t]);
        }
        B.children = static_cast<int32_t>(child_.size()) - B.child;
        const int32_t id = k_ + static_cast<int32_t>(blossoms_.size());
        for (int32_t q = 0; q < B.children; ++q) {
            const int32_t c = child_[B.child + q];
            state_[c] = kInside;
            if (c < k_) {
                held_.push_back(c);
            } else {
                const Blossom& C = blossoms_[c - k_];
                for (int32_t h = C.begin; h < C.end; ++h) {
                    const int32_t i = held_[h];
                    held_.push_back(i);
                }
            }
        }
        B.end = static_cast<int32_t>(held_.size());
        for (int32_t h = B.begin; h < B.end; ++h) vertices_[held_[h]].top = id;
        blossoms_.push_back(B);
        mate_.push_back(mate_[base]);
        up_.push_back({kNone, kNone});
        state_.push_back(kFree);
        mark_.push_back(0);
        enter(id, kOuter);
    }

    // Puts the children of the inner blossom b, whose radius is 0, back in its place.
    void expand(int32_t b) {
        const Blossom B = blossoms_[b - k_];
        const int32_t* child = child_.data() + B.child;
        const Edge* ring = ring_.data() + B.child;
        const int32_t m = B.children;
        state_[b] = kInside;
        for (int32_t q = 0; q < m; ++q) {
            const int32_t c = child[q];
            state_[c] = kFree;
            each_event(c, [&](int32_t i) { vertices_[i].top = c; });
        }
        const int32_t base = vertices_[mate_[b].from].top;
        const int32_t entry = vertices_[up_[b].from].top;
        int32_t ib = 0, ie = 0;
        for (int32_t q = 0; q < m; ++q) {
            if (child[q] == base) ib = q;
            if (child[q] == entry) ie = q;
        }
        // The matching inside: the base takes the partner of the blossom, the others pair up.
        mate_[base] = mate_[b];
        for (int32_t s = 1; s < m; s += 2) {
            const int32_t q = (ib + s) % m;
            const Edge e = ring[q];
            mate_[child[q]] = e;
            mate_[child[(q + 1) % m]] = {e.to, e.from};
        }
        // The even way from the entry to the base stays in the tree.
        const bool forward = ((ib - ie + m) % m) % 2 == 0;
        const int32_t step = forward ? 1 : m - 1;
        Edge up = up_[b];
        for (int32_t q = ie;;) {
            up_[child[q]] = up;
            enter(child[q], kInner);
            if (q == ib) break;
            q = (q + step) % m;
            enter(child[q], kOuter);
            const int32_t next = (q + step) % m;
            up = forward ? Edge{ring[q].to, ring[q].from} : ring[next];
            q = next;
        }
    }

    int32_t find(int32_t i) {
        // Path compression in two passes, with the phase of each event against its root.
        int32_t r = i;
        uint64_t phase = 0;
        while (root_[r] != r) {
            phase ^= phase_[r];
            r = root_[r];
        }
        while (root_[i] != r && i != r) {
            const int32_t next = root_[i];
            const uint64_t mine = phase_[i];
            root_[i] = r;
            phase_[i] = phase;
            phase ^= mine;
            i = next;
        }
        return r;
    }

    // The observables that every correction made of tight edges moves, if they agree.
    bool prediction(uint64_t& mask) {
        for (int32_t i = 0; i < k_; ++i) {
            root_[i] = i;
            phase_[i] = 0;
            walled_[i] = 0;
            odd_[i] = 0;
        }
        for (int32_t i = 0; i < k_; ++i) {
            const Vertex& v = vertices_[i];
            for (int32_t e = v.links; e >= 0; e = links_[e].next) {
                const Link& l = links_[e];
                // Inside a blossom this takes in some pairs that are not tight, which is safe.
                if (l.j < i || l.dist > v.y + vertices_[l.j].y) continue;
                if (l.dist >= T.cycle) return false;    // twice the pair's distance
                const int32_t a = find(i), b = find(l.j);
                const uint64_t phase = (a == i ? 0 : phase_[i]) ^ (b == l.j ? 0 : phase_[l.j]) ^ l.label;
                if (a == b) {
                    if (phase != 0) return false;
                } else {
                    root_[a] = b;
                    phase_[a] = phase;
                }
            }
        }
        uint64_t out = 0;
        for (int32_t i = 0; i < k_; ++i) {
            const int32_t r = find(i);
            const uint64_t phase = r == i ? 0 : phase_[i];
            out ^= phase;
            odd_[r] ^= 1;
            const Vertex& v = vertices_[i];
            if (v.y != v.m1) continue;
            const Node& x = T.nodes[ev_[i]];
            if (x.tie) return false;
            const uint64_t wall = x.label ^ phase;
            if (walled_[r] && wall_[r] != wall) return false;
            walled_[r] = 1;
            wall_[r] = wall;
        }
        for (int32_t i = 0; i < k_; ++i) {
            if (root_[i] != i || !odd_[i]) continue;
            if (!walled_[i]) return false;
            out ^= wall_[i];
        }
        mask = out;
        return true;
    }
};

// Predicts the shots it can and packs the others for PyMatching.
//
// src, keep: `presolve`'s: (shots, >= w) words of eight detector bytes, of which only bit 0
//     counts, and w words of bytes that are 1 at the nodes that are read.
// packed: (>= shots, >= ceil(w / 8)) words; row r gets the bit-packed syndrome of shot rest[r].
// out: (shots, num_observables) predictions, set for the solved shots.
// weights: (shots,) twice the minimum weight of each solved shot and a negative reason for each
//     other one, or an empty array.
// Returns the number of shots in `rest`.
int64_t decode_match(const MatchTables& tables, U64In2 src, U64In1 keep, U64Out2 packed, I64Out2 out, I64Out1 rest,
                     I64Out1 weights) {
    const int64_t shots = static_cast<int64_t>(src.shape(0));
    const int64_t words = static_cast<int64_t>(keep.shape(0));
    const int64_t width = (words + 7) / 8;
    const int64_t no = static_cast<int64_t>(out.shape(1));
    const bool weigh = weights.shape(0) != 0;
    if (static_cast<int64_t>(src.shape(1)) < words || static_cast<int64_t>(packed.shape(0)) < shots ||
        static_cast<int64_t>(packed.shape(1)) < width || static_cast<int64_t>(out.shape(0)) != shots || no > 64 ||
        static_cast<int64_t>(rest.shape(0)) < shots || 8 * words < tables.n ||
        (weigh && static_cast<int64_t>(weights.shape(0)) != shots))
        throw std::invalid_argument("decode_match: arrays of the wrong shape");
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(keep.data());
    for (int64_t x = 0; x < 8 * words; ++x)
        if (bytes[x] > (x < tables.n ? 1 : 0))
            throw std::invalid_argument("decode_match: keep is not 0 or 1 at each node");
    const uint64_t* kp = keep.data();
    nb::gil_scoped_release release;
    Matcher matcher(tables);
    std::vector<int32_t> ev(static_cast<std::size_t>(kMaxEvents));
    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        const uint64_t* row = src.data() + s * static_cast<int64_t>(src.shape(1));
        int64_t k = 0;
        int64_t w = 0;
        auto take = [&](int64_t at) {
            uint64_t word = row[at] & kp[at];
            for (; word != 0; word &= word - 1) {
                if (k < kMaxEvents) ev[k] = static_cast<int32_t>(8 * at + (std::countr_zero(word) >> 3));
                ++k;
            }
        };
        for (; w + 8 <= words; w += 8) {
            uint64_t any = 0;
            for (int64_t b = 0; b < 8; ++b) any |= row[w + b] & kp[w + b];
            if (any != 0)
                for (int64_t b = 0; b < 8; ++b) take(w + b);
        }
        for (; w < words; ++w) take(w);
        uint64_t mask = 0;
        int64_t weight = kTooLarge;
        if (tables.usable && k <= kMaxEvents && matcher.solve(static_cast<int32_t>(k), ev.data(), mask, weight)) {
            for (int64_t o = 0; o < no; ++o) out.data()[s * no + o] = static_cast<int64_t>((mask >> o) & 1u);
            if (weigh) weights.data()[s] = weight;
            continue;
        }
        uint64_t* to = packed.data() + left * static_cast<int64_t>(packed.shape(1));
        for (int64_t j = 0; j < width; ++j) {
            uint64_t acc = 0;
            const int64_t end = std::min<int64_t>(8, words - 8 * j);
            for (int64_t b = 0; b < end; ++b)
                acc |= (((row[8 * j + b] & kp[8 * j + b]) * kPackMul) >> 56) << (8 * b);
            to[j] = acc;
        }
        if (weigh) weights.data()[s] = weight;
        rest.data()[left++] = s;
    }
    return left;
}

}  // namespace

namespace sdim_native {

void bind_decode_match(nb::module_& m) {
    nb::class_<MatchTables>(m, "MatchTables")
        .def_ro("usable", &MatchTables::usable, "Whether decode_match tries any shot with these tables.")
        .def_prop_ro("entries", [](const MatchTables& t) { return t.near.size(); }, "The length of all lists.");
    m.def("match_tables", &make_tables, "n"_a, "wide"_a.noconvert(), "ball_ptr"_a.noconvert(),
          "ball_node"_a.noconvert(), "ball_dist"_a.noconvert(), "radius"_a.noconvert(), "cycle"_a, "p"_a.noconvert(),
          "to_boundary"_a.noconvert(), "wint"_a.noconvert(), "masks"_a.noconvert(), "adj_start"_a.noconvert(),
          "adj_other"_a.noconvert(), "adj_edge"_a.noconvert(), nb::rv_policy::take_ownership,
          "The tables of decode_match, from those of shepherd's _certify.tables and the decoder's graph.");
    m.def("decode_match", &decode_match, "tables"_a, "src"_a.noconvert(), "keep"_a.noconvert(),
          "packed"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(), "weights"_a.noconvert(),
          "Predicts every shot whose minimum-weight corrections all move the same observables, and packs the "
          "others for PyMatching; returns the number of those.");
}

}  // namespace sdim_native
