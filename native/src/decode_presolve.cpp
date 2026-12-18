// The per-shot exact solver of shepherd's default "pymatching" decoder at q = 2: `presolve` of
// shepherd/src/shepherd/decoders/_certify.py with its `_solve_shot` and `_try_shot`, in C++.
//
// It follows the numba kernels step for step, in int64 arithmetic only, with the same constants,
// the same order of every loop and the same bucket statistics, so that for the same tables and
// syndromes it predicts the same shots with the same masks, leaves the same shots to PyMatching
// in the same order with the same bit-packed rows, and leaves `stats` as the numba kernel does.
// See `presolve` there for the proof that a predicted shot has the default prediction. The numba
// kernels stay the fallback (no extension, or SDIM_NO_NATIVE).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "compile.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// The constants of _certify.py.
constexpr int64_t kInf = int64_t(1) << 50;
constexpr int64_t kMaxPresolved = 256;
static_assert(kMaxPresolved <= 256, "event slots are bytes");
constexpr int kExactCluster = 8;
constexpr int kBfPasses = 24;
constexpr int kRetries = 1;
constexpr int64_t kSolveLimit = int64_t(1) << 40;
constexpr int64_t kBucket = 8;
constexpr int64_t kWorth = 5;
constexpr int64_t kProbe = 32;
constexpr int64_t kForget = 4096;
constexpr uint64_t kPackMul = 0x0102040810204080ULL;

enum Outcome { kUnsolved = 0, kSolved = 1, kAgain = 2 };

// numba's int64 + wraps around (LLVM add without nsw); so does this file's signed arithmetic
// (-fwrapv, CMakeLists.txt). Bellman-Ford's sums are the only ones that can get near 2^63 (a
// cycle of negative weight that is not found in its passes), so they wrap explicitly as well,
// for compilers without that flag.
inline int64_t wrap_add(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}

inline bool has_bit(const uint64_t* row, int64_t x) {
    return ((row[x >> 6] >> (x & 63)) & 1u) != 0;
}

inline void prefetch(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
}

// std::popcount is a libgcc call on x86-64 without POPCNT (the wheels' baseline).
inline int64_t popcount64(uint64_t x) {
#if defined(__x86_64__) && !defined(__POPCNT__)
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return static_cast<int64_t>((x * 0x0101010101010101ULL) >> 56);
#else
    return std::popcount(x);
#endif
}

// The tables of `_certify.tables` that the solver reads, and its scratch arrays (`presolve`'s
// `small`, `near`, `dp`, `cost` and `edges`), allocated once per call.
struct Solver {
    const int64_t* wide = nullptr;
    int64_t cols = 0;
    int64_t shift = 0;
    const int64_t* ball_ptr = nullptr;
    const int64_t* ball_node = nullptr;
    const int64_t* ball_dist = nullptr;
    const int64_t* radius = nullptr;
    const uint64_t* p = nullptr;
    const uint64_t* to_boundary = nullptr;
    bool coboundary = true;

    std::vector<int64_t> nb_ptr, parent, partner, lhead, lnext, sgn, base, var, pair_d, z, pi, mark, m1, reach, full;
    std::vector<int64_t> nb_j, nb_d, rev;
    std::vector<int64_t> best, choice;
    std::vector<uint32_t> stamp;
    uint32_t stamp_gen = 0;
    uint32_t adj[kExactCluster];
    const int64_t* local_m1 = nullptr;
    const int64_t* local_ev = nullptr;
    std::vector<int64_t> bf_pred, bf_walk;
    int64_t cost[kExactCluster][kExactCluster];
    std::vector<int64_t> e0, e1, e2;
    std::vector<int64_t> order;

    void allocate(int64_t cap, int64_t size) {
        for (auto* v : {&nb_ptr, &parent, &partner, &lhead, &lnext, &sgn, &base, &var, &pair_d, &z, &pi, &mark, &m1,
                        &reach, &full})
            v->assign(static_cast<std::size_t>(cap + 1), 0);
        for (auto* v : {&nb_j, &nb_d, &rev}) v->assign(static_cast<std::size_t>(cap * size + size), 0);
        best.assign(std::size_t(1) << kExactCluster, 0);
        choice.assign(std::size_t(1) << kExactCluster, 0);
        stamp.assign(std::size_t(1) << kExactCluster, 0u);
        stamp_gen = 0;
        bf_pred.assign(static_cast<std::size_t>(2 * cap + 2), -1);
        bf_walk.assign(static_cast<std::size_t>(2 * cap + 2), -1);
        const std::size_t ne = static_cast<std::size_t>(2 * cap * size + cap);
        e0.assign(ne, 0);
        e1.assign(ne, 0);
        e2.assign(ne, 0);
        order.assign(ne, 0);
    }

    // The exact matching of a cluster of at most kExactCluster events: `_try_shot`'s dynamic
    // program, best[sub] = min(m1[a] + best[sub - a], min over b of cost[a][b] + best[sub - a - b])
    // for the lowest a of sub and its neighbours b in increasing order, the first minimum kept.
    // numba fills it for every subset in increasing order; this fills it for the subsets that the
    // whole cluster reaches (every one that the traceback can read) with the same values and
    // choices, as each depends only on smaller subsets.
    int64_t dp(int64_t sub) {
        if (stamp[sub] == stamp_gen) return best[sub];
        const int64_t a = std::countr_zero(static_cast<uint64_t>(sub));
        const int64_t rest = sub ^ (int64_t(1) << a);
        int64_t top = local_m1[local_ev[a]] + dp(rest);
        int64_t pick = -1;
        for (uint32_t bits = static_cast<uint32_t>(rest) & adj[a]; bits != 0; bits &= bits - 1) {
            const int64_t b = std::countr_zero(bits);
            const int64_t v = cost[a][b] + dp(rest ^ (int64_t(1) << b));
            if (v < top) {
                top = v;
                pick = b;
            }
        }
        best[sub] = top;
        choice[sub] = pick;
        stamp[sub] = stamp_gen;
        return top;
    }

    // Whether the predecessor graph of Bellman-Ford holds a cycle; any such cycle has negative
    // weight (each pred edge (u, v) has pi[v] >= pi[u] + w since it was set, with strict
    // decrease where the cycle was closed), in exact arithmetic.
    bool pred_cycle(int64_t nodes) {
        int64_t* walk = bf_walk.data();
        const int64_t* pr = bf_pred.data();
        for (int64_t v = 0; v < nodes; ++v) walk[v] = -1;
        for (int64_t v = 0; v < nodes; ++v) {
            if (walk[v] != -1) continue;
            int64_t u = v;
            while (u >= 0 && walk[u] == -1) {
                walk[u] = v;
                u = pr[u];
            }
            if (u >= 0 && walk[u] == v) return true;
        }
        return false;
    }

    int64_t root(int64_t i) {
        int64_t* par = parent.data();
        while (par[i] != i) {
            par[i] = par[par[i]];
            i = par[i];
        }
        return i;
    }

    void join(int64_t i, int64_t j) {
        const int64_t a = root(i);
        const int64_t b = root(j);
        if (a != b) parent[a] = b;
    }

    bool build_neighbors(int64_t k, const int64_t* ev, const uint8_t* slot, const uint64_t* row) {
        const int64_t low_bits = (int64_t(1) << shift) - 1;
        // Each event's m1 first (any return here or below leaves the shot unsolved, as numba's
        // first one does), so that the lists read m1[j] and not the row of node y again.
        for (int64_t i = 0; i < k; ++i) {
            const int64_t* wx = wide + ev[i] * cols;
            prefetch(wx + 8);
            prefetch(wx + cols - 1);
            const int64_t mi = wx[0];
            if (mi >= kSolveLimit) return false;
            m1[i] = mi;
            parent[i] = i;
            partner[i] = -1;
            lhead[i] = -1;
            mark[i] = -1;
        }
        int64_t t = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t x = ev[i];
            const int64_t* wx = wide + x * cols;
            const int64_t mi = m1[i];
            nb_ptr[i] = t;
            if (full[i]) {
                reach[i] = radius[x];
                for (int64_t e = ball_ptr[x]; e < ball_ptr[x + 1]; ++e) {
                    const int64_t y = ball_node[e];
                    if (y != x && has_bit(row, y)) {
                        const int64_t d = ball_dist[e];
                        if (d >= kSolveLimit) return false;
                        const int64_t j = slot[y];
                        nb_j[t] = j;
                        nb_d[t] = d;
                        ++t;
                        if (d < mi + m1[j]) join(i, j);
                    }
                }
                continue;
            }
            reach[i] = wx[2];
            // The listed nodes that are events: a mask of them first (independent loads, the
            // first -1 ending the row as numba's break does), then each in order.
            if (cols > 67) {
                for (int64_t q = 3; q < cols; ++q) {
                    const int64_t v = wx[q];
                    if (v < 0) break;
                    const int64_t y = v & low_bits;
                    if (has_bit(row, y)) {
                        const int64_t d = v >> shift;
                        if (d >= kSolveLimit) return false;
                        const int64_t j = slot[y];
                        nb_j[t] = j;
                        nb_d[t] = d;
                        ++t;
                        if (d < mi + m1[j]) join(i, j);
                    }
                }
                continue;
            }
            uint64_t hits = 0;
            bool alive = true;
            for (int64_t q = 3; q < cols; ++q) {
                const int64_t v = wx[q];
                alive = alive && v >= 0;
                const int64_t y = alive ? (v & low_bits) : 0;
                hits |= static_cast<uint64_t>(alive & ((row[y >> 6] >> (y & 63)) & 1u)) << (q - 3);
            }
            for (; hits != 0; hits &= hits - 1) {
                const int64_t v = wx[3 + std::countr_zero(hits)];
                const int64_t d = v >> shift;
                if (d >= kSolveLimit) return false;
                const int64_t j = slot[v & low_bits];
                nb_j[t] = j;
                nb_d[t] = d;
                ++t;
                if (d < mi + m1[j]) join(i, j);
            }
        }
        nb_ptr[k] = t;
        return true;
    }

    void match_clusters(int64_t k) {
        for (int64_t i = 0; i < k; ++i) {
            const int64_t r = root(i);
            lnext[i] = lhead[r];
            lhead[r] = i;
        }
        for (int64_t r = 0; r < k; ++r) {
            const int64_t i = lhead[r];
            if (i < 0 || lnext[i] < 0) continue;
            int64_t j = lnext[i];
            if (lnext[j] < 0) {
                // Two events: a pair.
                int64_t d = -1;
                for (int64_t q = nb_ptr[i]; q < nb_ptr[i + 1]; ++q)
                    if (nb_j[q] == j) d = nb_d[q];
                for (int64_t q = nb_ptr[j]; q < nb_ptr[j + 1]; ++q)
                    if (nb_j[q] == i) d = nb_d[q];
                partner[i] = j;
                partner[j] = i;
                pair_d[i] = d;
                pair_d[j] = d;
                continue;
            }
            int64_t c = 0;
            for (int64_t e = i; e >= 0; e = lnext[e]) mark[e] = c++;
            if (c <= kExactCluster) {
                // cost[a][b] is read only where adj has bit b (numba's cost[a][b] >= 0, the
                // last distance written for the pair), so it is not reset to -1 first.
                int64_t* local = e0.data();
                int64_t e = i;
                for (int64_t a = 0; a < c; ++a) {
                    local[a] = e;
                    e = lnext[e];
                    adj[a] = 0;
                }
                for (int64_t a = 0; a < c; ++a) {
                    e = local[a];
                    for (int64_t q = nb_ptr[e]; q < nb_ptr[e + 1]; ++q) {
                        j = nb_j[q];
                        const int64_t d = nb_d[q];
                        if (d < m1[e] + m1[j]) {
                            const int64_t b = mark[j];
                            cost[a][b] = d;
                            cost[b][a] = d;
                            if (d >= 0) {
                                adj[a] |= uint32_t(1) << b;
                                adj[b] |= uint32_t(1) << a;
                            } else {
                                adj[a] &= ~(uint32_t(1) << b);
                                adj[b] &= ~(uint32_t(1) << a);
                            }
                        }
                    }
                }
                for (int64_t a = 0; a < c; ++a) adj[a] &= ~((uint32_t(2) << a) - 1);
                local_m1 = m1.data();
                local_ev = local;
                if (++stamp_gen == 0) {
                    std::fill(stamp.begin(), stamp.end(), 0u);
                    stamp_gen = 1;
                }
                stamp[0] = stamp_gen;
                best[0] = 0;
                dp((int64_t(1) << c) - 1);
                int64_t sub = (int64_t(1) << c) - 1;
                while (sub) {
                    const int64_t a = std::countr_zero(static_cast<uint64_t>(sub));
                    const int64_t b = choice[sub];
                    sub ^= int64_t(1) << a;
                    if (b >= 0) {
                        sub ^= int64_t(1) << b;
                        e = local[a];
                        j = local[b];
                        partner[e] = j;
                        partner[j] = e;
                        pair_d[e] = cost[a][b];
                        pair_d[j] = cost[a][b];
                    }
                }
            } else {
                // Greedily, the pairs of largest gain m1(x) + m1(y) - dist(x, y) first (a stable
                // sort, as numpy's mergesort).
                int64_t m = 0;
                for (int64_t e = i; e >= 0; e = lnext[e]) {
                    for (int64_t q = nb_ptr[e]; q < nb_ptr[e + 1]; ++q) {
                        j = nb_j[q];
                        if (nb_d[q] < m1[e] + m1[j]) {
                            e0[m] = nb_d[q] - m1[e] - m1[j];
                            e1[m] = e;
                            e2[m] = j;
                            ++m;
                        }
                    }
                }
                int64_t* ord = order.data();
                std::iota(ord, ord + m, int64_t(0));
                const int64_t* gain = e0.data();
                std::stable_sort(ord, ord + m, [gain](int64_t a, int64_t b) { return gain[a] < gain[b]; });
                for (int64_t n = 0; n < m; ++n) {
                    const int64_t q = ord[n];
                    const int64_t e = e1[q];
                    j = e2[q];
                    if (partner[e] < 0 && partner[j] < 0) {
                        partner[e] = j;
                        partner[j] = e;
                        const int64_t d = e0[q] + m1[e] + m1[j];
                        pair_d[e] = d;
                        pair_d[j] = d;
                    }
                }
            }
            for (int64_t e = i; e >= 0; e = lnext[e]) mark[e] = -1;
        }
    }

    bool initialize_shares(int64_t k, const int64_t* ev, int64_t K, uint64_t& mask, int64_t& pairs) {
        // M's prediction, when every event that it matches to the boundary has one class, and the
        // even split of each pair, in units of 1 / K of the doubled shares of `presolve`.
        for (int64_t i = 0; i < k; ++i) {
            const int64_t x = ev[i];
            const int64_t j = partner[i];
            if (j < 0) {
                if (m1[i] >= wide[x * cols + 1]) return false;
                mask ^= to_boundary[x];
                var[i] = -1;
                base[i] = 2 * K * m1[i];
            } else if (!coboundary) {
                return false;
            } else if (j > i) {
                mask ^= p[x] ^ p[ev[j]];
                var[i] = pairs;
                var[j] = pairs;
                sgn[i] = 0;
                sgn[j] = 1;
                base[i] = K * pair_d[i];
                base[j] = K * pair_d[i];
                ++pairs;
            }
        }
        return true;
    }

    bool try_even_split(int64_t k, int64_t unit) {
        for (int64_t i = 0; i < k; ++i) z[i] = 2 * base[i];
        for (int64_t i = 0; i < k; ++i) {
            const int64_t j = partner[i];
            if (j >= 0 && z[i] >= unit * m1[i]) return false;
            for (int64_t q = nb_ptr[i]; q < nb_ptr[i + 1]; ++q) {
                if (nb_j[q] != j && z[i] + z[nb_j[q]] >= unit * nb_d[q]) return false;
            }
        }
        return true;
    }

    bool build_share_constraints(int64_t k, int64_t K, int64_t& ne) {
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t q = nb_ptr[i]; q < nb_ptr[i + 1]; ++q) {
                const int64_t j = nb_j[q];
                if (j == partner[i]) continue;
                const int64_t c = 2 * K * nb_d[q] - 1 - base[i] - base[j];
                if (var[i] < 0 && var[j] < 0) {
                    if (c < 0) return false;
                    continue;
                }
                if (var[i] < 0 || var[j] < 0) {
                    const int64_t lit = var[i] < 0 ? 2 * var[j] + sgn[j] : 2 * var[i] + sgn[i];
                    e0[ne] = lit ^ 1;
                    e1[ne] = lit;
                    e2[ne] = 2 * c;
                    ++ne;
                } else {
                    const int64_t li = 2 * var[i] + sgn[i];
                    const int64_t lj = 2 * var[j] + sgn[j];
                    e0[ne] = lj ^ 1;
                    e1[ne] = li;
                    e2[ne] = c;
                    e0[ne + 1] = li ^ 1;
                    e1[ne + 1] = lj;
                    e2[ne + 1] = c;
                    ne += 2;
                }
            }
            if (var[i] >= 0) {
                const int64_t lit = 2 * var[i] + sgn[i];
                e0[ne] = lit ^ 1;
                e1[ne] = lit;
                e2[ne] = 2 * (2 * K * m1[i] - 1 - base[i]);
                ++ne;
            }
        }
        return true;
    }

    bool adjust_shares(int64_t k, int64_t K, int64_t pairs) {
        int64_t ne = 0;
        if (!build_share_constraints(k, K, ne)) return false;

        for (int64_t v = 0; v < 2 * pairs; ++v) pi[v] = 0;
        for (int64_t v = 0; v < 2 * pairs; ++v) bf_pred[v] = -1;
        // A cycle in the predecessor graph is a cycle of negative weight, after which no pass
        // can be free of changes, so the 24 passes would end in `changed`: the shot is
        // left as numba leaves it, without the remaining passes. This holds when no sum
        // wraps in 24 passes (each pi is a walk of at most 24 * ne edges), else all run.
        int safe = -1;
        bool changed = true;
        for (int pass = 0; pass < kBfPasses; ++pass) {
            changed = false;
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t v = wrap_add(pi[e0[e]], e2[e]);
                if (v < pi[e1[e]]) {
                    pi[e1[e]] = v;
                    bf_pred[e1[e]] = e0[e];
                    changed = true;
                }
            }
            if (!changed) break;
            if (pass == 2 || pass == 5 || pass == 9 || pass == 15) {
                if (safe < 0) {
                    uint64_t maxw = 0;
                    for (int64_t e = 0; e < ne; ++e) {
                        const uint64_t w = e2[e] < 0 ? 0 - static_cast<uint64_t>(e2[e]) : static_cast<uint64_t>(e2[e]);
                        maxw = std::max(maxw, w);
                    }
                    safe = maxw < (uint64_t(1) << 62) / (uint64_t(kBfPasses) * static_cast<uint64_t>(ne + 1)) ? 1 : 0;
                }
                if (safe == 1 && pred_cycle(2 * pairs)) return false;
            }
        }
        if (changed) return false;
        // The shares z, in units of 1 / (2 K): split + (pi[+] - pi[-]) for the first event
        // of a pair, split - (...) for the second.
        for (int64_t i = 0; i < k; ++i) {
            if (var[i] >= 0) {
                const int64_t diff = pi[2 * var[i]] - pi[2 * var[i] + 1];
                z[i] = 2 * base[i] + (sgn[i] == 0 ? diff : -diff);
            }
        }
        return true;
    }

    Outcome verify_shares(int64_t k, const int64_t* ev, const uint8_t* slot, const uint64_t* row, int64_t unit) {
        // The proof, from scratch.
        int64_t top1 = -kInf;
        int64_t top2 = -kInf;
        for (int64_t i = 0; i < k; ++i) {
            if (z[i] > top1) {
                top2 = top1;
                top1 = z[i];
            } else if (z[i] > top2) {
                top2 = z[i];
            }
        }
        bool far = false;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t j = partner[i];
            if (j < 0) {
                if (z[i] != unit * m1[i]) return kUnsolved;
            } else if (z[i] >= unit * m1[i] || z[i] + z[j] != unit * pair_d[i]) {
                return kUnsolved;
            }
            for (int64_t q = nb_ptr[i]; q < nb_ptr[i + 1]; ++q)
                if (nb_j[q] != j && z[i] + z[nb_j[q]] >= unit * nb_d[q]) return kUnsolved;
            const int64_t top = z[i] == top1 ? top2 : top1;
            if (z[i] + std::min(z[i], top) >= unit * std::min(reach[i], kSolveLimit << 1)) {
                far = true;
                mark[i] = 0;
            }
        }
        if (!far) return kSolved;
        // The events that list each event (lhead, lnext now hold them).
        int64_t* rev_ptr = lhead.data();
        for (int64_t i = 0; i < k + 1; ++i) rev_ptr[i] = 0;
        for (int64_t q = 0; q < nb_ptr[k]; ++q) rev_ptr[nb_j[q] + 1] += 1;
        for (int64_t i = 0; i < k; ++i) {
            rev_ptr[i + 1] += rev_ptr[i];
            lnext[i] = rev_ptr[i];
        }
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t q = nb_ptr[i]; q < nb_ptr[i + 1]; ++q) {
                rev[lnext[nb_j[q]]] = i;
                lnext[nb_j[q]] += 1;
            }
        }
        int64_t* seen = parent.data();
        for (int64_t i = 0; i < k; ++i) seen[i] = -1;
        bool again = false;
        for (int64_t i = 0; i < k; ++i) {
            if (mark[i] != 0) continue;
            mark[i] = -1;
            const int64_t x = ev[i];
            const int64_t j = partner[i];
            bool bad = false;
            for (int64_t e = ball_ptr[x]; e < ball_ptr[x + 1]; ++e) {
                const int64_t y = ball_node[e];
                if (y != x && has_bit(row, y)) {
                    const int64_t o = slot[y];
                    seen[o] = i;
                    if (o != j && z[i] + z[o] >= unit * ball_dist[e]) {
                        if (full[i]) return kUnsolved;
                        bad = true;
                        break;
                    }
                }
            }
            if (bad) {
                full[i] = 1;
                again = true;
                continue;
            }
            const int64_t far_i = radius[x];
            const int64_t top = z[i] == top1 ? top2 : top1;
            if (z[i] + std::min(z[i], top) < unit * std::min(far_i, kSolveLimit << 1)) continue;
            for (int64_t q = rev_ptr[i]; q < rev_ptr[i + 1]; ++q) seen[rev[q]] = i;
            for (int64_t o = 0; o < k; ++o) {
                if (o == i || o == j || seen[o] == i || z[o] > z[i]) continue;
                if (z[i] + z[o] >= unit * std::min(std::max(far_i, reach[o]), kSolveLimit << 1)) return kUnsolved;
            }
        }
        return again ? kAgain : kSolved;
    }

    // `_try_shot`.
    Outcome try_shot(int64_t k, const int64_t* ev, const uint8_t* slot, const uint64_t* row, uint64_t& out) {
        if (!build_neighbors(k, ev, slot, row)) return kUnsolved;
        match_clusters(k);

        const int64_t K = k + 2;
        uint64_t mask = 0;
        int64_t pairs = 0;
        if (!initialize_shares(k, ev, K, mask, pairs)) return kUnsolved;
        const int64_t unit = 4 * K;
        if (!try_even_split(k, unit) && !adjust_shares(k, K, pairs)) return kUnsolved;

        const Outcome result = verify_shares(k, ev, slot, row, unit);
        if (result == kSolved) out = mask;
        return result;
    }

    // `_solve_shot`.
    bool solve_shot(int64_t k, const int64_t* ev, const uint8_t* slot, const uint64_t* row, uint64_t& mask) {
        for (int64_t i = 0; i < k; ++i) full[i] = 0;
        for (int attempt = 0; attempt < kRetries + 1; ++attempt) {
            const Outcome o = try_shot(k, ev, slot, row, mask);
            if (o != kAgain) return o == kSolved;
        }
        return false;
    }
};

using U64In2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::device::cpu>;
using U64Out2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::device::cpu>;
using U64In1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64In2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using I64In1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Out2 = nb::ndarray<int64_t, nb::ndim<2>, nb::device::cpu>;
using I64Out1 = nb::ndarray<int64_t, nb::ndim<1>, nb::device::cpu>;

// `presolve` (see _certify.py for the arguments; `head` is not read and not passed).
int64_t presolve(U64In2 src, U64In1 keep, U64Out2 packed, I64In2 wide, int64_t shift, I64In1 ball_ptr,
                 I64In1 ball_node, I64In1 ball_dist, I64In1 radius, int64_t cycle, U64In1 p, U64In1 to_boundary,
                 I64Out2 out, I64Out1 rest, I64Out2 stats) {
    const int64_t shots = static_cast<int64_t>(src.shape(0));
    const int64_t n = static_cast<int64_t>(wide.shape(0));
    const int64_t cols = static_cast<int64_t>(wide.shape(1));
    const int64_t nwords = static_cast<int64_t>(keep.shape(0));
    const int64_t pw = (nwords + 7) / 8;
    const int64_t no = static_cast<int64_t>(out.shape(1));
    const int64_t buckets = kMaxPresolved / kBucket + 1;
    if (cols < 3 || shift < 1 || shift > 62 || static_cast<int64_t>(src.shape(1)) < nwords ||
        static_cast<int64_t>(packed.shape(0)) < shots || static_cast<int64_t>(packed.shape(1)) < pw ||
        static_cast<int64_t>(ball_ptr.shape(0)) != n + 1 || static_cast<int64_t>(radius.shape(0)) != n ||
        static_cast<int64_t>(p.shape(0)) != n || static_cast<int64_t>(to_boundary.shape(0)) != n ||
        static_cast<int64_t>(out.shape(0)) != shots || no > 64 || static_cast<int64_t>(rest.shape(0)) < shots ||
        static_cast<int64_t>(stats.shape(0)) < buckets || static_cast<int64_t>(stats.shape(1)) < 3 ||
        64 * pw < n || (n >> shift) != 0)
        throw std::invalid_argument("presolve: arrays of the wrong shape");
    // `keep` is a byte 0 or 1 per node and 0 past the tables, so no event indexes past them.
    const uint8_t* keep_bytes = reinterpret_cast<const uint8_t*>(keep.data());
    for (int64_t x = 0; x < 8 * nwords; ++x)
        if (keep_bytes[x] > (x < n ? 1 : 0)) throw std::invalid_argument("presolve: keep is not 0 or 1 at each node");
    // Each node the solver reads from `wide` (up to a row's first -1) or from a ball is a node, and
    // each ball lies inside ball_node and ball_dist.
    const int64_t* bp = ball_ptr.data();
    const int64_t n_ball = static_cast<int64_t>(ball_node.shape(0));
    if (bp[0] < 0 || static_cast<int64_t>(ball_dist.shape(0)) != n_ball)
        throw std::invalid_argument("presolve: ball_ptr, ball_node and ball_dist do not match");
    const int64_t low_mask = (int64_t{1} << shift) - 1;
    for (int64_t x = 0; x < n; ++x) {
        if (bp[x + 1] < bp[x] || bp[x + 1] > n_ball)
            throw std::invalid_argument("presolve: ball_ptr, ball_node and ball_dist do not match");
        const int64_t* wx = wide.data() + x * cols;
        for (int64_t q = 3; q < cols && wx[q] >= 0; ++q)
            if ((wx[q] & low_mask) >= n) throw std::invalid_argument("presolve: wide lists a node past the tables");
    }
    for (int64_t e = bp[0]; e < bp[n]; ++e)
        if (ball_node.data()[e] < 0 || ball_node.data()[e] >= n)
            throw std::invalid_argument("presolve: ball_node lists a node past the tables");

    Solver S;
    S.wide = wide.data();
    S.cols = cols;
    S.shift = shift;
    S.ball_ptr = ball_ptr.data();
    S.ball_node = ball_node.data();
    S.ball_dist = ball_dist.data();
    S.radius = radius.data();
    S.p = p.data();
    S.to_boundary = to_boundary.data();
    S.coboundary = cycle >= kInf;
    int64_t size = 1;
    for (int64_t x = 0; x < n; ++x) size = std::max(size, S.ball_ptr[x + 1] - S.ball_ptr[x]);
    // At least a row of `wide` per event as well, whatever the tables (numba's arrays assume
    // that each row lists nodes of the ball).
    size = std::max(size, cols);
    const int64_t cap = kMaxPresolved;
    S.allocate(cap, size);
    // The index of each event of the shot at its node, a byte (k <= 256) so that it stays in L1;
    // it is read only at nodes whose bit is set in the shot's row, so it is not cleared.
    std::vector<uint8_t> slot(static_cast<std::size_t>(std::max<int64_t>(n, 1)), 0);
    std::vector<int64_t> ev(static_cast<std::size_t>(cap));

    const uint64_t* sp = src.data();
    const int64_t s0 = src.stride(0), s1 = src.stride(1);
    const uint64_t* kp = keep.data();
    uint64_t* pp = packed.data();
    const int64_t p0 = packed.stride(0), p1 = packed.stride(1);
    int64_t* op = out.data();
    const int64_t o0 = out.stride(0), o1 = out.stride(1);
    int64_t* rp = rest.data();
    const int64_t r0 = rest.stride(0);
    int64_t* st = stats.data();
    const int64_t t0 = stats.stride(0), t1 = stats.stride(1);
    auto stat = [&](int64_t b, int64_t c) -> int64_t& { return st[b * t0 + c * t1]; };
    std::vector<uint64_t> rowbuf(static_cast<std::size_t>(pw));

    int64_t left = 0;
    for (int64_t s = 0; s < shots; ++s) {
        uint64_t* prow = pp + left * p0;
        // A short, empty syndrome needs neither packing nor a population count.
        // Keep the scratch row identical to the general path.
        if (pw == 1 && no == 1) {
            uint64_t any = 0;
            for (int64_t b = 0; b < nwords; ++b) any |= sp[s * s0 + b * s1] & kp[b];
            if (any == 0) {
                prow[0] = 0;
                op[s * o0] = 0;
                continue;
            }
        }
        int64_t k = 0;
        for (int64_t j = 0; j < pw; ++j) {
            uint64_t acc = 0;
            const int64_t nb_ = std::min<int64_t>(8, nwords - 8 * j);
            for (int64_t b = 0; b < nb_; ++b) {
                const uint64_t word = sp[s * s0 + (8 * j + b) * s1] & kp[8 * j + b];
                acc |= ((word * kPackMul) >> 56) << (8 * b);
            }
            rowbuf[j] = acc;
            prow[j * p1] = acc;
            k += popcount64(acc);
        }
        const uint64_t* row = rowbuf.data();
        bool solved = k <= cap;
        if (!solved) k = cap + 1;
        const int64_t bucket = k / kBucket;
        if (solved && k > 2) {
            const int64_t tries = stat(bucket, 0);
            if (tries >= kProbe && stat(bucket, 1) * kWorth < tries) {
                stat(bucket, 2) += 1;
                if (stat(bucket, 2) % kProbe != 0) solved = false;
            }
            if (solved) {
                if (tries >= kForget) {
                    stat(bucket, 0) >>= 1;
                    stat(bucket, 1) >>= 1;
                }
                stat(bucket, 0) += 1;
            }
        }
        uint64_t mask = 0;
        if (solved && k > 0) {
            int64_t i = 0;
            for (int64_t j = 0; j < pw; ++j) {
                uint64_t word = row[j];
                while (word != 0) {
                    ev[i] = 64 * j + std::countr_zero(word);
                    slot[ev[i]] = static_cast<uint8_t>(i);
                    word &= word - 1;
                    ++i;
                }
            }
            solved = S.solve_shot(k, ev.data(), slot.data(), row, mask);
            if (solved && k > 2) stat(bucket, 1) += 1;
        }
        if (solved) {
            for (int64_t o = 0; o < no; ++o) op[s * o0 + o * o1] = static_cast<int64_t>((mask >> o) & 1u);
        } else {
            rp[left * r0] = s;
            ++left;
        }
    }
    return left;
}

}  // namespace

namespace sdim_native {

void bind_decode_presolve(nb::module_& m) {
    m.def("decode_presolve", &presolve, "src"_a.noconvert(), "keep"_a.noconvert(), "packed"_a.noconvert(),
          "wide"_a.noconvert(), "shift"_a, "ball_ptr"_a.noconvert(), "ball_node"_a.noconvert(),
          "ball_dist"_a.noconvert(), "radius"_a.noconvert(), "cycle"_a, "p"_a.noconvert(),
          "to_boundary"_a.noconvert(), "out"_a.noconvert(), "rest"_a.noconvert(), "stats"_a.noconvert(),
          "shepherd's _certify.presolve (the exact per-shot solver of the default pymatching decoder at q = 2), "
          "with the same results; returns the number of shots left to PyMatching.");
}

}  // namespace sdim_native
