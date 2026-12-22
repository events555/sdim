#pragma once
#include "numpy_out.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <unordered_map>

namespace sdim_native {
namespace qubit_small {

// Two bit planes, one residue mod 4 per target. Probes see only lo; phase needs both.
template <size_t Words>
struct Planes {
    using Bits = std::array<uint64_t, Words>;
    Bits lo{}, hi{};
    void add(const Planes& b) {
        for (size_t k = 0; k < Words; ++k) {
            hi[k] ^= b.hi[k] ^ (lo[k] & b.lo[k]);
            lo[k] ^= b.lo[k];
        }
    }
    Planes times(int64_t c) const {
        Planes out;
        for (size_t k = 0; k < Words; ++k) {
            out.lo[k] = c & 1 ? lo[k] : 0;
            out.hi[k] = (c & 1 ? hi[k] : 0) ^ (c & 2 ? lo[k] : 0);
        }
        return out;
    }
    Planes product(const Planes& b) const {
        Planes out;
        for (size_t k = 0; k < Words; ++k) {
            out.lo[k] = lo[k] & b.lo[k];
            out.hi[k] = (hi[k] & b.lo[k]) ^ (lo[k] & b.hi[k]);
        }
        return out;
    }
};

// Wide models can have many independent components. Keep just the nonzero
// residues of each map, in target order, and decline if a map becomes dense.
struct SparseRow {
    struct TooDense {};
    struct Term {
        uint16_t target;
        uint16_t value;
    };
    using Bits = std::vector<uint16_t>;
    std::vector<Term> terms;

    void append(uint16_t target, int64_t value) {
        if (value & 3) {
            if (terms.size() == 256) throw TooDense{};
            terms.push_back({target, static_cast<uint16_t>(value & 3)});
        }
    }
    void add(const SparseRow& b) {
        if (b.terms.empty()) return;
        if (terms.empty()) {
            terms = b.terms;
            return;
        }
        SparseRow out;
        out.terms.reserve(std::min<size_t>(256, terms.size() + b.terms.size()));
        auto i = terms.cbegin(), j = b.terms.cbegin();
        while (i != terms.end() || j != b.terms.end()) {
            if (j == b.terms.end() || (i != terms.end() && i->target < j->target)) {
                out.append(i->target, i->value);
                ++i;
            } else if (i == terms.end() || j->target < i->target) {
                out.append(j->target, j->value);
                ++j;
            } else {
                out.append(i->target, i->value + j->value);
                ++i;
                ++j;
            }
        }
        terms.swap(out.terms);
    }
    SparseRow times(int64_t c) const {
        SparseRow out;
        out.terms.reserve(terms.size());
        for (auto [t, v] : terms) out.append(t, (c & 3) * v);
        return out;
    }
    SparseRow product(const SparseRow& b) const {
        SparseRow out;
        auto j = b.terms.begin();
        for (auto [t, v] : terms) {
            while (j != b.terms.end() && j->target < t) ++j;
            if (j == b.terms.end()) break;
            if (j->target == t) out.append(t, v * j->value);
        }
        return out;
    }
    Bits odd() const {
        Bits bits;
        for (auto [t, v] : terms)
            if (v & 1) bits.push_back(t);
        return bits;
    }
};

struct SparsePhase {
    std::vector<int64_t> values;
    void add(const SparseRow& row) {
        for (auto [t, v] : row.terms) values[t] = (values[t] + v) & 3;
    }
};

using Vec = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <size_t Words>
inline nb::object sweep(Vec gid, Vec qa, Vec qb, Vec a, Vec inv, Vec rec, Vec rp, Vec rt, Vec rc,
                        Vec visit, Vec po, Vec pq, Vec pk, Vec dedupe, int64_t nq, int64_t nt,
                        int64_t stop_probes, int64_t stop_target, int64_t class_limit) try {
    constexpr bool sparse = Words == 0;
    using Row = std::conditional_t<sparse, SparseRow, Planes<Words>>;
    using Bits = typename Row::Bits;
    const size_t n = gid.shape(0), p = visit.shape(0);
    constexpr int64_t targets = sparse ? 32768 : 64 * Words;
    if (nt < 0 || nt > targets || nq < 0 || nq > (sparse ? 4096 : 128) ||
        n > (sparse ? 65536 : 4096) || p > (sparse ? 65536 : 8192))
        throw nb::value_error("outside small sweep bounds");
    for (auto v : {gid, qa, qb, a, inv, rec, rp, rt, rc, visit, po, pq, pk, dedupe})
        if (reinterpret_cast<uintptr_t>(v.data()) % alignof(int64_t))
            throw nb::value_error("unaligned sweep array");
    for (auto v : {qa, qb, a, inv, rec})
        if (v.shape(0) != n) throw nb::value_error("inconsistent gate lengths");
    for (auto v : {po, pq, pk, dedupe})
        if (v.shape(0) != p) throw nb::value_error("inconsistent probe lengths");
    if (!rp.shape(0) || rp(0) || rt.shape(0) != rc.shape(0) ||
        static_cast<uint64_t>(rp(rp.shape(0) - 1)) != rt.shape(0))
        throw nb::value_error("invalid sweep records");
    if (rp.shape(0) > (sparse ? 65537 : 4097) || rt.shape(0) > 65536) return nb::none();
    std::vector<Row> records(rp.shape(0) - 1);
    for (size_t r = 0; r < records.size(); ++r) {
        if (rp(r + 1) < rp(r) || static_cast<uint64_t>(rp(r + 1)) > rt.shape(0))
            throw nb::value_error("invalid record range");
        for (int64_t i = rp(r); i < rp(r + 1); ++i) {
            if (rt(i) < 0 || rt(i) >= nt) throw nb::value_error("invalid target");
            if (i > rp(r) && rt(i) <= rt(i - 1)) return nb::none();
            if constexpr (sparse) {
                records[r].append(static_cast<uint16_t>(rt(i)), rc(i));
            } else {
                const size_t k = static_cast<size_t>(rt(i)) / 64;
                const auto bit = uint64_t{1} << (rt(i) % 64);
                if (rc(i) & 1) records[r].lo[k] |= bit;
                if (rc(i) & 2) records[r].hi[k] |= bit;
            }
        }
    }
    int64_t slots = 0;
    for (size_t i = 0; i < n; ++i) {
        if (gid(i) == 1001 || gid(i) == 1002) {
            if (qb(i) < 0 || qb(i) >= (sparse ? 4096 : 256)) return nb::none();
            if (qb(i) >= slots) slots = qb(i) + 1;
        }
    }
    std::vector<Row> maps(2 * nq + slots);
    std::conditional_t<sparse, SparsePhase, Row> phase;
    if constexpr (sparse) phase.values.resize(nt);
    std::vector<Bits> rows(p);
    std::vector<int64_t> rep(p, -1);
    // Equality must cover every word, including words where the response is empty.
    struct Hash {
        size_t operator()(const Bits& bits) const noexcept {
            uint64_t h = bits[0];
            for (size_t k = 1; k < bits.size(); ++k)
                h ^= bits[k] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<Bits, int64_t, Hash> seen;
    size_t entries = 0;
    size_t v = 0;
    // The probes j < stop_probes are checks. The sweep ends at the first one that holds a target at
    // or above stop_target, and no later probe is read.
    bool stopped = false;
    // A probe with dedupe c + 2 is in class c, and stores a target only at the class_limit largest ops
    // at which probes of its class hold it.
    int64_t classes = 0;
    for (size_t k = 0; k < p; ++k) classes = std::max(classes, dedupe(k) - 1);
    if (classes > 64) return nb::none();
    std::vector<int64_t> class_op(static_cast<size_t>(classes * nt), -2), class_count(class_op.size());
    auto class_keeps = [&](int64_t j, int64_t t) {
        const auto at = static_cast<size_t>((dedupe(j) - 2) * nt + t);
        if (class_op[at] != po(j) && class_count[at] < class_limit) {
            class_op[at] = po(j);
            ++class_count[at];
        }
        return class_op[at] == po(j);
    };
    auto last_target = [](const Bits& bits) -> int64_t {
        if constexpr (sparse) {
            return bits.empty() ? -1 : bits.back();
        } else {
            for (size_t k = Words; k-- > 0;)
                if (bits[k]) return static_cast<int64_t>(64 * k + 63 - std::countl_zero(bits[k]));
            return -1;
        }
    };
    for (int64_t i = static_cast<int64_t>(n) - 1; i >= -1; --i) {
        while (v < p) {
            const auto j = visit(v);
            if (static_cast<uint64_t>(j) >= p) throw nb::value_error("invalid probe index");
            if (po(j) < i) break;
            ++v;
            if (pq(j) < 0 || pq(j) >= nq + slots || pk(j) < 0 || pk(j) > 1 ||
                2 * pq(j) + pk(j) >= 2 * nq + slots)
                throw nb::value_error("invalid probe map");
            const auto& map = maps[2 * pq(j) + pk(j)];
            Bits bits;
            if constexpr (sparse) {
                bits = map.odd();
                if (dedupe(j) >= 2) std::erase_if(bits, [&](uint16_t t) { return !class_keeps(j, t); });
                entries += bits.size();
                if (entries > 8192 * 256) return nb::none();
            } else {
                bits = map.lo;
                if (dedupe(j) >= 2)
                    for (size_t k = 0; k < Words; ++k)
                        for (auto mask = bits[k]; mask; mask &= mask - 1)
                            if (!class_keeps(j, static_cast<int64_t>(64 * k + std::countr_zero(mask))))
                                bits[k] &= ~(mask & -mask);
            }
            if (dedupe(j) == 1 && bits != Bits{}) {
                auto [it, inserted] = seen.emplace(bits, j);
                rep[j] = it->second;
                if (!inserted) continue;
            }
            stopped = j < stop_probes && last_target(bits) >= std::max<int64_t>(stop_target, 0);
            rows[j] = std::move(bits);
            if (stopped) break;
        }
        if (i < 0 || stopped) break;
        const auto g = gid(i), b = qb(i);
        // OUTPUT_QUBITS and DECISION have no qubit operand (SKIPPED_ANNOTATION_IDS).
        if (g == 0 || (g >= 17 && g <= 22) || g == 34 || g == 35) continue;
        if (qa(i) < 0 || qa(i) >= nq) throw nb::value_error("invalid sweep qubit");
        Row& x = maps[2 * qa(i)];
        Row& z = maps[2 * qa(i) + 1];
        if (g >= 1 && g <= 4) {
            phase.add((g <= 2 ? x : z).times(2));
        } else if (g == 5 || g == 6) {
            std::swap(x, z);
            Row& neg = g == 5 ? z : x;
            neg = neg.times(-1);
        } else if (g == 7 || g == 8) {
            x.add(z.times(g == 7 ? 1 : -1));
        } else if (g >= 9 && g <= 13) {
            if (b < 0) continue;
            if (b >= nq) throw nb::value_error("invalid second qubit");
            Row& u = maps[2 * b];
            Row& w = maps[2 * b + 1];
            if (g == 13) {
                std::swap(x, u);
                std::swap(z, w);
            } else if (g <= 10) {
                x.add(u.times(g == 9 ? 1 : -1));
                w.add(z.times(g == 9 ? -1 : 1));
            } else {
                x.add(w.times(g == 11 ? 1 : -1));
                u.add(z.times(g == 11 ? 1 : -1));
            }
        } else if (g == 1000) {
            if (inv(i) & 1) phase.add(z.times(2));
            x.add(z.times(a(i)));
        } else if (g == 1001 || g == 1002) {
            maps[2 * nq + b].add((g == 1001 ? x : z).times(a(i)));
        } else if (g == 16) {
            phase.add(x.product(z).times(-1));
            x = z = {};
        } else if (g == 14 || g == 15 || g == 23 || g == 24) {
            if (static_cast<uint64_t>(rec(i)) >= records.size()) throw nb::value_error("invalid record");
            Row read = records[rec(i)];
            if (g <= 15 && b >= 0) {
                if (b >= slots) throw nb::value_error("invalid feedback slot");
                read.add(maps[2 * nq + b]);
                maps[2 * nq + b] = {};
            }
            phase.add(read.product(g == 15 ? x : z).times(g == 15 ? -1 : 1));
            (g == 15 ? z : x).add(read);
        } else {
            return nb::none();
        }
    }
    for (int64_t u = 0; u < nq; ++u)
        phase.add(maps[2 * u].product(maps[2 * u + 1]).times(-1));
    std::vector<int64_t> phases, ptr(p + 1), tgt;
    if constexpr (sparse) {
        phases = std::move(phase.values);
    } else {
        phases.resize(nt);
        for (int64_t t = 0; t < nt; ++t)
            phases[t] = ((phase.lo[t / 64] >> (t % 64)) & 1) + 2 * ((phase.hi[t / 64] >> (t % 64)) & 1);
    }
    for (size_t j = 0; j < p; ++j) {
        if constexpr (sparse) {
            tgt.insert(tgt.end(), rows[j].begin(), rows[j].end());
        } else {
            for (size_t k = 0; k < Words; ++k)
                for (auto mask = rows[j][k]; mask; mask &= mask - 1)
                    tgt.push_back(static_cast<int64_t>(64 * k + std::countr_zero(mask)));
        }
        ptr[j + 1] = static_cast<int64_t>(tgt.size());
    }
    std::vector<int64_t> val(tgt.size(), 1);
    return nb::make_tuple(numpy_array(std::move(ptr)), numpy_array(std::move(tgt)), numpy_array(std::move(val)),
                          numpy_array(std::move(phases)), numpy_array(std::move(rep)));
} catch (const SparseRow::TooDense&) {
    return nb::none();
}
}  // namespace qubit_small

inline void bind_qubit_sweep(nb::module_& m) {
    using namespace nb::literals;
    auto bind = [&](const char* name, auto fn) {
        m.def(name, fn,
              "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "a"_a.noconvert(), "inv"_a.noconvert(),
              "rec"_a.noconvert(), "rp"_a.noconvert(), "rt"_a.noconvert(), "rc"_a.noconvert(), "visit"_a.noconvert(),
              "po"_a.noconvert(), "pq"_a.noconvert(), "pk"_a.noconvert(), "dedupe"_a.noconvert(), "nq"_a, "nt"_a,
              "stop_probes"_a = 0, "stop_target"_a = 0, "class_limit"_a = 1);
    };
    bind("qubit_sweep_small", &qubit_small::sweep<1>);
    bind("qubit_sweep_wide", &qubit_small::sweep<4>);
    bind("qubit_sweep_sparse", &qubit_small::sweep<0>);
}
}  // namespace sdim_native
