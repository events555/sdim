#pragma once
#include "numpy_out.hpp"
#include <bit>
#include <unordered_map>

namespace sdim_native {
namespace qubit_small {

// Two bit planes, one residue mod 4 per target. Probes see only lo; phase needs both.
struct Row {
    uint64_t lo = 0, hi = 0;
    void add(Row b) {
        hi ^= b.hi ^ (lo & b.lo);
        lo ^= b.lo;
    }
    Row times(int64_t c) const {
        return {c & 1 ? lo : 0, (c & 1 ? hi : 0) ^ (c & 2 ? lo : 0)};
    }
    Row product(Row b) const {
        return {lo & b.lo, (hi & b.lo) ^ (lo & b.hi)};
    }
};

using Vec = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

inline nb::object sweep(Vec gid, Vec qa, Vec qb, Vec a, Vec inv, Vec rec, Vec rp, Vec rt, Vec rc,
                        Vec visit, Vec po, Vec pq, Vec pk, Vec dedupe, int64_t nq, int64_t nt) {
    const size_t n = gid.shape(0), p = visit.shape(0);
    if (nt < 0 || nt > 64 || nq < 0 || nq > 128 || n > 4096 || p > 8192)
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
    if (rp.shape(0) > 4097 || rt.shape(0) > 65536) return nb::none();
    std::vector<Row> records(rp.shape(0) - 1);
    for (size_t r = 0; r < records.size(); ++r) {
        if (rp(r + 1) < rp(r) || static_cast<uint64_t>(rp(r + 1)) > rt.shape(0))
            throw nb::value_error("invalid record range");
        for (int64_t i = rp(r); i < rp(r + 1); ++i) {
            if (rt(i) < 0 || rt(i) >= nt) throw nb::value_error("invalid target");
            if (i > rp(r) && rt(i) <= rt(i - 1)) return nb::none();
            records[r].add(Row{uint64_t{1} << rt(i), 0}.times(rc(i)));
        }
    }
    int64_t slots = 0;
    for (size_t i = 0; i < n; ++i) {
        if (gid(i) == 1001 || gid(i) == 1002) {
            if (qb(i) < 0 || qb(i) >= 256) return nb::none();
            if (qb(i) >= slots) slots = qb(i) + 1;
        }
    }
    std::vector<Row> maps(2 * nq + slots);
    Row phase;
    std::vector<uint64_t> rows(p);
    std::vector<int64_t> rep(p, -1);
    std::unordered_map<uint64_t, int64_t> seen;
    size_t v = 0;
    for (int64_t i = static_cast<int64_t>(n) - 1; i >= -1; --i) {
        while (v < p) {
            const auto j = visit(v);
            if (static_cast<uint64_t>(j) >= p) throw nb::value_error("invalid probe index");
            if (po(j) < i) break;
            ++v;
            if (pq(j) < 0 || pq(j) >= nq + slots || pk(j) < 0 || pk(j) > 1 ||
                2 * pq(j) + pk(j) >= 2 * nq + slots)
                throw nb::value_error("invalid probe map");
            const auto bits = maps[2 * pq(j) + pk(j)].lo;
            if (dedupe(j) && bits) {
                auto [it, inserted] = seen.emplace(bits, j);
                rep[j] = it->second;
                if (!inserted) continue;
            }
            rows[j] = bits;
        }
        if (i < 0) break;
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
    std::vector<int64_t> phases(nt), ptr(p + 1), tgt;
    for (int64_t t = 0; t < nt; ++t)
        phases[t] = ((phase.lo >> t) & 1) + 2 * ((phase.hi >> t) & 1);
    for (size_t j = 0; j < p; ++j) {
        for (auto mask = rows[j]; mask; mask &= mask - 1) tgt.push_back(std::countr_zero(mask));
        ptr[j + 1] = static_cast<int64_t>(tgt.size());
    }
    std::vector<int64_t> val(tgt.size(), 1);
    return nb::make_tuple(numpy_array(std::move(ptr)), numpy_array(std::move(tgt)), numpy_array(std::move(val)),
                          numpy_array(std::move(phases)), numpy_array(std::move(rep)));
}
}  // namespace qubit_small

inline void bind_qubit_sweep(nb::module_& m) {
    using namespace nb::literals;
    m.def("qubit_sweep_small", &qubit_small::sweep,
          "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "a"_a.noconvert(), "inv"_a.noconvert(),
          "rec"_a.noconvert(), "rp"_a.noconvert(), "rt"_a.noconvert(), "rc"_a.noconvert(), "visit"_a.noconvert(),
          "po"_a.noconvert(), "pq"_a.noconvert(), "pk"_a.noconvert(), "dedupe"_a.noconvert(), "nq"_a, "nt"_a);
}
}  // namespace sdim_native
