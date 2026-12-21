// The matching edges of shepherd's "pymatching" decoder, read off a model's mechanisms in one call.
//
// `matching_edges` does in one pass what shepherd.decoders._matching_edges.matching_edge_arrays
// does after `DetectorErrorModel._line_arrays(approximate=True)` for a model without table
// mechanisms: it expands every mechanism into its line mechanisms (`_expand_lines`), numbers the
// equal lines in order of first appearance and merges their probabilities in line order
// (`_line_groups`, `_merge_line_groups`), keeps the lines on one or two detectors as edge keys
// (`_merged_edge_keys`), splits each line on three detectors or more into keys
// (`_split_hyperedges`), and makes one edge per pair of detectors (`_pair_edges`). Each step
// follows its numba kernel operation for operation, with every binary64 operation rounded on its
// own (this file is compiled with -ffp-contract=off) and the C library's log, so the edges are
// those of the numba path bit for bit.
//
// It returns None wherever that path would not run to its end, or might not give these edges:
// anything but a list of mechanisms whose generators are lists of plain dicts of Python ints in
// int64 and whose probabilities are Python floats in [0, 1]; a table mechanism; a dimension that
// is not a prime below 2**31; a mechanism with more than `max_lines` lines; a target outside the
// model; a merge that `_merge_certified` cannot round with certainty; and, in "raise" mode, a
// hyperedge with no split. The caller then takes the numba path, which raises its usual errors.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "compile.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

constexpr double kSplit = 134217729.0;   // 2**27 + 1
constexpr double kMergeTiny = 0x1p-400;
constexpr double kMergeGuard = 0x1p-40;

// sdim.dem._merge_certified.
double merge_certified(double a, double b) {
    if (a >= 1.0 || b >= 1.0) return 1.0;
    if (a == 0.0) return b + 0.0;
    if (b == 0.0) return a + 0.0;
    if (a < kMergeTiny || b < kMergeTiny) return std::numeric_limits<double>::quiet_NaN();
    const double s = a + b;
    const double z = s - a;
    const double e1 = (a - (s - z)) + (b - z);
    double c = kSplit * a;
    const double a_hi = c - (c - a);
    const double a_lo = a - a_hi;
    c = kSplit * b;
    const double b_hi = c - (c - b);
    const double b_lo = b - b_hi;
    const double m = a * b;
    const double e2 = ((a_hi * b_hi - m) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    const double t = s - m;
    const double e3 = -m - (t - s);
    const double r = (e3 + e1) - e2;
    const double g = (std::fabs(e3) + std::fabs(e1) + std::fabs(e2)) * kMergeGuard;
    const double low = t + (r - g);
    if (low == t + (r + g)) return low;
    return std::numeric_limits<double>::quiet_NaN();
}

// sdim.dem._mod_inverse.
int64_t mod_inverse(int64_t a, int64_t m) {
    int64_t t = 0, new_t = 1, r = m, new_r = ((a % m) + m) % m;
    while (new_r != 0) {
        const int64_t q = r / new_r;
        const int64_t tt = t - q * new_t;
        t = new_t;
        new_t = tt;
        const int64_t rr = r - q * new_r;
        r = new_r;
        new_r = rr;
    }
    if (r != 1) return -1;
    return ((t % m) + m) % m;
}

bool is_prime(int64_t n) {
    if (n < 2) return false;
    for (int64_t p = 2; p * p <= n; ++p)
        if (n % p == 0) return false;
    return true;
}

bool exact_int64(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
    if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(value))) {
        out = static_cast<int64_t>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(value)));
        return true;
    }
#endif
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

uint64_t line_hash(const int64_t* tgt, const int64_t* val, int64_t n) {
    uint64_t h = static_cast<uint64_t>(n) * 0xD6E8FEB86659FD93ULL;
    for (int64_t e = 0; e < n; ++e) {
        uint64_t x = static_cast<uint64_t>(tgt[e]) * 0x9E3779B97F4A7C15ULL;
        x ^= static_cast<uint64_t>(val[e]) * 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 31;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 29;
        h = (h ^ x) * 0x100000001B3ULL + static_cast<uint64_t>(e);
    }
    return h ^ (h >> 32);
}

// The mechanisms as flat arrays, read with the GIL held.
struct Mechanisms {
    std::vector<int64_t> gen_ptr{0};   // generators of mechanism i: gen_ptr[i] .. gen_ptr[i + 1]
    std::vector<int64_t> ent_ptr{0};   // entries of generator g: ent_ptr[g] .. ent_ptr[g + 1]
    std::vector<int64_t> tgt, val;     // val reduced mod q into [0, q)
    std::vector<double> prob;          // the probability of each mechanism
    std::vector<double> line_prob;     // the line probability of each mechanism (on "lines" only)
};

// How `read_mechanisms` resolves the decoder's `edges`: "lines" (refusing a mechanism above
// max_lines lines), "auto" ("generators" when a mechanism has more than max_lines lines, as
// shepherd's resolve_edges), or "generators".
enum Form { kLinesForm = 0, kAutoForm = 1, kGeneratorsForm = 2 };

// Reads `mechanisms`, or returns false (with no Python error set) where the numba path must run.
bool read_mechanisms(PyObject* mechs, int64_t d, int64_t max_lines, PyObject* line_probability, Mechanisms& out,
                     int form = kLinesForm, bool* generators = nullptr) {
    if (!PyList_CheckExact(mechs)) return false;
    bool over = form == kGeneratorsForm;
    static PyObject* names[3] = {nullptr, nullptr, nullptr};
    if (names[0] == nullptr) {
        PyObject* g = PyUnicode_InternFromString("generators");
        PyObject* p = PyUnicode_InternFromString("probability");
        PyObject* t = PyUnicode_InternFromString("table");
        if (g == nullptr || p == nullptr || t == nullptr) {
            Py_XDECREF(g);
            Py_XDECREF(p);
            Py_XDECREF(t);
            PyErr_Clear();
            return false;
        }
        // names[0] last: it marks the others as set (all under the GIL).
        names[1] = p;
        names[2] = t;
        names[0] = g;
    }
    const Py_ssize_t n = PyList_GET_SIZE(mechs);
    out.prob.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        // Reading an attribute can run Python code, which could change the list.
        if (PyList_GET_SIZE(mechs) != n) return false;
        nb::object mech = nb::borrow(PyList_GET_ITEM(mechs, i));
        nb::object table = nb::steal(PyObject_GetAttr(mech.ptr(), names[2]));
        if (!table.is_valid()) {
            PyErr_Clear();
            return false;
        }
        if (table.ptr() != Py_None) return false;
        nb::object prob = nb::steal(PyObject_GetAttr(mech.ptr(), names[1]));
        if (!prob.is_valid()) {
            PyErr_Clear();
            return false;
        }
        if (!PyFloat_CheckExact(prob.ptr())) return false;
        const double p = PyFloat_AS_DOUBLE(prob.ptr());
        if (!(p >= 0.0 && p <= 1.0)) return false;
        nb::object gens = nb::steal(PyObject_GetAttr(mech.ptr(), names[0]));
        if (!gens.is_valid()) {
            PyErr_Clear();
            return false;
        }
        if (!PyList_CheckExact(gens.ptr())) return false;
        const Py_ssize_t k = PyList_GET_SIZE(gens.ptr());
        // A mechanism without generators: _subgroup_line_probabilities would still ask for its line probability.
        if (k == 0) return false;
        // (q**k - 1) / (q - 1) lines, checked against max_lines without overflow.
        int64_t lines = 0, power = 1;
        for (Py_ssize_t j = 0; !over && j < k; ++j) {
            lines += power;
            if (lines > max_lines) {
                if (form == kLinesForm) return false;
                over = true;
            }
            // min(power * q, max_lines * q) without overflow (the entry refuses max_lines > INT64_MAX / (q + 1)).
            power = power > max_lines ? max_lines * d : power * d;
        }
        for (Py_ssize_t j = 0; j < k; ++j) {
            PyObject* gen = PyList_GET_ITEM(gens.ptr(), j);
            if (!PyDict_CheckExact(gen)) return false;
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(gen, &pos, &key, &value)) {
                int64_t t, v;
                if (!exact_int64(key, t) || !exact_int64(value, v)) return false;
                out.tgt.push_back(t);
                out.val.push_back(((v % d) + d) % d);
            }
            out.ent_ptr.push_back(static_cast<int64_t>(out.tgt.size()));
        }
        out.gen_ptr.push_back(out.gen_ptr.back() + k);
        out.prob.push_back(p);
    }
    if (PyList_GET_SIZE(mechs) != n) return false;
    if (generators != nullptr) *generators = over;
    if (over) return true;
    // Line probabilities already found, by (rank, probability bits).
    std::vector<std::pair<std::pair<int64_t, uint64_t>, double>> known;
    out.line_prob.reserve(static_cast<std::size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        const double p = out.prob[i];
        const int64_t k = out.gen_ptr[i + 1] - out.gen_ptr[i];
        // sdim.dem._subgroup_line_probabilities.
        double pl = p;
        if (k > 1) {
            if (p == 1.0) {
                pl = 1.0;
            } else if (p == 0.0) {
                pl = 0.0;
            } else {
                uint64_t bits;
                std::memcpy(&bits, &p, sizeof bits);
                const std::pair<int64_t, uint64_t> key{k, bits};
                bool found = false;
                for (const auto& entry : known) {
                    if (entry.first == key) {
                        pl = entry.second;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    nb::object r = nb::steal(PyObject_CallFunction(line_probability, "dLn", p,
                                                                   static_cast<long long>(d), k));
                    if (!r.is_valid()) {
                        PyErr_Clear();
                        return false;
                    }
                    if (!PyFloat_CheckExact(r.ptr())) return false;
                    pl = PyFloat_AS_DOUBLE(r.ptr());
                    known.push_back({key, pl});
                }
            }
        }
        out.line_prob.push_back(pl);
    }
    return PyList_GET_SIZE(mechs) == n;
}

// The distinct lines, in order of first appearance, with their merged probabilities.
struct Lines {
    std::vector<int64_t> ptr{0}, tgt, val;
    std::vector<double> prob;
    int64_t count() const { return static_cast<int64_t>(prob.size()); }
};

enum Status { kOk, kRefuse };

// Residues mod q: the inverses (a table for small q) and reductions without a 64-bit division for q = 2.
struct Field {
    int64_t d;
    std::vector<int64_t> inv;   // inv[a] for 0 < a < q when q is small, else empty
    explicit Field(int64_t d_) : d(d_) {
        if (d <= 4096) {
            inv.assign(static_cast<std::size_t>(d), 0);
            for (int64_t a = 1; a < d; ++a) inv[a] = mod_inverse(a, d);
        }
    }
    int64_t inverse(int64_t a) const { return inv.empty() ? mod_inverse(a, d) : inv[a]; }
    int64_t reduce(uint64_t x) const { return d == 2 ? static_cast<int64_t>(x & 1) : static_cast<int64_t>(x % static_cast<uint64_t>(d)); }
};

// sdim.dem._expand_lines, _line_groups and _merge_line_groups. Every residue is computed as the
// numba kernel computes it, up to when it is reduced mod q, which does not change it.
Status expand_and_merge(const Mechanisms& mm, int64_t d, Lines& lines) {
    const auto n_mech = static_cast<int64_t>(mm.gen_ptr.size()) - 1;
    const Field field(d);
    // More lines or entries than memory holds are refused before they overflow the sums or `size`.
    constexpr int64_t kMostLines = int64_t{1} << 40;
    int64_t capacity = 0, max_k = 0, max_e = 0, entries = 0;
    for (int64_t i = 0; i < n_mech; ++i) {
        const int64_t k = mm.gen_ptr[i + 1] - mm.gen_ptr[i];
        const int64_t n_e = mm.ent_ptr[mm.gen_ptr[i + 1]] - mm.ent_ptr[mm.gen_ptr[i]];
        int64_t lines_k = 0, power = 1;
        for (int64_t j = 0; j < k; ++j) {
            lines_k += power;
            if (lines_k > kMostLines) return kRefuse;
            power = power > kMostLines / d ? kMostLines + 1 : power * d;
        }
        capacity += lines_k;
        if (capacity > kMostLines || (n_e > 0 && lines_k > (kMostLines - entries) / n_e)) return kRefuse;
        entries += lines_k * n_e;
        max_k = std::max(max_k, k);
        max_e = std::max(max_e, n_e);
    }
    // A sum of max_k products of residues fits in 64 bits: one reduction per sum. That is
    // (q - 1)**2 * max_k < 2**64, checked by division (MSVC has no unsigned __int128).
    const uint64_t top = static_cast<uint64_t>(d - 1);
    const uint64_t most = std::numeric_limits<uint64_t>::max();
    const bool one_reduction =
        top == 0 || (top <= most / top && top * top <= most / static_cast<uint64_t>(std::max<int64_t>(max_k, 1)));
    std::size_t size = 16;
    while (size < 2 * static_cast<std::size_t>(capacity)) size <<= 1;
    std::vector<int64_t> slot(size, -1);
    lines.prob.reserve(static_cast<std::size_t>(capacity));
    lines.ptr.reserve(static_cast<std::size_t>(capacity) + 1);
    lines.tgt.reserve(static_cast<std::size_t>(entries));
    lines.val.reserve(static_cast<std::size_t>(entries));
    auto merge_line = [&](const int64_t* tgt, const int64_t* val, int64_t len, double pl) {
        if (!len) return kOk;
        std::size_t s = line_hash(tgt, val, len) & (size - 1);
        for (;;) {
            const int64_t g = slot[s];
            if (g < 0) {
                slot[s] = lines.count();
                lines.tgt.insert(lines.tgt.end(), tgt, tgt + len);
                lines.val.insert(lines.val.end(), val, val + len);
                lines.ptr.push_back(static_cast<int64_t>(lines.tgt.size()));
                lines.prob.push_back(pl);
                return kOk;
            }
            const int64_t c = lines.ptr[g];
            bool same = lines.ptr[g + 1] - c == len;
            for (int64_t e = 0; same && e < len; ++e)
                same = lines.tgt[c + e] == tgt[e] && lines.val[c + e] == val[e];
            if (same) {
                const double a = lines.prob[g];
                if (!(0.0 <= a && a <= 1.0) || !(0.0 <= pl && pl <= 1.0)) return kRefuse;
                const double r = merge_certified(a, pl);
                if (r != r) return kRefuse;
                lines.prob[g] = r;
                return kOk;
            }
            s = (s + 1) & (size - 1);
        }
    };
    // In GF(2) the lines of a generator pair are A, A xor B, B, in that order.
    // Dict keys are distinct within each generator; sorted nonzero supports suffice.
    if (d == 2 && max_k <= 2) {
        std::vector<int64_t> targets(max_e), both(max_e), ones(max_e, 1);
        auto support = [&](int64_t g, auto start) {
            auto end = start;
            for (int64_t e = mm.ent_ptr[g]; e < mm.ent_ptr[g + 1]; ++e)
                if (mm.val[e]) *end++ = mm.tgt[e];
            std::sort(start, end);
            return end;
        };
        for (int64_t i = 0; i < n_mech; ++i) {
            const int64_t g = mm.gen_ptr[i];
            const double pl = mm.line_prob[i];
            auto start = targets.begin();
            auto mid = support(g, start);
            if (merge_line(targets.data(), ones.data(), mid - start, pl) != kOk) return kRefuse;
            if (mm.gen_ptr[i + 1] - g == 2) {
                auto end = support(g + 1, mid);
                auto stop = std::set_symmetric_difference(start, mid, mid, end, both.begin());
                if (merge_line(both.data(), ones.data(), stop - both.begin(), pl) != kOk) return kRefuse;
                if (merge_line(targets.data() + (mid - start), ones.data(), end - mid, pl) != kOk) return kRefuse;
            }
        }
        return kOk;
    }
    std::vector<int64_t> cols(static_cast<std::size_t>(max_e)), mat(static_cast<std::size_t>(max_k * max_e));
    std::vector<int64_t> coeff(static_cast<std::size_t>(max_k)), vals(static_cast<std::size_t>(max_e));
    std::vector<int64_t> ltgt(static_cast<std::size_t>(max_e)), lval(static_cast<std::size_t>(max_e));
    for (int64_t i = 0; i < n_mech; ++i) {
        const int64_t g0 = mm.gen_ptr[i];
        const int64_t k = mm.gen_ptr[i + 1] - g0;
        if (k == 0) continue;
        const int64_t e0 = mm.ent_ptr[g0], e1 = mm.ent_ptr[g0 + k];
        std::copy(mm.tgt.begin() + e0, mm.tgt.begin() + e1, cols.begin());
        std::sort(cols.begin(), cols.begin() + (e1 - e0));
        const auto m = static_cast<int64_t>(std::unique(cols.begin(), cols.begin() + (e1 - e0)) - cols.begin());
        std::fill(mat.begin(), mat.begin() + k * m, 0);
        for (int64_t j = 0; j < k; ++j) {
            for (int64_t e = mm.ent_ptr[g0 + j]; e < mm.ent_ptr[g0 + j + 1]; ++e) {
                const int64_t u = std::lower_bound(cols.begin(), cols.begin() + m, mm.tgt[e]) - cols.begin();
                int64_t x = mat[j * m + u] + mm.val[e];
                if (x >= d) x -= d;
                mat[j * m + u] = x;
            }
        }
        const double pl = mm.line_prob[i];
        for (int64_t lead = 0; lead < k; ++lead) {
            int64_t n_tail = 1;
            for (int64_t r = 0; r < k - lead - 1; ++r) n_tail *= d;
            for (int64_t tail = 0; tail < n_tail; ++tail) {
                std::fill(coeff.begin(), coeff.begin() + k, 0);
                coeff[lead] = 1;
                int64_t x = tail;
                for (int64_t pos = k - 1; pos > lead; --pos) {
                    coeff[pos] = x % d;
                    x /= d;
                }
                int64_t first = -1;
                for (int64_t u = 0; u < m; ++u) {
                    int64_t acc;
                    if (k == 1) {
                        acc = mat[u];
                    } else if (one_reduction) {
                        uint64_t sum = 0;
                        for (int64_t j = lead; j < k; ++j)
                            sum += static_cast<uint64_t>(coeff[j]) * static_cast<uint64_t>(mat[j * m + u]);
                        acc = field.reduce(sum);
                    } else {
                        acc = 0;
                        for (int64_t j = lead; j < k; ++j)
                            if (coeff[j] != 0) acc = (acc + coeff[j] * mat[j * m + u]) % d;
                    }
                    vals[u] = acc;
                    if (acc != 0 && first < 0) first = u;
                }
                if (first < 0) continue;
                const int64_t inv = field.inverse(vals[first]);
                if (inv < 0) return kRefuse;
                int64_t len = 0;
                for (int64_t u = first; u < m; ++u) {
                    if (vals[u] != 0) {
                        ltgt[len] = cols[u];
                        lval[len] = inv == 1 ? vals[u] : field.reduce(static_cast<uint64_t>(vals[u] * inv));
                        ++len;
                    }
                }
                if (merge_line(ltgt.data(), lval.data(), len, pl) != kOk) return kRefuse;
            }
        }
    }
    return kOk;
}

// sdim.dem._generator_line_arrays and _generator_line_kernel, step for step: the lines of each
// mechanism's generators (not of their whole span), each with the mechanism's probability, in
// mechanism order and not merged (`edges_of_lines` merges equal keys). Refuses what that path
// leaves to Python: a target outside [0, n_targets) and a mechanism above _DENSE_MECHANISM_LIMIT.
Status generator_lines(const Mechanisms& mm, int64_t d, int64_t nd, int64_t n_targets, Lines& lines) {
    constexpr int64_t kDenseLimit = int64_t{1} << 16;
    const auto n_mech = static_cast<int64_t>(mm.gen_ptr.size()) - 1;
    for (const int64_t t : mm.tgt)
        if (t < 0 || t >= n_targets) return kRefuse;
    int64_t max_m = 1, max_k = 1;
    for (int64_t i = 0; i < n_mech; ++i) {
        const int64_t k = mm.gen_ptr[i + 1] - mm.gen_ptr[i];
        const int64_t per = mm.ent_ptr[mm.gen_ptr[i + 1]] - mm.ent_ptr[mm.gen_ptr[i]];
        if (k * per > kDenseLimit) return kRefuse;
        max_k = std::max(max_k, k);
        max_m = std::max(max_m, per);
    }
    const Field field(d);
    auto inv2 = [&](int64_t a) { return d == 2 && a == 1 ? int64_t{1} : field.inverse(a); };
    auto mul2 = [&](int64_t x, int64_t y) { return d == 2 ? (x & y) : (x * y) % d; };
    auto sub_mul2 = [&](int64_t x, int64_t c, int64_t y) {
        if (d == 2) return x ^ (c & y);
        int64_t r = x - (c * y) % d;
        if (r < 0) r += d;
        return r;
    };
    std::vector<int64_t> cols(static_cast<std::size_t>(max_m));
    std::vector<int64_t> cand(static_cast<std::size_t>(3 * max_k * max_m)), rref(static_cast<std::size_t>(max_k * max_m));
    std::vector<int64_t> chosen(static_cast<std::size_t>(max_k * max_m)), v(static_cast<std::size_t>(max_m));
    std::vector<int64_t> pivot(static_cast<std::size_t>(max_k)), cls(static_cast<std::size_t>(max_k)),
        lead_inv(static_cast<std::size_t>(max_k)), chosen_pivot(static_cast<std::size_t>(max_k));
    std::vector<int64_t> weight(static_cast<std::size_t>(3 * max_k)), order(static_cast<std::size_t>(3 * max_k));
    auto emit = [&](const int64_t* row, int64_t m, int64_t i) {
        int64_t first = 0;
        while (row[first] == 0) ++first;
        const int64_t inv = inv2(row[first]);
        for (int64_t u = first; u < m; ++u) {
            if (row[u] != 0) {
                lines.tgt.push_back(cols[u]);
                lines.val.push_back(mul2(row[u], inv));
            }
        }
        lines.ptr.push_back(static_cast<int64_t>(lines.tgt.size()));
        lines.prob.push_back(mm.prob[i]);
    };
    for (int64_t i = 0; i < n_mech; ++i) {
        const int64_t g0 = mm.gen_ptr[i];
        const int64_t k = mm.gen_ptr[i + 1] - g0;
        if (k == 0) continue;
        int64_t m = 0;
        for (int64_t e = mm.ent_ptr[g0]; e < mm.ent_ptr[g0 + k]; ++e)
            if (mm.val[e] != 0) cols[m++] = mm.tgt[e];
        if (m == 0) continue;
        std::sort(cols.begin(), cols.begin() + m);
        m = std::unique(cols.begin(), cols.begin() + m) - cols.begin();
        auto col_of = [&](int64_t t) { return std::lower_bound(cols.begin(), cols.begin() + m, t) - cols.begin(); };
        // 1. The generators with a non-zero entry.
        const int64_t n_cand_max = 3 * k;
        std::fill(cand.begin(), cand.begin() + n_cand_max * m, 0);
        int64_t kk = 0;
        for (int64_t j = 0; j < k; ++j) {
            bool nonzero = false;
            for (int64_t e = mm.ent_ptr[g0 + j]; e < mm.ent_ptr[g0 + j + 1]; ++e) {
                if (mm.val[e] != 0) {
                    cand[kk * m + col_of(mm.tgt[e])] = mm.val[e];
                    nonzero = true;
                }
            }
            if (nonzero) ++kk;
        }
        if (kk == 1) {
            emit(cand.data(), m, i);
            continue;
        }
        // 2. The reduced row echelon form of the span, rows in order of their pivots.
        std::copy(cand.begin(), cand.begin() + kk * m, rref.begin());
        int64_t rank = 0;
        for (int64_t c = 0; c < m && rank < kk; ++c) {
            int64_t p = -1;
            for (int64_t a = rank; a < kk; ++a) {
                if (rref[a * m + c] != 0) {
                    p = a;
                    break;
                }
            }
            if (p < 0) continue;
            if (p != rank)
                for (int64_t u = 0; u < m; ++u) std::swap(rref[p * m + u], rref[rank * m + u]);
            const int64_t inv = inv2(rref[rank * m + c]);
            if (inv != 1)
                for (int64_t u = 0; u < m; ++u) rref[rank * m + u] = mul2(rref[rank * m + u], inv);
            for (int64_t a = 0; a < kk; ++a) {
                if (a == rank) continue;
                const int64_t f = rref[a * m + c];
                if (f != 0)
                    for (int64_t u = 0; u < m; ++u) rref[a * m + u] = sub_mul2(rref[a * m + u], f, rref[rank * m + u]);
            }
            pivot[rank] = c;
            ++rank;
        }
        // 3. The candidates: generators, rows, and differences within each parallel class.
        int64_t n_cand = kk;
        for (int64_t a = 0; a < rank; ++a, ++n_cand)
            std::copy(rref.begin() + a * m, rref.begin() + (a + 1) * m, cand.begin() + n_cand * m);
        for (int64_t a = 0; a < rank; ++a) {
            cls[a] = -1;
            lead_inv[a] = 0;
        }
        int64_t n_cls = 0;
        for (int64_t a = 0; a < rank; ++a) {
            const int64_t pa = pivot[a];
            if (cols[pa] >= nd) continue;
            int64_t count = 0, first = -1;
            for (int64_t u = 0; u < m; ++u) {
                if (u != pa && cols[u] < nd && rref[a * m + u] != 0) {
                    ++count;
                    if (first < 0) first = u;
                }
            }
            if (count < 2) continue;
            lead_inv[a] = inv2(rref[a * m + first]);
            for (int64_t b = 0; b < a; ++b) {
                if (cls[b] < 0) continue;
                const int64_t pb = pivot[b];
                bool same = true;
                for (int64_t u = 0; u < m; ++u) {
                    if (u == pa || u == pb || cols[u] >= nd) continue;
                    if (mul2(rref[a * m + u], lead_inv[a]) != mul2(rref[b * m + u], lead_inv[b])) {
                        same = false;
                        break;
                    }
                }
                if (same) {
                    cls[a] = cls[b];
                    break;
                }
            }
            if (cls[a] < 0) cls[a] = n_cls++;
        }
        for (int64_t c = 0; c < n_cls; ++c) {
            int64_t prev = -1;
            for (int64_t a = 0; a < rank; ++a) {
                if (cls[a] != c) continue;
                if (prev >= 0) {
                    const int64_t c1 = lead_inv[prev], c2 = lead_inv[a];
                    for (int64_t u = 0; u < m; ++u)
                        cand[n_cand * m + u] = sub_mul2(mul2(rref[prev * m + u], c1), c2, rref[a * m + u]);
                    ++n_cand;
                }
                prev = a;
            }
        }
        // 4. Greedy by weight, stable: the generators first among equal weights, then the rows.
        for (int64_t x = 0; x < n_cand; ++x) {
            weight[x] = 0;
            for (int64_t u = 0; u < m; ++u)
                if (cand[x * m + u] != 0 && cols[u] < nd) ++weight[x];
            order[x] = x;
        }
        for (int64_t x = 1; x < n_cand; ++x) {
            const int64_t t = order[x];
            int64_t y = x;
            while (y > 0 && weight[order[y - 1]] > weight[t]) {
                order[y] = order[y - 1];
                --y;
            }
            order[y] = t;
        }
        std::fill(chosen.begin(), chosen.begin() + rank * m, 0);
        int64_t n_chosen = 0;
        for (int64_t o = 0; o < n_cand; ++o) {
            const int64_t x = order[o];
            std::copy(cand.begin() + x * m, cand.begin() + (x + 1) * m, v.begin());
            for (int64_t b = 0; b < n_chosen; ++b) {
                const int64_t f = v[chosen_pivot[b]];
                if (f != 0)
                    for (int64_t u = 0; u < m; ++u) v[u] = sub_mul2(v[u], f, chosen[b * m + u]);
            }
            int64_t p = -1;
            for (int64_t u = 0; u < m; ++u) {
                if (v[u] != 0) {
                    p = u;
                    break;
                }
            }
            if (p < 0) continue;
            const int64_t inv = inv2(v[p]);
            for (int64_t u = 0; u < m; ++u) v[u] = mul2(v[u], inv);
            for (int64_t b = 0; b < n_chosen; ++b) {
                const int64_t f = chosen[b * m + p];
                if (f != 0)
                    for (int64_t u = 0; u < m; ++u) chosen[b * m + u] = sub_mul2(chosen[b * m + u], f, v[u]);
            }
            std::copy(v.begin(), v.begin() + m, chosen.begin() + n_chosen * m);
            chosen_pivot[n_chosen] = p;
            ++n_chosen;
            emit(cand.data() + x * m, m, i);
            if (n_chosen == rank) break;
        }
    }
    return kOk;
}

struct Edges {
    std::vector<int64_t> u, cu, v, cv, obs;
    std::vector<double> weight;
    int64_t dropped = 0;
};

struct EdgeKeys {
    std::vector<int64_t> rep;  // representative line of each key, in first-appearance order
    std::vector<double> merged;
    std::vector<int64_t> hyper;

    Status merge(int64_t g, double p) {
        const double a = merged[g];
        if (!(0.0 <= a && a <= 1.0) || !(0.0 <= p && p <= 1.0)) return kRefuse;
        const double r = merge_certified(a, p);
        if (r != r) return kRefuse;
        merged[g] = r;
        return kOk;
    }
};

// _merged_edge_keys. For generator lines, merge equal keys in line order.
Status collect_edge_keys(const Lines& L, int64_t d, int64_t nd, bool distinct, EdgeKeys& keys) {
    const int64_t n_lines = L.count();
    const int64_t* lptr = L.ptr.data();
    const int64_t* ltgt = L.tgt.data();
    const int64_t* lval = L.val.data();
    auto& rep = keys.rep;
    std::size_t size = 16;
    if (!distinct)
        while (size < 2 * static_cast<std::size_t>(n_lines)) size <<= 1;
    std::vector<int64_t> slot(distinct ? 0 : size, -1);
    for (int64_t line = 0; line < n_lines; ++line) {
        const int64_t start = lptr[line], stop = lptr[line + 1];
        if (stop == start || lval[start] != 1) return kRefuse;
        int64_t n_det = 0;
        for (int64_t e = start; e < stop; ++e) {
            if (e > start && ltgt[e] <= ltgt[e - 1]) return kRefuse;
            if (lval[e] <= 0 || lval[e] >= d || ltgt[e] < 0) return kRefuse;
            if (ltgt[e] < nd) ++n_det;
        }
        if (n_det == 0) continue;
        if (n_det > 2) {
            keys.hyper.push_back(line);
            continue;
        }
        if (!distinct) {
            const int64_t len = stop - start;
            std::size_t s = line_hash(ltgt + start, lval + start, len) & (size - 1);
            bool same = false;
            for (;; s = (s + 1) & (size - 1)) {
                const int64_t g = slot[s];
                if (g < 0) break;
                const int64_t c = lptr[rep[g]];
                same = lptr[rep[g] + 1] - c == len;
                for (int64_t e = 0; same && e < len; ++e)
                    same = ltgt[c + e] == ltgt[start + e] && lval[c + e] == lval[start + e];
                if (same) {
                    if (keys.merge(g, L.prob[line]) != kOk) return kRefuse;
                    break;
                }
            }
            if (same) continue;
            slot[s] = static_cast<int64_t>(rep.size());
        }
        rep.push_back(line);
        keys.merged.push_back(L.prob[line]);
    }
    return kOk;
}

// A key can cancel the leading detector only if all its detectors are still nonzero.
bool subtract_edge_key(const Lines& L, int64_t line, int64_t d, int64_t nd, const std::vector<int64_t>& dets,
                       int64_t first, int64_t* row, int64_t width) {
    const auto m = static_cast<int64_t>(dets.size());
    int64_t coef_first = 0;
    for (int64_t e = L.ptr[line]; e < L.ptr[line + 1]; ++e) {
        const int64_t t = L.tgt[e];
        if (t >= nd) continue;
        const auto u = std::find(dets.begin(), dets.end(), t) - dets.begin();
        if (u == m || row[u] == 0) return false;
        if (u == first) coef_first = L.val[e];
    }
    const int64_t c = (row[first] * mod_inverse(coef_first, d)) % d;
    int64_t* next = row + width;
    for (int64_t u = 0; u < width; ++u) next[u] = row[u];
    for (int64_t e = L.ptr[line]; e < L.ptr[line + 1]; ++e) {
        const int64_t t = L.tgt[e];
        const int64_t u = t < nd ? std::find(dets.begin(), dets.end(), t) - dets.begin() : m + t - nd;
        int64_t r = next[u] - (c * L.val[e]) % d;
        if (r < 0) r += d;
        next[u] = r;
    }
    return true;
}

Status split_hyperedges(const Lines& L, int64_t d, int64_t nd, int64_t no, int hyper_mode, EdgeKeys& keys,
                        int64_t& dropped_count) {
    const int64_t* lptr = L.ptr.data();
    const int64_t* ltgt = L.tgt.data();
    const int64_t* lval = L.val.data();
    const auto& rep = keys.rep;
    const auto& hyper = keys.hyper;
    const auto n_keys = static_cast<int64_t>(rep.size());
    dropped_count = static_cast<int64_t>(hyper.size());
    if (!hyper.empty() && hyper_mode != 1) {
        // _split_hyperedges: the keys of each detector, in key order.
        std::vector<int64_t> adj_ptr(static_cast<std::size_t>(nd + 1), 0);
        for (int64_t g = 0; g < n_keys; ++g)
            for (int64_t e = lptr[rep[g]]; e < lptr[rep[g] + 1]; ++e)
                if (ltgt[e] < nd) ++adj_ptr[ltgt[e] + 1];
        for (int64_t t = 0; t < nd; ++t) adj_ptr[t + 1] += adj_ptr[t];
        std::vector<int64_t> adj(static_cast<std::size_t>(adj_ptr[nd]));
        std::vector<int64_t> fill(adj_ptr.begin(), adj_ptr.end() - 1);
        for (int64_t g = 0; g < n_keys; ++g)
            for (int64_t e = lptr[rep[g]]; e < lptr[rep[g] + 1]; ++e)
                if (ltgt[e] < nd) adj[fill[ltgt[e]]++] = g;
        int64_t dropped = 0;
        std::vector<int64_t> dets, vecs, pos, lead, chosen;
        for (const int64_t h : hyper) {
            const int64_t start = lptr[h];
            int64_t m = 0;
            for (int64_t e = start; e < lptr[h + 1]; ++e)
                if (ltgt[e] < nd) ++m;
            dets.assign(static_cast<std::size_t>(m), 0);
            const int64_t width = m + no;
            const int64_t depth_max = m + 1;
            vecs.assign(static_cast<std::size_t>((depth_max + 1) * width), 0);
            for (int64_t e = start; e < lptr[h + 1]; ++e) {
                const int64_t t = ltgt[e];
                if (t < nd) {
                    dets[e - start] = t;
                    vecs[e - start] = lval[e];
                } else {
                    vecs[m + t - nd] = lval[e];
                }
            }
            pos.assign(static_cast<std::size_t>(depth_max + 1), -1);
            lead.assign(static_cast<std::size_t>(depth_max + 1), 0);
            chosen.assign(static_cast<std::size_t>(depth_max + 1), 0);
            int64_t depth = 0;
            bool found = false;
            while (depth >= 0) {
                int64_t* row = vecs.data() + depth * width;
                if (pos[depth] < 0) {
                    int64_t first = 0;
                    while (first < width && row[first] == 0) ++first;
                    if (first == width) {
                        found = true;
                        break;
                    }
                    if (first >= m) {
                        // Only observables remain: this split cannot match the hyperedge.
                        --depth;
                        continue;
                    }
                    lead[depth] = first;
                    pos[depth] = adj_ptr[dets[first]];
                }
                const int64_t first = lead[depth];
                const int64_t stop = adj_ptr[dets[first] + 1];
                bool moved = false;
                while (pos[depth] < stop) {
                    const int64_t g = adj[pos[depth]];
                    ++pos[depth];
                    if (!subtract_edge_key(L, rep[g], d, nd, dets, first, row, width)) continue;
                    chosen[depth] = g;
                    pos[depth + 1] = -1;
                    ++depth;
                    moved = true;
                    break;
                }
                if (!moved) --depth;
            }
            if (!found) {
                if (hyper_mode == 2) return kRefuse;
                ++dropped;
                continue;
            }
            const double p = L.prob[h];
            for (int64_t level = 0; level < depth; ++level)
                if (keys.merge(chosen[level], p) != kOk) return kRefuse;
        }
        dropped_count = dropped;
    }
    return kOk;
}

// _pair_edges, over the keys sorted by (pair_u, pair_v, key).
void append_pair_edges(const Lines& L, const EdgeKeys& keys, int64_t d, int64_t nd, int64_t no, double min_q,
                       Edges& out) {
    const int64_t* lptr = L.ptr.data();
    const int64_t* ltgt = L.tgt.data();
    const int64_t* lval = L.val.data();
    const auto& rep = keys.rep;
    const auto& merged = keys.merged;
    const auto n_keys = static_cast<int64_t>(rep.size());
    std::vector<int64_t> pair_u(static_cast<std::size_t>(n_keys)), pair_v(static_cast<std::size_t>(n_keys));
    for (int64_t g = 0; g < n_keys; ++g) {
        const int64_t first = lptr[rep[g]];
        pair_u[g] = ltgt[first];
        pair_v[g] = lptr[rep[g] + 1] - first > 1 && ltgt[first + 1] < nd ? ltgt[first + 1] : -1;
    }
    std::vector<int64_t> order(static_cast<std::size_t>(n_keys));
    for (int64_t g = 0; g < n_keys; ++g) order[g] = g;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (pair_u[a] != pair_u[b]) return pair_u[a] < pair_u[b];
        if (pair_v[a] != pair_v[b]) return pair_v[a] < pair_v[b];
        return a < b;
    });
    const double dd = static_cast<double>(d);
    const double d1 = static_cast<double>(d - 1);
    int64_t i = 0;
    while (i < n_keys) {
        const int64_t u = pair_u[order[i]], v = pair_v[order[i]];
        int64_t j = i, best = order[i];
        double keep = 1.0;
        while (j < n_keys && pair_u[order[j]] == u && pair_v[order[j]] == v) {
            const int64_t g = order[j];
            const double p = merged[g];
            if (p > merged[best]) best = g;
            keep = keep * (1.0 - p * d1 / dd);
            ++j;
        }
        double s = 1.0 - keep;
        if (min_q > s) s = min_q;
        if (0.5 < s) s = 0.5;
        out.weight.push_back(std::log((1.0 - s) / s));
        out.u.push_back(u);
        out.v.push_back(v);
        int64_t cu = 0, cv = 0;
        const std::size_t row = out.obs.size();
        out.obs.resize(row + static_cast<std::size_t>(no), 0);
        const int64_t line = rep[best];
        for (int64_t e = lptr[line]; e < lptr[line + 1]; ++e) {
            const int64_t t = ltgt[e];
            if (t == u) {
                cu = lval[e];
            } else if (t == v) {
                cv = lval[e];
            } else if (t >= nd) {
                out.obs[row + static_cast<std::size_t>(t - nd)] = lval[e];
            }
        }
        out.cu.push_back(cu);
        out.cv.push_back(cv);
        i = j;
    }
}

Status edges_of_lines(const Lines& L, int64_t d, int64_t nd, int64_t no, int hyper_mode, double min_q, Edges& out,
                      bool distinct = true) {
    EdgeKeys keys;
    if (collect_edge_keys(L, d, nd, distinct, keys) != kOk) return kRefuse;
    if (split_hyperedges(L, d, nd, no, hyper_mode, keys, out.dropped) != kOk) return kRefuse;
    append_pair_edges(L, keys, d, nd, no, min_q, out);
    return kOk;
}

template <typename T>
nb::object to_array(std::vector<T>&& data, std::initializer_list<std::size_t> shape) {
    auto* owned = new std::vector<T>(std::move(data));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner).cast();
}

nb::object columns_of(const int64_t* pu, const int64_t* pcu, const int64_t* pv, const int64_t* pcv, const double* pw,
                      const int64_t* po, int64_t m, int64_t nd, int64_t no, bool binary, double max_weight);

nb::object matching_edges(nb::handle mechanisms, int64_t d, int64_t nd, int64_t no, int64_t max_lines,
                          nb::handle line_probability, int hyper_mode, double min_q, double max_weight) {
    if (d < 2 || d > 2147483647 || !is_prime(d) || nd < 0 || no < 0 || nd > INT64_MAX - no || max_lines < 1 ||
        max_lines > INT64_MAX / (d + 1) || hyper_mode < 0 || hyper_mode > 2 || !(min_q > 0.0))
        return nb::none();
    Mechanisms mm;
    if (!read_mechanisms(mechanisms.ptr(), d, max_lines, line_probability.ptr(), mm)) return nb::none();
    Lines lines;
    Edges edges;
    bool ok = false;
    {
        // No Python object is made or released here: None is returned once the GIL is back.
        nb::gil_scoped_release release;
        ok = expand_and_merge(mm, d, lines) == kOk;
        for (std::size_t e = 0; ok && e < lines.tgt.size(); ++e)
            ok = lines.tgt[e] >= 0 && lines.tgt[e] < nd + no;
        ok = ok && edges_of_lines(lines, d, nd, no, hyper_mode, min_q, edges) == kOk;
    }
    if (!ok) return nb::none();
    const std::size_t m = edges.u.size();
    // With a max_weight, also `graph_columns` of these edges (None where it refuses them).
    nb::object columns;
    if (max_weight >= 0)
        columns = columns_of(edges.u.data(), edges.cu.data(), edges.v.data(), edges.cv.data(), edges.weight.data(),
                             edges.obs.data(), static_cast<int64_t>(m), nd, no, d == 2, max_weight);
    nb::object result = nb::make_tuple(to_array(std::move(edges.u), {m}), to_array(std::move(edges.cu), {m}),
                          to_array(std::move(edges.v), {m}), to_array(std::move(edges.cv), {m}),
                          to_array(std::move(edges.obs), {m, static_cast<std::size_t>(no)}),
                          to_array(std::move(edges.weight), {m}), edges.dropped);
    if (max_weight < 0) return result;
    return nb::make_tuple(result, columns);
}

using I64 = nb::ndarray<const int64_t, nb::c_contig, nb::device::cpu>;
using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

int64_t mod2(int64_t x) { return ((x % 2) + 2) % 2; }

// shepherd's `_batch_edges` (pymatching_binarized_qudit_syndromes.py), operation for operation.
bool batch_edges(const int64_t* cu, const int64_t* v, const int64_t* cv, const double* w, int64_t m) {
    for (int64_t k = 0; k < m; ++k)
        if (mod2(cu[k]) != 1 || (v[k] >= 0 && mod2(cv[k]) != 1)) return false;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    bool integral = true;
    for (int64_t k = 0; k < m; ++k) {
        const double x = w[k];
        if (!std::isfinite(x)) return false;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        if (integral && std::floor(x) != x) integral = false;
    }
    if (lo <= 0) return false;
    const double scale = integral ? 1.0 : 16777215.0 / hi;
    return lo * scale >= 1;
}

// What shepherd's CompiledMatchingDecoder._build derives from its edges before it loads the
// PyMatching graph: whether `_batch_applies` (for q = 2, `binary`), the arrays of
// `_check_columns` with the observables as fault ids when it does, and the detectors with an
// edge. None wherever that path might differ: a node outside [0, nd) (v = -1 is the boundary),
// a self-loop, a weight above `max_weight` in absolute value or not a number, observables that
// are not m rows of `no`, or no edges. The caller then takes its own path.
struct Columns {
    bool batch = false;
    int64_t nodes = 0, rows = 0;
    std::vector<int64_t> indices, indptr, ids, fptr;
    std::vector<uint8_t> has_edge;
};

bool find_columns(const int64_t* pu, const int64_t* pcu, const int64_t* pv, const int64_t* pcv, const double* pw,
                  const int64_t* po, int64_t m, int64_t nd, int64_t no, bool binary, double max_weight, Columns& c) {
    if (m == 0 || no < 0 || nd < 1) return false;
    for (int64_t k = 0; k < m; ++k) {
        if (pu[k] < 0 || pu[k] >= nd || pv[k] < -1 || pv[k] >= nd || pu[k] == pv[k] || !(std::fabs(pw[k]) <= max_weight))
            return false;
    }
    c.batch = binary && no > 0 && batch_edges(pcu, pv, pcv, pw, m);
    c.indptr.assign(static_cast<std::size_t>(m + 1), 0);
    c.fptr.assign(static_cast<std::size_t>(m + 1), 0);
    c.has_edge.assign(static_cast<std::size_t>(nd), 0);
    int64_t* indptr = c.indptr.data();
    int64_t* fptr = c.fptr.data();
    for (int64_t k = 0; k < m; ++k) {
        indptr[k + 1] = indptr[k] + (pv[k] >= 0 ? 2 : 1);
        c.nodes = std::max(c.nodes, std::max(pu[k], pv[k]) + 1);
        c.has_edge[pu[k]] = 1;
        if (pv[k] >= 0) c.has_edge[pv[k]] = 1;
        fptr[k + 1] = fptr[k];
        if (c.batch)
            for (int64_t o = 0; o < no; ++o)
                if (po[k * no + o] % 2 != 0) {
                    ++fptr[k + 1];
                    c.rows = std::max(c.rows, o + 1);
                }
    }
    c.indices.assign(static_cast<std::size_t>(indptr[m]), 0);
    c.ids.assign(static_cast<std::size_t>(fptr[m]), 0);
    for (int64_t k = 0; k < m; ++k) {
        c.indices[indptr[k]] = pu[k];
        if (pv[k] >= 0) c.indices[indptr[k] + 1] = pv[k];
        int64_t j = fptr[k];
        if (c.batch)
            for (int64_t o = 0; o < no; ++o)
                if (po[k * no + o] % 2 != 0) c.ids[j++] = o;
    }
    return true;
}

nb::object columns_of(const int64_t* pu, const int64_t* pcu, const int64_t* pv, const int64_t* pcv, const double* pw,
                      const int64_t* po, int64_t m, int64_t nd, int64_t no, bool binary, double max_weight) {
    Columns c;
    if (!find_columns(pu, pcu, pv, pcv, pw, po, m, nd, no, binary, max_weight, c)) return nb::none();
    const std::size_t ni = c.indices.size(), nf = c.ids.size(), mp = static_cast<std::size_t>(m + 1);
    std::vector<uint8_t> ones(std::max(ni, nf), 1);
    auto* mask = new std::vector<uint8_t>(std::move(c.has_edge));
    nb::capsule owner(mask, [](void* p) noexcept { delete static_cast<std::vector<uint8_t>*>(p); });
    std::size_t shape[1] = {static_cast<std::size_t>(nd)};
    nb::object matchable =
        nb::ndarray<nb::numpy, bool>(reinterpret_cast<bool*>(mask->data()), 1, shape, owner).cast();
    return nb::make_tuple(c.batch, to_array(std::move(ones), {std::max(ni, nf)}), to_array(std::move(c.indices), {ni}),
                          to_array(std::move(c.indptr), {mp}), c.nodes, to_array(std::move(c.ids), {nf}),
                          to_array(std::move(c.fptr), {mp}), c.rows, matchable);
}

// `matching_edges` with a max_weight, its arrays packed into three (every array made for Python
// costs about as much as the rest of a small model's work): (ints, weight, bytes, dropped, cols)
// with ints = [u, cu, v, cv, obs (m rows of no), indices, indptr, ids, fptr] (int64), weight (m
// float64) and bytes = [ones (max(len(indices), len(ids)) bytes of 1), has_edge (nd)] (uint8),
// and cols = (batch, nodes, rows, len(indices), len(ids)), or None where `graph_columns` refuses
// the edges (ints and bytes then end after obs and hold no byte). None where `matching_edges` is.
nb::object matching_graph(nb::handle mechanisms, int64_t d, int64_t nd, int64_t no, int64_t max_lines,
                          nb::handle line_probability, int hyper_mode, double min_q, double max_weight,
                          int form) {
    if (d < 2 || d > 2147483647 || !is_prime(d) || nd < 0 || no < 0 || nd > INT64_MAX - no || max_lines < 1 ||
        max_lines > INT64_MAX / (d + 1) || hyper_mode < 0 || hyper_mode > 2 || !(min_q > 0.0) ||
        !(max_weight >= 0) || form < kLinesForm || form > kGeneratorsForm)
        return nb::none();
    Mechanisms mm;
    bool generators = false;
    if (!read_mechanisms(mechanisms.ptr(), d, max_lines, line_probability.ptr(), mm, form, &generators))
        return nb::none();
    Lines lines;
    Edges edges;
    Columns c;
    bool ok = false, cols = false;
    std::vector<int64_t> ints;
    std::vector<uint8_t> bytes;
    {
        nb::gil_scoped_release release;
        if (generators) {
            ok = generator_lines(mm, d, nd, nd + no, lines) == kOk;
        } else {
            ok = expand_and_merge(mm, d, lines) == kOk;
            for (std::size_t e = 0; ok && e < lines.tgt.size(); ++e)
                ok = lines.tgt[e] >= 0 && lines.tgt[e] < nd + no;
        }
        ok = ok && edges_of_lines(lines, d, nd, no, hyper_mode, min_q, edges, !generators) == kOk;
        if (ok) {
            const auto m = static_cast<int64_t>(edges.u.size());
            cols = find_columns(edges.u.data(), edges.cu.data(), edges.v.data(), edges.cv.data(), edges.weight.data(),
                                edges.obs.data(), m, nd, no, d == 2, max_weight, c);
            std::size_t total = 4 * edges.u.size() + edges.obs.size();
            if (cols) total += c.indices.size() + c.indptr.size() + c.ids.size() + c.fptr.size();
            ints.reserve(total);
            for (const auto* part : {&edges.u, &edges.cu, &edges.v, &edges.cv, &edges.obs})
                ints.insert(ints.end(), part->begin(), part->end());
            if (cols) {
                for (const auto* part : {&c.indices, &c.indptr, &c.ids, &c.fptr})
                    ints.insert(ints.end(), part->begin(), part->end());
                bytes.assign(std::max(c.indices.size(), c.ids.size()), 1);
                bytes.insert(bytes.end(), c.has_edge.begin(), c.has_edge.end());
            }
        }
    }
    if (!ok) return nb::none();
    nb::object info = cols ? nb::object(nb::make_tuple(c.batch, c.nodes, c.rows, c.indices.size(), c.ids.size()))
                           : nb::none();
    return nb::make_tuple(sdim_native::numpy_array(std::move(ints)), sdim_native::numpy_array(std::move(edges.weight)),
                          sdim_native::numpy_array(std::move(bytes)), edges.dropped, info, generators);
}

nb::object graph_columns(I64 u, I64 cu, I64 v, I64 cv, F64 w, I64 obs, int64_t nd, int64_t no, bool binary,
                         double max_weight) {
    const int64_t m = static_cast<int64_t>(u.size());
    if (u.ndim() != 1 || cu.ndim() != 1 || v.ndim() != 1 || cv.ndim() != 1 ||
        static_cast<int64_t>(cu.size()) != m || static_cast<int64_t>(v.size()) != m ||
        static_cast<int64_t>(cv.size()) != m || static_cast<int64_t>(w.size()) != m || obs.ndim() < 1 ||
        static_cast<int64_t>(obs.shape(0)) != m || no < 0 || (m > 0 && no > INT64_MAX / m) ||
        static_cast<int64_t>(obs.size()) != m * no)
        return nb::none();
    return columns_of(u.data(), cu.data(), v.data(), cv.data(), w.data(), obs.data(), m, nd, no, binary, max_weight);
}

}  // namespace

namespace sdim_native {

void bind_dem_edges(nb::module_& m) {
    m.def("matching_edges", &matching_edges, "mechanisms"_a, "d"_a, "nd"_a, "no"_a, "max_lines"_a,
          "line_probability"_a, "hyper_mode"_a, "min_q"_a, "max_weight"_a = -1.0,
          "The edges of shepherd's matching decoder for a model's mechanisms (see dem_edges.cpp), or None; "
          "with a max_weight >= 0, (the edges, their graph_columns).");
    m.def("matching_graph", &matching_graph, "mechanisms"_a, "d"_a, "nd"_a, "no"_a, "max_lines"_a,
          "line_probability"_a, "hyper_mode"_a, "min_q"_a, "max_weight"_a, "form"_a = 0,
          "matching_edges with a max_weight, its arrays packed into three (see dem_edges.cpp), and whether "
          "it took the generators (form 0 lines, 1 auto, 2 generators), or None.");
    m.def("graph_columns", &graph_columns, "u"_a.noconvert(), "cu"_a.noconvert(), "v"_a.noconvert(),
          "cv"_a.noconvert(), "w"_a.noconvert(), "obs"_a.noconvert(), "nd"_a, "no"_a, "binary"_a, "max_weight"_a,
          "The batch flag, check-matrix columns and matchable detectors of shepherd's matching decoder, or None.");
}

}  // namespace sdim_native
