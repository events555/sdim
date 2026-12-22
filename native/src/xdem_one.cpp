// The first questions about a file that was just read, answered in one call from the arrays of
// xdem_read: one shot, the law of some lines, and the number of lines that rotate.
//
// Each repeats a routine of sdim/_magic_xdem.py bit for bit: the draw of XdemModel.sample at one
// shot with an int seed (NumPy's SeedSequence, PCG64 and binomial), _law_bits and
// _half_weight_solution, and the unconditioned part of law.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "numpy_out.hpp"
#include "seed_mixer.hpp"
#include "xdem_one.hpp"

namespace nb = nanobind;

#if defined(__SIZEOF_INT128__)
namespace {

using Indices = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Weights = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Row = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// ------------------------------------------------------------------- NumPy's stream
// np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key)) for a seed below 2**64.
struct Pcg64 {
    using U128 = unsigned __int128;
    U128 state, inc;

    Pcg64(uint64_t value, std::initializer_list<uint32_t> key) {
        // A spawn key pads the entropy to the four words of the pool.
        const uint32_t entropy[4] = {static_cast<uint32_t>(value), static_cast<uint32_t>(value >> 32), 0, 0};
        sdim_native::SeedMixer mixer;
        uint32_t pool[4];
        for (int i = 0; i < 4; ++i) pool[i] = mixer.hashmix(entropy[i]);
        for (int src = 0; src < 4; ++src)
            for (int dst = 0; dst < 4; ++dst)
                if (src != dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(pool[src]));
        for (uint32_t word : key)
            for (int dst = 0; dst < 4; ++dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(word));
        uint32_t h = 0x8b51f9ddu;
        uint64_t seed[4] = {};
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i % 4] ^ h;
            h *= 0x58f38dedu;
            v *= h;
            seed[i / 2] |= static_cast<uint64_t>(v ^ (v >> 16)) << (32 * (i % 2));
        }
        inc = ((U128{seed[2]} << 64 | seed[3]) << 1) | 1;
        state = ((U128{seed[0]} << 64 | seed[1]) + inc) * multiplier() + inc;
    }

    static U128 multiplier() { return (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL; }

    uint64_t next() {
        state = state * multiplier() + inc;
        return std::rotr(static_cast<uint64_t>(state ^ (state >> 64)), static_cast<int>(state >> 122));
    }

    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    // Generator.binomial(1, p): NumPy inverts, and for p above 1/2 it inverts 1 - p.
    int bernoulli(double p) {
        if (p == 0.0) return 0;
        const bool flipped = !(p <= 0.5);
        const double r = flipped ? 1.0 - p : p, q = 1.0 - r;
        const double qn = std::exp(1.0 * std::log(q)), np = 1.0 * r;
        const int bound = static_cast<int>(std::min(1.0, np + 10.0 * std::sqrt(np * q + 1)));
        int x = 0;
        double px = qn, u = uniform();
        while (u > px) {
            if (++x > bound) {
                x = 0;
                px = qn;
                u = uniform();
            } else {
                u -= px;
                px = ((1 - x + 1) * r * px) / (x * q);
            }
        }
        return flipped ? 1 - x : x;
    }
};

// ------------------------------------------------------------------- bit rows
using Bits = std::vector<uint64_t>;

bool get(const Bits& v, size_t i) { return (v[i >> 6] >> (i & 63)) & 1; }
void flip(Bits& v, size_t i) { v[i >> 6] ^= uint64_t{1} << (i & 63); }
void add(Bits& v, const Bits& other) {
    for (size_t i = 0; i < v.size(); ++i) v[i] ^= other[i];
}
// The lowest set bit, or -1.
int64_t lowest(const Bits& v) {
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i]) return static_cast<int64_t>(64 * i) + std::countr_zero(v[i]);
    return -1;
}

// A reduced basis {pivot: row}, each pivot set in its own row only (_insert, _reduce_into).
using Basis = std::map<int64_t, Bits>;

void reduce(const Basis& basis, Bits& v) {
    for (const auto& [pivot, row] : basis)
        if (get(v, pivot)) add(v, row);
}

void insert(Basis& basis, Bits v) {
    reduce(basis, v);
    const int64_t low = lowest(v);
    if (low < 0) return;
    for (auto& [pivot, row] : basis)
        if (get(row, low)) add(row, v);
    basis.emplace(low, std::move(v));
}

// Rows reduced by one another in the order given, with the combination that made each
// (the two eliminations of _half_weight_solution). Returns the combinations that gave zero.
std::vector<Bits> relations(const std::vector<Bits>& rows, size_t words) {
    std::map<int64_t, std::pair<Bits, Bits>> basis;
    std::vector<Bits> zero;
    for (size_t i = 0; i < rows.size(); ++i) {
        Bits v = rows[i], comb(words);
        flip(comb, i);
        int64_t low;
        while ((low = lowest(v)) >= 0) {
            const auto found = basis.find(low);
            if (found == basis.end()) break;
            add(v, found->second.first);
            add(comb, found->second.second);
        }
        if (low >= 0)
            basis.emplace(low, std::make_pair(std::move(v), std::move(comb)));
        else
            zero.push_back(std::move(comb));
    }
    return zero;
}

Bits half_weight_solution(const std::vector<Bits>& kappas) {
    const size_t words = (kappas.size() + 63) / 64;
    Bits y(words);
    const std::vector<Bits> kernel = relations(kappas, words);
    if (kernel.empty()) return y;
    const size_t k = kernel.size(), kwords = (k + 63) / 64;
    std::vector<Bits> gram(k, Bits(kwords));
    for (size_t i = 0; i < k; ++i)
        for (size_t j = 0; j < k; ++j) {
            int parity = 0;
            for (size_t w = 0; w < words; ++w) parity ^= std::popcount(kernel[i][w] & kernel[j][w]) & 1;
            if (parity) flip(gram[i], j);
        }
    Basis radical;
    for (const Bits& comb : relations(gram, kwords)) {
        Bits s(words);
        for (size_t j = 0; j < k; ++j)
            if (get(comb, j)) add(s, kernel[j]);
        insert(radical, std::move(s));
    }
    for (const auto& [pivot, s] : radical) {
        int weight = 0;
        for (uint64_t word : s) weight += std::popcount(word);
        if ((weight / 2) & 1) flip(y, pivot);
    }
    return y;
}

// ------------------------------------------------------------------- the file
struct File {
    Weights p;
    Indices ptr, idx;
    Indices where, x_ptr, x, rot_ptr, rot, late_ptr, late;
    size_t lines = 0, specials = 0, nd = 0, no = 0, words = 1;

    // The arrays are those of xdem_read; their ranges are checked where they are used.
    File(nb::handle p_, nb::handle ptr_, nb::handle idx_, nb::handle special, size_t nd_, size_t no_)
        : p(nb::cast<Weights>(p_)), ptr(nb::cast<Indices>(ptr_)), idx(nb::cast<Indices>(idx_)),
          lines(p.shape(0)), nd(nd_), no(no_), words(std::max<size_t>((nd_ + no_ + 63) / 64, 1)) {
        if (ptr.shape(0) != lines + 1) throw nb::value_error("xdem: inconsistent buffer sizes");
        if (special.is_none()) return;
        nb::tuple row = nb::cast<nb::tuple>(special);
        where = nb::cast<Indices>(row[0]);
        x_ptr = nb::cast<Indices>(row[1]);
        x = nb::cast<Indices>(row[2]);
        rot_ptr = nb::cast<Indices>(row[3]);
        rot = nb::cast<Indices>(row[4]);
        late_ptr = nb::cast<Indices>(row[5]);
        late = nb::cast<Indices>(row[6]);
        specials = where.shape(0);
        if (x_ptr.shape(0) != specials + 1 || rot_ptr.shape(0) != specials + 1 || late_ptr.shape(0) != specials + 1)
            throw nb::value_error("xdem: inconsistent buffer sizes");
    }

    static std::pair<int64_t, int64_t> range(const Indices& offsets, const Indices& values, size_t s) {
        const int64_t first = offsets.data()[s], last = offsets.data()[s + 1];
        if (first < 0 || last < first || static_cast<uint64_t>(last) > values.shape(0))
            throw nb::value_error("xdem: invalid range");
        return {first, last};
    }

    // The position of line i among the special lines, or -1.
    int64_t special(int64_t i) const {
        if (!specials) return -1;
        const int64_t* end = where.data() + specials;
        const int64_t* at = std::lower_bound(where.data(), end, i);
        return at != end && *at == i ? at - where.data() : -1;
    }

    void targets(size_t i, Bits& out) const {
        const auto [first, last] = range(ptr, idx, i);
        for (int64_t k = first; k < last; ++k) {
            const int64_t column = idx.data()[k];
            if (column < 0 || static_cast<uint64_t>(column) >= nd + no) throw nb::value_error("xdem: invalid column");
            flip(out, column);
        }
    }
};

// The axes of pack_axes (xdem_read.cpp): for each, the sign and the lengths and values of img,
// gauge and hidden.
struct Axes {
    std::vector<int64_t> flat;
    std::vector<size_t> start;

    explicit Axes(nb::bytes packed) : flat(packed.size() / sizeof(int64_t)) {
        if (!flat.empty()) std::memcpy(flat.data(), packed.c_str(), flat.size() * sizeof(int64_t));
        for (size_t at = 0; at < flat.size();) {
            start.push_back(at++);
            for (int field = 0; field < 3; ++field) {
                if (at >= flat.size() || flat[at] < 0 || static_cast<uint64_t>(flat[at]) >= flat.size() - at)
                    throw nb::value_error("xdem: truncated axes");
                at += static_cast<size_t>(flat[at]) + 1;
            }
        }
    }

    int64_t sign(size_t a) const { return flat[start[a]]; }
    // img (field 0) or gauge (field 1) of axis a.
    std::pair<const int64_t*, const int64_t*> field(size_t a, int which) const {
        const int64_t* at = flat.data() + start[a] + 1;
        if (which) at += *at + 1;
        return {at + 1, at + 1 + *at};
    }
};

// _law_bits of the lines `fired`, which are increasing and each listed once.
void law_bits(const File& file, const Axes& axes, const std::vector<int64_t>& fired, Bits& offset,
              std::vector<Bits>& coins) {
    std::map<int64_t, int> eta;
    std::map<int64_t, bool> tau;
    offset.assign(file.words, 0);
    coins.clear();
    for (int64_t i : fired) {
        file.targets(i, offset);
        const int64_t s = file.special(i);
        if (s < 0) continue;
        auto [r, r_end] = File::range(file.rot_ptr, file.rot, s);
        auto [l, l_end] = File::range(file.late_ptr, file.late, s);
        while (r < r_end || l < l_end) {
            const int64_t a = r < r_end ? file.rot.data()[r] >> 1 : INT64_MAX;
            const int64_t b = l < l_end ? file.late.data()[l] >> 1 : INT64_MAX;
            const int64_t axis = std::min(a, b);
            int e = 0;
            if (a == axis) e += file.rot.data()[r++] & 1 ? -1 : 1;
            if (b == axis) e += file.late.data()[l++] & 1 ? -1 : 1;
            e &= 3;
            if (!e) continue;
            if (tau[axis]) e = (4 - e) & 3;
            eta[axis] = (eta[axis] + e) & 3;
        }
        const auto [first, last] = File::range(file.x_ptr, file.x, s);
        for (int64_t k = first; k < last; ++k) tau[file.x.data()[k]] ^= true;
    }
    auto img = [&](int64_t a) {
        if (a < 0 || static_cast<size_t>(a) >= axes.start.size()) throw nb::value_error("xdem: invalid axis");
        Bits out(file.words);
        const auto [first, last] = axes.field(a, 0);
        for (const int64_t* column = first; column < last; ++column) flip(out, *column);
        return out;
    };
    std::vector<int64_t> odd;
    for (const auto& [a, e] : eta) {
        if (!e) continue;
        const Bits row = img(a);
        if (lowest(row) < 0) continue;
        if (e == 2) add(offset, row);
        else odd.push_back(a);
    }
    if (odd.empty()) return;
    std::map<int64_t, Bits> rows;
    int64_t top = -1;
    for (int64_t a : odd) {
        const Bits row = img(a);
        const auto [first, last] = axes.field(a, 1);
        for (const int64_t* k = first; k < last; ++k) {
            add(rows.try_emplace(*k, file.words).first->second, row);
            top = std::max(top, *k);
        }
    }
    Basis basis;
    for (auto& [k, row] : rows) insert(basis, row);
    std::vector<Bits> kappas(odd.size(), Bits(static_cast<size_t>(top + 64) / 64));
    for (size_t j = 0; j < odd.size(); ++j) {
        const auto [first, last] = axes.field(odd[j], 1);
        for (const int64_t* k = first; k < last; ++k) flip(kappas[j], *k);
    }
    const Bits y = half_weight_solution(kappas);
    for (size_t j = 0; j < odd.size(); ++j) {
        const int64_t a = odd[j];
        const int h = ((4 - eta[a]) & 3) >> 1;
        if ((h + axes.sign(a) + get(y, j)) & 1) add(offset, img(a));
    }
    reduce(basis, offset);
    for (auto& [pivot, row] : basis) coins.push_back(std::move(row));
}

// XdemModel.sample(1, seed=seed): writes the row into `det` and `obs` (packed), or into `det` alone
// (one byte for each of the detectors and then the observables, obs None). Both start at zero.
void xdem_one(uint64_t seed, nb::handle p, nb::handle ptr, nb::handle idx, nb::handle special, nb::bytes packed,
              size_t nd, size_t no, Row det, std::optional<Row> obs) {
    const File file(p, ptr, idx, special, nd, no);
    if (det.shape(0) != 1 || det.shape(1) != (obs ? (nd + 7) / 8 : nd + no) ||
        (obs && (obs->shape(0) != 1 || obs->shape(1) != (no + 7) / 8)))
        throw nb::value_error("xdem_one: inconsistent output sizes");
    Pcg64 rng(seed, {0});
    std::vector<int64_t> fired;
    bool special_fired = false;
    const double* prob = file.p.data();
    for (size_t i = 0; i < file.lines; ++i)
        if (rng.bernoulli(prob[i])) {
            fired.push_back(static_cast<int64_t>(i));
            special_fired |= file.special(static_cast<int64_t>(i)) >= 0;
        }
    if (fired.empty()) return;
    Bits row(file.words);
    if (!special_fired) {
        for (int64_t i : fired) file.targets(i, row);
    } else {
        std::vector<Bits> coins;
        law_bits(file, Axes(packed), fired, row, coins);
        // The coins of the shots 0 to 255: the high bit of each byte, low byte first.
        Pcg64 flips(seed, {1, 0});
        uint64_t bits = 0;
        for (size_t c = 0; c < coins.size(); ++c) {
            if (c % 8 == 0) bits = flips.next();
            if ((bits >> (8 * (c % 8) + 7)) & 1) add(row, coins[c]);
        }
    }
    uint8_t* out = det.data();
    for (size_t j = 0; j < nd + no; ++j) {
        if (!get(row, j)) continue;
        if (!obs) out[j] = 1;
        else if (j < nd) out[j / 8] |= static_cast<uint8_t>(1u << (j % 8));
        else obs->data()[(j - nd) / 8] |= static_cast<uint8_t>(1u << ((j - nd) % 8));
    }
}

// XdemModel.law(lines) without postselect, for a list of ints that are line numbers:
// (offset, coins, marginals, all_zero), or None for the Python code.
nb::object xdem_law(nb::list lines, nb::handle p, nb::handle ptr, nb::handle idx, nb::handle special,
                    nb::bytes packed, size_t nd, size_t no) {
    const File file(p, ptr, idx, special, nd, no);
    std::vector<int64_t> ids;
    ids.reserve(lines.size());
    for (nb::handle item : lines) {
        if (!PyLong_CheckExact(item.ptr())) return nb::none();
        const long long i = PyLong_AsLongLong(item.ptr());
        if (i == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return nb::none();
        }
        if (i < 0 || static_cast<uint64_t>(i) >= file.lines) return nb::none();
        ids.push_back(i);
    }
    // a line listed twice did not fire
    std::sort(ids.begin(), ids.end());
    std::vector<int64_t> fired;
    for (size_t i = 0; i < ids.size();) {
        size_t j = i + 1;
        while (j < ids.size() && ids[j] == ids[i]) ++j;
        if ((j - i) % 2) fired.push_back(ids[i]);
        i = j;
    }
    Bits offset;
    std::vector<Bits> coins;
    law_bits(file, Axes(packed), fired, offset, coins);
    const size_t n = nd + no;
    std::vector<uint8_t> off(n), matrix(coins.size() * n);
    for (size_t j = 0; j < n; ++j) off[j] = get(offset, j);
    for (size_t c = 0; c < coins.size(); ++c)
        for (size_t j = 0; j < n; ++j) matrix[c * n + j] = get(coins[c], j);
    // on the observables: a bit is uniform if a coin holds it, and all are zero with 2**-rank
    Basis kept;
    Bits point(std::max<size_t>((no + 63) / 64, 1));
    std::vector<uint8_t> free(no);
    for (size_t k = 0; k < no; ++k)
        if (off[nd + k]) flip(point, k);
    for (size_t c = 0; c < coins.size(); ++c) {
        Bits v(point.size());
        for (size_t k = 0; k < no; ++k)
            if (matrix[c * n + nd + k]) {
                flip(v, k);
                free[k] = 1;
            }
        insert(kept, std::move(v));
    }
    std::vector<double> marginals(no);
    for (size_t k = 0; k < no; ++k) marginals[k] = free[k] ? 0.5 : static_cast<double>(off[nd + k]);
    reduce(kept, point);
    const double all_zero = lowest(point) >= 0 ? 0.0 : std::ldexp(1.0, -static_cast<int>(kept.size()));
    const size_t shape[2] = {coins.size(), n};
    nb::object cmat = sdim_native::numpy_array(std::move(matrix)).attr("reshape")(shape[0], shape[1]);
    return nb::make_tuple(sdim_native::numpy_array(std::move(off)), cmat,
                          sdim_native::numpy_array(std::move(marginals)), all_zero);
}

// The number of lines with a rot or late field.
size_t xdem_rotating(nb::tuple special) {
    const Indices rot_ptr = nb::cast<Indices>(special[3]), late_ptr = nb::cast<Indices>(special[5]);
    if (rot_ptr.shape(0) != late_ptr.shape(0) || !rot_ptr.shape(0)) throw nb::value_error("xdem_rotating: sizes");
    size_t count = 0;
    for (size_t s = 0; s + 1 < rot_ptr.shape(0); ++s)
        count += rot_ptr.data()[s + 1] > rot_ptr.data()[s] || late_ptr.data()[s + 1] > late_ptr.data()[s];
    return count;
}

}  // namespace

namespace sdim_native {

void register_xdem_one(nb::module_& m) {
    m.def("xdem_one", &xdem_one, nb::arg("seed"), nb::arg("p"), nb::arg("ptr"), nb::arg("idx"),
          nb::arg("special").none(), nb::arg("axes"), nb::arg("nd"), nb::arg("no"), nb::arg("det").noconvert(),
          nb::arg("obs").noconvert().none());
    m.def("xdem_law", &xdem_law, nb::arg("lines"), nb::arg("p"), nb::arg("ptr"), nb::arg("idx"),
          nb::arg("special").none(), nb::arg("axes"), nb::arg("nd"), nb::arg("no"));
    m.def("xdem_rotating", &xdem_rotating);
}

}  // namespace sdim_native
#else
namespace sdim_native {
void register_xdem_one(nb::module_&) {}
}  // namespace sdim_native
#endif
