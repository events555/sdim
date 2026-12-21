// The per-gate passes of sdim.dem.DetectorErrorModel.from_circuit: reading the plain noise gates
// (_noise_rows) and making the error mechanisms from the unit-fault responses (_Compiled.mechanisms).
// Each returns None for anything other than the plain case, and the Python code then does the work
// itself, so every error but a merge's is raised by Python. Probabilities are only compared and divided
// (one IEEE division, as Python's float division) here, and merged in integer arithmetic exactly as
// sdim.dem._merge_pair merges them (merge_pair_exact, with its ValueError).
#include "compile.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

bool exact_int(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
    auto* integer = reinterpret_cast<PyLongObject*>(value);
    if (PyUnstable_Long_IsCompact(integer)) {
        out = static_cast<int64_t>(PyUnstable_Long_CompactValue(integer));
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

PyObject* interned(const char* text) {
    PyObject* s = PyUnicode_InternFromString(text);
    if (s == nullptr) throw nb::python_error();
    return s;
}

// The fields of an ErrorMechanism, in the order its __init__ sets them.
PyObject** mechanism_fields() {
    static PyObject* names[4] = {nullptr};
    if (names[0] == nullptr) {
        const char* raw[4] = {"probability", "generators", "source", "table"};
        for (int f = 0; f < 4; ++f) names[f] = interned(raw[f]);
    }
    return names;
}

// int64 modular inverse of a mod q (0 < a < q), or 0 when gcd(a, q) != 1.
int64_t inverse_mod(int64_t a, int64_t d) {
    int64_t r0 = d, r1 = a, s0 = 0, s1 = 1;
    while (r1 != 0) {
        const int64_t q = r0 / r1;
        int64_t t = r0 - q * r1;
        r0 = r1;
        r1 = t;
        t = s0 - q * s1;
        s0 = s1;
        s1 = t;
    }
    if (r0 != 1) return 0;
    return s0 < 0 ? s0 + d : s0;
}

// sdim.dem._merge_pair in integer arithmetic: a + b - a * b of two doubles in [0, 1], rounded once
// to the nearest double (ties to even), as Python's division of the exact ints gives it.  Each
// input is m * 2**x (m < 2**53, x >= -1074), so every term is an integer in units of 2**-kOffset
// and the exact value fits in kLimbs 64-bit limbs.
constexpr int kOffset = 2200;
constexpr int kLimbs = 36;

// a * b as hi * 2**64 + lo, in 64-bit arithmetic (MSVC has no unsigned __int128).
void mul_wide(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

struct Wide {
    uint64_t limb[kLimbs] = {};

    // Adds (or subtracts, for sign < 0) (hi * 2**64 + lo) * 2**shift.
    void add(uint64_t lo, uint64_t hi, int shift, int sign) {
        int k = shift / 64;
        const int r = shift % 64;
        uint64_t parts[3] = {lo, hi, 0};
        if (r) {
            parts[2] = parts[1] >> (64 - r);
            parts[1] = (parts[1] << r) | (parts[0] >> (64 - r));
            parts[0] <<= r;
        }
        uint64_t carry = 0;
        for (int j = 0; k < kLimbs; ++j, ++k) {
            const uint64_t part = j < 3 ? parts[j] : 0;
            if (j >= 3 && carry == 0) break;
            if (sign > 0) {
                const uint64_t s = limb[k] + part;
                const uint64_t t = s + carry;
                carry = (s < part ? 1 : 0) + (t < carry ? 1 : 0);
                limb[k] = t;
            } else {
                const uint64_t sub = part + carry;
                const uint64_t high = sub < carry ? 1 : 0;
                carry = high + (limb[k] < sub ? 1 : 0);
                limb[k] -= sub;
            }
        }
    }
    bool bit(int i) const { return i >= 0 && ((limb[i / 64] >> (i % 64)) & 1); }
    bool any_below(int i) const {
        for (int k = 0; k < kLimbs && 64 * k < i; ++k) {
            const int top = i - 64 * k;
            const uint64_t mask = top >= 64 ? ~uint64_t{0} : ((uint64_t{1} << top) - 1);
            if (limb[k] & mask) return true;
        }
        return false;
    }
    int top() const {
        for (int k = kLimbs - 1; k >= 0; --k)
            if (limb[k]) return 64 * k + 63 - std::countl_zero(limb[k]);
        return -1;
    }
    uint64_t bits_from(int lsb, int count) const {  // bits lsb .. lsb + count - 1, count <= 53
        uint64_t out = 0;
        for (int c = count - 1; c >= 0; --c) out = (out << 1) | (bit(lsb + c) ? 1 : 0);
        return out;
    }
};

void decode(double x, uint64_t& m, int& e) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const int field = static_cast<int>((bits >> 52) & 0x7FF);
    m = bits & ((uint64_t{1} << 52) - 1);
    if (field) m |= uint64_t{1} << 52;
    e = field ? field - 1075 : -1074;
}

[[noreturn]] void refuse_merge(double x) {
    char* text = PyOS_double_to_string(x, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
    if (text == nullptr) throw nb::python_error();
    std::string message = std::string("cannot merge a mechanism with probability ") + text + ": it is not in [0, 1]";
    PyMem_Free(text);
    throw nb::value_error(message.c_str());
}

// a * b = p + e exactly (Dekker's product), when every partial product below stays a normal number.
// It needs each operation rounded on its own: this file is compiled without fused multiply-adds.
inline void two_product(double a, double b, double& p, double& e) {
    p = a * b;
    constexpr double split = 134217729.0;  // 2**27 + 1
    double t = split * a;
    const double ah = t - (t - a), al = a - ah;
    t = split * b;
    const double bh = t - (t - b), bl = b - bh;
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

// a + b = s + e exactly (Knuth's two-sum).
inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// merge_pair_exact's result from double-double arithmetic, or false where it cannot be sure of it:
// an operand below 2**-400 (where the products could leave the normal range) or a sum within the
// error bound of the midpoint between two doubles.  Then the integer path decides.
bool merge_pair_fast(double a, double b, double& out) {
    if (!(a >= 0x1p-400 && b >= 0x1p-400)) return false;
    double ph, pl, sh, sl, th, tl, x, err;
    two_product(a, b, ph, pl);  // a b = ph + pl
    two_sum(a, b, sh, sl);      // a + b = sh + sl
    two_sum(sh, -ph, th, tl);   // sh - ph = th + tl, so a + b - a b = th + tl + sl - pl exactly
    // Within 2**-52 (|tl| + |sl| + |pl|) of tl + sl - pl: two roundings, each below 2**-53 of that sum.
    const double low = (tl + sl) - pl;
    two_sum(th, low, x, err);   // th + low = x + err exactly
    const double bound = 0x1p-50 * ((std::fabs(tl) + std::fabs(sl)) + std::fabs(pl));
    // a + b - a b lies within `bound` of x + err, with x positive and at most 1.  x is its rounding
    // when that whole interval lies strictly inside the half-gaps to the doubles next to x.
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    const uint64_t up_bits = bits + 1, down_bits = bits - 1;
    double up, down;
    std::memcpy(&up, &up_bits, sizeof up);
    std::memcpy(&down, &down_bits, sizeof down);
    if (err + bound < (up - x) * 0.5 && err - bound > (down - x) * 0.5) {
        out = x;
        return true;
    }
    return false;
}

double merge_pair_exact(double a, double b) {
    if (!(0.0 <= a && a <= 1.0)) refuse_merge(a);
    if (!(0.0 <= b && b <= 1.0)) refuse_merge(b);
    double fast;
    if (merge_pair_fast(a, b, fast)) return fast;
    uint64_t ma, mb;
    int ea, eb;
    decode(a, ma, ea);
    decode(b, mb, eb);
    Wide n;
    if (ma) n.add(ma, 0, ea + kOffset, 1);
    if (mb) n.add(mb, 0, eb + kOffset, 1);
    if (ma && mb) {
        uint64_t lo, hi;
        mul_wide(ma, mb, lo, hi);
        n.add(lo, hi, ea + eb + kOffset, -1);
    }
    const int t = n.top();
    if (t < 0) return 0.0;
    // The lowest bit kept: 53 bits from the top, or the bit of 2**-1074 below the normal range.
    int lsb = std::max(t - 52, kOffset - 1074);
    uint64_t q = n.bits_from(lsb, t - lsb + 1);
    if (n.bit(lsb - 1) && (n.any_below(lsb - 1) || (q & 1))) ++q;
    if (q == (uint64_t{1} << 53)) {
        q >>= 1;
        ++lsb;
    }
    const int exponent = lsb - kOffset;  // the value is q * 2**exponent
    uint64_t bits;
    if (q >= (uint64_t{1} << 52))
        bits = (static_cast<uint64_t>(exponent + 52 + 1023) << 52) | (q - (uint64_t{1} << 52));
    else
        bits = q;  // subnormal: exponent == -1074
    double out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// dem_mechanisms' working vectors (of no Python objects), kept per thread between calls.
struct MechScratch {
    std::vector<int64_t> code, ir, q0, q1, rank, scaled, lo, hi;
    std::vector<char> keep, solo;
    std::vector<Py_ssize_t> ones;
    std::vector<std::size_t> first, next, tail, slots;
    void trim() {
        trim_vectors(kScratchBound, code, ir, q0, q1, rank, scaled, lo, hi, keep, solo, ones, first, next, tail, slots);
    }
};

// The probe layout of dem_mechanisms' n gates (probe_start, ptr and val): false for anything but
// non-empty probe ranges, ordered pointers and values in 1 .. d - 1.
bool probe_layout_ok(Py_ssize_t n, int64_t d, const int64_t* start, const int64_t* ptr, const int64_t* val,
                     int64_t n_probes, int64_t n_entries) {
    if (start[0] != 0 || start[n] != n_probes || ptr[0] != 0 || ptr[n_probes] > n_entries) return false;
    for (Py_ssize_t i = 0; i < n; ++i)
        if (start[i + 1] <= start[i]) return false;
    for (int64_t k = 0; k < n_probes; ++k)
        if (ptr[k + 1] < ptr[k]) return false;
    for (int64_t e = 0; e < ptr[n_probes]; ++e)
        if (val[e] <= 0 || val[e] >= d) return false;
    return true;
}

// The source names, written out by hand: PyUnicode_FromFormat costs more than the rest of a
// mechanism.
void put_int(char*& at, int64_t v) {
    char digits[24];
    int k = 0;
    const bool negative = v < 0;
    uint64_t u = negative ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
    do {
        digits[k++] = static_cast<char>('0' + u % 10);
        u /= 10;
    } while (u != 0);
    if (negative) *at++ = '-';
    while (k > 0) *at++ = digits[--k];
}

void put_text(char*& at, const char* text, Py_ssize_t size) {
    for (Py_ssize_t k = 0; k < size; ++k) *at++ = text[k];
}

// The ASCII text of a class name or channel (nullptr for anything else).
const char* ascii_chars(PyObject* text, Py_ssize_t& size) {
    if (!PyUnicode_IS_ASCII(text)) return nullptr;
    size = PyUnicode_GET_LENGTH(text);
    return reinterpret_cast<const char*>(PyUnicode_DATA(text));
}

// "N1[text]@ir:q0" or "N2[text]@ir:q0,q1" ("[text]" left out for a null text, of at most 64 ASCII
// characters otherwise).
Py_ssize_t write_source(char (&buffer)[160], bool two, PyObject* text, int64_t ir, int64_t q0, int64_t q1) {
    char* at = buffer;
    put_text(at, two ? "N2" : "N1", 2);
    if (text != nullptr) {
        Py_ssize_t size = 0;
        const char* chars = ascii_chars(text, size);
        *at++ = '[';
        put_text(at, chars, size);
        *at++ = ']';
    }
    *at++ = '@';
    put_int(at, ir);
    put_text(at, ":q", 2);
    put_int(at, q0);
    if (two) {
        put_text(at, ",q", 2);
        put_int(at, q1);
    }
    return at - buffer;
}

nb::object source_name(const char* buffer, Py_ssize_t size) {
    PyObject* s = PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, buffer, size);
    if (s == nullptr) throw nb::python_error();
    return nb::steal(s);
}

// The largest of the first n_used targets (-1 for none), or false for a negative target.
bool max_target_of(const int64_t* tgt, int64_t n_used, int64_t& max_target) {
    max_target = -1;
    for (int64_t e = 0; e < n_used; ++e) {
        if (tgt[e] < 0) return false;
        if (tgt[e] > max_target) max_target = tgt[e];
    }
    return true;
}

// One int object per target, made on first use and shared by every generator.
class TargetInts {
public:
    explicit TargetInts(int64_t max_target) : ints_(static_cast<std::size_t>(max_target + 1)) {}
    PyObject* get(int64_t t) {
        nb::object& v = ints_[static_cast<std::size_t>(t)];
        if (!v.is_valid()) {
            v = nb::steal(PyLong_FromLongLong(t));
            if (!v.is_valid()) throw nb::python_error();
        }
        return v.ptr();
    }

private:
    std::vector<nb::object> ints_;
};

// The generator {tgt[e]: values[e] for e in lo .. hi - 1}, a new reference.
PyObject* generator_line(int64_t lo, int64_t hi, const int64_t* tgt, const int64_t* values, TargetInts& targets) {
    PyObject* g = PyDict_New();
    if (g == nullptr) throw nb::python_error();
    for (int64_t e = lo; e < hi; ++e) {
        PyObject* key = targets.get(tgt[e]);
        PyObject* value = PyLong_FromLongLong(values ? values[e] : 1);
        const int rc = value == nullptr ? -1 : PyDict_SetItem(g, key, value);
        Py_XDECREF(value);
        if (rc < 0) {
            Py_DECREF(g);
            throw nb::python_error();
        }
    }
    return g;
}

// The rank-1 gates of dem_mechanisms that give a mechanism (w.ones), with their one non-empty
// response (entries w.lo .. w.hi - 1), scaled into w.scaled so its first value is 1 (left as it is,
// and marked w.solo, when that value is not invertible mod d).
// For d = 2 probe_layout_ok guarantees every entry is 1. A null scaled column
// represents those ones even if a later Python callback changes val.
const int64_t* scale_rank_one(MechScratch& w, Py_ssize_t n, int64_t d, const int64_t* start, const int64_t* ptr,
                              const int64_t* val, int64_t n_used) {
    w.ones.clear();
    w.lo.clear();
    w.hi.clear();
    w.solo.clear();
    if (d != 2) w.scaled.resize(static_cast<std::size_t>(n_used));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!w.keep[i] || w.rank[i] != 1) continue;
        int64_t k = start[i];
        while (ptr[k + 1] == ptr[k]) ++k;
        if (d != 2) {
            const int64_t inv = inverse_mod(val[ptr[k]], d);
            for (int64_t e = ptr[k]; e < ptr[k + 1]; ++e) w.scaled[e] = inv == 0 ? val[e] : val[e] * inv % d;
            w.solo.push_back(inv == 0);
        }
        w.ones.push_back(i);
        w.lo.push_back(ptr[k]);
        w.hi.push_back(ptr[k + 1]);
    }
    return d == 2 ? nullptr : w.scaled.data();
}

// Hash and equality of the scaled lines j of scale_rank_one (targets and scaled values).
struct ScaledLines {
    const std::vector<int64_t>& lo;
    const std::vector<int64_t>& hi;
    const int64_t* tgt;
    const int64_t* sv;
};

struct ScaledLineHash {
    const ScaledLines* s;
    std::size_t operator()(std::size_t j) const {
        uint64_t h = static_cast<uint64_t>(s->hi[j] - s->lo[j]) * 0xD6E8FEB86659FD93ULL;
        for (int64_t e = s->lo[j]; e < s->hi[j]; ++e) {
            uint64_t x = static_cast<uint64_t>(s->tgt[e]) * 0x9E3779B97F4A7C15ULL;
            if (s->sv) x ^= static_cast<uint64_t>(s->sv[e]) * 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 31;
            x *= 0x94D049BB133111EBULL;
            x ^= x >> 29;
            h = (h ^ x) * 0x100000001B3ULL;
        }
        return static_cast<std::size_t>(h);
    }
};

struct ScaledLineEqual {
    const ScaledLines* s;
    bool operator()(std::size_t a, std::size_t b) const {
        const auto &lo = s->lo, &hi = s->hi;
        if (hi[a] - lo[a] != hi[b] - lo[b]) return false;
        for (int64_t e = 0; e < hi[a] - lo[a]; ++e)
            if (s->tgt[lo[a] + e] != s->tgt[lo[b] + e] ||
                (s->sv && s->sv[lo[a] + e] != s->sv[lo[b] + e])) return false;
        return true;
    }
};

constexpr std::size_t kNoLine = ~std::size_t{0};

// The rank-1 lines of scale_rank_one grouped by equal scaled line, in order of first appearance:
// each group's probability (its lines' pi merged in order by merge_pair_exact), its first line
// (w.first) and its other lines (a list through w.next, from w.next[first] to w.tail, in order;
// kNoLine ends it). A solo line is a group of its own.
std::vector<nb::object> group_rank_one(MechScratch& w, const std::vector<nb::object>& pi_of, const int64_t* tgt,
                                       const int64_t* sv) {
    const std::vector<Py_ssize_t>& ones = w.ones;
    const ScaledLines lines{w.lo, w.hi, tgt, sv};
    // Store group indices plus one in a table at most half full. Compare the
    // first line of each candidate group, never the hash alone.
    std::size_t small[64] = {};
    const bool compact = ones.size() <= 32;
    if (!compact) w.slots.assign(std::bit_ceil(ones.size() * 2), 0);
    auto* slots = compact ? small : w.slots.data();
    const std::size_t mask = (compact ? 64 : w.slots.size()) - 1;
    std::vector<nb::object> prob;
    if (compact) prob.reserve(ones.size());
    std::vector<std::size_t>&first = w.first, &next = w.next, &tail = w.tail;
    first.clear();
    tail.clear();
    next.assign(ones.size(), kNoLine);
    for (std::size_t j = 0; j < ones.size(); ++j) {
        std::size_t g;
        if (sv && w.solo[j]) {
            g = prob.size();
        } else {
            auto slot = ScaledLineHash{&lines}(j) & mask;
            while (slots[slot] && !ScaledLineEqual{&lines}(first[slots[slot] - 1], j))
                slot = (slot + 1) & mask;
            if (!slots[slot]) slots[slot] = prob.size() + 1;
            g = slots[slot] - 1;
        }
        PyObject* pj = pi_of[static_cast<std::size_t>(ones[j])].ptr();
        if (g == prob.size()) {
            prob.push_back(nb::borrow(pj));
            first.push_back(j);
            tail.push_back(j);
        } else {
            PyObject* merged = PyFloat_FromDouble(merge_pair_exact(PyFloat_AS_DOUBLE(prob[g].ptr()),
                                                                   PyFloat_AS_DOUBLE(pj)));
            if (merged == nullptr) throw nb::python_error();
            prob[g] = nb::steal(merged);
            next[tail[g]] = j;
            tail[g] = j;
        }
    }
    return prob;
}

// Reads the n gates of dem_mechanisms' lists (codes, channels, ir_index, q0, q1, prob, pi) into w:
// code, IR index, qudits, rank, and whether the gate gives a mechanism; holds each pi in pi_of.
// False for a gate left to Python.
bool read_gates(PyObject* const* lists, PyObject* names, Py_ssize_t n_codes, Py_ssize_t n, const int64_t* start,
                const int64_t* ptr, MechScratch& w, std::vector<nb::object>& pi_of) {
    std::vector<int64_t>&code = w.code, &ir = w.ir, &q0 = w.q0, &q1 = w.q1, &rank = w.rank;
    std::vector<char>& keep = w.keep;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!exact_int(PyList_GET_ITEM(lists[0], i), code[i]) || !exact_int(PyList_GET_ITEM(lists[2], i), ir[i]) ||
            !exact_int(PyList_GET_ITEM(lists[3], i), q0[i]) || !exact_int(PyList_GET_ITEM(lists[4], i), q1[i]))
            return false;
        if (code[i] < 0 || code[i] >= n_codes) return false;
        PyObject* name = PyList_GET_ITEM(names, code[i]);
        // Table gates (codes 4 and 5) are left to Python, and so are codes without a known name.
        if (name == Py_None ? code[i] > 3 : !PyUnicode_CheckExact(name)) return false;
        if (name == Py_None && code[i] != 3 && !PyUnicode_CheckExact(PyList_GET_ITEM(lists[1], i)))
            return false;
        PyObject* p = PyList_GET_ITEM(lists[5], i);
        if (!PyFloat_CheckExact(p) || !PyFloat_CheckExact(PyList_GET_ITEM(lists[6], i))) return false;
        pi_of[static_cast<std::size_t>(i)] = nb::borrow(PyList_GET_ITEM(lists[6], i));
        int64_t r = 0;
        for (int64_t k = start[i]; k < start[i + 1]; ++k) r += ptr[k + 1] > ptr[k];
        rank[i] = r;
        keep[i] = r > 0 && !(PyFloat_AS_DOUBLE(p) <= 0.0);
    }
    return true;
}

// Holds the text of each gate's source name (its class name, else its channel, else nullptr for
// code 3) in text_of, and whether it names two qudits in two_of. False for a text that is not
// ASCII or is longer than 64 characters.
bool read_source_texts(PyObject* const* lists, PyObject* names, Py_ssize_t n, const std::vector<int64_t>& code,
                       std::vector<char>& two_of, std::vector<nb::object>& text_of) {
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* name = PyList_GET_ITEM(names, code[i]);
        PyObject* text = name != Py_None ? name : code[i] == 3 ? nullptr : PyList_GET_ITEM(lists[1], i);
        Py_ssize_t size = 0;
        if (text != nullptr && (ascii_chars(text, size) == nullptr || size > 64)) return false;
        two_of[static_cast<std::size_t>(i)] = name != Py_None ? code[i] > 8 : code[i] == 3;
        text_of[static_cast<std::size_t>(i)] = nb::borrow(text);
    }
    return true;
}

// See dem_mechanisms below.
nb::object dem_mechanisms(nb::handle cls, nb::handle class_names, int64_t d, bool merge,
                          nb::handle codes_obj, nb::handle channels_obj, nb::handle ir_obj, nb::handle q0_obj,
                          nb::handle q1_obj, nb::handle prob_obj, nb::handle pi_obj, ConstInt64Vector probe_start,
                          ConstInt64Vector ptr_arr, ConstInt64Vector tgt_arr, ConstInt64Vector val_arr) {
    // Python constructors can edit the arrays after validation. The fused path already owns its responses.
    auto snapshot = [](ConstInt64Vector a) {
        if (a.shape(0) == 0) return std::vector<int64_t>{};
        return std::vector<int64_t>(a.data(), a.data() + a.shape(0));
    };
    const auto start = snapshot(probe_start), ptr = snapshot(ptr_arr);
    const auto tgt = snapshot(tgt_arr), val = snapshot(val_arr);
    return mechanisms_core(cls, class_names, d, merge, codes_obj, channels_obj, ir_obj, q0_obj, q1_obj, prob_obj,
                           pi_obj, span(start), span(ptr), span(tgt), span(val));
}

}  // namespace

nb::object mechanisms_core(nb::handle cls, nb::handle class_names, int64_t d, bool merge,
                           nb::handle codes_obj, nb::handle channels_obj, nb::handle ir_obj, nb::handle q0_obj,
                           nb::handle q1_obj, nb::handle prob_obj, nb::handle pi_obj, I64Span probe_start,
                           I64Span ptr_arr, I64Span tgt_arr, I64Span val_arr) {
    if (!PyType_Check(cls.ptr()) || d < 2 || d >= (int64_t{1} << 31)) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    if (type->tp_new == nullptr) return nb::none();
    PyObject* lists[7] = {codes_obj.ptr(), channels_obj.ptr(), ir_obj.ptr(), q0_obj.ptr(),
                          q1_obj.ptr(), prob_obj.ptr(), pi_obj.ptr()};
    for (PyObject* l : lists)
        if (!PyList_CheckExact(l)) return nb::none();
    const Py_ssize_t n = PyList_GET_SIZE(lists[0]);
    for (PyObject* l : lists)
        if (PyList_GET_SIZE(l) != n) return nb::none();
    PyObject* names = class_names.ptr();
    if (!PyList_CheckExact(names)) return nb::none();
    const Py_ssize_t n_codes = PyList_GET_SIZE(names);
    if (probe_start.n != static_cast<std::size_t>(n) + 1) return nb::none();
    const int64_t* start = probe_start.p;
    const int64_t* ptr = ptr_arr.p;
    const int64_t* tgt = tgt_arr.p;
    const int64_t* val = val_arr.p;
    const auto n_probes = static_cast<int64_t>(ptr_arr.n) - 1;
    const auto n_entries = static_cast<int64_t>(tgt_arr.n);
    if (n_probes < 0 || static_cast<int64_t>(val_arr.n) != n_entries) return nb::none();
    if (n == 0) return nb::steal(PyList_New(0));
    if (!probe_layout_ok(n, d, start, ptr, val, n_probes, n_entries)) return nb::none();

    // Per gate: code, IR index, qudits, rank, and whether it gives a mechanism.
    ScratchLease<MechScratch> lease;
    MechScratch& w = *lease;
    std::vector<int64_t>&ir = w.ir, &q0 = w.q0, &q1 = w.q1, &rank = w.rank;
    std::vector<char>& keep = w.keep;
    for (auto* v : {&w.code, &ir, &q0, &q1, &rank}) v->assign(static_cast<std::size_t>(n), 0);
    keep.assign(static_cast<std::size_t>(n), 0);
    // cls.__new__ and __setattr__ are Python code that can change the lists while the mechanisms are
    // made: what is read of them later (pi and the source texts) is held here, where no Python code
    // runs, and the lists are not read again.
    std::vector<nb::object> pi_of(static_cast<std::size_t>(n)), text_of(static_cast<std::size_t>(n));
    std::vector<char> two_of(static_cast<std::size_t>(n));
    if (!read_gates(lists, names, n_codes, n, start, ptr, w, pi_of)) return nb::none();
    if (!read_source_texts(lists, names, n, w.code, two_of, text_of)) return nb::none();
    char buffer[160];
    auto format_source = [&](Py_ssize_t i) {
        const auto at = static_cast<std::size_t>(i);
        return write_source(buffer, two_of[at], text_of[at].ptr(), ir[i], q0[i], q1[i]);
    };
    auto source = [&](Py_ssize_t i) { return source_name(buffer, format_source(i)); };
    int64_t max_target = -1;
    if (!max_target_of(tgt, ptr[n_probes], max_target)) return nb::none();
    if (max_target >= (int64_t{1} << 26)) return nb::none();
    TargetInts targets(max_target);
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    PyObject** fields = mechanism_fields();
    nb::list out;
    auto add = [&](PyObject* probability, nb::object generators, nb::object src) {
        nb::object obj = nb::steal(type->tp_new(type, empty.ptr(), nullptr));
        if (!obj.is_valid()) throw nb::python_error();
        PyObject* values[4] = {probability, generators.ptr(), src.ptr(), Py_None};
        for (int f = 0; f < 4; ++f)
            if (PyObject_SetAttr(obj.ptr(), fields[f], values[f]) < 0) throw nb::python_error();
        out.append(obj);
    };
    // The non-empty responses of gate i, unscaled.
    auto generators = [&](Py_ssize_t i) -> nb::object {
        nb::object gens = nb::steal(PyList_New(0));
        if (!gens.is_valid()) throw nb::python_error();
        for (int64_t k = start[i]; k < start[i + 1]; ++k) {
            if (ptr[k + 1] == ptr[k]) continue;
            nb::object g = nb::steal(generator_line(ptr[k], ptr[k + 1], tgt, val, targets));
            if (PyList_Append(gens.ptr(), g.ptr()) < 0) throw nb::python_error();
        }
        return gens;
    };

    if (merge) {
        const int64_t* sv = scale_rank_one(w, n, d, start, ptr, val, ptr[n_probes]);
        const std::vector<Py_ssize_t>& ones = w.ones;
        const std::vector<int64_t>&lo = w.lo, &hi = w.hi;
        std::vector<nb::object> prob = group_rank_one(w, pi_of, tgt, sv);
        const std::vector<std::size_t>&first = w.first, &next = w.next;
        std::string joined;
        for (std::size_t g = 0; g < prob.size(); ++g) {
            const std::size_t j = first[g];
            nb::object gens = nb::steal(PyList_New(1));
            if (!gens.is_valid()) throw nb::python_error();
            PyList_SET_ITEM(gens.ptr(), 0, generator_line(lo[j], hi[j], tgt, sv, targets));
            nb::object src;
            if (next[j] == kNoLine) {
                src = source(ones[j]);
            } else {
                joined.assign(buffer, format_source(ones[j]));
                for (std::size_t m = next[j]; m != kNoLine; m = next[m]) {
                    joined.push_back('+');
                    joined.append(buffer, format_source(ones[m]));
                }
                src = source_name(joined.data(), static_cast<Py_ssize_t>(joined.size()));
            }
            add(prob[g].ptr(), gens, src);
        }
        for (Py_ssize_t i = 0; i < n; ++i)
            if (keep[i] && rank[i] > 1) add(pi_of[static_cast<std::size_t>(i)].ptr(), generators(i), source(i));
        return out;
    }
    for (Py_ssize_t i = 0; i < n; ++i)
        if (keep[i]) add(pi_of[static_cast<std::size_t>(i)].ptr(), generators(i), source(i));
    return out;
}

namespace {
// The keys noise_rows reads.
enum Key { PARAMS, GATE_ID, QUDIT, TARGET, PAULI_PROBS, NOISE_CHANNEL, CHANNEL, PROB, PROB_DIST, N_KEYS };

PyObject* key(int k) {
    static PyObject* keys[N_KEYS] = {nullptr};
    if (keys[0] == nullptr) {
        const char* raw[N_KEYS] = {"params", "gate_id", "qudit_index", "target_index", "pauli_probs",
                                   "noise_channel", "channel", "prob", "prob_dist"};
        for (int f = 0; f < N_KEYS; ++f) keys[f] = interned(raw[f]);
    }
    return keys[k];
}

// The columns of sdim.dem._noise_rows for n gates, gate i given by gate(i, params, g, q0, q1, ir_index)
// (borrowed params and ir_index; false for a gate of another kind). None unless every gate is a
// plain one that _noise_rows reads without raising and _plain_noise_gate accepts: params an exact
// dict of str keys without pauli_probs or prob_dist, an N1 channel d, f or p, prob an exact float or
// int (present for N1), and a probability at most the fully mixing value.
//
// With `class_rows` (not None), a gate whose params are an exact dict holding pauli_probs alone is
// read as well when class_rows(pauli_probs, num_qudits) returns its split: a tuple of (channel, code,
// pi) per subgroup, which gives the gate one row per subgroup with prob and pi both pi, as
// _noise_rows reads a table of class keys (sdim.dem._class_rows).  It returns None for a table of
// Pauli keys, and raises where _noise_rows raises; either way the result is None, so _noise_rows
// takes its own path and raises the same error.  An N2 gate of class keys on one qudit twice also
// gives None.  The last column holds each row's gate, or None when `ints` is given (which holds the
// gates then).
template <class Gate>
nb::object rows_of(Py_ssize_t n, Gate gate, int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4,
                   NoiseRowInts* ints = nullptr, PyObject* class_rows = nullptr) {
    static PyObject* channel_names[4] = {nullptr};
    if (channel_names[0] == nullptr) {
        const char* raw[4] = {"d", "f", "p", "d2"};
        for (int f = 0; f < 4; ++f) channel_names[f] = interned(raw[f]);
    }
    // Stage only nonconstant columns. The table column is all None, and the fused
    // store path reads the gate indices from ints instead of a Python list.
    struct Column {
        std::vector<PyObject*> v;
        ~Column() {
            for (PyObject* o : v) Py_DECREF(o);
        }
    };
    Column cols[10];
    for (int c = 0; c < 8; ++c) cols[c].v.reserve(static_cast<size_t>(n));
    if (ints == nullptr) cols[9].v.reserve(static_cast<size_t>(n));
    if (class_rows == Py_None) class_rows = nullptr;
    // The rows written so far: one per gate unless a gate of class keys has another number of them.
    Py_ssize_t n_rows = 0;
    // The split of the params read last, when they hold class keys: (channel, code, pi) per subgroup.
    struct SplitRow {
        nb::object channel, code, pi;
        int64_t code_int;
    };
    std::vector<SplitRow> parsed_split;
    bool parsed_is_class = false;
    const double limit = 1.0 + 1e-12;
    PyObject* parsed_params = nullptr;
    int64_t parsed_gate = 0;
    nb::object parsed_channel, parsed_prob, parsed_pi, parsed_code, parsed_gate_obj;
    nb::object params_ref;  // keeps parsed_params alive
    int64_t parsed_code_int = 0;
    if (ints != nullptr) {
        ints->codes.clear();
        ints->q0.clear();
        ints->q1.clear();
        ints->gate.clear();
        ints->codes.reserve(static_cast<size_t>(n));
        ints->q0.reserve(static_cast<size_t>(n));
        ints->q1.reserve(static_cast<size_t>(n));
        ints->gate.reserve(static_cast<size_t>(n));
    }
    // Sets column c of row n_rows to `value` (a new reference).
    auto put = [&](int c, PyObject* value) { cols[c].v.push_back(value); };
    // A new reference to the int v: one object per qudit index of the circuit, shared by the rows.
    std::vector<nb::object> qudit_ints(static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(n_qudits, 0), 1 << 20)));
    auto int_of = [&](int64_t v) -> PyObject* {
        if (v >= 0 && static_cast<uint64_t>(v) < qudit_ints.size()) {
            nb::object& o = qudit_ints[static_cast<size_t>(v)];
            if (!o.is_valid()) {
                o = nb::steal(PyLong_FromLongLong(v));
                if (!o.is_valid()) throw nb::python_error();
            }
            return o.inc_ref().ptr();
        }
        PyObject* made = PyLong_FromLongLong(v);
        if (made == nullptr) throw nb::python_error();
        return made;
    };
    auto put_gate = [&](Py_ssize_t i) {
        nb::object made = nb::steal(PyLong_FromSsize_t(i));
        if (!made.is_valid()) throw nb::python_error();
        put(9, made.ptr());
        made.release();
    };
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *params = nullptr, *ir_index = nullptr;
        int64_t g = 0, q0 = 0, q1 = -1;
        nb::object hold;  // keeps params alive
        if (!gate(i, params, g, q0, q1, ir_index, hold)) return nb::none();
        nb::object ir_obj = nb::steal(ir_index);  // gate gives a new reference
        const bool n1 = g == n1_id;
        if (n1) q1 = -1;
        if (params != parsed_params || g != parsed_gate) {
            if (!PyDict_CheckExact(params)) return nb::none();
            // Only str keys, so the lookups below run no Python code.
            Py_ssize_t pos = 0;
            PyObject *k, *value;
            while (PyDict_Next(params, &pos, &k, &value))
                if (!PyUnicode_CheckExact(k)) return nb::none();
            PyObject* table = PyDict_GetItemWithError(params, key(PAULI_PROBS));
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            parsed_is_class = false;
            if (table != nullptr && table != Py_None) {
                if (class_rows == nullptr || PyDict_GET_SIZE(params) != 1) return nb::none();
                nb::object num_qudits = nb::steal(PyLong_FromLong(n1 ? 1 : 2));
                if (!num_qudits.is_valid()) throw nb::python_error();
                nb::object split =
                    nb::steal(PyObject_CallFunctionObjArgs(class_rows, table, num_qudits.ptr(), nullptr));
                if (!split.is_valid()) {
                    PyErr_Clear();
                    return nb::none();
                }
                if (!PyTuple_CheckExact(split.ptr())) return nb::none();
                parsed_split.clear();
                const Py_ssize_t k = PyTuple_GET_SIZE(split.ptr());
                for (Py_ssize_t r = 0; r < k; ++r) {
                    PyObject* row = PyTuple_GET_ITEM(split.ptr(), r);
                    if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3) return nb::none();
                    PyObject* code_obj = PyTuple_GET_ITEM(row, 1);
                    PyObject* pi_obj = PyTuple_GET_ITEM(row, 2);
                    int64_t code_int;
                    if (!PyUnicode_CheckExact(PyTuple_GET_ITEM(row, 0)) || !exact_int(code_obj, code_int) ||
                        !PyFloat_CheckExact(pi_obj))
                        return nb::none();
                    parsed_split.push_back({nb::borrow(PyTuple_GET_ITEM(row, 0)), nb::borrow(code_obj),
                                            nb::borrow(pi_obj), code_int});
                }
                parsed_gate_obj = nb::steal(PyLong_FromLongLong(g));
                if (!parsed_gate_obj.is_valid()) throw nb::python_error();
                parsed_is_class = true;
                params_ref = nb::borrow(params);
                parsed_params = params;
                parsed_gate = g;
            }
        }
        if (parsed_is_class) {
            if (!n1 && q1 < 0 && q1 >= -n_qudits) q1 += n_qudits;
            if (q0 < 0 && q0 >= -n_qudits) q0 += n_qudits;
            if (!n1 && q0 == q1) return nb::none();
            for (const SplitRow& row : parsed_split) {
                if (ints != nullptr) {
                    ints->codes.push_back(row.code_int);
                    ints->q0.push_back(q0);
                    ints->q1.push_back(q1);
                    ints->gate.push_back(static_cast<int64_t>(i));
                } else {
                    put_gate(i);
                }
                PyObject* made[2] = {int_of(q0), int_of(q1)};
                PyObject* values[8] = {ir_obj.ptr(), parsed_gate_obj.ptr(), made[0], made[1], row.channel.ptr(),
                                       row.code.ptr(), row.pi.ptr(), row.pi.ptr()};
                for (int c = 0; c < 8; ++c) {
                    if (c != 2 && c != 3) Py_INCREF(values[c]);
                    put(c, values[c]);
                }
                ++n_rows;
            }
            continue;
        }
        if (params != parsed_params || g != parsed_gate) {
            int code;
            double den;
            if (n1) {
                PyObject* channel = PyDict_GetItemWithError(params, key(NOISE_CHANNEL));
                if (channel == nullptr) channel = PyDict_GetItemWithError(params, key(CHANNEL));
                if (channel == nullptr) channel = channel_names[0];
                if (!PyUnicode_CheckExact(channel)) return nb::none();
                code = -1;
                for (int c = 0; c < 3; ++c)
                    if (PyUnicode_Compare(channel, channel_names[c]) == 0) code = c;
                if (code < 0) return nb::none();
                den = code == 0 ? den2 : den1;
                parsed_channel = nb::borrow(channel);
            } else {
                PyObject* dist = PyDict_GetItemWithError(params, key(PROB_DIST));
                if (dist != nullptr && dist != Py_None) return nb::none();
                code = 3;
                den = den4;
                parsed_channel = nb::borrow(channel_names[3]);
            }
            PyObject* prob = PyErr_Occurred() ? nullptr : PyDict_GetItemWithError(params, key(PROB));
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            double p;
            if (prob == nullptr) {
                if (n1) return nb::none();
                p = 0.0;
                parsed_prob = nb::steal(PyFloat_FromDouble(p));
            } else if (PyFloat_CheckExact(prob)) {
                p = PyFloat_AS_DOUBLE(prob);
                parsed_prob = nb::borrow(prob);
            } else if (PyLong_CheckExact(prob)) {
                // float(int): correctly rounded, OverflowError (left to Python) beyond the doubles.
                p = PyLong_AsDouble(prob);
                if (p == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    return nb::none();
                }
                parsed_prob = nb::steal(PyFloat_FromDouble(p));
            } else {
                return nb::none();
            }
            const double pi = p / den;
            if (pi > limit) return nb::none();
            parsed_pi = nb::steal(PyFloat_FromDouble(1.0 < pi ? 1.0 : pi));
            parsed_code = nb::steal(PyLong_FromLong(code));
            parsed_code_int = code;
            parsed_gate_obj = nb::steal(PyLong_FromLongLong(g));
            if (!parsed_prob.is_valid() || !parsed_pi.is_valid() || !parsed_code.is_valid() ||
                !parsed_gate_obj.is_valid())
                throw nb::python_error();
            params_ref = nb::borrow(params);
            parsed_params = params;
            parsed_gate = g;
        }
        if (!n1 && q1 < 0 && q1 >= -n_qudits) q1 += n_qudits;
        if (q0 < 0 && q0 >= -n_qudits) q0 += n_qudits;
        if (ints != nullptr) {
            ints->codes.push_back(parsed_code_int);
            ints->q0.push_back(q0);
            ints->q1.push_back(q1);
            ints->gate.push_back(static_cast<int64_t>(i));
        } else {
            put_gate(i);
        }
        PyObject* made[2] = {int_of(q0), int_of(q1)};
        PyObject* values[8] = {ir_obj.release().ptr(), parsed_gate_obj.ptr(), made[0], made[1], parsed_channel.ptr(),
                               parsed_code.ptr(), parsed_prob.ptr(), parsed_pi.ptr()};
        for (int c = 0; c < 8; ++c) {
            if (c != 0 && c != 2 && c != 3) Py_INCREF(values[c]);
            put(c, values[c]);
        }
        ++n_rows;
    }
    nb::object lists[10];
    for (int c = 0; c < 10; ++c) {
        if (c == 9 && ints != nullptr) {
            lists[c] = nb::none();
            continue;
        }
        lists[c] = nb::steal(PyList_New(n_rows));
        if (!lists[c].is_valid()) throw nb::python_error();
        if (c == 8) {
            for (Py_ssize_t r = 0; r < n_rows; ++r) PyList_SET_ITEM(lists[c].ptr(), r, Py_NewRef(Py_None));
            continue;
        }
        std::vector<PyObject*>& v = cols[c].v;
        for (Py_ssize_t r = 0; r < n_rows; ++r) PyList_SET_ITEM(lists[c].ptr(), r, v[static_cast<size_t>(r)]);
        v.clear();  // the list holds the references now
    }
    return nb::make_tuple(lists[0], lists[1], lists[2], lists[3], lists[4], lists[5], lists[6], lists[7], lists[8],
                          lists[9]);
}

// See noise_rows below.
nb::object noise_rows(nb::handle noise_obj, int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4,
                      nb::handle class_rows) {
    PyObject* noise = noise_obj.ptr();
    if (!PyList_CheckExact(noise)) return nb::none();
    const Py_ssize_t n = PyList_GET_SIZE(noise);
    auto gate = [&](Py_ssize_t i, PyObject*& params, int64_t& g, int64_t& q0, int64_t& q1, PyObject*& ir_index,
                    nb::object& hold) {
        if (PyList_GET_SIZE(noise) != n) return false;
        PyObject* item = PyList_GET_ITEM(noise, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) < 2) return false;
        PyObject* instr = PyTuple_GET_ITEM(item, 0);
        ir_index = PyTuple_GET_ITEM(item, 1);
        if (!PyLong_CheckExact(ir_index)) return false;
        nb::object attrs[4];
        for (int f = 0; f < 4; ++f) {
            attrs[f] = nb::steal(PyObject_GetAttr(instr, key(f)));
            if (!attrs[f].is_valid()) {
                PyErr_Clear();
                return false;
            }
        }
        if (!exact_int(attrs[1].ptr(), g) || !exact_int(attrs[2].ptr(), q0)) return false;
        if (g != n1_id && !exact_int(attrs[3].ptr(), q1)) return false;
        params = attrs[0].ptr();
        hold = attrs[0];
        Py_INCREF(ir_index);
        return true;
    };
    return rows_of(n, gate, n1_id, n_qudits, den1, den2, den4, nullptr, class_rows.ptr());
}

// See noise_rows_arrays below.
}  // namespace

nb::object noise_rows_core(I64Span gid, I64Span q0s, I64Span q1s, I64Span block_of, PyObject* params_list,
                           I64Span ir_indices, int64_t n1_id, int64_t n_qudits, double den1, double den2,
                           double den4, NoiseRowInts* ints, PyObject* class_rows) {
    const auto n = static_cast<Py_ssize_t>(gid.n);
    if (!PyList_CheckExact(params_list) || q0s.n != gid.n || q1s.n != gid.n || block_of.n != gid.n ||
        ir_indices.n != gid.n)
        return nb::none();
    auto gate = [&](Py_ssize_t i, PyObject*& params, int64_t& g, int64_t& q0, int64_t& q1, PyObject*& ir_index,
                    nb::object& hold) {
        const int64_t b = block_of.p[i];
        if (b < 0 || b >= PyList_GET_SIZE(params_list)) return false;
        params = PyList_GET_ITEM(params_list, b);
        hold = nb::borrow(params);
        g = gid.p[i];
        q0 = q0s.p[i];
        q1 = q1s.p[i];
        ir_index = PyLong_FromLongLong(ir_indices.p[i]);
        if (ir_index == nullptr) throw nb::python_error();
        return true;
    };
    return rows_of(n, gate, n1_id, n_qudits, den1, den2, den4, ints, class_rows);
}

nb::object noise_rows_arrays(ConstInt64Vector gid, ConstInt64Vector q0s, ConstInt64Vector q1s,
                             ConstInt64Vector block_of, nb::handle block_params, ConstInt64Vector ir_indices,
                             int64_t n1_id, int64_t n_qudits, double den1, double den2, double den4) {
    return noise_rows_core(span(gid), span(q0s), span(q1s), span(block_of), block_params.ptr(), span(ir_indices),
                           n1_id, n_qudits, den1, den2, den4, nullptr);
}

namespace {
}  // namespace

void bind_dem_build(nb::module_& m) {
    m.def("dem_mechanisms", &dem_mechanisms, "cls"_a, "class_names"_a, "d"_a, "merge"_a,
          "codes"_a, "channels"_a, "ir_index"_a, "q0"_a, "q1"_a, "prob"_a, "pi"_a,
          "probe_start"_a.noconvert(), "ptr"_a.noconvert(), "tgt"_a.noconvert(), "val"_a.noconvert(),
          "The mechanisms of sdim.dem._Compiled.mechanisms for gates without a table, made as instances of "
          "`cls` (cls.__new__ and the attributes probability, generators, source and table), merging as "
          "sdim.dem._merge_pair does (merge_pair below). Response arrays are read before the first constructor "
          "runs. None, with nothing made, for anything else.");
    m.def("merge_pair", &merge_pair_exact, "a"_a, "b"_a,
          "sdim.dem._merge_pair: a + b - a * b of two floats in [0, 1] rounded once (ties to even), in integer "
          "arithmetic, with the same ValueError outside [0, 1].");
    m.def("noise_rows", &noise_rows, "noise"_a, "n1_id"_a, "n_qudits"_a, "den1"_a, "den2"_a, "den4"_a,
          "class_rows"_a = nb::none(),
          "The columns of sdim.dem._noise_rows for plain N1 / N2 gates (a dict of str keys with prob and the "
          "channel d, f or p), and with class_rows (sdim.dem._class_rows(d)) for gates of class keys too, or "
          "None for anything else, a gate that would raise included.");
    m.def("noise_rows_arrays", &noise_rows_arrays, "gate_ids"_a, "q0"_a, "q1"_a, "block_of"_a, "block_params"_a,
          "ir_index"_a, "n1_id"_a, "n_qudits"_a, "den1"_a, "den2"_a, "den4"_a,
          "noise_rows for gates given as arrays: gate i has gate id gate_ids[i], qudits q0[i] and q1[i] (read "
          "for N2 only), params block_params[block_of[i]] and IR index ir_index[i].");
}

}  // namespace sdim_native
