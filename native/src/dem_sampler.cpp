// The set-up of sdim.dem.CompiledDemSampler in one call: what _sampler_arrays builds from the
// mechanisms of a model without tables (DetectorErrorModel._flatten, _sample_plan and the arrays
// of the fired lists), and the block states of _block_states.  Integer work and comparisons of
// doubles only, except the cost, which repeats NumPy's pairwise sum operation for operation.
#include "compile.hpp"
#include "dem_walk.hpp"
#include "dem_chain.hpp"
#include "numpy_out.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <bit>
#include <memory>
#include <utility>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

template <typename T>
nb::object array_of(std::vector<T>&& values, size_t rows, size_t cols = 0) {
    return numpy_array<T>(std::move(values), rows, cols);
}

nb::object bool_array(std::vector<uint8_t>&& values) { return numpy_bools(std::move(values)); }

bool exact_int(PyObject* value, int64_t& out) {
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

// NumPy's pairwise sum of n doubles (pairwise_sum in loops_utils.h.src), the inner step of
// np.add.reduce on a contiguous float64 array: the same additions in the same order.
double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double res = -0.0;
        for (size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// sdim.dem._pairwise_sum(x) of a float64 array x of non-negative numbers (x.sum() on NumPy >= 2.3).
double numpy_sum(const std::vector<double>& x) {
    if (x.empty()) return 0.0;
    return pairwise_sum(x.data(), x.size());
}

struct Names {
    PyObject* probability = nullptr;
    PyObject* generators = nullptr;
    PyObject* table = nullptr;
    bool ok() {
        if (probability == nullptr) {
            probability = PyUnicode_InternFromString("probability");
            generators = PyUnicode_InternFromString("generators");
            table = PyUnicode_InternFromString("table");
        }
        if (probability && generators && table) return true;
        PyErr_Clear();
        return false;
    }
};

Names names;

// count values of T, not zeroed when made or grown: every value is written before it is read.
template <typename T>
struct Buf {
    std::unique_ptr<T[]> p;
    size_t n = 0, cap = 0;
    Buf() = default;
    explicit Buf(size_t count, size_t pad = 0) : p(new T[count + pad > 0 ? count + pad : 1]), n(count), cap(count + pad) {}
    T* data() { return p.get(); }
    const T* data() const { return p.get(); }
    size_t size() const { return n; }
    // Room for `need` values past the first `used`, which are kept.
    void room(size_t used, size_t need) {
        if (cap - used >= need) return;
        const size_t grown = std::max(2 * cap, used + need);
        std::unique_ptr<T[]> q(new T[grown]);
        if (used) std::memcpy(q.get(), p.get(), used * sizeof(T));
        p = std::move(q);
        cap = grown;
    }
};

template <typename T>
nb::object array_of(Buf<T>&& values, size_t rows, size_t cols = 0) {
    nb::capsule owner(values.p.get(), [](void* q) noexcept { delete[] static_cast<T*>(q); });
    T* data = values.p.release();
    return numpy_wrap<T>(data, rows, cols, owner);
}

// The arrays of dem_sampler_plan, as vectors.
struct PlanParts {
    std::vector<double> prob;
    std::vector<int64_t> n_gens;
    std::vector<uint8_t> has_entries;
    bool int32_pack = false;
    Buf<int32_t> pack32;
    Buf<int64_t> pack64;
    std::vector<int64_t> info;   // n_live rows of 2
    std::vector<int64_t> always_off, bin_ptr;
    std::vector<double> bin_pmax;
    double cost = 0.0;
    std::vector<int64_t> order, never;
    size_t n_live = 0;
};

// The values a record copy may write past the end of its record, which the next record's
// overwrites (pack holds as many more past its end).
template <typename T>
constexpr size_t kCopySpill = 32 / sizeof(T);

// build_parts with the pack of T (int32_t when int32_pack, else int64_t).
template <typename T>
bool build_parts_as(PyObject* list, PyTypeObject* type, int64_t d, int64_t n_targets, PlanParts& out,
                    Buf<T>& pack) {
    const auto n_mech = static_cast<size_t>(PyList_GET_SIZE(list));
    std::vector<double> prob(n_mech);
    std::vector<int64_t> n_gens(n_mech);
    std::vector<uint8_t> has_entries(n_mech);
    // Mechanism i's record of `pack`, at raw[rec_off[i] .. rec_off[i + 1]): its number of
    // generators, then for each generator its number of entries and its (target, value) pairs,
    // each as T (as the pack holds them).
    Buf<size_t> offsets(n_mech + 1);
    size_t* rec_off = offsets.data();
    // Typical two-qudit noise has up to four generators with one or two entries each.
    Buf<T> raw(0, 16 * n_mech + 64);
    size_t pos = 0;
    const bool odd = d % 2 == 1;
    const nb::int_ one(1);
    const T unit = static_cast<T>((odd ? (int64_t{1} << 32) : 1) % d);
    // Most generators are single targets or pairs with coefficient one.
    auto write_entry = [&](PyObject* gen, Py_ssize_t& it, T* w) {
        PyObject *key, *value;
        int64_t t, v;
        if (!PyDict_Next(gen, &it, &key, &value) || !exact_int(key, t) || t < 0 || t >= n_targets)
            return false;
        w[0] = static_cast<T>(t);
        if (value == one.ptr()) {
            w[1] = unit;
            return true;
        }
        if (!exact_int(value, v)) return false;
        if (v < 0 || v >= d) {
            v %= d;
            if (v < 0) v += d;
        }
        if (odd) v = (v << 32) % d;
        w[1] = static_cast<T>(v);
        return true;
    };
    for (size_t i = 0; i < n_mech; ++i) {
        // mechanism_type is the caller's: reading a field can run Python code (a property or
        // __getattribute__) that changes the list, so read it again for each mechanism and hold it.
        if (static_cast<size_t>(PyList_GET_SIZE(list)) != n_mech) return false;
        PyObject* mech = PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i));
        if (Py_TYPE(mech) != type) return false;
        nb::object hold_mech = nb::borrow(mech);
        // What PyObject_GetAttr calls for a str name, without its wrapper (read at each call, as it
        // does): a failed read is refused all the same.
        auto getattro = [type](PyObject* obj, PyObject* name) -> PyObject* {
            const getattrofunc f = type->tp_getattro;
            return f != nullptr ? f(obj, name) : nullptr;
        };
        PyObject* p = getattro(mech, names.probability);
        if (p == nullptr || !PyFloat_CheckExact(p)) {
            Py_XDECREF(p);
            PyErr_Clear();
            return false;
        }
        prob[i] = PyFloat_AS_DOUBLE(p);
        Py_DECREF(p);
        PyObject* table = getattro(mech, names.table);
        if (table == nullptr) PyErr_Clear();
        Py_XDECREF(table);
        if (table != Py_None) return false;
        PyObject* gens = getattro(mech, names.generators);
        if (gens == nullptr || !PyList_CheckExact(gens)) {
            Py_XDECREF(gens);
            PyErr_Clear();
            return false;
        }
        nb::object hold = nb::steal(gens);
        const auto k = static_cast<size_t>(PyList_GET_SIZE(gens));
        n_gens[i] = static_cast<int64_t>(k);
        rec_off[i] = pos;
        // Reserve a length and two pairs per generator for one- and two-qudit noise.
        // Large arbitrary lists still grow incrementally as their entries are checked.
        const size_t stride = k <= 4 ? 5 : 0;
        raw.room(pos, 1 + stride * k);
        raw.data()[pos++] = static_cast<T>(k);
        for (size_t g = 0; g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen)) return false;
            const auto cap = static_cast<size_t>(PyDict_GET_SIZE(gen));
            if (1 + 2 * cap > stride) raw.room(pos, 1 + 2 * cap + stride * (k - g - 1));
            T* w = raw.data() + pos;
            Py_ssize_t it = 0;
            // No Python calls while reading exact integer pairs, so the size stays fixed.
            if (cap == 2) {
                if (!write_entry(gen, it, w + 1) || !write_entry(gen, it, w + 3)) return false;
            } else {
                for (size_t j = 0; j < cap; ++j)
                    if (!write_entry(gen, it, w + 1 + 2 * j)) return false;
            }
            w[0] = static_cast<T>(cap);
            pos += 1 + 2 * cap;
        }
        has_entries[i] = pos > rec_off[i] + 1 + k;
    }
    rec_off[n_mech] = pos;
    // The record copies below read as many values past the last record as they may write.
    raw.room(pos, kCopySpill<T>);

    auto bits = [&](int64_t i) {
        int64_t b;
        std::memcpy(&b, &prob[static_cast<size_t>(i)], sizeof b);
        return b;
    };
    // live, then always from the back: n_mech slots hold both.
    std::vector<int64_t> never;
    Buf<int64_t> indices(n_mech);
    int64_t* live_always = indices.data();
    Buf<double> costs(n_mech);
    double* terms = costs.data();
    size_t n_live = 0, n_always = 0, total = 0;
    int64_t always_work = 0;
    for (size_t i = 0; i < n_mech; ++i) {
        if (prob[i] != prob[i]) return false;
        const auto len = static_cast<int64_t>(rec_off[i + 1] - rec_off[i]);
        const int64_t ents = (len - 1 - n_gens[i]) / 2;
        if (ents <= 0) continue;
        const int64_t work = n_gens[i] + ents;
        if (prob[i] > 0.0 && prob[i] < 1.0) {
            terms[n_live] = prob[i] * static_cast<double>(work);
            live_always[n_live++] = static_cast<int64_t>(i);
            total += static_cast<size_t>(len);
        } else if (prob[i] >= 1.0) {
            live_always[n_mech - ++n_always] = static_cast<int64_t>(i);
            always_work += work;
            total += static_cast<size_t>(len);
        } else {
            never.push_back(static_cast<int64_t>(i));
        }
    }
    const double cost = static_cast<double>(always_work) + (n_live ? pairwise_sum(terms, n_live) : 0.0);
    // A stable sort of live by bin key, then always in turn. The key of a probability in (0, 1)
    // is below 2**14.
    const int64_t* live = live_always;
    std::vector<int64_t> order(n_live + n_always);
    int64_t key_lo = INT64_MAX, key_hi = -1;
    for (size_t j = 0; j < n_live; ++j) {
        key_lo = std::min(key_lo, bits(live[j]) >> 49);
        key_hi = std::max(key_hi, bits(live[j]) >> 49);
    }
    if (n_live && key_hi - key_lo < 64 + 4 * static_cast<int64_t>(n_live)) {
        // A counting sort over the keys' range: stable, as the sorts below.
        std::vector<int64_t> start(static_cast<size_t>(key_hi - key_lo) + 2, 0);
        for (size_t j = 0; j < n_live; ++j) ++start[static_cast<size_t>((bits(live[j]) >> 49) - key_lo) + 1];
        for (size_t b = 1; b < start.size(); ++b) start[b] += start[b - 1];
        for (size_t j = 0; j < n_live; ++j)
            order[static_cast<size_t>(start[static_cast<size_t>((bits(live[j]) >> 49) - key_lo)]++)] = live[j];
    } else if (n_live < 512) {
        std::vector<std::pair<int64_t, int64_t>> keyed(n_live);
        for (size_t j = 0; j < n_live; ++j) keyed[j] = {bits(live[j]) >> 49, live[j]};
        // The indices, distinct and increasing in live, break the ties as a stable sort would.
        std::sort(keyed.begin(), keyed.end());
        for (size_t j = 0; j < n_live; ++j) order[j] = keyed[j].second;
    } else {
        std::vector<int64_t> start((1 << 14) + 1, 0);
        for (size_t j = 0; j < n_live; ++j) ++start[static_cast<size_t>(bits(live[j]) >> 49) + 1];
        for (size_t b = 1; b < start.size(); ++b) start[b] += start[b - 1];
        for (size_t j = 0; j < n_live; ++j)
            order[static_cast<size_t>(start[static_cast<size_t>(bits(live[j]) >> 49)]++)] = live[j];
    }
    for (size_t j = 0; j < n_always; ++j) order[n_live + j] = live_always[n_mech - 1 - j];
    // The records in order, with each one's offset: info for the binned ones (with its
    // probability's bits), always_off for the others.
    pack = Buf<T>(total, kCopySpill<T>);
    std::vector<int64_t> info(2 * n_live), always_off(n_always), bin_ptr;
    std::vector<double> bin_pmax;
    if (n_live) {
        const size_t bins = std::min<size_t>(key_hi - key_lo + 1, 8);
        bin_ptr.reserve(bins + 1);
        bin_pmax.reserve(bins);
    }
    T* w = pack.data();
    const T* r0 = raw.data();
    size_t at = 0;
    int64_t last_key = -1;
    for (size_t k = 0; k < order.size(); ++k) {
        const auto m = static_cast<size_t>(order[k]);
        const size_t len = rec_off[m + 1] - rec_off[m];
        const T* r = r0 + rec_off[m];
        for (size_t j = 0; j < len; j += kCopySpill<T>) std::memcpy(w + at + j, r + j, 32);
        if (k < n_live) {
            const int64_t b = bits(order[k]);
            info[2 * k] = static_cast<int64_t>(at);
            info[2 * k + 1] = b;
            const double pk = prob[m];
            if (k == 0 || (b >> 49) != last_key) {
                bin_ptr.push_back(static_cast<int64_t>(k));
                bin_pmax.push_back(pk);
                last_key = b >> 49;
            } else if (pk > bin_pmax.back()) {
                bin_pmax.back() = pk;
            }
        } else {
            always_off[k - n_live] = static_cast<int64_t>(at);
        }
        at += len;
    }
    bin_ptr.push_back(static_cast<int64_t>(n_live));
    out.prob = std::move(prob);
    out.n_gens = std::move(n_gens);
    out.has_entries = std::move(has_entries);
    out.info = std::move(info);
    out.always_off = std::move(always_off);
    out.bin_ptr = std::move(bin_ptr);
    out.bin_pmax = std::move(bin_pmax);
    out.cost = cost;
    out.order = std::move(order);
    out.never = std::move(never);
    out.n_live = n_live;
    return true;
}

// What sdim.dem._sampler_arrays builds for a model of dimension q (checked by the caller) with
// n_targets detectors and observables, before the bins' log(1 - pmax):
// (mech_prob, n_gens, has_entries, pack, info, always_off, bin_ptr, bin_pmax, cost, order, never),
// with cost the sum of _sample_plan before the bins are added and order the binned mechanisms then
// the always-on ones.  None for anything _sampler_arrays would raise on or take another path for (a
// list that is not a list of instances of mechanism_type, ErrorMechanism itself, whose
// probabilities are Python floats, whose generators are lists of dicts of Python ints in int64 and
// whose tables are None; a target out of range; a NaN probability; an int32 pack with
// n_targets > INT32_MAX), so that the caller runs its own steps and raises its errors in its order.
bool build_parts(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_targets, bool int32_pack,
                 PlanParts& out) {
    PyObject* list = mechanisms.ptr();
    if (!PyList_CheckExact(list) || !PyType_Check(mechanism_type.ptr()) || d < 1 || !names.ok()) return false;
    // An int32 pack holds targets up to INT32_MAX only (sdim asks for one when n_targets <= INT32_MAX).
    if (int32_pack && n_targets > INT32_MAX) return false;
    auto* type = reinterpret_cast<PyTypeObject*>(mechanism_type.ptr());
    const auto n_mech = static_cast<size_t>(PyList_GET_SIZE(list));
    for (size_t i = 0; i < n_mech; ++i)
        if (Py_TYPE(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i))) != type) return false;
    out.int32_pack = int32_pack;
    return int32_pack ? build_parts_as<int32_t>(list, type, d, n_targets, out, out.pack32)
                      : build_parts_as<int64_t>(list, type, d, n_targets, out, out.pack64);
}

nb::object dem_sampler_plan(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_targets,
                            bool int32_pack) {
    PlanParts p;
    if (!build_parts(mechanisms, mechanism_type, d, n_targets, int32_pack, p)) return nb::none();
    const size_t n_mech = p.prob.size(), n_live = p.n_live, n_always = p.always_off.size(),
                 n_bins = p.bin_ptr.size(), n_order = p.order.size(), n_never = p.never.size();
    const size_t n_pack = p.int32_pack ? p.pack32.size() : p.pack64.size();
    nb::object pack = p.int32_pack ? array_of<int32_t>(std::move(p.pack32), n_pack)
                                   : array_of<int64_t>(std::move(p.pack64), n_pack);
    return nb::make_tuple(array_of<double>(std::move(p.prob), n_mech), array_of<int64_t>(std::move(p.n_gens), n_mech),
                          bool_array(std::move(p.has_entries)), pack,
                          array_of<int64_t>(std::move(p.info), n_live, 2),
                          array_of<int64_t>(std::move(p.always_off), n_always),
                          array_of<int64_t>(std::move(p.bin_ptr), n_bins),
                          array_of<double>(std::move(p.bin_pmax), n_bins - 1), p.cost,
                          array_of<int64_t>(std::move(p.order), n_order), array_of<int64_t>(std::move(p.never), n_never));
}

// _block_states: word j of block c is splitmix64's output function of base + (4c + j) * gamma
// mod 2**64, base being seed + (4 first + 1) * gamma mod 2**64.
nb::object block_states(uint64_t base, uint64_t gamma, size_t count) {
    std::vector<uint64_t> words(4 * count);
    for (size_t k = 0; k < words.size(); ++k) {
        uint64_t z = base + static_cast<uint64_t>(k) * gamma;
        z ^= z >> 30;
        z *= 0xBF58476D1CE4E5B9ULL;
        z ^= z >> 27;
        z *= 0x94D049BB133111EBULL;
        z ^= z >> 31;
        words[k] = z;
    }
    return array_of<uint64_t>(std::move(words), count, 4);
}

// The bins' log(1 - pmax) of sdim.dem._cached_log_keep: a lookup in its dict `cache`, and on a
// miss log_keep(p) stored there, the dict cleared first when it holds 4096 or more.
double bin_keep(double pmax, nb::handle cache, nb::handle log_keep) {
    nb::object key = nb::steal(PyFloat_FromDouble(pmax));
    if (!key.is_valid()) throw nb::python_error();
    PyObject* value = PyDict_GetItemWithError(cache.ptr(), key.ptr());
    nb::object held;
    if (value == nullptr) {
        if (PyErr_Occurred()) throw nb::python_error();
        if (PyDict_Size(cache.ptr()) >= 4096) PyDict_Clear(cache.ptr());
        held = log_keep(key);
        if (PyDict_SetItem(cache.ptr(), key.ptr(), held.ptr()) != 0) throw nb::python_error();
        value = held.ptr();
    }
    const double v = PyFloat_AsDouble(value);
    if (v == -1.0 && PyErr_Occurred()) throw nb::python_error();
    return v;
}

std::vector<double> bins_keep(const double* pmax, size_t n_bins, nb::handle cache, nb::handle log_keep) {
    std::vector<double> keep(n_bins);
    for (size_t b = 0; b < n_bins; ++b) keep[b] = bin_keep(pmax[b], cache, log_keep);
    return keep;
}

// sdim.dem._sampler_arrays of a model that dem_sampler_plan packs, in one call: (cost, args), with
// args (bin_ptr, bin_pmax, bin_log_keep, info, info.view(float64), always_off, pack, d, thresh,
// nprime) + no_tables, `constants` being (thresh, nprime), and the three items of `flat` appended
// to it when it is a list: (mech_prob, has_entries), (order[:n_live], order[n_live:], n_gens) and
// (never, no_loose, no_loose).  The bins' log(1 - pmax) are those of sdim.dem._cached_log_keep (a
// lookup in its dict `cache`, and on a miss log_keep(p) stored there, the dict cleared first when
// it holds 4096 or more), and the cost has the bins added (cost + n_bins / chunk).  None as
// dem_sampler_plan is.
nb::object dem_sampler_setup(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_targets,
                             bool int32_pack, nb::handle cache, nb::handle log_keep, int64_t chunk,
                             nb::handle constants, nb::handle no_tables, nb::handle no_loose, nb::handle flat) {
    if (!PyDict_CheckExact(cache.ptr()) || chunk < 1 || !PyTuple_CheckExact(constants.ptr())
        || PyTuple_GET_SIZE(constants.ptr()) != 2 || !PyTuple_CheckExact(no_tables.ptr())
        || (!flat.is_none() && !PyList_CheckExact(flat.ptr())) || !numpy_out_detail::numpy().ok())
        return nb::none();
    nb::object plan = dem_sampler_plan(mechanisms, mechanism_type, d, n_targets, int32_pack);
    if (plan.is_none()) return plan;
    PyObject* items = plan.ptr();
    PyObject* pmax_obj = PyTuple_GET_ITEM(items, 7);
    auto pmax = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(nb::handle(pmax_obj));
    const size_t n_bins = pmax.shape(0);
    std::vector<double> keep = bins_keep(pmax.data(), n_bins, cache, log_keep);
    auto item = [&](Py_ssize_t k) { return nb::borrow(PyTuple_GET_ITEM(items, k)); };
    // plan: (mech_prob, n_gens, has_entries, pack, info, always_off, bin_ptr, bin_pmax, cost, order, never)
    nb::object info = item(4);
    nb::object info_p = nb::steal(PyObject_CallMethod(info.ptr(), "view", "O", numpy_out_detail::numpy().f64));
    if (!info_p.is_valid()) throw nb::python_error();
    const double cost = PyFloat_AS_DOUBLE(PyTuple_GET_ITEM(items, 8)) +
                        static_cast<double>(n_bins) / static_cast<double>(chunk);
    const Py_ssize_t n_tables = PyTuple_GET_SIZE(no_tables.ptr());
    nb::object args = nb::steal(PyTuple_New(10 + n_tables));
    if (!args.is_valid()) throw nb::python_error();
    nb::object parts[10] = {item(6), item(7), array_of<double>(std::move(keep), n_bins), info, info_p, item(5),
                            item(3), nb::int_(d), nb::borrow(PyTuple_GET_ITEM(constants.ptr(), 0)),
                            nb::borrow(PyTuple_GET_ITEM(constants.ptr(), 1))};
    for (Py_ssize_t k = 0; k < 10; ++k) PyTuple_SET_ITEM(args.ptr(), k, parts[k].release().ptr());
    for (Py_ssize_t k = 0; k < n_tables; ++k) {
        PyObject* t = PyTuple_GET_ITEM(no_tables.ptr(), k);
        Py_INCREF(t);
        PyTuple_SET_ITEM(args.ptr(), 10 + k, t);
    }
    if (!flat.is_none()) {
        nb::object order = item(9);
        const Py_ssize_t n_live = PyObject_Length(info.ptr());
        nb::object head = nb::steal(PySequence_GetSlice(order.ptr(), 0, n_live));
        nb::object tail = head.is_valid() ? nb::steal(PySequence_GetSlice(order.ptr(), n_live, PY_SSIZE_T_MAX))
                                          : nb::object();
        if (n_live < 0 || !tail.is_valid()) throw nb::python_error();
        nb::object rows[3] = {nb::make_tuple(item(0), item(2)), nb::make_tuple(head, tail, item(1)),
                              nb::make_tuple(item(10), no_loose, no_loose)};
        for (auto& row : rows)
            if (PyList_Append(flat.ptr(), row.ptr()) != 0) throw nb::python_error();
    }
    return nb::make_tuple(cost, args);
}

struct SeedMixer {
    uint32_t hash_const = 0x43b0d7e5u;

    uint32_t hashmix(uint32_t v) {
        v ^= hash_const;
        hash_const *= 0x931e8875u;
        v *= hash_const;
        return v ^ (v >> 16);
    }

    static uint32_t mix(uint32_t a, uint32_t b) {
        const uint32_t r = 0xca01f9ddu * a - 0x4973f715u * b;
        return r ^ (r >> 16);
    }
};

// The (seed, gamma) of sdim.dem._stream_key for np.random.SeedSequence(seed) with an int seed in
// [0, 2**64): its pool as numpy's SeedSequence mixes it (mix_entropy with the default pool of four
// words and no spawn key), the entropy being the seed's 32-bit words, low first ([0] for 0).
bool stream_key(PyObject* value, uint64_t& start_out, uint64_t& gamma_out) {
    if (!PyLong_CheckExact(value)) return false;
    const unsigned long long x = PyLong_AsUnsignedLongLong(value);
    if (x == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    uint32_t entropy[2] = {static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32)};
    const size_t n = entropy[1] != 0 ? 2 : 1;
    SeedMixer mixer;
    uint32_t pool[4];
    for (size_t i = 0; i < 4; ++i) pool[i] = mixer.hashmix(i < n ? entropy[i] : 0u);
    for (size_t src = 0; src < 4; ++src)
        for (size_t dst = 0; dst < 4; ++dst)
            if (src != dst) pool[dst] = mixer.mix(pool[dst], mixer.hashmix(pool[src]));
    const uint64_t start = static_cast<uint64_t>(pool[0]) | static_cast<uint64_t>(pool[1]) << 32;
    uint64_t gamma = static_cast<uint64_t>(pool[2]) | static_cast<uint64_t>(pool[3]) << 32 | 1u;
    int changes = 0;
    for (uint64_t w = gamma ^ (gamma >> 1); w != 0; w &= w - 1) ++changes;
    if (changes < 24) gamma ^= 0xAAAAAAAAAAAAAAAAull;
    start_out = start;
    gamma_out = gamma;
    return true;
}

nb::object seed_stream_key(nb::handle seed) {
    uint64_t start, gamma;
    if (!stream_key(seed.ptr(), start, gamma)) return nb::none();
    return nb::make_tuple(nb::int_(start), nb::int_(gamma));
}

#if defined(__SIZEOF_INT128__) && SIZE_MAX == UINT64_MAX
// PCG64 seeded by the child (1, block). NumPy's uint8 draw in [0, 2) consumes
// the high bit of each byte, low byte first, and starts a fresh stream per block.
void fill_coin_bits(const uint32_t* prefix, uint32_t block, uint8_t* out, size_t count) {
    SeedMixer mixer;
    // Four entropy words, twelve cross-mixes and four mixes for the first spawn key.
    for (int i = 0; i < 20; ++i) mixer.hash_const *= 0x931e8875u;
    uint32_t pool[4];
    for (int i = 0; i < 4; ++i) pool[i] = mixer.mix(prefix[i], mixer.hashmix(block));

    // SeedSequence.generate_state(4, uint64) pairs successive 32-bit outputs low first.
    uint32_t h = 0x8b51f9ddu;
    uint64_t seed[4] = {};
    for (int i = 0; i < 8; ++i) {
        uint32_t v = pool[i % 4] ^ h;
        h *= 0x58f38dedu;
        v *= h;
        seed[i / 2] |= static_cast<uint64_t>(v ^ (v >> 16)) << (32 * (i % 2));
    }
    using U128 = unsigned __int128;
    constexpr U128 multiplier = (U128{0x2360ed051fc65da4ULL} << 64) | 0x4385df649fccf645ULL;
    const U128 inc = ((U128{seed[2]} << 64 | seed[3]) << 1) | 1;
    U128 state = ((U128{seed[0]} << 64 | seed[1]) + inc) * multiplier + inc;
    for (size_t i = 0; i < count;) {
        state = state * multiplier + inc;
        const auto bits = std::rotr(static_cast<uint64_t>(state ^ (state >> 64)), static_cast<int>(state >> 122));
        for (int j = 7; j < 64 && i < count; j += 8) out[i++] = (bits >> j) & 1;
    }
}

nb::object xdem_coin_bits(nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> prefix,
                          sdim_walk::ConstI64_1 blocks, sdim_walk::ConstI64_1 ptr) {
    const size_t n = blocks.shape(0);
    if (prefix.shape(0) != 4 || ptr.shape(0) != n + 1 ||
        reinterpret_cast<uintptr_t>(prefix.data()) % alignof(uint32_t) ||
        reinterpret_cast<uintptr_t>(blocks.data()) % alignof(int64_t) ||
        reinterpret_cast<uintptr_t>(ptr.data()) % alignof(int64_t) || ptr.data()[0] != 0)
        throw nb::value_error("invalid XDEM coin layout");
    const int64_t* ids = blocks.data();
    const int64_t* offsets = ptr.data();
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] > UINT32_MAX || (i && ids[i] < ids[i - 1]) || offsets[i + 1] < offsets[i])
            throw nb::value_error("invalid XDEM coin block or offset");
    }
    std::vector<uint8_t> bits(static_cast<size_t>(offsets[n]));
    for (size_t i = 0; i < n;) {
        const size_t first = i++;
        while (i < n && ids[i] == ids[first]) ++i;
        if (offsets[i] != offsets[first])
            fill_coin_bits(prefix.data(), static_cast<uint32_t>(ids[first]), bits.data() + offsets[first],
                           offsets[i] - offsets[first]);
    }
    return numpy_array(std::move(bits));
}
#endif


// The state of a sdim.dem.CompiledDemSampler made by dem_sampler_core: the arrays of
// dem_sampler_setup kept as vectors, with the DemWalkPlan made from them and the stream's key, so
// that the sampler draws with no per-array conversion.  The Python arrays (arrays(), flat()) are
// made only when a step other than the walk needs them, each once, and are the arrays that
// dem_sampler_setup returns, value for value and dtype for dtype.
struct DemSamplerCore {
    PlanParts p;
    std::vector<double> keep;
    bool keep_made = false;
    nb::object cache, log_keep;
    int64_t d = 0, n_det = 0, n_obs = 0, chunk = 0;
    uint64_t thresh = 0, nprime = 0;
    double cost = 0.0;
    nb::object constants, no_tables, no_loose;
    // The DemWalkPlan of the default walk and the views it reads, None in a core of the chain walk.
    nb::object walk_plan;
    sdim_walk::I64_1 v_bin_ptr, v_always, v_tab_alias;
    sdim_walk::F64_1 v_pmax, v_keep;
    sdim_walk::Pack v_pack;
    sdim_walk::I64_2 v_info, v_tab_info;
    sdim_walk::U64_1 v_tab_keep, v_tab_coef;
    // The ChainWalkPlan of the model's chains (sdim.dem_chain.ChainPlan), None in a core of the default
    // walk and when the chain walk
    // does not take the model, and the chain arrays as NumPy arrays once asked for.
    nb::object chain_plan, chain_made;
    bool has_key = false;
    uint64_t start = 0, gamma = 0;
    nb::object arrays_made, flat_made;

    nb::object key() const {
        if (!has_key) return nb::none();
        return nb::make_tuple(nb::int_(start), nb::int_(gamma));
    }

    void set_key(uint64_t s, uint64_t g) {
        start = s;
        gamma = g;
        has_key = true;
    }

    // dem_sampler_setup's (cost, args).  Made whole, then kept: a call that meets another's array
    // returns that one.
    nb::object arrays() {
        if (arrays_made.is_valid()) return arrays_made;
        const size_t n_bins = p.bin_pmax.size(), n_live = p.n_live;
        if (!keep_made) {
            keep = bins_keep(p.bin_pmax.data(), n_bins, cache, log_keep);
            keep_made = true;
        }
        nb::object info = numpy_copy<int64_t>(p.info.data(), n_live, 2);
        nb::object info_p = nb::steal(PyObject_CallMethod(info.ptr(), "view", "O", numpy_out_detail::numpy().f64));
        if (!info_p.is_valid()) throw nb::python_error();
        nb::object pack = p.int32_pack ? numpy_copy<int32_t>(p.pack32.data(), p.pack32.size())
                                       : numpy_copy<int64_t>(p.pack64.data(), p.pack64.size());
        const Py_ssize_t n_tables = PyTuple_GET_SIZE(no_tables.ptr());
        nb::object args = nb::steal(PyTuple_New(10 + n_tables));
        if (!args.is_valid()) throw nb::python_error();
        nb::object parts[10] = {numpy_copy<int64_t>(p.bin_ptr.data(), p.bin_ptr.size()),
                                numpy_copy<double>(p.bin_pmax.data(), n_bins),
                                numpy_copy<double>(keep.data(), n_bins), info, info_p,
                                numpy_copy<int64_t>(p.always_off.data(), p.always_off.size()), pack, nb::int_(d),
                                nb::borrow(PyTuple_GET_ITEM(constants.ptr(), 0)),
                                nb::borrow(PyTuple_GET_ITEM(constants.ptr(), 1))};
        for (Py_ssize_t k = 0; k < 10; ++k) PyTuple_SET_ITEM(args.ptr(), k, parts[k].release().ptr());
        for (Py_ssize_t k = 0; k < n_tables; ++k) {
            PyObject* t = PyTuple_GET_ITEM(no_tables.ptr(), k);
            Py_INCREF(t);
            PyTuple_SET_ITEM(args.ptr(), 10 + k, t);
        }
        nb::object made = nb::make_tuple(cost, args);
        if (!arrays_made.is_valid()) arrays_made = made;
        return arrays_made;
    }

    // The three items that dem_sampler_setup appends to `flat`, as a list; made and kept as arrays() is.
    nb::object flat() {
        if (flat_made.is_valid()) return flat_made;
        const size_t n_mech = p.prob.size();
        nb::object order = numpy_copy<int64_t>(p.order.data(), p.order.size());
        const auto n_live = static_cast<Py_ssize_t>(p.n_live);
        nb::object head = nb::steal(PySequence_GetSlice(order.ptr(), 0, n_live));
        nb::object tail = head.is_valid() ? nb::steal(PySequence_GetSlice(order.ptr(), n_live, PY_SSIZE_T_MAX))
                                          : nb::object();
        if (!tail.is_valid()) throw nb::python_error();
        nb::object prob = numpy_copy<double>(p.prob.data(), n_mech);
        nb::object has_entries = numpy_copy<bool>(p.has_entries.data(), n_mech);
        nb::object n_gens = numpy_copy<int64_t>(p.n_gens.data(), n_mech);
        nb::object never = numpy_copy<int64_t>(p.never.data(), p.never.size());
        nb::list made;
        made.append(nb::make_tuple(prob, has_entries));
        made.append(nb::make_tuple(head, tail, n_gens));
        made.append(nb::make_tuple(never, no_loose, no_loose));
        if (!flat_made.is_valid()) flat_made = made;
        return flat_made;
    }

    bool walk(const sdim_walk::Rows& det, const sdim_walk::Rows& obs, const sdim_walk::U64_2& states,
              int64_t n_chunks, int64_t bits_nd, const std::string& isa) const {
        return sdim_walk::walk(walk_plan, 0, n_chunks, det, obs, chunk, states, v_bin_ptr, v_pmax, v_keep, v_always,
                               v_pack, d, thresh, nprime, v_tab_info, v_tab_keep, v_tab_alias, v_tab_coef, bits_nd,
                               isa);
    }

    // CompiledDemSampler._draw for blocks n_chunks blocks, the first one's states being states[0]:
    // the call of _draw_blocks to dem_walk.  False, with nothing written, when there is no plan or
    // dem_walk does not take the arrays.
    bool draw(sdim_walk::AnyRows det, sdim_walk::AnyRows obs, sdim_walk::ConstU64_2 states, int64_t n_chunks,
              int64_t bits_nd, const std::string& isa) const {
        if (walk_plan.is_none() || !sdim_walk::tables_set()) return false;
        return walk(sdim_walk::rows_of(det), sdim_walk::rows_of(obs), sdim_walk::span_of<const uint64_t, 2>(states),
                    n_chunks, bits_nd, isa);
    }

    // The first `shots` (1 .. chunk) dense rows of block `block` of the stream, in new zero arrays
    // of `dtype`, as _draw_blocks fills them: (det, obs), or None when draw would return False.
    nb::object sample_small(int64_t shots, nb::handle dtype, int64_t block, const std::string& isa) const {
        auto& np = numpy_out_detail::numpy();
        // dtype must be a NumPy dtype: an instance of a class made by NumPy's dtype metaclass.
        if (walk_plan.is_none() || !has_key || shots < 1 || shots > chunk || block < 0 || !np.ok()
            || Py_TYPE(Py_TYPE(dtype.ptr())) != Py_TYPE(Py_TYPE(np.i64)) || !sdim_walk::tables_set())
            return nb::none();
        void* dp = nullptr;
        void* op = nullptr;
        nb::object det = nb::steal(np.empty(dtype.ptr(), 2, static_cast<size_t>(shots), static_cast<size_t>(n_det), dp));
        if (!det.is_valid()) throw nb::python_error();
        nb::object obs = nb::steal(np.empty(dtype.ptr(), 2, static_cast<size_t>(shots), static_cast<size_t>(n_obs), op));
        if (!obs.is_valid()) throw nb::python_error();
        auto det_v = nb::cast<sdim_walk::AnyRows>(det);
        auto obs_v = nb::cast<sdim_walk::AnyRows>(obs);
        if (det_v.nbytes()) std::memset(det_v.data(), 0, det_v.nbytes());
        if (obs_v.nbytes()) std::memset(obs_v.data(), 0, obs_v.nbytes());
        // _block_states of one block: words 0 .. 3 from base = start + (4 block + 1) gamma mod 2**64.
        alignas(32) uint64_t words[4];
        const uint64_t base = start + (4 * static_cast<uint64_t>(block) + 1) * gamma;
        for (uint64_t k = 0; k < 4; ++k) {
            uint64_t z = base + k * gamma;
            z ^= z >> 30;
            z *= 0xBF58476D1CE4E5B9ULL;
            z ^= z >> 27;
            z *= 0x94D049BB133111EBULL;
            z ^= z >> 31;
            words[k] = z;
        }
        sdim_walk::U64_2 states;
        states.ptr = words;
        states.dims[0] = 1;
        states.dims[1] = 4;
        if (!walk(sdim_walk::rows_of(det_v), sdim_walk::rows_of(obs_v), states, 1, -1, isa)) return nb::none();
        return nb::make_tuple(det, obs);
    }

    // The ChainWalkPlan of the model, or None.
    nb::object chain() const { return chain_plan; }

    // The chain walk of block b of the core's stream into det and obs (sdim_chain::walk_blocks):
    // whether it drew.
    bool draw_block(int64_t b, nb::handle det, nb::handle obs, bool packed, const std::string& isa) const {
        return has_key && !chain_plan.is_none()
               && sdim_chain::walk_blocks(chain_plan, b, 1, start, gamma, det, obs, packed, isa);
    }

    // The dense rows of the next `shots` shots of the core's stream from block b, as new arrays of
    // `dtype`, when they are whole blocks among the first 256 shots: (det, obs, the next block),
    // else None.
    nb::object draw_first(int64_t b, int64_t shots, nb::handle dtype, const std::string& isa) const {
        if (!has_key || chain_plan.is_none() || b < 0 || b >= 9 || shots < 1 || shots > 256) return nb::none();
        int64_t n = 0, covered = 0;
        while (covered < shots && b + n < 9) covered += sdim_chain::first_block_shots(b + n++);
        if (covered != shots) return nb::none();
        auto& np = numpy_out_detail::numpy();
        // A NumPy dtype: its type is an instance of the metaclass of NumPy's dtype classes.
        if (!np.ok() || PyObject_IsInstance(reinterpret_cast<PyObject*>(Py_TYPE(dtype.ptr())),
                                            reinterpret_cast<PyObject*>(Py_TYPE(Py_TYPE(np.i64)))) != 1) {
            PyErr_Clear();
            return nb::none();
        }
        void* d = nullptr;
        void* o = nullptr;
        nb::object det = nb::steal(np.empty(dtype.ptr(), 2, static_cast<size_t>(shots), static_cast<size_t>(n_det), d));
        if (!det.is_valid()) throw nb::python_error();
        nb::object obs = nb::steal(np.empty(dtype.ptr(), 2, static_cast<size_t>(shots), static_cast<size_t>(n_obs), o));
        if (!obs.is_valid()) throw nb::python_error();
        // The checked NumPy constructor already gave us the two fresh, contiguous uint8 buffers.
        if (b == 0 && shots == 1 && this->d == 2 && dtype.ptr() == np.u8 && np.new_from_descr) {
            if (!sdim_chain::walk_first_u8(chain_plan, start, gamma, n_det, n_obs, d, o, isa)) return nb::none();
        } else if (!sdim_chain::walk_blocks(chain_plan, b, n, start, gamma, det, obs, false, isa)) {
            return nb::none();
        }
        return nb::make_tuple(det, obs, b + n);
    }

    // build_chains of the model into out (full or not, as build_chains): whether the chain walk takes it.
    bool chain_build(sdim_chain::ChainArrays& out, bool full = true, nb::handle chain_log = {}) const;

    // The chain arrays (ch_first, ch_n, ch_kind, ch_rank, ch_p, ch_lk, ch_binned, rec_off, rec_mech,
    // rec_thr) of sdim.dem_chain.ChainPlan, made once, or None without a chain plan.
    nb::object chain_arrays() {
        if (chain_made.is_valid()) return chain_made;
        if (chain_plan.is_none()) return nb::none();
        // Made again: the walk plan keeps what it reads, and the sampler nothing else of them.
        sdim_chain::ChainArrays c;
        if (!chain_build(c)) return nb::none();
        auto i64 = [](const std::vector<int64_t>& v) { return numpy_copy<int64_t>(v.data(), v.size()); };
        auto f64 = [](const std::vector<double>& v) { return numpy_copy<double>(v.data(), v.size()); };
        nb::object made = nb::make_tuple(i64(c.ch_first), i64(c.ch_n), i64(c.ch_kind), i64(c.ch_rank), f64(c.ch_p),
                                         f64(c.ch_lk), i64(c.ch_binned), i64(c.rec_off), i64(c.rec_mech),
                                         i64(c.rec_thr));
        if (!chain_made.is_valid()) chain_made = made;
        return chain_made;
    }
};

template <typename T>
const T* data_or_zero(const std::vector<T>& v) {
    alignas(64) static const T zero[8] = {};
    return v.empty() ? zero : v.data();
}

template <typename T>
const T* data_or_zero(const Buf<T>& v);

bool DemSamplerCore::chain_build(sdim_chain::ChainArrays& out, bool full, nb::handle chain_log) const {
    const void* pack = p.int32_pack ? static_cast<const void*>(data_or_zero(p.pack32))
                                    : static_cast<const void*>(data_or_zero(p.pack64));
    const size_t pack_len = p.int32_pack ? p.pack32.size() : p.pack64.size();
    auto lk = [&](double x) {
        if (!chain_log.is_valid()) return bin_keep(x, cache, log_keep);
        const double value = PyFloat_AsDouble(chain_log(x).ptr());
        if (value == -1.0 && PyErr_Occurred()) throw nb::python_error();
        return value;
    };
    return sdim_chain::build_chains(d, data_or_zero(p.info), p.n_live, data_or_zero(p.always_off),
                                    p.always_off.size(), data_or_zero(p.order), pack, p.int32_pack, pack_len, lk, out,
                                    full);
}

template <typename T>
const T* data_or_zero(const Buf<T>& v) {
    alignas(64) static const T zero[8] = {};
    return v.size() == 0 ? zero : v.data();
}

// A DemSamplerCore of a model that dem_sampler_setup packs (arguments as there, n_targets being
// num_detectors + num_observables), with the plan of the default walk or, with `chain`, of the chain
// walk, and with the key of `seed` when it is an int in [0, 2**64), or None
// as dem_sampler_setup is.
std::unique_ptr<DemSamplerCore> make_core(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_det,
                                          int64_t n_obs, bool int32_pack, nb::handle cache, nb::handle log_keep,
                                          int64_t chunk, nb::handle constants, nb::handle no_tables,
                                          nb::handle no_loose, nb::handle seed, bool chain, nb::handle prepare_walk = {}) {
    if (!PyDict_CheckExact(cache.ptr()) || chunk < 1 || !PyTuple_CheckExact(constants.ptr())
        || PyTuple_GET_SIZE(constants.ptr()) != 2 || !PyTuple_CheckExact(no_tables.ptr())
        || PyTuple_GET_SIZE(no_tables.ptr()) != 4 || n_det < 0 || n_obs < 0
        || n_det >= (int64_t{1} << 62) - n_obs || !numpy_out_detail::numpy().ok())
        return nullptr;
    uint64_t consts[2];
    for (int k = 0; k < 2; ++k) {
        PyObject* index = PyNumber_Index(PyTuple_GET_ITEM(constants.ptr(), k));
        const unsigned long long v = index ? PyLong_AsUnsignedLongLong(index) : 0;
        Py_XDECREF(index);
        if (index == nullptr || (v == static_cast<unsigned long long>(-1) && PyErr_Occurred())) {
            PyErr_Clear();
            return nullptr;
        }
        consts[k] = static_cast<uint64_t>(v);
    }
    auto core = std::make_unique<DemSamplerCore>();
    if (!build_parts(mechanisms, mechanism_type, d, n_det + n_obs, int32_pack, core->p)) return nullptr;
    PlanParts& p = core->p;
    const size_t n_bins = p.bin_pmax.size();
    core->cache = nb::borrow(cache);
    core->log_keep = nb::borrow(log_keep);
    core->d = d;
    core->n_det = n_det;
    core->n_obs = n_obs;
    core->chunk = chunk;
    core->thresh = consts[0];
    core->nprime = consts[1];
    core->cost = p.cost + static_cast<double>(n_bins) / static_cast<double>(chunk);
    core->constants = nb::borrow(constants);
    core->no_tables = nb::borrow(no_tables);
    core->no_loose = nb::borrow(no_loose);
    core->walk_plan = nb::none();
    core->chain_plan = nb::none();
    nb::object chain_log;
    if (!chain) {
        core->keep = bins_keep(p.bin_pmax.data(), n_bins, cache, log_keep);
        core->keep_made = true;
        core->v_bin_ptr = {data_or_zero(p.bin_ptr), {p.bin_ptr.size()}};
        core->v_pmax = {data_or_zero(p.bin_pmax), {n_bins}};
        core->v_keep = {data_or_zero(core->keep), {n_bins}};
        core->v_always = {data_or_zero(p.always_off), {p.always_off.size()}};
        core->v_info = {data_or_zero(p.info), {p.n_live, 2}};
        if (p.int32_pack) {
            core->v_pack.ptr = data_or_zero(p.pack32);
            core->v_pack.dims[0] = p.pack32.size();
            core->v_pack.dt = nb::dtype<int32_t>();
        } else {
            core->v_pack.ptr = data_or_zero(p.pack64);
            core->v_pack.dims[0] = p.pack64.size();
            core->v_pack.dt = nb::dtype<int64_t>();
        }
        static const std::vector<int64_t> no_i64;
        static const std::vector<uint64_t> no_u64;
        core->v_tab_info = {data_or_zero(no_i64), {0, 5}};
        core->v_tab_keep = {data_or_zero(no_u64), {0}};
        core->v_tab_alias = {data_or_zero(no_i64), {0}};
        core->v_tab_coef = {data_or_zero(no_u64), {0}};
        core->walk_plan = sdim_walk::plan(core->v_info, core->v_pack, core->v_tab_info, core->v_always, core->v_bin_ptr, d);
    }
    if (prepare_walk.is_valid()) {
        // Direct draws log the bins before ChainPlan multiplies p by its keep factor.
        // The smallest nonzero factor is 1/2. Bins are ordered by the high bits of p,
        // so the first bin alone detects every possible NumPy underflow at that step.
        core->keep = bins_keep(p.bin_pmax.data(), n_bins, cache, log_keep);
        core->keep_made = true;
        if (n_bins && p.bin_pmax.front() < 0x1p-1021) return core;
        chain_log = prepare_walk();
        if (chain_log.is_none()) return core;
    }
    if (chain) {
        const void* pack = p.int32_pack ? static_cast<const void*>(data_or_zero(p.pack32))
                                        : static_cast<const void*>(data_or_zero(p.pack64));
        const size_t pack_len = p.int32_pack ? p.pack32.size() : p.pack64.size();
        sdim_chain::ChainArrays chains;
        if (core->chain_build(chains, false, chain_log))
            core->chain_plan = sdim_chain::walk_plan_of(d, n_det, n_obs, chains, pack, p.int32_pack, pack_len,
                                                        consts[1]);
    }
    if (!seed.is_none()) {
        uint64_t start, gamma;
        if (stream_key(seed.ptr(), start, gamma)) core->set_key(start, gamma);
    }
    return core;
}

nb::object dem_sampler_core(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_det, int64_t n_obs,
                            bool int32_pack, nb::handle cache, nb::handle log_keep, int64_t chunk, nb::handle constants,
                            nb::handle no_tables, nb::handle no_loose, nb::handle seed, bool chain) {
    auto core = make_core(mechanisms, mechanism_type, d, n_det, n_obs, int32_pack, cache, log_keep, chunk, constants,
                          no_tables, no_loose, seed, chain);
    if (!core) return nb::none();
    return nb::cast(core.release(), nb::rv_policy::take_ownership);
}

nb::object dem_sampler_direct(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_det, int64_t n_obs,
                              bool int32_pack, nb::handle cache, nb::handle log_keep, int64_t chunk, nb::handle constants,
                              nb::handle no_tables, nb::handle no_loose, nb::handle prepare_walk) {
    auto core = make_core(mechanisms, mechanism_type, d, n_det, n_obs, int32_pack, cache, log_keep, chunk, constants,
                          no_tables, no_loose, nb::none(), true, prepare_walk);
    if (!core) return nb::none();
    return nb::cast(core.release(), nb::rv_policy::take_ownership);
}


// sdim.dem.CompiledDemSampler(dem, seed, dtype) of a model that dem_sampler_core packs, for an int
// seed in [0, 2**64) and the dtype `dtype` that _sample_dtype gave: the instance whose attributes
// are those __init__ sets, in its order, or None as dem_sampler_core is (nothing made then but the
// entries of the cache of log(1 - p)).  ctx is the tuple sdim.dem._NATIVE_SAMPLER_CONTEXT:
// (CompiledDemSampler, _BlockStream, the stream's _kept at first, ErrorMechanism, the cache and
// log_keep, the chunk, _NO_TABLES, _NO_LOOSE, threading.Lock, the sampler's attribute names, the
// stream's, the stream's `ahead`).
nb::object dem_sampler_new(nb::handle ctx, nb::handle mechanisms, int64_t d, int64_t n_det, int64_t n_obs,
                           bool int32_pack, nb::handle constants, nb::handle seed, nb::handle dtype, bool chain) {
    PyObject* c = ctx.ptr();
    if (!PyTuple_CheckExact(c) || PyTuple_GET_SIZE(c) != 13) return nb::none();
    auto item = [&](Py_ssize_t k) { return nb::handle(PyTuple_GET_ITEM(c, k)); };
    PyObject* names_s = item(10).ptr();
    PyObject* names_b = item(11).ptr();
    // object.__new__ called from C below skips the check that refuses a class with another C base (a dict
    // made so has no keys table): each class's own tp_new must be object.__new__, as sdim's are.
    auto plain = [](nb::handle type) {
        return PyType_Check(type.ptr())
               && reinterpret_cast<PyTypeObject*>(type.ptr())->tp_new == PyBaseObject_Type.tp_new;
    };
    if (!plain(item(0)) || !plain(item(1)) || !PyTuple_CheckExact(names_s)
        || PyTuple_GET_SIZE(names_s) != 20 || !PyTuple_CheckExact(names_b) || PyTuple_GET_SIZE(names_b) != 3
        || !PyLong_CheckExact(item(6).ptr()) || !PyLong_CheckExact(seed.ptr()))
        return nb::none();
    const int64_t chunk = PyLong_AsLongLong(item(6).ptr());
    if (chunk == -1 && PyErr_Occurred()) throw nb::python_error();
    auto core = make_core(mechanisms, item(3), d, n_det, n_obs, int32_pack, item(4), item(5), chunk, constants,
                          item(7), item(8), seed, chain);
    if (!core) return nb::none();
    if (!core->has_key) return nb::none();
    const uint64_t start = core->start, gamma = core->gamma;
    nb::object core_obj = nb::cast(core.release(), nb::rv_policy::take_ownership);
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    auto fresh = [&](nb::handle type) {
        auto* t = reinterpret_cast<PyTypeObject*>(type.ptr());
        nb::object o = nb::steal(PyBaseObject_Type.tp_new(t, empty.ptr(), nullptr));
        if (!o.is_valid()) throw nb::python_error();
        return o;
    };
    auto set = [](nb::handle obj, PyObject* names, Py_ssize_t k, nb::handle value) {
        if (PyObject_SetAttr(obj.ptr(), PyTuple_GET_ITEM(names, k), value.ptr()) != 0) throw nb::python_error();
    };
    nb::object stream = fresh(item(1));
    set(stream, names_b, 0, nb::make_tuple(nb::int_(start), nb::int_(gamma)));
    set(stream, names_b, 1, item(12));
    set(stream, names_b, 2, item(2));
    nb::object walk = nb::steal(PyList_New(1));
    if (!walk.is_valid()) throw nb::python_error();
    Py_INCREF(Py_None);
    PyList_SET_ITEM(walk.ptr(), 0, Py_None);
    nb::object lock = nb::steal(PyObject_CallNoArgs(item(9).ptr()));
    nb::object made_lock = lock.is_valid() ? nb::steal(PyObject_CallNoArgs(item(9).ptr())) : nb::object();
    if (!made_lock.is_valid()) throw nb::python_error();
    nb::object py_d = nb::int_(d), py_det = nb::int_(n_det), py_obs = nb::int_(n_obs);
    nb::object obj = fresh(item(0));
    nb::object args = nb::make_tuple(py_d, py_det, py_obs, seed, dtype);
    nb::object zero = nb::int_(0);
    nb::handle none = nb::none();
    const nb::handle values[20] = {dtype, py_det, py_obs, none, core_obj, none, none, nb::handle(Py_True), walk,
                                   stream, args, none, py_d, none, zero, none, none, none, lock, made_lock};
    for (Py_ssize_t k = 0; k < 20; ++k) set(obj, names_s, k, values[k]);
    return obj;
}
}  // namespace

void bind_dem_sampler(nb::module_& m) {
    m.def("dem_sampler_setup", &dem_sampler_setup, "mechanisms"_a, "mechanism_type"_a, "d"_a, "n_targets"_a,
          "int32_pack"_a, "cache"_a, "log_keep"_a, "chunk"_a, "constants"_a, "no_tables"_a, "no_loose"_a,
          "flat"_a.none());
    m.def("seed_stream_key", &seed_stream_key, "seed"_a);
#if defined(__SIZEOF_INT128__) && SIZE_MAX == UINT64_MAX
    m.def("xdem_coin_bits", &xdem_coin_bits, "prefix"_a.noconvert(), "blocks"_a.noconvert(), "ptr"_a.noconvert());
#endif
    nb::class_<DemSamplerCore>(m, "DemSamplerCore", "The state of a CompiledDemSampler packed by dem_sampler_core.")
        .def_ro("cost", &DemSamplerCore::cost)
        .def_prop_ro("key", &DemSamplerCore::key)
        .def("set_key", &DemSamplerCore::set_key, "start"_a, "gamma"_a)
        .def("arrays", &DemSamplerCore::arrays)
        .def("flat", &DemSamplerCore::flat)
        .def("draw", &DemSamplerCore::draw, "det"_a.noconvert(), "obs"_a.noconvert(), "states"_a.noconvert(),
             "n_chunks"_a, "bits_nd"_a, "isa"_a)
        .def("sample_small", &DemSamplerCore::sample_small, "shots"_a, "dtype"_a, "block"_a, "isa"_a)
        .def("chain", &DemSamplerCore::chain)
        .def("draw_block", &DemSamplerCore::draw_block, "b"_a, "det"_a, "obs"_a, "packed"_a, "isa"_a)
        .def("draw_first", &DemSamplerCore::draw_first, "b"_a, "shots"_a, "dtype"_a, "isa"_a)
        .def("chain_arrays", &DemSamplerCore::chain_arrays);
    m.def("dem_sampler_core", &dem_sampler_core, "mechanisms"_a, "mechanism_type"_a, "d"_a, "num_detectors"_a,
          "num_observables"_a, "int32_pack"_a, "cache"_a, "log_keep"_a, "chunk"_a, "constants"_a, "no_tables"_a,
          "no_loose"_a, "seed"_a.none(), "chain"_a = false);
    m.def("dem_sampler_direct", &dem_sampler_direct, "mechanisms"_a, "mechanism_type"_a, "d"_a, "num_detectors"_a,
          "num_observables"_a, "int32_pack"_a, "cache"_a, "log_keep"_a, "chunk"_a, "constants"_a, "no_tables"_a,
          "no_loose"_a, "prepare_walk"_a);
    m.def("dem_sampler_new", &dem_sampler_new, "ctx"_a, "mechanisms"_a, "d"_a, "num_detectors"_a, "num_observables"_a,
          "int32_pack"_a, "constants"_a, "seed"_a, "dtype"_a, "chain"_a = false);
    m.def("dem_sampler_plan", &dem_sampler_plan, "mechanisms"_a, "mechanism_type"_a, "d"_a, "n_targets"_a, "int32_pack"_a);
    m.def("block_states", &block_states, "base"_a, "gamma"_a, "count"_a);
    m.def("numpy_sum", [](nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> x) {
        return numpy_sum(std::vector<double>(x.data(), x.data() + x.shape(0)));
    }, "x"_a.noconvert());
}

}  // namespace sdim_native
