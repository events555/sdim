// The set-up of sdim.dem.CompiledDemSampler in one call: what _sampler_arrays builds from the
// mechanisms of a model without tables (DetectorErrorModel._flatten, _sample_plan and the arrays
// of the fired lists), and the block states of _block_states.  Integer work and comparisons of
// doubles only, except the cost, which repeats NumPy's pairwise sum operation for operation.
#include "compile.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// numpy.empty and the dtypes the arrays here take, looked up once (with the GIL held).
struct NumpyEmpty {
    PyObject* empty = nullptr;
    PyObject* f64 = nullptr;
    PyObject* i64 = nullptr;
    PyObject* i32 = nullptr;
    PyObject* u64 = nullptr;
    PyObject* boolean = nullptr;
    bool failed = false;
    bool ok() {
        if (empty != nullptr) return true;
        if (failed) return false;
        PyObject* numpy = PyImport_ImportModule("numpy");
        PyObject* dtype = numpy ? PyObject_GetAttrString(numpy, "dtype") : nullptr;
        PyObject* fn = numpy ? PyObject_GetAttrString(numpy, "empty") : nullptr;
        PyObject* got[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        const char* names[5] = {"float64", "int64", "int32", "uint64", "bool"};
        bool all = dtype != nullptr && fn != nullptr;
        for (int k = 0; all && k < 5; ++k) {
            got[k] = PyObject_CallFunction(dtype, "s", names[k]);
            all = got[k] != nullptr;
        }
        Py_XDECREF(numpy);
        Py_XDECREF(dtype);
        if (!all) {
            PyErr_Clear();
            Py_XDECREF(fn);
            for (PyObject* g : got) Py_XDECREF(g);
            failed = true;
            return false;
        }
        f64 = got[0], i64 = got[1], i32 = got[2], u64 = got[3], boolean = got[4];
        empty = fn;     // last: published once everything it needs is in place
        return true;
    }
    template <typename T>
    PyObject* dtype() const {
        if constexpr (std::is_same_v<T, double>) return f64;
        else if constexpr (std::is_same_v<T, int64_t>) return i64;
        else if constexpr (std::is_same_v<T, int32_t>) return i32;
        else if constexpr (std::is_same_v<T, uint64_t>) return u64;
        else return boolean;
    }
};

NumpyEmpty numpy_empty;

// A new C-contiguous NumPy array of shape (rows,) or (rows, cols) holding `bytes` bytes copied
// from `data`, made by numpy.empty (much cheaper than through a capsule and the buffer protocol);
// nullptr if numpy.empty is not at hand, the caller then makes it the other way.
template <typename T>
PyObject* empty_copy(size_t rows, size_t cols, const void* data, size_t bytes) {
    if (!numpy_empty.ok()) return nullptr;
    PyObject* dtype = numpy_empty.dtype<T>();
    PyObject* shape = cols == 0 ? PyLong_FromSize_t(rows) : Py_BuildValue("(nn)", static_cast<Py_ssize_t>(rows),
                                                                          static_cast<Py_ssize_t>(cols));
    if (shape == nullptr) throw nb::python_error();
    PyObject* args[2] = {shape, dtype};
    PyObject* array = PyObject_Vectorcall(numpy_empty.empty, args, 2, nullptr);
    Py_DECREF(shape);
    if (array == nullptr) throw nb::python_error();
    if (bytes != 0) {
        Py_buffer view;
        if (PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            Py_DECREF(array);
            throw nb::python_error();
        }
        if (static_cast<size_t>(view.len) != bytes) {
            PyBuffer_Release(&view);
            Py_DECREF(array);
            throw std::runtime_error("numpy.empty gave an array of another size");
        }
        std::memcpy(view.buf, data, bytes);
        PyBuffer_Release(&view);
    }
    return array;
}

template <typename T>
nb::object array_of(std::vector<T>&& values, size_t rows, size_t cols = 0) {
    PyObject* made = empty_copy<T>(rows, cols, values.data(), values.size() * sizeof(T));
    if (made != nullptr) return nb::steal(made);
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    if (cols == 0) return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data->data(), {rows}, owner).cast();
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data->data(), {rows, cols}, owner).cast();
}

nb::object bool_array(std::vector<uint8_t>&& values) {
    PyObject* made = empty_copy<bool>(values.size(), 0, values.data(), values.size());
    if (made != nullptr) return nb::steal(made);
    auto* data = new std::vector<uint8_t>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<uint8_t>*>(p); });
    return nb::ndarray<nb::numpy, bool, nb::ndim<1>>(reinterpret_cast<bool*>(data->data()), {data->size()}, owner)
        .cast();
}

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

// float(x.sum()) of a float64 array x of non-negative numbers, as NumPy reduces it: one pairwise sum.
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

template <typename T>
nb::object pack_array(const std::vector<int64_t>& order, const std::vector<int64_t>& block_off,
                      const std::vector<int64_t>& n_gens, const std::vector<int64_t>& gen_ptr,
                      const std::vector<int64_t>& sizes, const std::vector<int64_t>& ent_ptr,
                      const std::vector<int64_t>& tgt, const std::vector<int64_t>& val) {
    std::vector<T> pack(static_cast<size_t>(block_off.back()));
    size_t pos = 0;
    for (const int64_t m : order) {
        pack[pos++] = static_cast<T>(n_gens[m]);
        for (int64_t g = gen_ptr[m]; g < gen_ptr[m + 1]; ++g) {
            pack[pos++] = static_cast<T>(sizes[g]);
            for (int64_t e = ent_ptr[g]; e < ent_ptr[g + 1]; ++e) {
                pack[pos++] = static_cast<T>(tgt[e]);
                pack[pos++] = static_cast<T>(val[e]);
            }
        }
    }
    const size_t n = pack.size();
    return array_of<T>(std::move(pack), n);
}

// What sdim.dem._sampler_arrays builds for a model of dimension d (checked by the caller) with
// n_targets detectors and observables, before the bins' log(1 - pmax):
// (mech_prob, n_gens, has_entries, pack, info, always_off, bin_ptr, bin_pmax, cost, order, never),
// with cost the sum of _sample_plan before the bins are added and order the binned mechanisms then
// the always-on ones.  None for anything _sampler_arrays would raise on or take another path for (a
// list that is not a list of instances of mechanism_type, ErrorMechanism itself, whose
// probabilities are Python floats, whose generators are lists of dicts of Python ints in int64 and
// whose tables are None; a target out of range; a NaN probability), so that the caller runs its
// own steps and raises its errors in its order.
nb::object dem_sampler_plan(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_targets,
                            bool int32_pack) {
    PyObject* list = mechanisms.ptr();
    if (!PyList_CheckExact(list) || !PyType_Check(mechanism_type.ptr()) || d < 1 || !names.ok()) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(mechanism_type.ptr());
    const auto n_mech = static_cast<size_t>(PyList_GET_SIZE(list));
    // Every item is an instance of the dataclass itself, so reading its fields runs no Python code
    // and the list cannot change while it is read: one pass reads them all.
    for (size_t i = 0; i < n_mech; ++i)
        if (Py_TYPE(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i))) != type) return nb::none();
    std::vector<double> prob(n_mech);
    std::vector<int64_t> n_gens(n_mech), gen_ptr(n_mech + 1, 0), sizes, ent_ptr(1, 0), tgt, val;
    sizes.reserve(3 * n_mech);
    ent_ptr.reserve(3 * n_mech + 1);
    tgt.reserve(6 * n_mech);
    val.reserve(6 * n_mech);
    std::vector<uint8_t> has_entries(n_mech);
    const bool odd = d % 2 == 1;
    for (size_t i = 0; i < n_mech; ++i) {
        PyObject* mech = PyList_GET_ITEM(list, static_cast<Py_ssize_t>(i));
        PyObject* p = PyObject_GetAttr(mech, names.probability);
        if (p == nullptr || !PyFloat_CheckExact(p)) {
            Py_XDECREF(p);
            PyErr_Clear();
            return nb::none();
        }
        prob[i] = PyFloat_AS_DOUBLE(p);
        Py_DECREF(p);
        PyObject* table = PyObject_GetAttr(mech, names.table);
        if (table == nullptr) PyErr_Clear();
        Py_XDECREF(table);
        if (table != Py_None) return nb::none();
        PyObject* gens = PyObject_GetAttr(mech, names.generators);
        if (gens == nullptr || !PyList_CheckExact(gens)) {
            Py_XDECREF(gens);
            PyErr_Clear();
            return nb::none();
        }
        nb::object hold = nb::steal(gens);
        const auto k = static_cast<size_t>(PyList_GET_SIZE(gens));
        n_gens[i] = static_cast<int64_t>(k);
        for (size_t g = 0; g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen)) return nb::none();
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            int64_t size = 0;
            while (PyDict_Next(gen, &pos, &key, &value)) {
                int64_t t, v;
                if (!exact_int(key, t) || !exact_int(value, v) || t < 0 || t >= n_targets) return nb::none();
                v %= d;
                if (v < 0) v += d;
                if (odd) v = (v << 32) % d;
                tgt.push_back(t);
                val.push_back(v);
                ++size;
            }
            sizes.push_back(size);
            ent_ptr.push_back(ent_ptr.back() + size);
        }
        gen_ptr[i + 1] = gen_ptr[i] + static_cast<int64_t>(k);
        has_entries[i] = ent_ptr[gen_ptr[i + 1]] > ent_ptr[gen_ptr[i]];
    }
    for (size_t i = 0; i < n_mech; ++i)
        if (prob[i] != prob[i]) return nb::none();

    auto bits = [&](int64_t i) {
        int64_t b;
        std::memcpy(&b, &prob[static_cast<size_t>(i)], sizeof b);
        return b;
    };
    std::vector<int64_t> live, always, never;
    int64_t always_work = 0;
    std::vector<double> terms;
    for (size_t i = 0; i < n_mech; ++i) {
        const int64_t ents = ent_ptr[gen_ptr[i + 1]] - ent_ptr[gen_ptr[i]];
        if (ents <= 0) continue;
        const int64_t work = n_gens[i] + ents;
        if (prob[i] > 0.0 && prob[i] < 1.0) {
            live.push_back(static_cast<int64_t>(i));
            terms.push_back(prob[i] * static_cast<double>(work));
        } else if (prob[i] >= 1.0) {
            always.push_back(static_cast<int64_t>(i));
            always_work += work;
        } else {
            never.push_back(static_cast<int64_t>(i));
        }
    }
    const double cost = static_cast<double>(always_work) + numpy_sum(terms);
    // A stable sort of live by bin key. The key of a probability in (0, 1) is below 2**14.
    const size_t n_live = live.size();
    std::vector<int64_t> order(n_live);
    order.reserve(n_live + always.size());
    if (n_live < 512) {
        std::vector<std::pair<int64_t, int64_t>> keyed(n_live);
        for (size_t k = 0; k < n_live; ++k) keyed[k] = {bits(live[k]) >> 49, live[k]};
        // The indices, distinct and increasing in live, break the ties as a stable sort would.
        std::sort(keyed.begin(), keyed.end());
        for (size_t k = 0; k < n_live; ++k) order[k] = keyed[k].second;
    } else {
        std::vector<int64_t> start((1 << 14) + 1, 0);
        for (const int64_t i : live) ++start[static_cast<size_t>(bits(i) >> 49) + 1];
        for (size_t b = 1; b < start.size(); ++b) start[b] += start[b - 1];
        for (const int64_t i : live) order[static_cast<size_t>(start[static_cast<size_t>(bits(i) >> 49)]++)] = i;
    }
    order.insert(order.end(), always.begin(), always.end());
    std::vector<int64_t> block_off(order.size() + 1, 0);
    for (size_t k = 0; k < order.size(); ++k) {
        const int64_t m = order[k];
        block_off[k + 1] = block_off[k] + 1 + n_gens[m] + 2 * (ent_ptr[gen_ptr[m + 1]] - ent_ptr[gen_ptr[m]]);
    }
    std::vector<int64_t> info(2 * n_live), bin_ptr;
    std::vector<double> bin_pmax;
    for (size_t k = 0; k < n_live; ++k) {
        info[2 * k] = block_off[k];
        info[2 * k + 1] = bits(order[k]);
        const double pk = prob[static_cast<size_t>(order[k])];
        if (k == 0 || (bits(order[k]) >> 49) != (bits(order[k - 1]) >> 49)) {
            bin_ptr.push_back(static_cast<int64_t>(k));
            bin_pmax.push_back(pk);
        } else if (pk > bin_pmax.back()) {
            bin_pmax.back() = pk;
        }
    }
    bin_ptr.push_back(static_cast<int64_t>(n_live));
    std::vector<int64_t> always_off(block_off.begin() + static_cast<std::ptrdiff_t>(n_live), block_off.end() - 1);
    nb::object pack = int32_pack ? pack_array<int32_t>(order, block_off, n_gens, gen_ptr, sizes, ent_ptr, tgt, val)
                                 : pack_array<int64_t>(order, block_off, n_gens, gen_ptr, sizes, ent_ptr, tgt, val);
    const size_t n_always = always_off.size(), n_bins = bin_ptr.size(),
                 n_order = order.size(), n_never = never.size();
    return nb::make_tuple(array_of<double>(std::move(prob), n_mech), array_of<int64_t>(std::move(n_gens), n_mech),
                          bool_array(std::move(has_entries)), pack,
                          array_of<int64_t>(std::move(info), n_live, 2),
                          array_of<int64_t>(std::move(always_off), n_always),
                          array_of<int64_t>(std::move(bin_ptr), n_bins),
                          array_of<double>(std::move(bin_pmax), n_bins - 1), cost,
                          array_of<int64_t>(std::move(order), n_order), array_of<int64_t>(std::move(never), n_never));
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

// The 12 items of dem_sampler_plan with the bins' log(1 - pmax) of sdim.dem._cached_log_keep (a lookup in its dict
// `cache`, and on a miss log_keep(p) stored there, the dict cleared first when it holds 4096 or
// more) inserted after bin_pmax, and its cost with the bins added (cost + n_bins / chunk).
// None as dem_sampler_plan is.
nb::object dem_sampler_setup(nb::handle mechanisms, nb::handle mechanism_type, int64_t d, int64_t n_targets,
                             bool int32_pack, nb::handle cache, nb::handle log_keep, int64_t chunk) {
    if (!PyDict_CheckExact(cache.ptr()) || chunk < 1) return nb::none();
    nb::object plan = dem_sampler_plan(mechanisms, mechanism_type, d, n_targets, int32_pack);
    if (plan.is_none()) return plan;
    PyObject* items = plan.ptr();
    PyObject* pmax_obj = PyTuple_GET_ITEM(items, 7);
    auto pmax = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(nb::handle(pmax_obj));
    const size_t n_bins = pmax.shape(0);
    std::vector<double> keep(n_bins);
    for (size_t b = 0; b < n_bins; ++b) {
        nb::object key = nb::steal(PyFloat_FromDouble(pmax.data()[b]));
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
        keep[b] = v;
    }
    const double cost = PyFloat_AS_DOUBLE(PyTuple_GET_ITEM(items, 8)) +
                        static_cast<double>(n_bins) / static_cast<double>(chunk);
    nb::object out = nb::steal(PyTuple_New(12));
    if (!out.is_valid()) throw nb::python_error();
    for (Py_ssize_t k = 0, j = 0; k < 12; ++k) {
        PyObject* item;
        if (k == 8) {
            item = array_of<double>(std::move(keep), n_bins).release().ptr();
        } else if (k == 9) {
            item = PyFloat_FromDouble(cost);
            if (item == nullptr) throw nb::python_error();
            ++j;
        } else {
            item = PyTuple_GET_ITEM(items, j++);
            Py_INCREF(item);
        }
        PyTuple_SET_ITEM(out.ptr(), k, item);
    }
    return out;
}

// The (seed, gamma) of sdim.dem._stream_key for np.random.SeedSequence(seed) with an int seed in
// [0, 2**64): its pool as numpy's SeedSequence mixes it (mix_entropy with the default pool of four
// words and no spawn key), the entropy being the seed's 32-bit words, low first ([0] for 0).
nb::object seed_stream_key(nb::handle seed) {
    PyObject* value = seed.ptr();
    if (!PyLong_CheckExact(value)) return nb::none();
    const unsigned long long x = PyLong_AsUnsignedLongLong(value);
    if (x == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        return nb::none();
    }
    uint32_t entropy[2] = {static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32)};
    const size_t n = entropy[1] != 0 ? 2 : 1;
    uint32_t hash_const = 0x43b0d7e5u;
    auto hashmix = [&](uint32_t v) {
        v ^= hash_const;
        hash_const *= 0x931e8875u;
        v *= hash_const;
        v ^= v >> 16;
        return v;
    };
    auto mix = [](uint32_t a, uint32_t b) {
        uint32_t r = 0xca01f9ddu * a - 0x4973f715u * b;
        r ^= r >> 16;
        return r;
    };
    uint32_t pool[4];
    for (size_t i = 0; i < 4; ++i) pool[i] = hashmix(i < n ? entropy[i] : 0u);
    for (size_t src = 0; src < 4; ++src)
        for (size_t dst = 0; dst < 4; ++dst)
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src]));
    const uint64_t start = static_cast<uint64_t>(pool[0]) | static_cast<uint64_t>(pool[1]) << 32;
    uint64_t gamma = static_cast<uint64_t>(pool[2]) | static_cast<uint64_t>(pool[3]) << 32 | 1u;
    int changes = 0;
    for (uint64_t w = gamma ^ (gamma >> 1); w != 0; w &= w - 1) ++changes;
    if (changes < 24) gamma ^= 0xAAAAAAAAAAAAAAAAull;
    return nb::make_tuple(nb::int_(start), nb::int_(gamma));
}

}  // namespace

void bind_dem_sampler(nb::module_& m) {
    m.def("dem_sampler_setup", &dem_sampler_setup, "mechanisms"_a, "mechanism_type"_a, "d"_a, "n_targets"_a,
          "int32_pack"_a, "cache"_a, "log_keep"_a, "chunk"_a);
    m.def("seed_stream_key", &seed_stream_key, "seed"_a);
    m.def("dem_sampler_plan", &dem_sampler_plan, "mechanisms"_a, "mechanism_type"_a, "d"_a, "n_targets"_a, "int32_pack"_a);
    m.def("block_states", &block_states, "base"_a, "gamma"_a, "count"_a);
    m.def("numpy_sum", [](nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> x) {
        return numpy_sum(std::vector<double>(x.data(), x.data() + x.shape(0)));
    }, "x"_a.noconvert());
}

}  // namespace sdim_native
