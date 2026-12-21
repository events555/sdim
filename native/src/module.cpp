// The Python module sdim._native.
//
// sdim imports it lazily, through sdim._backend, and never at `import sdim`.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "axpy_mod.hpp"
#include "numpy_out.hpp"
#include "compile.hpp"
#include "cpu.hpp"
#include "dem_walk.hpp"
#include "frame_events.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Int64Vector = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolVector = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// glibc before 2.39 (bug 19924) has __tls_get_addr take a slow path, on every thread-local
// access of every module (libpython's included), while the thread's DTV generation is behind the
// newest loaded module that has thread-local storage, and it catches up only when the thread
// accesses the thread-local storage of that module.  This module is usually the newest, being
// loaded on the first circuit operation, so one access at load keeps the importing thread on the
// fast path; without it the interpreter ran ~20% slower afterwards.  Nothing reads the value.
// sdim/_tls.py does the same for NumPy's extension.
thread_local volatile int tls_generation_touch = 0;

template <typename T>
void bind_dense_rows(nb::module_& m) {
    using Values = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Rows = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    m.def("scatter_rows", [](ConstInt64Vector offsets, ConstInt64Vector cols, Values values, Rows out) {
        const auto n = out.shape(0), width = out.shape(1), entries = cols.shape(0);
        if (offsets.shape(0) != n + 1 || entries != values.shape(0))
            throw nb::value_error("inconsistent sparse row shapes");
        if (reinterpret_cast<std::uintptr_t>(offsets.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(cols.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(values.data()) % alignof(T) ||
            reinterpret_cast<std::uintptr_t>(out.data()) % alignof(T))
            throw nb::value_error("scatter_rows needs aligned arrays");
        if (offsets.data()[0] != 0 || static_cast<uint64_t>(offsets.data()[n]) != entries)
            throw nb::value_error("sparse offsets must cover every entry");
        nb::gil_scoped_release release;
        std::size_t pos = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const auto end = static_cast<uint64_t>(offsets.data()[r + 1]);
            if (end < pos || end > entries)
                throw nb::value_error("sparse offsets must be nondecreasing and within the entry array");
            for (; pos < end; ++pos) {
                auto c = cols.data()[pos];
                if (c < 0) c += static_cast<int64_t>(width);
                if (static_cast<uint64_t>(c) >= width)
                    throw nb::index_error("detector index out of bounds");
                out.data()[r * width + static_cast<std::size_t>(c)] = values.data()[pos];
            }
        }
    }, "offsets"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert(), "out"_a.noconvert());
}

sdim_native::Isa resolve_isa(const std::string& name) {
    if (name == "auto") {
        return sdim_native::best_isa();
    }
    sdim_native::Isa isa;
    if (!sdim_native::isa_from_name(name, isa)) {
        throw nb::value_error(("unknown isa '" + name + "': use 'auto', 'scalar', 'sse2', 'avx2', 'avx512' or 'neon'").c_str());
    }
    if (!sdim_native::isa_supported(isa)) {
        throw nb::value_error(("isa '" + name + "' is not supported by this CPU or this build of sdim._native").c_str());
    }
    return isa;
}

// See instruction_fields below.
bool read_instruction_fields(nb::handle operations, int64_t* gid, int64_t* qudit, int64_t* target,
                             bool* qudit_none, bool* target_none, std::size_t count) {
    PyObject* ops = operations.ptr();
    if (!PyList_CheckExact(ops) || static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) return false;
    PyObject* names[3] = {PyUnicode_InternFromString("gate_id"), PyUnicode_InternFromString("qudit_index"),
                          PyUnicode_InternFromString("target_index")};
    bool ok = names[0] && names[1] && names[2];
    for (std::size_t i = 0; ok && i < count; ++i) {
        // Reading an attribute can run Python code, which could change the list.
        if (static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) {
            ok = false;
            break;
        }
        PyObject* item = PyList_GET_ITEM(ops, static_cast<Py_ssize_t>(i));
        Py_INCREF(item);
        for (int f = 0; ok && f < 3; ++f) {
            PyObject* value = PyObject_GetAttr(item, names[f]);
            if (value == nullptr) {
                ok = false;
                break;
            }
            int64_t v = 0;
            if (f == 0) {
                ok = sdim_native::instruction_int64(value, gid[i]);
            } else if (value == Py_None) {
                (f == 1 ? qudit_none : target_none)[i] = true;
                (f == 1 ? qudit : target)[i] = 0;
            } else {
                ok = sdim_native::instruction_int64(value, v);
                (f == 1 ? qudit_none : target_none)[i] = false;
                (f == 1 ? qudit : target)[i] = v;
            }
            Py_DECREF(value);
        }
        Py_DECREF(item);
    }
    for (PyObject* name : names) Py_XDECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    return ok;
}

// See fill_sample_pack below. False, with pack partly written, when an index is out of range.
template <typename T>
bool fill_sample_pack(ConstInt64Vector order, ConstInt64Vector n_gens, ConstInt64Vector sizes, ConstInt64Vector ent_tgt,
                      ConstInt64Vector ent_val, ConstInt64Vector gen_ptr, ConstInt64Vector ent_ptr,
                      ConstInt64Vector block_off, std::optional<ConstInt64Vector> mech_table,
                      nb::ndarray<T, nb::ndim<1>, nb::c_contig, nb::device::cpu> pack) {
    const std::size_t n_order = order.shape(0), n_mech = n_gens.shape(0), n_gen = sizes.shape(0),
                      n_ent = ent_tgt.shape(0), n_pack = pack.shape(0);
    if (block_off.shape(0) != n_order + 1 || gen_ptr.shape(0) != n_mech + 1 || ent_ptr.shape(0) != n_gen + 1 ||
        ent_val.shape(0) != n_ent || (mech_table && mech_table->shape(0) != n_mech))
        return false;
    const int64_t* table = mech_table ? mech_table->data() : nullptr;
    T* out = pack.data();
    nb::gil_scoped_release release;
    for (std::size_t k = 0; k < n_order; ++k) {
        const int64_t m = order.data()[k];
        const int64_t off = block_off.data()[k];
        if (m < 0 || static_cast<uint64_t>(m) >= n_mech || off < 0) return false;
        const int64_t g0 = gen_ptr.data()[m], g1 = gen_ptr.data()[m + 1];
        if (g0 < 0 || g1 < g0 || static_cast<uint64_t>(g1) > n_gen || g1 - g0 != n_gens.data()[m]) return false;
        uint64_t pos = static_cast<uint64_t>(off);
        if (pos >= n_pack) return false;
        const int64_t t = table ? table[m] : -1;
        out[pos++] = static_cast<T>(t >= 0 ? -1 - t : n_gens.data()[m]);
        for (int64_t g = g0; g < g1; ++g) {
            const int64_t e0 = ent_ptr.data()[g], e1 = ent_ptr.data()[g + 1];
            if (e0 < 0 || e1 < e0 || static_cast<uint64_t>(e1) > n_ent || e1 - e0 != sizes.data()[g]) return false;
            if (pos + 1 + 2 * static_cast<uint64_t>(e1 - e0) > n_pack) return false;
            out[pos++] = static_cast<T>(e1 - e0);
            for (int64_t e = e0; e < e1; ++e) {
                out[pos++] = static_cast<T>(ent_tgt.data()[e]);
                out[pos++] = static_cast<T>(ent_val.data()[e]);
            }
        }
        if (pos != static_cast<uint64_t>(block_off.data()[k + 1])) return false;
    }
    return true;
}

// See line_groups below. -1 when cptr does not describe lines within the entries.
int64_t line_groups(ConstInt64Vector cptr, ConstInt64Vector ctgt, ConstInt64Vector cval, Int64Vector out) {
    const std::size_t n_ptr = cptr.shape(0);
    if (n_ptr == 0 || out.shape(0) + 1 != n_ptr || ctgt.shape(0) != cval.shape(0)) return -1;
    const std::size_t n = n_ptr - 1;
    const int64_t* ptr = cptr.data();
    const int64_t* tgt = ctgt.data();
    const int64_t* val = cval.data();
    int64_t* group = out.data();
    const auto entries = static_cast<int64_t>(ctgt.shape(0));
    for (std::size_t i = 0; i < n; ++i)
        if (ptr[i] < 0 || ptr[i] > ptr[i + 1] || ptr[i + 1] > entries) return -1;
    nb::gil_scoped_release release;
    std::size_t size = 16;
    while (size < 2 * n) size <<= 1;
    // Each slot holds -1 or the first line of a group; its group is group[that line].
    std::vector<int64_t> slot(size, -1);
    int64_t n_groups = 0;
    // Without the GIL other threads may change the arrays, and out may share memory with them:
    // every offset is checked again where it is read.
    for (std::size_t i = 0; i < n; ++i) {
        const int64_t a = ptr[i], b = ptr[i + 1];
        if (a < 0 || a > b || b > entries) return -1;
        uint64_t h = static_cast<uint64_t>(b - a) * 0xD6E8FEB86659FD93ULL;
        for (int64_t e = a; e < b; ++e) {
            uint64_t x = static_cast<uint64_t>(tgt[e]) * 0x9E3779B97F4A7C15ULL;
            x ^= static_cast<uint64_t>(val[e]) * 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 31;
            x *= 0x94D049BB133111EBULL;
            x ^= x >> 29;
            h = (h ^ x) * 0x100000001B3ULL + static_cast<uint64_t>(e - a);
        }
        std::size_t s = static_cast<std::size_t>(h ^ (h >> 32)) & (size - 1);
        for (;;) {
            const int64_t j = slot[s];
            if (j < 0) {
                slot[s] = static_cast<int64_t>(i);
                group[i] = n_groups++;
                break;
            }
            const int64_t c = ptr[j], d = ptr[j + 1];
            if (c < 0 || c > d || d > entries) return -1;
            const int64_t len = d - c;
            bool same = len == b - a;
            for (int64_t e = 0; same && e < len; ++e)
                same = tgt[c + e] == tgt[a + e] && val[c + e] == val[a + e];
            if (same) {
                group[i] = group[j];
                break;
            }
            s = (s + 1) & (size - 1);
        }
    }
    return n_groups;
}

// See make_instructions below. Returns None (with no error set) when the arguments are not of the
// expected kinds; raises (a Python error) only when allocating an instance fails.
nb::object make_instructions(nb::handle cls, nb::handle gate_data, nb::handle gate_name, nb::handle controls,
                             nb::handle targets, nb::handle gate_id, nb::handle name, nb::handle params) {
    if (!PyType_Check(cls.ptr())) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    const bool has_targets = targets.ptr() != Py_None;
    if ((!PyList_CheckExact(controls.ptr()) && !PyTuple_CheckExact(controls.ptr()))
        || (has_targets && !PyList_CheckExact(targets.ptr()) && !PyTuple_CheckExact(targets.ptr())))
        return nb::none();
    // Tuples of the qudits as given: cls.__setattr__ (Python code) runs below and may change the
    // lists, whose items must stay alive and in range meanwhile.
    nb::object c_items =
        PyList_CheckExact(controls.ptr()) ? sdim_native::list_items(controls) : nb::borrow(controls);
    if (c_items.is_none()) return nb::none();
    nb::object t_items = !has_targets                       ? nb::none()
                         : PyList_CheckExact(targets.ptr()) ? sdim_native::list_items(targets)
                                                            : nb::borrow(targets);
    if (has_targets && t_items.is_none()) return nb::none();
    PyObject* c = c_items.ptr();
    PyObject* t = t_items.ptr();
    const Py_ssize_t count = PyTuple_GET_SIZE(c);
    if (has_targets && PyTuple_GET_SIZE(t) != count) return nb::none();
    if (type->tp_new == nullptr) return nb::none();
    static PyObject* names[7] = {nullptr};
    if (names[0] == nullptr) {
        const char* raw[7] = {"gate_data", "gate_name", "qudit_index", "target_index", "gate_id", "name", "params"};
        for (int f = 0; f < 7; ++f) {
            names[f] = PyUnicode_InternFromString(raw[f]);
            if (names[f] == nullptr) throw nb::python_error();
        }
    }
    nb::object empty = nb::steal(PyTuple_New(0));
    if (!empty.is_valid()) throw nb::python_error();
    nb::object out = nb::steal(PyList_New(count));
    if (!out.is_valid()) throw nb::python_error();
    // Each instance is filled as soon as it is made, field by field in __init__'s order, so every
    // one of them keeps the class's shared keys (see sdim.circuit._make_instructions).
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* obj = type->tp_new(type, empty.ptr(), nullptr);
        if (obj == nullptr) throw nb::python_error();
        PyList_SET_ITEM(out.ptr(), i, obj);
        PyObject* values[7] = {gate_data.ptr(), gate_name.ptr(), PyTuple_GET_ITEM(c, i),
                               has_targets ? PyTuple_GET_ITEM(t, i) : Py_None, gate_id.ptr(), name.ptr(),
                               params.ptr()};
        for (int f = 0; f < 7; ++f) {
            if (PyObject_SetAttr(obj, names[f], values[f]) < 0) throw nb::python_error();
        }
    }
    return out;
}

// See flat_generators below. Returns None for anything but lists of plain dicts of Python ints in int64.
nb::object flat_generators(nb::handle mechanisms) {
    PyObject* mechs = mechanisms.ptr();
    if (!PyList_CheckExact(mechs)) return nb::none();
    PyObject* name = PyUnicode_InternFromString("generators");
    if (name == nullptr) {
        PyErr_Clear();
        return nb::none();
    }
    // The generator lists, held so that the second pass reads the same objects.
    std::vector<nb::object> lists;
    const auto n_mechs = static_cast<std::size_t>(PyList_GET_SIZE(mechs));
    lists.reserve(n_mechs);
    std::size_t n_gens = 0, n_entries = 0;
    bool ok = true;
    for (std::size_t i = 0; ok && i < static_cast<std::size_t>(PyList_GET_SIZE(mechs)); ++i) {
        PyObject* mech = PyList_GET_ITEM(mechs, static_cast<Py_ssize_t>(i));
        Py_INCREF(mech);
        PyObject* gens = PyObject_GetAttr(mech, name);
        Py_DECREF(mech);
        if (gens == nullptr || !PyList_CheckExact(gens)) {
            Py_XDECREF(gens);
            ok = false;
            break;
        }
        lists.push_back(nb::steal(gens));
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        for (std::size_t g = 0; g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen)) {
                ok = false;
                break;
            }
            n_entries += static_cast<std::size_t>(PyDict_GET_SIZE(gen));
        }
        n_gens += k;
    }
    Py_DECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    if (!ok || lists.size() != n_mechs || static_cast<std::size_t>(PyList_GET_SIZE(mechs)) != n_mechs)
        return nb::none();
    // Only list and dict reads below, which run no Python code. A generators property of a later
    // mechanism could still have changed an earlier list or dict, so every write is bounds-checked.
    // Owned here until the capsules below own them, so that a failed allocation frees those before it.
    std::unique_ptr<int64_t[]> counts(new int64_t[n_mechs + 1]), sizes(new int64_t[n_gens + 1]),
        tgt(new int64_t[n_entries + 1]), val(new int64_t[n_entries + 1]);
    std::size_t gi = 0, ei = 0;
    for (std::size_t i = 0; ok && i < n_mechs; ++i) {
        PyObject* gens = lists[i].ptr();
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        counts[i] = static_cast<int64_t>(k);
        for (std::size_t g = 0; ok && g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen) || gi >= n_gens ||
                static_cast<std::size_t>(PyDict_GET_SIZE(gen)) > n_entries - ei) {
                ok = false;
                break;
            }
            const auto size = static_cast<std::size_t>(PyDict_GET_SIZE(gen));
            sizes[gi++] = static_cast<int64_t>(size);
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(gen, &pos, &key, &value)) {
                if (ei >= n_entries || !sdim_native::instruction_int64(key, tgt[ei]) ||
                    !sdim_native::instruction_int64(value, val[ei])) {
                    ok = false;
                    break;
                }
                ++ei;
            }
        }
    }
    auto release = [](void* p) noexcept { delete[] static_cast<int64_t*>(p); };
    if (!ok || gi != n_gens || ei != n_entries) return nb::none();
    nb::capsule own_counts(counts.get(), release);
    int64_t* counts_data = counts.release();
    nb::capsule own_sizes(sizes.get(), release);
    int64_t* sizes_data = sizes.release();
    nb::capsule own_tgt(tgt.get(), release);
    int64_t* tgt_data = tgt.release();
    nb::capsule own_val(val.get(), release);
    int64_t* val_data = val.release();
    return nb::make_tuple(sdim_native::numpy_wrap<int64_t>(counts_data, n_mechs, 0, own_counts),
                          sdim_native::numpy_wrap<int64_t>(sizes_data, n_gens, 0, own_sizes),
                          sdim_native::numpy_wrap<int64_t>(tgt_data, n_entries, 0, own_tgt),
                          sdim_native::numpy_wrap<int64_t>(val_data, n_entries, 0, own_val));
}

// A narrow plain line needs no sorted column list when sampling packed bytes.
nb::object plain_xdem_masks(nb::list targets, int width) {
    if (width < 0 || width > 64 || !PyList_CheckExact(targets.ptr())) return nb::none();
    const auto n = PyList_GET_SIZE(targets.ptr());
    std::vector<uint64_t> masks(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PyList_GET_SIZE(targets.ptr()) != n) return nb::none();
        nb::object row = nb::borrow(PyList_GET_ITEM(targets.ptr(), i));
        if (!PyFrozenSet_CheckExact(row.ptr())) return nb::none();
        nb::object it = nb::steal(PyObject_GetIter(row.ptr()));
        if (!it.is_valid()) throw nb::python_error();
        uint64_t mask = 0;
        while (PyObject* item = PyIter_Next(it.ptr())) {
            int64_t col;
            const bool ok = sdim_native::instruction_int64(item, col);
            Py_DECREF(item);
            if (!ok || col < 0 || col >= width) return nb::none();
            mask |= uint64_t{1} << col;
        }
        if (PyErr_Occurred()) throw nb::python_error();
        masks[static_cast<size_t>(i)] = mask;
    }
    return sdim_native::numpy_array(std::move(masks));
}

using PackedRows = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using LineMasks = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ByteCounts = nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void check_count_buffers(const int64_t* wide, size_t size, const ByteCounts& packed) {
    const auto a = reinterpret_cast<uintptr_t>(wide), b = reinterpret_cast<uintptr_t>(packed.data());
    if (a % alignof(int64_t)) throw nb::value_error("unaligned XDEM counts");
    if (packed.shape(0) && (a <= b ? b - a < size * sizeof(int64_t) : a - b < packed.shape(0)))
        throw nb::value_error("XDEM count arrays overlap");
}

bool xdem_pack_counts(ConstInt64Vector counts, ByteCounts packed) {
    const size_t n = counts.shape(0);
    if (packed.shape(0) != n) throw nb::value_error("inconsistent XDEM count arrays");
    check_count_buffers(counts.data(), n, packed);
    const auto* src = counts.data();
    auto* dst = packed.data();
    uint64_t bits = 0;
    for (size_t i = 0; i < n; ++i) {
        bits |= static_cast<uint64_t>(src[i]);
        dst[i] = static_cast<uint8_t>(src[i]);
    }
    return bits <= UINT8_MAX;
}

void xdem_offsets(ByteCounts packed, Int64Vector offsets) {
    const size_t n = packed.shape(0);
    if (offsets.shape(0) != n + 1) throw nb::value_error("inconsistent XDEM offset arrays");
    check_count_buffers(offsets.data(), n + 1, packed);
    const auto* src = packed.data();
    auto* dst = offsets.data();
    uint64_t end = 0;
    dst[0] = 0;
    for (size_t i = 0; i < n; ++i) {
        end += src[i];
        dst[i + 1] = static_cast<int64_t>(end);
    }
}

struct XdemRanges {
    ConstInt64Vector hits, offsets;
    size_t shots;

    template <size_t minimum = 1, typename Visit>
    void each(Visit visit) const {
        if (reinterpret_cast<uintptr_t>(hits.data()) % alignof(int64_t) ||
            reinterpret_cast<uintptr_t>(offsets.data()) % alignof(int64_t))
            throw nb::value_error("unaligned XDEM ranges");
        if (!offsets.shape(0) || offsets.data()[0] != 0)
            throw nb::value_error("XDEM offsets must start at zero");
        size_t start = 0;
        for (size_t i = 0; i + 1 < offsets.shape(0); ++i) {
            const auto end = static_cast<uint64_t>(offsets.data()[i + 1]);
            if (end < start || end > hits.shape(0)) throw nb::value_error("invalid XDEM range");
            if (end - start >= minimum) visit(i, start, end);
            start = end;
        }
        if (start != hits.shape(0)) throw nb::value_error("XDEM ranges must cover all firings");
    }

    size_t shot(size_t j) const {
        const auto s = static_cast<uint64_t>(hits.data()[j]);
        if (s >= shots) throw nb::index_error("XDEM shot out of bounds");
        return s;
    }
};

template <typename Stamp, bool short_rows = false>
std::vector<int64_t> repeated_lines(const XdemRanges& ranges) {
    std::vector<Stamp> last(ranges.shots);
    std::vector<int64_t> bad;
    auto check = [&](size_t line, size_t start, size_t end) {
        if constexpr (short_rows) {
            const size_t count = end - start;
            if (count <= 4 && ranges.hits.shape(0) - start >= 4) {
                // Mask lookahead lanes by row length. On invalid IDs replay the
                // original loop, which stops at the first duplicate.
                const auto* p = ranges.hits.data() + start;
                const uint64_t a = p[0], b = p[1], c = p[2], d = p[3];
                if ((a < ranges.shots) & (b < ranges.shots) & (c < ranges.shots) & (d < ranges.shots)) {
                    if (((count >= 2) & (a == b)) |
                        ((count >= 3) & ((a == c) | (b == c))) |
                        ((count == 4) & ((a == d) | (b == d) | (c == d))))
                        bad.push_back(static_cast<int64_t>(line));
                    return;
                }
            }
        }
        const auto stamp = static_cast<Stamp>(line + 1);
        for (size_t j = start; j < end; ++j) {
            auto& seen = last[ranges.shot(j)];
            if (seen == stamp) {
                bad.push_back(static_cast<int64_t>(line));
                break;
            }
            seen = stamp;
        }
    };
    // A single hit cannot collide. Check sparse shot IDs consecutively,
    // falling back to the original walk for diagnostic ordering.
    const size_t n = ranges.hits.shape(0);
    if (n && n <= ranges.offsets.shape(0) / 4 &&
        !(reinterpret_cast<uintptr_t>(ranges.hits.data()) % alignof(int64_t))) {
        size_t i = 0;
        while (i < n && static_cast<uint64_t>(ranges.hits.data()[i]) < ranges.shots) ++i;
        if (i == n) {
            ranges.each<2>(check);
            return bad;
        }
    }
    ranges.each(check);
    return bad;
}

template <bool short_rows>
nb::object xdem_repeats(ConstInt64Vector hits, ConstInt64Vector offsets, size_t shots) {
    const XdemRanges ranges{hits, offsets, shots};
    std::vector<int64_t> bad;
    {
        nb::gil_scoped_release release;
        if (offsets.shape(0) <= 65536)
            bad = repeated_lines<uint16_t>(ranges);
        else if (offsets.shape(0) - 1 <= UINT32_MAX)
            bad = repeated_lines<uint32_t, short_rows>(ranges);
        else
            bad = repeated_lines<uint64_t>(ranges);
    }
    return sdim_native::numpy_array(std::move(bad));
}

void xor_xdem_masks(PackedRows det, PackedRows obs, int nd, ConstInt64Vector hits, ConstInt64Vector offsets,
                    LineMasks masks) {
    const size_t d = det.shape(1), o = obs.shape(1);
    if (nd < 0 || nd > 64 || d != static_cast<size_t>((nd + 7) / 8) || o > 8 ||
        det.shape(0) != obs.shape(0) || offsets.shape(0) != masks.shape(0) + 1 ||
        reinterpret_cast<uintptr_t>(masks.data()) % alignof(uint64_t))
        throw nb::value_error("inconsistent XDEM mask arrays");
    const XdemRanges ranges{hits, offsets, det.shape(0)};
    const uint64_t low = nd == 64 ? UINT64_MAX : (uint64_t{1} << nd) - 1;
    nb::gil_scoped_release release;
    ranges.each([&](size_t line, size_t start, size_t end) {
        uint64_t bits = masks.data()[line] & low;
        const uint64_t logical = nd == 64 ? 0 : masks.data()[line] >> nd;
        if (d == 3) {
            // A three-byte row has no aligned word view. Visit the shot just once.
            for (size_t j = start; j < end; ++j) {
                auto* row = det.data() + 3 * ranges.shot(j);
                row[0] ^= static_cast<uint8_t>(bits);
                row[1] ^= static_cast<uint8_t>(bits >> 8);
                row[2] ^= static_cast<uint8_t>(bits >> 16);
            }
        } else {
            for (size_t i = 0; i < d; ++i, bits >>= 8)
                if (const auto byte = static_cast<uint8_t>(bits))
                    for (size_t j = start; j < end; ++j) det.data()[d * ranges.shot(j) + i] ^= byte;
        }
        for (size_t i = 0; i < o; ++i)
            if (const auto byte = static_cast<uint8_t>(logical >> (8 * i)))
                for (size_t j = start; j < end; ++j) obs.data()[o * ranges.shot(j) + i] ^= byte;
    });
}

void xor_xdem_ranges(PackedRows det, PackedRows obs, size_t nd, ConstInt64Vector hits, ConstInt64Vector offsets,
                     ConstInt64Vector ptr, ConstInt64Vector idx) {
    const size_t d = det.shape(1), o = obs.shape(1);
    if (d != nd / 8 + (nd % 8 != 0) || det.shape(0) != obs.shape(0) || ptr.shape(0) != offsets.shape(0) ||
        !ptr.shape(0) || reinterpret_cast<uintptr_t>(ptr.data()) % alignof(int64_t) ||
        reinterpret_cast<uintptr_t>(idx.data()) % alignof(int64_t) || ptr.data()[0] != 0 ||
        static_cast<uint64_t>(ptr.data()[ptr.shape(0) - 1]) != idx.shape(0))
        throw nb::value_error("inconsistent XDEM target arrays");
    const XdemRanges ranges{hits, offsets, det.shape(0)};
    nb::gil_scoped_release release;
    ranges.each([&](size_t line, size_t start, size_t end) {
        const auto lo = static_cast<uint64_t>(ptr.data()[line]);
        const auto hi = static_cast<uint64_t>(ptr.data()[line + 1]);
        if (lo > hi || hi > idx.shape(0)) throw nb::value_error("invalid XDEM target range");
        // Most detector pairs share a shot row. Load the hit and compute the row address only once.
        if (hi - lo == 2) {
            const auto x = static_cast<uint64_t>(idx.data()[lo]);
            const auto y = static_cast<uint64_t>(idx.data()[lo + 1]);
            if (x < nd && y < nd) {
                for (size_t j = start; j < end; ++j) {
                    auto* row = det.data() + d * ranges.shot(j);
                    row[x >> 3] ^= static_cast<uint8_t>(1u << (x & 7));
                    row[y >> 3] ^= static_cast<uint8_t>(1u << (y & 7));
                }
                return;
            }
        }
        for (size_t k = lo; k < hi; ++k) {
            const auto t = static_cast<uint64_t>(idx.data()[k]);
            const auto bit = t < nd ? t : t - nd;
            const size_t stride = t < nd ? d : o;
            if ((bit >> 3) >= stride) throw nb::index_error("XDEM target out of bounds");
            auto* rows = t < nd ? det.data() : obs.data();
            const auto mask = static_cast<uint8_t>(1u << (bit & 7));
            for (size_t j = start; j < end; ++j) rows[stride * ranges.shot(j) + (bit >> 3)] ^= mask;
        }
    });
}

}  // namespace

NB_MODULE(_native, m) {
    tls_generation_touch = 1;
    m.doc() = "The optional C++ kernels of sdim. Use them through sdim._backend.";
    m.def("plain_xdem_masks", &plain_xdem_masks, "targets"_a.noconvert(), "width"_a);
    m.def("xdem_pack_counts", &xdem_pack_counts, "counts"_a.noconvert(), "packed"_a.noconvert());
    m.def("xdem_offsets", &xdem_offsets, "packed"_a.noconvert(), "offsets"_a.noconvert());
    m.def("xdem_repeats", &xdem_repeats<false>, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.def("xdem_short_repeats", &xdem_repeats<true>, "hits"_a.noconvert(), "offsets"_a.noconvert(), "shots"_a);
    m.def("xor_xdem_masks", &xor_xdem_masks, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "masks"_a.noconvert());
    m.def("xor_xdem_ranges", &xor_xdem_ranges, "det"_a.noconvert(), "obs"_a.noconvert(), "nd"_a,
          "hits"_a.noconvert(), "offsets"_a.noconvert(), "ptr"_a.noconvert(), "idx"_a.noconvert());
    sdim_native::bind_tableau_run(m);
    sdim_native::bind_compile(m);
    sdim_native::bind_dem_build(m);
    sdim_native::bind_dem_core(m);
    sdim_native::bind_frame_prep(m);
    sdim_native::bind_first_call(m);
    sdim_native::bind_circuit_append(m);
    sdim_native::bind_dem_fused(m);
    sdim_native::bind_dem_sampler(m);
    sdim_native::bind_frame_fused(m);
    sdim_native::bind_frame_detectors(m);
    sdim_native::bind_frame_packed_setup(m);
    sdim_native::bind_frame_packed_out(m);
    sdim_native::bind_cache_checks(m);
    sdim_native::bind_store_checks(m);
    sdim_native::bind_dem_edges(m);
    sdim_native::bind_frame_first(m);
    sdim_native::bind_decode_presolve(m);
    sdim_native::bind_decode_tables(m);

    sdim_native::bind_frame_events(m);

    bind_dense_rows<uint8_t>(m);
    bind_dense_rows<uint16_t>(m);
    bind_dense_rows<uint32_t>(m);
    bind_dense_rows<int64_t>(m);
    register_dem_walk(m);

    m.def("best_isa", [] { return std::string(sdim_native::isa_name(sdim_native::best_isa())); },
          "The instruction set the kernels use by default on this CPU.");

    m.def("supported_isas", [] {
        std::vector<std::string> out;
        for (auto isa : sdim_native::supported_isas()) {
            out.emplace_back(sdim_native::isa_name(isa));
        }
        return out;
    }, "Every instruction set this build and this CPU support, scalar first.");

    m.def("x86_isas_from_cpuid", [](uint32_t max_leaf, uint32_t leaf1_ecx, uint32_t leaf1_edx, uint32_t leaf7_ebx,
                                    uint32_t max_ext_leaf, uint32_t ext1_ecx, uint64_t xcr0, bool os_zmm) {
        const sdim_native::X86Words w{max_leaf, leaf1_ecx, leaf1_edx, leaf7_ebx, max_ext_leaf, ext1_ecx, xcr0, os_zmm};
        std::vector<std::string> out;
        for (auto isa : sdim_native::x86_isas(w)) out.emplace_back(sdim_native::isa_name(isa));
        return out;
    }, "max_leaf"_a, "leaf1_ecx"_a, "leaf1_edx"_a, "leaf7_ebx"_a, "max_ext_leaf"_a, "ext1_ecx"_a, "xcr0"_a, "os_zmm"_a,
       "The x86-64 instruction sets that supported_isas() would list (after scalar) for a CPU with these CPUID "
       "words and XCR0, on any machine. For tests.");

    m.def("axpy_mod", [](Int64Vector y, ConstInt64Vector x, int64_t c, int64_t q, const std::string& isa) {
        if (q < 2 || q >= (int64_t{1} << 31)) {
            throw nb::value_error("q must be in 2 .. 2**31 - 1");
        }
        if (c < 0 || c >= q) {
            throw nb::value_error("c must be in [0, q)");
        }
        if (x.shape(0) != y.shape(0)) {
            throw nb::value_error("x and y must have the same length");
        }
        sdim_native::Isa chosen = resolve_isa(isa);
        int64_t* py = y.data();
        const int64_t* px = x.data();
        std::size_t n = y.shape(0);
        // The SIMD loops read a block of x before they write the block of y, so x and y must be
        // the same array or not overlap (sdim._backend copies x otherwise).
        const auto ax = reinterpret_cast<std::uintptr_t>(px), ay = reinterpret_cast<std::uintptr_t>(py);
        const std::uintptr_t bytes = n * sizeof(int64_t);
        if (ax != ay && n > 0 && ax < ay + bytes && ay < ax + bytes) {
            throw nb::value_error("x and y overlap without being the same array; pass a copy of x");
        }
        unsigned bad;
        {
            nb::gil_scoped_release release;
            bad = sdim_native::axpy_mod(py, px, n, static_cast<uint64_t>(c), static_cast<uint64_t>(q), chosen);
        }
        if (bad & sdim_native::kBadY) {
            throw nb::value_error("every entry of y must be in [0, q)");
        }
        if (bad & sdim_native::kBadX) {
            throw nb::value_error("every entry of x must be in [0, q)");
        }
    }, "y"_a.noconvert(), "x"_a.noconvert(), "c"_a, "q"_a, "isa"_a = "auto",
       "y[i] = (y[i] + c * x[i]) mod q in place. Every entry of x and y must be in [0, q): the check "
       "runs in the same pass, and a ValueError leaves y with unspecified values. x and y are the "
       "same array or do not overlap.");

    m.def("instruction_fields", [](nb::handle operations, Int64Vector gid, Int64Vector qudit, Int64Vector target,
                                   BoolVector qudit_none, BoolVector target_none) {
        const auto count = gid.shape(0);
        if (qudit.shape(0) != count || target.shape(0) != count || qudit_none.shape(0) != count ||
            target_none.shape(0) != count)
            throw nb::value_error("the output arrays must have the same length");
        return read_instruction_fields(operations, gid.data(), qudit.data(), target.data(), qudit_none.data(),
                                       target_none.data(), count);
    }, "operations"_a, "gate_id"_a.noconvert(), "qudit"_a.noconvert(), "target"_a.noconvert(),
       "qudit_none"_a.noconvert(), "target_none"_a.noconvert(),
       "Reads gate_id, qudit_index and target_index of every object of the list `operations` into "
       "the arrays, with None as True in the masks (and 0 in the values). Returns False, with the "
       "arrays unspecified, unless `operations` is a list as long as the arrays, every gate_id is a "
       "Python int and every index a Python int or None, all within int64; bools, int subclasses "
       "and attributes that raise give False too.");

    m.def("fill_sample_pack", &fill_sample_pack<int64_t>, "order"_a.noconvert(), "n_gens"_a.noconvert(),
          "sizes"_a.noconvert(), "ent_tgt"_a.noconvert(), "ent_val"_a.noconvert(), "gen_ptr"_a.noconvert(),
          "ent_ptr"_a.noconvert(), "block_off"_a.noconvert(), "mech_table"_a.noconvert().none(),
          "pack"_a.noconvert(),
          "Writes the blocks of sdim.dem._sample_plan into pack (int64 or int32): for the k-th mechanism m "
          "of order, from block_off[k], -(mech_table[m] + 1) for a table mechanism and n_gens[m] otherwise, "
          "then for each generator g its size followed by its (target, value) pairs. Returns False, with "
          "pack partly written, when an index or a block size is inconsistent.");
    m.def("fill_sample_pack", &fill_sample_pack<int32_t>, "order"_a.noconvert(), "n_gens"_a.noconvert(),
          "sizes"_a.noconvert(), "ent_tgt"_a.noconvert(), "ent_val"_a.noconvert(), "gen_ptr"_a.noconvert(),
          "ent_ptr"_a.noconvert(), "block_off"_a.noconvert(), "mech_table"_a.noconvert().none(),
          "pack"_a.noconvert());

    m.def("line_groups", &line_groups, "cptr"_a.noconvert(), "ctgt"_a.noconvert(), "cval"_a.noconvert(),
          "out"_a.noconvert(),
          "Numbers the lines (entries cptr[i]:cptr[i + 1] of ctgt / cval) in out: two lines get the same "
          "number when their entries are equal, and the numbers are 0, 1, ... in order of first "
          "appearance. Returns the number of groups, or -1 (out unspecified) when cptr is not a "
          "non-decreasing list of offsets within the entries or the lengths do not match.");

    m.def("make_instructions", &make_instructions, "cls"_a, "gate_data"_a, "gate_name"_a, "controls"_a,
          "targets"_a.none(), "gate_id"_a, "name"_a, "params"_a,
          "A list of len(controls) new instances of `cls`, each made by cls.__new__(cls) and given the "
          "attributes gate_data, gate_name, qudit_index (controls[i]), target_index (targets[i], or None "
          "when targets is None), gate_id, name and params in that order. None, with nothing made, "
          "unless cls is a type and controls (and targets) are lists or tuples of the same length.");

    m.def("flat_generators", &flat_generators, "mechanisms"_a,
          "(n_gens, sizes, targets, values) as int64 arrays for a list of mechanisms whose `generators` "
          "are lists of plain dicts from Python ints to Python ints, all within int64: the number of "
          "generators of each mechanism, the size of each generator, and the keys and values of every "
          "generator in dict order. None for anything else.");
}
