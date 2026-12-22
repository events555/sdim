// The Python module sdim._native.
//
// sdim imports it lazily, through sdim._backend, and never at `import sdim`.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "axpy_mod.hpp"
#include "numpy_out.hpp"
#include "qubit_sweep.hpp"
#include "compile.hpp"
#include "cpu.hpp"
#include "dem_walk.hpp"
#include "dem_chain.hpp"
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

// A canonical, nonnegative XDEM column or axis index. Leave diagnostics to Python.
bool xdem_index(const char*& at, const char* end, int limit, int& value) {
    if (at == end || *at < '0' || *at > '9') return false;
    const char* next = at;
    int64_t index = 0;
    do {
        // Each accepted prefix is below the 32-bit limit before the next multiply.
        index = index * 10 + (*next++ - '0');
        if (index >= limit) return false;
    } while (next != end && *next >= '0' && *next <= '9');
    if (*at == '0' && next != at + 1) return false;
    value = static_cast<int>(index);
    at = next;
    return true;
}

// Canonical axes before any detector shift or error. Decline the whole
// line on a miss, leaving order, bounds and spelling diagnostics to Python.
nb::object xdem_axis(nb::handle line, int expected, int nd, int no, int gauge, int hidden) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd ||
        !PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return nb::none();
    Py_ssize_t size;
    const char* at = PyUnicode_AsUTF8AndSize(line.ptr(), &size);
    if (!at) throw nb::python_error();
    const char* end = at + size;
    if (!std::string_view(at, size).starts_with("axis Q")) return nb::none();
    at += 6;
    int id;
    if (!xdem_index(at, end, INT32_MAX, id) || id != expected) return nb::none();
    int sign = std::string_view(at, end - at).starts_with(" sign -");
    if (sign) at += 7;
    nb::list img, g, h;
    int field = 0, prev = -1;
    while (at < end) {
        if (*at++ != ' ' || at == end) return nb::none();
        const std::string_view rest(at, end - at);
        int next = rest.starts_with("img ") ? 1 : rest.starts_with("gauge ") ? 2 : rest.starts_with("hidden ") ? 3 : 0;
        if (next) {
            if (next <= field || (field && prev < 0)) return nb::none();
            field = next;
            prev = -1;
            at += field == 1 ? 3 : field == 2 ? 5 : 6;
            continue;
        }
        const char kind = *at++;
        int j;
        if (field == 1 && (kind == 'D' || kind == 'L')) {
            if (!xdem_index(at, end, kind == 'D' ? nd : no, j)) return nb::none();
            if (kind == 'L') j += nd;
        } else if ((field == 2 && kind == 'g') || (field == 3 && kind == 'h')) {
            if (!xdem_index(at, end, field == 2 ? gauge : hidden, j)) return nb::none();
        } else return nb::none();
        if (j <= prev) return nb::none();
        (field == 1 ? img : field == 2 ? g : h).append(j);
        prev = j;
    }
    if (prev < 0) return nb::none();
    return nb::make_tuple(sign, img, g, h);
}

template <size_t N>
bool xdem_bits(nb::handle indices, std::array<uint64_t, N>& words) {
    if (!PyFrozenSet_CheckExact(indices.ptr())) return false;
    for (nb::handle index : indices) {
        if (!PyLong_CheckExact(index.ptr())) return false;
        int overflow;
        const long j = PyLong_AsLongAndOverflow(index.ptr(), &overflow);
        if (overflow || j < 0 || static_cast<size_t>(j) >= 64 * N) return false;
        words[j >> 6] |= uint64_t{1} << (j & 63);
    }
    return true;
}

// Match the reader's pivot and relation order. Replay rank failures in
// Python for their diagnostic, including precedence over operator errors.
nb::object xdem_axis_kernel(nb::tuple axes) {
    if (axes.size() > 128) return nb::none();
    struct Row {
        std::array<uint64_t, 1> gauge, hidden;
        std::array<uint64_t, 2> img, comb;
    };
    std::array<Row, 64> gauge{}, hidden{};
    nb::list kernel;
    for (size_t a = 0; a < axes.size(); ++a) {
        nb::handle axis = axes[a];
        Row row{};
        if (!xdem_bits(axis.attr("gauge"), row.gauge) || !xdem_bits(axis.attr("img"), row.img) ||
            !xdem_bits(axis.attr("hidden"), row.hidden)) return nb::none();
        row.comb[a >> 6] = uint64_t{1} << (a & 63);
        while (row.gauge[0]) {
            Row& pivot = gauge[std::countr_zero(row.gauge[0])];
            if (!pivot.gauge[0]) {
                pivot = row;
                break;
            }
            row.gauge[0] ^= pivot.gauge[0];
            row.hidden[0] ^= pivot.hidden[0];
            for (int i = 0; i < 2; ++i) {
                row.img[i] ^= pivot.img[i];
                row.comb[i] ^= pivot.comb[i];
            }
        }
        if (row.gauge[0]) continue;
        if (row.img[0] || row.img[1]) return nb::none();
        while (row.hidden[0]) {
            Row& pivot = hidden[std::countr_zero(row.hidden[0])];
            if (!pivot.hidden[0]) {
                pivot = row;
                break;
            }
            row.hidden[0] ^= pivot.hidden[0];
            for (int i = 0; i < 2; ++i) row.comb[i] ^= pivot.comb[i];
        }
        if (row.hidden[0]) continue;
        if (row.comb[1]) kernel.append((nb::int_(row.comb[1]) << nb::int_(64)) | nb::int_(row.comb[0]));
        else kernel.append(row.comb[0]);
    }
    return kernel;
}

struct XdemProbabilities {
    struct Entry {
        std::string_view token;
        double value;
    };
    std::array<Entry, 256> slots{};
    size_t hits = 0;
};

// Parse only digit-led probabilities. Use Python's decimal rounding and
// leave other spellings, out-of-range values and diagnostics to the reader.
const char* xdem_probability(std::string_view text, double& p, XdemProbabilities* cache = nullptr) {
    if (text.size() <= 6 || !text.starts_with("error(") || text[6] < '0' || text[6] > '9')
        return nullptr;
    XdemProbabilities::Entry* slot = nullptr;
    std::string_view token;
    if (cache) {
        const auto number = text.substr(6, 33);
        const auto close = number.find(')');
        if (close != std::string_view::npos) {
            token = number.substr(0, close);
            slot = &cache->slots[std::hash<std::string_view>{}(token) % cache->slots.size()];
            if (slot->token == token) {
                ++cache->hits;
                p = slot->value;
                return text.data() + 7 + close;
            }
        }
    }
    char* stop;
    p = PyOS_string_to_double(text.data() + 6, &stop, nullptr);
    if (PyErr_Occurred()) throw nb::python_error();
    if (!(p >= 0 && p <= 1) || stop >= text.data() + text.size() || *stop != ')') return nullptr;
    if (slot) *slot = {token, p};
    return stop + 1;
}

struct XdemErrorReader {
    struct Fields {
        int axes;
        nb::object x, rot, late;
    };
    struct SuffixHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    std::unordered_map<std::string, Fields, SuffixHash, std::equal_to<>> suffixes;

    struct Row {
        double p;
        nb::object targets, x, rot, late;
    };
    bool read(nb::handle line, int nd, int no, int axes, Row& row, XdemProbabilities* cache = nullptr,
              std::vector<int64_t>* columns = nullptr, size_t min_suffix = 64);
    template <bool defer_operators = false>
    nb::object batch(nb::tuple rows, int nd, int no, int axes, nb::handle line_type,
                     bool compact, int64_t base, int64_t offset);
};

nb::object copy_rotations(nb::handle dict) {
    nb::object copy = nb::steal(PyDict_Copy(dict.ptr()));
    if (!copy.is_valid()) throw nb::python_error();
    return copy;
}

// An error(p) in a file with axes, with no detector shift.
// Only strictly increasing targets and fields separated by single spaces.
bool XdemErrorReader::read(nb::handle line, int nd, int no, int axes, Row& row, XdemProbabilities* cache,
                           std::vector<int64_t>* columns, size_t min_suffix) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || axes <= 0 ||
        !PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return false;
    Py_ssize_t size;
    const char* data = PyUnicode_AsUTF8AndSize(line.ptr(), &size);
    if (!data) throw nb::python_error();
    std::string_view text(data, static_cast<size_t>(size));
    const char* at = xdem_probability(text, row.p, cache);
    if (!at) return false;
    const char* end = data + size - (cache && text.ends_with('\n'));
    // Batches build the final frozenset directly. The single-line API returns
    // a list because the Python reader also needs the sorted columns.
    row.targets = nb::steal(cache ? PyFrozenSet_New(nullptr) : PyList_New(0));
    if (!row.targets.is_valid()) throw nb::python_error();
    int prev = -1;
    while (end - at >= 2 && *at == ' ' && (at[1] == 'D' || at[1] == 'L')) {
        const char kind = at[1];
        at += 2;
        int j;
        if (!xdem_index(at, end, kind == 'D' ? nd : no, j)) return false;
        if (kind == 'L') j += nd;
        if (j <= prev) return false;
        if (columns) columns->push_back(j);
        nb::int_ col(j);
        if ((cache ? PySet_Add(row.targets.ptr(), col.ptr()) : PyList_Append(row.targets.ptr(), col.ptr())) < 0)
            throw nb::python_error();
        prev = j;
    }
    if (columns && at == end) return true;
    // Probe before allocating field containers. Only the reader owns keys;
    // a hit borrows the input spelling and copies both mutable dictionaries.
    std::string_view suffix(at, end - at);
    if (suffix.size() > min_suffix && suffix.size() <= 4097 && suffix.starts_with(" x ")) {
        suffix.remove_prefix(1);
        auto it = suffixes.find(suffix);
        if (it != suffixes.end() && it->second.axes == axes) {
            const Fields& f = it->second;
            row.x = f.x;
            row.rot = copy_rotations(f.rot);
            row.late = copy_rotations(f.late);
            return true;
        }
    } else {
        suffix = {};
    }
    nb::list x;
    nb::dict rot, late;
    int field = 0;
    while (at < end) {
        if (*at++ != ' ' || at == end) return false;
        const std::string_view rest(at, static_cast<size_t>(end - at));
        int next = rest.starts_with("x ") ? 1 : rest.starts_with("rot ") ? 2 : rest.starts_with("late ") ? 3 : 0;
        if (next) {
            if (next <= field || (field && prev < 0)) return false;
            field = next;
            prev = -1;
            at += field == 1 ? 1 : field == 2 ? 3 : 4;
            continue;
        }
        if (!field) return false;
        int j, sign = 1;
        if (field != 1) {
            if (*at != '+' && *at != '-') return false;
            sign = *at++ == '+' ? 1 : -1;
        }
        if (at == end || *at++ != 'Q' || !xdem_index(at, end, axes, j) || j <= prev) return false;
        if (field == 1) x.append(j);
        else (field == 2 ? rot : late)[nb::int_(j)] = sign;
        prev = j;
    }
    const bool store = !suffix.empty() && suffixes.size() < 512;
    if (cache || store) {
        row.x = nb::steal(PyFrozenSet_New(x.ptr()));
        if (!row.x.is_valid()) throw nb::python_error();
    } else {
        row.x = std::move(x);
    }
    if (store)
        suffixes.try_emplace(std::string(suffix), Fields{axes, row.x, copy_rotations(rot), copy_rotations(late)});
    row.rot = std::move(rot);
    row.late = std::move(late);
    return true;
}

// The tuple owns the probability spellings until this batch returns. On a miss
// discard the whole batch so Python can replay shifts, repeats and diagnostics.
template <bool defer_operators>
nb::object XdemErrorReader::batch(nb::tuple rows, int nd, int no, int axes, nb::handle line_type,
                                  bool compact, int64_t base, int64_t offset) {
    if (!PyTuple_CheckExact(rows.ptr()) || base < 0 || offset < 0 ||
        rows.size() > static_cast<size_t>(INT64_MAX - base)) return nb::none();
    XdemProbabilities probabilities;
    std::vector<std::pair<size_t, Row>> pending;
    pending.reserve(rows.size());
    nb::dict special, first;
    std::vector<double> p;
    std::vector<int64_t> ends, idx;
    if (compact) {
        p.reserve(rows.size());
        ends.reserve(rows.size());
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        Row row;
        if (!read(rows[i], nd, no, axes, row, &probabilities, compact ? &idx : nullptr,
                  rows.size() >= 64 ? 16 : 64)) return nb::none();
        if (compact) {
            if (idx.size() > static_cast<uint64_t>(INT64_MAX - offset)) return nb::none();
            p.push_back(row.p);
            ends.push_back(offset + static_cast<int64_t>(idx.size()));
            if (!row.x.is_valid()) continue;
        }
        pending.emplace_back(i, std::move(row));
    }
    // A late miss replays the batch in Python. Only construct admitted rows.
    nb::list lines;
    for (const auto& [i, row] : pending) {
        nb::float_ weight(row.p);
        PyObject* args[] = {weight.ptr(), row.targets.ptr(), row.x.ptr(), row.rot.ptr(), row.late.ptr()};
        nb::object line = nb::steal(PyObject_Vectorcall(line_type.ptr(), args, 5, nullptr));
        if (!line.is_valid()) throw nb::python_error();
        // Standalone callers need constructed fields. Model loads wait for
        // later constructors to finish repairing earlier lines.
        if constexpr (!defer_operators) {
            nb::object x = nb::getattr(line, "x");
            if (nb::len(x) && !first.contains(x)) first[x] = i;
        }
        if (compact) special[nb::int_(base + static_cast<int64_t>(i))] = line;
        else lines.append(line);
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    if (compact) return nb::make_tuple(special, first, bytes(p), bytes(ends), bytes(idx));
    return nb::make_tuple(lines, first, nb::none(), nb::none(), nb::none());
}

// Decode complete rows from one UTF-8 block. Publish no partial columns on a miss.
nb::object compact_xdem(nb::handle block, int nd, int no, int64_t offset) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || offset < 0 ||
        !PyUnicode_CheckExact(block.ptr()) || !PyUnicode_IS_ASCII(block.ptr())) return nb::none();
    Py_ssize_t size;
    const char* at = PyUnicode_AsUTF8AndSize(block.ptr(), &size);
    if (!at) throw nb::python_error();
    if (!size) return nb::none();
    const char* end = at + size;
    std::vector<double> prob;
    std::vector<int64_t> ptr, idx;
    prob.reserve(size / 24);
    ptr.reserve(size / 24);
    idx.reserve(size / 8);
    XdemProbabilities probabilities;
    auto* cache = size >= 1024 ? &probabilities : nullptr;
    while (at != end) {
        double p;
        if (prob.size() == 512 && probabilities.hits < 64) cache = nullptr;
        at = xdem_probability(std::string_view(at, end - at), p, cache);
        if (!at) return nb::none();
        int prev = -1;
        do {
            if (end - at < 3 || *at != ' ' || (at[1] != 'D' && at[1] != 'L')) return nb::none();
            const bool det = at[1] == 'D';
            at += 2;
            int j;
            if (!xdem_index(at, end, det ? nd : no, j)) return nb::none();
            const int col = det ? j : nd + j;
            if (col <= prev || offset == INT64_MAX) return nb::none();
            idx.push_back(col);
            ++offset;
            prev = col;
        } while (at != end && *at != '\n');
        prob.push_back(p);
        ptr.push_back(offset);
        if (at != end) ++at;
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    return nb::make_tuple(bytes(prob), bytes(ptr), bytes(idx));
}

// A headerless DEM gives only lower bounds from its declarations. Keep L
// targets above every D until the last error has established the width.
template <bool infer>
nb::object plain_xdem(nb::tuple lines, int nd, int no, int64_t offset) {
    if (nd < 0 || no < 0 || no > INT32_MAX - nd || offset < 0 || !lines.size()) return nb::none();
    const int64_t logical_base = infer ? INT32_MAX : nd;
    std::vector<double> prob;
    std::vector<int64_t> ptr, idx;
    // Views are valid only for this batch: the tuple keeps its ASCII strings alive.
    XdemProbabilities probabilities;
    auto* cache = PyTuple_CheckExact(lines.ptr()) && lines.size() >= 64 ? &probabilities : nullptr;
    for (nb::handle line : lines) {
        if (!PyUnicode_CheckExact(line.ptr()) || !PyUnicode_IS_ASCII(line.ptr())) return nb::none();
        Py_ssize_t size;
        const char* data = PyUnicode_AsUTF8AndSize(line.ptr(), &size);
        if (!data) throw nb::python_error();
        std::string_view text(data, static_cast<size_t>(size));
        double p;
        // Do not pay a hash per line in models with mostly distinct probabilities.
        if (prob.size() == 512 && probabilities.hits < 64) cache = nullptr;
        const char* at = xdem_probability(text, p, cache);
        if (!at) return nb::none();
        const char* end = data + size - text.ends_with('\n');
        int64_t prev = -1;
        do {
            if (end - at < 3 || *at != ' ' || (at[1] != 'D' && at[1] != 'L')) return nb::none();
            bool det = at[1] == 'D';
            at += 2;
            int j;
            if (!xdem_index(at, end, infer ? INT32_MAX : (det ? nd : no), j)) return nb::none();
            if constexpr (infer) {
                if (det) nd = std::max(nd, j + 1);
                else no = std::max(no, j + 1);
            }
            const int64_t col = det ? j : logical_base + j;
            if (col <= prev || offset == INT64_MAX) return nb::none();
            idx.push_back(col);
            ++offset;
            prev = col;
        } while (at != end);
        prob.push_back(p);
        ptr.push_back(offset);
    }
    auto bytes = [](const auto& v) { return nb::bytes(v.data(), v.size() * sizeof(v[0])); };
    if constexpr (infer) {
        if (no > INT32_MAX - nd) return nb::none();
        if (no) {
            for (auto& col : idx)
                if (col >= logical_base) col = col - logical_base + nd;
        }
        return nb::make_tuple(nd, no, bytes(prob), bytes(ptr), bytes(idx));
    }
    return nb::make_tuple(bytes(prob), bytes(ptr), bytes(idx));
}

// Expand the full reader's validated buffers without making a memoryview slice per line.
nb::list plain_xdem_lines(nb::bytes probabilities, nb::bytes ends, nb::bytes columns, nb::handle line_type) {
    const size_t n = probabilities.size() / sizeof(double);
    const size_t count = columns.size() / sizeof(int64_t);
    if (probabilities.size() % sizeof(double) || ends.size() != n * sizeof(int64_t) ||
        columns.size() % sizeof(int64_t)) {
        throw nb::value_error("plain_xdem_lines: inconsistent buffer sizes");
    }
    const char* p = probabilities.c_str();
    const char* ptr = ends.c_str();
    const char* idx = columns.c_str();
    nb::list lines;
    // Reuse immutable column numbers across rows without allocating by a
    // potentially sparse declared detector width.
    std::vector<nb::object> numbers(std::min<size_t>(n, 65536));
    size_t at = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t stop;
        std::memcpy(&stop, ptr + i * sizeof(stop), sizeof(stop));
        if (stop < 0 || static_cast<size_t>(stop) < at || static_cast<size_t>(stop) > count)
            throw nb::value_error("plain_xdem_lines: invalid target range");
        nb::object targets = nb::steal(PyFrozenSet_New(nullptr));
        if (!targets.is_valid()) throw nb::python_error();
        for (; at < static_cast<size_t>(stop); ++at) {
            int64_t col;
            std::memcpy(&col, idx + at * sizeof(col), sizeof(col));
            nb::object temp;
            nb::object& value = static_cast<uint64_t>(col) < numbers.size() ? numbers[col] : temp;
            if (!value.is_valid()) value = nb::steal(PyLong_FromLongLong(col));
            if (!value.is_valid() || PySet_Add(targets.ptr(), value.ptr()) < 0) throw nb::python_error();
        }
        double prob;
        std::memcpy(&prob, p + i * sizeof(prob), sizeof(prob));
        nb::float_ weight(prob);
        PyObject* args[] = {weight.ptr(), targets.ptr()};
        nb::object line = nb::steal(PyObject_Vectorcall(line_type.ptr(), args, 2, nullptr));
        if (!line.is_valid() || PyList_Append(lines.ptr(), line.ptr()) < 0) throw nb::python_error();
    }
    if (at != count) throw nb::value_error("plain_xdem_lines: unused targets");
    return lines;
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
    sdim_native::bind_qubit_sweep(m);
    tls_generation_touch = 1;
    m.doc() = "The optional C++ kernels of sdim. Use them through sdim._backend.";
    m.def("plain_xdem", &plain_xdem<false>);
    m.def("compact_xdem", &compact_xdem);
    m.def("plain_xdem_lines", &plain_xdem_lines);
    m.def("plain_dem", [](nb::tuple lines, int nd, int no) { return plain_xdem<true>(lines, nd, no, 0); });
    m.def("xdem_axis", &xdem_axis);
    m.def("xdem_axis_kernel", &xdem_axis_kernel);
    nb::class_<XdemErrorReader>(m, "XdemErrorReader").def(nb::init<>())
        .def("__call__", [](XdemErrorReader& reader, nb::handle line, int nd, int no, int axes) -> nb::object {
            XdemErrorReader::Row row;
            if (!reader.read(line, nd, no, axes, row)) return nb::none();
            return nb::make_tuple(row.p, row.targets, row.x, row.rot, row.late);
        })
        .def("batch", &XdemErrorReader::batch<false>)
        .def("model_batch", &XdemErrorReader::batch<true>)
        .def("compact_batch", [](XdemErrorReader& reader, nb::tuple rows, int nd, int no, int axes,
                                 nb::handle line_type, int64_t base, int64_t offset) {
            return reader.batch(rows, nd, no, axes, line_type, true, base, offset);
        })
        .def("eager_batch", [](XdemErrorReader& reader, nb::tuple rows, int nd, int no, int axes, nb::handle line_type) {
            return reader.batch(rows, nd, no, axes, line_type, false, 0, 0);
        });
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
    sdim_native::bind_circuit_store(m);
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
    sdim_native::bind_decode_growth(m);
    sdim_native::bind_decode_match(m);
    sdim_native::bind_decode_presolve(m);
    sdim_native::bind_decode_tables(m);
    sdim_native::bind_phase_space(m);
    sdim_native::bind_output_pool(m);

    sdim_native::bind_frame_events(m);

    bind_dense_rows<uint8_t>(m);
    bind_dense_rows<uint16_t>(m);
    bind_dense_rows<uint32_t>(m);
    bind_dense_rows<int64_t>(m);
    register_dem_walk(m);
    register_dem_chain(m);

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
