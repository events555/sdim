// The detector expressions of a circuit's operation store, for the cached record-reference check of
// sdim/program.py's _check_record_references.
#include "compile.hpp"

#include <Python.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstBoolVector = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// _records_needed for arithmetic on rec[-k] with positive decimal k. Leave other
// spellings, oversized integers and non-ASCII word boundaries to the Python regexes.
int64_t relative_records_needed(nb::handle source) {
    if (!PyUnicode_CheckExact(source.ptr()) || !PyUnicode_IS_ASCII(source.ptr())) return -1;
    Py_ssize_t size;
    const char* data = PyUnicode_AsUTF8AndSize(source.ptr(), &size);
    if (!data) throw nb::python_error();
    std::string_view text(data, static_cast<size_t>(size));
    int64_t needed = 0;
    while (!text.empty()) {
        const size_t pos = text.find_first_not_of(" +-()*0123456789");
        if (pos == std::string_view::npos) break;
        if (pos && text[pos - 1] >= '0' && text[pos - 1] <= '9') return -1;
        text.remove_prefix(pos);
        if (!text.starts_with("rec[-") || text.size() < 7 || text[5] < '1' || text[5] > '9') return -1;
        const char* end = text.data() + text.size();
        int64_t k;
        const auto parsed = std::from_chars(text.data() + 5, end, k);
        if (parsed.ec != std::errc{} || parsed.ptr == end || *parsed.ptr != ']') return -1;
        needed = std::max(needed, k);
        text.remove_prefix(static_cast<size_t>(parsed.ptr + 1 - text.data()));
    }
    return needed;
}

// Changes to the params dicts of detector blocks that store_detector_exprs_watched read.  A dict
// watcher (Python 3.12 and later) counts every event of a watched dict: a key set, changed or
// deleted, a clear, an update, a clone into it, or its deallocation.  While the count stays at the
// value a check read before it read the dicts, none of them changed since.  The count is read and
// changed with the GIL held.  Dicts stay watched for their life: the watcher only adds to a count.
#if PY_VERSION_HEX >= 0x030C0000
int params_watcher = -1;
bool params_watcher_failed = false;
uint64_t params_events = 0;

int on_params_event(PyDict_WatchEvent, PyObject*, PyObject*, PyObject*) {
    ++params_events;
    return 0;
}

bool params_watching() {
    if (params_watcher < 0 && !params_watcher_failed) {
        params_watcher = PyDict_AddWatcher(on_params_event);
        if (params_watcher < 0) {
            PyErr_Clear();
            params_watcher_failed = true;
        }
    }
    return params_watcher >= 0;
}
#endif

// The count of events of the watched params dicts, or None where there is no watcher.
nb::object params_event_count() {
#if PY_VERSION_HEX >= 0x030C0000
    if (params_watcher >= 0) return nb::int_(params_events);
#endif
    return nb::none();
}

// The 'expr' of the params of each DETECTOR and LOGICAL_OBSERVABLE block with operations, in block
// order, or None when one of them is not a dict with a str 'expr' (as store_detector_records).
nb::object store_detector_exprs(ConstInt64Vector ends, ConstInt64Vector block_gid, nb::list params) {
    const size_t n_blocks = ends.shape(0);
    if (block_gid.shape(0) != n_blocks || params.size() != n_blocks) return nb::none();
    const int64_t* e = ends.data();
    const int64_t* g = block_gid.data();
    static PyObject* expr_key = PyUnicode_InternFromString("expr");
    if (!expr_key) throw nb::python_error();
    nb::list out;
    int64_t start = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const int64_t end = e[b];
        const bool has_operations = end > start;
        start = end;
        if ((g[b] != 19 && g[b] != 20) || !has_operations) continue;
        // The dict lookup below can run Python code (a key's __eq__) that changes params.
        if (static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != n_blocks) return nb::none();
        nb::object hold = nb::borrow(PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(b)));
        PyObject* p = hold.ptr();
        if (!PyDict_CheckExact(p)) return nb::none();
        PyObject* expr = PyDict_GetItemWithError(p, expr_key);
        if (expr == nullptr) {
            if (PyErr_Occurred()) PyErr_Clear();
            return nb::none();
        }
        if (!PyUnicode_CheckExact(expr)) return nb::none();
        if (PyList_Append(out.ptr(), expr) < 0) throw nb::python_error();
    }
    return out;
}

// Read the gate IDs once. A T anywhere takes precedence over even a detector
// whose expression would raise during parsing, so defer reading its params.
bool list_checks(nb::list operations, nb::handle instruction, ConstBoolVector refuse, nb::dict cache,
                 nb::handle needed) {
    static PyObject* gate_id = PyUnicode_InternFromString("gate_id");
    static PyObject* params = PyUnicode_InternFromString("params");
    static PyObject* expr = PyUnicode_InternFromString("expr");
    if (!gate_id || !params || !expr) throw nb::python_error();
    std::vector<std::pair<Py_ssize_t, Py_ssize_t>> detectors;
    Py_ssize_t measured = 0;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(operations.ptr()); ++i) {
        nb::object item = nb::borrow(PyList_GET_ITEM(operations.ptr(), i));
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != instruction.ptr()) return false;
        nb::object id = nb::steal(PyObject_GetAttr(item.ptr(), gate_id));
        if (!id.is_valid()) throw nb::python_error();
        int64_t g;
        if (!instruction_int64(id.ptr(), g) || g < 0 || static_cast<size_t>(g) >= refuse.shape(0) ||
            refuse.data()[g]) return false;
        if (g == 14 || g == 15) ++measured;
        else if (g == 19 || g == 20) detectors.emplace_back(i, measured);
    }
    for (const auto& [i, seen] : detectors) {
        if (i >= PyList_GET_SIZE(operations.ptr())) return false;
        nb::object item = nb::borrow(PyList_GET_ITEM(operations.ptr(), i));
        nb::object p = nb::steal(PyObject_GetAttr(item.ptr(), params));
        if (!p.is_valid()) throw nb::python_error();
        if (!PyDict_CheckExact(p.ptr())) return false;
        PyObject* source = PyDict_GetItemWithError(p.ptr(), expr);
        if (PyErr_Occurred()) throw nb::python_error();
        if (!source || !PyUnicode_CheckExact(source)) return false;
        // Held: the cache lookup below can run Python code (a key's __eq__) that changes p.
        nb::object hold_source = nb::borrow(source);
        PyObject* required = PyDict_GetItemWithError(cache.ptr(), source);
        if (PyErr_Occurred()) throw nb::python_error();
        nb::object computed;
        if (!required) {
            computed = needed(nb::borrow(source));
            required = computed.ptr();
        }
        int64_t count;
        if (!instruction_int64(required, count) || count > seen) return false;
    }
    return true;
}

bool plain_value(PyObject* v) {
    return v == Py_None || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyUnicode_CheckExact(v) || PyBool_Check(v);
}

// The params dict (item 4) of block i of a store's blocks, or nullptr where the block is not a tuple
// of at least 5 items whose item 4 is an exact dict.
PyObject* block_params(PyObject* blocks, Py_ssize_t i) {
    PyObject* block = PyList_GET_ITEM(blocks, i);
    if (!PyTuple_Check(block) || PyTuple_GET_SIZE(block) < 5) return nullptr;
    PyObject* params = PyTuple_GET_ITEM(block, 4);
    return PyDict_CheckExact(params) ? params : nullptr;
}

// For sdim/program.py's _FrameCache: the params (item 4) of the first `count` blocks of a store as
// one list, per block the size of its dict, then its keys and values in order; or None where a
// block's params are not an exact dict whose keys are exact str and whose values are of exact type
// int, float, str, bool or None.  Those objects cannot change, so the list holds them as they are
// instead of copies of the dicts.  Only PyList_New runs Python code: on Python 3.11 it can run the
// cyclic GC, whose finalizers can change the blocks, so the second pass checks them again (None if
// they changed).
nb::object store_params_snapshot(nb::list blocks, Py_ssize_t count) {
    PyObject* list = blocks.ptr();
    if (count < 0 || count > PyList_GET_SIZE(list)) return nb::none();
    Py_ssize_t total = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* params = block_params(list, i);
        if (params == nullptr) return nb::none();
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(params, &pos, &k, &v)) {
            if (!PyUnicode_CheckExact(k) || !plain_value(v)) return nb::none();
        }
        total += 1 + 2 * PyDict_GET_SIZE(params);
    }
    nb::object out = nb::steal(PyList_New(total));
    if (!out.is_valid()) throw nb::python_error();
    if (count > PyList_GET_SIZE(list)) return nb::none();
    Py_ssize_t at = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* params = block_params(list, i);
        if (params == nullptr || 1 + 2 * PyDict_GET_SIZE(params) > total - at) return nb::none();
        PyObject* size = PyLong_FromSsize_t(PyDict_GET_SIZE(params));
        if (size == nullptr) throw nb::python_error();
        PyList_SET_ITEM(out.ptr(), at++, size);
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(params, &pos, &k, &v)) {
            if (!PyUnicode_CheckExact(k) || !plain_value(v)) return nb::none();
            PyList_SET_ITEM(out.ptr(), at++, Py_NewRef(k));
            PyList_SET_ITEM(out.ptr(), at++, Py_NewRef(v));
        }
    }
    if (at != total) return nb::none();
    return out;
}

// Whether the params of the first `count` blocks of a store are equal, as dict == compares them,
// to those that store_params_snapshot listed, where every value has the type it had: a value
// replaced by an equal one of another type (1.0 for 1) counts as a change.  Every key of the dicts
// is first checked to be an exact str, so the look-ups and comparisons, of str keys and of values
// of one plain type, run no Python code.
bool store_params_same(nb::list blocks, Py_ssize_t count, nb::list snapshot) {
    PyObject* list = blocks.ptr();
    PyObject* held = snapshot.ptr();
    if (count < 0 || count > PyList_GET_SIZE(list)) return false;
    const Py_ssize_t total = PyList_GET_SIZE(held);
    Py_ssize_t at = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* params = block_params(list, i);
        if (params == nullptr || at >= total) return false;
        PyObject* size = PyList_GET_ITEM(held, at++);
        if (!PyLong_CheckExact(size)) return false;
        const Py_ssize_t n = PyLong_AsSsize_t(size);
        if (n < 0 || n != PyDict_GET_SIZE(params) || n > (total - at) / 2) {
            PyErr_Clear();
            return false;
        }
        // The same keys and values in the same order, by identity: the dict as it was listed.
        bool same = true;
        Py_ssize_t pos = 0, j = at;
        PyObject *k, *v;
        while (PyDict_Next(params, &pos, &k, &v)) {
            if (j >= at + 2 * n || k != PyList_GET_ITEM(held, j) || v != PyList_GET_ITEM(held, j + 1)) {
                same = false;
                break;
            }
            j += 2;
        }
        if (!same) {
            // Otherwise key by key, as dict == does.
            pos = 0;
            while (PyDict_Next(params, &pos, &k, &v)) {
                if (!PyUnicode_CheckExact(k)) return false;
            }
            for (j = at; j < at + 2 * n; j += 2) {
                PyObject* key = PyList_GET_ITEM(held, j);
                PyObject* was = PyList_GET_ITEM(held, j + 1);
                if (!PyUnicode_CheckExact(key) || !plain_value(was)) return false;
                PyObject* now = PyDict_GetItemWithError(params, key);
                if (now == nullptr) {
                    PyErr_Clear();
                    return false;
                }
                if (now == was) continue;
                if (Py_TYPE(now) != Py_TYPE(was)) return false;
                const int equal = PyObject_RichCompareBool(now, was, Py_EQ);
                if (equal < 0) PyErr_Clear();
                if (equal != 1) return false;
            }
        }
        at += 2 * n;
    }
    return at == total;
}

// store_detector_exprs, with each params dict it reads watched first, and the event count from
// before it watched or read any of them: (expressions or None, count or None).  The expressions are
// those of the dicts as they are now; while params_event_count() returns the count, none of them
// has changed.  The count is None where dicts cannot be watched (Python 3.11, or no watcher left).
nb::tuple store_detector_exprs_watched(ConstInt64Vector ends, ConstInt64Vector block_gid, nb::list params) {
    nb::object count = nb::none();
#if PY_VERSION_HEX >= 0x030C0000
    bool watch = params_watching();
    if (watch) count = nb::int_(params_events);
    const size_t n_blocks = ends.shape(0);
    if (watch && block_gid.shape(0) == n_blocks && params.size() == n_blocks) {
        const int64_t* e = ends.data();
        const int64_t* g = block_gid.data();
        int64_t start = 0;
        for (size_t b = 0; b < n_blocks; ++b) {
            const int64_t end = e[b];
            const bool has_operations = end > start;
            start = end;
            if ((g[b] != 19 && g[b] != 20) || !has_operations) continue;
            if (static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != n_blocks) break;
            PyObject* p = PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(b));
            if (!PyDict_CheckExact(p)) break;   // store_detector_exprs returns None for it
            if (PyDict_Watch(params_watcher, p) < 0) {
                PyErr_Clear();
                count = nb::none();
                break;
            }
        }
    }
#endif
    return nb::make_tuple(store_detector_exprs(ends, block_gid, params), count);
}

}  // namespace

void bind_store_checks(nb::module_& m) {
    m.def("store_params_snapshot", &store_params_snapshot, "blocks"_a, "count"_a,
          "The sizes, keys and values of the plain params dicts of the first count blocks of a store, or None.");
    m.def("store_params_same", &store_params_same, "blocks"_a, "count"_a, "snapshot"_a,
          "Whether the params of the first count blocks of a store equal a store_params_snapshot of them.");
    m.def("relative_records_needed", &relative_records_needed);
    m.def("list_checks", &list_checks, "operations"_a, "instruction"_a, "refuse"_a.noconvert(),
          "cache"_a, "needed"_a);
    m.def("store_detector_exprs", &store_detector_exprs, "ends"_a.noconvert(), "block_gid"_a.noconvert(),
          "params"_a, "The 'expr' of each detector block of a store, or None.");
    m.def("store_detector_exprs_watched", &store_detector_exprs_watched, "ends"_a.noconvert(),
          "block_gid"_a.noconvert(), "params"_a,
          "store_detector_exprs with the params dicts watched: (expressions or None, event count or None).");
    m.def("params_event_count", &params_event_count,
          "The count of changes to the watched params dicts, or None where dicts cannot be watched.");
}

}  // namespace sdim_native
