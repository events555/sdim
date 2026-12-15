// The detector expressions of a circuit's operation store, for the cached record-reference check of
// sdim/program.py's _check_record_references.
#include "compile.hpp"

#include <Python.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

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

// Check an exposed operations list afresh. Only the number of records needed by an
// exact string is memoized, never an instruction, params dict, or list position.
bool list_records_in_range(nb::list operations, nb::handle instruction, nb::dict cache, nb::handle needed) {
    static PyObject* gate_id = PyUnicode_InternFromString("gate_id");
    static PyObject* params = PyUnicode_InternFromString("params");
    static PyObject* expr = PyUnicode_InternFromString("expr");
    if (!gate_id || !params || !expr) throw nb::python_error();
    Py_ssize_t measured = 0;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(operations.ptr()); ++i) {
        nb::object item = nb::borrow(PyList_GET_ITEM(operations.ptr(), i));
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != instruction.ptr()) return false;
        nb::object id = nb::steal(PyObject_GetAttr(item.ptr(), gate_id));
        if (!id.is_valid()) throw nb::python_error();
        if (!PyLong_CheckExact(id.ptr())) return false;
        int overflow = 0;
        long long g = PyLong_AsLongLongAndOverflow(id.ptr(), &overflow);
        if (overflow) return false;
        if (g == 14 || g == 15) {
            ++measured;
        } else if (g == 19 || g == 20) {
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
            if (!PyLong_CheckExact(required) || PyLong_AsLongLongAndOverflow(required, &overflow) > measured ||
                overflow)
                return false;
        }
    }
    return true;
}

}  // namespace

void bind_store_checks(nb::module_& m) {
    m.def("relative_records_needed", &relative_records_needed);
    m.def("list_records_in_range", &list_records_in_range);
    m.def("store_detector_exprs", &store_detector_exprs, "ends"_a.noconvert(), "block_gid"_a.noconvert(),
          "params"_a, "The 'expr' of each detector block of a store, or None.");
}

}  // namespace sdim_native
