// The detector expressions of a circuit's operation store, for the cached record-reference check of
// sdim/program.py's _check_record_references.
#include "compile.hpp"

#include <Python.h>
#include <nanobind/ndarray.h>

#include <cstdint>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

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
        const int64_t count = e[b] - start;
        start = e[b];
        if ((g[b] != 19 && g[b] != 20) || count <= 0) continue;
        PyObject* p = PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(b));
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

}  // namespace

void bind_store_checks(nb::module_& m) {
    m.def("store_detector_exprs", &store_detector_exprs, "ends"_a.noconvert(), "block_gid"_a.noconvert(),
          "params"_a, "The 'expr' of each detector block of a store, or None.");
}

}  // namespace sdim_native
