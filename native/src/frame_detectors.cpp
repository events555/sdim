// The detectors of a frame sampler's first call on a circuit held as a store, in one call: what
// sdim/program.py's _store_detectors gives below _BATCH_MIN_DETECTORS when every detector takes
// its usual case, and the linear rows that _DetectorProgram.__init__ then builds from them.
#include "compile.hpp"
#include "numpy_out.hpp"
#include "frame_parts.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

nb::object ints(std::vector<int64_t>&& values) { return numpy_array<int64_t>(std::move(values)); }

// An exact int that fits int64, into `out`.
bool small_int(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    const long long x = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (x == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = x;
    return true;
}

struct Linear {
    std::vector<int64_t> offsets{0}, rows, coefs, consts, cols;
};

// The linear rows of _DetectorProgram.__init__ (without _groups) for the detector data made here,
// or None where any detector goes to its `other` list, a value would not convert as there, or
// Python code raises (the Python build then raises it where it does).
nb::object linear_rows(nb::list data, nb::list functions, int64_t dimension, PartsInt64 measurement_rows,
                       nb::handle linear_form) {
    static PyObject* compiled_key = PyUnicode_InternFromString("compiled_from");
    if (compiled_key == nullptr) throw nb::python_error();
    nb::object dim = nb::int_(dimension);
    nb::dict forms;
    Linear packed[2];
    const int64_t num_rows = static_cast<int64_t>(measurement_rows.shape(0));
    const Py_ssize_t count = PyList_GET_SIZE(data.ptr());
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* entry = PyList_GET_ITEM(data.ptr(), i);
        PyObject* function = PyList_GET_ITEM(functions.ptr(), i);
        PyObject* arguments = PyTuple_GET_ITEM(entry, 2);
        const int is_logical = PyTuple_GET_ITEM(entry, 3) == Py_True;
        PyObject* compiled_from = PyObject_GetAttr(function, compiled_key);
        if (compiled_from == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        nb::object compiled = nb::steal(compiled_from);
        if (!PyTuple_CheckExact(compiled_from) || PyTuple_GET_SIZE(compiled_from) != 2) return nb::none();
        const int same = PyObject_RichCompareBool(PyTuple_GET_ITEM(compiled_from, 1), dim.ptr(), Py_EQ);
        if (same <= 0) {
            PyErr_Clear();
            return nb::none();
        }
        PyObject* source = PyTuple_GET_ITEM(compiled_from, 0);
        PyObject* form = PyDict_GetItemWithError(forms.ptr(), source);
        if (form == nullptr) {
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            PyObject* made = PyObject_CallFunctionObjArgs(linear_form.ptr(), source, dim.ptr(), nullptr);
            if (made == nullptr || PyDict_SetItem(forms.ptr(), source, made) < 0) {
                Py_XDECREF(made);
                PyErr_Clear();
                return nb::none();
            }
            Py_DECREF(made);    // forms holds it
            form = PyDict_GetItem(forms.ptr(), source);
            if (form == nullptr) return nb::none();
        }
        if (!PyTuple_CheckExact(form) || PyTuple_GET_SIZE(form) != 2 || !PyDict_CheckExact(PyTuple_GET_ITEM(form, 1)))
            return nb::none();
        int64_t constant;
        if (!small_int(PyTuple_GET_ITEM(form, 0), constant)) return nb::none();
        PyObject* terms = PyTuple_GET_ITEM(form, 1);
        const Py_ssize_t num_arguments = PyList_GET_SIZE(arguments);
        Linear& out = packed[is_logical];
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(terms, &pos, &key, &value)) {
            int64_t j, c, a;
            if (!small_int(key, j) || !small_int(value, c) || j < 0 || j >= num_arguments) return nb::none();
            if (!small_int(PyList_GET_ITEM(arguments, j), a) || a < 0 || a >= num_rows) return nb::none();
            out.rows.push_back(measurement_rows.data()[a]);
            out.coefs.push_back(c);
        }
        out.offsets.push_back(static_cast<int64_t>(out.rows.size()));
        out.consts.push_back(constant);
        out.cols.push_back(static_cast<int64_t>(out.cols.size()));
    }
    nb::object result[2];
    for (int k = 0; k < 2; ++k) {
        Linear& out = packed[k];
        if (out.cols.empty()) {
            result[k] = nb::none();
            continue;
        }
        result[k] = nb::make_tuple(ints(std::move(out.offsets)), ints(std::move(out.rows)), ints(std::move(out.coefs)),
                                   ints(std::move(out.consts)), ints(std::move(out.cols)));
    }
    return nb::make_tuple(result[0], result[1]);
}

// The one-by-one loop of _store_detectors where every detector takes the usual case (a params dict
// whose str expression has a cached template and function, with its references in range):
// (detector data, functions, num detectors, num observables, linear rows or None).  None where any
// detector takes _add_detector_entry, with nothing done.  The linear rows are those of
// _DetectorProgram on `measurement_rows` at `program_dimension`.
nb::object store_frame_detectors(PartsInt64 ends, PartsInt64 gate_ids, nb::list params, PartsInt64 detector_at,
                                 PartsInt64 detector_seen, nb::dict record_templates, nb::dict compiled_detectors,
                                 nb::handle dimension, int64_t program_dimension, PartsInt64 measurement_rows,
                                 nb::handle linear_form) {
    const size_t blocks = ends.shape(0);
    const size_t n = detector_at.shape(0);
    if (gate_ids.shape(0) != blocks || static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks ||
        detector_seen.shape(0) != n || !PyDict_CheckExact(record_templates.ptr()) ||
        !PyDict_CheckExact(compiled_detectors.ptr()))
        return nb::none();
    static PyObject* expr_key = PyUnicode_InternFromString("expr");
    static PyObject* label_key = PyUnicode_InternFromString("label");
    static PyObject* empty = PyUnicode_InternFromString("");
    if (expr_key == nullptr || label_key == nullptr || empty == nullptr) throw nb::python_error();
    nb::list data, functions;
    int64_t num_detectors = 0, num_observables = 0;
    const int64_t* end = ends.data();
    for (size_t i = 0; i < n; ++i) {
        const int64_t at = detector_at.data()[i];
        const int64_t seen = detector_seen.data()[i];
        const size_t block = static_cast<size_t>(std::upper_bound(end, end + blocks, at) - end);
        if (block >= blocks) return nb::none();
        const int64_t gate_id = gate_ids.data()[block];
        // A key's __eq__ in the lookups below and template_[3].__bool__ are Python code, which can change
        // `params` and the dicts: the list's length is checked again for each detector, and what is read
        // is held.
        if (static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks) return nb::none();
        nb::object held_params = nb::borrow(PyList_GET_ITEM(params.ptr(), block));
        PyObject* block_params = held_params.ptr();
        if (!PyDict_CheckExact(block_params)) return nb::none();
        PyObject* expr = PyDict_GetItemWithError(block_params, expr_key);
        if (expr == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        nb::object held_expr = nb::borrow(expr);
        if (!PyUnicode_CheckExact(expr)) return nb::none();
        PyObject* template_ = PyDict_GetItemWithError(record_templates.ptr(), expr);
        if (template_ == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        nb::object held_template = nb::borrow(template_);
        if (!PyTuple_CheckExact(template_) || PyTuple_GET_SIZE(template_) != 4) return nb::none();
        PyObject* arguments = PyTuple_GET_ITEM(template_, 1);
        int64_t needed;
        const bool is_list = PyList_CheckExact(arguments);
        if ((!is_list && !PyTuple_CheckExact(arguments)) || !small_int(PyTuple_GET_ITEM(template_, 2), needed) ||
            seen < needed)
            return nb::none();
        nb::object key = nb::make_tuple(nb::borrow(PyTuple_GET_ITEM(template_, 0)), nb::borrow(dimension));
        PyObject* function = PyDict_GetItemWithError(compiled_detectors.ptr(), key.ptr());
        if (function == nullptr) {
            PyErr_Clear();
            return nb::none();
        }
        if (function == Py_None) return nb::none();
        nb::object held_function = nb::borrow(function);
        const int shift = PyObject_IsTrue(PyTuple_GET_ITEM(template_, 3));
        if (shift < 0) {
            PyErr_Clear();
            return nb::none();
        }
        const Py_ssize_t num_arguments = is_list ? PyList_GET_SIZE(arguments) : PyTuple_GET_SIZE(arguments);
        nb::object copied = nb::steal(PyList_New(num_arguments));
        if (!copied.is_valid()) throw nb::python_error();
        // On Python 3.11 that allocation can run the cyclic GC (finalizers are Python code).
        if (is_list && PyList_GET_SIZE(arguments) != num_arguments) return nb::none();
        for (Py_ssize_t j = 0; j < num_arguments; ++j) {
            PyObject* a = is_list ? PyList_GET_ITEM(arguments, j) : PyTuple_GET_ITEM(arguments, j);
            if (shift) {
                int64_t x;
                // a + seen - needed, in int64 when it stays there.
                if (!small_int(a, x) || needed < 0 || seen > (int64_t(1) << 62) || x > (int64_t(1) << 62) ||
                    x < -(int64_t(1) << 62))
                    return nb::none();
                a = PyLong_FromLongLong(x + seen - needed);
                if (a == nullptr) throw nb::python_error();
            } else {
                Py_INCREF(a);
            }
            PyList_SET_ITEM(copied.ptr(), j, a);
        }
        PyObject* label = PyDict_GetItemWithError(block_params, label_key);
        if (label == nullptr) {
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return nb::none();
            }
            label = empty;
        }
        nb::object entry = nb::make_tuple(nb::int_(PyList_GET_SIZE(functions.ptr())), nb::borrow(label), copied,
                                          nb::bool_(gate_id == 20));
        data.append(entry);
        functions.append(nb::borrow(function));
        if (gate_id == 19)
            ++num_detectors;
        else
            ++num_observables;
    }
    nb::object linear = linear_rows(data, functions, program_dimension, measurement_rows, linear_form);
    return nb::make_tuple(data, functions, num_detectors, num_observables, linear);
}

}  // namespace

void bind_frame_detectors(nb::module_& m) {
    m.def("store_frame_detectors", &store_frame_detectors, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "params"_a, "detector_at"_a.noconvert(), "detector_seen"_a.noconvert(), "record_templates"_a,
          "compiled_detectors"_a, "dimension"_a, "program_dimension"_a, "measurement_rows"_a.noconvert(),
          "linear_form"_a);
}

}  // namespace sdim_native
