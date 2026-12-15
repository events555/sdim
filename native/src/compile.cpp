// The circuit passes of the frame samplers' set-up (sdim.program._detector_batch and
// _references_in_range): reading the expressions and labels of the detectors, and making the
// detector_data entries of Program._build_ir, one pass each instead of a Python loop per detector.
// Each returns None for anything other than the plain case (a params object that is not exactly a
// dict, an expression that is not exactly a str), and the Python code then does the work itself.
#include "compile.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Int64Vector = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstInt64Matrix = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstBoolVector = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object params_expressions(nb::list params, Int64Vector expression_of, bool labels);

// (distinct expressions in order of first use, labels) with expression_of[k] the index of the k-th
// detector's expression, or None.  See detector_expressions below.
nb::object detector_expressions(nb::handle operations, ConstInt64Vector positions, Int64Vector expression_of,
                                bool labels) {
    PyObject* ops = operations.ptr();
    const std::size_t count = positions.shape(0);
    if (!PyList_CheckExact(ops) || expression_of.shape(0) != count) return nb::none();
    // Every params object first, as `list(map(attrgetter("params"), instructions))` reads them: an
    // error there is raised.
    nb::list params;
    for (std::size_t k = 0; k < count; ++k) {
        const int64_t i = positions.data()[k];
        if (i < 0 || i >= PyList_GET_SIZE(ops)) return nb::none();
        nb::object item = nb::borrow(PyList_GET_ITEM(ops, i));
        params.append(item.attr("params"));
    }
    return params_expressions(params, expression_of, labels);
}

// detector_expressions on the params objects param(0), ..., param(count - 1), which the caller
// keeps alive.  An expression seen before takes its index from the dict without a new int.
template <class Param>
nb::object expressions_of(std::size_t count, Param param, Int64Vector expression_of, bool labels) {
    if (expression_of.shape(0) != count) return nb::none();
    nb::str expr_key("expr"), label_key("label");
    nb::dict ids;
    nb::list uniques;
    int64_t* out = expression_of.data();
    for (std::size_t k = 0; k < count; ++k) {
        if (!PyDict_CheckExact(param(k))) return nb::none();
    }
    for (std::size_t k = 0; k < count; ++k) {
        PyObject* expr = PyDict_GetItemWithError(param(k), expr_key.ptr());
        if (expr == nullptr) {
            if (PyErr_Occurred()) PyErr_Clear();
            return nb::none();
        }
        if (!PyUnicode_CheckExact(expr)) return nb::none();
        PyObject* id = PyDict_GetItemWithError(ids.ptr(), expr);
        if (id != nullptr) {
            out[k] = PyLong_AsLongLong(id);
            continue;
        }
        if (PyErr_Occurred()) throw nb::python_error();
        const Py_ssize_t next = PyDict_GET_SIZE(ids.ptr());
        nb::object next_id = nb::int_(next);
        if (PyDict_SetItem(ids.ptr(), expr, next_id.ptr()) != 0) throw nb::python_error();
        uniques.append(nb::borrow(expr));
        out[k] = static_cast<int64_t>(next);
    }
    if (!labels) return nb::make_tuple(uniques, nb::none());
    nb::str empty("");
    PyObject* made = PyList_New(static_cast<Py_ssize_t>(count));
    if (made == nullptr) throw nb::python_error();
    nb::object label_list = nb::steal(made);
    for (std::size_t k = 0; k < count; ++k) {
        PyObject* label = PyDict_GetItemWithError(param(k), label_key.ptr());
        if (label == nullptr) {
            if (PyErr_Occurred()) throw nb::python_error();
            label = empty.ptr();
        }
        Py_INCREF(label);
        PyList_SET_ITEM(made, static_cast<Py_ssize_t>(k), label);
    }
    return nb::make_tuple(uniques, label_list);
}

// detector_expressions on the params objects of the detectors, in order (a list).
nb::object params_expressions(nb::list params, Int64Vector expression_of, bool labels) {
    // The dict lookups can run a key's __eq__ (Python code), which could change the list: a tuple of
    // its items keeps them and their number.
    nb::object items = list_items(params);
    if (items.is_none()) return nb::none();
    PyObject* tuple = items.ptr();
    return expressions_of(
        static_cast<std::size_t>(PyTuple_GET_SIZE(tuple)),
        [tuple](std::size_t k) { return PyTuple_GET_ITEM(tuple, static_cast<Py_ssize_t>(k)); }, expression_of,
        labels);
}

// params_expressions on [params[b] for b in blocks] without that list: None when params is not a
// list or a block is outside it.  The objects are held here, so a lookup that runs Python code
// cannot free one.
nb::object params_expressions_at(nb::handle params, ConstInt64Vector blocks, Int64Vector expression_of,
                                 bool labels) {
    PyObject* list = params.ptr();
    if (!PyList_CheckExact(list)) return nb::none();
    const std::size_t count = blocks.shape(0);
    const Py_ssize_t size = PyList_GET_SIZE(list);
    std::vector<nb::object> held(count);
    for (std::size_t k = 0; k < count; ++k) {
        const int64_t b = blocks.data()[k];
        if (b < 0 || b >= size) return nb::none();
        held[k] = nb::borrow(PyList_GET_ITEM(list, static_cast<Py_ssize_t>(b)));
    }
    return expressions_of(count, [&held](std::size_t k) { return held[k].ptr(); }, expression_of, labels);
}

// The entries (base + k, labels[k], table[k, :lengths[k]] as a list of ints, logical[k]).
nb::list detector_entries(ConstInt64Matrix table, nb::object lengths_obj, nb::list labels, ConstBoolVector logical,
                          int64_t base) {
    const std::size_t count = table.shape(0), width = table.shape(1);
    // On Python 3.11 the allocations below can run the cyclic GC, whose finalizers could change the
    // list: a tuple of the labels keeps them and their number.
    nb::object label_items = list_items(labels);
    if (label_items.is_none() || static_cast<std::size_t>(PyTuple_GET_SIZE(label_items.ptr())) != count ||
        logical.shape(0) != count)
        throw nb::value_error("detector_entries: the rows, labels and flags must have the same length");
    const int64_t* lengths = nullptr;
    ConstInt64Vector lengths_array;
    if (!lengths_obj.is_none()) {
        lengths_array = nb::cast<ConstInt64Vector>(lengths_obj);
        if (lengths_array.shape(0) != count) throw nb::value_error("detector_entries: lengths of another size");
        lengths = lengths_array.data();
    }
    nb::list entries;
    const int64_t* rows = table.data();
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t len = lengths ? static_cast<std::size_t>(lengths[k]) : width;
        if (len > width) throw nb::value_error("detector_entries: a length beyond the table");
        PyObject* row = PyList_New(static_cast<Py_ssize_t>(len));
        if (row == nullptr) throw nb::python_error();
        nb::object row_obj = nb::steal(row);
        for (std::size_t j = 0; j < len; ++j) {
            PyObject* v = PyLong_FromLongLong(rows[k * width + j]);
            if (v == nullptr) throw nb::python_error();
            PyList_SET_ITEM(row, static_cast<Py_ssize_t>(j), v);
        }
        nb::object label = nb::borrow(PyTuple_GET_ITEM(label_items.ptr(), static_cast<Py_ssize_t>(k)));
        entries.append(nb::make_tuple(nb::int_(base + static_cast<int64_t>(k)), label, row_obj,
                                      nb::bool_(logical.data()[k])));
    }
    return entries;
}

// out[k] = id(getattr(operations[positions[k]], name)), raising what the attribute raises.
bool attribute_ids(nb::handle operations, ConstInt64Vector positions, nb::str name,
                   nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> out) {
    PyObject* ops = operations.ptr();
    const std::size_t count = positions.shape(0);
    if (!PyList_CheckExact(ops) || out.shape(0) != count) return false;
    for (std::size_t k = 0; k < count; ++k) {
        const int64_t i = positions.data()[k];
        if (i < 0 || i >= PyList_GET_SIZE(ops)) return false;
        nb::object item = nb::borrow(PyList_GET_ITEM(ops, i));
        PyObject* value = PyObject_GetAttr(item.ptr(), name.ptr());
        if (value == nullptr) throw nb::python_error();
        out.data()[k] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(value));
        Py_DECREF(value);
    }
    return true;
}

// The index of the first object of `operations` whose gate_id is an int i with table[i] true, -1
// for none, or -2 at the first gate_id that is not exactly an int below table's length.
int64_t first_gate_in(nb::handle operations, ConstBoolVector table) {
    PyObject* ops = operations.ptr();
    if (!PyList_CheckExact(ops)) return -2;
    nb::str name("gate_id");
    const int64_t size = static_cast<int64_t>(table.shape(0));
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(ops); ++i) {
        nb::object item = nb::borrow(PyList_GET_ITEM(ops, i));
        PyObject* value = PyObject_GetAttr(item.ptr(), name.ptr());
        if (value == nullptr) throw nb::python_error();
        int overflow = 0;
        long long v = PyLong_CheckExact(value) ? PyLong_AsLongLongAndOverflow(value, &overflow) : -1;
        Py_DECREF(value);
        if (overflow || v < 0 || v >= size) {
            if (PyErr_Occurred()) PyErr_Clear();
            return -2;
        }
        if (table.data()[v]) return static_cast<int64_t>(i);
    }
    return -1;
}

}  // namespace

// A tuple of the items of `list`, or None when the list changed while the tuple was allocated (on
// Python 3.11 that allocation can run the cyclic GC, whose finalizers are Python code).  Not
// PySequence_Tuple: it reads the list's item array before it allocates.  The copy allocates
// nothing, so the list cannot change during it.
nb::object list_items(nb::handle list) {
    const Py_ssize_t n = PyList_GET_SIZE(list.ptr());
    nb::object items = nb::steal(PyTuple_New(n));
    if (!items.is_valid()) throw nb::python_error();
    if (PyList_GET_SIZE(list.ptr()) != n) return nb::none();
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(list.ptr(), i);
        Py_INCREF(item);
        PyTuple_SET_ITEM(items.ptr(), i, item);
    }
    return items;
}

void bind_compile(nb::module_& m) {
    m.def("attribute_ids", &attribute_ids, "operations"_a, "positions"_a.noconvert(), "name"_a,
          "out"_a.noconvert(),
          "out[k] = id(getattr(operations[positions[k]], name)) for the list `operations`. False, with out "
          "unspecified, for a position out of range or another kind of sequence; raises what getattr raises.");
    m.def("first_gate_in", &first_gate_in, "operations"_a, "table"_a.noconvert(),
          "The index of the first object of the list `operations` whose gate_id is an int i with table[i], "
          "-1 if there is none, or -2 (stopping there) at a gate_id that is not exactly an int in "
          "[0, len(table)) or when operations is not a list. Raises what reading gate_id raises.");
    m.def("detector_expressions", &detector_expressions, "operations"_a, "positions"_a.noconvert(),
          "expression_of"_a.noconvert(), "labels"_a,
          "For the objects of the list `operations` at `positions`: when each one's params is exactly a dict "
          "whose 'expr' is exactly a str, (the distinct expressions in order of first use, the labels or "
          "None), with expression_of[k] the index of the k-th one's expression; a label is params['label'] "
          "if it is there, else ''. None otherwise. Raises what reading a params attribute raises.");
    m.def("params_expressions", &params_expressions, "params"_a, "expression_of"_a.noconvert(), "labels"_a,
          "detector_expressions on the list of the detectors' params objects, in order.");
    m.def("params_expressions_at", &params_expressions_at, "params"_a, "blocks"_a.noconvert(),
          "expression_of"_a.noconvert(), "labels"_a,
          "params_expressions on [params[b] for b in blocks], or None when params is not a list or a "
          "block is outside it.");
    m.def("detector_entries", &detector_entries, "table"_a.noconvert(), "lengths"_a.none(), "labels"_a,
          "logical"_a.noconvert(), "base"_a,
          "The list of (base + k, labels[k], the first lengths[k] values of row k of table as a list of "
          "ints (all of them when lengths is None), bool(logical[k])).");
}

}  // namespace sdim_native
