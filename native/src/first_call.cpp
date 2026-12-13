// First-call set-up of the samplers on a circuit built by add_gate / add_gates: the passes that
// read the blocks of a circuit's _OperationStore (sdim/circuit.py) once, in C++ instead of a
// Python loop per block.  Each gives exactly what the Python code it replaces gives, and returns
// None where that code would take another path.
#include "compile.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

nb::object ints(std::vector<int64_t>&& values) {
    auto* data = new std::vector<int64_t>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<int64_t>*>(p); });
    return OutInt64(data->data(), {data->size()}, owner).cast();
}

// An item as array("q").append stores it: through __index__, with OverflowError and TypeError
// meaning "no arrays" (false) and any other error raised.
bool as_int64(PyObject* item, int64_t& out) {
    if (PyLong_CheckExact(item)) {
        int overflow = 0;
        out = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (!overflow) return true;
        return false;
    }
    PyObject* index = PyNumber_Index(item);
    if (index == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_OverflowError)) {
            PyErr_Clear();
            return false;
        }
        throw nb::python_error();
    }
    int overflow = 0;
    out = PyLong_AsLongLongAndOverflow(index, &overflow);
    Py_DECREF(index);
    if (out == -1 && PyErr_Occurred()) throw nb::python_error();
    return !overflow;
}

// Appends the items of `values` (any iterable, as array.extend takes) to `out`.  False as above.
bool extend(PyObject* values, std::vector<int64_t>& out) {
    if (PyList_CheckExact(values) || PyTuple_CheckExact(values)) {
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(values);
        PyObject** items = PySequence_Fast_ITEMS(values);
        for (Py_ssize_t i = 0; i < n; ++i) {
            int64_t v;
            if (!as_int64(items[i], v)) return false;
            out.push_back(v);
        }
        return true;
    }
    nb::object iterator = nb::steal(PyObject_GetIter(values));
    if (!iterator.is_valid()) {
        if (PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
            return false;
        }
        throw nb::python_error();
    }
    while (true) {
        nb::object item = nb::steal(PyIter_Next(iterator.ptr()));
        if (!item.is_valid()) {
            if (PyErr_Occurred()) throw nb::python_error();
            return true;
        }
        int64_t v;
        if (!as_int64(item.ptr(), v)) return false;
        out.push_back(v);
    }
}

// _OperationStore.block_arrays on the first `count` blocks (a list of tuples): (ends, gate ids,
// kinds, params, size, qudits, targets, ends as a list), or None where an index or id does not
// fit in int64 or is not an integer.
nb::object store_block_arrays(nb::list blocks, Py_ssize_t count) {
    if (count < 0 || count > PyList_GET_SIZE(blocks.ptr())) throw nb::value_error("count out of range");
    std::vector<int64_t> ends, gate_ids, kinds, qudits, targets;
    ends.reserve(count);
    gate_ids.reserve(count);
    kinds.reserve(count);
    nb::list params;
    int64_t size = 0;
    for (Py_ssize_t b = 0; b < count; ++b) {
        PyObject* block = PyList_GET_ITEM(blocks.ptr(), b);
        if (!PyTuple_CheckExact(block) || PyTuple_GET_SIZE(block) < 5) throw nb::type_error("not a store block");
        PyObject* controls = PyTuple_GET_ITEM(block, 0);
        PyObject* block_targets = PyTuple_GET_ITEM(block, 1);
        const Py_ssize_t n = PyObject_Length(controls);
        if (n < 0) throw nb::python_error();
        int64_t gate_id, kind;
        if (!as_int64(PyTuple_GET_ITEM(block, 2), gate_id) || !as_int64(PyTuple_GET_ITEM(block, 3), kind))
            return nb::none();
        gate_ids.push_back(gate_id);
        kinds.push_back(kind);
        params.append(nb::borrow(PyTuple_GET_ITEM(block, 4)));
        if (kind & 1) {
            if (!extend(controls, qudits)) return nb::none();
        } else {
            qudits.push_back(0);
        }
        if (kind & 2) {
            if (!extend(block_targets, targets)) return nb::none();
        } else {
            targets.insert(targets.end(), static_cast<size_t>(n), 0);
        }
        size += n;
        ends.push_back(size);
    }
    nb::list ends_list;
    for (int64_t e : ends) ends_list.append(nb::int_(e));
    return nb::make_tuple(ints(std::move(ends)), ints(std::move(gate_ids)), ints(std::move(kinds)), params,
                          nb::int_(size), ints(std::move(qudits)), ints(std::move(targets)), ends_list);
}

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstBoolVector = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutInt64Matrix = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>;

// runner_codes (frame_prep.cpp) on the block arrays of a store, as TableauRunner.compile calls it on
// the store's fields: the (count, 5) program of (code, qudit, target, a, b) rows, code -1 where the
// operation goes one at a time.  None when the arrays do not match.
nb::object store_runner_program(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds,
                                ConstInt64Vector qudits, ConstInt64Vector targets, int64_t n, int64_t d,
                                ConstInt64Vector one_table, ConstInt64Vector two_table,
                                ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                                ConstInt64Vector pauli_a, ConstInt64Vector pauli_b, int64_t skip_code) {
    const size_t blocks = ends.shape(0);
    const size_t size = one_table.shape(0);
    const size_t count = blocks ? static_cast<size_t>(ends.data()[blocks - 1]) : 0;
    if (d < 1 || gate_ids.shape(0) != blocks || kinds.shape(0) != blocks || qudits.shape(0) != count ||
        targets.shape(0) != count || two_table.shape(0) != size || annotation_table.shape(0) != size ||
        pauli_table.shape(0) != size || pauli_a.shape(0) != size || pauli_b.shape(0) != size)
        return nb::none();
    auto* data = new int64_t[count * 5 + 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    size_t start = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.data()[b]);
        if (end < start || end > count) return nb::none();
        const int64_t g = gate_ids.data()[b];
        const bool qn = !(kinds.data()[b] & 1), tn = !(kinds.data()[b] & 2);
        const bool known = g >= 0 && static_cast<uint64_t>(g) < size;
        for (size_t i = start; i < end; ++i) {
            int64_t* row = data + 5 * i;
            row[0] = -1;
            row[1] = row[2] = row[3] = row[4] = 0;
            if (!known) continue;
            const int64_t qi = qudits.data()[i], ti = targets.data()[i];
            const bool q_in = !qn && qi >= 0 && qi < n;
            const bool t_in = !tn && ti >= 0 && ti < n;
            if (one_table.data()[g] >= 0 && q_in && tn) {
                row[0] = one_table.data()[g];
                row[1] = qi;
                if (pauli_table.data()[g]) {
                    row[3] = ((pauli_a.data()[g] % d) + d) % d;
                    row[4] = ((pauli_b.data()[g] % d) + d) % d;
                }
            } else if (two_table.data()[g] >= 0 && q_in && t_in && qi != ti) {
                row[0] = two_table.data()[g];
                row[1] = qi;
                row[2] = ti;
            } else if (annotation_table.data()[g] && qn && tn) {
                row[0] = skip_code;
            }
        }
        start = end;
    }
    return OutInt64Matrix(data, {count, 5}, owner).cast();
}

}  // namespace

void bind_first_call(nb::module_& m) {
    m.def("store_block_arrays", &store_block_arrays, "blocks"_a, "count"_a);
    m.def("store_runner_program", &store_runner_program, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "qudits"_a.noconvert(), "targets"_a.noconvert(), "n"_a, "d"_a,
          "one_table"_a.noconvert(), "two_table"_a.noconvert(), "annotation_table"_a.noconvert(),
          "pauli_table"_a.noconvert(), "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip_code"_a);
}

}  // namespace sdim_native
