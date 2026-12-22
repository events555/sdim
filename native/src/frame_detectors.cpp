// The detectors of a frame sampler's first call on a circuit held as a store, in one call: what
// sdim/program.py's _store_detectors gives below _BATCH_MIN_DETECTORS when every detector takes
// its usual case, and the linear rows that _DetectorProgram.__init__ then builds from them.
#include "compile.hpp"
#include "numpy_out.hpp"
#include "frame_parts.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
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

nb::object finish_linear(Linear (&packed)[2]) {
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
    return finish_linear(packed);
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

using PartsInt64Matrix = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using PartsBool = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The linear rows of _DetectorProgram._from_groups, (detectors, observables), from its linear
// groups: (indices, table, terms' argument places, terms' coefficients, constant) each, detector
// indices[r] taking measurement_rows[table[r, places]].  A detector's column is its rank among the
// detectors (or observables) before it, so the stable sort by column there is the order of the
// indices here.  None for anything the NumPy code would read otherwise (a place or record out of
// range, an index twice), which then does the work itself.
nb::object linear_groups(PartsBool logical, nb::list groups, PartsInt64 measurement_rows) {
    const int64_t n = static_cast<int64_t>(logical.shape(0));
    const int64_t num_rows = static_cast<int64_t>(measurement_rows.shape(0));
    // Importing a group's arrays can run Python code (an object's __dlpack__), which could change
    // `groups`: a tuple of its items keeps them and their number.
    const nb::object group_items = list_items(groups);
    if (group_items.is_none()) return nb::none();
    const Py_ssize_t num_groups = PyTuple_GET_SIZE(group_items.ptr());
    std::vector<PartsInt64Matrix> tables(num_groups);
    std::vector<PartsInt64> places(num_groups), coefs(num_groups);
    std::vector<int64_t> consts(num_groups);
    std::vector<int32_t> group_of(static_cast<size_t>(n), -1);
    std::vector<int64_t> row_of(static_cast<size_t>(n));
    size_t num_detectors[2] = {0, 0}, num_entries[2] = {0, 0};
    for (Py_ssize_t g = 0; g < num_groups; ++g) {
        PyObject* item = PyTuple_GET_ITEM(group_items.ptr(), g);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 5) return nb::none();
        PartsInt64 indices;
        if (!nb::try_cast(nb::handle(PyTuple_GET_ITEM(item, 0)), indices, false) ||
            !nb::try_cast(nb::handle(PyTuple_GET_ITEM(item, 1)), tables[g], false) ||
            !nb::try_cast(nb::handle(PyTuple_GET_ITEM(item, 2)), places[g], false) ||
            !nb::try_cast(nb::handle(PyTuple_GET_ITEM(item, 3)), coefs[g], false) ||
            !small_int(PyTuple_GET_ITEM(item, 4), consts[g]))
            return nb::none();
        const int64_t width = static_cast<int64_t>(tables[g].shape(1));
        const size_t num_terms = places[g].shape(0);
        if (tables[g].shape(0) != indices.shape(0) || coefs[g].shape(0) != num_terms) return nb::none();
        for (size_t t = 0; t < num_terms; ++t)
            if (places[g].data()[t] < 0 || places[g].data()[t] >= width) return nb::none();
        for (size_t r = 0; r < indices.shape(0); ++r) {
            const int64_t i = indices.data()[r];
            if (i < 0 || i >= n || group_of[i] >= 0) return nb::none();
            group_of[i] = static_cast<int32_t>(g);
            row_of[i] = static_cast<int64_t>(r);
            const int is_logical = logical.data()[i] ? 1 : 0;
            num_detectors[is_logical] += 1;
            num_entries[is_logical] += num_terms;
        }
    }
    Linear packed[2];
    for (int k = 0; k < 2; ++k) {
        packed[k].offsets.reserve(num_detectors[k] + 1);
        packed[k].consts.reserve(num_detectors[k]);
        packed[k].cols.reserve(num_detectors[k]);
        packed[k].rows.reserve(num_entries[k]);
        packed[k].coefs.reserve(num_entries[k]);
    }
    int64_t column[2] = {0, 0};
    for (int64_t i = 0; i < n; ++i) {
        const int is_logical = logical.data()[i] ? 1 : 0;
        const int64_t col = column[is_logical]++;
        const int32_t g = group_of[i];
        if (g < 0) continue;
        Linear& out = packed[is_logical];
        const int64_t width = static_cast<int64_t>(tables[g].shape(1));
        const int64_t* row = tables[g].data() + row_of[i] * width;
        const size_t num_terms = places[g].shape(0);
        for (size_t t = 0; t < num_terms; ++t) {
            // A later group's import (Python code) can have changed the places since the first loop
            // checked them: each is checked again where it is read.
            const int64_t place = places[g].data()[t];
            if (place < 0 || place >= width) return nb::none();
            const int64_t a = row[place];
            if (a < 0 || a >= num_rows) return nb::none();
            out.rows.push_back(measurement_rows.data()[a]);
            out.coefs.push_back(coefs[g].data()[t]);
        }
        out.offsets.push_back(static_cast<int64_t>(out.rows.size()));
        out.consts.push_back(consts[g]);
        out.cols.push_back(col);
    }
    return finish_linear(packed);
}

nb::object lookup(nb::dict& dict, PyObject* key) {
    PyObject* value = PyDict_GetItemWithError(dict.ptr(), key);
    if (!value && PyErr_Occurred()) throw nb::python_error();
    return value ? nb::borrow(value) : nb::none();
}

struct Sum {
    nb::object resolution, function;
    int64_t needed, shift;
    std::vector<int64_t> args;
};

// Check the actual resolved form, including term order. A repeated argument
// can cancel modulo d, so recognizing '+' in the source would not suffice.
bool read_sum(Sum& sum, nb::object t, nb::dict& functions, nb::dict& forms, int64_t d, nb::dict& checked) {
    if (!PyTuple_CheckExact(t.ptr()) || PyTuple_GET_SIZE(t.ptr()) != 4) return false;
    sum.resolution = t;
    PyObject* source = PyTuple_GET_ITEM(t.ptr(), 0);
    PyObject* args = PyTuple_GET_ITEM(t.ptr(), 1);
    if (!PyUnicode_CheckExact(source) || !PyTuple_CheckExact(args) ||
        !small_int(PyTuple_GET_ITEM(t.ptr(), 2), sum.needed) || sum.needed < 1 ||
        !small_int(PyTuple_GET_ITEM(t.ptr(), 3), sum.shift) || (sum.shift != 0 && sum.shift != 1))
        return false;
    const Py_ssize_t width = PyTuple_GET_SIZE(args);
    sum.args.reserve(width);
    for (Py_ssize_t j = 0; j < width; ++j) {
        int64_t a;
        if (!small_int(PyTuple_GET_ITEM(args, j), a) || a < 0 || a >= sum.needed) return false;
        sum.args.push_back(a);
    }
    // Distinct record offsets often rewrite to the same source. Only the
    // function and its checked arity are common, not the bounds or indices.
    nb::object prior = lookup(checked, source);
    if (!prior.is_none()) {
        sum.function = nb::borrow(PyTuple_GET_ITEM(prior.ptr(), 0));
        return PyLong_AsSsize_t(PyTuple_GET_ITEM(prior.ptr(), 1)) == width;
    }
    nb::tuple key = nb::make_tuple(nb::borrow(source), d);
    sum.function = lookup(functions, key.ptr());
    if (!PyFunction_Check(sum.function.ptr())) return false;
    nb::object compiled = nb::getattr(sum.function, "compiled_from", nb::none());
    int64_t dimension, constant;
    if (!PyTuple_CheckExact(compiled.ptr()) || PyTuple_GET_SIZE(compiled.ptr()) != 2 ||
        !PyUnicode_CheckExact(PyTuple_GET_ITEM(compiled.ptr(), 0)) ||
        PyUnicode_Compare(source, PyTuple_GET_ITEM(compiled.ptr(), 0)) != 0 ||
        !small_int(PyTuple_GET_ITEM(compiled.ptr(), 1), dimension) || dimension != d)
        return false;
    nb::object form = lookup(forms, key.ptr());
    if (!PyTuple_CheckExact(form.ptr()) || PyTuple_GET_SIZE(form.ptr()) != 2 ||
        !small_int(PyTuple_GET_ITEM(form.ptr(), 0), constant) || constant != 0)
        return false;
    PyObject* terms = PyTuple_GET_ITEM(form.ptr(), 1);
    if (!PyDict_CheckExact(terms) || PyDict_GET_SIZE(terms) != width) return false;
    PyObject *index, *coef;
    Py_ssize_t pos = 0, next = 0;
    while (PyDict_Next(terms, &pos, &index, &coef)) {
        int64_t j, c;
        if (!small_int(index, j) || j != next++ || !small_int(coef, c) || c != 1) return false;
    }
    checked[nb::handle(source)] = nb::make_tuple(sum.function, width);
    return true;
}

// Frame-only: read the current params and record bounds at every occurrence.
// A miss leaves cache fills, errors and nonstandard dict lookups to the original path.
nb::object frame_sum_rows(PartsInt64 ends, PartsInt64 gates, nb::list params, PartsInt64 positions,
                          PartsInt64 seen, nb::dict templates, nb::dict functions, nb::dict forms,
                          int64_t d, PartsInt64 rows) {
    const size_t n = positions.shape(0), blocks = ends.shape(0);
    if (seen.shape(0) != n || gates.shape(0) != blocks) return nb::none();
    std::unordered_map<PyObject*, Sum> sums;
    nb::dict checked;
    Linear packed[2];
    nb::list ordered, labels;
    nb::str empty("");
    std::vector<uint8_t> logical(n);
    std::vector<int64_t> offsets{0}, arguments;
    size_t block = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t at = positions.data()[i];
        while (block < blocks && ends.data()[block] <= at) ++block;
        if (block >= blocks || at < (block ? ends.data()[block - 1] : 0) ||
            static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks)
            return nb::none();
        const int64_t gate = gates.data()[block];
        if (gate != 19 && gate != 20) return nb::none();
        logical[i] = gate == 20;
        PyObject* p = PyList_GET_ITEM(params.ptr(), block);
        if (!PyDict_CheckExact(p)) return nb::none();
        // Iteration cannot call a custom key's __eq__ before falling back.
        Py_ssize_t pos = 0;
        PyObject *key, *value, *expr = nullptr, *label = empty.ptr();
        while (PyDict_Next(p, &pos, &key, &value)) {
            if (!PyUnicode_CheckExact(key)) return nb::none();
            if (PyUnicode_CompareWithASCIIString(key, "expr") == 0) expr = value;
            else if (PyUnicode_CompareWithASCIIString(key, "label") == 0) label = value;
            else return nb::none();
        }
        if (!expr || !PyUnicode_CheckExact(expr)) return nb::none();
        nb::object held = nb::borrow(expr);
        labels.append(nb::borrow(label));
        nb::object t = lookup(templates, held.ptr());
        auto [it, inserted] = sums.try_emplace(t.ptr());
        if (inserted && !read_sum(it->second, t, functions, forms, d, checked)) return nb::none();
        const Sum& sum = it->second;
        const int64_t count = seen.data()[i];
        if (count < sum.needed) return nb::none();
        const int64_t shift = sum.shift ? count - sum.needed : 0;
        Linear& out = packed[logical[i]];
        for (int64_t a : sum.args) {
            const int64_t record = a + shift;  // 0 <= a < needed, so record < count
            if (static_cast<size_t>(record) >= rows.shape(0)) return nb::none();
            arguments.push_back(record);
            out.rows.push_back(rows.data()[record]);
        }
        offsets.push_back(static_cast<int64_t>(arguments.size()));
        out.offsets.push_back(static_cast<int64_t>(out.rows.size()));
        ordered.append(sum.function);
    }
    for (auto& out : packed) {
        out.coefs.assign(out.rows.size(), 1);
        out.consts.assign(out.offsets.size() - 1, 0);
        out.cols.resize(out.consts.size());
        for (size_t i = 0; i < out.cols.size(); ++i) out.cols[i] = static_cast<int64_t>(i);
    }
    const size_t count = packed[1].cols.size();
    return nb::make_tuple(ordered, ints(std::move(offsets)), ints(std::move(arguments)), labels,
                          numpy_bools(std::move(logical)), count, finish_linear(packed));
}

// The columns part of sdim.frame_events.EventModel.build, from the linear rows of its detectors
// and observables (det_form, obs_form: (offsets, rows, coefs, consts, cols) or None): (consts as
// uint8, rec_off, rec_cols), each record's columns being those it is read by an odd number of
// times, in increasing order.  None where build returns None (a form missing for a width, columns
// out of order, an even coefficient, a constant other than 0 and 1, a record out of range), and
// False where the forms are not consistent int64 arrays, which the Python code then reads itself.
nb::object event_model_columns(nb::handle det_form, nb::handle obs_form, int64_t n_det, int64_t n_obs,
                               int64_t num_records) {
    if (n_det < 0 || n_obs < 0 || num_records < 0) return nb::bool_(false);
    const int64_t ncols = n_det + n_obs;
    const int64_t scale = std::max<int64_t>(ncols, 1);
    std::vector<uint8_t> consts(static_cast<size_t>(ncols), 0);
    std::vector<int64_t> keys;
    const nb::handle forms[2] = {det_form, obs_form};
    const int64_t bases[2] = {0, n_det}, widths[2] = {n_det, n_obs};
    for (int k = 0; k < 2; ++k) {
        const int64_t width = widths[k];
        if (forms[k].is_none()) {
            if (width) return nb::none();
            continue;
        }
        if (!PyTuple_CheckExact(forms[k].ptr()) || PyTuple_GET_SIZE(forms[k].ptr()) != 5) return nb::bool_(false);
        PartsInt64 parts[5];
        for (int j = 0; j < 5; ++j)
            if (!nb::try_cast(nb::handle(PyTuple_GET_ITEM(forms[k].ptr(), j)), parts[j], false))
                return nb::bool_(false);
        const PartsInt64 &offsets = parts[0], &rows = parts[1], &coefs = parts[2], &cs = parts[3], &cols = parts[4];
        // The checks of build, in its order.
        if (static_cast<int64_t>(cols.shape(0)) != width) return nb::none();
        for (int64_t i = 0; i < width; ++i)
            if (cols.data()[i] != i) return nb::none();
        for (size_t i = 0; i < coefs.shape(0); ++i)
            if ((coefs.data()[i] & 1) == 0) return nb::none();
        for (size_t i = 0; i < cs.shape(0); ++i)
            if (cs.data()[i] != 0 && cs.data()[i] != 1) return nb::none();
        for (size_t i = 0; i < rows.shape(0); ++i)
            if (rows.data()[i] < 0 || rows.data()[i] >= num_records) return nb::none();
        // Shapes that NumPy would refuse or broadcast go to the Python code.
        if (static_cast<int64_t>(cs.shape(0)) != width || static_cast<int64_t>(offsets.shape(0)) != width + 1)
            return nb::bool_(false);
        int64_t terms = 0;
        for (int64_t i = 0; i < width; ++i) {
            const int64_t count = offsets.data()[i + 1] - offsets.data()[i];
            if (count < 0) return nb::bool_(false);
            terms += count;
        }
        if (terms != static_cast<int64_t>(rows.shape(0))) return nb::bool_(false);
        for (int64_t i = 0; i < width; ++i) consts[static_cast<size_t>(bases[k] + i)] = static_cast<uint8_t>(cs.data()[i]);
        size_t t = 0;
        for (int64_t i = 0; i < width; ++i) {
            const int64_t col = bases[k] + i;
            for (int64_t c = offsets.data()[i]; c < offsets.data()[i + 1]; ++c, ++t)
                keys.push_back(rows.data()[t] * scale + col);
        }
    }
    std::sort(keys.begin(), keys.end());
    std::vector<int64_t> rec_off(static_cast<size_t>(num_records) + 1, 0), rec_cols;
    for (size_t i = 0; i < keys.size();) {
        size_t j = i;
        while (j < keys.size() && keys[j] == keys[i]) ++j;
        if ((j - i) % 2 == 1) {
            const int64_t row = keys[i] / scale;
            rec_cols.push_back(keys[i] - row * scale);
            ++rec_off[static_cast<size_t>(row) + 1];
        }
        i = j;
    }
    for (size_t r = 0; r < static_cast<size_t>(num_records); ++r) rec_off[r + 1] += rec_off[r];
    return nb::make_tuple(numpy_array<uint8_t>(std::move(consts)), ints(std::move(rec_off)), ints(std::move(rec_cols)));
}

using PartsInt32 = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The rest of EventModel.build after its analysis: (comp_off, comp_cols as int32, runs_before,
// run_rows) from the components (comp_start, comp_end, 4 per gate) written into cols, and the draw
// order of a block from the plan's op, zf and z_live0.  None where a gate's record would hold more
// than max_ends columns (build returns None), False where the components do not lie inside cols.
nb::object event_model_layout(PartsInt64 comp_start, PartsInt64 comp_end, PartsInt32 cols, PartsInt64 op,
                              PartsInt64 zf, PartsBool z_live0, int64_t num_gates, int64_t max_ends, int64_t z_a,
                              int64_t m, int64_t m_x, int64_t reset, int64_t noise1, int64_t noise2) {
    const size_t components = comp_start.shape(0);
    if (num_gates < 0 || comp_end.shape(0) != components || components != static_cast<size_t>(4 * num_gates) ||
        zf.shape(0) != op.shape(0))
        return nb::bool_(false);
    std::vector<int64_t> comp_off(components + 1, 0);
    for (size_t k = 0; k < components; ++k) {
        const int64_t start = comp_start.data()[k], length = comp_end.data()[k] - start;
        if (length < 0 || start < 0 || start + length > static_cast<int64_t>(cols.shape(0))) return nb::bool_(false);
        comp_off[k + 1] = comp_off[k] + length;
    }
    for (int64_t g = 0; g < num_gates; ++g)
        if (comp_off[static_cast<size_t>(4 * g + 4)] - comp_off[static_cast<size_t>(4 * g)] > max_ends)
            return nb::none();
    RawArray<int32_t> comp_cols(static_cast<size_t>(comp_off[components]));
    for (size_t k = 0; k < components; ++k)
        std::copy(cols.data() + comp_start.data()[k], cols.data() + comp_end.data()[k],
                  comp_cols.data.get() + comp_off[k]);
    // The draws of a block: the live initial Z rows (fills), then the fills and noise gates in op order.
    std::vector<uint8_t> is_fill;
    for (size_t q = 0; q < z_live0.shape(0); ++q)
        if (z_live0.data()[q]) is_fill.push_back(1);
    for (size_t i = 0; i < op.shape(0); ++i) {
        const int64_t o = op.data()[i];
        const bool fill = o == m_x || ((o == m || o == reset) && (zf.data()[i] & z_a) != 0);
        if (fill)
            is_fill.push_back(1);
        else if (o == noise1 || o == noise2)
            is_fill.push_back(0);
    }
    std::vector<int64_t> run_rows, runs_before;
    int64_t runs = 0;
    for (size_t i = 0; i < is_fill.size(); ++i) {
        if (is_fill[i]) {
            if (i == 0 || !is_fill[i - 1]) {
                ++runs;
                run_rows.push_back(0);
            }
            ++run_rows.back();
        } else {
            runs_before.push_back(runs);
        }
    }
    const size_t total = static_cast<size_t>(comp_off[components]);
    return nb::make_tuple(ints(std::move(comp_off)), numpy_array<int32_t>(std::move(comp_cols), total),
                          ints(std::move(runs_before)), ints(std::move(run_rows)));
}

}  // namespace

void bind_frame_detectors(nb::module_& m) {
    m.def("frame_sum_rows", &frame_sum_rows, "ends"_a.noconvert(), "gates"_a.noconvert(), "params"_a,
          "positions"_a.noconvert(), "seen"_a.noconvert(), "templates"_a, "functions"_a, "forms"_a,
          "d"_a, "rows"_a.noconvert());
    m.def("store_frame_detectors", &store_frame_detectors, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "params"_a, "detector_at"_a.noconvert(), "detector_seen"_a.noconvert(), "record_templates"_a,
          "compiled_detectors"_a, "dimension"_a, "program_dimension"_a, "measurement_rows"_a.noconvert(),
          "linear_form"_a);
    m.def("linear_groups", &linear_groups, "logical"_a.noconvert(), "groups"_a, "measurement_rows"_a.noconvert());
    m.def("event_model_columns", &event_model_columns, "det_form"_a.none(), "obs_form"_a.none(), "n_det"_a, "n_obs"_a,
          "num_records"_a);
    m.def("event_model_layout", &event_model_layout, "comp_start"_a.noconvert(), "comp_end"_a.noconvert(),
          "cols"_a.noconvert(), "op"_a.noconvert(), "zf"_a.noconvert(), "z_live0"_a.noconvert(), "num_gates"_a,
          "max_ends"_a, "z_a"_a, "m"_a, "m_x"_a, "reset"_a, "noise1"_a, "noise2"_a);
}

}  // namespace sdim_native
