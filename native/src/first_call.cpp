// First-call set-up of the samplers on a circuit built by add_gate / add_gates: the passes that
// read the blocks of a circuit's _OperationStore (sdim/circuit.py) once, in C++ instead of a
// Python loop per block.  Each gives exactly what the Python code it replaces gives, and returns
// None where that code would take another path.
#include "compile.hpp"
#include "numpy_out.hpp"
#include "dem_parts.hpp"
#include "frame_parts.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

nb::object ints(std::vector<int64_t>&& values) { return numpy_array<int64_t>(std::move(values)); }

// An item as array("q").append stores it: through __index__, with OverflowError and TypeError
// meaning "no arrays" (false) and any other error raised.
bool as_int64(PyObject* item, int64_t& out) {
    if (PyLong_CheckExact(item)) {
#if PY_VERSION_HEX >= 0x030C0000 && !defined(Py_LIMITED_API)
        // A compact int (one digit) is read in place, as PyLong_AsLongLongAndOverflow reads it.
        if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(item))) {
            out = static_cast<int64_t>(PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(item)));
            return true;
        }
#endif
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
bool extend(PyObject* values, std::vector<int64_t>& out, bool plain_only = false) {
    if (PyList_CheckExact(values) || PyTuple_CheckExact(values)) {
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(values);
        PyObject** items = PySequence_Fast_ITEMS(values);
        for (Py_ssize_t i = 0; i < n; ++i) {
            int64_t v;
            if ((plain_only && !PyLong_CheckExact(items[i])) || !as_int64(items[i], v)) return false;
            out.push_back(v);
        }
        return true;
    }
    if (plain_only) return false;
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

}  // namespace

// A speculative read must not invoke custom iterators or __index__ twice on fallback.
nb::object store_columns(nb::list blocks, Py_ssize_t count, std::vector<int64_t>& ends,
                         std::vector<int64_t>& gate_ids, std::vector<int64_t>& kinds,
                         std::vector<int64_t>& qudits, std::vector<int64_t>& targets, bool plain_only) {
    if (count < 0 || count > PyList_GET_SIZE(blocks.ptr())) throw nb::value_error("count out of range");
    ends.reserve(count);
    gate_ids.reserve(count);
    kinds.reserve(count);
    {
        // Room for the indices of blocks whose lists or tuples tell their length without Python code
        // (a hint only: the loop below reads every block as before).
        size_t room = 0;
        for (Py_ssize_t b = 0; b < count; ++b) {
            PyObject* block = PyList_GET_ITEM(blocks.ptr(), b);
            if (!PyTuple_CheckExact(block) || PyTuple_GET_SIZE(block) < 2) continue;
            PyObject* controls = PyTuple_GET_ITEM(block, 0);
            if (PyList_CheckExact(controls) || PyTuple_CheckExact(controls))
                room += static_cast<size_t>(PySequence_Fast_GET_SIZE(controls));
            if (plain_only && room > 256) return nb::none();
        }
        qudits.reserve(room);
        targets.reserve(room);
    }
    nb::object params = nb::steal(PyList_New(count));
    if (!params.is_valid()) throw nb::python_error();
    int64_t size = 0;
    for (Py_ssize_t b = 0; b < count; ++b) {
        // len(), iteration and __index__ below run Python code, which can change `blocks`: its length is
        // checked again for each block, and the block is held.
        if (count > PyList_GET_SIZE(blocks.ptr())) throw nb::value_error("count out of range");
        nb::object held = nb::borrow(PyList_GET_ITEM(blocks.ptr(), b));
        PyObject* block = held.ptr();
        if (!PyTuple_CheckExact(block) || PyTuple_GET_SIZE(block) < 5) throw nb::type_error("not a store block");
        PyObject* controls = PyTuple_GET_ITEM(block, 0);
        PyObject* block_targets = PyTuple_GET_ITEM(block, 1);
        if (plain_only && ((!PyList_CheckExact(controls) && !PyTuple_CheckExact(controls)) ||
                           !PyLong_CheckExact(PyTuple_GET_ITEM(block, 2)) ||
                           !PyLong_CheckExact(PyTuple_GET_ITEM(block, 3)))) return nb::none();
        const Py_ssize_t n = PyObject_Length(controls);
        if (n < 0) throw nb::python_error();
        int64_t gate_id, kind;
        if (!as_int64(PyTuple_GET_ITEM(block, 2), gate_id) || !as_int64(PyTuple_GET_ITEM(block, 3), kind))
            return nb::none();
        gate_ids.push_back(gate_id);
        kinds.push_back(kind);
        PyObject* param = PyTuple_GET_ITEM(block, 4);
        if (plain_only) {
            // Parameter lookup and table conversion can run user code. Do
            // neither speculatively, even when a later block causes fallback.
            if (!PyDict_CheckExact(param)) return nb::none();
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(param, &pos, &key, &value)) {
                if (!PyUnicode_CheckExact(key) || !plain_value(value)) return nb::none();
            }
        }
        Py_INCREF(param);
        PyList_SET_ITEM(params.ptr(), b, param);
        if (kind & 1) {
            if (!extend(controls, qudits, plain_only)) return nb::none();
        } else {
            qudits.push_back(0);
        }
        if (kind & 2) {
            if (!extend(block_targets, targets, plain_only)) return nb::none();
        } else {
            targets.insert(targets.end(), static_cast<size_t>(n), 0);
        }
        size += n;
        ends.push_back(size);
    }
    return params;
}

namespace {
// _OperationStore.block_arrays on the first `count` blocks, or None for unsupported indices.
nb::object store_block_arrays(nb::list blocks, Py_ssize_t count) {
    std::vector<int64_t> ends, gate_ids, kinds, qudits, targets;
    nb::object params = store_columns(blocks, count, ends, gate_ids, kinds, qudits, targets, false);
    if (params.is_none()) return params;
    const int64_t size = ends.empty() ? 0 : ends.back();
    nb::object ends_list = nb::steal(PyList_New(count));
    if (!ends_list.is_valid()) throw nb::python_error();
    for (Py_ssize_t b = 0; b < count; ++b) {
        PyObject* e = PyLong_FromLongLong(ends[static_cast<size_t>(b)]);
        if (e == nullptr) throw nb::python_error();
        PyList_SET_ITEM(ends_list.ptr(), b, e);
    }
    return nb::make_tuple(ints(std::move(ends)), ints(std::move(gate_ids)), ints(std::move(kinds)), params,
                          nb::int_(size), ints(std::move(qudits)), ints(std::move(targets)), ends_list);
}

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstBoolVector = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutInt64Matrix = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>;

}  // namespace

namespace {

// store_runner_program's rows into data (count * 5 values), and with stats its scan of them.  False
// when the arrays do not match.
bool runner_rows(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds, ConstInt64Vector qudits,
                 ConstInt64Vector targets, int64_t n, int64_t d, ConstInt64Vector one_table, ConstInt64Vector two_table,
                 ConstBoolVector annotation_table, ConstBoolVector pauli_table, ConstInt64Vector pauli_a,
                 ConstInt64Vector pauli_b, int64_t skip_code, int64_t* data, RunnerStats* stats) {
    const size_t blocks = ends.shape(0);
    const size_t size = one_table.shape(0);
    const size_t count = blocks ? static_cast<size_t>(ends.data()[blocks - 1]) : 0;
    size_t start = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.data()[b]);
        if (end < start || end > count) return false;
        const int64_t g = gate_ids.data()[b];
        const bool qn = !(kinds.data()[b] & 1), tn = !(kinds.data()[b] & 2);
        const bool known = g >= 0 && static_cast<uint64_t>(g) < size;
        for (size_t i = start; i < end; ++i) {
            int64_t* row = data + 5 * i;
            row[0] = -1;
            row[1] = row[2] = row[3] = row[4] = 0;
            if (known) {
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
            if (stats == nullptr) continue;
            const int64_t code = row[0];
            if (code < 0) {
                stats->negative = true;
            } else if (code == stats->measure || code == stats->measure_x || code == stats->reset) {
                ++stats->measuring;
                const size_t slot = static_cast<size_t>(row[1]);    // a qudit in range, or 0
                if (slot >= stats->per_qudit.size()) stats->per_qudit.resize(slot + 1, 0);
                stats->max_rounds = std::max(stats->max_rounds, ++stats->per_qudit[slot]);
            }
        }
        start = end;
    }
    return true;
}

bool runner_arrays_match(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds,
                         ConstInt64Vector qudits, ConstInt64Vector targets, int64_t d, ConstInt64Vector one_table,
                         ConstInt64Vector two_table, ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                         ConstInt64Vector pauli_a, ConstInt64Vector pauli_b) {
    const size_t blocks = ends.shape(0);
    const size_t size = one_table.shape(0);
    const size_t count = blocks ? static_cast<size_t>(ends.data()[blocks - 1]) : 0;
    return !(d < 1 || gate_ids.shape(0) != blocks || kinds.shape(0) != blocks || qudits.shape(0) != count ||
             targets.shape(0) != count || two_table.shape(0) != size || annotation_table.shape(0) != size ||
             pauli_table.shape(0) != size || pauli_a.shape(0) != size || pauli_b.shape(0) != size);
}

}  // namespace

// runner_codes (frame_prep.cpp) on the block arrays of a store, as TableauRunner.compile calls it on
// the store's fields: the (count, 5) program of (code, qudit, target, a, b) rows, code -1 where the
// operation goes one at a time.  None when the arrays do not match.
nb::object store_runner_program(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds,
                                ConstInt64Vector qudits, ConstInt64Vector targets, int64_t n, int64_t d,
                                ConstInt64Vector one_table, ConstInt64Vector two_table,
                                ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                                ConstInt64Vector pauli_a, ConstInt64Vector pauli_b, int64_t skip_code) {
    RunnerStats* none = nullptr;
    return store_runner_program_scan(ends, gate_ids, kinds, qudits, targets, n, d, one_table, two_table,
                                     annotation_table, pauli_table, pauli_a, pauli_b, skip_code, none);
}

nb::object store_runner_program_scan(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds,
                                     ConstInt64Vector qudits, ConstInt64Vector targets, int64_t n, int64_t d,
                                     ConstInt64Vector one_table, ConstInt64Vector two_table,
                                     ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                                     ConstInt64Vector pauli_a, ConstInt64Vector pauli_b, int64_t skip_code,
                                     RunnerStats* stats) {
    if (!runner_arrays_match(ends, gate_ids, kinds, qudits, targets, d, one_table, two_table, annotation_table,
                             pauli_table, pauli_a, pauli_b))
        return nb::none();
    const size_t blocks = ends.shape(0);
    const size_t count = blocks ? static_cast<size_t>(ends.data()[blocks - 1]) : 0;
    auto* data = new int64_t[count * 5 + 1];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    if (!runner_rows(ends, gate_ids, kinds, qudits, targets, n, d, one_table, two_table, annotation_table,
                     pauli_table, pauli_a, pauli_b, skip_code, data, stats))
        return nb::none();
    return numpy_wrap<int64_t>(data, count, 5, owner);
}

namespace {


using OutDouble = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

nb::object doubles(std::vector<double>&& values) { return numpy_array<double>(std::move(values)); }

// dict.get(key) of an exact dict, borrowed, or nullptr when absent.  Errors are raised.
PyObject* dict_get(PyObject* dict, PyObject* key) {
    PyObject* value = PyDict_GetItemWithError(dict, key);
    if (value == nullptr && PyErr_Occurred()) throw nb::python_error();
    return value;
}

// float(value) for an exact float or int, else false (the caller's Python path takes it).
bool exact_float(PyObject* value, double& out) {
    if (PyFloat_CheckExact(value)) {
        out = PyFloat_AS_DOUBLE(value);
        return true;
    }
    if (PyLong_CheckExact(value)) {
        out = PyLong_AsDouble(value);
        if (out == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return true;
    }
    return false;
}

uint64_t gcd(uint64_t a, uint64_t b) {
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

struct IrKeys {
    nb::object pauli_probs = nb::str("pauli_probs"), noise_channel = nb::str("noise_channel"),
               channel = nb::str("channel"), prob = nb::str("prob"), prob_dist = nb::str("prob_dist"),
               a = nb::str("a"), scalar = nb::str("scalar"), d = nb::str("d"), f = nb::str("f"), p = nb::str("p");
};

// Program._build_ir with lazy noise (sample_noise=False) on one circuit held as a store, from the
// store's block arrays, up to its detectors: the IR rows as a (rows, 4) int64 array, the
// (kind, mode, log_q) columns of the noise rows (the other three are -1, -1, 0), the positions of
// the detectors and observables with the measurements before each, and the number of
// measurements.  `probability_mode` is program._event_probability_mode.  None wherever the Python
// build takes another path or raises: an index equal to _NO_QUDIT, a pauli_probs or prob_dist
// noise gate, params other than an exact dict, a probability other than an exact float or int, an
// invalid noise channel or MUL scalar, or a dimension outside int64, and when params changes while it
// is read (probability_mode is Python code).  It raises nothing of its own,
// so the Python build then raises its errors in its order.  With `tables_unread` (a caller that
// reads neither the noise columns nor the noise rows, and has checked the noise params itself:
// sdim.dem's dem_compile_store), a pauli_probs noise gate gives its row with kind -1 and mode 0.
// With a `table_row` callback (sdim.program._TableRows), a pauli_probs noise gate gives the row
// that table_row(table, 1 for N1 or 2 for N2) returns as (kind, mode, log_q, table offset, table
// size); a result of another form (None where the Python build would raise) gives None.

// Whether two pauli_probs tables are equal in the stored form's terms (see sdim.pauli_channel): exact
// dicts of the same size whose items, in order, are exact tuples of the same length with entries
// that are exact ints or exact strs, equal one by one, and exact floats with the same bits.  Then
// table_row gives both the same row (sdim.program._TableRows keys its samplers by such items), so
// store_ir reuses the row of the table before instead of calling it again.  The same dict twice is
// equal at once: table_row gives one dict the same row all through a build (_TableRows keeps its
// rows by id).  Entries that are the same object (small ints, interned strs) are equal at once too.
bool same_stored_table(PyObject* a, PyObject* b) {
    if (a == nullptr || b == nullptr || !PyDict_CheckExact(a) || !PyDict_CheckExact(b)) return false;
    if (a == b) return true;
    if (PyDict_GET_SIZE(a) != PyDict_GET_SIZE(b)) return false;
    Py_ssize_t pa = 0, pb = 0;
    PyObject *ka, *va, *kb, *vb;
    while (PyDict_Next(a, &pa, &ka, &va)) {
        if (!PyDict_Next(b, &pb, &kb, &vb)) return false;
        if (!PyFloat_CheckExact(va) || !PyFloat_CheckExact(vb)) return false;
        const double x = PyFloat_AS_DOUBLE(va), y = PyFloat_AS_DOUBLE(vb);
        if (std::memcmp(&x, &y, sizeof x) != 0) return false;
        if (!PyTuple_CheckExact(ka) || !PyTuple_CheckExact(kb) || PyTuple_GET_SIZE(ka) != PyTuple_GET_SIZE(kb))
            return false;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(ka); ++i) {
            PyObject* ea = PyTuple_GET_ITEM(ka, i);
            PyObject* eb = PyTuple_GET_ITEM(kb, i);
            if (ea == eb && (PyLong_CheckExact(ea) || PyUnicode_CheckExact(ea))) continue;
            if (PyLong_CheckExact(ea) && PyLong_CheckExact(eb)) {
                const int c = PyObject_RichCompareBool(ea, eb, Py_EQ);
                if (c != 1) {
                    if (c < 0) PyErr_Clear();
                    return false;
                }
            } else if (PyUnicode_CheckExact(ea) && PyUnicode_CheckExact(eb)) {
                if (PyUnicode_Compare(ea, eb) != 0) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    return true;
}

// One int64 of a table_row result; false for anything but an int in range.
bool exact_int64(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    const long long x = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (x == -1 && PyErr_Occurred()) throw nb::python_error();
    if (overflow) return false;
    out = static_cast<int64_t>(x);
    return true;
}
}  // namespace

bool store_ir_core(I64Span ends, I64Span gate_ids, I64Span kinds, PyObject* params, I64Span qudits, I64Span targets,
                   int64_t num_qudits, nb::handle dimension, nb::handle probability_mode, StoreIr& out,
                   bool tables_unread, nb::handle table_row, bool reuse_table_rows, FrameOperands* frame) {
    static IrKeys* keys = new IrKeys();
    const size_t blocks = ends.n;
    const size_t count = blocks ? static_cast<size_t>(ends.p[blocks - 1]) : 0;
    if (gate_ids.n != blocks || kinds.n != blocks || !PyList_CheckExact(params) ||
        static_cast<size_t>(PyList_GET_SIZE(params)) != blocks || qudits.n != count || targets.n != count)
        return false;
    constexpr int64_t no_qudit = -(int64_t(1) << 62);
    for (size_t i = 0; i < count; ++i)
        if (qudits.p[i] == no_qudit || targets.p[i] == no_qudit) return false;
    int overflow = 0;
    const long long d = PyLong_AsLongLongAndOverflow(dimension.ptr(), &overflow);
    if (d == -1 && PyErr_Occurred()) throw nb::python_error();
    if (overflow || d < 1) return false;

    std::vector<int64_t>& ir = out.ir;
    std::vector<int64_t>& noise_kind = out.noise_kind;
    std::vector<int64_t>& noise_mode = out.noise_mode;
    std::vector<int64_t>& detector_at = out.detector_at;
    std::vector<int64_t>& detector_seen = out.detector_seen;
    std::vector<double>& noise_log_q = out.noise_log_q;
    ir.clear(); noise_kind.clear(); noise_mode.clear(); detector_at.clear(); detector_seen.clear(); noise_log_q.clear();
    std::vector<int64_t>& noise_table_offset = out.noise_table_offset;
    std::vector<int64_t>& noise_table_size = out.noise_table_size;
    noise_table_offset.clear(); noise_table_size.clear();
    const bool read_tables = table_row.is_valid() && !table_row.is_none() && !tables_unread;
    // Arbitrary callbacks can return different rows or raise on a later equal table.
    nb::object last_table;
    int64_t last_kind = 0, last_mode = 0, last_offset = -1, last_size = 0;
    double last_log_q = 0.0;
    bool last_kind_n1 = false;
    ir.reserve(frame ? count : 4 * count);
    if (frame) {
        frame->qudit.clear();
        frame->target.clear();
        frame->scalar.clear();
        frame->qudit.reserve(count);
        frame->target.reserve(count);
    }
    // (mode, log_q) per probability, by bits, as the build's probability_modes does by value.
    std::vector<std::pair<uint64_t, std::pair<int64_t, double>>> modes;
    auto mode_of = [&](double probability, int64_t& mode, double& log_q) -> bool {
        uint64_t bits;
        std::memcpy(&bits, &probability, sizeof bits);
        for (auto& known : modes)
            if (known.first == bits) {
                mode = known.second.first;
                log_q = known.second.second;
                return true;
            }
        if (probability_mode.is_none()) {
            mode = 0;
            log_q = 0.0;
            return true;
        }
        nb::object result = probability_mode(nb::float_(probability));
        if (!PyTuple_CheckExact(result.ptr()) || PyTuple_GET_SIZE(result.ptr()) != 2) return false;
        PyObject* m = PyTuple_GET_ITEM(result.ptr(), 0);
        PyObject* q = PyTuple_GET_ITEM(result.ptr(), 1);
        if (!PyLong_CheckExact(m) || !PyFloat_CheckExact(q)) return false;
        mode = PyLong_AsLongLong(m);
        if (mode == -1 && PyErr_Occurred()) throw nb::python_error();
        log_q = PyFloat_AS_DOUBLE(q);
        modes.push_back({bits, {mode, log_q}});
        return true;
    };

    int64_t measured = 0;
    size_t start = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.p[b]);
        if (end < start || end > count) return false;
        const int64_t g = gate_ids.p[b];
        const int64_t kind = kinds.p[b];
        // probability_mode and the lookups below (a key's __eq__) run Python code, which can change
        // params and its dicts: read it again each block and hold the dict while it is read.
        if (PyList_GET_SIZE(params) != static_cast<Py_ssize_t>(blocks)) return false;
        PyObject* block_params = PyList_GET_ITEM(params, b);
        nb::object hold_params = nb::borrow(block_params);
        int64_t scalar = -1, row_kind = 0, row_mode = 0, row_offset = -1, row_size = 0;
        double row_log_q = 0.0;
        if (g == 17 || g == 18 || g == 22) {
            if (!PyDict_CheckExact(block_params)) return false;
        }
        PyObject* table = (g == 17 || g == 18) ? dict_get(block_params, keys->pauli_probs.ptr()) : nullptr;
        if (table != nullptr && table != Py_None) {
            if (tables_unread) {
                row_kind = -1;
            } else if (last_table.is_valid() && (g == 17) == (last_kind_n1) &&
                       same_stored_table(table, last_table.ptr())) {
                row_kind = last_kind;
                row_mode = last_mode;
                row_log_q = last_log_q;
                row_offset = last_offset;
                row_size = last_size;
            } else if (read_tables) {
                // table_row is Python code: hold the table while it runs, then read params again.
                nb::object hold_table = nb::borrow(table);
                nb::object row = table_row(hold_table, nb::int_(g == 17 ? 1 : 2));
                PyObject* r = row.ptr();
                if (!PyTuple_CheckExact(r) || PyTuple_GET_SIZE(r) != 5) return false;
                PyObject* log_q = PyTuple_GET_ITEM(r, 2);
                if (!exact_int64(PyTuple_GET_ITEM(r, 0), row_kind) || !exact_int64(PyTuple_GET_ITEM(r, 1), row_mode) ||
                    !PyFloat_CheckExact(log_q) || !exact_int64(PyTuple_GET_ITEM(r, 3), row_offset) ||
                    !exact_int64(PyTuple_GET_ITEM(r, 4), row_size))
                    return false;
                row_log_q = PyFloat_AS_DOUBLE(log_q);
                if (reuse_table_rows) {
                    last_table = hold_table;
                    last_kind_n1 = g == 17;
                    last_kind = row_kind;
                    last_mode = row_mode;
                    last_log_q = row_log_q;
                    last_offset = row_offset;
                    last_size = row_size;
                }
            } else {
                return false;
            }
        } else if (g == 17 || g == 18) {
            double probability = 0.0;
            if (g == 17) {
                PyObject* channel = dict_get(block_params, keys->noise_channel.ptr());
                if (channel == nullptr) channel = dict_get(block_params, keys->channel.ptr());
                if (channel == nullptr) channel = keys->d.ptr();
                if (!PyUnicode_CheckExact(channel)) return false;
                if (PyUnicode_Compare(channel, keys->d.ptr()) == 0) row_kind = 0;
                else if (PyUnicode_Compare(channel, keys->f.ptr()) == 0) row_kind = 1;
                else if (PyUnicode_Compare(channel, keys->p.ptr()) == 0) row_kind = 2;
                else return false;
                PyObject* value = dict_get(block_params, keys->prob.ptr());
                if (value == nullptr || !exact_float(value, probability)) return false;
            } else {
                PyObject* distribution = dict_get(block_params, keys->prob_dist.ptr());
                if (distribution != nullptr && distribution != Py_None) return false;
                row_kind = 3;
                PyObject* value = dict_get(block_params, keys->prob.ptr());
                if (value != nullptr && !exact_float(value, probability)) return false;
            }
            if (!mode_of(probability, row_mode, row_log_q)) return false;
        } else if (g == 22) {
            PyObject* value = dict_get(block_params, keys->a.ptr());
            if (value == nullptr) value = dict_get(block_params, keys->scalar.ptr());
            if (value == nullptr || !PyLong_CheckExact(value)) return false;
            nb::object reduced = nb::steal(PyNumber_Remainder(value, dimension.ptr()));
            if (!reduced.is_valid()) throw nb::python_error();
            scalar = PyLong_AsLongLong(reduced.ptr());
            if (scalar == -1 && PyErr_Occurred()) throw nb::python_error();
            if (gcd(static_cast<uint64_t>(scalar), static_cast<uint64_t>(d)) != 1) return false;
        }
        for (size_t i = start; i < end; ++i) {
            if (g == 19 || g == 20) {
                detector_at.push_back(static_cast<int64_t>(i));
                detector_seen.push_back(measured);
            } else if (g == 17 || g == 18) {
                noise_kind.push_back(row_kind);
                noise_mode.push_back(row_mode);
                noise_log_q.push_back(row_log_q);
                if (read_tables) {
                    noise_table_offset.push_back(row_offset);
                    noise_table_size.push_back(row_size);
                }
            } else if (g == 14 || g == 15) {
                ++measured;
            }
            if (g == 0) continue;
            int64_t q = -1, t = -1;
            if (kind & 1) {
                q = qudits.p[i];
                if (q < 0 && q >= -num_qudits) q += num_qudits;
            }
            if (kind & 2) {
                t = targets.p[i];
                if (t < 0 && t >= -num_qudits) t += num_qudits;
            }
            ir.push_back(g);
            if (frame) {
                frame->qudit.push_back(q);
                frame->target.push_back(t);
                if (g == 22) {
                    // A callback can introduce a MUL after runner validation.
                    if (frame->scalar.empty()) frame->scalar.resize(count);
                    frame->scalar[ir.size() - 1] = scalar;
                }
            } else {
                ir.push_back(q);
                ir.push_back(t);
                ir.push_back(scalar);
            }
        }
        start = end;
    }
    out.measured = measured;
    return true;
}

nb::object store_ir(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds, nb::list params,
                    ConstInt64Vector qudits, ConstInt64Vector targets, int64_t num_qudits, nb::handle dimension,
                    nb::handle probability_mode, nb::handle table_row, bool reuse_table_rows) {
    StoreIr out;
    if (!store_ir_core(span(ends), span(gate_ids), span(kinds), params.ptr(), span(qudits), span(targets), num_qudits,
                       dimension, probability_mode, out, false, table_row, reuse_table_rows))
        return nb::none();
    const size_t rows = out.ir.size() / 4;
    nb::object ir_array = numpy_array<int64_t>(std::move(out.ir), rows, 4);
    if (table_row.is_valid() && !table_row.is_none())
        return nb::make_tuple(ir_array, ints(std::move(out.noise_kind)), ints(std::move(out.noise_mode)),
                              doubles(std::move(out.noise_log_q)), ints(std::move(out.detector_at)),
                              ints(std::move(out.detector_seen)), nb::int_(out.measured),
                              ints(std::move(out.noise_table_offset)), ints(std::move(out.noise_table_size)));
    return nb::make_tuple(ir_array, ints(std::move(out.noise_kind)), ints(std::move(out.noise_mode)),
                          doubles(std::move(out.noise_log_q)), ints(std::move(out.detector_at)),
                          ints(std::move(out.detector_seen)), nb::int_(out.measured));
}

namespace {

using OutBool = nb::ndarray<nb::numpy, bool, nb::ndim<1>>;

// The arrays of sdim.frame_packed.PackedFrameShots._make_layout up to its sizes, from the plan's
// op, zf, z_live0 and pa: (live_qudits, live_slots, fill_slot, draw_fill, draw_arg, draw_op,
// num_slots).  None when the lengths do not match.
nb::object packed_layout(ConstInt64Vector op, ConstInt64Vector zf, ConstBoolVector z_live0, ConstInt64Vector pa,
                         int64_t z_a) {
    const size_t count = op.shape(0);
    if (zf.shape(0) != count || pa.shape(0) != count) return nb::none();
    std::vector<int64_t> live, live_slots, fill_slot(count, -1), draw_arg, draw_op;
    for (size_t i = 0; i < z_live0.shape(0); ++i)
        if (z_live0.data()[i]) live.push_back(static_cast<int64_t>(i));
    const int64_t num_live = static_cast<int64_t>(live.size());
    int64_t slot = num_live;
    size_t drawn = live.size();
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = op.data()[i];
        if (o == 15 || ((o == 14 || o == 16) && (zf.data()[i] & z_a) != 0)) {
            fill_slot[i] = slot++;
            ++drawn;
        } else if (o == 17 || o == 18) {
            ++drawn;
        }
    }
    auto* fill = new bool[drawn];
    nb::capsule fill_owner(fill, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
    draw_arg.reserve(drawn);
    draw_op.reserve(drawn);
    for (int64_t j = 0; j < num_live; ++j) {
        live_slots.push_back(j);
        fill[j] = true;
        draw_arg.push_back(j);
        draw_op.push_back(0);
    }
    size_t k = live.size();
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = op.data()[i];
        const bool is_fill = fill_slot[i] >= 0;
        if (!is_fill && o != 17 && o != 18) continue;
        fill[k++] = is_fill;
        draw_arg.push_back(is_fill ? fill_slot[i] : pa.data()[i]);
        draw_op.push_back(static_cast<int64_t>(i));
    }
    nb::object draw_fill = numpy_wrap<bool>(fill, drawn, 0, fill_owner);
    return nb::make_tuple(ints(std::move(live)), ints(std::move(live_slots)), ints(std::move(fill_slot)), draw_fill,
                          ints(std::move(draw_arg)), ints(std::move(draw_op)), nb::int_(slot));
}

}  // namespace

// sdim.circuit._OperationStore.fields from the block arrays in one pass: (gate ids, qudit indices,
// target indices, qudit is None, target is None) per operation, new arrays.  None unless the ends
// increase to the length of qudits and targets.
nb::object store_fields(ConstInt64Vector ends, ConstInt64Vector gate_ids, ConstInt64Vector kinds,
                        ConstInt64Vector qudits, ConstInt64Vector targets) {
    const size_t blocks = ends.shape(0);
    const size_t count = qudits.shape(0);
    if (gate_ids.shape(0) != blocks || kinds.shape(0) != blocks || targets.shape(0) != count) return nb::none();
    int64_t last = 0;
    for (size_t b = 0; b < blocks; ++b) {
        if (ends.data()[b] < last) return nb::none();
        last = ends.data()[b];
    }
    if (static_cast<size_t>(last) != count) return nb::none();
    std::vector<int64_t> gid(count), qudit(qudits.data(), qudits.data() + count),
        target(targets.data(), targets.data() + count);
    auto* none = new bool[2 * count + 1];
    nb::capsule owner(none, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
    size_t start = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.data()[b]);
        const int64_t g = gate_ids.data()[b];
        const int64_t k = kinds.data()[b];
        for (size_t i = start; i < end; ++i) {
            gid[i] = g;
            none[i] = (k & 1) == 0;
            none[count + i] = (k & 2) == 0;
        }
        start = end;
    }
    nb::object qudit_none = numpy_wrap<bool>(none, count, 0, owner);
    nb::object target_none = numpy_wrap<bool>(none + count, count, 0, owner);
    return nb::make_tuple(ints(std::move(gid)), ints(std::move(qudit)), ints(std::move(target)), qudit_none,
                          target_none);
}

// The loop of sdim.dem._store_coefficients over the detectors and observables at detector_at
// (sorted operation positions) of a store: `resolve(expr)` gives, once per expression,
// None (no fast path), (records needed, the reason its function is not affine), or (records
// needed, shifted, records, coefficients) with its merged non-zero terms.  Returns (num detectors, num
// observables, detector labels, observable labels, records, targets, coefficients, first error)
// with targets counting the detectors and then the observables and first error None or
// (is observable, index, label, reason); None, with nothing else done, where the Python loop
// returns None or a label is not a str.
bool store_terms_core(I64Span ends, I64Span gate_ids, PyObject* params, I64Span detector_at, I64Span detector_seen,
                      nb::handle resolve, StoreTerms& result) {
    const size_t blocks = ends.n;
    const size_t n = detector_at.n;
    if (gate_ids.n != blocks || !PyList_CheckExact(params) || static_cast<size_t>(PyList_GET_SIZE(params)) != blocks ||
        detector_seen.n != n)
        return false;
    struct Entry {
        bool ok = false;
        int64_t needed = 0;
        bool shifted = false;
        nb::object reason;
        std::vector<int64_t> recs, coefs;
    };
    // Per expression (by value, as a dict key): its index in entries.
    std::vector<Entry> entries;
    nb::dict entry_of;
    static PyObject* expr_key = PyUnicode_InternFromString("expr");
    static PyObject* label_key = PyUnicode_InternFromString("label");
    if (expr_key == nullptr || label_key == nullptr) throw nb::python_error();
    nb::list& det_labels = result.det_labels;
    nb::list& obs_labels = result.obs_labels;
    det_labels = nb::list();
    obs_labels = nb::list();
    static PyObject* empty_str = PyUnicode_InternFromString("");
    if (empty_str == nullptr) throw nb::python_error();
    nb::handle empty(empty_str);
    std::vector<int64_t>& recs = result.recs;
    std::vector<int64_t>& tgts = result.tgts;
    std::vector<int64_t>& coefs = result.coefs;
    recs.clear(); tgts.clear(); coefs.clear();
    std::vector<char> logical;
    nb::object& error = result.error;
    error = nb::none();
    const int64_t* end = ends.p;
    for (size_t i = 0; i < n; ++i) {
        const int64_t at = detector_at.p[i];
        const size_t block = static_cast<size_t>(std::upper_bound(end, end + blocks, at) - end);
        if (block >= blocks) return false;
        // resolve() and a key's __eq__ in the lookups are Python code, which can change `params` and
        // its dicts: the list's length is checked again for each detector, and what is read is held.
        if (static_cast<size_t>(PyList_GET_SIZE(params)) != blocks) return false;
        nb::object held_params = nb::borrow(PyList_GET_ITEM(params, block));
        PyObject* block_params = held_params.ptr();
        const bool text = PyUnicode_CheckExact(block_params);       // its only parameter (see flat_columns)
        if (!text && !PyDict_CheckExact(block_params)) return false;
        PyObject* expr = text ? block_params : PyDict_GetItemWithError(block_params, expr_key);
        if (expr == nullptr) {
            if (PyErr_Occurred()) throw nb::python_error();
            return false;
        }
        nb::object held_expr = nb::borrow(expr);
        if (!PyUnicode_CheckExact(expr)) return false;
        PyObject* index = PyDict_GetItemWithError(entry_of.ptr(), expr);
        if (index == nullptr && PyErr_Occurred()) throw nb::python_error();
        size_t e;
        if (index != nullptr) {
            e = PyLong_AsSize_t(index);
        } else {
            Entry entry;
            nb::object got = resolve(nb::handle(expr));
            if (PyTuple_CheckExact(got.ptr()) && PyTuple_GET_SIZE(got.ptr()) == 2) {
                PyObject* needed = PyTuple_GET_ITEM(got.ptr(), 0);
                PyObject* reason = PyTuple_GET_ITEM(got.ptr(), 1);
                int overflow = 0;
                if (!PyLong_CheckExact(needed) || !PyUnicode_CheckExact(reason)) return false;
                entry.needed = PyLong_AsLongLongAndOverflow(needed, &overflow);
                if (overflow || PyErr_Occurred()) {
                    PyErr_Clear();
                    return false;
                }
                entry.reason = nb::borrow(reason);
            } else if (PyTuple_CheckExact(got.ptr()) && PyTuple_GET_SIZE(got.ptr()) == 4) {
                PyObject* items[4];
                for (int k = 0; k < 4; ++k) items[k] = PyTuple_GET_ITEM(got.ptr(), k);
                int overflow = 0;
                if (!PyLong_CheckExact(items[0]) || !PyBool_Check(items[1]) || !PyTuple_CheckExact(items[2]) ||
                    !PyTuple_CheckExact(items[3]) || PyTuple_GET_SIZE(items[2]) != PyTuple_GET_SIZE(items[3]))
                    return false;
                entry.needed = PyLong_AsLongLongAndOverflow(items[0], &overflow);
                if (overflow || PyErr_Occurred()) {
                    PyErr_Clear();
                    return false;
                }
                entry.shifted = items[1] == Py_True;
                for (int k = 2; k < 4; ++k) {
                    auto& out = k == 2 ? entry.recs : entry.coefs;
                    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(items[k]); ++j) {
                        PyObject* v = PyTuple_GET_ITEM(items[k], j);
                        if (!PyLong_CheckExact(v)) return false;
                        const long long x = PyLong_AsLongLongAndOverflow(v, &overflow);
                        if (overflow || PyErr_Occurred()) {
                            PyErr_Clear();
                            return false;
                        }
                        out.push_back(static_cast<int64_t>(x));
                    }
                }
                entry.ok = true;
            } else {
                return false;
            }
            e = entries.size();
            entries.push_back(std::move(entry));
            nb::object key = nb::int_(e);
            if (PyDict_SetItem(entry_of.ptr(), expr, key.ptr()) != 0) throw nb::python_error();
        }
        const Entry& entry = entries[e];
        const int64_t seen = detector_seen.p[i];
        if (seen < entry.needed) return false;
        PyObject* label = text ? nullptr : PyDict_GetItemWithError(block_params, label_key);
        if (label == nullptr && PyErr_Occurred()) throw nb::python_error();
        nb::object held_label = nb::borrow(label);
        if (label != nullptr && !PyUnicode_CheckExact(label)) return false;
        const bool is_logical = gate_ids.p[block] == 20;
        nb::list& labels = is_logical ? obs_labels : det_labels;
        nb::handle shown = label != nullptr && PyUnicode_GET_LENGTH(label) ? nb::handle(label) : nb::handle(empty);
        const int64_t target = static_cast<int64_t>(labels.size());
        if (!entry.ok) {
            if (error.is_none())
                error = nb::make_tuple(nb::bool_(is_logical), target, shown, entry.reason);
            labels.append(shown);
            continue;
        }
        const int64_t shift = entry.shifted ? seen - entry.needed : 0;
        for (size_t k = 0; k < entry.recs.size(); ++k) {
            recs.push_back(entry.recs[k] + shift);
            coefs.push_back(entry.coefs[k]);
            tgts.push_back(target);
            logical.push_back(is_logical);
        }
        labels.append(shown);
    }
    const int64_t n_det = static_cast<int64_t>(det_labels.size());
    for (size_t k = 0; k < tgts.size(); ++k)
        if (logical[k]) tgts[k] += n_det;
    result.n_det = n_det;
    result.n_obs = static_cast<int64_t>(obs_labels.size());
    return true;
}

nb::object store_terms(ConstInt64Vector ends, ConstInt64Vector gate_ids, nb::list params,
                       ConstInt64Vector detector_at, ConstInt64Vector detector_seen, nb::handle resolve) {
    StoreTerms t;
    if (!store_terms_core(span(ends), span(gate_ids), params.ptr(), span(detector_at), span(detector_seen), resolve, t))
        return nb::none();
    return nb::make_tuple(t.n_det, t.n_obs, t.det_labels, t.obs_labels, ints(std::move(t.recs)), ints(std::move(t.tgts)),
                          ints(std::move(t.coefs)), t.error);
}


void bind_first_call(nb::module_& m) {
    m.def("store_block_arrays", &store_block_arrays, "blocks"_a, "count"_a);
    m.def("store_runner_program", &store_runner_program, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "qudits"_a.noconvert(), "targets"_a.noconvert(), "n"_a, "d"_a,
          "one_table"_a.noconvert(), "two_table"_a.noconvert(), "annotation_table"_a.noconvert(),
          "pauli_table"_a.noconvert(), "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip_code"_a);
    m.def("store_ir", &store_ir, "ends"_a.noconvert(), "gate_ids"_a.noconvert(), "kinds"_a.noconvert(), "params"_a,
          "qudits"_a.noconvert(), "targets"_a.noconvert(), "num_qudits"_a, "dimension"_a, "probability_mode"_a,
          "table_row"_a = nb::none(), "reuse_table_rows"_a = false);
    m.def("packed_layout", &packed_layout, "op"_a, "zf"_a, "z_live0"_a, "pa"_a, "z_a"_a);
    m.def("store_fields", &store_fields, "ends"_a.noconvert(), "gate_ids"_a.noconvert(), "kinds"_a.noconvert(),
          "qudits"_a.noconvert(), "targets"_a.noconvert());
    m.def("store_terms", &store_terms, "ends"_a.noconvert(), "gate_ids"_a.noconvert(), "params"_a,
          "detector_at"_a.noconvert(), "detector_seen"_a.noconvert(), "resolve"_a);
}

}  // namespace sdim_native
