// The flat arrays of a circuit's operations: see circuit_store.hpp and native/circuit-store.md.
#include "circuit_store.hpp"

#include "compile.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <structmember.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

StoreSlots store_slots;

namespace {

Py_ssize_t slot_offset(PyObject* type, const char* name) {
    nb::object key = nb::steal(PyUnicode_InternFromString(name));
    if (!key.is_valid()) return -1;
    PyObject* descr = _PyType_Lookup(reinterpret_cast<PyTypeObject*>(type), key.ptr());
    if (descr == nullptr || !Py_IS_TYPE(descr, &PyMemberDescr_Type)) return -1;
    PyMemberDef* member = reinterpret_cast<PyMemberDescrObject*>(descr)->d_member;
    return member->type == T_OBJECT_EX || member->type == T_OBJECT ? member->offset : -1;
}

bool same_text(PyObject* a, PyObject* b) {
    if (a == b) return true;
    if (!PyUnicode_CheckExact(a) || !PyUnicode_CheckExact(b)) return false;
    const int order = PyUnicode_Compare(a, b);
    if (order == -1 && PyErr_Occurred()) PyErr_Clear();
    return order == 0;
}

// Whether the names in own, a tuple, are the keys of keys, a tuple or dict, in order. Interned names
// compare by identity.
bool same_keys(PyObject* own, PyObject* keys) {
    if (own == keys) return true;
    if (!PyTuple_CheckExact(own)) return false;
    if (PyDict_CheckExact(keys)) {
        if (PyTuple_GET_SIZE(own) != PyDict_GET_SIZE(keys)) return false;
        if (PyTuple_GET_SIZE(own) == 0) return true;
        Py_ssize_t pos = 0, i = 0;
        PyObject *k, *v;
        while (PyDict_Next(keys, &pos, &k, &v))
            if (PyTuple_GET_ITEM(own, i++) != k) return false;
        return true;
    }
    if (PyTuple_GET_SIZE(own) != PyTuple_GET_SIZE(keys)) return false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i)
        if (PyTuple_GET_ITEM(own, i) != PyTuple_GET_ITEM(keys, i)) return false;
    return true;
}

// Whether a head's fixed values are these (nullptr for none).
bool same_fixed(PyObject* own, PyObject* fixed) {
    if (!PyTuple_CheckExact(own)) return false;
    const Py_ssize_t n = fixed == nullptr ? 0 : PyTuple_GET_SIZE(fixed);
    if (PyTuple_GET_SIZE(own) != n) return false;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *a = PyTuple_GET_ITEM(own, i), *b = PyTuple_GET_ITEM(fixed, i);
        int64_t x, y;
        if (a != b && !same_text(a, b) && !(instruction_int64(a, x) && instruction_int64(b, y) && x == y)) return false;
    }
    return true;
}

bool same_head(PyObject* head, PyObject* gate_data, PyObject* id, PyObject* name, PyObject* given, PyObject* keys,
               PyObject* fixed) {
    if (!PyTuple_CheckExact(head) || PyTuple_GET_SIZE(head) != 6 || PyTuple_GET_ITEM(head, 0) != gate_data
        || PyTuple_GET_ITEM(head, 2) != name || !same_text(PyTuple_GET_ITEM(head, 3), given))
        return false;
    int64_t x, y;
    return (PyTuple_GET_ITEM(head, 1) == id
            || (instruction_int64(PyTuple_GET_ITEM(head, 1), x) && instruction_int64(id, y) && x == y))
           && same_keys(PyTuple_GET_ITEM(head, 4), keys) && same_fixed(PyTuple_GET_ITEM(head, 5), fixed);
}

// Whether a slot that holds a can stand for the value b: the same object, or the same bits of a float.
bool same_value(PyObject* a, PyObject* b) {
    if (a == b) return true;
    if (!PyFloat_CheckExact(a) || !PyFloat_CheckExact(b)) return false;
    const double x = PyFloat_AS_DOUBLE(a), y = PyFloat_AS_DOUBLE(b);
    return std::memcmp(&x, &y, sizeof x) == 0;
}

bool too_many_rows() {
    PyErr_SetString(PyExc_OverflowError, "a circuit holds at most 2**31 - 1 add_gate calls and loops");
    return false;
}

}  // namespace

bool configure_store(PyObject* type) {
    struct { Py_ssize_t StoreSlots::*field; const char* name; } names[] = {
        {&StoreSlots::rows, "rows"}, {&StoreSlots::qudits, "qudits"}, {&StoreSlots::targets, "targets"},
        {&StoreSlots::heads, "heads"}, {&StoreSlots::params, "params"}, {&StoreSlots::odd, "odd"}, {&StoreSlots::pending, "pending"},
        {&StoreSlots::terms, "terms"}, {&StoreSlots::term_ends, "term_ends"},
        {&StoreSlots::folded, "folded"}, {&StoreSlots::open_loops, "open_loops"},
        {&StoreSlots::item_size, "item_size"}, {&StoreSlots::closed, "closed"}, {&StoreSlots::readers, "readers"},
    };
    StoreSlots found;
    for (auto& n : names) {
        found.*n.field = slot_offset(type, n.name);
        if (found.*n.field < 0) {
            if (!PyErr_Occurred()) PyErr_Format(PyExc_TypeError, "_OperationStore has no %s slot", n.name);
            return false;
        }
    }
    store_slots = found;
    return true;
}

bool StoreView::read(PyObject* store) {
    PyObject* r = store_slot(store, store_slots.rows);
    PyObject* q = store_slot(store, store_slots.qudits);
    PyObject* t = store_slot(store, store_slots.targets);
    heads = store_slot(store, store_slots.heads);
    params = store_slot(store, store_slots.params);
    PyObject* pairs = store_slot(store, store_slots.terms);
    PyObject* pair_ends = store_slot(store, store_slots.term_ends);
    int64_t item = 0;
    if (pairs == nullptr || pair_ends == nullptr || !PyByteArray_CheckExact(pairs) || !PyByteArray_CheckExact(pair_ends)
        || r == nullptr || q == nullptr || t == nullptr || heads == nullptr || params == nullptr
        || !PyByteArray_CheckExact(r) || !PyByteArray_CheckExact(q) || !PyByteArray_CheckExact(t)
        || !PyList_CheckExact(heads) || !PyList_CheckExact(params)
        || !instruction_int64(store_slot(store, store_slots.item_size), item) || item != 8) {
        PyErr_SetString(PyExc_TypeError, "not the arrays of an _OperationStore");
        return false;
    }
    rows = reinterpret_cast<const StoreRow*>(PyByteArray_AS_STRING(r));
    count = PyByteArray_GET_SIZE(r) / static_cast<Py_ssize_t>(sizeof(StoreRow));
    qudits = Operands(PyByteArray_AS_STRING(q), PyByteArray_GET_SIZE(q));
    targets = Operands(PyByteArray_AS_STRING(t), PyByteArray_GET_SIZE(t));
    if (count && (rows[count - 1].end > qudits.size() || rows[count - 1].end > targets.size())) {
        PyErr_SetString(PyExc_ValueError, "the rows of an _OperationStore end past its operands");
        return false;
    }
    terms = reinterpret_cast<const std::int64_t*>(PyByteArray_AS_STRING(pairs));
    term_ends = reinterpret_cast<const std::int64_t*>(PyByteArray_AS_STRING(pair_ends));
    term_blocks = PyByteArray_GET_SIZE(pair_ends) / 8;
    if (term_blocks && term_ends[term_blocks - 1] > PyByteArray_GET_SIZE(pairs) / 16) {
        PyErr_SetString(PyExc_ValueError, "the terms of an _OperationStore end past their array");
        return false;
    }
    return true;
}

bool StoreWriter::ready() const {
    PyObject* readers = store_slot(store_, store_slots.readers);
    PyObject* rows = store_slot(store_, store_slots.rows);
    PyObject* qudits = store_slot(store_, store_slots.qudits);
    PyObject* targets = store_slot(store_, store_slots.targets);
    PyObject* heads = store_slot(store_, store_slots.heads);
    PyObject* params = store_slot(store_, store_slots.params);
    PyObject* pending = store_slot(store_, store_slots.pending);
    if (pending == nullptr || !PyList_CheckExact(pending) || PyList_GET_SIZE(pending)) return false;
    int64_t reading;
    return store_slot(store_, store_slots.closed) == Py_False && readers != nullptr
           && instruction_int64(readers, reading) && reading == 0 && rows != nullptr
           && PyByteArray_CheckExact(rows) && qudits != nullptr && PyByteArray_CheckExact(qudits) && targets != nullptr
           && PyByteArray_CheckExact(targets) && heads != nullptr && PyList_CheckExact(heads) && params != nullptr
           && PyList_CheckExact(params);
}

std::int64_t StoreWriter::head(PyObject* gate_data, PyObject* id, PyObject* name, PyObject* given, PyObject* keys,
                               std::int64_t hint, PyObject* fixed) {
    PyObject* heads = store_slot(store_, store_slots.heads);
    const Py_ssize_t size = PyList_GET_SIZE(heads);
    if (hint >= 0 && hint < size && same_head(PyList_GET_ITEM(heads, hint), gate_data, id, name, given, keys, fixed)) return hint;
    // A circuit has few heads. Past 64 only the last ones are looked at, and an equal head may be added again.
    for (Py_ssize_t i = size, tried = 0; i-- > 0 && tried < 64; ++tried)
        if (same_head(PyList_GET_ITEM(heads, i), gate_data, id, name, given, keys, fixed)) return i;
    nb::object values = fixed == nullptr ? nb::steal(PyTuple_New(0)) : nb::borrow(fixed);
    if (!values.is_valid()) return -1;
    nb::object names = nb::borrow(keys);
    if (PyDict_CheckExact(keys)) {
        names = nb::steal(PyDict_Keys(keys));
        if (!names.is_valid()) return -1;
        names = nb::steal(PyList_AsTuple(names.ptr()));
        if (!names.is_valid()) return -1;
    }
    nb::object made = nb::steal(PyTuple_Pack(6, gate_data, id, name, given, names.ptr(), values.ptr()));
    if (!made.is_valid()) return -1;
    heads = store_slot(store_, store_slots.heads);
    if (PyList_GET_SIZE(heads) > std::numeric_limits<std::int32_t>::max() - 1) {
        too_many_rows();
        return -1;
    }
    if (PyList_Append(heads, made.ptr()) < 0) return -1;
    return PyList_GET_SIZE(heads) - 1;
}

std::int64_t StoreWriter::param(PyObject* value) {
    PyObject* params = store_slot(store_, store_slots.params);
    if (PyList_Append(params, value) < 0) return -1;
    return PyList_GET_SIZE(params) - 1;
}

// The bytes of a buffer from old_size on, after it has grown to old_size + added. A buffer that something
// views cannot grow: a copy takes its place, and the view keeps the old one.
char* StoreWriter::grow(Py_ssize_t offset, Py_ssize_t old_size, Py_ssize_t added) {
    PyObject* buffer = store_slot(store_, offset);
    if (added > PY_SSIZE_T_MAX - old_size) {
        PyErr_NoMemory();
        return nullptr;
    }
    // A bytearray grows by an eighth at a time, which a small circuit would do dozens of times. Up to 64 KB
    // its room doubles instead: a size of at least half the room keeps the room.
    const Py_ssize_t size = old_size + added;
    if (size < 65536 && size >= reinterpret_cast<PyByteArrayObject*>(buffer)->ob_alloc
        && PyByteArray_Resize(buffer, 2 * size - 1) < 0) {
        if (!PyErr_ExceptionMatches(PyExc_BufferError)) return nullptr;
        PyErr_Clear();
    }
    if (PyByteArray_Resize(buffer, size) < 0) {
        if (!PyErr_ExceptionMatches(PyExc_BufferError)) return nullptr;
        PyErr_Clear();
        PyObject* copy = PyByteArray_FromStringAndSize(PyByteArray_AS_STRING(buffer), old_size);
        if (copy == nullptr) return nullptr;
        if (PyByteArray_Resize(copy, size) < 0) {
            Py_DECREF(copy);
            return nullptr;
        }
        store_slot(store_, offset) = copy;
        Py_DECREF(buffer);
        buffer = copy;
    }
    return PyByteArray_AS_STRING(buffer) + old_size;
}

// The operands, then the row. The last row's end is what counts: operands past it, left by an append that
// failed, are overwritten by the next one.
bool StoreWriter::put(const StoreRow& given, const std::int64_t* qudits, const std::int64_t* targets, std::int64_t n) {
    PyObject* rows = store_slot(store_, store_slots.rows);
    const Py_ssize_t row_bytes = PyByteArray_GET_SIZE(rows);
    const std::int64_t count = row_bytes / static_cast<Py_ssize_t>(sizeof(StoreRow));
    if (count >= kMaxRows) return too_many_rows();
    const std::int64_t start =
        count ? reinterpret_cast<const StoreRow*>(PyByteArray_AS_STRING(rows))[count - 1].end : 0;
    if (n > (PY_SSIZE_T_MAX >> 4) - start) {
        PyErr_NoMemory();
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(n) * 8;
    if (n) {
        char* q = grow(store_slots.qudits, start * 8, n * 8);
        if (q == nullptr) return false;
        if (qudits) std::memcpy(q, qudits, bytes);
        else std::memset(q, 0, bytes);
        char* t = grow(store_slots.targets, start * 8, n * 8);
        if (t == nullptr) return false;
        if (targets) std::memcpy(t, targets, bytes);
        else std::memset(t, 0, bytes);
    }
    char* at = grow(store_slots.rows, row_bytes, sizeof(StoreRow));
    if (at == nullptr) return false;
    StoreRow row = given;
    row.end = start + n;
    std::memcpy(at, &row, sizeof row);
    return true;
}

bool StoreWriter::row(std::int64_t head, std::int32_t gate, const std::int64_t* qudits, const std::int64_t* targets,
                      std::int64_t n, std::int64_t param) {
    const StoreRow row{gate, static_cast<std::int32_t>(head), 0, param,
                       (qudits ? kHasQudits : 0) | (targets ? kHasTargets : 0), 0};
    return put(row, qudits, targets, n);
}

// The slot of one of the last rows with this head and gate for which holds(slot) is true, or -1. It looks at
// four such rows at most, among the last 64 rows.
template <class Holds>
std::int64_t StoreWriter::recent_slot(std::int64_t head, std::int32_t gate, Holds holds) const {
    PyObject* buffer = store_slot(store_, store_slots.rows);
    const auto* rows = reinterpret_cast<const StoreRow*>(PyByteArray_AS_STRING(buffer));
    const std::int64_t count = PyByteArray_GET_SIZE(buffer) / static_cast<Py_ssize_t>(sizeof(StoreRow));
    const std::int64_t stop = std::max<std::int64_t>(count - 64, 0);
    for (std::int64_t i = count, tried = 0; i-- > stop && tried < 4;) {
        if (rows[i].gate != gate || rows[i].head != head || rows[i].param < 0) continue;
        if (holds(rows[i].param)) return rows[i].param;
        ++tried;
    }
    return -1;
}

bool StoreWriter::call(PyObject* gate_data, PyObject* id, std::int32_t gate, PyObject* name, PyObject* given,
                       PyObject* values, const std::int64_t* qudits, const std::int64_t* targets, std::int64_t n,
                       StoreHint& hint) {
    const Py_ssize_t size = PyDict_GET_SIZE(values);
    PyObject *k, *v, *only = nullptr;
    Py_ssize_t pos = 0;
    bool interned = true;
    while (size && PyDict_Next(values, &pos, &k, &v)) {
        interned = interned && PyUnicode_CheckExact(k) && PyUnicode_CHECK_INTERNED(k);
        only = v;
    }
    nb::object keys = nb::borrow(values);
    if (!interned) keys = nb::steal(PyTuple_New(0));     // the dict itself is kept, and has its keys
    if (!keys.is_valid()) return false;
    const std::int64_t h = head(gate_data, id, name, given, keys.ptr(), hint.head);
    if (h < 0) return false;
    hint.head = h;
    std::int64_t slot = kNoParams;
    if (!interned) {
        slot = param(values);
        if (slot < 0) return false;
    } else if (size) {
        const bool single = size == 1 && !PyDict_CheckExact(only) && !PyTuple_CheckExact(only);
        // Whether the slot holds the values of this call. No code of Python runs here.
        auto holds = [&](std::int64_t at) {
            PyObject* params = store_slot(store_, store_slots.params);
            if (at < 0 || at >= PyList_GET_SIZE(params)) return false;
            PyObject* held = PyList_GET_ITEM(params, at);
            if (single) return same_value(held, only);
            if (!PyTuple_CheckExact(held) || PyTuple_GET_SIZE(held) != size) return false;
            PyObject *key, *value;
            Py_ssize_t next = 0;
            for (Py_ssize_t i = 0; PyDict_Next(values, &next, &key, &value); ++i)
                if (!same_value(PyTuple_GET_ITEM(held, i), value)) return false;
            return true;
        };
        // Where the hint does not help, the slots of the last few rows of its head: a call may take turns
        // between values, and before Python 3.12 it has no hint (see circuit_append.cpp). A str alone, as
        // a detector's expression, seldom comes again.
        bool same = holds(hint.slot);
        if (!same && (hint.slot < 0 || !single || !PyUnicode_CheckExact(only))) {
            hint.slot = recent_slot(h, gate, holds);
            same = hint.slot >= 0;
        }
        if (same) {
            slot = hint.slot;
        } else if (single) {
            slot = param(only);
        } else {
            nb::object all = nb::steal(PyTuple_New(size));
            if (!all.is_valid()) return false;
            Py_ssize_t i = 0;
            pos = 0;
            while (i < size && PyDict_Next(values, &pos, &k, &v)) PyTuple_SET_ITEM(all.ptr(), i++, Py_NewRef(v));
            slot = param(all.ptr());
        }
        if (slot < 0) return false;
        hint.slot = slot;
    }
    return row(h, gate, qudits, targets, n, slot);
}

bool StoreWriter::odd_row(PyObject* block) {
    const std::int64_t at =
        PyByteArray_GET_SIZE(store_slot(store_, store_slots.rows)) / static_cast<Py_ssize_t>(sizeof(StoreRow));
    PyObject* odd = store_slot(store_, store_slots.odd);
    if (odd == nullptr || !PyDict_CheckExact(odd)) {
        PyErr_SetString(PyExc_TypeError, "not the arrays of an _OperationStore");
        return false;
    }
    nb::object index = nb::steal(PyLong_FromLongLong(at));
    if (!index.is_valid() || PyDict_SetItem(odd, index.ptr(), block) < 0) return false;
    return put(StoreRow{kNoGate, 0, 0, kNoParams, kOddRow, 0}, nullptr, nullptr, 0);
}

// The record as it is stored: a lookback inside a loop, where its absolute number differs between rounds,
// else the absolute number. False for one that is not a lookback or does not exist.
bool StoreWriter::lookback(std::int64_t& record, std::int64_t records_before) const {
    const bool inside = PyList_GET_SIZE(store_slot(store_, store_slots.open_loops)) != 0;
    if (record >= 0 || (!inside && records_before + record < 0)) {
        PyErr_Format(PyExc_ValueError, "rec[%lld] is not one of the %lld records before it",
                     static_cast<long long>(record), static_cast<long long>(records_before));
        return false;
    }
    if (!inside) record += records_before;
    return true;
}

// The param of a new block of n pairs, or 0 with an error.
std::int64_t StoreWriter::block(const std::int64_t* pairs, std::int64_t n) {
    PyObject* ends = store_slot(store_, store_slots.term_ends);
    const Py_ssize_t blocks = PyByteArray_GET_SIZE(ends) / 8;
    const std::int64_t start = blocks ? reinterpret_cast<const std::int64_t*>(PyByteArray_AS_STRING(ends))[blocks - 1] : 0;
    const std::int64_t end = start + n;
    if (n) {
        char* at = grow(store_slots.terms, start * 16, n * 16);
        if (at == nullptr) return 0;
        std::memcpy(at, pairs, static_cast<std::size_t>(n) * 16);
    }
    char* at = grow(store_slots.term_ends, blocks * 8, 8);
    if (at == nullptr) return 0;
    std::memcpy(at, &end, 8);
    return -2 - static_cast<std::int64_t>(blocks);
}

bool StoreWriter::terms_row(std::int64_t head, std::int32_t gate, const std::int64_t* records,
                            const std::int64_t* coefs, std::int64_t n, std::int64_t q, std::int64_t records_before) {
    if (q < 1) {
        PyErr_SetString(PyExc_ValueError, "the dimension of a sum of records is at least 1");
        return false;
    }
    std::vector<std::pair<std::int64_t, std::int64_t>> sum(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t record = records[i], coef = coefs[i] % q;
        if (!lookback(record, records_before)) return false;
        sum[i] = {record, coef < 0 ? coef + q : coef};
    }
    std::sort(sum.begin(), sum.end());
    std::vector<std::int64_t> pairs(2 * sum.size());
    std::size_t used = 0;
    for (std::size_t i = 0; i < sum.size();) {
        const std::int64_t record = sum[i].first;
        std::uint64_t coef = 0;
        for (; i < sum.size() && sum[i].first == record; ++i)
            coef = (coef + static_cast<std::uint64_t>(sum[i].second)) % static_cast<std::uint64_t>(q);
        if (coef) {
            pairs[used++] = record;
            pairs[used++] = static_cast<std::int64_t>(coef);
        }
    }
    const std::int64_t param = block(pairs.data(), static_cast<std::int64_t>(used / 2));
    return param != 0
           && put(StoreRow{gate, static_cast<std::int32_t>(head), 0, param, kAbsoluteTerms, 0}, nullptr, nullptr, 1);
}

bool StoreWriter::record_row(std::int64_t head, std::int32_t gate, const std::int64_t* qudits,
                             const std::int64_t* targets, std::int64_t n, std::int64_t record,
                             std::int64_t records_before) {
    if (!lookback(record, records_before)) return false;
    const std::int64_t pair[2] = {record, 1};
    const std::int64_t param = block(pair, 1);
    return param != 0
           && put(StoreRow{gate, static_cast<std::int32_t>(head), 0, param,
                           kAbsoluteTerms | (qudits ? kHasQudits : 0) | (targets ? kHasTargets : 0), 0},
                  qudits, targets, n);
}

bool StoreWriter::open_loop(std::int64_t repetitions) {
    if (repetitions < 0) {
        PyErr_SetString(PyExc_ValueError, "a loop repeats at least 0 times");
        return false;
    }
    const std::int64_t at =
        PyByteArray_GET_SIZE(store_slot(store_, store_slots.rows)) / static_cast<Py_ssize_t>(sizeof(StoreRow));
    nb::object index = nb::steal(PyLong_FromLongLong(at));
    if (!index.is_valid()) return false;
    PyObject* open = store_slot(store_, store_slots.open_loops);
    if (PyList_Append(open, index.ptr()) < 0) return false;
    const StoreRow row{kLoopGate, 0, 0, repetitions, 0, 0};
    if (!put(row, nullptr, nullptr, 0)) {
        PyObject *type, *value, *trace;
        PyErr_Fetch(&type, &value, &trace);
        PyList_SetSlice(open, PyList_GET_SIZE(open) - 1, PyList_GET_SIZE(open), nullptr);
        PyErr_Restore(type, value, trace);
        return false;
    }
    PyObject*& folded = store_slot(store_, store_slots.folded);
    PyObject* old = folded;
    folded = Py_NewRef(Py_True);
    Py_XDECREF(old);
    return true;
}

bool StoreWriter::close_loop() {
    PyObject* open = store_slot(store_, store_slots.open_loops);
    PyObject* rows = store_slot(store_, store_slots.rows);
    const std::int64_t count = PyByteArray_GET_SIZE(rows) / static_cast<Py_ssize_t>(sizeof(StoreRow));
    const Py_ssize_t depth = PyList_GET_SIZE(open);
    int64_t at;
    if (depth == 0 || !instruction_int64(PyList_GET_ITEM(open, depth - 1), at) || at < 0 || at >= count) {
        PyErr_SetString(PyExc_ValueError, "no loop is open");
        return false;
    }
    if (PyList_SetSlice(open, depth - 1, depth, nullptr) < 0) return false;
    reinterpret_cast<StoreRow*>(PyByteArray_AS_STRING(rows))[at].body = static_cast<std::int32_t>(count - at - 1);
    return true;
}

namespace {

template <typename T>
nb::object numpy_vector(std::vector<T>&& values) {
    auto* held = new std::vector<T>(std::move(values));
    nb::capsule owner(held, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(held->data(), {held->size()}, owner));
}

void check_store(nb::handle store) {
    if (store_slots.rows < 0) throw nb::type_error("circuit_append_configure has not been called");
    PyTypeObject* type = Py_TYPE(store.ptr());
    if (slot_offset(reinterpret_cast<PyObject*>(type), "open_loops") != store_slots.open_loops) {
        PyErr_Clear();
        throw nb::type_error("not an _OperationStore");
    }
}

// The sum of the block of terms of a row, as text.
nb::object terms_text(const StoreView& view, const StoreRow& row) {
    const std::int64_t t = -2 - row.param;
    if (t >= view.term_blocks) throw nb::value_error("a row without its terms");
    const std::int64_t start = t ? view.term_ends[t - 1] : 0, end = view.term_ends[t];
    std::string text;
    for (std::int64_t i = start; i < end; ++i) {
        if (i > start) text += " + ";
        if (view.terms[2 * i + 1] != 1) text += std::to_string(view.terms[2 * i + 1]) + "*";
        text += "rec[" + std::to_string(view.terms[2 * i]) + "]";
    }
    if (start == end) text = "0";
    nb::object made = nb::steal(PyUnicode_FromStringAndSize(text.data(), static_cast<Py_ssize_t>(text.size())));
    if (!made.is_valid()) throw nb::python_error();
    return made;
}

// The dict of a row whose param is a block of terms: the head's fixed values, and in the place of None the
// sum as text for "expr", the record's number for any other name. sdim.circuit._terms_params is the same.
nb::object terms_dict(const StoreView& view, const StoreRow& row) {
    const std::int64_t t = -2 - row.param;
    if (t >= view.term_blocks || row.head >= PyList_GET_SIZE(view.heads)) throw nb::value_error("a row without its terms");
    const std::int64_t start = t ? view.term_ends[t - 1] : 0, end = view.term_ends[t];
    nb::object head = nb::borrow(PyList_GET_ITEM(view.heads, row.head));
    PyObject *keys = PyTuple_GET_ITEM(head.ptr(), 4), *fixed = PyTuple_GET_ITEM(head.ptr(), 5);
    if (PyTuple_GET_SIZE(keys) != PyTuple_GET_SIZE(fixed)) throw nb::value_error("a row without its terms");
    const std::int64_t record = start < end ? view.terms[2 * start] : 0;
    nb::object text = terms_text(view, row);
    nb::object made = nb::steal(PyDict_New());
    if (!made.is_valid()) throw nb::python_error();
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys); ++i) {
        PyObject* key = PyTuple_GET_ITEM(keys, i);
        nb::object value = nb::borrow(PyTuple_GET_ITEM(fixed, i));
        if (value.is_none())
            value = PyUnicode_CompareWithASCIIString(key, "expr") == 0 ? text : nb::steal(PyLong_FromLongLong(record));
        if (!value.is_valid() || PyDict_SetItem(made.ptr(), key, value.ptr()) < 0) throw nb::python_error();
    }
    return made;
}

// The dict of a row whose slot holds its value or a tuple of its values.
nb::object slot_dict(const StoreView& view, const StoreRow& row, nb::handle value) {
    if (row.head >= PyList_GET_SIZE(view.heads)) throw nb::value_error("a row without its parameters");
    nb::object head = nb::borrow(PyList_GET_ITEM(view.heads, row.head));
    PyObject* keys = PyTuple_GET_ITEM(head.ptr(), 4);
    const Py_ssize_t n = PyTuple_GET_SIZE(keys);
    const bool several = PyTuple_CheckExact(value.ptr());
    if (n != (several ? PyTuple_GET_SIZE(value.ptr()) : 1)) throw nb::value_error("a row without its parameters");
    nb::object made = nb::steal(PyDict_New());
    if (!made.is_valid()) throw nb::python_error();
    for (Py_ssize_t i = 0; i < n; ++i)
        if (PyDict_SetItem(made.ptr(), PyTuple_GET_ITEM(keys, i),
                           several ? PyTuple_GET_ITEM(value.ptr(), i) : value.ptr()) < 0)
            throw nb::python_error();
    return made;
}

// The params dict of row b, made and put in a slot of its own if nobody has been given it yet.
nb::object row_params(PyObject* store, std::int64_t b) {
    StoreView view;
    if (!view.read(store)) throw nb::python_error();
    if (b < 0 || b >= view.count) throw nb::index_error("row out of range");
    const std::int64_t slot = view.rows[b].param;
    nb::object made;
    if (slot == kNoParams) {
        made = nb::steal(PyDict_New());
        if (!made.is_valid()) throw nb::python_error();
    } else if (slot <= -2) {
        made = terms_dict(view, view.rows[b]);
    } else {
        if (slot < 0 || slot >= PyList_GET_SIZE(view.params))
            throw nb::value_error("a row without its parameters");
        nb::object value = nb::borrow(PyList_GET_ITEM(view.params, slot));
        if (PyDict_CheckExact(value.ptr())) return value;
        made = slot_dict(view, view.rows[b], value);
    }
    // Making the dict can run a collection, and that Python code: read the store again.
    PyObject* rows = store_slot(store, store_slots.rows);
    PyObject* params = store_slot(store, store_slots.params);
    if (!PyByteArray_CheckExact(rows) || !PyList_CheckExact(params)
        || PyByteArray_GET_SIZE(rows) / static_cast<Py_ssize_t>(sizeof(StoreRow)) <= b)
        throw nb::value_error("the store changed");
    StoreRow& row = reinterpret_cast<StoreRow*>(PyByteArray_AS_STRING(rows))[b];
    if (row.param != slot) return row_params(store, b);
    if (PyList_Append(params, made.ptr()) < 0) throw nb::python_error();
    row.param = PyList_GET_SIZE(params) - 1;
    return made;
}

// The int64 values of x, a list of exact ints of size n (any size for n < 0).
bool int64_list(PyObject* x, Py_ssize_t n, std::vector<int64_t>& out) {
    if (!PyList_CheckExact(x) || PyList_GET_SIZE(x) == 0 || (n >= 0 && PyList_GET_SIZE(x) != n)) return false;
    n = PyList_GET_SIZE(x);
    out.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i)
        if (!PyLong_CheckExact(PyList_GET_ITEM(x, i)) || !instruction_int64(PyList_GET_ITEM(x, i), out[i])) return false;
    return true;
}

// Whether text.upper() is text, so that the name can be made again from it.
bool upper_text(PyObject* text) {
    if (!PyUnicode_CheckExact(text)) return false;
    if (PyUnicode_IS_ASCII(text)) {
        const Py_UCS1* p = PyUnicode_1BYTE_DATA(text);
        for (Py_ssize_t i = 0; i < PyUnicode_GET_LENGTH(text); ++i)
            if (p[i] >= 'a' && p[i] <= 'z') return false;
        return true;
    }
    nb::object upper = nb::steal(PyObject_CallMethod(text, "upper", nullptr));
    if (!upper.is_valid()) throw nb::python_error();
    return same_text(upper.ptr(), text);
}

// Appends the tuple of a call (see StoreWriter::odd_row), as a plain row when it can be made again from
// one. sdim.circuit._OperationStore._append_block is the same in Python.
void store_append(nb::handle store, nb::handle block) {
    check_store(store);
    StoreWriter writer(store.ptr());
    PyObject* b = block.ptr();
    std::vector<int64_t> q, t;
    int64_t gate = -1, kind = -1;
    bool plain = PyTuple_CheckExact(b) && PyTuple_GET_SIZE(b) == 8;
    if (plain) {
        PyObject *controls = PyTuple_GET_ITEM(b, 0), *targets = PyTuple_GET_ITEM(b, 1);
        PyObject *id = PyTuple_GET_ITEM(b, 2), *k = PyTuple_GET_ITEM(b, 3);
        plain = PyLong_CheckExact(id) && instruction_int64(id, gate) && gate >= 0
                && gate <= std::numeric_limits<std::int32_t>::max() && PyLong_CheckExact(k) && instruction_int64(k, kind)
                && PyDict_CheckExact(PyTuple_GET_ITEM(b, 4)) && PyUnicode_CheckExact(PyTuple_GET_ITEM(b, 7))
                && upper_text(PyTuple_GET_ITEM(b, 6));
        if (plain && kind == 0)
            plain = targets == Py_None && PyTuple_CheckExact(controls) && PyTuple_GET_SIZE(controls) == 1
                    && PyTuple_GET_ITEM(controls, 0) == Py_None;
        else if (plain && (kind == 1 || kind == 3))
            plain = int64_list(controls, -1, q)
                    && (kind == 1 ? targets == Py_None : int64_list(targets, PyList_GET_SIZE(controls), t));
        else
            plain = false;
    }
    StoreHint hint;
    PyObject* params = store_slot(store.ptr(), store_slots.params);
    hint.slot = PyList_CheckExact(params) ? PyList_GET_SIZE(params) - 1 : -1;
    const bool done = plain
        ? writer.call(PyTuple_GET_ITEM(b, 5), PyTuple_GET_ITEM(b, 2), static_cast<std::int32_t>(gate),
                      PyTuple_GET_ITEM(b, 7), PyTuple_GET_ITEM(b, 6), PyTuple_GET_ITEM(b, 4),
                      kind & 1 ? q.data() : nullptr, kind & 2 ? t.data() : nullptr,
                      kind & 1 ? static_cast<std::int64_t>(q.size()) : 1, hint)
        : writer.odd_row(b);
    if (!done) throw nb::python_error();
}

nb::object int_list(const Operands& from, std::int64_t start, std::int64_t end) {
    nb::object out = nb::steal(PyList_New(end - start));
    if (!out.is_valid()) throw nb::python_error();
    for (std::int64_t i = start; i < end; ++i) {
        PyObject* x = PyLong_FromLongLong(from.at(i));
        if (x == nullptr) throw nb::python_error();
        PyList_SET_ITEM(out.ptr(), i - start, x);
    }
    return out;
}

// The rows start to stop as the tuples of their calls, with new lists and the params dicts of store_params.
nb::object store_tuples(nb::handle store, std::int64_t start, std::int64_t stop) {
    check_store(store);
    nb::object out = nb::steal(PyList_New(0));
    if (!out.is_valid()) throw nb::python_error();
    for (std::int64_t b = start; b < stop; ++b) {
        StoreView view;
        if (!view.read(store.ptr())) throw nb::python_error();
        if (b < 0 || b >= view.count) throw nb::index_error("row out of range");
        const StoreRow row = view.rows[b];
        nb::object block;
        if (row.kind & kOddRow) {
            nb::object index = nb::steal(PyLong_FromLongLong(b));
            PyObject* held = index.is_valid()
                ? PyDict_GetItemWithError(store_slot(store.ptr(), store_slots.odd), index.ptr()) : nullptr;
            if (held == nullptr) {
                if (PyErr_Occurred()) throw nb::python_error();
                throw nb::value_error("an odd row without its tuple");
            }
            block = nb::borrow(held);
        } else {
            if (row.gate < 0) throw nb::value_error("store_tuples does not read loops");
            const std::int64_t from = view.start(b);
            if (row.head >= PyList_GET_SIZE(view.heads)) throw nb::value_error("a row without its head");
            nb::object head = nb::borrow(PyList_GET_ITEM(view.heads, row.head));
            nb::object controls = row.kind & kHasQudits ? int_list(view.qudits, from, row.end)
                                                        : nb::steal(PyTuple_Pack(1, Py_None));
            nb::object targets = row.kind & kHasTargets ? int_list(view.targets, from, row.end) : nb::none();
            nb::object params = row_params(store.ptr(), b);
            nb::object upper = nb::steal(PyObject_CallMethod(PyTuple_GET_ITEM(head.ptr(), 3), "upper", nullptr));
            nb::object kind = nb::steal(PyLong_FromLong(row.kind & (kHasQudits | kHasTargets)));
            if (!controls.is_valid() || !upper.is_valid() || !kind.is_valid()) throw nb::python_error();
            block = nb::steal(PyTuple_Pack(8, controls.ptr(), targets.ptr(), PyTuple_GET_ITEM(head.ptr(), 1), kind.ptr(),
                                           params.ptr(), PyTuple_GET_ITEM(head.ptr(), 0), upper.ptr(),
                                           PyTuple_GET_ITEM(head.ptr(), 2)));
            if (!block.is_valid()) throw nb::python_error();
        }
        if (PyList_Append(out.ptr(), block.ptr()) < 0) throw nb::python_error();
    }
    return out;
}

// The instructions of the rows start to stop, as sdim.circuit._block_instructions makes them from the
// tuples of the calls: new instances of cls, filled in the order of its __init__ as soon as each is
// made, which keeps the class's shared attribute keys. None if a row is odd, before anything is made.
nb::object store_instructions(nb::handle store, nb::handle cls, std::int64_t start, std::int64_t stop) {
    check_store(store);
    if (!PyType_Check(cls.ptr())) return nb::none();
    auto* type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    if (type->tp_new == nullptr) return nb::none();
    static PyObject* names[7] = {nullptr};
    if (names[6] == nullptr) {
        const char* raw[7] = {"gate_data", "gate_name", "qudit_index", "target_index", "gate_id", "name", "params"};
        for (int f = 0; f < 7; ++f)
            if (names[f] == nullptr && (names[f] = PyUnicode_InternFromString(raw[f])) == nullptr) throw nb::python_error();
    }
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    if (start < 0 || start > stop || stop > view.count) throw nb::index_error("row out of range");
    for (std::int64_t b = start; b < stop; ++b)
        if (view.rows[b].gate < 0 || (view.rows[b].kind & kOddRow)) return nb::none();
    nb::object empty = nb::steal(PyTuple_New(0)), out = nb::steal(PyList_New(0));
    if (!empty.is_valid() || !out.is_valid()) throw nb::python_error();
    // A class with a __setattr__ of its own runs Python code, so nothing is read from the store once the
    // instances of a row are being made.
    std::vector<int64_t> qudits, targets;
    for (std::int64_t b = start; b < stop; ++b) {
        nb::object params = row_params(store.ptr(), b);
        if (!view.read(store.ptr())) throw nb::python_error();
        if (b >= view.count || view.rows[b].gate < 0 || view.rows[b].head >= PyList_GET_SIZE(view.heads))
            throw nb::value_error("the store changed");
        const StoreRow row = view.rows[b];
        nb::object head = nb::borrow(PyList_GET_ITEM(view.heads, row.head));
        const std::int64_t from = view.start(b), n = row.end - from;
        qudits.resize(n);
        targets.resize(n);
        for (std::int64_t i = 0; i < n; ++i) qudits[i] = view.qudits.at(from + i);
        for (std::int64_t i = 0; i < n; ++i) targets[i] = view.targets.at(from + i);
        nb::object upper = nb::steal(PyObject_CallMethod(PyTuple_GET_ITEM(head.ptr(), 3), "upper", nullptr));
        if (!upper.is_valid()) throw nb::python_error();
        for (std::int64_t i = 0; i < n; ++i) {
            nb::object made = nb::steal(type->tp_new(type, empty.ptr(), nullptr));
            nb::object q = row.kind & kHasQudits ? nb::steal(PyLong_FromLongLong(qudits[i])) : nb::none();
            nb::object t = row.kind & kHasTargets ? nb::steal(PyLong_FromLongLong(targets[i])) : nb::none();
            if (!made.is_valid() || !q.is_valid() || !t.is_valid()) throw nb::python_error();
            PyObject* values[7] = {PyTuple_GET_ITEM(head.ptr(), 0), upper.ptr(), q.ptr(), t.ptr(),
                                   PyTuple_GET_ITEM(head.ptr(), 1), PyTuple_GET_ITEM(head.ptr(), 2), params.ptr()};
            for (int f = 0; f < 7; ++f)
                if (PyObject_SetAttr(made.ptr(), names[f], values[f]) < 0) throw nb::python_error();
            if (PyList_Append(out.ptr(), made.ptr()) < 0) throw nb::python_error();
        }
    }
    return out;
}

nb::object store_params(nb::handle store, std::int64_t row) {
    check_store(store);
    return row_params(store.ptr(), row);
}

// The params of row b for the compile passes, which only read them: the dict of row_params, or one empty
// dict, sdim.circuit._EMPTY, for every row without parameters. view is a view of the store as it is.
PyObject* empty_params = nullptr;

nb::object pass_params(PyObject* store, StoreView& view, std::int64_t b) {
    if (b < view.count && view.rows[b].param == kNoParams && empty_params != nullptr) return nb::borrow(empty_params);
    const std::int64_t slot = b < view.count ? view.rows[b].param : -1;
    if (slot >= 0 && slot < PyList_GET_SIZE(view.params) && PyDict_CheckExact(PyList_GET_ITEM(view.params, slot)))
        return nb::borrow(PyList_GET_ITEM(view.params, slot));
    nb::object made = row_params(store, b);
    if (!view.read(store)) throw nb::python_error();
    return made;
}

// The params of the first count rows, a list as in flat_columns. The store has no odd rows.
nb::object store_params_list(nb::handle store, std::int64_t count) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    if (count < 0 || count > view.count) throw nb::index_error("row out of range");
    nb::object out = nb::steal(PyList_New(0));
    if (!out.is_valid()) throw nb::python_error();
    for (std::int64_t b = 0; b < count; ++b) {
        nb::object p = pass_params(store.ptr(), view, b);
        if (PyList_Append(out.ptr(), p.ptr()) < 0) throw nb::python_error();
    }
    return out;
}

void store_configure(nb::dict empty) {
    Py_XSETREF(empty_params, Py_NewRef(empty.ptr()));
}

// Whether a row is a detector or observable whose only parameter is its text.
bool only_text(const StoreView& view, const StoreRow& row) {
    static PyObject* expr = PyUnicode_InternFromString("expr");
    if ((row.gate != 19 && row.gate != 20) || row.head >= PyList_GET_SIZE(view.heads)) return false;
    PyObject* keys = PyTuple_GET_ITEM(PyList_GET_ITEM(view.heads, row.head), 4);
    return PyTuple_GET_SIZE(keys) == 1 && PyTuple_GET_ITEM(keys, 0) == expr;
}

}  // namespace

// The params of every row for a pass that keeps none of them and stores nothing: the text itself for a
// detector or observable with no other parameter, and one dict for the rows that share a slot.
static nb::object texts_and_params(nb::handle store) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const std::int64_t count = view.count;
    nb::object params = nb::steal(PyList_New(0));
    if (!params.is_valid()) throw nb::python_error();
    // Per slot 1 + the last row that has made a dict of it.
    std::vector<std::int64_t> made_by(static_cast<std::size_t>(PyList_GET_SIZE(view.params)));
    for (std::int64_t b = 0; b < count; ++b) {
        // Making an object can run a collection, and that Python code: read the store again.
        if (!view.read(store.ptr())) throw nb::python_error();
        if (view.count < count) throw nb::value_error("the store changed");
        const StoreRow row = view.rows[b];
        nb::object p;
        if (row.param == kNoParams) {
            p = empty_params != nullptr ? nb::borrow(empty_params) : nb::steal(PyDict_New());
        } else if (row.param <= -2) {
            p = only_text(view, row) ? terms_text(view, row) : terms_dict(view, row);
        } else {
            if (row.param >= PyList_GET_SIZE(view.params)) throw nb::value_error("a row without its parameters");
            nb::object value = nb::borrow(PyList_GET_ITEM(view.params, row.param));
            const std::size_t slot = static_cast<std::size_t>(row.param);
            const std::int64_t before = slot < made_by.size() ? made_by[slot] : 0;
            if (PyDict_CheckExact(value.ptr()) || (PyUnicode_CheckExact(value.ptr()) && only_text(view, row))) {
                p = value;
            } else if (before && view.rows[before - 1].head == row.head) {
                p = nb::borrow(PyList_GET_ITEM(params.ptr(), before - 1));
            } else {
                p = slot_dict(view, row, value);
                if (slot < made_by.size()) made_by[slot] = b + 1;
            }
        }
        if (!p.is_valid() || PyList_Append(params.ptr(), p.ptr()) < 0) throw nb::python_error();
    }
    return params;
}

nb::object flat_columns(nb::handle store, std::vector<int64_t>& ends, std::vector<int64_t>& gates,
                        std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets,
                        bool texts) {
    check_store(store);
    StoreView view;
    if (!view.read(store.ptr())) throw nb::python_error();
    const std::int64_t count = view.count;
    nb::object params = texts ? texts_and_params(store) : store_params_list(store, count);
    if (PyList_GET_SIZE(params.ptr()) != count) throw nb::value_error("the store changed");
    if (!view.read(store.ptr())) throw nb::python_error();
    if (view.count < count) throw nb::value_error("the store changed");
    ends.resize(count);
    gates.resize(count);
    kinds.resize(count);
    for (std::int64_t b = 0; b < count; ++b) {
        const StoreRow& row = view.rows[b];
        if (row.gate < 0 || (row.kind & kOddRow)) throw nb::value_error("flat_columns reads plain rows only");
        ends[b] = row.end;
        gates[b] = row.gate;
        kinds[b] = row.kind & (kHasQudits | kHasTargets);
    }
    const std::int64_t size = count ? ends.back() : 0;
    view.qudits.copy(size, qudits);
    view.targets.copy(size, targets);
    return params;
}

namespace {

// _OperationStore.block_arrays of a store without odd rows and loops.
nb::object store_arrays(nb::handle store) {
    std::vector<int64_t> ends, gates, kinds, qudits, targets;
    nb::object params = flat_columns(store, ends, gates, kinds, qudits, targets);
    nb::object ends_list = nb::steal(PyList_New(0));
    if (!ends_list.is_valid()) throw nb::python_error();
    const std::int64_t count = static_cast<std::int64_t>(ends.size()), size = static_cast<std::int64_t>(qudits.size());
    for (std::int64_t b = 0; b < count; ++b) {
        nb::object end = nb::steal(PyLong_FromLongLong(ends[b]));
        if (!end.is_valid() || PyList_Append(ends_list.ptr(), end.ptr()) < 0) throw nb::python_error();
    }
    return nb::make_tuple(numpy_vector(std::move(ends)), numpy_vector(std::move(gates)), numpy_vector(std::move(kinds)),
                          params, nb::int_(size), numpy_vector(std::move(qudits)), numpy_vector(std::move(targets)),
                          ends_list);
}

// The writer's methods that Python has no other way to reach, for the tests.
void store_open_loop(nb::handle store, std::int64_t repetitions) {
    check_store(store);
    if (!StoreWriter(store.ptr()).open_loop(repetitions)) throw nb::python_error();
}

void store_close_loop(nb::handle store) {
    check_store(store);
    if (!StoreWriter(store.ptr()).close_loop()) throw nb::python_error();
}

void store_terms_row(nb::handle store, nb::handle gate_data, nb::handle id, nb::handle name, nb::handle given,
                     std::vector<int64_t> records, std::vector<int64_t> coefs, std::int64_t q, std::int64_t before) {
    check_store(store);
    StoreWriter writer(store.ptr());
    int64_t gate;
    if (!writer.ready() || records.size() != coefs.size() || !instruction_int64(id.ptr(), gate) || gate < 0
        || gate > std::numeric_limits<std::int32_t>::max())
        throw nb::value_error("cannot append these terms");
    static PyObject* expr = PyUnicode_InternFromString("expr");
    nb::object keys = nb::steal(PyTuple_Pack(1, expr)), fixed = nb::steal(PyTuple_Pack(1, Py_None));
    if (!keys.is_valid() || !fixed.is_valid()) throw nb::python_error();
    const std::int64_t head = writer.head(gate_data.ptr(), id.ptr(), name.ptr(), given.ptr(), keys.ptr(), -1, fixed.ptr());
    if (head < 0 || !writer.terms_row(head, static_cast<std::int32_t>(gate), records.data(), coefs.data(),
                                      static_cast<std::int64_t>(records.size()), q, before))
        throw nb::python_error();
}

void store_record_row(nb::handle store, nb::handle gate_data, nb::handle id, nb::handle name, nb::handle given,
                      nb::tuple keys, nb::tuple fixed, std::vector<int64_t> qudits, std::int64_t record,
                      std::int64_t before) {
    check_store(store);
    StoreWriter writer(store.ptr());
    int64_t gate;
    if (!writer.ready() || keys.size() != fixed.size() || !instruction_int64(id.ptr(), gate) || gate < 0
        || gate > std::numeric_limits<std::int32_t>::max())
        throw nb::value_error("cannot append this record");
    const std::int64_t head = writer.head(gate_data.ptr(), id.ptr(), name.ptr(), given.ptr(), keys.ptr(), -1, fixed.ptr());
    if (head < 0 || !writer.record_row(head, static_cast<std::int32_t>(gate), qudits.empty() ? nullptr : qudits.data(),
                                       nullptr, qudits.empty() ? 1 : static_cast<std::int64_t>(qudits.size()), record,
                                       before))
        throw nb::python_error();
}

}  // namespace

void bind_circuit_store(nb::module_& m) {
    m.def("store_arrays", &store_arrays, "store"_a,
          "The arrays of _OperationStore.block_arrays for a store without odd rows and loops.");
    m.def("store_append", &store_append, "store"_a, "block"_a);
    m.def("store_tuples", &store_tuples, "store"_a, "start"_a, "stop"_a);
    m.def("store_instructions", &store_instructions, "store"_a, "cls"_a, "start"_a, "stop"_a);
    m.def("store_configure", &store_configure, "empty"_a, "The dict that stands for the params of rows without any.");
    m.def("store_params_list", &store_params_list, "store"_a, "count"_a);
    m.def("store_params", &store_params, "store"_a, "row"_a, "The params dict of a row, the same one every time.");
    m.def("store_open_loop", &store_open_loop, "store"_a, "repetitions"_a);
    m.def("store_close_loop", &store_close_loop, "store"_a);
    m.def("store_terms_row", &store_terms_row, "store"_a, "gate_data"_a, "id"_a, "name"_a, "given"_a,
          "records"_a, "coefs"_a, "q"_a, "records_before"_a, "StoreWriter::terms_row, for the tests.");
    m.def("store_record_row", &store_record_row, "store"_a, "gate_data"_a, "id"_a, "name"_a, "given"_a, "keys"_a,
          "fixed"_a, "qudits"_a, "record"_a, "records_before"_a, "StoreWriter::record_row, for the tests.");
}

}  // namespace sdim_native
