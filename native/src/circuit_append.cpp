// The common case of sdim.Circuit.add_gate and add_gates in C++: a call like one that
// Circuit._check_gate has already passed (an entry of sdim.circuit._KNOWN_CALLS), with qudits
// given as Python ints or lists of them.  It appends the same block to the circuit's
// _OperationStore as the Python path (sdim.circuit._known_call and the pairing code after it) and
// returns True: a row of its arrays (circuit_store.hpp), from which the store makes the objects that
// the full path makes (a new upper-case string, the gate's own id, the name from
// GateData.get_gate_name), so that pickles are equal.  Any other call (another type of qudits, an empty list, a pairing
// error, an entry the gate table no longer agrees with, ...) returns False before it changes
// anything, and Python then runs its own path, with its errors.  Bound as plain METH_FASTCALL
// functions, since the call costs as much as the work.
//
// From Python 3.12 the lookups of a call in the gate table (the entry of _KNOWN_CALLS, the gate,
// its id, defaults and arity, the alias, and the name, which GateData.get_gate_name finds by a scan
// of the table) are kept for the gate table of the last circuit, and read again only after a
// change.  Dict watchers (PyDict_AddWatcher) report the changes: they watch the GateData's
// __dict__, its gateMap and aliasMap, the __dict__ of every gate in gateMap and every defaults
// dict, and _KNOWN_CALLS.  What no watched dict reports is compared on every call: the type
// versions of GateData and of the gates, the __dict__ of the GateData, and the type and __dict__ of
// every gate up to the one called (gate.__dict__ = ... and gate.__class__ = ... change no watched
// dict; the name scan reads the gates before it).  The lookups are made only while GateData and
// the GateData have the get_gate_name of sdim.gatedata, whose scan they repeat, and its
// get_gate_id, whose lookup they repeat.  Python 3.11, which has no dict watchers, looks
// everything up on every call, but keeps the scan of the last table (see ScannedGate).
//
// gate_table_copy fills a new GateData with the default gate table (see
// sdim.gatedata._copy_default_table), as the Python code does.
#include "circuit_store.hpp"
#include "compile.hpp"

#include <Python.h>
#include <structmember.h>

#include <cstdint>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {
namespace {

#if PY_VERSION_HEX >= 0x030C0000
#define SDIM_DICT_WATCH 1
#else
#define SDIM_DICT_WATCH 0
#endif

// Set by circuit_append_configure.
PyObject* known_calls = nullptr;        // sdim.circuit._KNOWN_CALLS
PyObject* gate_data_type = nullptr;     // sdim.gatedata.GateData
PyObject* circuit_type = nullptr;       // sdim.circuit.Circuit
PyObject* store_type = nullptr;         // sdim.circuit._OperationStore
PyObject* circuit_globals = nullptr;    // the globals of sdim.circuit
PyObject* get_gate_name = nullptr;      // GateData.get_gate_name as sdim.gatedata defines it
PyObject* get_gate_id = nullptr;        // GateData.get_gate_id as sdim.gatedata defines it, if given

PyObject* s_gate_map = nullptr;
PyObject* s_alias_map = nullptr;
PyObject* s_gate_id = nullptr;
PyObject* s_arg_count = nullptr;
PyObject* s_defaults = nullptr;
PyObject* s_name = nullptr;
PyObject* s_upper = nullptr;
PyObject* s_operations = nullptr;
PyObject* s_gate_data = nullptr;
PyObject* s_dimension = nullptr;
PyObject* s_make_instructions = nullptr;
PyObject* s_new_instructions = nullptr;
PyObject* s_pauli_probs = nullptr;
PyObject* s_reuse_or_canonical = nullptr;
PyObject* s_num_gates = nullptr;
PyObject* s_get_gate_name = nullptr;
PyObject* s_get_gate_id = nullptr;
PyObject* empty_tuple = nullptr;

// A new reference to x as a list of Python ints ([x] for an int, a copy of a list of ints), or
// nullptr (without an error set) for anything else, an empty list included.
PyObject* qudit_list(PyObject* x) {
    if (PyLong_CheckExact(x)) {
        PyObject* out = PyList_New(1);
        if (out == nullptr) return nullptr;
        Py_INCREF(x);
        PyList_SET_ITEM(out, 0, x);
        return out;
    }
    if (!PyList_CheckExact(x)) return nullptr;
    Py_ssize_t n = PyList_GET_SIZE(x);
    if (n == 0) return nullptr;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!PyLong_CheckExact(PyList_GET_ITEM(x, i))) return nullptr;
    }
    return PyList_GetSlice(x, 0, n);
}

// The indices of x (an int or a list of ints) in out: 1, or 0 for anything else, an empty list included,
// or 2 when they are ints that do not all fit in an int64.
int qudit_values(PyObject* x, std::vector<int64_t>& out) {
    out.clear();
    int64_t v;
    if (PyLong_CheckExact(x)) {
        if (!instruction_int64(x, v)) return 2;
        out.assign(1, v);
        return 1;
    }
    if (!PyList_CheckExact(x)) return 0;
    const Py_ssize_t n = PyList_GET_SIZE(x);
    if (n == 0) return 0;
    int fit = 1;
    out.resize(static_cast<std::size_t>(n));
    int64_t* values = out.data();
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(x, i);
        if (!PyLong_CheckExact(item)) return 0;
        if (fit == 1 && instruction_int64(item, v)) values[i] = v;
        else fit = 2;
    }
    return fit;
}

// a == b for two objects, -1 on an error.
int equal(PyObject* a, PyObject* b) {
    if (a == b) return 1;
    if (PyLong_CheckExact(a) && PyLong_CheckExact(b)) {
        int overflow_a = 0, overflow_b = 0;
        long x = PyLong_AsLongAndOverflow(a, &overflow_a), y = PyLong_AsLongAndOverflow(b, &overflow_b);
        if (!overflow_a && !overflow_b) return x == y;
        PyErr_Clear();
    }
    return PyObject_RichCompareBool(a, b, Py_EQ);
}

// The version tag of a type, assigned now if it has none (by a lookup in the type's attribute
// cache, which assigns one); 0 when the type cannot have one.
unsigned int version_of(PyTypeObject* type) {
    if (type->tp_version_tag == 0) _PyType_Lookup(type, s_gate_map);
    return type->tp_version_tag;
}

// Whether the type has a data descriptor (which instance attributes do not hide) of this name.
bool data_descriptor(PyTypeObject* type, PyObject* name) {
    PyObject* attr = _PyType_Lookup(type, name);
    return attr != nullptr && Py_TYPE(attr)->tp_descr_set != nullptr;
}

// Whether objects of this type read the gate fields from their __dict__ when it has them: the
// generic attribute lookup, a managed __dict__, and no data descriptor of any of the gate fields
// (a dataclass default, such as Gate.defaults, is a plain class attribute).
bool plain_type_check(PyTypeObject* type) {
    return type->tp_getattro == PyObject_GenericGetAttr && (type->tp_flags & Py_TPFLAGS_MANAGED_DICT)
           && version_of(type) != 0 && !data_descriptor(type, s_gate_id) && !data_descriptor(type, s_arg_count)
           && !data_descriptor(type, s_defaults);
}

// gate.gate_id as a borrowed reference that stays valid while gate keeps its __dict__, for a
// plain instance (see plain_type_check), read from its __dict__ directly; nullptr without an error
// set for any other gate (or no such attribute), which the caller reads with getattr.  The scan of
// GateData.get_gate_name reads it from every gate before the one looked up, so it is kept short.
PyTypeObject* plain_type = nullptr;      // the last type found plain (a strong reference)
unsigned int plain_type_version = 0;

PyObject* plain_gate_id(PyObject* gate) {
    PyTypeObject* type = Py_TYPE(gate);
    if (type != plain_type || type->tp_version_tag != plain_type_version || plain_type_version == 0) {
        if (!plain_type_check(type)) return nullptr;
        Py_INCREF(type);
        Py_XSETREF(plain_type, type);
        plain_type_version = type->tp_version_tag;
    }
    PyObject** slot = _PyObject_GetDictPtr(gate);    // makes the __dict__ of inline values once
    if (slot == nullptr || *slot == nullptr) {
        PyErr_Clear();
        return nullptr;
    }
    PyObject* fields = *slot;
    if (!PyDict_CheckExact(fields)) return nullptr;
    PyObject* value = PyDict_GetItemWithError(fields, s_gate_id);
    if (value == nullptr) PyErr_Clear();
    return value;
}

// The __dict__ of an object (borrowed), made if it has inline values; nullptr without an error set
// when there is none.
PyObject* dict_of(PyObject* x) {
    PyObject** slot = _PyObject_GetDictPtr(x);
    if (slot == nullptr || *slot == nullptr) {
        PyErr_Clear();
        return nullptr;
    }
    return *slot;
}

#if !SDIM_DICT_WATCH
// The first gates of the gate map scanned last, in its order, with the gate_id of each. Python 3.11 gives
// a dict a new version, which no other dict ever had, whenever it changes (PEP 509). So with the map's
// version these are its gates, alive and in place, and with the version of a gate's __dict__ its gate_id
// is still this one.
struct ScannedGate {
    PyObject *key, *gate;       // borrowed from the map, read only while its version is the same
    uint64_t fields_version;
    int64_t id;
};
std::vector<ScannedGate> scanned;
uint64_t scanned_version = 0;

uint64_t version_of_dict(PyObject* dict) { return reinterpret_cast<PyDictObject*>(dict)->ma_version_tag; }

// The key of the first gate with this id if the kept gates still hold and have it, else nullptr.
PyObject* scanned_name(PyObject* gate_map, int64_t id) {
    if (scanned_version == 0 || version_of_dict(gate_map) != scanned_version || plain_type == nullptr
        || plain_type_version == 0 || plain_type->tp_version_tag != plain_type_version)
        return nullptr;
    for (const ScannedGate& g : scanned) {
        PyObject* fields = Py_TYPE(g.gate) == plain_type ? dict_of(g.gate) : nullptr;
        if (fields == nullptr || version_of_dict(fields) != g.fields_version) return nullptr;
        if (g.id == id) return g.key;
    }
    return nullptr;
}
#endif

// Whether v has one of the types of sdim.circuit._KNOWN_VALUE_TYPES (exactly).
bool value_type_known(PyObject* v) {
    return PyUnicode_CheckExact(v) || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyBool_Check(v);
}

// Whether a and b, of one exact type in _KNOWN_VALUE_TYPES, are equal (so that a tuple holding b
// in place of a is in the same sets).  False when unsure.
bool same_known_value(PyObject* a, PyObject* b) {
    if (a == b) return true;
    if (Py_TYPE(a) != Py_TYPE(b)) return false;
    if (PyFloat_CheckExact(a)) return PyFloat_AS_DOUBLE(a) == PyFloat_AS_DOUBLE(b);
    if (PyUnicode_CheckExact(a)) return PyUnicode_Compare(a, b) == 0 && !PyErr_Occurred();
    if (PyLong_CheckExact(a)) {
        int oa = 0, ob = 0;
        long x = PyLong_AsLongAndOverflow(a, &oa), y = PyLong_AsLongAndOverflow(b, &ob);
        if (oa || ob) {
            PyErr_Clear();
            return false;
        }
        return x == y;
    }
    return false;
}

// gate_name.upper(): a new string, as str.upper always returns.
PyObject* upper_of(PyObject* name) {
    Py_ssize_t n = PyUnicode_GET_LENGTH(name);
    if (n > 0 && PyUnicode_IS_ASCII(name)) {
        PyObject* out = PyUnicode_New(n, 127);
        if (out == nullptr) return nullptr;
        const Py_UCS1* from = PyUnicode_1BYTE_DATA(name);
        Py_UCS1* to = PyUnicode_1BYTE_DATA(out);
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_UCS1 c = from[i];
            to[i] = (c >= 'a' && c <= 'z') ? (Py_UCS1)(c - 32) : c;
        }
        return out;
    }
    return PyObject_CallMethodNoArgs(name, s_upper);
}

// What a call resolves to in the gate table: the _KNOWN_CALLS key and entry, the gate, its id,
// name (from get_gate_name) and defaults.
struct Found {
    nb::object key, entry, gate, id, name, defaults, gate_map;
    bool cacheable = true;      // read from plain gates and dicts only
};

// The lookups of _known_call for a call: 1 when the entry holds, 0 when Python is to check the
// call, -1 on an error.
int resolve(PyObject* gate_data, PyObject* gate_name, bool has_control, bool has_target, PyObject* kwargs,
            Found& f) {
    // The key of _KNOWN_CALLS: (gate name, control is None, target is None, *kwargs).
    Py_ssize_t nkw = PyDict_GET_SIZE(kwargs);
    f.key = nb::steal(PyTuple_New(3 + nkw));
    if (!f.key.is_valid()) return -1;
    PyObject* key = f.key.ptr();
    Py_INCREF(gate_name);
    PyTuple_SET_ITEM(key, 0, gate_name);
    PyObject* control_none = has_control ? Py_False : Py_True;
    PyObject* target_none = has_target ? Py_False : Py_True;
    Py_INCREF(control_none);
    PyTuple_SET_ITEM(key, 1, control_none);
    Py_INCREF(target_none);
    PyTuple_SET_ITEM(key, 2, target_none);
    {
        Py_ssize_t pos = 0, i = 3;
        PyObject *k, *v;
        while (PyDict_Next(kwargs, &pos, &k, &v)) {
            Py_INCREF(k);
            PyTuple_SET_ITEM(key, i++, k);
        }
    }
    PyObject* entry = PyDict_GetItemWithError(known_calls, key);
    if (entry == nullptr) return PyErr_Occurred() ? -1 : 0;
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 6) return 0;
    f.entry = nb::borrow(entry);   // _KNOWN_CALLS may change during the comparisons below
    PyObject* upper = PyTuple_GET_ITEM(entry, 0);
    PyObject* primary = PyTuple_GET_ITEM(entry, 1);
    PyObject* gate_id = PyTuple_GET_ITEM(entry, 2);
    PyObject* arg_count = PyTuple_GET_ITEM(entry, 4);
    PyObject* values = PyTuple_GET_ITEM(entry, 5);
    if (values != Py_None && !PyAnySet_Check(values) && !PyUnicode_CheckExact(values)) return 0;

    // _known_call asks gate_data.get_gate_name for the name, and the scan below does what the
    // original does: Python handles the call when GateData or gate_data has another one.  The
    // same for get_gate_id, whose lookup the code below repeats.  (A change to either changes the
    // type version or a watched __dict__, so kept lookups are not used after it either.)
    if (_PyType_Lookup(Py_TYPE(gate_data), s_get_gate_name) != get_gate_name) return 0;
    if (get_gate_id != nullptr && _PyType_Lookup(Py_TYPE(gate_data), s_get_gate_id) != get_gate_id) return 0;
    {
        PyObject* fields = dict_of(gate_data);
        if (fields == nullptr || !PyDict_CheckExact(fields)) return 0;
        int own = PyDict_Contains(fields, s_get_gate_name);
        if (own == 0) own = PyDict_Contains(fields, s_get_gate_id);
        if (own != 0) return own < 0 ? -1 : 0;
    }

    // The gate table still resolves the name to the gate of the entry (see _known_call).
    f.gate_map = nb::steal(PyObject_GetAttr(gate_data, s_gate_map));
    if (!f.gate_map.is_valid()) return -1;
    nb::object alias_map = nb::steal(PyObject_GetAttr(gate_data, s_alias_map));
    if (!alias_map.is_valid()) return -1;
    PyObject* gate_map = f.gate_map.ptr();
    if (!PyDict_CheckExact(gate_map) || !PyDict_CheckExact(alias_map.ptr())) return 0;
    PyObject* gate_borrowed = PyDict_GetItemWithError(gate_map, primary);
    if (gate_borrowed == nullptr) return PyErr_Occurred() ? -1 : 0;
    f.gate = nb::borrow(gate_borrowed);
    // The gate's own id goes into the block, as the full path puts it there.
    f.id = nb::steal(PyObject_GetAttr(f.gate.ptr(), s_gate_id));
    if (!f.id.is_valid()) return -1;
    {
        int same = equal(f.id.ptr(), gate_id);
        if (same <= 0) return same;
        nb::object count = nb::steal(PyObject_GetAttr(f.gate.ptr(), s_arg_count));
        if (!count.is_valid()) return -1;
        same = equal(count.ptr(), arg_count);
        if (same <= 0) return same;
        PyObject* alias = PyDict_GetItemWithError(alias_map.ptr(), upper);
        if (alias == nullptr && PyErr_Occurred()) return -1;
        if (alias != nullptr && !PyUnicode_CheckExact(alias)) f.cacheable = false;
        nb::object resolved = nb::borrow(alias == nullptr ? upper : alias);
        same = equal(resolved.ptr(), primary);
        if (same <= 0) return same;
        same = equal(upper, primary);
        if (same < 0) return -1;
        if (!same) {
            int shadowed = PyDict_Contains(gate_map, upper);
            if (shadowed != 0) return shadowed < 0 ? -1 : 0;
        }
    }
    // The name, as GateData.get_gate_name gives it: the key of the first gate with the id.
    {
        Py_ssize_t pos = 0, size = PyDict_GET_SIZE(gate_map);
        PyObject *k, *v;
        // The id as an int64 when it is an int that fits; the gates whose gate_id is such an int
        // too are compared without running any Python code.
        int64_t id_value = 0;
        const bool exact = instruction_int64(f.id.ptr(), id_value);
        if (!exact) f.cacheable = false;
#if !SDIM_DICT_WATCH
        if (exact) f.name = nb::borrow(scanned_name(gate_map, id_value));
        if (!f.name.is_valid()) {
            scanned.clear();
            scanned_version = version_of_dict(gate_map);
        }
#endif
        while (!f.name.is_valid() && PyDict_Next(gate_map, &pos, &k, &v)) {
            PyObject* other = exact ? plain_gate_id(v) : nullptr;
            int64_t other_value;
            if (other != nullptr && instruction_int64(other, other_value)) {
#if !SDIM_DICT_WATCH
                scanned.push_back({k, v, version_of_dict(dict_of(v)), other_value});
#endif
                if (other_value == id_value) {
                    f.name = nb::borrow(k);
                    break;
                }
                continue;
            }
            f.cacheable = false;
#if !SDIM_DICT_WATCH
            scanned_version = 0;        // code runs below, and this gate is not kept
#endif
            nb::object hold_key = nb::borrow(k), hold_gate = nb::borrow(v);
            nb::object value = nb::steal(PyObject_GetAttr(v, s_gate_id));
            if (!value.is_valid()) return -1;
            int same = equal(value.ptr(), f.id.ptr());
            if (same < 0) return -1;
            if (PyDict_GET_SIZE(gate_map) != size) return 0;   // changed by the code just run
            if (same) {
                f.name = hold_key;
                break;
            }
        }
        if (!f.name.is_valid()) return 0;
    }
    f.defaults = nb::steal(PyObject_GetAttr(f.gate.ptr(), s_defaults));
    if (!f.defaults.is_valid()) return -1;
    if (f.defaults.ptr() != Py_None && !PyDict_CheckExact(f.defaults.ptr())) return 0;
    return 1;
}

// sdim.pauli_channel._reuse_or_canonical for the two cases it answers from its registries: a
// table it returned recently, and a dict of str keys and float values equal to one it has a recipe
// for. It reads and changes the same registries (_VALIDATED, _RECIPES, _validated_entries) in the
// same order, so later calls on either path see the same state. Returns 1 with the table in
// table_out, 0 when Python is to answer (nothing read has been changed), -1 on an error.
PyObject* pauli_function = nullptr;     // the function checked to be the original (strong)
PyObject* pauli_globals = nullptr;      // its globals (strong)
PyObject *s_validated = nullptr, *s_recipes = nullptr, *s_validated_entries = nullptr,
         *s_validated_size = nullptr, *s_validated_entries_max = nullptr, *s_recipe_entries = nullptr;

bool is_pauli_function(PyObject* function) {
    if (function == pauli_function) return true;
    if (!PyFunction_Check(function)) return false;
    if (s_validated == nullptr) {
        struct { PyObject** slot; const char* text; } names[] = {
            {&s_validated, "_VALIDATED"}, {&s_recipes, "_RECIPES"}, {&s_validated_entries, "_validated_entries"},
            {&s_validated_size, "_VALIDATED_SIZE"}, {&s_validated_entries_max, "_VALIDATED_ENTRIES"},
            {&s_recipe_entries, "_RECIPE_ENTRIES"},
        };
        for (auto& n : names) {
            *n.slot = PyUnicode_InternFromString(n.text);
            if (*n.slot == nullptr) { PyErr_Clear(); return false; }
        }
    }
    PyObject* globals = PyFunction_GetGlobals(function);
    PyObject* module = PyDict_GetItemString(globals, "__name__");
    if (module == nullptr || !PyUnicode_Check(module) || PyUnicode_CompareWithASCIIString(module, "sdim.pauli_channel") != 0)
        return false;
    if (PyDict_GetItemWithError(globals, s_reuse_or_canonical) != function) { PyErr_Clear(); return false; }
    Py_INCREF(function);
    Py_INCREF(globals);
    Py_XSETREF(pauli_function, function);
    Py_XSETREF(pauli_globals, globals);
    return true;
}

// An exact int of the pauli_channel globals as a Py_ssize_t, or -1 when it is missing or not one.
Py_ssize_t global_size(PyObject* name) {
    PyObject* value = PyDict_GetItemWithError(pauli_globals, name);
    if (value == nullptr || !PyLong_CheckExact(value)) { PyErr_Clear(); return -1; }
    Py_ssize_t n = PyLong_AsSsize_t(value);
    if (n < 0) { PyErr_Clear(); return -1; }
    return n;
}

// Entry [3] (the length) of a registry entry as Python made it, or -1.
Py_ssize_t entry_length(PyObject* entry) {
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 4) return -1;
    PyObject* n = PyTuple_GET_ITEM(entry, 3);
    if (!PyLong_CheckExact(n)) return -1;
    Py_ssize_t value = PyLong_AsSsize_t(n);
    if (value < 0) { PyErr_Clear(); return -1; }
    return value;
}

int pauli_reuse(nb::object& table_out, PyObject* pauli_probs, PyObject* d, PyObject* num_qudits) {
    PyObject* validated = PyDict_GetItemWithError(pauli_globals, s_validated);
    PyObject* recipes = PyDict_GetItemWithError(pauli_globals, s_recipes);
    if (validated == nullptr || recipes == nullptr || !PyDict_CheckExact(validated) || !PyDict_CheckExact(recipes)
        || !PyLong_CheckExact(d) || !PyLong_CheckExact(num_qudits)) {
        PyErr_Clear();
        return 0;
    }
    Py_ssize_t size_max = global_size(s_validated_size), entries_max = global_size(s_validated_entries_max),
               recipe_entries = global_size(s_recipe_entries), entries = global_size(s_validated_entries);
    if (size_max < 0 || entries_max < 0 || recipe_entries < 0 || entries < 0) return 0;
    nb::object hold_validated = nb::borrow(validated), hold_recipes = nb::borrow(recipes);

    nb::object id = nb::steal(PyLong_FromVoidPtr(pauli_probs));
    if (!id.is_valid()) return -1;
    Py_ssize_t length = PyDict_GET_SIZE(pauli_probs);
    PyObject* entry = PyDict_GetItemWithError(validated, id.ptr());
    if (entry == nullptr && PyErr_Occurred()) return -1;
    if (entry != nullptr) {
        if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 4) return 0;
        if (PyTuple_GET_ITEM(entry, 0) == pauli_probs) {
            // Exact ints compare without calling Python code; anything else is left to Python.
            PyObject *ed = PyTuple_GET_ITEM(entry, 1), *eq = PyTuple_GET_ITEM(entry, 2);
            if (!PyLong_CheckExact(ed) || !PyLong_CheckExact(eq)) return 0;
            int same_d = PyObject_RichCompareBool(ed, d, Py_EQ);
            if (same_d < 0) return -1;
            int same_q = PyObject_RichCompareBool(eq, num_qudits, Py_EQ);
            if (same_q < 0) return -1;
            if (same_d && same_q) {
                Py_ssize_t n = entry_length(entry);
                if (n < 0) return 0;
                if (n == length) {
                    table_out = nb::borrow(pauli_probs);
                    return 1;
                }
            }
        }
    }
    if (length == 0 || length > recipe_entries) return 0;
    nb::object items = nb::steal(PyTuple_New(length));
    if (!items.is_valid()) return -1;
    {
        Py_ssize_t pos = 0, i = 0;
        PyObject *k, *v;
        while (PyDict_Next(pauli_probs, &pos, &k, &v)) {
            if (!PyUnicode_CheckExact(k) || !PyFloat_CheckExact(v)) return 0;
            PyObject* item = PyTuple_Pack(2, k, v);
            if (item == nullptr) return -1;
            PyTuple_SET_ITEM(items.ptr(), i++, item);
        }
    }
    nb::object cache_key = nb::steal(PyTuple_Pack(3, d, num_qudits, items.ptr()));
    if (!cache_key.is_valid()) return -1;
    PyObject* recipe = PyDict_GetItemWithError(recipes, cache_key.ptr());
    if (recipe == nullptr) return PyErr_Occurred() ? -1 : 0;
    if (!PyTuple_CheckExact(recipe)) return 0;
    nb::object hold_recipe = nb::borrow(recipe);
    Py_ssize_t steps = PyTuple_GET_SIZE(recipe);
    for (Py_ssize_t i = 0; i < steps; ++i) {
        PyObject* step = PyTuple_GET_ITEM(recipe, i);
        if (!PyTuple_CheckExact(step) || PyTuple_GET_SIZE(step) != 2 || !PyTuple_CheckExact(PyTuple_GET_ITEM(step, 0))
            || !PyLong_CheckExact(PyTuple_GET_ITEM(step, 1)))
            return 0;
        Py_ssize_t position = PyLong_AsSsize_t(PyTuple_GET_ITEM(step, 1));
        if (position < 0 || position >= length) { PyErr_Clear(); return 0; }
        // Keys of int exponents and "*" hash without Python code.
        PyObject* exponents = PyTuple_GET_ITEM(step, 0);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(exponents); ++j) {
            PyObject* e = PyTuple_GET_ITEM(exponents, j);
            if (!PyLong_CheckExact(e) && !PyUnicode_CheckExact(e)) return 0;
        }
    }

    // { (*exponents,): items[position][1] for exponents, position in recipe }: new tuples.
    nb::object table = nb::steal(PyDict_New());
    if (!table.is_valid()) return -1;
    for (Py_ssize_t i = 0; i < steps; ++i) {
        PyObject* step = PyTuple_GET_ITEM(recipe, i);
        PyObject* exponents = PyTuple_GET_ITEM(step, 0);
        Py_ssize_t n = PyTuple_GET_SIZE(exponents);
        nb::object key = nb::steal(PyTuple_New(n));
        if (!key.is_valid()) return -1;
        for (Py_ssize_t j = 0; j < n; ++j) {
            PyObject* e = PyTuple_GET_ITEM(exponents, j);
            Py_INCREF(e);
            PyTuple_SET_ITEM(key.ptr(), j, e);
        }
        Py_ssize_t position = PyLong_AsSsize_t(PyTuple_GET_ITEM(step, 1));
        PyObject* value = PyTuple_GET_ITEM(PyTuple_GET_ITEM(items.ptr(), position), 1);
        if (PyDict_SetItem(table.ptr(), key.ptr(), value) < 0) return -1;
    }

    // _remember(table, d, num_qudits).
    Py_ssize_t table_length = PyDict_GET_SIZE(table.ptr());
    nb::object table_id = nb::steal(PyLong_FromVoidPtr(table.ptr()));
    if (!table_id.is_valid()) return -1;
    Py_ssize_t old_length = 0;
    PyObject* old = PyDict_GetItemWithError(validated, table_id.ptr());
    if (old == nullptr && PyErr_Occurred()) return -1;
    if (old != nullptr) {
        // Only a table that is alive can be listed under its id, and this one is new.
        return 0;
    }
    nb::object length_object = nb::steal(PyLong_FromSsize_t(table_length));
    if (!length_object.is_valid()) return -1;
    nb::object new_entry = nb::steal(PyTuple_Pack(4, table.ptr(), d, num_qudits, length_object.ptr()));
    if (!new_entry.is_valid()) return -1;
    if (PyDict_SetItem(validated, table_id.ptr(), new_entry.ptr()) < 0) return -1;
    entries = entries + table_length - old_length;
    if (entries > entries_max) {
        entries = 0;
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(validated, &pos, &k, &v)) {
            Py_ssize_t n = entry_length(v);
            if (n < 0) {
                PyErr_SetString(PyExc_RuntimeError, "sdim: malformed pauli_probs registry entry");
                return -1;
            }
            entries += n;
        }
    }
    while (PyDict_GET_SIZE(validated) > 1 && (PyDict_GET_SIZE(validated) > size_max || entries > entries_max)) {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        if (!PyDict_Next(validated, &pos, &k, &v)) break;
        nb::object oldest = nb::borrow(k), oldest_entry = nb::borrow(v);
        Py_ssize_t n = entry_length(v);
        if (n < 0) {
            PyErr_SetString(PyExc_RuntimeError, "sdim: malformed pauli_probs registry entry");
            return -1;
        }
        if (PyDict_DelItem(validated, oldest.ptr()) < 0) return -1;
        entries -= n;
    }
    nb::object entries_object = nb::steal(PyLong_FromSsize_t(entries));
    if (!entries_object.is_valid()) return -1;
    if (PyDict_SetItem(pauli_globals, s_validated_entries, entries_object.ptr()) < 0) return -1;
    table_out = std::move(table);
    return 1;
}

// The qudits of a call as lists of Python ints, paired as add_gate pairs them (targets None for a call
// without a target): 1, 0 when Python is to handle the call, -1 on an error. For indices outside int64.
int pair_objects(PyObject* control, PyObject* target, nb::object& controls, nb::object& targets) {
    controls = nb::steal(qudit_list(control));
    if (!controls.is_valid()) return PyErr_Occurred() ? -1 : 0;
    targets = nb::none();
    if (target == Py_None) return 1;
    targets = nb::steal(qudit_list(target));
    if (!targets.is_valid()) return PyErr_Occurred() ? -1 : 0;
    Py_ssize_t nc = PyList_GET_SIZE(controls.ptr()), nt = PyList_GET_SIZE(targets.ptr());
    if (nc == 1) {
        controls = nb::steal(PySequence_Repeat(controls.ptr(), nt));
        if (!controls.is_valid()) return -1;
    } else if (nt == 1) {
        targets = nb::steal(PySequence_Repeat(targets.ptr(), nc));
        if (!targets.is_valid()) return -1;
    } else if (nc != nt) {
        return 0;
    }
    Py_ssize_t n = PyList_GET_SIZE(controls.ptr());
    for (Py_ssize_t i = 0; i < n; ++i) {
        int same = equal(PyList_GET_ITEM(controls.ptr(), i), PyList_GET_ITEM(targets.ptr(), i));
        if (same != 0) return same < 0 ? -1 : 0;
    }
    return 1;
}

// Those lists of indices that are in vectors.
nb::object index_list(const std::vector<int64_t>& values) {
    nb::object out = nb::steal(PyList_New(static_cast<Py_ssize_t>(values.size())));
    for (std::size_t i = 0; out.is_valid() && i < values.size(); ++i) {
        PyObject* x = PyLong_FromLongLong(values[i]);
        if (x == nullptr) return nb::object();
        PyList_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(i), x);
    }
    return out;
}

// The vectors of emit's qudits, kept between calls. A call inside emit's own Python code gets new ones.
struct Scratch {
    std::vector<int64_t> controls, targets;
    static Scratch& kept() {
        static Scratch s;
        return s;
    }
    Scratch() = default;
    void swap(Scratch& other) {
        controls.swap(other.controls);
        targets.swap(other.targets);
    }
};
struct ScratchUse {
    Scratch mine;
    ScratchUse() { mine.swap(Scratch::kept()); }
    ~ScratchUse() {
        if (mine.controls.capacity() <= 65536 && mine.targets.capacity() <= 65536) mine.swap(Scratch::kept());
    }
};

// Appends the row of a call that resolved to this gate (see resolve), as the Python known path makes
// it: 1, 0 when Python is to handle the call (nothing changed), -1 on an error.
// last, when not null, is the last parameter values found in the entry's set, and new_given is set
// to the values found in the set now when they differ.
int emit(PyObject* operations, StoreHint& hint, PyObject* gate_data, PyObject* gate_name, PyObject* control, PyObject* target,
         PyObject* kwargs, PyObject* entry, PyObject* id, PyObject* name, PyObject* defaults,
         PyObject* dimension, PyObject* last, nb::object& new_given) {
    bool has_control = control != Py_None, has_target = target != Py_None;
    PyObject* values = PyTuple_GET_ITEM(entry, 5);
    bool has_defaults = defaults != Py_None && PyDict_GET_SIZE(defaults) > 0;

    // The parameters: kwargs, with the defaults it lacks appended (after every check below, so
    // that a call left to Python finds kwargs as it was given).
    nb::object params = nb::borrow(kwargs);
    PyObject* pauli_probs = nullptr;
    if (PyUnicode_CheckExact(values)) {
        // N1 or N2 with a pauli_probs table, which _reuse_or_canonical reads (below, once the
        // qudits are checked), as _check_gate does.
        if (PyDict_GET_SIZE(kwargs) != 1 || dimension == nullptr) return 0;
        pauli_probs = PyDict_GetItemWithError(kwargs, s_pauli_probs);
        if (pauli_probs == nullptr) return PyErr_Occurred() ? -1 : 0;
        if (!PyDict_CheckExact(pauli_probs)) return 0;
    } else if (values != Py_None) {
        // N1 and N2: a call with equal values (of the types in _KNOWN_VALUE_TYPES) has passed.
        if (has_defaults) {
            Py_ssize_t pos = 0;
            PyObject *k, *v;
            while (PyDict_Next(defaults, &pos, &k, &v)) {
                int present = PyDict_Contains(params.ptr(), k);
                if (present < 0) return -1;
                if (!present) {
                    if (params.ptr() == kwargs) {
                        params = nb::steal(PyDict_Copy(kwargs));
                        if (!params.is_valid()) return -1;
                    }
                    if (PyDict_SetItem(params.ptr(), k, v) < 0) return -1;
                }
            }
        }
        Py_ssize_t n = PyDict_GET_SIZE(params.ptr());
        bool same = last != nullptr && PyTuple_GET_SIZE(last) == n;
        {
            Py_ssize_t pos = 0, i = 0;
            PyObject *k, *v;
            while (PyDict_Next(params.ptr(), &pos, &k, &v)) {
                if (!value_type_known(v)) return 0;
                if (same && !same_known_value(PyTuple_GET_ITEM(last, i), v)) same = false;
                ++i;
            }
        }
        if (!same) {
            nb::object given = nb::steal(PyTuple_New(n));
            if (!given.is_valid()) return -1;
            Py_ssize_t pos = 0, i = 0;
            PyObject *k, *v;
            while (PyDict_Next(params.ptr(), &pos, &k, &v)) {
                Py_INCREF(v);
                PyTuple_SET_ITEM(given.ptr(), i++, v);
            }
            int found = PySet_Contains(values, given.ptr());
            if (found <= 0) return found;
            new_given = std::move(given);
        }
    }

    // The qudits, paired as add_gate pairs them: in the vectors, or as lists where one does not fit.
    ScratchUse scratch;
    std::vector<int64_t>&cs = scratch.mine.controls, &ts = scratch.mine.targets;
    nb::object controls, targets;
    bool flat = true;
    if (has_control) {
        const int a = qudit_values(control, cs), b = has_target ? qudit_values(target, ts) : 1;
        if (a == 0 || b == 0) return 0;
        flat = a == 1 && b == 1;
        if (!flat) {
            const int paired = pair_objects(control, target, controls, targets);
            if (paired <= 0) return paired;
        } else if (has_target) {
            if (cs.size() == 1) cs.resize(ts.size(), cs[0]);
            else if (ts.size() == 1) ts.resize(cs.size(), ts[0]);
            else if (cs.size() != ts.size()) return 0;
            for (std::size_t i = 0; i < cs.size(); ++i)
                if (cs[i] == ts[i]) return 0;
        }
    }

    if (pauli_probs != nullptr) {
        // sdim.circuit._reuse_or_canonical, as _check_gate reads it.
        PyObject* function = PyDict_GetItemWithError(circuit_globals, s_reuse_or_canonical);
        if (function == nullptr) return PyErr_Occurred() ? -1 : 0;
        nb::object hold_function = nb::borrow(function), hold_table = nb::borrow(pauli_probs);
        nb::object table;
        int reused = is_pauli_function(function)
            ? pauli_reuse(table, pauli_probs, dimension, PyTuple_GET_ITEM(entry, 4)) : 0;
        if (reused < 0) return -1;
        if (!reused) {
            nb::object label = nb::steal(PyUnicode_FromFormat("%U pauli_probs", PyTuple_GET_ITEM(entry, 1)));
            if (!label.is_valid()) return -1;
            PyObject* args[4] = {pauli_probs, dimension, PyTuple_GET_ITEM(entry, 4), label.ptr()};
            table = nb::steal(PyObject_Vectorcall(function, args, 4, nullptr));
            if (!table.is_valid()) {
                // Python checks the call again and raises the error itself.
                if (!PyErr_ExceptionMatches(PyExc_Exception)) return -1;
                PyErr_Clear();
                return 0;
            }
        }
        if (PyDict_SetItem(kwargs, s_pauli_probs, table.ptr()) < 0) return -1;
    } else if (values == Py_None && has_defaults) {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(defaults, &pos, &k, &v)) {
            int present = PyDict_Contains(kwargs, k);
            if (present < 0) return -1;
            if (!present && PyDict_SetItem(kwargs, k, v) < 0) return -1;
        }
    }
    // The code above can run Python, so what the store allows is read here. Nothing below runs Python
    // before the row is in place.
    int64_t gate;
    if (flat && instruction_int64(id, gate) && gate >= 0 && gate <= INT32_MAX) {
        StoreWriter writer(operations);
        if (writer.ready())
            return writer.call(gate_data, id, static_cast<std::int32_t>(gate), name, gate_name, params.ptr(),
                               has_control ? cs.data() : nullptr, has_target ? ts.data() : nullptr,
                               has_control ? static_cast<std::int64_t>(cs.size()) : 1, hint) ? 1 : -1;
    }
    // Its tuple, through the store's append, which waits for a Program that reads the store and adds to
    // a list that has been made of it.
    if (!has_control) {
        controls = nb::steal(PyTuple_Pack(1, Py_None));
        targets = nb::none();
    } else if (flat) {
        controls = index_list(cs);
        targets = has_target ? index_list(ts) : nb::none();
    }
    nb::object kind = nb::steal(PyLong_FromLong((has_control ? 1 : 0) | (has_target ? 2 : 0)));
    nb::object upper = nb::steal(upper_of(gate_name));
    if (!controls.is_valid() || !targets.is_valid() || !kind.is_valid() || !upper.is_valid()) return -1;
    nb::object block = nb::steal(PyTuple_Pack(8, controls.ptr(), targets.ptr(), id, kind.ptr(), params.ptr(), gate_data,
                                              upper.ptr(), name));
    if (!block.is_valid()) return -1;
    nb::object done = nb::steal(PyObject_CallMethod(operations, "append", "(O)", block.ptr()));
    return done.is_valid() ? 1 : -1;
}

#if SDIM_DICT_WATCH
// The lookups kept for the gate table of the last circuit (see the top of the file).
struct Resolved {
    PyObject* gate_name;      // the name as given, and the rest of the _KNOWN_CALLS key
    bool has_control, has_target;
    PyObject* key;
    PyObject* entry;
    Py_ssize_t gates_read;    // the gates the lookups read: the first ones of the gate map, up to
                              // the gate called (get_gate_name scans them for its id)
    PyObject* id;
    PyObject* name;
    PyObject* defaults;
    PyObject* last_given;     // the last parameter values found in the entry's set, or nullptr
    StoreHint hint;           // where the last row of the call has its head and params
};

// The gates of a gate map, in its order, as they were when watched: a gate's __dict__ can be
// replaced (gate.__dict__ = ...) and its class changed (gate.__class__ = ...) without an event
// from any watched dict, so kept lookups are used only while the gates they read have the same
// __dict__ and type.  The dicts are held, so that no other dict takes the address of one.
struct Gates {
    struct Kept {
        PyObject* gate;                   // borrowed: the gate map, watched, holds it
        PyObject** slot;                  // where the gate keeps its __dict__
        PyObject* dict;                   // strong
    };
    std::vector<Kept> kept;
    PyTypeObject* type = nullptr;         // borrowed: of every gate
    unsigned int type_version = 0;

    bool add(PyObject* gate, PyObject* dict) {
        PyObject** slot = _PyObject_GetDictPtr(gate);
        if (slot == nullptr || *slot != dict) {
            PyErr_Clear();
            return false;
        }
        kept.push_back({gate, slot, Py_NewRef(dict)});
        return true;
    }
    // Whether the first n gates still have their __dict__ and type (whose version is unchanged).
    bool unchanged(Py_ssize_t n) const {
        if (n > (Py_ssize_t)kept.size() || type == nullptr || type->tp_version_tag != type_version) return false;
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (Py_TYPE(kept[i].gate) != type || *kept[i].slot != kept[i].dict) return false;
        }
        return true;
    }
    // The position of gate, or -1.
    Py_ssize_t find(PyObject* gate) const {
        for (std::size_t i = 0; i < kept.size(); ++i) {
            if (kept[i].gate == gate) return (Py_ssize_t)i;
        }
        return -1;
    }
};

// Dicts no longer held by a Gates, released outside the watcher callback (where nothing is freed).
std::vector<PyObject*> to_release;

void retire(Gates& g) {
    for (const Gates::Kept& k : g.kept) to_release.push_back(k.dict);
    g = Gates();
}

void release_retired() {
    if (to_release.empty()) return;
    std::vector<PyObject*> old;
    old.swap(to_release);
    for (PyObject* d : old) Py_DECREF(d);
}

struct Table {
    PyObject* gate_data = nullptr;        // strong, so that its address is not reused
    PyObject* gate_data_dict = nullptr;   // borrowed, watched
    PyObject* gate_map = nullptr;         // borrowed, watched
    unsigned int gate_data_type_version = 0;
    bool valid = false;
    std::vector<PyObject*> watched;       // nullptr once deallocated
    Gates gates;
    std::vector<Resolved> resolved;
};

// A GateData filled by gate_table_copy (a copy of the default gate table), kept while it is
// pristine: no watched dict has changed since it was made.  Its dicts are all watched: its
// __dict__, gateMap and aliasMap, and the __dict__ and defaults of each gate.  The lookups of a
// call are the same in every pristine copy (made from the same templates), and pristine.resolved
// keeps them.  The change of any watched dict (of a copy or of the templates) starts a new
// epoch, in which no copy made before is pristine: no map from the dicts to their copy is kept,
// since the copies are made and freed at the rate of circuits.  The copies kept are the last
// few made, each until its __dict__ is deallocated.
struct Copy {
    PyObject* gate_data = nullptr;        // borrowed
    PyObject* fields = nullptr;           // its __dict__ (borrowed)
    unsigned int type_version = 0;
    std::uint64_t epoch = 0;
    Gates gates;
};

// The templates and aliases of the copies, watched (the defaults dicts and the aliases), the type
// of their gates, and the lookups kept for them.
struct Pristine {
    PyObject* templates = nullptr;        // strong
    PyObject* aliases = nullptr;          // strong
    PyTypeObject* gate_type = nullptr;    // strong
    unsigned int gate_type_version = 0;
    std::uint64_t epoch = 1;
    std::uint64_t resolved_epoch = 1;     // the epoch of resolved
    unsigned int resolved_type_version = 0;  // the type version of the copies resolved is for (a
                                          // change to GateData, get_gate_name say, changes it)
    std::vector<Resolved> resolved;
};

int watcher = -1;
Table table;
Pristine pristine;
constexpr int copy_count = 8;
Copy copies[copy_count];
int next_copy = 0;
Copy* last_copy = nullptr;

std::uint64_t resolved_generation = 0;    // changed whenever a list of Resolved changes
bool known_changed = false;

int on_dict_event(PyDict_WatchEvent event, PyObject* dict, PyObject*, PyObject*) {
    // Flags only: no Python code runs here, and nothing is freed.
    if (dict == known_calls) {
        known_changed = true;
        return 0;
    }
    if (event == PyDict_EVENT_DEALLOCATED) {
        // As a copy is freed, its __dict__ goes first.  (The other dicts of a copy are not
        // deallocated while it is pristine, but by replacing a gate's __dict__: see the top.)
        for (Copy& c : copies) {
            if (c.fields == dict) {
                if (last_copy == &c) last_copy = nullptr;
                retire(c.gates);
                c = Copy();
            }
        }
    } else {
        ++pristine.epoch;
    }
    for (PyObject*& w : table.watched) {
        if (w == dict) {
            table.valid = false;
            if (event == PyDict_EVENT_DEALLOCATED) w = nullptr;
        }
    }
    return 0;
}

void drop_list(std::vector<Resolved>& list) {
    ++resolved_generation;
    std::vector<Resolved> old;
    old.swap(list);
    for (Resolved& r : old) {
        Py_DECREF(r.gate_name);
        Py_DECREF(r.key);
        Py_DECREF(r.entry);
        Py_DECREF(r.id);
        Py_DECREF(r.name);
        Py_DECREF(r.defaults);
        Py_XDECREF(r.last_given);
    }
}

void drop_resolved() {
    drop_list(table.resolved);
    drop_list(pristine.resolved);
}

void drop_table() {
    for (PyObject* w : table.watched) {
        if (w != nullptr) PyDict_Unwatch(watcher, w);
    }
    table.watched.clear();
    table.valid = false;
    retire(table.gates);
    drop_list(table.resolved);
    PyObject* old = table.gate_data;
    table.gate_data = nullptr;
    table.gate_data_dict = nullptr;
    table.gate_map = nullptr;
    Py_XDECREF(old);
}

bool watch(PyObject* dict) {
    if (PyDict_Watch(watcher, dict) < 0) {
        PyErr_Clear();
        return false;
    }
    table.watched.push_back(dict);
    return true;
}

// Watches the gate table of gate_data: valid when every gate is plain with int id and arity.
void build_table(PyObject* gate_data) {
    drop_table();
    if (watcher < 0) return;
    Py_INCREF(gate_data);
    table.gate_data = gate_data;
    table.valid = true;     // cleared by any change from here on
    table.gate_data_type_version = version_of(Py_TYPE(gate_data));
    if (table.gate_data_type_version == 0 || data_descriptor(Py_TYPE(gate_data), s_gate_map)
        || data_descriptor(Py_TYPE(gate_data), s_alias_map)
        || Py_TYPE(gate_data)->tp_getattro != PyObject_GenericGetAttr) {
        table.valid = false;
        return;
    }
    PyObject* fields = dict_of(gate_data);
    if (fields == nullptr || !PyDict_CheckExact(fields) || !watch(fields)) {
        table.valid = false;
        return;
    }
    table.gate_data_dict = fields;
    PyObject* gate_map = PyDict_GetItemWithError(fields, s_gate_map);
    PyObject* alias_map = gate_map == nullptr ? nullptr : PyDict_GetItemWithError(fields, s_alias_map);
    if (alias_map == nullptr || !PyDict_CheckExact(gate_map) || !PyDict_CheckExact(alias_map) || !watch(gate_map)
        || !watch(alias_map)) {
        PyErr_Clear();
        table.valid = false;
        return;
    }
    table.gate_map = gate_map;
    Py_ssize_t pos = 0;
    PyObject *k, *gate;
    while (table.valid && PyDict_Next(gate_map, &pos, &k, &gate)) {
        nb::object hold = nb::borrow(gate);
        if (table.gates.type == nullptr) {
            if (!plain_type_check(Py_TYPE(gate))) {
                table.valid = false;
                return;
            }
            table.gates.type = Py_TYPE(gate);
            table.gates.type_version = version_of(Py_TYPE(gate));
        }
        if (Py_TYPE(gate) != table.gates.type) {
            table.valid = false;
            return;
        }
        PyObject* gate_fields = dict_of(gate);
        if (gate_fields == nullptr || !PyDict_CheckExact(gate_fields) || !watch(gate_fields)
            || !table.gates.add(gate, gate_fields)) {
            table.valid = false;
            return;
        }
        PyObject* id = PyDict_GetItemWithError(gate_fields, s_gate_id);
        PyObject* count = id == nullptr ? nullptr : PyDict_GetItemWithError(gate_fields, s_arg_count);
        PyObject* defaults = count == nullptr ? nullptr : PyDict_GetItemWithError(gate_fields, s_defaults);
        if (defaults == nullptr || !PyLong_CheckExact(id) || !PyLong_CheckExact(count)) {
            PyErr_Clear();
            table.valid = false;
            return;
        }
        if (PyDict_CheckExact(defaults) && !watch(defaults)) {
            table.valid = false;
            return;
        }
    }
}

// The kept lookups of this call, or nullptr.
Resolved* find(std::vector<Resolved>& list, PyObject* gate_name, bool has_control, bool has_target,
               PyObject* kwargs) {
    Py_ssize_t nkw = PyDict_GET_SIZE(kwargs);
    for (int pass = 0; pass < 2; ++pass) {
        for (Resolved& r : list) {
            if (r.has_control != has_control || r.has_target != has_target
                || PyTuple_GET_SIZE(r.key) != 3 + nkw) {
                continue;
            }
            if (pass == 0) {
                if (r.gate_name != gate_name) continue;
            } else if (r.gate_name == gate_name || PyUnicode_Compare(r.gate_name, gate_name) != 0) {
                if (PyErr_Occurred()) PyErr_Clear();
                continue;
            }
            Py_ssize_t pos = 0, i = 3;
            PyObject *k, *v;
            bool same = true;
            while (PyDict_Next(kwargs, &pos, &k, &v)) {
                PyObject* other = PyTuple_GET_ITEM(r.key, i++);
                if (k != other && !(PyUnicode_CheckExact(k) && PyUnicode_CheckExact(other)
                                    && PyUnicode_Compare(k, other) == 0)) {
                    if (PyErr_Occurred()) PyErr_Clear();
                    same = false;
                    break;
                }
            }
            if (same) return &r;
        }
    }
    return nullptr;
}

// Keeps the lookups f in list, which read the gates of gates up to f.gate; defaults is the
// template's dict for the lookups kept for every pristine copy.
void keep(std::vector<Resolved>& list, PyObject* gate_name, bool has_control, bool has_target, Found& f,
          const Gates& gates, PyObject* defaults) {
    Py_ssize_t position = gates.find(f.gate.ptr());
    if (position < 0 || !gates.unchanged(position + 1)) return;
    if (list.size() >= 64) drop_list(list);
    Resolved r;
    r.gate_name = Py_NewRef(gate_name);
    r.has_control = has_control;
    r.has_target = has_target;
    r.key = f.key.inc_ref().ptr();
    r.entry = f.entry.inc_ref().ptr();
    r.gates_read = position + 1;
    r.id = f.id.inc_ref().ptr();
    r.name = f.name.inc_ref().ptr();
    r.defaults = Py_NewRef(defaults);
    r.last_given = nullptr;
    ++resolved_generation;
    list.push_back(r);
}

// The pristine copy that gate_data is, or nullptr.
Copy* pristine_copy(PyObject* gate_data) {
    Copy* c = last_copy;
    if (c == nullptr || c->gate_data != gate_data) {
        c = nullptr;
        for (Copy& k : copies) {
            if (k.gate_data == gate_data) c = &k;
        }
        if (c == nullptr) return nullptr;
        last_copy = c;
    }
    if (c->epoch != pristine.epoch || pristine.gate_type == nullptr
        || pristine.gate_type->tp_version_tag != pristine.gate_type_version
        || Py_TYPE(gate_data)->tp_version_tag != c->type_version || dict_of(gate_data) != c->fields) {
        return nullptr;
    }
    return c;
}

// The template's defaults (None or a dict) of the gate named primary, or nullptr.
PyObject* template_defaults(PyObject* primary) {
    Py_ssize_t n = PyTuple_GET_SIZE(pristine.templates);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* t = PyTuple_GET_ITEM(pristine.templates, i);
        PyObject* name = PyTuple_GET_ITEM(t, 0);
        if (name == primary || (PyUnicode_CheckExact(primary) && PyUnicode_Compare(name, primary) == 0)) {
            return PyTuple_GET_ITEM(t, 3);
        }
        if (PyErr_Occurred()) PyErr_Clear();
    }
    return nullptr;
}
#endif

// The work of append_known: 1 when the block was appended, 0 when Python is to handle the call,
// -1 on an error.
int append(PyObject* circuit, PyObject* gate_name, PyObject* control, PyObject* target, PyObject* kwargs) {
    if ((PyObject*)Py_TYPE(circuit) != circuit_type || !PyUnicode_CheckExact(gate_name) || !PyDict_CheckExact(kwargs)) {
        return 0;
    }
    bool has_control = control != Py_None, has_target = target != Py_None;
    if (!has_control && has_target) return 0;
    PyObject* fields = dict_of(circuit);
    if (fields == nullptr || !PyDict_CheckExact(fields)) return 0;
    PyObject* operations = PyDict_GetItemWithError(fields, s_operations);
    if (operations == nullptr || (PyObject*)Py_TYPE(operations) != store_type) return PyErr_Occurred() ? -1 : 0;
    if (store_slot(operations, store_slots.closed) != Py_False) return 0;
    PyObject* gate_data = PyDict_GetItemWithError(fields, s_gate_data);
    if (gate_data == nullptr || (PyObject*)Py_TYPE(gate_data) != gate_data_type) return PyErr_Occurred() ? -1 : 0;
    PyObject* make = PyDict_GetItemWithError(circuit_globals, s_make_instructions);
    if (make == nullptr || make != PyDict_GetItemWithError(circuit_globals, s_new_instructions)) {
        return PyErr_Occurred() ? -1 : 0;
    }
    PyObject* dimension = PyDict_GetItemWithError(fields, s_dimension);
    if (dimension == nullptr && PyErr_Occurred()) return -1;
    // Held: code run below (_reuse_or_canonical, a collection) may change the circuit.
    nb::object hold_operations = nb::borrow(operations), hold_gate_data = nb::borrow(gate_data);
    nb::object hold_dimension = nb::borrow(dimension);

#if SDIM_DICT_WATCH
    release_retired();
    if (known_changed) {
        known_changed = false;
        drop_resolved();
    }
    // The lookups kept for the call: in pristine.resolved for a pristine copy, else in table for the
    // gate table of the last circuit.
    std::vector<Resolved>* list = nullptr;
    Copy* copy = pristine_copy(gate_data);
    if (copy != nullptr) {
        if (pristine.resolved_epoch != pristine.epoch || pristine.resolved_type_version != copy->type_version) {
            drop_list(pristine.resolved);
            pristine.resolved_epoch = pristine.epoch;
            pristine.resolved_type_version = copy->type_version;
        }
        list = &pristine.resolved;
    } else if (table.valid && table.gate_data == gate_data
               && Py_TYPE(gate_data)->tp_version_tag == table.gate_data_type_version
               && dict_of(gate_data) == table.gate_data_dict) {
        list = &table.resolved;
    }
    if (list != nullptr) {
        Resolved* r = find(*list, gate_name, has_control, has_target, kwargs);
        if (r != nullptr && (copy != nullptr ? copy->gates : table.gates).unchanged(r->gates_read)) {
            nb::object entry = nb::borrow(r->entry), id = nb::borrow(r->id), name = nb::borrow(r->name);
            nb::object defaults = nb::borrow(r->defaults), last = nb::borrow(r->last_given), given;
            std::size_t index = r - list->data();
            std::uint64_t generation = resolved_generation;
            StoreHint hint = r->hint;
            int done = emit(operations, hint, gate_data, gate_name, control, target, kwargs, entry.ptr(), id.ptr(), name.ptr(),
                            defaults.ptr(), dimension, last.ptr(), given);
            // Code run by emit (a collection, say) may have changed the kept lookups.
            if (generation == resolved_generation) {
                (*list)[index].hint = hint;
                if (given.is_valid()) Py_XSETREF((*list)[index].last_given, given.release().ptr());
            }
            return done;
        }
    }
#endif
    Found f;
    int found = resolve(gate_data, gate_name, has_control, has_target, kwargs, f);
    if (found <= 0) return found;
#if SDIM_DICT_WATCH
    if (f.cacheable && watcher >= 0) {
        if (known_changed) {
            known_changed = false;
            drop_resolved();
        }
        bool same_entry = PyDict_GetItem(known_calls, f.key.ptr()) == f.entry.ptr();
        if (copy != nullptr) {
            // resolve ran no Python code for a cacheable call, but the copy is checked again.
            PyObject* defaults = template_defaults(PyTuple_GET_ITEM(f.entry.ptr(), 1));
            if (same_entry && defaults != nullptr && pristine_copy(gate_data) == copy
                && pristine.resolved_epoch == pristine.epoch
                && pristine.resolved_type_version == copy->type_version) {
                keep(pristine.resolved, gate_name, has_control, has_target, f, copy->gates, defaults);
            }
        } else {
            if (table.gate_data != gate_data || !table.valid) build_table(gate_data);
            if (table.valid && table.gate_map == f.gate_map.ptr() && same_entry) {
                keep(table.resolved, gate_name, has_control, has_target, f, table.gates, f.defaults.ptr());
            }
        }
    }
#endif
    nb::object unused;
    StoreHint hint;
    return emit(operations, hint, gate_data, gate_name, control, target, kwargs, f.entry.ptr(), f.id.ptr(), f.name.ptr(),
                f.defaults.ptr(), dimension, nullptr, unused);
}

// append_known(circuit, gate_name, control, target, kwargs) -> bool
PyObject* append_known(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "append_known takes 5 arguments");
        return nullptr;
    }
    if (known_calls == nullptr) Py_RETURN_FALSE;
    int done = append(args[0], args[1], args[2], args[3], args[4]);
    if (done < 0) return nullptr;
    if (done) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

bool intern_names() {
    if (s_gate_map != nullptr) return true;
    struct { PyObject** slot; const char* text; } names[] = {
        {&s_gate_map, "gateMap"}, {&s_alias_map, "aliasMap"}, {&s_gate_id, "gate_id"},
        {&s_arg_count, "arg_count"}, {&s_defaults, "defaults"}, {&s_name, "name"}, {&s_upper, "upper"},
        {&s_operations, "operations"}, {&s_gate_data, "gate_data"}, {&s_dimension, "dimension"},
        {&s_make_instructions, "_make_instructions"}, {&s_new_instructions, "_new_instructions"},
        {&s_pauli_probs, "pauli_probs"}, 
        {&s_reuse_or_canonical, "_reuse_or_canonical"}, {&s_num_gates, "num_gates"},
        {&s_get_gate_name, "get_gate_name"}, {&s_get_gate_id, "get_gate_id"},
    };
    for (auto& n : names) {
        *n.slot = PyUnicode_InternFromString(n.text);
        if (*n.slot == nullptr) return false;
    }
    empty_tuple = PyTuple_New(0);
    return empty_tuple != nullptr;
}

#if SDIM_DICT_WATCH
bool ensure_watcher();
#endif

// circuit_append_configure(_KNOWN_CALLS, GateData, Circuit, _OperationStore, sdim.circuit globals,
//                          GateData.get_gate_name as defined[, GateData.get_gate_id as defined])
PyObject* configure(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if ((nargs != 6 && nargs != 7) || !PyDict_CheckExact(args[0]) || !PyType_Check(args[1]) || !PyType_Check(args[2])
        || !PyType_Check(args[3]) || !PyDict_CheckExact(args[4])) {
        PyErr_SetString(PyExc_TypeError,
                        "circuit_append_configure takes a dict, three types, a dict and one or two functions");
        return nullptr;
    }
    if (!intern_names()) return nullptr;
    if (!configure_store(args[3])) return nullptr;
#if SDIM_DICT_WATCH
    drop_table();
    ensure_watcher();
    if (watcher >= 0 && known_calls != nullptr && known_calls != args[0]) PyDict_Unwatch(watcher, known_calls);
    if (watcher >= 0 && PyDict_Watch(watcher, args[0]) < 0) return nullptr;
    known_changed = false;
#endif
    PyObject** slots[] = {&known_calls, &gate_data_type, &circuit_type, &store_type, &circuit_globals,
                          &get_gate_name};
    for (int i = 0; i < 6; ++i) {
        Py_INCREF(args[i]);
        Py_XSETREF(*slots[i], args[i]);
    }
    Py_XSETREF(get_gate_id, nargs == 7 ? Py_NewRef(args[6]) : nullptr);
    Py_RETURN_NONE;
}

#if SDIM_DICT_WATCH
bool ensure_watcher() {
    if (watcher < 0) {
        watcher = PyDict_AddWatcher(on_dict_event);
        if (watcher < 0) PyErr_Clear();
    }
    return watcher >= 0;
}

// Starts a new epoch for these templates and aliases, watched, when they are not those of the
// current one.  False when they cannot be watched.
bool set_pristine(PyObject* templates, PyObject* aliases, PyTypeObject* gate_type) {
    if (templates == pristine.templates && aliases == pristine.aliases && gate_type == pristine.gate_type
        && gate_type->tp_version_tag == pristine.gate_type_version) {
        return true;
    }
    ++pristine.epoch;
    Py_INCREF(templates);
    Py_XSETREF(pristine.templates, templates);
    Py_INCREF(aliases);
    Py_XSETREF(pristine.aliases, aliases);
    Py_INCREF(gate_type);
    Py_XSETREF(pristine.gate_type, gate_type);
    pristine.gate_type_version = version_of(gate_type);
    bool ok = pristine.gate_type_version != 0 && plain_type_check(gate_type);
    for (Py_ssize_t i = 0; ok && i < PyTuple_GET_SIZE(templates); ++i) {
        PyObject* defaults = PyTuple_GET_ITEM(PyTuple_GET_ITEM(templates, i), 3);
        if (defaults != Py_None && PyDict_Watch(watcher, defaults) < 0) ok = false;
    }
    if (ok && PyDict_Watch(watcher, aliases) < 0) ok = false;
    if (!ok) {
        // No copy is pristine: a gate type that is not plain, or a dict that is not watched.
        PyErr_Clear();
        Py_CLEAR(pristine.gate_type);
        ++pristine.epoch;
    }
    return ok;
}

// Keeps gate_data, just filled by gate_table_copy, as a pristine copy, its dicts watched.
void register_copy(PyObject* gate_data, PyObject* gate_map, PyObject* alias_map, PyTypeObject* gate_type) {
    PyObject* fields = dict_of(gate_data);
    unsigned int version = version_of(Py_TYPE(gate_data));
    if (fields == nullptr || !PyDict_CheckExact(fields) || version == 0
        || data_descriptor(Py_TYPE(gate_data), s_gate_map) || data_descriptor(Py_TYPE(gate_data), s_alias_map)
        || Py_TYPE(gate_data)->tp_getattro != PyObject_GenericGetAttr) {
        return;
    }
    bool ok = PyDict_Watch(watcher, fields) == 0 && PyDict_Watch(watcher, gate_map) == 0
              && PyDict_Watch(watcher, alias_map) == 0;
    Gates gates;
    gates.type = gate_type;
    gates.type_version = version_of(gate_type);
    gates.kept.reserve(PyDict_GET_SIZE(gate_map));
    Py_ssize_t pos = 0;
    PyObject *k, *gate;
    while (ok && PyDict_Next(gate_map, &pos, &k, &gate)) {
        PyObject* gate_fields = Py_TYPE(gate) == gate_type ? dict_of(gate) : nullptr;
        ok = gate_fields != nullptr && PyDict_CheckExact(gate_fields) && PyDict_Watch(watcher, gate_fields) == 0
             && gates.add(gate, gate_fields);
        if (ok) {
            PyObject* defaults = PyDict_GetItemWithError(gate_fields, s_defaults);
            ok = defaults != nullptr
                 && (defaults == Py_None || (PyDict_CheckExact(defaults) && PyDict_Watch(watcher, defaults) == 0));
        }
    }
    if (!ok) {
        PyErr_Clear();
        retire(gates);
        return;
    }
    for (Copy& c : copies) {
        if (c.gate_data == gate_data) {
            retire(c.gates);
            c = Copy();
        }
    }
    Copy& c = copies[next_copy];
    next_copy = (next_copy + 1) % copy_count;
    if (last_copy == &c) last_copy = nullptr;
    retire(c.gates);
    c.gate_data = gate_data;
    c.fields = fields;
    c.type_version = version;
    c.epoch = pristine.epoch;
    c.gates = std::move(gates);
}
#endif

// gate_table_copy(gate_data, Gate, templates, aliases, num_gates): for each template
// (name, arg_count, gate_id, defaults), a new gate with these attributes set in this order and its
// own copy of a defaults dict, put in gate_data.gateMap under the name; then
// gate_data.aliasMap.update(aliases) and gate_data.num_gates = num_gates.  From Python 3.12,
// gate_data is then a pristine copy (see Copy).
PyObject* gate_table_copy(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5 || !PyType_Check(args[1]) || !PyTuple_CheckExact(args[2]) || !PyDict_CheckExact(args[3])) {
        PyErr_SetString(PyExc_TypeError, "gate_table_copy takes a GateData, a type, a tuple, a dict and an int");
        return nullptr;
    }
    if (!intern_names()) return nullptr;
#if SDIM_DICT_WATCH
    release_retired();
#endif
    PyObject* gate_data = args[0];
    PyTypeObject* type = (PyTypeObject*)args[1];
    PyObject* templates = args[2];
    nb::object gate_map = nb::steal(PyObject_GetAttr(gate_data, s_gate_map));
    if (!gate_map.is_valid()) return nullptr;
    nb::object alias_map = nb::steal(PyObject_GetAttr(gate_data, s_alias_map));
    if (!alias_map.is_valid()) return nullptr;
    if (!PyDict_CheckExact(gate_map.ptr()) || !PyDict_CheckExact(alias_map.ptr())) {
        PyErr_SetString(PyExc_TypeError, "gateMap and aliasMap must be dicts");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(templates); ++i) {
        PyObject* t = PyTuple_GET_ITEM(templates, i);
        if (!PyTuple_CheckExact(t) || PyTuple_GET_SIZE(t) != 4 || !PyUnicode_CheckExact(PyTuple_GET_ITEM(t, 0))
            || !PyLong_CheckExact(PyTuple_GET_ITEM(t, 1)) || !PyLong_CheckExact(PyTuple_GET_ITEM(t, 2))
            || !(PyTuple_GET_ITEM(t, 3) == Py_None || PyDict_CheckExact(PyTuple_GET_ITEM(t, 3)))) {
            PyErr_SetString(PyExc_TypeError, "a gate template is (str, int, int, dict or None)");
            return nullptr;
        }
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(templates); ++i) {
        PyObject* t = PyTuple_GET_ITEM(templates, i);
        if (type->tp_new == nullptr) {
            PyErr_Format(PyExc_TypeError, "cannot create '%s' instances", type->tp_name);
            return nullptr;
        }
        nb::object gate = nb::steal(type->tp_new(type, empty_tuple, nullptr));
        if (!gate.is_valid()) return nullptr;
        PyObject* fields[4] = {s_name, s_arg_count, s_gate_id, s_defaults};
        nb::object defaults = nb::borrow(PyTuple_GET_ITEM(t, 3));
        if (defaults.ptr() != Py_None) {
            defaults = nb::steal(PyDict_Copy(defaults.ptr()));
            if (!defaults.is_valid()) return nullptr;
        }
        for (int j = 0; j < 4; ++j) {
            PyObject* value = j == 3 ? defaults.ptr() : PyTuple_GET_ITEM(t, j);
            if (PyObject_GenericSetAttr(gate.ptr(), fields[j], value) < 0) return nullptr;
        }
        if (PyDict_SetItem(gate_map.ptr(), PyTuple_GET_ITEM(t, 0), gate.ptr()) < 0) return nullptr;
    }
    if (PyDict_Update(alias_map.ptr(), args[3]) < 0) return nullptr;
    if (PyObject_SetAttr(gate_data, s_num_gates, args[4]) < 0) return nullptr;
#if SDIM_DICT_WATCH
    if (ensure_watcher() && set_pristine(templates, args[3], type)) {
        register_copy(gate_data, gate_map.ptr(), alias_map.ptr(), type);
    }
#endif
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"append_known", (PyCFunction)(void (*)(void))append_known, METH_FASTCALL,
     "append_known(circuit, gate_name, control, target, kwargs): the block of a known add_gate or "
     "add_gates call (see sdim.circuit._KNOWN_CALLS), appended; False for a call that Python handles."},
    {"circuit_append_configure", (PyCFunction)(void (*)(void))configure, METH_FASTCALL,
     "Gives append_known _KNOWN_CALLS, GateData, Circuit, _OperationStore, the globals of sdim.circuit "
     "and GateData.get_gate_name (and optionally get_gate_id) as sdim.gatedata defines them."},
    {"gate_table_copy", (PyCFunction)(void (*)(void))gate_table_copy, METH_FASTCALL,
     "gate_table_copy(gate_data, Gate, templates, aliases, num_gates): fills a new GateData with a copy of "
     "a gate table (see sdim.gatedata._copy_default_table)."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

void bind_circuit_append(nb::module_& m) {
    if (PyModule_AddFunctions(m.ptr(), methods) < 0) throw nb::python_error();
}

}  // namespace sdim_native
