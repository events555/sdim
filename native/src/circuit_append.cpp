// The common case of sdim.Circuit.add_gate and add_gates in C++: a call like one that
// Circuit._check_gate has already passed (an entry of sdim.circuit._KNOWN_CALLS), with qudits
// given as Python ints or lists of them.  It appends the same block to the circuit's
// _OperationStore as the Python path (sdim.circuit._known_call and the pairing code after it) and
// returns True.  Like the Python path, it puts in the block the objects that the full path puts
// there (a new upper-case string, the gate's own id, the name from GateData.get_gate_name), so
// that pickles are equal.  Any other call (another type of qudits, an empty list, a pairing
// error, an entry the gate table no longer agrees with, ...) returns False before it changes
// anything, and Python then runs its own path, with its errors.  Bound as a plain METH_FASTCALL
// function, since the call costs as much as the work.
#include "compile.hpp"

#include <Python.h>

namespace nb = nanobind;

namespace sdim_native {
namespace {

// Set by circuit_append_configure: sdim.circuit._KNOWN_CALLS and sdim.gatedata.GateData.
PyObject* known_calls = nullptr;
PyObject* gate_data_type = nullptr;
PyObject* s_gate_map = nullptr;
PyObject* s_alias_map = nullptr;
PyObject* s_gate_id = nullptr;
PyObject* s_arg_count = nullptr;
PyObject* s_defaults = nullptr;
PyObject* s_upper = nullptr;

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

// gate.gate_id as a borrowed reference that stays valid while gate keeps its __dict__, for a
// plain instance (the generic attribute lookup, a managed __dict__, no class attribute of that
// name), read from its __dict__ directly; nullptr without an error set for any other gate (or no
// such attribute), which the caller reads with getattr.  The scan of GateData.get_gate_name
// reads it from every gate before the one looked up, so it is kept short.
PyTypeObject* plain_type = nullptr;      // the last type found plain (a strong reference)
unsigned int plain_type_version = 0;

PyObject* plain_gate_id(PyObject* gate) {
    PyTypeObject* type = Py_TYPE(gate);
    if (type != plain_type || type->tp_version_tag != plain_type_version || plain_type_version == 0) {
        if (type->tp_getattro != PyObject_GenericGetAttr || !(type->tp_flags & Py_TPFLAGS_MANAGED_DICT)
            || _PyType_Lookup(type, s_gate_id) != nullptr || type->tp_version_tag == 0) {
            return nullptr;
        }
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

// Whether v has one of the types of sdim.circuit._KNOWN_VALUE_TYPES (exactly).
bool value_type_known(PyObject* v) {
    return PyUnicode_CheckExact(v) || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyBool_Check(v);
}

// The work of append_known with every new reference owned by the caller's frame; returns 1 when
// the block was appended, 0 when Python is to handle the call, -1 on an error.
int append(PyObject* blocks, PyObject* gate_data, PyObject* gate_name, PyObject* control, PyObject* target,
           PyObject* kwargs) {
    if (!PyUnicode_CheckExact(gate_name) || !PyDict_CheckExact(kwargs) || !PyList_CheckExact(blocks)) return 0;
    if ((PyObject*)Py_TYPE(gate_data) != gate_data_type) return 0;
    bool has_control = control != Py_None, has_target = target != Py_None;
    if (!has_control && has_target) return 0;

    // The key of _KNOWN_CALLS: (gate name, control is None, target is None, *kwargs).
    Py_ssize_t nkw = PyDict_GET_SIZE(kwargs);
    nb::object key = nb::steal(PyTuple_New(3 + nkw));
    if (!key.is_valid()) return -1;
    Py_INCREF(gate_name);
    PyTuple_SET_ITEM(key.ptr(), 0, gate_name);
    PyObject* control_none = has_control ? Py_False : Py_True;
    PyObject* target_none = has_target ? Py_False : Py_True;
    Py_INCREF(control_none);
    PyTuple_SET_ITEM(key.ptr(), 1, control_none);
    Py_INCREF(target_none);
    PyTuple_SET_ITEM(key.ptr(), 2, target_none);
    {
        Py_ssize_t pos = 0, i = 3;
        PyObject *k, *v;
        while (PyDict_Next(kwargs, &pos, &k, &v)) {
            Py_INCREF(k);
            PyTuple_SET_ITEM(key.ptr(), i++, k);
        }
    }
    PyObject* entry = PyDict_GetItemWithError(known_calls, key.ptr());
    if (entry == nullptr) return PyErr_Occurred() ? -1 : 0;
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) != 6) return 0;
    nb::object hold_entry = nb::borrow(entry);   // _KNOWN_CALLS may change during the comparisons below
    PyObject* upper = PyTuple_GET_ITEM(entry, 0);
    PyObject* primary = PyTuple_GET_ITEM(entry, 1);
    PyObject* gate_id = PyTuple_GET_ITEM(entry, 2);
    PyObject* arg_count = PyTuple_GET_ITEM(entry, 4);
    PyObject* values = PyTuple_GET_ITEM(entry, 5);

    // The gate table still resolves the name to the gate of the entry (see _known_call).
    nb::object gate_map = nb::steal(PyObject_GetAttr(gate_data, s_gate_map));
    if (!gate_map.is_valid()) return -1;
    nb::object alias_map = nb::steal(PyObject_GetAttr(gate_data, s_alias_map));
    if (!alias_map.is_valid()) return -1;
    if (!PyDict_CheckExact(gate_map.ptr()) || !PyDict_CheckExact(alias_map.ptr())) return 0;
    PyObject* gate_borrowed = PyDict_GetItemWithError(gate_map.ptr(), primary);
    if (gate_borrowed == nullptr) return PyErr_Occurred() ? -1 : 0;
    nb::object gate = nb::borrow(gate_borrowed);
    // The gate's own id goes into the block, as the full path puts it there.
    nb::object id = nb::steal(PyObject_GetAttr(gate.ptr(), s_gate_id));
    if (!id.is_valid()) return -1;
    {
        int same = equal(id.ptr(), gate_id);
        if (same <= 0) return same;
        nb::object count = nb::steal(PyObject_GetAttr(gate.ptr(), s_arg_count));
        if (!count.is_valid()) return -1;
        same = equal(count.ptr(), arg_count);
        if (same <= 0) return same;
        PyObject* alias = PyDict_GetItemWithError(alias_map.ptr(), upper);
        if (alias == nullptr && PyErr_Occurred()) return -1;
        nb::object resolved = nb::borrow(alias == nullptr ? upper : alias);
        same = equal(resolved.ptr(), primary);
        if (same <= 0) return same;
        same = equal(upper, primary);
        if (same < 0) return -1;
        if (!same) {
            int shadowed = PyDict_Contains(gate_map.ptr(), upper);
            if (shadowed != 0) return shadowed < 0 ? -1 : 0;
        }
    }
    // The name, as GateData.get_gate_name gives it: the key of the first gate with the id.
    nb::object gate_name_object;
    {
        Py_ssize_t pos = 0, size = PyDict_GET_SIZE(gate_map.ptr());
        PyObject *k, *v;
        // The id as a C long when it is an int that fits; the gates whose gate_id is such an int
        // too are compared without running any Python code.
        bool exact = PyLong_CheckExact(id.ptr());
        long id_value = 0;
        if (exact) {
            int overflow = 0;
            id_value = PyLong_AsLongAndOverflow(id.ptr(), &overflow);
            exact = !overflow;
        }
        while (PyDict_Next(gate_map.ptr(), &pos, &k, &v)) {
            PyObject* other = exact ? plain_gate_id(v) : nullptr;
            if (other != nullptr && PyLong_CheckExact(other)) {
                int overflow = 0;
                long other_value = PyLong_AsLongAndOverflow(other, &overflow);
                if (!overflow) {
                    if (other_value == id_value) {
                        gate_name_object = nb::borrow(k);
                        break;
                    }
                    continue;
                }
            }
            nb::object hold_key = nb::borrow(k), hold_gate = nb::borrow(v);
            nb::object value = nb::steal(PyObject_GetAttr(v, s_gate_id));
            if (!value.is_valid()) return -1;
            int same = equal(value.ptr(), id.ptr());
            if (same < 0) return -1;
            if (PyDict_GET_SIZE(gate_map.ptr()) != size) return 0;   // changed by the code just run
            if (same) {
                gate_name_object = hold_key;
                break;
            }
        }
        if (!gate_name_object.is_valid()) return 0;
    }
    nb::object defaults = nb::steal(PyObject_GetAttr(gate.ptr(), s_defaults));
    if (!defaults.is_valid()) return -1;
    if (defaults.ptr() != Py_None && !PyDict_CheckExact(defaults.ptr())) return 0;
    bool has_defaults = defaults.ptr() != Py_None && PyDict_GET_SIZE(defaults.ptr()) > 0;

    // The parameters: kwargs, with the defaults it lacks appended (after every check below, so
    // that a call left to Python finds kwargs as it was given).
    nb::object params = nb::borrow(kwargs);
    if (values != Py_None) {
        // N1 and N2: a call with equal values (of the types in _KNOWN_VALUE_TYPES) has passed.
        if (!PySet_Check(values)) return 0;
        if (has_defaults) {
            Py_ssize_t pos = 0;
            PyObject *k, *v;
            while (PyDict_Next(defaults.ptr(), &pos, &k, &v)) {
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
        nb::object given = nb::steal(PyTuple_New(n));
        if (!given.is_valid()) return -1;
        {
            Py_ssize_t pos = 0, i = 0;
            PyObject *k, *v;
            while (PyDict_Next(params.ptr(), &pos, &k, &v)) {
                if (!value_type_known(v)) return 0;
                Py_INCREF(v);
                PyTuple_SET_ITEM(given.ptr(), i++, v);
            }
        }
        int found = PySet_Contains(values, given.ptr());
        if (found <= 0) return found;
    }

    // The qudits, paired as add_gate pairs them.
    nb::object controls, targets = nb::none();
    if (!has_control) {
        controls = nb::steal(PyTuple_Pack(1, Py_None));
        if (!controls.is_valid()) return -1;
    } else {
        controls = nb::steal(qudit_list(control));
        if (!controls.is_valid()) return PyErr_Occurred() ? -1 : 0;
        if (has_target) {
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
        }
    }

    if (values == Py_None && has_defaults) {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(defaults.ptr(), &pos, &k, &v)) {
            int present = PyDict_Contains(kwargs, k);
            if (present < 0) return -1;
            if (!present && PyDict_SetItem(kwargs, k, v) < 0) return -1;
        }
    }
    long kind = (has_control ? 1 : 0) | (has_target ? 2 : 0);
    nb::object kind_object = nb::steal(PyLong_FromLong(kind));
    if (!kind_object.is_valid()) return -1;
    // A new upper-case string per call, as gate_name.upper() gives.
    nb::object upper_object = nb::steal(PyObject_CallMethodNoArgs(gate_name, s_upper));
    if (!upper_object.is_valid()) return -1;
    nb::object block = nb::steal(PyTuple_Pack(8, controls.ptr(), targets.ptr(), id.ptr(), kind_object.ptr(),
                                              params.ptr(), gate_data, upper_object.ptr(), gate_name_object.ptr()));
    if (!block.is_valid()) return -1;
    return PyList_Append(blocks, block.ptr()) < 0 ? -1 : 1;
}

// append_known(blocks, gate_data, gate_name, control, target, kwargs) -> bool
PyObject* append_known(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "append_known takes 6 arguments");
        return nullptr;
    }
    if (known_calls == nullptr) Py_RETURN_FALSE;
    int done = append(args[0], args[1], args[2], args[3], args[4], args[5]);
    if (done < 0) return nullptr;
    if (done) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

// circuit_append_configure(known_calls, GateData)
PyObject* configure(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyDict_CheckExact(args[0]) || !PyType_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "circuit_append_configure takes a dict and a type");
        return nullptr;
    }
    if (s_gate_map == nullptr) {
        s_gate_map = PyUnicode_InternFromString("gateMap");
        s_alias_map = PyUnicode_InternFromString("aliasMap");
        s_gate_id = PyUnicode_InternFromString("gate_id");
        s_arg_count = PyUnicode_InternFromString("arg_count");
        s_defaults = PyUnicode_InternFromString("defaults");
        s_upper = PyUnicode_InternFromString("upper");
        if (!s_gate_map || !s_alias_map || !s_gate_id || !s_arg_count || !s_defaults || !s_upper) {
            return nullptr;
        }
    }
    Py_INCREF(args[0]);
    Py_INCREF(args[1]);
    Py_XDECREF(known_calls);
    Py_XDECREF(gate_data_type);
    known_calls = args[0];
    gate_data_type = args[1];
    Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"append_known", (PyCFunction)(void (*)(void))append_known, METH_FASTCALL,
     "The block of a known add_gate or add_gates call (see sdim.circuit._KNOWN_CALLS), appended; "
     "False for a call that Python handles."},
    {"circuit_append_configure", (PyCFunction)(void (*)(void))configure, METH_FASTCALL,
     "Gives append_known sdim.circuit._KNOWN_CALLS and sdim.gatedata.GateData."},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

void bind_circuit_append(nb::module_& m) {
    if (PyModule_AddFunctions(m.ptr(), methods) < 0) throw nb::python_error();
}

}  // namespace sdim_native
