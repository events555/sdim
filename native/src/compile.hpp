// The compile-time kernels of sdim._native: the reference shot of the frame samplers on the
// stabilizer tableau (tableau_run.cpp) and the circuit passes of the samplers' set-up (compile.cpp).
#pragma once

#include <nanobind/nanobind.h>
#include <cstdint>
#include <vector>

namespace sdim_native {

inline bool plain_value(PyObject* v) {
    return v == Py_None || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyUnicode_CheckExact(v) || PyBool_Check(v);
}

// The list compilers leave subclasses, bools and integers outside int64 to Python.
inline bool instruction_int64(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
#if PY_VERSION_HEX >= 0x030C0000
    if (PyUnstable_Long_IsCompact(reinterpret_cast<PyLongObject*>(value))) {
        out = PyUnstable_Long_CompactValue(reinterpret_cast<PyLongObject*>(value));
        return true;
    }
#else
    // An int of at most one digit, whose size is its sign.
    const Py_ssize_t size = Py_SIZE(value);
    if (size >= -1 && size <= 1) {
        out = size == 0 ? 0 : size * static_cast<int64_t>(reinterpret_cast<PyLongObject*>(value)->ob_digit[0]);
        return true;
    }
#endif
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

// A tuple of the items of the list `list`, or None when the list changed while the tuple was
// allocated.  Unlike PySequence_Tuple it is safe when that allocation runs the cyclic GC (Python 3.11).
nanobind::object list_items(nanobind::handle list);

void bind_tableau_run(nanobind::module_& m);
void bind_compile(nanobind::module_& m);
void bind_dem_build(nanobind::module_& m);  // dem_build.cpp
void bind_dem_core(nanobind::module_& m);  // dem_core.cpp
void bind_frame_prep(nanobind::module_& m);  // frame_prep.cpp
void bind_first_call(nanobind::module_& m);  // first_call.cpp
void bind_circuit_append(nanobind::module_& m);  // circuit_append.cpp
// The columns of sdim._native's store_arrays, and its list of params: circuit_store.cpp. With texts, the
// list is for the caller alone: a detector without other parameters has its text there instead of a dict.
nanobind::object flat_columns(nanobind::handle store, std::vector<int64_t>& ends, std::vector<int64_t>& gates,
                              std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets,
                              bool texts = false);
void bind_circuit_store(nanobind::module_& m);  // circuit_store.cpp
void bind_dem_fused(nanobind::module_& m);  // dem_fused.cpp
void bind_dem_sampler(nanobind::module_& m);  // dem_sampler.cpp
void bind_frame_fused(nanobind::module_& m);  // frame_fused.cpp
void bind_frame_detectors(nanobind::module_& m);  // frame_detectors.cpp
void bind_frame_packed_setup(nanobind::module_& m);  // frame_packed_setup.cpp
void bind_frame_packed_out(nanobind::module_& m);  // frame_packed_out.cpp
void bind_cache_checks(nanobind::module_& m);  // cache_checks.cpp
void bind_store_checks(nanobind::module_& m);  // store_checks.cpp
void bind_dem_edges(nanobind::module_& m);  // dem_edges.cpp
void bind_frame_first(nanobind::module_& m);  // frame_first.cpp
void bind_decode_growth(nanobind::module_& m);    // decode_growth.cpp
void bind_decode_match(nanobind::module_& m);     // decode_match.cpp
void bind_decode_presolve(nanobind::module_& m);  // decode_presolve.cpp
void bind_decode_tables(nanobind::module_& m);    // decode_tables.cpp
void bind_phase_space(nanobind::module_& m);     // phase_space.cpp

}  // namespace sdim_native
