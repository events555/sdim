// The checks of a cached frame sampler call (sdim/program.py's _FrameCache) that read raw memory:
// the Mersenne Twister state of a `random.Random`, and the entries of small integer arrays.
// Each answers exactly what its Python form answers, or says it cannot, and Python then decides.
#include "compile.hpp"

#include <Python.h>

#include <cstdint>
#include <cstring>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// CPython's RandomObject (Modules/_randommodule.c): the object header, the index into the state,
// the 624 words.  sdim/program.py checks this layout against getstate() before it trusts it.
constexpr size_t kWords = 624;
constexpr size_t kStateBytes = sizeof(int) + kWords * sizeof(uint32_t);

const unsigned char* mt_bytes(nb::handle random_type, nb::handle generator) {
    PyTypeObject* type = reinterpret_cast<PyTypeObject*>(random_type.ptr());
    if (!PyType_Check(random_type.ptr()) || !PyObject_TypeCheck(generator.ptr(), type) ||
        type->tp_basicsize < static_cast<Py_ssize_t>(sizeof(PyObject) + kStateBytes))
        throw nb::type_error("not a _random.Random");
    return reinterpret_cast<const unsigned char*>(generator.ptr()) + sizeof(PyObject);
}

// The index and the state words of `generator` as they lie in memory.
nb::bytes mt_state(nb::handle random_type, nb::handle generator) {
    return nb::bytes(reinterpret_cast<const char*>(mt_bytes(random_type, generator)), kStateBytes);
}

// Whether the index and state words of `generator` are `state` (a result of mt_state).
bool mt_state_equals(nb::handle random_type, nb::handle generator, nb::bytes state) {
    const unsigned char* now = mt_bytes(random_type, generator);
    return state.size() == kStateBytes && std::memcmp(now, state.c_str(), kStateBytes) == 0;
}

// The buffer formats whose entries are equal exactly when their bytes are (integers and bools).
bool integer_format(const char* format) {
    if (format == nullptr) return false;
    if (*format == '<' || *format == '>' || *format == '=' || *format == '@' || *format == '!') ++format;
    return format[0] != '\0' && format[1] == '\0' && std::strchr("bBhHiIlLqQ?", format[0]) != nullptr;
}

struct Buffer {
    Py_buffer view{};
    bool held = false;
    ~Buffer() {
        if (held) PyBuffer_Release(&view);
    }
    bool get(PyObject* object) {
        if (PyObject_GetBuffer(object, &view, PyBUF_RECORDS_RO) != 0) {
            PyErr_Clear();
            return false;
        }
        held = true;
        return true;
    }
};

// Whether a C-contiguous buffer: its strides are those of its shape and item size.
bool c_contiguous(const Py_buffer& view) {
    if (view.strides == nullptr) return true;
    Py_ssize_t stride = view.itemsize;
    for (int axis = view.ndim - 1; axis >= 0; --axis) {
        if (view.shape[axis] > 1 && view.strides[axis] != stride) return false;
        stride *= view.shape[axis];
    }
    return true;
}

// _same_tableau's loop over two tuples of arrays (sdim/program.py): 1 or 0 where it is sure,
// -1 where the Python loop must decide (an object other than None or an exact ndarray, arrays
// of other formats, of a format that is not an integer's, not C-contiguous or above `limit`
// bytes).  Each pair is one of: both None; one None (0); two arrays of one integer format whose
// shapes differ (0) or whose bytes are compared.
int same_small_int_arrays(nb::handle ndarray_type, nb::tuple a, nb::tuple b, Py_ssize_t limit) {
    const size_t count = a.size();
    if (b.size() != count) return -1;
    int answer = 1;
    for (size_t i = 0; i < count && answer == 1; ++i) {
        PyObject* x = a[i].ptr();
        PyObject* y = b[i].ptr();
        if (x == Py_None || y == Py_None) {
            if (x != y) answer = 0;
            continue;
        }
        if (Py_TYPE(x) != reinterpret_cast<PyTypeObject*>(ndarray_type.ptr()) ||
            Py_TYPE(y) != reinterpret_cast<PyTypeObject*>(ndarray_type.ptr()))
            return -1;
        Buffer bx, by;
        if (!bx.get(x) || !by.get(y)) return -1;
        if (std::strcmp(bx.view.format ? bx.view.format : "B", by.view.format ? by.view.format : "B") != 0 ||
            bx.view.itemsize != by.view.itemsize || !integer_format(bx.view.format))
            return -1;
        if (bx.view.ndim != by.view.ndim) {
            answer = 0;
            continue;
        }
        bool same_shape = true;
        for (int axis = 0; axis < bx.view.ndim; ++axis) same_shape &= bx.view.shape[axis] == by.view.shape[axis];
        if (!same_shape) {
            answer = 0;
            continue;
        }
        if (bx.view.len > limit || !c_contiguous(bx.view) || !c_contiguous(by.view)) return -1;
        if (std::memcmp(bx.view.buf, by.view.buf, static_cast<size_t>(bx.view.len)) != 0) answer = 0;
    }
    return answer;
}

}  // namespace

void bind_cache_checks(nb::module_& m) {
    m.def("mt_state", &mt_state, "random_type"_a, "generator"_a);
    m.def("mt_state_equals", &mt_state_equals, "random_type"_a, "generator"_a, "state"_a);
    m.def("same_small_int_arrays", &same_small_int_arrays, "ndarray_type"_a, "a"_a, "b"_a, "limit"_a);
}

}  // namespace sdim_native
