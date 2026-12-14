// NumPy arrays returned to Python.  A small array is made by numpy.empty and filled with a copy:
// that costs a fraction of wrapping a buffer as nanobind does (a capsule, then NumPy reads the
// buffer protocol and parses its format), which dominates calls that return many small arrays.  A
// large one is wrapped without a copy.  Either way the array is C-contiguous, aligned, writeable
// and of the same dtype, shape and values.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace sdim_native {

namespace numpy_out_detail {

// numpy.empty and the dtypes made here, looked up once with the GIL held.
struct Numpy {
    PyObject* empty = nullptr;
    PyObject* f64 = nullptr;
    PyObject* i64 = nullptr;
    PyObject* i32 = nullptr;
    PyObject* u64 = nullptr;
    PyObject* u8 = nullptr;
    PyObject* boolean = nullptr;
    bool failed = false;

    bool ok() {
        if (empty != nullptr) return true;
        if (failed) return false;
        PyObject* numpy = PyImport_ImportModule("numpy");
        PyObject* dtype = numpy ? PyObject_GetAttrString(numpy, "dtype") : nullptr;
        PyObject* fn = numpy ? PyObject_GetAttrString(numpy, "empty") : nullptr;
        constexpr int kTypes = 6;
        PyObject* got[kTypes] = {};
        const char* names[kTypes] = {"float64", "int64", "int32", "uint64", "uint8", "bool"};
        bool all = dtype != nullptr && fn != nullptr;
        for (int k = 0; all && k < kTypes; ++k) {
            got[k] = PyObject_CallFunction(dtype, "s", names[k]);
            all = got[k] != nullptr;
        }
        Py_XDECREF(numpy);
        Py_XDECREF(dtype);
        if (!all) {
            PyErr_Clear();
            Py_XDECREF(fn);
            for (PyObject* g : got) Py_XDECREF(g);
            failed = true;
            return false;
        }
        f64 = got[0], i64 = got[1], i32 = got[2], u64 = got[3], u8 = got[4], boolean = got[5];
        empty = fn;     // last: set once everything it needs is in place
        return true;
    }

    template <typename T>
    PyObject* dtype() const {
        if constexpr (std::is_same_v<T, double>) return f64;
        else if constexpr (std::is_same_v<T, int64_t>) return i64;
        else if constexpr (std::is_same_v<T, int32_t>) return i32;
        else if constexpr (std::is_same_v<T, uint64_t>) return u64;
        else if constexpr (std::is_same_v<T, uint8_t>) return u8;
        else if constexpr (std::is_same_v<T, bool>) return boolean;
        else static_assert(sizeof(T) == 0, "no NumPy dtype for this type");
    }
};

inline Numpy& numpy() {
    static Numpy instance;
    return instance;
}

// Arrays up to this size are copied into numpy.empty; larger ones are wrapped.
constexpr size_t kCopyBytes = size_t{1} << 15;

}  // namespace numpy_out_detail

// A new NumPy array of T of shape (rows,) when cols == 0, else (rows, cols), holding a copy of
// the rows * max(cols, 1) values at data, made by numpy.empty; None if numpy.empty is not at hand.
template <typename T>
nb::object numpy_copy(const void* data, size_t rows, size_t cols = 0) {
    auto& np = numpy_out_detail::numpy();
    if (!np.ok()) return nb::none();
    PyObject* shape = cols == 0 ? PyLong_FromSize_t(rows)
                                : Py_BuildValue("(nn)", static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols));
    if (shape == nullptr) throw nb::python_error();
    PyObject* args[2] = {shape, np.dtype<T>()};
    PyObject* array = PyObject_Vectorcall(np.empty, args, 2, nullptr);
    Py_DECREF(shape);
    if (array == nullptr) throw nb::python_error();
    const size_t bytes = rows * (cols == 0 ? 1 : cols) * sizeof(T);
    if (bytes != 0) {
        Py_buffer view;
        if (PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            Py_DECREF(array);
            throw nb::python_error();
        }
        if (static_cast<size_t>(view.len) != bytes) {
            PyBuffer_Release(&view);
            Py_DECREF(array);
            throw std::runtime_error("numpy.empty made an array of another size");
        }
        std::memcpy(view.buf, data, bytes);
        PyBuffer_Release(&view);
    }
    return nb::steal(array);
}

// numpy.empty of T of shape (rows,) or (rows, cols), zero-filled when zeroed; None if numpy.empty
// is not at hand or the array is large.
template <typename T>
nb::object numpy_fresh(size_t rows, size_t cols, bool zeroed) {
    const size_t bytes = rows * (cols == 0 ? 1 : cols) * sizeof(T);
    auto& np = numpy_out_detail::numpy();
    if (bytes > numpy_out_detail::kCopyBytes || !np.ok()) return nb::none();
    PyObject* shape = cols == 0 ? PyLong_FromSize_t(rows)
                                : Py_BuildValue("(nn)", static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols));
    if (shape == nullptr) throw nb::python_error();
    PyObject* args[2] = {shape, np.dtype<T>()};
    PyObject* array = PyObject_Vectorcall(np.empty, args, 2, nullptr);
    Py_DECREF(shape);
    if (array == nullptr) throw nb::python_error();
    if (zeroed && bytes != 0) {
        Py_buffer view;
        if (PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            Py_DECREF(array);
            throw nb::python_error();
        }
        std::memset(view.buf, 0, static_cast<size_t>(view.len));
        PyBuffer_Release(&view);
    }
    return nb::steal(array);
}

// The values at data (owned by `owner`) as a NumPy array of shape (rows,) or (rows, cols):
// a copy when small, else the buffer itself, kept alive by owner.
template <typename T>
nb::object numpy_wrap(T* data, size_t rows, size_t cols, nb::capsule owner) {
    const size_t count = rows * (cols == 0 ? 1 : cols);
    if (count * sizeof(T) <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<T>(data, rows, cols);
        if (!made.is_none()) return made;
    }
    if (cols == 0) return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data, {rows}, owner).cast();
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data, {rows, cols}, owner).cast();
}

// values as a NumPy array of shape (rows,) or (rows, cols) (rows = values.size() by default).
template <typename T>
nb::object numpy_array(std::vector<T>&& values, size_t rows, size_t cols = 0) {
    if (values.size() * sizeof(T) <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<T>(values.data(), rows, cols);
        if (!made.is_none()) return made;
    }
    auto* data = new std::vector<T>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    if (cols == 0) return nb::ndarray<nb::numpy, T, nb::ndim<1>>(data->data(), {rows}, owner).cast();
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(data->data(), {rows, cols}, owner).cast();
}

template <typename T>
nb::object numpy_array(std::vector<T>&& values) {
    const size_t rows = values.size();
    return numpy_array<T>(std::move(values), rows);
}

// Bytes 0 and 1 as a NumPy bool array.
inline nb::object numpy_bools(std::vector<uint8_t>&& values) {
    const size_t n = values.size();
    if (n <= numpy_out_detail::kCopyBytes) {
        nb::object made = numpy_copy<bool>(values.data(), n);
        if (!made.is_none()) return made;
    }
    auto* data = new std::vector<uint8_t>(std::move(values));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<uint8_t>*>(p); });
    return nb::ndarray<nb::numpy, bool, nb::ndim<1>>(reinterpret_cast<bool*>(data->data()), {n}, owner).cast();
}

}  // namespace sdim_native
