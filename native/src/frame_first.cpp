// Small steps of a frame sampler's first call (sdim/program.py) that cost more in NumPy calls than
// in work: the default tableau of Program.__init__, the copies of _fresh_tableau and the check of
// _starts_in_basis_state.  Each gives what the Python code gives, or None where that code must run.
#include "compile.hpp"
#include "numpy_out.hpp"

#include <cstdint>
#include <cstring>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// numpy.ndarray, looked up once with the GIL held.
PyTypeObject* ndarray_type() {
    static PyObject* type = nullptr;
    if (type == nullptr) {
        PyObject* numpy = PyImport_ImportModule("numpy");
        if (numpy == nullptr) throw nb::python_error();
        PyObject* found = PyObject_GetAttrString(numpy, "ndarray");
        Py_DECREF(numpy);
        if (found == nullptr) throw nb::python_error();
        type = found;
    }
    return reinterpret_cast<PyTypeObject*>(type);
}

// The int64 data of `array` when it is an exact numpy.ndarray of dtype int64 (NumPy's own dtype
// object, so of the native byte order), C-contiguous, of ndim dimensions of the given sizes; a
// view to release, or false.
bool int64_view(PyObject* array, int ndim, Py_ssize_t rows, Py_ssize_t cols, Py_buffer& view) {
    auto& np = numpy_out_detail::numpy();
    if (!np.ok() || Py_TYPE(array) != ndarray_type()) return false;
    PyObject* dtype = PyObject_GetAttrString(array, "dtype");
    if (dtype == nullptr) throw nb::python_error();
    const bool same = dtype == np.i64;
    Py_DECREF(dtype);
    if (!same) return false;
    if (PyObject_GetBuffer(array, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Clear();
        return false;
    }
    if (view.ndim != ndim || view.itemsize != 8 || view.shape[0] != rows || (ndim == 2 && view.shape[1] != cols)) {
        PyBuffer_Release(&view);
        return false;
    }
    return true;
}

// numpy.empty((rows,) for a vector, else (rows, cols), int64), with its data at `data`.
nb::object empty_int64(bool vector, size_t rows, size_t cols, int64_t*& data) {
    auto& np = numpy_out_detail::numpy();
    PyObject* shape = vector ? PyLong_FromSize_t(rows)
                                : Py_BuildValue("(nn)", static_cast<Py_ssize_t>(rows), static_cast<Py_ssize_t>(cols));
    if (shape == nullptr) throw nb::python_error();
    PyObject* args[2] = {shape, np.i64};
    PyObject* array = PyObject_Vectorcall(np.empty, args, 2, nullptr);
    Py_DECREF(shape);
    if (array == nullptr) throw nb::python_error();
    nb::object owned = nb::steal(array);
    Py_buffer view;
    if (PyObject_GetBuffer(array, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) throw nb::python_error();
    data = static_cast<int64_t*>(view.buf);
    PyBuffer_Release(&view);
    return owned;
}

// Largest tableau block made here: np.zeros of a larger one gets lazily zeroed pages, which a
// filled numpy.empty would touch.
constexpr size_t kMaxBlockBytes = size_t{1} << 22;

// The six arrays of tableau_prime.default_extended_tableau(n, d), in the order it makes them:
// (phase_vector, z_block, x_block, destab_phase_vector, destab_z_block, destab_x_block), the z
// and destab_x blocks being the identity.  None for a large n.
nb::object tableau_identity(int64_t n) {
    if (n < 0 || static_cast<uint64_t>(n) > (kMaxBlockBytes >> 3)
        || static_cast<size_t>(n) * static_cast<size_t>(n) * 8 > kMaxBlockBytes || !numpy_out_detail::numpy().ok())
        return nb::none();
    const size_t m = static_cast<size_t>(n);
    int64_t* p;
    auto vector = [&]() {
        nb::object a = empty_int64(true, m, 0, p);
        std::memset(p, 0, m * 8);
        return a;
    };
    auto block = [&](bool identity) {
        nb::object a = empty_int64(false, m, m, p);
        std::memset(p, 0, m * m * 8);
        if (identity)
            for (size_t i = 0; i < m; ++i) p[i * (m + 1)] = 1;
        return a;
    };
    nb::object phase = vector();
    nb::object z = block(true);
    nb::object x = block(false);
    nb::object destab_phase = vector();
    nb::object destab_z = block(false);
    nb::object destab_x = block(true);
    return nb::make_tuple(phase, z, x, destab_phase, destab_z, destab_x);
}

// The copies of _fresh_tableau: (x, z, ph, dx, dz, dph) copied as array.copy() copies them,
// when the six are distinct exact ndarrays of int64, C-contiguous, the blocks (n, n) and the
// vectors (n,).  None otherwise.
nb::object tableau_copies(nb::handle x, nb::handle z, nb::handle ph, nb::handle dx, nb::handle dz, nb::handle dph,
                          int64_t n) {
    if (n < 0) return nb::none();
    PyObject* arrays[6] = {x.ptr(), z.ptr(), ph.ptr(), dx.ptr(), dz.ptr(), dph.ptr()};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < i; ++j)
            if (arrays[i] == arrays[j]) return nb::none();
    Py_buffer views[6];
    int held = 0;
    auto release = [&]() {
        for (int i = 0; i < held; ++i) PyBuffer_Release(&views[i]);
        held = 0;
    };
    const Py_ssize_t m = static_cast<Py_ssize_t>(n);
    try {
        for (int i = 0; i < 6; ++i) {
            const bool vector = i == 2 || i == 5;
            if (!int64_view(arrays[i], vector ? 1 : 2, m, m, views[i])) {
                release();
                return nb::none();
            }
            ++held;
        }
        nb::object copies[6];
        for (int i = 0; i < 6; ++i) {
            const bool vector = i == 2 || i == 5;
            int64_t* p;
            copies[i] = empty_int64(vector, static_cast<size_t>(n), static_cast<size_t>(n), p);
            if (views[i].len) std::memcpy(p, views[i].buf, static_cast<size_t>(views[i].len));
        }
        release();
        return nb::make_tuple(copies[0], copies[1], copies[2], copies[3], copies[4], copies[5]);
    } catch (...) {
        release();
        throw;
    }
}

// `not x.any() or not (x % d != 0).any()` for an exact int64 ndarray x, C-contiguous, of any
// shape, and an int d in [1, 2**63): whether every entry is a multiple of d.  None otherwise.
nb::object basis_state(nb::handle x, nb::handle d) {
    if (!PyLong_CheckExact(d.ptr())) return nb::none();
    int overflow = 0;
    const long long dv = PyLong_AsLongLongAndOverflow(d.ptr(), &overflow);
    if (overflow || dv < 1) {
        if (PyErr_Occurred()) throw nb::python_error();
        return nb::none();
    }
    auto& np = numpy_out_detail::numpy();
    if (!np.ok() || Py_TYPE(x.ptr()) != ndarray_type()) return nb::none();
    PyObject* dtype = PyObject_GetAttrString(x.ptr(), "dtype");
    if (dtype == nullptr) throw nb::python_error();
    const bool same = dtype == np.i64;
    Py_DECREF(dtype);
    if (!same) return nb::none();
    Py_buffer view;
    if (PyObject_GetBuffer(x.ptr(), &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyErr_Clear();
        return nb::none();
    }
    const auto* p = static_cast<const int64_t*>(view.buf);
    const size_t count = static_cast<size_t>(view.len) / 8;
    bool all = true;
    for (size_t i = 0; i < count && all; ++i) all = p[i] % dv == 0;
    PyBuffer_Release(&view);
    return nb::bool_(all);
}

}  // namespace

void bind_frame_first(nb::module_& m) {
    m.def("tableau_identity", &tableau_identity, "n"_a);
    m.def("tableau_copies", &tableau_copies, "x"_a, "z"_a, "ph"_a, "dx"_a, "dz"_a, "dph"_a, "n"_a);
    m.def("basis_state", &basis_state, "x"_a, "d"_a);
}

}  // namespace sdim_native
