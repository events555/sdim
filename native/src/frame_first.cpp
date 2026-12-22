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
    void* out = nullptr;
    PyObject* array = np.empty(np.i64, vector ? 1 : 2, rows, cols, out);
    if (array == nullptr) throw nb::python_error();
    data = static_cast<int64_t*>(out);
    return nb::steal(array);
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

// The body of sdim.program._fresh_tableau after its type checks, on `state`, the exact dict of
// initial.__getstate__(): False where it gives None, None where its Python code must run (any
// array that tableau_copies does not take), else the new tableau of `cls` (object.__new__) with
// the copies in `state`'s order and its _fast_key set, as that code makes it.
nb::object fresh_tableau(nb::handle state, nb::handle cls, nb::tuple keys, nb::handle atomic) {
    PyObject* s = state.ptr();
    // object.__new__ called from C below skips the check that refuses a class with another C base (a dict
    // made so has no keys table): cls's own tp_new must be object.__new__, as ExtendedTableau's is.
    if (!PyDict_CheckExact(s) || keys.size() != 6 || !PyType_Check(cls.ptr())
        || reinterpret_cast<PyTypeObject*>(cls.ptr())->tp_new != PyBaseObject_Type.tp_new)
        return nb::none();
    // A key's __eq__ in the lookups and comparisons below, cls's attribute lookup and the __eq__ of `keys`
    // are Python code, which can change `state`: what is read from it is held.
    nb::object held_n = nb::borrow(PyDict_GetItemString(s, "num_qudits"));
    nb::object held_d = nb::borrow(PyDict_GetItemString(s, "dimension"));
    PyObject* n = held_n.ptr();
    PyObject* d = held_d.ptr();
    if (n == nullptr || d == nullptr || !PyLong_CheckExact(n) || !PyLong_CheckExact(d)) return nb::bool_(false);
    int overflow = 0;
    const long long dv = PyLong_AsLongLongAndOverflow(d, &overflow);
    if (overflow || dv < 2 || dv >= (1LL << 31) || (dv % 2 == 0 && dv != 2)) {
        if (PyErr_Occurred()) throw nb::python_error();
        return nb::bool_(false);
    }
    const long long nv = PyLong_AsLongLongAndOverflow(n, &overflow);
    if (overflow) return nb::none();
    if (nv == -1 && PyErr_Occurred()) throw nb::python_error();
    nb::object held_arrays[6];
    PyObject* arrays[6];
    for (int i = 0; i < 6; ++i) {
        PyObject* a = PyDict_GetItemWithError(s, PyTuple_GET_ITEM(keys.ptr(), i));
        if (a == nullptr) {
            if (PyErr_Occurred()) throw nb::python_error();
            return nb::none();
        }
        held_arrays[i] = nb::borrow(a);
        arrays[i] = a;
    }
    // keys are (x, z, ph, dx, dz, dph), as tableau_copies takes them.
    nb::object copies = tableau_copies(arrays[0], arrays[1], arrays[2], arrays[3], arrays[4], arrays[5], nv);
    if (copies.is_none()) return nb::none();
    if (PyDict_GET_SIZE(s) != 8) {
        const Py_ssize_t size = PyDict_GET_SIZE(s);
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(s, &pos, &key, &value)) {
            nb::object held_key = nb::borrow(key), held_value = nb::borrow(value);
            bool array_key = false;
            for (int i = 0; i < 6 && !array_key; ++i) {
                const int same = PyObject_RichCompareBool(key, PyTuple_GET_ITEM(keys.ptr(), i), Py_EQ);
                if (same < 0) throw nb::python_error();
                array_key = same;
            }
            // A comparison changed state (Python's loop over it would raise): the Python code takes it.
            if (PyDict_GET_SIZE(s) != size) return nb::none();
            if (array_key) continue;
            const int known = PySequence_Contains(atomic.ptr(), reinterpret_cast<PyObject*>(Py_TYPE(value)));
            if (known < 0) throw nb::python_error();
            if (!known) return nb::bool_(false);
        }
    }
    auto c = [&](int i) { return PyTuple_GET_ITEM(copies.ptr(), i); };
    for (int i = 0; i < 6; ++i)
        if (PyDict_SetItem(s, PyTuple_GET_ITEM(keys.ptr(), i), c(i)) < 0) throw nb::python_error();
    nb::tuple empty = nb::steal<nb::tuple>(PyTuple_New(0));
    nb::object tableau = nb::steal(PyBaseObject_Type.tp_new(reinterpret_cast<PyTypeObject*>(cls.ptr()), empty.ptr(),
                                                            nullptr));
    if (!tableau.is_valid()) throw nb::python_error();
    nb::object dict = nb::steal(PyObject_GetAttrString(tableau.ptr(), "__dict__"));
    if (!dict.is_valid()) throw nb::python_error();
    if (PyDict_Update(dict.ptr(), s) < 0) throw nb::python_error();
    nb::object group = dv % 2 ? nb::make_tuple(nb::borrow(d), nb::borrow(d), 1)
                              : nb::make_tuple(nb::borrow(d), nb::int_(2 * dv), 2);
    nb::object key = nb::make_tuple(nb::borrow(c(0)), nb::borrow(c(1)), nb::borrow(c(2)), nb::borrow(c(3)), nb::borrow(c(4)),
                                 nb::borrow(c(5)), nb::borrow(d), nb::borrow(n), group);
    if (PyObject_SetAttrString(tableau.ptr(), "_fast_key", key.ptr()) < 0) throw nb::python_error();
    return tableau;
}

// The default arrays of sdim.program._store_build_ir's NoiseModel for `count` noise rows:
// (cdf_offset, cdf_data, table_offset, table_size, table_cdf, table_exponents), as np.full(count,
// -1), np.zeros(0), np.full(count, -1), np.zeros(count, int64), np.zeros(0), np.zeros((0, 4), int64).
// With supplied columns, return None in the two slots the caller replaces from store_ir.
nb::object noise_defaults(int64_t count, bool supplied) {
    auto& np = numpy_out_detail::numpy();
    if (count < 0 || !np.ok()) return nb::none();
    const size_t m = static_cast<size_t>(count);
    void* out = nullptr;
    auto make = [&](PyObject* dtype, int nd, size_t rows, size_t cols) {
        PyObject* a = np.empty(dtype, nd, rows, cols, out);
        if (a == nullptr) throw nb::python_error();
        return nb::steal(a);
    };
    nb::object cdf_offset = make(np.i64, 1, m, 0);
    for (size_t i = 0; i < m; ++i) static_cast<int64_t*>(out)[i] = -1;
    nb::object table_offset = nb::none(), table_size = nb::none();
    if (!supplied) {
        table_offset = make(np.i64, 1, m, 0);
        for (size_t i = 0; i < m; ++i) static_cast<int64_t*>(out)[i] = -1;
        table_size = make(np.i64, 1, m, 0);
        if (m) std::memset(out, 0, m * 8);
    }
    nb::object cdf_data = make(np.f64, 1, 0, 0);
    nb::object table_cdf = make(np.f64, 1, 0, 0);
    nb::object table_exponents = make(np.i64, 2, 0, 4);
    return nb::make_tuple(cdf_offset, cdf_data, table_offset, table_size, table_cdf, table_exponents);
}

}  // namespace

void bind_frame_first(nb::module_& m) {
    m.def("tableau_identity", &tableau_identity, "n"_a);
    m.def("tableau_copies", &tableau_copies, "x"_a, "z"_a, "ph"_a, "dx"_a, "dz"_a, "dph"_a, "n"_a);
    m.def("basis_state", &basis_state, "x"_a, "d"_a);
    m.def("fresh_tableau", &fresh_tableau, "state"_a, "cls"_a, "keys"_a, "atomic"_a);
    m.def("noise_defaults", [](int64_t count) { return noise_defaults(count, false); }, "count"_a);
    m.def("noise_defaults_with_columns", [](int64_t count) { return noise_defaults(count, true); }, "count"_a);
}

}  // namespace sdim_native
