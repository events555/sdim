// The Python module sdim._native.
//
// sdim imports it lazily, through sdim._backend, and never at `import sdim`.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "axpy_mod.hpp"
#include "cpu.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Int64Vector = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using BoolVector = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
void bind_dense_rows(nb::module_& m) {
    using Values = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Rows = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    m.def("scatter_rows", [](ConstInt64Vector offsets, ConstInt64Vector cols, Values values, Rows out) {
        const auto n = out.shape(0), width = out.shape(1), entries = cols.shape(0);
        if (offsets.shape(0) != n + 1 || entries != values.shape(0))
            throw nb::value_error("inconsistent sparse row shapes");
        if (reinterpret_cast<std::uintptr_t>(offsets.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(cols.data()) % alignof(int64_t) ||
            reinterpret_cast<std::uintptr_t>(values.data()) % alignof(T) ||
            reinterpret_cast<std::uintptr_t>(out.data()) % alignof(T))
            throw nb::value_error("scatter_rows needs aligned arrays");
        if (offsets.data()[0] != 0 || static_cast<uint64_t>(offsets.data()[n]) != entries)
            throw nb::value_error("sparse offsets must cover every entry");
        nb::gil_scoped_release release;
        std::size_t pos = 0;
        for (std::size_t r = 0; r < n; ++r) {
            const auto end = static_cast<uint64_t>(offsets.data()[r + 1]);
            if (end < pos || end > entries)
                throw nb::value_error("sparse offsets must be nondecreasing and within the entry array");
            for (; pos < end; ++pos) {
                auto c = cols.data()[pos];
                if (c < 0) c += static_cast<int64_t>(width);
                if (static_cast<uint64_t>(c) >= width)
                    throw nb::index_error("detector index out of bounds");
                out.data()[r * width + static_cast<std::size_t>(c)] = values.data()[pos];
            }
        }
    }, "offsets"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert(), "out"_a.noconvert());
}

sdim_native::Isa resolve_isa(const std::string& name) {
    if (name == "auto") {
        return sdim_native::best_isa();
    }
    sdim_native::Isa isa;
    if (!sdim_native::isa_from_name(name, isa)) {
        throw nb::value_error(("unknown isa '" + name + "': use 'auto', 'scalar', 'sse2', 'avx2', 'avx512' or 'neon'").c_str());
    }
    if (!sdim_native::isa_supported(isa)) {
        throw nb::value_error(("isa '" + name + "' is not supported by this CPU or this build of sdim._native").c_str());
    }
    return isa;
}

// Reads a Python int that fits in int64 into out. False for any other object (bool, a subclass
// of int, None, an int beyond int64): the caller then takes its Python path.
bool exact_int64(PyObject* value, int64_t& out) {
    if (!PyLong_CheckExact(value)) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(value, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

// See instruction_fields below.
bool read_instruction_fields(nb::handle operations, int64_t* gid, int64_t* qudit, int64_t* target,
                             bool* qudit_none, bool* target_none, std::size_t count) {
    PyObject* ops = operations.ptr();
    if (!PyList_CheckExact(ops) || static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) return false;
    PyObject* names[3] = {PyUnicode_InternFromString("gate_id"), PyUnicode_InternFromString("qudit_index"),
                          PyUnicode_InternFromString("target_index")};
    bool ok = names[0] && names[1] && names[2];
    for (std::size_t i = 0; ok && i < count; ++i) {
        // Reading an attribute can run Python code, which could change the list.
        if (static_cast<std::size_t>(PyList_GET_SIZE(ops)) != count) {
            ok = false;
            break;
        }
        PyObject* item = PyList_GET_ITEM(ops, static_cast<Py_ssize_t>(i));
        Py_INCREF(item);
        for (int f = 0; ok && f < 3; ++f) {
            PyObject* value = PyObject_GetAttr(item, names[f]);
            if (value == nullptr) {
                ok = false;
                break;
            }
            int64_t v = 0;
            if (f == 0) {
                ok = exact_int64(value, gid[i]);
            } else if (value == Py_None) {
                (f == 1 ? qudit_none : target_none)[i] = true;
                (f == 1 ? qudit : target)[i] = 0;
            } else {
                ok = exact_int64(value, v);
                (f == 1 ? qudit_none : target_none)[i] = false;
                (f == 1 ? qudit : target)[i] = v;
            }
            Py_DECREF(value);
        }
        Py_DECREF(item);
    }
    for (PyObject* name : names) Py_XDECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    return ok;
}

// See flat_generators below. Returns None for anything but lists of plain dicts of Python ints in int64.
nb::object flat_generators(nb::handle mechanisms) {
    PyObject* mechs = mechanisms.ptr();
    if (!PyList_CheckExact(mechs)) return nb::none();
    PyObject* name = PyUnicode_InternFromString("generators");
    if (name == nullptr) {
        PyErr_Clear();
        return nb::none();
    }
    // The generator lists, held so that the second pass reads the same objects.
    std::vector<nb::object> lists;
    const auto n_mechs = static_cast<std::size_t>(PyList_GET_SIZE(mechs));
    lists.reserve(n_mechs);
    std::size_t n_gens = 0, n_entries = 0;
    bool ok = true;
    for (std::size_t i = 0; ok && i < static_cast<std::size_t>(PyList_GET_SIZE(mechs)); ++i) {
        PyObject* mech = PyList_GET_ITEM(mechs, static_cast<Py_ssize_t>(i));
        Py_INCREF(mech);
        PyObject* gens = PyObject_GetAttr(mech, name);
        Py_DECREF(mech);
        if (gens == nullptr || !PyList_CheckExact(gens)) {
            Py_XDECREF(gens);
            ok = false;
            break;
        }
        lists.push_back(nb::steal(gens));
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        for (std::size_t g = 0; g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen)) {
                ok = false;
                break;
            }
            n_entries += static_cast<std::size_t>(PyDict_GET_SIZE(gen));
        }
        n_gens += k;
    }
    Py_DECREF(name);
    if (PyErr_Occurred()) PyErr_Clear();
    if (!ok || lists.size() != n_mechs || static_cast<std::size_t>(PyList_GET_SIZE(mechs)) != n_mechs)
        return nb::none();
    // Only list and dict reads below, which run no Python code. A generators property of a later
    // mechanism could still have changed an earlier list or dict, so every write is bounds-checked.
    auto* counts = new int64_t[n_mechs + 1];
    auto* sizes = new int64_t[n_gens + 1];
    auto* tgt = new int64_t[n_entries + 1];
    auto* val = new int64_t[n_entries + 1];
    std::size_t gi = 0, ei = 0;
    for (std::size_t i = 0; ok && i < n_mechs; ++i) {
        PyObject* gens = lists[i].ptr();
        const auto k = static_cast<std::size_t>(PyList_GET_SIZE(gens));
        counts[i] = static_cast<int64_t>(k);
        for (std::size_t g = 0; ok && g < k; ++g) {
            PyObject* gen = PyList_GET_ITEM(gens, static_cast<Py_ssize_t>(g));
            if (!PyDict_CheckExact(gen) || gi >= n_gens ||
                static_cast<std::size_t>(PyDict_GET_SIZE(gen)) > n_entries - ei) {
                ok = false;
                break;
            }
            const auto size = static_cast<std::size_t>(PyDict_GET_SIZE(gen));
            sizes[gi++] = static_cast<int64_t>(size);
            Py_ssize_t pos = 0;
            PyObject *key, *value;
            while (PyDict_Next(gen, &pos, &key, &value)) {
                if (ei >= n_entries || !exact_int64(key, tgt[ei]) || !exact_int64(value, val[ei])) {
                    ok = false;
                    break;
                }
                ++ei;
            }
        }
    }
    auto release = [](void* p) noexcept { delete[] static_cast<int64_t*>(p); };
    nb::capsule own_counts(counts, release), own_sizes(sizes, release), own_tgt(tgt, release), own_val(val, release);
    if (!ok || gi != n_gens || ei != n_entries) return nb::none();
    using Out = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
    return nb::make_tuple(Out(counts, {n_mechs}, own_counts).cast(), Out(sizes, {n_gens}, own_sizes).cast(),
                          Out(tgt, {n_entries}, own_tgt).cast(), Out(val, {n_entries}, own_val).cast());
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "The optional C++ kernels of sdim. Use them through sdim._backend.";

    bind_dense_rows<uint8_t>(m);
    bind_dense_rows<uint16_t>(m);
    bind_dense_rows<uint32_t>(m);
    bind_dense_rows<int64_t>(m);

    m.def("best_isa", [] { return std::string(sdim_native::isa_name(sdim_native::best_isa())); },
          "The instruction set the kernels use by default on this CPU.");

    m.def("supported_isas", [] {
        std::vector<std::string> out;
        for (auto isa : sdim_native::supported_isas()) {
            out.emplace_back(sdim_native::isa_name(isa));
        }
        return out;
    }, "Every instruction set this build and this CPU support, scalar first.");

    m.def("axpy_mod", [](Int64Vector y, ConstInt64Vector x, int64_t c, int64_t q, const std::string& isa) {
        if (q < 2 || q >= (int64_t{1} << 31)) {
            throw nb::value_error("q must be in 2 .. 2**31 - 1");
        }
        if (c < 0 || c >= q) {
            throw nb::value_error("c must be in [0, q)");
        }
        if (x.shape(0) != y.shape(0)) {
            throw nb::value_error("x and y must have the same length");
        }
        sdim_native::Isa chosen = resolve_isa(isa);
        int64_t* py = y.data();
        const int64_t* px = x.data();
        std::size_t n = y.shape(0);
        // The SIMD loops read a block of x before they write the block of y, so x and y must be
        // the same array or not overlap (sdim._backend copies x otherwise).
        const auto ax = reinterpret_cast<std::uintptr_t>(px), ay = reinterpret_cast<std::uintptr_t>(py);
        const std::uintptr_t bytes = n * sizeof(int64_t);
        if (ax != ay && n > 0 && ax < ay + bytes && ay < ax + bytes) {
            throw nb::value_error("x and y overlap without being the same array; pass a copy of x");
        }
        unsigned bad;
        {
            nb::gil_scoped_release release;
            bad = sdim_native::axpy_mod(py, px, n, static_cast<uint64_t>(c), static_cast<uint64_t>(q), chosen);
        }
        if (bad & sdim_native::kBadY) {
            throw nb::value_error("every entry of y must be in [0, q)");
        }
        if (bad & sdim_native::kBadX) {
            throw nb::value_error("every entry of x must be in [0, q)");
        }
    }, "y"_a.noconvert(), "x"_a.noconvert(), "c"_a, "q"_a, "isa"_a = "auto",
       "y[i] = (y[i] + c * x[i]) mod q in place. Every entry of x and y must be in [0, q): the check "
       "runs in the same pass, and a ValueError leaves y with unspecified values. x and y are the "
       "same array or do not overlap.");

    m.def("instruction_fields", [](nb::handle operations, Int64Vector gid, Int64Vector qudit, Int64Vector target,
                                   BoolVector qudit_none, BoolVector target_none) {
        const auto count = gid.shape(0);
        if (qudit.shape(0) != count || target.shape(0) != count || qudit_none.shape(0) != count ||
            target_none.shape(0) != count)
            throw nb::value_error("the output arrays must have the same length");
        return read_instruction_fields(operations, gid.data(), qudit.data(), target.data(), qudit_none.data(),
                                       target_none.data(), count);
    }, "operations"_a, "gate_id"_a.noconvert(), "qudit"_a.noconvert(), "target"_a.noconvert(),
       "qudit_none"_a.noconvert(), "target_none"_a.noconvert(),
       "Reads gate_id, qudit_index and target_index of every object of the list `operations` into "
       "the arrays, with None as True in the masks (and 0 in the values). Returns False, with the "
       "arrays unspecified, unless `operations` is a list as long as the arrays, every gate_id is a "
       "Python int and every index a Python int or None, all within int64; bools, int subclasses "
       "and attributes that raise give False too.");

    m.def("flat_generators", &flat_generators, "mechanisms"_a,
          "(n_gens, sizes, targets, values) as int64 arrays for a list of mechanisms whose `generators` "
          "are lists of plain dicts from Python ints to Python ints, all within int64: the number of "
          "generators of each mechanism, the size of each generator, and the keys and values of every "
          "generator in dict order. None for anything else.");
}
