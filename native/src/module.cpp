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
}
