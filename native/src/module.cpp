// The Python module sdim._native.
//
// sdim imports it lazily, through sdim._accel, and never at `import sdim`. Each kernel has a
// numba twin in sdim._accel that gives the same bytes; the twin runs when this module is absent.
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
    m.doc() = "The optional C++ kernels of sdim. Use them through sdim._accel.";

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
        {
            nb::gil_scoped_release release;
            sdim_native::axpy_mod(py, px, n, static_cast<uint64_t>(c), static_cast<uint64_t>(q), chosen);
        }
    }, "y"_a.noconvert(), "x"_a.noconvert(), "c"_a, "q"_a, "isa"_a = "auto",
       "y[i] = (y[i] + c * x[i]) mod q in place. Every entry of x and y must be in [0, q).");
}
