// sdim._native: the compiled kernels and the run-time choice of instruction set.
// sdim/_backend.py decides whether this module is used at all; call the kernels through it.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu.hpp"
#include "kernels.hpp"

namespace nb = nanobind;
using namespace sdim_native;

namespace {

struct Isa {
    const char *name;
    AxpyMod axpy_mod;
};

// Every copy this build contains, from the fastest to the most portable.
std::vector<Isa> compiled() {
    std::vector<Isa> isas;
#if SDIM_X86
    isas.push_back({"avx512", axpy_mod_avx512});
    isas.push_back({"avx2", axpy_mod_avx2});
    isas.push_back({"sse2", axpy_mod_sse2});
#endif
#if SDIM_ARM_NEON
    isas.push_back({"neon", axpy_mod_neon});
#endif
    isas.push_back({"scalar", axpy_mod_scalar});
    return isas;
}

bool runs_here(const std::string &name, const CpuFeatures &cpu) {
    if (name == "avx512") return cpu.avx512;
    if (name == "avx2") return cpu.avx2;
    if (name == "sse2") return cpu.sse2;
    if (name == "neon") return cpu.neon;
    return name == "scalar";
}

std::vector<Isa> available() {
    const CpuFeatures cpu = detect_cpu();
    std::vector<Isa> isas;
    for (const Isa &isa : compiled())
        if (runs_here(isa.name, cpu)) isas.push_back(isa);
    return isas;
}

Isa current = available().front();

using Row = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstRow = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "sdim's compiled kernels. Use them through sdim._backend, which checks arguments.";

    m.def("compiled_isas", [] {
        std::vector<std::string> names;
        for (const Isa &isa : compiled()) names.emplace_back(isa.name);
        return names;
    }, "The instruction sets this build has a copy of the kernels for, fastest first.");

    m.def("available_isas", [] {
        std::vector<std::string> names;
        for (const Isa &isa : available()) names.emplace_back(isa.name);
        return names;
    }, "The compiled instruction sets this CPU and operating system can run, fastest first.");

    m.def("isa", [] { return std::string(current.name); },
          "The instruction set the kernels run with: the fastest available one unless set_isa chose another.");

    m.def("set_isa", [](const std::string &name) {
        for (const Isa &isa : available()) {
            if (name == isa.name) {
                current = isa;
                return;
            }
        }
        throw nb::value_error(("instruction set " + name + " is not available here").c_str());
    }, nb::arg("name"), "Run the kernels with the named instruction set from available_isas().");

    m.def("axpy_mod", [](Row out, ConstRow a, ConstRow b, int64_t c, int64_t q) {
        if (q < 1 || q >= (int64_t(1) << 31)) throw nb::value_error("q must be in [1, 2**31)");
        const std::size_t n = out.shape(0);
        if (a.shape(0) != n || b.shape(0) != n) throw nb::value_error("rows must have the same length");
        int64_t *o = out.data();
        const int64_t *pa = a.data(), *pb = b.data();
        const AxpyMod kernel = current.axpy_mod;
        nb::gil_scoped_release release;
        kernel(o, pa, pb, n, c, q);
    }, nb::arg("out").noconvert(), nb::arg("a"), nb::arg("b"), nb::arg("c"), nb::arg("q"),
       "out[i] = (a[i] + c * b[i]) mod q for 1-d C-contiguous int64 rows and 1 <= q < 2**31.");
}
