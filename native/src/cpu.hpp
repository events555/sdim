// Run-time choice of the instruction set of a kernel.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace sdim_native {

// The instruction sets a kernel can be compiled for, from the least to the most capable on
// each architecture. Scalar is portable C++ and runs everywhere.
enum class Isa { scalar, sse2, avx2, avx512, neon };

// The name of an instruction set: "scalar", "sse2", "avx2", "avx512" or "neon".
std::string_view isa_name(Isa isa);

// The instruction set of a name, or false if the name is unknown.
bool isa_from_name(std::string_view name, Isa& out);

// The CPUID words and XCR0 that the x86-64 instruction sets are decided from: EAX of leaf 0, ECX and
// EDX of leaf 1, EBX of leaf 7, EAX of leaf 0x80000000 and ECX of leaf 0x80000001.  os_zmm: the
// operating system reports AVX-512 while XCR0 does not show its state yet (macOS).
struct X86Words {
    uint32_t max_leaf = 0, leaf1_ecx = 0, leaf1_edx = 0, leaf7_ebx = 0, max_ext_leaf = 0, ext1_ecx = 0;
    uint64_t xcr0 = 0;
    bool os_zmm = false;
};

// The x86-64 instruction sets (sse2, avx2, avx512) of a CPU with these words, on any machine:
// what isa_supported answers on x86-64 from the words of the CPU it runs on.
std::vector<Isa> x86_isas(const X86Words& w);

// Whether this build has kernels for `isa` and the CPU and the operating system support it.
bool isa_supported(Isa isa);

// Every supported instruction set, scalar first.
std::vector<Isa> supported_isas();

// The most capable supported instruction set, chosen once per process.
Isa best_isa();

}  // namespace sdim_native
