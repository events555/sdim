// Run-time choice of the instruction set of a kernel.
#pragma once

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

// Whether this build has kernels for `isa` and the CPU and the operating system support it.
bool isa_supported(Isa isa);

// Every supported instruction set, scalar first.
std::vector<Isa> supported_isas();

// The most capable supported instruction set, chosen once per process.
Isa best_isa();

}  // namespace sdim_native
