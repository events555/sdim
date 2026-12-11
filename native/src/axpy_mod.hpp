// y[i] = (y[i] + c * x[i]) mod q, the kernel that sets up the native build.
#pragma once

#include <cstddef>
#include <cstdint>

#include "cpu.hpp"

namespace sdim_native {

// Adds c times x to y mod q, entry by entry, in place.
//
// Requires 2 <= q < 2**31, 0 <= c < q, and every entry of x and y in [0, q). The result is the
// exact residue, so every instruction set gives the same bytes. Odd q uses Montgomery
// multiplication with R = 2**32, as sdim/dem.py does; q = 2 is an AND and an XOR; other even q
// use the scalar product, which is below 2**62 and fits in 64 bits.
void axpy_mod(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q, Isa isa);

}  // namespace sdim_native
