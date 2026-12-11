// y[i] = (y[i] + c * x[i]) mod q, the kernel that sets up the native build.
#pragma once

#include <cstddef>
#include <cstdint>

#include "cpu.hpp"

namespace sdim_native {

// The bits of the value axpy_mod returns: an entry of y, or of x, was outside [0, q).
inline constexpr unsigned kBadY = 1;
inline constexpr unsigned kBadX = 2;

// Adds c times x to y mod q, entry by entry, in place, and checks the inputs in the same pass.
//
// Requires 2 <= q < 2**31 and 0 <= c < q. x and y are either the same array or do not overlap.
// For entries of x and y in [0, q) the result is the exact residue, so every instruction set
// gives the same bytes. Odd q uses Montgomery multiplication with R = 2**32, as sdim/dem.py does;
// q = 2 is an AND and an XOR; other even q use the scalar product, which is below 2**62 and fits
// in 64 bits. Returns kBadY | kBadX for the arrays that had an entry outside [0, q), 0 if none
// did; y then holds unspecified values.
unsigned axpy_mod(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q, Isa isa);

}  // namespace sdim_native
