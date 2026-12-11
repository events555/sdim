// The kernels of sdim's native extension, written once and compiled into one translation unit per
// instruction set (axpy_<isa>.cpp). Each unit defines its functions with SDIM_DEFINE_KERNELS under
// its own target, so the compiler may vectorize each copy for that instruction set only, and
// dispatch.cpp picks one copy at run time.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SDIM_X86 1
#else
#define SDIM_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
#define SDIM_ARM_NEON 1
#else
#define SDIM_ARM_NEON 0
#endif

// GCC and Clang take a per-function target; MSVC gets /arch per file from CMakeLists.txt.
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_TARGET(isa) __attribute__((target(isa)))
#else
#define SDIM_TARGET(isa)
#endif

namespace sdim_native {

// out[i] = (a[i] + c * b[i]) mod q, with the result in [0, q) for any int64 inputs and
// 1 <= q < 2**31. Every operand is reduced first, so c * b < 2**62 and the sum fits in int64.
// out may be a or b. The numba twin is sdim._backend._axpy_mod_numba.
using AxpyMod = void (*)(int64_t *out, const int64_t *a, const int64_t *b, std::size_t n,
                         int64_t c, int64_t q);

#define SDIM_DEFINE_KERNELS(SUFFIX, ATTR)                                                       \
    ATTR void axpy_mod_##SUFFIX(int64_t *out, const int64_t *a, const int64_t *b,              \
                                std::size_t n, int64_t c, int64_t q) {                         \
        int64_t cm = c % q;                                                                     \
        if (cm < 0) cm += q;                                                                    \
        for (std::size_t i = 0; i < n; ++i) {                                                   \
            int64_t x = a[i] % q;                                                               \
            if (x < 0) x += q;                                                                  \
            int64_t y = b[i] % q;                                                               \
            if (y < 0) y += q;                                                                  \
            out[i] = (x + cm * y) % q;                                                          \
        }                                                                                       \
    }

void axpy_mod_scalar(int64_t *, const int64_t *, const int64_t *, std::size_t, int64_t, int64_t);
#if SDIM_X86
void axpy_mod_sse2(int64_t *, const int64_t *, const int64_t *, std::size_t, int64_t, int64_t);
void axpy_mod_avx2(int64_t *, const int64_t *, const int64_t *, std::size_t, int64_t, int64_t);
void axpy_mod_avx512(int64_t *, const int64_t *, const int64_t *, std::size_t, int64_t, int64_t);
#endif
#if SDIM_ARM_NEON
void axpy_mod_neon(int64_t *, const int64_t *, const int64_t *, std::size_t, int64_t, int64_t);
#endif

}  // namespace sdim_native
