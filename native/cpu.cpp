#include "cpu.hpp"

#include "kernels.hpp"

#if SDIM_X86
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace sdim_native {

#if SDIM_X86
namespace {

void cpuid(unsigned leaf, unsigned subleaf, unsigned regs[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<unsigned>(r[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

// The register state the operating system saves on a context switch (XCR0).
unsigned long long xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<unsigned long long>(edx) << 32) | eax;
#endif
}

}  // namespace
#endif

CpuFeatures detect_cpu() {
    CpuFeatures f;
#if SDIM_X86
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 1) return f;
    cpuid(1, 0, r);
    f.sse2 = (r[3] >> 26) & 1;
    const bool osxsave = (r[2] >> 27) & 1;
    const bool avx = (r[2] >> 28) & 1;
    if (!osxsave || !avx || max_leaf < 7) return f;
    const unsigned long long xcr = xcr0();
    const bool ymm_state = (xcr & 0x6) == 0x6;           // SSE and AVX registers
    const bool zmm_state = (xcr & 0xE6) == 0xE6;         // plus opmask, ZMM0-15 high, ZMM16-31
    cpuid(7, 0, r);
    const unsigned ebx = r[1];
    f.avx2 = ymm_state && ((ebx >> 5) & 1);
    const bool f512 = (ebx >> 16) & 1, dq = (ebx >> 17) & 1, bw = (ebx >> 30) & 1, vl = (ebx >> 31) & 1;
    f.avx512 = f.avx2 && zmm_state && f512 && dq && bw && vl;
#elif SDIM_ARM_NEON
    f.neon = true;
#endif
    return f;
}

}  // namespace sdim_native
