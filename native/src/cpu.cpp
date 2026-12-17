// CPU feature detection for the run-time dispatch of the kernels.
//
// x86-64: CPUID for the instruction sets and XGETBV for the register state the operating system
// saves on a context switch. AVX2 needs the YMM state and AVX-512 the opmask and ZMM state as
// well. "avx512" is the x86-64-v4 set, AVX-512 F, CD, BW, DQ and VL, which the avx512 kernels may
// use: every AVX-512 CPU has it but the Xeon Phi (F and CD without BW, DQ and VL), which gets avx2.
// Each set also needs the other features its kernels are compiled for (see decide_x86), which every
// CPU of that set has, so that a CPU or virtual machine that hides one gets the next set down.
// macOS turns the AVX-512 state on only when a thread first uses it, so XCR0 does not show
// it beforehand, and the kernel's own report (sysctl hw.optional.avx512f) is read instead.
// AArch64: NEON (Advanced SIMD) is part of the base architecture.
#include "cpu.hpp"

#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define SDIM_X86_64 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>  // _xgetbv
#include <intrin.h>     // __cpuidex
#else
#include <cpuid.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SDIM_AARCH64 1
#endif

namespace sdim_native {

std::string_view isa_name(Isa isa) {
    switch (isa) {
        case Isa::scalar: return "scalar";
        case Isa::sse2: return "sse2";
        case Isa::avx2: return "avx2";
        case Isa::avx512: return "avx512";
        case Isa::neon: return "neon";
    }
    return "unknown";
}

bool isa_from_name(std::string_view name, Isa& out) {
    for (Isa isa : {Isa::scalar, Isa::sse2, Isa::avx2, Isa::avx512, Isa::neon}) {
        if (isa_name(isa) == name) {
            out = isa;
            return true;
        }
    }
    return false;
}

namespace {

#if SDIM_X86_64
struct Regs {
    uint32_t a, b, c, d;
};

Regs cpuid(uint32_t leaf, uint32_t subleaf) {
    Regs r{0, 0, 0, 0};
#if defined(_MSC_VER) && !defined(__clang__)
    int out[4];
    __cpuidex(out, static_cast<int>(leaf), static_cast<int>(subleaf));
    r = {static_cast<uint32_t>(out[0]), static_cast<uint32_t>(out[1]), static_cast<uint32_t>(out[2]),
         static_cast<uint32_t>(out[3])};
#else
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
#endif
    return r;
}

uint64_t xcr0() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

#if defined(__APPLE__)
bool sysctl_flag(const char* name) {
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value != 0;
}
#endif

X86Words read_x86() {
    X86Words w;
    w.max_leaf = cpuid(0, 0).a;
    if (w.max_leaf >= 1) {
        Regs l1 = cpuid(1, 0);
        w.leaf1_ecx = l1.c;
        w.leaf1_edx = l1.d;
        if ((l1.c >> 27) & 1) w.xcr0 = xcr0();   // XGETBV faults unless the OS set OSXSAVE
    }
    if (w.max_leaf >= 7) w.leaf7_ebx = cpuid(7, 0).b;
    w.max_ext_leaf = cpuid(0x80000000u, 0).a;
    if (w.max_ext_leaf >= 0x80000001u) w.ext1_ecx = cpuid(0x80000001u, 0).c;
#if defined(__APPLE__)
    w.os_zmm = sysctl_flag("hw.optional.avx512f");
#endif
    return w;
}
#endif

struct X86Features {
    bool sse2 = false, avx2 = false, avx512 = false;
};

// Each set needs every feature that GCC and Clang enable for its kernels' target attributes:
// "avx2" also enables SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT (GCC), "avx512f" also FMA and F16C
// (Clang), and the AVX-512 walk of dem_walk.cpp names BMI1, BMI2 and LZCNT as well.
X86Features decide_x86(const X86Words& w) {
    X86Features f;
    if (w.max_leaf < 1) {
        return f;
    }
    auto bit = [](uint32_t word, int b) { return ((word >> b) & 1) != 0; };
    const uint32_t c = w.leaf1_ecx, b7 = w.leaf7_ebx;
    f.sse2 = bit(w.leaf1_edx, 26);
    const bool osxsave = bit(c, 27), avx = bit(c, 28);
    if (!osxsave || !avx || w.max_leaf < 7) {
        return f;
    }
    const bool ymm_state = (w.xcr0 & 0x6) == 0x6;                // SSE and AVX state
    const bool zmm_state = (w.xcr0 & 0xE6) == 0xE6 || w.os_zmm;  // and opmask, ZMM_Hi256, Hi16_ZMM state
    const bool sse = bit(c, 0) && bit(c, 9) && bit(c, 19) && bit(c, 20);  // SSE3, SSSE3, SSE4.1, SSE4.2
    const bool popcnt = bit(c, 23), fma = bit(c, 12), f16c = bit(c, 29);
    const bool lzcnt = w.max_ext_leaf >= 0x80000001u && bit(w.ext1_ecx, 5);
    const bool bmi1 = bit(b7, 3), bmi2 = bit(b7, 8);
    const bool avx512f = bit(b7, 16), avx512dq = bit(b7, 17), avx512cd = bit(b7, 28);
    const bool avx512bw = bit(b7, 30), avx512vl = bit(b7, 31);
    f.avx2 = bit(b7, 5) && ymm_state && sse && popcnt;
    f.avx512 = f.avx2 && avx512f && avx512dq && avx512cd && avx512bw && avx512vl && zmm_state && bmi1 && bmi2 &&
               lzcnt && fma && f16c;
    return f;
}

}  // namespace

bool isa_supported(Isa isa) {
    if (isa == Isa::scalar) {
        return true;
    }
#if SDIM_X86_64
    static const X86Features f = decide_x86(read_x86());
    switch (isa) {
        case Isa::sse2: return f.sse2;
        case Isa::avx2: return f.avx2;
        case Isa::avx512: return f.avx512;
        default: return false;
    }
#elif SDIM_AARCH64
    return isa == Isa::neon;
#else
    return false;
#endif
}

std::vector<Isa> x86_isas(const X86Words& w) {
    const X86Features f = decide_x86(w);
    std::vector<Isa> out;
    if (f.sse2) out.push_back(Isa::sse2);
    if (f.avx2) out.push_back(Isa::avx2);
    if (f.avx512) out.push_back(Isa::avx512);
    return out;
}

std::vector<Isa> supported_isas() {
    std::vector<Isa> out;
    for (Isa isa : {Isa::scalar, Isa::sse2, Isa::avx2, Isa::avx512, Isa::neon}) {
        if (isa_supported(isa)) {
            out.push_back(isa);
        }
    }
    return out;
}

Isa best_isa() {
    static const Isa best = [] {
        Isa b = Isa::scalar;
        for (Isa isa : supported_isas()) {
            b = isa;  // supported_isas lists them from the least to the most capable
        }
        return b;
    }();
    return best;
}

}  // namespace sdim_native
