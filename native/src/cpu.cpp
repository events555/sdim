// CPU feature detection for the run-time dispatch of the kernels.
//
// x86-64: CPUID for the instruction sets and XGETBV for the register state the operating system
// saves on a context switch. AVX2 needs the YMM state and AVX-512 the opmask and ZMM state as
// well. "avx512" is the x86-64-v4 set, AVX-512 F, CD, BW, DQ and VL, which the avx512 kernels may
// use: every AVX-512 CPU has it but the Xeon Phi (F and CD without BW, DQ and VL), which gets avx2.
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

struct X86Features {
    bool sse2 = false, avx2 = false, avx512 = false;
};

X86Features detect_x86() {
    X86Features f;
    uint32_t max_leaf = cpuid(0, 0).a;
    if (max_leaf < 1) {
        return f;
    }
    Regs l1 = cpuid(1, 0);
    f.sse2 = (l1.d >> 26) & 1;
    bool osxsave = (l1.c >> 27) & 1;
    bool avx = (l1.c >> 28) & 1;
    if (!osxsave || !avx || max_leaf < 7) {
        return f;
    }
    uint64_t xcr = xcr0();
    bool ymm_state = (xcr & 0x6) == 0x6;     // SSE and AVX state
    bool zmm_state = (xcr & 0xE6) == 0xE6;   // and opmask, ZMM_Hi256, Hi16_ZMM state
    Regs l7 = cpuid(7, 0);
    bool avx2 = (l7.b >> 5) & 1;
    bool avx512f = (l7.b >> 16) & 1, avx512dq = (l7.b >> 17) & 1, avx512cd = (l7.b >> 28) & 1;
    bool avx512bw = (l7.b >> 30) & 1, avx512vl = (l7.b >> 31) & 1;
#if defined(__APPLE__)
    zmm_state = zmm_state || sysctl_flag("hw.optional.avx512f");
#endif
    f.avx2 = avx2 && ymm_state;
    f.avx512 = f.avx2 && avx512f && avx512dq && avx512cd && avx512bw && avx512vl && zmm_state;
    return f;
}
#endif

}  // namespace

bool isa_supported(Isa isa) {
    if (isa == Isa::scalar) {
        return true;
    }
#if SDIM_X86_64
    static const X86Features f = detect_x86();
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
