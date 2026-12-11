// Which instruction sets this CPU and operating system can run.
#pragma once

namespace sdim_native {

struct CpuFeatures {
    bool sse2 = false;
    bool avx2 = false;
    // AVX-512 F, DQ, BW and VL, with the ZMM and opmask state enabled by the operating system.
    bool avx512 = false;
    bool neon = false;
};

CpuFeatures detect_cpu();

}  // namespace sdim_native
