// y[i] = (y[i] + c * x[i]) mod q, with one version per instruction set.
//
// Odd q: Montgomery multiplication with R = 2**32 (see sdim/dem.py). With cm = c R mod q and
// nprime = -q^-1 mod R, the product T = x cm is below q**2 < 2**62, m = (T mod R) nprime mod R,
// and t = (T + m q) / R is exact, below 2q, and congruent to x c. T + m q < 2**62 + 2**63 fits in
// 64 bits. One conditional subtraction brings t into [0, q), and a second one the sum y + t.
// The SIMD versions do the same in 64-bit lanes with the unsigned 32 x 32 -> 64 bit multiply
// (pmuludq, vmull_u32), which reads the low 32 bits of each lane.
#include "axpy_mod.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SDIM_AARCH64 1
#endif

// GCC and Clang compile a function for a wider instruction set than the build's baseline only
// with a target attribute. MSVC compiles every intrinsic without one.
#if defined(__GNUC__) || defined(__clang__)
#define SDIM_TARGET(x) __attribute__((target(x)))
#else
#define SDIM_TARGET(x)
#endif

namespace sdim_native {

namespace {

struct Montgomery {
    uint64_t q;
    uint64_t nprime;  // -q^-1 mod 2**32
    uint64_t cm;      // c 2**32 mod q

    Montgomery(uint64_t q_, uint64_t c) : q(q_) {
        // Newton's iteration for q^-1 mod 2**32 (q odd): each step doubles the correct low bits.
        uint32_t inv = static_cast<uint32_t>(q_);
        for (int i = 0; i < 5; ++i) {
            inv *= 2u - static_cast<uint32_t>(q_) * inv;
        }
        nprime = static_cast<uint32_t>(0u - inv);
        cm = (c << 32) % q_;
    }

    // x c mod q for x in [0, q).
    uint64_t mul(uint64_t x) const {
        uint64_t t = x * cm;
        uint64_t m = ((t & 0xFFFFFFFFu) * nprime) & 0xFFFFFFFFu;
        uint64_t r = (t + m * q) >> 32;
        return r >= q ? r - q : r;
    }
};

void scalar_kernel(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q, std::size_t start) {
    if (q % 2 == 1) {
        Montgomery mont(q, c);
        for (std::size_t i = start; i < n; ++i) {
            uint64_t s = static_cast<uint64_t>(y[i]) + mont.mul(static_cast<uint64_t>(x[i]));
            y[i] = static_cast<int64_t>(s >= q ? s - q : s);
        }
    } else {
        for (std::size_t i = start; i < n; ++i) {
            uint64_t s = static_cast<uint64_t>(y[i]) + (c * static_cast<uint64_t>(x[i])) % q;
            y[i] = static_cast<int64_t>(s >= q ? s - q : s);
        }
    }
}

#if SDIM_X86_64

// s - q if s >= q, for s in [0, 2q) and q < 2**31, in 64-bit lanes. s - q is in (-2**31, 2**31),
// so its high 32 bits are all ones exactly when it is negative; copying them over the low half
// gives a mask that adds q back.
inline __m128i reduce_once_sse2(__m128i s, __m128i q) {
    __m128i t = _mm_sub_epi64(s, q);
    __m128i neg = _mm_shuffle_epi32(t, _MM_SHUFFLE(3, 3, 1, 1));
    return _mm_add_epi64(t, _mm_and_si128(neg, q));
}

void sse2_kernel(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q) {
    std::size_t i = 0;
    if (q == 2) {
        const __m128i mask = _mm_set1_epi64x(static_cast<int64_t>(c & 1));
        for (; i + 2 <= n; i += 2) {
            __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(vy, _mm_and_si128(vx, mask)));
        }
    } else if (q % 2 == 1) {
        Montgomery mont(q, c);
        const __m128i vq = _mm_set1_epi64x(static_cast<int64_t>(q));
        const __m128i vn = _mm_set1_epi64x(static_cast<int64_t>(mont.nprime));
        const __m128i vc = _mm_set1_epi64x(static_cast<int64_t>(mont.cm));
        for (; i + 2 <= n; i += 2) {
            __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            __m128i vy = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            __m128i t = _mm_mul_epu32(vx, vc);
            __m128i m = _mm_mul_epu32(t, vn);
            __m128i r = _mm_srli_epi64(_mm_add_epi64(t, _mm_mul_epu32(m, vq)), 32);
            r = reduce_once_sse2(r, vq);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), reduce_once_sse2(_mm_add_epi64(vy, r), vq));
        }
    }
    scalar_kernel(y, x, n, c, q, i);
}

SDIM_TARGET("avx2")
inline __m256i reduce_once_avx2(__m256i s, __m256i q) {
    __m256i t = _mm256_sub_epi64(s, q);
    __m256i neg = _mm256_shuffle_epi32(t, _MM_SHUFFLE(3, 3, 1, 1));
    return _mm256_add_epi64(t, _mm256_and_si256(neg, q));
}

SDIM_TARGET("avx2")
void avx2_kernel(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q) {
    std::size_t i = 0;
    if (q == 2) {
        const __m256i mask = _mm256_set1_epi64x(static_cast<int64_t>(c & 1));
        for (; i + 4 <= n; i += 4) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i vy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                                _mm256_xor_si256(vy, _mm256_and_si256(vx, mask)));
        }
    } else if (q % 2 == 1) {
        Montgomery mont(q, c);
        const __m256i vq = _mm256_set1_epi64x(static_cast<int64_t>(q));
        const __m256i vn = _mm256_set1_epi64x(static_cast<int64_t>(mont.nprime));
        const __m256i vc = _mm256_set1_epi64x(static_cast<int64_t>(mont.cm));
        for (; i + 4 <= n; i += 4) {
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            __m256i vy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            __m256i t = _mm256_mul_epu32(vx, vc);
            __m256i m = _mm256_mul_epu32(t, vn);
            __m256i r = _mm256_srli_epi64(_mm256_add_epi64(t, _mm256_mul_epu32(m, vq)), 32);
            r = reduce_once_avx2(r, vq);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), reduce_once_avx2(_mm256_add_epi64(vy, r), vq));
        }
    }
    scalar_kernel(y, x, n, c, q, i);
}

// s - q if s >= q: the unsigned minimum of s and s - q, since s - q wraps around when s < q.
SDIM_TARGET("avx512f")
inline __m512i reduce_once_avx512(__m512i s, __m512i q) {
    return _mm512_min_epu64(s, _mm512_sub_epi64(s, q));
}

SDIM_TARGET("avx512f")
void avx512_kernel(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q) {
    std::size_t i = 0;
    if (q == 2) {
        const __m512i mask = _mm512_set1_epi64(static_cast<int64_t>(c & 1));
        for (; i + 8 <= n; i += 8) {
            __m512i vx = _mm512_loadu_si512(x + i);
            __m512i vy = _mm512_loadu_si512(y + i);
            _mm512_storeu_si512(y + i, _mm512_xor_si512(vy, _mm512_and_si512(vx, mask)));
        }
    } else if (q % 2 == 1) {
        Montgomery mont(q, c);
        const __m512i vq = _mm512_set1_epi64(static_cast<int64_t>(q));
        const __m512i vn = _mm512_set1_epi64(static_cast<int64_t>(mont.nprime));
        const __m512i vc = _mm512_set1_epi64(static_cast<int64_t>(mont.cm));
        for (; i + 8 <= n; i += 8) {
            __m512i vx = _mm512_loadu_si512(x + i);
            __m512i vy = _mm512_loadu_si512(y + i);
            __m512i t = _mm512_mul_epu32(vx, vc);
            __m512i m = _mm512_mul_epu32(t, vn);
            __m512i r = _mm512_srli_epi64(_mm512_add_epi64(t, _mm512_mul_epu32(m, vq)), 32);
            r = reduce_once_avx512(r, vq);
            _mm512_storeu_si512(y + i, reduce_once_avx512(_mm512_add_epi64(vy, r), vq));
        }
    }
    scalar_kernel(y, x, n, c, q, i);
}

#endif  // SDIM_X86_64

#if SDIM_AARCH64

inline uint64x2_t reduce_once_neon(uint64x2_t s, uint64x2_t q) {
    return vsubq_u64(s, vandq_u64(vcgeq_u64(s, q), q));
}

void neon_kernel(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q) {
    std::size_t i = 0;
    const uint64_t* ux = reinterpret_cast<const uint64_t*>(x);
    uint64_t* uy = reinterpret_cast<uint64_t*>(y);
    if (q == 2) {
        const uint64x2_t mask = vdupq_n_u64(c & 1);
        for (; i + 2 <= n; i += 2) {
            vst1q_u64(uy + i, veorq_u64(vld1q_u64(uy + i), vandq_u64(vld1q_u64(ux + i), mask)));
        }
    } else if (q % 2 == 1) {
        Montgomery mont(q, c);
        const uint64x2_t vq = vdupq_n_u64(q);
        const uint32x2_t q32 = vdup_n_u32(static_cast<uint32_t>(q));
        const uint32x2_t n32 = vdup_n_u32(static_cast<uint32_t>(mont.nprime));
        const uint32x2_t c32 = vdup_n_u32(static_cast<uint32_t>(mont.cm));
        for (; i + 2 <= n; i += 2) {
            uint64x2_t vx = vld1q_u64(ux + i);
            uint64x2_t vy = vld1q_u64(uy + i);
            uint64x2_t t = vmull_u32(vmovn_u64(vx), c32);
            uint64x2_t m = vmull_u32(vmovn_u64(t), n32);
            uint64x2_t r = vshrq_n_u64(vaddq_u64(t, vmull_u32(vmovn_u64(m), q32)), 32);
            r = reduce_once_neon(r, vq);
            vst1q_u64(uy + i, reduce_once_neon(vaddq_u64(vy, r), vq));
        }
    }
    scalar_kernel(y, x, n, c, q, i);
}

#endif  // SDIM_AARCH64

}  // namespace

void axpy_mod(int64_t* y, const int64_t* x, std::size_t n, uint64_t c, uint64_t q, Isa isa) {
    switch (isa) {
#if SDIM_X86_64
        case Isa::sse2: sse2_kernel(y, x, n, c, q); return;
        case Isa::avx2: avx2_kernel(y, x, n, c, q); return;
        case Isa::avx512: avx512_kernel(y, x, n, c, q); return;
#endif
#if SDIM_AARCH64
        case Isa::neon: neon_kernel(y, x, n, c, q); return;
#endif
        default: scalar_kernel(y, x, n, c, q, 0); return;
    }
}

}  // namespace sdim_native
