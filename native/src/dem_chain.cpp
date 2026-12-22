// The chain walk of the DEM sampler (sdim.dem_chain) in C++.
//
// The walk draws the random numbers of the numba kernels of sdim/dem_chain.py in the same order and
// takes the same decisions, so it writes the same rows, byte for byte, on every platform and with
// every instruction set. No step calls the C library's math functions: the skips use the
// logarithm of sdim._geometric (geo_skip.hpp), whose tables Python hands over once
// (`chain_walk_tables`), and this file is compiled with -ffp-contract=off.
//
// See the docstring of sdim/dem_chain.py for the stream. What differs here is how the numbers are
// made: the skip stream's draws and their fast logarithms come 64 at a time (four lanes stepped
// in vectors, the logarithms eight at a time with AVX-512 or four with AVX2), and a record's
// entries at q = 2 sit in a fixed number of 32-bit slots per chain, the unused ones aimed at a
// spare word of the row, so that a candidate flips its bits without a branch. At q != 2 a block's
// residues add up in its output rows, which are zeroed first.
#include "dem_chain.hpp"

#include "cpu.hpp"
#include "geo_skip.hpp"
#include "numpy_out.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_CHAIN_X86 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_CHAIN_TARGET(x) __attribute__((target(x)))
#define SDIM_CHAIN_INLINE inline __attribute__((always_inline))
#define SDIM_LIKELY(x) __builtin_expect(!!(x), 1)
#define SDIM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define SDIM_CHAIN_TARGET(x)
#define SDIM_CHAIN_INLINE inline
#define SDIM_LIKELY(x) (x)
#define SDIM_UNLIKELY(x) (x)
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_chain {
namespace {

using sdim_geo::Tables;

Tables g_tables;
std::atomic<bool> g_tables_set{false};

// The kinds of a chain (sdim.dem_chain).
constexpr int kLine = 0, kBits = 1, kWide = 2, kTable = 3, kOne = 4, kMany = 5;
constexpr int kBlock = 256;
constexpr int kBlockShift = 8;
// Block b < kSmallBlocks of a stream holds 2**(b - 1) shots (block 0 one), the others kBlock
// (sdim.dem_chain.block_start).
constexpr int64_t kSmallBlocks = 9;

inline int block_shift(int64_t b) { return b <= 0 ? 0 : static_cast<int>(std::min<int64_t>(b - 1, kBlockShift)); }

inline int64_t block_start(int64_t b) {
    if (b <= 0) return 0;
    return b < kSmallBlocks ? int64_t{1} << (b - 1) : (b - kSmallBlocks + 1) << kBlockShift;
}
constexpr uint64_t kFull = uint64_t{1} << 53;
constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kLow32 = 0xFFFFFFFFull;
constexpr int kAux = 5;
// The skip stream's numbers made at once.
constexpr int kBatch = 64;
// The most entries a record keeps in fixed slots at q = 2.
constexpr int kMaxSlots = 8;
// At q != 2, a block whose output rows take more bytes than this is filled from a list (walk_q_t).
constexpr int64_t kListBytes = int64_t{1} << 19;

inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Rng {
    uint64_t s0, s1, s2, s3;
    SDIM_CHAIN_INLINE uint64_t next() {
        const uint64_t result = rotl(s1 * 5, 7) * 9;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 45);
        return result;
    }
    void seed(const uint64_t* state, int i) {
        const uint64_t k = static_cast<uint64_t>(i) * kGolden;
        s0 = mix(state[0] + k);
        s1 = mix(state[1] + k);
        s2 = mix(state[2] + k);
        s3 = mix(state[3] + k);
    }
    // sdim.dem_chain._lemire32.
    SDIM_CHAIN_INLINE uint64_t lemire(uint64_t n, uint64_t t) {
        for (;;) {
            const uint64_t m = (next() >> 32) * n;
            if ((m & kLow32) >= t) return m >> 32;
        }
    }
};

// ---------------------------------------------------------------------------------------------
// The skip stream: four lanes, draw n from lane n % 4, made kBatch at a time with ln_fast of
// n = 2 (d >> 11) + 1 for each.

struct Lanes {
    uint64_t s[4][4];  // s[word][lane]
    void seed(const uint64_t* state) {
        for (int lane = 0; lane < 4; ++lane) {
            const uint64_t k = static_cast<uint64_t>(lane + 1) * kGolden;
            for (int j = 0; j < 4; ++j) s[j][lane] = mix(state[j] + k);
        }
    }
};

SDIM_CHAIN_INLINE uint64_t unit_n(uint64_t d) { return ((d >> 11) << 1) | 1; }

void fill_scalar(Lanes& L, uint64_t* r, double* ln, const Tables& g) {
    for (int step = 0; step < kBatch / 4; ++step) {
        for (int lane = 0; lane < 4; ++lane) {
            uint64_t s0 = L.s[0][lane], s1 = L.s[1][lane], s2 = L.s[2][lane], s3 = L.s[3][lane];
            r[4 * step + lane] = rotl(s1 * 5, 7) * 9;
            const uint64_t t = s1 << 17;
            s2 ^= s0;
            s3 ^= s1;
            s1 ^= s2;
            s0 ^= s3;
            s2 ^= t;
            L.s[0][lane] = s0;
            L.s[1][lane] = s1;
            L.s[2][lane] = s2;
            L.s[3][lane] = rotl(s3, 45);
        }
    }
    for (int k = 0; k < kBatch; ++k) ln[k] = sdim_geo::ln_fast(g, unit_n(r[k]));
}

#if SDIM_CHAIN_X86
SDIM_CHAIN_TARGET("avx2")
inline __m256i rotl256(__m256i x, int k) {
    return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k));
}

// fill_scalar with the lanes in AVX2 vectors and the logarithms four at a time: the same operations
// on each lane in the same order. AVX2 has no 64-bit integer <-> double conversions: clz64 reads
// the exponent of an exact double of the high or the low 32 bits of n, and x - centre (|v| < 2**54)
// is converted as (hi - 2**23) 2**32 + lo, from v + 2**55 = hi 2**32 + lo: two exact doubles whose
// sum is v rounded once, as the scalar conversion rounds it.
SDIM_CHAIN_TARGET("avx2")
void fill_avx2(Lanes& L, uint64_t* r, double* ln, const Tables& g) {
    __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[0]));
    __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[1]));
    __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[2]));
    __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[3]));
    for (int step = 0; step < kBatch / 4; ++step) {
        const __m256i m = _mm256_add_epi64(_mm256_slli_epi64(s1, 2), s1);
        const __m256i rr = rotl256(m, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(r + 4 * step), _mm256_add_epi64(_mm256_slli_epi64(rr, 3), rr));
        const __m256i t = _mm256_slli_epi64(s1, 17);
        s2 = _mm256_xor_si256(s2, s0);
        s3 = _mm256_xor_si256(s3, s1);
        s1 = _mm256_xor_si256(s1, s2);
        s0 = _mm256_xor_si256(s0, s3);
        s2 = _mm256_xor_si256(s2, t);
        s3 = rotl256(s3, 45);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[0]), s0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[1]), s1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[2]), s2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[3]), s3);
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i exp52 = _mm256_set1_epi64x(0x4330000000000000LL);
    const __m256d d52 = _mm256_set1_pd(4503599627370496.0);
    const __m256d d52_23 = _mm256_set1_pd(4503599627370496.0 + 8388608.0);
    const __m256d d32 = _mm256_set1_pd(4294967296.0);
    const __m256i low32 = _mm256_set1_epi64x(static_cast<int64_t>(kLow32));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c32 = _mm256_set1_epi64x(32);
    const __m256i c1086 = _mm256_set1_epi64x(1086);
    const __m256i bias = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ull + 0x40000000000000ull));
    const __m256i two55 = _mm256_set1_epi64x(int64_t{1} << 55);
    const __m256i mask8 = _mm256_set1_epi64x(255);
    const __m256d nine = _mm256_set1_pd(9.0);
    const __m256d c_half = _mm256_set1_pd(-0.5);
    const __m256d c_third = _mm256_set1_pd(0.3333333333333333);
    const __m256d c_quarter = _mm256_set1_pd(-0.25);
    const __m256d c_fifth = _mm256_set1_pd(0.2);
    const __m256d ln2 = _mm256_set1_pd(g.ln2);
    for (int j = 0; j < kBatch; j += 4) {
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + j));
        const __m256i n = _mm256_or_si256(_mm256_slli_epi64(_mm256_srli_epi64(d, 11), 1), one);
        const __m256i hi = _mm256_srli_epi64(n, 32);
        const __m256i hi_zero = _mm256_cmpeq_epi64(hi, zero);
        const __m256i half = _mm256_blendv_epi8(hi, _mm256_and_si256(n, low32), hi_zero);
        const __m256d half_d = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(half, exp52)), d52);
        const __m256i lz = _mm256_sub_epi64(_mm256_sub_epi64(c1086, _mm256_srli_epi64(_mm256_castpd_si256(half_d), 52)),
                                            _mm256_andnot_si256(hi_zero, c32));
        const __m256i x = _mm256_sllv_epi64(n, lz);
        const __m256i i = _mm256_and_si256(_mm256_srli_epi64(x, 55), mask8);
        const __m256i centre = _mm256_add_epi64(bias, _mm256_slli_epi64(i, 55));
        const __m256i u = _mm256_add_epi64(_mm256_sub_epi64(x, centre), two55);
        const __m256d u_hi = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(u, 32), exp52)), d52_23);
        const __m256d u_lo = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(u, low32), exp52)), d52);
        const __m256d v = _mm256_add_pd(_mm256_mul_pd(u_hi, d32), u_lo);
        const __m256d inv_c = _mm256_i64gather_pd(g.inv_c, i, 8);
        const __m256d tt = _mm256_mul_pd(v, inv_c);
        const __m256d t2 = _mm256_mul_pd(tt, tt);
        const __m256d lo = _mm256_add_pd(tt, _mm256_mul_pd(t2, c_half));
        const __m256d hi_p = _mm256_add_pd(_mm256_add_pd(c_third, _mm256_mul_pd(tt, c_quarter)), _mm256_mul_pd(t2, c_fifth));
        const __m256d p = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_mul_pd(t2, tt), hi_p));
        const __m256d lz_d = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(lz, exp52)), d52);
        const __m256d k = _mm256_sub_pd(nine, lz_d);
        const __m256d ln_c = _mm256_i64gather_pd(g.ln_c, i, 8);
        _mm256_storeu_pd(ln + j, _mm256_add_pd(_mm256_mul_pd(k, ln2), _mm256_add_pd(ln_c, p)));
    }
}

// fill_scalar with the lanes in vectors and the logarithms eight at a time: the same operations on
// each lane, in the same order.
SDIM_CHAIN_TARGET("avx512f,avx512dq,avx512cd,avx512vl,avx512bw")
void fill_avx512(Lanes& L, uint64_t* r, double* ln, const Tables& g) {
    __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[0]));
    __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[1]));
    __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[2]));
    __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(L.s[3]));
    for (int step = 0; step < kBatch / 4; ++step) {
        const __m256i m = _mm256_add_epi64(_mm256_slli_epi64(s1, 2), s1);
        const __m256i rr = _mm256_rol_epi64(m, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(r + 4 * step), _mm256_add_epi64(_mm256_slli_epi64(rr, 3), rr));
        const __m256i t = _mm256_slli_epi64(s1, 17);
        s2 = _mm256_xor_si256(s2, s0);
        s3 = _mm256_xor_si256(s3, s1);
        s1 = _mm256_xor_si256(s1, s2);
        s0 = _mm256_xor_si256(s0, s3);
        s2 = _mm256_xor_si256(s2, t);
        s3 = _mm256_rol_epi64(s3, 45);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[0]), s0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[1]), s1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[2]), s2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(L.s[3]), s3);
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i bias = _mm512_set1_epi64(static_cast<int64_t>(0x8000000000000000ull + 0x40000000000000ull));
    const __m512i nine = _mm512_set1_epi64(9);
    const __m512i mask8 = _mm512_set1_epi64(255);
    const __m512d c_half = _mm512_set1_pd(-0.5);
    const __m512d c_third = _mm512_set1_pd(0.3333333333333333);
    const __m512d c_quarter = _mm512_set1_pd(-0.25);
    const __m512d c_fifth = _mm512_set1_pd(0.2);
    const __m512d ln2 = _mm512_set1_pd(g.ln2);
    for (int j = 0; j < kBatch; j += 8) {
        const __m512i d = _mm512_loadu_si512(r + j);
        const __m512i n = _mm512_or_si512(_mm512_slli_epi64(_mm512_srli_epi64(d, 11), 1), one);
        const __m512i lz = _mm512_lzcnt_epi64(n);
        const __m512i x = _mm512_sllv_epi64(n, lz);
        const __m512i i = _mm512_and_si512(_mm512_srli_epi64(x, 55), mask8);
        const __m512i centre = _mm512_add_epi64(bias, _mm512_slli_epi64(i, 55));
        const __m512d inv_c = _mm512_i64gather_pd(i, g.inv_c, 8);
        const __m512d t = _mm512_mul_pd(_mm512_cvtepi64_pd(_mm512_sub_epi64(x, centre)), inv_c);
        const __m512d t2 = _mm512_mul_pd(t, t);
        const __m512d lo = _mm512_add_pd(t, _mm512_mul_pd(t2, c_half));
        const __m512d hi = _mm512_add_pd(_mm512_add_pd(c_third, _mm512_mul_pd(t, c_quarter)), _mm512_mul_pd(t2, c_fifth));
        const __m512d p = _mm512_add_pd(lo, _mm512_mul_pd(_mm512_mul_pd(t2, t), hi));
        const __m512d k = _mm512_cvtepi64_pd(_mm512_sub_epi64(nine, lz));
        const __m512d ln_c = _mm512_i64gather_pd(i, g.ln_c, 8);
        _mm512_storeu_pd(ln + j, _mm512_add_pd(_mm512_mul_pd(k, ln2), _mm512_add_pd(ln_c, p)));
    }
}
#endif

// The skip stream of a block: its draws, ln_fast of each and, for the chain being walked, the skip
// each gives when that is clear from ln alone (`pre_*`), else -1. Align the
// local for speed, not the type: sanitizer stacks can provide less than 64 bytes.
struct Stream {
    uint64_t r[kBatch];
    double ln[kBatch];
    int64_t sk[kBatch];
    Lanes lanes;
    int i = kBatch;
    const Tables* g = nullptr;

    void start(const uint64_t* state) {
        lanes.seed(state);
        i = kBatch;
    }
};

// What a chain needs per block (sdim.dem_chain.ChainPlan, one row of its chain arrays).
struct Chain {
    int64_t first = 0, n = 0;
    int kind = 0, rank = 0;
    double p = 0, lk = 0, inv = 0, total = 0, dmax = 0;
    int64_t total_i = 0;
    int sh = kBlockShift;       // log2 of the block's shots: position x is record x >> sh, shot x & mask
    int64_t mask = kBlock - 1;
    bool binned = false;
    int slots = 0;        // q = 2: entries per record in `codes`, or 0 for the general entries
    int64_t code_off = 0; // q = 2: the first slot of the chain's records in `codes`
};

// sk[k] for k in [from, kBatch): floor(x), x = ln[k] * inv, when x <= total and no integer is within
// dmax of x, else -1 (sdim.dem_chain._chain_skip). Then floor(x) is the skip of the draw.
SDIM_CHAIN_INLINE void pre_scalar(const double* ln, int64_t* sk, int from, double inv, double total, double dmax) {
    for (int k = from; k < kBatch; ++k) {
        const double x = ln[k] * inv;
        const double f = sdim_geo::floor_exact(x);
        const double lo = x - f;
        sk[k] = (x <= total && std::min(lo, 1.0 - lo) > dmax) ? static_cast<int64_t>(f) : -1;
    }
}

#if SDIM_CHAIN_X86
SDIM_CHAIN_TARGET("avx2") void pre_avx2(const double* ln, int64_t* sk, int from, double inv,
                                                          double total, double dmax) {
    const __m256d vinv = _mm256_set1_pd(inv), vtotal = _mm256_set1_pd(total), vdmax = _mm256_set1_pd(dmax);
    const __m256d one = _mm256_set1_pd(1.0), d52 = _mm256_set1_pd(4503599627370496.0);
    const __m256i none = _mm256_set1_epi64x(-1);
    for (int k = from & ~3; k < kBatch; k += 4) {
        const __m256d x = _mm256_mul_pd(_mm256_loadu_pd(ln + k), vinv);
        const __m256d f = _mm256_round_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __m256d lo = _mm256_sub_pd(x, f);
        const __m256d m = _mm256_min_pd(lo, _mm256_sub_pd(one, lo));
        const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(x, vtotal, _CMP_LE_OQ), _mm256_cmp_pd(m, vdmax, _CMP_GT_OQ));
        // 0 <= f <= total < 2**52 where ok holds, so f + 2**52 holds f in its low bits.
        const __m256i v = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(f, d52)), _mm256_castpd_si256(d52));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sk + k), _mm256_blendv_epi8(none, v, _mm256_castpd_si256(ok)));
    }
}

SDIM_CHAIN_TARGET("avx512f,avx512dq") void pre_avx512(const double* ln, int64_t* sk, int from,
                                                                        double inv, double total, double dmax) {
    const __m512d vinv = _mm512_set1_pd(inv), vtotal = _mm512_set1_pd(total), vdmax = _mm512_set1_pd(dmax);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512i none = _mm512_set1_epi64(-1);
    for (int k = from & ~7; k < kBatch; k += 8) {
        const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(ln + k), vinv);
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __m512d lo = _mm512_sub_pd(x, f);
        const __m512d m = _mm512_min_pd(lo, _mm512_sub_pd(one, lo));
        const __mmask8 ok = _mm512_cmp_pd_mask(x, vtotal, _CMP_LE_OQ) & _mm512_cmp_pd_mask(m, vdmax, _CMP_GT_OQ);
        _mm512_storeu_si512(sk + k, _mm512_mask_mov_epi64(none, ok, _mm512_cvttpd_epi64(f)));
    }
}
#endif

// The skip of a draw whose precomputed skip was -1, from position pos: the positions to move past,
// or -1 when the chain ends (sdim.dem_chain._skip_rest).
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
int64_t rare_skip(const Tables& g, const Chain& c, double ln, uint64_t d, int64_t pos) {
    if (c.lk == -std::numeric_limits<double>::infinity()) return 0;
    const double x = ln * c.inv;
    const double delta = (x - c.inv) * sdim_geo::kMargin;
    const double limit = c.total - 1.0 - static_cast<double>(pos);
    if (x - delta >= limit) return -1;
    const double f = sdim_geo::floor_exact(x);
    double s;
    if (x - f > delta && (f + 1.0) - x > delta)
        s = f;
    else
        s = sdim_geo::skip_exact(g, unit_n(d), c.lk);
    if (s >= limit) return -1;
    return static_cast<int64_t>(s);
}

// Calls on(pos, d) for each candidate of chain c in the block, pos its position and d the draw of
// its skip (the thinning of a binned chain is the caller's).
template <class L, class F>
SDIM_CHAIN_INLINE void each_candidate(const Chain& c, Stream& st, F&& on) {
    const double inv = c.inv, total = c.total, dmax = c.dmax;
    const int64_t total_i = c.total_i;
    uint64_t* R = st.r;
    double* LN = st.ln;
    int64_t* SK = st.sk;
    int i = st.i;
    if (i < kBatch) L::pre(LN, SK, i, inv, total, dmax);
    int64_t pos = -1;
    for (;;) {
        if (SDIM_UNLIKELY(i == kBatch)) {
            L::fill(st.lanes, R, LN, *st.g);
            L::pre(LN, SK, 0, inv, total, dmax);
            i = 0;
        }
        int64_t sk = SK[i];
        const uint64_t d = R[i];
        if (SDIM_UNLIKELY(sk < 0)) {
            sk = rare_skip(*st.g, c, LN[i], d, pos);
            if (sk < 0) {
                ++i;
                break;
            }
        }
        ++i;
        pos += sk + 1;
        if (pos >= total_i) break;
        on(pos, d);
    }
    st.i = i;
}

// ---------------------------------------------------------------------------------------------
// The packed model.

struct Plan {
    int64_t q = 0, nd = 0, no = 0;
    int64_t dw = 0, ow = 0, width = 0;  // q = 2: words per row: detectors, observables, one spare
    uint64_t nprime = 0, t_q = 0, t_q1 = 0;
    std::vector<Chain> chains;
    std::vector<uint64_t> thr;
    // q = 2: fixed slots per record (chains with slots > 0), and the general entries: for record j,
    // gen_b[k] (the bit of the row) and gen_g[k] (the generator) for k in gen_ptr[j] .. gen_ptr[j + 1].
    std::vector<uint32_t> codes;
    std::vector<int64_t> gen_ptr;
    std::vector<uint32_t> gen_b, gen_g;
    std::vector<int32_t> rec_table;
    int max_rank = 1;
    // Tables.
    std::vector<int64_t> tab_info;  // rows of 5
    std::vector<uint64_t> tab_keep, tab_coef;
    std::vector<int64_t> tab_alias;
    // q != 2: rec_gen[j] .. rec_gen[j + 1] the generators of record j, gen_ent the entries of each,
    // each a column (ent_tgt) and a value as in `pack` (ent_val).
    std::vector<int64_t> rec_gen, gen_ent;
    std::vector<uint32_t> ent_tgt;
    std::vector<uint64_t> ent_val;
};

// ---------------------------------------------------------------------------------------------
// Coefficients.

// sdim.dem_chain._wide_vector.
SDIM_CHAIN_INLINE void wide_vector(int rank, Rng& aux, uint64_t* sw) {
    const int nw = (rank + 63) >> 6;
    const int tail = rank & 63;
    for (;;) {
        bool nonzero = false;
        for (int i = 0; i < nw; ++i) {
            uint64_t r = aux.next();
            if (i == nw - 1 && tail != 0) r &= (uint64_t{1} << tail) - 1;
            sw[i] = r;
            nonzero |= r != 0;
        }
        if (nonzero) return;
    }
}

// sdim.dem_chain._table_slot.
SDIM_CHAIN_INLINE int64_t table_slot(const Plan& P, int64_t tb, Rng& aux) {
    const int64_t* info = &P.tab_info[5 * tb];
    const int64_t n_alt = info[1];
    if (n_alt <= 1) return 0;
    int64_t slot = static_cast<int64_t>(aux.lemire(static_cast<uint64_t>(n_alt), static_cast<uint64_t>(info[4])));
    if (aux.next() >= P.tab_keep[info[0] + slot]) slot = P.tab_alias[info[0] + slot];
    return slot;
}

// sdim.dem_chain._bits_vector.
SDIM_CHAIN_INLINE uint64_t bits_vector(uint64_t d, int rank, Rng& aux) {
    const uint64_t n = (uint64_t{1} << rank) - 1;
    const uint64_t m = (d & 2047) * n;
    if (SDIM_LIKELY((m & 2047) >= 2048 % n)) return (m >> 11) + 1;
    return aux.lemire(n, (uint64_t{1} << 32) % n) + 1;
}

// Whether a binned chain's thinning drops the candidate of record j.
SDIM_CHAIN_INLINE bool thinned(const Plan& P, const Chain& c, int64_t j, Rng& aux) {
    if (!c.binned) return false;
    const uint64_t th = P.thr[j];
    return th != kFull && (aux.next() >> 11) >= th;
}

// ---------------------------------------------------------------------------------------------
// The walk at q = 2.

template <class L, int K>
SDIM_CHAIN_INLINE void walk_lines(const Plan& P, const Chain& c, Stream& st, Rng& aux, uint64_t* buf) {
    const uint32_t* codes = P.codes.data() + c.code_off;
    const int64_t width = P.width;
    each_candidate<L>(c, st, [&](int64_t pos, uint64_t) {
        const int64_t jl = pos >> c.sh;
        if (SDIM_UNLIKELY(c.binned) && thinned(P, c, c.first + jl, aux)) return;
        uint64_t* row = buf + (pos & c.mask) * width;
        const uint32_t* rec = codes + jl * K;
        for (int e = 0; e < K; ++e) {
            const uint32_t b = rec[e];
            row[b >> 6] ^= uint64_t{1} << (b & 63);
        }
    });
}

template <class L, int K>
SDIM_CHAIN_INLINE void walk_bits(const Plan& P, const Chain& c, Stream& st, Rng& aux, uint64_t* buf) {
    const uint32_t* codes = P.codes.data() + c.code_off;
    const int64_t width = P.width;
    const int rank = c.rank;
    each_candidate<L>(c, st, [&](int64_t pos, uint64_t d) {
        const int64_t jl = pos >> c.sh;
        if (SDIM_UNLIKELY(c.binned) && thinned(P, c, c.first + jl, aux)) return;
        const uint64_t v = bits_vector(d, rank, aux);
        uint64_t* row = buf + (pos & c.mask) * width;
        const uint32_t* rec = codes + jl * K;
        for (int e = 0; e < K; ++e) {
            const uint32_t code = rec[e];
            const uint32_t b = code >> 5;
            row[b >> 6] ^= ((v >> (code & 31)) & 1) << (b & 63);
        }
    });
}

// Any chain at q = 2 from the general entries: LINE and BITS chains whose records have too many
// entries for slots, WIDE and TABLE chains.
template <class L>
SDIM_CHAIN_INLINE void walk_general(const Plan& P, const Chain& c, Stream& st, Rng& aux, uint64_t* buf, uint64_t* sw) {
    const int64_t width = P.width;
    each_candidate<L>(c, st, [&](int64_t pos, uint64_t d) {
        const int64_t j = c.first + (pos >> c.sh);
        if (thinned(P, c, j, aux)) return;
        if (c.kind == kLine) {
            sw[0] = 1;
        } else if (c.kind == kBits) {
            sw[0] = bits_vector(d, c.rank, aux);
        } else if (c.kind == kWide) {
            wide_vector(c.rank, aux, sw);
        } else {
            const int64_t tb = P.rec_table[j];
            const int64_t slot = table_slot(P, tb, aux);
            const int64_t* info = &P.tab_info[5 * tb];
            const int64_t base = info[2] + slot * info[3];
            for (int64_t i = 0; i < ((info[3] + 63) >> 6); ++i) sw[i] = 0;
            for (int64_t gi = 0; gi < info[3]; ++gi)
                if (P.tab_coef[base + gi] & 1) sw[gi >> 6] |= uint64_t{1} << (gi & 63);
        }
        uint64_t* row = buf + (pos & c.mask) * width;
        for (int64_t k = P.gen_ptr[j]; k < P.gen_ptr[j + 1]; ++k) {
            const uint32_t b = P.gen_b[k];
            const uint32_t gi = P.gen_g[k];
            row[b >> 6] ^= ((sw[gi >> 6] >> (gi & 63)) & 1) << (b & 63);
        }
    });
}

template <class L>
SDIM_CHAIN_INLINE void walk_chain_q2(const Plan& P, const Chain& c, Stream& st, Rng& aux, uint64_t* buf, uint64_t* sw) {
    if (c.kind == kLine) {
        switch (c.slots) {
            case 1: return walk_lines<L, 1>(P, c, st, aux, buf);
            case 2: return walk_lines<L, 2>(P, c, st, aux, buf);
            case 3: return walk_lines<L, 3>(P, c, st, aux, buf);
            case 4: return walk_lines<L, 4>(P, c, st, aux, buf);
            case 6: return walk_lines<L, 6>(P, c, st, aux, buf);
            case 8: return walk_lines<L, 8>(P, c, st, aux, buf);
            default: break;
        }
    } else if (c.kind == kBits) {
        switch (c.slots) {
            case 2: return walk_bits<L, 2>(P, c, st, aux, buf);
            case 3: return walk_bits<L, 3>(P, c, st, aux, buf);
            case 4: return walk_bits<L, 4>(P, c, st, aux, buf);
            case 6: return walk_bits<L, 6>(P, c, st, aux, buf);
            case 8: return walk_bits<L, 8>(P, c, st, aux, buf);
            default: break;
        }
    }
    walk_general<L>(P, c, st, aux, buf, sw);
}

// ---- Rows out at q = 2.

SDIM_CHAIN_INLINE uint64_t spread8(uint64_t b) {
    const uint64_t x = (b * 0x0101010101010101ull) & 0x8040201008040201ull;
    return ((x + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
}

// Bits t0 .. n - 1 of the words at w as bytes 0 or 1 at out + t0 .. out + n - 1 (t0 a multiple of 8).
SDIM_CHAIN_INLINE void spread_from(const uint64_t* w, uint8_t* out, int64_t t0, int64_t n) {
    int64_t t = t0;
    for (; t + 8 <= n; t += 8) {
        const uint64_t v = spread8((w[t >> 6] >> (t & 63)) & 255);
        std::memcpy(out + t, &v, 8);
    }
    for (; t < n; ++t) out[t] = static_cast<uint8_t>((w[t >> 6] >> (t & 63)) & 1);
}

SDIM_CHAIN_INLINE void spread_scalar(const uint64_t* w, uint8_t* out, int64_t n) { spread_from(w, out, 0, n); }

#if SDIM_CHAIN_X86
template <bool stream = false>
SDIM_CHAIN_TARGET("avx2") SDIM_CHAIN_INLINE void spread32(const uint8_t* src, uint8_t* dst) {
    const __m256i shuffle = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3,
                                             3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
    const __m256i one = _mm256_set1_epi8(1);
    uint32_t word;
    std::memcpy(&word, src, 4);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(word)), shuffle);
    const __m256i m = _mm256_min_epu8(_mm256_and_si256(v, bits), one);
    if constexpr (stream) _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), m);
    else _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), m);
}

SDIM_CHAIN_TARGET("avx2") void spread_avx2(const uint64_t* w, uint8_t* out, int64_t n) {
    int64_t t = 0;
    for (; t + 32 <= n; t += 32) spread32(reinterpret_cast<const uint8_t*>(w) + (t >> 3), out + t);
    spread_from(w, out, t, n);
}

// The input rows are word padded. A vector extending beyond an output row
// lands in the following rows, which we overwrite, never outside this block.
template <int chunks, bool stream = false>
SDIM_CHAIN_TARGET("avx2") SDIM_CHAIN_INLINE int64_t spread_vectors(const uint64_t* buf, int64_t stride,
                                                                 uint8_t* out, int64_t n, int64_t rows) {
    const int64_t count = chunks ? chunks : (n + 31) / 32;
    int64_t s = 0;
    for (const int64_t end = rows * n - 32 * count; s * n <= end; ++s) {
        const auto* row = reinterpret_cast<const uint8_t*>(buf + s * stride);
        uint8_t* dst = out + s * n;
        int64_t k = 0;
        for (; k + 4 <= count; k += 4)
            for (int j = 0; j < 4; ++j) spread32<stream>(row + 4 * (k + j), dst + 32 * (k + j));
        for (; k < count; ++k) spread32<stream>(row + 4 * k, dst + 32 * k);
    }
    return s;
}

SDIM_CHAIN_TARGET("avx2") void spread_rows_avx2(const uint64_t* buf, int64_t stride, uint8_t* out,
                                               int64_t n, int64_t rows, bool stream = false) {
    if (stream) {
        if (!(n & 31) && !(reinterpret_cast<uintptr_t>(out) & 31)) {
            spread_vectors<0, true>(buf, stride, out, n, rows);
            return;
        }
        // Two rows with half-vector tails fill whole vectors together.
        // Join the middle halves without reading across the input padding.
        if ((n & 31) == 16 && !(reinterpret_cast<uintptr_t>(out) & 31)) {
            const int64_t full = n - 16;
            for (; rows >= 2; rows -= 2, buf += 2 * stride, out += 2 * n) {
                const auto* a = reinterpret_cast<const uint8_t*>(buf);
                const auto* b = reinterpret_cast<const uint8_t*>(buf + stride);
                for (int64_t t = 0; t < full; t += 32) spread32<true>(a + (t >> 3), out + t);
                uint8_t middle[4];
                std::memcpy(middle, a + (full >> 3), 2);
                std::memcpy(middle + 2, b, 2);
                spread32<true>(middle, out + full);
                for (int64_t t = 0; t < full; t += 32) spread32<true>(b + 2 + (t >> 3), out + n + 16 + t);
            }
        }
        // All rows start and end on 8-byte boundaries. Stream the edges
        // too, rather than mixing ordinary and streaming stores to a line.
        for (int64_t s = 0; s < rows; ++s) {
            const auto* src = reinterpret_cast<const uint8_t*>(buf + s * stride);
            uint8_t* dst = out + s * n;
            int64_t t = 0;
            for (; t < n && (reinterpret_cast<uintptr_t>(dst + t) & 31); t += 8)
                _mm_stream_si64(reinterpret_cast<long long*>(dst + t), spread8(src[t >> 3]));
            for (; t + 32 <= n; t += 32) spread32<true>(src + (t >> 3), dst + t);
            for (; t < n; t += 8)
                _mm_stream_si64(reinterpret_cast<long long*>(dst + t), spread8(src[t >> 3]));
        }
        return;
    }
    int64_t s = 0;
    if (n == 1) {
        for (; s < rows; ++s) out[s] = buf[s * stride] & 1;
        return;
    }
    if (n <= 8) {
        if (n == 0) return;
        for (const int64_t end = rows * n - 8; s * n <= end; ++s) {
            const uint64_t v = spread8(buf[s * stride] & 255);
            std::memcpy(out + s * n, &v, 8);
        }
    } else if (n <= 32) {
        s = spread_vectors<1>(buf, stride, out, n, rows);
    } else if (n <= 64) {
        s = spread_vectors<2>(buf, stride, out, n, rows);
    } else if (n <= 96) {
        s = spread_vectors<3>(buf, stride, out, n, rows);
    } else {
        s = spread_vectors<0>(buf, stride, out, n, rows);
    }
    for (; s < rows; ++s) spread_avx2(buf + s * stride, out + s * n, n);
}

SDIM_CHAIN_TARGET("avx512f,avx512bw") void spread_avx512(const uint64_t* w, uint8_t* out, int64_t n) {
    const __m512i one = _mm512_set1_epi8(1);
    int64_t t = 0;
    for (; t + 64 <= n; t += 64) _mm512_storeu_si512(out + t, _mm512_maskz_mov_epi8(w[t >> 6], one));
    if (t < n) {
        const __mmask64 keep = (__mmask64{1} << (n - t)) - 1;
        _mm512_mask_storeu_epi8(out + t, keep, _mm512_maskz_mov_epi8(w[t >> 6] & keep, one));
    }
}
#endif

// n bytes from src to dst, with non-temporal stores to the 64-byte lines of dst that it fills
// whole (plain copies before and after them). The caller fences (stream_fence) before the rows are
// read on another thread.
SDIM_CHAIN_INLINE void stream_copy_scalar(uint8_t* dst, const uint8_t* src, int64_t n) {
#if SDIM_CHAIN_X86
    const int64_t head = std::min<int64_t>(n, (64 - static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst) & 63)) & 63);
    std::memcpy(dst, src, static_cast<size_t>(head));
    int64_t k = head;
    for (; k + 16 <= n; k += 16)
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + k), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k)));
    std::memcpy(dst + k, src + k, static_cast<size_t>(n - k));
#else
    std::memcpy(dst, src, static_cast<size_t>(n));
#endif
}

inline void stream_fence() {
#if SDIM_CHAIN_X86
    _mm_sfence();
#endif
}

#if SDIM_CHAIN_X86
SDIM_CHAIN_TARGET("avx2") void stream_copy_avx2(uint8_t* dst, const uint8_t* src, int64_t n) {
    const int64_t head = std::min<int64_t>(n, (64 - static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst) & 63)) & 63);
    std::memcpy(dst, src, static_cast<size_t>(head));
    int64_t k = head;
    for (; k + 32 <= n; k += 32)
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + k),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k)));
    std::memcpy(dst + k, src + k, static_cast<size_t>(n - k));
}

SDIM_CHAIN_TARGET("avx512f") void stream_copy_avx512(uint8_t* dst, const uint8_t* src, int64_t n) {
    const int64_t head = std::min<int64_t>(n, (64 - static_cast<int64_t>(reinterpret_cast<uintptr_t>(dst) & 63)) & 63);
    std::memcpy(dst, src, static_cast<size_t>(head));
    int64_t k = head;
    for (; k + 64 <= n; k += 64) _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + k), _mm512_loadu_si512(src + k));
    std::memcpy(dst + k, src + k, static_cast<size_t>(n - k));
}
#endif

// Outputs of this many bytes or more whose pages are in place (`warm`) are written with
// non-temporal stores: they do not fit in the cache, so the stores skip reading the lines they
// fill. On fresh pages, which the kernel has just cleared through the cache, plain stores win.
constexpr int64_t kStreamBytes = int64_t{1} << 25;

// Rows 0 .. n_rows - 1 of a block's buffer into rows row0 onwards of the outputs.
struct Out {
    int64_t b0 = 0;  // the stream's block of states[0]
    uint8_t* det = nullptr;
    uint8_t* obs = nullptr;
    nb::dlpack::dtype dt;
    int64_t itemsize = 1;
    bool packed = false;
    bool warm = false;    // every page of the outputs was touched before
    bool stream = false;  // warm dense uint8 rows of kStreamBytes or more
    uint8_t* stage = nullptr;
};

template <typename T>
void write_values(const uint64_t* w, T* out, int64_t n) {
    int64_t t = 0;
    for (; t + 8 <= n; t += 8) {
        const uint64_t bits = w[t >> 6] >> (t & 63);
        for (int k = 0; k < 8; ++k) out[t + k] = static_cast<T>((bits >> k) & 1);
    }
    for (; t < n; ++t) out[t] = static_cast<T>((w[t >> 6] >> (t & 63)) & 1);
}

// Dispatch once per output per block, rather than once per row.
void write_dense_rows(const uint64_t* buf, int64_t stride, uint8_t* dst, int64_t n, int64_t n_rows, int64_t bytes) {
    auto write = [&](auto* out) {
        for (int64_t s = 0; s < n_rows; ++s)
            write_values(buf + s * stride, out + s * n, n);
    };
    if (bytes == 2) return write(reinterpret_cast<uint16_t*>(dst));
    if (bytes == 4) return write(reinterpret_cast<uint32_t*>(dst));
    write(reinterpret_cast<uint64_t*>(dst));
}

// n bytes from src to dst, eight at a time (the last eight may overlap the ones before).
SDIM_CHAIN_INLINE void copy_bytes(uint8_t* dst, const uint8_t* src, int64_t n) {
    if (n >= 8) {
        int64_t k = 0;
        for (; k + 8 < n; k += 8) std::memcpy(dst + k, src + k, 8);
        std::memcpy(dst + n - 8, src + n - 8, 8);
    } else {
        for (int64_t k = 0; k < n; ++k) dst[k] = src[k];
    }
}

template <class L>
SDIM_CHAIN_INLINE void rows_out_q2(const Plan& P, const uint64_t* buf, int64_t row0, int64_t n_rows, const Out& o) {
    const int64_t nd = P.nd, no = P.no, W = P.width;
    const int64_t isz = o.itemsize;
    if (isz != 1) {
        write_dense_rows(buf, W, o.det + row0 * nd * isz, nd, n_rows, isz);
        write_dense_rows(buf + P.dw, W, o.obs + row0 * no * isz, no, n_rows, isz);
        return;
    }
    if (o.packed) {
        const int64_t nbd = (nd + 7) >> 3, nbo = (no + 7) >> 3;
        // Narrow rows (1 to 8 bytes): one 8-byte store per row, whose bytes past the row fall in
        // the block's next rows, which are written after it. The last rows, whose store would pass
        // the block's end, are copied byte by byte.
        auto narrow = [&](uint8_t* out, int64_t nb, int64_t word) {
            int64_t s = 0;
            if (nb >= 1 && nb <= 8)
                for (const int64_t end = n_rows * nb - 8; s * nb <= end; ++s)
                    std::memcpy(out + s * nb, buf + s * W + word, 8);
            for (; s < n_rows; ++s)
                copy_bytes(out + s * nb, reinterpret_cast<const uint8_t*>(buf + s * W + word), nb);
        };
        narrow(o.det + row0 * nbd, nbd, 0);
        narrow(o.obs + row0 * nbo, nbo, P.dw);
        return;
    }
#if SDIM_CHAIN_X86
    if constexpr (L::vector_rows) {
        uint8_t* det = o.det + row0 * nd;
        spread_rows_avx2(buf, W, o.stage ? o.stage : det, nd, n_rows, o.stream && !o.stage);
        spread_rows_avx2(buf + P.dw, W, o.obs + row0 * no, no, n_rows);
        if (o.stage) L::stream_copy(det, o.stage, n_rows * nd);
        return;
    }
#endif
    if (o.stream) {
        for (int64_t s = 0; s < n_rows; ++s) {
            const uint64_t* row = buf + s * W;
            L::spread(row, o.stage + s * nd, nd);
            L::spread(row + P.dw, o.obs + (row0 + s) * no, no);
        }
        L::stream_copy(o.det + row0 * nd, o.stage, n_rows * nd);
        return;
    }
    {
        // Rows of fewer than 64 values: each 8 values from a byte of the row by a multiply, as one
        // 8-byte store whose bytes past the row fall in the block's next rows, written after it.
        // The last rows, whose stores would pass the block's end, are spread exactly.
        auto narrow = [&](uint8_t* out, int64_t n, int64_t word) {
            int64_t s = 0;
            if (n >= 1 && n < 64) {
                const int64_t chunks = (n + 7) >> 3;
                for (const int64_t end = n_rows * n - 8 * chunks; s < n_rows && s * n <= end; ++s) {
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(buf + s * W + word);
                    for (int64_t k = 0; k < chunks; ++k) {
                        const uint64_t x = (bytes[k] * 0x0101010101010101ull) & 0x8040201008040201ull;
                        const uint64_t v = ((x + 0x7F7F7F7F7F7F7F7Full) >> 7) & 0x0101010101010101ull;
                        std::memcpy(out + s * n + 8 * k, &v, 8);
                    }
                }
            }
            for (; s < n_rows; ++s) L::spread(buf + s * W + word, out + s * n, n);
        };
        narrow(o.det + row0 * nd, nd, 0);
        narrow(o.obs + row0 * no, no, P.dw);
        return;
    }
}

inline void set_block(Chain& c, int sh) {
    c.sh = sh;
    c.mask = (int64_t{1} << sh) - 1;
    c.total_i = c.n << sh;
    c.total = static_cast<double>(c.total_i);
    c.dmax = (c.total - c.inv) * sdim_geo::kMargin;
}

// The chains of a block of 2**sh shots: P's for a whole block, else a copy in `scratch` with the
// block's positions.
inline const std::vector<Chain>& block_chains(const Plan& P, int sh, std::vector<Chain>& scratch) {
    if (sh == kBlockShift) return P.chains;
    scratch = P.chains;
    for (Chain& c : scratch) set_block(c, sh);
    return scratch;
}

template <class L>
SDIM_CHAIN_INLINE void walk_q2_t(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows,
                                 const Out& o) {
    const int64_t W = P.width;
    // Block zero is one row. Keep the usual padding, but only one chain's positions at a time.
    const bool tiny = o.b0 == 0 && c_lo == 0 && c_hi == 1 && W <= 8 && P.max_rank <= 64;
    uint64_t first_row[8 + 8]{}, first_coef[2]{};
    std::vector<uint64_t> buf_v(tiny ? 0 : static_cast<size_t>(kBlock * W) + 8);
    std::vector<uint64_t> sw_v(tiny ? 0 : static_cast<size_t>((P.max_rank + 63) >> 6) + 1);
    uint64_t* buf = tiny ? first_row : buf_v.data();
    uint64_t* sw = tiny ? first_coef : sw_v.data();
    alignas(64) Stream st;
    st.g = &g_tables;
    Rng aux;
    std::vector<Chain> scratch;
    const int64_t start0 = block_start(o.b0);
    Out out = o;
    std::vector<uint8_t> stage;
    if (o.warm && !o.packed && o.itemsize == 1 && rows * (P.nd + P.no) >= kStreamBytes) {
        out.stream = true;
        // Stream word-aligned rows directly. Overlapping tails still need staging.
        if (!L::vector_rows || P.nd < 32 || (P.nd & 7) || (reinterpret_cast<uintptr_t>(o.det) & 7)) {
            stage.resize(static_cast<size_t>(kBlock * P.nd) + 64);
            out.stage = stage.data();
        }
    }
    for (int64_t c = c_lo; c < c_hi; ++c) {
        const uint64_t* state = states + 4 * c;
        const int sh = block_shift(o.b0 + c);
        const int64_t size = int64_t{1} << sh;
        st.start(state);
        aux.seed(state, kAux);
        std::memset(buf, 0, sizeof(uint64_t) * static_cast<size_t>(size * W));
        Chain first;
        for (const Chain& ch : tiny ? P.chains : block_chains(P, sh, scratch)) {
            if (ch.p <= 0.0) continue;
            if (tiny) {
                first = ch;
                set_block(first, sh);
            }
            walk_chain_q2<L>(P, tiny ? first : ch, st, aux, buf, sw);
        }
        const int64_t row0 = block_start(o.b0 + c) - start0;
        const int64_t n_rows = std::min<int64_t>(size, rows - row0);
        if (n_rows > 0) rows_out_q2<L>(P, buf, row0, n_rows, out);
    }
    if (out.stream) stream_fence();
}

// ---------------------------------------------------------------------------------------------
// The walk at q != 2 (sdim.dem_chain._walk_residues).

SDIM_CHAIN_INLINE int64_t vector_q(const Plan& P, const Chain& c, int64_t j, Rng& aux, uint64_t* coef) {
    if (c.kind == kOne) {
        coef[0] = aux.lemire(static_cast<uint64_t>(P.q - 1), P.t_q1) + 1;
    } else if (c.kind == kMany) {
        const uint64_t qu = static_cast<uint64_t>(P.q);
        for (;;) {
            bool nonzero = false;
            for (int g = 0; g < c.rank; ++g) {
                const uint64_t a = aux.lemire(qu, P.t_q);
                coef[g] = a;
                nonzero |= a != 0;
            }
            if (nonzero) break;
        }
    } else {
        const int64_t tb = P.rec_table[j];
        const int64_t slot = table_slot(P, tb, aux);
        const int64_t* info = &P.tab_info[5 * tb];
        const int64_t base = info[2] + slot * info[3];
        for (int64_t g = 0; g < info[3]; ++g) coef[g] = P.tab_coef[base + g];
        return slot;
    }
    return -1;
}

// Adds sum_g coef[g] * generator_g of record j to a row of the outputs, residues mod q: column t
// is det[t] for t < nd, else obs[t - nd], each a T that holds q - 1.
template <typename T>
SDIM_CHAIN_INLINE void add_gens_out(const Plan& P, int64_t j, const uint64_t* coef, T* det, T* obs) {
    const uint64_t qu = static_cast<uint64_t>(P.q);
    const uint64_t nprime = P.nprime;
    const int64_t nd = P.nd;
    T* const obs_base = obs - nd;
    const int64_t g0 = P.rec_gen[j], g1 = P.rec_gen[j + 1];
    for (int64_t g = g0; g < g1; ++g) {
        const uint64_t a = coef[g - g0];
        if (a == 0) continue;
        for (int64_t e = P.gen_ent[g]; e < P.gen_ent[g + 1]; ++e) {
            const uint64_t v = P.ent_val[e];
            uint64_t inc;
            if (nprime != 0) {
                const uint64_t prod = a * v;
                const uint64_t m = ((prod & kLow32) * nprime) & kLow32;
                const uint64_t x = (prod + m * qu) >> 32;
                inc = x >= qu ? x - qu : x;
            } else {
                inc = (a * v) % qu;
            }
            const int64_t t = P.ent_tgt[e];
            T& cell = (t < nd ? det : obs_base)[t];
            const uint64_t y = static_cast<uint64_t>(cell) + inc;
            cell = static_cast<T>(y >= qu ? y - qu : y);
        }
    }
}

// The increment of entry e of a generator with coefficient a, mod q.
SDIM_CHAIN_INLINE uint64_t increment(const Plan& P, uint64_t a, uint64_t v) {
    const uint64_t qu = static_cast<uint64_t>(P.q);
    if (P.nprime != 0) {
        const uint64_t prod = a * v;
        const uint64_t m = ((prod & kLow32) * P.nprime) & kLow32;
        const uint64_t x = (prod + m * qu) >> 32;
        return x >= qu ? x - qu : x;
    }
    return (a * v) % qu;
}

// The walk at q != 2 into rows of T. A block's output rows are zeroed and its firings add up in
// them. When the block's rows are large (kListBytes), the walk instead lists each entry it adds
// (column, increment) under its shot, and the lists then fill the rows one after the other, so that
// each row stays in the cache while it is filled. Sums mod q do not depend on the order of their
// terms.
template <class L, typename T>
SDIM_CHAIN_INLINE void walk_q_t(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows,
                                const Out& o) {
    std::vector<uint64_t> coef(static_cast<size_t>(P.max_rank) + 1);
    T* const det = reinterpret_cast<T*>(o.det);
    T* const obs = reinterpret_cast<T*>(o.obs);
    const int64_t nd = P.nd, no = P.no;
    const uint64_t qu = static_cast<uint64_t>(P.q);
    const bool listed = static_cast<int64_t>(kBlock) * (nd + no) * static_cast<int64_t>(sizeof(T)) > kListBytes
                        && nd + no < (int64_t{1} << 32);
    std::vector<std::vector<uint64_t>> by_shot(listed ? kBlock : 0);  // column << 32 | increment
    alignas(64) Stream st;
    st.g = &g_tables;
    Rng aux;
    std::vector<Chain> scratch;
    const int64_t start0 = block_start(o.b0);
    for (int64_t c = c_lo; c < c_hi; ++c) {
        const uint64_t* state = states + 4 * c;
        const int sh = block_shift(o.b0 + c);
        st.start(state);
        aux.seed(state, kAux);
        const int64_t row0 = block_start(o.b0 + c) - start0;
        const int64_t n_rows = std::min<int64_t>(int64_t{1} << sh, rows - row0);
        if (n_rows > 0 && !listed) {
            std::memset(det + row0 * nd, 0, sizeof(T) * static_cast<size_t>(n_rows * nd));
            std::memset(obs + row0 * no, 0, sizeof(T) * static_cast<size_t>(n_rows * no));
        }
        for (const Chain& ch : block_chains(P, sh, scratch)) {
            if (ch.p <= 0.0) continue;
            each_candidate<L>(ch, st, [&](int64_t pos, uint64_t) {
                const int64_t j = ch.first + (pos >> ch.sh);
                if (thinned(P, ch, j, aux)) return;
                vector_q(P, ch, j, aux, coef.data());
                const int64_t s = pos & ch.mask;
                if (s >= n_rows) return;
                if (!listed) {
                    add_gens_out(P, j, coef.data(), det + (row0 + s) * nd, obs + (row0 + s) * no);
                    return;
                }
                const int64_t g0 = P.rec_gen[j], g1 = P.rec_gen[j + 1];
                for (int64_t g = g0; g < g1; ++g) {
                    const uint64_t a = coef[g - g0];
                    if (a == 0) continue;
                    const int64_t e0 = P.gen_ent[g], e1 = P.gen_ent[g + 1];
                    std::vector<uint64_t>& out = by_shot[static_cast<size_t>(s)];
                    for (int64_t e = e0; e < e1; ++e)
                        out.push_back((static_cast<uint64_t>(P.ent_tgt[e]) << 32) | increment(P, a, P.ent_val[e]));
                }
            });
        }
        if (!listed || n_rows <= 0) continue;
        for (int64_t s = 0; s < n_rows; ++s) {
            T* drow = det + (row0 + s) * nd;
            T* orow = obs + (row0 + s) * no;
            std::memset(drow, 0, sizeof(T) * static_cast<size_t>(nd));
            std::memset(orow, 0, sizeof(T) * static_cast<size_t>(no));
            T* const obs_base = orow - nd;
            std::vector<uint64_t>& list = by_shot[static_cast<size_t>(s)];
            for (const uint64_t v : list) {
                const int64_t t = static_cast<int64_t>(v >> 32);
                T& cell = (t < nd ? drow : obs_base)[t];
                const uint64_t y = static_cast<uint64_t>(cell) + (v & kLow32);
                cell = static_cast<T>(y >= qu ? y - qu : y);
            }
            list.clear();
        }
    }
}

template <class L>
SDIM_CHAIN_INLINE void walk_any_t(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows,
                                  const Out& o) {
    if (P.q == 2) return walk_q2_t<L>(P, c_lo, c_hi, states, rows, o);
    switch (o.dt.bits) {
        case 8: return walk_q_t<L, uint8_t>(P, c_lo, c_hi, states, rows, o);
        case 16: return walk_q_t<L, uint16_t>(P, c_lo, c_hi, states, rows, o);
        case 32: return walk_q_t<L, uint32_t>(P, c_lo, c_hi, states, rows, o);
        default: return walk_q_t<L, uint64_t>(P, c_lo, c_hi, states, rows, o);
    }
}

// The levels: what fills the skip stream, precomputes skips and spreads bits into bytes.
struct LScalar {
    static constexpr bool vector_rows = false;
    static SDIM_CHAIN_INLINE void fill(Lanes& l, uint64_t* r, double* ln, const Tables& g) { fill_scalar(l, r, ln, g); }
    static SDIM_CHAIN_INLINE void pre(const double* ln, int64_t* sk, int from, double inv, double total, double dmax) {
        pre_scalar(ln, sk, from, inv, total, dmax);
    }
    static SDIM_CHAIN_INLINE void spread(const uint64_t* w, uint8_t* out, int64_t n) { spread_scalar(w, out, n); }
    static SDIM_CHAIN_INLINE void stream_copy(uint8_t* dst, const uint8_t* src, int64_t n) {
        stream_copy_scalar(dst, src, n);
    }
};

void walk_scalar(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o) {
    walk_any_t<LScalar>(P, c_lo, c_hi, states, rows, o);
}

#if SDIM_CHAIN_X86
struct LAvx2 {
    static constexpr bool vector_rows = true;
    static SDIM_CHAIN_INLINE void fill(Lanes& l, uint64_t* r, double* ln, const Tables& g) { fill_avx2(l, r, ln, g); }
    static SDIM_CHAIN_INLINE void pre(const double* ln, int64_t* sk, int from, double inv, double total, double dmax) {
        pre_avx2(ln, sk, from, inv, total, dmax);
    }
    static SDIM_CHAIN_INLINE void spread(const uint64_t* w, uint8_t* out, int64_t n) { spread_avx2(w, out, n); }
    static SDIM_CHAIN_INLINE void stream_copy(uint8_t* dst, const uint8_t* src, int64_t n) {
        stream_copy_avx2(dst, src, n);
    }
};

struct LAvx512 {
    static constexpr bool vector_rows = false;
    static SDIM_CHAIN_INLINE void fill(Lanes& l, uint64_t* r, double* ln, const Tables& g) { fill_avx512(l, r, ln, g); }
    static SDIM_CHAIN_INLINE void pre(const double* ln, int64_t* sk, int from, double inv, double total, double dmax) {
        pre_avx512(ln, sk, from, inv, total, dmax);
    }
    static SDIM_CHAIN_INLINE void spread(const uint64_t* w, uint8_t* out, int64_t n) { spread_avx512(w, out, n); }
    static SDIM_CHAIN_INLINE void stream_copy(uint8_t* dst, const uint8_t* src, int64_t n) {
        stream_copy_avx512(dst, src, n);
    }
};

SDIM_CHAIN_TARGET("avx2,bmi,bmi2,lzcnt,popcnt")
void walk_avx2(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o) {
    walk_any_t<LAvx2>(P, c_lo, c_hi, states, rows, o);
}

SDIM_CHAIN_TARGET("avx512f,avx512dq,avx512cd,avx512vl,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt")
void walk_avx512(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o) {
    walk_any_t<LAvx512>(P, c_lo, c_hi, states, rows, o);
}
#endif

// ---------------------------------------------------------------------------------------------
// The walk that also lists every firing (sdim.dem_chain._walk_fired): the rows of the walk, and per
// shot its fired mechanisms in increasing order with their coefficients (the row of a table).

// A firing of the block: its mechanism, position in its chain, shot, and coef[at .. at + n).
struct FiredEvent {
    int64_t mech, pos, at;
    int32_t s, n;
};

struct FiredIn {
    const int64_t* rec_mech = nullptr;
    const double* ch_z = nullptr;
    const double* ch_lz = nullptr;
    const int64_t* rec_zthr = nullptr;
};

struct FiredOut {
    std::vector<int64_t> counts, mech, coef_off{0}, coef;
};

// The scratch arrays of fired_block.
struct FiredScratch {
    std::vector<uint64_t> keys;
    std::vector<int64_t> start, place;
};

// sdim.dem_chain._next_skip of a zero-stream draw d.
inline double zero_skip(const Tables& g, uint64_t d, double lz, double inv, double limit) {
    if (lz == -std::numeric_limits<double>::infinity()) return 0.0;
    const uint64_t n = unit_n(d);
    const double x = sdim_geo::ln_fast(g, n) * inv;
    const double delta = (x - inv) * sdim_geo::kMargin;
    if (x - delta >= limit) return x;
    const double f = sdim_geo::floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) return f;
    return sdim_geo::skip_exact(g, n, lz);
}

// A block's firings into the lists: the zero firings of its subgroup chains (where the walk put no
// firing), then each of its first n_rows shots' firings sorted by mechanism.
inline void fired_block(const Plan& P, const std::vector<Chain>& chains, const uint64_t* state, int sh,
                        int64_t n_rows, int64_t out_row, std::vector<FiredEvent>& ev, std::vector<int64_t>& coef,
                        const std::vector<size_t>& lo, const std::vector<size_t>& hi, const FiredIn& in,
                        FiredOut& out, FiredScratch& scratch) {
    Rng zg;
    zg.seed(state, 6);
    const int64_t mask = (int64_t{1} << sh) - 1;
    for (size_t k = 0; k < chains.size(); ++k) {
        const Chain& c = chains[k];
        if (c.kind == kTable || !(in.ch_z[k] > 0.0)) continue;
        const double total = static_cast<double>(c.n << sh);
        const double lz = in.ch_lz[k];
        const double inv = 1.0 / lz;
        size_t i = lo[k];
        double posf = -1.0;
        for (;;) {
            posf += 1.0 + zero_skip(g_tables, zg.next(), lz, inv, total - 1.0 - posf);
            if (posf >= total) break;
            const auto pos = static_cast<int64_t>(posf);
            const int64_t j = c.first + (pos >> sh);
            if (c.binned) {
                const auto th = static_cast<uint64_t>(in.rec_zthr[j]);
                if (th != kFull && (zg.next() >> 11) >= th) continue;
            }
            while (i < hi[k] && ev[i].pos < pos) ++i;
            if (i < hi[k] && ev[i].pos == pos) continue;
            const int64_t sh_s = pos & mask;
            if (sh_s >= n_rows) continue;
            ev.push_back(FiredEvent{in.rec_mech[j], pos, static_cast<int64_t>(coef.size()), static_cast<int32_t>(sh_s),
                                    c.rank});
            coef.resize(coef.size() + static_cast<size_t>(c.rank), 0);
        }
    }
    // The events of the first n_rows shots by shot (a counting pass), each shot's sorted by mechanism:
    // keys mechanism << 32 | event, the mechanisms being distinct within a shot.
    std::vector<uint64_t>& keys = scratch.keys;
    std::vector<int64_t>& start = scratch.start;
    start.assign(static_cast<size_t>(n_rows) + 1, 0);
    size_t kept = 0, kept_coef = 0;
    for (const FiredEvent& e : ev)
        if (e.s < n_rows) {
            ++start[static_cast<size_t>(e.s) + 1];
            ++kept;
            kept_coef += static_cast<size_t>(e.n);
        }
    for (int64_t s = 0; s < n_rows; ++s) start[static_cast<size_t>(s) + 1] += start[static_cast<size_t>(s)];
    keys.resize(kept);
    {
        std::vector<int64_t>& place = scratch.place;
        place.assign(start.begin(), start.end() - 1);
        for (size_t e = 0; e < ev.size(); ++e)
            if (ev[e].s < n_rows)
                keys[static_cast<size_t>(place[static_cast<size_t>(ev[e].s)]++)] =
                    (static_cast<uint64_t>(ev[e].mech) << 32) | static_cast<uint64_t>(e);
    }
    const size_t m0 = out.mech.size(), c0 = out.coef.size();
    out.mech.resize(m0 + kept);
    out.coef_off.resize(m0 + kept + 1);
    out.coef.resize(c0 + kept_coef);
    int64_t* om = out.mech.data() + m0;
    int64_t* oo = out.coef_off.data() + m0 + 1;
    int64_t* oc = out.coef.data() + c0;
    int64_t at = static_cast<int64_t>(c0);
    for (int64_t s = 0; s < n_rows; ++s) {
        uint64_t* k0 = keys.data() + start[static_cast<size_t>(s)];
        uint64_t* k1 = keys.data() + start[static_cast<size_t>(s) + 1];
        if (k1 - k0 <= 16) {
            for (uint64_t* x = k0 + 1; x < k1; ++x) {
                const uint64_t v = *x;
                uint64_t* y = x;
                for (; y > k0 && *(y - 1) > v; --y) *y = *(y - 1);
                *y = v;
            }
        } else {
            std::sort(k0, k1);
        }
        for (uint64_t* x = k0; x < k1; ++x) {
            const FiredEvent& e = ev[static_cast<size_t>(*x & kLow32)];
            *om++ = e.mech;
            const int64_t* from = coef.data() + e.at;
            for (int32_t t = 0; t < e.n; ++t) oc[t] = from[t];
            oc += e.n;
            at += e.n;
            *oo++ = at;
        }
        out.counts[static_cast<size_t>(out_row + s)] = k1 - k0;
    }
}

template <class L>
SDIM_CHAIN_INLINE void fired_t(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows,
                               const Out& o, const FiredIn& in, FiredOut& out) {
    const int64_t nd = P.nd, no = P.no, W = P.width;
    const bool q2 = P.q == 2;
    std::vector<uint64_t> buf_v(q2 ? static_cast<size_t>(kBlock * W) + 8 : 0);
    uint64_t* buf = buf_v.data();
    std::vector<uint64_t> sw(static_cast<size_t>((P.max_rank + 63) >> 6) + 1);
    std::vector<uint64_t> cv(static_cast<size_t>(P.max_rank) + 1);
    std::vector<FiredEvent> ev;
    std::vector<int64_t> coef;
    std::vector<size_t> lo(P.chains.size()), hi(P.chains.size());
    FiredScratch fs;
    alignas(64) Stream st;
    st.g = &g_tables;
    Rng aux;
    std::vector<Chain> scratch;
    const int64_t start0 = block_start(o.b0);
    const int64_t task_row0 = block_start(o.b0 + c_lo) - start0;
    out.counts.assign(static_cast<size_t>(std::max<int64_t>(0, std::min(rows, block_start(o.b0 + c_hi) - start0)
                                                                   - task_row0)),
                      0);
    for (int64_t c = c_lo; c < c_hi; ++c) {
        const uint64_t* state = states + 4 * c;
        const int sh = block_shift(o.b0 + c);
        const int64_t size = int64_t{1} << sh;
        const int64_t row0 = block_start(o.b0 + c) - start0;
        const int64_t n_rows = std::min<int64_t>(size, rows - row0);
        st.start(state);
        aux.seed(state, kAux);
        ev.clear();
        coef.clear();
        if (q2) {
            std::memset(buf, 0, sizeof(uint64_t) * static_cast<size_t>(size * W));
        } else if (n_rows > 0) {
            std::memset(o.det + row0 * nd * o.itemsize, 0, static_cast<size_t>(n_rows * nd * o.itemsize));
            std::memset(o.obs + row0 * no * o.itemsize, 0, static_cast<size_t>(n_rows * no * o.itemsize));
        }
        const std::vector<Chain>& chains = block_chains(P, sh, scratch);
        for (size_t k = 0; k < chains.size(); ++k) {
            const Chain& ch = chains[k];
            lo[k] = hi[k] = ev.size();
            if (ch.p <= 0.0) continue;
            each_candidate<L>(ch, st, [&](int64_t pos, uint64_t d) {
                const int64_t j = ch.first + (pos >> ch.sh);
                if (thinned(P, ch, j, aux)) return;
                const int64_t s = pos & ch.mask;
                const auto at = static_cast<int64_t>(coef.size());
                int32_t n;
                if (q2) {
                    if (ch.kind == kLine) {
                        sw[0] = 1;
                    } else if (ch.kind == kBits) {
                        sw[0] = bits_vector(d, ch.rank, aux);
                    } else if (ch.kind == kWide) {
                        wide_vector(ch.rank, aux, sw.data());
                    } else {
                        const int64_t tb = P.rec_table[j];
                        const int64_t slot = table_slot(P, tb, aux);
                        const int64_t* info = &P.tab_info[5 * tb];
                        const int64_t base = info[2] + slot * info[3];
                        for (int64_t i = 0; i < ((info[3] + 63) >> 6); ++i) sw[i] = 0;
                        for (int64_t gi = 0; gi < info[3]; ++gi)
                            if (P.tab_coef[base + gi] & 1) sw[gi >> 6] |= uint64_t{1} << (gi & 63);
                        coef.push_back(slot);
                    }
                    if (ch.kind != kTable)
                        for (int g = 0; g < ch.rank; ++g) coef.push_back(static_cast<int64_t>((sw[g >> 6] >> (g & 63)) & 1));
                    n = static_cast<int32_t>(coef.size() - static_cast<size_t>(at));
                    uint64_t* row = buf + s * W;
                    for (int64_t x = P.gen_ptr[j]; x < P.gen_ptr[j + 1]; ++x) {
                        const uint32_t b = P.gen_b[x];
                        const uint32_t gi = P.gen_g[x];
                        row[b >> 6] ^= ((sw[gi >> 6] >> (gi & 63)) & 1) << (b & 63);
                    }
                } else {
                    const int64_t slot = vector_q(P, ch, j, aux, cv.data());
                    if (slot >= 0) {
                        coef.push_back(slot);
                    } else {
                        for (int g = 0; g < ch.rank; ++g) coef.push_back(static_cast<int64_t>(cv[g]));
                    }
                    n = static_cast<int32_t>(coef.size() - static_cast<size_t>(at));
                    if (s < n_rows) {
                        if (o.itemsize == 1)
                            add_gens_out(P, j, cv.data(), o.det + (row0 + s) * nd, o.obs + (row0 + s) * no);
                        else if (o.itemsize == 2)
                            add_gens_out(P, j, cv.data(), reinterpret_cast<uint16_t*>(o.det) + (row0 + s) * nd,
                                         reinterpret_cast<uint16_t*>(o.obs) + (row0 + s) * no);
                        else if (o.itemsize == 4)
                            add_gens_out(P, j, cv.data(), reinterpret_cast<uint32_t*>(o.det) + (row0 + s) * nd,
                                         reinterpret_cast<uint32_t*>(o.obs) + (row0 + s) * no);
                        else
                            add_gens_out(P, j, cv.data(), reinterpret_cast<uint64_t*>(o.det) + (row0 + s) * nd,
                                         reinterpret_cast<uint64_t*>(o.obs) + (row0 + s) * no);
                    }
                }
                ev.push_back(FiredEvent{in.rec_mech[j], pos, at, static_cast<int32_t>(s), n});
            });
            hi[k] = ev.size();
        }
        if (n_rows <= 0) continue;
        if (q2) rows_out_q2<L>(P, buf, row0, n_rows, o);
        fired_block(P, chains, state, sh, n_rows, row0 - task_row0, ev, coef, lo, hi, in, out, fs);
        if (sh == kBlockShift && out.mech.capacity() < 2 * out.mech.size() + 64) {
            // Room for the task's rows at the rate of its rows so far, and a quarter more.
            const auto done = static_cast<double>(row0 + n_rows - task_row0);
            const double left = static_cast<double>(out.counts.size()) / std::max(done, 1.0) * 1.25;
            out.mech.reserve(static_cast<size_t>(static_cast<double>(out.mech.size()) * left) + 64);
            out.coef_off.reserve(out.mech.capacity() + 1);
            out.coef.reserve(static_cast<size_t>(static_cast<double>(out.coef.size()) * left) + 64);
        }
    }
}

void fired_scalar(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o,
                  const FiredIn& in, FiredOut& out) {
    fired_t<LScalar>(P, c_lo, c_hi, states, rows, o, in, out);
}

#if SDIM_CHAIN_X86
SDIM_CHAIN_TARGET("avx2,bmi,bmi2,lzcnt,popcnt")
void fired_avx2(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o,
                const FiredIn& in, FiredOut& out) {
    fired_t<LAvx2>(P, c_lo, c_hi, states, rows, o, in, out);
}

SDIM_CHAIN_TARGET("avx512f,avx512dq,avx512cd,avx512vl,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt")
void fired_avx512(const Plan& P, int64_t c_lo, int64_t c_hi, const uint64_t* states, int64_t rows, const Out& o,
                  const FiredIn& in, FiredOut& out) {
    fired_t<LAvx512>(P, c_lo, c_hi, states, rows, o, in, out);
}
#endif

using WalkFn = void (*)(const Plan&, int64_t, int64_t, const uint64_t*, int64_t, const Out&);

// ---------------------------------------------------------------------------------------------
// Python interface.

using CI64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using CU64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using CF64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;

struct ChainWalkPlan {
    Plan p;
    bool general = false;  // q = 2: every chain reads the general entries (the fired walk's plan)
};

template <typename T>
int64_t pack_at(const void* pack, int64_t k) {
    return static_cast<int64_t>(static_cast<const T*>(pack)[k]);
}

// The q = 2 entries of a plan (Plan::codes, gen_*) from `pack`.
template <typename T>
bool fill_q2(Plan& P, const T* pack, int64_t pack_len, const int64_t* rec_off, int64_t n_rec, bool all_general) {
    (void)pack_len;
    const int64_t nd = P.nd;
    const int64_t obs_bit = 64 * P.dw;
    const uint32_t junk = static_cast<uint32_t>(64 * (P.dw + P.ow));
    if (64 * P.width >= (int64_t{1} << 27)) return false;
    const int64_t n_tab = static_cast<int64_t>(P.tab_info.size() / 5);
    if (n_tab) P.rec_table.assign(static_cast<size_t>(n_rec), -1);
    // The entries of each record with an odd coefficient (the others change nothing at q = 2).
    std::vector<int32_t> count(static_cast<size_t>(n_rec));
    auto generators = [&](int64_t j, int64_t& ng) {
        const int64_t head = static_cast<int64_t>(pack[rec_off[j]]);
        ng = head;
        if (head < 0) {
            const int64_t tb = -head - 1;
            if (tb >= n_tab) return false;
            P.rec_table[static_cast<size_t>(j)] = static_cast<int32_t>(tb);
            ng = P.tab_info[5 * tb + 3];
        }
        return true;
    };
    bool general = false;
    for (Chain& c : P.chains) {
        int64_t most = 1;
        for (int64_t j = c.first; j < c.first + c.n; ++j) {
            int64_t ng;
            if (!generators(j, ng)) return false;
            int64_t p = rec_off[j] + 1, n = 0;
            for (int64_t g = 0; g < ng; ++g) {
                const int64_t size = static_cast<int64_t>(pack[p++]);
                for (int64_t e = 0; e < size; ++e, p += 2) n += static_cast<int64_t>(pack[p + 1]) & 1;
            }
            count[static_cast<size_t>(j)] = static_cast<int32_t>(n);
            most = std::max(most, n);
            P.max_rank = std::max<int64_t>(P.max_rank, ng);
        }
        // Slots: LINE chains (codes are bits) and BITS chains (bit << 5 | generator) of at most
        // kMaxSlots entries per record, the rest of a record's slots holding the spare word's bit.
        c.slots = 0;
        if (all_general || (c.kind != kLine && c.kind != kBits) || most > kMaxSlots) {
            general = true;
            continue;
        }
        int k = static_cast<int>(most);
        if (c.kind == kBits && k < 2) k = 2;
        if (k == 5) k = 6;
        if (k == 7) k = 8;
        c.slots = k;
        c.code_off = static_cast<int64_t>(P.codes.size());
        P.codes.resize(P.codes.size() + static_cast<size_t>(c.n * k), c.kind == kLine ? junk : junk << 5);
        uint32_t* w = P.codes.data() + c.code_off;
        for (int64_t j = c.first; j < c.first + c.n; ++j, w += k) {
            const int64_t head = static_cast<int64_t>(pack[rec_off[j]]);
            const int64_t ng = head < 0 ? P.tab_info[5 * (-head - 1) + 3] : head;
            int64_t p = rec_off[j] + 1;
            int e_out = 0;
            for (int64_t g = 0; g < ng; ++g) {
                const int64_t size = static_cast<int64_t>(pack[p++]);
                for (int64_t e = 0; e < size; ++e, p += 2) {
                    if (!(static_cast<int64_t>(pack[p + 1]) & 1)) continue;
                    const int64_t t = static_cast<int64_t>(pack[p]);
                    const auto b = static_cast<uint32_t>(t < nd ? t : obs_bit + t - nd);
                    w[e_out++] = c.kind == kLine ? b : (b << 5) | static_cast<uint32_t>(g);
                }
            }
        }
    }
    if (!general) return true;
    // The general entries of the records of the other chains: for record j, gen_b[k] (the bit of
    // the row) and gen_g[k] (the generator) for k in gen_ptr[j] .. gen_ptr[j + 1].
    P.gen_ptr.assign(static_cast<size_t>(n_rec) + 1, 0);
    for (const Chain& c : P.chains)
        if (c.slots == 0)
            for (int64_t j = c.first; j < c.first + c.n; ++j) P.gen_ptr[static_cast<size_t>(j) + 1] = count[static_cast<size_t>(j)];
    for (int64_t j = 0; j < n_rec; ++j) P.gen_ptr[static_cast<size_t>(j) + 1] += P.gen_ptr[static_cast<size_t>(j)];
    P.gen_b.resize(static_cast<size_t>(P.gen_ptr[static_cast<size_t>(n_rec)]));
    P.gen_g.resize(P.gen_b.size());
    for (const Chain& c : P.chains) {
        if (c.slots != 0) continue;
        for (int64_t j = c.first; j < c.first + c.n; ++j) {
            const int64_t head = static_cast<int64_t>(pack[rec_off[j]]);
            const int64_t ng = head < 0 ? P.tab_info[5 * (-head - 1) + 3] : head;
            int64_t p = rec_off[j] + 1;
            auto k = static_cast<size_t>(P.gen_ptr[static_cast<size_t>(j)]);
            for (int64_t g = 0; g < ng; ++g) {
                const int64_t size = static_cast<int64_t>(pack[p++]);
                for (int64_t e = 0; e < size; ++e, p += 2) {
                    if (!(static_cast<int64_t>(pack[p + 1]) & 1)) continue;
                    const int64_t t = static_cast<int64_t>(pack[p]);
                    P.gen_b[k] = static_cast<uint32_t>(t < nd ? t : obs_bit + t - nd);
                    P.gen_g[k] = static_cast<uint32_t>(g);
                    ++k;
                }
            }
        }
    }
    return true;
}

template <typename T>
bool fill_q(Plan& P, const T* pack, const int64_t* rec_off, int64_t n_rec) {
    P.rec_gen.assign(static_cast<size_t>(n_rec) + 1, 0);
    P.rec_table.assign(static_cast<size_t>(n_rec), -1);
    P.gen_ent.assign(1, 0);
    const int64_t cols = P.nd + P.no;
    for (int64_t j = 0; j < n_rec; ++j) {
        const int64_t off = rec_off[j];
        const int64_t head = static_cast<int64_t>(pack[off]);
        int64_t ng = head;
        if (head < 0) {
            const int64_t tb = -head - 1;
            if (tb >= static_cast<int64_t>(P.tab_info.size() / 5)) return false;
            P.rec_table[static_cast<size_t>(j)] = static_cast<int32_t>(tb);
            ng = P.tab_info[5 * tb + 3];
        }
        int64_t p = off + 1;
        for (int64_t g = 0; g < ng; ++g) {
            const int64_t size = static_cast<int64_t>(pack[p++]);
            for (int64_t e = 0; e < size; ++e, p += 2) {
                const int64_t t = static_cast<int64_t>(pack[p]);
                if (t < 0 || t >= cols) return false;
                P.ent_tgt.push_back(static_cast<uint32_t>(t));
                P.ent_val.push_back(static_cast<uint64_t>(pack[p + 1]));
            }
            P.gen_ent.push_back(static_cast<int64_t>(P.ent_tgt.size()));
        }
        P.rec_gen[static_cast<size_t>(j) + 1] = P.rec_gen[static_cast<size_t>(j)] + ng;
        P.max_rank = std::max<int64_t>(P.max_rank, ng);
    }
    return true;
}

// The walk plan of chain arrays (pointers as in ChainArrays) and a pack, or null.
std::unique_ptr<ChainWalkPlan> make_plan(int64_t q, int64_t nd, int64_t no, size_t n_chains, const int64_t* ch_first,
                                         const int64_t* ch_n, const int64_t* ch_kind, const int64_t* ch_rank,
                                         const double* ch_p, const double* ch_lk, const int64_t* ch_binned,
                                         int64_t n_rec, const int64_t* rec_off, const int64_t* rec_thr,
                                         const void* pack, bool int32_pack, int64_t pack_len, const int64_t* tab_info,
                                         size_t n_tab, const uint64_t* tab_keep, size_t n_keep,
                                         const int64_t* tab_alias, size_t n_alias, const uint64_t* tab_coef,
                                         size_t n_coef, uint64_t nprime, bool all_general = false) {
    if (std::endian::native != std::endian::little || q < 1 || q > 2147483647 || nd < 0 || no < 0) return nullptr;
    auto plan = std::make_unique<ChainWalkPlan>();
    Plan& P = plan->p;
    P.q = q;
    P.nd = nd;
    P.no = no;
    P.dw = (nd + 63) >> 6;
    P.ow = (no + 63) >> 6;
    P.width = P.dw + P.ow + 1;
    P.nprime = nprime;
    P.t_q = (uint64_t{1} << 32) % static_cast<uint64_t>(q);
    P.t_q1 = q > 2 ? (uint64_t{1} << 32) % static_cast<uint64_t>(q - 1) : 0;
    P.tab_info.assign(tab_info, tab_info + n_tab * 5);
    P.tab_keep.assign(tab_keep, tab_keep + n_keep);
    P.tab_alias.assign(tab_alias, tab_alias + n_alias);
    P.tab_coef.assign(tab_coef, tab_coef + n_coef);
    bool any_binned = false;
    for (size_t k = 0; k < n_chains; ++k) any_binned |= ch_binned[k] != 0;
    // The thresholds, read by binned chains alone.
    if (any_binned) P.thr.assign(rec_thr, rec_thr + n_rec);
    P.chains.reserve(n_chains);
    for (size_t k = 0; k < n_chains; ++k) {
        Chain c;
        c.first = ch_first[k];
        c.n = ch_n[k];
        c.kind = static_cast<int>(ch_kind[k]);
        c.rank = static_cast<int>(ch_rank[k]);
        c.p = ch_p[k];
        c.lk = ch_lk[k];
        c.inv = 1.0 / c.lk;
        c.total_i = c.n * kBlock;
        c.total = static_cast<double>(c.total_i);
        c.dmax = (c.total - c.inv) * sdim_geo::kMargin;
        c.binned = ch_binned[k] != 0;
        if (c.first < 0 || c.n < 0 || c.first + c.n > n_rec || c.kind < 0 || c.kind > kMany) return nullptr;
        if (q == 2 ? (c.kind == kOne || c.kind == kMany) : (c.kind == kLine || c.kind == kBits || c.kind == kWide))
            return nullptr;
        if (c.kind == kBits && (c.rank < 2 || c.rank > 11)) return nullptr;
        P.chains.push_back(c);
    }
    for (int64_t j = 0; j < n_rec; ++j)
        if (rec_off[j] < 0 || rec_off[j] >= pack_len) return nullptr;
    bool ok;
    if (int32_pack) {
        const auto* pk = static_cast<const int32_t*>(pack);
        ok = q == 2 ? fill_q2(P, pk, pack_len, rec_off, n_rec, all_general) : fill_q(P, pk, rec_off, n_rec);
    } else {
        const auto* pk = static_cast<const int64_t*>(pack);
        ok = q == 2 ? fill_q2(P, pk, pack_len, rec_off, n_rec, all_general) : fill_q(P, pk, rec_off, n_rec);
    }
    if (!ok) return nullptr;
    return plan;
}

nb::object chain_walk_plan(int64_t q, int64_t nd, int64_t no, CI64 ch_first, CI64 ch_n, CI64 ch_kind, CI64 ch_rank,
                           CF64 ch_p, CF64 ch_lk, CI64 ch_binned, CI64 rec_off, CI64 rec_thr, AnyPack pack,
                           CI64_2 tab_info, CU64 tab_keep, CI64 tab_alias, CU64 tab_coef, uint64_t nprime,
                           bool general) {
    const size_t n_chains = ch_first.shape(0);
    const int64_t n_rec = static_cast<int64_t>(rec_off.shape(0));
    if (ch_n.shape(0) != n_chains || ch_kind.shape(0) != n_chains || ch_rank.shape(0) != n_chains
        || ch_p.shape(0) != n_chains || ch_lk.shape(0) != n_chains || ch_binned.shape(0) != n_chains
        || rec_thr.shape(0) != static_cast<size_t>(n_rec) || (tab_info.shape(0) && tab_info.shape(1) != 5))
        return nb::none();
    const auto dt = pack.dtype();
    const bool int32 = dt == nb::dtype<int32_t>();
    if (!int32 && !(dt == nb::dtype<int64_t>())) return nb::none();
    auto plan = make_plan(q, nd, no, n_chains, ch_first.data(), ch_n.data(), ch_kind.data(), ch_rank.data(), ch_p.data(),
                          ch_lk.data(), ch_binned.data(), n_rec, rec_off.data(), rec_thr.data(), pack.data(), int32,
                          static_cast<int64_t>(pack.shape(0)), tab_info.data(), tab_info.shape(0), tab_keep.data(),
                          tab_keep.shape(0), tab_alias.data(), tab_alias.shape(0), tab_coef.data(), tab_coef.shape(0),
                          nprime, general);
    if (!plan) return nb::none();
    plan->general = general;
    return nb::cast(plan.release(), nb::rv_policy::take_ownership);
}

WalkFn walk_of(const std::string& isa) {
#if SDIM_CHAIN_X86
    if (isa == "avx512" && sdim_native::isa_supported(sdim_native::Isa::avx512)) return walk_avx512;
    if ((isa == "avx2" || isa == "avx512") && sdim_native::isa_supported(sdim_native::Isa::avx2)) return walk_avx2;
#else
    (void)isa;
#endif
    return walk_scalar;
}

bool int_dtype(const nb::dlpack::dtype& dt) {
    return (dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int)
            || dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt))
           && dt.lanes == 1 && (dt.bits == 8 || dt.bits == 16 || dt.bits == 32 || dt.bits == 64);
}

bool c_contiguous(const AnyRows& a) {
    return a.shape(1) == 0 || a.shape(0) <= 1 || (a.stride(1) == 1 && a.stride(0) == static_cast<int64_t>(a.shape(1)));
}

// Blocks c_lo .. c_hi - 1 of the plan's model into rows 256 c onwards of det and obs (those that
// exist), from the states states[c]: bit-packed uint8 rows at q = 2 with `packed`, one value per
// entry otherwise. False, with nothing written, for outputs it does not take (not C-contiguous,
// not of an integer dtype, or rows that do not fit the model).
// chain_walk with the states of the blocks at `st`, c_hi of them at least.
bool chain_walk_raw(const ChainWalkPlan& plan, int64_t b0, int64_t c_lo, int64_t c_hi, const uint64_t* st,
                    AnyRows& det, AnyRows& obs, bool packed, const std::string& isa, bool warm) {
    const Plan& P = plan.p;
    if (!g_tables_set.load(std::memory_order_acquire)) return false;
    if (c_lo < 0 || c_hi < c_lo || b0 < 0 || b0 > (int64_t{1} << 52)) return false;
    if (det.shape(0) != obs.shape(0) || !c_contiguous(det) || !c_contiguous(obs)) return false;
    if (!(det.dtype() == obs.dtype()) || !int_dtype(det.dtype())) return false;
    if (packed) {
        if (P.q != 2 || det.dtype().bits != 8 || det.shape(1) != static_cast<size_t>((P.nd + 7) >> 3)
            || obs.shape(1) != static_cast<size_t>((P.no + 7) >> 3))
            return false;
    } else if (det.shape(1) != static_cast<size_t>(P.nd) || obs.shape(1) != static_cast<size_t>(P.no)) {
        return false;
    }
    const int64_t rows = static_cast<int64_t>(det.shape(0));
    Out o;
    o.b0 = b0;
    o.warm = warm;
    o.det = static_cast<uint8_t*>(det.data());
    o.obs = static_cast<uint8_t*>(obs.data());
    o.dt = det.dtype();
    o.itemsize = det.dtype().bits / 8;
    o.packed = packed;
    const WalkFn walk = walk_of(isa);
    {
        nb::gil_scoped_release release;
        walk(P, c_lo, c_hi, st, rows, o);
    }
    return true;
}

bool chain_walk(const ChainWalkPlan& plan, int64_t b0, int64_t c_lo, int64_t c_hi, CU64_2 states, AnyRows det,
                AnyRows obs, bool packed, const std::string& isa, bool warm) {
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<size_t>(c_hi) > states.shape(0)) return false;
    return chain_walk_raw(plan, b0, c_lo, c_hi, states.data(), det, obs, packed, isa, warm);
}

using FiredFn = void (*)(const Plan&, int64_t, int64_t, const uint64_t*, int64_t, const Out&, const FiredIn&,
                         FiredOut&);

FiredFn fired_of(const std::string& isa) {
#if SDIM_CHAIN_X86
    if (isa == "avx512" && sdim_native::isa_supported(sdim_native::Isa::avx512)) return fired_avx512;
    if ((isa == "avx2" || isa == "avx512") && sdim_native::isa_supported(sdim_native::Isa::avx2)) return fired_avx2;
#else
    (void)isa;
#endif
    return fired_scalar;
}

// The walk of blocks c_lo .. c_hi - 1 into dense rows det and obs that also lists every firing
// (sdim.dem_chain._walk_fired), with the plan of chain_walk_plan(..., general=True) at q = 2:
// (counts, mechanism_index, coefficient_offsets, coefficients) of the rows from block c_lo on,
// each shot's mechanisms in increasing order, or None for arguments it does not take.
nb::object chain_walk_fired(const ChainWalkPlan& plan, int64_t b0, int64_t c_lo, int64_t c_hi, CU64_2 states,
                            AnyRows det, AnyRows obs, CI64 rec_mech, CF64 ch_z, CF64 ch_lz, CI64 rec_zthr,
                            const std::string& isa) {
    const Plan& P = plan.p;
    if (!g_tables_set.load(std::memory_order_acquire) || (P.q == 2 && !plan.general)) return nb::none();
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<size_t>(c_hi) > states.shape(0)) return nb::none();
    if (b0 < 0 || b0 > (int64_t{1} << 52)) return nb::none();
    if (det.shape(0) != obs.shape(0) || !c_contiguous(det) || !c_contiguous(obs)) return nb::none();
    if (!(det.dtype() == obs.dtype()) || !int_dtype(det.dtype())) return nb::none();
    if (det.shape(1) != static_cast<size_t>(P.nd) || obs.shape(1) != static_cast<size_t>(P.no)) return nb::none();
    const size_t n_rec = P.q == 2 ? P.gen_ptr.size() - 1 : P.rec_gen.size() - 1;
    if (P.q == 2 && P.gen_ptr.empty()) return nb::none();
    if (rec_mech.shape(0) != n_rec || rec_zthr.shape(0) != n_rec || ch_z.shape(0) != P.chains.size()
        || ch_lz.shape(0) != P.chains.size())
        return nb::none();
    // The lists sort a shot's firings by mechanism << 32.
    for (size_t j = 0; j < n_rec; ++j)
        if (rec_mech.data()[j] < 0 || rec_mech.data()[j] >= (int64_t{1} << 31)) return nb::none();
    const int64_t rows = static_cast<int64_t>(det.shape(0));
    Out o;
    o.b0 = b0;
    o.det = static_cast<uint8_t*>(det.data());
    o.obs = static_cast<uint8_t*>(obs.data());
    o.dt = det.dtype();
    o.itemsize = det.dtype().bits / 8;
    FiredIn in;
    in.rec_mech = rec_mech.data();
    in.ch_z = ch_z.data();
    in.ch_lz = ch_lz.data();
    in.rec_zthr = rec_zthr.data();
    FiredOut out;
    const FiredFn walk = fired_of(isa);
    const uint64_t* st = states.data();
    {
        nb::gil_scoped_release release;
        walk(P, c_lo, c_hi, st, rows, o, in, out);
    }
    using sdim_native::numpy_array;
    const size_t n_counts = out.counts.size(), n_mech = out.mech.size(), n_coef = out.coef.size();
    return nb::make_tuple(numpy_array<int64_t>(std::move(out.counts), n_counts),
                          numpy_array<int64_t>(std::move(out.mech), n_mech),
                          numpy_array<int64_t>(std::move(out.coef_off), n_mech + 1),
                          numpy_array<int64_t>(std::move(out.coef), n_coef));
}

void chain_walk_tables(CF64 ln_c, CF64 ln_c_lo, CF64 inv_c, CF64 inv_k_hi, CF64 inv_k_lo, double ln2, double ln2_lo) {
    if (ln_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_c.shape(0) != 256 || inv_k_hi.shape(0) != 12
        || inv_k_lo.shape(0) != 12)
        throw nb::value_error("chain_walk_tables: tables of the wrong size");
    if (g_tables_set.load(std::memory_order_acquire)) return;
    std::memcpy(g_tables.ln_c, ln_c.data(), sizeof(g_tables.ln_c));
    std::memcpy(g_tables.ln_c_lo, ln_c_lo.data(), sizeof(g_tables.ln_c_lo));
    std::memcpy(g_tables.inv_c, inv_c.data(), sizeof(g_tables.inv_c));
    std::memcpy(g_tables.inv_k_hi, inv_k_hi.data(), sizeof(g_tables.inv_k_hi));
    std::memcpy(g_tables.inv_k_lo, inv_k_lo.data(), sizeof(g_tables.inv_k_lo));
    g_tables.ln2 = ln2;
    g_tables.ln2_lo = ln2_lo;
    g_tables_set.store(true, std::memory_order_release);
}

}  // namespace

// 1 - q**-r rounded correctly (sdim.dem_chain.keep_factor): (N - 1) / N for N = q**r <= 2**53, an
// IEEE division of exact numbers; above, 1 - 2**-53 for N < 2**54 and 1 for N >= 2**54 (2**54 is a
// tie, which rounds to the even 1).
double keep_factor(int64_t q, int64_t r) {
    const uint64_t two53 = uint64_t{1} << 53;
    uint64_t n = 1;
    for (int64_t k = 0; k < r; ++k) {
        if (n > (uint64_t{1} << 54) / static_cast<uint64_t>(q)) return 1.0;
        n *= static_cast<uint64_t>(q);
    }
    if (n <= two53) return static_cast<double>(n - 1) / static_cast<double>(n);
    return n < (uint64_t{1} << 54) ? 1.0 - 0x1p-53 : 1.0;
}

// floor(p * 2**53 / pmax) for 0 < p < pmax, both finite doubles: from their integer mantissas and
// exponents, by long division (sdim.dem_chain.threshold).
int64_t threshold_of(double p, double pmax) {
    if (!(pmax > 0.0) || p >= pmax) return static_cast<int64_t>(kFull);
    if (!(p > 0.0)) return 0;
    auto split = [](double x, uint64_t& m, int& e) {
        const uint64_t bits = std::bit_cast<uint64_t>(x);
        const int ex = static_cast<int>((bits >> 52) & 2047);
        m = bits & ((uint64_t{1} << 52) - 1);
        if (ex) {
            m |= uint64_t{1} << 52;
            e = ex - 1075;
        } else {
            e = -1074;
        }
    };
    uint64_t mp, mm;
    int ep, em;
    split(p, mp, ep);
    split(pmax, mm, em);
    // p / pmax = mp / mm * 2**(ep - em), so T = floor(mp * 2**(53 + ep - em) / mm).
    int shift = 53 + ep - em;
    if (shift < 0) {
        if (shift <= -64) return 0;
        // mp * 2**shift < 1 * mm only partly: divide mp by 2**-shift, keeping the fraction.
        // floor(mp / (mm * 2**-shift)): mm * 2**-shift may overflow; mp < 2**53 so the quotient is 0
        // once mm * 2**-shift > mp.
        const int down = -shift;
        if (down >= 11 || (mm << down) > mp) return 0;
        return static_cast<int64_t>(mp / (mm << down));
    }
    // Long division of mp * 2**shift by mm, one bit at a time (the quotient is below 2**54).
    uint64_t rem = 0, quo = 0;
    // Bring in the bits of mp from the top, then shift zeros.
    for (int b = 63; b >= 0; --b) {
        rem = (rem << 1) | ((mp >> b) & 1);
        quo <<= 1;
        if (rem >= mm) {
            rem -= mm;
            quo |= 1;
        }
    }
    for (int k = 0; k < shift; ++k) {
        rem <<= 1;
        quo <<= 1;
        if (rem >= mm) {
            rem -= mm;
            quo |= 1;
        }
    }
    return static_cast<int64_t>(quo);
}

bool build_chains(int64_t q, const int64_t* info, size_t n_live, const int64_t* always_off, size_t n_always,
                  const int64_t* order, const void* pack, bool int32_pack, size_t pack_len,
                  const std::function<double(double)>& log_keep, ChainArrays& out, bool full) {
    const size_t n = n_live + n_always;
    auto offset = [&](size_t i) { return i < n_live ? info[2 * i] : always_off[i - n_live]; };
    // The groups of one (rank, p), which fix the kind: each record's group, found by a hash of the
    // key, looked up only where the key changes from the record before.
    struct Group {
        int64_t kind, rank, pbits, count, chain;
        double prime;
        bool exact;
    };
    std::vector<Group> groups;
    groups.reserve(std::min<size_t>(n, 8));
    std::vector<int32_t> group_of(n);
    // An open-addressing table of the groups by key (size a power of 2, kept at most half full).
    std::vector<int32_t> table(64, -1);
    std::vector<std::pair<int64_t, double>> factors;  // (rank, keep factor)
    int64_t last_rank = -1, last_pbits = 0;
    int32_t last = -1;
    for (size_t i = 0; i < n; ++i) {
        const int64_t o = offset(i);
        if (o < 0 || static_cast<size_t>(o) >= pack_len) return false;
        const int64_t head = int32_pack ? static_cast<const int32_t*>(pack)[o] : static_cast<const int64_t*>(pack)[o];
        if (head < 1) return false;  // tables (and empty blocks) are not taken
        const double pe = i < n_live ? std::bit_cast<double>(info[2 * i + 1]) : 1.0;
        const int64_t pbits = std::bit_cast<int64_t>(pe);
        if (head != last_rank || pbits != last_pbits) {
            const uint64_t hash = (static_cast<uint64_t>(pbits) ^ (static_cast<uint64_t>(head) << 52)) * 0x9E3779B97F4A7C15ULL;
            size_t mask = table.size() - 1, slot = static_cast<size_t>(hash >> 40) & mask;
            int32_t g = -1;
            while (table[slot] >= 0) {
                const Group& G = groups[static_cast<size_t>(table[slot])];
                if (G.rank == head && G.pbits == pbits) {
                    g = table[slot];
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (g < 0) {
                double f = -1.0;
                for (auto& rf : factors)
                    if (rf.first == head) f = rf.second;
                if (f < 0.0) {
                    f = keep_factor(q, head);
                    factors.emplace_back(head, f);
                }
                g = static_cast<int32_t>(groups.size());
                const int64_t kind = q == 2 ? (head == 1 ? kLine : head <= 11 ? kBits : kWide) : (head == 1 ? kOne : kMany);
                groups.push_back(Group{kind, head, pbits, 0, 0, pe * f, true});
                table[slot] = g;
                if (2 * groups.size() > table.size()) {
                    std::vector<int32_t> grown(2 * table.size(), -1);
                    mask = grown.size() - 1;
                    for (size_t x = 0; x < groups.size(); ++x) {
                        const uint64_t h = (static_cast<uint64_t>(groups[x].pbits)
                                            ^ (static_cast<uint64_t>(groups[x].rank) << 52)) * 0x9E3779B97F4A7C15ULL;
                        size_t at = static_cast<size_t>(h >> 40) & mask;
                        while (grown[at] >= 0) at = (at + 1) & mask;
                        grown[at] = static_cast<int32_t>(x);
                    }
                    table.swap(grown);
                }
            }
            last = g;
            last_rank = head;
            last_pbits = pbits;
        }
        group_of[i] = last;
        ++groups[static_cast<size_t>(last)].count;
    }
    auto chain_log = [&](double p) {
        return p > 0.0 && p < 1.0 ? log_keep(p)
                                  : (p >= 1.0 ? -std::numeric_limits<double>::infinity() : 0.0);
    };
    if (groups.size() <= 32) {
        // All exact: one chain per group. The stable probability-bin sort preserves
        // mechanism order within each group, including the always-on tail.
        size_t indices[32];
        const size_t nc = groups.size();
        for (size_t i = 0; i < nc; ++i) indices[i] = i;
        std::sort(indices, indices + nc, [&](size_t a, size_t b) {
            const Group& x = groups[a];
            const Group& y = groups[b];
            if (x.kind != y.kind) return x.kind < y.kind;
            if (x.rank != y.rank) return x.rank < y.rank;
            return x.pbits < y.pbits;
        });
        out = ChainArrays();
        out.ch_first.resize(nc);
        out.ch_n.resize(nc);
        out.ch_kind.resize(nc);
        out.ch_rank.resize(nc);
        out.ch_binned.resize(nc);
        out.ch_p.resize(nc);
        out.ch_lk.resize(nc);
        int64_t first = 0;
        for (size_t c = 0; c < nc; ++c) {
            Group& g = groups[indices[c]];
            out.ch_first[c] = first;
            g.chain = first;
            first += g.count;
            out.ch_n[c] = g.count;
            out.ch_kind[c] = g.kind;
            out.ch_rank[c] = g.rank;
            out.ch_p[c] = g.prime;
            out.ch_lk[c] = chain_log(g.prime);
        }
        out.rec_off.resize(n);
        if (full) {
            out.rec_mech.resize(n);
            out.rec_thr.assign(n, static_cast<int64_t>(kFull));
        }
        for (size_t i = 0; i < n; ++i) {
            const auto at = static_cast<size_t>(groups[static_cast<size_t>(group_of[i])].chain++);
            out.rec_off[at] = offset(i);
            if (full) out.rec_mech[at] = order[i];
        }
        return true;
    }
    for (Group& g : groups) g.exact = static_cast<double>(g.count) * g.prime >= 1.0 / 64.0;
    // The chains: one per exact group, and one per (kind, rank, p' >> 49) of the binned groups, in
    // the order (exact first, kind, rank, key).
    struct ChainKey {
        int64_t flag, kind, rank, key;
        bool operator<(const ChainKey& o) const {
            if (flag != o.flag) return flag < o.flag;
            if (kind != o.kind) return kind < o.kind;
            if (rank != o.rank) return rank < o.rank;
            return key < o.key;
        }
        bool operator==(const ChainKey& o) const = default;
    };
    std::vector<ChainKey> keys(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
        const Group& G = groups[g];
        keys[g] = ChainKey{G.exact ? 0 : 1, G.kind, G.rank,
                           G.exact ? G.pbits : (std::bit_cast<int64_t>(G.prime) >> 49)};
    }
    std::vector<ChainKey> chain_keys(keys);
    std::sort(chain_keys.begin(), chain_keys.end());
    chain_keys.erase(std::unique(chain_keys.begin(), chain_keys.end()), chain_keys.end());
    const size_t n_chains = chain_keys.size();
    std::vector<int64_t> ch_count(n_chains, 0);
    std::vector<double> ch_pmax(n_chains, 0.0);
    std::vector<bool> ch_seen(n_chains, false);
    for (size_t g = 0; g < groups.size(); ++g) {
        Group& G = groups[g];
        G.chain = std::lower_bound(chain_keys.begin(), chain_keys.end(), keys[g]) - chain_keys.begin();
        const auto c = static_cast<size_t>(G.chain);
        ch_count[c] += G.count;
        ch_pmax[c] = ch_seen[c] ? std::max(ch_pmax[c], G.prime) : G.prime;
        ch_seen[c] = true;
    }
    out = ChainArrays();
    out.ch_first.resize(n_chains);
    int64_t first = 0;
    for (size_t c = 0; c < n_chains; ++c) {
        out.ch_first[c] = first;
        first += ch_count[c];
    }
    out.ch_n = ch_count;
    out.ch_kind.resize(n_chains);
    out.ch_rank.resize(n_chains);
    out.ch_binned.resize(n_chains);
    out.ch_p = ch_pmax;
    out.ch_lk.resize(n_chains);
    for (size_t c = 0; c < n_chains; ++c) {
        const double pmax = ch_pmax[c];
        out.ch_kind[c] = chain_keys[c].kind;
        out.ch_rank[c] = chain_keys[c].rank;
        out.ch_binned[c] = chain_keys[c].flag;
        out.ch_lk[c] = chain_log(pmax);
    }
    // The records of each chain by mechanism: the records taken in mechanism order, each put at
    // the next place of its chain.
    bool any_binned = false;
    for (const Group& g : groups) any_binned |= !g.exact;
    std::vector<int64_t> thr(groups.size(), static_cast<int64_t>(kFull));
    for (size_t g = 0; g < groups.size(); ++g)
        if (!groups[g].exact) thr[g] = threshold_of(groups[g].prime, ch_pmax[static_cast<size_t>(groups[g].chain)]);
    out.rec_off.resize(n);
    if (full) out.rec_mech.resize(n);
    if (full || any_binned) out.rec_thr.resize(n);
    std::vector<int64_t> place(out.ch_first);
    auto put = [&](size_t i) {
        const auto g = static_cast<size_t>(group_of[i]);
        const auto at = static_cast<size_t>(place[static_cast<size_t>(groups[g].chain)]++);
        out.rec_off[at] = offset(i);
        if (full) out.rec_mech[at] = order[i];
        if (full || any_binned) out.rec_thr[at] = thr[g];
    };
    bool sorted = true;
    for (size_t i = 1; i < n && sorted; ++i) sorted = order[i - 1] < order[i];
    if (sorted) {
        for (size_t i = 0; i < n; ++i) put(i);
        return true;
    }
    int64_t lo = order[0], hi = order[0];
    for (size_t i = 1; i < n; ++i) {
        lo = std::min(lo, order[i]);
        hi = std::max(hi, order[i]);
    }
    if (hi - lo + 1 <= static_cast<int64_t>(4 * n + 64) && n < (size_t{1} << 31)) {
        std::vector<int32_t> at(static_cast<size_t>(hi - lo + 1), -1);
        bool distinct = true;
        for (size_t i = 0; i < n && distinct; ++i) {
            int32_t& slot = at[static_cast<size_t>(order[i] - lo)];
            distinct = slot < 0;
            slot = static_cast<int32_t>(i);
        }
        if (distinct) {
            for (const int32_t i : at)
                if (i >= 0) put(static_cast<size_t>(i));
            return true;
        }
        std::copy(out.ch_first.begin(), out.ch_first.end(), place.begin());
    }
    std::vector<int64_t> by_mech(n);
    for (size_t i = 0; i < n; ++i) by_mech[i] = static_cast<int64_t>(i);
    std::stable_sort(by_mech.begin(), by_mech.end(), [&](int64_t a, int64_t b) { return order[a] < order[b]; });
    for (const int64_t i : by_mech) put(static_cast<size_t>(i));
    return true;
}

static void fill_states(int64_t b0, int64_t n, uint64_t start, uint64_t gamma, uint64_t* states) {
    // The states of blocks b0 .. b0 + n - 1 of the stream (start, gamma): words 4 b + j, j < 4, of
    // SplitMix64 (sdim.dem._block_states).
    for (int64_t c = 0; c < n; ++c) {
        const uint64_t base = start + (4 * static_cast<uint64_t>(b0 + c) + 1) * gamma;
        for (int k = 0; k < 4; ++k) states[4 * c + k] = mix(base + static_cast<uint64_t>(k) * gamma);
    }
}

bool walk_first_u8(nb::handle plan, uint64_t start, uint64_t gamma, int64_t nd, int64_t no,
                   void* det, void* obs, const std::string& isa) {
    if (!g_tables_set.load(std::memory_order_acquire) || !nb::isinstance<ChainWalkPlan>(plan)) return false;
    const Plan& P = nb::cast<const ChainWalkPlan&>(plan).p;
    if (P.q != 2 || P.nd != nd || P.no != no) return false;
    Out out;
    out.det = static_cast<uint8_t*>(det);
    out.obs = static_cast<uint8_t*>(obs);
    out.dt = nb::dtype<uint8_t>();
    uint64_t state[4];
    fill_states(0, 1, start, gamma, state);
    const WalkFn walk = walk_of(isa);
    nb::gil_scoped_release release;
    walk(P, 0, 1, state, 1, out);
    return true;
}

bool walk_blocks(nb::handle plan, int64_t b0, int64_t n, uint64_t start, uint64_t gamma, nb::handle det,
                 nb::handle obs, bool packed, const std::string& isa) {
    if (b0 < 0 || n < 1 || n > 64 || b0 > (int64_t{1} << 52) || !nb::isinstance<ChainWalkPlan>(plan)) return false;
    AnyRows d, o;
    if (!nb::try_cast<AnyRows>(det, d) || !nb::try_cast<AnyRows>(obs, o)) return false;
    uint64_t states[4 * 64];
    fill_states(b0, n, start, gamma, states);
    return chain_walk_raw(nb::cast<const ChainWalkPlan&>(plan), b0, 0, n, states, d, o, packed, isa, false);
}

int64_t first_block_shots(int64_t b) { return int64_t{1} << block_shift(b); }

nb::object walk_plan_of(int64_t q, int64_t nd, int64_t no, const ChainArrays& a, const void* pack, bool int32_pack,
                        size_t pack_len, uint64_t nprime) {
    static const int64_t no_i64[1] = {0};
    static const uint64_t no_u64[1] = {0};
    auto plan = make_plan(q, nd, no, a.ch_first.size(), a.ch_first.data(), a.ch_n.data(), a.ch_kind.data(),
                          a.ch_rank.data(), a.ch_p.data(), a.ch_lk.data(), a.ch_binned.data(),
                          static_cast<int64_t>(a.rec_off.size()), a.rec_off.data(), a.rec_thr.data(), pack, int32_pack,
                          static_cast<int64_t>(pack_len), no_i64, 0, no_u64, 0, no_i64, 0, no_u64, 0, nprime);
    if (!plan) return nb::none();
    return nb::cast(plan.release(), nb::rv_policy::take_ownership);
}

}  // namespace sdim_chain

void register_dem_chain(nb::module_& m) {
    using namespace sdim_chain;
    nb::class_<ChainWalkPlan>(m, "ChainWalkPlan", "A model packed for the chain walk of the DEM sampler.");
    m.def("chain_walk_tables", &chain_walk_tables, "ln_c"_a, "ln_c_lo"_a, "inv_c"_a, "inv_k_hi"_a, "inv_k_lo"_a,
          "ln2"_a, "ln2_lo"_a);
    m.def("chain_walk_plan", &chain_walk_plan, "q"_a, "nd"_a, "no"_a, "ch_first"_a.noconvert(), "ch_n"_a.noconvert(),
          "ch_kind"_a.noconvert(), "ch_rank"_a.noconvert(), "ch_p"_a.noconvert(), "ch_lk"_a.noconvert(),
          "ch_binned"_a.noconvert(), "rec_off"_a.noconvert(), "rec_thr"_a.noconvert(), "pack"_a.noconvert(),
          "tab_info"_a.noconvert(), "tab_keep"_a.noconvert(), "tab_alias"_a.noconvert(), "tab_coef"_a.noconvert(),
          "nprime"_a, "general"_a = false);
    m.def("chain_walk", &chain_walk, "plan"_a, "b0"_a, "c_lo"_a, "c_hi"_a, "states"_a.noconvert(), "det"_a.noconvert(),
          "obs"_a.noconvert(), "packed"_a, "isa"_a, "warm"_a = false);
    m.def("chain_walk_fired", &chain_walk_fired, "plan"_a, "b0"_a, "c_lo"_a, "c_hi"_a, "states"_a.noconvert(),
          "det"_a.noconvert(), "obs"_a.noconvert(), "rec_mech"_a.noconvert(), "ch_z"_a.noconvert(),
          "ch_lz"_a.noconvert(), "rec_zthr"_a.noconvert(), "isa"_a);
}
