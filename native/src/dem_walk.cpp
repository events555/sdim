// The sampling walk of sdim.dem's DEM sampler (`_sample_chunks` and `_sample_chunks_bits`) in C++.
//
// The walk reads the random numbers of the numba kernels in the same order and does the same
// IEEE binary64 operations in the same order (this file is compiled with -ffp-contract=off, so no
// multiply-add is fused), so it gives the same rows, byte for byte, as the numba kernels on every
// platform and with every instruction set. No step calls the C library's math functions: the
// geometric skips use the logarithm of sdim._geometric, whose tables Python hands over once
// (`dem_walk_tables`), and floors are taken through integer conversions.
//
// See `_walk_kernel` in sdim/dem.py for the walk itself and sdim/_geometric.py for the skips.
//
// Each block of 256 shots runs in two passes. The first reads the block's random numbers, in the
// kernel's order, and lists the mechanisms that fire, with the coefficients they drew. The random
// numbers come from a buffer that also holds, for each, the fast logarithm of the geometric skip
// it would give (computed for a whole buffer at once, eight at a time with AVX-512), so that the
// chain from one candidate to the next is short. At d = 2 a candidate is handled without a branch:
// its coefficients are the top bits of the next numbers, read from a bit mask of the buffer. The
// second pass adds the generators of the listed mechanisms to the rows, one shot at a time, with
// the mechanisms' blocks of `pack` fetched ahead, and writes each row out in order: bit-packed
// rows directly, dense rows at d = 2 from a bit row (expanded eight or 64 columns at a time), and
// other dense rows from a scratch row. Sums mod d do not depend on the order of their terms, so
// the rows are those of the kernel.
#include "dem_walk.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_WALK_X86 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_WALK_TARGET(x) __attribute__((target(x)))
#else
#define SDIM_WALK_TARGET(x)
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// The tables of sdim._geometric and sdim.dem_fast, set once by `dem_walk_tables`.
struct GeoTables {
    double ln_c[256];
    double ln_c_lo[256];
    double inv_c[256];
    double inv_k_hi[12];
    double inv_k_lo[12];
    double ln2;
    double ln2_lo;
};

GeoTables g_tables;
std::atomic<bool> g_tables_set{false};

constexpr int kTerms = 12;
constexpr double kSplit = 134217729.0;
constexpr uint64_t kOneN = uint64_t{1} << 54;
constexpr uint64_t kNearOne = (uint64_t{1} << 54) - (uint64_t{1} << 45);
constexpr double kMargin = 0x1p-47;
constexpr uint64_t kLow32 = 0xFFFFFFFFull;

inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

struct Rng {
    uint64_t s0, s1, s2, s3;
    inline uint64_t next() {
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
};

// sdim.dem._open_unit.
inline double open_unit(uint64_t r) { return (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

inline int clz64(uint64_t x) { return x == 0 ? 64 : std::countl_zero(x); }

// sdim._geometric._ln_fast.
inline double ln_fast(const GeoTables& g, uint64_t n) {
    const int lz = clz64(n);
    const uint64_t x = n << lz;
    const int64_t i = static_cast<int64_t>((x >> 55) & 255);
    const uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    const double t = static_cast<double>(static_cast<int64_t>(x - centre)) * g.inv_c[i];
    const double t2 = t * t;
    const double lo = t + t2 * -0.5;
    const double hi = (0.3333333333333333 + t * -0.25) + t2 * 0.2;
    const double p = lo + (t2 * t) * hi;
    return static_cast<double>(int64_t{9} - lz) * g.ln2 + (g.ln_c[i] + p);
}

struct DD {
    double h, l;
};

inline DD fast_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

inline DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

inline DD two_prod(double a, double b) {
    const double p = a * b;
    double c = kSplit * a;
    const double ah = c - (c - a);
    const double al = a - ah;
    c = kSplit * b;
    const double bh = c - (c - b);
    const double bl = b - bh;
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

inline DD mul_dd(double ah, double al, double bh, double bl) {
    DD pe = two_prod(ah, bh);
    double e = pe.l;
    e += ah * bl + al * bh;
    return fast_two_sum(pe.h, e);
}

inline DD add_dd(double ah, double al, double bh, double bl) {
    DD se = two_sum(ah, bh);
    DD tf = two_sum(al, bl);
    double e = se.l + tf.h;
    DD s2 = fast_two_sum(se.h, e);
    e = s2.l + tf.l;
    return fast_two_sum(s2.h, e);
}

inline DD ln1p_dd(const GeoTables& g, double th, double tl) {
    double rh = g.inv_k_hi[kTerms - 1];
    double rl = g.inv_k_lo[kTerms - 1];
    for (int k = kTerms - 1; k > 0; --k) {
        DD m = mul_dd(th, tl, rh, rl);
        DD r = add_dd(g.inv_k_hi[k - 1], g.inv_k_lo[k - 1], -m.h, -m.l);
        rh = r.h;
        rl = r.l;
    }
    return mul_dd(th, tl, rh, rl);
}

inline DD ln_dd(const GeoTables& g, uint64_t n) {
    if (n >= kNearOne) {
        const double v = static_cast<double>(kOneN - n) * (1.0 / 18014398509481984.0);
        return ln1p_dd(g, -v, 0.0);
    }
    const int lz = clz64(n);
    const uint64_t x = n << lz;
    const int64_t i = static_cast<int64_t>((x >> 55) & 255);
    const uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    const double d = static_cast<double>(static_cast<int64_t>(x - centre));
    const double c = static_cast<double>(513 + 2 * i) * 18014398509481984.0;
    const double th = d / c;
    DD pe = two_prod(th, c);
    const double tl = ((d - pe.h) - pe.l) / c;
    DD s = ln1p_dd(g, th, tl);
    const double k = static_cast<double>(int64_t{9} - lz);
    DD kk = two_prod(k, g.ln2);
    kk.l += k * g.ln2_lo;
    kk = add_dd(kk.h, kk.l, g.ln_c[i], g.ln_c_lo[i]);
    return add_dd(kk.h, kk.l, s.h, s.l);
}


// floor(x) without the C library: exact for every binary64 number (|x| >= 2**52 is an integer).
inline double floor_exact(double x) {
    if (!(std::fabs(x) < 4503599627370496.0)) return x;
    const double t = static_cast<double>(static_cast<int64_t>(x));
    return t > x ? t - 1.0 : t;
}

// The n of sdim._geometric._skip_unit for the uniform number open_unit(r).
inline uint64_t unit_n(uint64_t r) { return static_cast<uint64_t>(open_unit(r) * 18014398509481984.0); }

// sdim._geometric._skip_exact.
[[gnu::noinline]] double skip_exact(const GeoTables& g, uint64_t n, double lk) {
    if (n >= kOneN) return 0.0;
    DD hl = ln_dd(g, n);
    return floor_exact((hl.h + hl.l) / lk);
}

// sdim._geometric._skip_unit(open_unit(r), lk, limit), given ln = _ln_fast(n) of that draw and
// inv = 1.0 / lk (the same binary64 numbers the kernel computes).
inline double skip_from_ln(const GeoTables& g, double ln, uint64_t r, double lk, double inv, int64_t limit) {
    const double x = ln * inv;
    const double delta = (x + std::fabs(inv)) * kMargin;
    if (x - delta >= static_cast<double>(limit)) return x;
    const double f = floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) return f;
    return skip_exact(g, unit_n(r), lk);
}

// What skip_from_ln decides from ln alone, before the limit is known: floor(ln * inv) (capped at
// 2**62) when that is the skip at every limit, else -1 (the caller then runs skip_from_ln). When
// x - delta >= limit, skip_from_ln returns x and the walk moves past the bin; floor(x) >= limit then
// too, so the walk moves past the bin all the same.
inline int64_t skip_pre(double ln, double inv) {
    const double x = ln * inv;
    const double delta = (x + std::fabs(inv)) * kMargin;
    const double f = floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) return static_cast<int64_t>(std::min(f, 4611686018427387904.0));
    return -1;
}

void skip_pre_scalar(const double* ln, double inv, int64_t* out, int64_t count) {
    for (int64_t j = 0; j < count; ++j) out[j] = skip_pre(ln[j], inv);
}

// ln_fast(unit_n(r[j])) for j < count.
void ln_batch_scalar(const GeoTables& g, const uint64_t* r, double* out, int64_t count) {
    for (int64_t j = 0; j < count; ++j) out[j] = ln_fast(g, unit_n(r[j]));
}

#if SDIM_WALK_X86
// ln_batch_scalar eight lanes at a time: the same operations on each lane, in the same order.
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd")
void ln_batch_avx512(const GeoTables& g, const uint64_t* r, double* out, int64_t count) {
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d inv53 = _mm512_set1_pd(1.0 / 9007199254740992.0);
    const __m512d two54 = _mm512_set1_pd(18014398509481984.0);
    const __m512i bias = _mm512_set1_epi64(static_cast<int64_t>(0x8000000000000000ull + 0x40000000000000ull));
    const __m512i nine = _mm512_set1_epi64(9);
    const __m512i mask8 = _mm512_set1_epi64(255);
    const __m512d c_half = _mm512_set1_pd(-0.5);
    const __m512d c_third = _mm512_set1_pd(0.3333333333333333);
    const __m512d c_quarter = _mm512_set1_pd(-0.25);
    const __m512d c_fifth = _mm512_set1_pd(0.2);
    const __m512d ln2 = _mm512_set1_pd(g.ln2);
    int64_t j = 0;
    for (; j + 8 <= count; j += 8) {
        const __m512i rv = _mm512_loadu_si512(r + j);
        const __m512d top = _mm512_cvtepu64_pd(_mm512_srli_epi64(rv, 11));
        const __m512d u = _mm512_mul_pd(_mm512_add_pd(top, half), inv53);
        const __m512i n = _mm512_cvttpd_epu64(_mm512_mul_pd(u, two54));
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
        _mm512_storeu_pd(out + j, _mm512_add_pd(_mm512_mul_pd(k, ln2), _mm512_add_pd(ln_c, p)));
    }
    ln_batch_scalar(g, r + j, out + j, count - j);
}

// The top bits of buf[0 .. 64 * words - 1], 64 to a word.
SDIM_WALK_TARGET("avx512f,avx512dq")
void top_bits_avx512(const uint64_t* buf, uint64_t* top, int64_t words) {
    for (int64_t w = 0; w < words; ++w) {
        uint64_t bits = 0;
        for (int v = 0; v < 8; ++v)
            bits |= static_cast<uint64_t>(_mm512_movepi64_mask(_mm512_loadu_si512(buf + 64 * w + 8 * v))) << (8 * v);
        top[w] = bits;
    }
}

// skip_pre_scalar eight lanes at a time (count a multiple of 8).
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd")
void skip_pre_avx512(const double* ln, double inv, int64_t* out, int64_t count) {
    const __m512d vinv = _mm512_set1_pd(inv);
    const __m512d ainv = _mm512_set1_pd(std::fabs(inv));
    const __m512d margin = _mm512_set1_pd(kMargin);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d cap = _mm512_set1_pd(4611686018427387904.0);
    const __m512i none = _mm512_set1_epi64(-1);
    for (int64_t j = 0; j < count; j += 8) {
        const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(ln + j), vinv);
        const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, ainv), margin);
        // floor_exact: the floor of every finite number, x itself at |x| >= 2**52.
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __mmask8 ok = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                            _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, one), x), delta, _CMP_GT_OQ);
        const __m512i v = _mm512_cvttpd_epi64(_mm512_min_pd(f, cap));
        _mm512_storeu_si512(out + j, _mm512_mask_mov_epi64(none, ok, v));
    }
}

// Bits to bytes: byte c of the row is bit c of the words (0 or 1).
SDIM_WALK_TARGET("avx512f,avx512bw")
void expand_u8_avx512(const uint64_t* words, uint8_t* out, int64_t n) {
    const __m512i ones = _mm512_set1_epi8(1);
    int64_t w = 0;
    for (; 64 * (w + 1) <= n; ++w) _mm512_storeu_si512(out + 64 * w, _mm512_maskz_mov_epi8(words[w], ones));
    const int64_t rest = n - 64 * w;
    if (rest > 0) {
        const __mmask64 keep = (~uint64_t{0}) >> (64 - rest);
        _mm512_mask_storeu_epi8(out + 64 * w, keep, _mm512_maskz_mov_epi8(words[w], ones));
    }
}

bool cpu_has_avx512_walk() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                           __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw");
    return ok;
#else
    return false;
#endif
}
#endif

// The eight bytes (0 or 1 each) of the bits of a byte, least significant bit first.
struct ByteLut {
    uint64_t v[256];
    constexpr ByteLut() : v() {
        for (int b = 0; b < 256; ++b) {
            uint64_t x = 0;
            for (int j = 0; j < 8; ++j) x |= static_cast<uint64_t>((b >> j) & 1) << (8 * j);
            v[b] = x;
        }
    }
};
constexpr ByteLut kByteLut{};

void expand_u8_scalar(const uint64_t* words, uint8_t* out, int64_t n) {
    const int64_t full = n / 8;
    for (int64_t j = 0; j < full; ++j) {
        const uint64_t x = kByteLut.v[(words[j >> 3] >> (8 * (j & 7))) & 255];
        std::memcpy(out + 8 * j, &x, 8);
    }
    for (int64_t c = 8 * full; c < n; ++c) out[c] = static_cast<uint8_t>((words[c >> 6] >> (c & 63)) & 1);
}

template <typename T>
void expand_any(const uint64_t* words, T* out, int64_t n) {
    for (int64_t c = 0; c < n; ++c) out[c] = static_cast<T>((words[c >> 6] >> (c & 63)) & 1);
}

// A binned mechanism as the first pass reads it, in 4 bytes so that the records of a code stay in
// the L2 cache: kMetaSlow or its number of generators (at most 32) in the low 6 bits, and the index
// of its probability in Plan::pmv above them. Its block in `pack` is Plan::off[k].
constexpr uint32_t kMetaSlow = 63;
constexpr int kMetaShift = 6;

// What `dem_walk_plan` makes of a sampler's arrays, once per sampler.
struct Plan {
    std::vector<uint32_t> meta;
    // Bins whose mechanisms all take the masked fast path with at most 4 probabilities: a byte a
    // mechanism (its number of generators, and the index of its probability in bin_pm[4 b ..]
    // above bit 6), which stays in the caches where the 4-byte records do not.
    std::vector<int64_t> bin_ptr;
    std::vector<char> bin_small;
    std::vector<double> bin_pm;
    std::vector<uint8_t> meta8;
    // Plan::masked: the targets of each mechanism (by Plan::off index), foff[k] the position of
    // [n, t << 5 | generator, ...] in flip, its n targets with an odd coefficient.
    std::vector<uint32_t> flip;
    std::vector<uint32_t> foff;
    std::vector<uint32_t> off;
    std::vector<double> pmv;
    // d = 2 and no mechanism has more than 32 generators: a fired mechanism's coefficients fit in a
    // 32-bit mask.
    bool masked = false;
    int64_t d = 0;
    int64_t n_mech = 0;
    int64_t pack_size = 0;
    int pack_bits = 0;
};

// The random numbers of one block, a buffer at a time, with ln_fast of each and their top bits.
constexpr int64_t kSkipWindow = 32;

struct Stream {
    static constexpr int64_t kCap = 1024;
    Rng rng{};
    int64_t i = 0;
    int64_t n = 0;
    int64_t fill = 0;  // the size of the next refill: small blocks need few draws
    bool simd = false;
    alignas(64) uint64_t buf[kCap];
    alignas(64) double ln[kCap + kSkipWindow];
    uint64_t top[kCap / 64 + 1];
    // skip_pre of draws i .. sk_hi - 1 for the bin being walked (sk_hi = 0 after a refill).
    alignas(64) int64_t sk[kCap + kSkipWindow];
    int64_t sk_hi = 0;

    inline void fill_skips(int64_t at, double inv) {
#if SDIM_WALK_X86
        if (simd) {
            skip_pre_avx512(ln + at, inv, sk + at, kSkipWindow);
        } else
#endif
        {
            skip_pre_scalar(ln + at, inv, sk + at, kSkipWindow);
        }
        sk_hi = at + kSkipWindow;
    }

    void start(const uint64_t* state) {
        rng = Rng{state[0], state[1], state[2], state[3]};
        i = n = 0;
        fill = 64;
        sk_hi = 0;
    }

    [[gnu::noinline]] void refill(const GeoTables& g) {
        const int64_t m = n - i;
        std::memmove(buf, buf + i, sizeof(uint64_t) * m);
        std::memmove(ln, ln + i, sizeof(double) * m);
        const int64_t f = fill;
        fill = std::min(2 * fill, kCap);
        for (int64_t j = m; j < f; ++j) buf[j] = rng.next();
#if SDIM_WALK_X86
        if (simd) {
            ln_batch_avx512(g, buf + m, ln + m, f - m);
            top_bits_avx512(buf, top, f / 64);
        } else
#endif
        {
            ln_batch_scalar(g, buf + m, ln + m, f - m);
            for (int64_t w = 0; w < f / 64; ++w) {
                uint64_t bits = 0;
                for (int j = 0; j < 64; ++j) bits |= (buf[64 * w + j] >> 63) << j;
                top[w] = bits;
            }
        }
        top[f / 64] = 0;
        sk_hi = 0;
        i = 0;
        n = f;
    }

    inline void ensure(const GeoTables& g, int64_t k) {
        if (i + k > n) refill(g);
    }

    inline uint64_t draw(const GeoTables& g) {
        ensure(g, 1);
        return buf[i++];
    }

    // Bits i .. i + count - 1 of the top bits (count <= 32, i + count <= n).
    inline uint32_t top_bits(int64_t at, int32_t count) const {
        const int64_t w = at >> 6;
        const unsigned sh = static_cast<unsigned>(at & 63);
        const uint64_t v = (top[w] >> sh) | ((top[w + 1] << 1) << (63 - sh));
        return static_cast<uint32_t>(v & ((uint64_t{1} << count) - 1));
    }
};

struct Event {
    uint32_t k;    // the mechanism: its index among the binned ones, or n_mech + its always-on index
    uint32_t val;  // the coefficients as a bit mask (Plan::masked), or their position in `coefs`
};

template <typename P>
struct Model {
    int64_t n_bins;
    const int64_t* bin_ptr;
    const double* bin_pmax;
    const double* bin_log_keep;
    int64_t n_always;
    int64_t n_mech;
    const P* pack;
    int64_t d;
    uint64_t thresh;
    uint64_t nprime;
    const int64_t* tab_info;  // 5 per table
    const uint64_t* tab_keep;
    const int64_t* tab_alias;
    const uint64_t* tab_coef;
    const uint32_t* meta;
    const char* bin_small;
    const double* bin_pm;
    const uint8_t* meta8;
    const uint32_t* flip;
    const uint32_t* foff;
    const uint32_t* off;  // n_mech binned ones, then the always-on ones
    const double* pmv;
};

// Bit-packed rows at d = 2 (stim's bit_packed=True layout), written in place.
struct BitsOut {
    uint8_t* det;
    uint8_t* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    uint8_t* drow = nullptr;
    uint8_t* orow = nullptr;
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        if (t < nd) {
            drow[t >> 3] ^= static_cast<uint8_t>(inc << (t & 7));
        } else {
            t -= nd;
            orow[t >> 3] ^= static_cast<uint8_t>(inc << (t & 7));
        }
    }
    void end() {}
};

// Dense rows at d = 2: a bit row (the detectors, then the observables from a word boundary),
// expanded into the row of the output.
template <typename T>
struct DenseBitsOut {
    T* det;
    T* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    int64_t no;
    bool simd;
    int64_t obs_shift;  // bit of observable o: nd + obs_shift + o
    std::vector<uint64_t> words;
    T* drow = nullptr;
    T* orow = nullptr;
    DenseBitsOut(T* det_, T* obs_, int64_t ds, int64_t os, int64_t nd_, int64_t no_, bool simd_)
        : det(det_), obs(obs_), det_stride(ds), obs_stride(os), nd(nd_), no(no_), simd(simd_) {
        const int64_t det_words = (nd + 63) / 64;
        obs_shift = 64 * det_words - nd;
        words.assign(static_cast<size_t>(det_words + (no + 63) / 64 + 1), 0);
    }
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        const int64_t p = t < nd ? t : t + obs_shift;
        words[p >> 6] ^= inc << (p & 63);
    }
    void end() {
        const uint64_t* w = words.data();
        const uint64_t* wo = w + (nd + 63) / 64;
        if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
            uint8_t* d8 = reinterpret_cast<uint8_t*>(drow);
            uint8_t* o8 = reinterpret_cast<uint8_t*>(orow);
#if SDIM_WALK_X86
            if (simd) {
                expand_u8_avx512(w, d8, nd);
                expand_u8_avx512(wo, o8, no);
            } else
#endif
            {
                expand_u8_scalar(w, d8, nd);
                expand_u8_scalar(wo, o8, no);
            }
        } else {
            expand_any(w, drow, nd);
            expand_any(wo, orow, no);
        }
        std::memset(words.data(), 0, sizeof(uint64_t) * words.size());
    }
};

// Dense rows at d != 2: a scratch row of the detectors and observables, copied into the output.
template <typename T>
struct DenseOut {
    T* det;
    T* obs;
    int64_t det_stride;
    int64_t obs_stride;
    int64_t nd;
    int64_t no;
    int64_t d;
    std::vector<T> row;
    T* drow = nullptr;
    T* orow = nullptr;
    DenseOut(T* det_, T* obs_, int64_t ds, int64_t os, int64_t nd_, int64_t no_, int64_t d_)
        : det(det_), obs(obs_), det_stride(ds), obs_stride(os), nd(nd_), no(no_), d(d_),
          row(static_cast<size_t>(nd_ + no_), T{0}) {}
    void begin(int64_t shot) {
        drow = det + shot * det_stride;
        orow = obs + shot * obs_stride;
    }
    inline void add(int64_t t, uint64_t inc) {
        T* p = row.data() + t;
        const int64_t y = static_cast<int64_t>(*p) + static_cast<int64_t>(inc);
        *p = static_cast<T>(y >= d ? y - d : y);
    }
    void end() {
        std::memcpy(drow, row.data(), sizeof(T) * nd);
        if (no) std::memcpy(orow, row.data() + nd, sizeof(T) * no);
        std::memset(row.data(), 0, sizeof(T) * row.size());
    }
};

constexpr int64_t kPrefetch = 8;

template <typename P, bool Masked>
struct Walker {
    const GeoTables& g;
    const Model<P>& m;
    Stream& st;
    std::vector<Event> ev;
    std::vector<uint32_t> coefs;
    int64_t ne = 0;

    // A mechanism at `off` fires: its draws, in the kernel's order, and its event.
    [[gnu::noinline]] void fire(uint32_t k) {
        const int64_t off = m.off[k];
        int64_t n_gen = static_cast<int64_t>(m.pack[off]);
        int64_t coef = -1;
        if (n_gen < 0) {
            const int64_t* ti = m.tab_info + 5 * (-n_gen - 1);
            int64_t alt = 0;
            const int64_t n_alt = ti[1];
            if (n_alt > 1) {
                uint64_t prod;
                while (true) {
                    prod = (st.draw(g) >> 32) * static_cast<uint64_t>(n_alt);
                    if ((prod & kLow32) >= static_cast<uint64_t>(ti[4])) break;
                }
                alt = static_cast<int64_t>(prod >> 32);
                if (st.draw(g) >= m.tab_keep[ti[0] + alt]) alt = m.tab_alias[ti[0] + alt];
            }
            n_gen = ti[3];
            coef = ti[2] + alt * n_gen;
        }
        auto next_coef = [&]() -> uint64_t {
            if (coef >= 0) return m.tab_coef[coef++];
            uint64_t prod;
            while (true) {
                prod = (st.draw(g) >> 32) * static_cast<uint64_t>(m.d);
                if ((prod & kLow32) >= m.thresh) break;
            }
            return prod >> 32;
        };
        if (ev.size() < static_cast<size_t>(ne + 1)) ev.resize(2 * ev.size() + 64);
        if constexpr (Masked) {
            uint32_t mask = 0;
            for (int64_t gi = 0; gi < n_gen; ++gi) mask |= static_cast<uint32_t>(next_coef() & 1) << gi;
            ev[ne] = {k, mask};
            ne += mask != 0;
        } else {
            const size_t at = coefs.size();
            coefs.push_back(static_cast<uint32_t>(n_gen));
            uint64_t any = 0;
            for (int64_t gi = 0; gi < n_gen; ++gi) {
                const uint64_t a = next_coef();
                any |= a;
                coefs.push_back(static_cast<uint32_t>(a));
            }
            if (any) {
                ev[ne] = {k, static_cast<uint32_t>(at)};
                ++ne;
            } else {
                coefs.resize(at);
            }
        }
    }

    // The first pass over a block of n_shots shots: the events of shot s are ev[ptr[s]] .. ev[ptr[s + 1] - 1].
    void decide(int64_t n_shots, int64_t* nxt, uint64_t* active, const double* inv, const char* pre_bin, int64_t* ptr) {
        const int64_t n_bins = m.n_bins;
        const int64_t n_words = (n_bins + 63) / 64;
        ne = 0;
        coefs.clear();
        for (int64_t b = 0; b < n_bins; ++b) {
            const int64_t n_b = m.bin_ptr[b + 1] - m.bin_ptr[b];
            const int64_t total = n_b * n_shots;
            st.ensure(g, 1);
            const double skip = skip_from_ln(g, st.ln[st.i], st.buf[st.i], m.bin_log_keep[b], inv[b], total);
            ++st.i;
            nxt[b] = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
            if (nxt[b] < total) active[(nxt[b] / n_b) * n_words + (b >> 6)] |= uint64_t{1} << (b & 63);
        }
        const bool skip_empty = n_words == 1 && m.n_always == 0;
        for (int64_t s = 0; s < n_shots; ++s) {
            if (skip_empty) {
                while (s < n_shots && active[s] == 0) ptr[s++] = ne;
                if (s == n_shots) break;
            }
            ptr[s] = ne;
            for (int64_t ia = 0; ia < m.n_always; ++ia) fire(static_cast<uint32_t>(m.n_mech + ia));
            const int64_t row = s * n_words;
            for (int64_t word = 0; word < n_words; ++word) {
                uint64_t bits = active[row + word];
                active[row + word] = 0;
                while (bits != 0) {
                    const int64_t b = word * 64 + std::countr_zero(bits);
                    bits &= bits - 1;
                    const int64_t first = m.bin_ptr[b];
                    const int64_t n_b = m.bin_ptr[b + 1] - first;
                    const int64_t total = n_b * n_shots;
                    const int64_t base = first - s * n_b;  // k = base + pos
                    const int64_t end = (s + 1) * n_b;
                    const double pmax = m.bin_pmax[b];
                    const double lk = m.bin_log_keep[b];
                    const double ib = inv[b];
                    int64_t pos = nxt[b];
                    const bool pre = pre_bin[b];
                    st.sk_hi = 0;
                    // The stream position and the event count live in registers here; the slow
                    // paths (fire, refill) read and write them through st.i and ne.
                    int64_t i = st.i;
                    int64_t nev = ne;
                    if (Masked && m.bin_small[b]) {
                        if (static_cast<int64_t>(ev.size()) < nev + (end - pos)) ev.resize(ev.size() + 2 * (end - pos) + 64);
                        Event* evp = ev.data();
                        const uint8_t* meta8 = m.meta8 + base;
                        const double* pmc = m.bin_pm + 4 * b;
                        while (pos < end) {
                            const uint32_t meta = meta8[pos];
                            const double pm = pmc[meta >> kMetaShift];
                            const uint32_t ngen = meta & kMetaSlow;
                            if (i + 34 > st.n) [[unlikely]] {
                                st.i = i;
                                st.refill(g);
                                i = st.i;
                            }
                            // A branch on the coin, not its value: in most bins every mechanism has
                            // the bin's probability, and the stream position then does not wait for
                            // the coin's arithmetic.
                            bool fires = true;
                            if (pm < pmax) {
                                fires = open_unit(st.buf[i]) * pmax < pm;
                                ++i;
                            }
                            if (fires) {
                                const uint32_t mask = st.top_bits(i, static_cast<int32_t>(ngen));
                                i += ngen;
                                evp[nev] = {static_cast<uint32_t>(base + pos), mask};
                                nev += mask != 0;
                            }
                            const int64_t left = total - 1 - pos;
                            const int64_t at = i++;
                            int64_t skip = -1;
                            if (pre) {
                                if (at >= st.sk_hi) [[unlikely]] st.fill_skips(at, ib);
                                skip = st.sk[at];
                            }
                            if (skip < 0) {
                                const double x = skip_from_ln(g, st.ln[at], st.buf[at], lk, ib, left);
                                skip = x >= static_cast<double>(left) ? left : static_cast<int64_t>(x);
                            }
                            pos = skip >= left ? total : pos + 1 + skip;
                        }
                    }
                    while (pos < end) {
                        const uint32_t k = static_cast<uint32_t>(base + pos);
                        const uint32_t meta = m.meta[k];
                        const double pm = m.pmv[meta >> kMetaShift];
                        const uint32_t ngen = meta & kMetaSlow;
                        if (Masked && ngen != kMetaSlow) {
                            if (static_cast<int64_t>(ev.size()) <= nev) [[unlikely]] ev.resize(2 * ev.size() + 64);
                            if (i + 34 > st.n) [[unlikely]] {
                                st.i = i;
                                st.refill(g);
                                i = st.i;
                            }
                            // The coin of a mechanism less likely than the bin's largest, without a branch.
                            const int64_t coin = pm < pmax;
                            const bool fires = (open_unit(st.buf[i]) * pmax < pm) | (coin == 0);
                            i += coin;
                            const uint32_t mask = st.top_bits(i, static_cast<int32_t>(ngen));
                            i += static_cast<int64_t>(ngen) & -static_cast<int64_t>(fires);
                            ev[nev] = {k, mask};
                            nev += fires & (mask != 0);
                        } else {
                            st.i = i;
                            ne = nev;
                            bool fires = true;
                            if (pm < pmax) fires = open_unit(st.draw(g)) * pmax < pm;
                            if (fires) fire(k);
                            st.ensure(g, 1);
                            i = st.i;
                            nev = ne;
                        }
                        const int64_t left = total - 1 - pos;
                        const int64_t at = i++;
                        int64_t skip = -1;
                        if (pre) {
                            if (at >= st.sk_hi) [[unlikely]] st.fill_skips(at, ib);
                            skip = st.sk[at];
                        }
                        if (skip < 0) {
                            const double x = skip_from_ln(g, st.ln[at], st.buf[at], lk, ib, left);
                            skip = x >= static_cast<double>(left) ? left : static_cast<int64_t>(x);
                        }
                        pos = skip >= left ? total : pos + 1 + skip;
                    }
                    st.i = i;
                    ne = nev;
                    nxt[b] = pos;
                    if (pos < total) {
                        const int64_t shot = pos < end + n_b ? s + 1 : pos / n_b;
                        active[shot * n_words + (b >> 6)] |= uint64_t{1} << (b & 63);
                    }
                }
            }
        }
        ptr[n_shots] = ne;
    }

    // The second pass: the generators of the events of each shot, added to its row.
    template <typename Out>
    void apply(int64_t lo, int64_t n_shots, const int64_t* ptr, Out& out) {
        const P* pack = m.pack;
        const uint64_t d_u = static_cast<uint64_t>(m.d);
        const uint64_t nprime = m.nprime;
        for (int64_t s = 0; s < n_shots; ++s) {
            // The rows come zeroed: a shot without events keeps its row.
            if (ptr[s] == ptr[s + 1]) continue;
            out.begin(lo + s);
            if constexpr (Masked) {
                // Every listed target of the mechanism, each flipped by its generator's bit of the
                // mask: no branch on the coefficients, which are as likely 0 as 1.
                for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                    if (e + 2 * kPrefetch < ne) __builtin_prefetch(m.foff + ev[e + 2 * kPrefetch].k);
                    if (e + kPrefetch < ne) {
                        const uint32_t* ahead = m.flip + m.foff[ev[e + kPrefetch].k];
                        __builtin_prefetch(ahead);
                        __builtin_prefetch(ahead + 16);
                    }
                    const uint32_t* fl = m.flip + m.foff[ev[e].k];
                    const uint32_t mask = ev[e].val;
                    const uint32_t n = fl[0];
                    for (uint32_t j = 1; j <= n; ++j) out.add(static_cast<int64_t>(fl[j] >> 5), (mask >> (fl[j] & 31)) & 1);
                }
                out.end();
                continue;
            }
            for (int64_t e = ptr[s]; e < ptr[s + 1]; ++e) {
                if (e + 2 * kPrefetch < ne) __builtin_prefetch(m.off + ev[e + 2 * kPrefetch].k);
                if (e + kPrefetch < ne) {
                    const P* ahead = pack + m.off[ev[e + kPrefetch].k];
                    __builtin_prefetch(ahead);
                    __builtin_prefetch(ahead + 64 / sizeof(P));
                }
                int64_t kk = static_cast<int64_t>(m.off[ev[e].k]) + 1;
                {
                    const uint32_t* cf = coefs.data() + ev[e].val;
                    const int64_t n_gen = cf[0];
                    for (int64_t gi = 0; gi < n_gen; ++gi) {
                        const int64_t n_ent = static_cast<int64_t>(pack[kk]);
                        ++kk;
                        const uint64_t a = cf[1 + gi];
                        if (a == 0) {
                            kk += 2 * n_ent;
                            continue;
                        }
                        for (int64_t j = 0; j < n_ent; ++j) {
                            const int64_t t = static_cast<int64_t>(pack[kk]);
                            uint64_t inc;
                            if (nprime != 0) {
                                const uint64_t prod = a * static_cast<uint64_t>(pack[kk + 1]);
                                const uint64_t q = ((prod & kLow32) * nprime) & kLow32;
                                const uint64_t x = (prod + q * d_u) >> 32;
                                inc = x >= d_u ? x - d_u : x;
                            } else {
                                inc = static_cast<uint64_t>((static_cast<int64_t>(a) *
                                                             static_cast<int64_t>(pack[kk + 1])) % m.d);
                            }
                            out.add(t, inc);
                            kk += 2;
                        }
                    }
                }
            }
            out.end();
        }
    }
};



template <typename P, bool Masked, typename Out>
void walk(const GeoTables& g, const Model<P>& m, Out& out, int64_t shots, int64_t chunk, const uint64_t* states,
          int64_t c_lo, int64_t c_hi, bool simd) {
    const int64_t n_bins = m.n_bins;
    const int64_t n_words = (n_bins + 63) / 64;
    std::vector<int64_t> nxt(static_cast<size_t>(n_bins));
    std::vector<uint64_t> active(static_cast<size_t>(chunk * n_words), 0);
    std::vector<double> inv(static_cast<size_t>(n_bins));
    std::vector<int64_t> ptr(static_cast<size_t>(chunk + 1));
    // Bins with a few candidates a shot read their skips from windows of skip_pre.
    std::vector<char> pre(static_cast<size_t>(n_bins));
    for (int64_t b = 0; b < n_bins; ++b) {
        inv[b] = 1.0 / m.bin_log_keep[b];
        pre[b] = static_cast<double>(m.bin_ptr[b + 1] - m.bin_ptr[b]) * m.bin_pmax[b] >= 2.0;
    }
    auto st = std::make_unique<Stream>();
    std::memset(st->ln, 0, sizeof st->ln);
    st->simd = simd;
    Walker<P, Masked> w{g, m, *st, {}, {}, 0};
    w.ev.resize(4096);
    for (int64_t c = c_lo; c < c_hi; ++c) {
        st->start(states + 4 * c);
        const int64_t lo = c * chunk;
        const int64_t n_shots = std::min(chunk, shots - lo);
        w.decide(n_shots, nxt.data(), active.data(), inv.data(), pre.data(), ptr.data());
        w.apply(lo, n_shots, ptr.data(), out);
    }
}

using ConstI64_1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstU64_1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF64_1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void set_tables(ConstF64_1 ln_c, ConstF64_1 ln_c_lo, ConstF64_1 inv_c, ConstF64_1 inv_k_hi, ConstF64_1 inv_k_lo,
                double ln2, double ln2_lo) {
    if (ln_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_c.shape(0) != 256 || inv_k_hi.shape(0) != kTerms ||
        inv_k_lo.shape(0) != kTerms)
        throw nb::value_error("dem_walk_tables: wrong table sizes");
    GeoTables t;
    std::memcpy(t.ln_c, ln_c.data(), sizeof t.ln_c);
    std::memcpy(t.ln_c_lo, ln_c_lo.data(), sizeof t.ln_c_lo);
    std::memcpy(t.inv_c, inv_c.data(), sizeof t.inv_c);
    std::memcpy(t.inv_k_hi, inv_k_hi.data(), sizeof t.inv_k_hi);
    std::memcpy(t.inv_k_lo, inv_k_lo.data(), sizeof t.inv_k_lo);
    t.ln2 = ln2;
    t.ln2_lo = ln2_lo;
    if (!g_tables_set.load()) {
        g_tables = t;
        g_tables_set.store(true);
    } else if (std::memcmp(&g_tables, &t, sizeof t) != 0) {
        throw nb::value_error("dem_walk_tables: the tables were already set to other values");
    }
}

template <typename P>
bool fill_plan(Plan& plan, ConstI64_2 info, const P* pack, int64_t pack_size, ConstI64_2 tab_info) {
    const int64_t n = static_cast<int64_t>(info.shape(0));
    const int64_t n_tab = tab_info.shape(0) ? static_cast<int64_t>(tab_info.shape(0)) : 0;
    if (n && info.shape(1) != 2) return false;
    if (n_tab && tab_info.shape(1) != 5) return false;
    plan.meta.resize(static_cast<size_t>(n));
    plan.off.resize(static_cast<size_t>(n));
    plan.pmv.clear();
    std::unordered_map<uint64_t, uint32_t> cls;
    bool masked = plan.d == 2;
    for (int64_t k = 0; k < n; ++k) {
        const int64_t off = info.data()[2 * k];
        if (off < 0 || off >= pack_size) return false;
        const int64_t ng = static_cast<int64_t>(pack[off]);
        int64_t gens = ng;
        if (ng < 0) {
            if (-ng - 1 >= n_tab) return false;
            gens = tab_info.data()[5 * (-ng - 1) + 3];
        }
        masked = masked && gens <= 32;
        uint64_t pm_bits;
        std::memcpy(&pm_bits, &info.data()[2 * k + 1], sizeof pm_bits);
        auto [it, fresh] = cls.try_emplace(pm_bits, static_cast<uint32_t>(plan.pmv.size()));
        if (fresh) {
            if (plan.pmv.size() >= (size_t{1} << (32 - kMetaShift))) return false;
            double pm;
            std::memcpy(&pm, &pm_bits, sizeof pm);
            plan.pmv.push_back(pm);
        }
        const uint32_t code = ng >= 0 && ng < static_cast<int64_t>(kMetaSlow) ? static_cast<uint32_t>(ng) : kMetaSlow;
        plan.meta[k] = (it->second << kMetaShift) | code;
        plan.off[k] = static_cast<uint32_t>(off);
    }
    plan.masked = masked;
    return true;
}

// Plan::flip and Plan::foff from `pack`; false when a target does not fit 27 bits.
template <typename P>
bool fill_flips(Plan& plan, const P* pack, ConstI64_2 tab_info) {
    plan.flip.clear();
    plan.foff.assign(plan.off.size(), 0);
    for (size_t k = 0; k < plan.off.size(); ++k) {
        int64_t kk = plan.off[k];
        int64_t n_gen = static_cast<int64_t>(pack[kk]);
        if (n_gen < 0) n_gen = tab_info.data()[5 * (-n_gen - 1) + 3];
        ++kk;
        const size_t at = plan.flip.size();
        if (at >= (size_t{1} << 32)) return false;
        plan.foff[k] = static_cast<uint32_t>(at);
        plan.flip.push_back(0);
        for (int64_t gi = 0; gi < n_gen; ++gi) {
            const int64_t n_ent = static_cast<int64_t>(pack[kk]);
            for (int64_t j = 0; j < n_ent; ++j) {
                const int64_t t = static_cast<int64_t>(pack[kk + 1 + 2 * j]);
                if (t < 0 || t >= (int64_t{1} << 27)) return false;
                if (static_cast<uint64_t>(pack[kk + 2 + 2 * j]) & 1)
                    plan.flip.push_back(static_cast<uint32_t>((t << 5) | gi));
            }
            kk += 1 + 2 * n_ent;
        }
        plan.flip[at] = static_cast<uint32_t>(plan.flip.size() - at - 1);
    }
    return true;
}

// The plan of a sampler's arrays, or None when the walk does not take them.
nb::object make_plan(ConstI64_2 info, AnyPack pack, ConstI64_2 tab_info, ConstI64_1 always_off, ConstI64_1 bin_ptr,
                     int64_t d) {
    if constexpr (std::endian::native != std::endian::little) return nb::none();
    auto plan = std::make_unique<Plan>();
    plan->d = d;
    plan->n_mech = static_cast<int64_t>(info.shape(0));
    plan->pack_size = static_cast<int64_t>(pack.shape(0));
    if (plan->pack_size >= (int64_t{1} << 32) || d < 1 || d >= (int64_t{1} << 31)) return nb::none();
    bool ok;
    if (pack.dtype() == nb::dtype<int32_t>()) {
        plan->pack_bits = 32;
        ok = fill_plan(*plan, info, static_cast<const int32_t*>(pack.data()), plan->pack_size, tab_info);
    } else if (pack.dtype() == nb::dtype<int64_t>()) {
        plan->pack_bits = 64;
        ok = fill_plan(*plan, info, static_cast<const int64_t*>(pack.data()), plan->pack_size, tab_info);
    } else {
        return nb::none();
    }
    if (!ok) return nb::none();
    // The always-on mechanisms have no record but an offset after the binned ones; their generators
    // must fit the mask all the same.
    const int64_t n_tab = tab_info.shape(0) ? static_cast<int64_t>(tab_info.shape(0)) : 0;
    if (plan->n_mech + static_cast<int64_t>(always_off.shape(0)) >= (int64_t{1} << 32)) return nb::none();
    for (size_t ia = 0; ia < always_off.shape(0); ++ia) {
        const int64_t off = always_off.data()[ia];
        if (off < 0 || off >= plan->pack_size) return nb::none();
        plan->off.push_back(static_cast<uint32_t>(off));
        const int64_t ng = plan->pack_bits == 32 ? static_cast<const int32_t*>(pack.data())[off]
                                                 : static_cast<const int64_t*>(pack.data())[off];
        int64_t gens = ng;
        if (ng < 0) {
            if (-ng - 1 >= n_tab) return nb::none();
            gens = tab_info.data()[5 * (-ng - 1) + 3];
        }
        if (gens > 32) plan->masked = false;
    }
    if (plan->masked) {
        const bool ok_flip = plan->pack_bits == 32
                                 ? fill_flips(*plan, static_cast<const int32_t*>(pack.data()), tab_info)
                                 : fill_flips(*plan, static_cast<const int64_t*>(pack.data()), tab_info);
        if (!ok_flip) plan->masked = false;
    }
    const int64_t n_bins = static_cast<int64_t>(bin_ptr.shape(0)) - 1;
    if (n_bins < 0 || bin_ptr.data()[0] != 0 || bin_ptr.data()[n_bins] != plan->n_mech) return nb::none();
    plan->bin_ptr.assign(bin_ptr.data(), bin_ptr.data() + n_bins + 1);
    plan->bin_small.assign(static_cast<size_t>(n_bins), 0);
    plan->bin_pm.assign(static_cast<size_t>(4 * n_bins), 0.0);
    plan->meta8.assign(static_cast<size_t>(plan->n_mech), 0);
    for (int64_t b = 0; b < n_bins; ++b) {
        const int64_t lo = plan->bin_ptr[b], hi = plan->bin_ptr[b + 1];
        if (hi < lo) return nb::none();
        bool small = plan->masked;
        int n_cls = 0;
        for (int64_t k = lo; k < hi && small; ++k) {
            const uint32_t meta = plan->meta[k];
            if ((meta & kMetaSlow) == kMetaSlow) {
                small = false;
                break;
            }
            const double pm = plan->pmv[meta >> kMetaShift];
            int c = 0;
            while (c < n_cls && std::memcmp(&plan->bin_pm[4 * b + c], &pm, sizeof pm) != 0) ++c;
            if (c == n_cls) {
                if (n_cls == 4) {
                    small = false;
                    break;
                }
                plan->bin_pm[4 * b + n_cls++] = pm;
            }
            plan->meta8[k] = static_cast<uint8_t>((meta & kMetaSlow) | (c << kMetaShift));
        }
        plan->bin_small[b] = small;
    }
    return nb::cast(plan.release(), nb::rv_policy::take_ownership);
}

template <typename T>
bool row_ok(const AnyRows& a, int64_t shots, int64_t width) {
    if (a.dtype() != nb::dtype<T>()) return false;
    if (static_cast<int64_t>(a.shape(0)) != shots || static_cast<int64_t>(a.shape(1)) != width) return false;
    if (width > 1 && a.stride(1) != 1) return false;
    if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T)) return false;
    return true;
}

template <typename P, bool Masked, typename Out>
void run_walk(const Model<P>& m, Out& out, int64_t shots, int64_t chunk, const uint64_t* states, int64_t c_lo,
              int64_t c_hi, bool simd) {
    nb::gil_scoped_release release;
    walk<P, Masked>(g_tables, m, out, shots, chunk, states, c_lo, c_hi, simd);
}

template <typename P, typename T>
bool run_dense(const Model<P>& m, bool masked, AnyRows det, AnyRows obs, int64_t nd, int64_t no, int64_t shots,
               int64_t chunk, const uint64_t* states, int64_t c_lo, int64_t c_hi, bool simd) {
    if (!row_ok<T>(det, shots, nd) || !row_ok<T>(obs, shots, no)) return false;
    T* dp = static_cast<T*>(det.data());
    T* op = static_cast<T*>(obs.data());
    const int64_t ds = static_cast<int64_t>(det.stride(0)), os = static_cast<int64_t>(obs.stride(0));
    if (m.d == 2) {
        DenseBitsOut<T> out(dp, op, ds, os, nd, no, simd);
        if (masked) {
            run_walk<P, true>(m, out, shots, chunk, states, c_lo, c_hi, simd);
        } else {
            run_walk<P, false>(m, out, shots, chunk, states, c_lo, c_hi, simd);
        }
        return true;
    }
    DenseOut<T> out(dp, op, ds, os, nd, no, m.d);
    run_walk<P, false>(m, out, shots, chunk, states, c_lo, c_hi, simd);
    return true;
}

template <typename P>
bool run(const Plan& plan, AnyPack pack_any, int64_t c_lo, int64_t c_hi, AnyRows det, AnyRows obs, int64_t chunk,
         ConstU64_2 states, ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep, ConstI64_1 always_off,
         int64_t d, uint64_t thresh, uint64_t nprime, ConstI64_2 tab_info, ConstU64_1 tab_keep, ConstI64_1 tab_alias,
         ConstU64_1 tab_coef, int64_t bits_nd, bool simd) {
    const int64_t n_bins = static_cast<int64_t>(bin_pmax.shape(0));
    if (static_cast<int64_t>(bin_ptr.shape(0)) != n_bins + 1 || static_cast<int64_t>(bin_log_keep.shape(0)) != n_bins)
        return false;
    if ((n_bins ? bin_ptr.data()[n_bins] : 0) != plan.n_mech) return false;
    if (tab_info.shape(0) && tab_info.shape(1) != 5) return false;
    if (states.shape(1) != 4 || c_lo < 0 || c_hi < c_lo || static_cast<int64_t>(states.shape(0)) < c_hi) return false;
    if (d != plan.d || chunk < 1) return false;
    if (static_cast<int64_t>(plan.bin_ptr.size()) != n_bins + 1 ||
        !std::equal(plan.bin_ptr.begin(), plan.bin_ptr.end(), bin_ptr.data()))
        return false;
    const int64_t n_always = static_cast<int64_t>(always_off.shape(0));
    if (static_cast<int64_t>(plan.off.size()) != plan.n_mech + n_always) return false;
    for (int64_t ia = 0; ia < n_always; ++ia)
        if (always_off.data()[ia] != static_cast<int64_t>(plan.off[plan.n_mech + ia])) return false;
    Model<P> m{n_bins, bin_ptr.data(), bin_pmax.data(), bin_log_keep.data(), n_always, plan.n_mech,
               static_cast<const P*>(pack_any.data()), d, thresh, nprime, tab_info.data(),
               tab_keep.data(), tab_alias.data(), tab_coef.data(), plan.meta.data(), plan.bin_small.data(),
               plan.bin_pm.data(), plan.meta8.data(), plan.flip.data(), plan.foff.data(), plan.off.data(), plan.pmv.data()};
    const int64_t shots = static_cast<int64_t>(obs.shape(0));
    if (c_hi > c_lo && (c_hi - 1) * chunk >= shots) return false;
    const uint64_t* st = states.data();
    if (bits_nd >= 0) {
        if (d != 2) return false;
        const int64_t width = static_cast<int64_t>(det.shape(1));
        if (!row_ok<uint8_t>(det, shots, width) || width != (bits_nd + 7) / 8) return false;
        if (!row_ok<uint8_t>(obs, shots, static_cast<int64_t>(obs.shape(1)))) return false;
        BitsOut out{static_cast<uint8_t*>(det.data()), static_cast<uint8_t*>(obs.data()),
                    static_cast<int64_t>(det.stride(0)), static_cast<int64_t>(obs.stride(0)), bits_nd};
        if (plan.masked) {
            run_walk<P, true>(m, out, shots, chunk, st, c_lo, c_hi, simd);
        } else {
            run_walk<P, false>(m, out, shots, chunk, st, c_lo, c_hi, simd);
        }
        return true;
    }
    const int64_t nd = static_cast<int64_t>(det.shape(1)), no = static_cast<int64_t>(obs.shape(1));
    const bool mk = plan.masked;
    const bool is_uint = det.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
    switch (det.dtype().bits) {
        case 8:
            return is_uint ? run_dense<P, uint8_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd)
                           : run_dense<P, int8_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd);
        case 16:
            return is_uint ? run_dense<P, uint16_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd)
                           : run_dense<P, int16_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd);
        case 32:
            return is_uint ? run_dense<P, uint32_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd)
                           : run_dense<P, int32_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd);
        case 64:
            return is_uint ? run_dense<P, uint64_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd)
                           : run_dense<P, int64_t>(m, mk, det, obs, nd, no, shots, chunk, st, c_lo, c_hi, simd);
        default:
            return false;
    }
}

bool dem_walk(const Plan& plan, int64_t c_lo, int64_t c_hi, AnyRows det, AnyRows obs, int64_t chunk,
              ConstU64_2 states, ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep,
              ConstI64_1 always_off, AnyPack pack, int64_t d, uint64_t thresh, uint64_t nprime, ConstI64_2 tab_info,
              ConstU64_1 tab_keep, ConstI64_1 tab_alias, ConstU64_1 tab_coef, int64_t bits_nd, const std::string& isa) {
    if (!g_tables_set.load()) throw nb::value_error("dem_walk: call dem_walk_tables first");
    if (det.dtype() != obs.dtype()) return false;
    if (static_cast<int64_t>(pack.shape(0)) != plan.pack_size) return false;
    bool simd = false;
#if SDIM_WALK_X86
    simd = isa == "avx512" && cpu_has_avx512_walk();
#endif
    if (pack.dtype() == nb::dtype<int32_t>() && plan.pack_bits == 32)
        return run<int32_t>(plan, pack, c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep,
                            always_off, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, bits_nd, simd);
    if (pack.dtype() == nb::dtype<int64_t>() && plan.pack_bits == 64)
        return run<int64_t>(plan, pack, c_lo, c_hi, det, obs, chunk, states, bin_ptr, bin_pmax, bin_log_keep,
                            always_off, d, thresh, nprime, tab_info, tab_keep, tab_alias, tab_coef, bits_nd, simd);
    return false;
}

}  // namespace

void register_dem_walk(nb::module_& m) {
    nb::class_<Plan>(m, "DemWalkPlan", "What dem_walk reads of a DEM sampler's arrays, made once per sampler.");
    m.def("dem_walk_tables", &set_tables, "ln_c"_a.noconvert(), "ln_c_lo"_a.noconvert(), "inv_c"_a.noconvert(),
          "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a,
          "Hands over the tables of sdim._geometric's logarithms, once per process, before `dem_walk`.");
    m.def("dem_walk_plan", &make_plan, "info"_a.noconvert(), "pack"_a.noconvert(), "tab_info"_a.noconvert(),
          "always_off"_a.noconvert(), "bin_ptr"_a.noconvert(), "d"_a,
          "The DemWalkPlan of a sampler's arrays (see sdim.dem._sampler_arrays), or None when dem_walk does "
          "not take them.");
    m.def("dem_walk", &dem_walk, "plan"_a, "c_lo"_a, "c_hi"_a, "det"_a.noconvert(), "obs"_a.noconvert(), "chunk"_a,
          "states"_a.noconvert(), "bin_ptr"_a.noconvert(), "bin_pmax"_a.noconvert(), "bin_log_keep"_a.noconvert(),
          "always_off"_a.noconvert(), "pack"_a.noconvert(), "d"_a, "thresh"_a, "nprime"_a,
          "tab_info"_a.noconvert(), "tab_keep"_a.noconvert(), "tab_alias"_a.noconvert(), "tab_coef"_a.noconvert(),
          "bits_nd"_a, "isa"_a,
          "sdim.dem._sample_chunks (bits_nd < 0) or _sample_chunks_bits (bits_nd = the number of detectors) "
          "on blocks c_lo .. c_hi - 1 of zero rows: the same rows, byte for byte. Returns False, with nothing "
          "written, when an argument has a shape or dtype the walk does not take (the caller then runs numba).");
}
