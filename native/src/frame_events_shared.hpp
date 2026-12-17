// What frame_events.cpp (q = 2) and frame_events_q.cpp (q > 2) share: the generator, the
// libm-free geometric skips of sdim._geometric and the output view.  Each file has its own copy
// (an unnamed namespace), so each is inlined as that file needs.
#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

#include "cpu.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SDIM_FE_X86 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_FE_TARGET(x) __attribute__((target(x)))
#define SDIM_FE_INLINE inline __attribute__((always_inline))
#define SDIM_FE_PREFETCH(p) __builtin_prefetch(p)
#define SDIM_FE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define SDIM_FE_LIKELY(x) __builtin_expect(!!(x), 1)
#else
#define SDIM_FE_TARGET(x)
#define SDIM_FE_INLINE __forceinline
#define SDIM_FE_PREFETCH(p) ((void)0)
#define SDIM_FE_UNLIKELY(x) (x)
#define SDIM_FE_LIKELY(x) (x)
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sdim_native {
namespace {


// Kinds and modes of sdim.program's noise gates.
constexpr int kN1D = 0, kN1F = 1, kN1P = 2, kPauliTable = 5, kPauliClass = 6;
constexpr int kNever = 0, kAlways = 1, kGeometric = 2, kPerShot = 3;

// --------------------------------------------------------------------------
// The generator and the draws of sdim.frame_events (copies of sdim.program's).

struct Rng {
    uint64_t s0, s1, s2, s3;

    SDIM_FE_INLINE uint64_t next() {
        uint64_t m = s1 * 5;
        uint64_t result = ((m << 7) | (m >> 57)) * 9;
        uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 45) | (s3 >> 19);
        return result;
    }

    // The step of next() without its output: s1 before the step, from which the output is
    // rotl(s1 * 5, 7) * 9.
    SDIM_FE_INLINE uint64_t step() {
        const uint64_t r = s1;
        uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 45) | (s3 >> 19);
        return r;
    }

    SDIM_FE_INLINE double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    // _rng_below for 1 <= n <= 2**32 - 1 (Lemire's method).
    SDIM_FE_INLINE int64_t below(uint64_t n) {
        uint64_t m = (next() >> 32) * n;
        uint64_t low = m & 0xFFFFFFFFull;
        if (low < n) {
            uint64_t threshold = (0x100000000ull - n) % n;
            while (low < threshold) {
                m = (next() >> 32) * n;
                low = m & 0xFFFFFFFFull;
            }
        }
        return static_cast<int64_t>(m >> 32);
    }

    // The state after the steps of the jump polynomial poly = x**n mod P (sdim.frame_events._jump).
    void jump(const uint64_t* poly) {
        uint64_t a0 = s0, a1 = s1, a2 = s2, a3 = s3;
        uint64_t j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int w = 0; w < 4; ++w) {
            uint64_t word = poly[w];
            for (int i = 0; i < 64; ++i) {
                uint64_t mask = 0 - ((word >> i) & 1);
                j0 ^= a0 & mask;
                j1 ^= a1 & mask;
                j2 ^= a2 & mask;
                j3 ^= a3 & mask;
                uint64_t t = a1 << 17;
                a2 ^= a0;
                a3 ^= a1;
                a1 ^= a2;
                a0 ^= a3;
                a2 ^= t;
                a3 = (a3 << 45) | (a3 >> 19);
            }
        }
        s0 = j0;
        s1 = j1;
        s2 = j2;
        s3 = j3;
    }
};

constexpr uint64_t kChainGolden = 0x9E3779B97F4A7C15ull;

SDIM_FE_INLINE uint64_t chain_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

SDIM_FE_INLINE Rng chain_generator(const uint64_t* words, uint64_t i) {
    const uint64_t step = i * kChainGolden;
    Rng r{chain_mix(words[0] + step), chain_mix(words[1] + step), chain_mix(words[2] + step),
          chain_mix(words[3] + step)};
    if (!(r.s0 | r.s1 | r.s2 | r.s3)) r.s0 = 1;
    return r;
}

// --------------------------------------------------------------------------
// The geometric skip of sdim._geometric: the same steps, in the same order.

struct LogTables {
    double ln_c[256];
    double inv_c[256];
    double ln_c_lo[256];
    double inv_k_hi[12];
    double inv_k_lo[12];
    double ln2;
    double ln2_lo;
};

constexpr double kSplit = 134217729.0;
constexpr double kMargin = 1.0 / 140737488355328.0;  // 2**-47
constexpr uint64_t kOneN = uint64_t{1} << 54;
constexpr uint64_t kNearOne = (uint64_t{1} << 54) - (uint64_t{1} << 45);

SDIM_FE_INLINE int clz64(uint64_t x) { return x ? std::countl_zero(x) : 64; }

// floor(x) without the math library (exact: a double of magnitude below 2**52 truncates exactly).
SDIM_FE_INLINE double floor_exact(double x) {
    if (!(x > -4503599627370496.0 && x < 4503599627370496.0) || x == 0.0) {
        return x;  // an integer, an infinity, NaN or a zero
    }
    double t = static_cast<double>(static_cast<int64_t>(x));
    return t > x ? t - 1.0 : t;
}

SDIM_FE_INLINE double ln_fast(const LogTables& T, uint64_t n) {
    int lz = clz64(n);
    uint64_t x = n << lz;
    int64_t i = static_cast<int64_t>((x >> 55) & 255);
    uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    double t = static_cast<double>(static_cast<int64_t>(x - centre)) * T.inv_c[i];
    double t2 = t * t;
    double lo = t + t2 * -0.5;
    double hi = 0.3333333333333333 + t * -0.25 + t2 * 0.2;
    double p = lo + (t2 * t) * hi;
    return static_cast<double>(int64_t{9} - lz) * T.ln2 + (T.ln_c[i] + p);
}

struct DD {
    double h, l;
};

SDIM_FE_INLINE DD fast_two_sum(double a, double b) {
    double s = a + b;
    return {s, b - (s - a)};
}

SDIM_FE_INLINE DD two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

SDIM_FE_INLINE DD two_prod(double a, double b) {
    double p = a * b;
    double c = kSplit * a;
    double ah = c - (c - a);
    double al = a - ah;
    c = kSplit * b;
    double bh = c - (c - b);
    double bl = b - bh;
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

SDIM_FE_INLINE DD mul_dd(double ah, double al, double bh, double bl) {
    DD pe = two_prod(ah, bh);
    double e = pe.l;
    e += ah * bl + al * bh;
    return fast_two_sum(pe.h, e);
}

SDIM_FE_INLINE DD add_dd(double ah, double al, double bh, double bl) {
    DD se = two_sum(ah, bh);
    DD tf = two_sum(al, bl);
    double e = se.l;
    e += tf.h;
    DD s = fast_two_sum(se.h, e);
    e = s.l;
    e += tf.l;
    return fast_two_sum(s.h, e);
}

DD ln1p_dd(const LogTables& T, double th, double tl) {
    double rh = T.inv_k_hi[11];
    double rl = T.inv_k_lo[11];
    for (int k = 11; k > 0; --k) {
        DD m = mul_dd(th, tl, rh, rl);
        DD r = add_dd(T.inv_k_hi[k - 1], T.inv_k_lo[k - 1], -m.h, -m.l);
        rh = r.h;
        rl = r.l;
    }
    return mul_dd(th, tl, rh, rl);
}

DD ln_dd(const LogTables& T, uint64_t n) {
    if (n >= kNearOne) {
        double v = static_cast<double>(kOneN - n) * (1.0 / 18014398509481984.0);
        return ln1p_dd(T, -v, 0.0);
    }
    int lz = clz64(n);
    uint64_t x = n << lz;
    int64_t i = static_cast<int64_t>((x >> 55) & 255);
    uint64_t centre = 0x8000000000000000ull + (static_cast<uint64_t>(i) << 55) + 0x40000000000000ull;
    double d = static_cast<double>(static_cast<int64_t>(x - centre));
    double c = static_cast<double>(513 + 2 * i) * 18014398509481984.0;
    double th = d / c;
    DD pe = two_prod(th, c);
    double tl = ((d - pe.h) - pe.l) / c;
    DD s = ln1p_dd(T, th, tl);
    double k = static_cast<double>(int64_t{9} - lz);
    DD kk = two_prod(k, T.ln2);
    double kl = kk.l;
    kl += k * T.ln2_lo;
    DD a = add_dd(kk.h, kl, T.ln_c[i], T.ln_c_lo[i]);
    return add_dd(a.h, a.l, s.h, s.l);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
double skip_exact(const LogTables& T, uint64_t n, double lk) {
    if (n >= kOneN) {
        return 0.0;
    }
    DD r = ln_dd(T, n);
    return floor_exact((r.h + r.l) / lk);
}

// _skip: inv is 1.0 / lk, which the numba kernel computes on every call (*lk is read only when the
// quotient is close to an integer).
SDIM_FE_INLINE double skip(const LogTables& T, uint64_t n, double ln_n, const double* lk, double inv,
                           int64_t limit) {
    double x = ln_n * inv;
    double delta = (x + (inv < 0 ? -inv : inv)) * kMargin;
    if (x - delta >= static_cast<double>(limit)) {
        return x;
    }
    double f = floor_exact(x);
    if (x - f > delta && (f + 1.0) - x > delta) {
        return f;
    }
    return skip_exact(T, n, *lk);
}

// u = 1 - unit() = n 2**-54 exactly, n = 2**54 - 2 (r >> 11).
SDIM_FE_INLINE uint64_t skip_n(uint64_t r) { return kOneN - ((r >> 11) << 1); }

// _next_hit: the shot after s where the gate fires next, or limit.  (StreamT: Stream, or QStream
// at q > 2: next_ln gives the next output and ln_fast of its skip_n.)
template <class StreamT>
SDIM_FE_INLINE int64_t next_hit(StreamT& rng, const LogTables& T, const double* lk, double inv, int64_t s,
                                int64_t limit) {
    double l;
    const uint64_t r = rng.next_ln(l);
    const int64_t room = limit - 1 - s;
    // skip's fast path with the floor as an integer (x >= 0, and below 2**52 it truncates to its
    // floor exactly), so that the next hit waits on fewer steps; the same comparisons.
    const double x = l * inv;
    const double delta = (x + (inv < 0 ? -inv : inv)) * kMargin;
    if (x - delta >= static_cast<double>(room)) {
        return limit;
    }
    if (SDIM_FE_LIKELY(x < 4503599627370496.0)) {
        const int64_t gi = static_cast<int64_t>(x);
        const double f = static_cast<double>(gi);
        if (SDIM_FE_LIKELY(x - f > delta && (f + 1.0) - x > delta)) {
            return gi >= room ? limit : s + 1 + gi;
        }
    }
    double gap = skip(T, skip_n(r), l, lk, inv, room);
    if (gap >= static_cast<double>(room)) {
        return limit;
    }
    return s + 1 + static_cast<int64_t>(gap);
}

struct Out {
    char* data = nullptr;
    int64_t rows = 0, cols = 0;
    int64_t s0 = 0, s1 = 0;  // strides in bytes
    int itemsize = 1;
    bool is_signed = false;
};

}  // namespace
}  // namespace sdim_native
