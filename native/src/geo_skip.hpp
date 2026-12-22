// The geometric skips of sdim._geometric without the C library: the fast logarithm of _ln_fast,
// the double-double logarithm of _ln_dd and the exact skip of _skip_exact, each the same IEEE
// binary64 operations in the same order as the Python functions. Files that include this header
// are compiled with -ffp-contract=off (native/CMakeLists.txt), so no multiply-add is fused.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace sdim_geo {

// The tables of sdim._geometric and sdim.dem_fast, handed over once by Python.
struct Tables {
    double ln_c[256];
    double ln_c_lo[256];
    double inv_c[256];
    double inv_k_hi[12];
    double inv_k_lo[12];
    double ln2;
    double ln2_lo;
};

constexpr int kTerms = 12;
constexpr double kSplit = 134217729.0;
constexpr uint64_t kOneN = uint64_t{1} << 54;
constexpr uint64_t kNearOne = (uint64_t{1} << 54) - (uint64_t{1} << 45);
constexpr double kMargin = 0x1p-47;

inline int clz64(uint64_t x) { return x == 0 ? 64 : std::countl_zero(x); }

// sdim._geometric._ln_fast.
inline double ln_fast(const Tables& g, uint64_t n) {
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

inline DD ln1p_dd(const Tables& g, double th, double tl) {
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

// sdim._geometric._ln_dd.
inline DD ln_dd(const Tables& g, uint64_t n) {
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

// sdim._geometric._skip_exact.
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
inline double skip_exact(const Tables& g, uint64_t n, double lk) {
    if (n >= kOneN) return 0.0;
    DD hl = ln_dd(g, n);
    return floor_exact((hl.h + hl.l) / lk);
}

}  // namespace sdim_geo
