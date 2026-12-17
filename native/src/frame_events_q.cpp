// The event-driven frame sampler of sdim.frame_events at q > 2 (EventRunnerQ and its analysis,
// frame_events_analyze_q), in C++.  Kept apart from frame_events.cpp so that the q = 2 runner is
// compiled as before.  Like it, this file is compiled with -ffp-contract=off and calls no libm.
#include "frame_events.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "frame_events_shared.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

namespace {

// ==========================================================================
// q > 2 (sdim.frame_events.EventModelQ)
//
// At q > 2 a fill draws each value with Lemire's method on n = q, which rejects an output when
// the low half of (output >> 32) * q is below (2**32 - q) % q, so the outputs a fill takes
// depend on them and cannot be skipped with a jump.  The window stream makes the generator's
// outputs in windows, several lanes at a time (lane i of a window starts at the window's start
// jumped by i S steps and steps S times), and marks in a bitmap the outputs a fill would reject.
// A run of fills then counts its outputs in the bitmap without applying them, and a noise draw
// reads the next output.  Every output is the generator's, in order, so the draws are the frame
// kernel's (sdim.program._frame_ops) whatever the instruction set.  An event adds e * c mod q to
// each column c of its component's list, for its component's value e.

constexpr int kQMaxLanes = 16;
constexpr int64_t kQMinWindow = 64;
// A lane steps S = 2**kQMinLaneLog .. 2**kQMaxLaneLog times; smaller windows have one lane.
constexpr int kQMinLaneLog = 8, kQMaxLaneLog = 11;
constexpr int kQLaneSizes = kQMaxLaneLog - kQMinLaneLog + 1;

SDIM_FE_INLINE uint64_t lemire_reject(uint64_t out, uint64_t n, uint64_t thr) {
    return static_cast<uint64_t>((((out >> 32) * n) & 0xFFFFFFFFull) < thr);
}

// One lane: raw[j] = output j, bit j % 64 of bm[j / 64] whether a fill rejects it.
template <bool Rej>
int64_t gen_one(Rng& r, int64_t S, uint64_t* raw, uint64_t* bm, uint64_t n, uint64_t thr) {
    int64_t count = 0;
    for (int64_t j0 = 0; j0 < S; j0 += 64) {
        uint64_t bits = 0;
        for (int b = 0; b < 64; ++b) {
            const uint64_t out = r.next();
            raw[j0 + b] = out;
            if constexpr (Rej) bits |= lemire_reject(out, n, thr) << b;
        }
        if constexpr (Rej) {
            bm[j0 >> 6] = bits;
            count += std::popcount(bits);
        }
    }
    return count;
}

// L lanes: output j of lane i in raw[j L + i], its bit in bm[(j / 64) L + i].
template <bool Rej, int L>
int64_t gen_lanes(Rng* lanes, int64_t S, uint64_t* raw, uint64_t* bm, uint64_t n, uint64_t thr) {
    uint64_t s0[L], s1[L], s2[L], s3[L];
    for (int i = 0; i < L; ++i) {
        s0[i] = lanes[i].s0;
        s1[i] = lanes[i].s1;
        s2[i] = lanes[i].s2;
        s3[i] = lanes[i].s3;
    }
    int64_t count = 0;
    for (int64_t j0 = 0; j0 < S; j0 += 64) {
        uint64_t bits[L] = {};
        for (int b = 0; b < 64; ++b) {
            uint64_t* dst = raw + (j0 + b) * L;
            for (int i = 0; i < L; ++i) {
                const uint64_t m = s1[i] * 5;
                const uint64_t out = ((m << 7) | (m >> 57)) * 9;
                dst[i] = out;
                if constexpr (Rej) bits[i] |= lemire_reject(out, n, thr) << b;
                const uint64_t t = s1[i] << 17;
                s2[i] ^= s0[i];
                s3[i] ^= s1[i];
                s1[i] ^= s2[i];
                s0[i] ^= s3[i];
                s2[i] ^= t;
                s3[i] = (s3[i] << 45) | (s3[i] >> 19);
            }
        }
        if constexpr (Rej) {
            for (int i = 0; i < L; ++i) {
                bm[(j0 >> 6) * L + i] = bits[i];
                count += std::popcount(bits[i]);
            }
        }
    }
    for (int i = 0; i < L; ++i) lanes[i] = Rng{s0[i], s1[i], s2[i], s3[i]};
    return count;
}

#if SDIM_FE_X86
bool has_avx512f() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool yes = __builtin_cpu_supports("avx512f");
    return yes;
#else
    return false;
#endif
}

// gen_lanes<Rej, 8> with AVX2: two vectors of four lanes.
template <bool Rej>
SDIM_FE_TARGET("avx2")
int64_t gen_lanes_avx2(Rng* lanes, int64_t S, uint64_t* raw, uint64_t* bm, uint64_t n, uint64_t thr) {
    constexpr int V = 2, L = 8;
    __m256i s0[V], s1[V], s2[V], s3[V];
    alignas(32) uint64_t tmp[4][4];
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < 4; ++i) {
            const Rng& r = lanes[4 * v + i];
            tmp[0][i] = r.s0;
            tmp[1][i] = r.s1;
            tmp[2][i] = r.s2;
            tmp[3][i] = r.s3;
        }
        s0[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp[0]));
        s1[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp[1]));
        s2[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp[2]));
        s3[v] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp[3]));
    }
    const __m256i nv = _mm256_set1_epi64x(static_cast<long long>(n));
    const __m256i tv = _mm256_set1_epi64x(static_cast<long long>(thr));
    const __m256i low = _mm256_set1_epi64x(0xFFFFFFFFll);
    int64_t count = 0;
    for (int64_t j0 = 0; j0 < S; j0 += 64) {
        __m256i bits[V] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
        for (int b = 0; b < 64; ++b) {
            uint64_t* dst = raw + (j0 + b) * L;
            const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(uint64_t{1} << b));
            for (int v = 0; v < V; ++v) {
                __m256i m = _mm256_add_epi64(s1[v], _mm256_slli_epi64(s1[v], 2));
                m = _mm256_or_si256(_mm256_slli_epi64(m, 7), _mm256_srli_epi64(m, 57));
                const __m256i out = _mm256_add_epi64(m, _mm256_slli_epi64(m, 3));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4 * v), out);
                if constexpr (Rej) {
                    // Both sides are below 2**32, so the signed comparison is the unsigned one.
                    const __m256i lo = _mm256_and_si256(_mm256_mul_epu32(_mm256_srli_epi64(out, 32), nv), low);
                    bits[v] = _mm256_or_si256(bits[v], _mm256_and_si256(_mm256_cmpgt_epi64(tv, lo), bit));
                }
                const __m256i t = _mm256_slli_epi64(s1[v], 17);
                s2[v] = _mm256_xor_si256(s2[v], s0[v]);
                s3[v] = _mm256_xor_si256(s3[v], s1[v]);
                s1[v] = _mm256_xor_si256(s1[v], s2[v]);
                s0[v] = _mm256_xor_si256(s0[v], s3[v]);
                s2[v] = _mm256_xor_si256(s2[v], t);
                s3[v] = _mm256_or_si256(_mm256_slli_epi64(s3[v], 45), _mm256_srli_epi64(s3[v], 19));
            }
        }
        if constexpr (Rej) {
            uint64_t* w = bm + (j0 >> 6) * L;
            for (int v = 0; v < V; ++v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(w + 4 * v), bits[v]);
            for (int i = 0; i < L; ++i) count += std::popcount(w[i]);
        }
    }
    for (int v = 0; v < V; ++v) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[0]), s0[v]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[1]), s1[v]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[2]), s2[v]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp[3]), s3[v]);
        for (int i = 0; i < 4; ++i) lanes[4 * v + i] = Rng{tmp[0][i], tmp[1][i], tmp[2][i], tmp[3][i]};
    }
    return count;
}

// gen_lanes<Rej, 16> with AVX-512: two vectors of eight lanes.
template <bool Rej>
SDIM_FE_TARGET("avx512f")
int64_t gen_lanes_avx512(Rng* lanes, int64_t S, uint64_t* raw, uint64_t* bm, uint64_t n, uint64_t thr) {
    constexpr int V = 2, L = 16;
    __m512i s0[V], s1[V], s2[V], s3[V];
    alignas(64) uint64_t tmp[4][8];
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < 8; ++i) {
            const Rng& r = lanes[8 * v + i];
            tmp[0][i] = r.s0;
            tmp[1][i] = r.s1;
            tmp[2][i] = r.s2;
            tmp[3][i] = r.s3;
        }
        s0[v] = _mm512_load_si512(tmp[0]);
        s1[v] = _mm512_load_si512(tmp[1]);
        s2[v] = _mm512_load_si512(tmp[2]);
        s3[v] = _mm512_load_si512(tmp[3]);
    }
    const __m512i nv = _mm512_set1_epi64(static_cast<long long>(n));
    const __m512i tv = _mm512_set1_epi64(static_cast<long long>(thr));
    const __m512i low = _mm512_set1_epi64(0xFFFFFFFFll);
    int64_t count = 0;
    for (int64_t j0 = 0; j0 < S; j0 += 64) {
        __m512i bits[V] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
        for (int b = 0; b < 64; ++b) {
            uint64_t* dst = raw + (j0 + b) * L;
            const __m512i bit = _mm512_set1_epi64(static_cast<long long>(uint64_t{1} << b));
            for (int v = 0; v < V; ++v) {
                const __m512i m = _mm512_rol_epi64(_mm512_add_epi64(s1[v], _mm512_slli_epi64(s1[v], 2)), 7);
                const __m512i out = _mm512_add_epi64(m, _mm512_slli_epi64(m, 3));
                _mm512_storeu_si512(dst + 8 * v, out);
                if constexpr (Rej) {
                    const __m512i lo = _mm512_and_si512(_mm512_mul_epu32(_mm512_srli_epi64(out, 32), nv), low);
                    bits[v] = _mm512_mask_or_epi64(bits[v], _mm512_cmplt_epu64_mask(lo, tv), bits[v], bit);
                }
                const __m512i t = _mm512_slli_epi64(s1[v], 17);
                s2[v] = _mm512_xor_si512(s2[v], s0[v]);
                s3[v] = _mm512_xor_si512(s3[v], s1[v]);
                s1[v] = _mm512_xor_si512(s1[v], s2[v]);
                s0[v] = _mm512_xor_si512(s0[v], s3[v]);
                s2[v] = _mm512_xor_si512(s2[v], t);
                s3[v] = _mm512_rol_epi64(s3[v], 45);
            }
        }
        if constexpr (Rej) {
            uint64_t* w = bm + (j0 >> 6) * L;
            for (int v = 0; v < V; ++v) _mm512_storeu_si512(w + 8 * v, bits[v]);
            for (int i = 0; i < L; ++i) count += std::popcount(w[i]);
        }
    }
    for (int v = 0; v < V; ++v) {
        _mm512_store_si512(tmp[0], s0[v]);
        _mm512_store_si512(tmp[1], s1[v]);
        _mm512_store_si512(tmp[2], s2[v]);
        _mm512_store_si512(tmp[3], s3[v]);
        for (int i = 0; i < 8; ++i) lanes[8 * v + i] = Rng{tmp[0][i], tmp[1][i], tmp[2][i], tmp[3][i]};
    }
    return count;
}
#endif

// The generator's outputs, a window at a time (see above).  Windows double from kQMinWindow
// outputs with one lane to S = 2**kQMaxLaneLog steps of `lanes` lanes.
struct QWindow {
    Isa isa = Isa::scalar;
    int lanes = 4;                    // lanes of the full windows: 4, or 8 (avx2) or 16 (avx512)
    uint64_t n = 0, thr = 0;          // Lemire's n = q and threshold of the fills (thr 0: none)
    const uint64_t* polys = nullptr;  // [kQLaneSizes][4][kQMaxLanes - 1]: word w of x**(i S) mod P
    std::vector<uint64_t> raw, bm;
    Rng gen{};                        // the state after the window
    Rng start[kQMaxLanes]{};          // the lanes' first states
    int64_t len = 0, S = 0, want = kQMinWindow, rejected = 0;
    int L = 1, logS = 0, logL = 0;

    void reset(const Rng& r) {
        gen = r;
        len = 0;
        want = kQMinWindow;
        rejected = 0;
    }

    int64_t max_window() const { return int64_t{lanes} << kQMaxLaneLog; }

    // The lanes' first states, the window's start jumped by i S steps: one pass of 256 steps of the
    // start for all lanes (sdim.frame_events._jump, with one sum per lane).
    void lane_starts() {
        const uint64_t* pt = polys + static_cast<size_t>(logS - kQMinLaneLog) * 4 * (kQMaxLanes - 1);
        uint64_t a0[kQMaxLanes - 1] = {}, a1[kQMaxLanes - 1] = {}, a2[kQMaxLanes - 1] = {},
                 a3[kQMaxLanes - 1] = {};
        Rng s = gen;
        for (int w = 0; w < 4; ++w) {
            const uint64_t* pw = pt + w * (kQMaxLanes - 1);
            for (int b = 0; b < 64; ++b) {
                for (int i = 0; i < L - 1; ++i) {
                    const uint64_t m = 0 - ((pw[i] >> b) & 1);
                    a0[i] ^= s.s0 & m;
                    a1[i] ^= s.s1 & m;
                    a2[i] ^= s.s2 & m;
                    a3[i] ^= s.s3 & m;
                }
                s.step();
            }
        }
        start[0] = gen;
        for (int i = 1; i < L; ++i) start[i] = Rng{a0[i - 1], a1[i - 1], a2[i - 1], a3[i - 1]};
    }

    void refill() {
        const int64_t W = want;
        if (want < max_window()) want *= 2;
        L = W >= (int64_t{lanes} << kQMinLaneLog) ? lanes : 1;
        S = W / L;
        logS = std::countr_zero(static_cast<uint64_t>(S));
        logL = std::countr_zero(static_cast<uint64_t>(L));
        if (raw.size() < static_cast<size_t>(W)) raw.resize(static_cast<size_t>(max_window()));
        if (bm.size() < static_cast<size_t>(W >> 6)) bm.resize(static_cast<size_t>(max_window() >> 6));
        const bool rej = thr != 0;
        uint64_t* r = raw.data();
        uint64_t* b = bm.data();
        if (L == 1) {
            start[0] = gen;
            rejected = rej ? gen_one<true>(gen, S, r, b, n, thr) : gen_one<false>(gen, S, r, b, n, thr);
        } else {
            lane_starts();
            Rng ln[kQMaxLanes];
            std::copy(start, start + L, ln);
#if SDIM_FE_X86
            if (L == 16) {
                rejected = rej ? gen_lanes_avx512<true>(ln, S, r, b, n, thr)
                               : gen_lanes_avx512<false>(ln, S, r, b, n, thr);
            } else if (L == 8) {
                rejected = rej ? gen_lanes_avx2<true>(ln, S, r, b, n, thr)
                               : gen_lanes_avx2<false>(ln, S, r, b, n, thr);
            } else
#endif
            {
                rejected = rej ? gen_lanes<true, 4>(ln, S, r, b, n, thr) : gen_lanes<false, 4>(ln, S, r, b, n, thr);
            }
            gen = ln[L - 1];
        }
        len = W;
    }

    // The outputs a fill rejects at offsets [a, b) of the window.
    int64_t count(int64_t a, int64_t b) const {
        int64_t c = 0;
        while (a < b) {
            const int64_t i = a >> logS;
            const int64_t base = i << logS;
            const int64_t e = std::min(b, base + S);
            const int64_t j0 = a - base, j1 = e - base;
            const int64_t w0 = j0 >> 6, w1 = (j1 - 1) >> 6;
            for (int64_t w = w0; w <= w1; ++w) {
                uint64_t word = bm[static_cast<size_t>((w << logL) + i)];
                if (w == w0) word &= ~uint64_t{0} << (j0 & 63);
                const int64_t hi = j1 - (w << 6);
                if (hi < 64) word &= (uint64_t{1} << hi) - 1;
                c += std::popcount(word);
            }
            a = e;
        }
        return c;
    }
};

// A read position in a QWindow (kept apart from it, so that it can stay in registers).
struct QStream {
    QWindow* w;
    const LogTables* T;
    const uint64_t* raw = nullptr;
    int64_t o = 0, len = 0, mask = 0;
    int logS = 0, logL = 0;

    void fill() {
        w->refill();
        raw = w->raw.data();
        o = 0;
        len = w->len;
        mask = w->S - 1;
        logS = w->logS;
        logL = w->logL;
    }

    SDIM_FE_INLINE uint64_t next() {
        if (SDIM_FE_UNLIKELY(o == len)) fill();
        const int64_t i = ((o & mask) << logL) + (o >> logS);
        ++o;
        return raw[i];
    }

    SDIM_FE_INLINE uint64_t next_ln(double& l) {
        const uint64_t r = next();
        l = ln_fast(*T, skip_n(r));
        return r;
    }

    SDIM_FE_INLINE double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

    // _rng_below, for 1 <= n < 2**63.
    SDIM_FE_INLINE int64_t below(uint64_t n) {
        if (n <= 0xFFFFFFFFull) {
            uint64_t m = (next() >> 32) * n;
            uint64_t low = m & 0xFFFFFFFFull;
            if (low < n) {
                const uint64_t threshold = (0x100000000ull - n) % n;
                while (low < threshold) {
                    m = (next() >> 32) * n;
                    low = m & 0xFFFFFFFFull;
                }
            }
            return static_cast<int64_t>(m >> 32);
        }
        const int64_t limit = (INT64_MAX / static_cast<int64_t>(n)) * static_cast<int64_t>(n);
        while (true) {
            const int64_t r = static_cast<int64_t>(next() >> 1);
            if (r < limit) return r % static_cast<int64_t>(n);
        }
    }

    // The outputs of `need` values of _rng_fill_below(q): each value takes outputs up to the
    // first that the fill does not reject.
    void skip(int64_t need) {
        while (need > 0) {
            if (o == len) fill();
            const int64_t lim = o + std::min(len - o, need);
            const int64_t rej = w->rejected ? w->count(o, lim) : 0;
            need -= (lim - o) - rej;
            o = lim;
        }
    }

    // The state after the outputs taken so far.
    Rng state() const {
        if (o == len) return w->gen;
        Rng r = w->start[o >> logS];
        for (int64_t j = o & mask; j > 0; --j) r.step();
        return r;
    }
};

// A noise gate at q > 2, one cache line.
struct alignas(64) QGate {
    int64_t next;      // the next hit (in a run's copy of the records)
    double inv;        // 1 / log(1 - p)
    int64_t fills;     // fill rows before the gate in a block
    uint32_t start;    // the gate's entries: [start, ends[0]) component x1, then z1, x2, z2
    uint32_t ends[4];
    uint8_t kind;
    uint8_t mode;
};
static_assert(sizeof(QGate) == 64);

// An entry of a component's list: the event adds value * coef mod q to column col.
struct QEntry {
    uint32_t col;
    uint32_t coef;
};

struct QScratch {
    std::vector<QGate> recs;
    std::vector<std::vector<int32_t>> slots;
    std::vector<int32_t> far, fire;
    std::vector<uint64_t> cur;
    QWindow win;
    std::vector<std::vector<uint64_t>> pending;  // a block's adds by row: col << 32 | value
};

class EventRunnerQ {
public:
    using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64M = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using I32 = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64M = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    EventRunnerQ(F64 log_q, I64 kinds, I64 modes, I64 fills_before, int64_t total_fills, I64 comp_off, I32 comp_cols,
                 I64 comp_coefs, I64 every, I64 cdf_offset, F64 cdf_data, int64_t cdf_len, I64 table_offset,
                 I64 table_size, F64 table_cdf, I64M table_exponents, U64M lane_polys, I64 consts, int64_t n_det,
                 int64_t n_obs, int64_t block, int64_t q, F64 ln_c, F64 inv_c, F64 ln_c_lo, F64 inv_k_hi,
                 F64 inv_k_lo, double ln2, double ln2_lo, const std::string& isa)
        : n_det_(n_det), n_obs_(n_obs), block_(block), cdf_len_(cdf_len), q_(static_cast<uint64_t>(q)),
          total_fills_(total_fills) {
        const int64_t g = static_cast<int64_t>(kinds.shape(0));
        const int64_t ncols = n_det + n_obs;
        if (q < 3 || q >= (int64_t{1} << 31) || static_cast<int64_t>(log_q.shape(0)) != g ||
            static_cast<int64_t>(modes.shape(0)) != g || static_cast<int64_t>(fills_before.shape(0)) != g ||
            static_cast<int64_t>(comp_off.shape(0)) != 4 * g + 1 || comp_cols.shape(0) != comp_coefs.shape(0) ||
            ln_c.shape(0) != 256 || inv_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_k_hi.shape(0) != 12 ||
            inv_k_lo.shape(0) != 12 || table_exponents.shape(1) != 4 || lane_polys.shape(1) != 4 ||
            lane_polys.shape(0) != static_cast<size_t>(kQLaneSizes * (kQMaxLanes - 1)) ||
            static_cast<int64_t>(consts.shape(0)) != ncols || block < 64 || (block & (block - 1)) || n_det < 0 ||
            n_obs < 0 || total_fills < 0 || ncols >= (int64_t{1} << 32) || g >= (int64_t{1} << 31)) {
            throw nb::value_error("EventRunnerQ: inconsistent arguments");
        }
        std::memcpy(T_.ln_c, ln_c.data(), sizeof(T_.ln_c));
        std::memcpy(T_.inv_c, inv_c.data(), sizeof(T_.inv_c));
        std::memcpy(T_.ln_c_lo, ln_c_lo.data(), sizeof(T_.ln_c_lo));
        std::memcpy(T_.inv_k_hi, inv_k_hi.data(), sizeof(T_.inv_k_hi));
        std::memcpy(T_.inv_k_lo, inv_k_lo.data(), sizeof(T_.inv_k_lo));
        T_.ln2 = ln2;
        T_.ln2_lo = ln2_lo;
        Isa chosen;
        if (!isa_from_name(isa, chosen) || !isa_supported(chosen)) {
            throw nb::value_error("EventRunnerQ: unsupported instruction set");
        }
        isa_ = chosen;
        lanes_ = 4;
#if SDIM_FE_X86
        if (isa_ == Isa::avx512 && has_avx512f()) {
            lanes_ = 16;
        } else if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
            lanes_ = 8;
        }
#endif
        threshold_ = (0x100000000ull - q_) % q_;
        // floor((2**64 - 1) / q): the quotient of a product below 2**62 is off by at most one.
        inv_q_ = ~uint64_t{0} / q_;
        // The lane polynomials, word-major for the pass of QWindow::lane_starts.
        polys_.resize(static_cast<size_t>(kQLaneSizes) * 4 * (kQMaxLanes - 1));
        for (int s = 0; s < kQLaneSizes; ++s) {
            for (int i = 0; i < kQMaxLanes - 1; ++i) {
                const uint64_t* p = lane_polys.data() + 4 * (s * (kQMaxLanes - 1) + i);
                for (int w = 0; w < 4; ++w) polys_[(static_cast<size_t>(s) * 4 + w) * (kQMaxLanes - 1) + i] = p[w];
            }
        }
        consts_.resize(static_cast<size_t>(ncols));
        for (int64_t c = 0; c < ncols; ++c) {
            const int64_t v = consts.data()[c];
            if (v < 0 || v >= q) throw nb::value_error("EventRunnerQ: a constant is out of range");
            consts_[c] = static_cast<uint64_t>(v);
        }
        const int64_t* off = comp_off.data();
        const int64_t n_entries = static_cast<int64_t>(comp_cols.shape(0));
        if (off[0] != 0 || off[4 * g] != n_entries || n_entries >= (int64_t{1} << 32)) {
            throw nb::value_error("EventRunnerQ: inconsistent component lists");
        }
        for (int64_t i = 0; i < 4 * g; ++i) {
            if (off[i + 1] < off[i]) throw nb::value_error("EventRunnerQ: inconsistent component lists");
        }
        entries_.resize(static_cast<size_t>(n_entries));
        for (int64_t e = 0; e < n_entries; ++e) {
            const int64_t c = comp_cols.data()[e], v = comp_coefs.data()[e];
            if (c < 0 || c >= ncols || v < 1 || v >= q) {
                throw nb::value_error("EventRunnerQ: a component entry is out of range");
            }
            entries_[e] = QEntry{static_cast<uint32_t>(c), static_cast<uint32_t>(v)};
        }
        num_gates_ = g;
        recs_.resize(static_cast<size_t>(g));
        lk_.resize(static_cast<size_t>(g));
        const int64_t n_tables = static_cast<int64_t>(table_cdf.shape(0));
        for (int64_t k = 0; k < g; ++k) {
            QGate& r = recs_[k];
            std::memset(&r, 0, sizeof(r));
            lk_[k] = log_q.data()[k];
            r.inv = 1.0 / lk_[k];
            const int64_t kind = kinds.data()[k], mode = modes.data()[k], fb = fills_before.data()[k];
            if (kind < 0 || kind > 255 || mode < kNever || mode > kPerShot || fb < 0 || fb > total_fills) {
                throw nb::value_error("EventRunnerQ: a gate's record is inconsistent");
            }
            r.kind = static_cast<uint8_t>(kind);
            r.mode = static_cast<uint8_t>(mode);
            r.fills = fb;
            r.start = static_cast<uint32_t>(off[4 * k]);
            for (int c = 0; c < 4; ++c) r.ends[c] = static_cast<uint32_t>(off[4 * k + c + 1]);
            if ((kind == kPauliTable || kind == kPauliClass) && mode != kNever && mode != kPerShot) {
                if (k >= static_cast<int64_t>(table_offset.shape(0)) || k >= static_cast<int64_t>(table_size.shape(0))) {
                    throw nb::value_error("EventRunnerQ: a gate's table is out of range");
                }
                const int64_t to = table_offset.data()[k], size = table_size.data()[k];
                if (to < 0 || size < 1 || to > n_tables || size > n_tables - to ||
                    to + size > static_cast<int64_t>(table_exponents.shape(0))) {
                    throw nb::value_error("EventRunnerQ: a gate's table is out of range");
                }
                for (int64_t t = to; t < to + size; ++t) {
                    for (int c = 0; c < 4; ++c) {
                        const int64_t x = table_exponents.data()[4 * t + c];
                        if (x < 0 || x >= q) throw nb::value_error("EventRunnerQ: a table exponent is out of range");
                    }
                }
            }
            if (mode == kPerShot) {
                // The digits of an entry are in [0, q) only when cdf_len is q**4.
                // (q**4 fits int64 for q <= 55108.)
                const bool q4 = q <= 55108 && cdf_len == q * q * q * q;
                if (k >= static_cast<int64_t>(cdf_offset.shape(0)) || cdf_len < 2 || !q4 || cdf_offset.data()[k] < 0 ||
                    cdf_offset.data()[k] > static_cast<int64_t>(cdf_data.shape(0)) - cdf_len) {
                    throw nb::value_error("EventRunnerQ: a gate's distribution is out of range");
                }
            }
        }
        every_.assign(every.data(), every.data() + every.shape(0));
        for (int64_t k : every_) {
            if (k < 0 || k >= g) throw nb::value_error("EventRunnerQ: `every` is out of range");
        }
        cdf_offset_.assign(cdf_offset.data(), cdf_offset.data() + cdf_offset.shape(0));
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        table_offset_.assign(table_offset.data(), table_offset.data() + table_offset.shape(0));
        table_size_.assign(table_size.data(), table_size.data() + table_size.shape(0));
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        nwg_ = (g + 63) >> 6;
        // As EventRunner: without a schedule when the gates fire in 60% of the blocks or more.
        double fires = 0.0;
        for (int64_t k = 0; k < g; ++k) {
            const int mode = recs_[k].mode;
            if (mode == kGeometric) {
                const double x = static_cast<double>(block) * -lk_[k];
                fires += x / (1.0 + x);
            } else if (mode != kNever) {
                fires += 1.0;
            }
        }
        dense_ = fires >= 0.6 * static_cast<double>(g);
    }

    // Draws the shots first .. last - 1 of `shots` into rows 0 .. last - first - 1 of det_out and
    // obs_out, advancing rng and next_hit in place, as the frame kernel's blocks do.
    void run(int64_t first, int64_t last, int64_t shots, nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig> rng_arr,
             nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> next_arr, nb::ndarray<> det_out, nb::ndarray<> obs_out) {
        if (rng_arr.shape(0) != 4 || static_cast<int64_t>(next_arr.shape(0)) != num_gates_ || first < 0 ||
            last < first || last > shots || first % block_) {
            throw nb::value_error("EventRunnerQ.run: inconsistent arguments");
        }
        Out det = out_of(det_out, n_det_, last - first);
        Out obs = out_of(obs_out, n_obs_, last - first);
        if (det.itemsize != obs.itemsize && n_det_ && n_obs_) {
            throw nb::value_error("EventRunnerQ.run: the outputs must have the same item size");
        }
        if (last == first) return;
        const int itemsize = n_det_ ? det.itemsize : obs.itemsize;
        uint64_t* state = rng_arr.data();
        int64_t* next = next_arr.data();
        // A geometric gate's next hit is a row of this call or later (each call leaves it at last or past it).
        for (int64_t k = 0; k < num_gates_; ++k) {
            if (recs_[k].mode == kGeometric && next[k] < first) {
                throw nb::value_error("EventRunnerQ.run: a gate's next hit is before `first`");
            }
        }
        std::unique_ptr<QScratch> sc = take();
        {
            nb::gil_scoped_release release;
            switch (itemsize) {
                case 1: run_blocks<uint8_t>(first, last, shots, state, next, det, obs, *sc); break;
                case 2: run_blocks<uint16_t>(first, last, shots, state, next, det, obs, *sc); break;
                case 4: run_blocks<uint32_t>(first, last, shots, state, next, det, obs, *sc); break;
                default: run_blocks<uint64_t>(first, last, shots, state, next, det, obs, *sc); break;
            }
        }
        give(std::move(sc));
    }

    void run_chain(int64_t first, int64_t last, int64_t shots, uint64_t seed,
                   I64 starts, I64 gates, I64 coords, F64 logs, I64 visible,
                   nb::ndarray<> det_out, nb::ndarray<> obs_out) const {
        const size_t ng = coords.shape(0);
        if (first < 0 || first % block_ || last < first || last > shots ||
            (last != shots && last % block_) || starts.shape(0) != ng + 1 || logs.shape(0) != ng ||
            visible.shape(0) != ng || starts.data()[0] != 0 ||
            static_cast<size_t>(starts.data()[ng]) != gates.shape(0)) {
            throw nb::value_error("EventRunnerQ.run_chain: inconsistent arguments");
        }
        Out det = out_of(det_out, n_det_, last - first);
        Out obs = out_of(obs_out, n_obs_, last - first);
        if (n_det_ && n_obs_ && det.itemsize != obs.itemsize) {
            throw nb::value_error("EventRunnerQ.run_chain: inconsistent item sizes");
        }
        struct Group {
            int64_t start, count, mask;
            double lk, inv;
            uint64_t gen, bound, limit;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < ng; ++i) {
            const auto start = starts.data()[i], end = starts.data()[i + 1], mask = coords.data()[i];
            const double lk = logs.data()[i];
            if (start < 0 || end < start || static_cast<size_t>(end) > gates.shape(0) ||
                end - start > INT64_MAX / block_ || !(lk < 0 && std::isfinite(lk)) ||
                (mask != 1 && mask != 2 && mask != 3 && mask != 15)) {
                throw nb::value_error("EventRunnerQ.run_chain: invalid group");
            }
            if (!visible.data()[i]) continue;
            // Use exactly the same one-draw cutoff as frame_chain._subgroup_vector.
            uint64_t bound = 1;
            for (int j = 0; j < std::popcount(static_cast<unsigned>(mask)); ++j) {
                if (bound >= (uint64_t{1} << 62) / q_) {
                    bound = 0;
                    break;
                }
                bound *= q_;
            }
            if (bound) --bound;
            const uint64_t limit = bound > UINT32_MAX ? (INT64_MAX / bound) * bound : 0;
            groups.push_back({start, end - start, mask, lk, 1.0 / lk, 5 * i + 1, bound, limit});
        }
        for (size_t i = 0; i < gates.shape(0); ++i) {
            if (gates.data()[i] < 0 || gates.data()[i] >= num_gates_) {
                throw nb::value_error("EventRunnerQ.run_chain: invalid noise gate");
            }
        }
        auto write = [&]<class T>() {
            const std::vector<T> dt(consts_.begin(), consts_.begin() + n_det_);
            const std::vector<T> ot(consts_.begin() + n_det_, consts_.end());
            Rows<T> rows{det, obs, n_det_, q_};
            for (int64_t b = first; b < last;) {
                const int64_t width = std::min(block_, last - b);
                rows.d0 = det.data + (b - first) * det.s0;
                rows.o0 = obs.data + (b - first) * obs.s0;
                fill_rows(det, rows.d0, width, dt);
                fill_rows(obs, rows.o0, width, ot);
                uint64_t words[4];
                const uint64_t base = seed + 4 * static_cast<uint64_t>(b / block_) * kChainGolden;
                for (int j = 0; j < 4; ++j) words[j] = chain_mix(base + (j + 1) * kChainGolden);
                const int shift = std::countr_zero(static_cast<uint64_t>(width));
                const bool power = (width & (width - 1)) == 0;
                for (const auto& group : groups) {
                    Rng lanes[4];
                    for (int i = 0; i < 4; ++i) lanes[i] = chain_generator(words, group.gen + i);
                    Rng aux = chain_generator(words, group.gen + 4);
                    const int64_t end = group.count * width;
                    int64_t pos = 0;
                    unsigned lane = 0;
                    while (pos < end) {
                        const auto u = skip_n(lanes[lane++ & 3].next());
                        const double gap = skip(T_, u, ln_fast(T_, u), &group.lk, group.inv, end - pos);
                        if (gap >= static_cast<double>(end - pos)) break;
                        pos += static_cast<int64_t>(gap);
                        const int64_t j = power ? pos >> shift : pos / width;
                        const int64_t s = pos - j * width;
                        ++pos;
                        uint64_t e[4]{};
                        if (!group.bound) {
                            do {
                                for (auto& v : e) v = aux.below(q_);
                            } while (!(e[0] | e[1] | e[2] | e[3]));
                        } else {
                            uint64_t value;
                            if (group.limit) {
                                do value = aux.next() >> 1; while (value >= group.limit);
                                value %= group.bound;
                            } else {
                                value = aux.below(group.bound);
                            }
                            ++value;
                            if (group.mask <= 2) {
                                e[group.mask - 1] = value;
                            } else {
                                const int last_coord = group.mask == 3 ? 1 : 3;
                                for (int c = 0; c < last_coord; ++c) {
                                    e[c] = extract_digit(value);
                                }
                                e[last_coord] = value;
                            }
                        }
                        apply(rows, s, recs_[gates.data()[group.start + j]], e);
                    }
                }
                b += width;
            }
        };
        nb::gil_scoped_release release;
        switch (n_det_ ? det.itemsize : obs.itemsize) {
            case 1: write.template operator()<uint8_t>(); break;
            case 2: write.template operator()<uint16_t>(); break;
            case 4: write.template operator()<uint32_t>(); break;
            default: write.template operator()<uint64_t>(); break;
        }
    }

    void apply_chain(int64_t width, I64 gates, I64 shots, I64M exps, nb::ndarray<> det_out,
                     nb::ndarray<> obs_out) const {
        if (width <= 0 || width > block_ || gates.shape(0) != shots.shape(0) ||
            gates.shape(0) != exps.shape(0) || exps.shape(1) != 4) {
            throw nb::value_error("EventRunnerQ.apply_chain: inconsistent block");
        }
        Out det = out_of(det_out, n_det_, width);
        Out obs = out_of(obs_out, n_obs_, width);
        if (n_det_ && n_obs_ && det.itemsize != obs.itemsize) {
            throw nb::value_error("EventRunnerQ.apply_chain: inconsistent item sizes");
        }
        nb::gil_scoped_release release;
        auto write = [&]<class T>() {
            Rows<T> rows{det, obs, n_det_, q_, det.data, obs.data};
            fill_rows(det, det.data, width, std::vector<T>(consts_.begin(), consts_.begin() + n_det_));
            fill_rows(obs, obs.data, width, std::vector<T>(consts_.begin() + n_det_, consts_.end()));
            for (size_t i = 0; i < gates.shape(0); ++i) {
                const int64_t k = gates.data()[i], s = shots.data()[i];
                if (k < 0 || k >= num_gates_ || s < 0 || s >= width) {
                    throw nb::value_error("EventRunnerQ.apply_chain: event outside block");
                }
                uint64_t e[4];
                for (int c = 0; c < 4; ++c) {
                    e[c] = static_cast<uint64_t>(exps.data()[4 * i + c]);
                    if (e[c] >= q_) throw nb::value_error("EventRunnerQ.apply_chain: invalid exponent");
                }
                apply(rows, s, recs_[k], e);
            }
        };
        switch (n_det_ ? det.itemsize : obs.itemsize) {
            case 1: write.template operator()<uint8_t>(); break;
            case 2: write.template operator()<uint16_t>(); break;
            case 4: write.template operator()<uint32_t>(); break;
            default: write.template operator()<uint64_t>(); break;
        }
    }

    bool dense() const { return dense_; }
    void set_dense(bool v) { dense_ = v; }

private:
    Out out_of(nb::ndarray<>& a, int64_t cols, int64_t rows) const {
        if (a.ndim() != 2 || a.device_type() != nb::device::cpu::value) {
            throw nb::value_error("EventRunnerQ.run: the outputs must be 2-D arrays in memory");
        }
        auto dt = a.dtype();
        const bool integer = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
                             dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
        Out o;
        o.itemsize = dt.bits / 8;
        if (!integer || dt.lanes != 1 || (o.itemsize != 1 && o.itemsize != 2 && o.itemsize != 4 && o.itemsize != 8)) {
            throw nb::value_error("EventRunnerQ.run: the outputs must be integer arrays");
        }
        // Every value is below q, so it must fit the dtype as a non-negative number.
        const int bits = o.itemsize * 8 - (dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ? 1 : 0);
        if (cols && bits < 64 && (q_ - 1) >> bits) {
            throw nb::value_error("EventRunnerQ.run: an output's dtype cannot hold q - 1");
        }
        if (static_cast<int64_t>(a.shape(0)) < rows || static_cast<int64_t>(a.shape(1)) != cols) {
            throw nb::value_error("EventRunnerQ.run: an output has the wrong shape");
        }
        o.data = static_cast<char*>(a.data());
        o.rows = rows;
        o.cols = cols;
        o.s0 = a.stride(0) * o.itemsize;
        o.s1 = a.stride(1) * o.itemsize;
        return o;
    }

    std::unique_ptr<QScratch> take() {
        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            if (!pool_.empty()) {
                auto s = std::move(pool_.back());
                pool_.pop_back();
                return s;
            }
        }
        auto s = std::make_unique<QScratch>();
        s->recs = recs_;
        s->slots.resize(kSlots);
        s->far.reserve(static_cast<size_t>(num_gates_));
        s->fire.assign(static_cast<size_t>(std::max<int64_t>(num_gates_, 1)), 0);
        s->cur.assign(static_cast<size_t>(std::max<int64_t>(nwg_, 1)), 0);
        return s;
    }

    void give(std::unique_ptr<QScratch> s) {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        if (pool_.size() < 2) pool_.push_back(std::move(s));
    }

    SDIM_FE_INLINE static void schedule(QScratch& sc, int32_t k, int64_t nb, int64_t cur) {
        if (nb < cur + kSlots) {
            sc.slots[nb & (kSlots - 1)].push_back(k);
        } else {
            sc.far.push_back(k);
        }
    }

    // x < 2**62. The reciprocal estimate is at most one below floor(x / q).
    SDIM_FE_INLINE uint64_t extract_digit(uint64_t& x) const {
#if defined(__SIZEOF_INT128__)
        uint64_t quo = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * inv_q_) >> 64);
        uint64_t r = x - quo * q_;
        const bool adjust = r >= q_;
        x = quo + adjust;
        return adjust ? r - q_ : r;
#else
        const uint64_t r = x % q_;
        x /= q_;
        return r;
#endif
    }

    SDIM_FE_INLINE uint64_t mulmod(uint64_t e, uint64_t c) const {
        uint64_t x = e * c;
        return extract_digit(x);
    }

    // The values of a component draw, as _apply_sampled_pauli draws them: e = (x1, z1, x2, z2).
    SDIM_FE_INLINE void draw(QStream& rng, int kind, int64_t k, uint64_t* e) const {
        const uint64_t q = q_;
        e[0] = e[1] = e[2] = e[3] = 0;
        if (kind == kN1D) {
            const uint64_t r = 1 + static_cast<uint64_t>(rng.below(q * q - 1));
            e[0] = r % q;
            e[1] = r / q;
            return;
        }
        if (kind == kN1F) {
            e[0] = 1 + static_cast<uint64_t>(rng.below(q - 1));
            return;
        }
        if (kind == kN1P) {
            e[1] = 1 + static_cast<uint64_t>(rng.below(q - 1));
            return;
        }
        if (kind == kPauliTable || kind == kPauliClass) {
            const double u = rng.unit();
            int64_t lo = table_offset_[k];
            int64_t hi = lo + table_size_[k] - 1;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if (table_cdf_[mid] > u) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const int64_t* ex = table_exp_.data() + 4 * lo;
            for (int c = 0; c < 4; ++c) e[c] = static_cast<uint64_t>(ex[c]);
            if (kind == kPauliClass) {
                for (int c = 0; c < 4; ++c) {
                    if (e[c] != 0) e[c] = 1 + static_cast<uint64_t>(rng.below(q - 1));
                }
            }
            return;
        }
        while (true) {
            for (int c = 0; c < 4; ++c) e[c] = static_cast<uint64_t>(rng.below(q));
            if (e[0] != 0 || e[1] != 0 || e[2] != 0 || e[3] != 0) return;
        }
    }

    // The rows of a block, written in place.
    template <class T>
    struct Rows {
        const Out& det;
        const Out& obs;
        int64_t n_det;
        uint64_t q;
        char* d0 = nullptr;  // row 0 of the block
        char* o0 = nullptr;
        // With `pending`, the adds of a block wait there and go in row by row at its end (`flush`),
        // which keeps a large block's rows out of the cache while its events land at random.
        std::vector<uint64_t>* pending = nullptr;

        SDIM_FE_INLINE void add(int64_t r, uint32_t col, uint64_t v) const {
            if (pending) {
                pending[r].push_back(static_cast<uint64_t>(col) << 32 | v);
                return;
            }
            put(r, col, v);
        }

        SDIM_FE_INLINE void put(int64_t r, uint32_t col, uint64_t v) const {
            T* p = col < n_det ? reinterpret_cast<T*>(d0 + r * det.s0 + col * det.s1)
                               : reinterpret_cast<T*>(o0 + r * obs.s0 + (col - n_det) * obs.s1);
            uint64_t s = static_cast<uint64_t>(*p) + v;
            if (s >= q) s -= q;
            *p = static_cast<T>(s);
        }
    };

    template <class T>
    static void fill_rows(const Out& o, char* row0, int64_t width, const std::vector<T>& tmpl) {
        if (o.cols == 0) return;
        for (int64_t r = 0; r < width; ++r) {
            char* row = row0 + r * o.s0;
            if (o.s1 == static_cast<int64_t>(sizeof(T))) {
                std::memcpy(row, tmpl.data(), static_cast<size_t>(o.cols) * sizeof(T));
            } else {
                for (int64_t c = 0; c < o.cols; ++c) *reinterpret_cast<T*>(row + c * o.s1) = tmpl[c];
            }
        }
    }

    template <class T>
    SDIM_FE_INLINE void apply(const Rows<T>& rows, int64_t r, const QGate& R, const uint64_t* e) const {
        uint32_t a = R.start;
        for (int c = 0; c < 4; ++c) {
            const uint32_t b = R.ends[c];
            if (e[c]) {
                const uint64_t v = e[c];
                for (uint32_t t = a; t < b; ++t) rows.add(r, entries_[t].col, mulmod(v, entries_[t].coef));
            }
            a = b;
        }
    }

    template <class T>
    void run_blocks(int64_t first, int64_t last, int64_t shots, uint64_t* state, int64_t* next, const Out& det,
                    const Out& obs, QScratch& sc) const {
        if (dense_) {
            run_blocks_t<true, T>(first, last, shots, state, next, det, obs, sc);
        } else {
            run_blocks_t<false, T>(first, last, shots, state, next, det, obs, sc);
        }
    }

    template <bool Dense, class T>
    void run_blocks_t(int64_t first, int64_t last, int64_t shots, uint64_t* state, int64_t* next, const Out& det,
                      const Out& obs, QScratch& sc) const {
        QWindow& win = sc.win;
        win.isa = isa_;
        win.lanes = lanes_;
        win.n = q_;
        win.thr = threshold_;
        win.polys = polys_.data();
        win.reset(Rng{state[0], state[1], state[2], state[3]});
        QStream rng{&win, &T_};
        std::vector<T> det_t(consts_.begin(), consts_.begin() + n_det_);
        std::vector<T> obs_t(consts_.begin() + n_det_, consts_.end());
        Rows<T> rows{det, obs, n_det_, q_};
        // Adds wait for the end of their block when its rows exceed about half of a typical L2.
        const bool defer = static_cast<int64_t>(sizeof(T)) * (n_det_ + n_obs_) * std::min(block_, last - first) >
                           (int64_t{1} << 19);
        if (defer) {
            if (static_cast<int64_t>(sc.pending.size()) < block_) sc.pending.resize(static_cast<size_t>(block_));
            for (auto& v : sc.pending) v.clear();
            rows.pending = sc.pending.data();
        }
        const int64_t block = block_;
        const int64_t n_blocks = (last - first + block - 1) / block;
        int bshift = 0;
        while ((int64_t{1} << bshift) < block) ++bshift;
        QGate* recs = sc.recs.data();
        uint64_t* cur = sc.cur.data();
        int32_t* fire = sc.fire.data();
        for (auto& v : sc.slots) v.clear();
        sc.far.clear();
        for (int64_t k = 0; k < num_gates_; ++k) {
            const int64_t h = next[k];
            recs[k].next = h;
            if (!Dense && recs[k].mode == kGeometric && h < last) {
                schedule(sc, static_cast<int32_t>(k), (h - first) >> bshift, 0);
            }
        }
        uint64_t e[4];
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int64_t b0 = first + bk * block;
            const int64_t width = std::min(block, last - b0);
            const int64_t bend = b0 + width;
            if (!Dense && bk && (bk & (kSlots / 2 - 1)) == 0 && !sc.far.empty()) {
                size_t kept = 0;
                for (size_t j = 0; j < sc.far.size(); ++j) {
                    const int32_t k = sc.far[j];
                    const int64_t nb = (recs[k].next - first) >> bshift;
                    if (nb < bk + kSlots) {
                        sc.slots[nb & (kSlots - 1)].push_back(k);
                    } else {
                        sc.far[kept++] = k;
                    }
                }
                sc.far.resize(kept);
            }
            rows.d0 = det.data + (b0 - first) * det.s0;
            rows.o0 = obs.data + (b0 - first) * obs.s0;
            if (!defer) {
                fill_rows(det, rows.d0, width, det_t);
                fill_rows(obs, rows.o0, width, obs_t);
            }
            int64_t done = 0;  // fill rows of the block drawn
            int64_t n_fire = 0;
            if (!Dense) {
                std::vector<int32_t>& list = sc.slots[bk & (kSlots - 1)];
                for (int64_t k : every_) list.push_back(static_cast<int32_t>(k));
                if (!list.empty()) {
                    int64_t wlo = nwg_, whi = 0;
                    for (int32_t k : list) {
                        const int64_t w = k >> 6;
                        cur[w] |= uint64_t{1} << (k & 63);
                        wlo = std::min(wlo, w);
                        whi = std::max(whi, w);
                    }
                    list.clear();
                    for (int64_t w = wlo; w <= whi; ++w) {
                        uint64_t word = cur[w];
                        cur[w] = 0;
                        while (word) {
                            fire[n_fire++] = static_cast<int32_t>(w * 64 + std::countr_zero(word));
                            word &= word - 1;
                        }
                    }
                }
            }
            const int64_t n_take = Dense ? num_gates_ : n_fire;
            for (int64_t j = 0; j < n_take; ++j) {
                int32_t k;
                if (Dense) {
                    k = static_cast<int32_t>(j);
                    const QGate& Q = recs[k];
                    if (Q.mode == kNever || (Q.mode == kGeometric && Q.next >= bend)) continue;
                } else {
                    k = fire[j];
                }
                QGate& R = recs[k];
                if (R.fills > done) {
                    rng.skip((R.fills - done) * width);
                    done = R.fills;
                }
                const int kind = R.kind;
                const int mode = R.mode;
                if (mode == kPerShot) {
                    const double* cdf = cdf_data_.data() + cdf_offset_[k];
                    const double first_cdf = cdf[0];
                    for (int64_t s = 0; s < width; ++s) {
                        const double u = rng.unit();
                        if (u < first_cdf) continue;
                        int64_t lo = 1, hi = cdf_len_ - 1;
                        while (lo < hi) {
                            const int64_t mid = (lo + hi) / 2;
                            if (cdf[mid] > u) {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        uint64_t idx = static_cast<uint64_t>(lo);
                        e[3] = idx % q_;
                        idx /= q_;
                        e[2] = idx % q_;
                        idx /= q_;
                        e[1] = idx % q_;
                        e[0] = idx / q_;
                        apply(rows, s, R, e);
                    }
                } else if (mode != kNever) {
                    const bool geometric = mode == kGeometric;
                    int64_t h = geometric ? R.next : b0;
                    while (h < bend) {
                        draw(rng, kind, k, e);
                        apply(rows, h - b0, R, e);
                        if (geometric) {
                            h = next_hit(rng, T_, lk_.data() + k, R.inv, h, shots);
                        } else {
                            ++h;
                        }
                    }
                    if (geometric) {
                        R.next = h;
                        if (!Dense && h < last) {
                            schedule(sc, k, (h - first) >> bshift, bk);
                        }
                    }
                }
            }
            if (total_fills_ > done) rng.skip((total_fills_ - done) * width);
            if (defer) {
                // (Sums mod q do not depend on the order of their terms.)
                for (int64_t r = 0; r < width; ++r) {
                    fill_rows(det, rows.d0 + r * det.s0, 1, det_t);
                    fill_rows(obs, rows.o0 + r * obs.s0, 1, obs_t);
                    std::vector<uint64_t>& list = sc.pending[r];
                    for (const uint64_t t : list) {
                        rows.put(r, static_cast<uint32_t>(t >> 32), t & 0xFFFFFFFFull);
                    }
                    list.clear();
                }
            }
        }
        for (int64_t k = 0; k < num_gates_; ++k) {
            next[k] = recs[k].next;
        }
        const Rng end = rng.state();
        state[0] = end.s0;
        state[1] = end.s1;
        state[2] = end.s2;
        state[3] = end.s3;
    }

    LogTables T_{};
    int64_t n_det_, n_obs_, block_, cdf_len_;
    uint64_t q_, threshold_ = 0, inv_q_ = 0;
    int64_t total_fills_;
    int64_t num_gates_ = 0, nwg_ = 0;
    static constexpr int64_t kSlots = 128;
    bool dense_ = false;
    Isa isa_ = Isa::scalar;
    int lanes_ = 4;
    std::vector<QGate> recs_;
    std::vector<double> lk_;
    std::vector<QEntry> entries_;
    std::vector<uint64_t> consts_, polys_;
    std::vector<int64_t> every_, cdf_offset_, table_offset_, table_size_, table_exp_;
    std::vector<double> cdf_data_, table_cdf_;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<QScratch>> pool_;
};

// --------------------------------------------------------------------------
// The analysis at q > 2: the transpose of _frame_ops, backwards over the ops.  S holds, for the X
// and Z part of each qudit, the columns its value there reaches, as a sorted list of (column,
// coefficient mod q).  An op's transpose updates them from the lists after it; a fill must find
// its part's list empty, and a noise gate keeps the lists of its four components.

struct QAnalysis {
    using Row = std::vector<QEntry>;
    uint64_t q;
    int64_t work = 0;
    Row tmp;

    // dst += c src mod q (c in [0, q)).
    void addmul(Row& dst, const Row& src, uint64_t c) {
        if (c == 0 || src.empty()) return;
        if (&dst == &src) {
            scale(dst, (1 + c) % q);
            return;
        }
        work += static_cast<int64_t>(dst.size() + src.size());
        tmp.clear();
        size_t i = 0, j = 0;
        while (i < dst.size() || j < src.size()) {
            if (j == src.size() || (i < dst.size() && dst[i].col < src[j].col)) {
                tmp.push_back(dst[i++]);
            } else if (i == dst.size() || src[j].col < dst[i].col) {
                const uint64_t v = (static_cast<uint64_t>(src[j].coef) * c) % q;
                if (v) tmp.push_back(QEntry{src[j].col, static_cast<uint32_t>(v)});
                ++j;
            } else {
                const uint64_t v = (dst[i].coef + (static_cast<uint64_t>(src[j].coef) * c) % q) % q;
                if (v) tmp.push_back(QEntry{dst[i].col, static_cast<uint32_t>(v)});
                ++i;
                ++j;
            }
        }
        dst.swap(tmp);
    }

    void scale(Row& row, uint64_t c) {
        if (c == 1) return;
        work += static_cast<int64_t>(row.size());
        size_t n = 0;
        for (const QEntry& t : row) {
            const uint64_t v = (static_cast<uint64_t>(t.coef) * c) % q;
            if (v) row[n++] = QEntry{t.col, static_cast<uint32_t>(v)};
        }
        row.resize(n);
    }
};

using AI64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// (comp_off, comp_cols, comp_coefs) of the noise gates (see EventRunnerQ), or None when a fill
// reaches a column, an op is not a frame op, or the work exceeds `budget`.
nb::object analyze_q(AI64 op, AI64 qa, AI64 qb, AI64 pa, AI64 pb, AI64 zf, int64_t n_qudits, AI64 rec_off,
                     AI64 rec_cols, AI64 rec_coefs, int64_t ncols, int64_t num_gates, int64_t q, int64_t budget) {
    const int64_t n_ops = static_cast<int64_t>(op.shape(0));
    const int64_t num_records = static_cast<int64_t>(rec_off.shape(0)) - 1;
    if (static_cast<int64_t>(qa.shape(0)) != n_ops || static_cast<int64_t>(qb.shape(0)) != n_ops ||
        static_cast<int64_t>(pa.shape(0)) != n_ops || static_cast<int64_t>(pb.shape(0)) != n_ops ||
        static_cast<int64_t>(zf.shape(0)) != n_ops || num_records < 0 || rec_cols.shape(0) != rec_coefs.shape(0) ||
        q < 3 || q >= (int64_t{1} << 31) || n_qudits < 0 || num_gates < 0 || ncols < 0 ||
        ncols >= (int64_t{1} << 32) || num_gates >= (int64_t{1} << 31)) {
        throw nb::value_error("analyze_q: inconsistent arguments");
    }
    const uint64_t uq = static_cast<uint64_t>(q);
    // The records' lists.
    std::vector<QAnalysis::Row> rec(static_cast<size_t>(num_records));
    {
        const int64_t* off = rec_off.data();
        if (off[0] != 0 || off[num_records] != static_cast<int64_t>(rec_cols.shape(0))) {
            throw nb::value_error("analyze_q: inconsistent record lists");
        }
        for (int64_t r = 0; r < num_records; ++r) {
            if (off[r + 1] < off[r]) throw nb::value_error("analyze_q: inconsistent record lists");
            for (int64_t t = off[r]; t < off[r + 1]; ++t) {
                const int64_t c = rec_cols.data()[t], v = rec_coefs.data()[t];
                if (c < 0 || c >= ncols || v < 1 || v >= q ||
                    (!rec[r].empty() && static_cast<int64_t>(rec[r].back().col) >= c)) {
                    throw nb::value_error("analyze_q: a record's list is not sorted or out of range");
                }
                rec[r].push_back(QEntry{static_cast<uint32_t>(c), static_cast<uint32_t>(v)});
            }
        }
    }
    QAnalysis A{uq};
    std::vector<QAnalysis::Row> sx(static_cast<size_t>(n_qudits)), sz(static_cast<size_t>(n_qudits));
    std::vector<std::array<QAnalysis::Row, 4>> comps(static_cast<size_t>(num_gates));
    std::vector<uint8_t> seen(static_cast<size_t>(num_gates), 0);
    bool ok = true;
    {
        nb::gil_scoped_release release;
        for (int64_t i = n_ops - 1; i >= 0 && ok; --i) {
            const int64_t g = op.data()[i], a = qa.data()[i], b = qb.data()[i], f = zf.data()[i];
            if (a < 0 || a >= n_qudits || b < 0 || b >= n_qudits) {
                ok = false;
                break;
            }
            const bool za = (f & 1) != 0, zb = (f & 2) != 0;
            auto &xa = sx[a], &xb = sx[b], &zA = sz[a], &zB = sz[b];
            switch (g) {
                case 9:  // CNOT: x[b] += x[a]; z[a] -= z[b]
                    A.addmul(xa, xb, 1);
                    if (za) A.addmul(zB, zA, uq - 1);
                    break;
                case 10:  // CNOT_INV: x[b] -= x[a]; z[a] += z[b]
                    A.addmul(xa, xb, uq - 1);
                    if (za) A.addmul(zB, zA, 1);
                    break;
                case 5:  // H: x' = -z, and z' = x when live
                    if (za) {
                        xa.swap(zA);
                        A.scale(zA, uq - 1);
                    } else {
                        A.addmul(zA, xa, uq - 1);
                        xa.clear();
                    }
                    break;
                case 6:  // H_INV: x' = z, and z' = -x when live
                    if (za) {
                        xa.swap(zA);
                        A.scale(xa, uq - 1);
                    } else {
                        A.addmul(zA, xa, 1);
                        xa.clear();
                    }
                    break;
                case 7:  // P: z += x
                    if (za) A.addmul(xa, zA, 1);
                    break;
                case 8:  // P_INV: z -= x
                    if (za) A.addmul(xa, zA, uq - 1);
                    break;
                case 11:  // CZ: z[b] += x[a]; z[a] += x[b]
                case 12: {
                    const uint64_t c = g == 11 ? 1 : uq - 1;
                    if (zb) A.addmul(xa, zB, c);
                    if (za) A.addmul(xb, zA, c);
                    break;
                }
                case 13:  // SWAP
                    if (a != b) {
                        xa.swap(xb);
                        zA.swap(zB);
                    }
                    break;
                case 22: {  // MUL: x *= pa; z *= pb when live
                    const int64_t ma = pa.data()[i], mi = pb.data()[i];
                    if (ma < 0 || ma >= q || mi < 0 || mi >= q) {
                        ok = false;
                        break;
                    }
                    A.scale(xa, static_cast<uint64_t>(ma));
                    if (za) A.scale(zA, static_cast<uint64_t>(mi));
                    break;
                }
                case 14:  // M, RESET: the record is x; RESET clears x; a live z becomes random
                case 16: {
                    const int64_t r = pa.data()[i];
                    if (r < 0 || r >= num_records || (za && !zA.empty())) {
                        ok = false;
                        break;
                    }
                    if (g == 16) xa.clear();
                    A.addmul(xa, rec[r], 1);
                    break;
                }
                case 15: {  // M_X: the record is z; x becomes random
                    const int64_t r = pa.data()[i];
                    if (r < 0 || r >= num_records || !xa.empty()) {
                        ok = false;
                        break;
                    }
                    A.addmul(zA, rec[r], 1);
                    break;
                }
                case 17:  // noise: x[a], z[a] when live, x[b], z[b] when live
                case 18: {
                    const int64_t k = pa.data()[i];
                    if (k < 0 || k >= num_gates || seen[k]) {
                        ok = false;
                        break;
                    }
                    seen[k] = 1;
                    comps[k][0] = xa;
                    if (za) comps[k][1] = zA;
                    comps[k][2] = xb;
                    if (zb) comps[k][3] = zB;
                    A.work += static_cast<int64_t>(xa.size() + zA.size() + xb.size() + zB.size());
                    break;
                }
                default:
                    ok = false;
            }
            if (A.work > budget) ok = false;
        }
        // The block's first Z values are random (or left from the block before).
        for (int64_t j = 0; ok && j < n_qudits; ++j) {
            if (!sz[j].empty()) ok = false;
        }
    }
    if (!ok) return nb::none();
    int64_t total = 0;
    for (const auto& c4 : comps) {
        for (const auto& c : c4) total += static_cast<int64_t>(c.size());
    }
    int64_t* off = new int64_t[static_cast<size_t>(4 * num_gates + 1)];
    int32_t* cols = new int32_t[static_cast<size_t>(std::max<int64_t>(total, 1))];
    int64_t* coefs = new int64_t[static_cast<size_t>(std::max<int64_t>(total, 1))];
    int64_t n = 0;
    off[0] = 0;
    for (int64_t k = 0; k < num_gates; ++k) {
        for (int c = 0; c < 4; ++c) {
            for (const QEntry& t : comps[k][c]) {
                cols[n] = static_cast<int32_t>(t.col);
                coefs[n] = t.coef;
                ++n;
            }
            off[4 * k + c + 1] = n;
        }
    }
    nb::capsule own_off(off, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    nb::capsule own_cols(cols, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
    nb::capsule own_coefs(coefs, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    return nb::make_tuple(
        nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(off, {static_cast<size_t>(4 * num_gates + 1)}, own_off).cast(),
        nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>(cols, {static_cast<size_t>(total)}, own_cols).cast(),
        nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(coefs, {static_cast<size_t>(total)}, own_coefs).cast());
}

}  // namespace

void bind_frame_events_q(nb::module_& m) {
    nb::class_<EventRunnerQ>(m, "EventRunnerQ",
                             "The event-driven q > 2 frame sampler of sdim.frame_events for one layout.")
        .def(nb::init<EventRunnerQ::F64, EventRunnerQ::I64, EventRunnerQ::I64, EventRunnerQ::I64, int64_t,
                      EventRunnerQ::I64, EventRunnerQ::I32, EventRunnerQ::I64, EventRunnerQ::I64, EventRunnerQ::I64,
                      EventRunnerQ::F64, int64_t, EventRunnerQ::I64, EventRunnerQ::I64, EventRunnerQ::F64,
                      EventRunnerQ::I64M, EventRunnerQ::U64M, EventRunnerQ::I64, int64_t, int64_t, int64_t, int64_t,
                      EventRunnerQ::F64, EventRunnerQ::F64, EventRunnerQ::F64, EventRunnerQ::F64, EventRunnerQ::F64,
                      double, double, const std::string&>(),
             "log_q"_a.noconvert(), "kinds"_a.noconvert(), "modes"_a.noconvert(), "fills_before"_a.noconvert(),
             "total_fills"_a, "comp_off"_a.noconvert(), "comp_cols"_a.noconvert(), "comp_coefs"_a.noconvert(),
             "every"_a.noconvert(), "cdf_offset"_a.noconvert(), "cdf_data"_a.noconvert(), "cdf_len"_a,
             "table_offset"_a.noconvert(), "table_size"_a.noconvert(), "table_cdf"_a.noconvert(),
             "table_exponents"_a.noconvert(), "lane_polys"_a.noconvert(), "consts"_a.noconvert(), "n_det"_a,
             "n_obs"_a, "block"_a, "q"_a, "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "ln_c_lo"_a.noconvert(),
             "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a, "isa"_a)
        .def_prop_rw(
            "dense", [](const EventRunnerQ& r) { return r.dense(); }, [](EventRunnerQ& r, bool v) { r.set_dense(v); },
            "Whether the blocks take every gate in turn (else only those the schedule says fire); either way "
            "the same draws")
        .def("run_chain", &EventRunnerQ::run_chain, "first"_a, "last"_a, "shots"_a, "seed"_a,
             "starts"_a.noconvert(), "gates"_a.noconvert(), "coords"_a.noconvert(), "logs"_a.noconvert(),
             "visible"_a.noconvert(), "det_out"_a.noconvert(), "obs_out"_a.noconvert())
        .def("apply_chain", &EventRunnerQ::apply_chain, "width"_a, "gates"_a.noconvert(), "shots"_a.noconvert(),
             "exponents"_a.noconvert(), "det_out"_a.noconvert(), "obs_out"_a.noconvert())
        .def("run", &EventRunnerQ::run, "first"_a, "last"_a, "shots"_a, "rng"_a.noconvert(),
             "next_hit"_a.noconvert(), "det_out"_a.noconvert(), "obs_out"_a.noconvert(),
             "Draws the shots first .. last - 1 into rows 0 .. last - first - 1 of det_out and obs_out, "
             "advancing rng and next_hit in place, as the frame kernel's blocks do.");
    m.def("frame_events_analyze_q", &analyze_q, "op"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(),
          "pa"_a.noconvert(), "pb"_a.noconvert(), "zf"_a.noconvert(), "n_qudits"_a, "rec_off"_a.noconvert(),
          "rec_cols"_a.noconvert(), "rec_coefs"_a.noconvert(), "ncols"_a, "num_gates"_a, "q"_a, "budget"_a,
          "The noise gates' component lists of the q > 2 event sampler (comp_off, comp_cols, comp_coefs), or "
          "None where a fill reaches a column (see sdim.frame_events.EventModelQ).");
}

}  // namespace sdim_native
