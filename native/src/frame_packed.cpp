// The draw pass of the packed frame kernel at q = 2 (sdim.frame_packed._packed_draw), in C++.
//
// It draws the same random numbers as the numba kernel, in the same order, and stores them the
// same way: the row fills of each block as words of one bit per shot (the top bit of each
// xoshiro256** output), and every noise error as one int64 event.  The geometric skips are those
// of sdim._geometric (frame_events_shared.hpp: IEEE binary64 operations in the same order, no
// fused multiply-adds, as CMakeLists.txt compiles this file with -ffp-contract=off, and no call
// into the math library), so the events, and the records the apply pass makes of them, are
// those of the numba kernel byte for byte.
//
// What it does faster: a fill steps the generator through a word's 64 outputs and then
// scrambles them and gathers their top bits several at a time (AVX2 or AVX-512), and the per-shot
// state of the loops stays in registers.
//
// Fill words in lanes (AVX2 and AVX-512, whole words only): the fills between two noise draws use
// consecutive outputs of the stream, 64 to a word, so runs of 8 c such words (c = 2 .. 16) are
// made 8 lanes at once.  The xoshiro256** step is linear over GF(2) on its 256-bit state, so the
// state 64 c i steps on is J^(c i) applied to the current one, with J = (step)^64 a fixed
// 256 x 256 bit matrix (tables of J^(2^j) built once by stepping the unit states); lane i starts
// there and makes c words, and the generator goes on from where the last lane stops.  Each word,
// and the state after them, is thus the one of stepping one word after the other: the same
// numbers, at every instruction set (the scalar one steps serially).
#include "frame_events.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "frame_events_shared.hpp"
#include "numpy_out.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

namespace {

constexpr int kFillScalar = 0, kFillAvx2 = 1, kFillAvx512 = 2;

// The generator with its outputs one at a time (the stream of _rng_next), and next_ln for next_hit.
struct PStream {
    Rng g;
    const LogTables* T;

    SDIM_FE_INLINE uint64_t next() { return g.next(); }

    SDIM_FE_INLINE uint64_t next_ln(double& l) {
        const uint64_t r = g.next();
        l = ln_fast(*T, skip_n(r));
        return r;
    }

    SDIM_FE_INLINE double unit() { return g.unit(); }
};

// The top bit of rotl(s * 5, 7) * 9 for the s of buf[0 .. 63], as bit i of the result.
SDIM_FE_INLINE uint64_t pack_scalar(const uint64_t* buf, int n) {
    uint64_t a = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t m = buf[i] * 5;
        const uint64_t out = ((m << 7) | (m >> 57)) * 9;
        a |= (out >> 63) << i;
    }
    return a;
}

#if SDIM_FE_X86
// pack_scalar for n = 64, four at a time: s * 5 = s + (s << 2) and y * 9 = y + (y << 3) mod 2**64.
SDIM_FE_TARGET("avx2")
uint64_t pack_avx2(const uint64_t* buf) {
    uint64_t a = 0;
    for (int i = 0; i < 64; i += 4) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
        const __m256i m = _mm256_add_epi64(s, _mm256_slli_epi64(s, 2));
        const __m256i y = _mm256_or_si256(_mm256_slli_epi64(m, 7), _mm256_srli_epi64(m, 57));
        const __m256i out = _mm256_add_epi64(y, _mm256_slli_epi64(y, 3));
        a |= static_cast<uint64_t>(_mm256_movemask_pd(_mm256_castsi256_pd(out))) << i;
    }
    return a;
}

SDIM_FE_TARGET("avx512f,avx512dq")
uint64_t pack_avx512(const uint64_t* buf) {
    const __m512i five = _mm512_set1_epi64(5), nine = _mm512_set1_epi64(9);
    uint64_t a = 0;
    for (int i = 0; i < 64; i += 8) {
        const __m512i s = _mm512_loadu_si512(buf + i);
        const __m512i out = _mm512_mullo_epi64(_mm512_rol_epi64(_mm512_mullo_epi64(s, five), 7), nine);
        a |= static_cast<uint64_t>(_mm512_movepi64_mask(out)) << i;
    }
    return a;
}
#endif

// _fill_planes at q = 2: the words lo[0 .. ceil(width / 64) - 1] get one output's top bit per
// shot, the lanes past the last shot 0.
SDIM_FE_INLINE void fill_bits(Rng& g, uint64_t* lo, int64_t width, int kind) {
    alignas(64) uint64_t buf[64];
    const int64_t nw = (width + 63) >> 6;
    for (int64_t w = 0; w < nw; ++w) {
        const int n = static_cast<int>(std::min<int64_t>(64, width - 64 * w));
        for (int i = 0; i < n; ++i) buf[i] = g.step();
#if SDIM_FE_X86
        if (n == 64 && kind == kFillAvx512) {
            lo[w] = pack_avx512(buf);
            continue;
        }
        if (n == 64 && kind == kFillAvx2) {
            lo[w] = pack_avx2(buf);
            continue;
        }
#endif
        lo[w] = pack_scalar(buf, n);
    }
}

// The maps state -> state after 64 * 2^j steps, j = 0 .. 6, as 64 tables (one per 4-bit nibble of
// the state) of the images of the 16 nibble values.
struct JumpTables {
    static constexpr int kPowers = 7;
    alignas(64) uint64_t t[kPowers][64][16][4];

    JumpTables() {
        uint64_t col[256][4];
        Rng g[256];
        for (int b = 0; b < 256; ++b) {
            uint64_t s[4] = {0, 0, 0, 0};
            s[b >> 6] = uint64_t{1} << (b & 63);
            g[b] = Rng{s[0], s[1], s[2], s[3]};
        }
        for (int j = 0; j < kPowers; ++j) {
            for (int b = 0; b < 256; ++b) {
                for (int i = 0; i < (j == 0 ? 64 : (64 << (j - 1))); ++i) g[b].step();
                col[b][0] = g[b].s0;
                col[b][1] = g[b].s1;
                col[b][2] = g[b].s2;
                col[b][3] = g[b].s3;
            }
            for (int p = 0; p < 64; ++p) {
                for (int v = 0; v < 16; ++v) {
                    uint64_t* o = t[j][p][v];
                    o[0] = o[1] = o[2] = o[3] = 0;
                    for (int i = 0; i < 4; ++i) {
                        if ((v >> i) & 1) {
                            for (int w = 0; w < 4; ++w) o[w] ^= col[4 * p + i][w];
                        }
                    }
                }
            }
        }
    }
};

const JumpTables& jump_tables() {
    static const JumpTables* tables = new JumpTables();
    return *tables;
}

#if SDIM_FE_X86
// The state 64 * 2^j steps after in (four words), as one vector.
SDIM_FE_TARGET("avx2")
SDIM_FE_INLINE __m256i jump(const JumpTables& J, int j, __m256i in) {
    alignas(32) uint64_t w[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(w), in);
    const uint64_t(*tab)[16][4] = J.t[j];
    __m256i a = _mm256_setzero_si256(), b = _mm256_setzero_si256();
    for (int q = 0; q < 4; ++q) {
        const uint64_t x = w[q];
        for (int p = 0; p < 16; p += 2) {
            a = _mm256_xor_si256(a, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab[16 * q + p][(x >> (4 * p)) & 15])));
            b = _mm256_xor_si256(
                b, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab[16 * q + p + 1][(x >> (4 * p + 4)) & 15])));
        }
    }
    return _mm256_xor_si256(a, b);
}

// The start states of 8 lanes, lane i 64 c i steps after g (c = 2^j0, j0 <= 4), as lanes s[w][i]
// of word w.
SDIM_FE_TARGET("avx2")
SDIM_FE_INLINE void lane_starts(const Rng& g, int j0, uint64_t (*s)[8]) {
    const JumpTables& J = jump_tables();
    alignas(32) uint64_t st[8][4];
    const __m256i l0 = _mm256_set_epi64x(static_cast<long long>(g.s3), static_cast<long long>(g.s2),
                                         static_cast<long long>(g.s1), static_cast<long long>(g.s0));
    const __m256i l4 = jump(J, j0 + 2, l0);
    const __m256i l2 = jump(J, j0 + 1, l0);
    const __m256i l6 = jump(J, j0 + 1, l4);
    const __m256i l1 = jump(J, j0, l0);
    const __m256i l5 = jump(J, j0, l4);
    const __m256i l3 = jump(J, j0, l2);
    const __m256i l7 = jump(J, j0, l6);
    const __m256i ls[8] = {l0, l1, l2, l3, l4, l5, l6, l7};
    for (int i = 0; i < 8; ++i) _mm256_store_si256(reinterpret_cast<__m256i*>(st[i]), ls[i]);
    for (int i = 0; i < 8; ++i) {
        for (int w = 0; w < 4; ++w) s[w][i] = st[i][w];
    }
}

// 8 c words of 64 outputs' top bits (c = 2^j0), word i into *dst[i], from 8 lanes 64 c steps
// apart; g ends 512 c steps on.
SDIM_FE_TARGET("avx512f")
void lanes_avx512(Rng& g, uint64_t* const* dst, int j0) {
    const int c = 1 << j0;
    alignas(64) uint64_t s[4][8];
    lane_starts(g, j0, s);
    __m512i s0 = _mm512_load_si512(s[0]), s1 = _mm512_load_si512(s[1]);
    __m512i s2 = _mm512_load_si512(s[2]), s3 = _mm512_load_si512(s[3]);
    const __m512i top = _mm512_set1_epi64(static_cast<long long>(uint64_t{1} << 63));
    alignas(64) uint64_t a[8];
    for (int w = 0; w < c; ++w) {
        __m512i acc = _mm512_setzero_si512();
        for (int i = 0; i < 64; ++i) {
            const __m512i mm = _mm512_add_epi64(s1, _mm512_slli_epi64(s1, 2));
            const __m512i y = _mm512_rol_epi64(mm, 7);
            const __m512i out = _mm512_add_epi64(y, _mm512_slli_epi64(y, 3));
            acc = _mm512_ternarylogic_epi64(_mm512_srli_epi64(acc, 1), out, top, 0xF8);  // a | (b & c)
            // The step, with the three-way XORs (0x96) of the old words.
            const __m512i t = _mm512_slli_epi64(s1, 17);
            const __m512i s3x = _mm512_xor_si512(s3, s1);
            const __m512i s1n = _mm512_ternarylogic_epi64(s1, s2, s0, 0x96);
            s2 = _mm512_ternarylogic_epi64(s2, s0, t, 0x96);
            s0 = _mm512_xor_si512(s0, s3x);
            s1 = s1n;
            s3 = _mm512_rol_epi64(s3x, 45);
        }
        _mm512_store_si512(a, acc);
        for (int i = 0; i < 8; ++i) *dst[i * c + w] = a[i];
    }
    _mm512_store_si512(s[0], s0);
    _mm512_store_si512(s[1], s1);
    _mm512_store_si512(s[2], s2);
    _mm512_store_si512(s[3], s3);
    g = Rng{s[0][7], s[1][7], s[2][7], s[3][7]};
}

#define SDIM_ROTL_AVX2(x, k) _mm256_or_si256(_mm256_slli_epi64((x), (k)), _mm256_srli_epi64((x), 64 - (k)))

// lanes_avx512 with two sets of four lanes.
SDIM_FE_TARGET("avx2")
void lanes_avx2(Rng& g, uint64_t* const* dst, int j0) {
    const int c = 1 << j0;
    alignas(64) uint64_t s[4][8];
    lane_starts(g, j0, s);
    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[0]));
    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[1]));
    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[2]));
    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[3]));
    __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[0] + 4));
    __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[1] + 4));
    __m256i b2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[2] + 4));
    __m256i b3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[3] + 4));
    const __m256i top = _mm256_set1_epi64x(static_cast<long long>(uint64_t{1} << 63));
    alignas(64) uint64_t a[8];
    for (int w = 0; w < c; ++w) {
        __m256i acc_a = _mm256_setzero_si256(), acc_b = _mm256_setzero_si256();
        for (int i = 0; i < 64; ++i) {
            __m256i mm = _mm256_add_epi64(a1, _mm256_slli_epi64(a1, 2));
            __m256i y = SDIM_ROTL_AVX2(mm, 7);
            __m256i out = _mm256_add_epi64(y, _mm256_slli_epi64(y, 3));
            acc_a = _mm256_or_si256(_mm256_srli_epi64(acc_a, 1), _mm256_and_si256(out, top));
            mm = _mm256_add_epi64(b1, _mm256_slli_epi64(b1, 2));
            y = SDIM_ROTL_AVX2(mm, 7);
            out = _mm256_add_epi64(y, _mm256_slli_epi64(y, 3));
            acc_b = _mm256_or_si256(_mm256_srli_epi64(acc_b, 1), _mm256_and_si256(out, top));
            const __m256i ta = _mm256_slli_epi64(a1, 17), tb = _mm256_slli_epi64(b1, 17);
            a2 = _mm256_xor_si256(a2, a0);
            b2 = _mm256_xor_si256(b2, b0);
            a3 = _mm256_xor_si256(a3, a1);
            b3 = _mm256_xor_si256(b3, b1);
            a1 = _mm256_xor_si256(a1, a2);
            b1 = _mm256_xor_si256(b1, b2);
            a0 = _mm256_xor_si256(a0, a3);
            b0 = _mm256_xor_si256(b0, b3);
            a2 = _mm256_xor_si256(a2, ta);
            b2 = _mm256_xor_si256(b2, tb);
            a3 = SDIM_ROTL_AVX2(a3, 45);
            b3 = SDIM_ROTL_AVX2(b3, 45);
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(a), acc_a);
        _mm256_store_si256(reinterpret_cast<__m256i*>(a + 4), acc_b);
        for (int i = 0; i < 8; ++i) *dst[i * c + w] = a[i];
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(s[0] + 4), b0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(s[1] + 4), b1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(s[2] + 4), b2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(s[3] + 4), b3);
    g = Rng{s[0][7], s[1][7], s[2][7], s[3][7]};
}
#undef SDIM_ROTL_AVX2
#endif

// Fill words waiting to be made in lanes (see the top of the file), in stream order: runs of
// 8 c words (c = 16, 8, 4 or 2) in lanes, and fewer than 16 one after the other.
struct LaneQueue {
    static constexpr int kMax = 128;
    uint64_t* dst[kMax];
    int n = 0;
    int kind = kFillScalar;

    SDIM_FE_INLINE void flush(Rng& g) {
        int i = 0;
#if SDIM_FE_X86
        while (n - i >= 16) {
            int j0 = 4;
            while ((8 << j0) > n - i) --j0;
            if (kind == kFillAvx512) {
                lanes_avx512(g, dst + i, j0);
            } else {
                lanes_avx2(g, dst + i, j0);
            }
            i += 8 << j0;
        }
#endif
        for (; i < n; ++i) fill_bits(g, dst[i], 64, kind);
        n = 0;
    }

    SDIM_FE_INLINE void push(Rng& g, uint64_t* w) {
        dst[n++] = w;
        if (n == kMax) flush(g);
    }
};

SDIM_FE_INLINE int64_t make_event(int64_t k, int64_t s, int64_t x1, int64_t z1, int64_t x2, int64_t z2) {
    return (k << 24) | (s << 8) | x1 | (z1 << 2) | (x2 << 4) | (z2 << 6);
}

// Transposes a 64 x 64 bit matrix in place: bit j of t[i] <-> bit i of t[j].
SDIM_FE_INLINE void transpose64(uint64_t* t) {
    uint64_t m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j) {
        for (int k = 0; k < 64; k += 2 * j) {
            for (int i = k; i < k + j; ++i) {
                const uint64_t x = ((t[i] >> j) ^ t[i + j]) & m;
                t[i] ^= x << j;
                t[i + j] ^= x;
            }
        }
    }
}

// Bit i of byte b as byte i of the result.
struct SpreadTable {
    uint64_t v[256];
    SpreadTable() {
        for (int b = 0; b < 256; ++b) {
            uint64_t x = 0;
            for (int i = 0; i < 8; ++i) x |= static_cast<uint64_t>((b >> i) & 1) << (8 * i);
            v[b] = x;
        }
    }
};

const SpreadTable kSpread;

// Bits 0 .. n - 1 of v as the bytes out[0 .. n - 1] (0 or 1).
SDIM_FE_INLINE void spread_scalar(uint64_t v, uint8_t* out, int n) {
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        const uint64_t x = kSpread.v[(v >> k) & 0xFF];
        std::memcpy(out + k, &x, 8);
    }
    for (; k < n; ++k) out[k] = static_cast<uint8_t>((v >> k) & 1);
}

#if SDIM_FE_X86
bool has_avx512bw_fp() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool yes = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    return yes;
#else
    return false;
#endif
}

SDIM_FE_TARGET("avx512f,avx512bw")
void spread_avx512(uint64_t v, uint8_t* out, int n) {
    const __mmask64 keep = n == 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1;
    _mm512_mask_storeu_epi8(out, keep, _mm512_maskz_mov_epi8(v, _mm512_set1_epi8(1)));
}
#endif

// frame_packed.write at q = 2 into uint8 rows: out[s, c] = bit s % 64 of lo[c, s // 64] XOR
// flip[c] (one value per byte), or bit_packed, bit c % 8 of out[s, c // 8] that value and the bits
// past the last column 0; for s < shots.
void write2(const uint64_t* lo, int64_t ncols, int64_t lo_words, const int64_t* flip, int64_t shots, uint8_t* out,
            int64_t row_bytes, bool bit_packed, bool wide) {
    alignas(64) uint64_t tile[64];
    const int64_t nwords = (shots + 63) >> 6;
    // Words in groups of 4 (256 shots): each tile of columns reads the group's words of its rows,
    // which share their cache lines, while the rows written stay few (measured fastest).
    for (int64_t w0 = 0; w0 < nwords; w0 += 4) {
        const int64_t w1 = std::min<int64_t>(w0 + 4, nwords);
        for (int64_t c0 = 0; c0 < ncols; c0 += 64) {
            const int nc = static_cast<int>(std::min<int64_t>(64, ncols - c0));
            for (int64_t w = w0; w < w1; ++w) {
                const int64_t s0 = 64 * w;
                const int ns = static_cast<int>(std::min<int64_t>(64, shots - s0));
                for (int i = 0; i < nc; ++i) {
                    tile[i] = lo[(c0 + i) * lo_words + w] ^ (flip[c0 + i] ? ~uint64_t{0} : 0);
                }
                for (int i = nc; i < 64; ++i) tile[i] = 0;
                transpose64(tile);
                if (bit_packed) {
                    const int64_t b0 = c0 >> 3;
                    const int nb = static_cast<int>(std::min<int64_t>(8, row_bytes - b0));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                    if (nb == 8) {
                        for (int s = 0; s < ns; ++s) std::memcpy(out + (s0 + s) * row_bytes + b0, &tile[s], 8);
                        continue;
                    }
#endif
                    for (int s = 0; s < ns; ++s) {
                        uint8_t* row = out + (s0 + s) * row_bytes + b0;
                        const uint64_t v = tile[s];
                        for (int k = 0; k < nb; ++k) row[k] = static_cast<uint8_t>(v >> (8 * k));
                    }
                    continue;
                }
#if SDIM_FE_X86
                if (wide) {
                    for (int s = 0; s < ns; ++s) spread_avx512(tile[s], out + (s0 + s) * row_bytes + c0, nc);
                    continue;
                }
#endif
                for (int s = 0; s < ns; ++s) spread_scalar(tile[s], out + (s0 + s) * row_bytes + c0, nc);
            }
        }
    }
}

struct ApplyOps;

// --------------------------------------------------------------------------
// The chain stream of sdim.frame_chain (see there), as the packed draw pass at q = 2 draws it.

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

struct ChainGroup {
    int64_t m0 = 0, n = 0;
    int mode = 0, typ = 0, coords = 0, kind = 0;
    uint64_t nout = 1, rej = 0;
    uint8_t outcome[16] = {};
    double lk = 0.0, inv = 0.0;
    int64_t toff = 0, tsize = 0, coff = 0;
};

class PackedDraw2 {
public:
    using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64M = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U8 = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64W = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64W = nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64W2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    // The arguments of the constructor as plain arrays (pointer and length each).
    struct Raw {
        const uint8_t* draw_fill;
        const int64_t* draw_arg;
        size_t n_entries;
        const int64_t *kinds, *modes, *cdf_offset, *table_offset, *table_size;
        const double* log_q;
        size_t g, n_kinds_check[5];
        const double* cdf_data;
        size_t n_cdf;
        int64_t cdf_len;
        const double* table_cdf;
        size_t n_table_cdf;
        const int64_t* table_exponents;
        size_t n_table_exp, table_exp_cols;
        const double *ln_c, *inv_c, *ln_c_lo, *inv_k_hi, *inv_k_lo;
        size_t n_ln_c, n_inv_c, n_ln_c_lo, n_inv_k_hi, n_inv_k_lo;
        double ln2, ln2_lo;
    };

    PackedDraw2(U8 draw_fill, I64 draw_arg, I64 kinds, I64 modes, F64 log_q, I64 cdf_offset, F64 cdf_data,
                int64_t cdf_len, I64 table_offset, I64 table_size, F64 table_cdf, I64M table_exponents, F64 ln_c,
                F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo, double ln2, double ln2_lo, const std::string& isa)
        : PackedDraw2(Raw{draw_fill.data(), draw_arg.data(), draw_arg.shape(0), kinds.data(), modes.data(),
                          cdf_offset.data(), table_offset.data(), table_size.data(), log_q.data(), kinds.shape(0),
                          {modes.shape(0), log_q.shape(0), cdf_offset.shape(0), table_offset.shape(0),
                           table_size.shape(0)},
                          cdf_data.data(), cdf_data.shape(0), cdf_len, table_cdf.data(), table_cdf.shape(0),
                          table_exponents.data(), table_exponents.shape(0), table_exponents.shape(1), ln_c.data(),
                          inv_c.data(), ln_c_lo.data(), inv_k_hi.data(), inv_k_lo.data(), ln_c.shape(0),
                          inv_c.shape(0), ln_c_lo.shape(0), inv_k_hi.shape(0), inv_k_lo.shape(0), ln2, ln2_lo},
                      isa, draw_fill.shape(0)) {}

    PackedDraw2(const Raw& r, const std::string& isa, size_t n_fill, bool chain_only = false)
        : chain_only_(chain_only), num_kinds_(r.g), cdf_len_(r.cdf_len) {
        const size_t g = r.g;
        if (r.n_entries != n_fill || r.n_kinds_check[0] != g || r.n_kinds_check[1] != g ||
            r.n_kinds_check[2] != g || r.n_kinds_check[3] != g || r.n_kinds_check[4] != g ||
            r.table_exp_cols != 4 || r.n_ln_c != 256 || r.n_inv_c != 256 ||
            r.n_ln_c_lo != 256 || r.n_inv_k_hi != 12 || r.n_inv_k_lo != 12) {
            throw nb::value_error("PackedDraw2: inconsistent arguments");
        }
        std::memcpy(T_.ln_c, r.ln_c, sizeof(T_.ln_c));
        std::memcpy(T_.inv_c, r.inv_c, sizeof(T_.inv_c));
        std::memcpy(T_.ln_c_lo, r.ln_c_lo, sizeof(T_.ln_c_lo));
        std::memcpy(T_.inv_k_hi, r.inv_k_hi, sizeof(T_.inv_k_hi));
        std::memcpy(T_.inv_k_lo, r.inv_k_lo, sizeof(T_.inv_k_lo));
        T_.ln2 = r.ln2;
        T_.ln2_lo = r.ln2_lo;
        Isa chosen;
        if (!isa_from_name(isa, chosen) || !isa_supported(chosen)) {
            throw nb::value_error("PackedDraw2: unsupported instruction set");
        }
        fill_kind_ = chosen == Isa::avx512 ? kFillAvx512 : (chosen == Isa::avx2 ? kFillAvx2 : kFillScalar);
        draw_fill_.assign(r.draw_fill, r.draw_fill + n_fill);
        draw_arg_.assign(r.draw_arg, r.draw_arg + r.n_entries);
        // walk_chain reads these parameters from ChainGroup, not from per-gate arrays.
        if (!chain_only_) {
            kinds_.assign(r.kinds, r.kinds + g);
            modes_.assign(r.modes, r.modes + g);
            lk_.assign(r.log_q, r.log_q + g);
            inv_.resize(g);
            for (size_t k = 0; k < g; ++k) inv_[k] = 1.0 / lk_[k];
            cdf_offset_.assign(r.cdf_offset, r.cdf_offset + g);
            table_offset_.assign(r.table_offset, r.table_offset + g);
            table_size_.assign(r.table_size, r.table_size + g);
        }
        cdf_data_.assign(r.cdf_data, r.cdf_data + r.n_cdf);
        table_cdf_.assign(r.table_cdf, r.table_cdf + r.n_table_cdf);
        table_exp_.assign(r.table_exponents, r.table_exponents + 4 * r.n_table_exp);
        for (size_t e = 0; e < draw_arg_.size(); ++e) {
            const int64_t k = draw_arg_[e];
            if (k < 0 || (!draw_fill_[e] && static_cast<size_t>(k) >= g)) {
                throw nb::value_error("PackedDraw2: a draw entry is out of range");
            }
            if (!draw_fill_[e]) ++noise_entries_;
            else max_fill_arg_ = std::max(max_fill_arg_, k);
            if (!chain_only_ && !draw_fill_[e] && modes_[k] == kGeometric) geometric_.push_back(k);
        }
        // The table or distribution of each gate a noise entry draws, as EventRunner checks them
        // (each test keeps its operands in range): run reads a per-shot gate's cdf_len entries at
        // cdf_offset, and draw_pauli the table of a firing table gate.
        // The input buffer can be contiguous but unaligned. No borrowed pointer survives construction.
        auto read = [](const int64_t* p, int64_t i) {
            int64_t value;
            std::memcpy(&value, reinterpret_cast<const char*>(p) + sizeof(value) * i, sizeof(value));
            return value;
        };
        for (size_t e = 0; e < draw_arg_.size(); ++e) {
            if (draw_fill_[e]) continue;
            const int64_t k = draw_arg_[e], kind = read(r.kinds, k), mode = read(r.modes, k);
            if (mode == kNever) continue;
            if (mode == kPerShot) {
                const int64_t offset = read(r.cdf_offset, k);
                if (cdf_len_ < 1 || offset < 0 || offset > static_cast<int64_t>(cdf_data_.size()) - cdf_len_) {
                    throw nb::value_error("PackedDraw2: a gate's distribution is out of range");
                }
            } else if (kind == kPauliTable || kind == kPauliClass) {
                const int64_t off = read(r.table_offset, k), size = read(r.table_size, k);
                if (off < 0 || size < 1 || off > static_cast<int64_t>(table_cdf_.size()) - size ||
                    off > static_cast<int64_t>(r.n_table_exp) - size) {
                    throw nb::value_error("PackedDraw2: a gate's table is out of range");
                }
            }
        }
    }

    // _packed_draw at q = 2, with the same arguments and result (see there).
    std::tuple<int64_t, int64_t, int64_t> draw(int64_t block, int64_t col0, int64_t end, int64_t e_start,
                                               int64_t cap, int64_t shots, I64W next_hit, U64W rng, U64W2 fill_lo,
                                               I64W events) {
        if (chain_only_) throw nb::value_error("PackedDraw2.draw: chain-only drawer");
        if (rng.shape(0) != 4 || next_hit.shape(0) != kinds_.size() || block < 64 || (block & 63) ||
            end - col0 > static_cast<int64_t>(fill_lo.shape(1)) * 64 ||
            col0 < 0 || end < col0 || e_start < 0 || cap < 0 ||
            // An event keeps its shot in 16 bits.
            end - col0 > 65536 ||
            // A noise entry draws at most one event per shot, and a pass stops once it reaches cap.
            !events_fit(static_cast<int64_t>(events.shape(0)), cap, block, end - col0)) {
            throw nb::value_error("PackedDraw2.draw: inconsistent arguments");
        }
        if (!fills_below(fill_lo.shape(0))) throw nb::value_error("PackedDraw2.draw: a fill slot is out of range");
        if (!hits_from(next_hit.data(), col0)) throw nb::value_error("PackedDraw2.draw: a gate's next hit is before col0");
        nb::gil_scoped_release release;
        return draw_raw(block, col0, end, e_start, cap, shots, next_hit.data(), rng.data(), fill_lo.data(),
                        static_cast<int64_t>(fill_lo.shape(1)), events.data());
    }

    // draw on checked arguments (fill_lo of fw words per row), without the GIL.
    std::tuple<int64_t, int64_t, int64_t> draw_raw(int64_t block, int64_t col0, int64_t end, int64_t e_start,
                                                   int64_t cap, int64_t shots, int64_t* hits, uint64_t* st,
                                                   uint64_t* fills, int64_t fw, int64_t* ev) {
        PStream rs{Rng{st[0], st[1], st[2], st[3]}, &T_};
        const int64_t n_entries = static_cast<int64_t>(draw_arg_.size());
        auto result = run(rs, block, col0, end, e_start, cap, shots, hits, fills, fw, ev, n_entries);
        st[0] = rs.g.s0;
        st[1] = rs.g.s1;
        st[2] = rs.g.s2;
        st[3] = rs.g.s3;
        return result;
    }

    size_t num_kinds() const { return num_kinds_; }
    bool chain_only() const { return chain_only_; }
    size_t num_entries() const { return draw_arg_.size(); }
    int64_t noise_entries() const { return noise_entries_; }
    // Whether every fill entry's slot is below `rows` (the check of draw).
    bool fills_below(size_t rows) const { return max_fill_arg_ < static_cast<int64_t>(rows); }
    // Whether `events` entries hold a pass over `width` shots that stops at cap (cap >= 0, block >= 64):
    // at least min(cap + block, noise entries * width), without forming cap + block.
    bool events_fit(int64_t events, int64_t cap, int64_t block, int64_t width) const {
        return events >= noise_entries_ * width || cap <= events - block;
    }
    // Whether the next hit of every geometric gate a noise entry draws is col0 or later (the check
    // of draw: each pass leaves them at its end or past it, and a hit before col0 has no row).
    bool hits_from(const int64_t* hits, int64_t col0) const {
        if (chain_) return true;
        for (int64_t k : geometric_)
            if (hits[k] < col0) return false;
        return true;
    }
    // packed_run2's ops of the last plan and layout it ran (see ApplyOps), or null.  The drawer can
    // be shared between threads (a stream's memo), so these hold a lock; the GIL is held, so the
    // one a replacement drops goes (its references with it) after the lock, with the GIL.
    std::shared_ptr<const ApplyOps> apply_ops() const {
        std::lock_guard<std::mutex> hold(apply_mu_);
        return apply_ops_;
    }
    void set_apply_ops(std::shared_ptr<const ApplyOps> ops) {
        std::lock_guard<std::mutex> hold(apply_mu_);
        apply_ops_.swap(ops);
    }

    // Draws the chain stream of sdim.frame_chain instead, with the groups of frame_chain.Groups
    // (the noise of every gate, in groups); the drawer's tables and distributions stay those of
    // its constructor.  Once only, before the drawer is shared.
    void set_chain(I64 start, I64 gate, I64 mode, I64 typ, I64 coords, I64 kind, F64 lq, I64 toff, I64 tsize,
                   I64 coff) {
        const size_t ng = mode.shape(0);
        if (chain_ || start.shape(0) != ng + 1 || typ.shape(0) != ng || coords.shape(0) != ng || kind.shape(0) != ng ||
            lq.shape(0) != ng || toff.shape(0) != ng || tsize.shape(0) != ng || coff.shape(0) != ng ||
            start.data()[0] != 0 || start.data()[ng] != static_cast<int64_t>(gate.shape(0))) {
            throw nb::value_error("PackedDraw2.set_chain: inconsistent groups");
        }
        const int64_t g = static_cast<int64_t>(num_kinds());
        chain_gate_.assign(gate.data(), gate.data() + gate.shape(0));
        for (int64_t k : chain_gate_) {
            if (k < 0 || k >= g || k >= (int64_t{1} << 39)) throw nb::value_error("PackedDraw2.set_chain: a gate is out of range");
        }
        std::vector<ChainGroup> groups;
        for (size_t gi = 0; gi < ng; ++gi) {
            ChainGroup G;
            G.m0 = start.data()[gi];
            G.n = start.data()[gi + 1] - G.m0;
            G.mode = static_cast<int>(mode.data()[gi]);
            G.typ = static_cast<int>(typ.data()[gi]);
            G.coords = static_cast<int>(coords.data()[gi]);
            G.kind = static_cast<int>(kind.data()[gi]);
            G.lk = lq.data()[gi];
            G.inv = 1.0 / G.lk;
            G.toff = toff.data()[gi];
            G.tsize = tsize.data()[gi];
            G.coff = coff.data()[gi];
            if (G.n < 0 || G.coords < 1 || G.coords > 15 || G.typ < 0 || G.typ > 2 ||
                (G.mode != kAlways && G.mode != kGeometric && G.mode != kPerShot) ||
                (G.mode == kPerShot) != (G.typ == 2)) {
                throw nb::value_error("PackedDraw2.set_chain: inconsistent groups");
            }
            if (G.typ == 1 && (G.toff < 0 || G.tsize < 1 || G.toff > static_cast<int64_t>(table_cdf_.size()) - G.tsize ||
                               G.toff > static_cast<int64_t>(table_exp_.size() / 4) - G.tsize)) {
                throw nb::value_error("PackedDraw2.set_chain: a table is out of range");
            }
            if (G.typ == 2 && (cdf_len_ != 16 || G.coff < 0 ||
                               G.coff > static_cast<int64_t>(cdf_data_.size()) - cdf_len_)) {
                throw nb::value_error("PackedDraw2.set_chain: a distribution is out of range");
            }
            // Expand subgroup bits into the two-bit fields of make_event once per group.
            G.nout = (1u << std::popcount(static_cast<unsigned>(G.coords))) - 1;
            for (unsigned v = 1; v <= G.nout; ++v) {
                int b = 0;
                for (int j = 0; j < 4; ++j) {
                    if ((G.coords >> j) & 1) G.outcome[v] |= ((v >> b++) & 1) << (2 * j);
                }
            }
            G.rej = 2048 % G.nout;
            groups.push_back(G);
        }
        chain_groups_ = std::move(groups);
        chain_ = true;
    }

    bool chain() const { return chain_; }

    // The draw pass on the chain stream of `seed`: the blocks from col0 (to end, or to the first
    // block after col0 that would take the events past cap) draw their fills into `fills` (fw words
    // per row, the super-block's from col0) and append their events to ev.  Returns the end of the
    // last block drawn.
    int64_t draw_chain(int64_t block, int64_t col0, int64_t end, int64_t cap, int64_t shots, uint64_t seed,
                       uint64_t* fills, int64_t fw, std::vector<int64_t>& ev) const {
        ev.clear();
        int64_t b0 = col0;
        while (b0 < end) {
            const int64_t width = std::min(block, shots - b0);
            const int64_t woff = (b0 - col0) >> 6;
            const size_t n_block = ev.size();
            uint64_t words[4];
            const uint64_t base = seed + 4 * static_cast<uint64_t>(b0 / block) * kChainGolden;
            for (int j = 0; j < 4; ++j) words[j] = chain_mix(base + static_cast<uint64_t>(j + 1) * kChainGolden);
            Rng fg = chain_generator(words, 0);
            const bool lanes = fill_kind_ != kFillScalar && (width & 63) == 0;
            const int64_t nw = width >> 6;
            LaneQueue queue;
            queue.kind = fill_kind_;
            for (size_t e = 0; e < draw_arg_.size(); ++e) {
                if (!draw_fill_[e]) continue;
                uint64_t* row = fills + draw_arg_[e] * fw + woff;
                if (lanes) {
                    for (int64_t w = 0; w < nw; ++w) queue.push(fg, row + w);
                } else {
                    fill_bits(fg, row, width, fill_kind_);
                }
            }
            queue.flush(fg);
            const int64_t s0 = b0 - col0;
            for (size_t gi = 0; gi < chain_groups_.size(); ++gi) {
                const ChainGroup& G = chain_groups_[gi];
                Rng lanes4[4];
                for (int i = 0; i < 4; ++i) lanes4[i] = chain_generator(words, 5 * gi + i + 1);
                Rng aux = chain_generator(words, 5 * gi + 5);
                walk_chain(G, lanes4, aux, width, [&](int64_t j, int64_t s, int64_t bits) {
                    ev.push_back((chain_gate_[G.m0 + j] << 24) | ((s0 + s) << 8) | bits);
                });
            }
            if (static_cast<int64_t>(ev.size()) > cap && b0 > col0) {
                ev.resize(n_block);
                return b0;
            }
            b0 += width;
        }
        return b0;
    }

private:
    // The Pauli of a firing gate at q = 2 (_draw_pauli).
    SDIM_FE_INLINE void draw_pauli(PStream& rs, int64_t k, int64_t& x1, int64_t& z1, int64_t& x2, int64_t& z2) {
        const int64_t kind = kinds_[k];
        x1 = z1 = x2 = z2 = 0;
        if (kind == kN1D) {
            const int64_t r = 1 + rs.g.below(3);
            x1 = r & 1;
            z1 = r >> 1;
        } else if (kind == kN1F) {
            x1 = 1 + rs.g.below(1);
        } else if (kind == kN1P) {
            z1 = 1 + rs.g.below(1);
        } else if (kind == kPauliTable || kind == kPauliClass) {
            const double u = rs.unit();
            int64_t lo = table_offset_[k];
            int64_t hi = table_offset_[k] + table_size_[k] - 1;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if (table_cdf_[mid] > u) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const int64_t* row = table_exp_.data() + 4 * lo;
            x1 = row[0];
            z1 = row[1];
            x2 = row[2];
            z2 = row[3];
            if (kind == kPauliClass) {
                if (x1 != 0) x1 = 1 + rs.g.below(1);
                if (z1 != 0) z1 = 1 + rs.g.below(1);
                if (x2 != 0) x2 = 1 + rs.g.below(1);
                if (z2 != 0) z2 = 1 + rs.g.below(1);
            }
        } else {
            do {
                x1 = rs.g.below(2);
                z1 = rs.g.below(2);
                x2 = rs.g.below(2);
                z2 = rs.g.below(2);
            } while (x1 == 0 && z1 == 0 && x2 == 0 && z2 == 0);
        }
    }

    std::tuple<int64_t, int64_t, int64_t> run(PStream& rs, int64_t block, int64_t col0, int64_t end,
                                              int64_t e_start, int64_t cap, int64_t shots, int64_t* hits,
                                              uint64_t* fills, int64_t fw, int64_t* ev, int64_t n_entries) {
        int64_t n = 0;
        int64_t b0 = col0;
        int64_t e0 = e_start;
        while (b0 < end) {
            const int64_t width = std::min(block, end - b0);
            const int64_t bend = b0 + width;
            const int64_t woff = (b0 - col0) >> 6;
            const int64_t n_block = n;
            const Rng saved = rs.g;
            const bool lanes = fill_kind_ != kFillScalar && (width & 63) == 0;
            const int64_t nw = width >> 6;
            LaneQueue queue;
            queue.kind = fill_kind_;
            for (int64_t e = e0; e < n_entries; ++e) {
                const int64_t k = draw_arg_[e];
                if (draw_fill_[e]) {
                    if (lanes) {
                        uint64_t* row = fills + k * fw + woff;
                        for (int64_t w = 0; w < nw; ++w) queue.push(rs.g, row + w);
                    } else {
                        fill_bits(rs.g, fills + k * fw + woff, width, fill_kind_);
                    }
                    continue;
                }
                const int64_t mode = modes_[k];
                if (mode == kGeometric) {
                    if (hits[k] >= bend) continue;
                } else if (mode == kNever) {
                    continue;
                }
                queue.flush(rs.g);
                if (mode == kPerShot) {
                    const int64_t off = cdf_offset_[k];
                    const double first = cdf_data_[off];
                    for (int64_t s = 0; s < width; ++s) {
                        const double u = rs.unit();
                        if (u < first) continue;
                        int64_t lo = 1;
                        int64_t hi = cdf_len_ - 1;
                        while (lo < hi) {
                            const int64_t mid = (lo + hi) / 2;
                            if (cdf_data_[off + mid] > u) {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        ev[n++] = make_event(k, b0 - col0 + s, lo >> 3, (lo >> 2) & 1, (lo >> 1) & 1, lo & 1);
                    }
                } else {
                    const bool geometric = mode == kGeometric;
                    int64_t h = geometric ? hits[k] : b0;
                    while (h < bend) {
                        int64_t x1, z1, x2, z2;
                        draw_pauli(rs, k, x1, z1, x2, z2);
                        ev[n++] = make_event(k, h - col0, x1, z1, x2, z2);
                        if (geometric) {
                            h = next_hit(rs, T_, lk_.data() + k, inv_[k], h, shots);
                        } else {
                            h += 1;
                        }
                    }
                    if (geometric) hits[k] = h;
                }
                if (n >= cap) {
                    if (b0 > col0) {
                        rs.g = saved;
                        // Backwards, so each geometric gate ends at its first event of the block.
                        for (int64_t i = n - 1; i >= n_block; --i) {
                            const int64_t kk = ev[i] >> 24;
                            if (modes_[kk] == kGeometric) hits[kk] = col0 + ((ev[i] >> 8) & 0xFFFF);
                        }
                        return {n_block, b0, 0};
                    }
                    if (e + 1 < n_entries) return {n, col0, e + 1};
                }
            }
            queue.flush(rs.g);
            b0 = bend;
            if (e_start > 0 || n >= cap) break;
            e0 = 0;
        }
        return {n, b0, 0};
    }

    // The events of a group in a block of `width` shots (sdim.frame_chain.walk_group at q = 2):
    // emit(j, s, bits) for its mechanism j on shot s with packed exponents.
    template <class Emit>
    void walk_chain(const ChainGroup& G, Rng* lanes, Rng& aux, int64_t width, Emit&& emit) const {
        const int64_t npos = G.n * width;
        auto row = [&]() {
            const double u = aux.unit();
            int64_t lo = G.toff, hi = G.toff + G.tsize - 1;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if (table_cdf_[mid] > u) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const int64_t* x = table_exp_.data() + 4 * lo;
            // A class's 1 + below(1) is 1, with no draw.
            int64_t e[4];
            for (int j = 0; j < 4; ++j) e[j] = G.kind == kPauliClass ? (x[j] != 0) : (x[j] & 1);
            return make_event(0, 0, e[0], e[1], e[2], e[3]);
        };
        if (G.mode == kGeometric) {
            const auto w = static_cast<uint64_t>(width);
            const int shift = std::countr_zero(w);
            int64_t x = -1;
            // Skip lanes are local to this block and group. Look ahead without advancing aux.
            int batch = 16;
            alignas(64) uint64_t raw[64];
            alignas(64) double ln[64];
            int i = batch;
            while (true) {
                if (i == batch) {
                    if (x >= 0) batch = 64;
                    for (int k = 0; k < batch; k += 4) {
                        raw[k] = lanes[0].next();
                        raw[k + 1] = lanes[1].next();
                        raw[k + 2] = lanes[2].next();
                        raw[k + 3] = lanes[3].next();
                    }
#if SDIM_FE_X86
                    if (fill_kind_ != kFillScalar) {
                        ln_batch_avx2(T_, raw, ln, batch);
                    } else
#endif
                    {
                        for (int k = 0; k < batch; ++k) ln[k] = ln_fast(T_, skip_n(raw[k]));
                    }
                    i = 0;
                }
                const uint64_t r = raw[i];
                const int64_t room = npos - 1 - x;
                const double l = ln[i++];
                const double xx = l * G.inv;
                const double delta = (xx + (G.inv < 0 ? -G.inv : G.inv)) * kMargin;
                if (xx - delta >= static_cast<double>(room)) return;
                int64_t gi = static_cast<int64_t>(xx);
                const double f = static_cast<double>(gi);
                if (SDIM_FE_UNLIKELY(!(xx - f > delta && (f + 1.0) - xx > delta))) {
                    const double gap = skip_exact(T_, skip_n(r), G.lk);
                    if (gap >= static_cast<double>(room)) return;
                    gi = static_cast<int64_t>(gap);
                } else if (gi >= room) {
                    return;
                }
                x += 1 + gi;
                int64_t bits;
                if (G.typ == 0) {
                    uint64_t v = 1;
                    if (G.nout > 1) {
                        const uint64_t m = (r & 2047) * G.nout;
                        v = (m & 2047) >= G.rej ? (m >> 11) + 1 : static_cast<uint64_t>(aux.below(G.nout)) + 1;
                    }
                    bits = G.outcome[v];
                } else {
                    bits = row();
                }
                const int64_t j = std::has_single_bit(w) ? x >> shift : x / width;
                emit(j, x - j * width, bits);
            }
        }
        if (G.typ == 2) {
            const double* cdf = cdf_data_.data() + G.coff;
            for (int64_t x = 0; x < npos; ++x) {
                const double u = aux.unit();
                if (u < cdf[0]) continue;
                int64_t lo = 1, hi = cdf_len_ - 1;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (cdf[mid] > u) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                const int64_t j = x / width;
                emit(j, x - j * width, make_event(0, 0, lo >> 3, (lo >> 2) & 1, (lo >> 1) & 1, lo & 1));
            }
            return;
        }
        for (int64_t x = 0; x < npos; ++x) {
            const int64_t bits = G.typ == 0 ? G.outcome[G.nout > 1 ? aux.below(G.nout) + 1 : 1] : row();
            const int64_t j = x / width;
            emit(j, x - j * width, bits);
        }
    }

    bool chain_ = false;
    bool chain_only_;
    size_t num_kinds_;
    std::vector<ChainGroup> chain_groups_;
    std::vector<int64_t> chain_gate_;
    LogTables T_{};
    int fill_kind_ = kFillScalar;
    int64_t cdf_len_ = 0;
    int64_t noise_entries_ = 0;
    int64_t max_fill_arg_ = -1;   // the largest fill entry's slot, -1 without one
    std::vector<int64_t> geometric_;   // the gate of each noise entry of a geometric gate
    mutable std::mutex apply_mu_;
    std::shared_ptr<const ApplyOps> apply_ops_;
    std::vector<uint8_t> draw_fill_;
    std::vector<int64_t> draw_arg_, kinds_, modes_, cdf_offset_, table_offset_, table_size_, table_exp_;
    std::vector<double> lk_, inv_, cdf_data_, table_cdf_;
};


// The fields of a NumPy array that a view reads (the start of PyArrayObject_fields, the same in
// NumPy 1 and 2), trusted once fast_layout() has checked them on an array it made.
struct ArrayFields {
    PyObject_HEAD
    char* data;
    int nd;
    Py_ssize_t* dimensions;
    Py_ssize_t* strides;
    PyObject* base;
    PyObject* descr;
    int flags;
};

inline bool fast_layout() {
    static const int checked = [] {
        auto& np = numpy_out_detail::numpy();
        if (!np.ok() || np.new_from_descr == nullptr) return 0;
        const Py_ssize_t dims[2] = {3, 2};
        Py_INCREF(np.i64);
        PyObject* array = np.new_from_descr(np.array_type, np.i64, 2, dims, nullptr, nullptr, 0, nullptr);
        if (array == nullptr) {
            PyErr_Clear();
            return 0;
        }
        const auto* f = reinterpret_cast<const ArrayFields*>(array);
        Py_buffer view;
        bool good = PyObject_GetBuffer(array, &view, PyBUF_C_CONTIGUOUS) == 0;
        if (good) {
            good = f->data == view.buf && f->nd == 2 && f->dimensions[0] == 3 && f->dimensions[1] == 2 &&
                   f->strides[0] == 16 && f->strides[1] == 8 && f->descr == np.i64 && (f->flags & 0x0501) == 0x0501;
            PyBuffer_Release(&view);
        }
        PyErr_Clear();
        Py_DECREF(array);
        return good ? 1 : 0;
    }();
    return checked == 1;
}

// A C-contiguous array of `ndim` dimensions of native int64 ('q'), uint64 ('Q'), binary64 ('d')
// or bool ('?') items, held until the view goes; false for anything else.  An exact ndarray of
// the canonical dtype is read directly, anything else through the buffer protocol.
struct HeldView {
    Py_buffer b{};
    bool held = false;
    void* data = nullptr;
    Py_ssize_t shape[2] = {0, 0};
    nb::object keep;   // the array read directly, held as the buffer protocol would hold it
    ~HeldView() {
        if (held) PyBuffer_Release(&b);
    }
    bool take(PyObject* o, char kind, int ndim, bool writable = false) {
        if (fast_layout()) {
            auto& np = numpy_out_detail::numpy();
            if (Py_TYPE(o) == np.array_type) {
                const auto* f = reinterpret_cast<const ArrayFields*>(o);
                PyObject* want = kind == 'q' ? np.i64 : kind == 'Q' ? np.u64 : kind == 'd' ? np.f64 : np.boolean;
                // C-contiguous and aligned, and writeable when asked.
                const int need = 0x0101 | (writable ? 0x0400 : 0);
                if (f->descr == want && f->nd == ndim && (f->flags & need) == need) {
                    data = f->data;
                    for (int i = 0; i < ndim; ++i) shape[i] = f->dimensions[i];
                    keep = nb::borrow(o);
                    return true;
                }
            }
        }
        if (PyObject_GetBuffer(o, &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) != 0) {
            PyErr_Clear();
            return false;
        }
        held = true;
        const char* f = b.format == nullptr ? "B" : b.format;
        if (*f == '@' || *f == '=') ++f;
        const bool ok_kind = kind == 'q' ? (b.itemsize == 8 && (f[0] == 'q' || f[0] == 'l') && f[1] == 0)
                           : kind == 'Q' ? (b.itemsize == 8 && (f[0] == 'Q' || f[0] == 'L') && f[1] == 0)
                           : kind == 'd' ? (b.itemsize == 8 && f[0] == 'd' && f[1] == 0)
                                         : (b.itemsize == 1 && f[0] == '?' && f[1] == 0);
        if (!ok_kind || b.ndim != ndim) return false;
        data = b.buf;
        for (int i = 0; i < ndim; ++i) shape[i] = b.shape[i];
        return true;
    }
    size_t n(int axis = 0) const { return static_cast<size_t>(shape[axis]); }
    template <typename T>
    const T* p() const { return static_cast<const T*>(data); }
    template <typename T>
    T* w() const { return static_cast<T*>(data); }
};

// An attribute of `o`, or a null object (no error set) where it is missing.  `name` is a string
// literal, whose interned str is made once (with the GIL held, as every call here is).
nb::object attr_of(PyObject* o, const char* name) {
    static std::vector<std::pair<const char*, PyObject*>> names;
    PyObject* key = nullptr;
    for (const auto& entry : names)
        if (entry.first == name) key = entry.second;
    if (key == nullptr) {
        key = PyUnicode_InternFromString(name);
        if (key == nullptr) {
            PyErr_Clear();
            return nb::object();
        }
        names.emplace_back(name, key);
    }
    PyObject* a = PyObject_GetAttr(o, key);
    if (a == nullptr) PyErr_Clear();
    return nb::steal(a);
}

// sdim.frame_packed.PackedFrameShots._drawer's PackedDraw2 from the stream, the layout's draw_fill
// and draw_arg and the constant arguments (ln_c, inv_c, ln_c_lo, inv_k_hi, inv_k_lo, ln2, ln2_lo),
// where every array already is what its conversions there give (the same values then), else
// None, and None where the constructor refuses them (that code then raises the same error).
nb::object packed_draw2_from(nb::handle stream, nb::handle draw_fill, nb::handle draw_arg, nb::tuple constants,
                             const std::string& isa, bool chain_only) {
    if (constants.size() != 7) return nb::none();
    static const char* names[10] = {"kinds", "modes", "log_q", "cdf_offset", "cdf_data", "cdf_len",
                                    "table_offset", "table_size", "table_cdf", "table_exponents"};
    nb::object attrs[10];
    for (int i = 0; i < 10; ++i) {
        attrs[i] = attr_of(stream.ptr(), names[i]);
        if (!attrs[i].is_valid()) return nb::none();
    }
    if (!PyLong_CheckExact(attrs[5].ptr())) return nb::none();
    int overflow = 0;
    const long long cdf_len = PyLong_AsLongLongAndOverflow(attrs[5].ptr(), &overflow);
    if (overflow || (cdf_len == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return nb::none();
    }
    HeldView fill, arg, kinds, modes, log_q, cdf_offset, cdf_data, table_offset, table_size, table_cdf, table_exp;
    HeldView c[5];
    if (!fill.take(draw_fill.ptr(), '?', 1) || !arg.take(draw_arg.ptr(), 'q', 1) ||
        !kinds.take(attrs[0].ptr(), 'q', 1) || !modes.take(attrs[1].ptr(), 'q', 1) ||
        !log_q.take(attrs[2].ptr(), 'd', 1) || !cdf_offset.take(attrs[3].ptr(), 'q', 1) ||
        !cdf_data.take(attrs[4].ptr(), 'd', 1) || !table_offset.take(attrs[6].ptr(), 'q', 1) ||
        !table_size.take(attrs[7].ptr(), 'q', 1) || !table_cdf.take(attrs[8].ptr(), 'd', 1) ||
        !table_exp.take(attrs[9].ptr(), 'q', 2))
        return nb::none();
    for (int i = 0; i < 5; ++i)
        if (!c[i].take(PyTuple_GET_ITEM(constants.ptr(), i), 'd', 1)) return nb::none();
    PyObject* ln2 = PyTuple_GET_ITEM(constants.ptr(), 5);
    PyObject* ln2_lo = PyTuple_GET_ITEM(constants.ptr(), 6);
    if (!PyFloat_CheckExact(ln2) || !PyFloat_CheckExact(ln2_lo)) return nb::none();
    PackedDraw2::Raw r{fill.p<uint8_t>(), arg.p<int64_t>(), arg.n(), kinds.p<int64_t>(), modes.p<int64_t>(),
                       cdf_offset.p<int64_t>(), table_offset.p<int64_t>(), table_size.p<int64_t>(),
                       log_q.p<double>(), kinds.n(),
                       {modes.n(), log_q.n(), cdf_offset.n(), table_offset.n(), table_size.n()},
                       cdf_data.p<double>(), cdf_data.n(), static_cast<int64_t>(cdf_len), table_cdf.p<double>(),
                       table_cdf.n(), table_exp.p<int64_t>(), table_exp.n(0), table_exp.n(1), c[0].p<double>(),
                       c[1].p<double>(), c[2].p<double>(), c[3].p<double>(), c[4].p<double>(), c[0].n(), c[1].n(),
                       c[2].n(), c[3].n(), c[4].n(), PyFloat_AS_DOUBLE(ln2), PyFloat_AS_DOUBLE(ln2_lo)};
    PackedDraw2* made;
    try {
        made = new PackedDraw2(r, isa, fill.n(), chain_only);
    } catch (const nb::builtin_exception&) {
        return nb::none();
    }
    return nb::cast(made, nb::rv_policy::take_ownership);
}


bool exact_int(PyObject* o, int64_t& out) {
    if (o == nullptr || !PyLong_CheckExact(o)) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
    if (overflow || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

// sdim.frame_packed._packed_apply at q = 2 (its counting sort, then _packed_apply2) on checked arguments.
// order: the events by gate, in draw order within a gate (a stable sort; starts is scratch).
// The draw pass makes a block's events gate by gate, so a pass of one block has them in that
// order already, and its sort is a copy rather than a count over every noise gate.
void order_events(const int64_t* events, int64_t* order, int64_t* starts, size_t n_starts, int64_t n) {
    bool sorted = true;
    for (int64_t e = 1; e < n; ++e) {
        if ((events[e] >> 24) < (events[e - 1] >> 24)) {
            sorted = false;
            break;
        }
    }
    if (sorted) {
        if (n > 0) std::memcpy(order, events, static_cast<size_t>(n) * sizeof(int64_t));
    } else {
        for (size_t k = 0; k < n_starts; ++k) starts[k] = 0;
        for (int64_t e = 0; e < n; ++e) starts[events[e] >> 24] += 1;
        int64_t below = 0;
        for (size_t k = 0; k < n_starts; ++k) {
            const int64_t count = starts[k];
            starts[k] = below;
            below += count;
        }
        for (int64_t e = 0; e < n; ++e) {
            const int64_t k = events[e] >> 24;
            order[starts[k]] = events[e];
            starts[k] += 1;
        }
    }
}

void packed_apply2(const int64_t* op, const int64_t* qa, const int64_t* qb, const int64_t* pa, const int64_t* zf,
                   const int64_t* fill_slot, const int64_t* live_qudits, const int64_t* live_slots, size_t n_live,
                   size_t n_qudits, int64_t nw, uint64_t* xl, uint64_t* zl, int64_t xw, const uint64_t* fill_lo,
                   int64_t fw, const int64_t* events, int64_t* order, int64_t* starts, size_t n_starts, int64_t n,
                   uint64_t* rec_lo, int64_t rw, int64_t r0, int64_t i0, int64_t i1) {
    order_events(events, order, starts, n_starts, n);
    if (i1 <= i0) return;
    auto X = [&](int64_t a) { return xl + a * xw; };
    auto Z = [&](int64_t a) { return zl + a * xw; };
    auto F = [&](int64_t s) { return fill_lo + s * fw; };
    auto xor_into = [nw](uint64_t* dst, const uint64_t* src) {
        for (int64_t w = 0; w < nw; ++w) dst[w] ^= src[w];
    };
    auto copy_into = [nw](uint64_t* dst, const uint64_t* src) {
        for (int64_t w = 0; w < nw; ++w) dst[w] = src[w];
    };
    auto swap_rows = [nw](uint64_t* a, uint64_t* b) {
        for (int64_t w = 0; w < nw; ++w) {
            const uint64_t t = a[w];
            a[w] = b[w];
            b[w] = t;
        }
    };
    if (i0 == 0) {
        for (size_t qu = 0; qu < n_qudits; ++qu) {
            uint64_t* xr = X(static_cast<int64_t>(qu));
            for (int64_t w = 0; w < nw; ++w) xr[w] = 0;
        }
        for (size_t j = 0; j < n_live; ++j) copy_into(Z(live_qudits[j]), F(live_slots[j]));
    }
    int64_t cursor = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int64_t g = op[i], a = qa[i], f = zf[i];
        if (g == 9 || g == 10) {
            const int64_t b = qb[i];
            xor_into(X(b), X(a));
            if (f & 1) xor_into(Z(a), Z(b));
        } else if (g == 17 || g == 18) {
            const int64_t k = pa[i];
            if (cursor < n && (order[cursor] >> 24) == k) {
                const int64_t b = qb[i];
                while (cursor < n && (order[cursor] >> 24) == k) {
                    const int64_t e = order[cursor];
                    const int64_t s = (e >> 8) & 0xFFFF;
                    const int64_t w = s >> 6;
                    const unsigned sh = static_cast<unsigned>(s & 63);
                    const uint64_t za = (f & 1) ? 1u : 0u;
                    X(a)[w] ^= static_cast<uint64_t>(e & 1) << sh;
                    Z(a)[w] ^= (static_cast<uint64_t>((e >> 2) & 1) & za) << sh;
                    if (e & 0xF0) {
                        const uint64_t zb = (f & 2) ? 1u : 0u;
                        X(b)[w] ^= static_cast<uint64_t>((e >> 4) & 1) << sh;
                        Z(b)[w] ^= (static_cast<uint64_t>((e >> 6) & 1) & zb) << sh;
                    }
                    ++cursor;
                }
            }
        } else if (g == 15) {
            uint64_t* rec = rec_lo + pa[i] * rw;
            const uint64_t* za = Z(a);
            for (int64_t w = 0; w < nw; ++w) rec[r0 + w] = za[w];
            copy_into(X(a), F(fill_slot[i]));
        } else if (g == 14 || g == 16) {
            uint64_t* rec = rec_lo + pa[i] * rw;
            uint64_t* xa = X(a);
            for (int64_t w = 0; w < nw; ++w) rec[r0 + w] = xa[w];
            if (g == 16)
                for (int64_t w = 0; w < nw; ++w) xa[w] = 0;
            if (f & 1) copy_into(Z(a), F(fill_slot[i]));
        } else if (g == 5 || g == 6) {
            if (f & 1)
                swap_rows(X(a), Z(a));
            else
                copy_into(X(a), Z(a));
        } else if (g == 7 || g == 8) {
            if (f & 1) xor_into(Z(a), X(a));
        } else if (g == 11 || g == 12) {
            const int64_t b = qb[i];
            if (f & 2) xor_into(Z(b), X(a));
            if (f & 1) xor_into(Z(a), X(b));
        } else if (g == 13) {
            const int64_t b = qb[i];
            if (a != b) {
                swap_rows(X(a), X(b));
                swap_rows(Z(a), Z(b));
            }
        }
    }
}

// The ops of a plan and layout that packed_apply2 follows, in a compact form, with the checks of
// packed_run2 reduced to three bounds: made once per plan and layout and kept by the drawer.  It
// holds the nine ndarrays it was made from (plan op, qa, qb, pa, zf; layout fill_slot, live_qudits,
// live_slots, draw_op) and serves the same objects at the same data and lengths: sdim makes them
// once and never writes them afterwards, as PackedDraw2 already keeps its own copy of the layout's
// draw_fill and draw_arg.  Made only when every index fits 32 bits and the noise gates' kinds rise
// strictly with the op (the plans sdim makes); otherwise `usable` is false and packed_run2 checks
// and follows the arrays themselves, as before.  A first run of a plan and layout within one
// super-block only marks them (`pending`): a drawer that runs once, as an uncached call's does,
// never pays for the ops.
struct ApplyOps {
    static constexpr int kArrays = 9;
    struct Op {
        uint32_t a, b, p;   // b: the second qudit, or the fill slot of a measurement (14 to 16)
        uint8_t g, f;       // f: zf & 3
    };
    struct Noise {
        int64_t i = -1;     // the op of this noise kind, -1 for none
        uint32_t pos = 0;   // the number of compact ops before it
        uint32_t a = 0, b = 0, f = 0;   // b: UINT32_MAX for none (qb < 0)
    };
    nb::object keep[kArrays];
    const void* data[kArrays] = {};
    size_t len[kArrays] = {};
    bool usable = false;
    bool pending = false;       // a mark of the arrays only, without ops
    std::vector<Op> ops;        // the ops 5 to 16 that change a row, in op order
    std::vector<uint32_t> at;   // the op index of ops[j]
    std::vector<Noise> noise;   // by kind
    // One past the largest qudit (qa and qb of every op 5 to 18 that packed_run2 checks, and
    // live_qudits), record (pa of 14 to 16) and fill slot (fill_slot where read, and live_slots).
    uint64_t q_need = 0, rec_need = 0, fill_need = 0;

    bool same(const nb::object* objects, const HeldView* const* views) const {
        for (int i = 0; i < kArrays; ++i)
            if (keep[i].ptr() != objects[i].ptr() || data[i] != views[i]->data || len[i] != views[i]->n())
                return false;
        return true;
    }

    // Null where an array is not an exact ndarray (not kept), else the mark of the arrays (`pending`,
    // with `mark`) or the ops, usable or not.
    static std::shared_ptr<const ApplyOps> make(const nb::object* objects, const HeldView* const* v,
                                                size_t n_kinds, bool mark = false) {
        if (!fast_layout()) return nullptr;
        PyTypeObject* array_type = numpy_out_detail::numpy().array_type;
        for (int i = 0; i < kArrays; ++i)
            if (Py_TYPE(objects[i].ptr()) != array_type) return nullptr;
        auto made = std::make_shared<ApplyOps>();
        for (int i = 0; i < kArrays; ++i) {
            made->keep[i] = objects[i];
            made->data[i] = v[i]->data;
            made->len[i] = v[i]->n();
        }
        if (mark) {
            made->pending = true;
        } else if (made->fill(v, n_kinds)) {
            made->usable = true;
        } else {
            made->ops = {};
            made->at = {};
            made->noise = {};
        }
        return made;
    }

private:
    bool fill(const HeldView* const* v, size_t n_kinds) {
        constexpr uint64_t kMax = UINT32_MAX;   // indices stay below it (UINT32_MAX marks no qudit)
        const size_t n_ops = v[0]->n();
        if (n_ops >= kMax || v[5]->n() != n_ops) return false;
        const int64_t *op = v[0]->p<int64_t>(), *qa = v[1]->p<int64_t>(), *qb = v[2]->p<int64_t>();
        const int64_t *pa = v[3]->p<int64_t>(), *zf = v[4]->p<int64_t>(), *fill_slot = v[5]->p<int64_t>();
        bool ok = true;
        auto need = [&ok](uint64_t x, uint64_t& bound) {
            if (x >= kMax) ok = false;
            else if (x + 1 > bound) bound = x + 1;
        };
        noise.assign(n_kinds, Noise{});
        ops.reserve(n_ops);
        at.reserve(n_ops);
        int64_t last_kind = -1;
        for (size_t i = 0; i < n_ops; ++i) {
            const int64_t g = op[i];
            if (static_cast<uint64_t>(g) - 5 > 13) continue;   // the gates the apply pass leaves alone
            const uint64_t a = static_cast<uint64_t>(qa[i]), b = static_cast<uint64_t>(qb[i]);
            const uint64_t p = static_cast<uint64_t>(pa[i]);
            const uint8_t f = static_cast<uint8_t>(zf[i] & 3);
            need(a, q_need);
            bool keep_op = true;
            uint64_t second = 0;
            switch (g) {
            case 9: case 10:
                need(b, q_need);
                second = b;
                break;
            case 11: case 12:
                need(b, q_need);
                second = b;
                keep_op = f != 0;
                break;
            case 13:
                need(b, q_need);
                second = b;
                keep_op = a != b;
                break;
            case 7: case 8:
                keep_op = (f & 1) != 0;
                break;
            case 14: case 15: case 16:
                need(p, rec_need);
                if (g == 15 || (f & 1)) {
                    second = static_cast<uint64_t>(fill_slot[i]);
                    need(second, fill_need);
                }
                break;
            case 17: case 18: {
                if (p >= n_kinds || static_cast<int64_t>(p) <= last_kind) return false;
                last_kind = static_cast<int64_t>(p);
                uint64_t bb = kMax;
                if (g == 18 || qb[i] >= 0) {
                    need(b, q_need);
                    bb = b;
                }
                if (!ok) return false;
                Noise& z = noise[p];
                z.i = static_cast<int64_t>(i);
                z.pos = static_cast<uint32_t>(ops.size());
                z.a = static_cast<uint32_t>(a);
                z.b = static_cast<uint32_t>(bb);
                z.f = f;
                keep_op = false;
                break;
            }
            default:   // 5, 6
                break;
            }
            if (!ok) return false;
            if (keep_op) {
                ops.push_back(Op{static_cast<uint32_t>(a), static_cast<uint32_t>(second), static_cast<uint32_t>(p),
                                 static_cast<uint8_t>(g), f});
                at.push_back(static_cast<uint32_t>(i));
            }
        }
        const int64_t *live_q = v[6]->p<int64_t>(), *live_s = v[7]->p<int64_t>();
        if (v[6]->n() != v[7]->n()) return false;
        for (size_t j = 0; j < v[6]->n(); ++j) {
            need(static_cast<uint64_t>(live_q[j]), q_need);
            need(static_cast<uint64_t>(live_s[j]), fill_need);
        }
        const int64_t* draw_op = v[8]->p<int64_t>();
        for (size_t e = 0; e < v[8]->n(); ++e)
            if (draw_op[e] < 0 || draw_op[e] > static_cast<int64_t>(n_ops)) return false;
        return ok;
    }
};

// packed_apply2's apply on the compact ops `c` (after order_events): the same rows and records.
// The noise gates' kinds rise with the op, so the gates of the sorted events come in op order:
// the ops up to the next one with events run, then its events, until an event's gate is not in
// [i0, i1) (there, as in packed_apply2, no later event applies).  NW: the words per row, 0 for nw.
template <int NW>
void apply_compact(const ApplyOps& c, const int64_t* live_qudits, const int64_t* live_slots, size_t n_live,
                   size_t n_qudits, int64_t nw_, uint64_t* xl, uint64_t* zl, int64_t xw, const uint64_t* fill_lo,
                   int64_t fw, const int64_t* order, int64_t n, uint64_t* rec_lo, int64_t rw, int64_t r0,
                   int64_t i0, int64_t i1) {
    if (i1 <= i0) return;
    const int64_t nw = NW ? NW : nw_;
    auto X = [&](int64_t a) { return xl + a * xw; };
    auto Z = [&](int64_t a) { return zl + a * xw; };
    auto F = [&](int64_t s) { return fill_lo + s * fw; };
    auto xor_into = [nw](uint64_t* dst, const uint64_t* src) {
        for (int64_t w = 0; w < nw; ++w) dst[w] ^= src[w];
    };
    auto copy_into = [nw](uint64_t* dst, const uint64_t* src) {
        for (int64_t w = 0; w < nw; ++w) dst[w] = src[w];
    };
    auto swap_rows = [nw](uint64_t* a, uint64_t* b) {
        for (int64_t w = 0; w < nw; ++w) {
            const uint64_t t = a[w];
            a[w] = b[w];
            b[w] = t;
        }
    };
    if (i0 == 0) {
        for (size_t qu = 0; qu < n_qudits; ++qu) {
            uint64_t* xr = X(static_cast<int64_t>(qu));
            for (int64_t w = 0; w < nw; ++w) xr[w] = 0;
        }
        for (size_t j = 0; j < n_live; ++j) copy_into(Z(live_qudits[j]), F(live_slots[j]));
    }
    const ApplyOps::Op* ops = c.ops.data();
    auto run = [&](size_t j0, size_t j1) {
        for (size_t j = j0; j < j1; ++j) {
            const ApplyOps::Op& o = ops[j];
            uint64_t* xa = X(o.a);
            uint64_t* za = Z(o.a);
            switch (o.g) {
            case 9: case 10:
                xor_into(X(o.b), xa);
                if (o.f & 1) xor_into(za, Z(o.b));
                break;
            case 15: {
                uint64_t* rec = rec_lo + static_cast<int64_t>(o.p) * rw + r0;
                copy_into(rec, za);
                copy_into(xa, F(o.b));
                break;
            }
            case 14: case 16: {
                uint64_t* rec = rec_lo + static_cast<int64_t>(o.p) * rw + r0;
                copy_into(rec, xa);
                if (o.g == 16)
                    for (int64_t w = 0; w < nw; ++w) xa[w] = 0;
                if (o.f & 1) copy_into(za, F(o.b));
                break;
            }
            case 5: case 6:
                if (o.f & 1)
                    swap_rows(xa, za);
                else
                    copy_into(xa, za);
                break;
            case 7: case 8:
                xor_into(za, xa);
                break;
            case 11: case 12:
                if (o.f & 2) xor_into(Z(o.b), xa);
                if (o.f & 1) xor_into(za, X(o.b));
                break;
            default:   // 13, a != b
                swap_rows(xa, X(o.b));
                swap_rows(za, Z(o.b));
                break;
            }
        }
    };
    const uint32_t* at = c.at.data();
    const size_t n_compact = c.ops.size();
    size_t j = i0 == 0 ? 0 : static_cast<size_t>(std::lower_bound(at, at + n_compact, static_cast<uint64_t>(i0)) - at);
    const size_t j_end = static_cast<size_t>(std::lower_bound(at, at + n_compact, static_cast<uint64_t>(i1)) - at);
    const uint64_t n_kinds = c.noise.size();
    int64_t cursor = 0;
    while (cursor < n) {
        const int64_t k = order[cursor] >> 24;
        if (static_cast<uint64_t>(k) >= n_kinds) break;
        const ApplyOps::Noise& z = c.noise[static_cast<size_t>(k)];
        if (z.i < i0 || z.i >= i1) break;
        run(j, z.pos);
        j = z.pos;
        uint64_t* xa = X(z.a);
        uint64_t* za = Z(z.a);
        const bool two = z.b != UINT32_MAX;
        uint64_t* xb = two ? X(z.b) : nullptr;
        uint64_t* zb = two ? Z(z.b) : nullptr;
        const uint64_t za_on = z.f & 1, zb_on = (z.f >> 1) & 1;
        while (cursor < n && (order[cursor] >> 24) == k) {
            const int64_t e = order[cursor];
            const int64_t s = (e >> 8) & 0xFFFF;
            const int64_t w = s >> 6;
            const unsigned sh = static_cast<unsigned>(s & 63);
            xa[w] ^= static_cast<uint64_t>(e & 1) << sh;
            za[w] ^= (static_cast<uint64_t>((e >> 2) & 1) & za_on) << sh;
            if ((e & 0xF0) && two) {
                xb[w] ^= static_cast<uint64_t>((e >> 4) & 1) << sh;
                zb[w] ^= (static_cast<uint64_t>((e >> 6) & 1) & zb_on) << sh;
            }
            ++cursor;
        }
    }
    run(j, j_end);
}

// sdim.frame_packed.PackedFrameShots._run_native(drawer, first, last, rec_lo, rec_hi) of `packed`
// (its draw passes and apply passes) in one call: True when done, None (nothing changed) where
// an argument is not as that code makes it, which then runs instead.
nb::object packed_run2(nb::handle drawer_obj, nb::handle packed, int64_t first, int64_t last, nb::handle rec_lo) {
    PackedDraw2* drawer;
    if (!nb::try_cast<PackedDraw2*>(drawer_obj, drawer) || drawer == nullptr) return nb::none();
    if (drawer->chain_only() && !drawer->chain()) return nb::none();
    PyObject* po = packed.ptr();
    nb::object stream = attr_of(po, "stream");
    if (!stream.is_valid()) return nb::none();
    nb::object plan = attr_of(stream.ptr(), "plan");
    if (!plan.is_valid()) return nb::none();
    static const char* plan_names[5] = {"op", "qa", "qb", "pa", "zf"};
    static const char* packed_names[4] = {"fill_slot", "live_qudits", "live_slots", "draw_op"};
    static const char* buffer_names[6] = {"xl", "zl", "fill_lo", "events", "order", "starts"};
    HeldView pv[5], lv[4], bv[6], hits, rng, rec, fill;
    nb::object arrays[ApplyOps::kArrays];
    for (int i = 0; i < 5; ++i) {
        arrays[i] = attr_of(plan.ptr(), plan_names[i]);
        if (!arrays[i].is_valid() || !pv[i].take(arrays[i].ptr(), 'q', 1)) return nb::none();
    }
    for (int i = 0; i < 4; ++i) {
        arrays[5 + i] = attr_of(po, packed_names[i]);
        if (!arrays[5 + i].is_valid() || !lv[i].take(arrays[5 + i].ptr(), 'q', 1)) return nb::none();
    }
    for (int i = 0; i < 6; ++i) {
        nb::object a = attr_of(po, buffer_names[i]);
        const bool words = i < 3;
        if (!a.is_valid() || !bv[i].take(a.ptr(), words ? 'Q' : 'q', words ? 2 : 1, true)) return nb::none();
    }
    nb::object draw_fill = attr_of(po, "draw_fill");
    if (!draw_fill.is_valid() || !fill.take(draw_fill.ptr(), '?', 1)) return nb::none();
    nb::object next_hit = attr_of(stream.ptr(), "next_hit"), state = attr_of(stream.ptr(), "rng");
    if (!next_hit.is_valid() || !state.is_valid() || !hits.take(next_hit.ptr(), 'q', 1, true) ||
        !rng.take(state.ptr(), 'Q', 1, true) || !rec.take(rec_lo.ptr(), 'Q', 2, true))
        return nb::none();
    int64_t block, cap, shots, super_block;
    if (!exact_int(attr_of(stream.ptr(), "block").ptr(), block) || !exact_int(attr_of(po, "cap").ptr(), cap) ||
        !exact_int(attr_of(plan.ptr(), "shots").ptr(), shots) ||
        !exact_int(attr_of(po, "super_block").ptr(), super_block))
        return nb::none();
    // The checks: every index the passes follow is in range, so the passes are those of numba.
    const size_t n_ops = pv[0].n();
    for (int i = 1; i < 5; ++i)
        if (pv[i].n() != n_ops) return nb::none();
    if (lv[0].n() != n_ops || lv[1].n() != lv[2].n() || fill.n() != drawer->num_entries() ||
        lv[3].n() != fill.n())
        return nb::none();
    const int64_t n_qudits = static_cast<int64_t>(bv[0].n(0)), xw = static_cast<int64_t>(bv[0].n(1));
    const int64_t fill_rows = static_cast<int64_t>(bv[2].n(0)), fw = static_cast<int64_t>(bv[2].n(1));
    const int64_t n_records = static_cast<int64_t>(rec.n(0)), rw = static_cast<int64_t>(rec.n(1));
    const size_t n_starts = bv[5].n();
    if (bv[1].n(0) != bv[0].n(0) || bv[1].n(1) != bv[0].n(1) || bv[4].n() < bv[3].n() || n_starts < 1 ||
        rng.n() != 4 || hits.n() != drawer->num_kinds() || n_starts != drawer->num_kinds() + 1 ||
        !drawer->fills_below(static_cast<size_t>(fill_rows)) || block < 64 || (block & 63) || super_block < 1 ||
        first < 0 || (first & 63) || last < first || last > shots || (last - first) > rw * 64 || cap < 0 ||
        xw * 64 < std::min(std::max(super_block, block), last - first) ||
        fw * 64 < std::min(std::max(super_block, block), last - first) || super_block > 65536 ||
        !drawer->hits_from(hits.p<int64_t>(), first))
        return nb::none();
    const int64_t* op = pv[0].p<int64_t>();
    const int64_t *qa = pv[1].p<int64_t>(), *qb = pv[2].p<int64_t>(), *pa = pv[3].p<int64_t>();
    const int64_t *zf = pv[4].p<int64_t>(), *fill_slot = lv[0].p<int64_t>();
    // The compact ops of this plan and layout, kept by the drawer: the per-op checks below then are
    // three bounds, and the apply pass reads 16 bytes per op that changes a row.  A first run of
    // them within one super-block (as an uncached call's) only marks the arrays and follows them;
    // the next run of the same arrays, or a first run of several super-blocks, makes the ops.
    const HeldView* views[ApplyOps::kArrays] = {&pv[0], &pv[1], &pv[2], &pv[3], &pv[4],
                                                &lv[0], &lv[1], &lv[2], &lv[3]};
    std::shared_ptr<const ApplyOps> compact = drawer->apply_ops();
    const bool seen = compact && compact->same(arrays, views);
    if (!seen || compact->pending) {
        compact = ApplyOps::make(arrays, views, drawer->num_kinds(), !seen && last - first <= super_block);
        if (compact) drawer->set_apply_ops(compact);
    }
    const bool fast = compact && compact->usable;
    if (fast) {
        if (compact->q_need > static_cast<uint64_t>(n_qudits) || compact->rec_need > static_cast<uint64_t>(n_records) ||
            compact->fill_need > static_cast<uint64_t>(fill_rows))
            return nb::none();
    } else {
        for (size_t j = 0; j < lv[1].n(); ++j)
            if (lv[1].p<int64_t>()[j] < 0 || lv[1].p<int64_t>()[j] >= n_qudits || lv[2].p<int64_t>()[j] < 0 ||
                lv[2].p<int64_t>()[j] >= fill_rows)
                return nb::none();
        for (size_t e = 0; e < lv[3].n(); ++e)
            if (lv[3].p<int64_t>()[e] < 0 || lv[3].p<int64_t>()[e] > static_cast<int64_t>(n_ops)) return nb::none();
        const int64_t n_kinds = static_cast<int64_t>(drawer->num_kinds());
        {
            // The checks of the ops the apply pass follows (5 <= g <= 18), as flags per gate and
            // without a branch per check.  Negative indices become large unsigned ones.
            constexpr uint8_t kTwo = 1, kTwoOrNone = 2, kRec = 4, kFill = 8, kFillZ = 16, kKind = 32;
            static constexpr uint8_t kChecks[14] = {0,    0,    0,    0,    kTwo,          kTwo,          kTwo,
                                                    kTwo, kTwo, kRec | kFillZ, kRec | kFill, kRec | kFillZ,
                                                    kTwoOrNone | kKind, kTwo | kKind};
            const uint64_t nq = static_cast<uint64_t>(n_qudits), nr = static_cast<uint64_t>(n_records);
            const uint64_t nf = static_cast<uint64_t>(fill_rows), nk = static_cast<uint64_t>(n_kinds);
            uint64_t bad = 0;
            for (size_t i = 0; i < n_ops; ++i) {
                const uint64_t gi = static_cast<uint64_t>(op[i]) - 5;
                if (gi > 13) continue;   // the gates the apply pass leaves alone
                const unsigned c = kChecks[gi];
                const uint64_t b = static_cast<uint64_t>(qb[i]), p = static_cast<uint64_t>(pa[i]);
                const uint64_t fs = static_cast<uint64_t>(fill_slot[i]);
                // A gate 17 on one qudit has qb < 0.
                const uint64_t two = ((c & kTwo) != 0) | (((c & kTwoOrNone) != 0) & (qb[i] >= 0));
                const uint64_t fill = ((c & kFill) != 0) | (((c & kFillZ) != 0) & static_cast<uint64_t>(zf[i] & 1));
                bad |= static_cast<uint64_t>(static_cast<uint64_t>(qa[i]) >= nq) | (two & (b >= nq)) |
                       (((c & kRec) != 0) & (p >= nr)) | (fill & (fs >= nf)) | (((c & kKind) != 0) & (p >= nk));
            }
            if (bad) return nb::none();
        }
    }
    const int64_t events_cap = static_cast<int64_t>(bv[3].n());
    // PackedDraw2.draw's bound on the events of one pass (the chain stream's buffers grow instead).
    for (int64_t c = first; c < last && !drawer->chain(); c += super_block)
        if (!drawer->events_fit(events_cap, cap, block, std::min(c + super_block, last) - c)) return nb::none();
    const int64_t* draw_op = lv[3].p<int64_t>();
    const int64_t n_entries = static_cast<int64_t>(fill.n());
    uint64_t *xl = bv[0].w<uint64_t>(), *zl = bv[1].w<uint64_t>(), *fill_lo = bv[2].w<uint64_t>();
    int64_t *events = bv[3].w<int64_t>(), *order = bv[4].w<int64_t>(), *starts = bv[5].w<int64_t>();
    int64_t* hit = hits.w<int64_t>();
    uint64_t* st = rng.w<uint64_t>();
    uint64_t* records = rec.w<uint64_t>();
    if (drawer->chain()) {
        // rng[0] holds the chain stream's seed.
        const uint64_t seed = st[0];
        nb::gil_scoped_release release;
        std::vector<int64_t> ev, ord;
        int64_t col0 = first;
        while (col0 < last) {
            const int64_t end = std::min(col0 + super_block, last);
            const int64_t stop = drawer->draw_chain(block, col0, end, cap, shots, seed, fill_lo, fw, ev);
            const int64_t n = static_cast<int64_t>(ev.size());
            if (ord.size() < ev.size() + 1) ord.resize(ev.size() + 1);
            const int64_t nw = (stop - col0 + 63) >> 6, r0 = (col0 - first) >> 6;
            if (fast) {
                order_events(ev.data(), ord.data(), starts, n_starts, n);
                if (nw == 1)
                    apply_compact<1>(*compact, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                                     static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, ord.data(), n,
                                     records, rw, r0, 0, static_cast<int64_t>(n_ops));
                else
                    apply_compact<0>(*compact, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                                     static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, ord.data(), n,
                                     records, rw, r0, 0, static_cast<int64_t>(n_ops));
            } else {
                packed_apply2(op, qa, qb, pa, zf, fill_slot, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                              static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, ev.data(), ord.data(),
                              starts, n_starts, n, records, rw, r0, 0, static_cast<int64_t>(n_ops));
            }
            col0 = stop;
        }
        return nb::bool_(true);
    }
    {
        nb::gil_scoped_release release;
        int64_t col0 = first, e0 = 0, i0 = 0;
        while (col0 < last) {
            const int64_t end = std::min(col0 + super_block, last);
            auto [n, stop, e_next] = drawer->draw_raw(block, col0, end, e0, cap, shots, hit, st, fill_lo, fw, events);
            int64_t i1;
            if (e_next > 0) {
                stop = std::min(col0 + block, last);
                i1 = e_next < n_entries ? draw_op[e_next] : static_cast<int64_t>(n_ops);
            } else {
                i1 = static_cast<int64_t>(n_ops);
            }
            const int64_t nw = (stop - col0 + 63) >> 6, r0 = (col0 - first) >> 6;
            if (fast) {
                order_events(events, order, starts, n_starts, n);
                if (nw == 1)
                    apply_compact<1>(*compact, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                                     static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, order, n, records,
                                     rw, r0, i0, i1);
                else
                    apply_compact<0>(*compact, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                                     static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, order, n, records,
                                     rw, r0, i0, i1);
            } else {
                packed_apply2(op, qa, qb, pa, zf, fill_slot, lv[1].p<int64_t>(), lv[2].p<int64_t>(), lv[1].n(),
                              static_cast<size_t>(n_qudits), nw, xl, zl, xw, fill_lo, fw, events, order, starts,
                              n_starts, n, records, rw, r0, i0, i1);
            }
            if (e_next > 0) {
                e0 = e_next;
                i0 = i1;
            } else {
                col0 = stop;
                e0 = 0;
                i0 = 0;
            }
        }
    }
    return nb::bool_(true);
}

// sdim.program._init_sampled_noise(rng, seed, modes, log_q, shots, next_hit), with the constants
// of sdim.frame_packed._draw_constants: splitmix64 fills rng from seed (_rng_seed), then each
// geometric gate (mode 2), in gate order, draws its first hit with next_hit, which takes one
// output and skips as _rng_next_hit does.  True, or None (nothing changed) where an argument is
// not as _FrameStream makes it; the numba kernel then runs.  For a count outside int64 use the
// compiled kernel's conversion (OverflowError), not nanobind's overload error (TypeError).
// Program._array_sampler leaves the first, unspecialised call to the fallback instead.
nb::object init_sampled_noise(nb::handle rng, uint64_t seed, nb::handle modes, nb::handle log_q, nb::handle shots_obj,
                              nb::handle hits_obj, nb::tuple constants) {
    const int64_t shots = PyLong_AsLongLong(shots_obj.ptr());
    if (shots == -1 && PyErr_Occurred()) {
        if (PyErr_ExceptionMatches(PyExc_OverflowError)) throw nb::python_error();
        PyErr_Clear();
    }
    if (constants.size() != 7 || shots < 0) return nb::none();
    HeldView st, md, lq, hits, c[5];
    if (!st.take(rng.ptr(), 'Q', 1, true) || !md.take(modes.ptr(), 'q', 1) || !lq.take(log_q.ptr(), 'd', 1) ||
        !hits.take(hits_obj.ptr(), 'q', 1, true) || st.n() != 4 || lq.n() != md.n() || hits.n() != md.n())
        return nb::none();
    static constexpr size_t sizes[5] = {256, 256, 256, 12, 12};
    for (int i = 0; i < 5; ++i)
        if (!c[i].take(PyTuple_GET_ITEM(constants.ptr(), i), 'd', 1) || c[i].n() != sizes[i]) return nb::none();
    PyObject* ln2 = PyTuple_GET_ITEM(constants.ptr(), 5);
    PyObject* ln2_lo = PyTuple_GET_ITEM(constants.ptr(), 6);
    if (!PyFloat_CheckExact(ln2) || !PyFloat_CheckExact(ln2_lo)) return nb::none();
    // The kernel reads and writes the arrays element by element: the same only when the two it
    // writes overlap neither each other nor the two it reads.
    auto span = [](const HeldView& v) {
        const char* p = static_cast<const char*>(v.data);
        return std::pair<const char*, const char*>{p, p + v.n() * 8};
    };
    auto apart = [](std::pair<const char*, const char*> a, std::pair<const char*, const char*> b) {
        return a.first == a.second || b.first == b.second || a.second <= b.first || b.second <= a.first;
    };
    if (!apart(span(st), span(hits)) || !apart(span(st), span(md)) || !apart(span(st), span(lq)) ||
        !apart(span(hits), span(md)) || !apart(span(hits), span(lq)))
        return nb::none();
    LogTables T{};
    std::memcpy(T.ln_c, c[0].data, sizeof(T.ln_c));
    std::memcpy(T.inv_c, c[1].data, sizeof(T.inv_c));
    std::memcpy(T.ln_c_lo, c[2].data, sizeof(T.ln_c_lo));
    std::memcpy(T.inv_k_hi, c[3].data, sizeof(T.inv_k_hi));
    std::memcpy(T.inv_k_lo, c[4].data, sizeof(T.inv_k_lo));
    T.ln2 = PyFloat_AS_DOUBLE(ln2);
    T.ln2_lo = PyFloat_AS_DOUBLE(ln2_lo);
    const int64_t* m = md.p<int64_t>();
    const double* lk = lq.p<double>();
    int64_t* h = hits.w<int64_t>();
    uint64_t* s = st.w<uint64_t>();
    const size_t g = md.n();
    // A geometric gate has 0 < p < 1, so a finite log_q < 0; the kernel is left any other value.
    for (size_t k = 0; k < g; ++k)
        if (m[k] == kGeometric && !(lk[k] < 0.0 && lk[k] > -HUGE_VAL)) return nb::none();
    uint64_t x = seed, words[4];
    for (int i = 0; i < 4; ++i) {
        x += 0x9E3779B97F4A7C15ull;
        uint64_t r = x;
        r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull;
        r = (r ^ (r >> 27)) * 0x94D049BB133111EBull;
        words[i] = r ^ (r >> 31);
    }
    PStream rs{Rng{words[0], words[1], words[2], words[3]}, &T};
    // next_hit's first test, x - delta >= room (room = shots from s = -1), passes without the log
    // where K 2**-53 (1 - 2**-40) - 2**-40 >= room |lk|, K = r >> 11: ln(u) <= u - 1 = -K 2**-53,
    // and the margin is 2**7 times that of skip for the error of ln_fast.  With few shots nearly
    // every gate passes; the others take next_hit on the same output.  For a subnormal lk the
    // reciprocal overflows, and next_hit runs as the kernel does.
    struct Drawn {
        uint64_t r;
        const LogTables* T;
        SDIM_FE_INLINE uint64_t next_ln(double& l) {
            l = ln_fast(*T, skip_n(r));
            return r;
        }
    };
    const double room = static_cast<double>(shots);
    for (size_t k = 0; k < g; ++k) {
        if (m[k] != kGeometric) continue;
        const uint64_t r = rs.g.next();
        if (lk[k] <= -0x1p-1000 &&
            static_cast<double>(r >> 11) * 0x1p-53 * (1.0 - 0x1p-40) - 0x1p-40 >= room * -lk[k]) {
            h[k] = shots;
            continue;
        }
        Drawn d{r, &T};
        h[k] = next_hit(d, T, lk + k, 1.0 / lk[k], int64_t{-1}, shots);
    }
    s[0] = rs.g.s0;
    s[1] = rs.g.s1;
    s[2] = rs.g.s2;
    s[3] = rs.g.s3;
    return nb::bool_(true);
}

}  // namespace

void bind_frame_packed(nb::module_& m) {
    using U64M = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using I64V = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U8M = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    m.def(
        "packed_write2",
        [](U64M lo, I64V flip, int64_t shots, U8M out, bool bit_packed, const std::string& isa) {
            const int64_t ncols = static_cast<int64_t>(lo.shape(0));
            const int64_t lo_words = static_cast<int64_t>(lo.shape(1));
            const int64_t row_bytes = static_cast<int64_t>(out.shape(1));
            if (static_cast<int64_t>(flip.shape(0)) < ncols || shots < 0 || lo_words * 64 < shots ||
                static_cast<int64_t>(out.shape(0)) < shots || row_bytes != (bit_packed ? (ncols + 7) >> 3 : ncols)) {
                throw nb::value_error("packed_write2: inconsistent arguments");
            }
            Isa chosen;
            if (!isa_from_name(isa, chosen) || !isa_supported(chosen)) {
                throw nb::value_error("packed_write2: unsupported instruction set");
            }
            bool wide = false;
#if SDIM_FE_X86
            wide = chosen == Isa::avx512 && has_avx512bw_fp();
#endif
            nb::gil_scoped_release release;
            write2(lo.data(), ncols, lo_words, flip.data(), shots, out.data(), row_bytes, bit_packed, wide);
        },
        "lo"_a.noconvert(), "flip"_a.noconvert(), "shots"_a, "out"_a.noconvert(), "bit_packed"_a, "isa"_a,
        "sdim.frame_packed.write at q = 2 into C-contiguous uint8 rows (one value per byte, or bit-packed).");

    using Raw = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;
    m.def(
        "same_bytes",
        [](Raw a, Raw b) {
            if (a.nbytes() != b.nbytes()) return false;
            const void* pa = a.data();
            const void* pb = b.data();
            const size_t n = a.nbytes();
            nb::gil_scoped_release release;
            return n == 0 || pa == pb || std::memcmp(pa, pb, n) == 0;
        },
        "a"_a.noconvert(), "b"_a.noconvert(),
        "Whether two C-contiguous arrays hold the same bytes (the caller checks dtype and shape).");

    using I64R = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    m.def(
        "same_sparse",
        [](I64R x, I64R index, I64R values) {
            const int64_t n = static_cast<int64_t>(x.shape(0));
            const int64_t m = static_cast<int64_t>(index.shape(0));
            if (static_cast<int64_t>(values.shape(0)) != m) throw nb::value_error("same_sparse: inconsistent arguments");
            const int64_t* xs = x.data();
            const int64_t* is = index.data();
            const int64_t* vs = values.data();
            nb::gil_scoped_release release;
            int64_t pos = 0;
            for (int64_t k = 0; k <= m; ++k) {
                const int64_t i = k < m ? is[k] : n;
                if (i < pos || i > n || (k < m && i == n)) return false;
                uint64_t acc = 0;
                for (int64_t j = pos; j < i; ++j) acc |= static_cast<uint64_t>(xs[j]);
                if (acc != 0) return false;
                if (k < m && xs[i] != vs[k]) return false;
                pos = i + 1;
            }
            return true;
        },
        "x"_a.noconvert(), "index"_a.noconvert(), "values"_a.noconvert(),
        "Whether the int64 array x is zero except x[index[k]] = values[k] (index increasing).");

    m.def("packed_run2", &packed_run2, "drawer"_a, "packed"_a, "first"_a, "last"_a, "rec_lo"_a);
    m.def("init_sampled_noise", &init_sampled_noise, "rng"_a, "seed"_a, "modes"_a, "log_q"_a, "shots"_a,
          "next_hit"_a, "constants"_a,
          "sdim.program._init_sampled_noise with sdim.frame_packed's draw constants: True, or None (nothing "
          "changed) where an argument is not as sdim.program._FrameStream makes it.");
    m.def("packed_draw2_from", &packed_draw2_from, "stream"_a, "draw_fill"_a, "draw_arg"_a, "constants"_a,
          "isa"_a, "chain_only"_a = false);
    nb::class_<PackedDraw2>(m, "PackedDraw2", "The draw pass of sdim.frame_packed's q = 2 kernel for one layout.")
        .def(nb::init<PackedDraw2::U8, PackedDraw2::I64, PackedDraw2::I64, PackedDraw2::I64, PackedDraw2::F64,
                      PackedDraw2::I64, PackedDraw2::F64, int64_t, PackedDraw2::I64, PackedDraw2::I64,
                      PackedDraw2::F64, PackedDraw2::I64M, PackedDraw2::F64, PackedDraw2::F64, PackedDraw2::F64,
                      PackedDraw2::F64, PackedDraw2::F64, double, double, const std::string&>(),
             "draw_fill"_a.noconvert(), "draw_arg"_a.noconvert(), "kinds"_a.noconvert(), "modes"_a.noconvert(),
             "log_q"_a.noconvert(), "cdf_offset"_a.noconvert(), "cdf_data"_a.noconvert(), "cdf_len"_a,
             "table_offset"_a.noconvert(), "table_size"_a.noconvert(), "table_cdf"_a.noconvert(),
             "table_exponents"_a.noconvert(), "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "ln_c_lo"_a.noconvert(),
             "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a, "isa"_a)
        .def("draw", &PackedDraw2::draw, "block"_a, "col0"_a, "end"_a, "e_start"_a, "cap"_a, "shots"_a,
             "next_hit"_a.noconvert(), "rng"_a.noconvert(), "fill_lo"_a.noconvert(), "events"_a.noconvert(),
             "sdim.frame_packed._packed_draw at q = 2: returns (number of events, stop, e_next), advancing rng "
             "and next_hit in place.")
        .def(
            "_apply_ops_size",
            [](const PackedDraw2& d) -> nb::object {
                auto ops = d.apply_ops();
                if (!ops || !ops->usable) return nb::none();
                return nb::int_(ops->ops.size());
            },
            "For the tests: the number of compact ops packed_run2 keeps for its last plan and layout, or None "
            "where it follows the arrays themselves.")
        .def("set_chain", &PackedDraw2::set_chain, "start"_a.noconvert(), "gate"_a.noconvert(), "mode"_a.noconvert(),
             "typ"_a.noconvert(), "coords"_a.noconvert(), "kind"_a.noconvert(), "lq"_a.noconvert(),
             "toff"_a.noconvert(), "tsize"_a.noconvert(), "coff"_a.noconvert(),
             "Draws the chain stream of sdim.frame_chain with these groups (once, before the drawer is shared)")
        .def_prop_ro("chain_only", &PackedDraw2::chain_only, "Requires set_chain and packed_run2.")
        .def_prop_ro("chain", &PackedDraw2::chain, "Whether the drawer draws the chain stream");
}

}  // namespace sdim_native
