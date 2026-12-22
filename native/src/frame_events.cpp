// The event-driven frame sampler of sdim.frame_events (`_event_run`), in C++.
//
// It draws the same random numbers as the numba kernel, in the same order: block by block, the
// noise gates that fire in the block in gate order, each drawing its errors on the shots of the
// block and its next hit, with the fill runs between them skipped by jumps of the generator.  So
// the noise events, and with them the detectors and observables, are those of the numba kernel
// (and of the frame kernels) byte for byte.  Every floating-point step is an IEEE operation on
// binary64 numbers in the order of sdim._geometric, with no fused multiply-adds (CMakeLists.txt
// compiles this file with -ffp-contract=off) and no call into the math library: the skips are
// the same on every platform.
//
// How it writes the rows differs from the numba kernel, which gives the same values: a block's
// rows are bit-packed scratch (detectors, then observables from the next 64-bit word), filled
// with the constants of the columns, every event XORs its columns into the row of its shot, and
// the rows are then copied out as bits (bit_packed) or spread into one value per entry.
#include "frame_events.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <cmath>
#include <map>
#include <unordered_map>
#include <vector>

#include "frame_events_shared.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define SDIM_FE_NOINLINE __attribute__((noinline))
#else
#define SDIM_FE_NOINLINE __declspec(noinline)
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {

namespace {

// The generator's outputs, made in batches with ln_fast of their skip_n: every gate's draws wait
// on the skips before them, and this takes the logarithms out of that chain.  The buffer holds
// the outputs of stream positions [start, start + len) at raw[0 .. len), `gen` is the state
// after them and `snap[i]` the state before output 16 i.  A jump drops the outputs not taken,
// so the batches start at kMin outputs after a jump and double up to kBuf.
struct StreamBuf {
    static constexpr int kBuf = 256, kMin = 16, kSnap = 16, kCap = kBuf + 2 * kSnap;
    Rng gen;
    Rng snap[kCap / kSnap];
    const LogTables* T;
    int want = kMin;
    int most = kBuf;  // the largest batch (smaller where jumps come often: they drop the rest)
    int vec = 0;  // the batches: 0 scalar, 1 AVX2, 2 AVX-512 (as the runner's instruction set allows)
    alignas(64) uint64_t raw[kCap];
    alignas(64) double ln[kCap];

    // Appends n outputs (a multiple of kSnap) at raw[at] (at a multiple of kSnap).
    void generate(int at, int n);
};

// A read position in a StreamBuf.  (Kept apart from the buffer, whose address escapes, so that
// the position can stay in a register.)
struct Stream {
    StreamBuf* b;
    int pos = 0, len = 0;

    // Makes at least k outputs readable from pos (k <= kSnap): keeps the outputs from the
    // snapshot before pos and appends a batch after them.
    SDIM_FE_NOINLINE void more() {
        const int base = pos & ~(StreamBuf::kSnap - 1);
        const int keep = len - base;
        if (base) {
            std::memmove(b->raw, b->raw + base, static_cast<size_t>(keep) * 8);
            std::memmove(b->ln, b->ln + base, static_cast<size_t>(keep) * 8);
            for (int i = 0; i < keep / StreamBuf::kSnap; ++i) b->snap[i] = b->snap[base / StreamBuf::kSnap + i];
            pos -= base;
            len = keep;
        }
        const int n = b->want;
        b->generate(len, n);
        len += n;
        b->want = n < b->most ? 2 * n : n;
    }

    SDIM_FE_INLINE void ensure(int k) {
        if (SDIM_FE_UNLIKELY(len - pos < k)) more();
    }

    SDIM_FE_INLINE uint64_t next() {
        ensure(1);
        return b->raw[pos++];
    }

    SDIM_FE_INLINE uint64_t next_ln(double& l) {
        ensure(1);
        l = b->ln[pos];
        return b->raw[pos++];
    }

    SDIM_FE_INLINE double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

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

    // The state after the outputs taken so far (dropping the rest of the buffer).
    Rng state() const {
        if (pos == len) return b->gen;
        Rng r = b->snap[pos / StreamBuf::kSnap];
        for (int i = 0; i < pos % StreamBuf::kSnap; ++i) r.step();
        return r;
    }

    void jump(const uint64_t* poly) {
        b->gen = state();
        pos = len = 0;
        b->want = StreamBuf::kMin;
        b->gen.jump(poly);
    }

    // The same, with the jump as a product with the jump's matrix (see JumpTable).
    template <class J>
    void jump_by(const J& table) {
        b->gen = table.apply(state());
        pos = len = 0;
        b->want = StreamBuf::kMin;
    }
};

void ln_batch_scalar(const LogTables& T, const uint64_t* raw, double* ln, int n) {
    for (int i = 0; i < n; ++i) ln[i] = ln_fast(T, skip_n(raw[i]));
}

#if SDIM_FE_X86
bool has_avx512_ln() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool yes = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                            __builtin_cpu_supports("avx512cd");
    return yes;
#else
    return false;
#endif
}

// ln_fast eight at a time: the same operations, each correctly rounded, in the same order.
SDIM_FE_TARGET("avx512f,avx512dq,avx512cd")
SDIM_FE_INLINE __m512d ln8_avx512(const LogTables& T, __m512i r) {
    const __m512i one_n = _mm512_set1_epi64(static_cast<long long>(kOneN));
    const __m512i base = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ull + 0x40000000000000ull));
    const __m512i k255 = _mm512_set1_epi64(255);
    const __m512i nine = _mm512_set1_epi64(9);
    const __m512d half = _mm512_set1_pd(-0.5), third = _mm512_set1_pd(0.3333333333333333),
                  quarter = _mm512_set1_pd(-0.25), fifth = _mm512_set1_pd(0.2), ln2 = _mm512_set1_pd(T.ln2);
    __m512i nn = _mm512_sub_epi64(one_n, _mm512_slli_epi64(_mm512_srli_epi64(r, 11), 1));
    __m512i lz = _mm512_lzcnt_epi64(nn);
    __m512i x = _mm512_sllv_epi64(nn, lz);
    __m512i idx = _mm512_and_si512(_mm512_srli_epi64(x, 55), k255);
    __m512i centre = _mm512_add_epi64(base, _mm512_slli_epi64(idx, 55));
    __m512d inv_c = _mm512_i64gather_pd(idx, T.inv_c, 8);
    __m512d ln_c = _mm512_i64gather_pd(idx, T.ln_c, 8);
    __m512d t = _mm512_mul_pd(_mm512_cvtepi64_pd(_mm512_sub_epi64(x, centre)), inv_c);
    __m512d t2 = _mm512_mul_pd(t, t);
    __m512d lo = _mm512_add_pd(t, _mm512_mul_pd(t2, half));
    __m512d hi = _mm512_add_pd(_mm512_add_pd(third, _mm512_mul_pd(t, quarter)), _mm512_mul_pd(t2, fifth));
    __m512d p = _mm512_add_pd(lo, _mm512_mul_pd(_mm512_mul_pd(t2, t), hi));
    __m512d e = _mm512_cvtepi64_pd(_mm512_sub_epi64(nine, lz));
    return _mm512_add_pd(_mm512_mul_pd(e, ln2), _mm512_add_pd(ln_c, p));
}

// The next n outputs (a multiple of 16) of g into out and ln_fast of their skip_n into ln, with
// the state before output 16 i in snap[i]: the scalar steps of each 16 outputs overlap the
// vector scrambling and logarithms of the 16 before.
// Scrambles 16 steps' outputs in place (rotl(r * 5, 7) * 9) and writes their logarithms.
SDIM_FE_TARGET("avx512f,avx512dq,avx512cd")
SDIM_FE_INLINE void finish16_avx512(const LogTables& T, uint64_t* out, double* ln) {
    const __m512i five = _mm512_set1_epi64(5), nine = _mm512_set1_epi64(9);
    for (int i = 0; i < 16; i += 8) {
        __m512i v = _mm512_loadu_si512(out + i);
        v = _mm512_mullo_epi64(_mm512_rol_epi64(_mm512_mullo_epi64(v, five), 7), nine);
        _mm512_storeu_si512(out + i, v);
        _mm512_storeu_pd(ln + i, ln8_avx512(T, v));
    }
}

SDIM_FE_TARGET("avx512f,avx512dq,avx512cd")
void generate_avx512(const LogTables& T, Rng& gen, Rng* snap, uint64_t* out, double* ln, int n) {
    Rng g = gen;
    for (int c = 0; c < n; c += 16) {
        snap[c / 16] = g;
        for (int i = c; i < c + 16; ++i) out[i] = g.step();
        if (c) finish16_avx512(T, out + c - 16, ln + c - 16);
    }
    if (n) finish16_avx512(T, out + n - 16, ln + n - 16);
    gen = g;
}

}  // namespace

// ln_fast four at a time with AVX2, which has neither lzcnt nor conversions of 64-bit integers:
// the same values, through binary64 numbers that hold every step exactly.  skip_n(r) = 2 m with
// m = 2**53 - (r >> 11) in [1, 2**53], which a double holds; it is made from its high and low 32
// bits (each 2**52 + v - 2**52, and their sum exact).  Then x = n << lz is the double with m's
// mantissa and the exponent of 2**63, i its top 8 mantissa bits, the centre the same double with
// the mantissa i 2**44 + 2**43, and x - centre is exact (both lie in [2**63, 2**64)), as is the
// integer x - centre of ln_fast (a multiple of 2**10 below 2**54 in magnitude).  9 - lz is the
// exponent of m less 53.  The polynomial is ln_fast's operations in its order (no FMA: the
// target has none, and the file is compiled with -ffp-contract=off).
SDIM_FE_TARGET("avx2")
void ln_batch_avx2(const LogTables& T, const uint64_t* raw, double* ln, int n) {
    const __m256i two53 = _mm256_set1_epi64x(int64_t{1} << 53);
    const __m256i low32 = _mm256_set1_epi64x(0xFFFFFFFFll);
    const __m256i magic = _mm256_set1_epi64x(0x4330000000000000ll);  // the double 2**52
    const __m256d magic_d = _mm256_set1_pd(4503599627370496.0);
    const __m256d magic_e = _mm256_set1_pd(4503599627370496.0 + 1076.0);
    const __m256d two32 = _mm256_set1_pd(4294967296.0);
    const __m256i mant = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFll);
    const __m256i exp63 = _mm256_set1_epi64x(int64_t{1086} << 52);
    const __m256i top8 = _mm256_set1_epi64x(~((int64_t{1} << 44) - 1));
    const __m256i mid = _mm256_set1_epi64x(int64_t{1} << 43);
    const __m256i k255 = _mm256_set1_epi64x(255);
    const __m256d half = _mm256_set1_pd(-0.5), third = _mm256_set1_pd(0.3333333333333333),
                  quarter = _mm256_set1_pd(-0.25), fifth = _mm256_set1_pd(0.2), ln2 = _mm256_set1_pd(T.ln2);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw + i));
        const __m256i m = _mm256_sub_epi64(two53, _mm256_srli_epi64(r, 11));
        const __m256d mh = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(m, 32), magic)), magic_d);
        const __m256d ml = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(m, low32), magic)), magic_d);
        const __m256i mb = _mm256_castpd_si256(_mm256_add_pd(_mm256_mul_pd(mh, two32), ml));
        const __m256i xb = _mm256_or_si256(_mm256_and_si256(mb, mant), exp63);
        const __m256i idx = _mm256_and_si256(_mm256_srli_epi64(mb, 44), k255);
        const __m256i cb = _mm256_or_si256(_mm256_and_si256(xb, top8), mid);
        const __m256d d = _mm256_sub_pd(_mm256_castsi256_pd(xb), _mm256_castsi256_pd(cb));
        const __m256d inv_c = _mm256_i64gather_pd(T.inv_c, idx, 8);
        const __m256d t = _mm256_mul_pd(d, inv_c);
        const __m256d t2 = _mm256_mul_pd(t, t);
        const __m256d lo = _mm256_add_pd(t, _mm256_mul_pd(t2, half));
        const __m256d hi = _mm256_add_pd(_mm256_add_pd(third, _mm256_mul_pd(t, quarter)), _mm256_mul_pd(t2, fifth));
        const __m256d p = _mm256_add_pd(lo, _mm256_mul_pd(_mm256_mul_pd(t2, t), hi));
        const __m256d e =
            _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(mb, 52), magic)), magic_e);
        const __m256d ln_c = _mm256_i64gather_pd(T.ln_c, idx, 8);
        _mm256_storeu_pd(ln + i, _mm256_add_pd(_mm256_mul_pd(e, ln2), _mm256_add_pd(ln_c, p)));
    }
    ln_batch_scalar(T, raw + i, ln + i, n - i);
}

namespace {
#endif

void StreamBuf::generate(int at, int n) {
    uint64_t* out = raw + at;
    double* lo = ln + at;
#if SDIM_FE_X86
    if (vec == 2) {
        generate_avx512(*T, gen, snap + at / kSnap, out, lo, n);
        return;
    }
#endif
    Rng g = gen;  // (a local: the stores to out could alias the member)
    for (int c = 0; c < n; c += kSnap) {
        snap[(at + c) / kSnap] = g;
        for (int i = c; i < c + kSnap; ++i) out[i] = g.next();
    }
    gen = g;
#if SDIM_FE_X86
    if (vec == 1) {
        ln_batch_avx2(*T, out, lo, n);
        return;
    }
#endif
    ln_batch_scalar(*T, out, lo, n);
}

// --------------------------------------------------------------------------
// Jumps as products with a matrix

// The jump of a poly as a 256 x 256 matrix over GF(2), in 64 tables of 16 states: table i, entry v
// is the jump of the state whose bits 4 i .. 4 i + 3 are those of v and whose other bits are 0.
// The jump c(T) s is linear in s, so XORing the entries of a state's 64 nibbles gives the state
// Rng::jump gives, in about a tenth of its steps.
struct JumpTable {
    std::vector<uint64_t> t;  // 64 * 16 states of 4 words

    void build(const uint64_t* poly) {
        uint64_t col[256][4];
        for (int j = 0; j < 256; ++j) {
            uint64_t w[4] = {0, 0, 0, 0};
            w[j >> 6] = uint64_t{1} << (j & 63);
            Rng e{w[0], w[1], w[2], w[3]};
            e.jump(poly);
            col[j][0] = e.s0;
            col[j][1] = e.s1;
            col[j][2] = e.s2;
            col[j][3] = e.s3;
        }
        t.assign(64 * 16 * 4, 0);
        for (int i = 0; i < 64; ++i) {
            for (int v = 1; v < 16; ++v) {
                uint64_t* e = t.data() + 4 * (16 * i + v);
                for (int b = 0; b < 4; ++b) {
                    if ((v >> b) & 1) {
                        for (int x = 0; x < 4; ++x) e[x] ^= col[4 * i + b][x];
                    }
                }
            }
        }
    }

    Rng apply(const Rng& s) const {
        const uint64_t w[4] = {s.s0, s.s1, s.s2, s.s3};
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const uint64_t* base = t.data();
        for (int q = 0; q < 4; ++q) {
            uint64_t word = w[q];
            for (int i = 0; i < 16; ++i) {
                const uint64_t* e = base + 4 * (16 * (16 * q + i) + static_cast<int>(word & 15));
                a0 ^= e[0];
                a1 ^= e[1];
                a2 ^= e[2];
                a3 ^= e[3];
                word >>= 4;
            }
        }
        return Rng{a0, a1, a2, a3};
    }
};

// --------------------------------------------------------------------------
// Bits to values

#if SDIM_FE_X86
bool has_avx512bw() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool yes = __builtin_cpu_supports("avx512bw");
    return yes;
#else
    return false;
#endif
}
#endif

SDIM_FE_INLINE void xor64(void* p, uint64_t m) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    v ^= m;
    std::memcpy(p, &v, 8);
}

// The 64 bits of a byte row from bit c on (little-endian loads: x86 only).
SDIM_FE_INLINE uint64_t bits_at(const uint8_t* bits, int64_t c) {
    uint64_t lo;
    std::memcpy(&lo, bits + (c >> 3), 8);
    const unsigned sh = static_cast<unsigned>(c & 7);
    if (sh) lo = (lo >> sh) | (static_cast<uint64_t>(bits[(c >> 3) + 8]) << (64 - sh));
    return lo;
}

#if SDIM_FE_X86
// One byte per bit (bit c of the byte row to out[c]), with 64-byte stores aligned to out
// (streaming stores when nt: for outputs on pages already faulted in, which a streaming store
// writes without reading them first).
SDIM_FE_TARGET("avx512f,avx512bw")
void spread_u8_avx512(const uint8_t* bits, uint8_t* out, int64_t n, bool nt) {
    const __m512i one = _mm512_set1_epi8(1);
    int64_t head = static_cast<int64_t>((0 - reinterpret_cast<uintptr_t>(out)) & 63);
    if (head > n) head = n;
    if (head) {
        const __mmask64 keep = (~uint64_t{0}) >> (64 - head);
        _mm512_mask_storeu_epi8(out, keep, _mm512_maskz_mov_epi8(bits_at(bits, 0) & keep, one));
    }
    int64_t c = head;
    if (nt) {
        for (; c + 64 <= n; c += 64) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(out + c), _mm512_maskz_mov_epi8(bits_at(bits, c), one));
        }
    } else {
        for (; c + 64 <= n; c += 64) {
            _mm512_store_si512(reinterpret_cast<void*>(out + c), _mm512_maskz_mov_epi8(bits_at(bits, c), one));
        }
    }
    if (c < n) {
        const __mmask64 keep = (~uint64_t{0}) >> (64 - (n - c));
        _mm512_mask_storeu_epi8(out + c, keep, _mm512_maskz_mov_epi8(bits_at(bits, c), one));
    }
}

// n bytes from src to dst, with streaming stores aligned to dst for the whole 64-byte lines.
SDIM_FE_TARGET("avx512f")
void copy_nt_avx512(uint8_t* dst, const uint8_t* src, int64_t n) {
    int64_t head = static_cast<int64_t>((0 - reinterpret_cast<uintptr_t>(dst)) & 63);
    if (head > n) head = n;
    std::memcpy(dst, src, static_cast<size_t>(head));
    int64_t c = head;
    for (; c + 64 <= n; c += 64) {
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + c), _mm512_loadu_si512(src + c));
    }
    std::memcpy(dst + c, src + c, static_cast<size_t>(n - c));
}

SDIM_FE_TARGET("avx2")
void copy_nt_avx2(uint8_t* dst, const uint8_t* src, int64_t n) {
    int64_t head = static_cast<int64_t>((0 - reinterpret_cast<uintptr_t>(dst)) & 31);
    if (head > n) head = n;
    std::memcpy(dst, src, static_cast<size_t>(head));
    int64_t c = head;
    for (; c + 32 <= n; c += 32) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + c),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + c)));
    }
    std::memcpy(dst + c, src + c, static_cast<size_t>(n - c));
}

SDIM_FE_TARGET("avx2")
void spread_u8_avx2(const uint8_t* bits, uint8_t* out, int64_t n, bool nt) {
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3,
                                          3, 3, 3, 3, 3, 3, 3);
    const __m256i mask = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
    const __m256i one = _mm256_set1_epi8(1);
    int64_t c = 0;
    if (nt) {
        // Bytes one at a time up to a 32-byte boundary of out, then streaming stores.
        for (; c < n && (reinterpret_cast<uintptr_t>(out + c) & 31); ++c) {
            out[c] = static_cast<uint8_t>((bits[c >> 3] >> (c & 7)) & 1);
        }
        if (!(c & 7)) {
            // Four independent broadcasts expand 16 packed bytes to two cache lines.
            for (; n - c >= 128; c += 128) {
                for (int i = 0; i < 4; ++i) {
                    int32_t word;
                    std::memcpy(&word, bits + (c >> 3) + 4 * i, sizeof(word));
                    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(word), pick);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(out + c + 32 * i),
                                        _mm256_min_epu8(_mm256_and_si256(v, mask), one));
                }
            }
        }
        for (; c + 32 <= n; c += 32) {
            const uint32_t word = static_cast<uint32_t>(bits_at(bits, c));
            __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(word)), pick);
            v = _mm256_cmpeq_epi8(_mm256_and_si256(v, mask), mask);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(out + c), _mm256_and_si256(v, one));
        }
    }
    for (; c + 32 <= n; c += 32) {
        uint32_t word;
        std::memcpy(&word, bits + (c >> 3), 4);
        __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(word)), pick);
        v = _mm256_cmpeq_epi8(_mm256_and_si256(v, mask), mask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + c), _mm256_and_si256(v, one));
    }
    for (; c < n; ++c) {
        out[c] = static_cast<uint8_t>((bits[c >> 3] >> (c & 7)) & 1);
    }
}
#endif

struct ByteTable {
    uint64_t v[256];
    ByteTable() {
        for (int b = 0; b < 256; ++b) {
            uint64_t x = 0;
            for (int j = 0; j < 8; ++j) {
                x |= static_cast<uint64_t>((b >> j) & 1) << (8 * j);
            }
            v[b] = x;
        }
    }
};

void spread_u8_scalar(const uint8_t* bits, uint8_t* out, int64_t n) {
    static const ByteTable table;
    int64_t c = 0;
    if constexpr (std::endian::native == std::endian::little) {
        for (; c + 8 <= n; c += 8) {
            uint64_t v = table.v[bits[c >> 3]];
            std::memcpy(out + c, &v, 8);
        }
    }
    for (; c < n; ++c) {
        out[c] = static_cast<uint8_t>((bits[c >> 3] >> (c & 7)) & 1);
    }
}

template <typename T>
void spread_generic(const uint8_t* bits, char* out, int64_t n, int64_t stride_bytes) {
    for (int64_t c = 0; c < n; ++c) {
        T v = static_cast<T>((bits[c >> 3] >> (c & 7)) & 1);
        std::memcpy(out + c * stride_bytes, &v, sizeof(T));
    }
}

// --------------------------------------------------------------------------
// The gates that fire in a block

// Appends to fire, in order, the k < n with due[k] < bend, and returns how many (fire has room
// for n + 8).
int64_t scan_scalar(const int64_t* due, int64_t n, int64_t bend, int32_t* fire) {
    int64_t nf = 0;
    for (int64_t k = 0; k < n; ++k) {
        fire[nf] = static_cast<int32_t>(k);
        nf += due[k] < bend;
    }
    return nf;
}

#if SDIM_FE_X86
SDIM_FE_TARGET("avx512f,avx512vl")
int64_t scan_avx512(const int64_t* due, int64_t n, int64_t bend, int32_t* fire) {
    const __m512i be = _mm512_set1_epi64(bend);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int64_t nf = 0, k = 0;
    for (; k + 8 <= n; k += 8) {
        const __mmask8 m = _mm512_cmplt_epi64_mask(_mm512_loadu_si512(due + k), be);
        _mm256_mask_compressstoreu_epi32(fire + nf, m, idx);
        nf += std::popcount(static_cast<unsigned>(m));
        idx = _mm256_add_epi32(idx, eight);
    }
    for (; k < n; ++k) {
        fire[nf] = static_cast<int32_t>(k);
        nf += due[k] < bend;
    }
    return nf;
}

// The four lanes' indices of each 4-bit mask, packed to the front.
struct ScanLut {
    alignas(16) int32_t v[16][4];
    ScanLut() {
        for (int m = 0; m < 16; ++m) {
            int n = 0;
            for (int j = 0; j < 4; ++j) v[m][j] = 0;
            for (int j = 0; j < 4; ++j) {
                if ((m >> j) & 1) v[m][n++] = j;
            }
        }
    }
};

SDIM_FE_TARGET("avx2")
int64_t scan_avx2(const int64_t* due, int64_t n, int64_t bend, int32_t* fire) {
    static const ScanLut lut;
    const __m256i be = _mm256_set1_epi64x(bend);
    int64_t nf = 0, k = 0;
    for (; k + 4 <= n; k += 4) {
        const __m256i lt = _mm256_cmpgt_epi64(be, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(due + k)));
        const int m = _mm256_movemask_pd(_mm256_castsi256_pd(lt));
        const __m128i at = _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(lut.v[m])),
                                         _mm_set1_epi32(static_cast<int>(k)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(fire + nf), at);
        nf += std::popcount(static_cast<unsigned>(m));
    }
    for (; k < n; ++k) {
        fire[nf] = static_cast<int32_t>(k);
        nf += due[k] < bend;
    }
    return nf;
}
#endif

// --------------------------------------------------------------------------
// The sampler

// How the gates of one noise draw an event's Pauli (shared by every gate with the same noise),
// without a branch on the outcome.  The draws of sdim.frame_events._draw_table and _draw2 at q =
// 2 are functions of the next outputs: the outcome index of the first output r is the number of
// thresholds at most r >> 11, and the outcome gives the bits (x1 | z1 << 1 | x2 << 2 | z2 << 3)
// and the outputs it takes after r (`ext`).
//   * A table's search finds the first cdf[i] > u for u = (r >> 11) 2**-53, so the outcome is
//     the number of cdf[i] <= u among the first size - 1, and cdf[i] <= u exactly when
//     ceil(cdf[i] 2**53) <= r >> 11 (u and cdf[i] 2**53 are exact).  A pauli_probs class
//     draws below(1), one output that is always 0, for each nonzero exponent.
//   * N1 "d" draws 1 + below(3) with the high word h = r >> 32: below(3) is 1 from h =
//     ceil(2**32 / 3) on and 2 from ceil(2**33 / 3) on, and rejects only h = 0 (then
//     draw_rare draws again as below does).  N1 "f" and "p" draw below(1).
//   * Two-qudit uniform noise (`pair`) draws below(2), the top bit, four times, and again while
//     all four are 0.
struct DrawCls {
    int64_t thr[15];
    uint8_t pat[16];
    uint8_t ext[16];
    double inv, lk;          // 1 / log(1 - p) and log(1 - p)
    int64_t rare_below;      // N1 "d": r >> 11 below this rejects
    int64_t toff, tsize;     // a table the thresholds cannot hold: draw_table's search
    int64_t coff;            // PER_SHOT: the gate's distribution in cdf_data
    int32_t nthr;
    uint8_t kind, mode, pair, slow;
    uint8_t ext0;            // the most likely ext
    uint8_t pad[7];
};

// A noise gate, one cache line: its DrawCls, its mode, and how an event flips its columns in a
// detector row, by its format `fmt`:
//   kOut: components 0 and 1 only, within 2 windows of 8 bytes of the row (from bytes base[w];
//     a single window repeats with zero masks): the 64-bit XOR mask of each for bits = 1, 2, 3.
//   kSel1: one window, with a 64-bit mask per component, XORed in when it is drawn.
//   kEnt: n byte entries (see `entry`), padded to an even count with entries that XOR 0.
//   kList, kListObs: ent[0], ent[1] the start and count (a multiple of 4) of its entries in
//     `list_`; kListObs gates have observables' columns, entries of the observable rows from
//     offset kObsBit on.
//   kNone: no columns.
// Windows read and write 8 bytes from their base, which may pass the row's end into the next
// row or the padding after the last, with zeros there.
struct alignas(64) GRec {
    uint32_t cls;
    uint8_t fmt;
    uint8_t mode;
    uint8_t n;
    uint8_t pad;
    union {
        struct {
            uint32_t base[2];
            uint64_t m[2][3];
        } out;
        struct {
            uint32_t base[2];
            uint64_t m[4];
        } sel;
        uint32_t ent[14];
    };
};
static_assert(sizeof(GRec) == 64);
constexpr uint8_t kNone = 0, kOut = 1, kSel1 = 3, kEnt = 4, kList = 5, kListObs = 6;
constexpr uint32_t kInl = 14;
constexpr uint32_t kOffBits = 22, kObsBit = uint32_t{1} << (kOffBits - 1);

// A byte entry: the byte at offset `off` of a row XORs `mask` when the event's component `comp`
// is drawn.
constexpr uint32_t entry(uint32_t off, uint32_t comp, uint32_t mask) {
    return off | (comp << kOffBits) | (mask << (kOffBits + 2));
}

// A run's scratch.  The gates wait for the block of their next hit (block b in slot b % slots)
// while it is fewer than `slots` blocks ahead, else in `far`, which moves into the slots every
// slots / 2 blocks.  A slot is a bitset over the gates in `ring` when the bitsets are few
// (EventRunner::ring_), else a list in `lists`, put in gate order through the bitset `cur`
// (zero between blocks).  `det` holds a block's detector rows (nbd_ bytes each, one after the
// other) and `obs` its observable rows (nbo_ bytes each); both are zero between blocks.
struct Scratch {
    std::vector<uint64_t> ring, cur;
    std::vector<std::vector<int32_t>> lists;
    std::vector<int32_t> far, fire;
    std::vector<int64_t> due;
    std::vector<uint64_t> det, obs;
    std::unique_ptr<StreamBuf> stream = std::make_unique<StreamBuf>();
};

class EventRunner {
public:
    using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64M = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using I32 = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64M = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using U8 = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    EventRunner(I64M gate, I32 comp_cols, I64 every, I64 cdf_offset, F64 cdf_data, int64_t cdf_len, I64 table_offset,
                I64 table_size, F64 table_cdf, I64M table_exponents, U64M polys_full, U8 consts, int64_t n_det,
                int64_t n_obs, int64_t block, F64 ln_c, F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo,
                double ln2, double ln2_lo, const std::string& isa)
        : n_det_(n_det), n_obs_(n_obs), block_(block), cdf_len_(cdf_len) {
        if (gate.shape(1) != 8 || ln_c.shape(0) != 256 || inv_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 ||
            inv_k_hi.shape(0) != 12 || inv_k_lo.shape(0) != 12 || table_exponents.shape(1) != 4 ||
            polys_full.shape(1) != 4 || consts.shape(0) != static_cast<size_t>(n_det + n_obs) || block < 64 ||
            (block & (block - 1)) || n_det < 0 || n_obs < 0) {
            throw nb::value_error("EventRunner: inconsistent arguments");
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
            throw nb::value_error("EventRunner: unsupported instruction set");
        }
        isa_ = chosen;
        // A row: the detectors' bits in nbd_ bytes, the observables' in nbo_ bytes of their own
        // rows, little-endian bit order within a byte (an entry's offset: kObsBit + byte for an
        // observable).
        nbd_ = (n_det + 7) >> 3;
        nbo_ = (n_obs + 7) >> 3;
        if (nbd_ >= static_cast<int64_t>(kObsBit) || nbo_ >= static_cast<int64_t>(kObsBit)) {
            throw nb::value_error("EventRunner: too many columns");
        }
        const int64_t ncols = n_det + n_obs;
        auto byte_bit = [&](int64_t c, uint32_t& off, uint32_t& bit) {
            if (c < 0 || c >= ncols) throw nb::value_error("EventRunner: a column is out of range");
            const int64_t i = c < n_det ? c : c - n_det;
            off = static_cast<uint32_t>((c < n_det ? 0 : kObsBit) + (i >> 3));
            bit = static_cast<uint32_t>(i & 7);
        };
        templ_det_.assign(static_cast<size_t>(nbd_ + 8), 0);
        templ_obs_.assign(static_cast<size_t>(nbo_ + 8), 0);
        for (int64_t c = 0; c < ncols; ++c) {
            if (consts.data()[c] & 1) {
                uint32_t off, bit;
                byte_bit(c, off, bit);
                if (off & kObsBit) {
                    templ_obs_[off - kObsBit] ^= static_cast<uint8_t>(1u << bit);
                    templ_any_ = true;
                } else {
                    templ_det_[off] ^= static_cast<uint8_t>(1u << bit);
                    templ_any_ = true;
                }
            }
        }
        const int64_t g = static_cast<int64_t>(gate.shape(0));
        num_gates_ = g;
        if (g >= (int64_t{1} << 31)) throw nb::value_error("EventRunner: too many gates");
        num_runs_ = static_cast<int64_t>(polys_full.shape(0));
        recs_.resize(static_cast<size_t>(g));
        std::vector<uint32_t> runs(static_cast<size_t>(g));
        std::map<std::string, uint32_t> classes;
        const int64_t n_list = static_cast<int64_t>(comp_cols.shape(0));
        for (int64_t k = 0; k < g; ++k) {
            const int64_t* row = gate.data() + 8 * k;
            double lk;
            std::memcpy(&lk, row + 1, 8);
            const int64_t meta = row[2];
            const int kind = static_cast<int>(meta & 255);
            const int mode = static_cast<int>((meta >> 8) & 255);
            const int64_t nruns = meta >> 16;
            if (nruns > num_runs_ || nruns < 0 || mode > kPerShot) {
                throw nb::value_error("EventRunner: a gate's record is inconsistent");
            }
            runs[k] = static_cast<uint32_t>(nruns);
            // The gate's columns, component by component.
            std::vector<std::pair<uint32_t, int64_t>> cols;  // (component, column)
            const int64_t ends = row[3];
            if (ends < 0) {
                const int32_t* c32 = reinterpret_cast<const int32_t*>(row + 4);
                for (int t = 0; t < 8; ++t) {
                    const int comp = static_cast<int>((ends >> (3 * t)) & 7);
                    if (comp < 4) cols.emplace_back(static_cast<uint32_t>(comp), c32[t]);
                }
            } else {
                const uint64_t start = static_cast<uint64_t>(row[4]);
                const uint64_t e = static_cast<uint64_t>(ends);
                const uint64_t e0 = e & 0xFFFF, e1 = (e >> 16) & 0xFFFF, e2 = (e >> 32) & 0xFFFF, e3 = e >> 48;
                if (e0 > e1 || e1 > e2 || e2 > e3 || start > static_cast<uint64_t>(n_list) ||
                    e3 > static_cast<uint64_t>(n_list) - start) {
                    throw nb::value_error("EventRunner: a gate's columns are out of range");
                }
                const uint64_t bounds[5] = {0, e0, e1, e2, e3};
                for (uint32_t i = 0; i < 4; ++i) {
                    for (uint64_t t = bounds[i]; t < bounds[i + 1]; ++t) {
                        cols.emplace_back(i, comp_cols.data()[start + t]);
                    }
                }
            }
            if ((kind == kPauliTable || kind == kPauliClass) && mode != kNever && mode != kPerShot) {
                if (k >= static_cast<int64_t>(table_offset.shape(0)) ||
                    k >= static_cast<int64_t>(table_size.shape(0))) {
                    throw nb::value_error("EventRunner: a gate's table is out of range");
                }
                int64_t off = table_offset.data()[k], size = table_size.data()[k];
                if (off < 0 || size < 1 ||
                    off > static_cast<int64_t>(table_cdf.shape(0)) - size ||
                    off > static_cast<int64_t>(table_exponents.shape(0)) - size) {
                    throw nb::value_error("EventRunner: a gate's table is out of range");
                }
            }
            if (mode == kPerShot) {
                if (k >= static_cast<int64_t>(cdf_offset.shape(0)) || cdf_len < 1 || cdf_offset.data()[k] < 0 ||
                    cdf_offset.data()[k] > static_cast<int64_t>(cdf_data.shape(0)) - cdf_len) {
                    throw nb::value_error("EventRunner: a gate's distribution is out of range");
                }
            }
            DrawCls C = make_class(kind, mode, lk, k, table_offset, table_size, table_cdf, table_exponents,
                                   cdf_offset);
            // The components an event can draw; the others' columns never flip.
            unsigned live = 0;
            if (mode == kPerShot || C.pair) {
                live = 15;
            } else if (mode != kNever) {
                if (C.slow) {
                    for (int64_t i = 0; i < C.tsize; ++i) live |= table_bits(kind, table_exponents.data() + 4 * (C.toff + i));
                } else {
                    for (int i = 0; i <= C.nthr; ++i) live |= C.pat[i];
                }
            }
            std::string key(reinterpret_cast<const char*>(&C), sizeof(C));
            auto it = classes.find(key);
            uint32_t ci;
            if (it == classes.end()) {
                ci = static_cast<uint32_t>(cls_.size());
                classes.emplace(std::move(key), ci);
                cls_.push_back(C);
            } else {
                ci = it->second;
            }
            // Byte entries: the columns of a component in the same byte XOR into one mask.
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> masks;  // (offset, component) -> mask
            for (const auto& [comp, c] : cols) {
                uint32_t off, bit;
                byte_bit(c, off, bit);
                if (!((live >> comp) & 1)) continue;
                masks[{off, comp}] ^= 1u << bit;
            }
            std::vector<uint32_t> ents;
            bool obs = false;
            for (const auto& [key2, mask] : masks) {
                if (mask) {
                    ents.push_back(entry(key2.first, key2.second, mask));
                    obs = obs || (key2.first & kObsBit);
                }
            }
            GRec& r = recs_[k];
            std::memset(&r, 0, sizeof(r));
            r.cls = ci;
            r.mode = static_cast<uint8_t>(mode);
            set_format(r, ents, obs);
        }
        // The fill runs before each gate only grow along the gates: run r is jumped before the
        // first gate from run_gate_[r] on that draws.
        run_gate_.assign(static_cast<size_t>(num_runs_), static_cast<int32_t>(g));
        for (int64_t k = 0; k < g; ++k) {
            if (k && runs[k] < runs[k - 1]) throw nb::value_error("EventRunner: a gate's record is inconsistent");
            for (uint32_t r = k ? runs[k - 1] : 0; r < runs[k]; ++r) run_gate_[r] = static_cast<int32_t>(k);
        }
        every_.assign(every.data(), every.data() + every.shape(0));
        for (int64_t k : every_) {
            if (k < 0 || k >= g) throw nb::value_error("EventRunner: `every` is out of range");
        }
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        polys_full_.assign(polys_full.data(), polys_full.data() + 4 * polys_full.shape(0));
        nwg_ = (g + 63) >> 6;
        // The slots: bitsets within about 128 KiB (a power of 2, up to 128) if they reach 4096
        // shots ahead, else 128 lists.
        slots_ = 2;
        while (slots_ < 128 && slots_ * 2 * std::max<int64_t>(nwg_, 1) * 8 <= (int64_t{1} << 17)) slots_ *= 2;
        ring_ = slots_ * block >= 4096;
        if (!ring_) slots_ = 128;
        // A scan of every gate's next hit in each block (`dense_`) unless the gates fire in under
        // 2% of the blocks, counting a gate of x = block * -log(1 - p) expected events per block
        // as x / (1 + x), a little below its chance 1 - exp(-x): the scan costs a compare per
        // gate and block, the schedule a few memory updates per event.
        double fires = 0.0;
        for (int64_t k = 0; k < g; ++k) {
            const int mode = recs_[k].mode;
            if (mode == kGeometric) {
                const double x = static_cast<double>(block) * -cls_[recs_[k].cls].lk;
                fires += x / (1.0 + x);
            } else if (mode != kNever) {
                fires += 1.0;
            }
        }
        dense_ = fires >= 0.02 * static_cast<double>(g);
    }

    // Draws the shots first .. last - 1 of `shots` (see sdim.frame_events._event_run) into rows
    // 0 .. last - first - 1 of det_out and obs_out.
    void run(int64_t first, int64_t last, int64_t shots, nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig> rng_arr,
             nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> next_arr, U64M polys_last, nb::ndarray<> det_out,
             nb::ndarray<> obs_out, bool packed, bool warm) {
        if (rng_arr.shape(0) != 4 || static_cast<int64_t>(next_arr.shape(0)) != num_gates_ ||
            polys_last.shape(1) != 4 || static_cast<int64_t>(polys_last.shape(0)) != num_runs_ || first < 0 ||
            last < first || last > shots || first % block_) {
            throw nb::value_error("EventRunner.run: inconsistent arguments");
        }
        Out det = out_of(det_out, n_det_, packed, last - first);
        Out obs = out_of(obs_out, n_obs_, packed, last - first);
        if (last == first) {
            return;
        }
        uint64_t* state = rng_arr.data();
        int64_t* next = next_arr.data();
        // A geometric gate's next hit is a row of this call or later (each call leaves it at last or past it).
        for (int64_t k = 0; k < num_gates_; ++k) {
            if (recs_[k].mode == kGeometric && next[k] < first) {
                throw nb::value_error("EventRunner.run: a gate's next hit is before `first`");
            }
        }
        // The jumps of the full blocks as matrix products, once there are enough of them to pay
        // for the matrices (made here, under the GIL, and never changed after).
        const int64_t full_blocks = (last - first) / block_;
        if (!tables_made_ && num_runs_ && full_blocks * num_runs_ >= kTableJumps) make_tables(full_blocks);
        const bool tables = tables_made_;
        // Streaming stores for a large detector output on pages already faulted in (`warm`): on
        // fresh pages the kernel's zeroing has just brought the lines into the cache, and
        // streaming stores there cost more than plain ones.
        const int64_t det_bytes = (last - first) * (packed ? nbd_ : n_det_ * det.itemsize);
        const bool nt = warm && det_bytes >= kStreamBytes && (isa_ == Isa::avx512 || isa_ == Isa::avx2);
        const uint64_t* pl = polys_last.data();
        std::unique_ptr<Scratch> sc = take();
        {
            nb::gil_scoped_release release;
            if (dense_) {
                run_blocks_t<kScan>(first, last, shots, state, next, pl, det, obs, packed, tables, nt, *sc);
            } else if (ring_) {
                run_blocks_t<kRing>(first, last, shots, state, next, pl, det, obs, packed, tables, nt, *sc);
            } else {
                run_blocks_t<kLists>(first, last, shots, state, next, pl, det, obs, packed, tables, nt, *sc);
            }
#if SDIM_FE_X86
            if (nt) _mm_sfence();
#endif
        }
        give(std::move(sc));
    }

    bool dense() const { return dense_; }
    void set_dense(bool v) { dense_ = v; }

private:
    static unsigned table_bits(int kind, const int64_t* ex) {
        if (kind == kPauliClass) {
            return static_cast<unsigned>((ex[0] != 0) | ((ex[1] != 0) << 1) | ((ex[2] != 0) << 2) | ((ex[3] != 0) << 3));
        }
        return static_cast<unsigned>((ex[0] & 1) | ((ex[1] & 1) << 1) | ((ex[2] & 1) << 2) | ((ex[3] & 1) << 3));
    }

    // The format of a gate's record from its byte entries (see GRec): the cheapest to apply that
    // its record holds.
    void set_format(GRec& r, std::vector<uint32_t>& ents, bool obs) {
        if (ents.empty()) {
            r.fmt = kNone;
            return;
        }
        auto off_of = [](uint32_t x) { return x & ((uint32_t{1} << kOffBits) - 1); };
        auto comp_of = [](uint32_t x) { return (x >> kOffBits) & 3; };
        auto mask_of = [](uint32_t x) { return x >> (kOffBits + 2); };
        if (!obs && std::endian::native == std::endian::little) {
            // Windows of 8 bytes, greedily from the lowest byte (entries are sorted by offset).
            std::vector<uint32_t> bases;
            unsigned live = 0;
            for (uint32_t x : ents) {
                if (bases.empty() || off_of(x) >= bases.back() + 8) bases.push_back(off_of(x));
                live |= 1u << comp_of(x);
            }
            auto window_mask = [&](size_t w, unsigned comps) {
                uint64_t m = 0;
                for (uint32_t x : ents) {
                    const uint32_t off = off_of(x);
                    if (off >= bases[w] && off < bases[w] + 8 && ((comps >> comp_of(x)) & 1)) {
                        m ^= static_cast<uint64_t>(mask_of(x)) << (8 * (off - bases[w]));
                    }
                }
                return m;
            };
            if ((live & ~3u) == 0 && bases.size() <= 2) {
                // (One window: the second is the first with zero masks.)
                r.fmt = kOut;
                for (size_t w = 0; w < 2; ++w) {
                    r.out.base[w] = bases[std::min(w, bases.size() - 1)];
                    for (unsigned b = 1; b <= 3; ++b) r.out.m[w][b - 1] = w < bases.size() ? window_mask(w, b) : 0;
                }
                return;
            }
            if (bases.size() == 1) {
                r.fmt = kSel1;
                r.sel.base[0] = bases[0];
                for (unsigned c = 0; c < 4; ++c) r.sel.m[c] = window_mask(0, 1u << c);
                return;
            }
        }
        if (!obs && ents.size() <= kInl) {
            ents.resize((ents.size() + 1) & ~size_t{1}, entry(0, 0, 0));
            r.fmt = kEnt;
            r.n = static_cast<uint8_t>(ents.size());
            std::copy(ents.begin(), ents.end(), r.ent);
            return;
        }
        ents.resize((ents.size() + 3) & ~size_t{3}, entry(0, 0, 0));
        if (list_.size() + ents.size() >= (size_t{1} << 32)) throw nb::value_error("EventRunner: too many columns");
        r.fmt = obs ? kListObs : kList;
        r.ent[0] = static_cast<uint32_t>(list_.size());
        r.ent[1] = static_cast<uint32_t>(ents.size());
        list_.insert(list_.end(), ents.begin(), ents.end());
    }

    DrawCls make_class(int kind, int mode, double lk, int64_t k, const I64& table_offset, const I64& table_size,
                       const F64& table_cdf, const I64M& table_exponents, const I64& cdf_offset) const {
        DrawCls C;
        std::memset(&C, 0, sizeof(C));
        C.kind = static_cast<uint8_t>(kind);
        C.mode = static_cast<uint8_t>(mode);
        C.lk = lk;
        C.inv = 1.0 / lk;
        for (int i = 0; i < 15; ++i) C.thr[i] = INT64_MAX;
        if (mode == kNever) return C;
        if (mode == kPerShot) {
            C.coff = cdf_offset.data()[k];
            return C;
        }
        if (kind == kN1D) {
            C.nthr = 2;
            C.thr[0] = int64_t{1431655766} << 21;
            C.thr[1] = int64_t{2863311531} << 21;
            C.pat[0] = 1;
            C.pat[1] = 2;
            C.pat[2] = 3;
            C.rare_below = int64_t{1} << 21;
        } else if (kind == kN1F) {
            C.pat[0] = 1;
        } else if (kind == kN1P) {
            C.pat[0] = 2;
        } else if (kind == kPauliTable || kind == kPauliClass) {
            const int64_t off = table_offset.data()[k], size = table_size.data()[k];
            const double* cdf = table_cdf.data() + off;
            bool ok = size - 1 <= 15;
            for (int64_t i = 0; ok && i + 1 < size; ++i) {
                ok = std::isfinite(cdf[i]) && (i == 0 || cdf[i - 1] <= cdf[i]);
            }
            if (!ok) {
                C.slow = 1;
                C.toff = off;
                C.tsize = size;
                return C;
            }
            C.nthr = static_cast<int32_t>(size - 1);
            for (int64_t i = 0; i + 1 < size; ++i) {
                // ceil(cdf[i] 2**53), exact: cdf[i] 2**53 is a double, below 2**53 + 1 where it counts.
                const double x = cdf[i] * 9007199254740992.0;
                int64_t t;
                if (!(x > 0.0)) {
                    t = 0;
                } else if (x >= 18014398509481984.0) {
                    t = INT64_MAX;
                } else {
                    t = static_cast<int64_t>(x);
                    if (static_cast<double>(t) < x) ++t;
                }
                C.thr[i] = t;
            }
            double best = -1.0;
            for (int64_t i = 0; i < size; ++i) {
                const unsigned bits = table_bits(kind, table_exponents.data() + 4 * (off + i));
                C.pat[i] = static_cast<uint8_t>(bits);
                C.ext[i] = static_cast<uint8_t>(kind == kPauliClass ? std::popcount(bits) : 0);
                const double prob = cdf[i] - (i ? cdf[i - 1] : 0.0);
                if (prob > best) {
                    best = prob;
                    C.ext0 = C.ext[i];
                }
            }
        } else {
            C.pair = 1;
        }
        return C;
    }

    // The matrices of the jumps that this call's full blocks take often enough to pay for them
    // (a matrix costs about kTableCost jumps), at most kMaxTables.
    void make_tables(int64_t full_blocks) {
        std::vector<int32_t> which(static_cast<size_t>(num_runs_), -1);
        std::vector<int64_t> same(static_cast<size_t>(num_runs_), 0);  // runs with the first such run's poly
        std::vector<int64_t> first_of(static_cast<size_t>(num_runs_), -1);
        for (int64_t r = 0; r < num_runs_; ++r) {
            const uint64_t* p = polys_full_.data() + 4 * r;
            int64_t f = r;
            for (int64_t s = 0; s < r; ++s) {
                if (first_of[s] == s && std::memcmp(p, polys_full_.data() + 4 * s, 32) == 0) {
                    f = s;
                    break;
                }
            }
            first_of[r] = f;
            ++same[f];
        }
        std::vector<JumpTable> made;
        for (int64_t r = 0; r < num_runs_; ++r) {
            const int64_t f = first_of[r];
            if (f == r) {
                if (full_blocks * same[r] < kTableCost || static_cast<int64_t>(made.size()) >= kMaxTables) continue;
                which[r] = static_cast<int32_t>(made.size());
                made.emplace_back();
                made.back().build(polys_full_.data() + 4 * r);
            } else {
                which[r] = which[f];
            }
        }
        tables_ = std::move(made);
        table_of_ = std::move(which);
        tables_made_ = true;
    }

    Out out_of(nb::ndarray<>& a, int64_t cols, bool packed, int64_t rows) {
        if (a.ndim() != 2 || a.device_type() != nb::device::cpu::value) {
            throw nb::value_error("EventRunner.run: the outputs must be 2-D arrays in memory");
        }
        auto dt = a.dtype();
        bool integer = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
                       dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) ||
                       dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool);
        Out o;
        o.itemsize = dt.bits / 8;
        if (!integer || dt.lanes != 1 || (o.itemsize != 1 && o.itemsize != 2 && o.itemsize != 4 && o.itemsize != 8) ||
            (packed && o.itemsize != 1)) {
            throw nb::value_error("EventRunner.run: the outputs must be integer arrays (uint8 when bit-packed)");
        }
        int64_t want = packed ? (cols + 7) >> 3 : cols;
        if (static_cast<int64_t>(a.shape(0)) < rows || static_cast<int64_t>(a.shape(1)) != want) {
            throw nb::value_error("EventRunner.run: an output has the wrong shape");
        }
        o.data = static_cast<char*>(a.data());
        o.rows = rows;
        o.cols = cols;
        o.s0 = a.stride(0) * o.itemsize;
        o.s1 = a.stride(1) * o.itemsize;
        return o;
    }

    std::unique_ptr<Scratch> take() {
        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            if (!pool_.empty()) {
                auto s = std::move(pool_.back());
                pool_.pop_back();
                return s;
            }
        }
        auto s = std::make_unique<Scratch>();
        if (ring_) {
            s->ring.assign(static_cast<size_t>(slots_ * std::max<int64_t>(nwg_, 1)), 0);
        } else {
            s->lists.resize(static_cast<size_t>(slots_));
            s->cur.assign(static_cast<size_t>(std::max<int64_t>(nwg_, 1)), 0);
        }
        s->far.reserve(static_cast<size_t>(num_gates_));
        s->fire.assign(static_cast<size_t>(num_gates_ + 8), 0);
        s->due.assign(static_cast<size_t>(num_gates_ + 8), 0);
        // (Two words of padding after the last row: the spreads read 9 bytes from a row's last bit.)
        s->det.assign(static_cast<size_t>((block_ * nbd_ + 7) / 8 + 2), 0);
        s->obs.assign(static_cast<size_t>((block_ * nbo_ + 7) / 8 + 2), 0);
        return s;
    }

    void give(std::unique_ptr<Scratch> s) {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        if (pool_.size() < 2) pool_.push_back(std::move(s));
    }

    // Gate k into the slot of block nb if the slots reach it (from block cur), else into far.
    template <bool Ring>
    SDIM_FE_INLINE void schedule(Scratch& sc, uint64_t* ring, int32_t k, int64_t nb, int64_t cur) const {
        if (SDIM_FE_LIKELY(nb < cur + slots_)) {
            if (Ring) {
                ring[(nb & (slots_ - 1)) * nwg_ + (k >> 6)] |= uint64_t{1} << (k & 63);
            } else {
                sc.lists[nb & (slots_ - 1)].push_back(k);
            }
        } else {
            sc.far.push_back(k);
        }
    }

    // XORs the entry x into the row when its component is drawn.
    SDIM_FE_INLINE static void apply(uint8_t* row, uint32_t x, unsigned bits) {
        const uint32_t sel = 0u - ((bits >> ((x >> kOffBits) & 3)) & 1u);
        row[x & ((uint32_t{1} << kOffBits) - 1)] ^= static_cast<uint8_t>((x >> (kOffBits + 2)) & sel);
    }

    // The event `bits` of gate R on the detector row `row` (observable row `orow`).
    SDIM_FE_INLINE void toggle(uint8_t* row, uint8_t* orow, const GRec& R, unsigned bits) const {
        switch (R.fmt) {
            case kOut: {
                const unsigned i = (bits & 3) - 1;
                if (SDIM_FE_UNLIKELY(i > 2)) return;
                xor64(row + R.out.base[0], R.out.m[0][i]);
                xor64(row + R.out.base[1], R.out.m[1][i]);
                return;
            }
            case kSel1: {
                const uint64_t m = (R.sel.m[0] & (0 - static_cast<uint64_t>(bits & 1))) ^
                                   (R.sel.m[1] & (0 - static_cast<uint64_t>((bits >> 1) & 1))) ^
                                   (R.sel.m[2] & (0 - static_cast<uint64_t>((bits >> 2) & 1))) ^
                                   (R.sel.m[3] & (0 - static_cast<uint64_t>((bits >> 3) & 1)));
                xor64(row + R.sel.base[0], m);
                return;
            }
            case kEnt: {
                const uint32_t* e = R.ent;
                for (uint32_t i = 0; i < R.n; i += 2) {
                    apply(row, e[i], bits);
                    apply(row, e[i + 1], bits);
                }
                return;
            }
            case kNone: return;
            default: break;
        }
        const uint32_t* l = list_.data() + R.ent[0];
        const uint32_t n = R.ent[1];
        if (SDIM_FE_LIKELY(R.fmt == kList)) {
            for (uint32_t i = 0; i < n; i += 4) {
                apply(row, l[i], bits);
                apply(row, l[i + 1], bits);
                apply(row, l[i + 2], bits);
                apply(row, l[i + 3], bits);
            }
            return;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = l[i];
            if (x & kObsBit) {
                apply(orow, x - kObsBit, bits);
            } else {
                apply(row, x, bits);
            }
        }
    }

    // _draw_table at q = 2 by its search (tables the thresholds cannot hold).
    unsigned draw_table(Stream& rng, const DrawCls& C) const {
        double u = rng.unit();
        int64_t lo = C.toff;
        int64_t hi = lo + C.tsize - 1;
        while (lo < hi) {
            int64_t mid = (lo + hi) >> 1;
            if (table_cdf_[mid] > u) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        const int64_t* ex = table_exp_.data() + 4 * lo;
        int64_t x1 = ex[0], z1 = ex[1], x2 = ex[2], z2 = ex[3];
        if (C.kind == kPauliClass) {
            if (x1 != 0) x1 = 1 + rng.below(1);
            if (z1 != 0) z1 = 1 + rng.below(1);
            if (x2 != 0) x2 = 1 + rng.below(1);
            if (z2 != 0) z2 = 1 + rng.below(1);
        }
        return static_cast<unsigned>((x1 & 1) | ((z1 & 1) << 1) | ((x2 & 1) << 2) | ((z2 & 1) << 3));
    }

    // The Pauli of an event (see DrawCls), with at least 8 outputs readable: both forms of the
    // draw from the next outputs, and one branch for the rare cases (a pair of zeros, N1 "d"'s
    // rejection, an outcome that takes other than the usual outputs, a searched table).
    SDIM_FE_INLINE unsigned draw(Stream& rng, const DrawCls& C) const {
        const uint64_t* raw = rng.b->raw + rng.pos;
        const unsigned pb = static_cast<unsigned>((raw[0] >> 63) | ((raw[1] >> 63) << 1) | ((raw[2] >> 63) << 2) |
                                                  ((raw[3] >> 63) << 3));
        const int64_t v = static_cast<int64_t>(raw[0] >> 11);
        unsigned idx = static_cast<unsigned>(v >= C.thr[0]) + static_cast<unsigned>(v >= C.thr[1]) +
                       static_cast<unsigned>(v >= C.thr[2]);
        if (SDIM_FE_UNLIKELY(C.nthr > 3)) {
            for (int i = 3; i < C.nthr; ++i) idx += static_cast<unsigned>(v >= C.thr[i]);
        }
        const bool pair = C.pair != 0;
        const unsigned bits = pair ? pb : C.pat[idx];
        const bool rare = (pair & (pb == 0)) | (v < C.rare_below) | (C.ext[idx] != C.ext0) | (C.slow != 0);
        if (SDIM_FE_UNLIKELY(rare)) return draw_rare(rng, C, idx);
        rng.pos += pair ? 4 : 1 + C.ext0;
        return bits;
    }

    SDIM_FE_NOINLINE unsigned draw_rare(Stream& rng, const DrawCls& C, unsigned idx) const {
        if (C.slow) {
            const unsigned bits = draw_table(rng, C);
            rng.ensure(1);
            return bits;
        }
        if (C.pair) {
            unsigned bits = 0;
            while (bits == 0) {
                rng.ensure(5);
                const uint64_t* raw = rng.b->raw + rng.pos;
                bits = static_cast<unsigned>((raw[0] >> 63) | ((raw[1] >> 63) << 1) | ((raw[2] >> 63) << 2) |
                                             ((raw[3] >> 63) << 3));
                rng.pos += 4;
            }
            return bits;
        }
        if (static_cast<int64_t>(rng.b->raw[rng.pos] >> 11) < C.rare_below) {
            // below(3) rejected its first output: draw as below does, from it on.
            int64_t r = 1 + rng.below(3);
            rng.ensure(1);
            return static_cast<unsigned>((r & 1) | (((r >> 1) & 1) << 1));
        }
        rng.pos += 1 + C.ext[idx];
        return C.pat[idx];
    }

    // _next_hit with the next output: the shot after s where the gate fires next, or limit.
    SDIM_FE_INLINE int64_t next_hit_at(Stream& rng, const DrawCls& C, int64_t s, int64_t limit) const {
        rng.ensure(1);
        const uint64_t r = rng.b->raw[rng.pos];
        const double l = rng.b->ln[rng.pos];
        ++rng.pos;
        const double inv = C.inv;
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
        double gap = skip(T_, skip_n(r), l, &C.lk, inv, room);
        if (gap >= static_cast<double>(room)) {
            return limit;
        }
        return s + 1 + static_cast<int64_t>(gap);
    }

    void emit_part(const uint8_t* bits, const Out& o, int64_t r, bool packed, int64_t at, bool nt = false) const {
        const int64_t n = o.cols;
        if (n == 0) return;
        char* dst = o.data + r * o.s0 + at;
        if (packed) {
            const int64_t nbytes = (n + 7) >> 3;
            if (o.s1 == 1) {
                std::memcpy(dst, bits, static_cast<size_t>(nbytes));
            } else {
                for (int64_t b = 0; b < nbytes; ++b) dst[b * o.s1] = static_cast<char>(bits[b]);
            }
            return;
        }
        switch (o.itemsize) {
            case 1:
                if (o.s1 == 1) {
#if SDIM_FE_X86
                    if (isa_ == Isa::avx512 && has_avx512bw()) {
                        spread_u8_avx512(bits, reinterpret_cast<uint8_t*>(dst), n, nt);
                        return;
                    }
                    if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
                        spread_u8_avx2(bits, reinterpret_cast<uint8_t*>(dst), n, nt);
                        return;
                    }
#endif
                    spread_u8_scalar(bits, reinterpret_cast<uint8_t*>(dst), n);
                } else {
                    spread_generic<uint8_t>(bits, dst, n, o.s1);
                }
                return;
            case 2: spread_generic<uint16_t>(bits, dst, n, o.s1); return;
            case 4: spread_generic<uint32_t>(bits, dst, n, o.s1); return;
            default: spread_generic<uint64_t>(bits, dst, n, o.s1); return;
        }
    }

    // Writes a block's rows (det and obs, `width` rows) XOR the template into rows r0 .. of the
    // outputs, and zeroes them.  Contiguous outputs take the block at once where its rows are
    // contiguous bits (bit-packed rows, or one value per detector when they fill whole bytes).
    void emit(uint8_t* det_rows, uint8_t* obs_rows, int64_t width, int64_t r0, const Out& det, const Out& obs,
              bool packed, bool nt) const {
        if (templ_any_) {
            for (int64_t r = 0; r < width; ++r) {
                for (int64_t b = 0; b < nbd_; ++b) det_rows[r * nbd_ + b] ^= templ_det_[b];
                for (int64_t b = 0; b < nbo_; ++b) obs_rows[r * nbo_ + b] ^= templ_obs_[b];
            }
        }
        if (nbd_) {
            const bool flat = det.s1 == (packed ? 1 : det.itemsize) &&
                              det.s0 == (packed ? nbd_ : n_det_ * det.itemsize) && (packed || det.itemsize == 1);
            if (flat && packed) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(det.data + r0 * det.s0);
#if SDIM_FE_X86
                if (nt && isa_ == Isa::avx512) {
                    copy_nt_avx512(dst, det_rows, width * nbd_);
                } else if (nt && isa_ == Isa::avx2) {
                    copy_nt_avx2(dst, det_rows, width * nbd_);
                } else
#endif
                {
                    std::memcpy(dst, det_rows, static_cast<size_t>(width * nbd_));
                }
            } else if (flat && n_det_ == 8 * nbd_) {
                Out all = det;
                all.cols = width * n_det_;
                emit_part(det_rows, all, 0, false, r0 * det.s0, nt);
            } else {
                for (int64_t r = 0; r < width; ++r) emit_part(det_rows + r * nbd_, det, r0 + r, packed, 0, nt);
            }
            std::memset(det_rows, 0, static_cast<size_t>(width * nbd_));
        }
        if (nbo_) {
            for (int64_t r = 0; r < width; ++r) emit_part(obs_rows + r * nbo_, obs, r0 + r, packed, 0);
            std::memset(obs_rows, 0, static_cast<size_t>(width * nbo_));
        }
    }

    // How a block finds its gates: a scan of every gate's next hit, or the schedule (a ring of
    // bitsets or lists, see Scratch).
    static constexpr int kScan = 0, kRing = 1, kLists = 2;

    // The gates of the block ending at bend in fire, in gate order (see scan_scalar).
    int64_t scan(const int64_t* due, int64_t bend, int32_t* fire) const {
#if SDIM_FE_X86
        if (isa_ == Isa::avx512) return scan_avx512(due, num_gates_, bend, fire);
        if (isa_ == Isa::avx2) return scan_avx2(due, num_gates_, bend, fire);
#endif
        return scan_scalar(due, num_gates_, bend, fire);
    }

    template <int Sched>
    void run_blocks_t(int64_t first, int64_t last, int64_t shots, uint64_t* state, int64_t* next,
                      const uint64_t* pl, const Out& det, const Out& obs, bool packed, bool tables, bool nt,
                      Scratch& sc) const {
        StreamBuf& sbuf = *sc.stream;
        sbuf.gen = Rng{state[0], state[1], state[2], state[3]};
        sbuf.want = StreamBuf::kMin;
        sbuf.most = num_runs_ ? 64 : StreamBuf::kBuf;
#if SDIM_FE_X86
        sbuf.vec = isa_ == Isa::avx512 && has_avx512_ln() ? 2 : (isa_ == Isa::avx2 || isa_ == Isa::avx512) ? 1 : 0;
#endif
        sbuf.T = &T_;
        Stream rng{&sbuf};
        const int64_t block = block_;
        const int64_t n_blocks = (last - first + block - 1) / block;
        int bshift = 0;
        while ((int64_t{1} << bshift) < block) ++bshift;
        constexpr bool Ring = Sched == kRing;
        uint64_t* ring = sc.ring.data();
        int32_t* fire = sc.fire.data();
        // The gates' next hits while the call runs (geometric gates; the others draw in every
        // block or never), written back at the end.
        int64_t* due = sc.due.data();
        for (int64_t k = 0; k < num_gates_; ++k) {
            const int mode = recs_[k].mode;
            due[k] = mode == kGeometric ? next[k] : (mode == kNever ? INT64_MAX : INT64_MIN);
        }
        const GRec* recs = recs_.data();
        const DrawCls* classes = cls_.data();
        const int32_t* run_gate = run_gate_.data();
        const int64_t D = nbd_, O = nbo_, nwg = nwg_, slots = slots_;
        uint8_t* det_rows = reinterpret_cast<uint8_t*>(sc.det.data());
        uint8_t* obs_rows = reinterpret_cast<uint8_t*>(sc.obs.data());
        sc.far.clear();
        for (auto& v : sc.lists) v.clear();
        if (Sched != kScan) {
            for (int64_t k = 0; k < num_gates_; ++k) {
                const int64_t h = due[k];
                if (recs[k].mode == kGeometric && h < last) {
                    schedule<Ring>(sc, ring, static_cast<int32_t>(k), (h - first) >> bshift, 0);
                }
            }
        }
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int64_t b0 = first + bk * block;
            const int64_t width = std::min(block, last - b0);
            const int64_t bend = b0 + width;
            const bool full = width == block;
            const uint64_t* polys = full ? polys_full_.data() : pl;
            if (Sched != kScan && bk && (bk & (slots / 2 - 1)) == 0 && !sc.far.empty()) {
                size_t kept = 0;
                for (size_t j = 0; j < sc.far.size(); ++j) {
                    const int32_t k = sc.far[j];
                    const int64_t nb = (due[k] - first) >> bshift;
                    if (nb < bk + slots) {
                        if (Ring) {
                            ring[(nb & (slots - 1)) * nwg + (k >> 6)] |= uint64_t{1} << (k & 63);
                        } else {
                            sc.lists[nb & (slots - 1)].push_back(k);
                        }
                    } else {
                        sc.far[kept++] = k;
                    }
                }
                sc.far.resize(kept);
            }
            int64_t consumed = 0;
            auto jump_to = [&](int64_t k) {
                while (consumed < num_runs_ && run_gate[consumed] <= k) {
                    const int32_t t = tables && full ? table_of_[consumed] : -1;
                    if (t >= 0) {
                        rng.jump_by(tables_[t]);
                    } else {
                        rng.jump(polys + 4 * consumed);
                    }
                    ++consumed;
                }
            };
            int64_t n_fire = 0;
            constexpr int64_t kAhead = 16;
            if (Sched == kScan) {
                n_fire = scan(due, bend, fire);
            } else {
                // The block's gates, in gate order.
                int64_t wlo = 0, whi = nwg;
                uint64_t* slot;
                if (Ring) {
                    slot = ring + (bk & (slots - 1)) * nwg;
                    for (int64_t k : every_) slot[k >> 6] |= uint64_t{1} << (k & 63);
                } else {
                    slot = sc.cur.data();
                    std::vector<int32_t>& list = sc.lists[bk & (slots - 1)];
                    for (int64_t k : every_) list.push_back(static_cast<int32_t>(k));
                    wlo = nwg;
                    whi = 0;
                    for (int32_t k : list) {
                        const int64_t w = k >> 6;
                        slot[w] |= uint64_t{1} << (k & 63);
                        wlo = std::min(wlo, w);
                        whi = std::max(whi, w + 1);
                    }
                    list.clear();
                }
                for (int64_t w = wlo; w < whi; ++w) {
                    uint64_t word = slot[w];
                    if (!word) continue;
                    slot[w] = 0;
                    do {
                        fire[n_fire++] = static_cast<int32_t>(w * 64 + std::countr_zero(word));
                        word &= word - 1;
                    } while (word);
                }
            }
            for (int64_t j = 0; j < std::min(n_fire, kAhead); ++j) {
                SDIM_FE_PREFETCH(&recs[fire[j]]);
            }
            for (int64_t j = 0; j < n_fire; ++j) {
                if (j + kAhead < n_fire) {
                    SDIM_FE_PREFETCH(&recs[fire[j + kAhead]]);
                    if (Sched != kScan) SDIM_FE_PREFETCH(&due[fire[j + kAhead]]);
                }
                const int32_t k = fire[j];
                const GRec& R = recs[k];
                jump_to(k);
                const DrawCls& C = classes[R.cls];
                const int mode = R.mode;
                if (SDIM_FE_LIKELY(mode == kGeometric)) {
                    int64_t h = due[k];
                    const double inv = C.inv;
                    const double ainv = inv < 0 ? -inv : inv;
                    while (true) {
                        rng.ensure(8);
                        const unsigned bits = draw(rng, C);
                        toggle(det_rows + (h - b0) * D, obs_rows + (h - b0) * O, R, bits);
                        // The next hit, as next_hit_at: when no integer is within delta of x, its
                        // floor gi is the skip (and past the call's shots, the next hit is
                        // `shots`); else next_hit_at's own steps decide.
                        const double x = rng.b->ln[rng.pos] * inv;
                        const bool small = x < 4503599627370496.0;
                        const int64_t gi = static_cast<int64_t>(small ? x : 0.0);
                        const double f = static_cast<double>(gi);
                        const double delta = (x + ainv) * kMargin;
                        if (SDIM_FE_LIKELY(small & (x - f > delta) & ((f + 1.0) - x > delta))) {
                            ++rng.pos;
                            if (gi < bend - 1 - h) {
                                h += 1 + gi;
                                continue;
                            }
                            h = gi >= shots - 1 - h ? shots : h + 1 + gi;
                            break;
                        }
                        h = next_hit_at(rng, C, h, shots);
                        if (h >= bend) break;
                    }
                    due[k] = h;
                    if (Sched != kScan && h < last) {
                        schedule<Ring>(sc, ring, k, (h - first) >> bshift, bk);
                    }
                } else if (mode == kAlways) {
                    for (int64_t s = 0; s < width; ++s) {
                        rng.ensure(8);
                        toggle(det_rows + s * D, obs_rows + s * O, R, draw(rng, C));
                    }
                } else if (mode == kPerShot) {
                    const double* cdf = cdf_data_.data() + C.coff;
                    const double first_cdf = cdf[0];
                    for (int64_t s = 0; s < width; ++s) {
                        double u = rng.unit();
                        if (u < first_cdf) continue;
                        int64_t lo = 1, hi = cdf_len_ - 1;
                        while (lo < hi) {
                            int64_t mid = (lo + hi) / 2;
                            if (cdf[mid] > u) {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        // _digits(lo, 2): x1 = lo >> 3, z1 = (lo >> 2) & 1, x2 = (lo >> 1) & 1, z2 = lo & 1.
                        unsigned bits = static_cast<unsigned>(((lo >> 3) & 1) | (((lo >> 2) & 1) << 1) |
                                                              (((lo >> 1) & 1) << 2) | ((lo & 1) << 3));
                        if (bits) toggle(det_rows + s * D, obs_rows + s * O, R, bits);
                    }
                }
            }
            jump_to(num_gates_);
            emit(det_rows, obs_rows, width, b0 - first, det, obs, packed, nt);
        }
        for (int64_t k = 0; k < num_gates_; ++k) {
            if (recs_[k].mode == kGeometric) next[k] = due[k];
        }
        const Rng end = rng.state();
        state[0] = end.s0;
        state[1] = end.s1;
        state[2] = end.s2;
        state[3] = end.s3;
    }

    LogTables T_{};
    int64_t n_det_, n_obs_, block_, cdf_len_;
    int64_t nbd_ = 0, nbo_ = 0, num_gates_ = 0, num_runs_ = 0, nwg_ = 0, slots_ = 2;
    static constexpr int64_t kTableJumps = 1024;  // jumps of a call before the matrices are considered
    static constexpr int64_t kTableCost = 1024;   // jumps of one poly that pay for its matrix
    static constexpr int64_t kMaxTables = 16;
    static constexpr int64_t kStreamBytes = int64_t{1} << 22;  // outputs from here on stream (warm pages)
    bool dense_ = false;
    bool ring_ = true;
    bool tables_made_ = false;
    Isa isa_ = Isa::scalar;
    std::vector<GRec> recs_;
    std::vector<DrawCls> cls_;
    std::vector<uint32_t> list_;
    std::vector<uint8_t> templ_det_, templ_obs_;
    bool templ_any_ = false;
    std::vector<int32_t> run_gate_;
    std::vector<int64_t> every_;
    std::vector<double> cdf_data_, table_cdf_;
    std::vector<int64_t> table_exp_;
    std::vector<uint64_t> polys_full_;
    std::vector<JumpTable> tables_;
    std::vector<int32_t> table_of_;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<Scratch>> pool_;
};

// --------------------------------------------------------------------------
// The q = 2 sampler on the chain stream of sdim.frame_chain
//
// Block by block, the groups of noise mechanisms whose events reach a column walk their
// positions with their own generators (four skip lanes and aux, keyed by the stream's seed, the
// block and the group), as sdim.frame_chain.walk_group does, and every event XORs the columns of
// its mechanism's outcome into the row of its shot.  A group that reaches no column is not walked:
// its draws are its own, so leaving them out changes no other group's.  The fills are another
// generator's, which this sampler never needs.

constexpr uint64_t kChainGolden = 0x9E3779B97F4A7C15ull;

#if SDIM_FE_X86
// The four independent skip lanes of one group, transposed once per walk.
struct ChainLanes {
    uint64_t s[4][4];

    explicit ChainLanes(const Rng* lanes) {
        for (int i = 0; i < 4; ++i) {
            s[0][i] = lanes[i].s0;
            s[1][i] = lanes[i].s1;
            s[2][i] = lanes[i].s2;
            s[3][i] = lanes[i].s3;
        }
    }

    SDIM_FE_TARGET("avx2")
    void draw(uint64_t* raw, int n) {
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0]));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1]));
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2]));
        __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3]));
        for (int i = 0; i < n; i += 4) {
            const __m256i m = _mm256_add_epi64(b, _mm256_slli_epi64(b, 2));
            const __m256i r = _mm256_or_si256(_mm256_slli_epi64(m, 7), _mm256_srli_epi64(m, 57));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw + i), _mm256_add_epi64(r, _mm256_slli_epi64(r, 3)));
            const __m256i t = _mm256_slli_epi64(b, 17);
            c = _mm256_xor_si256(c, a);
            d = _mm256_xor_si256(d, b);
            b = _mm256_xor_si256(b, c);
            a = _mm256_xor_si256(a, d);
            c = _mm256_xor_si256(c, t);
            d = _mm256_or_si256(_mm256_slli_epi64(d, 45), _mm256_srli_epi64(d, 19));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(s[0]), a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(s[1]), b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(s[2]), c);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(s[3]), d);
    }
};

// A batch can use integer gaps when every quotient fits and is clear of both
// integer boundaries. Otherwise the original skip test handles the whole batch.
SDIM_FE_TARGET("avx2")
bool chain_gaps_avx2(const double* ln, int32_t* gaps, int n, double inv) {
    const __m256d scale = _mm256_set1_pd(inv);
    const __m256d margin = _mm256_set1_pd(kMargin);
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d valid = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    for (int i = 0; i < n; i += 4) {
        const __m256d x = _mm256_mul_pd(_mm256_loadu_pd(ln + i), scale);
        const __m256d delta = _mm256_mul_pd(_mm256_sub_pd(x, scale), margin);
        const __m128i g = _mm256_cvttpd_epi32(x);
        const __m256d f = _mm256_cvtepi32_pd(g);
        const __m256d lo = _mm256_sub_pd(x, f);
        const __m256d hi = _mm256_sub_pd(_mm256_add_pd(f, one), x);
        valid = _mm256_and_pd(valid, _mm256_cmp_pd(_mm256_min_pd(lo, hi), delta, _CMP_GT_OQ));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(gaps + i), g);
    }
    return _mm256_movemask_pd(valid) == 15;
}
#endif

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

// A byte window of an outcome's columns: mask XORs into the 8 bytes from `off` of the shot's
// detector row (obs = 0) or observable row (obs = 1).
struct CWin {
    uint64_t mask;
    uint32_t off;
    uint32_t obs;
};

// A mechanism's columns in ChainRunner, by the place b of each coordinate in its group's
// coordinates: the windows start[b] .. start[b + 1] - 1, inline (fmt 0: off has kObsWin set for an
// observable row) or, past kInlineWins windows, xwins[xbase + w] (fmt 1).  An event XORs the windows
// of the places whose bit its outcome sets.
constexpr int kInlineWins = 4;
constexpr uint32_t kObsWin = uint32_t{1} << 31;

struct alignas(64) CMech {
    uint64_t mask[kInlineWins];     // fmt 0: unused windows have mask 0 (and offset 0)
    uint32_t off[kInlineWins];
    uint8_t start[5];
    uint8_t fmt;
    uint8_t pad[2];
    uint32_t xbase;
    uint8_t place[kInlineWins];     // fmt 0: the place of each window
};
static_assert(sizeof(CMech) == 64);

struct FixedWindows {
    uint32_t off[2];
    uint32_t mask[2];
};

struct CGroup {
    int64_t m0 = 0, n = 0;  // its mechanisms
    int mode = 0, typ = 0, coords = 0, kind = 0, r = 0, nout = 0;
    int64_t index = 0;      // its place among all groups: generators 5 index + 1 .. 5 index + 5
    double lk = 0.0, inv = 0.0;
    int64_t toff = 0, tsize = 0, coff = 0;
    uint64_t rej = 0;       // 2048 mod nout (ChainRunnerQ: the vector's bound q**r - 1, or 0)
    uint64_t lim = 0;       // ChainRunnerQ, bound >= 2**32: the largest multiple of it below 2**63
    uint64_t rinv = 0;      // ChainRunnerQ, bound >= 2**32: floor((2**64 - 1) / bound)
    int nwin = 0;           // ChainRunner: the most inline windows of its mechanisms
    bool fixed = false;     // m0 indexes fixed_ instead of recs_
};

struct ChainScratch {
    std::vector<uint64_t> det, obs;
};

class ChainRunner {
public:
    using I64 = EventRunner::I64;
    using I64M = EventRunner::I64M;
    using I32 = EventRunner::I32;
    using F64 = EventRunner::F64;
    using U8 = EventRunner::U8;
    static constexpr int kSubgroup = 0, kTable = 1, kDistribution = 2;

    ChainRunner(I64 g_start, I64 g_gate, I64 g_mode, I64 g_typ, I64 g_coords, I64 g_kind, F64 g_lq, I64 g_toff,
                I64 g_tsize, I64 g_coff, F64 table_cdf, I64M table_exponents, F64 cdf_data, int64_t cdf_len,
                I64 comp_off, I32 comp_cols, U8 consts, int64_t n_det, int64_t n_obs, int64_t block, F64 ln_c,
                F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo, double ln2, double ln2_lo,
                const std::string& isa)
        : n_det_(n_det), n_obs_(n_obs), block_(block), cdf_len_(cdf_len) {
        const size_t ng = g_mode.shape(0);
        if (g_start.shape(0) != ng + 1 || g_typ.shape(0) != ng || g_coords.shape(0) != ng || g_kind.shape(0) != ng ||
            g_lq.shape(0) != ng || g_toff.shape(0) != ng || g_tsize.shape(0) != ng || g_coff.shape(0) != ng ||
            ln_c.shape(0) != 256 || inv_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_k_hi.shape(0) != 12 ||
            inv_k_lo.shape(0) != 12 || table_exponents.shape(1) != 4 || comp_off.shape(0) < 1 ||
            (comp_off.shape(0) - 1) % 4 || consts.shape(0) != static_cast<size_t>(n_det + n_obs) || block < 1 ||
            n_det < 0 || n_obs < 0) {
            throw nb::value_error("ChainRunner: inconsistent arguments");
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
            throw nb::value_error("ChainRunner: unsupported instruction set");
        }
        isa_ = chosen;
        nbd_ = (n_det + 7) >> 3;
        nbo_ = (n_obs + 7) >> 3;
        if (nbd_ >= (int64_t{1} << 31) || nbo_ >= (int64_t{1} << 31)) throw nb::value_error("ChainRunner: too many columns");
        templ_det_.assign(static_cast<size_t>(nbd_ + 8), 0);
        templ_obs_.assign(static_cast<size_t>(nbo_ + 8), 0);
        for (int64_t c = 0; c < n_det + n_obs; ++c) {
            if (consts.data()[c] & 1) {
                if (c < n_det) {
                    templ_det_[c >> 3] ^= static_cast<uint8_t>(1u << (c & 7));
                } else {
                    templ_obs_[(c - n_det) >> 3] ^= static_cast<uint8_t>(1u << ((c - n_det) & 7));
                }
                templ_any_ = true;
            }
        }
        const int64_t num_gates = static_cast<int64_t>((comp_off.shape(0) - 1) / 4);
        const int64_t n_list = static_cast<int64_t>(comp_cols.shape(0));
        const int64_t* off = comp_off.data();
        for (int64_t i = 0; i < 4 * num_gates; ++i) {
            if (off[i] < 0 || off[i] > off[i + 1] || off[i + 1] > n_list) {
                throw nb::value_error("ChainRunner: the columns are out of range");
            }
        }
        const int64_t n_mech = static_cast<int64_t>(g_gate.shape(0));
        if (g_start.data()[0] != 0 || g_start.data()[ng] != n_mech) throw nb::value_error("ChainRunner: inconsistent groups");
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        std::vector<CWin> wins;
        for (size_t gi = 0; gi < ng; ++gi) {
            CGroup G;
            G.index = static_cast<int64_t>(gi);
            const int64_t first = g_start.data()[gi], end = g_start.data()[gi + 1];
            if (end < first || end > n_mech) throw nb::value_error("ChainRunner: inconsistent groups");
            G.m0 = static_cast<int64_t>(recs_.size());
            G.n = end - first;
            G.mode = static_cast<int>(g_mode.data()[gi]);
            G.typ = static_cast<int>(g_typ.data()[gi]);
            G.coords = static_cast<int>(g_coords.data()[gi]);
            G.kind = static_cast<int>(g_kind.data()[gi]);
            G.lk = g_lq.data()[gi];
            G.inv = 1.0 / G.lk;
            G.toff = g_toff.data()[gi];
            G.tsize = g_tsize.data()[gi];
            G.coff = g_coff.data()[gi];
            if (G.coords < 1 || G.coords > 15 || (G.mode != kAlways && G.mode != kGeometric && G.mode != kPerShot) ||
                G.typ < 0 || G.typ > 2) {
                throw nb::value_error("ChainRunner: inconsistent groups");
            }
            if (G.typ == kTable && (G.toff < 0 || G.tsize < 1 || G.toff > static_cast<int64_t>(table_cdf.shape(0)) - G.tsize ||
                                    G.toff > static_cast<int64_t>(table_exponents.shape(0)) - G.tsize)) {
                throw nb::value_error("ChainRunner: a table is out of range");
            }
            if (G.typ == kDistribution && (G.mode != kPerShot || cdf_len != 16 || G.coff < 0 ||
                                           G.coff > static_cast<int64_t>(cdf_data.shape(0)) - cdf_len)) {
                throw nb::value_error("ChainRunner: a distribution is out of range");
            }
            if ((G.mode == kPerShot) != (G.typ == kDistribution)) throw nb::value_error("ChainRunner: inconsistent groups");
            G.r = std::popcount(static_cast<unsigned>(G.coords));
            G.nout = (1 << G.r) - 1;
            G.rej = 2048 % static_cast<uint64_t>(G.nout);
            // The coordinates of T in order, for the bits of an outcome.
            int place[4], nplace = 0;
            for (int j = 0; j < 4; ++j) {
                if ((G.coords >> j) & 1) place[nplace++] = j;
            }
            bool visible = false;
            bool fixed = G.mode == kGeometric && G.typ == kSubgroup && G.nout == 1;
            for (int64_t j = 0; j < G.n; ++j) {
                const int64_t k = g_gate.data()[first + j];
                if (k < 0 || k >= num_gates) throw nb::value_error("ChainRunner: a mechanism's gate is out of range");
                // Each place's windows of 64 bits, from the byte of each first column not yet covered.
                wins.clear();
                uint8_t start[5] = {0, 0, 0, 0, 0};
                for (int b = 0; b < nplace; ++b) {
                    const int comp = place[b];
                    const int64_t begin = off[4 * k + comp], stop = off[4 * k + comp + 1];
                    auto column = [&](int64_t t) {
                        const int64_t c = comp_cols.data()[t];
                        if (c < 0 || c >= n_det + n_obs) throw nb::value_error("ChainRunner: a column is out of range");
                        return c;
                    };
                    int64_t open = -1, region = -1;
                    auto append = [&](int64_t c) {
                        const int64_t reg = c < n_det ? 0 : 1;
                        const int64_t i = c < n_det ? c : c - n_det;
                        if (open < 0 || reg != region || i >= 8 * open + 64) {
                            open = i >> 3;
                            region = reg;
                            wins.push_back(CWin{0, static_cast<uint32_t>(open), static_cast<uint32_t>(reg)});
                        }
                        wins.back().mask ^= uint64_t{1} << (i - 8 * open);
                    };
                    // A single edge needs only ordering and cancellation, not a parity map.
                    if (stop - begin == 1) {
                        append(column(begin));
                    } else if (stop - begin == 2) {
                        const int64_t a = column(begin), z = column(begin + 1);
                        if (a != z) {
                            append(std::min(a, z));
                            append(std::max(a, z));
                        }
                    } else if (stop > begin) {
                        std::map<int64_t, int> parity;
                        for (int64_t t = begin; t < stop; ++t) parity[column(t)] ^= 1;
                        for (const auto& [c, odd] : parity) {
                            if (odd) append(c);
                        }
                    }
                    if (wins.size() > 255) throw nb::value_error("ChainRunner: too many columns");
                    start[b + 1] = static_cast<uint8_t>(wins.size());
                }
                if (!visible) {
                    if (wins.empty()) continue;
                    // Value-initialize any invisible prefix, keeping mechanism indices unchanged.
                    recs_.resize(static_cast<size_t>(G.m0 + G.n));
                    visible = true;
                }
                for (int b = nplace; b < 4; ++b) start[b + 1] = start[nplace];
                CMech& R = recs_[static_cast<size_t>(G.m0 + j)];
                std::memset(&R, 0, sizeof(R));
                std::memcpy(R.start, start, 5);
                if (wins.size() <= static_cast<size_t>(kInlineWins)) {
                    for (size_t w = 0; w < wins.size(); ++w) {
                        R.mask[w] = wins[w].mask;
                        R.off[w] = wins[w].off | (wins[w].obs ? kObsWin : 0);
                        int b = 0;
                        while (start[b + 1] <= w) ++b;
                        R.place[w] = static_cast<uint8_t>(b);
                    }
                } else {
                    R.fmt = 1;
                    if (xwins_.size() + wins.size() >= (size_t{1} << 32)) throw nb::value_error("ChainRunner: too many columns");
                    R.xbase = static_cast<uint32_t>(xwins_.size());
                    xwins_.insert(xwins_.end(), wins.begin(), wins.end());
                }
                if (fixed && (wins.size() > 2 || (R.mask[0] | R.mask[1]) > UINT32_MAX)) fixed = false;
                if (R.fmt == 0) G.nwin = std::max(G.nwin, static_cast<int>(wins.size()));
            }
            if (!visible) continue;
            if (fixed && G.nwin == 2) {
                // Rank one always fires the same outcome. Retain only its validated
                // windows, including the zero padding of shorter records.
                const size_t base = fixed_.size();
                for (int64_t j = 0; j < G.n; ++j) {
                    const auto& r = recs_[G.m0 + j];
                    fixed_.push_back({{r.off[0], r.off[1]},
                                      {static_cast<uint32_t>(r.mask[0]), static_cast<uint32_t>(r.mask[1])}});
                }
                recs_.resize(G.m0);
                G.m0 = static_cast<int64_t>(base);
                G.fixed = true;
            }
            groups_.push_back(G);
        }
        if (recs_.size() < static_cast<size_t>(n_mech)) recs_.shrink_to_fit();
        far_ = recs_.size() * sizeof(CMech) > (size_t{1} << 20);
    }

    // Draws the shots first .. last - 1 of `shots` from the stream of `seed` into rows
    // 0 .. last - first - 1 of det_out and obs_out (first a multiple of the block).
    void run(int64_t first, int64_t last, int64_t shots, uint64_t seed, nb::ndarray<> det_out, nb::ndarray<> obs_out,
             bool packed, bool warm) {
        if (first < 0 || last < first || last > shots || first % block_) {
            throw nb::value_error("ChainRunner.run: inconsistent arguments");
        }
        Out det = out_of(det_out, n_det_, packed, last - first);
        Out obs = out_of(obs_out, n_obs_, packed, last - first);
        if (last == first) return;
        const int64_t det_bytes = (last - first) * (packed ? nbd_ : n_det_ * det.itemsize);
        const bool nt = warm && det_bytes >= kStreamBytes && (isa_ == Isa::avx512 || isa_ == Isa::avx2);
        std::unique_ptr<ChainScratch> sc = take();
        {
            nb::gil_scoped_release release;
            uint8_t* drows = reinterpret_cast<uint8_t*>(sc->det.data());
            uint8_t* orows = reinterpret_cast<uint8_t*>(sc->obs.data());
            for (int64_t col0 = first; col0 < last; col0 += block_) {
                const int64_t width = std::min(block_, shots - col0);
                const uint64_t c = static_cast<uint64_t>(col0 / block_);
                uint64_t words[4];
                const uint64_t base = seed + 4 * c * kChainGolden;
                for (int j = 0; j < 4; ++j) words[j] = chain_mix(base + static_cast<uint64_t>(j + 1) * kChainGolden);
                const int shift = width == block_ && (block_ & (block_ - 1)) == 0 ? std::countr_zero(static_cast<uint64_t>(block_)) : -1;
                for (const CGroup& G : groups_) {
                    Rng lanes[4];
                    for (int i = 0; i < 4; ++i) lanes[i] = chain_generator(words, static_cast<uint64_t>(5 * G.index + i + 1));
                    Rng aux = chain_generator(words, static_cast<uint64_t>(5 * G.index + 5));
                    if (G.mode == kGeometric) {
                        if (shift >= 0) {
                            walk_geometric<true>(G, lanes, aux, width, shift, drows, orows);
                        } else {
                            walk_geometric<false>(G, lanes, aux, width, 0, drows, orows);
                        }
                    } else {
                        walk_every(G, aux, width, drows, orows);
                    }
                }
                emit(drows, orows, width, col0 - first, det, obs, packed, nt);
            }
#if SDIM_FE_X86
            if (nt) _mm_sfence();
#endif
        }
        give(std::move(sc));
    }

    int64_t visible_groups() const { return static_cast<int64_t>(groups_.size()); }

private:
    // Mechanism m's columns of the places whose bits v sets, on shot s (nwin: the most inline windows
    // of the group's mechanisms).
    SDIM_FE_INLINE void toggle(int64_t m, uint64_t v, int64_t s, uint8_t* drows, uint8_t* orows, int nwin) const {
        const CMech& R = recs_[static_cast<size_t>(m)];
        uint8_t* rd = drows + s * nbd_;
        uint8_t* ro = orows + s * nbo_;
        if (SDIM_FE_LIKELY(R.fmt == 0)) {
            // Every window, its mask kept where v sets its place: no branch on the outcome.
            for (int w = 0; w < nwin; ++w) {
                const uint32_t o = R.off[w];
                uint8_t* base = (o & kObsWin) ? ro : rd;
                xor64(base + (o & ~kObsWin), R.mask[w] & (uint64_t{0} - ((v >> R.place[w]) & 1)));
            }
            return;
        }
        for (int b = 0; v; ++b, v >>= 1) {
            if (!(v & 1)) continue;
            for (int w = R.start[b]; w < R.start[b + 1]; ++w) {
                const CWin& W = xwins_[R.xbase + static_cast<uint32_t>(w)];
                xor64((W.obs ? ro : rd) + W.off, W.mask);
            }
        }
    }

    // The outcome of a table row at q = 2: bit j of (x1, z1, x2, z2), drawing what the row draws.
    SDIM_FE_INLINE int table_outcome(const CGroup& G, Rng& aux) const {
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
        const int64_t* e = table_exp_.data() + 4 * lo;
        if (G.kind == kPauliClass) {
            // 1 + below(1): 1, with no draw.
            return (e[0] != 0) | ((e[1] != 0) << 1) | ((e[2] != 0) << 2) | ((e[3] != 0) << 3);
        }
        return static_cast<int>((e[0] & 1) | ((e[1] & 1) << 1) | ((e[2] & 1) << 2) | ((e[3] & 1) << 3));
    }

    template <bool Shift>
    void walk_geometric(const CGroup& G, Rng* lanes, Rng& aux_ref, int64_t width, int shift, uint8_t* drows,
                        uint8_t* orows) const {
        const int64_t npos = G.n * width;
        const double inv = G.inv;
        const int64_t nout = G.nout;
        const uint64_t rej = G.rej;
        const bool subgroup = G.typ == kSubgroup;
        Rng aux = aux_ref;  // (a local: kept in registers)
        int64_t x = -1;
        alignas(64) uint64_t raw[64];
        alignas(64) double ln[64];
        // A batch's events, (position, draw), found before any is applied, so that each event's
        // record is fetched a few events ahead (the records are far apart in a large circuit).
        int64_t epos[64];
        int32_t gaps[64];
        constexpr int kAhead = 6;
        int batch = 16;
        bool done = false;
#if SDIM_FE_X86
        ChainLanes vector_lanes(lanes);
#endif
        while (!done) {
            bool fast = false;
#if SDIM_FE_X86
            if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
                vector_lanes.draw(raw, batch);
                ln_batch_avx2(T_, raw, ln, batch);
                // log(u) is in [-53 log(2), 0]. Keep even the largest gap below INT32_MAX.
                fast = inv >= -33554432.0 && inv < 0 && chain_gaps_avx2(ln, gaps, batch, inv);
            } else
#endif
            {
                for (int i = 0; i < batch; i += 4) {
                    for (int j = 0; j < 4; ++j) raw[i + j] = lanes[j].next();
                }
                ln_batch_scalar(T_, raw, ln, batch);
            }
            int ne = 0;
            for (int i = 0; i < batch; ++i) {
                const int64_t room = npos - 1 - x;
                int64_t gi;
                if (fast) {
                    gi = gaps[i];
                } else {
                    const double gap = skip(T_, skip_n(raw[i]), ln[i], &G.lk, inv, room);
                    if (gap >= static_cast<double>(room)) {
                        done = true;
                        break;
                    }
                    gi = static_cast<int64_t>(gap);
                }
                if (gi >= room) {
                    done = true;
                    break;
                }
                x += 1 + gi;
                epos[ne++] = x;
            }
            if (G.fixed) {
                const FixedWindows* windows = fixed_.data() + G.m0;
                for (int e = 0; e < ne; ++e) {
                    const int64_t xe = epos[e];
                    const int64_t jm = Shift ? xe >> shift : xe / width;
                    const int64_t s = Shift ? xe & (width - 1) : xe - jm * width;
                    const auto& r = windows[jm];
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t o = r.off[w];
                        uint8_t* base = (o & kObsWin) ? orows + s * nbo_ : drows + s * nbd_;
                        xor64(base + (o & ~kObsWin), r.mask[w]);
                    }
                }
                batch = 64;
                continue;
            }
            const CMech* recs = recs_.data() + G.m0;
            for (int e = 0; e < ne && e < kAhead && far_; ++e) {
                SDIM_FE_PREFETCH(recs + (Shift ? epos[e] >> shift : epos[e] / width));
            }
            for (int e = 0; e < ne; ++e) {
                if (far_ && e + kAhead < ne) {
                    const int64_t xa = epos[e + kAhead];
                    SDIM_FE_PREFETCH(recs + (Shift ? xa >> shift : xa / width));
                }
                const int64_t xe = epos[e];
                int64_t jm, s;
                if (Shift) {
                    jm = xe >> shift;
                    s = xe & (width - 1);
                } else {
                    jm = xe / width;
                    s = xe - jm * width;
                }
                int64_t v;
                if (subgroup) {
                    if (nout == 1) {
                        v = 1;
                    } else {
                        const uint64_t m = (raw[e] & 2047) * static_cast<uint64_t>(nout);
                        v = (m & 2047) >= rej ? static_cast<int64_t>(m >> 11) + 1 : aux.below(static_cast<uint64_t>(nout)) + 1;
                    }
                } else {
                    v = table_outcome(G, aux);
                }
                toggle(G.m0 + jm, static_cast<uint64_t>(v), s, drows, orows, G.nwin);
            }
            batch = 64;
        }
    }

    void walk_every(const CGroup& G, Rng& aux, int64_t width, uint8_t* drows, uint8_t* orows) const {
        const int64_t npos = G.n * width;
        const int64_t nout = G.nout;
        if (G.typ == kDistribution) {
            const double* cdf = cdf_data_.data() + G.coff;
            const double first = cdf[0];
            for (int64_t x = 0; x < npos; ++x) {
                const double u = aux.unit();
                if (u < first) continue;
                int64_t lo = 1, hi = cdf_len_ - 1;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (cdf[mid] > u) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                // idx = ((x1 2 + z1) 2 + x2) 2 + z2.
                const int64_t v = ((lo >> 3) & 1) | (((lo >> 2) & 1) << 1) | (((lo >> 1) & 1) << 2) | ((lo & 1) << 3);
                const int64_t j = x / width;
                toggle(G.m0 + j, static_cast<uint64_t>(v), x - j * width, drows, orows, G.nwin);
            }
            return;
        }
        for (int64_t x = 0; x < npos; ++x) {
            int64_t v;
            if (G.typ == kSubgroup) {
                v = nout == 1 ? 1 : aux.below(static_cast<uint64_t>(nout)) + 1;
            } else {
                v = table_outcome(G, aux);
            }
            const int64_t j = x / width;
            toggle(G.m0 + j, static_cast<uint64_t>(v), x - j * width, drows, orows, G.nwin);
        }
    }

    Out out_of(nb::ndarray<>& a, int64_t cols, bool packed, int64_t rows) {
        if (a.ndim() != 2 || a.device_type() != nb::device::cpu::value) {
            throw nb::value_error("ChainRunner.run: the outputs must be 2-D arrays in memory");
        }
        auto dt = a.dtype();
        bool integer = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
                       dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) ||
                       dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool);
        Out o;
        o.itemsize = dt.bits / 8;
        if (!integer || dt.lanes != 1 || (o.itemsize != 1 && o.itemsize != 2 && o.itemsize != 4 && o.itemsize != 8) ||
            (packed && o.itemsize != 1)) {
            throw nb::value_error("ChainRunner.run: the outputs must be integer arrays (uint8 when bit-packed)");
        }
        int64_t want = packed ? (cols + 7) >> 3 : cols;
        if (static_cast<int64_t>(a.shape(0)) < rows || static_cast<int64_t>(a.shape(1)) != want) {
            throw nb::value_error("ChainRunner.run: an output has the wrong shape");
        }
        o.data = static_cast<char*>(a.data());
        o.rows = rows;
        o.cols = cols;
        o.s0 = a.stride(0) * o.itemsize;
        o.s1 = a.stride(1) * o.itemsize;
        return o;
    }

    void emit_part(const uint8_t* bits, const Out& o, int64_t r, bool packed, int64_t at, bool nt = false) const {
        const int64_t n = o.cols;
        if (n == 0) return;
        char* dst = o.data + r * o.s0 + at;
        if (packed) {
            const int64_t nbytes = (n + 7) >> 3;
            if (o.s1 == 1) {
                std::memcpy(dst, bits, static_cast<size_t>(nbytes));
            } else {
                for (int64_t b = 0; b < nbytes; ++b) dst[b * o.s1] = static_cast<char>(bits[b]);
            }
            return;
        }
        switch (o.itemsize) {
            case 1:
                if (o.s1 == 1) {
#if SDIM_FE_X86
                    if (isa_ == Isa::avx512 && has_avx512bw()) {
                        spread_u8_avx512(bits, reinterpret_cast<uint8_t*>(dst), n, nt);
                        return;
                    }
                    if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
                        spread_u8_avx2(bits, reinterpret_cast<uint8_t*>(dst), n, nt);
                        return;
                    }
#endif
                    spread_u8_scalar(bits, reinterpret_cast<uint8_t*>(dst), n);
                } else {
                    spread_generic<uint8_t>(bits, dst, n, o.s1);
                }
                return;
            case 2: spread_generic<uint16_t>(bits, dst, n, o.s1); return;
            case 4: spread_generic<uint32_t>(bits, dst, n, o.s1); return;
            default: spread_generic<uint64_t>(bits, dst, n, o.s1); return;
        }
    }

    // As EventRunner::emit.
    void emit(uint8_t* det_rows, uint8_t* obs_rows, int64_t width, int64_t r0, const Out& det, const Out& obs,
              bool packed, bool nt) const {
        if (templ_any_) {
            for (int64_t r = 0; r < width; ++r) {
                for (int64_t b = 0; b < nbd_; ++b) det_rows[r * nbd_ + b] ^= templ_det_[b];
                for (int64_t b = 0; b < nbo_; ++b) obs_rows[r * nbo_ + b] ^= templ_obs_[b];
            }
        }
        if (nbd_) {
            const bool flat = det.s1 == (packed ? 1 : det.itemsize) &&
                              det.s0 == (packed ? nbd_ : n_det_ * det.itemsize) && (packed || det.itemsize == 1);
            if (flat && packed) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(det.data + r0 * det.s0);
#if SDIM_FE_X86
                if (nt && isa_ == Isa::avx512) {
                    copy_nt_avx512(dst, det_rows, width * nbd_);
                } else if (nt && isa_ == Isa::avx2) {
                    copy_nt_avx2(dst, det_rows, width * nbd_);
                } else
#endif
                {
                    std::memcpy(dst, det_rows, static_cast<size_t>(width * nbd_));
                }
            } else if (flat && n_det_ == 8 * nbd_) {
                Out all = det;
                all.cols = width * n_det_;
                emit_part(det_rows, all, 0, false, r0 * det.s0, nt);
            } else {
                for (int64_t r = 0; r < width; ++r) emit_part(det_rows + r * nbd_, det, r0 + r, packed, 0, nt);
            }
            std::memset(det_rows, 0, static_cast<size_t>(width * nbd_));
        }
        if (nbo_) {
            for (int64_t r = 0; r < width; ++r) emit_part(obs_rows + r * nbo_, obs, r0 + r, packed, 0);
            std::memset(obs_rows, 0, static_cast<size_t>(width * nbo_));
        }
    }

    std::unique_ptr<ChainScratch> take() {
        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            if (!pool_.empty()) {
                auto s = std::move(pool_.back());
                pool_.pop_back();
                return s;
            }
        }
        auto s = std::make_unique<ChainScratch>();
        // A block's rows and a word past them, for the windows' 8-byte XORs (zero between blocks).
        s->det.assign(static_cast<size_t>((block_ * nbd_ + 7) / 8 + 2), 0);
        s->obs.assign(static_cast<size_t>((block_ * nbo_ + 7) / 8 + 2), 0);
        return s;
    }

    void give(std::unique_ptr<ChainScratch> s) {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        if (pool_.size() < 2) pool_.push_back(std::move(s));
    }

    static constexpr int64_t kStreamBytes = int64_t{1} << 22;
    LogTables T_{};
    int64_t n_det_, n_obs_, block_, cdf_len_;
    int64_t nbd_ = 0, nbo_ = 0;
    Isa isa_ = Isa::scalar;
    std::vector<CGroup> groups_;
    std::vector<CMech> recs_;
    std::vector<FixedWindows> fixed_;
    std::vector<CWin> xwins_;
    bool far_ = true;   // whether the records are too many to stay in the cache (then fetched ahead)
    std::vector<double> cdf_data_, table_cdf_;
    std::vector<int64_t> table_exp_;
    std::vector<uint8_t> templ_det_, templ_obs_;
    bool templ_any_ = false;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<ChainScratch>> pool_;
};

// --------------------------------------------------------------------------
// The q > 2 sampler on the chain stream of sdim.frame_chain: ChainRunner's walks, with every event
// adding e * coef mod q to the columns of its exponents' components (EventModelQ's lists).

struct CEntryQ {
    uint32_t col;
    uint32_t coef;
};

// A mechanism's entries in ChainRunnerQ: those of coordinate c are entries_[start .. ends[c]) for c = 0
// and entries_[ends[c - 1] .. ends[c]) after it.
struct CMechQ {
    uint32_t start;
    uint32_t ends[4];
};

class ChainRunnerQ {
public:
    using I64 = EventRunner::I64;
    using I64M = EventRunner::I64M;
    using I32 = EventRunner::I32;
    using F64 = EventRunner::F64;
    static constexpr int kSubgroup = 0, kTable = 1, kDistribution = 2;

    ChainRunnerQ(I64 g_start, I64 g_gate, I64 g_mode, I64 g_typ, I64 g_coords, I64 g_kind, F64 g_lq, I64 g_toff,
                 I64 g_tsize, I64 g_coff, F64 table_cdf, I64M table_exponents, F64 cdf_data, int64_t cdf_len,
                 I64 comp_off, I32 comp_cols, I64 comp_coefs, I64 consts, int64_t n_det, int64_t n_obs, int64_t block,
                 int64_t q, F64 ln_c, F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo, double ln2, double ln2_lo,
                 const std::string& isa)
        : n_det_(n_det), n_obs_(n_obs), block_(block), cdf_len_(cdf_len), q_(static_cast<uint64_t>(q)) {
        const size_t ng = g_mode.shape(0);
        const int64_t ncols = n_det + n_obs;
        if (q >= 3) inv_q_ = ~uint64_t{0} / q_;
        if (q < 3 || q >= (int64_t{1} << 31) || g_start.shape(0) != ng + 1 || g_typ.shape(0) != ng ||
            g_coords.shape(0) != ng || g_kind.shape(0) != ng || g_lq.shape(0) != ng || g_toff.shape(0) != ng ||
            g_tsize.shape(0) != ng || g_coff.shape(0) != ng || ln_c.shape(0) != 256 || inv_c.shape(0) != 256 ||
            ln_c_lo.shape(0) != 256 || inv_k_hi.shape(0) != 12 || inv_k_lo.shape(0) != 12 ||
            table_exponents.shape(1) != 4 || comp_off.shape(0) < 1 || (comp_off.shape(0) - 1) % 4 ||
            comp_cols.shape(0) != comp_coefs.shape(0) || static_cast<int64_t>(consts.shape(0)) != ncols ||
            block < 1 || n_det < 0 || n_obs < 0 || ncols >= (int64_t{1} << 32)) {
            throw nb::value_error("ChainRunnerQ: inconsistent arguments");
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
            throw nb::value_error("ChainRunnerQ: unsupported instruction set");
        }
        isa_ = chosen;
        for (int64_t c = 0; c < ncols; ++c) {
            const int64_t v = consts.data()[c];
            if (v < 0 || static_cast<uint64_t>(v) >= q_) throw nb::value_error("ChainRunnerQ: a constant is out of range");
            consts_.push_back(static_cast<uint64_t>(v));
        }
        const int64_t num_gates = static_cast<int64_t>((comp_off.shape(0) - 1) / 4);
        const int64_t n_list = static_cast<int64_t>(comp_cols.shape(0));
        const int64_t* off = comp_off.data();
        for (int64_t i = 0; i < 4 * num_gates; ++i) {
            if (off[i] < 0 || off[i] > off[i + 1] || off[i + 1] > n_list) {
                throw nb::value_error("ChainRunnerQ: the columns are out of range");
            }
        }
        if (n_list >= (int64_t{1} << 32)) throw nb::value_error("ChainRunnerQ: too many entries");
        for (int64_t t = 0; t < n_list; ++t) {
            const int64_t c = comp_cols.data()[t], v = comp_coefs.data()[t];
            if (c < 0 || c >= ncols || v < 0 || static_cast<uint64_t>(v) >= q_) {
                throw nb::value_error("ChainRunnerQ: an entry is out of range");
            }
            entries_.push_back(CEntryQ{static_cast<uint32_t>(c), static_cast<uint32_t>(v)});
        }
        comp_off_.assign(off, off + comp_off.shape(0));
        const int64_t n_mech = static_cast<int64_t>(g_gate.shape(0));
        if (g_start.data()[0] != 0 || g_start.data()[ng] != n_mech) throw nb::value_error("ChainRunnerQ: inconsistent groups");
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        mech_gate_.assign(g_gate.data(), g_gate.data() + n_mech);
        for (int64_t k : mech_gate_) {
            if (k < 0 || k >= num_gates) throw nb::value_error("ChainRunnerQ: a mechanism's gate is out of range");
            CMechQ m;
            m.start = static_cast<uint32_t>(off[4 * k]);
            for (int c = 0; c < 4; ++c) m.ends[c] = static_cast<uint32_t>(off[4 * k + c + 1]);
            mechs_.push_back(m);
        }
        for (size_t gi = 0; gi < ng; ++gi) {
            CGroup G;
            G.index = static_cast<int64_t>(gi);
            G.m0 = g_start.data()[gi];
            G.n = g_start.data()[gi + 1] - G.m0;
            G.mode = static_cast<int>(g_mode.data()[gi]);
            G.typ = static_cast<int>(g_typ.data()[gi]);
            G.coords = static_cast<int>(g_coords.data()[gi]);
            G.kind = static_cast<int>(g_kind.data()[gi]);
            G.lk = g_lq.data()[gi];
            G.inv = 1.0 / G.lk;
            G.toff = g_toff.data()[gi];
            G.tsize = g_tsize.data()[gi];
            G.coff = g_coff.data()[gi];
            if (G.n < 0 || G.coords < 1 || G.coords > 15 ||
                (G.mode != kAlways && G.mode != kGeometric && G.mode != kPerShot) || G.typ < 0 || G.typ > 2 ||
                (G.mode == kPerShot) != (G.typ == kDistribution)) {
                throw nb::value_error("ChainRunnerQ: inconsistent groups");
            }
            if (G.typ == kTable && (G.toff < 0 || G.tsize < 1 ||
                                    G.toff > static_cast<int64_t>(table_cdf.shape(0)) - G.tsize ||
                                    G.toff > static_cast<int64_t>(table_exponents.shape(0)) - G.tsize)) {
                throw nb::value_error("ChainRunnerQ: a table is out of range");
            }
            if (G.typ == kDistribution) {
                // q**4 entries, so q < 2**16 (sdim refuses more than 10**7 entries).
                if (q >= (1 << 15) || cdf_len != q * q * q * q || G.coff < 0 ||
                    G.coff > static_cast<int64_t>(cdf_data.shape(0)) - cdf_len) {
                    throw nb::value_error("ChainRunnerQ: a distribution is out of range");
                }
            }
            G.r = std::popcount(static_cast<unsigned>(G.coords));
            // q**r - 1, or 0 when it is 2**62 or more (then each coordinate is drawn apart).
            uint64_t n = 1;
            bool big = false;
            for (int i = 0; i < G.r; ++i) {
                if (n >= (uint64_t{1} << 62) / q_) {
                    big = true;
                    break;
                }
                n *= q_;
            }
            G.nout = 0;
            G.rej = big ? 0 : n - 1;
            if (G.rej > 0xFFFFFFFFull) {
                G.lim = (uint64_t{0x7FFFFFFFFFFFFFFF} / G.rej) * G.rej;
                G.rinv = ~uint64_t{0} / G.rej;
            }
            bool visible = false;
            for (int64_t j = 0; j < G.n && !visible; ++j) {
                const int64_t k = mech_gate_[G.m0 + j];
                for (int c = 0; c < 4; ++c) {
                    if (((G.coords >> c) & 1) && off[4 * k + c + 1] > off[4 * k + c]) visible = true;
                }
            }
            if (visible) groups_.push_back(G);
        }
    }

    void run(int64_t first, int64_t last, int64_t shots, uint64_t seed, nb::ndarray<> det_out, nb::ndarray<> obs_out) {
        if (first < 0 || last < first || last > shots || first % block_) {
            throw nb::value_error("ChainRunnerQ.run: inconsistent arguments");
        }
        Out det = out_of(det_out, n_det_, last - first);
        Out obs = out_of(obs_out, n_obs_, last - first);
        if (det.itemsize != obs.itemsize && n_det_ && n_obs_) {
            throw nb::value_error("ChainRunnerQ.run: the outputs must have the same item size");
        }
        if (last == first) return;
        const int itemsize = n_det_ ? det.itemsize : obs.itemsize;
        nb::gil_scoped_release release;
        switch (itemsize) {
            case 1: run_blocks<uint8_t>(first, last, shots, seed, det, obs); break;
            case 2: run_blocks<uint16_t>(first, last, shots, seed, det, obs); break;
            case 4: run_blocks<uint32_t>(first, last, shots, seed, det, obs); break;
            default: run_blocks<uint64_t>(first, last, shots, seed, det, obs); break;
        }
    }

    int64_t visible_groups() const { return static_cast<int64_t>(groups_.size()); }

private:
    // x mod q and floor(x / q) for x < 2**62, by the reciprocal inv_q_ = floor(2**64 / q) (q < 2**31 is
    // no power of 2 above 2): the estimate is floor(x / q) or one below it.
    SDIM_FE_INLINE uint64_t divmod(uint64_t& x) const {
#if defined(__SIZEOF_INT128__)
        uint64_t quo = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * inv_q_) >> 64);
        uint64_t r = x - quo * q_;
        if (r >= q_) {
            r -= q_;
            ++quo;
        }
        x = quo;
        return r;
#else
        const uint64_t r = x % q_;
        x /= q_;
        return r;
#endif
    }

    SDIM_FE_INLINE uint64_t mulmod(uint64_t a, uint64_t b) const {
        uint64_t x = a * b;
        return divmod(x);
    }

    // _rng_below for 1 <= n < 2**63.
    SDIM_FE_INLINE static uint64_t below(Rng& g, uint64_t n) {
        if (n <= 0xFFFFFFFFull) return static_cast<uint64_t>(g.below(n));
        const uint64_t limit = (uint64_t{0x7FFFFFFFFFFFFFFF} / n) * n;
        while (true) {
            const uint64_t r = g.next() >> 1;
            if (r < limit) return r % n;
        }
    }

    // The exponents of a firing of a subgroup mechanism.
    SDIM_FE_INLINE void subgroup_vector(const CGroup& G, Rng& aux, uint64_t* e) const {
        e[0] = e[1] = e[2] = e[3] = 0;
        if (G.rej == 0) {
            while (true) {
                bool nonzero = false;
                for (int j = 0; j < 4; ++j) {
                    if ((G.coords >> j) & 1) {
                        e[j] = below(aux, q_);
                        nonzero = nonzero || e[j] != 0;
                    }
                }
                if (nonzero) return;
            }
        }
        uint64_t v;
        if (G.rej <= 0xFFFFFFFFull) {
            v = 1 + static_cast<uint64_t>(aux.below(G.rej));
        } else {
            // _rng_below's rejection on 63 bits, with the bound's limit and reciprocal made once.
            uint64_t r;
            do r = aux.next() >> 1; while (r >= G.lim);
#if defined(__SIZEOF_INT128__)
            const uint64_t quo = static_cast<uint64_t>((static_cast<unsigned __int128>(r) * G.rinv) >> 64);
            uint64_t rem = r - quo * G.rej;
            while (rem >= G.rej) rem -= G.rej;
#else
            const uint64_t rem = r % G.rej;
#endif
            v = 1 + rem;
        }
        for (int j = 0; j < 4; ++j) {
            if ((G.coords >> j) & 1) e[j] = divmod(v);
        }
    }

    SDIM_FE_INLINE void table_row(const CGroup& G, Rng& aux, uint64_t* e) const {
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
        const int64_t* row = table_exp_.data() + 4 * lo;
        for (int j = 0; j < 4; ++j) {
            uint64_t v = static_cast<uint64_t>(row[j]);
            if (G.kind == kPauliClass && v != 0) v = 1 + below(aux, q_ - 1);
            e[j] = v;
        }
    }

    template <class T>
    struct Rows {
        const Out& det;
        const Out& obs;
        int64_t n_det;
        uint64_t q;
        char* d0;
        char* o0;
        // With `pending`, the adds of a block wait there and go in row by row at its end, which keeps
        // a large block's rows out of the cache while its events land at random (as EventRunnerQ).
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
    SDIM_FE_INLINE void apply(const Rows<T>& rows, int64_t s, int64_t m, const uint64_t* e) const {
        const CMechQ& R = mechs_[m];
        uint32_t a = R.start;
        for (int c = 0; c < 4; ++c) {
            const uint32_t b = R.ends[c];
            if (e[c]) {
                for (uint32_t t = a; t < b; ++t) rows.add(s, entries_[t].col, mulmod(e[c], entries_[t].coef));
            }
            a = b;
        }
    }

    template <class T>
    void run_blocks(int64_t first, int64_t last, int64_t shots, uint64_t seed, const Out& det, const Out& obs) const {
        std::vector<T> det_t(consts_.begin(), consts_.begin() + n_det_);
        std::vector<T> obs_t(consts_.begin() + n_det_, consts_.end());
        // Adds wait for the end of their block when its rows exceed about half of a typical L2.
        const bool defer = static_cast<int64_t>(sizeof(T)) * (n_det_ + n_obs_) * std::min(block_, last - first) >
                           (int64_t{1} << 19);
        // The lists keep their capacity from call to call (a pool, as EventRunnerQ's scratch).
        std::vector<std::vector<uint64_t>> pending;
        if (defer) {
            {
                std::lock_guard<std::mutex> lock(pool_mutex_);
                if (!pool_.empty()) {
                    pending = std::move(pool_.back());
                    pool_.pop_back();
                }
            }
            if (static_cast<int64_t>(pending.size()) < block_) pending.resize(static_cast<size_t>(block_));
        }
        for (int64_t col0 = first; col0 < last; col0 += block_) {
            const int64_t width = std::min(block_, shots - col0);
            const int64_t r0 = col0 - first;
            if (!defer) {
                fill_rows(det, det.data + r0 * det.s0, width, det_t);
                fill_rows(obs, obs.data + r0 * obs.s0, width, obs_t);
            }
            Rows<T> rows{det, obs, n_det_, q_, det.data + r0 * det.s0, obs.data + r0 * obs.s0,
                         defer ? pending.data() : nullptr};
            const uint64_t c = static_cast<uint64_t>(col0 / block_);
            uint64_t words[4];
            const uint64_t base = seed + 4 * c * kChainGolden;
            for (int j = 0; j < 4; ++j) words[j] = chain_mix(base + static_cast<uint64_t>(j + 1) * kChainGolden);
            for (const CGroup& G : groups_) {
                Rng lanes[4];
                for (int i = 0; i < 4; ++i) lanes[i] = chain_generator(words, static_cast<uint64_t>(5 * G.index + i + 1));
                Rng aux = chain_generator(words, static_cast<uint64_t>(5 * G.index + 5));
                if (G.mode == kGeometric) {
                    walk_geometric(G, lanes, aux, width, rows);
                } else {
                    walk_every(G, aux, width, rows);
                }
            }
            if (defer) {
                // (Sums mod q do not depend on the order of their terms.)
                for (int64_t r = 0; r < width; ++r) {
                    fill_rows(det, rows.d0 + r * det.s0, 1, det_t);
                    fill_rows(obs, rows.o0 + r * obs.s0, 1, obs_t);
                    for (const uint64_t t : pending[r]) rows.put(r, static_cast<uint32_t>(t >> 32), t & 0xFFFFFFFFull);
                    pending[r].clear();
                }
            }
        }
        if (defer) {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            if (pool_.size() < 2) pool_.push_back(std::move(pending));
        }
    }

    template <class T>
    SDIM_FE_INLINE void fire(const CGroup& G, Rng& aux, int64_t x, int64_t width, int shift, const Rows<T>& rows) const {
        const int64_t j = shift >= 0 ? x >> shift : x / width;
        uint64_t e[4];
        if (G.typ == kSubgroup) {
            subgroup_vector(G, aux, e);
        } else {
            table_row(G, aux, e);
        }
        apply(rows, x - j * width, G.m0 + j, e);
    }

    template <class T>
    void walk_geometric(const CGroup& G, Rng* lanes, Rng& aux_ref, int64_t width, const Rows<T>& rows) const {
        Rng aux = aux_ref;  // (a local: kept in registers across the loop)
        const int64_t npos = G.n * width;
        const int shift = (width & (width - 1)) == 0 ? std::countr_zero(static_cast<uint64_t>(width)) : -1;
        const double inv = G.inv;
        const double ainv = inv < 0 ? -inv : inv;
        int64_t x = -1;
        alignas(64) uint64_t raw[64];
        alignas(64) double ln[64];
        int batch = 16;
        while (true) {
            for (int i = 0; i < batch; i += 4) {
                raw[i] = lanes[0].next();
                raw[i + 1] = lanes[1].next();
                raw[i + 2] = lanes[2].next();
                raw[i + 3] = lanes[3].next();
            }
#if SDIM_FE_X86
            if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
                ln_batch_avx2(T_, raw, ln, batch);
            } else
#endif
            {
                ln_batch_scalar(T_, raw, ln, batch);
            }
            for (int i = 0; i < batch; ++i) {
                const int64_t room = npos - 1 - x;
                const double xx = ln[i] * inv;
                const double delta = (xx + ainv) * kMargin;
                if (xx - delta >= static_cast<double>(room)) return;
                int64_t gi = static_cast<int64_t>(xx);
                const double f = static_cast<double>(gi);
                if (SDIM_FE_UNLIKELY(!(xx - f > delta && (f + 1.0) - xx > delta))) {
                    const double gap = skip_exact(T_, skip_n(raw[i]), G.lk);
                    if (gap >= static_cast<double>(room)) return;
                    gi = static_cast<int64_t>(gap);
                } else if (gi >= room) {
                    return;
                }
                x += 1 + gi;
                fire(G, aux, x, width, shift, rows);
            }
            batch = 64;
        }
    }

    template <class T>
    void walk_every(const CGroup& G, Rng& aux, int64_t width, const Rows<T>& rows) const {
        const int64_t npos = G.n * width;
        if (G.typ == kDistribution) {
            const double* cdf = cdf_data_.data() + G.coff;
            const double first = cdf[0];
            const uint64_t q = q_;
            for (int64_t x = 0; x < npos; ++x) {
                const double u = aux.unit();
                if (u < first) continue;
                int64_t lo = 1, hi = cdf_len_ - 1;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (cdf[mid] > u) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                uint64_t idx = static_cast<uint64_t>(lo), e[4];
                e[3] = idx % q;
                idx /= q;
                e[2] = idx % q;
                idx /= q;
                e[1] = idx % q;
                e[0] = idx / q;
                const int64_t j = x / width;
                apply(rows, x - j * width, G.m0 + j, e);
            }
            return;
        }
        for (int64_t x = 0; x < npos; ++x) fire(G, aux, x, width, -1, rows);
    }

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

    Out out_of(nb::ndarray<>& a, int64_t cols, int64_t rows) const {
        if (a.ndim() != 2 || a.device_type() != nb::device::cpu::value) {
            throw nb::value_error("ChainRunnerQ.run: the outputs must be 2-D arrays in memory");
        }
        auto dt = a.dtype();
        const bool integer = dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
                             dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt);
        Out o;
        o.itemsize = dt.bits / 8;
        if (!integer || dt.lanes != 1 || (o.itemsize != 1 && o.itemsize != 2 && o.itemsize != 4 && o.itemsize != 8)) {
            throw nb::value_error("ChainRunnerQ.run: the outputs must be integer arrays");
        }
        const int bits = o.itemsize * 8 - (dt.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ? 1 : 0);
        if (cols && bits < 64 && (q_ - 1) >> bits) {
            throw nb::value_error("ChainRunnerQ.run: an output's dtype cannot hold q - 1");
        }
        if (static_cast<int64_t>(a.shape(0)) < rows || static_cast<int64_t>(a.shape(1)) != cols) {
            throw nb::value_error("ChainRunnerQ.run: an output has the wrong shape");
        }
        o.data = static_cast<char*>(a.data());
        o.rows = rows;
        o.cols = cols;
        o.s0 = a.stride(0) * o.itemsize;
        o.s1 = a.stride(1) * o.itemsize;
        return o;
    }

    LogTables T_{};
    int64_t n_det_, n_obs_, block_, cdf_len_;
    uint64_t q_, inv_q_ = 0;
    Isa isa_ = Isa::scalar;
    std::vector<CGroup> groups_;
    std::vector<int64_t> mech_gate_, comp_off_;
    std::vector<CEntryQ> entries_;
    std::vector<CMechQ> mechs_;
    std::vector<uint64_t> consts_;
    mutable std::mutex pool_mutex_;
    mutable std::vector<std::vector<std::vector<uint64_t>>> pool_;
    std::vector<double> cdf_data_, table_cdf_;
    std::vector<int64_t> table_exp_;
};


// Jump polynomials and the backwards analysis are also needed before the first
// native EventRunner call. Keep the recurrence of frame_events._poly_powers.
using std::uint64_t;
using Poly = std::array<uint64_t, 4>;
using I64 = EventRunner::I64;
using U64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Out64 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Out32 = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Polys = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

Poly mulmod(Poly a, const Poly& b, const uint64_t* p) {
    Poly out{};
    for (uint64_t word : b) {
        for (int bit = 0; bit < 64; ++bit) {
            if ((word >> bit) & 1) {
                for (int j = 0; j < 4; ++j) out[j] ^= a[j];
            }
            const bool reduce = (a[3] >> 63) != 0;
            for (int j = 3; j > 0; --j) a[j] = (a[j] << 1) | (a[j - 1] >> 63);
            a[0] <<= 1;
            if (reduce) {
                for (int j = 0; j < 4; ++j) a[j] ^= p[j];
            }
        }
    }
    return out;
}

void jump_polys(I64 steps, U64 p, Polys out) {
    if (p.shape(0) != 4 || out.shape(0) != steps.shape(0) || out.shape(1) != 4)
        throw nb::value_error("jump_polys: inconsistent shapes");
    // All runs in this block share the successive squares of x.
    std::array<Poly, 63> powers;
    powers[0] = Poly{2};
    int made = 1;
    for (size_t i = 0; i < steps.shape(0); ++i) {
        Poly value{1};
        int k = 0;
        for (int64_t n = steps(i); n > 0; n >>= 1, ++k) {
            if (k == made) {
                powers[k] = mulmod(powers[k - 1], powers[k - 1], p.data());
                ++made;
            }
            if (n & 1) value = mulmod(value, powers[k], p.data());
        }
        std::copy(value.begin(), value.end(), out.data() + 4 * i);
    }
}

// As in _analyze_numba, [lo, hi) contains exactly the span of nonzero words.
struct BitRow {
    std::vector<uint64_t> bits;
    size_t lo = 0, hi = 0;

    void trim() {
        while (lo < hi && bits[lo] == 0) ++lo;
        while (lo < hi && bits[hi - 1] == 0) --hi;
        if (lo == hi) lo = hi = 0;
    }

    void add(const BitRow& src) {
        if (!src.hi) return;
        for (size_t j = src.lo; j < src.hi; ++j) bits[j] ^= src.bits[j];
        lo = hi ? std::min(lo, src.lo) : src.lo;
        hi = std::max(hi, src.hi);
        trim();
    }

    void clear() {
        std::fill(bits.begin() + lo, bits.begin() + hi, 0);
        lo = hi = 0;
    }
};

int64_t analyze_bits(I64 op, I64 qa, I64 qb, I64 pa, I64 zf, int64_t qudits, int64_t words, I64 off, I64 rec,
                     Out64 start, Out64 end, Out32 cols) {
    const size_t ops = op.shape(0), gates = start.shape(0) / 4;
    if (qa.shape(0) != ops || qb.shape(0) != ops || pa.shape(0) != ops || zf.shape(0) != ops ||
        qudits < 0 || words < 0 || words > (1 << 25) || start.shape(0) % 4 || end.shape(0) != start.shape(0) ||
        !off.shape(0) || off(0) != 0 || off(off.shape(0) - 1) != static_cast<int64_t>(rec.shape(0)))
        throw nb::value_error("analyze_bits: inconsistent arguments");
    std::vector<uint8_t> written(off.shape(0) - 1), seen(gates);
    for (size_t r = 0; r < written.size(); ++r) {
        if (off(r) > off(r + 1)) throw nb::value_error("analyze_bits: inconsistent record offsets");
    }
    std::vector<BitRow> x(qudits), z(qudits);
    for (int64_t i = 0; i < qudits; ++i) {
        x[i].bits.resize(words);
        z[i].bits.resize(words);
    }
    size_t n = 0;
    for (size_t i = ops; i-- > 0;) {
        const int64_t a = qa(i), b = qb(i), k = pa(i), gate = op(i);
        if (a < 0 || a >= qudits || b < 0 || b >= qudits) return -1;
        const bool za = (zf(i) & 1) != 0, zb = (zf(i) & 2) != 0;
        switch (gate) {
            case 9: case 10:  // CNOT
                x[a].add(x[b]);
                if (za) z[b].add(z[a]);
                break;
            case 17: case 18: {  // noise
                if (k < 0 || static_cast<size_t>(k) >= gates || seen[k]) return -1;
                seen[k] = 1;
                const BitRow* parts[] = {&x[a], za ? &z[a] : nullptr, &x[b], zb ? &z[b] : nullptr};
                for (int j = 0; j < 4; ++j) {
                    start(4 * k + j) = static_cast<int64_t>(n);
                    const BitRow* row = parts[j];
                    if (row) {
                        for (size_t w = row->lo; w < row->hi; ++w) {
                            for (uint64_t v = row->bits[w]; v; v &= v - 1) {
                                if (n == cols.shape(0)) return -2;
                                cols(n++) = static_cast<int32_t>(64 * w + std::countr_zero(v));
                            }
                        }
                    }
                    end(4 * k + j) = static_cast<int64_t>(n);
                }
                break;
            }
            case 14: case 15: case 16: {  // M, M_X, RESET
                if (k < 0 || static_cast<size_t>(k) >= written.size()) return -1;
                if (gate == 15 ? x[a].hi != 0 : (za && z[a].hi)) return -1;
                if (gate == 16) x[a].clear();
                if (written[k]) break;
                written[k] = 1;
                BitRow& row = gate == 15 ? z[a] : x[a];
                const int64_t first = off(k), last = off(k + 1);
                if (first < 0 || last > static_cast<int64_t>(rec.shape(0))) return -1;
                for (int64_t t = first; t < last; ++t) {
                    const int64_t c = rec(t);
                    if (c < 0 || c >= words * 64) return -1;
                    const size_t w = static_cast<size_t>(c) >> 6;
                    row.bits[w] ^= uint64_t{1} << (c & 63);
                    row.lo = row.hi ? std::min(row.lo, w) : w;
                    row.hi = std::max(row.hi, w + 1);
                }
                row.trim();
                break;
            }
            case 5: case 6:  // H
                if (za) std::swap(x[a], z[a]);
                else {
                    z[a].add(x[a]);
                    x[a].clear();
                }
                break;
            case 7: case 8:  // P
                if (za) x[a].add(z[a]);
                break;
            case 11: case 12:  // CZ
                if (zb) x[a].add(z[b]);
                if (za) x[b].add(z[a]);
                break;
            case 13:  // SWAP
                if (a != b) {
                    std::swap(x[a], x[b]);
                    std::swap(z[a], z[b]);
                }
                break;
        }
    }
    for (const auto& row : z) if (row.hi) return -1;
    for (size_t r = 0; r < written.size(); ++r) if (!written[r] && off(r) != off(r + 1)) return -1;
    if (std::find(seen.begin(), seen.end(), 0) != seen.end()) return -1;
    return static_cast<int64_t>(n);
}

// frame_events._gate_columns: the ends (field 3) and start (field 4) of each gate's record, or
// its inline code and int32 columns 8 .. 15, written byte for byte as the int32 view would.
using Gates = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Cols32 = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void gate_columns(I64 off, Cols32 comp_cols, bool inline_ok, Gates gate) {
    const size_t g = gate.shape(0);
    if (gate.shape(1) != 8 || off.shape(0) != 4 * g + 1)
        throw nb::value_error("frame_events_gate_columns: inconsistent shapes");
    const int64_t n_cols = static_cast<int64_t>(comp_cols.shape(0));
    for (size_t i = 0; i < g; ++i) {
        const int64_t start = off(4 * i);
        // The ends relative to start as uint64 differences: offsets that are far apart wrap there
        // instead of overflowing int64 (undefined), and the check below forms no sum.
        auto end_of = [&](size_t j) {
            return static_cast<int64_t>(static_cast<uint64_t>(off(4 * i + j)) - static_cast<uint64_t>(start));
        };
        const int64_t e0 = end_of(1), e1 = end_of(2), e2 = end_of(3), e3 = end_of(4);
        int64_t* row = gate.data() + 8 * i;
        if (inline_ok && e3 <= 8) {
            if (e3 > 0 && (start < 0 || e3 > n_cols - start))
                throw nb::value_error("frame_events_gate_columns: columns out of range");
            uint64_t code = uint64_t{1} << 63;
            for (int64_t t = 0; t < 8; ++t) {
                const uint64_t comp = static_cast<uint64_t>(t >= e0) + static_cast<uint64_t>(t >= e1) +
                                      static_cast<uint64_t>(t >= e2) + static_cast<uint64_t>(t >= e3);
                code |= comp << (3 * t);
                const int32_t value = t < e3 ? comp_cols(start + t) : 0;
                std::memcpy(reinterpret_cast<char*>(row) + 4 * (8 + t), &value, sizeof value);
            }
            row[3] = static_cast<int64_t>(code);
        } else {
            row[3] = static_cast<int64_t>(static_cast<uint64_t>(e0) | (static_cast<uint64_t>(e1) << 16) |
                                          (static_cast<uint64_t>(e2) << 32) | (static_cast<uint64_t>(e3) << 48));
            row[4] = start;
        }
    }
}

// Keep groups and their members in first-seen order, without saving the key of every noise gate.
struct ChainGroups {
    using Key = std::array<int64_t, 8>;
    struct Hash {
        size_t operator()(const Key& k) const {
            uint64_t h = 0x9E3779B97F4A7C15ull;
            for (int64_t v : k) h = (h ^ static_cast<uint64_t>(v)) * 0xBF58476D1CE4E5B9ull, h ^= h >> 29;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<Key, size_t, Hash> ids;
    std::vector<Key> heads;
    std::vector<std::vector<int64_t>> members;
    std::vector<int64_t> split_ids;
    size_t last = 0;

    explicit ChainGroups(size_t n_split) : split_ids(n_split, -1) {}

    size_t group(const int64_t* row) {
        if (heads.empty() || std::memcmp(heads[last].data(), row, sizeof(Key))) {
            Key key;
            std::memcpy(key.data(), row, sizeof(Key));
            auto [it, fresh] = ids.try_emplace(key, heads.size());
            if (fresh) {
                heads.push_back(key);
                members.emplace_back();
            }
            last = it->second;
        }
        return last;
    }

    void add(const int64_t* row, int64_t k) {
        if (row[0]) {
            const size_t id = group(row);
            members[id].push_back(k);
        }
    }

    // Repeated table gates use the same split rows. Assign their group ids
    // on the first visit, not in table order, to preserve the seeded stream.
    void add_split(const int64_t* rows, int64_t first, int64_t end, int64_t k) {
        for (int64_t r = first; r < end; ++r) {
            int64_t& id = split_ids[r];
            if (id < 0) {
                const int64_t* row = rows + 8 * r;
                if (!row[0]) continue;
                id = static_cast<int64_t>(group(row));
            }
            members[id].push_back(k);
        }
    }

    nb::tuple finish() const;
};

}  // namespace

// sdim.frame_chain.Groups of the mechanisms of noise gates with per-gate keys `keys` (n, 8): gate k
// is one mechanism of key keys[k] unless split[k] >= 0, which makes it the mechanisms of the rows
// split_rows[split_start[t] .. split_start[t + 1]) for t = split[k]; a key whose mode (column 0)
// is 0 (never fires) is no mechanism.  The groups are the distinct keys in the order of their first
// mechanism, and a group's gates are in mechanism order.  Returns (start, gate, head), head the
// groups' keys.
nb::tuple chain_groups(nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> keys,
                       nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> split,
                       nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> split_rows,
                       nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> split_start) {
    const size_t n = keys.shape(0);
    const size_t ns = split_start.shape(0);
    if (keys.shape(1) != 8 || split.shape(0) != n || split_rows.shape(1) != 8 || ns < 1 ||
        split_start.data()[0] != 0 || split_start.data()[ns - 1] != static_cast<int64_t>(split_rows.shape(0))) {
        throw nb::value_error("chain_groups: inconsistent arguments");
    }
    for (size_t t = 0; t + 1 < ns; ++t) {
        if (split_start.data()[t] > split_start.data()[t + 1]) throw nb::value_error("chain_groups: inconsistent arguments");
    }
    ChainGroups groups(split_rows.shape(0));
    {
        nb::gil_scoped_release release;
        for (size_t k = 0; k < n; ++k) {
            const int64_t t = split.data()[k];
            if (t < 0) {
                groups.add(keys.data() + 8 * k, static_cast<int64_t>(k));
                continue;
            }
            if (static_cast<size_t>(t) + 1 >= ns) throw std::out_of_range("chain_groups: a split is out of range");
            groups.add_split(split_rows.data(), split_start.data()[t], split_start.data()[t + 1], static_cast<int64_t>(k));
        }
    }
    return groups.finish();
}

nb::tuple ChainGroups::finish() const {
    const size_t g = heads.size();
    size_t total = 0;
    for (const auto& m : members) total += m.size();
    int64_t* start = new int64_t[g + 1];
    int64_t* gate = new int64_t[std::max<size_t>(total, 1)];
    int64_t* head = new int64_t[std::max<size_t>(8 * g, 1)];
    size_t at = 0;
    for (size_t i = 0; i < g; ++i) {
        start[i] = static_cast<int64_t>(at);
        std::memcpy(gate + at, members[i].data(), members[i].size() * sizeof(int64_t));
        at += members[i].size();
        std::memcpy(head + 8 * i, heads[i].data(), sizeof(Key));
    }
    start[g] = static_cast<int64_t>(at);
    nb::capsule own_start(start, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    nb::capsule own_gate(gate, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    nb::capsule own_head(head, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(start, {g + 1}, own_start),
                          nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(gate, {total}, own_gate),
                          nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>(head, {g, 8}, own_head));
}

using CI64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CF64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The tables of noise gates 0 .. n - 1 that sdim.frame_chain may split: the distinct (kind, offset,
// size) of the table gates (kind 5 or 6, kind 6 only at q > 2) that fire by geometric skipping,
// in the order of their first gate, as an (m, 3) int64 array.
nb::ndarray<nb::numpy, int64_t, nb::ndim<2>> chain_split_tables(CI64 kinds, CI64 modes, CI64 table_offset,
                                                                CI64 table_size, int64_t n, int64_t d) {
    if (n < 0 || static_cast<int64_t>(kinds.shape(0)) < n || static_cast<int64_t>(modes.shape(0)) < n ||
        static_cast<int64_t>(table_offset.shape(0)) < n || static_cast<int64_t>(table_size.shape(0)) < n) {
        throw nb::value_error("chain_split_tables: inconsistent arguments");
    }
    std::vector<int64_t> out;
    std::unordered_map<uint64_t, std::vector<size_t>> seen;  // offset -> rows of out with it
    for (int64_t k = 0; k < n; ++k) {
        const int64_t kind = kinds.data()[k];
        if (modes.data()[k] != kGeometric || (kind != kPauliClass && (kind != kPauliTable || d != 2))) continue;
        const int64_t toff = table_offset.data()[k], tsize = table_size.data()[k];
        auto& rows = seen[static_cast<uint64_t>(toff)];
        bool found = false;
        for (size_t r : rows) found = found || (out[3 * r] == kind && out[3 * r + 2] == tsize);
        if (found) continue;
        rows.push_back(out.size() / 3);
        out.insert(out.end(), {kind, toff, tsize});
    }
    const size_t m = out.size() / 3;
    int64_t* data = new int64_t[std::max<size_t>(out.size(), 1)];
    if (!out.empty()) std::memcpy(data, out.data(), out.size() * sizeof(int64_t));
    nb::capsule own(data, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    return nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>(data, {m, 3}, own);
}

// sdim.frame_chain.Groups straight from the noise arrays of gates 0 .. n - 1: each gate's key as
// frame_chain.mechanism_keys makes it, a table gate of split_tables[t] (kind, offset, size) with
// the rows split_rows[split_start[t] .. split_start[t + 1]) instead; then as chain_groups.
nb::tuple chain_groups_noise(CI64 kinds, CI64 modes, CF64 log_q, CI64 cdf_offset, CI64 table_offset,
                             CI64 table_size, int64_t n, int64_t d,
                             nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> split_tables,
                             nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> split_rows,
                             CI64 split_start, CF64 table_cdf,
                             nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> table_exponents,
                             CF64 cdf_data, int64_t cdf_len) {
    if (n < 0 || static_cast<int64_t>(kinds.shape(0)) < n || static_cast<int64_t>(modes.shape(0)) < n ||
        static_cast<int64_t>(log_q.shape(0)) < n || static_cast<int64_t>(cdf_offset.shape(0)) < n ||
        static_cast<int64_t>(table_offset.shape(0)) < n || static_cast<int64_t>(table_size.shape(0)) < n ||
        split_tables.shape(1) != 3 || split_rows.shape(1) != 8 || split_start.shape(0) != split_tables.shape(0) + 1 ||
        split_start.data()[0] != 0 ||
        split_start.data()[split_tables.shape(0)] != static_cast<int64_t>(split_rows.shape(0))) {
        throw nb::value_error("chain_groups_noise: inconsistent arguments");
    }
    for (size_t t = 0; t < split_tables.shape(0); ++t) {
        if (split_start.data()[t] > split_start.data()[t + 1]) throw nb::value_error("chain_groups_noise: inconsistent arguments");
    }
    if (table_exponents.shape(1) != 4 || table_exponents.shape(0) != table_cdf.shape(0) || cdf_len < 0) {
        throw nb::value_error("chain_groups_noise: inconsistent arguments");
    }
    // A table or distribution goes by its content, not its offset: the first offset of the same
    // content (two gates may hold equal tables at two offsets).
    std::unordered_map<std::string, int64_t> contents;
    std::unordered_map<int64_t, int64_t> table_canon, cdf_canon;
    auto canon_table = [&](int64_t kind, int64_t toff, int64_t tsize) -> int64_t {
        auto it = table_canon.find(toff * 8 + kind);
        if (it != table_canon.end()) return it->second;
        int64_t out = toff;
        if (toff >= 0 && tsize >= 0 && toff <= static_cast<int64_t>(table_cdf.shape(0)) - tsize) {
            std::string key = "t";
            key.append(reinterpret_cast<const char*>(&kind), 8);
            key.append(reinterpret_cast<const char*>(&tsize), 8);
            key.append(reinterpret_cast<const char*>(table_cdf.data() + toff), static_cast<size_t>(tsize) * 8);
            key.append(reinterpret_cast<const char*>(table_exponents.data() + 4 * toff), static_cast<size_t>(tsize) * 32);
            out = contents.try_emplace(std::move(key), toff).first->second;
        }
        table_canon.emplace(toff * 8 + kind, out);
        return out;
    };
    auto canon_cdf = [&](int64_t coff) -> int64_t {
        auto it = cdf_canon.find(coff);
        if (it != cdf_canon.end()) return it->second;
        int64_t out = coff;
        if (coff >= 0 && coff <= static_cast<int64_t>(cdf_data.shape(0)) - cdf_len) {
            std::string key = "c";
            key.append(reinterpret_cast<const char*>(cdf_data.data() + coff), static_cast<size_t>(cdf_len) * 8);
            out = contents.try_emplace(std::move(key), coff).first->second;
        }
        cdf_canon.emplace(coff, out);
        return out;
    };
    ChainGroups groups(split_rows.shape(0));
    std::unordered_map<uint64_t, std::vector<size_t>> tables;  // offset -> split tables with it
    for (size_t t = 0; t < split_tables.shape(0); ++t) tables[static_cast<uint64_t>(split_tables.data()[3 * t + 1])].push_back(t);
    for (int64_t k = 0; k < n; ++k) {
        int64_t key[8];
        int64_t split = -1;
        const int64_t mode = modes.data()[k], kind = kinds.data()[k];
        int64_t bits = 0;
        if (mode == kGeometric) std::memcpy(&bits, log_q.data() + k, 8);
        key[0] = mode;
        if (mode == kPerShot) {
            key[1] = 2;
            key[2] = 15;
            key[3] = kind;
            key[4] = 0;
            key[5] = -1;
            key[6] = 0;
            key[7] = canon_cdf(cdf_offset.data()[k]);
        } else if (kind == kPauliTable || kind == kPauliClass) {
            key[1] = 1;
            key[2] = 15;
            key[3] = kind;
            key[4] = bits;
            const int64_t offset = table_offset.data()[k];
            key[5] = canon_table(kind, offset, table_size.data()[k]);
            key[6] = table_size.data()[k];
            key[7] = -1;
            // Only the conditional draw can share a CDF. A split uses the original absolute rates.
            auto it = tables.find(static_cast<uint64_t>(offset));
            if (it != tables.end() && mode == kGeometric) {
                for (size_t t : it->second) {
                    if (split_tables.data()[3 * t] == kind && split_tables.data()[3 * t + 2] == key[6]) {
                        split = static_cast<int64_t>(t);
                    }
                }
            }
        } else {
            key[1] = 0;
            key[2] = kind == kN1D ? 3 : (kind == kN1F ? 1 : (kind == kN1P ? 2 : 15));
            key[3] = 0;
            key[4] = bits;
            key[5] = -1;
            key[6] = 0;
            key[7] = -1;
        }
        // Equal consecutive geometric gates repeat the same lookup. Compare raw
        // offsets so a new table still participates in content canonicalization.
        int64_t end = k + 1;
        if (mode == kGeometric) {
            const bool table = kind == kPauliTable || kind == kPauliClass;
            while (end < n && modes.data()[end] == mode && kinds.data()[end] == kind &&
                   !std::memcmp(log_q.data() + end, &bits, sizeof(bits)) &&
                   (!table || (table_offset.data()[end] == table_offset.data()[k] &&
                               table_size.data()[end] == key[6]))) {
                ++end;
            }
        }
        if (split < 0) {
            if (!mode) continue;
            const size_t id = groups.group(key);
            auto& members = groups.members[id];
            for (int64_t i = k; i < end; ++i) members.push_back(i);
        } else {
            for (int64_t i = k; i < end; ++i) {
                groups.add_split(split_rows.data(), split_start.data()[split], split_start.data()[split + 1], i);
            }
        }
        k = end - 1;
    }
    return groups.finish();
}

void bind_frame_events(nb::module_& m) {
    m.def("chain_split_tables", &chain_split_tables, "kinds"_a.noconvert(), "modes"_a.noconvert(),
          "table_offset"_a.noconvert(), "table_size"_a.noconvert(), "n"_a, "d"_a,
          "The (kind, offset, size) of the tables sdim.frame_chain may split, in the order of their first gate.");
    m.def("chain_groups_noise", &chain_groups_noise, "kinds"_a.noconvert(), "modes"_a.noconvert(),
          "log_q"_a.noconvert(), "cdf_offset"_a.noconvert(), "table_offset"_a.noconvert(),
          "table_size"_a.noconvert(), "n"_a, "d"_a, "split_tables"_a.noconvert(), "split_rows"_a.noconvert(),
          "split_start"_a.noconvert(), "table_cdf"_a.noconvert(), "table_exponents"_a.noconvert(),
          "cdf_data"_a.noconvert(), "cdf_len"_a,
          "sdim.frame_chain.Groups straight from the noise arrays: (start, gate, head).");
    m.def("chain_groups", &chain_groups, "keys"_a.noconvert(), "split"_a.noconvert(), "split_rows"_a.noconvert(),
          "split_start"_a.noconvert(),
          "sdim.frame_chain.Groups of per-gate mechanism keys: (start, gate, head), as the numpy build gives them.");
    m.def("jump_polys", &jump_polys, "steps"_a.noconvert(), "p"_a.noconvert(), "out"_a.noconvert());
    m.def("frame_events_analyze_bits", &analyze_bits, "op"_a.noconvert(), "qa"_a.noconvert(),
          "qb"_a.noconvert(), "pa"_a.noconvert(), "zf"_a.noconvert(), "qudits"_a, "words"_a,
          "off"_a.noconvert(), "rec"_a.noconvert(), "start"_a.noconvert(), "end"_a.noconvert(),
          "cols"_a.noconvert());
    m.def("frame_events_gate_columns", &gate_columns, "off"_a.noconvert(), "comp_cols"_a.noconvert(),
          "inline"_a, "gate"_a.noconvert());
    nb::class_<EventRunner>(m, "EventRunner",
                            "The event-driven q = 2 frame sampler of sdim.frame_events for one layout.")
        .def(nb::init<EventRunner::I64M, EventRunner::I32, EventRunner::I64, EventRunner::I64, EventRunner::F64,
                      int64_t, EventRunner::I64, EventRunner::I64, EventRunner::F64, EventRunner::I64M,
                      EventRunner::U64M, EventRunner::U8, int64_t, int64_t, int64_t, EventRunner::F64,
                      EventRunner::F64, EventRunner::F64, EventRunner::F64, EventRunner::F64, double, double,
                      const std::string&>(),
             "gate"_a.noconvert(), "comp_cols"_a.noconvert(), "every"_a.noconvert(), "cdf_offset"_a.noconvert(),
             "cdf_data"_a.noconvert(), "cdf_len"_a, "table_offset"_a.noconvert(), "table_size"_a.noconvert(),
             "table_cdf"_a.noconvert(), "table_exponents"_a.noconvert(), "polys_full"_a.noconvert(),
             "consts"_a.noconvert(), "n_det"_a, "n_obs"_a, "block"_a, "ln_c"_a.noconvert(), "inv_c"_a.noconvert(),
             "ln_c_lo"_a.noconvert(), "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a,
             "isa"_a)
        .def_prop_rw(
            "dense", [](const EventRunner& r) { return r.dense(); }, [](EventRunner& r, bool v) { r.set_dense(v); },
            "Whether the blocks take every gate in turn (else only those the schedule says fire); either way "
            "the same draws")
        .def("run", &EventRunner::run, "first"_a, "last"_a, "shots"_a, "rng"_a.noconvert(), "next_hit"_a.noconvert(),
             "polys_last"_a.noconvert(), "det_out"_a.noconvert(), "obs_out"_a.noconvert(), "packed"_a,
             "warm"_a = false,
             "Draws the shots first .. last - 1 into rows 0 .. last - first - 1 of det_out and obs_out, "
             "advancing rng and next_hit in place, as sdim.frame_events._event_run does.  `warm` says "
             "the outputs' pages are faulted in already (large ones are then written with streaming "
             "stores; the values are the same).");
    nb::class_<ChainRunner>(m, "ChainRunner",
                            "The q = 2 detector sampler on the chain stream of sdim.frame_chain.")
        .def(nb::init<ChainRunner::I64, ChainRunner::I64, ChainRunner::I64, ChainRunner::I64, ChainRunner::I64,
                      ChainRunner::I64, ChainRunner::F64, ChainRunner::I64, ChainRunner::I64, ChainRunner::I64,
                      ChainRunner::F64, ChainRunner::I64M, ChainRunner::F64, int64_t, ChainRunner::I64,
                      ChainRunner::I32, ChainRunner::U8, int64_t, int64_t, int64_t, ChainRunner::F64,
                      ChainRunner::F64, ChainRunner::F64, ChainRunner::F64, ChainRunner::F64, double, double,
                      const std::string&>(),
             "start"_a.noconvert(), "gate"_a.noconvert(), "mode"_a.noconvert(), "typ"_a.noconvert(),
             "coords"_a.noconvert(), "kind"_a.noconvert(), "lq"_a.noconvert(), "toff"_a.noconvert(),
             "tsize"_a.noconvert(), "coff"_a.noconvert(), "table_cdf"_a.noconvert(),
             "table_exponents"_a.noconvert(), "cdf_data"_a.noconvert(), "cdf_len"_a, "comp_off"_a.noconvert(),
             "comp_cols"_a.noconvert(), "consts"_a.noconvert(), "n_det"_a, "n_obs"_a, "block"_a,
             "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "ln_c_lo"_a.noconvert(), "inv_k_hi"_a.noconvert(),
             "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a, "isa"_a)
        .def_prop_ro("visible_groups", &ChainRunner::visible_groups,
                     "The groups whose events reach a column, which the runner walks")
        .def("run", &ChainRunner::run, "first"_a, "last"_a, "shots"_a, "seed"_a, "det_out"_a.noconvert(),
             "obs_out"_a.noconvert(), "packed"_a, "warm"_a = false,
             "Draws the shots first .. last - 1 of the chain stream of `seed` into rows 0 .. last - first - 1 "
             "of det_out and obs_out.");
    nb::class_<ChainRunnerQ>(m, "ChainRunnerQ",
                             "The q > 2 detector sampler on the chain stream of sdim.frame_chain.")
        .def(nb::init<ChainRunnerQ::I64, ChainRunnerQ::I64, ChainRunnerQ::I64, ChainRunnerQ::I64, ChainRunnerQ::I64,
                      ChainRunnerQ::I64, ChainRunnerQ::F64, ChainRunnerQ::I64, ChainRunnerQ::I64, ChainRunnerQ::I64,
                      ChainRunnerQ::F64, ChainRunnerQ::I64M, ChainRunnerQ::F64, int64_t, ChainRunnerQ::I64,
                      ChainRunnerQ::I32, ChainRunnerQ::I64, ChainRunnerQ::I64, int64_t, int64_t, int64_t, int64_t,
                      ChainRunnerQ::F64, ChainRunnerQ::F64, ChainRunnerQ::F64, ChainRunnerQ::F64, ChainRunnerQ::F64,
                      double, double, const std::string&>(),
             "start"_a.noconvert(), "gate"_a.noconvert(), "mode"_a.noconvert(), "typ"_a.noconvert(),
             "coords"_a.noconvert(), "kind"_a.noconvert(), "lq"_a.noconvert(), "toff"_a.noconvert(),
             "tsize"_a.noconvert(), "coff"_a.noconvert(), "table_cdf"_a.noconvert(),
             "table_exponents"_a.noconvert(), "cdf_data"_a.noconvert(), "cdf_len"_a, "comp_off"_a.noconvert(),
             "comp_cols"_a.noconvert(), "comp_coefs"_a.noconvert(), "consts"_a.noconvert(), "n_det"_a, "n_obs"_a,
             "block"_a, "q"_a, "ln_c"_a.noconvert(), "inv_c"_a.noconvert(), "ln_c_lo"_a.noconvert(),
             "inv_k_hi"_a.noconvert(), "inv_k_lo"_a.noconvert(), "ln2"_a, "ln2_lo"_a, "isa"_a)
        .def_prop_ro("visible_groups", &ChainRunnerQ::visible_groups,
                     "The groups whose events reach a column, which the runner walks")
        .def("run", &ChainRunnerQ::run, "first"_a, "last"_a, "shots"_a, "seed"_a, "det_out"_a.noconvert(),
             "obs_out"_a.noconvert(),
             "Draws the shots first .. last - 1 of the chain stream of `seed` into rows 0 .. last - first - 1 "
             "of det_out and obs_out.");
    bind_frame_events_q(m);
    bind_frame_packed(m);
}

}  // namespace sdim_native
