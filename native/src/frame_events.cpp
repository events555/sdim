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

// The generator's outputs, made kBuf at a time with ln_fast of their skip_n: every gate's draws
// wait on the skips before them, and this takes the logarithms out of that chain.  `gen` is the
// state after the buffered outputs, `snap[i]` the state before output 16 i.  A jump drops the
// outputs not taken, so the buffer starts at kMin outputs after a jump and doubles up to kBuf.
struct StreamBuf {
    static constexpr int kBuf = 256, kMin = 16, kSnap = 16;
    Rng gen;
    Rng snap[kBuf / kSnap];
    const LogTables* T;
    int want = kMin;
    int vec = 0;  // the batches: 0 scalar, 1 AVX2, 2 AVX-512 (as the runner's instruction set allows)
    alignas(64) uint64_t raw[kBuf];
    alignas(64) double ln[kBuf];

    void refill(int n);
};

// A read position in a StreamBuf.  (Kept apart from the buffer, whose address escapes, so that
// the position can stay in a register.)
struct Stream {
    StreamBuf* b;
    int pos = 0, len = 0;

    SDIM_FE_INLINE void fill() {
        const int n = b->want;
        b->refill(n);
        b->want = n < StreamBuf::kBuf ? 2 * n : n;
        pos = 0;
        len = n;
    }

    SDIM_FE_INLINE uint64_t next() {
        if (SDIM_FE_UNLIKELY(pos == len)) fill();
        return b->raw[pos++];
    }

    SDIM_FE_INLINE uint64_t next_ln(double& l) {
        if (SDIM_FE_UNLIKELY(pos == len)) fill();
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
void ln_batch_avx512(const LogTables& T, const uint64_t* raw, double* ln, int n) {
    const __m512i one_n = _mm512_set1_epi64(static_cast<long long>(kOneN));
    const __m512i base = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ull + 0x40000000000000ull));
    const __m512i k255 = _mm512_set1_epi64(255);
    const __m512i nine = _mm512_set1_epi64(9);
    const __m512d half = _mm512_set1_pd(-0.5), third = _mm512_set1_pd(0.3333333333333333),
                  quarter = _mm512_set1_pd(-0.25), fifth = _mm512_set1_pd(0.2), ln2 = _mm512_set1_pd(T.ln2);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i r = _mm512_loadu_si512(reinterpret_cast<const void*>(raw + i));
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
        _mm512_storeu_pd(ln + i, _mm512_add_pd(_mm512_mul_pd(e, ln2), _mm512_add_pd(ln_c, p)));
    }
    ln_batch_scalar(T, raw + i, ln + i, n - i);
}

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
#endif

#if SDIM_FE_X86
// raw[i] = rotl(raw[i] * 5, 7) * 9, eight at a time (n a multiple of 8).
SDIM_FE_TARGET("avx512f,avx512dq")
void scramble_avx512(uint64_t* raw, int n) {
    const __m512i five = _mm512_set1_epi64(5), nine = _mm512_set1_epi64(9);
    for (int i = 0; i < n; i += 8) {
        __m512i v = _mm512_loadu_si512(raw + i);
        v = _mm512_mullo_epi64(_mm512_rol_epi64(_mm512_mullo_epi64(v, five), 7), nine);
        _mm512_storeu_si512(raw + i, v);
    }
}
#endif

// n is a multiple of kSnap.
void StreamBuf::refill(int n) {
#if SDIM_FE_X86
    if (vec == 2) {
        for (int c = 0; c < n; c += kSnap) {
            snap[c / kSnap] = gen;
            for (int i = c; i < c + kSnap; ++i) raw[i] = gen.step();
        }
        scramble_avx512(raw, n);
        ln_batch_avx512(*T, raw, ln, n);
        return;
    }
#endif
    for (int c = 0; c < n; c += kSnap) {
        snap[c / kSnap] = gen;
        for (int i = c; i < c + kSnap; ++i) raw[i] = gen.next();
    }
#if SDIM_FE_X86
    if (vec == 1) {
        ln_batch_avx2(*T, raw, ln, n);
        return;
    }
#endif
    ln_batch_scalar(*T, raw, ln, n);
}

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

SDIM_FE_TARGET("avx512f,avx512bw")
void spread_u8_avx512(const uint64_t* bits, uint8_t* out, int64_t n) {
    const __m512i one = _mm512_set1_epi8(1);
    int64_t c = 0;
    for (; c + 64 <= n; c += 64) {
        _mm512_storeu_si512(reinterpret_cast<void*>(out + c), _mm512_maskz_mov_epi8(bits[c >> 6], one));
    }
    if (c < n) {
        __mmask64 keep = (~uint64_t{0}) >> (64 - (n - c));
        _mm512_mask_storeu_epi8(out + c, keep, _mm512_maskz_mov_epi8(bits[c >> 6], one));
    }
}

SDIM_FE_TARGET("avx2")
void spread_u8_avx2(const uint64_t* bits, uint8_t* out, int64_t n) {
    const __m256i pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3,
                                          3, 3, 3, 3, 3, 3, 3);
    const __m256i mask = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
    const __m256i one = _mm256_set1_epi8(1);
    int64_t c = 0;
    for (; c + 32 <= n; c += 32) {
        uint32_t word = static_cast<uint32_t>(bits[c >> 6] >> (c & 63));
        __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(word)), pick);
        v = _mm256_cmpeq_epi8(_mm256_and_si256(v, mask), mask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + c), _mm256_and_si256(v, one));
    }
    for (; c < n; ++c) {
        out[c] = static_cast<uint8_t>((bits[c >> 6] >> (c & 63)) & 1);
    }
}
#endif

SDIM_FE_INLINE void xor64(void* p, uint64_t m) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    v ^= m;
    std::memcpy(p, &v, 8);
}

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

void spread_u8_scalar(const uint64_t* bits, uint8_t* out, int64_t n) {
    static const ByteTable table;
    int64_t c = 0;
    if constexpr (std::endian::native == std::endian::little) {
        for (; c + 8 <= n; c += 8) {
            uint64_t v = table.v[(bits[c >> 6] >> (c & 63)) & 255];
            std::memcpy(out + c, &v, 8);
        }
    }
    for (; c < n; ++c) {
        out[c] = static_cast<uint8_t>((bits[c >> 6] >> (c & 63)) & 1);
    }
}

template <typename T>
void spread_generic(const uint64_t* bits, char* out, int64_t n, int64_t stride_bytes) {
    for (int64_t c = 0; c < n; ++c) {
        T v = static_cast<T>((bits[c >> 6] >> (c & 63)) & 1);
        std::memcpy(out + c * stride_bytes, &v, sizeof(T));
    }
}

// --------------------------------------------------------------------------
// The sampler

// A noise gate, one cache line: what an event of it reads.
struct alignas(64) GateRec {
    int64_t next;      // the next hit (in a run's copy of the records)
    double inv;        // 1 / log(1 - p)
    uint8_t kind;
    uint8_t mode;
    uint8_t n_inline;  // columns in cols (2, 4 or 8), kWindow, kWindow2 or kList
    uint8_t pad;
    uint32_t runs;     // fill runs before the gate in a block
    uint32_t codes;    // inline: the component of column t in bits 3 t .. 3 t + 2
    // Inline: up to 8 column positions.  kWindow: the masks of the four components (words 2 c
    // .. 2 c + 1) over the 64 detector bits from byte `codes` of a row.  kWindow2: word 0 the
    // index of the gate's eight masks in the runner's `wmask_` (see to_window).  Else: words
    // 0 .. 1 the start of the columns in `list`, words 2 .. 3 the ends of the four components
    // (16 bits each, relative to the start).
    uint32_t cols[8];
};
static_assert(sizeof(GateRec) == 64);
constexpr uint8_t kList = 255, kWindow = 254, kWindow2 = 253;

// A run's scratch.  The gates wait for the block of their next hit in `slots` (block b in slot
// b % slots.size()) while it is fewer than slots.size() blocks ahead, else in `far`, which moves
// into the slots every slots.size() / 2 blocks.  A block's gates are put in gate order through
// the bitset `cur` (zero between blocks).
struct Scratch {
    std::vector<GateRec> recs;
    std::vector<std::vector<int32_t>> slots;
    std::vector<int32_t> far, fire;
    std::vector<uint64_t> cur;
    std::vector<uint64_t> buf;
    std::vector<uint8_t> tile;  // bit-packed output: the detectors' template, block rows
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
        det_words_ = (n_det + 63) >> 6;
        words_ = det_words_ + ((n_obs + 63) >> 6);
        const int64_t ncols = n_det + n_obs;
        auto pos = [&](int64_t c) -> uint32_t {
            if (c < 0 || c >= ncols) throw nb::value_error("EventRunner: a column is out of range");
            return static_cast<uint32_t>(c < n_det ? c : det_words_ * 64 + (c - n_det));
        };
        templ_.assign(static_cast<size_t>(std::max<int64_t>(words_, 1)), 0);
        for (int64_t c = 0; c < ncols; ++c) {
            if (consts.data()[c] & 1) {
                uint32_t p = pos(c);
                templ_[p >> 6] |= uint64_t{1} << (p & 63);
            }
        }
        list_.resize(comp_cols.shape(0));
        for (size_t e = 0; e < list_.size(); ++e) {
            list_[e] = pos(comp_cols.data()[e]);
        }
        const int64_t g = static_cast<int64_t>(gate.shape(0));
        num_gates_ = g;
        if (g >= (int64_t{1} << 31)) throw nb::value_error("EventRunner: too many gates");
        recs_.resize(static_cast<size_t>(g));
        lk_.resize(static_cast<size_t>(g));
        for (int64_t k = 0; k < g; ++k) {
            const int64_t* row = gate.data() + 8 * k;
            GateRec& r = recs_[k];
            std::memset(&r, 0, sizeof(r));
            double lk;
            std::memcpy(&lk, row + 1, 8);
            lk_[k] = lk;
            r.inv = 1.0 / lk;
            int64_t meta = row[2];
            r.kind = static_cast<uint8_t>(meta & 255);
            r.mode = static_cast<uint8_t>((meta >> 8) & 255);
            r.runs = static_cast<uint32_t>(meta >> 16);
            if (static_cast<int64_t>(r.runs) > static_cast<int64_t>(polys_full.shape(0)) || r.mode > kPerShot) {
                throw nb::value_error("EventRunner: a gate's record is inconsistent");
            }
            int64_t ends = row[3];
            if (ends < 0) {
                const int32_t* c32 = reinterpret_cast<const int32_t*>(row + 4);
                int n = 0;
                uint32_t codes = 0;
                for (int t = 0; t < 8; ++t) {
                    int comp = static_cast<int>((ends >> (3 * t)) & 7);
                    if (comp < 4) {
                        r.cols[n] = pos(c32[t]);
                        codes |= static_cast<uint32_t>(comp) << (3 * n);
                        ++n;
                    }
                }
                // Pad to 2, 4 or 8 columns with column 0 under component 7, which no draw sets.
                const int padded = n <= 2 ? 2 : (n <= 4 ? 4 : 8);
                for (; n < padded; ++n) {
                    r.cols[n] = 0;
                    codes |= uint32_t{7} << (3 * n);
                }
                r.n_inline = static_cast<uint8_t>(n);
                r.codes = codes;
                to_window(r, (n_det + 7) >> 3, wmask_);
            } else {
                r.n_inline = kList;
                uint64_t start = static_cast<uint64_t>(row[4]);
                uint64_t e = static_cast<uint64_t>(ends);
                // toggle walks component i from end(i - 1) to end(i) of the list at start.
                const uint64_t e0 = e & 0xFFFF, e1 = (e >> 16) & 0xFFFF, e2 = (e >> 32) & 0xFFFF, e3 = e >> 48;
                if (e0 > e1 || e1 > e2 || e2 > e3 || start > list_.size() || e3 > list_.size() - start) {
                    throw nb::value_error("EventRunner: a gate's columns are out of range");
                }
                std::memcpy(&r.cols[0], &start, 8);
                std::memcpy(&r.cols[2], &e, 8);
            }
            if ((r.kind == kPauliTable || r.kind == kPauliClass) && r.mode != kNever && r.mode != kPerShot) {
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
            if (r.mode == kPerShot) {
                if (k >= static_cast<int64_t>(cdf_offset.shape(0)) || cdf_len < 1 || cdf_offset.data()[k] < 0 ||
                    cdf_offset.data()[k] > static_cast<int64_t>(cdf_data.shape(0)) - cdf_len) {
                    throw nb::value_error("EventRunner: a gate's distribution is out of range");
                }
            }
        }
        every_.assign(every.data(), every.data() + every.shape(0));
        for (int64_t k : every_) {
            if (k < 0 || k >= g) throw nb::value_error("EventRunner: `every` is out of range");
        }
        cdf_offset_.assign(cdf_offset.data(), cdf_offset.data() + cdf_offset.shape(0));
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        table_offset_.assign(table_offset.data(), table_offset.data() + table_offset.shape(0));
        table_size_.assign(table_size.data(), table_size.data() + table_size.shape(0));
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        polys_full_.assign(polys_full.data(), polys_full.data() + 4 * polys_full.shape(0));
        num_runs_ = static_cast<int64_t>(polys_full.shape(0));
        nwg_ = (g + 63) >> 6;
        // Without a schedule when the gates fire in 60% of the blocks or more, counting a gate of
        // x = block * -log(1 - p) expected events per block as x / (1 + x), a little below its
        // chance 1 - exp(-x).  Measured: the schedule wins at x near 0.5 and 1, scanning at x = 2.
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

    // Draws the shots first .. last - 1 of `shots` (see sdim.frame_events._event_run) into rows
    // 0 .. last - first - 1 of det_out and obs_out.
    void run(int64_t first, int64_t last, int64_t shots, nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig> rng_arr,
             nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig> next_arr, U64M polys_last, nb::ndarray<> det_out,
             nb::ndarray<> obs_out, bool packed) {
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
        const uint64_t* pl = polys_last.data();
        std::unique_ptr<Scratch> sc = take();
        {
            nb::gil_scoped_release release;
            run_blocks(first, last, shots, state, next, pl, det, obs, packed, *sc);
        }
        give(std::move(sc));
    }

    bool dense() const { return dense_; }
    void set_dense(bool v) { dense_ = v; }

private:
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
        s->recs = recs_;
        s->slots.resize(kSlots);
        s->far.reserve(static_cast<size_t>(num_gates_));
        s->fire.assign(static_cast<size_t>(std::max<int64_t>(num_gates_, 1)), 0);
        s->cur.assign(static_cast<size_t>(std::max<int64_t>(nwg_, 1)), 0);
        s->buf.assign(static_cast<size_t>(block_ * std::max<int64_t>(words_, 1)), 0);
        return s;
    }

    void give(std::unique_ptr<Scratch> s) {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        if (pool_.size() < 2) pool_.push_back(std::move(s));
    }

    // Gate k into the slot of block nb if the slots reach it (from block cur), else into far.
    SDIM_FE_INLINE static void schedule(Scratch& sc, int32_t k, int64_t nb, int64_t cur) {
        if (nb < cur + kSlots) {
            sc.slots[nb & (kSlots - 1)].push_back(k);
        } else {
            sc.far.push_back(k);
        }
    }

    // An inline gate whose columns are detectors within 8 bytes of a row (of nbytes >= 8) as
    // kWindow: XORing the 64 bits from byte `base` with the masks of the drawn components flips
    // the same bits as the columns one by one.  Within two such windows (from bytes base and
    // base2, nbytes < 2**16), as kWindow2: the masks of window w and component c in wmask[8 i +
    // 4 w + c], the bases in codes (base | base2 << 16).  (Little-endian rows only: run_blocks's
    // sinks.)
    static void to_window(GateRec& r, int64_t nbytes, std::vector<uint64_t>& wmask) {
        if (std::endian::native != std::endian::little || nbytes < 8) return;
        uint32_t lo = UINT32_MAX, hi = 0;
        for (int t = 0; t < r.n_inline; ++t) {
            if (((r.codes >> (3 * t)) & 7) > 3) continue;
            if (r.cols[t] >= static_cast<uint64_t>(nbytes) * 8) return;  // an observable
            lo = std::min(lo, r.cols[t] >> 3);
            hi = std::max(hi, r.cols[t] >> 3);
        }
        if (lo == UINT32_MAX) return;
        const uint32_t last = static_cast<uint32_t>(nbytes - 8);
        const uint32_t base = std::min(lo, last);
        uint32_t base2 = base;
        if (hi >= base + 8) {
            if (nbytes >= (int64_t{1} << 16) || wmask.size() >= (size_t{1} << 31)) return;
            uint32_t lo2 = UINT32_MAX;
            for (int t = 0; t < r.n_inline; ++t) {
                if (((r.codes >> (3 * t)) & 7) > 3 || (r.cols[t] >> 3) < base + 8) continue;
                lo2 = std::min(lo2, r.cols[t] >> 3);
            }
            base2 = std::min(lo2, last);
            if (hi >= base2 + 8) return;
        }
        uint64_t m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int t = 0; t < r.n_inline; ++t) {
            const uint32_t comp = (r.codes >> (3 * t)) & 7;
            if (comp > 3) continue;
            const uint32_t byte = r.cols[t] >> 3;
            const uint32_t w = byte < base + 8 ? 0 : 1;
            m[4 * w + comp] ^= uint64_t{1} << (r.cols[t] - 8 * (w ? base2 : base));
        }
        if (base2 == base) {
            std::memcpy(r.cols, m, 32);
            r.codes = base;
            r.n_inline = kWindow;
            return;
        }
        r.cols[0] = static_cast<uint32_t>(wmask.size() / 8);
        wmask.insert(wmask.end(), m, m + 8);
        r.codes = base | (base2 << 16);
        r.n_inline = kWindow2;
    }

    SDIM_FE_INLINE static uint64_t select(const uint64_t* m, unsigned bits) {
        return (m[0] & (0 - static_cast<uint64_t>(bits & 1))) ^ (m[1] & (0 - static_cast<uint64_t>((bits >> 1) & 1))) ^
               (m[2] & (0 - static_cast<uint64_t>((bits >> 2) & 1))) ^
               (m[3] & (0 - static_cast<uint64_t>((bits >> 3) & 1)));
    }

    template <class Row>
    SDIM_FE_INLINE void toggle(Row row, const GateRec& r, unsigned bits) const {
        if (r.n_inline == kWindow) {
            uint64_t m[4];
            std::memcpy(m, r.cols, sizeof(m));
            row.flip64(r.codes, select(m, bits));
            return;
        }
        if (r.n_inline == kWindow2) {
            const uint64_t* m = wmask_.data() + 8 * static_cast<size_t>(r.cols[0]);
            row.flip64(r.codes & 0xFFFF, select(m, bits));
            row.flip64(r.codes >> 16, select(m + 4, bits));
            return;
        }
        if (r.n_inline != kList) {
            const uint32_t codes = r.codes;
            auto one = [&](int t) { row.flip(r.cols[t], (bits >> ((codes >> (3 * t)) & 7)) & 1); };
            one(0);
            one(1);
            if (r.n_inline > 2) {
                one(2);
                one(3);
                if (r.n_inline > 4) {
                    one(4);
                    one(5);
                    one(6);
                    one(7);
                }
            }
            return;
        }
        uint64_t start, ends;
        std::memcpy(&start, &r.cols[0], 8);
        std::memcpy(&ends, &r.cols[2], 8);
        const uint32_t* cols = list_.data() + start;
        uint64_t a = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t e = (ends >> (16 * i)) & 0xFFFF;
            if ((bits >> i) & 1) {
                for (uint64_t t = a; t < e; ++t) row.flip(cols[t], 1);
            }
            a = e;
        }
    }

    // _draw_table at q = 2: the bits x1 | z1 << 1 | x2 << 2 | z2 << 3.
    SDIM_FE_INLINE unsigned draw_table(Stream& rng, int kind, int64_t k) const {
        double u = rng.unit();
        int64_t lo = table_offset_[k];
        int64_t hi = lo + table_size_[k] - 1;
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
        if (kind == kPauliClass) {
            if (x1 != 0) x1 = 1 + rng.below(1);
            if (z1 != 0) z1 = 1 + rng.below(1);
            if (x2 != 0) x2 = 1 + rng.below(1);
            if (z2 != 0) z2 = 1 + rng.below(1);
        }
        return static_cast<unsigned>((x1 & 1) | ((z1 & 1) << 1) | ((x2 & 1) << 2) | ((z2 & 1) << 3));
    }

    // draw2 without a branch on the kind when the buffer holds the four outputs a draw can take
    // and none of the rare cases occurs (else draw2 itself, from the same outputs).  The same
    // values: below(1) is 0; below(2) is the output's top bit, since the threshold
    // (2**32 - 2) % 2 is 0; below(3) is the high word of (r >> 32) * 3 unless its low word is 0
    // (the threshold (2**32 - 3) % 3 is 1); the bits of 1 + below(3) are x1 | z1 << 1.
    SDIM_FE_INLINE static unsigned draw2_fast(Stream& rng, int kind) {
        if (SDIM_FE_LIKELY(rng.len - rng.pos >= 4)) {
            const uint64_t* r = rng.b->raw + rng.pos;
            const uint64_t m = (r[0] >> 32) * 3;
            const unsigned two = static_cast<unsigned>((r[0] >> 63) | ((r[1] >> 63) << 1) | ((r[2] >> 63) << 2) |
                                                       ((r[3] >> 63) << 3));
            const unsigned one = kind == kN1D ? static_cast<unsigned>(1 + (m >> 32)) : (kind == kN1F ? 1u : 2u);
            const bool pair = kind > kN1P;
            const bool rare = pair ? two == 0 : (kind == kN1D && static_cast<uint32_t>(m) == 0);
            if (SDIM_FE_LIKELY(!rare)) {
                rng.pos += pair ? 4 : 1;
                return pair ? two : one;
            }
        }
        return draw2(rng, kind);
    }

    // _draw2.
    SDIM_FE_INLINE static unsigned draw2(Stream& rng, int kind) {
        if (kind == kN1D) {
            int64_t r = 1 + rng.below(3);
            return static_cast<unsigned>((r & 1) | (((r >> 1) & 1) << 1));
        }
        if (kind == kN1F) {
            return static_cast<unsigned>((1 + rng.below(1)) & 1);
        }
        if (kind == kN1P) {
            return static_cast<unsigned>(((1 + rng.below(1)) & 1) << 1);
        }
        while (true) {
            int64_t x1 = rng.below(2), z1 = rng.below(2), x2 = rng.below(2), z2 = rng.below(2);
            if (x1 != 0 || z1 != 0 || x2 != 0 || z2 != 0) {
                return static_cast<unsigned>((x1 & 1) | ((z1 & 1) << 1) | ((x2 & 1) << 2) | ((z2 & 1) << 3));
            }
        }
    }

    // A row of the scratch: the bits of column c in word c / 64.
    struct WordRow {
        uint64_t* row;
        SDIM_FE_INLINE void flip(uint32_t c, uint64_t bit) const { row[c >> 6] ^= bit << (c & 63); }
        SDIM_FE_INLINE void flip64(uint32_t byte, uint64_t m) const { xor64(reinterpret_cast<char*>(row) + byte, m); }
    };

    // The rows are the template, flipped, then written out (spread to values, or copied).
    struct WordSink {
        const EventRunner& er;
        const Out& det;
        const Out& obs;
        bool packed;
        uint64_t* buf;
        int64_t W;
        int64_t b0 = 0, width = 0;
        void begin(int64_t r0, int64_t w) {
            b0 = r0;
            width = w;
            for (int64_t r = 0; r < w; ++r) {
                std::memcpy(buf + r * W, er.templ_.data(), static_cast<size_t>(W) * 8);
            }
        }
        SDIM_FE_INLINE WordRow row(int64_t r) const { return {buf + r * W}; }
        void end() { er.emit(buf, width, b0, det, obs, packed); }
    };

    // A bit-packed row written in place: the detectors' bits in the output's bytes, the
    // observables' (from bit split on) in the scratch's words.
    struct ByteRow {
        uint8_t* d;
        uint64_t* o;
        uint32_t split;
        SDIM_FE_INLINE void flip(uint32_t c, uint64_t bit) const {
            if (SDIM_FE_UNLIKELY(c >= split)) {
                o[(c - split) >> 6] ^= bit << (c & 63);
            } else {
                d[c >> 3] ^= static_cast<uint8_t>(bit << (c & 7));
            }
        }
        SDIM_FE_INLINE void flip64(uint32_t byte, uint64_t m) const { xor64(d + byte, m); }
    };

    // Bit-packed output with byte rows (stride 1 within a row): the detectors' template goes
    // straight into the output's rows (one copy of a block of rows when they are contiguous).
    struct ByteSink {
        const EventRunner& er;
        const Out& det;
        const Out& obs;
        uint64_t* buf;    // the observables' words
        const uint8_t* tile;  // the detectors' template, block rows of nbytes
        int64_t OW, nbytes;
        int64_t b0 = 0, width = 0;
        void begin(int64_t r0, int64_t w) {
            b0 = r0;
            width = w;
            char* d = det.data + r0 * det.s0;
            if (nbytes == 0) {
            } else if (det.s0 == nbytes) {
                std::memcpy(d, tile, static_cast<size_t>(w * nbytes));
            } else {
                for (int64_t r = 0; r < w; ++r) std::memcpy(d + r * det.s0, tile, static_cast<size_t>(nbytes));
            }
            const uint64_t* t = er.templ_.data() + er.det_words_;
            for (int64_t r = 0; r < w; ++r) {
                for (int64_t i = 0; i < OW; ++i) buf[r * OW + i] = t[i];
            }
        }
        SDIM_FE_INLINE ByteRow row(int64_t r) const {
            return {reinterpret_cast<uint8_t*>(det.data + (b0 + r) * det.s0), buf + r * OW,
                    static_cast<uint32_t>(er.det_words_ * 64)};
        }
        void end() {
            const int64_t n = obs.cols;
            if (n == 0) return;
            const int64_t ob = (n + 7) >> 3;
            for (int64_t r = 0; r < width; ++r) {
                const uint64_t* bits = buf + r * OW;
                char* dst = obs.data + (b0 + r) * obs.s0;
                for (int64_t b = 0; b < ob; ++b) dst[b] = static_cast<char>((bits[b >> 3] >> (8 * (b & 7))) & 255);
            }
        }
    };

    void run_blocks(int64_t first, int64_t last, int64_t shots, uint64_t* state, int64_t* next, const uint64_t* pl,
                    const Out& det, const Out& obs, bool packed, Scratch& sc) const {
        const int64_t nbytes = (n_det_ + 7) >> 3;
        if (packed && std::endian::native == std::endian::little && (n_det_ == 0 || det.s1 == 1) &&
            (n_obs_ == 0 || obs.s1 == 1)) {
            if (sc.tile.empty() && nbytes) {
                sc.tile.resize(static_cast<size_t>(block_ * nbytes));
                for (int64_t r = 0; r < block_; ++r) std::memcpy(sc.tile.data() + r * nbytes, templ_.data(), nbytes);
            }
            ByteSink sink{*this, det, obs, sc.buf.data(), sc.tile.data(), words_ - det_words_, nbytes};
            if (dense_) {
                run_blocks_t<true>(first, last, shots, state, next, pl, sink, sc);
            } else {
                run_blocks_t<false>(first, last, shots, state, next, pl, sink, sc);
            }
        } else {
            WordSink sink{*this, det, obs, packed, sc.buf.data(), words_};
            if (dense_) {
                run_blocks_t<true>(first, last, shots, state, next, pl, sink, sc);
            } else {
                run_blocks_t<false>(first, last, shots, state, next, pl, sink, sc);
            }
        }
    }

    void emit(const uint64_t* buf, int64_t width, int64_t r0, const Out& det, const Out& obs, bool packed) const {
        for (int64_t r = 0; r < width; ++r) {
            const uint64_t* row = buf + r * words_;
            emit_part(row, det, r0 + r, packed);
            emit_part(row + det_words_, obs, r0 + r, packed);
        }
    }

    void emit_part(const uint64_t* bits, const Out& o, int64_t r, bool packed) const {
        const int64_t n = o.cols;
        if (n == 0) return;
        char* dst = o.data + r * o.s0;
        if (packed) {
            const int64_t nbytes = (n + 7) >> 3;
            if (o.s1 == 1 && std::endian::native == std::endian::little) {
                std::memcpy(dst, bits, static_cast<size_t>(nbytes));
            } else {
                for (int64_t b = 0; b < nbytes; ++b) {
                    dst[b * o.s1] = static_cast<char>((bits[b >> 3] >> (8 * (b & 7))) & 255);
                }
            }
            return;
        }
        switch (o.itemsize) {
            case 1:
                if (o.s1 == 1) {
#if SDIM_FE_X86
                    if (isa_ == Isa::avx512 && has_avx512bw()) {
                        spread_u8_avx512(bits, reinterpret_cast<uint8_t*>(dst), n);
                        return;
                    }
                    if (isa_ == Isa::avx2 || isa_ == Isa::avx512) {
                        spread_u8_avx2(bits, reinterpret_cast<uint8_t*>(dst), n);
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

    template <bool Dense, class Sink>
    void run_blocks_t(int64_t first, int64_t last, int64_t shots, uint64_t* state, int64_t* next,
                      const uint64_t* pl, Sink& sink, Scratch& sc) const {
        StreamBuf& sbuf = *sc.stream;
        sbuf.gen = Rng{state[0], state[1], state[2], state[3]};
        sbuf.want = StreamBuf::kMin;
#if SDIM_FE_X86
        sbuf.vec = isa_ == Isa::avx512 && has_avx512_ln() ? 2 : (isa_ == Isa::avx2 || isa_ == Isa::avx512) ? 1 : 0;
#endif
        sbuf.T = &T_;
        Stream rng{&sbuf};
        const int64_t block = block_;
        const int64_t n_blocks = (last - first + block - 1) / block;
        int bshift = 0;
        while ((int64_t{1} << bshift) < block) ++bshift;
        GateRec* recs = sc.recs.data();
        uint64_t* cur = sc.cur.data();
        int32_t* fire = sc.fire.data();
        for (auto& v : sc.slots) v.clear();
        sc.far.clear();
        for (int64_t k = 0; k < num_gates_; ++k) {
            int64_t h = next[k];
            recs[k].next = h;
            if (!Dense && recs[k].mode == kGeometric && h < last) {
                schedule(sc, static_cast<int32_t>(k), (h - first) >> bshift, 0);
            }
        }
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            const int64_t b0 = first + bk * block;
            const int64_t width = std::min(block, last - b0);
            const int64_t bend = b0 + width;
            const uint64_t* polys = width == block ? polys_full_.data() : pl;
            if (!Dense && bk && (bk & (kSlots / 2 - 1)) == 0 && !sc.far.empty()) {
                size_t kept = 0;
                for (size_t j = 0; j < sc.far.size(); ++j) {
                    int32_t k = sc.far[j];
                    int64_t nb = (recs[k].next - first) >> bshift;
                    if (nb < bk + kSlots) {
                        sc.slots[nb & (kSlots - 1)].push_back(k);
                    } else {
                        sc.far[kept++] = k;
                    }
                }
                sc.far.resize(kept);
            }
            sink.begin(b0 - first, width);
            int64_t consumed = 0;
            int64_t n_fire = 0;
            constexpr int64_t kAhead = 12;
            if (!Dense) {
                // The block's gates, in gate order.
                std::vector<int32_t>& list = sc.slots[bk & (kSlots - 1)];
                for (int64_t k : every_) list.push_back(static_cast<int32_t>(k));
                if (!list.empty()) {
                    int64_t wlo = nwg_, whi = 0;
                    for (int32_t k : list) {
                        int64_t w = k >> 6;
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
                for (int64_t j = 0; j < std::min(n_fire, kAhead); ++j) {
                    SDIM_FE_PREFETCH(&recs[fire[j]]);
                }
            }
            // Dense: most gates fire in most blocks, so they are taken in turn, without the schedule.
            const int64_t n_take = Dense ? num_gates_ : n_fire;
            for (int64_t j = 0; j < n_take; ++j) {
                int32_t k;
                if (Dense) {
                    k = static_cast<int32_t>(j);
                    const GateRec& Q = recs[k];
                    if (Q.mode == kNever || (Q.mode == kGeometric && Q.next >= bend)) continue;
                } else {
                    if (j + kAhead < n_fire) {
                        SDIM_FE_PREFETCH(&recs[fire[j + kAhead]]);
                    }
                    k = fire[j];
                }
                GateRec& R = recs[k];
                while (consumed < static_cast<int64_t>(R.runs)) {
                    rng.jump(polys + 4 * consumed);
                    ++consumed;
                }
                const int kind = R.kind;
                const int mode = R.mode;
                if (mode == kPerShot) {
                    const double* cdf = cdf_data_.data() + cdf_offset_[k];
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
                        if (bits) toggle(sink.row(s), R, bits);
                    }
                } else if (mode != kNever) {
                    const bool geometric = mode == kGeometric;
                    int64_t h = geometric ? R.next : b0;
                    const bool table = kind == kPauliTable || kind == kPauliClass;
                    while (h < bend) {
                        unsigned bits = table ? draw_table(rng, kind, k) : draw2_fast(rng, kind);
                        if (bits) toggle(sink.row(h - b0), R, bits);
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
            while (consumed < num_runs_) {
                rng.jump(polys + 4 * consumed);
                ++consumed;
            }
            sink.end();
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
    int64_t det_words_ = 0, words_ = 0, num_gates_ = 0, num_runs_ = 0, nwg_ = 0;
    static constexpr int64_t kSlots = 128;
    bool dense_ = false;
    Isa isa_ = Isa::scalar;
    std::vector<GateRec> recs_;
    std::vector<double> lk_;
    std::vector<uint32_t> list_;
    std::vector<uint64_t> templ_;
    std::vector<uint64_t> wmask_;  // kWindow2 gates' masks
    std::vector<int64_t> every_, cdf_offset_, table_offset_, table_size_, table_exp_;
    std::vector<double> cdf_data_, table_cdf_;
    std::vector<uint64_t> polys_full_;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<Scratch>> pool_;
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

}  // namespace

void bind_frame_events(nb::module_& m) {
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
             "Draws the shots first .. last - 1 into rows 0 .. last - first - 1 of det_out and obs_out, "
             "advancing rng and next_hit in place, as sdim.frame_events._event_run does.");
    bind_frame_events_q(m);
    bind_frame_packed(m);
}

}  // namespace sdim_native
