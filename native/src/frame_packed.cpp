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
#include "frame_events.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "frame_events_shared.hpp"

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
    for (int64_t w = 0; w < nwords; ++w) {
        const int64_t s0 = 64 * w;
        const int ns = static_cast<int>(std::min<int64_t>(64, shots - s0));
        for (int64_t c0 = 0; c0 < ncols; c0 += 64) {
            const int nc = static_cast<int>(std::min<int64_t>(64, ncols - c0));
            for (int i = 0; i < nc; ++i) {
                tile[i] = lo[(c0 + i) * lo_words + w] ^ (flip[c0 + i] ? ~uint64_t{0} : 0);
            }
            for (int i = nc; i < 64; ++i) tile[i] = 0;
            transpose64(tile);
            if (bit_packed) {
                const int64_t b0 = c0 >> 3;
                const int nb = static_cast<int>(std::min<int64_t>(8, row_bytes - b0));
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

class PackedDraw2 {
public:
    using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64M = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U8 = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64W = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64W = nb::ndarray<uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U64W2 = nb::ndarray<uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    PackedDraw2(U8 draw_fill, I64 draw_arg, I64 kinds, I64 modes, F64 log_q, I64 cdf_offset, F64 cdf_data,
                int64_t cdf_len, I64 table_offset, I64 table_size, F64 table_cdf, I64M table_exponents, F64 ln_c,
                F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo, double ln2, double ln2_lo, const std::string& isa)
        : cdf_len_(cdf_len) {
        const size_t g = kinds.shape(0);
        if (draw_arg.shape(0) != draw_fill.shape(0) || modes.shape(0) != g || log_q.shape(0) != g ||
            cdf_offset.shape(0) != g || table_offset.shape(0) != g || table_size.shape(0) != g ||
            table_exponents.shape(1) != 4 || ln_c.shape(0) != 256 || inv_c.shape(0) != 256 ||
            ln_c_lo.shape(0) != 256 || inv_k_hi.shape(0) != 12 || inv_k_lo.shape(0) != 12) {
            throw nb::value_error("PackedDraw2: inconsistent arguments");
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
            throw nb::value_error("PackedDraw2: unsupported instruction set");
        }
        fill_kind_ = chosen == Isa::avx512 ? kFillAvx512 : (chosen == Isa::avx2 ? kFillAvx2 : kFillScalar);
        draw_fill_.assign(draw_fill.data(), draw_fill.data() + draw_fill.shape(0));
        draw_arg_.assign(draw_arg.data(), draw_arg.data() + draw_arg.shape(0));
        kinds_.assign(kinds.data(), kinds.data() + g);
        modes_.assign(modes.data(), modes.data() + g);
        lk_.assign(log_q.data(), log_q.data() + g);
        inv_.resize(g);
        for (size_t k = 0; k < g; ++k) inv_[k] = 1.0 / lk_[k];
        cdf_offset_.assign(cdf_offset.data(), cdf_offset.data() + g);
        cdf_data_.assign(cdf_data.data(), cdf_data.data() + cdf_data.shape(0));
        table_offset_.assign(table_offset.data(), table_offset.data() + g);
        table_size_.assign(table_size.data(), table_size.data() + g);
        table_cdf_.assign(table_cdf.data(), table_cdf.data() + table_cdf.shape(0));
        table_exp_.assign(table_exponents.data(), table_exponents.data() + 4 * table_exponents.shape(0));
        for (size_t e = 0; e < draw_arg_.size(); ++e) {
            const int64_t k = draw_arg_[e];
            if (k < 0 || (!draw_fill_[e] && static_cast<size_t>(k) >= g)) {
                throw nb::value_error("PackedDraw2: a draw entry is out of range");
            }
            if (!draw_fill_[e]) ++noise_entries_;
        }
    }

    // _packed_draw at q = 2, with the same arguments and result (see there).
    std::tuple<int64_t, int64_t, int64_t> draw(int64_t block, int64_t col0, int64_t end, int64_t e_start,
                                               int64_t cap, int64_t shots, I64W next_hit, U64W rng, U64W2 fill_lo,
                                               I64W events) {
        if (rng.shape(0) != 4 || next_hit.shape(0) != kinds_.size() || block < 64 || (block & 63) ||
            end - col0 > static_cast<int64_t>(fill_lo.shape(1)) * 64 ||
            col0 < 0 || end < col0 || e_start < 0 ||
            // A noise entry draws at most one event per shot, and a pass stops once it reaches cap.
            static_cast<int64_t>(events.shape(0)) < std::min(cap + block, noise_entries_ * (end - col0))) {
            throw nb::value_error("PackedDraw2.draw: inconsistent arguments");
        }
        for (size_t e = 0; e < draw_arg_.size(); ++e) {
            if (draw_fill_[e] && draw_arg_[e] >= static_cast<int64_t>(fill_lo.shape(0))) {
                throw nb::value_error("PackedDraw2.draw: a fill slot is out of range");
            }
        }
        nb::gil_scoped_release release;
        uint64_t* st = rng.data();
        PStream rs{Rng{st[0], st[1], st[2], st[3]}, &T_};
        int64_t* hits = next_hit.data();
        uint64_t* fills = fill_lo.data();
        const int64_t fw = static_cast<int64_t>(fill_lo.shape(1));
        int64_t* ev = events.data();
        const int64_t n_entries = static_cast<int64_t>(draw_arg_.size());
        auto result = run(rs, block, col0, end, e_start, cap, shots, hits, fills, fw, ev, n_entries);
        st[0] = rs.g.s0;
        st[1] = rs.g.s1;
        st[2] = rs.g.s2;
        st[3] = rs.g.s3;
        return result;
    }

private:
    // The Pauli of a firing gate at d = 2 (_draw_pauli).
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
            for (int64_t e = e0; e < n_entries; ++e) {
                const int64_t k = draw_arg_[e];
                if (draw_fill_[e]) {
                    fill_bits(rs.g, fills + k * fw + woff, width, fill_kind_);
                    continue;
                }
                const int64_t mode = modes_[k];
                if (mode == kGeometric) {
                    if (hits[k] >= bend) continue;
                } else if (mode == kNever) {
                    continue;
                }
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
            b0 = bend;
            if (e_start > 0 || n >= cap) break;
            e0 = 0;
        }
        return {n, b0, 0};
    }

    LogTables T_{};
    int fill_kind_ = kFillScalar;
    int64_t cdf_len_ = 0;
    int64_t noise_entries_ = 0;
    std::vector<uint8_t> draw_fill_;
    std::vector<int64_t> draw_arg_, kinds_, modes_, cdf_offset_, table_offset_, table_size_, table_exp_;
    std::vector<double> lk_, inv_, cdf_data_, table_cdf_;
};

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
             "and next_hit in place.");
}

}  // namespace sdim_native
