// The shots of a post-selected call of sdim.magic.MagicSampler at q = 2, without the rejected ones.
//
// Included by dem_walk.cpp, inside its unnamed namespace, after the lanes and magic_walk.hpp.
//
// The rows are those of magic_walk with the rejected shots left out: the stream of a block is read in
// the same order, so a rejected shot still takes its draws. It saves the rest of its work. The
// detectors that no axis touches have the sum of the shot's faults as their value, whatever the gauge
// coins are. When one of them is masked and not zero the shot is rejected, and all that is left of it is
// the number of coins it would have drawn, which the stream skips. A shot that no such detector rejects
// is rotated in full and then tested on the whole mask.
#pragma once

// dem_walk.cpp has these already, so they add nothing inside the namespace.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

// The shots of a block (sdim.dem._SAMPLE_CHUNK).
constexpr int64_t kKeptChunk = 256;

// The most bins. A lane keeps the least key of bins 8 .. 15 until one of them is read, since few models have
// more than 8 bins with many candidates.
constexpr int kKeptBins = 16;

// The blocks drawn at the same time.
constexpr int kKeptLanes = 8;

// walk_kept_lanes takes this many groups of lanes in turn, so that one waits for its numbers while the other works.
constexpr int kKeptGroups = 2;

// The gauge columns whose coins Shot::rotate draws for these positions: those of the runs with an odd term.
inline uint64_t coin_columns(const sdim_magic::Axes& axes, const uint64_t* value, const uint64_t* touched, int words) {
    uint64_t seen = 0;
    int end = 0;
    bool active = false;
    int word = 0;
    uint64_t left = touched[0];
    const auto settle = [&] {
        while (!left && ++word < words) left = touched[word];
        return word < words;
    };
    while (settle()) {
        const int bit = std::countr_zero(left);
        const int from = 64 * word + bit;
        const bool flips = (value[word] >> bit) & 1;
        left &= left - 1;
        if (from >= end) {
            end = axes.at[from].chain_end;
            active = false;
        }
        active ^= flips;
        if (!active) continue;
        const int stop = settle() ? std::min(end, 64 * word + std::countr_zero(left)) : end;
        for (int pos = from; pos < stop;) {
            const auto& a = axes.at[pos];
            const int next = std::min(stop, a.run_end);
            if (((axes.prefix[pos] - axes.prefix[next]) & 1) && a.img) seen |= a.gauge;
            pos = next;
        }
        if (word >= words) break;
    }
    return seen;
}

// coin_columns for at most 128 chain positions, on all of them at the same time.
struct CoinMap {
    uint64_t odd[2]{};     // the positions of odd weight in a run with a row img
    uint64_t single[2]{};  // the runs of one position
    uint64_t first[2]{};   // the first position of each chain
    uint64_t inner[2]{};   // all but the last one of each chain
    uint64_t gauge[128]{};
    uint8_t run_end[128]{};

    void read(const sdim_magic::Axes& axes) {
        for (int i = 0, chain = 0, run = 0; i < axes.size; ++i) {
            const auto& a = axes.at[i];
            const uint64_t bit = uint64_t{1} << (i & 63);
            const int w = i >> 6;
            if (i == chain) {
                first[w] |= bit;
                chain = a.chain_end;
            }
            if (i + 1 < chain) inner[w] |= bit;
            if (i == run) {
                run = a.run_end;
                if (run == i + 1) single[w] |= bit;
            }
            if (((axes.prefix[i] - axes.prefix[i + 1]) & 1) && a.img) odd[w] |= bit;
            gauge[i] = a.gauge;
            run_end[i] = static_cast<uint8_t>(a.run_end);
        }
    }

    static uint64_t running_parity(uint64_t v) {
        for (int k = 1; k < 64; k *= 2) v ^= v << k;
        return v;
    }

    uint64_t columns(const uint64_t* value, const uint64_t* touched) const {
        // The parity of the values up to each position, over all chains, and then from the chain's start: a chain
        // that starts at an odd parity is flipped. The sum below carries from its first position to its last one.
        const uint64_t p0 = running_parity(value[0]);
        const uint64_t p1 = running_parity(value[1]) ^ -(p0 >> 63);
        const uint64_t sum0 = ((p0 << 1) & first[0]) + inner[0];
        const uint64_t sum1 = ((p1 << 1 | p0 >> 63) & first[1]) + inner[1] + (sum0 < inner[0]);
        uint64_t left[2] = {(p0 ^ sum0 ^ inner[0]) & odd[0], (p1 ^ sum1 ^ inner[1]) & odd[1]};
        uint64_t seen = 0;
        for (int w = 0; w < 2; ++w)
            for (uint64_t v = left[w] & single[w]; v; v &= v - 1) seen |= gauge[64 * w + std::countr_zero(v)];
        left[0] &= ~single[0];
        left[1] &= ~single[1];
        // A run of several positions has a term for each piece between touched positions, odd with its weight.
        while (left[0] | left[1]) {
            const int from = left[0] ? std::countr_zero(left[0]) : 64 + std::countr_zero(left[1]);
            const auto below = [](int n, int w) {
                n -= 64 * w;
                return n <= 0 ? uint64_t{0} : n >= 64 ? ~uint64_t{0} : (uint64_t{1} << n) - 1;
            };
            int stop = run_end[from];
            for (int w = 1; w >= 0; --w) {
                const uint64_t cut = touched[w] & ~below(from + 1, w);
                if (cut) stop = std::min(stop, 64 * w + std::countr_zero(cut));
            }
            int weight = 0;
            for (int w = 0; w < 2; ++w) {
                weight += std::popcount(left[w] & below(stop, w));
                left[w] &= ~below(stop, w);
            }
            if (weight & 1) seen |= gauge[from];
        }
        return seen;
    }
};

// The faults of a mechanism are entries of `words`, one per value of its generators' coefficients: entry
// offsets[k] + mask, of KeptPlan::kStride<Words> words. First the words that add up, the image (2) and the
// values on the chain positions (Words). Then the words that collect, the touched positions (Words), the
// gauge columns whose coins a shot with this fault alone draws, and its chains (chain c is bit c mod 64).
// Entry 0 of a mechanism is empty.
struct KeptPlan {
    template <int Words>
    static constexpr int kStride = 4 + 2 * Words;
    int n_bins = 0;
    int width = 0;
    int pos_words = 2;
    double candidates = 0;  // of a block, on average
    LaneBin bins[kKeptBins];
    std::vector<uint8_t> meta8;
    std::vector<uint32_t> offsets;
    std::vector<uint64_t> info;  // the same of a mechanism in one word: offset << 32 | coin << 16 | class << 8 | mask
    std::vector<uint64_t> store;
    const uint64_t* words = nullptr;  // in `store`, on a cache line
    sdim_magic::Axes axes;
    CoinMap coins;  // with Words = 2
    sdim_magic::Image masked;  // the detectors that must be 0
    sdim_magic::Image fixed;   // those of them that no axis touches
};

// The kept rows of a block that are not zero, each with its place among the kept rows of the block.
struct KeptRow {
    int64_t at;
    sdim_magic::Image image;
};

struct KeptBlock {
    int lane;
    size_t from, to;  // its rows in the lane's list
    int64_t kept;     // the number of rows it keeps, zero ones included
};


#if SDIM_WALK_X86
// steps * 8 draws of each of the eight generators s[0 .. 3][l], to out[l]. Those not in `mask` stay as they are.
SDIM_WALK_TARGET("avx512f,avx512dq")
inline void draw_lanes_avx512(uint64_t (*s)[8], uint64_t* const* out, unsigned mask, int64_t steps) {
    __m512i s0 = _mm512_load_si512(s[0]), s1 = _mm512_load_si512(s[1]);
    __m512i s2 = _mm512_load_si512(s[2]), s3 = _mm512_load_si512(s[3]);
    for (int64_t t = 0; t < steps; ++t) {
        __m512i r[8], a[8];
        for (int j = 0; j < 8; ++j) {
            const __m512i five = _mm512_rol_epi64(_mm512_add_epi64(s1, _mm512_slli_epi64(s1, 2)), 7);
            r[j] = _mm512_add_epi64(five, _mm512_slli_epi64(five, 3));
            const __m512i x = _mm512_slli_epi64(s1, 17);
            s2 = _mm512_xor_si512(s2, s0);
            s3 = _mm512_xor_si512(s3, s1);
            s1 = _mm512_xor_si512(s1, s2);
            s0 = _mm512_xor_si512(s0, s3);
            s2 = _mm512_xor_si512(s2, x);
            s3 = _mm512_rol_epi64(s3, 45);
        }
        for (int j = 0; j < 8; j += 2) {
            a[j] = _mm512_unpacklo_epi64(r[j], r[j + 1]);
            a[j + 1] = _mm512_unpackhi_epi64(r[j], r[j + 1]);
        }
        for (int j = 0; j < 2; ++j) {
            const __m512i p = _mm512_shuffle_i64x2(a[j], a[2 + j], 0x88), q = _mm512_shuffle_i64x2(a[j], a[2 + j], 0xDD);
            const __m512i v = _mm512_shuffle_i64x2(a[4 + j], a[6 + j], 0x88);
            const __m512i w = _mm512_shuffle_i64x2(a[4 + j], a[6 + j], 0xDD);
            _mm512_storeu_si512(out[j] + 8 * t, _mm512_shuffle_i64x2(p, v, 0x88));
            _mm512_storeu_si512(out[4 + j] + 8 * t, _mm512_shuffle_i64x2(p, v, 0xDD));
            _mm512_storeu_si512(out[2 + j] + 8 * t, _mm512_shuffle_i64x2(q, w, 0x88));
            _mm512_storeu_si512(out[6 + j] + 8 * t, _mm512_shuffle_i64x2(q, w, 0xDD));
        }
    }
    const __mmask8 m = static_cast<__mmask8>(mask);
    _mm512_mask_store_epi64(s[0], m, s0);
    _mm512_mask_store_epi64(s[1], m, s1);
    _mm512_mask_store_epi64(s[2], m, s2);
    _mm512_mask_store_epi64(s[3], m, s3);
}

SDIM_WALK_TARGET("avx2")
inline void draw_lanes_avx2(uint64_t (*s)[8], uint64_t* const* out, unsigned mask, int64_t steps) {
    for (int h = 0; h < 8; h += 4) {
        if (!((mask >> h) & 15)) continue;
        __m256i v[4], old[4];
        for (int k = 0; k < 4; ++k) old[k] = v[k] = _mm256_load_si256(reinterpret_cast<const __m256i*>(s[k] + h));
        for (int64_t t = 0; t < 2 * steps; ++t) {
            __m256i r[4];
            for (int j = 0; j < 4; ++j) {
                const __m256i five = _mm256_add_epi64(v[1], _mm256_slli_epi64(v[1], 2));
                const __m256i turned = _mm256_or_si256(_mm256_slli_epi64(five, 7), _mm256_srli_epi64(five, 57));
                r[j] = _mm256_add_epi64(turned, _mm256_slli_epi64(turned, 3));
                const __m256i x = _mm256_slli_epi64(v[1], 17);
                v[2] = _mm256_xor_si256(v[2], v[0]);
                v[3] = _mm256_xor_si256(v[3], v[1]);
                v[1] = _mm256_xor_si256(v[1], v[2]);
                v[0] = _mm256_xor_si256(v[0], v[3]);
                v[2] = _mm256_xor_si256(v[2], x);
                v[3] = _mm256_or_si256(_mm256_slli_epi64(v[3], 45), _mm256_srli_epi64(v[3], 19));
            }
            for (int j = 0; j < 2; ++j) {
                const __m256i p = j ? _mm256_unpackhi_epi64(r[0], r[1]) : _mm256_unpacklo_epi64(r[0], r[1]);
                const __m256i q = j ? _mm256_unpackhi_epi64(r[2], r[3]) : _mm256_unpacklo_epi64(r[2], r[3]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[h + j] + 4 * t), _mm256_permute2x128_si256(p, q, 0x20));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[h + 2 + j] + 4 * t),
                                    _mm256_permute2x128_si256(p, q, 0x31));
            }
        }
        const __m256i bit = _mm256_set_epi64x(8, 4, 2, 1);
        const __m256i on = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((mask >> h) & 15), bit), bit);
        for (int k = 0; k < 4; ++k)
            _mm256_store_si256(reinterpret_cast<__m256i*>(s[k] + h), _mm256_blendv_epi8(old[k], v[k], on));
    }
}
#endif

// The random numbers of the lanes, each with its own generator, and their logarithms. When the blocks take
// many draws, a refill makes numbers for every lane that has room, all at the same time.
struct KeptStreams {
    static constexpr int64_t kCap = 1024;
    alignas(64) uint64_t s[4][kKeptLanes];
    alignas(64) int64_t i[kKeptLanes]{}, n[kKeptLanes]{};
    int64_t step;  // the draws of a refill, a multiple of 8
    int level;
    bool together;
    bool logs;  // whether `ln` is filled
    unsigned live = 0;  // the lanes in use
    alignas(64) uint64_t buf[kKeptLanes][kCap];
    alignas(64) double ln[kKeptLanes][kCap];
    alignas(64) uint64_t unused[kCap];

    KeptStreams(double candidates, int level_, bool logs_) : level(level_), logs(logs_) {
        together = level != kLevelScalar && candidates > 128;
        step = std::clamp(static_cast<int64_t>(candidates / 32), int64_t{2}, int64_t{32}) * 8;
    }

    void start(int l, const uint64_t* state) {
        for (int k = 0; k < 4; ++k) s[k][l] = state[k];
        i[l] = n[l] = 0;
        live |= 1u << l;
    }

    // Makes numbers for lane l, at least step past i[l]. A lane that has skipped past its numbers drops as many.
    [[gnu::noinline]] void refill(const GeoTables& g, int l) {
        unsigned mask = 0;
        uint64_t* out[kKeptLanes];
        do {
            mask = 0;
            for (int j = 0; j < kKeptLanes; ++j) {
                out[j] = unused;
                const int64_t left = std::max<int64_t>(0, n[j] - i[j]);
                if (!((live >> j) & 1) || (j != l && (!together || left > kCap - step))) continue;
                mask |= 1u << j;
                if (left) {
                    std::memmove(buf[j], buf[j] + i[j], sizeof(uint64_t) * left);
                    if (logs) std::memmove(ln[j], ln[j] + i[j], sizeof(double) * left);
                }
                i[j] = std::max<int64_t>(0, i[j] - n[j]);
                out[j] = buf[j] + left;
                n[j] = left + step;
            }
#if SDIM_WALK_X86
            if (together && level == kLevelAvx512) {
                draw_lanes_avx512(s, out, mask, step / 8);
            } else if (together) {
                draw_lanes_avx2(s, out, mask, step / 8);
            } else
#endif
            {
                Rng rng{s[0][l], s[1][l], s[2][l], s[3][l]};
                for (int64_t t = 0; t < step; ++t) out[l][t] = rng.next();
                s[0][l] = rng.s0;
                s[1][l] = rng.s1;
                s[2][l] = rng.s2;
                s[3][l] = rng.s3;
            }
            for (int j = 0; j < kKeptLanes; ++j) {
                if (!logs || !((mask >> j) & 1)) continue;
                double* to = ln[j] + (n[j] - step);
#if SDIM_WALK_X86
                if (level == kLevelAvx512) {
                    ln_batch_avx512(g, out[j], to, step);
                    continue;
                }
                if (level == kLevelAvx2) {
                    ln_batch_avx2(g, out[j], to, step);
                    continue;
                }
#endif
                ln_batch_scalar(g, out[j], to, step);
            }
        } while (i[l] + 2 > n[l]);
    }

    uint64_t draw(const GeoTables& g, int l) {
        if (i[l] >= n[l]) refill(g, l);
        return buf[l][i[l]++];
    }
};

// Ends a shot of lane l with the sums `acc` (the words of an entry): takes its coins from the stream and
// keeps or rejects it. `mixed`: two of its faults share a chain, so their coins are not the union of the coins
// of each. `kept` counts the kept shots of the block.
template <int Words>
inline void finish_kept(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, const uint64_t* acc, bool mixed,
                        int64_t& kept, std::vector<KeptRow>& rows) {
    const uint64_t *value = acc + 2, *touched = value + Words;
    if ((acc[0] & p.fixed.word[0]) | (acc[1] & p.fixed.word[1])) {
        uint64_t seen = touched[Words];
        if (mixed) {
            if constexpr (Words == 2) seen = p.coins.columns(value, touched);
            else seen = coin_columns(p.axes, value, touched, Words);
        }
        st.i[l] += std::popcount(seen);
        return;
    }
    sdim_magic::Image image{{acc[0], acc[1]}};
    if (touched[Words + 1]) {
        sdim_magic::Shot shot;
        shot.image = image;
        std::copy(value, value + Words, shot.value);
        std::copy(touched, touched + Words, shot.touched);
        shot.rotate(p.axes, [&]() { return st.draw(g, l); });
        image = shot.image;
    }
    if ((image.word[0] & p.masked.word[0]) | (image.word[1] & p.masked.word[1])) return;
    if (image) rows.push_back({kept, image});
    ++kept;
}

// The first candidate of every bin in a new block of lane l, as keys (see LaneBin).
template <typename Put>
inline void first_kept(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int64_t chunk, Put put) {
    for (int b = 0; b < p.n_bins; ++b) {
        const LaneBin& B = p.bins[b];
        const int64_t total = B.n_b * chunk;
        const uint64_t r = st.draw(g, l);
        double ln;
        ln_batch_scalar(g, &r, &ln, 1);
        const double skip = skip_from_ln(g, ln, r, B.lk, B.inv, total);
        const int64_t pos = skip < static_cast<double>(total) ? static_cast<int64_t>(skip) : total;
        put(b, static_cast<uint64_t>(pos / B.n_b) << 40 | static_cast<uint64_t>(b) << 32 | static_cast<uint64_t>(pos));
    }
}

template <int Level, int Words>
[[gnu::always_inline]] inline void walk_kept_body(const GeoTables& g, const KeptPlan& p, int64_t chunk,
                                                  const uint64_t* states, int64_t n_blocks,
                                                  std::vector<KeptRow>* rows, KeptBlock* blocks) {
    constexpr int kSums = 2 + Words, kStride = KeptPlan::kStride<Words>;
    struct alignas(64) State {
        uint64_t acc[kStride];  // the words of the entries of the shot's faults, added and collected
        uint64_t mixed;        // not 0 when two faults of the shot share a chain
        uint64_t key, high;
        int64_t kept, c, shot;
        uint64_t K[kKeptBins];
        int64_t tot[kKeptBins];
    };
    State lanes[kKeptLanes];
    const auto streams = std::make_unique<KeptStreams>(p.candidates, Level, true);
    KeptStreams& st = *streams;
    const int busy = static_cast<int>(std::min<int64_t>(kKeptLanes, n_blocks));
    int64_t next_c = 0;
    int live = 0;
    const int64_t n_bins = p.n_bins;
    const auto clear = [](State& L) {
        for (int w = 0; w < kStride; ++w) L.acc[w] = 0;
        L.mixed = 0;
    };
    const auto start = [&](int l) {
        State& L = lanes[l];
        if (next_c >= n_blocks) {
            L.c = -1;
            st.live &= ~(1u << l);
            return;
        }
        ++live;
        L.c = next_c++;
        st.start(l, states + 4 * L.c);
        for (int64_t b = 0; b < n_bins; ++b) L.tot[b] = p.bins[b].n_b * chunk;
        first_kept(g, p, st, l, chunk, [&](int b, uint64_t key) { L.K[b] = key; });
        for (int64_t b = n_bins; b < kKeptBins; ++b) L.K[b] = kKeyNone;
        L.high = min8(L.K + 8);
        L.key = min_u64(min8(L.K), L.high);
        L.kept = 0;
        L.shot = 0;
        clear(L);
        blocks[L.c] = {l, rows[l].size(), 0, 0};
    };
    const uint64_t fixed0 = p.fixed.word[0], fixed1 = p.fixed.word[1];
    for (int l = 0; l < busy; ++l) start(l);
    while (live > 0) {
        for (int l = 0; l < busy; ++l) {
            State& L = lanes[l];
            if (L.c < 0) [[unlikely]] continue;
            const uint64_t key = L.key;
            const int64_t s = static_cast<int64_t>(key >> 40);
            const bool next = s != L.shot;
            const bool open = !((L.acc[0] & fixed0) | (L.acc[1] & fixed1));
            // Shots between two shots with a candidate have no fault, and stay.
            int64_t clean = s - L.shot - 1;
            uint64_t past = -static_cast<uint64_t>(next);
            if (next & (open | (L.mixed != 0) | (s >= chunk))) [[unlikely]] {
                finish_kept<Words>(g, p, st, l, L.acc, L.mixed != 0, L.kept, rows[l]);
                clear(L);
                L.kept += std::min(s, chunk) - L.shot - 1;
                L.shot = s;
                if (s >= chunk) [[unlikely]] {
                    blocks[L.c].to = rows[l].size();
                    blocks[L.c].kept = L.kept;
                    --live;
                    start(l);
                    continue;
                }
                past = 0;
            }
            // A shot that ended here is rejected, and no two of its faults share a chain.
            int64_t i = st.i[l] + static_cast<int64_t>(std::popcount(L.acc[kSums + Words] & past));
            L.kept += clean & static_cast<int64_t>(past);
            L.shot = s;
            if (i + 2 > st.n[l]) [[unlikely]] {
                st.i[l] = i;
                st.refill(g, l);
                i = st.i[l];
            }
            const uint64_t* const buf = st.buf[l];
            const int64_t b = static_cast<int64_t>((key >> 32) & 255);
            const int64_t pos = static_cast<int64_t>(key & 0xFFFFFFFFull);
            const LaneBin& B = p.bins[b];
            L.K[b] = kKeyNone;
            if (b >= 8) [[unlikely]] L.high = min8(L.K + 8);
            const uint64_t others = min_u64(min8(L.K), L.high);
            const int64_t k = B.first + pos - s * B.n_b;
            const uint32_t meta = p.meta8[k];
            const uint32_t cls = meta >> kMetaShift;
            const uint32_t fires = -static_cast<uint32_t>((buf[i] >> 11) < B.thr[cls]);
            const int64_t at = i + B.coin[cls];
            st.i[l] = at + 1;
            const uint32_t mask = static_cast<uint32_t>(buf[at]) & ((uint32_t{1} << (meta & kMetaSlow)) - 1);
            const uint64_t* const e = p.words + kStride * static_cast<size_t>(p.offsets[k] + (mask & fires));
            L.mixed = (L.mixed & ~past) | (L.acc[kStride - 1] & ~past & e[kStride - 1]);
            for (int w = 0; w < kSums; ++w) L.acc[w] = (L.acc[w] & ~past) ^ e[w];
            for (int w = kSums; w < kStride; ++w) L.acc[w] = (L.acc[w] & ~past) | e[w];
            const int64_t left = L.tot[b] - 1 - pos;
            const double x = st.ln[l][at] * B.inv;
            const double delta = (x + B.abs_inv) * kMargin;
            const double f = floor_lane<(Level >= kLevelAvx2)>(x);
            int64_t skip;
            if (static_cast<int>(x - f > delta) & static_cast<int>((f + 1.0) - x > delta)) [[likely]] {
                skip = static_cast<int64_t>(std::min(f, 4611686018427387904.0));
            } else {
                const double x2 = skip_from_ln(g, st.ln[l][at], buf[at], B.lk, B.inv, left);
                skip = x2 >= static_cast<double>(left) ? left : static_cast<int64_t>(x2);
            }
            skip = std::min(skip, left);
            const uint64_t np = static_cast<uint64_t>(pos + 1 + skip);
            const uint64_t nk = ((np * B.magic) >> B.shift) << 40 | static_cast<uint64_t>(b) << 32 | np;
            L.K[b] = nk;
            if (b >= 8) [[unlikely]] L.high = min_u64(L.high, nk);
            L.key = min_u64(nk, others);
        }
    }
}

#if SDIM_WALK_X86
// walk_kept_body with Words = 2, the eight lanes in one register. Each step takes the next candidate of every
// lane. The end of a shot that is not rejected on `fixed` alone, or whose faults share a chain, is left to
// finish_kept.
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt,sse4.1") SDIM_WALK_ALIGN
void walk_kept_lanes(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                     std::vector<KeptRow>* rows, KeptBlock* blocks) {
    constexpr int kStride = KeptPlan::kStride<2>;
    static_assert(kStride == 8);
    struct Group {
        alignas(64) uint64_t K[kKeptBins][8];
        alignas(64) uint64_t acc[8][kStride];
        alignas(64) int64_t shot[8], kept[8];
        alignas(64) int64_t coins[8];  // of the shot, unless its faults share a chain
        __m512i key;
        int64_t c[8];
        int first_lane;  // of the group, in rows
        unsigned live = 0, open = 0, mixed = 0;
        KeptStreams st;
        explicit Group(double candidates) : st(candidates, kLevelAvx512, false) {}
    };
    // The numbers of the bins, two registers each.
    struct Tables {
        alignas(64) int64_t first[kKeptBins]{}, n_b[kKeptBins]{}, last[kKeptBins]{}, magic[kKeptBins]{}, shift[kKeptBins]{};
        alignas(64) double inv[kKeptBins]{}, abs_inv[kKeptBins]{};
        alignas(64) uint64_t thr[4 * kKeptBins]{};
    };
    const int n_bins = p.n_bins;
    Tables T;
    for (int b = 0; b < n_bins; ++b) {
        const LaneBin& B = p.bins[b];
        T.first[b] = B.first;
        T.n_b[b] = B.n_b;
        T.last[b] = B.n_b * chunk - 1;
        T.magic[b] = static_cast<int64_t>(B.magic);
        T.shift[b] = B.shift;
        T.inv[b] = B.inv;
        T.abs_inv[b] = B.abs_inv;
        for (int c = 0; c < 4; ++c) T.thr[4 * b + c] = B.thr[c];
    }
    std::unique_ptr<Group> groups[kKeptGroups];
    int64_t next_c = 0;
    const auto start = [&](Group& G, int l) {
        KeptStreams& st = G.st;
        const unsigned bit = 1u << l;
        G.mixed &= ~bit;
        G.shot[l] = G.kept[l] = G.coins[l] = 0;
        std::memset(G.acc[l], 0, sizeof G.acc[l]);
        if (next_c >= n_blocks) {
            // The lane takes no part any more. Its key is after those of all bins.
            for (int b = 0; b < n_bins; ++b) G.K[b][l] = kKeyNone;
            G.live &= ~bit;
            G.open &= ~bit;
            st.live &= ~bit;
            return;
        }
        G.live |= bit;
        G.open |= bit;
        G.c[l] = next_c++;
        st.start(l, states + 4 * G.c[l]);
        first_kept(g, p, st, l, chunk, [&](int b, uint64_t key) { G.K[b][l] = key; });
        blocks[G.c[l]] = {G.first_lane + l, rows[G.first_lane + l].size(), 0, 0};
    };
    const __m512i one = _mm512_set1_epi64(1), low32 = _mm512_set1_epi64(0xFFFFFFFFll);
    const __m512i lane_base = _mm512_set_epi64(7 * KeptStreams::kCap, 6 * KeptStreams::kCap, 5 * KeptStreams::kCap,
                                               4 * KeptStreams::kCap, 3 * KeptStreams::kCap, 2 * KeptStreams::kCap,
                                               KeptStreams::kCap, 0);
    const __m512i fixed = _mm512_set_epi64(0, 0, 0, 0, 0, 0, static_cast<int64_t>(p.fixed.word[1]),
                                           static_cast<int64_t>(p.fixed.word[0]));
    const __m512i chunks = _mm512_set1_epi64(chunk);
    const __m512d margin = _mm512_set1_pd(kMargin), oned = _mm512_set1_pd(1.0), most = _mm512_set1_pd(4611686018427387904.0);
    const auto pick = [](__m512i at, const int64_t* t) SDIM_WALK_TARGET("avx512f") {
        return _mm512_permutex2var_epi64(_mm512_load_si512(t), at, _mm512_load_si512(t + 8));
    };
    const auto pickd = [](__m512i at, const double* t) SDIM_WALK_TARGET("avx512f") {
        return _mm512_permutex2var_pd(_mm512_load_pd(t), at, _mm512_load_pd(t + 8));
    };
    const auto least = [n_bins](const Group& G) SDIM_WALK_TARGET("avx512f") {
        __m512i key = _mm512_load_si512(G.K[0]);
        for (int b = 1; b < n_bins; ++b) key = _mm512_min_epu64(key, _mm512_load_si512(G.K[b]));
        return key;
    };
    int n_groups = 0;
    for (auto& group : groups) {
        if (n_groups && next_c >= n_blocks) break;
        group = std::make_unique<Group>(p.candidates);
        group->first_lane = 8 * n_groups++;
        for (int l = 0; l < 8; ++l) start(*group, l);
        group->key = least(*group);
    }
    for (int turn = 0, idle = 0; idle < n_groups; turn = turn + 1 < n_groups ? turn + 1 : 0) {
        Group& G = *groups[turn];
        KeptStreams& st = G.st;
        if (!G.live) {
            ++idle;
            continue;
        }
        idle = 0;
        __m512i key = G.key;
        const __m512i s = _mm512_srli_epi64(key, 40);
        __m512i shot = _mm512_load_si512(G.shot);
        unsigned next = _mm512_cmpneq_epi64_mask(s, shot) & G.live;
        const unsigned over = _mm512_cmpge_epi64_mask(s, chunks) & G.live;
        if (unsigned slow = next & (G.open | G.mixed | over)) {
            alignas(64) int64_t to[8];
            _mm512_store_si512(to, s);
            for (; slow; slow &= slow - 1) {
                const int l = std::countr_zero(slow);
                const unsigned bit = 1u << l;
                finish_kept<2>(g, p, st, l, G.acc[l], (G.mixed & bit) != 0, G.kept[l], rows[G.first_lane + l]);
                // Shots between two shots with a candidate have no fault, and stay.
                G.kept[l] += std::min(to[l], chunk) - G.shot[l] - 1;
                if (over & bit) {
                    blocks[G.c[l]].to = rows[G.first_lane + l].size();
                    blocks[G.c[l]].kept = G.kept[l];
                    start(G, l);
                    continue;
                }
                next &= ~bit;
                G.shot[l] = to[l];
                G.mixed &= ~bit;
                G.coins[l] = 0;
                std::memset(G.acc[l], 0, sizeof G.acc[l]);
            }
            if (over) {
                G.key = least(G);
                continue;
            }
            shot = _mm512_load_si512(G.shot);
        }
        // The shots of `next` are rejected, and no two of the faults of one share a chain.
        const __mmask8 past = static_cast<__mmask8>(next), live = static_cast<__mmask8>(G.live);
        __m512i i = _mm512_mask_add_epi64(_mm512_load_si512(st.i), past, _mm512_load_si512(st.i), _mm512_load_si512(G.coins));
        const __m512i kept = _mm512_load_si512(G.kept);
        _mm512_store_si512(G.kept, _mm512_mask_add_epi64(kept, past, kept, _mm512_sub_epi64(_mm512_sub_epi64(s, shot), one)));
        _mm512_store_si512(G.shot, _mm512_mask_mov_epi64(shot, live, s));
        unsigned dry = _mm512_cmpgt_epi64_mask(_mm512_add_epi64(_mm512_add_epi64(i, one), one), _mm512_load_si512(st.n)) & G.live;
        if (dry) [[unlikely]] {
            _mm512_store_si512(st.i, i);
            for (; dry; dry &= dry - 1) {
                const int l = std::countr_zero(dry);
                if (st.i[l] + 2 > st.n[l]) st.refill(g, l);
            }
            i = _mm512_load_si512(st.i);
        }
        const __m512i b = _mm512_and_si512(_mm512_srli_epi64(key, 32), _mm512_set1_epi64(kKeptBins - 1));
        const __m512i pos = _mm512_and_si512(key, low32);
        const __m512i none = _mm512_setzero_si512();
        const __m512i k = _mm512_sub_epi64(_mm512_add_epi64(pick(b, T.first), pos), _mm512_mul_epu32(s, pick(b, T.n_b)));
        const __m512i info = _mm512_mask_i64gather_epi64(none, live, k, p.info.data(), 8);
        const __m512i at0 = _mm512_add_epi64(i, lane_base);
        const __m512i r0 = _mm512_mask_i64gather_epi64(none, live, at0, st.buf, 8);
        const __m512i cls = _mm512_and_si512(_mm512_srli_epi64(info, 8), _mm512_set1_epi64(3));
        const __m512i thr = _mm512_mask_i64gather_epi64(none, live, _mm512_add_epi64(_mm512_slli_epi64(b, 2), cls), T.thr, 8);
        const __mmask8 coin = _mm512_mask_test_epi64_mask(live, info, _mm512_set1_epi64(1 << 16));
        const __mmask8 fires = _mm512_cmplt_epu64_mask(_mm512_srli_epi64(r0, 11), thr);
        const __m512i r = _mm512_mask_i64gather_epi64(r0, coin, _mm512_add_epi64(at0, one), st.buf, 8);
        i = _mm512_add_epi64(i, one);
        _mm512_store_si512(st.i, _mm512_mask_mov_epi64(_mm512_load_si512(st.i), live, _mm512_mask_add_epi64(i, coin, i, one)));
        const __m512i entry = _mm512_add_epi64(_mm512_srli_epi64(info, 32),
                                               _mm512_maskz_and_epi64(fires, _mm512_and_si512(r, info), _mm512_set1_epi64(63)));
        alignas(64) uint64_t entries[8];
        _mm512_store_si512(entries, _mm512_slli_epi64(entry, 3));
        unsigned open = 0, mixed = 0;
        SDIM_WALK_UNROLL(8)
        for (int l = 0; l < 8; ++l) {
            const __mmask8 keep = static_cast<__mmask8>(-static_cast<int>(~(next >> l) & 1));
            const __m512i a = _mm512_maskz_load_epi64(keep, G.acc[l]);
            const __m512i e = _mm512_load_si512(p.words + entries[l]);
            mixed |= static_cast<unsigned>(_mm512_test_epi64_mask(a, e) >> 7) << l;
            const __m512i sum = _mm512_mask_xor_epi64(_mm512_or_si512(a, e), 15, a, e);
            open |= static_cast<unsigned>(_mm512_test_epi64_mask(sum, fixed) == 0) << l;
            _mm512_store_si512(G.acc[l], sum);
            G.coins[l] = std::popcount(G.acc[l][6]);
        }
        G.open = open & G.live;
        G.mixed = ((G.mixed & ~next) | mixed) & G.live;
        // The next candidate of the bin.
        const __m512d ln = ln_avx512(g, r);
        const __m512i left = _mm512_sub_epi64(pick(b, T.last), pos);
        const __m512d x = _mm512_mul_pd(ln, pickd(b, T.inv));
        const __m512d delta = _mm512_mul_pd(_mm512_add_pd(x, pickd(b, T.abs_inv)), margin);
        const __m512d f = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        const __mmask8 sure = _mm512_cmp_pd_mask(_mm512_sub_pd(x, f), delta, _CMP_GT_OQ) &
                              _mm512_cmp_pd_mask(_mm512_sub_pd(_mm512_add_pd(f, oned), x), delta, _CMP_GT_OQ);
        __m512i skip = _mm512_cvttpd_epi64(_mm512_min_pd(f, most));
        if (unsigned rest = ~static_cast<unsigned>(sure) & G.live) [[unlikely]] {
            alignas(64) int64_t skips[8], lefts[8];
            alignas(64) uint64_t rs[8], bs[8];
            alignas(64) double lns[8];
            _mm512_store_si512(skips, skip);
            _mm512_store_si512(lefts, left);
            _mm512_store_si512(rs, r);
            _mm512_store_si512(bs, b);
            _mm512_store_pd(lns, ln);
            for (; rest; rest &= rest - 1) {
                const int l = std::countr_zero(rest);
                const LaneBin& B = p.bins[bs[l]];
                const double y = skip_from_ln(g, lns[l], rs[l], B.lk, B.inv, lefts[l]);
                skips[l] = y >= static_cast<double>(lefts[l]) ? lefts[l] : static_cast<int64_t>(y);
            }
            skip = _mm512_load_si512(skips);
        }
        const __m512i np = _mm512_add_epi64(_mm512_add_epi64(pos, one), _mm512_min_epi64(skip, left));
        const __m512i to = _mm512_srlv_epi64(_mm512_mullo_epi64(np, pick(b, T.magic)), pick(b, T.shift));
        const __m512i nk = _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi64(to, 40), _mm512_slli_epi64(b, 32)), np);
        key = _mm512_set1_epi64(-1);
        SDIM_WALK_UNROLL(8)
        for (int a = 0; a < n_bins; ++a) {
            const __m512i old = _mm512_load_si512(G.K[a]);
            const __m512i now = _mm512_mask_mov_epi64(old, _mm512_mask_cmpeq_epi64_mask(live, b, _mm512_set1_epi64(a)), nk);
            _mm512_store_si512(G.K[a], now);
            key = _mm512_min_epu64(key, now);
        }
        G.key = key;
    }
}
#endif

template <int Words>
SDIM_WALK_ALIGN void walk_kept_scalar(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states,
                                      int64_t n_blocks, std::vector<KeptRow>* rows, KeptBlock* blocks) {
    walk_kept_body<kLevelScalar, Words>(g, p, chunk, states, n_blocks, rows, blocks);
}

#if SDIM_WALK_X86
template <int Words>
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt,sse4.1") SDIM_WALK_ALIGN
void walk_kept_avx512(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states,
                      int64_t n_blocks, std::vector<KeptRow>* rows, KeptBlock* blocks) {
    walk_kept_body<kLevelAvx512, Words>(g, p, chunk, states, n_blocks, rows, blocks);
}

template <int Words>
SDIM_WALK_TARGET("avx2") SDIM_WALK_ALIGN
void walk_kept_avx2(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                    std::vector<KeptRow>* rows, KeptBlock* blocks) {
    walk_kept_body<kLevelAvx2, Words>(g, p, chunk, states, n_blocks, rows, blocks);
}
#endif

template <int Words>
void walk_kept(const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks, std::vector<KeptRow>* rows,
               KeptBlock* blocks, int level) {
#if SDIM_WALK_X86
    if (level == kLevelAvx512) {
        if constexpr (Words == 2) return walk_kept_lanes(g_tables, p, chunk, states, n_blocks, rows, blocks);
        else return walk_kept_avx512<Words>(g_tables, p, chunk, states, n_blocks, rows, blocks);
    }
    if (level == kLevelAvx2) return walk_kept_avx2<Words>(g_tables, p, chunk, states, n_blocks, rows, blocks);
#endif
    walk_kept_scalar<Words>(g_tables, p, chunk, states, n_blocks, rows, blocks);
}
