// The shots of sdim.magic.MagicSampler at q = 2, eight or sixteen blocks at a time: all of them (RowsOut), or those
// that a post-selected call keeps (KeptOut).
//
// Included by dem_walk.cpp, inside its unnamed namespace, after the lanes and magic_walk.hpp.
//
// The rows are those of magic_walk, since the stream of a block is read in the same order. A post-selected call
// saves the work of the rejected shots, not their draws. The detectors that no axis touches have the sum of the
// shot's faults as their value, whatever the gauge coins are. When one of them is masked and not zero the shot is
// rejected, and all that is left of it is the number of coins it would have drawn, which the stream skips. A shot
// that no such detector rejects is rotated in full and then tested on the whole mask.
#pragma once

// dem_walk.cpp has these already, so they add nothing inside the namespace.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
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
// offsets[k] + mask, of KeptPlan::kStride<Words> words, in groups of eight. The first four words of a group add up
// over the faults of a shot, and the last four collect. The first group holds the image (2 words), the values and
// the touched positions of the first 128 chain positions (2 each), the gauge columns whose coins a shot with this
// fault alone draws, and its chains (chain c is bit c mod 64), in this order. With Words = 4 a second group holds
// the values (2), two zeros, and the touched positions (2) of the other chain positions. Entry 0 of a mechanism is empty.
struct EntryView {
    uint64_t value[4]{}, touched[4]{};
    template <int Words>
    static EntryView of(const uint64_t* e) {
        EntryView v;
        for (int w = 0; w < Words; ++w) {
            v.value[w] = e[4 * (w & ~1) + 2 * (w < 2) + (w & 1)];
            v.touched[w] = e[4 * (w & ~1) + 4 + (w & 1)];
        }
        return v;
    }
};

// The rotation of a set of touched positions and values: the image as a function of the coins, in their order.
struct Turn {
    uint64_t value[4]{}, touched[4]{};
    sdim_magic::Affine<16, sdim_magic::Image> map;

    bool free() const { return !(touched[0] | touched[1] | touched[2] | touched[3]); }

    bool is(const EntryView& v) const {
        uint64_t off = 0;
        for (int w = 0; w < 4; ++w) off |= (value[w] ^ v.value[w]) | (touched[w] ^ v.touched[w]);
        return !off;
    }

    // False when it takes more coins than the map holds.
    bool make(const sdim_magic::Axes& axes, const EntryView& v) {
        sdim_magic::Shot shot;
        std::copy(v.value, v.value + 4, shot.value);
        std::copy(v.touched, v.touched + 4, shot.touched);
        std::copy(v.value, v.value + 4, value);
        std::copy(v.touched, v.touched + 4, touched);
        return map.prepare(axes, shot);
    }

    static uint64_t hash(const EntryView& v) {
        uint64_t h = 0;
        for (int w = 0; w < 4; ++w)
            h = (std::rotl(h, 29) ^ v.value[w] ^ std::rotl(v.touched[w], 23)) * 0x9e3779b97f4a7c15ull;
        return h ^ h >> 32;
    }
};

// The rotations of shots with several faults that came up lately. One thread uses it at a time. What it holds
// changes the time of a shot, never its image or its draws.
class TurnCache {
    static constexpr size_t kPlaces = 4096, kSeen = 65536;
    struct Place {
        Turn turn;
        int credit = 0;  // the misses it outlives
        bool fits = false;
    };
    std::vector<Place> places;
    std::vector<uint32_t> seen;  // hashes of rotations that came up once
    int looks = 0, hits = 0;
    bool off = false;

public:
    // The rotation, or null when the shot has to work it out.
    const Turn* find(const sdim_magic::Axes& axes, const EntryView& v, uint64_t hash) {
        if (off) return nullptr;
        // Where fewer than a third of the shots find their rotation, the search costs more than it saves.
        if (++looks == 16384) {
            off = hits < looks / 3;
            looks = hits = 0;
        }
        if (places.empty()) {
            places.resize(kPlaces);
            seen.resize(kSeen);
        }
        Place& at = places[hash % kPlaces];
        if (at.turn.is(v)) {
            ++hits;
            at.credit = std::min(at.credit + 1, 3);
            return at.fits ? &at.turn : nullptr;
        }
        if (at.credit) {
            --at.credit;
            return nullptr;
        }
        // A map costs a few rotations, so only the second time is worth it.
        uint32_t& last = seen[hash % kSeen];
        const uint32_t tag = static_cast<uint32_t>(hash >> 32) | 1;
        if (last != tag) {
            last = tag;
            return nullptr;
        }
        at.fits = at.turn.make(axes, v);
        at.credit = 1;
        return at.fits ? &at.turn : nullptr;
    }
};

struct KeptPlan {
    template <int Words>
    static constexpr int kStride = 4 * Words;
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
    std::vector<Turn> turns;  // those of single faults, by turn_slot. A free place touches nothing

    // The place of these positions, or the free one where they belong.
    const Turn& turn(const EntryView& v, uint64_t hash) const {
        for (size_t at = hash;; ++at) {
            const Turn& t = turns[at & (turns.size() - 1)];
            if (t.free() || t.is(v)) return t;
        }
    }

    sdim_magic::Image masked;  // the detectors that must be 0
    sdim_magic::Image fixed;   // those of them that no axis touches

    // The caches that no walk uses now.
    mutable std::mutex lock;
    mutable std::vector<std::unique_ptr<TurnCache>> caches;
};

// Takes a cache of the plan for a walk, and gives it back.
struct TurnLease {
    const KeptPlan& p;
    std::unique_ptr<TurnCache> cache;

    explicit TurnLease(const KeptPlan& plan) : p(plan) {
        const std::lock_guard<std::mutex> guard(p.lock);
        if (p.caches.empty()) {
            p.caches.reserve(p.caches.capacity() + 1);
            cache = std::make_unique<TurnCache>();
        } else {
            cache = std::move(p.caches.back());
            p.caches.pop_back();
        }
    }
    TurnLease(const TurnLease&) = delete;
    TurnLease& operator=(const TurnLease&) = delete;
    ~TurnLease() {
        const std::lock_guard<std::mutex> guard(p.lock);
        p.caches.push_back(std::move(cache));
    }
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

// The image of a shot of lane l with the sums `acc` (the words of an entry). Takes its coins from the stream.
template <int Words>
inline sdim_magic::Image shot_image(const GeoTables& g, const KeptPlan& p, TurnCache& cache, KeptStreams& st, int l,
                                    const uint64_t* acc) {
    sdim_magic::Image image{{acc[0], acc[1]}};
    if (!acc[7]) return image;
    const EntryView v = EntryView::of<Words>(acc);
    const uint64_t hash = Turn::hash(v);
    const Turn* t = &p.turn(v, hash);
    if (t->free()) t = cache.find(p.axes, v, hash);
    if (t) {
        image ^= t->map.base;
        for (int j = 0; j < t->map.draws; ++j) {
            const uint64_t coin = uint64_t{0} - (st.draw(g, l) >> 63);
            image.word[0] ^= coin & t->map.flip[j].word[0];
            image.word[1] ^= coin & t->map.flip[j].word[1];
        }
        return image;
    }
    sdim_magic::Shot shot;
    shot.image = image;
    std::copy(v.value, v.value + 4, shot.value);
    std::copy(v.touched, v.touched + 4, shot.touched);
    shot.rotate(p.axes, [&]() { return st.draw(g, l); });
    return shot.image;
}

// What a walk does with the end of a shot. KeptOut lists the rows of the kept shots that are not zero.
struct KeptOut {
    static constexpr bool kAll = false;
    std::vector<KeptRow>* rows;
    KeptBlock* blocks;
    TurnCache* cache;

    void start(int64_t c, int lane) const { blocks[c] = {lane, rows[lane].size(), 0, 0}; }

    void stop(int64_t c, int lane, int64_t kept) const {
        blocks[c].to = rows[lane].size();
        blocks[c].kept = kept;
    }

    // `mixed`: two faults of the shot share a chain, so its coins are not the union of the coins of each.
    // `kept` counts the kept shots of the block.
    template <int Level, int Words>
    void end(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int lane, int64_t, int64_t, const uint64_t* acc,
             bool mixed, int64_t& kept) const {
        if ((acc[0] & p.fixed.word[0]) | (acc[1] & p.fixed.word[1])) {
            uint64_t seen = acc[6];
            if (mixed) {
                if constexpr (Words == 2) {
                    seen = p.coins.columns(acc + 2, acc + 4);
                } else {
                    const EntryView v = EntryView::of<Words>(acc);
                    seen = coin_columns(p.axes, v.value, v.touched, Words);
                }
            }
            st.i[l] += std::popcount(seen);
            return;
        }
        const auto image = shot_image<Words>(g, p, *cache, st, l, acc);
        if ((image.word[0] & p.masked.word[0]) | (image.word[1] & p.masked.word[1])) return;
        if (image) rows[lane].push_back({kept, image});
        ++kept;
    }
};

// RowsOut writes every shot into arrays: rows of one integer per target, or bit-packed ones (item = 0).
struct RowsOut {
    static constexpr bool kAll = true;
    uint8_t *det, *obs;
    int nd, width, item;
    int64_t ds, os;  // the bytes of a row
    TurnCache* cache;

    // The arrays may hold anything. A block clears its rows when it starts, so they are in the cache when it writes.
    void start(int64_t c, int) const {
        std::memset(det + c * kKeptChunk * ds, 0, static_cast<size_t>(kKeptChunk * ds));
        std::memset(obs + c * kKeptChunk * os, 0, static_cast<size_t>(kKeptChunk * os));
    }
    void stop(int64_t, int, int64_t) const {}

#if SDIM_WALK_X86
    // One byte per target.
    SDIM_WALK_TARGET("avx512f,avx512bw") void put_bytes(int64_t row, const sdim_magic::Image& image) const {
        const __m512i ones = _mm512_set1_epi8(1);
        uint64_t low = image.word[0], high = image.word[1];
        const uint64_t below = nd >= 64 ? ~uint64_t{0} : (uint64_t{1} << nd) - 1;
        if (low & below) _mm512_mask_storeu_epi8(det + row * ds, low & below, ones);
        if (high) [[unlikely]] {
            const uint64_t rest = nd >= 128 ? ~uint64_t{0} : nd <= 64 ? 0 : (uint64_t{1} << (nd - 64)) - 1;
            if (high & rest) _mm512_mask_storeu_epi8(det + row * ds + 64, high & rest, ones);
        }
        // The observables, moved down to bit 0.
        if (nd >= 64) {
            low = nd >= 128 ? 0 : high >> (nd - 64);
            high = 0;
        } else if (nd) {
            low = low >> nd | high << (64 - nd);
            high >>= nd;
        }
        if (low) _mm512_mask_storeu_epi8(obs + row * os, low, ones);
        if (high) [[unlikely]] _mm512_mask_storeu_epi8(obs + row * os + 64, high, ones);
    }
#endif

    void put(int64_t row, const sdim_magic::Image& image) const {
        for (int w = 0; w < 2; ++w) {
            for (uint64_t v = image.word[w]; v; v &= v - 1) {
                const int t = 64 * w + std::countr_zero(v);
                uint8_t* to = t < nd ? det + row * ds : obs + row * os;
                const int at = t < nd ? t : t - nd;
                // The low byte of an integer comes first (the plan requires it).
                if (item) to[at * item] = 1;
                else to[at / 8] |= static_cast<uint8_t>(1 << (at % 8));
            }
        }
    }

    template <int Level, int Words>
    void end(const GeoTables& g, const KeptPlan& p, KeptStreams& st, int l, int, int64_t c, int64_t shot, const uint64_t* acc,
             bool, int64_t&) const {
        const auto image = shot_image<Words>(g, p, *cache, st, l, acc);
        const int64_t row = c * kKeptChunk + shot;
#if SDIM_WALK_X86
        if constexpr (Level == kLevelAvx512) {
            if (item == 1) return put_bytes(row, image);
        }
#endif
        put(row, image);
    }
};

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

template <int Level, int Words, typename Out>
[[gnu::always_inline]] inline void walk_kept_body(const GeoTables& g, const KeptPlan& p, int64_t chunk,
                                                  const uint64_t* states, int64_t n_blocks, const Out& out) {
    constexpr int kStride = KeptPlan::kStride<Words>;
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
        out.start(L.c, l);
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
            const bool open = Out::kAll || !((L.acc[0] & fixed0) | (L.acc[1] & fixed1));
            // Shots between two shots with a candidate have no fault, and stay.
            int64_t clean = s - L.shot - 1;
            uint64_t past = -static_cast<uint64_t>(next);
            if (next & (open | (L.mixed != 0) | (s >= chunk))) [[unlikely]] {
                out.template end<Level, Words>(g, p, st, l, l, L.c, L.shot, L.acc, L.mixed != 0, L.kept);
                clear(L);
                L.kept += std::min(s, chunk) - L.shot - 1;
                L.shot = s;
                if (s >= chunk) [[unlikely]] {
                    out.stop(L.c, l, L.kept);
                    --live;
                    start(l);
                    continue;
                }
                past = 0;
            }
            // A shot that ended here is rejected, and no two of its faults share a chain.
            int64_t i = st.i[l] + static_cast<int64_t>(std::popcount(L.acc[6] & past));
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
            L.mixed = (L.mixed & ~past) | (L.acc[7] & ~past & e[7]);
            for (int a = 0; a < kStride; a += 8) {
                for (int w = a; w < a + 4; ++w) L.acc[w] = (L.acc[w] & ~past) ^ e[w];
                for (int w = a + 4; w < a + 8; ++w) L.acc[w] = (L.acc[w] & ~past) | e[w];
            }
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
// walk_kept_body with the eight lanes in one register. Each step takes the next candidate of every
// lane. The end of a shot that is not rejected on `fixed` alone, or whose faults share a chain, is left to
// Out::end.
template <int Words, typename Out>
SDIM_WALK_TARGET("avx512f,avx512dq,avx512cd,avx512bw,avx2,bmi,bmi2,lzcnt,popcnt,sse4.1") SDIM_WALK_ALIGN
void walk_kept_lanes(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                     const Out& out) {
    constexpr int kStride = KeptPlan::kStride<Words>;
    struct Group {
        alignas(64) uint64_t K[kKeptBins][8];
        alignas(64) uint64_t acc[8][kStride];
        alignas(64) int64_t shot[8], kept[8];
        alignas(64) int64_t coins[8];  // of the shot, unless its faults share a chain
        __m512i key;
        int64_t c[8];
        int first_lane;  // of the group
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
        out.start(G.c[l], G.first_lane + l);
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
                out.template end<kLevelAvx512, Words>(g, p, st, l, G.first_lane + l, G.c[l], G.shot[l], G.acc[l],
                                                      (G.mixed & bit) != 0, G.kept[l]);
                // Shots between two shots with a candidate have no fault, and stay.
                G.kept[l] += std::min(to[l], chunk) - G.shot[l] - 1;
                if (over & bit) {
                    out.stop(G.c[l], G.first_lane + l, G.kept[l]);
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
        _mm512_store_si512(entries, _mm512_slli_epi64(entry, Words == 2 ? 3 : 4));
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
            if constexpr (Words == 4) {
                const __m512i a2 = _mm512_maskz_load_epi64(keep, G.acc[l] + 8), e2 = _mm512_load_si512(p.words + entries[l] + 8);
                _mm512_store_si512(G.acc[l] + 8, _mm512_mask_xor_epi64(_mm512_or_si512(a2, e2), 15, a2, e2));
            }
            G.coins[l] = std::popcount(G.acc[l][6]);
        }
        G.open = (Out::kAll ? 255u : open) & G.live;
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

template <int Words, typename Out>
SDIM_WALK_ALIGN void walk_kept_scalar(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states,
                                      int64_t n_blocks, const Out& out) {
    walk_kept_body<kLevelScalar, Words>(g, p, chunk, states, n_blocks, out);
}

#if SDIM_WALK_X86
template <int Words, typename Out>
SDIM_WALK_TARGET("avx2") SDIM_WALK_ALIGN
void walk_kept_avx2(const GeoTables& g, const KeptPlan& p, int64_t chunk, const uint64_t* states, int64_t n_blocks,
                    const Out& out) {
    walk_kept_body<kLevelAvx2, Words>(g, p, chunk, states, n_blocks, out);
}
#endif

template <int Words, typename Out>
void walk_kept_words(const KeptPlan& p, const uint64_t* states, int64_t n_blocks, const Out& out, int level) {
#if SDIM_WALK_X86
    if (level == kLevelAvx512) return walk_kept_lanes<Words>(g_tables, p, kKeptChunk, states, n_blocks, out);
    if (level == kLevelAvx2) return walk_kept_avx2<Words>(g_tables, p, kKeptChunk, states, n_blocks, out);
#endif
    walk_kept_scalar<Words>(g_tables, p, kKeptChunk, states, n_blocks, out);
}

template <typename Out>
void walk_kept(const KeptPlan& p, const uint64_t* states, int64_t n_blocks, const Out& out, int level) {
    if (p.pos_words == 2) walk_kept_words<2>(p, states, n_blocks, out, level);
    else walk_kept_words<4>(p, states, n_blocks, out, level);
}
