// The bounded q=2 chain walk of sdim.dem._rotate_qubit.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <type_traits>

namespace sdim_magic {
namespace nb = nanobind;

struct Image {
    uint64_t word[2]{};

    void toggle(int t) { word[t >> 6] ^= uint64_t{1} << (t & 63); }
    explicit operator bool() const { return word[0] || word[1]; }
    Image& operator^=(Image other) {
        word[0] ^= other.word[0];
        word[1] ^= other.word[1];
        return *this;
    }
};

struct Axis {
    int chain_end, run_end, span_end;
    Image img;
    uint64_t gauge;
    int phase;
};

struct Axes {
    int size;
    Axis at[256];
    unsigned prefix[257];

    // Snapshot the chain before releasing the GIL.
    bool read(nb::tuple axes, int width) {
        int real, cols;
        if (width < 0 || width > 128 || axes.size() != 18 || !nb::try_cast(axes[0], real, false) || real != width ||
            !nb::try_cast(axes[17], cols, false) || cols < 0 || cols > 64)
            return false;
        using Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
        Vector a[17];
        for (int i = 3; i <= 16; ++i)
            if (!nb::try_cast(axes[i], a[i], false) ||
                reinterpret_cast<uintptr_t>(a[i].data()) % alignof(int64_t))
                return false;
        const size_t n = a[3].shape(0), runs = a[5].shape(0);
        if (!n || n > 256 || !runs || runs > n || a[4].shape(0) != n || a[7].shape(0) != n + 1 ||
            a[6].shape(0) != runs || a[9].shape(0) != runs || a[10].shape(0) != runs)
            return false;
        size = static_cast<int>(n);
        for (int i = 0; i <= size; ++i) prefix[i] = static_cast<unsigned>(a[7](i));
        int last[64]{};
        int pos = 0, end = 0;
        size_t net = 0;
        for (size_t r = 0; r < runs; ++r) {
            if (pos == size || a[5](r) != pos || a[6](r) <= pos || a[6](r) > size) return false;
            if (pos == end) {
                if (a[3](pos) <= pos || a[3](pos) > size) return false;
                end = static_cast<int>(a[3](pos));
            }
            if (a[6](r) > end) return false;
            const int stop = static_cast<int>(a[6](r));
            Image img;
            uint64_t gauge = 0;
            for (int base : {11, 14}) {
                const auto& ptr = a[base];
                const auto& idx = a[base + 1];
                const auto& val = a[base + 2];
                if (ptr.shape(0) != runs + 1 || ptr(0) || ptr(r) < 0 || ptr(r) > ptr(r + 1) ||
                    ptr(runs) < 0 || static_cast<size_t>(ptr(runs)) != idx.shape(0) ||
                    idx.shape(0) != val.shape(0) || ptr(r + 1) > ptr(runs))
                    return false;
                for (int64_t j = ptr(r); j < ptr(r + 1); ++j) {
                    const int64_t k = idx(j);
                    if (k < 0 || k >= (base == 11 ? width : cols) || val(j) != 1) return false;
                    if (base == 11) {
                        img.toggle(static_cast<int>(k));
                    } else {
                        if (j > ptr(r) && idx(j - 1) >= k) return false;  // coin order
                        gauge |= uint64_t{1} << k;
                        last[k] = stop;
                    }
                }
            }
            if (a[9](r) != static_cast<bool>(img)) return false;
            if (img && ((prefix[stop] - prefix[pos]) & 3)) {
                if (net == a[8].shape(0) || a[8](net++) != static_cast<int64_t>(r)) return false;
            }
            for (; pos < stop; ++pos) {
                if (a[3](pos) != end || a[4](pos) != static_cast<int64_t>(r)) return false;
                at[pos] = {end, stop, 0, img, gauge, static_cast<int>(a[10](r) & 1)};
            }
        }
        if (pos != size || net != a[8].shape(0)) return false;
        for (int start = 0; start < size; start = end) {
            end = start + 1;
            for (int i = start; i < end; ++i) {
                for (uint64_t v = at[i].gauge; v; v &= v - 1)
                    end = std::max(end, last[std::countr_zero(v)]);
            }
            for (int i = start; i < end; ++i) at[i].span_end = end;
        }
        return true;
    }
};

template <size_t N>
int first_set(std::bitset<N> bits) {
    if constexpr (N == 64) return std::countr_zero(bits.to_ullong());
    int p = 0;
    while (!bits[p]) ++p;
    return p;
}

// For the odd terms' gauge matrix K, the radical of ker(K^T) is
// im(K) intersect ker(K^T). Eliminate columns of K^T K carrying the
// columns of K; zero remainders give exactly this intersection. As in
// _odd_word_mask, use the lowest pivots of its *reduced* basis.
template <size_t N>
Image correction_of(const Axis* const* terms, int n) {
    std::bitset<N> columns[64];
    uint64_t gram[64]{}, used = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t row = terms[i]->gauge;
        used |= row;
        for (uint64_t v = row; v; v &= v - 1) {
            const int k = std::countr_zero(v);
            columns[k][i] = true;
            gram[k] ^= row;
        }
    }
    int pivot[64];
    uint64_t pivots = 0;
    std::bitset<N> basis, reduced[N];
    while (used) {
        const int k = std::countr_zero(used);
        used &= used - 1;
        uint64_t g = gram[k];
        auto col = columns[k];
        while (g && (g & -g & pivots)) {
            const int p = pivot[std::countr_zero(g)];
            g ^= gram[p];
            col ^= columns[p];
        }
        if (g) {
            const int p = std::countr_zero(g);
            pivots |= uint64_t{1} << p;
            pivot[p] = k;
            gram[k] = g;
            columns[k] = col;
            continue;
        }
        while ((col & basis).any()) col ^= reduced[first_set(col & basis)];
        if (col.none()) continue;
        const int p = first_set(col);
        for (auto v = basis; v.any();) {
            const int i = first_set(v);
            if (reduced[i][p]) reduced[i] ^= col;
            v[i] = false;
        }
        reduced[p] = col;
        basis[p] = true;
    }
    Image image;
    while (basis.any()) {
        const int p = first_set(basis);
        if (reduced[p].count() & 2) image ^= terms[p]->img;
        basis[p] = false;
    }
    return image;
}

// The same for at most 64 terms, from the other side: eliminate the rows of K for a basis of ker(K^T), which has few
// vectors for most shots, then its radical, and reduce that.
inline Image correction_of_few(const Axis* const* terms, int n) {
    uint64_t row[64], made[64], null[64];
    uint8_t of[64];
    uint64_t pivots = 0;
    int size = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t v = terms[i]->gauge, c = uint64_t{1} << i;
        while (v) {
            const int p = std::countr_zero(v);
            if (!((pivots >> p) & 1)) {
                pivots |= uint64_t{1} << p;
                of[p] = static_cast<uint8_t>(i);
                row[i] = v;
                made[i] = c;
                break;
            }
            v ^= row[of[p]];
            c ^= made[of[p]];
        }
        if (!v) null[size++] = c;
    }
    Image image;
    if (size < 2) {
        // One vector is its own radical when its weight is even.
        if (size && (std::popcount(null[0]) & 3) == 2) image = terms[std::countr_zero(null[0])]->img;
        return image;
    }
    // The vectors of the basis whose products with all others are 0, by elimination of the products.
    uint64_t radical[64];
    int count = 0;
    pivots = 0;
    for (int i = 0; i < size; ++i) {
        uint64_t v = 0, c = null[i];
        for (int j = 0; j < size; ++j) v |= uint64_t(std::popcount(null[i] & null[j]) & 1) << j;
        while (v) {
            const int p = std::countr_zero(v);
            if (!((pivots >> p) & 1)) {
                pivots |= uint64_t{1} << p;
                of[p] = static_cast<uint8_t>(i);
                row[i] = v;
                made[i] = c;
                break;
            }
            v ^= row[of[p]];
            c ^= made[of[p]];
        }
        if (v) continue;
        for (int j = 0; j < count; ++j)
            if (c & radical[j] & -radical[j]) c ^= radical[j];
        for (int j = 0; j < count; ++j)
            if (radical[j] & c & -c) radical[j] ^= c;
        radical[count++] = c;
    }
    for (int j = 0; j < count; ++j)
        if (std::popcount(radical[j]) & 2) image ^= terms[std::countr_zero(radical[j])]->img;
    return image;
}

// Changes the terms. The answer needs only those that are not 0 in every vector of the radical: a term with a gauge
// column of its own is 0 in ker(K^T), and one without a gauge column in im(K). They are left out, again and again.
// The reduced basis of the radical has a 0 there, so its other entries stay as they are.
inline Image correction(const Axis** terms, int n) {
    while (n > 2) {
        uint64_t seen = 0, shared = 0;
        for (int i = 0; i < n; ++i) {
            shared |= seen & terms[i]->gauge;
            seen |= terms[i]->gauge;
        }
        const uint64_t own = seen & ~shared;
        int left = 0;
        for (int i = 0; i < n; ++i) {
            terms[left] = terms[i];
            left += terms[i]->gauge && !(terms[i]->gauge & own);
        }
        if (left == n) break;
        n = left;
    }
    if (n < 2) return {};
    if (n == 2)
        return terms[0]->gauge && terms[0]->gauge == terms[1]->gauge ? terms[0]->img : Image{};
    // Only the actual odd terms, not the full gauge span, need a bit each.
    return n <= 64 ? correction_of_few(terms, n) : correction_of<256>(terms, n);
}

struct Shot {
    uint64_t touched[4]{}, value[4]{};
    Image image;

    void fire(const uint32_t* list, uint32_t mask, int width) {
        for (uint32_t j = 1; j <= list[0]; ++j)
            if ((mask >> (list[j] & 31)) & 1) add(list[j] >> 5, width);
    }

    void add(int t, int width) {
        if (t < width) {
            image.toggle(t);
        } else {
            t -= width;
            const uint64_t bit = uint64_t{1} << (t & 63);
            // Even a cancelled position separates consecutive pieces.
            touched[t >> 6] |= bit;
            value[t >> 6] ^= bit;
        }
    }

    template <typename Draw>
    void rotate(const Axes& axes, Draw draw) {
        rotate(axes, [&](int) { return draw(); }, [](const Axis&) {});
    }

    // draw(c): the coin of gauge column c, in the top bit. term(a): called for every term that the coins of its
    // gauge columns turn, after those are drawn.
    template <typename Draw, typename Term>
    void rotate(const Axes& axes, Draw draw, Term term) {
        uint64_t seen = 0, coins = 0;
        // Each term covers at least one distinct position of the validated chain.
        const Axis* odd[256];
        int count = 0, span = 0, end = 0;
        bool active = false;
        int word = 0;
        while (true) {
            while (word < 4 && !touched[word]) ++word;
            if (word == 4) break;
            int pos = 64 * word + std::countr_zero(touched[word]);
            touched[word] &= touched[word] - 1;
            if (pos >= end) {
                end = axes.at[pos].chain_end;
                active = false;
            }
            active ^= (value[word] >> (pos & 63)) & 1;
            if (!active) continue;
            while (word < 4 && !touched[word]) ++word;
            const int stop = word == 4 ? end : std::min(end, 64 * word + std::countr_zero(touched[word]));
            while (pos < stop) {
                const Axis& a = axes.at[pos];
                const int next = std::min(stop, a.run_end);
                const unsigned eta = (axes.prefix[pos] - axes.prefix[next]) & 3;
                pos = next;
                if (!eta || !a.img) continue;
                if (eta == 2) {
                    image ^= a.img;
                    continue;
                }
                if (a.span_end != span) {
                    image ^= correction(odd, count);
                    count = 0;
                    span = a.span_end;
                }
                odd[count++] = &a;
                for (uint64_t v = a.gauge & ~seen; v; v &= v - 1) {
                    const int c = std::countr_zero(v);
                    coins |= (draw(c) >> 63) << c;
                }
                seen |= a.gauge;
                term(a);
                if (((eta >> 1) ^ a.phase ^ std::popcount(coins & a.gauge)) & 1) image ^= a.img;
            }
        }
        image ^= correction(odd, count);
    }
};

// For fixed touches the image is affine in the ordered gauge coins: a coin adds the image of every term with its
// gauge column. One rotation with all coins 0 gives the constant and the columns, never the live stream.
template <int MaxDraws, typename Output = uint64_t>
struct Affine {
    int first, end, draws;
    Output base, flip[MaxDraws]{};

    bool prepare(const Axes& axes, const Shot& effect) {
        const auto extract = [](Image image) {
            if constexpr (std::is_same_v<Output, uint64_t>) return image.word[0];
            else return image;
        };
        first = end = axes.size;
        for (int w = 0; w < 4; ++w) {
            const uint64_t touched = effect.touched[w];
            if (!touched) continue;
            first = std::min(first, w * 64 + std::countr_zero(touched));
            const int last = w * 64 + 63 - std::countl_zero(touched);
            end = axes.at[axes.at[last].chain_end - 1].span_end;
        }
        for (auto& f : flip) f = {};
        draws = 0;
        int place[64];
        Shot zero = effect;
        zero.rotate(
            axes,
            [&](int c) {
                place[c] = draws++;
                return uint64_t{0};
            },
            [&](const Axis& a) {
                for (uint64_t v = a.gauge; v; v &= v - 1) {
                    const int at = place[std::countr_zero(v)];
                    if (at < MaxDraws) flip[at] ^= extract(a.img);
                }
            });
        if (draws > MaxDraws) return false;
        base = extract(zero.image);
        return true;
    }
};
using Response = Affine<4>;
}  // namespace sdim_magic
