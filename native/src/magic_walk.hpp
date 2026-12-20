// The bounded q=2 chain walk of sdim.dem._rotate_qubit.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace sdim_magic {
namespace nb = nanobind;

struct Axis {
    int chain_end, run_end, span_end;
    uint64_t img, gauge;
    int phase;
};

struct Axes {
    int size;
    Axis at[256];
    unsigned prefix[257];

    // Snapshot the chain before releasing the GIL. A piece intersects a run in at
    // most one term, so no disjoint gauge span of <=64 positions can need >64 bits.
    bool read(nb::tuple axes, int width) {
        int real, cols;
        if (axes.size() != 18 || !nb::try_cast(axes[0], real, false) || real != width ||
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
            uint64_t img = 0, gauge = 0;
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
                        img ^= uint64_t{1} << k;
                    } else {
                        if (j > ptr(r) && idx(j - 1) >= k) return false;  // coin order
                        gauge |= uint64_t{1} << k;
                        last[k] = stop;
                    }
                }
            }
            if (a[9](r) != (img != 0)) return false;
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
            if (end - start > 64) return false;
            for (int i = start; i < end; ++i) at[i].span_end = end;
        }
        return true;
    }
};

// For the odd terms' gauge matrix K, the radical of ker(K^T) is
// im(K) intersect ker(K^T). Eliminate columns of K^T K carrying the
// columns of K; zero remainders give exactly this intersection. As in
// _odd_word_mask, use the lowest pivots of its *reduced* basis.
inline uint64_t correction(const Axis* const* terms, int n) {
    if (n < 2) return 0;
    if (n == 2)
        return terms[0]->gauge && terms[0]->gauge == terms[1]->gauge ? terms[0]->img : 0;
    uint64_t columns[64]{}, gram[64]{}, used = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t row = terms[i]->gauge;
        used |= row;
        for (uint64_t v = row; v; v &= v - 1) {
            const int k = std::countr_zero(v);
            columns[k] |= uint64_t{1} << i;
            gram[k] ^= row;
        }
    }
    int pivot[64];
    uint64_t pivots = 0, basis = 0, reduced[64];
    while (used) {
        const int k = std::countr_zero(used);
        used &= used - 1;
        uint64_t g = gram[k], col = columns[k];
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
        while (col & basis) col ^= reduced[std::countr_zero(col & basis)];
        if (!col) continue;
        const int p = std::countr_zero(col);
        for (uint64_t v = basis; v; v &= v - 1) {
            uint64_t& b = reduced[std::countr_zero(v)];
            if ((b >> p) & 1) b ^= col;
        }
        reduced[p] = col;
        basis |= uint64_t{1} << p;
    }
    uint64_t image = 0;
    for (; basis; basis &= basis - 1) {
        const int p = std::countr_zero(basis);
        if (std::popcount(reduced[p]) & 2) image ^= terms[p]->img;
    }
    return image;
}

struct Shot {
    uint64_t touched[4]{}, value[4]{}, image = 0;

    void fire(const uint32_t* list, uint32_t mask, int width) {
        for (uint32_t j = 1; j <= list[0]; ++j)
            if ((mask >> (list[j] & 31)) & 1) add(list[j] >> 5, width);
    }

    void add(int t, int width) {
        if (t < width) {
            image ^= uint64_t{1} << t;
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
        uint64_t seen = 0, coins = 0;
        const Axis* odd[64];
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
                for (uint64_t v = a.gauge & ~seen; v; v &= v - 1)
                    coins |= (draw() >> 63) << std::countr_zero(v);
                seen |= a.gauge;
                if (((eta >> 1) ^ a.phase ^ std::popcount(coins & a.gauge)) & 1) image ^= a.img;
            }
        }
        image ^= correction(odd, count);
    }
};

// For fixed touches the image is affine in the ordered gauge coins. Obtain
// the constant and columns with zero and unit inputs, never the live stream.
struct Response {
    int first, end, draws;
    uint64_t base, flip[4];

    bool prepare(const Axes& axes, const Shot& effect) {
        first = end = axes.size;
        for (int w = 0; w < 4; ++w) {
            const uint64_t touched = effect.touched[w];
            if (!touched) continue;
            first = std::min(first, w * 64 + std::countr_zero(touched));
            const int last = w * 64 + 63 - std::countl_zero(touched);
            end = axes.at[axes.at[last].chain_end - 1].span_end;
        }
        Shot zero = effect;
        draws = 0;
        zero.rotate(axes, [&]() { ++draws; return uint64_t{0}; });
        if (draws > 4) return false;
        base = zero.image;
        for (int i = 0; i < draws; ++i) {
            Shot unit = effect;
            int j = 0;
            unit.rotate(axes, [&]() { return uint64_t(j++ == i) << 63; });
            flip[i] = unit.image ^ base;
        }
        return true;
    }
};
}  // namespace sdim_magic
