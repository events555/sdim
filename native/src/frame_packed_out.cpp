// The outputs of the packed frame sampler, as sdim/frame_packed.py's PackedTargets.fill and write
// make them with its numba kernels _packed_targets, _spread, _spread_bytes and _pack_rows: the
// target words of the record words, then one value per entry (any integer dtype) or stim's
// bit-packed rows.  Integer work only.  Each call gives False, having written nothing, for
// inputs these kernels are not written for, and the caller then runs the numba kernels.
#include "compile.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using Words = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Ints = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

constexpr uint64_t kAll = ~uint64_t{0};

inline void add3(uint64_t& a0, uint64_t& a1, uint64_t b0, uint64_t b1) {
    const uint64_t na = ~(a0 | a1);
    const uint64_t nb_ = ~(b0 | b1);
    const uint64_t r0 = (a0 & nb_) | (b0 & na) | (a1 & b1);
    const uint64_t r1 = (a1 & nb_) | (b1 & na) | (a0 & b0);
    a0 = r0;
    a1 = r1;
}

void transpose64(uint64_t* block) {
    int j = 32;
    uint64_t m = 0x00000000FFFFFFFFull;
    while (j != 0) {
        for (int k = 0; k < 64; k += 2 * j) {
            for (int i = k; i < k + j; ++i) {
                const uint64_t t = ((block[i] >> j) ^ block[i + j]) & m;
                block[i] ^= t << j;
                block[i + j] ^= t;
            }
        }
        j >>= 1;
        m ^= m << j;
    }
}

// A writeable 2-d array of integers of 1, 2, 4 or 8 bytes, through the buffer protocol.
struct Out {
    Py_buffer view{};
    bool held = false;
    size_t rows = 0, cols = 0;
    Py_ssize_t row_stride = 0, col_stride = 0;
    int itemsize = 0;

    bool open(nb::handle array, bool bytes_only) {
        if (PyObject_GetBuffer(array.ptr(), &view, PyBUF_WRITABLE | PyBUF_RECORDS) != 0) {
            PyErr_Clear();
            return false;
        }
        held = true;
        if (view.ndim != 2 || view.format == nullptr || view.strides == nullptr) return false;
        const char* f = view.format;
        if (*f == '@' || *f == '=' || *f == '<') ++f;
        if (f[0] == '\0' || f[1] != '\0') return false;
        if (bytes_only ? *f != 'B' : std::strchr("bBhHiIlLqQ", *f) == nullptr) return false;
        itemsize = static_cast<int>(view.itemsize);
        if (itemsize != 1 && itemsize != 2 && itemsize != 4 && itemsize != 8) return false;
        rows = static_cast<size_t>(view.shape[0]);
        cols = static_cast<size_t>(view.shape[1]);
        row_stride = view.strides[0];
        col_stride = view.strides[1];
        return true;
    }

    ~Out() {
        if (held) PyBuffer_Release(&view);
    }

    char* at(size_t s, size_t c) const {
        return static_cast<char*>(view.buf) + static_cast<Py_ssize_t>(s) * row_stride +
               static_cast<Py_ssize_t>(c) * col_stride;
    }

    void put(size_t s, size_t c, uint64_t v) const {
        char* p = at(s, c);
        switch (itemsize) {
            case 1: { const uint8_t x = static_cast<uint8_t>(v); std::memcpy(p, &x, 1); break; }
            case 2: { const uint16_t x = static_cast<uint16_t>(v); std::memcpy(p, &x, 2); break; }
            case 4: { const uint32_t x = static_cast<uint32_t>(v); std::memcpy(p, &x, 4); break; }
            default: std::memcpy(p, &v, 8); break;
        }
    }
};

// _spread or _pack_rows of the words lo (and hi at q = 3) of ncols columns, `stride` words apart,
// plus flip: the first `shots` rows of out.
void write_words(const uint64_t* lo, const uint64_t* hi, size_t stride, size_t ncols, int64_t q, const int64_t* flip,
                 size_t shots, const Out& out, bool bit_packed) {
    uint64_t tile_lo[64], tile_hi[64];
    const size_t nwords = (shots + 63) >> 6;
    const size_t limit = bit_packed ? ncols : out.cols;
    for (size_t w = 0; w < nwords; ++w) {
        const size_t s0 = w * 64;
        const size_t ns = shots - s0 < 64 ? shots - s0 : 64;
        for (size_t c0 = 0; c0 < limit; c0 += 64) {
            const size_t nc = limit - c0 < 64 ? limit - c0 : 64;
            for (size_t i = 0; i < 64; ++i) tile_lo[i] = i < nc ? lo[(c0 + i) * stride + w] : 0;
            if (q == 2 || bit_packed) {
                for (size_t i = 0; i < nc; ++i)
                    if (flip[c0 + i]) tile_lo[i] = ~tile_lo[i];
                transpose64(tile_lo);
                if (bit_packed) {
                    const size_t b0 = c0 >> 3;
                    const size_t nb_ = out.cols - b0 < 8 ? out.cols - b0 : 8;
                    for (size_t s = 0; s < ns; ++s)
                        for (size_t k = 0; k < nb_; ++k)
                            *reinterpret_cast<uint8_t*>(out.at(s0 + s, b0 + k)) =
                                static_cast<uint8_t>((tile_lo[s] >> (8 * k)) & 0xFF);
                } else {
                    for (size_t s = 0; s < ns; ++s)
                        for (size_t i = 0; i < nc; ++i) out.put(s0 + s, c0 + i, (tile_lo[s] >> i) & 1);
                }
            } else {
                for (size_t i = 0; i < 64; ++i) tile_hi[i] = i < nc ? hi[(c0 + i) * stride + w] : 0;
                for (size_t i = 0; i < nc; ++i) {
                    const int64_t f = flip[c0 + i];
                    if (f) add3(tile_lo[i], tile_hi[i], f == 1 ? kAll : 0, f == 2 ? kAll : 0);
                }
                transpose64(tile_lo);
                transpose64(tile_hi);
                for (size_t s = 0; s < ns; ++s)
                    for (size_t i = 0; i < nc; ++i)
                        out.put(s0 + s, c0 + i, ((tile_lo[s] >> i) & 1) + (((tile_hi[s] >> i) & 1) << 1));
            }
        }
    }
}

bool shapes_fit(const Words& lo, const Words& hi, int64_t q, size_t count, size_t ncols, const Out& out,
                bool bit_packed, size_t flip_size) {
    if (q != 2 && q != 3) return false;
    if (bit_packed && q != 2) return false;
    const size_t nw = (count + 63) >> 6;
    if (lo.shape(1) < nw) return false;
    if (q == 3 && (hi.shape(0) != lo.shape(0) || hi.shape(1) != lo.shape(1))) return false;
    if (out.rows < count) return false;
    if (out.cols != (bit_packed ? (ncols + 7) / 8 : ncols)) return false;
    return flip_size >= ncols;
}

// PackedTargets.fill: the targets (offsets, rows, coefs, consts) of the record words, plus flip,
// into the first count rows of out.
bool packed_fill(Words rec_lo, Words rec_hi, int64_t q, Ints offsets, Ints rows, Ints coefs, Ints consts, Ints flip,
                 int64_t count, nb::handle out_array, bool bit_packed) {
    if (count < 0) return false;
    const size_t num_columns = consts.shape(0);
    if (count == 0 || num_columns == 0) return true;
    Out out;
    if (!out.open(out_array, bit_packed)) return false;
    const size_t shots = static_cast<size_t>(count);
    if (!shapes_fit(rec_lo, rec_hi, q, shots, num_columns, out, bit_packed, flip.shape(0))) return false;
    if (offsets.shape(0) != num_columns + 1 || coefs.shape(0) != rows.shape(0)) return false;
    const size_t num_records = rec_lo.shape(0);
    const int64_t* off = offsets.data();
    for (size_t t = 0; t < num_columns; ++t)
        if (off[t] < 0 || off[t] > off[t + 1]) return false;
    if (off[0] < 0 || static_cast<size_t>(off[num_columns]) > rows.shape(0)) return false;
    for (size_t k = 0; k < rows.shape(0); ++k)
        if (rows.data()[k] < 0 || static_cast<size_t>(rows.data()[k]) >= num_records) return false;
    const size_t nw = (shots + 63) >> 6;
    const size_t stride = rec_lo.shape(1);
    std::vector<uint64_t> lo(num_columns * nw), hi(q == 3 ? num_columns * nw : 0);
    const uint64_t* rl = rec_lo.data();
    const uint64_t* rh = rec_hi.data();
    for (size_t t = 0; t < num_columns; ++t) {
        const int64_t c = consts.data()[t];
        uint64_t* a = lo.data() + t * nw;
        const int64_t start = off[t], stop = off[t + 1];
        if (q == 2) {
            const uint64_t fill = c == 1 ? kAll : 0;
            if (stop > start) {
                const uint64_t* first = rl + static_cast<size_t>(rows.data()[start]) * stride;
                for (size_t w = 0; w < nw; ++w) a[w] = first[w] ^ fill;
                for (int64_t k = start + 1; k < stop; ++k) {
                    const uint64_t* row = rl + static_cast<size_t>(rows.data()[k]) * stride;
                    for (size_t w = 0; w < nw; ++w) a[w] ^= row[w];
                }
            } else {
                for (size_t w = 0; w < nw; ++w) a[w] = fill;
            }
        } else {
            uint64_t* h = hi.data() + t * nw;
            for (size_t w = 0; w < nw; ++w) {
                a[w] = c == 1 ? kAll : 0;
                h[w] = c == 2 ? kAll : 0;
            }
            for (int64_t k = start; k < stop; ++k) {
                const size_t r = static_cast<size_t>(rows.data()[k]);
                const uint64_t* l = rl + r * stride;
                const uint64_t* u = rh + r * stride;
                if (coefs.data()[k] == 2) std::swap(l, u);
                for (size_t w = 0; w < nw; ++w) add3(a[w], h[w], l[w], u[w]);
            }
        }
    }
    write_words(lo.data(), q == 3 ? hi.data() : nullptr, nw, num_columns, q, flip.data(), shots, out, bit_packed);
    return true;
}

// frame_packed.write: the record words lo (and hi at q = 3), one row per column, plus flip, into
// the first count rows of out.
bool packed_write(Words lo, Words hi, int64_t q, Ints flip, int64_t count, nb::handle out_array, bool bit_packed) {
    if (count < 0) return false;
    Out out;
    if (!out.open(out_array, bit_packed)) return false;
    const size_t shots = static_cast<size_t>(count);
    const size_t ncols = bit_packed ? lo.shape(0) : out.cols;
    if (ncols > lo.shape(0)) return false;
    if (!shapes_fit(lo, hi, q, shots, ncols, out, bit_packed, flip.shape(0))) return false;
    write_words(lo.data(), q == 3 ? hi.data() : nullptr, lo.shape(1), ncols, q, flip.data(), shots, out, bit_packed);
    return true;
}

}  // namespace

void bind_frame_packed_out(nb::module_& m) {
    m.def("packed_fill", &packed_fill, "rec_lo"_a.noconvert(), "rec_hi"_a.noconvert(), "q"_a, "offsets"_a.noconvert(),
          "rows"_a.noconvert(), "coefs"_a.noconvert(), "consts"_a.noconvert(), "flip"_a.noconvert(), "count"_a,
          "out"_a, "bit_packed"_a);
    m.def("packed_write", &packed_write, "lo"_a.noconvert(), "hi"_a.noconvert(), "q"_a, "flip"_a.noconvert(),
          "count"_a, "out"_a, "bit_packed"_a);
}

}  // namespace sdim_native
