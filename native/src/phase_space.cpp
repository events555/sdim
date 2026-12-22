// Shots that follow a point of phase space, the native twin of sdim/_phase_space.py: the same plans,
// draws and records as its numba kernels, which say what every step does.  Rows of integers are
// uint32 here, and at q = 3 the 512 shots of a block are two planes of eight words.
#include "compile.hpp"
#include "frame_events_shared.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using I64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64x2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32x2 = nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using MutI64 = nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutI64x2 = nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using MutF64 = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutI32x2 = nb::ndarray<int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

constexpr int64_t kBlockBits = 512, kBlockInts = 256, kMinBits = 64;
constexpr int kAdd = 0, kSub = 1, kDraw = 2, kZero = 3, kCopy = 4, kScale = 5, kNoise = 6, kStart = 7;

// --------------------------------------------------------------------------
// Compiling: _liveness, _lower and _classes.

struct Form {
    int64_t row, sign, constant;
};

struct Lowering {
    int64_t q;
    Form* coord;
    int64_t* refs;
    int64_t* free;
    int64_t* noisy;
    int32_t* steps;
    Form* records;
    int64_t* gates;
    int64_t num_steps = 0, num_free = 0, num_rows = 0, num_records = 0, num_gates = 0, pending = -1;

    int64_t mod(int64_t v) const {
        v %= q;
        return v < 0 ? v + q : v;
    }
    void emit(int kind, int64_t d, int64_t a, int64_t b) {
        int32_t* s = steps + 4 * num_steps++;
        s[0] = kind;
        s[1] = static_cast<int32_t>(d);
        s[2] = static_cast<int32_t>(a);
        s[3] = static_cast<int32_t>(b);
    }
    void flush() {
        if (pending >= 0) {
            emit(kNoise, pending, num_gates - pending, 0);
            pending = -1;
        }
    }
    int64_t new_row() {
        const int64_t r = num_free > 0 ? free[--num_free] : num_rows++;
        refs[r] = 1;
        return r;
    }
    void release(Form& c) {
        if (c.sign != 0 && --refs[c.row] == 0) free[num_free++] = c.row;
        c = {0, 0, 0};
    }
    int64_t target_row(Form& c) {
        if (refs[c.row] > 1) {
            --refs[c.row];
            c.row = new_row();
        }
        return c.row;
    }
    void add(Form& c, Form v, int64_t by) {
        c.constant = mod(c.constant + by * v.constant);
        if (v.sign == 0) return;
        if (c.sign == 0) {
            c.row = v.row;
            c.sign = by * v.sign;
            ++refs[v.row];
            return;
        }
        flush();
        const int64_t old = c.row;
        const int kind = by * v.sign * c.sign > 0 ? kAdd : kSub;
        const int64_t d = target_row(c);
        emit(kind, d, old, v.row);
    }
    void scale(Form& c, int64_t by) {
        c.constant = c.constant * by % q;
        if (c.sign == 0 || by == 1) return;
        if (by == q - 1) {
            c.sign = -c.sign;
            return;
        }
        flush();
        const int64_t old = c.row;
        const int64_t d = target_row(c);
        emit(kScale, d, old, by);
    }
    void draw(Form& c, bool live) {
        release(c);
        if (live) {
            flush();
            c = {new_row(), 1, 0};
            emit(kDraw, c.row, 0, 0);
        }
    }
    void record(const Form& c) {
        records[num_records++] = c;
        if (c.sign != 0) ++refs[c.row];
    }
    void noise(Form& c, int part) {
        if (c.sign == 0) {
            const int64_t r = new_row();
            if (noisy[r] > pending) flush();
            emit(kZero, r, 0, 0);
            c.row = r;
            c.sign = 1;
        } else if (refs[c.row] > 1) {
            const int64_t old = c.row;
            const int64_t r = target_row(c);
            if (noisy[r] > pending || noisy[old] > pending) flush();
            emit(kCopy, r, old, 0);
        }
        noisy[c.row] = num_gates + 1;
        gates[9 * num_gates + 1 + 2 * part] = c.row;
        gates[9 * num_gates + 2 + 2 * part] = c.sign;
    }
};

void liveness(int64_t ops, const int64_t* gid, const int64_t* qa, const int64_t* qb, const int64_t* kinds,
              int64_t num_noise, uint8_t* live, uint8_t* flags) {
    int64_t k = num_noise;
    for (int64_t i = ops - 1; i >= 0; --i) {
        const int64_t g = gid[i];
        uint8_t* xa = live + 2 * qa[i];
        uint8_t* za = xa + 1;
        int f = 0;
        switch (g) {
            case 9: case 10: {
                uint8_t* b = live + 2 * qb[i];
                f = (b[0] ? 1 : 0) | (*za ? 2 : 0);
                if (f & 1) *xa = 1;
                if (f & 2) b[1] = 1;
                break;
            }
            case 11: case 12: {
                uint8_t* b = live + 2 * qb[i];
                f = (*za ? 1 : 0) | (b[1] ? 2 : 0);
                if (f & 1) b[0] = 1;
                if (f & 2) *xa = 1;
                break;
            }
            case 5: case 6: std::swap(*xa, *za); break;
            case 7: case 8:
                if (*za) {
                    f = 1;
                    *xa = 1;
                }
                break;
            case 13: {
                uint8_t* b = live + 2 * qb[i];
                std::swap(*xa, b[0]);
                std::swap(*za, b[1]);
                break;
            }
            case 14: case 16:
                f = *za ? 1 : 0;
                *za = 0;
                *xa = 1;
                break;
            case 15:
                f = *xa ? 1 : 0;
                *xa = 0;
                *za = 1;
                break;
            case 17: case 18: case 22: case 33:
                f = (*xa ? 1 : 0) | (*za ? 2 : 0);
                if (g == 17 || g == 18) {
                    const int64_t kind = kinds[--k];
                    if (kind == kN1F) f &= 1;
                    else if (kind == kN1P) f &= 2;
                    if (g == 18) {
                        const uint8_t* b = live + 2 * qb[i];
                        f |= (b[0] ? 4 : 0) | (b[1] ? 8 : 0);
                    }
                }
                break;
            default: break;
        }
        flags[i] = static_cast<uint8_t>(f);
    }
}

void lower(Lowering& L, int64_t n, int64_t ops, const int64_t* gid, const int64_t* qa, const int64_t* qb,
           const int64_t* pa, const int64_t* pb, const uint8_t* live, const uint8_t* flags, const int64_t* modes,
           bool start) {
    const int64_t q = L.q, half = (q + 1) / 2;
    if (start) {
        for (int64_t c = 0; c < 2 * n; ++c) {
            L.coord[c].row = L.new_row();
            L.coord[c].sign = 1;
        }
        L.emit(kStart, 0, 0, 0);
    } else {
        for (int64_t a = 0; a < n; ++a) L.draw(L.coord[2 * a + 1], live[2 * a + 1] != 0);
    }
    int64_t k = -1;
    for (int64_t i = 0; i < ops; ++i) {
        const int64_t g = gid[i];
        const int f = flags[i];
        Form& x = L.coord[2 * qa[i]];
        Form& z = L.coord[2 * qa[i] + 1];
        switch (g) {
            case 9: case 10: {
                const int64_t by = g == 9 ? 1 : -1;
                if (f & 1) L.add(L.coord[2 * qb[i]], x, by);
                if (f & 2) L.add(z, L.coord[2 * qb[i] + 1], -by);
                break;
            }
            case 17: case 18: {
                ++k;
                if (f == 0 || modes[k] == 0) break;
                int64_t* gate = L.gates + 9 * L.num_gates;
                gate[0] = k;
                for (int part = 0; part < 4; ++part) {
                    gate[1 + 2 * part] = -1;
                    gate[2 + 2 * part] = 1;
                    if (f & (1 << part)) L.noise(L.coord[part < 2 ? 2 * qa[i] + part : 2 * qb[i] + part - 2], part);
                }
                if (L.pending < 0) L.pending = L.num_gates;
                ++L.num_gates;
                break;
            }
            case 14: case 16:
                L.record(x);
                if (g == 16) L.release(x);
                L.draw(z, f & 1);
                break;
            case 15:
                L.record(z);
                L.draw(x, f & 1);
                break;
            case 5: case 6: {
                const int64_t to_x = g == 5 ? -1 : 1;
                const Form old = x;
                x = {z.row, to_x * z.sign, L.mod(to_x * z.constant)};
                z = {old.row, -to_x * old.sign, L.mod(-to_x * old.constant)};
                break;
            }
            case 7: case 8:
                if (f) L.add(z, {x.row, x.sign, L.mod(x.constant - half)}, g == 7 ? 1 : -1);
                break;
            case 11: case 12: {
                const int64_t by = g == 11 ? 1 : -1;
                if (f & 1) L.add(z, L.coord[2 * qb[i]], by);
                if (f & 2) L.add(L.coord[2 * qb[i] + 1], x, by);
                break;
            }
            case 13:
                std::swap(x, L.coord[2 * qb[i]]);
                std::swap(z, L.coord[2 * qb[i] + 1]);
                break;
            case 1: x.constant = L.mod(x.constant + 1); break;
            case 2: x.constant = L.mod(x.constant - 1); break;
            case 3: z.constant = L.mod(z.constant + 1); break;
            case 4: z.constant = L.mod(z.constant - 1); break;
            case 22:
                if (f & 1) L.scale(x, pa[i]);
                if (f & 2) L.scale(z, pb[i]);
                break;
            case 33:
                if (pa[i] != 0 && (f & 1)) L.add(x, L.records[qb[i]], pa[i]);
                if (pb[i] != 0 && (f & 2)) L.add(z, L.records[qb[i]], pb[i]);
                break;
            default: break;
        }
    }
    L.flush();
}

int64_t classes(int64_t count, const int64_t* gates, const int64_t* modes, const double* log_q, int64_t* class_of,
                double* class_log, int64_t* class_start, int64_t* members) {
    const size_t size = size_t{1} << (64 - std::countl_zero(static_cast<uint64_t>(2 * count)));
    std::vector<int64_t> table(size, -1);
    int64_t groups = 0;
    for (int64_t k = 0; k < count; ++k) {
        const int64_t m = gates[9 * k];
        if (modes[m] != kGeometric) {
            class_of[k] = -1;
            continue;
        }
        const double value = log_q[m];
        uint64_t bits;
        std::memcpy(&bits, &value, 8);
        size_t pos = static_cast<size_t>((bits * 0x9E3779B97F4A7C15ull) >> 29) & (size - 1);
        while (table[pos] >= 0 && class_log[table[pos]] != value) pos = (pos + 1) & (size - 1);
        if (table[pos] < 0) {
            table[pos] = groups;
            class_log[groups] = value;
            class_start[groups++] = 0;
        }
        class_of[k] = table[pos];
        ++class_start[table[pos]];
    }
    int64_t total = 0;
    for (int64_t c = 0; c < groups; ++c) {
        const int64_t held = class_start[c];
        class_start[c] = total;
        total += held;
    }
    class_start[groups] = total;
    for (int64_t k = 0; k < count; ++k)
        if (class_of[k] >= 0) members[class_start[class_of[k]]++] = k;
    for (int64_t c = groups; c > 0; --c) class_start[c] = class_start[c - 1];
    if (groups) class_start[0] = 0;
    return groups;
}

// The three passes of PointPlan.__init__ into arrays it made, and the number of steps, rows, noise
// gates and groups.  The caller has checked the gates.
nb::tuple point_compile(int64_t q, int64_t n, I64 gid, I64 qa, I64 qb, I64 pa, I64 pb, I64 kinds, I64 modes, F64 log_q,
                        bool start, MutI64x2 coord, MutI32x2 steps, MutI64x2 records, MutI64x2 gates, MutI64 class_of,
                        MutF64 class_log, MutI64 class_start, MutI64 members) {
    static_assert(sizeof(Form) == 24);
    const int64_t ops = static_cast<int64_t>(gid.shape(0));
    const int64_t num_noise = static_cast<int64_t>(gates.shape(0));
    const size_t rows = static_cast<size_t>(2 * n) + records.shape(0);
    std::vector<uint8_t> live(static_cast<size_t>(2 * n), 1), flags(static_cast<size_t>(ops));
    std::vector<int64_t> scratch(3 * rows);
    liveness(ops, gid.data(), qa.data(), qb.data(), kinds.data(), num_noise, live.data(), flags.data());
    Lowering L{q, reinterpret_cast<Form*>(coord.data()), scratch.data(), scratch.data() + rows,
               scratch.data() + 2 * rows, steps.data(), reinterpret_cast<Form*>(records.data()), gates.data()};
    lower(L, n, ops, gid.data(), qa.data(), qb.data(), pa.data(), pb.data(), live.data(), flags.data(), modes.data(),
          start);
    const int64_t groups = classes(L.num_gates, gates.data(), modes.data(), log_q.data(), class_of.data(),
                                   class_log.data(), class_start.data(), members.data());
    return nb::make_tuple(L.num_steps, L.num_rows, L.num_gates, groups);
}

// --------------------------------------------------------------------------
// Running

struct RecordsOut {
    Py_buffer view{};
    bool held = false;
    char* data = nullptr;
    int64_t stride = 0;
    int itemsize = 0;

    // The integer array of this shape, whose rows are contiguous.
    void open(nb::handle array, int64_t rows, int64_t cols) {
        if (PyObject_GetBuffer(array.ptr(), &view, PyBUF_WRITABLE | PyBUF_RECORDS) != 0) throw nb::python_error();
        held = true;
        const char* f = view.format;
        if (f && (*f == '@' || *f == '=' || *f == '<')) ++f;
        itemsize = static_cast<int>(view.itemsize);
        if (view.ndim != 2 || !f || f[0] == '\0' || f[1] != '\0' || !std::strchr("bBhHiIlLqQ", f[0]) ||
            view.shape[0] != rows || view.shape[1] != cols || (cols > 1 && rows > 0 && view.strides[1] != itemsize))
            throw std::invalid_argument("the records need a writeable integer array with contiguous rows");
        data = static_cast<char*>(view.buf);
        stride = view.strides[0];
    }
    ~RecordsOut() {
        if (held) PyBuffer_Release(&view);
    }
};

struct Job {
    uint32_t q;
    uint64_t seed;
    int64_t first, last, shots, block;
    int64_t num_steps, num_gates, num_groups, num_records, coords, n;
    const int32_t* steps;
    const int64_t* gates;
    const int64_t* class_of;
    const double* class_log;
    const int64_t* class_start;
    const int64_t* members;
    const int64_t* kinds;
    const int64_t* modes;
    const int64_t* table_offset;
    const int64_t* table_size;
    const double* table_cdf;
    const int64_t* table_exponents;
    const int64_t* cdf_offset;
    const double* cdf_data;
    const int64_t* stabilizers;
    const Form* records;
    const Form* coord;
    int64_t* point;
    const RecordsOut* out;
    const LogTables* logs;
    uint32_t* ints;        // rows of `width` entries
    int64_t width;
    uint64_t* planes;      // rows of 8 words of the low bits and 8 of the high bits
    int64_t spare;
    bool every;            // whether a noise gate draws in every shot
};

// Eight words.  GCC and Clang keep them in one register, or in as many as the target needs.
#if defined(__GNUC__) || defined(__clang__)
typedef uint64_t V8 __attribute__((vector_size(64)));
#else
struct V8 {
    uint64_t v[8];
};
#define SDIM_V8_OP(op)                                       \
    SDIM_FE_INLINE V8 operator op(const V8& a, const V8& b) { \
        V8 r;                                                \
        for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] op b.v[j]; \
        return r;                                            \
    }
SDIM_V8_OP(+)
SDIM_V8_OP(&)
SDIM_V8_OP(|)
SDIM_V8_OP(^)
#undef SDIM_V8_OP
SDIM_FE_INLINE V8 operator~(const V8& a) {
    V8 r;
    for (int j = 0; j < 8; ++j) r.v[j] = ~a.v[j];
    return r;
}
SDIM_FE_INLINE V8 operator<<(const V8& a, int k) {
    V8 r;
    for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] << k;
    return r;
}
SDIM_FE_INLINE V8 operator>>(const V8& a, int k) {
    V8 r;
    for (int j = 0; j < 8; ++j) r.v[j] = a.v[j] >> k;
    return r;
}
#endif

// Loads and stores go through references: a function that takes or returns a V8 has another calling
// convention for each instruction set.
SDIM_FE_INLINE void load(V8& v, const uint64_t* from) { std::memcpy(&v, from, 64); }
SDIM_FE_INLINE void store(uint64_t* to, const V8& v) { std::memcpy(to, &v, 64); }

SDIM_FE_INLINE bool any(const V8& v) {
    uint64_t w[8];
    std::memcpy(w, &v, 64);
    return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0;
}

struct Fill {
    uint64_t s[4][8];
    uint64_t buffer[8];
    int used;
};

SDIM_FE_INLINE uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

SDIM_FE_INLINE void seed_block(uint64_t seed, int64_t block, Rng& noise, Fill& fill) {
    uint64_t x = mix(mix(seed) + static_cast<uint64_t>(block));
    uint64_t w[4];
    for (uint64_t& v : w) {
        v = mix(x);
        x += 0x9E3779B97F4A7C15ull;
    }
    noise = {w[0], w[1], w[2], w[3]};
    for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 4; ++i) {
            fill.s[i][j] = mix(x);
            x += 0x9E3779B97F4A7C15ull;
        }
    fill.used = 8;
}

// A step of the eight xoshiro256++ generators, in registers while a row is drawn.
struct Steps {
    V8 s0, s1, s2, s3;

    SDIM_FE_INLINE explicit Steps(const Fill& f) {
        load(s0, f.s[0]);
        load(s1, f.s[1]);
        load(s2, f.s[2]);
        load(s3, f.s[3]);
    }
    SDIM_FE_INLINE void save(Fill& f) const {
        store(f.s[0], s0);
        store(f.s[1], s1);
        store(f.s[2], s2);
        store(f.s[3], s3);
    }
    SDIM_FE_INLINE void next(V8& out) {
        const V8 r = s0 + s3;
        out = ((r << 23) | (r >> 41)) + s0;
        const V8 t = s1 << 17;
        s2 = s2 ^ s0;
        s3 = s3 ^ s1;
        s1 = s1 ^ s2;
        s0 = s0 ^ s3;
        s2 = s2 ^ t;
        s3 = (s3 << 45) | (s3 >> 19);
    }
};

SDIM_FE_INLINE void fill_step(Fill& f, uint64_t* out) {
    Steps steps(f);
    V8 v;
    steps.next(v);
    store(out, v);
    steps.save(f);
}

SDIM_FE_INLINE uint64_t fill_word(Fill& f) {
    if (f.used == 8) {
        fill_step(f, f.buffer);
        f.used = 0;
    }
    return f.buffer[f.used++];
}

SDIM_FE_INLINE void draw_ints(Fill& f, uint32_t q, uint32_t* row, int64_t width) {
    const uint64_t threshold = (0x100000000ull - q) % q;
    uint32_t low[kBlockInts + 1];
    if (width == 1) {
        const uint64_t p = (fill_word(f) & 0xFFFFFFFFull) * q;
        row[0] = static_cast<uint32_t>(p >> 32);
        low[0] = static_cast<uint32_t>(p);
        if (SDIM_FE_LIKELY(low[0] >= threshold)) return;
    } else {
        alignas(64) uint64_t words[kBlockInts / 2 + 8];
        const int64_t need = (width + 1) / 2;
        int64_t got = 0;
        while (f.used < 8 && got < need) words[got++] = f.buffer[f.used++];
        if (need - got >= 8) {
            Steps steps(f);
            for (; need - got >= 8; got += 8) {
                V8 v;
                steps.next(v);
                store(words + got, v);
            }
            steps.save(f);
        }
        while (got < need) words[got++] = fill_word(f);
        uint32_t bad = 0;
        const int64_t pairs = width / 2;
        for (int64_t i = 0; i < pairs; ++i) {
            const uint64_t p0 = (words[i] & 0xFFFFFFFFull) * q, p1 = (words[i] >> 32) * q;
            row[2 * i] = static_cast<uint32_t>(p0 >> 32);
            row[2 * i + 1] = static_cast<uint32_t>(p1 >> 32);
            low[2 * i] = static_cast<uint32_t>(p0);
            low[2 * i + 1] = static_cast<uint32_t>(p1);
        }
        if (width & 1) {
            const uint64_t p = (words[pairs] & 0xFFFFFFFFull) * q;
            row[width - 1] = static_cast<uint32_t>(p >> 32);
            low[width - 1] = static_cast<uint32_t>(p);
        }
        for (int64_t s = 0; s < width; ++s) bad |= low[s] < threshold;
        if (SDIM_FE_LIKELY(!bad)) return;
    }
    for (int64_t s = 0; s < width; ++s)
        while (low[s] < threshold) {
            const uint64_t p = (fill_word(f) & 0xFFFFFFFFull) * q;
            row[s] = static_cast<uint32_t>(p >> 32);
            low[s] = static_cast<uint32_t>(p);
        }
}

SDIM_FE_INLINE void draw_bits(Fill& f, uint64_t* row) {
    Steps steps(f);
    V8 a, b;
    steps.next(a);
    steps.next(b);
    V8 redo = a & b;
    V8 lo = a & ~redo, hi = b & ~redo;
    while (any(redo)) {
        steps.next(a);
        steps.next(b);
        const V8 bad = a & b & redo;
        const V8 good = redo & ~bad;
        lo = lo | (a & good);
        hi = hi | (b & good);
        redo = bad;
    }
    store(row, lo);
    store(row + 8, hi);
    steps.save(f);
}

SDIM_FE_INLINE void add_planes(uint64_t* d, const uint64_t* a, const uint64_t* b, bool minus) {
    V8 al, ah, bl, bh;
    load(al, a);
    load(ah, a + 8);
    load(bl, minus ? b + 8 : b);
    load(bh, minus ? b : b + 8);
    const V8 t = (al | bh) ^ (ah | bl);
    store(d, (ah | bh) ^ t);
    store(d + 8, (al | bl) ^ t);
}

// row d = row a * by mod q, for by < q < 2**31 (Shoup's method, exact), plus row d if `more`.
SDIM_FE_INLINE void scale_row(uint32_t* d, const uint32_t* a, uint32_t by, uint32_t q, int64_t width, bool more) {
    const uint32_t ratio = static_cast<uint32_t>((static_cast<uint64_t>(by) << 32) / q);
    for (int64_t s = 0; s < width; ++s) {
        const uint32_t quotient = static_cast<uint32_t>((static_cast<uint64_t>(a[s]) * ratio) >> 32);
        uint32_t r = a[s] * by - quotient * q;
        r = std::min(r, r - q);
        if (more) {
            r += d[s];
            r = std::min(r, r - q);
        }
        d[s] = r;
    }
}

template <bool Bits>
SDIM_FE_INLINE void add_entry(const Job& J, int64_t row, int64_t sign, int64_t s, int64_t e) {
    if (row < 0 || e == 0) return;
    if (sign < 0) e = J.q - e;
    if constexpr (Bits) {
        uint64_t* p = J.planes + 16 * row + (s >> 6);
        const int j = static_cast<int>(s & 63);
        unsigned v = static_cast<unsigned>(((p[0] >> j) & 1) + 2 * ((p[8] >> j) & 1) + static_cast<uint64_t>(e));
        if (v >= 3) v -= 3;
        const uint64_t one = uint64_t{1} << j;
        p[0] = (p[0] & ~one) | (static_cast<uint64_t>(v & 1) << j);
        p[8] = (p[8] & ~one) | (static_cast<uint64_t>(v >> 1) << j);
    } else {
        uint32_t& v = J.ints[row * J.width + s];
        v += static_cast<uint32_t>(e);
        if (v >= J.q) v -= J.q;
    }
}

template <bool Bits>
SDIM_FE_INLINE void add_pauli(const Job& J, const int64_t* gate, int64_t s, const int64_t (&e)[4]) {
    for (int part = 0; part < 4; ++part) add_entry<Bits>(J, gate[1 + 2 * part], gate[2 + 2 * part], s, e[part]);
}

template <bool Bits>
SDIM_FE_INLINE void noise_hit(const Job& J, const int64_t* gate, int64_t s, Rng& noise) {
    const int64_t m = gate[0], kind = J.kinds[m];
    const uint32_t q = J.q;
    int64_t e[4] = {0, 0, 0, 0};
    if (kind == kN1D) {
        do {
            e[0] = noise.below(q);
            e[1] = noise.below(q);
        } while (!(e[0] | e[1]));
    } else if (kind == kN1F) {
        e[0] = 1 + noise.below(q - 1);
    } else if (kind == kN1P) {
        e[1] = 1 + noise.below(q - 1);
    } else if (kind == kPauliTable || kind == kPauliClass) {
        const double u = noise.unit();
        int64_t lo = J.table_offset[m], hi = lo + J.table_size[m] - 1;
        while (lo < hi) {
            const int64_t mid = (lo + hi) >> 1;
            if (J.table_cdf[mid] > u) hi = mid;
            else lo = mid + 1;
        }
        for (int part = 0; part < 4; ++part) {
            e[part] = J.table_exponents[4 * lo + part];
            if (kind == kPauliClass && e[part] != 0) e[part] = 1 + noise.below(q - 1);
        }
    } else {
        do {
            for (int64_t& v : e) v = noise.below(q);
        } while (!(e[0] | e[1] | e[2] | e[3]));
    }
    add_pauli<Bits>(J, gate, s, e);
}

template <bool Bits>
SDIM_FE_INLINE void noise_listed(const Job& J, const int64_t* gate, int64_t s, Rng& noise) {
    const double* cdf = J.cdf_data + J.cdf_offset[gate[0]];
    const int64_t q = J.q;
    const double u = noise.unit();
    int64_t lo = 0, hi = q * q * q * q - 1;
    while (lo < hi) {
        const int64_t mid = (lo + hi) >> 1;
        if (cdf[mid] > u) hi = mid;
        else lo = mid + 1;
    }
    int64_t e[4];
    for (int part = 3; part >= 0; --part) {
        e[part] = lo % q;
        lo /= q;
    }
    add_pauli<Bits>(J, gate, s, e);
}

// The next trials of the groups of noise gates that share a probability.
struct Cursor {
    int64_t gate;       // the noise gate of the trial, or the number of gates when none is left
    int64_t shot;       // and its shot
    int64_t trial, limit;
    double keep, inverse;

    SDIM_FE_INLINE void advance(const Job& J, Rng& noise, const int64_t* members, int64_t width) {
        const uint64_t n = skip_n(noise.next());
        const int64_t room = limit - 1 - trial;
        const double gap = skip(*J.logs, n, ln_fast(*J.logs, n), &keep, inverse, room);
        if (gap >= static_cast<double>(room)) {
            trial = limit;
            gate = J.num_gates;
            return;
        }
        trial += 1 + static_cast<int64_t>(gap);
        if (width == kBlockBits) {
            gate = members[static_cast<uint64_t>(trial) / kBlockBits];
            shot = trial % kBlockBits;
        } else {
            gate = members[trial / width];
            shot = trial % width;
        }
    }
};

template <bool Bits>
SDIM_FE_INLINE void noise_step(const Job& J, int64_t from, int64_t to, int64_t width, Rng& noise, Cursor* cursors) {
    if (J.every) {
        for (int64_t k = from; k < to; ++k) {
            const int64_t* gate = J.gates + 9 * k;
            const int64_t c = J.class_of[k];
            if (c >= 0) {
                while (cursors[c].gate == k) {
                    noise_hit<Bits>(J, gate, cursors[c].shot, noise);
                    cursors[c].advance(J, noise, J.members + J.class_start[c], width);
                }
            } else if (J.modes[gate[0]] == kAlways) {
                for (int64_t s = 0; s < width; ++s) noise_hit<Bits>(J, gate, s, noise);
            } else {
                for (int64_t s = 0; s < width; ++s) noise_listed<Bits>(J, gate, s, noise);
            }
        }
        return;
    }
    for (;;) {
        int64_t c = 0;
        for (int64_t i = 1; i < J.num_groups; ++i)
            if (cursors[i].gate < cursors[c].gate) c = i;
        Cursor& cur = cursors[c];
        const int64_t k = cur.gate;
        if (k >= to) return;
        do {
            noise_hit<Bits>(J, J.gates + 9 * k, cur.shot, noise);
            cur.advance(J, noise, J.members + J.class_start[c], width);
        } while (cur.gate == k);
    }
}

template <bool Bits>
SDIM_FE_INLINE void start_rows(const Job& J, int64_t width, Fill& fill) {
    for (int64_t c = 0; c < J.coords; ++c) {
        if constexpr (Bits) std::memset(J.planes + 16 * c, 0, 128);
        else std::memset(J.ints + c * J.width, 0, static_cast<size_t>(width) * 4);
    }
    for (int64_t i = 0; i < J.n; ++i) {
        if constexpr (Bits) draw_bits(fill, J.planes + 16 * J.spare);
        else draw_ints(fill, J.q, J.ints + J.spare * J.width, width);
        for (int64_t c = 0; c < J.coords; ++c) {
            const int64_t by = J.stabilizers[i * J.coords + c];
            if (by == 0) continue;
            if constexpr (Bits)
                add_planes(J.planes + 16 * c, J.planes + 16 * c, J.planes + 16 * J.spare, by == 2);
            else
                scale_row(J.ints + c * J.width, J.ints + J.spare * J.width, static_cast<uint32_t>(by), J.q, width, true);
        }
    }
}

// FixedWidth: the width, or 0 when it is known only at run time.
template <bool Bits, int64_t FixedWidth>
SDIM_FE_INLINE void run_block(const Job& J, int64_t some_width, Rng& noise, Fill& fill, Cursor* cursors) {
    const int64_t width = FixedWidth ? FixedWidth : some_width;
    for (int64_t c = 0; c < J.num_groups; ++c) {
        Cursor& cur = cursors[c];
        cur.trial = -1;
        cur.limit = (J.class_start[c + 1] - J.class_start[c]) * width;
        cur.keep = J.class_log[c];
        cur.inverse = 1.0 / cur.keep;
        cur.advance(J, noise, J.members + J.class_start[c], width);
    }
    const uint32_t q = J.q;
    const int64_t W = FixedWidth ? FixedWidth : J.width;
    for (int64_t i = 0; i < J.num_steps; ++i) {
        const int32_t* step = J.steps + 4 * i;
        const int kind = step[0];
        if (kind == kNoise) {
            noise_step<Bits>(J, step[1], int64_t{step[1]} + step[2], width, noise, cursors);
            continue;
        }
        if (kind == kStart) {
            start_rows<Bits>(J, width, fill);
            continue;
        }
        if constexpr (Bits) {
            uint64_t* d = J.planes + 16 * int64_t{step[1]};
            const uint64_t* a = J.planes + 16 * int64_t{step[2]};
            if (kind <= kSub) add_planes(d, a, J.planes + 16 * int64_t{step[3]}, kind == kSub);
            else if (kind == kDraw) draw_bits(fill, d);
            else if (kind == kZero) std::memset(d, 0, 128);
            else std::memcpy(d, a, 128);
        } else {
            uint32_t* d = J.ints + W * step[1];
            const uint32_t* a = J.ints + W * step[2];
            if (FixedWidth == 1 && kind <= kSub) {
                // One number: no branch on the sign, which is as good as random.
                const uint32_t b = J.ints[step[3]];
                const uint32_t v = a[0] + (kind == kSub ? q - b : b);
                d[0] = std::min(v, v - q);
            } else if (kind == kAdd) {
                const uint32_t* b = J.ints + W * step[3];
                for (int64_t s = 0; s < width; ++s) {
                    const uint32_t v = a[s] + b[s];
                    d[s] = std::min(v, v - q);
                }
            } else if (kind == kSub) {
                const uint32_t* b = J.ints + W * step[3];
                for (int64_t s = 0; s < width; ++s) {
                    const uint32_t v = a[s] - b[s];
                    d[s] = std::min(v, v + q);
                }
            } else if (kind == kDraw) {
                draw_ints(fill, q, d, width);
            } else if (kind == kZero) {
                for (int64_t s = 0; s < width; ++s) d[s] = 0;
            } else if (kind == kCopy) {
                for (int64_t s = 0; s < width; ++s) d[s] = a[s];
            } else {
                scale_row(d, a, static_cast<uint32_t>(step[3]), q, width, false);
            }
        }
    }
}

template <bool Bits>
SDIM_FE_INLINE uint32_t value(const Job& J, const Form& f, int64_t s) {
    uint32_t v = static_cast<uint32_t>(f.constant);
    if (f.sign != 0) {
        uint32_t e;
        if constexpr (Bits) {
            const uint64_t* p = J.planes + 16 * f.row + (s >> 6);
            e = static_cast<uint32_t>(((p[0] >> (s & 63)) & 1) + 2 * ((p[8] >> (s & 63)) & 1));
        } else {
            e = J.ints[f.row * J.width + s];
        }
        v += f.sign > 0 ? e : J.q - e;
        if (v >= J.q) v -= J.q;
    }
    return v;
}

template <class T>
SDIM_FE_INLINE void write_ints(const Job& J, int64_t start, int64_t count) {
    const RecordsOut& out = *J.out;
    const uint32_t q = J.q;
    if (J.width == 1) {
        // One shot: no branch on the sign, which is as good as random.
        T* to = reinterpret_cast<T*>(out.data + (start - J.first) * out.stride);
        for (int64_t r = 0; r < J.num_records; ++r) {
            const Form& f = J.records[r];
            const uint32_t e = J.ints[f.row] & (f.sign != 0 ? ~uint32_t{0} : 0);
            const uint32_t v = static_cast<uint32_t>(f.constant) + (f.sign < 0 ? q - e : e);
            to[r] = static_cast<T>(std::min(v, v - q));
        }
        return;
    }
    constexpr int64_t kTile = 16;
    for (int64_t s0 = 0; s0 < count; s0 += kTile) {
        const int64_t ns = std::min(kTile, count - s0);
        for (int64_t r = 0; r < J.num_records; ++r) {
            const Form& f = J.records[r];
            char* to = out.data + (start - J.first + s0) * out.stride + r * static_cast<int64_t>(sizeof(T));
            const uint32_t c = static_cast<uint32_t>(f.constant);
            const uint32_t* row = J.ints + f.row * J.width + s0;
            for (int64_t s = 0; s < ns; ++s) {
                uint32_t v = c;
                if (f.sign > 0) v += row[s];
                else if (f.sign < 0) v += q - row[s];
                v = std::min(v, v - q);
                *reinterpret_cast<T*>(to + s * out.stride) = static_cast<T>(v);
            }
        }
    }
}

// 64 x 64 bit transposes of eight blocks side by side: word w of block[i] is row i of block w.
SDIM_FE_INLINE void transpose8(V8* block) {
    uint64_t m = 0x00000000FFFFFFFFull;
    for (int j = 32; j != 0; j >>= 1, m ^= m << j) {
        const uint64_t masks[8] = {m, m, m, m, m, m, m, m};
        V8 mask;
        load(mask, masks);
        for (int k = 0; k < 64; k += 2 * j)
            for (int i = k; i < k + j; ++i) {
                const V8 t = ((block[i] >> j) ^ block[i + j]) & mask;
                block[i] = block[i] ^ (t << j);
                block[i + j] = block[i + j] ^ t;
            }
    }
}

struct SpreadTable {
    uint64_t byte[256];
    constexpr SpreadTable() : byte() {
        for (int v = 0; v < 256; ++v)
            for (int j = 0; j < 8; ++j)
                if (v >> j & 1) byte[v] |= uint64_t{1} << (8 * j);
    }
};
constexpr SpreadTable kSpread;

// The values lo + 2 hi of 64 entries, as bytes.
SDIM_FE_INLINE void spread(uint64_t lo, uint64_t hi, uint8_t* out) {
    for (int b = 0; b < 8; ++b) {
        const uint64_t v = kSpread.byte[(lo >> (8 * b)) & 255] + 2 * kSpread.byte[(hi >> (8 * b)) & 255];
        std::memcpy(out + 8 * b, &v, 8);
    }
}

// One row of the output: entry r is lo + 2 hi of bit r of the pairs of words.
template <class T>
void write_row(const uint64_t* words, int64_t cols, T* to) {
    int64_t r = 0;
    alignas(64) uint8_t bytes[64];
    for (; r + 64 <= cols; r += 64, words += 2) {
        if constexpr (sizeof(T) == 1) {
            spread(words[0], words[1], reinterpret_cast<uint8_t*>(to + r));
        } else {
            spread(words[0], words[1], bytes);
            for (int i = 0; i < 64; ++i) to[r + i] = bytes[i];
        }
    }
    if (r < cols) {
        spread(words[0], words[1], bytes);
        for (int i = 0; r + i < cols; ++i) to[r + i] = bytes[i];
    }
}

#ifdef SDIM_FE_X86
template <class T>
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl")
void write_row_avx512(const uint64_t* words, int64_t cols, T* to) {
    constexpr int kLanes = 64 / sizeof(T);
    for (int64_t r = 0; r < cols; r += 64, words += 2) {
        const int64_t left = cols - r;
        for (int i = 0; i < 64 && i < left; i += kLanes) {
            const uint64_t lo = words[0] >> i, hi = words[1] >> i;
            const uint64_t keep = left - i >= kLanes ? ~uint64_t{0} : (uint64_t{1} << (left - i)) - 1;
            T* at = to + r + i;
            if constexpr (sizeof(T) == 1) {
                const __m512i v = _mm512_or_si512(_mm512_maskz_set1_epi8(lo, 1), _mm512_maskz_set1_epi8(hi, 2));
                _mm512_mask_storeu_epi8(at, keep, v);
            } else if constexpr (sizeof(T) == 2) {
                const __m512i v = _mm512_or_si512(_mm512_maskz_set1_epi16(static_cast<__mmask32>(lo), 1),
                                                  _mm512_maskz_set1_epi16(static_cast<__mmask32>(hi), 2));
                _mm512_mask_storeu_epi16(at, static_cast<__mmask32>(keep), v);
            } else if constexpr (sizeof(T) == 4) {
                const __m512i v = _mm512_or_si512(_mm512_maskz_set1_epi32(static_cast<__mmask16>(lo), 1),
                                                  _mm512_maskz_set1_epi32(static_cast<__mmask16>(hi), 2));
                _mm512_mask_storeu_epi32(at, static_cast<__mmask16>(keep), v);
            } else {
                const __m512i v = _mm512_or_si512(_mm512_maskz_set1_epi64(static_cast<__mmask8>(lo), 1),
                                                  _mm512_maskz_set1_epi64(static_cast<__mmask8>(hi), 2));
                _mm512_mask_storeu_epi64(at, static_cast<__mmask8>(keep), v);
            }
        }
    }
}
#endif

// words: scratch of 512 rows of 2 * tiles words.
template <class T, Isa Set>
SDIM_FE_INLINE void write_bits(const Job& J, int64_t start, int64_t count, uint64_t* words) {
    const RecordsOut& out = *J.out;
    const int64_t cols = J.num_records, tiles = (cols + 63) / 64;
    const V8 zero = {};
    for (int64_t t = 0; t < tiles; ++t) {
        V8 lo[64], hi[64];
        for (int64_t i = 0; i < 64; ++i) {
            const int64_t r = 64 * t + i;
            const Form f = r < cols ? J.records[r] : Form{0, 0, 0};
            V8 a = zero, b = zero;
            if (f.sign != 0) {
                const uint64_t* row = J.planes + 16 * f.row;
                load(a, f.sign < 0 ? row + 8 : row);
                load(b, f.sign < 0 ? row : row + 8);
            }
            // Adding 1 turns the values 0, 1, 2 (neither plane set, a, b) into 1, 2, 0.
            if (f.constant == 0) {
                lo[i] = a;
                hi[i] = b;
            } else if (f.constant == 1) {
                lo[i] = ~(a | b);
                hi[i] = a;
            } else {
                lo[i] = b;
                hi[i] = ~(a | b);
            }
        }
        transpose8(lo);
        transpose8(hi);
        for (int64_t s = 0; s < 64; ++s) {
            uint64_t l[8], h[8];
            store(l, lo[s]);
            store(h, hi[s]);
            for (int64_t w = 0; w < 8; ++w) {
                words[2 * ((64 * w + s) * tiles + t)] = l[w];
                words[2 * ((64 * w + s) * tiles + t) + 1] = h[w];
            }
        }
    }
    for (int64_t s = 0; s < count; ++s) {
        T* to = reinterpret_cast<T*>(out.data + (start - J.first + s) * out.stride);
#ifdef SDIM_FE_X86
        if constexpr (Set == Isa::avx512) {
            write_row_avx512<T>(words + 2 * s * tiles, cols, to);
            continue;
        }
#endif
        write_row<T>(words + 2 * s * tiles, cols, to);
    }
}

template <class T, Isa Set>
SDIM_FE_INLINE void write_block(const Job& J, int64_t start, int64_t count, bool bits, uint64_t* words) {
    if (bits) write_bits<T, Set>(J, start, count, words);
    else write_ints<T>(J, start, count);
}

template <Isa Set>
SDIM_FE_INLINE void run_shots(const Job& J) {
    std::vector<Cursor> cursors(static_cast<size_t>(J.num_groups));
    const int64_t tiles = (J.num_records + 63) / 64;
    std::vector<uint64_t> words(J.planes ? static_cast<size_t>(2 * kBlockBits * tiles) : 0);
    Rng noise;
    Fill fill;
    for (int64_t start = J.first; start < J.last; start += J.block) {
        const int64_t width = std::min(J.block, J.shots - start), count = std::min(width, J.last - start);
        const bool bits = J.block == kBlockBits && width >= kMinBits;
        seed_block(J.seed, start / J.block, noise, fill);
        if (bits) run_block<true, 0>(J, width, noise, fill, cursors.data());
        else if (width == 1 && J.width == 1) run_block<false, 1>(J, width, noise, fill, cursors.data());
        else run_block<false, 0>(J, width, noise, fill, cursors.data());
        if (J.num_records) {
            switch (J.out->itemsize) {
                case 1: write_block<uint8_t, Set>(J, start, count, bits, words.data()); break;
                case 2: write_block<uint16_t, Set>(J, start, count, bits, words.data()); break;
                case 4: write_block<uint32_t, Set>(J, start, count, bits, words.data()); break;
                default: write_block<uint64_t, Set>(J, start, count, bits, words.data());
            }
        }
        if (start + width == J.shots)
            for (int64_t c = 0; c < J.coords; ++c)
                J.point[c] = bits ? value<true>(J, J.coord[c], width - 1) : value<false>(J, J.coord[c], width - 1);
    }
}

void run_plain(const Job& J) { run_shots<Isa::scalar>(J); }

#ifdef SDIM_FE_X86
SDIM_FE_TARGET("avx2") void run_avx2(const Job& J) { run_shots<Isa::avx2>(J); }
SDIM_FE_TARGET("avx512f,avx512bw,avx512dq,avx512vl") void run_avx512(const Job& J) { run_shots<Isa::avx512>(J); }
#endif

void point_run(int64_t q, uint64_t seed, int64_t first, int64_t last, int64_t shots, int64_t block, int64_t rows,
               I32x2 steps, I64x2 gates, I64 class_of, F64 class_log, I64 class_start, I64 members, I64 kinds,
               I64 modes, I64 table_offset, I64 table_size, F64 table_cdf, I64x2 table_exponents, I64 cdf_offset,
               F64 cdf_data, I64x2 stabilizers, I64x2 records, I64x2 coord, MutI64 point, nb::handle out_array,
               F64 ln_c, F64 inv_c, F64 ln_c_lo, F64 inv_k_hi, F64 inv_k_lo, double ln2, double ln2_lo,
               const char* isa_name) {
    Isa isa;
    if (!isa_from_name(isa_name, isa) || !isa_supported(isa))
        throw std::invalid_argument("this CPU or build has no kernels for this isa");
    if (ln_c.shape(0) != 256 || inv_c.shape(0) != 256 || ln_c_lo.shape(0) != 256 || inv_k_hi.shape(0) != 12 ||
        inv_k_lo.shape(0) != 12)
        throw std::invalid_argument("the logarithm tables have other sizes");
    if (block != (q == 3 ? kBlockBits : kBlockInts)) throw std::invalid_argument("the block has another size");
    RecordsOut out;
    out.open(out_array, last - first, static_cast<int64_t>(records.shape(0)));
    LogTables logs;
    std::memcpy(logs.ln_c, ln_c.data(), sizeof logs.ln_c);
    std::memcpy(logs.inv_c, inv_c.data(), sizeof logs.inv_c);
    std::memcpy(logs.ln_c_lo, ln_c_lo.data(), sizeof logs.ln_c_lo);
    std::memcpy(logs.inv_k_hi, inv_k_hi.data(), sizeof logs.inv_k_hi);
    std::memcpy(logs.inv_k_lo, inv_k_lo.data(), sizeof logs.inv_k_lo);
    logs.ln2 = ln2;
    logs.ln2_lo = ln2_lo;

    Job J{};
    J.q = static_cast<uint32_t>(q);
    J.seed = seed;
    J.first = first, J.last = last, J.shots = shots, J.block = block;
    J.num_steps = static_cast<int64_t>(steps.shape(0));
    J.num_gates = static_cast<int64_t>(gates.shape(0));
    J.num_groups = static_cast<int64_t>(class_log.shape(0));
    J.num_records = static_cast<int64_t>(records.shape(0));
    J.coords = static_cast<int64_t>(coord.shape(0));
    J.n = static_cast<int64_t>(stabilizers.shape(0));
    J.steps = steps.data(), J.gates = gates.data(), J.class_of = class_of.data(), J.class_log = class_log.data();
    J.class_start = class_start.data(), J.members = members.data(), J.kinds = kinds.data(), J.modes = modes.data();
    J.table_offset = table_offset.data(), J.table_size = table_size.data(), J.table_cdf = table_cdf.data();
    J.table_exponents = table_exponents.data(), J.cdf_offset = cdf_offset.data(), J.cdf_data = cdf_data.data();
    J.stabilizers = stabilizers.data();
    J.records = reinterpret_cast<const Form*>(records.data());
    J.coord = reinterpret_cast<const Form*>(coord.data());
    J.point = point.data(), J.out = &out, J.logs = &logs;
    J.spare = rows;
    // noise_step may jump from hit to hit only if every gate has a group, and there is one.
    J.every = J.num_groups == 0 || J.num_groups > 16 ||
              J.num_gates != class_start.data()[J.num_groups];

    nb::gil_scoped_release release;
    const bool planes = block == kBlockBits && std::min(block, shots) >= kMinBits;
    const bool ints = block != kBlockBits || (shots % block > 0 && shots % block < kMinBits);
    J.width = block == kBlockBits ? std::min(kMinBits, shots) : std::min(block, shots);
    std::unique_ptr<uint64_t[]> plane_rows(planes ? new uint64_t[static_cast<size_t>(16 * (rows + 1)) + 8] : nullptr);
    std::unique_ptr<uint32_t[]> int_rows(ints ? new uint32_t[static_cast<size_t>(J.width * (rows + 1))] : nullptr);
    if (planes) {
        const uintptr_t at = reinterpret_cast<uintptr_t>(plane_rows.get());
        J.planes = plane_rows.get() + ((64 - at % 64) % 64) / 8;
    }
    J.ints = int_rows.get();
#ifdef SDIM_FE_X86
    if (isa == Isa::avx512) return run_avx512(J);
    if (isa == Isa::avx2) return run_avx2(J);
#endif
    run_plain(J);
}

}  // namespace

void bind_phase_space(nb::module_& m) {
    m.def("point_compile", &point_compile);
    m.def("point_run", &point_run);
}

}  // namespace sdim_native
