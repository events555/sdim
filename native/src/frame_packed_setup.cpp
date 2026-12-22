// The set-up of the packed frame sampler on a first call, in one call: what sdim/frame_packed.py's
// packing_pays, PackedFrameShots.__init__ (with _make_layout) and PackedTargets.__init__ compute
// for a plan, given its expected noise events per shot (which numpy computes, with its expm1).
#include "compile.hpp"
#include "numpy_out.hpp"
#include "frame_parts.hpp"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
using OutBool = nb::ndarray<nb::numpy, bool, nb::ndim<1>>;
using OutU64Matrix = nb::ndarray<nb::numpy, uint64_t, nb::ndim<2>>;
using Strict64 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::object ints(std::vector<int64_t>&& values) { return numpy_array<int64_t>(std::move(values)); }

void* allocate(size_t bytes, bool zeroed) {
    void* p = zeroed ? std::calloc(bytes ? bytes : 1, 1) : std::malloc(bytes ? bytes : 1);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

// np.zeros((rows, cols), dtype=np.uint64).
nb::object zeros_u64(size_t rows, size_t cols) {
    nb::object fresh = numpy_fresh<uint64_t>(rows, cols, true);
    if (!fresh.is_none()) return fresh;
    void* p = allocate(rows * cols * sizeof(uint64_t), true);
    nb::capsule owner(p, [](void* q) noexcept { std::free(q); });
    return OutU64Matrix(static_cast<uint64_t*>(p), {rows, cols}, owner).cast();
}

// np.zeros(n, dtype=np.int64), or np.empty with zeroed false.
nb::object vector_i64(size_t n, bool zeroed) {
    nb::object fresh = numpy_fresh<int64_t>(n, 0, zeroed);
    if (!fresh.is_none()) return fresh;
    void* p = allocate(n * sizeof(int64_t), zeroed);
    nb::capsule owner(p, [](void* q) noexcept { std::free(q); });
    return OutInt64(static_cast<int64_t*>(p), {n}, owner).cast();
}

// An int64 C-contiguous vector as it is (what np.ascontiguousarray(x, dtype=np.int64) gives back).
bool strict(nb::handle value, Strict64& out) { return nb::try_cast(value, out, false); }

// PackedTargets.__init__'s arrays, (offsets, rows, coefs, consts, zero_flip), or None where its
// Python code converts or raises.
nb::object targets(nb::handle linear, int64_t num_columns) {
    if (num_columns < 0) return nb::none();
    nb::object zero_flip = vector_i64(static_cast<size_t>(num_columns), true);
    if (linear.is_none())
        return nb::make_tuple(vector_i64(1, true), vector_i64(0, true), vector_i64(0, true), vector_i64(0, true),
                              zero_flip);
    if (!PyTuple_CheckExact(linear.ptr()) || PyTuple_GET_SIZE(linear.ptr()) != 5) return nb::none();
    Strict64 parts[5];
    for (Py_ssize_t i = 0; i < 5; ++i)
        if (!strict(PyTuple_GET_ITEM(linear.ptr(), i), parts[i])) return nb::none();
    const Strict64& cols = parts[4];
    if (cols.shape(0) != static_cast<size_t>(num_columns)) return nb::none();
    for (int64_t c = 0; c < num_columns; ++c)
        if (cols.data()[c] != c) return nb::none();
    return nb::make_tuple(nb::borrow(PyTuple_GET_ITEM(linear.ptr(), 0)), nb::borrow(PyTuple_GET_ITEM(linear.ptr(), 1)),
                          nb::borrow(PyTuple_GET_ITEM(linear.ptr(), 2)), nb::borrow(PyTuple_GET_ITEM(linear.ptr(), 3)),
                          zero_flip);
}

// Bounds lo <= rate <= hi of frame_packed._expected_events_per_shot on (modes, log_q), whatever
// rounding NumPy's expm1 and sum make, or false where they are not at hand: arrays of other
// dtypes or lengths, per-shot noise (whose rate reads the cdf), or a log_q that is not finite and
// at most 0.  With x = log_q <= 0 a geometric gate fires with probability 1 - e**x, between
// -x / (1 - x) and -x; always-firing gates add exactly 1, other modes 0.  The margin covers the
// rounding of NumPy's terms and sums, and of the bounds' own, for any number of gates below 10**9.
bool rate_bounds(nb::handle modes, nb::handle log_q, double& lo, double& hi) {
    nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> m;
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> l;
    if (!nb::try_cast(modes, m, false) || !nb::try_cast(log_q, l, false)) return false;
    const size_t count = m.shape(0);
    if (l.shape(0) != count || count >= 1000000000) return false;
    lo = hi = 0.0;
    for (size_t k = 0; k < count; ++k) {
        const int64_t mode = m.data()[k];
        if (mode == 2) {            // _NOISE_GEOMETRIC
            const double x = l.data()[k];
            if (!(x <= 0.0) || !(x >= -std::numeric_limits<double>::max())) return false;
            lo += -x / (1.0 - x);
            hi += -x;
        } else if (mode == 1) {     // _NOISE_ALWAYS
            lo += 1.0;
            hi += 1.0;
        } else if (mode == 3) {     // _NOISE_PER_SHOT
            return false;
        }
    }
    lo *= 1.0 - 1e-6;
    hi *= 1.0 + 1e-6;
    return true;
}

// False where packing_pays is false (`kept`, when not -1, is its memoised answer), None where
// the Python set-up must run (lengths that do not match, targets it converts or refuses), else
// (pays, layout, buffers, targets): PackedFrameShots' `layout` tuple, its buffers (xl, zl,
// fill_lo, xh, zh, fill_hi, events, order, starts) or None for zero shots, and the arrays of
// PackedTargets for the detectors and the observables (None when `program` was None).
nb::object packed_frame_setup(PartsInt64 op, PartsInt64 zf, PartsBool z_live0, PartsInt64 pa, int64_t z_a,
                              int64_t n_qudits, int64_t num_records, int64_t num_noise, int64_t shots, int64_t block,
                              int64_t q, double rate, double events_per_op, int64_t kept, int64_t super_block_bytes,
                              int64_t super_block_shots, int64_t event_cap, int64_t piece_bytes, bool with_targets,
                              nb::handle linear_detectors, int64_t num_detectors, nb::handle linear_observables,
                              int64_t num_observables, bool bounded, nb::handle modes, nb::handle log_q) {
    const size_t count = op.shape(0);
    if (zf.shape(0) != count || pa.shape(0) != count || (q != 2 && q != 3) || n_qudits < 0 || num_records < 0
        || num_noise < 0 || shots < 0 || block < 1)
        return nb::none();
    // `bounded` asks for bounds of the rate in its place (see rate_bounds): the answer where they
    // decide it as the rate would, else the string "rate", for a call with the rate.
    double lo = 0.0, hi = 0.0;
    if (bounded && !rate_bounds(modes, log_q, lo, hi)) return nb::str("rate");
    if (kept == 0) return nb::make_tuple(false, nb::none(), nb::none(), nb::none());
    auto is_fill_op = [&](size_t i, int64_t o) {
        return o == 15 || ((o == 14 || o == 16) && (zf.data()[i] & z_a) != 0);
    };
    size_t noise_draws = 0;
    int64_t num_slots = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = op.data()[i];
        noise_draws += o == 17 || o == 18;
        num_slots += is_fill_op(i, o);
    }
    bool pays;
    if (kept >= 0) {
        pays = kept != 0;
    } else {
        const size_t other = count - noise_draws;
        // Python's float * int: `other` converts exactly (it is below 2**53).
        const double limit = events_per_op * static_cast<double>(other);
        if (!bounded) {
            pays = rate <= limit;
        } else if (hi <= limit) {
            pays = true;
        } else if (lo > limit) {
            pays = false;
        } else {
            return nb::str("rate");
        }
    }
    if (!pays) return nb::make_tuple(false, nb::none(), nb::none(), nb::none());
    // The sizes first, from a count of the fill slots: a call whose bounds of the rate do not
    // decide the super-block asks for the rate before it makes anything.
    for (size_t i = 0; i < z_live0.shape(0); ++i) num_slots += z_live0.data()[i] ? 1 : 0;
    const int64_t planes = q == 2 ? 1 : 2;
    const int64_t bits = planes * (2 * n_qudits + num_slots);
    int64_t shots_fit = super_block_bytes * 8 / (bits > 1 ? bits : 1);
    if (shots_fit < 1) shots_fit = 1;
    // _make_layout: shots_fit lowered to int(cap / (2 * rate)) where that is below it, then the
    // super-block, both non-decreasing in the quotient.
    auto capped_fit = [shots_fit](double fit) { return fit < static_cast<double>(shots_fit) ? static_cast<int64_t>(fit) : shots_fit; };
    auto super_block_of = [&](int64_t fit_shots) {
        const int64_t capped = (fit_shots < super_block_shots ? fit_shots : super_block_shots) / block * block;
        return block > capped ? block : capped;
    };
    int64_t super_block;
    if (bounded && hi > 0) {
        // Every rate in [lo, hi] has its quotient in [cap / (2 * hi), cap / (2 * lo)] (correctly
        // rounded division is monotonic), so where both ends give one super-block, so does the rate.
        const double fit_lo = static_cast<double>(event_cap) / (2 * hi);
        const double fit_hi = static_cast<double>(event_cap) / (2 * lo);
        if (!(lo > 0) || !(fit_hi <= std::numeric_limits<double>::max())) return nb::str("rate");
        super_block = super_block_of(capped_fit(fit_lo));
        if (super_block != super_block_of(capped_fit(fit_hi))) return nb::str("rate");
    } else {
        if (!bounded && rate > 0) {
            // An infinite quotient (a rate below event_cap / (2 * DBL_MAX), about 7.3e-304 for sdim's cap of
            // 2**18) leaves shots_fit as it is, as in _make_layout.
            shots_fit = capped_fit(static_cast<double>(event_cap) / (2 * rate));
        }
        super_block = super_block_of(shots_fit);
    }
    const int64_t record_bits = planes * num_records;
    const int64_t piece_fit = piece_bytes * 8 / (record_bits > 1 ? record_bits : 1);
    const int64_t piece_blocks = piece_fit / super_block * super_block;
    const int64_t piece = super_block > piece_blocks ? super_block : piece_blocks;
    nb::object target_arrays = nb::none();
    if (with_targets) {
        nb::object detectors = targets(linear_detectors, num_detectors);
        if (detectors.is_none()) return nb::none();
        nb::object observables = targets(linear_observables, num_observables);
        if (observables.is_none()) return nb::none();
        target_arrays = nb::make_tuple(detectors, observables);
    }
    // _make_layout: the draw list (as native packed_layout makes it), then the sizes.
    std::vector<int64_t> live, live_slots, fill_slot(count, -1), draw_arg, draw_op;
    for (size_t i = 0; i < z_live0.shape(0); ++i)
        if (z_live0.data()[i]) live.push_back(static_cast<int64_t>(i));
    const int64_t num_live = static_cast<int64_t>(live.size());
    int64_t slot = num_live;
    const size_t drawn = static_cast<size_t>(num_slots) + noise_draws;
    if (num_live > num_slots) return nb::none();
    auto* fill = static_cast<bool*>(allocate(drawn, false));
    nb::capsule fill_owner(fill, [](void* p) noexcept { std::free(p); });
    draw_arg.reserve(drawn);
    draw_op.reserve(drawn);
    for (int64_t j = 0; j < num_live; ++j) {
        live_slots.push_back(j);
        fill[j] = true;
        draw_arg.push_back(j);
        draw_op.push_back(0);
    }
    size_t k = live.size();
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = op.data()[i];
        const bool is_fill = is_fill_op(i, o);
        if (!is_fill && o != 17 && o != 18) continue;
        // Target conversion can run Python between counting and emission.
        if (k >= drawn) return nb::none();
        if (is_fill) fill_slot[i] = slot++;
        fill[k++] = is_fill;
        draw_arg.push_back(is_fill ? fill_slot[i] : pa.data()[i]);
        draw_op.push_back(static_cast<int64_t>(i));
    }
    if (k != drawn || slot != num_slots) return nb::none();
    nb::object draw_fill = numpy_wrap<bool>(fill, drawn, 0, fill_owner);
    nb::object layout = nb::make_tuple(ints(std::move(live)), ints(std::move(live_slots)), ints(std::move(fill_slot)),
                                       draw_fill, ints(std::move(draw_arg)), ints(std::move(draw_op)),
                                       nb::int_(super_block), nb::int_(event_cap), nb::int_(piece),
                                       nb::int_(num_slots));
    nb::object buffers = nb::none();
    if (shots) {
        // Rounding a count within 63 of 2**63 - 1 up to whole words would overflow int64; the
        // buffers stop at a super-block anyway.
        const int64_t rounded = shots < super_block ? (shots + 63) / 64 * 64 : super_block;
        const size_t words = static_cast<size_t>((super_block < rounded ? super_block : rounded) / 64);
        const size_t nq = static_cast<size_t>(n_qudits);
        const size_t slots = static_cast<size_t>(num_slots);
        // frame_packed._event_scratch: a gate draws at most one event per shot of a super-block.
        const int64_t span = super_block < shots ? super_block : shots;
        const int64_t full = event_cap + block;
        const size_t scratch = static_cast<size_t>(
            num_noise == 0 ? 0 : (span > full / num_noise ? full : (num_noise * span < full ? num_noise * span : full)));
        buffers = nb::make_tuple(zeros_u64(nq, words), zeros_u64(nq, words), zeros_u64(slots, words),
                                 q == 3 ? zeros_u64(nq, words) : zeros_u64(1, 1),
                                 q == 3 ? zeros_u64(nq, words) : zeros_u64(1, 1),
                                 q == 3 ? zeros_u64(slots, words) : zeros_u64(1, 1), vector_i64(scratch, false),
                                 vector_i64(scratch, false), vector_i64(static_cast<size_t>(num_noise) + 1, true));
    }
    return nb::make_tuple(true, layout, buffers, target_arrays);
}

}  // namespace

void bind_frame_packed_setup(nb::module_& m) {
    m.def("packed_frame_setup", &packed_frame_setup, "op"_a.noconvert(), "zf"_a.noconvert(), "z_live0"_a.noconvert(),
          "pa"_a.noconvert(), "z_a"_a, "n_qudits"_a, "num_records"_a, "num_noise"_a, "shots"_a, "block"_a, "q"_a,
          "rate"_a, "events_per_op"_a, "kept"_a, "super_block_bytes"_a, "super_block_shots"_a, "event_cap"_a,
          "piece_bytes"_a, "with_targets"_a, "linear_detectors"_a.none(), "num_detectors"_a,
          "linear_observables"_a.none(), "num_observables"_a, "bounded"_a = false, "modes"_a.none() = nb::none(),
          "log_q"_a.none() = nb::none());
}

}  // namespace sdim_native
