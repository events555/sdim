// The first part of Program._fused_reference (sdim/program.py) in one call: the checks, the runner
// program of the reference shot, the IR and the frame plan of a circuit held as a store, chained
// as the Python code chains them, with nothing in between that Python must see.
#include "compile.hpp"
#include "numpy_out.hpp"
#include "frame_parts.hpp"
#include "scratch_lease.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

// Columns 1-3 of the store IR, which frame_reference_prep passes on and does not return.
struct IrColumns {
    std::vector<int64_t> c1, c2, c3;
    void trim() { trim_vectors(kScratchBound, c1, c2, c3); }
};

using Int64Matrix = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

nb::object ints(std::vector<int64_t>&& values) { return numpy_array<int64_t>(std::move(values)); }

// From `_member(arrays[1], _NON_CLIFFORD_TABLE).any()` up to `native.prepare_frame`: None where
// _fused_reference returns None there, else (runner program, number of measuring operations, the
// store_ir tuple, the IR's gate ids, the prepare_frame tuple, whether the plan uses Z).  `n` and
// `d` are the initial tableau's, `dimension` the circuit's.
nb::object frame_reference_prep(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, nb::list params,
                                PartsInt64 qudits, PartsInt64 targets, int64_t n, int64_t d, nb::handle dimension,
                                nb::handle probability_mode, PartsBool non_clifford, PartsInt64 one_table,
                                PartsInt64 two_table, PartsBool annotation_table, PartsBool pauli_table,
                                PartsInt64 pauli_a, PartsInt64 pauli_b, int64_t skip_code, int64_t measure,
                                int64_t measure_x, int64_t reset, PartsBool frame_table,
                                PartsBool two_qudit_frame_table) {
    const size_t blocks = gate_ids.shape(0);
    const size_t table = non_clifford.shape(0);
    for (size_t b = 0; b < blocks; ++b) {
        const int64_t g = gate_ids.data()[b];
        if (g >= 0 && static_cast<uint64_t>(g) < table && non_clifford.data()[g]) return nb::none();
    }
    nb::object program = store_runner_program(ends, gate_ids, kinds, qudits, targets, n, d, one_table, two_table,
                                              annotation_table, pauli_table, pauli_a, pauli_b, skip_code);
    if (program.is_none()) return nb::none();
    Int64Matrix rows_of_program = nb::cast<Int64Matrix>(program);
    const size_t count = rows_of_program.shape(0);
    const int64_t* prog = rows_of_program.data();
    for (size_t i = 0; i < count; ++i)
        if (prog[5 * i] < 0) return nb::none();
    // _store_ir: an exact int dimension and number of qudits (n is the tableau's int).
    if (!PyLong_CheckExact(dimension.ptr())) return nb::none();
    nb::object fast = store_ir(ends, gate_ids, kinds, params, qudits, targets, n, dimension, probability_mode);
    if (fast.is_none()) return nb::none();
    // The most measurements of one qudit, as np.bincount(slots).max().
    std::vector<int64_t> per_qudit;
    int64_t measuring = 0, max_rounds = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t code = prog[5 * i];
        if (code != measure && code != measure_x && code != reset) continue;
        ++measuring;
        const int64_t slot = prog[5 * i + 1];
        if (slot < 0) throw nb::value_error("negative qudit in the runner program");
        if (static_cast<size_t>(slot) >= per_qudit.size()) per_qudit.resize(static_cast<size_t>(slot) + 1, 0);
        max_rounds = std::max(max_rounds, ++per_qudit[static_cast<size_t>(slot)]);
    }
    Int64Matrix ir = nb::cast<Int64Matrix>(nb::borrow<nb::tuple>(fast)[0]);
    const size_t m = ir.shape(0);
    if (ir.shape(1) != 4) throw nb::value_error("store_ir rows must have 4 columns");
    // Column 0 is returned; the others are kept per thread between calls.
    ScratchLease<IrColumns> lease;
    std::vector<int64_t> first(m);
    std::vector<int64_t>* columns[4] = {&first, &lease->c1, &lease->c2, &lease->c3};
    for (size_t c = 1; c < 4; ++c) columns[c]->resize(m);
    for (size_t i = 0; i < m; ++i)
        for (size_t c = 0; c < 4; ++c) (*columns[c])[i] = ir.data()[4 * i + c];
    const size_t shape[1] = {m};
    nb::object out = prepare_frame(PartsInt64(columns[0]->data(), 1, shape), PartsInt64(columns[1]->data(), 1, shape),
                                   PartsInt64(columns[2]->data(), 1, shape), PartsInt64(columns[3]->data(), 1, shape),
                                   frame_table, non_clifford, two_qudit_frame_table, max_rounds, n, d);
    if (out.is_none() || PyUnicode_Check(nb::borrow<nb::tuple>(out)[0].ptr())) return nb::none();
    // Whether the plan's frame kernel uses Z (_FrameStream's block size): zf.any() or z_live0.any().
    nb::tuple plan = nb::borrow<nb::tuple>(out);
    PartsInt64 zf = nb::cast<PartsInt64>(plan[5]);
    PartsBool z_live0 = nb::cast<PartsBool>(plan[6]);
    bool z_used = false;
    for (size_t i = 0; i < zf.shape(0) && !z_used; ++i) z_used = zf.data()[i] != 0;
    for (size_t i = 0; i < z_live0.shape(0) && !z_used; ++i) z_used = z_live0.data()[i];
    return nb::make_tuple(program, measuring, fast, ints(std::move(first)), out, z_used);
}

}  // namespace

void bind_frame_fused(nb::module_& m) {
    m.def("frame_reference_prep", &frame_reference_prep, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "params"_a, "qudits"_a.noconvert(), "targets"_a.noconvert(), "n"_a, "d"_a,
          "dimension"_a, "probability_mode"_a, "non_clifford"_a.noconvert(), "one_table"_a.noconvert(),
          "two_table"_a.noconvert(), "annotation_table"_a.noconvert(), "pauli_table"_a.noconvert(),
          "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip_code"_a, "measure"_a, "measure_x"_a, "reset"_a,
          "frame_table"_a.noconvert(), "two_qudit_frame_table"_a.noconvert());
}

}  // namespace sdim_native
