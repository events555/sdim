// The first part of Program._fused_reference (sdim/program.py) in one call: the checks, the runner
// program of the reference shot, the IR and the frame plan of a circuit held as a store, chained
// as the Python code chains them, with nothing in between that Python must see.
#include "compile.hpp"
#include "dem_parts.hpp"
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


// Only the plan reads the operands. The gate ids are returned to Python.
struct FusedScratch {
    StoreIr ir;
    FrameOperands operands;
    void trim() { trim_vectors(kScratchBound, ir.ir, operands.qudit, operands.target, operands.scalar); }
};

// From `_member(arrays[1], _NON_CLIFFORD_TABLE).any()` up to `native.prepare_frame`: None where
// _fused_reference returns None there, else (runner program, number of measuring operations, the
// store_ir tuple with None in place of its IR array, the IR's gate ids, the prepare_frame tuple,
// whether the plan uses Z).  `n` and `d` are the initial tableau's, `dimension` the circuit's.
// `table_row` is store_ir's (None: a pauli_probs noise gate gives None).  The runner program is
// scanned as it is made, and the IR rows are kept only for the plan.
nb::object frame_reference_prep(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, nb::list params,
                                PartsInt64 qudits, PartsInt64 targets, int64_t n, int64_t d, nb::handle dimension,
                                nb::handle probability_mode, PartsBool non_clifford, PartsInt64 one_table,
                                PartsInt64 two_table, PartsBool annotation_table, PartsBool pauli_table,
                                PartsInt64 pauli_a, PartsInt64 pauli_b, int64_t skip_code, int64_t measure,
                                int64_t measure_x, int64_t reset, PartsBool frame_table,
                                PartsBool two_qudit_frame_table, nb::handle table_row, bool reuse_table_rows) {
    const size_t blocks = gate_ids.shape(0);
    const size_t table = non_clifford.shape(0);
    for (size_t b = 0; b < blocks; ++b) {
        const int64_t g = gate_ids.data()[b];
        if (g >= 0 && static_cast<uint64_t>(g) < table && non_clifford.data()[g]) return nb::none();
    }
    RunnerStats stats;
    stats.measure = measure;
    stats.measure_x = measure_x;
    stats.reset = reset;
    nb::object program = store_runner_program_scan(ends, gate_ids, kinds, qudits, targets, n, d, one_table, two_table,
                                                   annotation_table, pauli_table, pauli_a, pauli_b, skip_code, &stats);
    if (program.is_none() || stats.negative) return nb::none();
    // _store_ir: an exact int dimension and number of qudits (n is the tableau's int).
    if (!PyLong_CheckExact(dimension.ptr())) return nb::none();
    ScratchLease<FusedScratch> lease;
    StoreIr& built = lease->ir;
    if (!store_ir_core(span(ends), span(gate_ids), span(kinds), params.ptr(), span(qudits), span(targets), n,
                       dimension, probability_mode, built, false, table_row, reuse_table_rows, &lease->operands))
        return nb::none();
    auto& operands = lease->operands;
    bool z_used = false;
    nb::object out = prepare_frame_rows(built.ir.data(), operands.qudit.data(), operands.target.data(),
                                        operands.scalar.data(), built.ir.size(), frame_table, non_clifford,
                                        two_qudit_frame_table, stats.max_rounds, n, d, &z_used, &operands);
    if (out.is_none() || PyUnicode_Check(nb::borrow<nb::tuple>(out)[0].ptr())) return nb::none();
    // store_ir's tuple (see first_call.cpp), its IR array left out.
    auto ints = [](std::vector<int64_t>& v) { return numpy_array<int64_t>(std::move(v)); };
    nb::object fast;
    if (table_row.is_valid() && !table_row.is_none())
        fast = nb::make_tuple(nb::none(), ints(built.noise_kind), ints(built.noise_mode),
                              numpy_array<double>(std::move(built.noise_log_q)), ints(built.detector_at),
                              ints(built.detector_seen), nb::int_(built.measured), ints(built.noise_table_offset),
                              ints(built.noise_table_size));
    else
        fast = nb::make_tuple(nb::none(), ints(built.noise_kind), ints(built.noise_mode),
                              numpy_array<double>(std::move(built.noise_log_q)), ints(built.detector_at),
                              ints(built.detector_seen), nb::int_(built.measured));
    // Don't retain space for skipped identities in the returned plan.
    if (built.ir.capacity() > built.ir.size()) built.ir.shrink_to_fit();
    return nb::make_tuple(program, stats.measuring, fast, ints(built.ir), out, z_used);
}

}  // namespace

void bind_frame_fused(nb::module_& m) {
    m.def("frame_reference_prep", &frame_reference_prep, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "params"_a, "qudits"_a.noconvert(), "targets"_a.noconvert(), "n"_a, "d"_a,
          "dimension"_a, "probability_mode"_a, "non_clifford"_a.noconvert(), "one_table"_a.noconvert(),
          "two_table"_a.noconvert(), "annotation_table"_a.noconvert(), "pauli_table"_a.noconvert(),
          "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip_code"_a, "measure"_a, "measure_x"_a, "reset"_a,
          "frame_table"_a.noconvert(), "two_qudit_frame_table"_a.noconvert(), "table_row"_a = nb::none(),
          "reuse_table_rows"_a = false);
}

}  // namespace sdim_native
