// The first-call passes of the frame samplers that frame_fused.cpp chains in one call: the runner
// program and the IR of a store (first_call.cpp) and the frame plan (frame_prep.cpp).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdim_native {

using PartsInt64 = nanobind::ndarray<const int64_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using PartsBool = nanobind::ndarray<const bool, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

nanobind::object store_runner_program(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, PartsInt64 qudits,
                                      PartsInt64 targets, int64_t n, int64_t d, PartsInt64 one_table,
                                      PartsInt64 two_table, PartsBool annotation_table, PartsBool pauli_table,
                                      PartsInt64 pauli_a, PartsInt64 pauli_b, int64_t skip_code);
// What frame_reference_prep reads of a runner program, scanned as store_runner_program_scan makes it:
// whether a row goes one at a time (code < 0), and of the rows with code measure, measure_x or reset,
// their number and the most of them on one qudit.
struct RunnerStats {
    int64_t measure = 0, measure_x = 0, reset = 0;
    bool negative = false;
    int64_t measuring = 0, max_rounds = 0;
    std::vector<int64_t> per_qudit;
};
nanobind::object store_runner_program_scan(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds,
                                           PartsInt64 qudits, PartsInt64 targets, int64_t n, int64_t d,
                                           PartsInt64 one_table, PartsInt64 two_table, PartsBool annotation_table,
                                           PartsBool pauli_table, PartsInt64 pauli_a, PartsInt64 pauli_b,
                                           int64_t skip_code, RunnerStats* stats);
nanobind::object store_ir(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, nanobind::list params,
                          PartsInt64 qudits, PartsInt64 targets, int64_t num_qudits, nanobind::handle dimension,
                          nanobind::handle probability_mode, nanobind::handle table_row, bool reuse_table_rows);
nanobind::object prepare_frame(PartsInt64 gate_ids, PartsInt64 qudit, PartsInt64 target, PartsInt64 scalar,
                               PartsBool frame_table, PartsBool magic_table, PartsBool two_qudit_table,
                               int64_t max_rounds, int64_t n, int64_t d);
struct FrameOperands;
nanobind::object prepare_frame_rows(const int64_t* g, const int64_t* qudit, const int64_t* target,
                                    const int64_t* scalar, size_t count, PartsBool frame_table,
                                    PartsBool magic_table, PartsBool two_qudit_table, int64_t max_rounds, int64_t n,
                                    int64_t d, bool* z_used, FrameOperands* owned = nullptr);

}  // namespace sdim_native
