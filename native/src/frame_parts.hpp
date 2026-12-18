// The first-call passes of the frame samplers that frame_fused.cpp chains in one call: the runner
// program and the IR of a store (first_call.cpp) and the frame plan (frame_prep.cpp).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>

namespace sdim_native {

using PartsInt64 = nanobind::ndarray<const int64_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using PartsBool = nanobind::ndarray<const bool, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

nanobind::object store_runner_program(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, PartsInt64 qudits,
                                      PartsInt64 targets, int64_t n, int64_t d, PartsInt64 one_table,
                                      PartsInt64 two_table, PartsBool annotation_table, PartsBool pauli_table,
                                      PartsInt64 pauli_a, PartsInt64 pauli_b, int64_t skip_code);
nanobind::object store_ir(PartsInt64 ends, PartsInt64 gate_ids, PartsInt64 kinds, nanobind::list params,
                          PartsInt64 qudits, PartsInt64 targets, int64_t num_qudits, nanobind::handle dimension,
                          nanobind::handle probability_mode, nanobind::handle table_row);
nanobind::object prepare_frame(PartsInt64 gate_ids, PartsInt64 qudit, PartsInt64 target, PartsInt64 scalar,
                               PartsBool frame_table, PartsBool magic_table, PartsBool two_qudit_table,
                               int64_t max_rounds, int64_t n, int64_t d);
nanobind::object prepare_frame_rows(const int64_t* g, const int64_t* qudit, const int64_t* target,
                                    const int64_t* scalar, size_t stride, size_t count, PartsBool frame_table,
                                    PartsBool magic_table, PartsBool two_qudit_table, int64_t max_rounds, int64_t n,
                                    int64_t d, int64_t* gate_copy, bool* z_used);

}  // namespace sdim_native
