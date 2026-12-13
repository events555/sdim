// The passes of sdim.dem._compile on a circuit held as an _OperationStore, each bound on its own
// (first_call.cpp, dem_core.cpp, dem_build.cpp) and run one after the other by dem_compile_store
// (dem_fused.cpp) in one call.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>

namespace sdim_native {

using DemInt64 = nanobind::ndarray<const int64_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using DemBool = nanobind::ndarray<const bool, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

nanobind::object store_ir(DemInt64 ends, DemInt64 gate_ids, DemInt64 kinds, nanobind::list params, DemInt64 qudits,
                          DemInt64 targets, int64_t num_qudits, nanobind::handle dimension,
                          nanobind::handle probability_mode);
nanobind::object store_terms(DemInt64 ends, DemInt64 gate_ids, nanobind::list params, DemInt64 detector_at,
                             DemInt64 detector_seen, nanobind::handle resolve);
nanobind::object split_noise_fields(DemInt64 gid, DemInt64 qudit, DemInt64 target, DemBool qudit_none,
                                    DemBool target_none, int64_t n_qudits);
nanobind::object noise_rows_arrays(DemInt64 gid, DemInt64 q0s, DemInt64 q1s, DemInt64 block_of,
                                   nanobind::handle block_params, DemInt64 ir_indices, int64_t n1_id,
                                   int64_t n_qudits, double den1, double den2, double den4);
nanobind::object dem_prep(DemInt64 gid, DemInt64 qa, DemInt64 qb, DemInt64 scalar, int64_t n_qudits, int64_t d);
nanobind::object dem_responses(DemInt64 gid, DemInt64 qa, DemInt64 qb, DemInt64 mul_a, DemInt64 mul_inv,
                               DemInt64 rec_of_op, DemInt64 rptr, DemInt64 rtgt, DemInt64 rcoef, DemInt64 codes,
                               DemInt64 q0, DemInt64 q1, DemInt64 gate_op, DemInt64 probe_count,
                               DemInt64 probe_qudit_table, DemInt64 probe_kind_table, DemInt64 code_two_qudit,
                               int64_t d, int64_t n_qudits);

}  // namespace sdim_native
