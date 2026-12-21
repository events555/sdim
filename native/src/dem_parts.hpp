// The passes of sdim.dem._compile on a circuit held as an _OperationStore, each bound on its own
// (first_call.cpp, dem_core.cpp, dem_build.cpp) and run one after the other by dem_compile_store
// (dem_fused.cpp) in one call.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <vector>

namespace sdim_native {

using DemInt64 = nanobind::ndarray<const int64_t, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;
using DemBool = nanobind::ndarray<const bool, nanobind::ndim<1>, nanobind::c_contig, nanobind::device::cpu>;

// A read-only int64 buffer: what the passes below read from an array, with no array made.
struct I64Span {
    const int64_t* p = nullptr;
    size_t n = 0;
};
inline I64Span span(const DemInt64& a) { return {a.data(), a.shape(0)}; }
inline I64Span span(const std::vector<int64_t>& v) { return {v.data(), v.size()}; }

nanobind::object store_columns(nanobind::list blocks, Py_ssize_t count, std::vector<int64_t>& ends,
                               std::vector<int64_t>& gate_ids, std::vector<int64_t>& kinds,
                               std::vector<int64_t>& qudits, std::vector<int64_t>& targets, bool plain_only);

nanobind::object mechanisms_core(nanobind::handle cls, nanobind::handle class_names, int64_t d, bool merge,
                                 nanobind::handle codes, nanobind::handle channels, nanobind::handle ir,
                                 nanobind::handle q0, nanobind::handle q1, nanobind::handle prob, nanobind::handle pi,
                                 I64Span probe_start, I64Span ptr, I64Span tgt, I64Span val);

// store_ir's results (see first_call.cpp): IR rows (4 per row), noise columns, detector positions.
struct StoreIr {
    std::vector<int64_t> ir, noise_kind, noise_mode, detector_at, detector_seen;
    std::vector<double> noise_log_q;
    // With a table_row callback: the table offset and size of each noise row (-1 and 0 off a table).
    std::vector<int64_t> noise_table_offset, noise_table_size;
    int64_t measured = 0;
};
// Fused frame preparation returns just the gate ids in StoreIr::ir and reads
// the remaining columns directly from scratch. Only MUL uses a scalar.
struct FrameOperands {
    std::vector<int64_t> qudit, target, scalar;
};
// store_ir without making arrays; false where store_ir returns None.  A None probability_mode
// leaves the mode columns 0 (callers that do not read them).  A table_row other than a null handle
// or None reads the pauli_probs noise gates. Only the stock reader can reuse equal rows.
bool store_ir_core(I64Span ends, I64Span gate_ids, I64Span kinds, PyObject* params, I64Span qudits, I64Span targets,
                   int64_t num_qudits, nanobind::handle dimension, nanobind::handle probability_mode, StoreIr& out,
                   bool tables_unread = false, nanobind::handle table_row = nanobind::handle(),
                   bool reuse_table_rows = false, FrameOperands* frame = nullptr);

// store_terms's results.
struct StoreTerms {
    int64_t n_det = 0, n_obs = 0;
    nanobind::list det_labels, obs_labels;
    std::vector<int64_t> recs, tgts, coefs;
    nanobind::object error;
};
bool store_terms_core(I64Span ends, I64Span gate_ids, PyObject* params, I64Span detector_at, I64Span detector_seen,
                      nanobind::handle resolve, StoreTerms& out);

// split_noise_fields's results: status 0 (ok), 1 (a qudit outside the circuit: "bad").
struct NoiseSplit {
    std::vector<int64_t> noise_at, ir_index, kept_before;
};
int split_noise_core(const int64_t* gid, const int64_t* qudit, const int64_t* target, const bool* qudit_none,
                     const bool* target_none, size_t n, int64_t n_qudits, NoiseSplit& out, std::vector<bool>* keep);

// dem_prep's results; error 0 (None), 1 ("index", e1) or 2 ("twice", e1, e2, e3).
struct DemPrep {
    std::vector<int64_t> qb, mul_a, mul_inv, rec_of_op;
    int64_t n_recs = 0;
    int error = 0;
    int64_t e1 = 0, e2 = 0, e3 = 0;
};
bool dem_prep_core(I64Span gid, I64Span qa, I64Span qb, I64Span scalar, int64_t n_qudits, int64_t d, DemPrep& out);

// dem_responses's results: status -1 (None), 0 (ok: the four vectors), 1 (error: an error tuple).
struct DemResponses {
    std::vector<int64_t> probe_start, ptr, tgt, val;
    nanobind::object error;
};
int dem_responses_core(I64Span gid, I64Span qa, I64Span qb, I64Span mul_a, I64Span mul_inv, I64Span rec_of_op,
                       I64Span rptr, I64Span rtgt, I64Span rcoef, I64Span codes, I64Span q0, I64Span q1,
                       I64Span gate_op, I64Span probe_count, I64Span probe_qudit_table, I64Span probe_kind_table,
                       I64Span code_two_qudit, int64_t d, int64_t n_qudits, DemResponses& out);

// When supplied to noise_rows_core, holds the codes, qudits and gate positions of each
// row. The tuple's last column is then None instead of a list of gate positions.
struct NoiseRowInts {
    std::vector<int64_t> codes, q0, q1, gate;
};
// class_rows: None, or sdim.dem._class_rows(d) to read gates of class keys as well (see rows_of).
nanobind::object noise_rows_core(I64Span gid, I64Span q0s, I64Span q1s, I64Span block_of, PyObject* block_params,
                                 I64Span ir_indices, int64_t n1_id, int64_t n_qudits, double den1, double den2,
                                 double den4, NoiseRowInts* ints, PyObject* class_rows = nullptr);

nanobind::object store_ir(DemInt64 ends, DemInt64 gate_ids, DemInt64 kinds, nanobind::list params, DemInt64 qudits,
                          DemInt64 targets, int64_t num_qudits, nanobind::handle dimension,
                          nanobind::handle probability_mode, nanobind::handle table_row, bool reuse_table_rows);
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
