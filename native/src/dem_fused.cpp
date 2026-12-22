// sdim.dem._compile on a circuit held as an _OperationStore in one call: the passes of
// dem_parts.hpp one after the other, with the array steps between them that _compile does in
// NumPy (the fields of the store, the split of the noise gates, the incidence of the records).
#include "compile.hpp"
#include "numpy_out.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

nb::object n_det_obj(int64_t v) { return nb::int_(v); }

nb::object to_numpy(std::vector<int64_t>&& values) {
    return numpy_array<int64_t>(std::move(values));
}

// The working vectors of dem_compile_store (see scratch_lease.hpp); the passes' results that hold
// Python objects stay in the call, and borrow only their vectors from here.
struct FusedScratch {
    std::vector<int64_t> gid, noise_gid, noise_q, noise_t, block_of, op_gid, op_qa, op_qb, op_scalar, order, rptr,
        rtgt, rcoef, gate_op, recs, tgts, coefs;
    std::unique_ptr<bool[]> none;
    size_t none_size = 0;
    std::vector<char> drop;
    NoiseSplit split;
    NoiseRowInts row_ints;
    StoreIr ir;
    DemPrep prep;

    void trim() {
        trim_vectors(kScratchBound, gid, noise_gid, noise_q, noise_t, block_of, op_gid, op_qa, op_qb, op_scalar,
                     order, rptr, rtgt, rcoef, gate_op, recs, tgts, coefs, split.noise_at, split.ir_index,
                     split.kept_before, row_ints.codes, row_ints.q0, row_ints.q1, row_ints.gate, ir.ir,
                     ir.noise_kind, ir.noise_mode, ir.detector_at, ir.detector_seen, ir.noise_log_q, prep.qb,
                     prep.mul_a, prep.mul_inv, prep.rec_of_op, drop);
        if (none_size > kScratchBound) {
            none.reset();
            none_size = 0;
        }
    }
};

// Lends `a`'s vectors to `b` until it goes, which swaps them back.
struct Borrow {
    std::vector<int64_t>& a;
    std::vector<int64_t>& b;
    Borrow(std::vector<int64_t>& a_, std::vector<int64_t>& b_) : a(a_), b(b_) { a.swap(b); }
    ~Borrow() { a.swap(b); }
};

// The unit-fault responses of `_compile` (its arguments of _Compiled after the dimension) for the
// store's block arrays, or None where `_compile` would take another path or raise: nothing here
// raises an error of its own, so the caller then runs `_compile`'s own steps, which raise theirs in
// their order.  The noise gates are read from the store (noise_rows_arrays), the IR of the other
// gates is the store's (store_ir) without them, and the detectors take the cached terms of
// `resolve` (store_terms).
template <typename Column>
nb::object dem_compile_store(const Column& ends, const Column& gate_ids, const Column& kinds, nb::list params,
                             const Column& qudits, const Column& targets, int64_t n_qudits, nb::handle dimension,
                             int64_t d, nb::handle resolve,
                             int64_t n1_id, double den1,
                             double den2, double den4, DemInt64 probe_count, DemInt64 probe_qudit,
                             DemInt64 probe_kind, DemInt64 code_two_qudit, nb::handle class_rows,
                             nb::handle cls, nb::handle names, bool merge) {
    const size_t blocks = ends.size();
    const size_t count = qudits.size();
    if (gate_ids.size() != blocks || kinds.size() != blocks || targets.size() != count ||
        static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks)
        return nb::none();
    // _OperationStore.fields.
    int64_t last = 0;
    for (size_t b = 0; b < blocks; ++b) {
        if (ends.data()[b] < last) return nb::none();
        last = ends.data()[b];
    }
    if (static_cast<size_t>(last) != count) return nb::none();
    ScratchLease<FusedScratch> lease;
    FusedScratch& sc = *lease;
    std::vector<int64_t>& gid = sc.gid;
    gid.resize(count);
    // The qudit and target None flags, one after the other.
    if (sc.none_size < 2 * count + 1) {
        sc.none.reset(new bool[2 * count + 1]);
        sc.none_size = 2 * count + 1;
    }
    bool* none = sc.none.get();
    size_t start = 0;
    for (size_t b = 0; b < blocks; ++b) {
        const size_t end = static_cast<size_t>(ends.data()[b]);
        for (size_t i = start; i < end; ++i) {
            gid[i] = gate_ids.data()[b];
            none[i] = (kinds.data()[b] & 1) == 0;
            none[count + i] = (kinds.data()[b] & 2) == 0;
        }
        start = end;
    }
    // _store_split.
    NoiseSplit& split = sc.split;
    if (split_noise_core(gid.data(), qudits.data(), targets.data(), none, none + count, count, n_qudits,
                         split, nullptr) != 0)
        return nb::none();
    const std::vector<int64_t>& noise_at = split.noise_at;
    const std::vector<int64_t>& ir_index = split.ir_index;
    const size_t n_noise = noise_at.size();
    std::vector<int64_t>& noise_gid = sc.noise_gid;
    std::vector<int64_t>& noise_q = sc.noise_q;
    std::vector<int64_t>& noise_t = sc.noise_t;
    std::vector<int64_t>& block_of = sc.block_of;
    noise_gid.resize(n_noise);
    noise_q.resize(n_noise);
    noise_t.resize(n_noise);
    block_of.resize(n_noise);
    for (size_t k = 0; k < n_noise; ++k) {
        const int64_t at = noise_at[k];
        noise_gid[k] = gid[static_cast<size_t>(at)];
        noise_q[k] = qudits.data()[at];
        noise_t[k] = targets.data()[at];
        block_of[k] = std::upper_bound(ends.data(), ends.data() + blocks, at) - ends.data();
    }
    NoiseRowInts& row_ints = sc.row_ints;
    nb::object rows = noise_rows_core(span(noise_gid), span(noise_q), span(noise_t), span(block_of), params.ptr(),
                                      span(ir_index), n1_id, n_qudits, den1, den2, den4, &row_ints,
                                      class_rows.ptr());
    // One row per gate, or per subgroup of a gate of class keys (row_ints.gate holds each row's gate).
    if (rows.is_none() || row_ints.gate.size() != row_ints.codes.size()) return nb::none();
    // The DEM reads no noise modes, so none are computed.
    StoreIr& ir = sc.ir;
    // noise_rows_core has read every noise gate's params (a table of class keys included), and the noise
    // rows are dropped below.
    if (!store_ir_core(span(ends), span(gate_ids), span(kinds), params.ptr(), span(qudits), span(targets), n_qudits,
                       dimension, nb::none(), ir, true))
        return nb::none();
    StoreTerms terms;
    Borrow borrow_recs(sc.recs, terms.recs), borrow_tgts(sc.tgts, terms.tgts), borrow_coefs(sc.coefs, terms.coefs);
    if (!store_terms_core(span(ends), span(gate_ids), params.ptr(), span(ir.detector_at), span(ir.detector_seen),
                          resolve, terms) ||
        !terms.error.is_none())
        return nb::none();

    // The IR rows of the gates other than noise gates.
    const size_t n_rows = ir.ir.size() / 4;
    std::vector<char>& drop = sc.drop;
    drop.assign(n_rows, 0);
    for (size_t k = 0; k < n_noise; ++k) {
        const int64_t r = ir_index[k];
        if (r < 0 || static_cast<size_t>(r) >= n_rows) return nb::none();
        drop[static_cast<size_t>(r)] = 1;
    }
    std::vector<int64_t>& op_gid = sc.op_gid;
    std::vector<int64_t>& op_qa = sc.op_qa;
    std::vector<int64_t>& op_qb = sc.op_qb;
    std::vector<int64_t>& op_scalar = sc.op_scalar;
    op_gid.clear();
    op_qa.clear();
    op_qb.clear();
    op_scalar.clear();
    const size_t n_ops = n_rows - static_cast<size_t>(std::count(drop.begin(), drop.end(), 1));
    op_gid.reserve(n_ops);
    op_qa.reserve(n_ops);
    op_qb.reserve(n_ops);
    op_scalar.reserve(n_ops);
    for (size_t r = 0; r < n_rows; ++r) {
        if (drop[r]) continue;
        const int64_t* row = ir.ir.data() + 4 * r;
        op_gid.push_back(row[0]);
        op_qa.push_back(row[1]);
        op_qb.push_back(row[2]);
        op_scalar.push_back(row[3]);
    }
    DemPrep& prep = sc.prep;
    if (!dem_prep_core(span(op_gid), span(op_qa), span(op_qb), span(op_scalar), n_qudits, d, prep) || prep.error != 0)
        return nb::none();
    const int64_t n_recs = prep.n_recs;

    // The incidence: (record, target, coefficient) sorted by record and then target, stably.
    const std::vector<int64_t>& inc_rec = terms.recs;
    const std::vector<int64_t>& inc_tgt = terms.tgts;
    const std::vector<int64_t>& inc_coef = terms.coefs;
    const size_t n_inc = inc_rec.size();
    if (inc_tgt.size() != n_inc || inc_coef.size() != n_inc) return nb::none();
    for (size_t k = 0; k < n_inc; ++k)
        if (inc_rec[k] < 0 || inc_rec[k] >= n_recs) return nb::none();
    std::vector<int64_t>& order = sc.order;
    order.resize(n_inc);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        const int64_t ra = inc_rec[a], rb = inc_rec[b];
        return ra != rb ? ra < rb : inc_tgt[a] < inc_tgt[b];
    });
    std::vector<int64_t>& rptr = sc.rptr;
    std::vector<int64_t>& rtgt = sc.rtgt;
    std::vector<int64_t>& rcoef = sc.rcoef;
    rptr.assign(static_cast<size_t>(n_recs) + 1, 0);
    rtgt.resize(n_inc);
    rcoef.resize(n_inc);
    for (size_t k = 0; k < n_inc; ++k) {
        ++rptr[static_cast<size_t>(inc_rec[k]) + 1];
        rtgt[k] = inc_tgt[order[k]];
        rcoef[k] = inc_coef[order[k]];
    }
    for (size_t r = 0; r < static_cast<size_t>(n_recs); ++r) rptr[r + 1] += rptr[r];

    // The rows of the noise gates, each probed after the gate before the row's gate.
    std::vector<int64_t>& gate_op = sc.gate_op;
    const size_t n_noise_rows = row_ints.codes.size();
    gate_op.resize(n_noise_rows);
    for (size_t k = 0; k < n_noise_rows; ++k) {
        const int64_t g = row_ints.gate[k];
        if (g < 0 || static_cast<size_t>(g) >= n_noise) return nb::none();
        gate_op[k] = split.kept_before[static_cast<size_t>(g)] - 1;
    }
    DemResponses out;
    if (dem_responses_core(span(op_gid), span(op_qa), span(prep.qb), span(prep.mul_a), span(prep.mul_inv),
                           span(prep.rec_of_op), span(rptr), span(rtgt), span(rcoef), span(row_ints.codes),
                           span(row_ints.q0), span(row_ints.q1), span(gate_op), span(probe_count), span(probe_qudit),
                           span(probe_kind), span(code_two_qudit), d, n_qudits, out) != 0)
        return nb::none();
    if (!cls.is_none()) {
        nb::object mechanisms = mechanisms_core(cls, names, d, merge, rows[5], rows[4], rows[0], rows[2], rows[3],
                                                rows[6], rows[7], span(out.probe_start), span(out.ptr),
                                                span(out.tgt), span(out.val));
        if (!mechanisms.is_none())
            return nb::make_tuple(terms.n_det, terms.n_obs, terms.det_labels, terms.obs_labels, mechanisms);
    }
    return nb::make_tuple(n_det_obj(terms.n_det), n_det_obj(terms.n_obs), terms.det_labels, terms.obs_labels,
                          rows[0], rows[1], rows[5], rows[4], rows[2], rows[3], rows[6], rows[7], rows[8],
                          to_numpy(std::move(out.probe_start)), to_numpy(std::move(out.ptr)),
                          to_numpy(std::move(out.tgt)), to_numpy(std::move(out.val)));
}

// flat_columns for a store whose params are all plain, as store_columns reads blocks with
// plain_only: params lookup and table conversion can run user code, which a try must not. Else None.
nb::object plain_columns(nb::handle store, std::vector<int64_t>& ends, std::vector<int64_t>& ids,
                         std::vector<int64_t>& kinds, std::vector<int64_t>& qudits, std::vector<int64_t>& targets) {
    nb::object params = flat_columns(store, ends, ids, kinds, qudits, targets, true);
    for (Py_ssize_t b = 0; b < PyList_GET_SIZE(params.ptr()); ++b) {
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        PyObject* p = PyList_GET_ITEM(params.ptr(), b);
        while (PyDict_CheckExact(p) && PyDict_Next(p, &pos, &key, &value))
            if (!PyUnicode_CheckExact(key) || !plain_value(value)) return nb::none();
    }
    return params;
}

// blocks is an _OperationStore without odd rows and loops, or a list of tuples of calls.
nb::object dem_from_blocks(nb::handle blocks, int64_t n_qudits, nb::handle dimension, int64_t d, nb::handle resolve,
                           int64_t n1_id, double den1, double den2, double den4, DemInt64 probe_count,
                           DemInt64 probe_qudit, DemInt64 probe_kind, DemInt64 code_two_qudit, nb::handle class_rows,
                           nb::handle cls, nb::handle names, bool merge, DemBool forbidden) {
    std::vector<int64_t> ends, ids, kinds, qudits, targets;
    nb::object params = PyList_CheckExact(blocks.ptr())
        ? store_columns(nb::borrow<nb::list>(blocks), PyList_GET_SIZE(blocks.ptr()), ends, ids, kinds, qudits, targets, true)
        : plain_columns(blocks, ends, ids, kinds, qudits, targets);
    if (params.is_none()) return params;
    for (int64_t id : ids)
        if (static_cast<size_t>(id) >= forbidden.shape(0) || forbidden.data()[id]) return nb::none();
    return dem_compile_store(ends, ids, kinds, nb::borrow<nb::list>(params), qudits, targets, n_qudits, dimension,
                             d, resolve, n1_id, den1, den2, den4, probe_count, probe_qudit, probe_kind, code_two_qudit,
                             class_rows, cls, names, merge);
}

}  // namespace

void bind_dem_fused(nb::module_& m) {
    m.def("dem_from_blocks", &dem_from_blocks,
          "Fresh extraction from store blocks; defer forbidden gates to the usual Python error path.");
    m.def("dem_compile_store", &dem_compile_store<DemInt64>, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "params"_a, "qudits"_a.noconvert(), "targets"_a.noconvert(), "n_qudits"_a,
          "dimension"_a, "d"_a, "resolve"_a, "n1_id"_a, "den1"_a, "den2"_a, "den4"_a,
          "probe_count"_a.noconvert(), "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(),
          "code_two_qudit"_a.noconvert(), "class_rows"_a = nb::none(),
          "cls"_a = nb::none(), "names"_a = nb::none(), "merge"_a = true,
          "The arguments of sdim.dem._Compiled after the dimension for a circuit held as a store, from its block "
          "arrays in one call, or None where sdim.dem._compile takes another path or raises.");
}

}  // namespace sdim_native
