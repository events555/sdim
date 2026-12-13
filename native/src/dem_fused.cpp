// sdim.dem._compile on a circuit held as an _OperationStore in one call: the passes of
// dem_parts.hpp one after the other, with the array steps between them that _compile does in
// NumPy (the fields of the store, the split of the noise gates, the incidence of the records).
#include "compile.hpp"
#include "dem_parts.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

DemInt64 view(const std::vector<int64_t>& values) { return DemInt64(values.data(), {values.size()}); }

DemInt64 as_view(nb::handle array) { return nb::cast<DemInt64>(array); }

bool is_str(nb::handle item) { return PyUnicode_Check(item.ptr()); }

// The unit-fault responses of `_compile` (its arguments of _Compiled after the dimension) for the
// store's block arrays, or None where `_compile` would take another path or raise: nothing here
// raises an error of its own, so the caller then runs `_compile`'s own steps, which raise theirs in
// their order.  The noise gates are read from the store (noise_rows_arrays), the IR of the other
// gates is the store's (store_ir) without them, and the detectors take the cached terms of
// `resolve` (store_terms).
nb::object dem_compile_store(DemInt64 ends, DemInt64 gate_ids, DemInt64 kinds, nb::list params, DemInt64 qudits,
                             DemInt64 targets, int64_t n_qudits, nb::handle dimension, int64_t d,
                             nb::handle probability_mode, nb::handle resolve, int64_t n1_id, double den1,
                             double den2, double den4, DemInt64 probe_count, DemInt64 probe_qudit,
                             DemInt64 probe_kind, DemInt64 code_two_qudit) {
    const size_t blocks = ends.shape(0);
    const size_t count = qudits.shape(0);
    if (gate_ids.shape(0) != blocks || kinds.shape(0) != blocks || targets.shape(0) != count ||
        static_cast<size_t>(PyList_GET_SIZE(params.ptr())) != blocks)
        return nb::none();
    // _OperationStore.fields.
    int64_t last = 0;
    for (size_t b = 0; b < blocks; ++b) {
        if (ends.data()[b] < last) return nb::none();
        last = ends.data()[b];
    }
    if (static_cast<size_t>(last) != count) return nb::none();
    std::vector<int64_t> gid(count);
    std::unique_ptr<bool[]> none(new bool[2 * count + 1]);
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
    nb::object split = split_noise_fields(view(gid), qudits, targets, DemBool(none.get(), {count}),
                                          DemBool(none.get() + count, {count}), n_qudits);
    if (split.is_none() || is_str(split[0])) return nb::none();
    DemInt64 noise_at = as_view(split[1]);
    nb::object ir_index_obj = split[2];
    DemInt64 ir_index = as_view(ir_index_obj);
    nb::object kept_before = split[3];
    const size_t n_noise = noise_at.shape(0);
    std::vector<int64_t> noise_gid(n_noise), noise_q(n_noise), noise_t(n_noise), block_of(n_noise);
    for (size_t k = 0; k < n_noise; ++k) {
        const int64_t at = noise_at.data()[k];
        noise_gid[k] = gid[static_cast<size_t>(at)];
        noise_q[k] = qudits.data()[at];
        noise_t[k] = targets.data()[at];
        block_of[k] = std::upper_bound(ends.data(), ends.data() + blocks, at) - ends.data();
    }
    nb::object rows = noise_rows_arrays(view(noise_gid), view(noise_q), view(noise_t), view(block_of), params,
                                        ir_index, n1_id, n_qudits, den1, den2, den4);
    if (rows.is_none()) return nb::none();
    nb::object ir = store_ir(ends, gate_ids, kinds, params, qudits, targets, n_qudits, dimension, probability_mode);
    if (ir.is_none()) return nb::none();
    nb::object terms = store_terms(ends, gate_ids, params, as_view(ir[4]), as_view(ir[5]), resolve);
    if (terms.is_none() || !terms[7].is_none()) return nb::none();

    // The IR rows of the gates other than noise gates.
    auto ir_rows = nb::cast<nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(ir[0]);
    const size_t n_rows = ir_rows.shape(0);
    std::vector<char> drop(n_rows, 0);
    for (size_t k = 0; k < n_noise; ++k) {
        const int64_t r = ir_index.data()[k];
        if (r < 0 || static_cast<size_t>(r) >= n_rows) return nb::none();
        drop[static_cast<size_t>(r)] = 1;
    }
    std::vector<int64_t> op_gid, op_qa, op_qb, op_scalar;
    const size_t n_ops = n_rows - static_cast<size_t>(std::count(drop.begin(), drop.end(), 1));
    op_gid.reserve(n_ops);
    op_qa.reserve(n_ops);
    op_qb.reserve(n_ops);
    op_scalar.reserve(n_ops);
    for (size_t r = 0; r < n_rows; ++r) {
        if (drop[r]) continue;
        const int64_t* row = ir_rows.data() + 4 * r;
        op_gid.push_back(row[0]);
        op_qa.push_back(row[1]);
        op_qb.push_back(row[2]);
        op_scalar.push_back(row[3]);
    }
    nb::object prep = dem_prep(view(op_gid), view(op_qa), view(op_qb), view(op_scalar), n_qudits, d);
    if (prep.is_none() || !prep[5].is_none()) return nb::none();
    const int64_t n_recs = nb::cast<int64_t>(prep[4]);

    // The incidence: (record, target, coefficient) sorted by record and then target, stably.
    DemInt64 inc_rec = as_view(terms[4]), inc_tgt = as_view(terms[5]), inc_coef = as_view(terms[6]);
    const size_t n_inc = inc_rec.shape(0);
    if (inc_tgt.shape(0) != n_inc || inc_coef.shape(0) != n_inc) return nb::none();
    for (size_t k = 0; k < n_inc; ++k)
        if (inc_rec.data()[k] < 0 || inc_rec.data()[k] >= n_recs) return nb::none();
    std::vector<int64_t> order(n_inc);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        const int64_t ra = inc_rec.data()[a], rb = inc_rec.data()[b];
        return ra != rb ? ra < rb : inc_tgt.data()[a] < inc_tgt.data()[b];
    });
    std::vector<int64_t> rptr(static_cast<size_t>(n_recs) + 1, 0), rtgt(n_inc), rcoef(n_inc);
    for (size_t k = 0; k < n_inc; ++k) {
        ++rptr[static_cast<size_t>(inc_rec.data()[k]) + 1];
        rtgt[k] = inc_tgt.data()[order[k]];
        rcoef[k] = inc_coef.data()[order[k]];
    }
    for (size_t r = 0; r < static_cast<size_t>(n_recs); ++r) rptr[r + 1] += rptr[r];

    // The noise gates: their codes and qudits from the rows, each probed after the gate before it.
    std::vector<int64_t> codes(n_noise), q0(n_noise), q1(n_noise), gate_op(n_noise);
    PyObject* columns[4] = {nb::object(rows[5]).ptr(), nb::object(rows[2]).ptr(), nb::object(rows[3]).ptr(),
                            kept_before.ptr()};
    std::vector<int64_t>* outs[4] = {&codes, &q0, &q1, &gate_op};
    for (int c = 0; c < 4; ++c) {
        if (!PyList_CheckExact(columns[c]) || static_cast<size_t>(PyList_GET_SIZE(columns[c])) != n_noise)
            return nb::none();
        for (size_t k = 0; k < n_noise; ++k) {
            const long long v = PyLong_AsLongLong(PyList_GET_ITEM(columns[c], static_cast<Py_ssize_t>(k)));
            if (v == -1 && PyErr_Occurred()) throw nb::python_error();
            (*outs[c])[k] = c == 3 ? v - 1 : v;
        }
    }
    nb::object out = dem_responses(view(op_gid), view(op_qa), as_view(prep[0]), as_view(prep[1]), as_view(prep[2]),
                                   as_view(prep[3]), view(rptr), view(rtgt), view(rcoef), view(codes), view(q0),
                                   view(q1), view(gate_op), probe_count, probe_qudit, probe_kind, code_two_qudit, d,
                                   n_qudits);
    if (out.is_none() || is_str(out[0])) return nb::none();
    return nb::make_tuple(terms[0], terms[1], terms[2], terms[3], rows[0], rows[1], rows[5], rows[4], rows[2],
                          rows[3], rows[6], rows[7], rows[8], out[0], out[1], out[2], out[3]);
}

}  // namespace

void bind_dem_fused(nb::module_& m) {
    m.def("dem_compile_store", &dem_compile_store, "ends"_a.noconvert(), "gate_ids"_a.noconvert(),
          "kinds"_a.noconvert(), "params"_a, "qudits"_a.noconvert(), "targets"_a.noconvert(), "n_qudits"_a,
          "dimension"_a, "d"_a, "probability_mode"_a, "resolve"_a, "n1_id"_a, "den1"_a, "den2"_a, "den4"_a,
          "probe_count"_a.noconvert(), "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(),
          "code_two_qudit"_a.noconvert(),
          "The arguments of sdim.dem._Compiled after the dimension for a circuit held as a store, from its block "
          "arrays in one call, or None where sdim.dem._compile takes another path or raises.");
}

}  // namespace sdim_native
