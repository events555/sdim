// Set-up passes of the samplers: sdim.program._prepare_frame (with its _z_liveness kernel), the
// all-at-once part of sdim.tableau.tableau_runner.TableauRunner.compile, and the layout of
// sdim.dem._sample_plan.  Integer work and comparisons of doubles only (no arithmetic on them).  An error comes back as a tuple from which Python raises the message it always raised,
// and a case these passes leave to Python (a MUL factor without an inverse) returns None.
#include "compile.hpp"
#include "dem_parts.hpp"
#include "numpy_out.hpp"
#include "frame_parts.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstBoolVector = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutInt64 = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
using OutBool = nb::ndarray<nb::numpy, bool, nb::ndim<1>>;

template <typename T, typename Out>
nb::object to_numpy(std::vector<T>&& values) {
    return numpy_array<T>(std::move(values));
}

nb::object ints(std::vector<int64_t>&& v) { return to_numpy<int64_t, OutInt64>(std::move(v)); }

// std::vector<bool> is packed, so the bool output is built from a vector of uint8_t of 0 / 1.
nb::object bools(std::vector<uint8_t>&& values) { return numpy_bools(std::move(values)); }

bool in_table(const bool* table, size_t size, int64_t g) {
    return g >= 0 && static_cast<uint64_t>(g) < size && table[g];
}

// a^-1 mod q for 0 <= a < q, or -1 when gcd(a, q) != 1.
int64_t inverse_mod(int64_t a, int64_t d) {
    int64_t r0 = d, r1 = a, s0 = 0, s1 = 1;
    while (r1 != 0) {
        const int64_t q = r0 / r1;
        int64_t t = r0 - q * r1;
        r0 = r1;
        r1 = t;
        t = s0 - q * s1;
        s0 = s1;
        s1 = t;
    }
    if (r0 != 1) return -1;
    return ((s0 % d) + d) % d;
}

// prepare_frame's working vector that it does not return.
struct PrepScratch {
    std::vector<int64_t> rounds;
    void trim() { trim_vectors(kScratchBound, rounds); }
};

constexpr int64_t kZA = 1, kZB = 2;  // sdim.program._Z_A, _Z_B

// sdim.program._z_liveness, writing every flag (0 where it leaves one alone).
void z_liveness(size_t m, const int64_t* op, const int64_t* qa, const int64_t* qb, int64_t* flags,
                std::vector<uint8_t>& live) {
    for (size_t k = m; k-- > 0;) {
        const int64_t g = op[k], a = qa[k], b = qb[k];
        int64_t f = 0;
        if (g == 9 || g == 10) {
            if (live[a]) {
                f = kZA;
                live[b] = 1;
            }
        } else if (g == 11 || g == 12 || g == 18) {
            if (live[a]) f |= kZA;
            if (live[b]) f |= kZB;
        } else if (g == 7 || g == 8 || g == 17 || g == 22) {
            if (live[a]) f = kZA;
        } else if (g == 5 || g == 6) {
            if (live[a]) f = kZA;
            live[a] = 1;
        } else if (g == 13) {
            const uint8_t t = live[a];
            live[a] = live[b];
            live[b] = t;
            f = kZA | kZB;
        } else if (g == 14 || g == 16) {
            if (live[a]) f = kZA;
            live[a] = 0;
        } else if (g == 15) {
            live[a] = 1;
        }
        flags[k] = f;
    }
}

}  // namespace

// The arrays of _prepare_frame after its dimension checks, from the IR columns:
// (op, qa, qb, pa, pb, zf, z_live0, record_ops, record_qudit, record_round, measurement_rows,
// noise_ops), or the first error in _prepare_frame's order: ("magic", position, gate id),
// ("qudit" | "target", gate id, index) or ("rounds", qudit, its records).  None when a MUL factor
// has no inverse mod q, or q < 2. Only MUL rows need a scalar. For a plan, *z_used
// is set to zf.any() or z_live0.any() when requested.
nb::object prepare_frame_rows(const int64_t* g, const int64_t* qudit, const int64_t* target, const int64_t* scalar,
                              size_t count, PartsBool frame_table, PartsBool magic_table,
                              PartsBool two_qudit_table, int64_t max_rounds, int64_t n, int64_t d,
                              bool* z_used, FrameOperands* owned) {
    if (d < 2 || d >= (int64_t(1) << 31) || n < 0) return nb::none();
    const bool* frame = frame_table.data();
    const size_t frame_size = frame_table.shape(0);
    // One pass for the first T / T_INV (checked before anything else) and the sizes of the outputs.
    size_t m = 0, n_records = 0, n_measured = 0, n_noise = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = g[i];
        if (in_table(magic_table.data(), magic_table.shape(0), o))
            return nb::make_tuple("magic", static_cast<int64_t>(i), o);
        if (!in_table(frame, frame_size, o)) continue;
        ++m;
        n_records += o == 14 || o == 15 || o == 16;
        n_measured += o == 14 || o == 15;
        n_noise += o == 17 || o == 18;
    }
    // Every value of these is written below, so they start uninitialised.
    RawArray<int64_t> op(m), pa(m), pb(m), zf(m);
    // A full fused plan reads each private operand pair before replacing it.
    // Keep small copies and spare capacity in scratch, never in returned views.
    const bool reuse = owned && m == count && m > numpy_out_detail::kCopyBytes / sizeof(int64_t) &&
                       owned->qudit.capacity() == m && owned->target.capacity() == m;
    std::optional<RawArray<int64_t>> a_buffer, b_buffer;
    auto* qa = reuse ? owned->qudit.data() : a_buffer.emplace(m).data.get();
    auto* qb = reuse ? owned->target.data() : b_buffer.emplace(m).data.get();
    RawArray<int64_t> record_ops(n_records), record_qudit(n_records), record_round(n_records);
    RawArray<int64_t> measurement_rows(n_measured), noise_ops(n_noise);
    ScratchLease<PrepScratch> lease;
    std::vector<int64_t>& rounds = lease->rounds;
    rounds.assign(static_cast<size_t>(n), 0);
    // One pass for the rest. Its errors keep the order of the separate checks: the first qudit index
    // out of range, then the first target index, then the first record past max_rounds, then a MUL
    // factor without an inverse (None).
    const int64_t none = -1;
    int64_t target_error = none, round_error = none;
    bool no_inverse = false;
    size_t k = 0, row = 0, measured = 0, noise = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t o = g[i];
        if (!in_table(frame, frame_size, o)) continue;
        int64_t a = qudit[i], b = target[i];
        if (a < -n || a >= n) return nb::make_tuple("qudit", o, a);
        if (a < 0) a += n;
        if (in_table(two_qudit_table.data(), two_qudit_table.shape(0), o)) {
            if (b < -n || b >= n) {
                if (target_error == none) target_error = static_cast<int64_t>(k);
            } else if (b < 0) {
                b += n;
            }
        } else {
            b = a;
        }
        int64_t x = 0, y = 0;
        if (o == 14 || o == 15 || o == 16) {
            x = static_cast<int64_t>(row);
            record_ops[row] = static_cast<int64_t>(k);
            record_qudit[row] = a;
            const int64_t r = rounds[a]++;
            record_round[row] = r;
            if (r >= max_rounds && round_error == none) round_error = x;
            if (o != 16) measurement_rows[measured++] = x;
            ++row;
        } else if (o == 22) {
            const int64_t f = ((scalar[i] % d) + d) % d;
            const int64_t inv = inverse_mod(f, d);
            if (inv < 0) {
                no_inverse = true;
            } else {
                x = f;
                y = inv;
            }
        } else if (o == 17 || o == 18) {
            x = static_cast<int64_t>(noise);
            noise_ops[noise++] = static_cast<int64_t>(k);
        }
        op[k] = o;
        qa[k] = a;
        qb[k] = b;
        pa[k] = x;
        pb[k] = y;
        ++k;
    }
    if (target_error != none) return nb::make_tuple("target", op[target_error], qb[target_error]);
    if (round_error != none)
        return nb::make_tuple("rounds", record_qudit[round_error], rounds[record_qudit[round_error]]);
    if (no_inverse) return nb::none();
    std::vector<uint8_t> live(static_cast<size_t>(n), 0);
    z_liveness(m, op.data.get(), qa, qb, zf.data.get(), live);
    if (z_used) {
        bool used = false;
        for (size_t k = 0; k < m && !used; ++k) used = zf[k] != 0;
        for (size_t q = 0; q < live.size() && !used; ++q) used = live[q] != 0;
        *z_used = used;
    }
    auto out = [](RawArray<int64_t>& values, size_t size) { return numpy_array<int64_t>(std::move(values), size); };
    return nb::make_tuple(out(op, m), reuse ? ints(std::move(owned->qudit)) : out(*a_buffer, m),
                          reuse ? ints(std::move(owned->target)) : out(*b_buffer, m), out(pa, m), out(pb, m), out(zf, m),
                          bools(std::move(live)), out(record_ops, n_records), out(record_qudit, n_records),
                          out(record_round, n_records), out(measurement_rows, n_measured), out(noise_ops, n_noise));
}

nb::object prepare_frame(ConstInt64Vector gate_ids, ConstInt64Vector qudit, ConstInt64Vector target,
                         ConstInt64Vector scalar, ConstBoolVector frame_table, ConstBoolVector magic_table,
                         ConstBoolVector two_qudit_table, int64_t max_rounds, int64_t n, int64_t d) {
    const size_t count = gate_ids.shape(0);
    if (qudit.shape(0) != count || target.shape(0) != count || scalar.shape(0) != count) return nb::none();
    return prepare_frame_rows(gate_ids.data(), qudit.data(), target.data(), scalar.data(), count, frame_table,
                              magic_table, two_qudit_table, max_rounds, n, d, nullptr);
}

namespace {

// The all-at-once part of TableauRunner.compile: (code, q, t, a, b), with code -1
// where the operation goes one at a time. Both input forms use the same tables.
struct RunnerRows {
    int64_t n, d;
    const ConstInt64Vector &one_table, &two_table;
    const ConstBoolVector &annotation_table, &pauli_table;
    const ConstInt64Vector &pauli_a, &pauli_b;
    int64_t skip_code;

    bool valid() const {
        const size_t size = one_table.shape(0);
        return d > 0 && two_table.shape(0) == size && annotation_table.shape(0) == size &&
               pauli_table.shape(0) == size && pauli_a.shape(0) == size && pauli_b.shape(0) == size;
    }

    void encode(int64_t* row, int64_t g, int64_t qi, int64_t ti, bool qn, bool tn) const {
        row[0] = -1;
        if (g < 0 || static_cast<uint64_t>(g) >= one_table.shape(0)) return;
        const bool q_in = !qn && qi >= 0 && qi < n;
        const bool t_in = !tn && ti >= 0 && ti < n;
        if (one_table.data()[g] >= 0 && q_in && tn) {
            row[0] = one_table.data()[g];
            row[1] = qi;
            if (pauli_table.data()[g]) {
                row[3] = ((pauli_a.data()[g] % d) + d) % d;
                row[4] = ((pauli_b.data()[g] % d) + d) % d;
            }
        } else if (two_table.data()[g] >= 0 && q_in && t_in && qi != ti) {
            row[0] = two_table.data()[g];
            row[1] = qi;
            row[2] = ti;
        } else if (annotation_table.data()[g] && qn && tn) {
            row[0] = skip_code;
        }
    }
};

nb::object runner_codes(ConstInt64Vector gid, ConstInt64Vector q, ConstInt64Vector t, ConstBoolVector q_none,
                        ConstBoolVector no_target, int64_t n, int64_t d, ConstInt64Vector one_table,
                        ConstInt64Vector two_table, ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                        ConstInt64Vector pauli_a, ConstInt64Vector pauli_b, int64_t skip_code) {
    const RunnerRows rows{n, d, one_table, two_table, annotation_table, pauli_table, pauli_a, pauli_b, skip_code};
    const size_t count = gid.shape(0);
    if (!rows.valid() || q.shape(0) != count || t.shape(0) != count || q_none.shape(0) != count ||
        no_target.shape(0) != count)
        return nb::none();
    std::vector<int64_t> program(count * 5, 0);
    for (size_t i = 0; i < count; ++i)
        rows.encode(program.data() + 5 * i, gid.data()[i], q.data()[i], t.data()[i], q_none.data()[i],
                    no_target.data()[i]);
    return numpy_array<int64_t>(std::move(program), count, 5);
}

// Scan the five-column store program once instead of making separate masks for
// pending gates, measurements and noise. Pending rows need Python compilation.
nb::object store_runner_metadata(nb::ndarray<const int64_t, nb::shape<-1, 5>, nb::c_contig, nb::device::cpu> program,
                                 int64_t measure, int64_t measure_x, int64_t reset, int64_t noise) {
    nb::dict measured;
    bool has_noise = false;
    for (size_t i = 0; i < program.shape(0); ++i) {
        const int64_t code = program(i, 0);
        if (code < 0) return nb::none();
        if (code == measure || code == measure_x || code == reset)
            measured[nb::int_(i)] = nb::int_(program(i, 1));
        if (code == noise) has_noise = true;
    }
    return nb::make_tuple(measured, has_noise);
}

// A materialized list has to be read anew. Compile ordinary instructions directly,
// keeping the actual qudit objects rather than rebuilding them from the program.
nb::object list_runner_program(nb::list operations, nb::handle instruction, int64_t n, int64_t d,
                               ConstInt64Vector one_table, ConstInt64Vector two_table,
                               ConstBoolVector annotation_table, ConstBoolVector pauli_table,
                               ConstInt64Vector pauli_a, ConstInt64Vector pauli_b, int64_t skip_code,
                               int64_t measure, int64_t measure_x, int64_t reset, int64_t noise) {
    const RunnerRows rows{n, d, one_table, two_table, annotation_table, pauli_table, pauli_a, pauli_b, skip_code};
    if (!rows.valid()) return nb::none();
    static PyObject* gate = PyUnicode_InternFromString("gate_id");
    static PyObject* qudit = PyUnicode_InternFromString("qudit_index");
    static PyObject* target = PyUnicode_InternFromString("target_index");
    if (!gate || !qudit || !target) throw nb::python_error();
    const Py_ssize_t count = PyList_GET_SIZE(operations.ptr());
    std::vector<int64_t> program(static_cast<size_t>(count) * 5, 0);
    nb::dict measured;
    bool has_noise = false;
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (PyList_GET_SIZE(operations.ptr()) != count) return nb::none();
        nb::object op = nb::borrow(PyList_GET_ITEM(operations.ptr(), i));
        if (reinterpret_cast<PyObject*>(Py_TYPE(op.ptr())) != instruction.ptr()) return nb::none();
        nb::object g = nb::steal(PyObject_GetAttr(op.ptr(), gate));
        if (!g.is_valid()) throw nb::python_error();
        nb::object q = nb::steal(PyObject_GetAttr(op.ptr(), qudit));
        if (!q.is_valid()) throw nb::python_error();
        nb::object t = nb::steal(PyObject_GetAttr(op.ptr(), target));
        if (!t.is_valid()) throw nb::python_error();
        int64_t id, qi = 0, ti = 0;
        if (!instruction_int64(g.ptr(), id) || (!q.is_none() && !instruction_int64(q.ptr(), qi)) ||
            (!t.is_none() && !instruction_int64(t.ptr(), ti)))
            return nb::none();
        int64_t* row = program.data() + 5 * i;
        rows.encode(row, id, qi, ti, q.is_none(), t.is_none());
        const int64_t code = row[0];
        if (code < 0) return nb::none();
        if (code == measure || code == measure_x || code == reset) measured[nb::int_(i)] = q;
        if (code == noise) has_noise = true;
    }
    return nb::make_tuple(numpy_array<int64_t>(std::move(program), static_cast<size_t>(count), 5),
                          measured, has_noise);
}

// The arrays of _sample_plan before the pack is filled, for mechanism probabilities (no NaN), their
// numbers of generators and the generators' numbers of entries: (gen_ptr, ent_ptr, work, live,
// always, order, block_off, info (flat, two per binned mechanism), always_off, bin_ptr, bin_pmax),
// live in index order as the cost sums it.  None when the generators do not match the entries.
nb::object sample_layout(nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> mech_prob,
                         ConstInt64Vector n_gens, ConstInt64Vector sizes) {
    const size_t n_mech = mech_prob.shape(0), n_gen = sizes.shape(0);
    if (n_gens.shape(0) != n_mech) return nb::none();
    const double* p = mech_prob.data();
    std::vector<int64_t> gen_ptr(n_mech + 1, 0), ent_ptr(n_gen + 1, 0);
    for (size_t i = 0; i < n_mech; ++i) {
        if (n_gens.data()[i] < 0) return nb::none();
        gen_ptr[i + 1] = gen_ptr[i] + n_gens.data()[i];
    }
    if (static_cast<uint64_t>(gen_ptr[n_mech]) > n_gen) return nb::none();
    for (size_t g = 0; g < n_gen; ++g) ent_ptr[g + 1] = ent_ptr[g] + sizes.data()[g];
    std::vector<int64_t> work(n_mech), mech_ent(n_mech), live, always, keys;
    for (size_t i = 0; i < n_mech; ++i) {
        mech_ent[i] = ent_ptr[gen_ptr[i + 1]] - ent_ptr[gen_ptr[i]];
        work[i] = n_gens.data()[i] + mech_ent[i];
        if (mech_ent[i] > 0 && p[i] > 0.0 && p[i] < 1.0) live.push_back(static_cast<int64_t>(i));
        if (mech_ent[i] > 0 && p[i] >= 1.0) always.push_back(static_cast<int64_t>(i));
    }
    auto bits = [&](int64_t i) {
        int64_t b;
        std::memcpy(&b, &p[i], sizeof b);
        return b;
    };
    std::vector<int64_t> sorted(live);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int64_t a, int64_t b) { return (bits(a) >> 49) < (bits(b) >> 49); });
    const size_t n_live = sorted.size();
    std::vector<int64_t> order(sorted);
    order.insert(order.end(), always.begin(), always.end());
    std::vector<int64_t> block_off(order.size() + 1, 0);
    for (size_t k = 0; k < order.size(); ++k)
        block_off[k + 1] = block_off[k] + 1 + n_gens.data()[order[k]] + 2 * mech_ent[order[k]];
    std::vector<int64_t> info(2 * n_live), bin_ptr;
    std::vector<double> bin_pmax;
    for (size_t k = 0; k < n_live; ++k) {
        info[2 * k] = block_off[k];
        info[2 * k + 1] = bits(sorted[k]);
        const double pk = p[sorted[k]];
        if (k == 0 || (bits(sorted[k]) >> 49) != (bits(sorted[k - 1]) >> 49)) {
            bin_ptr.push_back(static_cast<int64_t>(k));
            bin_pmax.push_back(pk);
        } else if (pk > bin_pmax.back()) {
            bin_pmax.back() = pk;
        }
    }
    bin_ptr.push_back(static_cast<int64_t>(n_live));
    std::vector<int64_t> always_off(block_off.begin() + static_cast<std::ptrdiff_t>(n_live), block_off.end() - 1);
    nb::object pmax = to_numpy<double, nb::ndarray<nb::numpy, double, nb::ndim<1>>>(std::move(bin_pmax));
    return nb::make_tuple(ints(std::move(gen_ptr)), ints(std::move(ent_ptr)), ints(std::move(work)), ints(std::move(live)),
                          ints(std::move(always)), ints(std::move(order)), ints(std::move(block_off)),
                          ints(std::move(info)), ints(std::move(always_off)), ints(std::move(bin_ptr)), pmax);
}

}  // namespace

void bind_frame_prep(nb::module_& m) {
    m.def("prepare_frame", &prepare_frame, "gate_ids"_a.noconvert(), "qudit"_a.noconvert(), "target"_a.noconvert(),
          "scalar"_a.noconvert(), "frame_table"_a.noconvert(), "magic_table"_a.noconvert(),
          "two_qudit_table"_a.noconvert(), "max_rounds"_a, "n"_a, "d"_a);
    m.def("runner_codes", &runner_codes, "gid"_a.noconvert(), "q"_a.noconvert(), "t"_a.noconvert(),
          "q_none"_a.noconvert(), "no_target"_a.noconvert(), "n"_a, "d"_a, "one_table"_a.noconvert(),
          "two_table"_a.noconvert(), "annotation_table"_a.noconvert(), "pauli_table"_a.noconvert(),
          "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip_code"_a);
    m.def("store_runner_metadata", &store_runner_metadata, "program"_a.noconvert(), "measure"_a,
          "measure_x"_a, "reset"_a, "noise"_a);
    m.def("list_runner_program", &list_runner_program, "operations"_a, "instruction"_a, "n"_a, "d"_a,
          "one_table"_a.noconvert(), "two_table"_a.noconvert(), "annotation_table"_a.noconvert(),
          "pauli_table"_a.noconvert(), "pauli_a"_a.noconvert(), "pauli_b"_a.noconvert(), "skip"_a,
          "measure"_a, "measure_x"_a, "reset"_a, "noise"_a);
    m.def("sample_layout", &sample_layout, "mech_prob"_a.noconvert(), "n_gens"_a.noconvert(), "sizes"_a.noconvert());
}

}  // namespace sdim_native
