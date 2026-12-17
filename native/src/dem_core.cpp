// The array passes of sdim.dem._compile after Program._build_ir: the frame checks and MUL factors
// (dem_prep), the record rows of the detectors and observables (dem_incidence), and the unit-fault
// probes with their responses from the backward sweep of sdim.dem._backward_kernel (dem_responses).
// Integer arithmetic only, mod q < 2**31, so every product fits in int64 as in the numba kernel.
// An error is returned as a tuple that sdim.dem turns into the message it always raised, and
// anything these passes do not cover returns None, so the Python code does the work (and raises).
#include "compile.hpp"
#include "numpy_out.hpp"
#include "dem_parts.hpp"
#include "scratch_lease.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace sdim_native {
namespace {

using ConstInt64Vector = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutArray = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

constexpr int64_t kM = 14, kMX = 15, kReset = 16, kMul = 22;

nb::object to_numpy(std::vector<int64_t>&& values) {
    return numpy_array<int64_t>(std::move(values));
}

bool frame_gate(int64_t g) { return (g >= 5 && g <= 16) || g == kMul; }
bool two_qudit_gate(int64_t g) { return g >= 9 && g <= 13; }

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

// What _compile computes from the IR before _detector_coefficients: (qb, mul_a, mul_inv, rec_of_op,
// n_recs, error), error being None, ("index", qudit) or ("twice", op, gate id, qudit) as
// _frame_qudits raises them.  None when a MUL factor has no inverse (Python's pow raises).
}  // namespace

bool dem_prep_core(I64Span gid, I64Span qa, I64Span qb, I64Span scalar, int64_t n_qudits, int64_t d, DemPrep& out) {
    const size_t n = gid.n;
    if (d < 2 || d >= (int64_t(1) << 31) || qa.n != n || qb.n != n || scalar.n != n) return false;
    const int64_t* g = gid.p;
    const int64_t* a = qa.p;
    const int64_t* b = qb.p;
    const int64_t* s = scalar.p;
    std::vector<int64_t>& mul_a = out.mul_a;
    std::vector<int64_t>& mul_inv = out.mul_inv;
    std::vector<int64_t>& rec_of_op = out.rec_of_op;
    std::vector<int64_t>& qb2 = out.qb;
    mul_a.assign(n, 1);
    mul_inv.assign(n, 1);
    rec_of_op.assign(n, -1);
    qb2.assign(b, b + n);
    int64_t n_recs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (g[i] == kMul) {
            const int64_t f = ((s[i] % d) + d) % d;
            const int64_t inv = inverse_mod(f, d);
            if (inv < 0) return false;
            mul_a[i] = f;
            mul_inv[i] = inv;
        }
        if (g[i] == kM || g[i] == kMX) rec_of_op[i] = n_recs++;
    }
    // _frame_qudits: the range check first, over every frame op, two-qudit target and Pauli.
    bool any = false;
    int64_t lo = 0, hi = 0;
    auto see = [&](int64_t q) {
        if (!any) {
            lo = hi = q;
            any = true;
        } else {
            lo = std::min(lo, q);
            hi = std::max(hi, q);
        }
    };
    int64_t same = -1;
    for (size_t i = 0; i < n; ++i) {
        const bool frame = frame_gate(g[i]);
        const bool two = frame && two_qudit_gate(g[i]) && b[i] != -1;
        if (frame) {
            see(a[i]);
            if (two) {
                see(b[i]);
                if (same < 0 && a[i] == b[i]) same = static_cast<int64_t>(i);
            } else {
                qb2[i] = -1;
            }
        } else if (g[i] >= 1 && g[i] <= 4) {
            see(a[i]);
        }
    }
    out.n_recs = n_recs;
    out.error = 0;
    if (any && (lo < 0 || hi >= n_qudits)) {
        out.error = 1;
        out.e1 = lo < 0 ? lo : hi;
    } else if (same >= 0) {
        out.error = 2;
        out.e1 = same;
        out.e2 = g[same];
        out.e3 = a[same];
    }
    return true;
}

nb::object dem_prep(ConstInt64Vector gid, ConstInt64Vector qa, ConstInt64Vector qb, ConstInt64Vector scalar,
                    int64_t n_qudits, int64_t d) {
    DemPrep p;
    if (!dem_prep_core(span(gid), span(qa), span(qb), span(scalar), n_qudits, d, p)) return nb::none();
    nb::object error = nb::none();
    if (p.error == 1)
        error = nb::make_tuple("index", p.e1);
    else if (p.error == 2)
        error = nb::make_tuple("twice", p.e1, p.e2, p.e3);
    return nb::make_tuple(to_numpy(std::move(p.qb)), to_numpy(std::move(p.mul_a)), to_numpy(std::move(p.mul_inv)),
                          to_numpy(std::move(p.rec_of_op)), p.n_recs, error);
}

namespace {

// The record rows (rptr, rtgt, rcoef) of _compile from the coefficient dicts of the detectors and
// then the observables, or None for anything but int records in [0, n_recs) and values in [0, q).
nb::object dem_incidence(nb::handle targets, int64_t n_recs, int64_t d) {
    PyObject* list = targets.ptr();
    if (!PyList_CheckExact(list) || n_recs < 0 || d < 2 || d >= (int64_t(1) << 31)) return nb::none();
    const Py_ssize_t n_targets = PyList_GET_SIZE(list);
    std::vector<int64_t> rec, tgt, coef;
    for (Py_ssize_t t = 0; t < n_targets; ++t) {
        PyObject* dict = PyList_GET_ITEM(list, t);
        if (!PyDict_CheckExact(dict)) return nb::none();
        Py_ssize_t pos = 0;
        PyObject *key, *value;
        while (PyDict_Next(dict, &pos, &key, &value)) {
            if (!PyLong_CheckExact(key) || !PyLong_CheckExact(value)) return nb::none();
            int overflow = 0;
            const long long r = PyLong_AsLongLongAndOverflow(key, &overflow);
            if (overflow) return nb::none();
            const long long c = PyLong_AsLongLongAndOverflow(value, &overflow);
            if (overflow) return nb::none();
            if (r < 0 || r >= n_recs || c < 0 || c >= d) return nb::none();
            rec.push_back(r);
            tgt.push_back(t);
            coef.push_back(c);
        }
    }
    // A stable sort by record: within a record, the order above.
    std::vector<int64_t> rptr(static_cast<size_t>(n_recs) + 1, 0);
    for (int64_t r : rec) ++rptr[static_cast<size_t>(r) + 1];
    for (size_t r = 0; r < static_cast<size_t>(n_recs); ++r) rptr[r + 1] += rptr[r];
    std::vector<int64_t> fill(rptr.begin(), rptr.end() - 1), rtgt(rec.size()), rcoef(rec.size());
    for (size_t k = 0; k < rec.size(); ++k) {
        const int64_t at = fill[static_cast<size_t>(rec[k])]++;
        rtgt[static_cast<size_t>(at)] = tgt[k];
        rcoef[static_cast<size_t>(at)] = coef[k];
    }
    return nb::make_tuple(to_numpy(std::move(rptr)), to_numpy(std::move(rtgt)), to_numpy(std::move(rcoef)));
}

// sdim.dem._backward_kernel: the response of every probe, (ptr, tgt, val) in probe order.
// The working vectors of dem_responses_core (see scratch_lease.hpp).
struct ResponseScratch {
    std::vector<int64_t> probe_op, probe_qudit, probe_kind, bucket, visit, mstart, mlen, pool_t, pool_v, new_t,
        new_v, res_start, res_len, res_t, res_v;

    void trim() {
        trim_vectors(kScratchBound, probe_op, probe_qudit, probe_kind, bucket, visit, mstart, mlen, pool_t, pool_v,
                     new_t, new_v, res_start, res_len, res_t, res_v);
    }
};

void backward_sweep(const int64_t* gid, const int64_t* qa, const int64_t* qb, const int64_t* mul_a,
                    const int64_t* mul_inv, const int64_t* rec_of_op, const int64_t* rptr, const int64_t* rtgt,
                    const int64_t* rcoef, int64_t n_ops, ResponseScratch& scratch, int64_t d, int64_t n_qudits,
                    std::vector<int64_t>& ptr, std::vector<int64_t>& out_tgt, std::vector<int64_t>& out_val) {
    const std::vector<int64_t>& visit = scratch.visit;
    const std::vector<int64_t>& probe_op = scratch.probe_op;
    const std::vector<int64_t>& probe_qudit = scratch.probe_qudit;
    const std::vector<int64_t>& probe_kind = scratch.probe_kind;
    const int64_t n_probes = static_cast<int64_t>(visit.size());
    const int64_t n_maps = 2 * n_qudits;
    std::vector<int64_t>& mstart = scratch.mstart;
    std::vector<int64_t>& mlen = scratch.mlen;
    mstart.assign(static_cast<size_t>(n_maps), 0);
    mlen.assign(static_cast<size_t>(n_maps), 0);
    // The pool starts at the capacity it kept, if larger: where the maps sit in it changes, but
    // not what they hold, so the responses are the same.
    std::vector<int64_t>& pool_t = scratch.pool_t;
    std::vector<int64_t>& pool_v = scratch.pool_v;
    const size_t pool_size = std::max<size_t>(
        static_cast<size_t>(std::max<int64_t>(1024, 2 * n_maps)), std::min(pool_t.capacity(), pool_v.capacity()));
    pool_t.resize(pool_size);
    pool_v.resize(pool_size);
    int64_t used = 0;
    std::vector<int64_t>& res_start = scratch.res_start;
    std::vector<int64_t>& res_len = scratch.res_len;
    res_start.assign(static_cast<size_t>(n_probes), 0);
    res_len.assign(static_cast<size_t>(n_probes), 0);
    std::vector<int64_t>& res_t = scratch.res_t;
    std::vector<int64_t>& res_v = scratch.res_v;
    res_t.clear();
    res_v.clear();
    int64_t act[2][3];
    int64_t v = 0;
    int64_t op = n_ops - 1;
    while (op >= 0 && (rec_of_op[op] < 0 || rptr[rec_of_op[op] + 1] == rptr[rec_of_op[op]])) --op;
    while (true) {
        while (v < n_probes && probe_op[visit[v]] >= op) {
            const int64_t pr = visit[v];
            const int64_t m = 2 * probe_qudit[pr] + probe_kind[pr];
            const int64_t s = mstart[m], n = mlen[m];
            res_start[pr] = static_cast<int64_t>(res_t.size());
            res_len[pr] = n;
            res_t.insert(res_t.end(), pool_t.begin() + s, pool_t.begin() + s + n);
            res_v.insert(res_v.end(), pool_v.begin() + s, pool_v.begin() + s + n);
            ++v;
        }
        if (op < 0 || v == n_probes) break;
        const int64_t g = gid[op];
        int n_act = 0;
        if (qb[op] >= 0 && g >= 9 && g <= 13) {
            const int64_t xa = 2 * qa[op], xb = 2 * qb[op];
            if (g == 13) {
                for (int c = 0; c < 2; ++c) {
                    std::swap(mstart[xa + c], mstart[xb + c]);
                    std::swap(mlen[xa + c], mlen[xb + c]);
                }
            } else {
                n_act = 2;
                if (g == 9 || g == 10) {
                    act[0][0] = xa;
                    act[0][1] = xb;
                    act[1][0] = xb + 1;
                    act[1][1] = xa + 1;
                    act[0][2] = g == 9 ? 1 : d - 1;
                    act[1][2] = g == 9 ? d - 1 : 1;
                } else {
                    act[0][0] = xa;
                    act[0][1] = xb + 1;
                    act[1][0] = xb;
                    act[1][1] = xa + 1;
                    act[0][2] = g == 11 ? 1 : d - 1;
                    act[1][2] = act[0][2];
                }
            }
        } else if ((g >= 5 && g <= 8) || g == kMul || (g >= 14 && g <= 16)) {
            const int64_t x = 2 * qa[op], z = x + 1;
            int64_t neg = -1;
            if (g == 5 || g == 6) {
                std::swap(mstart[x], mstart[z]);
                std::swap(mlen[x], mlen[z]);
                neg = g == 5 ? z : x;
            } else if (g == 7 || g == 8) {
                n_act = 1;
                act[0][0] = x;
                act[0][1] = z;
                act[0][2] = g == 7 ? 1 : d - 1;
            } else if (g == kMul) {
                for (int c = 0; c < 2; ++c) {
                    const int64_t f = c == 0 ? mul_a[op] : mul_inv[op];
                    if (f != 1)
                        for (int64_t i = mstart[x + c]; i < mstart[x + c] + mlen[x + c]; ++i)
                            pool_v[i] = (pool_v[i] * f) % d;
                }
            } else if (g == kReset) {
                mlen[x] = 0;
                mlen[z] = 0;
            } else {
                const int64_t kept = g == kM ? x : z;
                mlen[g == kM ? z : x] = 0;
                n_act = 1;
                act[0][0] = kept;
                act[0][1] = -1 - rec_of_op[op];
                act[0][2] = 1;
            }
            if (neg >= 0 && d > 2)
                for (int64_t i = mstart[neg]; i < mstart[neg] + mlen[neg]; ++i) pool_v[i] = d - pool_v[i];
        }
        for (int k = 0; k < n_act; ++k) {
            const int64_t dst = act[k][0], src = act[k][1], c = act[k][2];
            const int64_t ns = src >= 0 ? mlen[src] : rptr[-src] - rptr[-1 - src];
            if (ns == 0) continue;
            const int64_t need = mlen[dst] + ns;
            if (used + need > static_cast<int64_t>(pool_t.size())) {
                int64_t live = 0;
                for (int64_t m = 0; m < n_maps; ++m) live += mlen[m];
                const int64_t size = std::max({2 * (live + need), 2 * n_maps, int64_t(1024)});
                std::vector<int64_t>& new_t = scratch.new_t;
                std::vector<int64_t>& new_v = scratch.new_v;
                new_t.resize(static_cast<size_t>(size));
                new_v.resize(static_cast<size_t>(size));
                int64_t pos = 0;
                for (int64_t m = 0; m < n_maps; ++m) {
                    const int64_t s = mstart[m];
                    std::copy(pool_t.begin() + s, pool_t.begin() + s + mlen[m], new_t.begin() + pos);
                    std::copy(pool_v.begin() + s, pool_v.begin() + s + mlen[m], new_v.begin() + pos);
                    mstart[m] = pos;
                    pos += mlen[m];
                }
                pool_t.swap(new_t);
                pool_v.swap(new_v);
                used = pos;
            }
            const int64_t* src_t;
            const int64_t* src_v;
            int64_t j;
            if (src >= 0) {
                src_t = pool_t.data();
                src_v = pool_v.data();
                j = mstart[src];
            } else {
                src_t = rtgt;
                src_v = rcoef;
                j = rptr[-1 - src];
            }
            const int64_t j_end = j + ns;
            int64_t i = mstart[dst];
            const int64_t i_end = i + mlen[dst];
            int64_t w = used;
            int64_t* pt = pool_t.data();
            int64_t* pv = pool_v.data();
            while (i < i_end || j < j_end) {
                int64_t tt, y;
                if (j == j_end || (i < i_end && pt[i] < src_t[j])) {
                    tt = pt[i];
                    y = pv[i];
                    ++i;
                } else if (i == i_end || src_t[j] < pt[i]) {
                    tt = src_t[j];
                    y = (c * src_v[j]) % d;
                    ++j;
                } else {
                    tt = pt[i];
                    y = (pv[i] + c * src_v[j]) % d;
                    ++i;
                    ++j;
                }
                if (y != 0) {
                    pt[w] = tt;
                    pv[w] = y;
                    ++w;
                }
            }
            mstart[dst] = used;
            mlen[dst] = w - used;
            used = w;
        }
        --op;
    }
    ptr.assign(static_cast<size_t>(n_probes) + 1, 0);
    for (int64_t pr = 0; pr < n_probes; ++pr) ptr[pr + 1] = ptr[pr] + res_len[pr];
    out_tgt.resize(static_cast<size_t>(ptr[n_probes]));
    out_val.resize(out_tgt.size());
    for (int64_t pr = 0; pr < n_probes; ++pr) {
        std::copy(res_t.begin() + res_start[pr], res_t.begin() + res_start[pr] + res_len[pr],
                  out_tgt.begin() + ptr[pr]);
        std::copy(res_v.begin() + res_start[pr], res_v.begin() + res_start[pr] + res_len[pr],
                  out_val.begin() + ptr[pr]);
    }
}

// What backward_sweep and the probe loop read without a check, as dem_prep and dem_incidence make
// it: the qudits of the frame gates below n_qudits, a record for each M and M_X, the record rows
// (rptr increasing from >= 0 to at most len(rtgt), rcoef in [0, q)), the factors of MUL in [0, q),
// and the probe tables (counts 0 .. 4, kinds 0 or 1).
bool responses_args_ok(I64Span gid, I64Span qa, I64Span qb, I64Span mul_a, I64Span mul_inv, I64Span rec_of_op,
                       I64Span rptr, I64Span rtgt, I64Span rcoef, I64Span probe_count, I64Span probe_kind_table,
                       int64_t d, int64_t n_qudits) {
    for (size_t i = 0; i < gid.n; ++i) {
        const int64_t g = gid.p[i];
        const bool a_in = qa.p[i] >= 0 && qa.p[i] < n_qudits;
        if (two_qudit_gate(g)) {
            if (qb.p[i] >= 0 && (!a_in || qb.p[i] >= n_qudits)) return false;
        } else if (frame_gate(g) && g != kM && g != kMX && g != kReset && !a_in) {
            // (M, M_X and RESET are probes: their qudits are checked below, an error ("index", q).)
            return false;
        }
        if ((g == kM || g == kMX) && rec_of_op.p[i] < 0) return false;
        if (g == kMul && (mul_a.p[i] < 0 || mul_a.p[i] >= d || mul_inv.p[i] < 0 || mul_inv.p[i] >= d)) return false;
    }
    if (rptr.p[0] < 0 || rptr.p[rptr.n - 1] > static_cast<int64_t>(rtgt.n)) return false;
    for (size_t r = 1; r < rptr.n; ++r)
        if (rptr.p[r] < rptr.p[r - 1]) return false;
    for (size_t k = 0; k < rcoef.n; ++k)
        if (rcoef.p[k] < 0 || rcoef.p[k] >= d) return false;
    for (size_t c = 0; c < probe_count.n; ++c) {
        const int64_t n = probe_count.p[c];
        if (n < 0 || n > 4) return false;
        for (int64_t k = 0; k < n; ++k)
            if (probe_kind_table.p[4 * c + k] != 0 && probe_kind_table.p[4 * c + k] != 1) return false;
    }
    return true;
}

// The rest of _compile on the backward path: the noise and determinism probes, their checks and
// responses.  Returns (probe_start, ptr, tgt, val) of the noise probes, or ("index", qudit),
// ("twice", gate) or ("random", targets) for the errors _compile raises, or None.
}  // namespace

int dem_responses_core(I64Span gid, I64Span qa, I64Span qb, I64Span mul_a, I64Span mul_inv, I64Span rec_of_op,
                       I64Span rptr, I64Span rtgt, I64Span rcoef, I64Span codes, I64Span q0, I64Span q1,
                       I64Span gate_op, I64Span probe_count, I64Span probe_qudit_table, I64Span probe_kind_table,
                       I64Span code_two_qudit, int64_t d, int64_t n_qudits, DemResponses& result) {
    const int64_t n_ops = static_cast<int64_t>(gid.n);
    const size_t n_gates = codes.n;
    const int64_t n_codes = static_cast<int64_t>(probe_count.n);
    if (d < 2 || d >= (int64_t(1) << 31) || n_qudits < 0 || qa.n != gid.n || qb.n != gid.n || mul_a.n != gid.n ||
        mul_inv.n != gid.n || rec_of_op.n != gid.n || rptr.n < 1 || rtgt.n != rcoef.n || q0.n != n_gates ||
        q1.n != n_gates || gate_op.n != n_gates || probe_qudit_table.n != 4 * probe_count.n ||
        probe_kind_table.n != 4 * probe_count.n || code_two_qudit.n != probe_count.n)
        return -1;
    if (!responses_args_ok(gid, qa, qb, mul_a, mul_inv, rec_of_op, rptr, rtgt, rcoef, probe_count, probe_kind_table, d,
                           n_qudits))
        return -1;
    const int64_t* g = gid.p;
    const int64_t* c = codes.p;
    std::vector<int64_t>& probe_start = result.probe_start;
    probe_start.assign(n_gates + 1, 0);
    for (size_t i = 0; i < n_gates; ++i) {
        if (c[i] < 0 || c[i] >= n_codes) return -1;
        probe_start[i + 1] = probe_start[i] + probe_count.p[c[i]];
    }
    const int64_t n_noise = probe_start[n_gates];
    ScratchLease<ResponseScratch> lease;
    ResponseScratch& scratch = *lease;
    std::vector<int64_t>& probe_op = scratch.probe_op;
    std::vector<int64_t>& probe_qudit = scratch.probe_qudit;
    std::vector<int64_t>& probe_kind = scratch.probe_kind;
    probe_op.clear();
    probe_qudit.clear();
    probe_kind.clear();
    probe_op.reserve(static_cast<size_t>(n_noise + n_qudits + n_ops));
    probe_qudit.reserve(probe_op.capacity());
    probe_kind.reserve(probe_op.capacity());
    for (size_t i = 0; i < n_gates; ++i)
        for (int64_t k = 0; k < probe_start[i + 1] - probe_start[i]; ++k) {
            probe_op.push_back(gate_op.p[i]);
            probe_qudit.push_back(probe_qudit_table.p[4 * c[i] + k] == 0 ? q0.p[i] : q1.p[i]);
            probe_kind.push_back(probe_kind_table.p[4 * c[i] + k]);
        }
    for (int64_t q = 0; q < n_qudits; ++q) {
        probe_op.push_back(-1);
        probe_qudit.push_back(q);
        probe_kind.push_back(1);
    }
    for (int64_t i = 0; i < n_ops; ++i)
        if (g[i] == kM || g[i] == kMX || g[i] == kReset) {
            probe_op.push_back(i);
            probe_qudit.push_back(qa.p[i]);
            probe_kind.push_back(g[i] == kMX ? 0 : 1);
        }
    if (!probe_qudit.empty()) {
        const auto [lo, hi] = std::minmax_element(probe_qudit.begin(), probe_qudit.end());
        if (*lo < 0 || *hi >= n_qudits) {
            result.error = nb::make_tuple("index", *lo < 0 ? *lo : *hi);
            return 1;
        }
    }
    for (size_t i = 0; i < n_gates; ++i)
        if (code_two_qudit.p[c[i]] && q0.p[i] == q1.p[i]) {
            result.error = nb::make_tuple("twice", static_cast<int64_t>(i));
            return 1;
        }
    for (int64_t p : probe_op)
        if (p < -1 || p >= n_ops) return -1;
    for (int64_t i = 0; i < n_ops; ++i) {
        const int64_t r = rec_of_op.p[i];
        if (r >= 0 && r + 1 >= static_cast<int64_t>(rptr.n)) return -1;
    }
    // np.argsort(-probe_op, kind="stable"): by decreasing op, ties in probe order (a counting sort).
    const size_t n_probes = probe_op.size();
    std::vector<int64_t>& bucket = scratch.bucket;
    std::vector<int64_t>& visit = scratch.visit;
    bucket.assign(static_cast<size_t>(n_ops) + 2, 0);
    visit.assign(n_probes, 0);
    for (int64_t p : probe_op) ++bucket[static_cast<size_t>(n_ops - 1 - p) + 1];
    for (size_t k = 1; k < bucket.size(); ++k) bucket[k] += bucket[k - 1];
    for (size_t k = 0; k < n_probes; ++k) visit[static_cast<size_t>(bucket[static_cast<size_t>(n_ops - 1 - probe_op[k])]++)] = static_cast<int64_t>(k);
    std::vector<int64_t>& ptr = result.ptr;
    std::vector<int64_t>& tgt = result.tgt;
    std::vector<int64_t>& val = result.val;
    backward_sweep(g, qa.p, qb.p, mul_a.p, mul_inv.p, rec_of_op.p, rptr.p, rtgt.p,
                   rcoef.p, n_ops, scratch, d, n_qudits, ptr, tgt, val);
    const int64_t end = ptr[static_cast<size_t>(n_noise)];
    if (end < static_cast<int64_t>(tgt.size())) {
        std::vector<int64_t> random(tgt.begin() + end, tgt.end());
        std::sort(random.begin(), random.end());
        random.erase(std::unique(random.begin(), random.end()), random.end());
        nb::list names;
        for (int64_t t : random) names.append(t);
        result.error = nb::make_tuple("random", names);
        return 1;
    }
    ptr.resize(static_cast<size_t>(n_noise) + 1);
    return 0;
}

nb::object dem_responses(ConstInt64Vector gid, ConstInt64Vector qa, ConstInt64Vector qb, ConstInt64Vector mul_a,
                         ConstInt64Vector mul_inv, ConstInt64Vector rec_of_op, ConstInt64Vector rptr,
                         ConstInt64Vector rtgt, ConstInt64Vector rcoef, ConstInt64Vector codes, ConstInt64Vector q0,
                         ConstInt64Vector q1, ConstInt64Vector gate_op, ConstInt64Vector probe_count,
                         ConstInt64Vector probe_qudit_table, ConstInt64Vector probe_kind_table,
                         ConstInt64Vector code_two_qudit, int64_t d, int64_t n_qudits) {
    DemResponses r;
    const int status = dem_responses_core(span(gid), span(qa), span(qb), span(mul_a), span(mul_inv), span(rec_of_op),
                                          span(rptr), span(rtgt), span(rcoef), span(codes), span(q0), span(q1),
                                          span(gate_op), span(probe_count), span(probe_qudit_table),
                                          span(probe_kind_table), span(code_two_qudit), d, n_qudits, r);
    if (status < 0) return nb::none();
    if (status > 0) return r.error;
    return nb::make_tuple(to_numpy(std::move(r.probe_start)), to_numpy(std::move(r.ptr)), to_numpy(std::move(r.tgt)),
                          to_numpy(std::move(r.val)));
}


namespace {

// The array part of sdim.dem._split_noise: the first operation with a qudit outside the circuit,
// ("bad", index, whether it is the qudit and not the target), or (kept mask, noise positions, IR
// index of each noise gate, kept operations before each as a list).
}  // namespace

int split_noise_core(const int64_t* g, const int64_t* q, const int64_t* t, const bool* qn, const bool* tn, size_t n,
                     int64_t n_qudits, NoiseSplit& out, std::vector<bool>* keep) {
    const int64_t lo = -n_qudits;
    for (size_t i = 0; i < n; ++i) {
        const bool bad_qudit = !qn[i] && (q[i] < lo || q[i] >= n_qudits) && (g[i] < 19 || g[i] > 21);
        const bool two = (g[i] >= 9 && g[i] <= 13) || g[i] == 18;
        const bool bad_target = !tn[i] && (t[i] < lo || t[i] >= n_qudits) && two;
        if (bad_qudit || bad_target) {
            out.noise_at.assign(1, static_cast<int64_t>(i));
            out.ir_index.assign(1, bad_qudit ? 1 : 0);
            return 1;
        }
    }
    out.noise_at.clear();
    out.ir_index.clear();
    out.kept_before.clear();
    if (keep != nullptr) keep->assign(n, false);
    int64_t present = 0, kept = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool noise = g[i] == 17 || g[i] == 18;
        const bool k = g[i] != 0 && !noise;
        if (keep != nullptr) (*keep)[i] = k;
        if (noise) {
            out.noise_at.push_back(static_cast<int64_t>(i));
            out.ir_index.push_back(present);
            out.kept_before.push_back(kept);
        }
        present += g[i] != 0;
        kept += k;
    }
    return 0;
}

nb::object split_noise_fields(ConstInt64Vector gid, ConstInt64Vector qudit, ConstInt64Vector target,
                              nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> qudit_none,
                              nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu> target_none,
                              int64_t n_qudits) {
    const size_t n = gid.shape(0);
    if (qudit.shape(0) != n || target.shape(0) != n || qudit_none.shape(0) != n || target_none.shape(0) != n ||
        n_qudits < 0)
        return nb::none();
    NoiseSplit split;
    std::vector<bool> keep_bits;
    if (split_noise_core(gid.data(), qudit.data(), target.data(), qudit_none.data(), target_none.data(), n, n_qudits,
                         split, &keep_bits) != 0)
        return nb::make_tuple("bad", split.noise_at[0], split.ir_index[0] != 0);
    auto* keep = new bool[n ? n : 1];
    nb::capsule own_keep(keep, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
    for (size_t i = 0; i < n; ++i) keep[i] = keep_bits[i];
    nb::list kept_before;
    for (int64_t k : split.kept_before) kept_before.append(k);
    return nb::make_tuple(numpy_wrap<bool>(keep, n, 0, own_keep),
                          to_numpy(std::move(split.noise_at)), to_numpy(std::move(split.ir_index)), kept_before);
}

namespace {

// The DETECTOR and LOGICAL_OBSERVABLE operations of an _OperationStore from its block arrays (ends,
// gate id of each block, params of each block): (distinct expressions in order of first use, the
// measurements before the first detector of each, number of DETECTORs, of LOGICAL_OBSERVABLEs, of
// measurements), or None unless every detector's params is a dict with a str "expr".  For
// sdim.program._check_record_references: the measurements before a detector only grow, so an
// expression whose references are in range at its first detector is in range at all of them.
nb::object store_detector_records(ConstInt64Vector ends, ConstInt64Vector block_gid, nb::list params) {
    const size_t n_blocks = ends.shape(0);
    if (block_gid.shape(0) != n_blocks || params.size() != n_blocks) return nb::none();
    const int64_t* e = ends.data();
    const int64_t* g = block_gid.data();
    nb::str expr_key("expr");
    nb::dict seen_expressions;
    nb::list uniques, first_seen;
    int64_t measured = 0, n_det = 0, n_obs = 0, start = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        const int64_t count = e[b] - start;
        start = e[b];
        if (g[b] == kM || g[b] == kMX) {
            measured += count;
        } else if ((g[b] == 19 || g[b] == 20) && count > 0) {
            // The lookup can run a key's __eq__ (Python code), which can change the list and free the
            // dict: the list's length is checked again for each block, and the dict and expression held.
            if (PyList_GET_SIZE(params.ptr()) != static_cast<Py_ssize_t>(n_blocks)) return nb::none();
            nb::object p = nb::borrow(PyList_GET_ITEM(params.ptr(), static_cast<Py_ssize_t>(b)));
            if (!PyDict_CheckExact(p.ptr())) return nb::none();
            PyObject* found = PyDict_GetItemWithError(p.ptr(), expr_key.ptr());
            if (found == nullptr) {
                if (PyErr_Occurred()) PyErr_Clear();
                return nb::none();
            }
            nb::object expr_held = nb::borrow(found);
            PyObject* expr = expr_held.ptr();
            if (!PyUnicode_CheckExact(expr)) return nb::none();
            const int known = PyDict_Contains(seen_expressions.ptr(), expr);
            if (known < 0) throw nb::python_error();
            if (!known) {
                if (PyDict_SetItem(seen_expressions.ptr(), expr, Py_None) < 0) throw nb::python_error();
                uniques.append(nb::borrow(expr));
                first_seen.append(measured);
            }
            (g[b] == 19 ? n_det : n_obs) += count;
        }
    }
    return nb::make_tuple(uniques, first_seen, n_det, n_obs, measured);
}

}  // namespace

void bind_dem_core(nb::module_& m) {
    m.def("store_detector_records", &store_detector_records, "ends"_a.noconvert(), "block_gid"_a.noconvert(),
          "params"_a, "The detectors of a store's blocks for sdim.program._check_record_references, or None.");
    m.def("split_noise_fields", &split_noise_fields, "gid"_a.noconvert(), "qudit"_a.noconvert(),
          "target"_a.noconvert(), "qudit_none"_a.noconvert(), "target_none"_a.noconvert(), "n_qudits"_a,
          "The checks and masks of sdim.dem._split_noise from the instruction fields, or None.");
    m.def("dem_prep", &dem_prep, "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(), "scalar"_a.noconvert(),
          "n_qudits"_a, "d"_a,
          "(qb, mul_a, mul_inv, rec_of_op, n_recs, error) of sdim.dem._compile from the IR, or None.");
    m.def("dem_incidence", &dem_incidence, "targets"_a, "n_recs"_a, "d"_a,
          "(rptr, rtgt, rcoef) of sdim.dem._compile from the coefficient dicts, or None.");
    m.def("dem_responses", &dem_responses, "gid"_a.noconvert(), "qa"_a.noconvert(), "qb"_a.noconvert(),
          "mul_a"_a.noconvert(), "mul_inv"_a.noconvert(), "rec_of_op"_a.noconvert(), "rptr"_a.noconvert(),
          "rtgt"_a.noconvert(), "rcoef"_a.noconvert(), "codes"_a.noconvert(), "q0"_a.noconvert(),
          "q1"_a.noconvert(), "gate_op"_a.noconvert(), "probe_count"_a.noconvert(),
          "probe_qudit"_a.noconvert(), "probe_kind"_a.noconvert(), "code_two_qudit"_a.noconvert(), "d"_a,
          "n_qudits"_a,
          "(probe_start, ptr, tgt, val) of the noise probes of sdim.dem._compile from the backward sweep, an "
          "error tuple, or None.");
}

}  // namespace sdim_native
