// The DEM sampler's walk (sdim.dem._sample_chunks and _sample_chunks_bits) in C++.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <string>

// Adds dem_walk_tables and dem_walk to the module.
void register_dem_walk(nanobind::module_& m);

// dem_walk_plan and dem_walk for other C++ callers (sdim.dem.CompiledDemSampler's native core):
// the same functions, the arrays passed as spans rather than converted from Python.
namespace sdim_walk {
namespace nb = nanobind;

// What the walk reads of an array: its data, shape and dtype (and, for rows, strides in items), as
// a nanobind view of the array gives them. It holds no reference: the caller keeps the data alive.
template <typename T, size_t N>
struct Span {
    T* ptr = nullptr;
    size_t dims[N] = {};
    T* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
};

struct Rows {
    void* ptr = nullptr;
    size_t dims[2] = {};
    int64_t strides[2] = {};
    nb::dlpack::dtype dt;
    void* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
    int64_t stride(size_t i) const { return strides[i]; }
    nb::dlpack::dtype dtype() const { return dt; }
};

struct Pack {
    const void* ptr = nullptr;
    size_t dims[1] = {};
    nb::dlpack::dtype dt;
    const void* data() const { return ptr; }
    size_t shape(size_t i) const { return dims[i]; }
    nb::dlpack::dtype dtype() const { return dt; }
};

using I64_1 = Span<const int64_t, 1>;
using I64_2 = Span<const int64_t, 2>;
using U64_1 = Span<const uint64_t, 1>;
using U64_2 = Span<const uint64_t, 2>;
using F64_1 = Span<const double, 1>;

template <typename T, size_t N, typename A>
Span<T, N> span_of(const A& a) {
    Span<T, N> s;
    s.ptr = a.data();
    for (size_t i = 0; i < N; ++i) s.dims[i] = a.shape(i);
    return s;
}

template <typename A>
Rows rows_of(const A& a) {
    Rows r;
    r.ptr = a.data();
    for (size_t i = 0; i < 2; ++i) {
        r.dims[i] = a.shape(i);
        r.strides[i] = a.stride(i);
    }
    r.dt = a.dtype();
    return r;
}

template <typename A>
Pack pack_of(const A& a) {
    Pack p;
    p.ptr = a.data();
    p.dims[0] = a.shape(0);
    p.dt = a.dtype();
    return p;
}

using ConstI64_1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstU64_1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF64_1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// dem_walk_plan: a DemWalkPlan, or None. Unlike dem_walk_plan, the plan reads `pack` itself rather than a
// copy: the caller keeps it unchanged for the plan's life (DemSamplerCore).
nb::object plan(const I64_2& info, const Pack& pack, const I64_2& tab_info, const I64_1& always_off,
                const I64_1& bin_ptr, int64_t d);
// Whether dem_walk_tables has been called.
bool tables_set();
// dem_walk, `plan` being a DemWalkPlan.
bool walk(nb::handle plan, int64_t c_lo, int64_t c_hi, const Rows& det, const Rows& obs, int64_t chunk,
          const U64_2& states, const I64_1& bin_ptr, const F64_1& bin_pmax, const F64_1& bin_log_keep,
          const I64_1& always_off, const Pack& pack, int64_t d, uint64_t thresh, uint64_t nprime,
          const I64_2& tab_info, const U64_1& tab_keep, const I64_1& tab_alias, const U64_1& tab_coef,
          int64_t bits_nd, const std::string& isa);
}  // namespace sdim_walk
