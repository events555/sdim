// The DEM sampler's walk (sdim.dem._sample_chunks and _sample_chunks_bits) in C++.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <string>

// Adds dem_walk_tables and dem_walk to the module.
void register_dem_walk(nanobind::module_& m);

// dem_walk_plan and dem_walk for other C++ callers (sdim.dem.CompiledDemSampler's native core):
// the same functions, the arrays passed as nanobind views rather than converted from Python.
namespace sdim_walk {
namespace nb = nanobind;
using ConstI64_1 = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstI64_2 = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstU64_1 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU64_2 = nb::ndarray<const uint64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstF64_1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using AnyRows = nb::ndarray<nb::ndim<2>, nb::device::cpu>;
using AnyPack = nb::ndarray<nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// dem_walk_plan: a DemWalkPlan, or None. Unlike dem_walk_plan, the plan reads `pack` itself rather than a
// copy: the caller keeps it unchanged for the plan's life (DemSamplerCore).
nb::object plan(ConstI64_2 info, AnyPack pack, ConstI64_2 tab_info, ConstI64_1 always_off, ConstI64_1 bin_ptr,
                int64_t d);
// Whether dem_walk_tables has been called.
bool tables_set();
// dem_walk, `plan` being a DemWalkPlan.
bool walk(nb::handle plan, int64_t c_lo, int64_t c_hi, AnyRows det, AnyRows obs, int64_t chunk, ConstU64_2 states,
          ConstI64_1 bin_ptr, ConstF64_1 bin_pmax, ConstF64_1 bin_log_keep, ConstI64_1 always_off, AnyPack pack,
          int64_t d, uint64_t thresh, uint64_t nprime, ConstI64_2 tab_info, ConstU64_1 tab_keep,
          ConstI64_1 tab_alias, ConstU64_1 tab_coef, int64_t bits_nd, const std::string& isa);
}  // namespace sdim_walk
