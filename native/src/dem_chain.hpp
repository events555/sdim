// The chain walk of the DEM sampler (sdim.dem_chain) in C++.
#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Adds chain_walk_tables, chain_walk_plan, chain_walk and ChainWalkPlan to the module.
void register_dem_chain(nanobind::module_& m);

namespace sdim_chain {

// The arrays of sdim.dem_chain.ChainPlan: per chain its first record, records, kind, rank, p',
// ln(1 - p'), whether it is binned; per record its block of `pack`, mechanism and threshold.
struct ChainArrays {
    std::vector<int64_t> ch_first, ch_n, ch_kind, ch_rank, ch_binned, rec_off, rec_mech, rec_thr;
    std::vector<double> ch_p, ch_lk;
};

// sdim.dem_chain.ChainPlan of a model without tables from the arrays of sdim.dem._sampler_arrays:
// info (n_live rows of block offset and probability bits), always_off (n_always blocks), order
// (the mechanism of every block, binned then always-on) and pack (int32 or int64 values). log_keep
// gives ln(1 - p) rounded correctly for 0 < p < 1. False for anything it does not take. Without
// `full`, rec_mech is left empty, and rec_thr too when no chain is binned (what walk_plan_of reads).
bool build_chains(int64_t q, const int64_t* info, size_t n_live, const int64_t* always_off, size_t n_always,
                  const int64_t* order, const void* pack, bool int32_pack, size_t pack_len,
                  const std::function<double(double)>& log_keep, ChainArrays& out, bool full = true);

// The walk of blocks b0 .. b0 + n - 1 (n <= 64) of the stream (start, gamma) of
// sdim.dem._BlockStream into det and obs, as chain_walk does with the blocks' states: whether it
// drew (false for anything it does not take, or before chain_walk_tables).
bool walk_blocks(nanobind::handle plan, int64_t b0, int64_t n, uint64_t start, uint64_t gamma, nanobind::handle det,
                 nanobind::handle obs, bool packed, const std::string& isa);

// Block zero at q = 2 into two newly allocated dense uint8 rows of lengths nd and no.
bool walk_first_u8(nanobind::handle plan, uint64_t start, uint64_t gamma, int64_t nd, int64_t no,
                   void* det, void* obs, const std::string& isa);

// The shots of block b of a stream (sdim._blocks.block_rows).
int64_t first_block_shots(int64_t b);

// A ChainWalkPlan object (as chain_walk_plan makes) of chain arrays and a pack without tables, or None.
nanobind::object walk_plan_of(int64_t q, int64_t nd, int64_t no, const ChainArrays& a, const void* pack, bool int32_pack,
                              size_t pack_len, uint64_t nprime);

}  // namespace sdim_chain
