// The chain walk of the DEM sampler (sdim.dem_chain) in C++.
#pragma once

#include <nanobind/nanobind.h>

// Adds chain_walk_tables, chain_walk_plan and chain_walk to the module.
void register_dem_chain(nanobind::module_& m);
