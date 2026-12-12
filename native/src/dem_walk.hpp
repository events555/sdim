// The DEM sampler's walk (sdim.dem._sample_chunks and _sample_chunks_bits) in C++.
#pragma once

#include <nanobind/nanobind.h>

// Adds dem_walk_tables and dem_walk to the module.
void register_dem_walk(nanobind::module_& m);
