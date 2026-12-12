// The event-driven frame sampler of sdim.frame_events, in C++.
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

// Adds the class EventRunner to the module (see frame_events.cpp).
void bind_frame_events(nanobind::module_& m);

}  // namespace sdim_native
