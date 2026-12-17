// The event-driven frame sampler of sdim.frame_events, in C++.
#pragma once

#include <nanobind/nanobind.h>

namespace sdim_native {

// Adds the class EventRunner (q = 2, frame_events.cpp), and through bind_frame_events_q the class
// EventRunnerQ and the function frame_events_analyze_q (q > 2, frame_events_q.cpp), and through
// bind_frame_packed the class PackedDraw2 (the draw pass of sdim.frame_packed at q = 2,
// frame_packed.cpp), to the module.
void bind_frame_events(nanobind::module_& m);
void bind_frame_events_q(nanobind::module_& m);
void bind_frame_packed(nanobind::module_& m);

}  // namespace sdim_native
