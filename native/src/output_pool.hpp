// The buffers of the large NumPy arrays that sdim's samplers return.  A fresh array of many bytes
// costs the kernel's zeroing of every page on first touch, more than the kernels spend writing it.
// The pool keeps the buffer of an array that died and hands it to the next array of its size class,
// so its pages are already in place.
//
// A buffer goes back to the pool when the capsule that owns it dies, which is after the last array
// and view on it are gone.  The pool keeps at most one buffer per size class and at most kCapBytes
// in all (the oldest released buffers go first), and never one larger than the cap.  With
// SDIM_OUTPUT_POOL set to 0, false, no or off when the pool is first used, nothing is kept: every
// buffer comes fresh from the operating system and goes back to it when its array dies.
#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>

namespace sdim_native {
namespace output_pool {

// Arrays below this size come from numpy.empty or numpy.zeros, as other arrays do.
constexpr size_t kMinBytes = size_t{1} << 16;
// The most bytes the pool keeps, by default.
constexpr size_t kCapBytes = size_t{512} << 20;

// A new C-contiguous, aligned and writeable NumPy array of `dtype` (a NumPy dtype) and shape
// dims[0 .. nd), zero-filled when `zeroed`, else of unspecified values.  When `warm` is not null it
// is set to whether every page of the buffer was touched before (a buffer from the pool).  A new
// reference, or null with a Python error set.
PyObject* new_array(PyObject* dtype, int nd, const Py_ssize_t* dims, bool zeroed, bool* warm);

}  // namespace output_pool

void bind_output_pool(nanobind::module_& m);  // output_pool.cpp

}  // namespace sdim_native
