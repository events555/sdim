"""
Puts the importing thread back on glibc's fast thread-local path after NumPy loads.

Before 2.39 (bug 19924, fixed by glibc commit d2123d68), glibc's `__tls_get_addr` takes its slow
path after a dlopen of a library with thread-local storage, on each thread, until that thread
touches a thread-local of the newest such library. CPython reads its thread state that way, so all
Python code runs measurably slower meanwhile: on Perlmutter (glibc 2.38), reading a DEM file took
about 30% longer. NumPy's extension is such a library and its import does not touch one;
formatting a float does (Dragon4's scratch space), with no other effect. sdim._native touches its own
when it loads. Elsewhere this only costs the few microseconds of the format.

A module that loads NumPy on first use, as sdim.circuit and sdim.pauli_channel do (a circuit's build
does not need it), takes it from here (`from ._tls import np`), so that the format follows the load.
"""

import numpy as np

np.format_float_positional(np.float64(0.5))
