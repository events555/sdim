"""
The source of the random measurement outcomes of the tableau simulators.

A random measurement draws its outcome with `random.choice(range(d))` from Python's `random`
module.  `Program` runs a reference shot that a cached frame sampler call left out from a state of
`random` saved at that call (see `sdim.program._FrameCache`).  It does so with a generator of its
own, set for the current thread with `private_draws`, so the module's generator, which other
threads may be drawing from at the same time, is never read or set.  `random.Random.choice` on a
generator in a given state draws exactly what the module's `random.choice` draws in that state.
"""

import contextlib
import random
import threading

_local = threading.local()


def measurement_outcome(d: int) -> int:
    """`random.choice(range(d))` from the generator `private_draws` set on this thread, else from `random`."""
    rng = getattr(_local, "rng", None)
    return (random if rng is None else rng).choice(range(d))


@contextlib.contextmanager
def private_draws(rng: random.Random):
    """Makes `measurement_outcome` draw from `rng` on this thread while the block runs."""
    previous = getattr(_local, "rng", None)
    _local.rng = rng
    try:
        yield
    finally:
        _local.rng = previous
