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


def outcome_generator():
    """The generator `measurement_outcome` draws from: the one `private_draws` set on this thread, else `random`."""
    rng = getattr(_local, "rng", None)
    return random if rng is None else rng


@contextlib.contextmanager
def private_draws(rng: random.Random):
    """Makes `measurement_outcome` draw from `rng` on this thread while the block runs."""
    previous = getattr(_local, "rng", None)
    _local.rng = rng
    try:
        yield
    finally:
        _local.rng = previous


_STOCK = (random.Random.choice, random.Random._randbelow_with_getrandbits, random.Random.getrandbits)


def stock_getrandbits(draw):
    """
    The bound `getrandbits` that `draw(d)` reads, when `draw` is `measurement_outcome` and the
    generator it draws from (the module's or the private one) runs random.Random's own `choice`,
    `_randbelow` and `getrandbits`: draw(d) is then `_randbelow_with_getrandbits(d)` on it, whose
    loop of getrandbits(d.bit_length()) calls sdim._native can make itself, with the same outcomes
    and the same generator state.  None otherwise (the caller then calls draw(d)).
    """
    if draw is not measurement_outcome:
        return None
    # The thread's own attributes, as getattr(_local, "rng", None) reads them, without raising and
    # catching an AttributeError when no private generator is set.
    rng = _local.__dict__.get("rng")
    if rng is None:
        choice = random.choice
        rng = getattr(choice, "__self__", None)
        if getattr(choice, "__func__", None) is not random.Random.choice:
            return None
    kind = type(rng)
    if (not isinstance(rng, random.Random) or kind.choice is not _STOCK[0] or kind._randbelow is not _STOCK[1]
            or kind.getrandbits is not _STOCK[2]):
        return None
    attributes = getattr(rng, "__dict__", None)
    if attributes and ("choice" in attributes or "_randbelow" in attributes or "getrandbits" in attributes):
        return None
    return rng.getrandbits
