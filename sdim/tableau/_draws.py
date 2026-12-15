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


_STOCK = (random.Random.choice, random.Random._randbelow_with_getrandbits, random.Random.getrandbits)


def _stock(rng) -> bool:
    """Whether `rng` runs random.Random's own `choice`, `_randbelow` and `getrandbits`."""
    kind = type(rng)
    if (not isinstance(rng, random.Random) or kind.choice is not _STOCK[0] or kind._randbelow is not _STOCK[1]
            or kind.getrandbits is not _STOCK[2]):
        return False
    attributes = getattr(rng, "__dict__", None)
    return not (attributes and ("choice" in attributes or "_randbelow" in attributes or "getrandbits" in attributes))


# Below this many draws left, replay_choices draws them one by one.
_REPLAY_BATCH = 16


def replay_choices(rng, count: int, d: int) -> bool:
    """
    Advances `rng` (None: the `random` module's generator, through `random.choice`) as `count`
    calls of `choice(range(d))` do, 1 <= d < 2**32, and returns True, where they run
    random.Random's own `choice`, `_randbelow` and `getrandbits`; else returns False, nothing drawn.

    Each choice is `_randbelow_with_getrandbits(d)`: getrandbits(k), k = d.bit_length() <= 32,
    the top k bits of one 32-bit word of the Mersenne Twister, until one is below d.  So `count`
    choices take the words up to the count-th accepted one.  At least `count` words are taken, so
    one getrandbits(32 * count) (which takes exactly `count` words) takes the first ones, and
    the choices they hold are counted; the rest follows the same way.
    """
    if rng is None:
        choice = random.choice
        if getattr(choice, "__func__", None) is not random.Random.choice:
            return False
        rng = getattr(choice, "__self__", None)
    if not _stock(rng) or not 1 <= d < 1 << 32:
        return False
    getrandbits = rng.getrandbits
    k = d.bit_length()
    remaining = count
    if remaining > _REPLAY_BATCH:
        import numpy as np
        # A word's top k bits are below d exactly when the word is below d * 2**(32 - k).
        threshold = np.uint32(d << (32 - k))
        while remaining > _REPLAY_BATCH:
            words = np.frombuffer(getrandbits(32 * remaining).to_bytes(4 * remaining, "little"), dtype="<u4")
            remaining -= int(np.count_nonzero(words < threshold))
    for _ in range(remaining):
        while getrandbits(k) >= d:
            pass
    return True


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
    rng = getattr(_local, "rng", None)
    if rng is None:
        choice = random.choice
        rng = getattr(choice, "__self__", None)
        if getattr(choice, "__func__", None) is not random.Random.choice:
            return None
    return rng.getrandbits if _stock(rng) else None
