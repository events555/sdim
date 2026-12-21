"""Shared by DEM construction and the standalone XDEM reader."""

import gc


class _gc_paused:
    """
    Pauses Python's cyclic garbage collector (a context manager).

    Building a model creates many small dicts and mechanisms and no reference
    cycles, and every full collection that this allocation triggers walks the
    whole heap. Pausing the collector changes nothing but the time taken.
    A class and not a generator function: entering it costs a model of a small
    circuit a measurable part of its build.
    """
    __slots__ = ("was_enabled",)

    def __enter__(self):
        self.was_enabled = gc.isenabled()
        gc.disable()

    def __exit__(self, *exc):
        if self.was_enabled:
            gc.enable()
        return False
