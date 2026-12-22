"""
What a tool file gives the grid, and what the grid gives it.

A tool is one file `tools/<name>.py` with:

    NAME          the tool's name, the file's name
    PYTHON_ENV    environment variables that may name its Python, the first set one wins
    REFERENCE     True for the tool the others are compared with (sdim)
    versions(args) -> dict
    class Runner(ir, spec, args)

`Runner` has one method per step it can run, named as in `cells.STEPS`, taking `(batch, output)`
and returning a `Case`. A step without a method is "not supported". A method or `__init__` raises
`NotSupported` for a circuit or an output form the tool cannot take. Imports of the tool's own
package go inside functions, so the grid can read the file without it.

No other file changes when a tool is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class NotSupported(Exception):
    """The tool has no equivalent of the step, or cannot take this circuit (says why)."""


@dataclass
class Case:
    """
    One timed call. `run` is timed. When `prepare` is given it builds `run`'s one argument
    outside the timer, afresh for every call, so that nothing a tool keeps on an object is reused.
    """
    run: Callable
    prepare: Callable | None = None


@dataclass
class Args:
    """What every Runner is given: where sdim is, the base seed and the thread count."""
    repo: str
    seed: int = 12345
    threads: int = 1
