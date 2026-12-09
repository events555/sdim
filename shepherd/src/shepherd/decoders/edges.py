"""
edges.py -- where a decoder's edges come from: the `edges` setting of "union_find" and "pymatching".

A decoder that works on independent line mechanisms can read them from two places.

"lines": `dem.to_lines()`. Exact, and (q**k - 1) / (q - 1) lines for a mechanism with k
    generators, so its size grows with q. At q = 65537 a circuit-level surface code does not fit
    in memory.
"generators": `dem.to_generator_lines()`. One line per basis vector of each mechanism, each
    with the mechanism's own probability. Its size does not depend on q. It is an approximation
    for every mechanism of rank 2 or more (see that method's docstring for what is kept).
"auto": "lines" while the model has at most `AUTO_MAX_LINES` lines, counted from the numbers of
    generators without expanding anything, and "generators" above that.

The resolved choice ("lines" or "generators") is written on the compiled decoder as its `edges`
attribute, and `Decoder.resolved_params(dem)` reports it so that `collect` writes it into every
results row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

EDGE_MODES = ("auto", "lines", "generators")

# "auto" uses the exact lines up to this many of them. Every study that shipped before the
# setting existed is far below it (a distance 13 circuit-level surface code at q = 7 has about
# 70,000 lines), so "auto" leaves their predictions as they were. It is also the largest number
# of lines `to_lines` makes from one mechanism before it refuses.
AUTO_MAX_LINES = 10 ** 6


def check_edges(edges: str) -> None:
    """Raises a ValueError unless `edges` is one of EDGE_MODES."""
    if edges not in EDGE_MODES:
        raise ValueError(f"edges must be one of {EDGE_MODES}, got {edges!r}")


def count_lines(dem: DetectorErrorModel, stop_above: int | None = None) -> int:
    """
    How many lines `dem.to_lines()` enumerates: the sum of (q**k - 1) / (q - 1) over the
    mechanisms, k being a mechanism's number of generators. Exact, in Python ints, and nothing is
    expanded: the cost is one pass over the mechanisms.

    With `stop_above`, counting stops once the total is above it, and that partial total (which
    is above `stop_above`) is returned.
    """
    q = int(dem.dimension)
    per_rank: dict[int, int] = {}
    total = 0
    for mech in dem.mechanisms:
        k = len(mech.generators)
        n = per_rank.get(k)
        if n is None:
            n = per_rank[k] = (q ** k - 1) // (q - 1)
        total += n
        if stop_above is not None and total > stop_above:
            break
    return total


def resolve_edges(edges: str, dem: DetectorErrorModel, max_lines: int | None = None) -> str:
    """
    "lines" or "generators": the setting itself unless it is "auto", which gives "lines" when
    `count_lines(dem) <= max_lines` and "generators" otherwise. `max_lines` defaults to
    `AUTO_MAX_LINES`.
    """
    check_edges(edges)
    if edges != "auto":
        return edges
    if max_lines is None:
        max_lines = AUTO_MAX_LINES
    return "lines" if count_lines(dem, stop_above=max_lines) <= max_lines else "generators"


def edge_model(dem: DetectorErrorModel, resolved: str) -> DetectorErrorModel:
    """The line mechanisms for a resolved setting: `dem.to_lines()` or `dem.to_generator_lines()`."""
    if resolved == "lines":
        return dem.to_lines()
    if resolved == "generators":
        return dem.to_generator_lines()
    raise ValueError(f"edges must resolve to 'lines' or 'generators', got {resolved!r}")
