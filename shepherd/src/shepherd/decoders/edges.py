"""
edges.py -- where a decoder's edges come from: the `edges` setting of "union_find" and "pymatching".

A decoder that works on independent line mechanisms can read them from two places.

"lines": `dem.to_lines()`. Exact, and (q**k - 1) / (q - 1) lines for a mechanism with k
    generators, so its size grows with q. At q = 65537 a circuit-level surface code does not fit
    in memory.
"generators": `dem.to_generator_lines()`. One line per basis vector of each mechanism, each
    with the mechanism's own probability. Its size does not depend on q. It is an approximation
    for every mechanism of rank 2 or more (see that method's docstring for what is kept).
"auto": "generators" for "union_find", at every q (see `QuditUnionFindDecoder` for the
    measurement behind it). For "pymatching", decided per mechanism by `resolve_edges`: "lines"
    when no single mechanism makes more than `AUTO_MAX_LINES_PER_MECHANISM` lines,
    (q**k - 1) / (q - 1) for its k generators, and "generators" otherwise. That depends on q and on the ranks the noise model produces, and not
    on the size of the code, so a distance sweep at fixed q uses one edge model from end to end.

The resolved choice ("lines" or "generators") is written on the compiled decoder as its `edges`
attribute, and `Decoder.resolved_params(dem)` reports it so that `collect` writes it into every
results row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

EDGE_MODES = ("auto", "lines", "generators")

# "pymatching"'s "auto" uses the exact lines while the largest mechanism makes at most this many
# of them. The largest count over the built-in studies (shepherd/studies.py: q up to 7, every code family and
# noise model, measured on the two smallest codes of each q) is 6, from the rank-2 mechanisms of
# surface_circuit_n2 at q = 5. Its other values are 4 at q = 3 and 3 at q = 2, and every other
# study has rank-1 mechanisms only (1 line each). 8 also keeps a rank-2 mechanism at q = 7
# ((49 - 1) / 6 = 8 lines), the largest q the studies use. So "auto" leaves every built-in
# study on "lines" for "pymatching", with the predictions it had before the setting existed.
# "union_find" does not use this cap: its "auto" is "generators" everywhere. A rank-2 mechanism
# at q = 11 (12 lines) or a rank-3 mechanism at q = 3 (13 lines) is above it.
AUTO_MAX_LINES_PER_MECHANISM = 8


def check_edges(edges: str) -> None:
    """Raises a ValueError unless `edges` is one of EDGE_MODES."""
    if edges not in EDGE_MODES:
        raise ValueError(f"edges must be one of {EDGE_MODES}, got {edges!r}")


def largest_mechanism_lines(dem: DetectorErrorModel) -> int:
    """
    The largest number of lines `dem.to_lines()` enumerates for one mechanism:
    (q**k - 1) / (q - 1) at the largest number of generators k of any mechanism, 0 for a model
    without mechanisms. Exact, in Python ints, one pass over the mechanisms.
    """
    q = int(dem.dimension)
    k = max((len(mech.generators) for mech in dem.mechanisms), default=0)
    return (q ** k - 1) // (q - 1)


def resolve_edges(edges: str, dem: DetectorErrorModel, max_lines_per_mechanism: int | None = None) -> str:
    """
    "lines" or "generators": the setting itself unless it is "auto", which gives "lines" when
    `largest_mechanism_lines(dem) <= max_lines_per_mechanism` and "generators" otherwise.
    `max_lines_per_mechanism` defaults to `AUTO_MAX_LINES_PER_MECHANISM`.

    Raises a ValueError, through `check_edges`, when `edges` is not one of EDGE_MODES.
    """
    check_edges(edges)
    if edges != "auto":
        return edges
    if max_lines_per_mechanism is None:
        max_lines_per_mechanism = AUTO_MAX_LINES_PER_MECHANISM
    return "lines" if largest_mechanism_lines(dem) <= max_lines_per_mechanism else "generators"


def edge_model(dem: DetectorErrorModel, resolved: str) -> DetectorErrorModel:
    """The line mechanisms for a resolved setting: `dem.to_lines()` or `dem.to_generator_lines()`."""
    if resolved == "lines":
        return dem.to_lines()
    if resolved == "generators":
        return dem.to_generator_lines()
    raise ValueError(f"edges must resolve to 'lines' or 'generators', got {resolved!r}")
