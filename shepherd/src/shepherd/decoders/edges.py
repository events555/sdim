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
    when no single subgroup mechanism makes more than `AUTO_MAX_LINES_PER_MECHANISM` lines,
    (q**k - 1) / (q - 1) for its k generators, and "generators" otherwise. Table mechanisms do
    not count (see below). That depends on q and on the ranks the noise model produces, and not
    on the size of the code, so a distance sweep at fixed q uses one edge model from end to end.

The resolved choice ("lines" or "generators") is written on the compiled decoder as its `edges`
attribute, and `Decoder.resolved_params(dem)` reports it so that `collect` writes it into every
results row.

Table mechanisms. A general Pauli channel (`pauli_probs`, or an N2 `prob_dist`) is a table
mechanism in the DEM, and it has no exact split into lines. Both edge forms read it with
`approximate=True`: each group of rows whose shifts span the same line becomes one line with
pi = min(1, q d / (d - 1)), q being the group's total (see sdim's `DetectorErrorModel.to_lines`).
That is at most one line per row, whatever q is, and a table mechanism makes the same lines
under "lines" and "generators". As for subgroup mechanisms, `to_lines` then merges lines of
different mechanisms that coincide, and `to_generator_lines` leaves them apart. The lines keep, to
first order, the probability that each line of detector space is hit, and not how the values
within a line are spread when q > 2. A decoder built from such a model has
`approximate_tables = True` on the compiled decoder, and its results rows have
`"approximate_tables": true` in their decoder settings. A model without table mechanisms gives the
same edges as before, and its rows do not have the key, so they stay as they were.
"""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel

EDGE_MODES = ("auto", "lines", "generators")

# "pymatching"'s "auto" uses the exact lines while the largest mechanism makes at most this many
# of them. The largest count over the built-in studies (shepherd/studies.py: q up to 7, every code
# family and noise model, measured on the two smallest codes of each q) is 6, from the rank-2
# mechanisms of surface_circuit_n2 at q = 5. Its other values are 4 at q = 3 and 3 at q = 2, and
# every other study has rank-1 mechanisms only (1 line each). 8 also keeps a rank-2 mechanism at
# q = 7 ((49 - 1) / 6 = 8 lines), the largest q the studies use. So "auto" leaves every built-in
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
    The largest number of lines `dem.to_lines()` enumerates for one subgroup mechanism:
    (q**k - 1) / (q - 1) at the largest number of generators k of any of them, 0 for a model
    without one. A table mechanism does not count: it gives the same lines, at most one per row,
    under "lines" and "generators", so it has no say in what "auto" of "pymatching" picks.
    Exact, in Python ints, one pass over the mechanisms.
    """
    q = int(dem.dimension)
    mechanisms = dem.mechanisms
    if _has_tables(mechanisms):
        k = max((len(mech.generators) for mech in mechanisms
                 if getattr(mech, "table", None) is None), default=0)
    else:
        k = max(map(len, map(operator.attrgetter("generators"), mechanisms)), default=0)
    return (q ** k - 1) // (q - 1)


def has_tables(dem: DetectorErrorModel) -> bool:
    """
    Whether `dem` has a table mechanism, which every edge form replaces by first-order lines (see
    the module docstring). One pass over the mechanisms.
    """
    return _has_tables(dem.mechanisms)


def _has_tables(mechanisms) -> bool:
    """
    `any(getattr(mech, "table", None) is not None for mech in mechanisms)`, in C where every
    mechanism has the attribute (the generator above runs Python code per mechanism).
    """
    try:
        tables = map(operator.attrgetter("table"), mechanisms)
        return any(map(operator.is_not, tables, itertools.repeat(None)))
    except AttributeError:
        return any(getattr(mech, "table", None) is not None for mech in mechanisms)


def resolved_settings(params: dict, edges: str, dem: DetectorErrorModel) -> dict:
    """
    The settings of a decoder with an `edges` setting as they apply to `dem`: `params` with
    `edges` resolved, and `"approximate_tables": True` added when the model has a table
    mechanism. A model without one gets no such key, so its results rows stay as they were.
    """
    settings = {**params, "edges": resolve_edges(edges, dem)}
    if has_tables(dem):
        settings["approximate_tables"] = True
    return settings


def resolve_edges(edges: str, dem: DetectorErrorModel,
                  max_lines_per_mechanism: int | None = None) -> str:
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
    """
    The line mechanisms for a resolved setting: `dem.to_lines(approximate=True)` or
    `dem.to_generator_lines(approximate=True)`. Table mechanisms become first-order lines (see
    the module docstring). A model without them gives what the methods give without the argument.
    """
    if resolved == "lines":
        return dem.to_lines(approximate=True)
    if resolved == "generators":
        return dem.to_generator_lines(approximate=True)
    raise ValueError(f"edges must resolve to 'lines' or 'generators', got {resolved!r}")


def edge_sources(dem: DetectorErrorModel, keys: list[tuple]) -> tuple:
    """
    The line of `dem` behind each edge of a decoder, so that a decoder can name the lines of
    its correction (`decode_shots_with_lines`).

    A decoder's edge is a vector of `dem`'s targets (detectors, then observables at
    num_detectors + o), scaled so that its first coefficient is 1. Its source is a mechanism of
    `dem` with one generator and no table whose generator spans the same vector. Of those, the
    one with the largest probability is taken, the first in `dem` on ties. The decoder keeps the
    edge of the likeliest line among lines that share its detectors, so the source is that line
    whenever `dem` is a model of lines, such as a `to_generator_lines` model. The power of the
    source per unit power of the edge is the inverse of the generator's first coefficient.

    Args:
        dem: The model the decoder was compiled on.
        keys: One per edge: ((target, coefficient), ...) by increasing target, coefficients in
            [1, q), the first equal to 1.

    Returns:
        tuple: (line, scale), int64 arrays of len(keys). line[k] is the index of edge k's source
            in `dem.mechanisms`, or -1 when no mechanism of one generator spans it (for example a
            line of a rank-2 mechanism, which the "generators" form splits off). scale[k] is the
            power of that line per unit power of the edge, in [1, q), and 0 where line[k] is -1.
            One pass over the mechanisms and their generators.
    """
    q = int(dem.dimension)
    best: dict[tuple, tuple[float, int, int]] = {}
    for i, mech in enumerate(dem.mechanisms):
        if getattr(mech, "table", None) is not None or len(mech.generators) != 1:
            continue
        items = sorted((int(t), int(v) % q) for t, v in mech.generators[0].items() if int(v) % q)
        if not items:
            continue
        inv = pow(items[0][1], -1, q)
        key = tuple((t, v * inv % q) for t, v in items)
        prev = best.get(key)
        if prev is None or mech.probability > prev[0]:
            best[key] = (mech.probability, i, inv)
    line = np.full(len(keys), -1, dtype=np.int64)
    scale = np.zeros(len(keys), dtype=np.int64)
    for k, key in enumerate(keys):
        found = best.get(tuple(key))
        if found is not None:
            line[k], scale[k] = found[1], found[2]
    return line, scale
