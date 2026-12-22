"""Reads a results file of `run.py`."""

from __future__ import annotations

import json
import statistics


def load(paths) -> dict:
    """
    The header, versions and cells of one or more results files.

    A cell is keyed by (tool, circuit, step, batch, output, mode, order, threads). Later lines
    replace earlier ones, so a re-run of some cells appended to a file takes their place.
    """
    header, versions, cells = [], {}, {}
    for path in [paths] if isinstance(paths, str) else paths:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                if row["event"] == "header":
                    header.append(row)
                elif row["event"] == "versions":
                    versions[row["tool"]] = row["versions"]
                elif row["event"] == "cell":
                    key = tuple(row.get(k) for k in ("tool", "circuit", "step", "batch", "output", "mode",
                                                     "order", "threads"))
                    cells[key] = row
    return {"header": header, "versions": versions, "cells": cells}


def median(row) -> float | None:
    """The median of a cell's samples, None when it has none."""
    if row is None or row.get("status") != "ok" or not row.get("values"):
        return None
    return statistics.median(row["values"])
