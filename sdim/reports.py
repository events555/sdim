"""
Sizes and counters of sdim's exact models and samplers: the sdim meaning of xtim's `record_report()`,
`engine_report()`, `live_state_bytes` and `state_budget_bytes`.

xtim's reports describe its engine: the classes of its records, its plans, its Born trie and the
bytes of its stored states. sdim keeps no state vector. Its models are sparse rows (sections 5, 6 and
15 of `sdim/tableau/MAGIC.md`), so the report gives their sizes:

```python
from sdim.examples import load_example
from sdim.magic import model
from sdim.reports import engine_report, report

m = model(load_example("magic_state_verification"))
report(m)["axes"]           # {'num_axes': 8, 'num_chains': 1, 'num_runs': ..., ...}
report(m)["memory"]         # {'model_bytes': ...}
engine_report(m)            # {'engine': 'sdim.magic', 'native': True, ...}
```

`report` takes a `MagicAnalysis`, a `MagicModel`, a `MagicDetectorErrorModel`, a `MagicSampler`, a
`DetectorErrorModel`, a `CompiledDemSampler`, an `sdim.attempts.AttemptProgram`, an
`sdim.port.Segment` or an `sdim.port.Result`, and returns a dict of plain Python values. The keys
are as follows. Every count is a count of stored entries, so it does not depend on q.

- `dimension`, `num_qudits`, `num_detectors`, `num_observables`: the circuit.
- `axes` (models with T gates): `num_axes` (T and T_INV gates), `num_chains`, `num_runs`,
  `num_net_runs` (runs whose signs do not add up to 0 mod q and whose row img is not empty: the only
  runs that can be a term inside a piece), `num_live_axes` (axes with a non-empty row img),
  `img_entries`, `kappa_chain_entries` (the stored chain rows of section 15.1), `kappa_run_entries`
  (the rows kappa' of section 15.4), `lam`.
- `gauge`: `num_gauge_columns` (after the compression of section 5.5), `num_gauge_events` (before
  it), `compressed`, `zeta_entries`.
- `faults` (models): `num_mechanisms`, `num_table_mechanisms`, `num_rows`, `num_rotating_rows` (rows
  with a chain row tau), `f_entries`, `tau_chain_entries`, `num_gauge_shifts` (unit faults left out,
  section 5.3). For a `DetectorErrorModel`: the mechanisms, the generators and their entries.
- `memory`: `model_bytes`, the bytes of the NumPy arrays of the model, and for a sampler
  `sampler_bytes`, the bytes of its packed arrays. This is sdim's `live_state_bytes`: the memory a
  sampler holds between calls. A call allocates its output, shots times (detectors + observables) in
  the sampler's dtype, plus the scratch of the walk.
- `attempts` (an `AttemptProgram`): `backend`, `num_stages`, `num_checked`, `accept_lower_bound`,
  `log10_accept_lower_bound`.
- `counters` (a `Result` of the port's record route): `shots`, `fired_faults`, `rotating_shots` (shots
  whose faults rotate an axis with a non-empty row img), `terms` (the terms of section 15.3 over all
  shots), `max_terms`, `groups`, `coins` (coins drawn).
- `engine`: `engine_report` of the object.

Properties that the xdem reader of xtim reports (`num_gauge`, `num_hidden`, `num_lines`, `tc`, ...)
are read from the object when it has them, under `xdem`.

Cost: linear in the stored entries, plus for a model with T gates the chain form of section 15, which
the samplers build once and keep.
"""

from __future__ import annotations

import dataclasses

import numpy as np

__all__ = ["engine_report", "report"]

_XDEM_PROPERTIES = ("num_gauge", "num_hidden", "num_axes", "num_lines", "num_rotating", "tc", "late_axes",
                    "r2b_available", "invisible_residues", "extended")


def _nbytes(obj, depth: int = 2) -> int:
    """Bytes of the NumPy arrays held by obj, its dataclass fields, tuples and lists, to `depth` levels."""
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if depth == 0:
        return 0
    if isinstance(obj, (tuple, list)):
        return sum(_nbytes(x, depth - 1) for x in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_nbytes(getattr(obj, f.name), depth - 1) for f in dataclasses.fields(obj) if not f.name.startswith("_"))
    return 0


def engine_report(obj=None) -> dict:
    """
    Which code serves an object: xtim's `engine_report()` in sdim's terms.

    Args:
        obj (optional): A model or sampler of `sdim.magic` or `sdim.dem`, an `AttemptProgram`, a
            `Segment` or a `Result`. Defaults to None, which reports the backend only.

    Returns:
        dict: `engine` ("sdim.magic", "sdim.dem" or None), `native` (whether the C++ extension is
            loaded, otherwise the numba kernels serve), `numba_threads` and `version`.
    """
    from . import _backend
    try:
        import numba
        threads = int(numba.get_num_threads())
    except Exception:       # numba missing or not initialized: the count is not known
        threads = None
    try:
        from importlib.metadata import version
        v = version("sdim")
    except Exception:
        v = None
    return {"engine": _engine_of(obj), "native": bool(_backend.native_available()), "numba_threads": threads,
            "version": v}


def _engine_of(obj):
    from .attempts import AttemptProgram
    from .dem import CompiledDemSampler, DetectorErrorModel
    from .magic import MagicAnalysis, MagicSampler, _FaultTable
    if isinstance(obj, AttemptProgram):
        return "sdim.magic" if obj.backend == "magic" else "sdim.dem"
    if isinstance(obj, (MagicAnalysis, _FaultTable, MagicSampler)):
        return "sdim.magic"
    if isinstance(obj, (DetectorErrorModel, CompiledDemSampler)):
        return "sdim.dem"
    seg = getattr(obj, "_report_source", None)
    return _engine_of(seg) if seg is not None else None


def _axes_report(an) -> dict:
    from .magic import _chains_of
    ch = _chains_of(an)
    n_axes = int(an.num_axes)
    parent = np.asarray(an.axis_parent)
    return {
        "num_axes": n_axes,
        "num_chains": int((parent < 0).sum()) if n_axes else 0,
        "num_runs": int(len(ch.run_start)),
        "num_net_runs": int(len(ch.net_runs)),
        "num_live_axes": int((np.diff(np.asarray(an.img_ptr)) > 0).sum()),
        "img_entries": int(len(an.img_target)),
        "kappa_chain_entries": int(len(an.kappa_column)),
        "kappa_run_entries": int(len(ch.kap_col)),
        "lam": int(an.lam),
    }


def _analysis_part(an, gauge: bool = True) -> dict:
    out = {"dimension": int(an.dimension), "num_detectors": int(an.num_detectors),
           "num_observables": int(an.num_observables)}
    if hasattr(an, "num_qudits"):
        out["num_qudits"] = int(an.num_qudits)
    out["axes"] = _axes_report(an)
    if gauge:
        g = {"num_gauge_columns": int(an.num_gauge_columns)}
        for key in ("num_gauge_events", "compressed"):
            if hasattr(an, key):
                g[key] = getattr(an, key)
        if hasattr(an, "zeta_column"):
            g["zeta_entries"] = int(len(an.zeta_column))
        out["gauge"] = g
    return out


def _faults_part(m) -> dict:
    tau = np.diff(np.asarray(m.tau_ptr))
    out = {"num_mechanisms": int(m.num_mechanisms),
           "num_table_mechanisms": int((np.asarray(m.table_index) >= 0).sum()),
           "num_rows": int(m.num_rows), "num_rotating_rows": int((tau > 0).sum()),
           "f_entries": int(len(m.f_target)), "tau_chain_entries": int(len(m.tau_axis))}
    if hasattr(m, "num_gauge_shifts"):
        out["num_gauge_shifts"] = int(m.num_gauge_shifts)
    return out


def _dem_part(dem) -> dict:
    gens = [g for mech in dem.mechanisms for g in mech.generators]
    return {"dimension": int(dem.dimension), "num_detectors": int(dem.num_detectors),
            "num_observables": int(dem.num_observables),
            "faults": {"num_mechanisms": len(dem.mechanisms),
                       "num_table_mechanisms": sum(1 for mech in dem.mechanisms if mech.table is not None),
                       "num_generators": len(gens), "generator_entries": sum(len(g) for g in gens)}}


def _xdem_part(obj) -> dict:
    out = {}
    for key in _XDEM_PROPERTIES:
        if key == "num_axes":
            continue
        try:
            value = getattr(obj, key)
        except Exception:       # a property that refuses on this object: left out
            continue
        out[key] = value() if callable(value) else value
    return out


def report(obj) -> dict:
    """
    The sizes and counters of a model, a sampler, an attempt program or a port segment or result.

    The keys are listed in the module docstring.

    Args:
        obj: The object.

    Returns:
        dict: Plain Python values.

    Raises:
        TypeError: For an object of another type.
    """
    from .attempts import AttemptProgram
    from .dem import CompiledDemSampler, DetectorErrorModel
    from .magic import MagicAnalysis, MagicDetectorErrorModel, MagicModel, MagicSampler
    if isinstance(obj, MagicAnalysis):
        out = _analysis_part(obj)
        out["memory"] = {"model_bytes": _nbytes(obj)}
    elif isinstance(obj, MagicModel):
        out = _analysis_part(obj.analysis)
        out["faults"] = _faults_part(obj)
        out["memory"] = {"model_bytes": _nbytes(obj)}   # the field `analysis` is counted with the model
    elif isinstance(obj, MagicDetectorErrorModel):
        out = _analysis_part(obj)
        out["faults"] = _faults_part(obj)
        out["memory"] = {"model_bytes": _nbytes(obj)}
        xdem = _xdem_part(obj)
        if xdem:
            out["xdem"] = xdem
    elif isinstance(obj, MagicSampler):
        out = {"dimension": obj.dimension, "num_detectors": obj.num_detectors,
               "num_observables": obj.num_observables, "dtype": str(obj.dtype),
               "memory": {"sampler_bytes": _nbytes(obj._arrays, depth=3)}}
        xdem = _xdem_part(obj)
        if xdem:
            out["xdem"] = xdem
    elif isinstance(obj, DetectorErrorModel):
        out = _dem_part(obj)
    elif isinstance(obj, CompiledDemSampler):
        arrays = obj._arrays if obj._fast is None else None
        out = {"dimension": int(obj._dimension), "num_detectors": obj.num_detectors,
               "num_observables": obj.num_observables, "dtype": str(obj.dtype),
               "memory": {"sampler_bytes": _nbytes(arrays, depth=3)}}
    elif isinstance(obj, AttemptProgram):
        out = report(obj.model)
        out["attempts"] = {"backend": obj.backend, "num_stages": obj.num_stages,
                           "num_checked": int((obj.stage_of_detector >= 0).sum()),
                           "accept_lower_bound": obj.accept_lower_bound,
                           "log10_accept_lower_bound": obj.log10_accept_lower_bound}
    elif hasattr(obj, "_report"):
        out = obj._report()
    else:
        raise TypeError(f"report takes a model, a sampler, an AttemptProgram or a port Segment or Result of sdim, "
                        f"not {type(obj).__name__}")
    out["engine"] = engine_report(obj)
    return out
