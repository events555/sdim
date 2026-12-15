"""
The sdim adapter: runs the comparison's steps with sdim (and shepherd's decoders).

Run by run.py with the Python of the sdim checkout; see harness.py for the protocol. `to_sdim`
is also what the tests use to check the writer op by op.
"""

from __future__ import annotations

import inspect
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import MemoryCircuit, record_expression, to_stim_text  # noqa: E402
from harness import (NotSupported, Settings, Step, StatsAccumulator, decomposed_dem_path, serve,  # noqa: E402
                     summarize, time_call, time_per_shot, wilson)

# The sdim gate of each IR operation. R is sdim's RESET (sdim's "R" is an alias of H).
GATE_NAMES = {"R": "RESET", "M": "M", "H": "H", "H_INV": "H_INV", "CX": "CNOT", "CX_INV": "CNOT_INV"}


def to_sdim(circuit: MemoryCircuit):
    """
    The IR circuit as an `sdim.Circuit`, one `add_gates` call per operation.

    DEP1 is N1 "d", XERR is N1 "f", PAULI1 is N1 with the class keys X*, X*Z* and Z*, and DEP2 is
    N2 with `prob`. Detectors and observables are linear record expressions.
    """
    from sdim import Circuit
    c = Circuit(circuit.num_qudits, circuit.d)
    d = circuit.d
    records = 0
    observables = 0         # LOGICAL_OBSERVABLEs so far (counted, not found by a scan per observable)
    for op in circuit.ops:
        name = op.name
        t = list(op.targets)
        if name in ("R", "M", "H", "H_INV"):
            c.add_gates(GATE_NAMES[name], t)
            if name == "M":
                records += len(t)
        elif name in ("CX", "CX_INV"):
            c.add_gates(GATE_NAMES[name], t[0::2], t[1::2])
        elif name == "DEP1":
            c.add_gates("N1", t, noise_channel="d", prob=op.args[0])
        elif name == "XERR":
            c.add_gates("N1", t, noise_channel="f", prob=op.args[0])
        elif name == "PAULI1":
            px, py, pz = op.args
            probs = {k: v for k, v in (("X*", px), ("X*Z*", py), ("Z*", pz)) if v}
            c.add_gates("N1", t, pauli_probs=probs)
        elif name == "DEP2":
            c.add_gates("N2", t[0::2], t[1::2], prob=op.args[0])
        elif name == "TICK":
            c.add_gate("TICK")
        elif name == "DETECTOR":
            c.add_gate("DETECTOR", expr=record_expression(op.terms, records, d))
        elif name == "OBSERVABLE":
            if op.index != observables:
                raise NotSupported("sdim numbers observables in order of appearance")
            c.add_gate("LOGICAL_OBSERVABLE", expr=record_expression(op.terms, records, d))
            observables += 1
        else:
            raise ValueError(f"unknown operation {name}")
    return c


def measurement_columns(circuit) -> list[int]:
    """The columns of `Program.sample_measurements` that hold M records (RESET adds one too)."""
    cols, k = [], 0
    for op in circuit.operations:
        if op.name in ("M", "M_X"):
            cols.append(k)
            k += 1
        elif op.name == "RESET":
            k += 1
    return cols


def _pyproject_version() -> str:
    import re
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    try:
        with open(os.path.join(root, "pyproject.toml")) as f:
            m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
        return m.group(1) + " (checkout)" if m else "checkout"
    except OSError:
        return "checkout"


def versions() -> dict:
    import numba
    import numpy
    import sdim
    out = {"sdim": getattr(sdim, "__version__", None) or _pyproject_version(), "numpy": numpy.__version__,
           "numba": numba.__version__}
    try:
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        out["sdim_commit"] = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                            capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    try:
        import pymatching
        out["pymatching"] = pymatching.__version__
    except Exception:
        pass
    return out


def _seed(settings: Settings, offset: int = 0) -> None:
    import numpy as np
    random.seed(settings.seed + offset)
    np.random.seed((settings.seed + offset) % 2 ** 32)


def _circuit(ctx):
    return ctx.get("circuit", lambda: to_sdim(ctx.ir))


def _program(ctx):
    from sdim import Program
    return ctx.get("program", lambda: Program(_circuit(ctx)))


def _dem(ctx):
    from sdim.dem import DetectorErrorModel
    return ctx.get("dem", lambda: DetectorErrorModel.from_circuit(_circuit(ctx)))


def _dem_sampler(ctx):
    return ctx.get("dem_sampler", lambda: _dem(ctx).compile_sampler(ctx.settings.seed, dtype="auto"))


def _sampler_settings(ctx) -> dict:
    """
    The opt-in samplers of the option `sampler_settings` (none by default): {"frame_method": "dem"}
    times `sample_detectors(method="dem")` in frame_compile and frame_sample, {"dem_fast": True}
    times `compile_sampler(fast=True)` in dem_compile and dem_sample, and {"bit_packed": True} times
    bit-packed rows in frame_sample and dem_sample.  The other steps keep the default samplers.
    """
    settings = dict(ctx.settings.options.get("sampler_settings") or {})
    unknown = set(settings) - {"frame_method", "dem_fast", "bit_packed"}
    if unknown:
        raise ValueError(f"unknown sampler settings {sorted(unknown)}")
    return settings


def _sampler_extra(ctx, step: str) -> dict:
    """What a frame or DEM step drew with: the sampler's name and its output form."""
    settings = _sampler_settings(ctx)
    if step.startswith("frame"):
        name = "sample_detectors(method=\"dem\")" if settings.get("frame_method") == "dem" else "frame simulator"
    else:
        name = "compile_sampler(fast=True)" if settings.get("dem_fast") else "compile_sampler()"
    extra = {"sampler": name}
    if step.endswith("sample"):
        from sdim.dem import _sample_dtype
        extra["output"] = ("bit-packed uint8" if settings.get("bit_packed")
                           else f"{_sample_dtype('auto', ctx.ir.d)} (dtype='auto')")
    return extra


def _decoder_settings(ctx) -> dict:
    """
    The decoder's settings from the option `decoder_settings` (none by default), such as
    {"fast": True} for the "pymatching" decoder.
    """
    return dict(ctx.settings.options.get("decoder_settings") or {})


def _decoder_extra(ctx) -> dict:
    """The decoder's name, and its settings when the job gives any, for the records' extra."""
    extra = {"decoder": ctx.settings.options.get("decoder", "pymatching")}
    if _decoder_settings(ctx):
        extra["decoder_settings"] = _decoder_settings(ctx)
    return extra


def _decoder(ctx):
    from shepherd.decoder import Decoder
    name = ctx.settings.options.get("decoder", "pymatching")
    return ctx.get("decoder", lambda: Decoder.create(name, **_decoder_settings(ctx)).compile_decoder_for_dem(_dem(ctx)))


def step_build(ctx):
    return time_call(lambda: to_sdim(ctx.ir), ctx.settings)


def _compile_times(ctx, compile_one, *, model=False):
    from sdim.dem import DetectorErrorModel

    def prepare():
        circuit = to_sdim(ctx.ir)
        return DetectorErrorModel.from_circuit(circuit) if model else circuit

    out = time_call(compile_one, ctx.settings, prepare=prepare)
    shared = prepare()
    cached = time_call(compile_one, ctx.settings, prepare=lambda: shared)
    out["extra"] = {"fresh_object": True, "warm_cached": summarize(cached["values"])}
    return out


def step_dem(ctx):
    from sdim.dem import DetectorErrorModel
    out = _compile_times(ctx, DetectorErrorModel.from_circuit)
    dem = _dem(ctx)
    out["extra"].update(mechanisms=len(dem.mechanisms), detectors=dem.num_detectors)
    return out


def step_frame_compile(ctx):
    from sdim import Program
    method = _sampler_settings(ctx).get("frame_method", "frame")
    _seed(ctx.settings)
    out = _compile_times(ctx, lambda c: Program(c).sample_detectors(1, dtype="auto", method=method))
    if _sampler_settings(ctx):
        out["extra"].update(_sampler_extra(ctx, "frame_compile"))
    return out


def step_frame_sample(ctx):
    program = _program(ctx)
    settings = _sampler_settings(ctx)
    kwargs = {"method": settings.get("frame_method", "frame"), "bit_packed": bool(settings.get("bit_packed"))}
    _seed(ctx.settings)
    out = time_per_shot(lambda n: program.sample_detectors(n, dtype="auto", **kwargs), ctx.settings)
    if settings:
        out["extra"] = _sampler_extra(ctx, "frame_sample")
    return out


def step_measure_sample(ctx):
    program = _program(ctx)
    _seed(ctx.settings)
    return time_per_shot(lambda n: program.sample_measurements(n, dtype="auto"), ctx.settings)


def step_dem_compile(ctx):
    fast = bool(_sampler_settings(ctx).get("dem_fast"))
    out = _compile_times(ctx, lambda dem: dem.compile_sampler(ctx.settings.seed, dtype="auto", fast=fast).sample(1),
                         model=True)
    if _sampler_settings(ctx):
        out["extra"].update(_sampler_extra(ctx, "dem_compile"))
    return out


def step_dem_sample(ctx):
    settings = _sampler_settings(ctx)
    if settings.get("dem_fast"):
        sampler = _dem(ctx).compile_sampler(ctx.settings.seed, dtype="auto", fast=True)
    else:
        sampler = _dem_sampler(ctx)
    bit_packed = bool(settings.get("bit_packed"))
    out = time_per_shot(lambda n: sampler.sample(n, bit_packed=bit_packed), ctx.settings)
    if settings:
        out["extra"] = _sampler_extra(ctx, "dem_sample")
    return out


def step_decoder_compile(ctx):
    from shepherd.decoder import Decoder
    name = ctx.settings.options.get("decoder", "pymatching")
    settings = _decoder_settings(ctx)
    out = _compile_times(ctx, lambda dem: Decoder.create(name, **settings).compile_decoder_for_dem(dem), model=True)
    out["extra"].update(_decoder_extra(ctx))
    return out


def _pool(ctx, columns: int) -> int:
    """Shots of a pre-sampled pool that fits in about 200 MB."""
    return int(max(1024, min(ctx.settings.max_shots, 2e8 // max(columns, 1))))


def step_decode(ctx):
    decoder = _decoder(ctx)
    n = _pool(ctx, ctx.ir.num_detectors)
    dets, _ = _dem_sampler(ctx).sample(n)
    settings = Settings.from_dict({**ctx.settings.to_dict(), "max_shots": n})
    out = time_per_shot(lambda k: decoder.decode_shots(dets[:k]), settings)
    out["extra"] = _decoder_extra(ctx)
    return out


def _stim_graph(ctx):
    """
    PyMatching built from stim's decomposed DEM of this circuit, which the stim adapter's `ler`
    (option `export_dem`) left in the exchange directory; a string saying why not otherwise.
    """
    if ctx.ir.d != 2:
        return "stim's graph is for d = 2 only"
    path = decomposed_dem_path(to_stim_text(ctx.ir))
    if not path or not os.path.exists(path):
        return f"no decomposed DEM from stim at {path} (run the stim job with export_dem first)"
    import pymatching
    return pymatching.Matching.from_detector_error_model_file(path)


def step_ler(ctx):
    """
    Failures of the decoder on `shots` shots of the DEM sampler (or the frame sampler).

    With the option `stim_graph`, the same shots are also decoded by PyMatching built from stim's
    decomposed DEM (see `_stim_graph`): extra "errors_stim_graph", and "discordant", the numbers of
    shots that only the first decoder fails and that only stim's graph fails.
    """
    import numpy as np
    decoder = _decoder(ctx)
    source = ctx.settings.options.get("ler_sampler", "dem")
    if source == "frame":
        program = _program(ctx)
        _seed(ctx.settings, 1)
        draw = lambda n: program.sample_detectors(n, dtype="auto")   # noqa: E731
    else:
        sampler = _dem(ctx).compile_sampler(ctx.settings.seed + 1, dtype="auto")
        draw = sampler.sample
    graph = _stim_graph(ctx) if ctx.settings.options.get("stim_graph") else None
    extra = {}
    if isinstance(graph, str):
        extra["stim_graph"] = graph
        graph = None
    errors = done = errors_graph = only_first = only_graph = 0
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        dets, obs = draw(n)
        pred = decoder.decode_shots(dets)
        failed = np.any((np.asarray(pred) - np.asarray(obs)) % ctx.ir.d != 0, axis=1)
        errors += int(failed.sum())
        if graph is not None:
            other = np.any(graph.decode_batch(np.asarray(dets, dtype=np.uint8)) != np.asarray(obs) % 2, axis=1)
            errors_graph += int(other.sum())
            only_first += int((failed & ~other).sum())
            only_graph += int((other & ~failed).sum())
        done += n
    if graph is not None:
        extra.update(errors_stim_graph=errors_graph, interval_stim_graph=wilson(errors_graph, done),
                     discordant=[only_first, only_graph])
    return {"unit": "rate", "values": [], "shots": done,
            "extra": {"errors": errors, "shots": done, "rate": errors / done, "interval": wilson(errors, done),
                      "sampler": source, **_decoder_extra(ctx), **extra}}


def _stats(ctx, draw) -> dict:
    acc = StatsAccumulator(ctx.ir.num_detectors, ctx.ir.num_observables, ctx.ir.d,
                           pairs=ctx.ir.num_detectors + ctx.ir.num_observables <= ctx.settings.options.get("max_pair_columns", 512))
    done = 0
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        dets, obs = draw(n)
        acc.add(dets, obs)
        done += n
    return {"unit": "shots", "values": [], "shots": done, "extra": {"stats": acc.to_dict()}}


def step_stats_frame(ctx):
    program = _program(ctx)
    _seed(ctx.settings, 2)
    return _stats(ctx, lambda n: program.sample_detectors(n, dtype="auto"))


def step_stats_dem(ctx):
    sampler = _dem(ctx).compile_sampler(ctx.settings.seed + 3, dtype="auto")
    return _stats(ctx, sampler.sample)


def step_stats_measure(ctx):
    """Statistics of the M records (no observables), at most `max_pair_columns` records for pairs."""
    import numpy as np
    program = _program(ctx)
    cols = measurement_columns(_circuit(ctx))
    _seed(ctx.settings, 4)
    acc = StatsAccumulator(len(cols), 0, ctx.ir.d,
                           pairs=len(cols) <= ctx.settings.options.get("max_pair_columns", 512))
    done = 0
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        m = program.sample_measurements(n, dtype="auto")[:, cols]
        acc.add(m, np.zeros((n, 0), dtype=np.int64))
        done += n
    return {"unit": "shots", "values": [], "shots": done, "extra": {"stats": acc.to_dict()}}


def step_dem_lines(ctx):
    """The DEM's line mechanisms as [probability that the line moves, detectors, observables]."""
    dem = _dem(ctx)
    d = ctx.ir.d
    lines = dem.to_lines()
    nd = dem.num_detectors
    out = []
    for mech in lines.mechanisms:
        (gen,) = mech.generators
        dets = sorted([t, int(v)] for t, v in gen.items() if t < nd)
        obs = sorted([t - nd, int(v)] for t, v in gen.items() if t >= nd)
        # A line fires with `probability` and then adds a uniform multiple of its vector, zero
        # included, so it moves with probability * (d - 1) / d.
        out.append([mech.probability * (d - 1) / d, dets, obs])
    return {"unit": "lines", "values": [], "extra": {"lines": out, "mechanisms": len(dem.mechanisms)}}


def _without_fresh_resets(ir: MemoryCircuit) -> MemoryCircuit:
    """The circuit without the R ops that come before any other use of their qudit (they act on |0>)."""
    import dataclasses
    used, ops = set(), []
    for op in ir.ops:
        if op.name == "R" and not used & set(op.targets):
            used.update(op.targets)
            continue
        used.update(op.targets)
        ops.append(op)
    return dataclasses.replace(ir, ops=ops)


def _record_values(circuit, results) -> list[int]:
    """The M records of a one-shot `Program.simulate` in record order (RESET adds a round too)."""
    rounds: dict[int, int] = {}
    values = []
    for op in circuit.operations:
        if op.name in ("M", "M_X", "RESET"):
            q = op.qudit_index
            k = rounds.get(q, 0)
            rounds[q] = k + 1
            if op.name != "RESET":
                values.append(int(results[q][k][0].measurement_value))
    return values


def step_tableau_run(ctx):
    """
    One noiseless shot on the tableau, `Program(circuit).simulate(shots=1)`, of the spec without
    noise. With `options["tableau_resets"]` False (the default) the R ops that only act on |0>
    (every R of the fresh_ancillas form) are left out, so the gate list is the one a simulator
    without reset runs; extra["with_resets_s"] is one run with them.
    """
    import time
    import numpy as np
    from sdim import Program
    from circuits import build, detector_values
    ir = build(ctx.spec.replace(noise="none"))
    keep = ctx.settings.options.get("tableau_resets", False)
    c = to_sdim(ir if keep else _without_fresh_resets(ir))
    _seed(ctx.settings, 5)
    out = time_call(lambda: Program(c).simulate(shots=1), ctx.settings)
    program = Program(c)
    program.simulate(shots=1)
    m = np.array([_record_values(c, program.measurement_results)], dtype=np.int64)
    dets, obs = detector_values(ir, m)
    extra = {"qudits": ir.num_qudits, "resets": keep, "nonzero_detectors": int(np.count_nonzero(dets)),
             "nonzero_observables": int(np.count_nonzero(obs)), "detectors": int(dets.shape[1])}
    if not keep:
        full = to_sdim(ir)
        t = time.perf_counter()
        Program(full).simulate(shots=1)
        extra["with_resets_s"] = time.perf_counter() - t
    # The same shot through the array API, like-for-like with a simulator that returns plain
    # outcomes (sdim builds a MeasurementResult per outcome in simulate): the timings and whether
    # its M columns are the record of simulate's shot above under the same seed.
    # Use a fresh circuit for each API: reading c.operations above exposed a mutable list,
    # which must be checked and compiled afresh rather than using the store's cached runner.
    if "method" in inspect.signature(Program.sample_measurements).parameters:
        fresh = to_sdim(ir if keep else _without_fresh_resets(ir))
        _seed(ctx.settings, 5)
        array = time_call(lambda: Program(fresh).sample_measurements(1, method="tableau"), ctx.settings)
        _seed(ctx.settings, 5)
        expected = Program(c)
        expected.simulate(shots=1)
        _seed(ctx.settings, 5)
        row = Program(c).sample_measurements(1, method="tableau")[0]
        is_m = [op.name in ("M", "M_X") for op in c.operations if op.name in ("M", "M_X", "RESET")]
        extra["array_first_s"] = array["first"]
        extra["array_values_s"] = array["values"]
        extra["array_matches"] = row[np.array(is_m, dtype=bool)].tolist() == _record_values(c, expected.measurement_results)
    out["extra"] = extra
    return out


STEPS = {
    "build": Step(step_build),
    "dem": Step(step_dem, ("build",)),
    "frame_compile": Step(step_frame_compile, ("build",)),
    "frame_sample": Step(step_frame_sample, ("build",)),
    "measure_sample": Step(step_measure_sample, ("build",)),
    "dem_compile": Step(step_dem_compile, ("dem",)),
    "dem_sample": Step(step_dem_sample, ("dem",)),
    "decoder_compile": Step(step_decoder_compile, ("dem",)),
    "decode": Step(step_decode, ("dem", "decoder_compile")),
    "ler": Step(step_ler, ("dem", "decoder_compile")),
    "stats_frame": Step(step_stats_frame, ("build",)),
    "stats_dem": Step(step_stats_dem, ("dem",)),
    "stats_measure": Step(step_stats_measure, ("build",)),
    "dem_lines": Step(step_dem_lines, ("dem",)),
    "tableau_run": Step(step_tableau_run),
}


if __name__ == "__main__":
    serve("sdim", versions, STEPS)
