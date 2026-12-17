"""
The stim adapter: runs the comparison's steps with stim, and decodes with PyMatching.

Run by run.py with the Python of the stim environment (--python stim=PATH or COMPARE_PYTHON_STIM,
see the "stim" section of the README); see harness.py for the protocol. stim simulates qubits only, so
every step of a circuit with q > 2 reports "not supported".

What each step does, through stim's Python API:

- build: `to_stim_text(ir)` and `stim.Circuit(text)`, the writer and stim's parser. The parsed
  circuit is checked op by op against `circuits.stim_instructions` (`check_parsed`); a mismatch
  fails the step. extra: the parser alone, and the number of IR ops checked.
- dem: `circuit.detector_error_model()` with stim's defaults, which do not decompose errors, as
  sdim's `DetectorErrorModel.from_circuit` does not. extra: the same call with
  `decompose_errors=True`, the model PyMatching is built from.
- frame_compile: `circuit.compile_detector_sampler()` and one shot. stim's sampler takes a
  noiseless reference sample when it is compiled.
- frame_sample: `sampler.sample(n, separate_observables=True, bit_packed=True)`, uint8 arrays
  with 8 detectors per byte.
- measure_sample: `circuit.compile_sampler().sample(n, bit_packed=True)`.
- dem_compile, dem_sample: `dem.compile_sampler()` and one shot; `sample(n, bit_packed=True)`.
- frame_sample_unpacked, measure_sample_unpacked, dem_sample_unpacked: the same samplers with
  `bit_packed=False` (one bool per detector or measurement, the form sdim returns). These are
  extra step names of this adapter, meant to run after every other step of a job: freeing an
  unpacked batch of about 10**6 shots raises glibc's dynamic mmap threshold, after which
  bit-packed sampling in the same process ran 3 to 5 times slower (rotated d = 3, stim 1.16.0).
- decoder_compile: `pymatching.Matching.from_detector_error_model(dem)` on the decomposed model.
- decode: `matching.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True)` on
  bit-packed detection events from the DEM sampler.
- ler: failures of that decoder in `shots` shots of the circuit sampler (option
  `ler_sampler="frame"`) or of the DEM sampler (the default, as in the sdim adapter). With the
  option `export_dem`, the decomposed model is also written to the runner's exchange directory
  (`harness.decomposed_dem_path`), where the sdim adapter's `ler` with `stim_graph` reads it.
- stats_frame, stats_dem: unpacked samples of either sampler into a `StatsAccumulator`.
- dem_lines: the undecomposed model, flattened, as [probability, detectors, observables] per
  error instruction, in the form of the sdim adapter's `dem_lines`.
- tableau_run: one noiseless shot on stim's tableau simulator, `stim.TableauSimulator(seed=...)`
  and `do_circuit` on the parsed circuit, of the gate list of the sdim adapter's `tableau_run`
  (the spec without noise, without the R ops that act on |0>).
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import MemoryCircuit, stim_instructions, to_stim_text  # noqa: E402
from harness import (NotSupported, Settings, Step, StatsAccumulator, decomposed_dem_path, serve,  # noqa: E402
                     time_call, time_per_shot, wilson)


def check_parsed(parsed, ir: MemoryCircuit) -> int:
    """
    Checks a parsed `stim.Circuit` against the IR, op by op.

    stim fuses consecutive instructions of the same gate and arguments ("H 0" and "H 1" become
    "H 0 1"), so each IR op is matched to the next run of targets of the current stim
    instruction. Names, arguments (exactly; the observable index of OBSERVABLE_INCLUDE included),
    qubit targets and record lookbacks must all agree, and every stim instruction must be used.

    Returns:
        int: The number of IR ops checked.

    Raises:
        ValueError: At the first difference, naming the op.
    """
    expected = stim_instructions(ir)
    ops = list(parsed)
    k = pos = 0
    for i, (name, targets, args, looks) in enumerate(expected):
        if k >= len(ops):
            raise ValueError(f"stim parsed {len(ops)} instructions, which end before IR op {i} ({name})")
        op = ops[k]
        where = f"IR op {i} ({name} {targets or looks}) against stim instruction {k} ({op})"
        if op.name != name:
            raise ValueError(f"name differs: {where}")
        if tuple(op.gate_args_copy()) != tuple(float(a) for a in args):
            raise ValueError(f"arguments differ: {where}")
        tg = op.targets_copy()
        if looks:
            got = tuple(t.value for t in tg if t.is_measurement_record_target)
            if len(got) != len(tg) or got != tuple(looks):
                raise ValueError(f"record lookbacks differ: {where}")
            k += 1
            continue
        if not targets:
            if tg or pos:
                raise ValueError(f"targets differ: {where}")
            k += 1
            continue
        part = tg[pos:pos + len(targets)]
        if len(part) != len(targets) or any(not t.is_qubit_target for t in part) \
                or tuple(t.value for t in part) != tuple(targets):
            raise ValueError(f"targets differ: {where}")
        pos += len(targets)
        if pos == len(tg):
            k, pos = k + 1, 0
    if k != len(ops) or pos:
        raise ValueError(f"stim parsed {len(ops)} instructions, {len(ops) - k} more than the IR has")
    return len(expected)


def versions() -> dict:
    import numpy
    import pymatching
    import stim
    out = {"stim": stim.__version__, "pymatching": pymatching.__version__, "numpy": numpy.__version__,
           # The extension module stim picked for this CPU (stim's own runtime dispatch).
           "stim_module": stim.Circuit.__module__}
    return out


def _require_qubits(ctx) -> None:
    if ctx.ir.d != 2:
        raise NotSupported(f"stim simulates qubits only; this circuit has q = {ctx.ir.d}")


def _text(ctx) -> str:
    _require_qubits(ctx)
    return ctx.get("text", lambda: to_stim_text(ctx.ir))


def _circuit(ctx):
    import stim
    return ctx.get("circuit", lambda: stim.Circuit(_text(ctx)))


def _dem(ctx):
    return ctx.get("dem", lambda: _circuit(ctx).detector_error_model())


def _dem_decomposed(ctx):
    return ctx.get("dem_decomposed", lambda: _circuit(ctx).detector_error_model(decompose_errors=True))


def _matching(ctx):
    import pymatching
    return ctx.get("matching", lambda: pymatching.Matching.from_detector_error_model(_dem_decomposed(ctx)))


def _summary(out: dict) -> dict:
    import statistics
    v = out["values"]
    return {"first": out["first"], "median": statistics.median(v), "min": min(v), "max": max(v)}


def step_build(ctx):
    import stim
    _require_qubits(ctx)
    ir = ctx.ir
    out = time_call(lambda: stim.Circuit(to_stim_text(ir)), ctx.settings)
    text = _text(ctx)
    parse = time_call(lambda: stim.Circuit(text), ctx.settings)
    c = _circuit(ctx)
    checked = check_parsed(c, ir)
    if (c.num_detectors, c.num_observables) != (ir.num_detectors, ir.num_observables):
        raise ValueError(f"stim counts {c.num_detectors} detectors and {c.num_observables} observables, "
                         f"the IR {ir.num_detectors} and {ir.num_observables}")
    out["extra"] = {"parse": _summary(parse), "ops_checked": checked, "instructions": len(c),
                    "qubits": c.num_qubits, "detectors": c.num_detectors,
                    "observables": c.num_observables}
    return out


def step_dem(ctx):
    c = _circuit(ctx)
    out = time_call(lambda: c.detector_error_model(), ctx.settings)
    decomposed = time_call(lambda: c.detector_error_model(decompose_errors=True), ctx.settings)
    dem = _dem(ctx)
    out["extra"] = {"options": "stim defaults (decompose_errors=False)", "mechanisms": dem.num_errors,
                    "detectors": dem.num_detectors, "decomposed": _summary(decomposed),
                    "decomposed_mechanisms": _dem_decomposed(ctx).num_errors}
    return out


def step_frame_compile(ctx):
    c = _circuit(ctx)
    seed = ctx.settings.seed
    out = time_call(lambda: c.compile_detector_sampler(seed=seed).sample(1, separate_observables=True,
                                                                        bit_packed=True), ctx.settings)
    out["extra"] = {"api": "compile_detector_sampler(seed) + sample(1)"}
    return out


def step_frame_sample(ctx):
    sampler = _circuit(ctx).compile_detector_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n, separate_observables=True, bit_packed=True), ctx.settings)
    out["extra"] = {"api": "sample(n, separate_observables=True, bit_packed=True)"}
    return out


def step_frame_sample_unpacked(ctx):
    sampler = _circuit(ctx).compile_detector_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n, separate_observables=True), ctx.settings)
    out["extra"] = {"api": "sample(n, separate_observables=True)"}
    return out


def step_measure_sample(ctx):
    sampler = _circuit(ctx).compile_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n, bit_packed=True), ctx.settings)
    out["extra"] = {"api": "compile_sampler(seed).sample(n, bit_packed=True)"}
    return out


def step_measure_sample_unpacked(ctx):
    sampler = _circuit(ctx).compile_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n), ctx.settings)
    out["extra"] = {"api": "compile_sampler(seed).sample(n)"}
    return out


def step_dem_compile(ctx):
    dem = _dem(ctx)
    seed = ctx.settings.seed
    out = time_call(lambda: dem.compile_sampler(seed=seed).sample(1, bit_packed=True), ctx.settings)
    out["extra"] = {"api": "dem.compile_sampler(seed) + sample(1)"}
    return out


def step_dem_sample(ctx):
    sampler = _dem(ctx).compile_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n, bit_packed=True), ctx.settings)
    out["extra"] = {"api": "sample(n, bit_packed=True)"}
    return out


def step_dem_sample_unpacked(ctx):
    sampler = _dem(ctx).compile_sampler(seed=ctx.settings.seed)
    out = time_per_shot(lambda n: sampler.sample(n), ctx.settings)
    out["extra"] = {"api": "sample(n)"}
    return out


def step_decoder_compile(ctx):
    import pymatching
    dem = _dem_decomposed(ctx)
    out = time_call(lambda: pymatching.Matching.from_detector_error_model(dem), ctx.settings)
    out["extra"] = {"decoder": "pymatching", "dem": "decompose_errors=True"}
    return out


def _pool(ctx, columns: int) -> int:
    """Shots of the pre-sampled pool: the same count as the sdim adapter's."""
    return int(max(1024, min(ctx.settings.max_shots, 2e8 // max(columns, 1))))


def step_decode(ctx):
    matching = _matching(ctx)
    n = _pool(ctx, ctx.ir.num_detectors)
    dets, _, _ = _dem(ctx).compile_sampler(seed=ctx.settings.seed).sample(n, bit_packed=True)
    settings = Settings.from_dict({**ctx.settings.to_dict(), "max_shots": n})
    out = time_per_shot(lambda k: matching.decode_batch(dets[:k], bit_packed_shots=True,
                                                        bit_packed_predictions=True), settings)
    out["extra"] = {"decoder": "pymatching", "api": "decode_batch(bit_packed_shots=True, bit_packed_predictions=True)"}
    return out


def step_ler(ctx):
    """Failures of PyMatching on `shots` shots of the DEM sampler (or the circuit sampler)."""
    import numpy as np
    matching = _matching(ctx)
    source = ctx.settings.options.get("ler_sampler", "dem")
    if source == "frame":
        sampler = _circuit(ctx).compile_detector_sampler(seed=ctx.settings.seed + 1)
        draw = lambda n: sampler.sample(n, separate_observables=True, bit_packed=True)   # noqa: E731
    else:
        dem_sampler = _dem(ctx).compile_sampler(seed=ctx.settings.seed + 1)
        draw = lambda n: dem_sampler.sample(n, bit_packed=True)[:2]   # noqa: E731
    extra = {}
    if ctx.settings.options.get("export_dem"):
        path = decomposed_dem_path(_text(ctx))
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            _dem_decomposed(ctx).to_file(path + ".part")
            os.replace(path + ".part", path)
            extra["exported_dem"] = os.path.basename(path)
    errors = done = 0
    t = time.perf_counter()
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        dets, obs = draw(n)
        pred = matching.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True)
        errors += int(np.any(pred != obs, axis=1).sum())
        done += n
    return {"unit": "rate", "values": [], "shots": done,
            "extra": {"errors": errors, "shots": done, "rate": errors / done, "interval": wilson(errors, done),
                      "sampler": source, "decoder": "pymatching", "seconds": time.perf_counter() - t, **extra}}


def _stats(ctx, draw) -> dict:
    acc = StatsAccumulator(ctx.ir.num_detectors, ctx.ir.num_observables, ctx.ir.d,
                           pairs=ctx.ir.num_detectors + ctx.ir.num_observables
                           <= ctx.settings.options.get("max_pair_columns", 512))
    done = 0
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        dets, obs = draw(n)
        acc.add(dets, obs)
        done += n
    return {"unit": "shots", "values": [], "shots": done, "extra": {"stats": acc.to_dict()}}


def step_stats_frame(ctx):
    sampler = _circuit(ctx).compile_detector_sampler(seed=ctx.settings.seed + 2)
    return _stats(ctx, lambda n: sampler.sample(n, separate_observables=True))


def step_stats_dem(ctx):
    sampler = _dem(ctx).compile_sampler(seed=ctx.settings.seed + 3)
    return _stats(ctx, lambda n: sampler.sample(n)[:2])


def step_dem_lines(ctx):
    """The undecomposed DEM as [probability, detectors, observables] per error instruction."""
    dem = _dem(ctx).flattened()
    out = []
    for inst in dem:
        if inst.type != "error":
            continue
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append([t.val, 1])
            elif t.is_logical_observable_id():
                obs.append([t.val, 1])
            else:
                raise ValueError(f"unexpected target {t} in an undecomposed model")
        out.append([inst.args_copy()[0], sorted(dets), sorted(obs)])
    return {"unit": "lines", "values": [], "extra": {"lines": out, "mechanisms": len(out)}}


def _without_fresh_resets(ir: MemoryCircuit) -> MemoryCircuit:
    """The circuit without the R ops that come before any other use of their qudit, as in the sdim adapter."""
    import dataclasses
    used, ops = set(), []
    for op in ir.ops:
        if op.name == "R" and not used & set(op.targets):
            used.update(op.targets)
            continue
        used.update(op.targets)
        ops.append(op)
    return dataclasses.replace(ir, ops=ops)


def step_tableau_run(ctx):
    """One noiseless shot on the tableau: TableauSimulator(seed) and do_circuit, of the parsed circuit."""
    import numpy as np
    import stim
    from circuits import build, detector_values
    _require_qubits(ctx)
    ir = build(ctx.spec.replace(noise="none"))
    c = stim.Circuit(to_stim_text(_without_fresh_resets(ir)))
    seed = ctx.settings.seed + 5

    def run():
        sim = stim.TableauSimulator(seed=seed)
        sim.do_circuit(c)
        return sim.current_measurement_record()

    out = time_call(run, ctx.settings)
    dets, obs = detector_values(ir, np.array([run()], dtype=np.int64))
    out["extra"] = {"api": "TableauSimulator(seed).do_circuit(c)", "qudits": ir.num_qudits,
                    "nonzero_detectors": int(np.count_nonzero(dets)),
                    "nonzero_observables": int(np.count_nonzero(obs)), "detectors": int(dets.shape[1])}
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
    "dem_lines": Step(step_dem_lines, ("dem",)),
    "frame_sample_unpacked": Step(step_frame_sample_unpacked, ("build",)),
    "measure_sample_unpacked": Step(step_measure_sample_unpacked, ("build",)),
    "dem_sample_unpacked": Step(step_dem_sample_unpacked, ("dem",)),
    "tableau_run": Step(step_tableau_run),
}


if __name__ == "__main__":
    serve("stim", versions, STEPS)
