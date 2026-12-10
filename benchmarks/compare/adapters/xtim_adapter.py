"""
The xtim adapter: runs the comparison's steps with xtim, a qubit simulator.

Run by run.py with the Python of xtim's environment; see harness.py for the protocol. xtim reads
stim's circuit text, which `circuits.to_stim_text` writes from the IR, so every step starts from
that text. The steps use xtim's documented entry points:

- build: `xtim.Circuit(text)`, which parses the text.
- dem: `Circuit.detector_error_model_text()`, the stim-format DEM (exact, no approximation of
  disjoint errors, no decomposition).
- frame_*: the twirl record sampler, `xtim.compile_twirl_sampler(text, selfcheck=0,
  decisions=False)`, which is what `Circuit.compile_detector_sampler` wraps. It draws each noise
  channel as one mechanism with its disjoint alternatives, so it is xtim's circuit-level sampler.
- dem_*: `xtim.XdemSampler(dem_text)`, whose `sample(..., status=False, compute_cspace=False)` is
  its fastest documented call for detectors and observables.
- stats_*: the same samplers (the twirl sampler with its default self-check window on).
- dem_lines: the error lines of the DEM text, and the lines of its decomposed form.

Samples come back bit-packed (stim's b8 order); the per-shot cells time that native output, and
`extra["unpack_s_per_shot"]` gives the cost of unpacking to one byte per value. Every sampling
call takes `threads=settings.threads`. xtim has no decoder of its own, no raw measurement
records, and only qubits.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits import stim_instructions, to_stim_text  # noqa: E402
from harness import NotSupported, Refused, Settings, Step, StatsAccumulator, serve, time_call, time_per_shot  # noqa: E402


def versions() -> dict:
    import json
    import numpy
    import xtim
    out = {"xtim": xtim.__version__, "engine": xtim.ENGINE_VERSION, "numpy": numpy.__version__}
    try:
        from importlib.metadata import distribution
        url = json.loads(distribution("xtim").read_text("direct_url.json") or "{}")
        commit = url.get("vcs_info", {}).get("commit_id")
        if commit:
            out["xtim_commit"] = commit[:12]
    except Exception:
        pass
    return out


def _qubits(ctx) -> None:
    if ctx.ir.d != 2:
        raise NotSupported(f"xtim simulates qubits only (d = 2); this circuit has d = {ctx.ir.d}")


def _text(ctx) -> str:
    _qubits(ctx)
    return ctx.get("text", lambda: to_stim_text(ctx.ir))


def _circuit(ctx):
    import xtim
    return ctx.get("circuit", lambda: xtim.Circuit(_text(ctx)))


def _dem_text(ctx) -> str:
    return ctx.get("dem_text", lambda: _export(_circuit(ctx)))


def _export(circuit, **options) -> str:
    import xtim
    try:
        return circuit.detector_error_model_text(**options)
    except xtim.XtimError as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _twirl(text: str, selfcheck: int = 0):
    import xtim
    try:
        return xtim.compile_twirl_sampler(text, selfcheck=selfcheck, decisions=False)
    except xtim.XtimError as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _frame_sampler(ctx):
    return ctx.get("frame_sampler", lambda: _twirl(_text(ctx)))


def _dem_sampler(ctx):
    import xtim
    return ctx.get("dem_sampler", lambda: xtim.XdemSampler(_dem_text(ctx)))


class _Seeds:
    """A new seed for every call, so that repeated timed calls draw new shots."""

    def __init__(self, start: int):
        self.next = start

    def __call__(self) -> int:
        self.next += 1
        return self.next


def _unpack(packed, n: int):
    import numpy as np
    return np.unpackbits(packed, axis=1, bitorder="little", count=n)


def _unpack_cost(packed: tuple, shape: tuple) -> float:
    """Seconds per shot of unpacking (dets, obs) to one byte per value, the best of three."""
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        _unpack(packed[0], shape[0])
        _unpack(packed[1], shape[1])
        best = min(best, time.perf_counter() - t)
    return best / max(len(packed[0]), 1)


def _sample_dem(sampler, n: int, seed: int, threads: int):
    return sampler.sample(n, seed=seed, threads=threads, status=False, compute_cspace=False)


# --------------------------------------------------------------------------------------------
# Steps


def step_build(ctx):
    """Time of `xtim.Circuit(to_stim_text(ir))`; extra: the parse alone and a check of the counts."""
    import xtim
    _qubits(ctx)
    text = _text(ctx)
    out = time_call(lambda: xtim.Circuit(to_stim_text(ctx.ir)), ctx.settings)
    parse = time_call(lambda: xtim.Circuit(text), Settings(repeats=ctx.settings.repeats, warmups=0))
    c = _circuit(ctx)
    ir = ctx.ir
    expected = {"num_qubits": ir.num_qudits,
                "num_measurements": sum(len(op.targets) for op in ir.ops if op.name == "M"),
                "num_detectors": ir.num_detectors, "num_observables": ir.num_observables}
    got = {k: int(getattr(c, k)) for k in expected}
    if got != expected:
        raise RuntimeError(f"xtim parsed different counts: {got} against {expected}")
    out["extra"] = {"parse_median_s": sorted(parse["values"])[len(parse["values"]) // 2],
                    "instructions": len(stim_instructions(ir)), "text_bytes": len(text), "counts": got}
    return out


def step_dem(ctx):
    c = _circuit(ctx)
    out = time_call(lambda: _export(c), ctx.settings)
    lines = [ln for ln in _dem_text(ctx).splitlines() if ln.startswith("error")]
    out["extra"] = {"mechanisms": len(lines), "detectors": ctx.ir.num_detectors}
    return out


def step_frame_compile(ctx):
    text = _text(ctx)
    seeds = _Seeds(ctx.settings.seed)
    t = ctx.settings.threads
    return time_call(lambda: _twirl(text).sample(1, seed=seeds(), threads=t), ctx.settings)


def step_frame_sample(ctx):
    sampler = _frame_sampler(ctx)
    seeds = _Seeds(ctx.settings.seed + 10_000)
    t = ctx.settings.threads
    out = time_per_shot(lambda n: sampler.sample(n, seed=seeds(), threads=t), ctx.settings)
    packed = sampler.sample(min(out["shots"], 1 << 16), seed=seeds(), threads=t)
    out["extra"] = {"unpack_s_per_shot": _unpack_cost(packed, (ctx.ir.num_detectors, ctx.ir.num_observables)),
                    "output": "bit-packed uint8 (stim b8)"}
    return out


def step_measure_sample(ctx):
    import xtim
    _qubits(ctx)
    sampler = _circuit(ctx).compile_detector_sampler(seed=ctx.settings.seed)
    try:
        sampler.sample(1, return_measurements=True)
    except xtim.XtimError as e:
        raise NotSupported(f"xtim's sampler serves detectors and observables only ({type(e).__name__}: "
                           f"{str(e).splitlines()[0][:160]})") from e
    raise RuntimeError("xtim returned raw measurement records, which its documentation says it does not serve")


def step_dem_compile(ctx):
    import xtim
    text = _dem_text(ctx)
    seeds = _Seeds(ctx.settings.seed + 20_000)
    t = ctx.settings.threads
    return time_call(lambda: _sample_dem(xtim.XdemSampler(text), 1, seeds(), t), ctx.settings)


def step_dem_sample(ctx):
    sampler = _dem_sampler(ctx)
    seeds = _Seeds(ctx.settings.seed + 30_000)
    t = ctx.settings.threads
    out = time_per_shot(lambda n: _sample_dem(sampler, n, seeds(), t), ctx.settings)
    packed = _sample_dem(sampler, min(out["shots"], 1 << 16), seeds(), t)
    out["extra"] = {"unpack_s_per_shot": _unpack_cost(packed, (ctx.ir.num_detectors, ctx.ir.num_observables)),
                    "output": "bit-packed uint8 (stim b8)"}
    return out


NO_DECODER = ("xtim has no decoder of its own: it exports the stim-format DEM for an external decoder "
              "(pymatching or ldpc, its optional `decode` extra)")


def step_no_decoder(ctx):
    _qubits(ctx)
    raise NotSupported(NO_DECODER)


def _stats(ctx, draw, seed0: int) -> dict:
    nd, no = ctx.ir.num_detectors, ctx.ir.num_observables
    acc = StatsAccumulator(nd, no, ctx.ir.d,
                           pairs=nd + no <= ctx.settings.options.get("max_pair_columns", 512))
    done = i = 0
    while done < ctx.settings.shots:
        n = min(ctx.settings.chunk, ctx.settings.shots - done)
        dets, obs = draw(n, seed0 + i)
        acc.add(_unpack(dets, nd), _unpack(obs, no))
        done += n
        i += 1
    return {"unit": "shots", "values": [], "shots": done, "extra": {"stats": acc.to_dict()}}


def step_stats_frame(ctx):
    # The default self-check window: the engine re-checks its first fired shots against its oracles.
    sampler = ctx.get("stats_sampler", lambda: _twirl(_text(ctx), selfcheck=2000))
    t = ctx.settings.threads
    return _stats(ctx, lambda n, s: sampler.sample(n, seed=s, threads=t), ctx.settings.seed * 1000 + 200_000)


def step_stats_dem(ctx):
    sampler = _dem_sampler(ctx)
    t = ctx.settings.threads
    return _stats(ctx, lambda n, s: _sample_dem(sampler, n, s, t), ctx.settings.seed * 1000 + 300_000)


def parse_dem_lines(text: str, num_detectors: int) -> list:
    """
    The error lines of a stim-format DEM as [p, [[det, 1], ...], [[obs, 1], ...], components]:
    `components` is the number of `^`-separated parts, whose symptoms are XORed into one.

    Raises:
        NotSupported: For a `repeat` block or an error line that is not `error(p)`.
    """
    out = []
    shift = 0
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("shift_detectors"):
            shift += int(line.split()[-1])
            continue
        if line.startswith(("detector", "logical_observable")):
            continue
        if line.startswith("repeat"):
            raise NotSupported("the DEM has a repeat block")
        if not line.startswith("error("):
            raise NotSupported(f"unexpected DEM line {line[:80]!r}")
        head, _, rest = line.partition(")")
        p = float(head[len("error("):])
        dets, obs = set(), set()
        for tok in rest.split():
            if tok == "^":
                continue
            target = dets if tok[0] == "D" else obs
            k = int(tok[1:]) + (shift if tok[0] == "D" else 0)
            target ^= {k}
        if any(k >= num_detectors for k in dets):
            raise RuntimeError(f"detector index out of range in {line!r}")
        out.append([p, [[k, 1] for k in sorted(dets)], [[k, 1] for k in sorted(obs)], rest.count("^") + 1])
    return out


def step_dem_lines(ctx):
    """The DEM's lines as [probability, detectors, observables], and those of its decomposed form."""
    text = _dem_text(ctx)
    nd = ctx.ir.num_detectors
    lines = parse_dem_lines(text, nd)
    extra = {"lines": [ln[:3] for ln in lines], "mechanisms": len(lines)}
    try:
        decomposed = parse_dem_lines(_export(_circuit(ctx), decompose_errors=True), nd)
        extra["decomposed"] = {"lines": [ln[:3] for ln in decomposed],
                               "split": sum(1 for ln in decomposed if ln[3] > 1),
                               "max_parts": max((ln[3] for ln in decomposed), default=0)}
    except (Refused, NotSupported) as e:
        extra["decomposed"] = {"error": str(e)[:300]}
    return {"unit": "lines", "values": [], "extra": extra}


STEPS = {
    "build": Step(step_build),
    "dem": Step(step_dem),
    "frame_compile": Step(step_frame_compile),
    "frame_sample": Step(step_frame_sample),
    "measure_sample": Step(step_measure_sample),
    "dem_compile": Step(step_dem_compile),
    "dem_sample": Step(step_dem_sample),
    "decoder_compile": Step(step_no_decoder),
    "decode": Step(step_no_decoder),
    "ler": Step(step_no_decoder),
    "stats_frame": Step(step_stats_frame),
    "stats_dem": Step(step_stats_dem),
    "stats_measure": Step(step_measure_sample),
    "dem_lines": Step(step_dem_lines),
}


if __name__ == "__main__":
    serve("xtim", versions, STEPS)
