"""
Review: time single cells with the harness's own Context/steps, in one fresh process per call.

    python bench_cells.py <tool> <step> <family> <L> [options-json]

tool: sdim | xtim | stim. Extra sdim-only steps: frame_compile_fresh, dem_fresh, dem_compile_fresh,
decoder_compile_fresh (a new Circuit/DEM per repetition, built outside the timer).
Prints one JSON line: first, median, min, max, unit.
"""
import importlib, json, sys, time, statistics
sys.path.insert(0, __file__.rsplit("/review/", 1)[0])
from circuits import Spec
from harness import Settings, Context, time_call

tool, step, family, L = sys.argv[1:5]
opts = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
spec = Spec(family, int(L), d=2, rotated=True, noise="dep", p=0.001)
settings = Settings(options=opts)
ctx = Context(spec, settings)
mod = importlib.import_module(f"adapters.{tool}_adapter")

def fresh_timer(setup, call):
    vals = []
    for i in range(1 + settings.warmups + settings.repeats):
        arg = setup()
        t = time.perf_counter(); call(arg); vals.append(time.perf_counter() - t)
    return {"first": vals[0], "values": vals[1 + settings.warmups:], "unit": "s"}

if step.endswith("_fresh"):
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder
    from adapters.sdim_adapter import to_sdim
    mk = lambda: to_sdim(ctx.ir)
    if step == "frame_compile_fresh":
        r = fresh_timer(mk, lambda c: Program(c).sample_detectors(1, dtype="auto"))
    elif step == "dem_fresh":
        r = fresh_timer(mk, lambda c: DetectorErrorModel.from_circuit(c))
    elif step == "dem_compile_fresh":
        r = fresh_timer(lambda: DetectorErrorModel.from_circuit(mk()), lambda d: d.compile_sampler(12345, dtype="auto").sample(1))
    else:
        r = fresh_timer(lambda: DetectorErrorModel.from_circuit(mk()), lambda d: Decoder.create("pymatching").compile_decoder_for_dem(d))
else:
    r = getattr(mod, f"step_{step}")(ctx)
v = r["values"]
print(json.dumps({"tool": tool, "step": step, "family": family, "L": int(L), "opts": opts, "first": r["first"],
                  "median": statistics.median(v), "min": min(v), "max": max(v), "unit": r["unit"]}))
