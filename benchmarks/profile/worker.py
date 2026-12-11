"""
One profiling process: runs the comparison's sdim steps on one circuit and splits each step's
time into numba compile (or cache load), kernel time and Python set-up.

Run by run.py, which starts one fresh process per (circuit, cache state) and reads the JSON this
prints on its last line. The steps are those of `compare/adapters/sdim_adapter.py`, run in the
order of the comparison's speed jobs, in one process, so that the first call of a step holds the
compilation of the kernels no earlier step has compiled, as in the comparison.

Per step:

- first: the first call (16 shots for the per-shot steps), as the comparison times it.
- numba: seconds inside numba during that first call: compiling (the "numba:compile" events,
  outermost only), loading from the on-disk cache (`load_overload`), and the kernels compiled or
  loaded (name and count).
- warm: median, min and max of `repeats` calls after one warm-up (per shot for the per-shot steps).
- kernel: seconds inside numba kernels during one warm call, timed by wrapping every numba
  dispatcher that sdim and shepherd modules hold as a module attribute. Python set-up is warm
  minus kernel. A kernel called through another path (an object attribute) would count as Python.
- profile: the top functions of one warm call under cProfile, by own time and by cumulative time.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import random
import statistics
import sys
import time

T_START = time.perf_counter()

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(os.path.dirname(HERE), "compare")
sys.path.insert(0, COMPARE)
sys.path.insert(0, os.path.join(COMPARE, "adapters"))

STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
         "decoder_compile", "decode"]
PER_SHOT = ("frame_sample", "dem_sample", "decode")
SEED = 12345
MIN_SHOTS = 16


class NumbaWatch:
    """Seconds numba spends compiling and loading from its cache, and the kernels involved."""

    def __init__(self):
        import numba.core.event as ev
        from numba.core import caching
        self.compile_s = 0.0
        self.load_s = 0.0
        self.compiled: dict[str, int] = {}
        self.loaded: dict[str, int] = {}
        self._depth = 0
        self._t0 = 0.0
        watch = self

        class _Listener(ev.Listener):
            def on_start(self, event):
                d = event.data.get("dispatcher") if isinstance(event.data, dict) else None
                name = getattr(d, "__qualname__", None) or getattr(getattr(d, "py_func", None), "__qualname__", "?")
                mod = getattr(getattr(d, "py_func", None), "__module__", "")
                key = f"{mod}.{name}"
                watch.compiled[key] = watch.compiled.get(key, 0) + 1
                if watch._depth == 0:
                    watch._t0 = time.perf_counter()
                watch._depth += 1

            def on_end(self, event):
                watch._depth -= 1
                if watch._depth == 0:
                    watch.compile_s += time.perf_counter() - watch._t0

        ev.register("numba:compile", _Listener())
        original = caching.Cache.load_overload

        def load_overload(cache, sig, target_context):
            t = time.perf_counter()
            try:
                out = original(cache, sig, target_context)
            finally:
                if watch._depth == 0:
                    watch.load_s += time.perf_counter() - t
            if out is not None:
                key = cache._name
                watch.loaded[key] = watch.loaded.get(key, 0) + 1
            return out

        caching.Cache.load_overload = load_overload

    def snapshot(self):
        return self.compile_s, self.load_s, dict(self.compiled), dict(self.loaded)

    def since(self, snap) -> dict:
        c, l, comp, load = snap
        diff = lambda now, then: {k: v - then.get(k, 0) for k, v in now.items() if v - then.get(k, 0)}  # noqa: E731
        return {"compile_s": self.compile_s - c, "load_s": self.load_s - l,
                "compiled": diff(self.compiled, comp), "loaded": diff(self.loaded, load)}


class KernelTimer:
    """Wraps the numba dispatchers held by sdim and shepherd modules to time calls into them."""

    def __init__(self):
        self.seconds = 0.0
        self.calls = 0
        self.by_kernel: dict[str, list] = {}
        self._patched = []

    def __enter__(self):
        from numba.core.dispatcher import Dispatcher
        wrappers = {}
        for mname, mod in list(sys.modules.items()):
            if mod is None or not (mname.startswith("sdim") or mname.startswith("shepherd")):
                continue
            for attr, value in list(vars(mod).items()):
                if isinstance(value, Dispatcher):
                    if id(value) not in wrappers:
                        wrappers[id(value)] = self._wrap(value)
                    self._patched.append((mod, attr, value))
                    setattr(mod, attr, wrappers[id(value)])
        return self

    def _wrap(self, kernel):
        name = f"{kernel.py_func.__module__}.{kernel.py_func.__qualname__}"
        timer = self

        def wrapper(*args, **kwargs):
            t = time.perf_counter()
            try:
                return kernel(*args, **kwargs)
            finally:
                dt = time.perf_counter() - t
                timer.seconds += dt
                timer.calls += 1
                entry = timer.by_kernel.setdefault(name, [0, 0.0])
                entry[0] += 1
                entry[1] += dt
        return wrapper

    def __exit__(self, *exc):
        for mod, attr, value in self._patched:
            setattr(mod, attr, value)
        return False


def top_functions(profile: cProfile.Profile, sort: str, n: int) -> list:
    """[(function, own seconds, cumulative seconds, calls)] of the top n by `sort`."""
    stats = pstats.Stats(profile, stream=io.StringIO())
    rows = []
    for (path, line, func), (cc, nc, tt, ct, _) in stats.stats.items():
        short = path
        for marker in ("/sdim/", "/shepherd/src/", "/site-packages/", "/lib/python3"):
            if marker in path:
                short = path.split(marker, 1)[1]
                break
        rows.append((f"{short}:{line}({func})", tt, ct, nc))
    key = 1 if sort == "tottime" else 2
    rows.sort(key=lambda r: -r[key])
    return [[r[0], round(r[1], 6), round(r[2], 6), r[3]] for r in rows[:n]]


def cap_shots(args, ir) -> None:
    """Lowers --max-shots to --max-values over the detectors and observables, as the comparison's harness does."""
    width = max(ir.num_detectors + ir.num_observables, 1)
    args.max_shots = max(4096, min(args.max_shots, args.max_values // width))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON of a compare.circuits.Spec")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--target", type=float, default=0.5, help="seconds of one per-shot call")
    ap.add_argument("--max-shots", type=int, default=1 << 18)
    ap.add_argument("--max-values", type=int, default=1 << 27,
                    help="largest batch in values (shots times detectors and observables)")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--no-profile", action="store_true", help="skip the kernel and cProfile passes")
    ap.add_argument("--first-only", action="store_true", help="time the first call of each step only")
    ap.add_argument("--tool", default="sdim", choices=("sdim", "stim"))
    args = ap.parse_args()
    if args.tool == "stim":
        return run_stim(args)

    watch_import = time.perf_counter()
    import numpy as np
    import sdim  # noqa: F401
    import shepherd  # noqa: F401
    import_s = time.perf_counter() - watch_import
    watch = NumbaWatch()

    from circuits import Spec, build
    from sdim_adapter import to_sdim
    from sdim import Program
    from sdim.dem import DetectorErrorModel
    from shepherd.decoder import Decoder

    spec = Spec.from_dict(json.loads(args.spec))
    ir = build(spec)
    cap_shots(args, ir)
    cache: dict = {}

    def get(name, make):
        if name not in cache:
            cache[name] = make()
        return cache[name]

    circuit = lambda: get("circuit", lambda: to_sdim(ir))  # noqa: E731
    dem = lambda: get("dem", lambda: DetectorErrorModel.from_circuit(circuit()))  # noqa: E731
    program = lambda: get("program", lambda: Program(circuit()))  # noqa: E731
    dem_sampler = lambda: get("dem_sampler", lambda: dem().compile_sampler(SEED, dtype="auto"))  # noqa: E731
    decoder = lambda: get("decoder", lambda: Decoder.create("pymatching").compile_decoder_for_dem(dem()))  # noqa: E731

    def seed():
        random.seed(SEED)
        np.random.seed(SEED)

    def make(step):
        """(fn, per_shot): fn() for per-call steps, fn(n) for per-shot steps; prerequisites built here."""
        if step == "build":
            return (lambda: to_sdim(ir)), False
        if step == "dem":
            c = circuit()
            return (lambda: DetectorErrorModel.from_circuit(c)), False
        if step == "frame_compile":
            c = circuit()
            seed()
            return (lambda: Program(c).sample_detectors(1, dtype="auto")), False
        if step == "frame_sample":
            p = program()
            seed()
            return (lambda n: p.sample_detectors(n, dtype="auto")), True
        if step == "dem_compile":
            m = dem()
            return (lambda: m.compile_sampler(SEED, dtype="auto").sample(1)), False
        if step == "dem_sample":
            s = dem_sampler()
            return (lambda n: s.sample(n)), True
        if step == "decoder_compile":
            m = dem()
            return (lambda: Decoder.create("pymatching").compile_decoder_for_dem(m)), False
        if step == "decode":
            dec = decoder()
            pool, _ = dem_sampler().sample(args.max_shots)
            return (lambda n: dec.decode_shots(pool[:n])), True
        raise ValueError(step)

    out = {"spec": spec.to_dict(), "key": spec.key(), "import_s": import_s, "steps": {},
           "pid": os.getpid(), "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR"),
           "num_detectors": ir.num_detectors, "num_qudits": ir.num_qudits}
    for step in args.steps.split(","):
        rec: dict = {}
        try:
            prep_snap = watch.snapshot()
            fn, per_shot = make(step)
            rec["prereq_numba"] = watch.since(prep_snap)
            snap = watch.snapshot()
            t, c0 = time.perf_counter(), time.process_time()
            fn(MIN_SHOTS) if per_shot else fn()
            rec["first"] = time.perf_counter() - t
            rec["first_cpu"] = time.process_time() - c0
            rec["numba"] = watch.since(snap)
            if args.first_only:
                rec["status"] = "ok"
                out["steps"][step] = rec
                continue
            n = 1
            if per_shot:
                n = MIN_SHOTS
                while True:
                    t = time.perf_counter()
                    fn(n)
                    el = time.perf_counter() - t
                    if el >= args.target or n >= args.max_shots:
                        break
                    n = min(args.max_shots, max(2 * n, int(n * min(args.target / max(el, 1e-6), 16))))
            call = (lambda: fn(n)) if per_shot else fn
            call()
            values, cpu = [], []
            for _ in range(args.repeats):
                t, c0 = time.perf_counter(), time.process_time()
                call()
                values.append(time.perf_counter() - t)
                cpu.append(time.process_time() - c0)
            rec.update(shots=n if per_shot else None, values=values, median=statistics.median(values),
                       min=min(values), max=max(values), median_cpu=statistics.median(cpu))
            if not args.no_profile:
                with KernelTimer() as kt:
                    t = time.perf_counter()
                    call()
                    rec["kernel_pass_s"] = time.perf_counter() - t
                rec["kernel_s"] = kt.seconds
                rec["kernel_calls"] = kt.calls
                rec["kernels"] = sorted(([k, v[0], round(v[1], 6)] for k, v in kt.by_kernel.items()),
                                        key=lambda r: -r[2])[:8]
                prof = cProfile.Profile()
                prof.enable()
                call()
                prof.disable()
                rec["top_tottime"] = top_functions(prof, "tottime", 12)
                rec["top_cumtime"] = top_functions(prof, "cumtime", 25)
            rec["status"] = "ok"
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["reason"] = f"{type(e).__name__}: {e}"
        out["steps"][step] = rec
    out["total_s"] = time.perf_counter() - T_START
    print(json.dumps(out))


def run_stim(args):
    """The same steps with stim and PyMatching, as `compare/adapters/stim_adapter.py` runs them."""
    t = time.perf_counter()
    import numpy as np  # noqa: F401
    import pymatching
    import stim
    import_s = time.perf_counter() - t
    from circuits import Spec, build, to_stim_text
    spec = Spec.from_dict(json.loads(args.spec))
    ir = build(spec)
    cap_shots(args, ir)
    c = stim.Circuit(to_stim_text(ir))
    dem = c.detector_error_model()
    dem_dec = c.detector_error_model(decompose_errors=True)
    fsampler = c.compile_detector_sampler(seed=SEED)
    dsampler = dem.compile_sampler(seed=SEED)
    matching = pymatching.Matching.from_detector_error_model(dem_dec)
    pool = None
    calls = {
        "build": (lambda: stim.Circuit(to_stim_text(ir)), False),
        "dem": (lambda: c.detector_error_model(), False),
        "frame_compile": (lambda: c.compile_detector_sampler(seed=SEED).sample(1, separate_observables=True,
                                                                              bit_packed=True), False),
        "frame_sample": (lambda n: fsampler.sample(n, separate_observables=True, bit_packed=True), True),
        "frame_sample_unpacked": (lambda n: fsampler.sample(n, separate_observables=True), True),
        "dem_compile": (lambda: dem.compile_sampler(seed=SEED).sample(1, bit_packed=True), False),
        "dem_sample": (lambda n: dsampler.sample(n, bit_packed=True), True),
        "dem_sample_unpacked": (lambda n: dsampler.sample(n), True),
        "decoder_compile": (lambda: pymatching.Matching.from_detector_error_model(dem_dec), False),
        "decode": (lambda n: matching.decode_batch(pool[:n], bit_packed_shots=True,
                                                   bit_packed_predictions=True), True),
    }
    pool = dem.compile_sampler(seed=SEED).sample(args.max_shots, bit_packed=True)[0]
    out = {"tool": "stim", "spec": spec.to_dict(), "key": spec.key(), "import_s": import_s, "steps": {}}
    for step, (fn, per_shot) in calls.items():
        n = 1
        if per_shot:
            n = MIN_SHOTS
            while True:
                t = time.perf_counter()
                fn(n)
                el = time.perf_counter() - t
                if el >= args.target or n >= args.max_shots:
                    break
                n = min(args.max_shots, max(2 * n, int(n * min(args.target / max(el, 1e-6), 16))))
        call = (lambda: fn(n)) if per_shot else fn
        call()
        values = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            call()
            values.append(time.perf_counter() - t)
        out["steps"][step] = {"status": "ok", "shots": n if per_shot else None, "values": values,
                              "median": statistics.median(values), "min": min(values), "max": max(values)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
