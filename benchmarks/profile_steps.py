"""
Profiles the comparison's sdim steps and splits each into Python set-up, numba compile or cache
load, and kernel time.

The steps call sdim exactly as `compare/adapters/sdim_adapter.py` does, on the circuits of
`compare/circuits.py`, so the profile times what the comparison times. Run it single-threaded
with the thread variables of the comparison harness set to 1 (the script sets them itself
before numba is imported).

Two modes:

* ``first``: a fresh process imports sdim and shepherd and runs the steps once each in the
  harness order, as one comparison job does. Every call into `Dispatcher.compile` is timed (the
  outermost call only), so compile and cache load are measured apart from the rest. Point
  NUMBA_CACHE_DIR at an empty folder for a cold cache, or at a folder a previous run filled for
  a warm one. With ``--cprofile`` the run is profiled instead (its times then include the
  profiler's overhead).
* ``warm``: after one untimed call of every step, each step is timed `--repeats` times. Then
  every numba dispatcher that sdim and shepherd call from Python is replaced by a Python
  wrapper named ``JIT:<kernel>``, so a cProfile run of the step shows the kernel time apart from
  the Python around it.

Both modes print one JSON object.

Example:
    NUMBA_CACHE_DIR=/tmp/empty python benchmarks/profile_steps.py first --q 2 --d 5
    python benchmarks/profile_steps.py warm --q 3 --d 11 --family surface --noise dep
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import cProfile  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import pstats  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "compare"))
sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))

STEPS = ["build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample",
         "decoder_compile", "decode"]
PER_SHOT = ("frame_sample", "dem_sample", "decode")
SEED = 12345
MIN_SHOTS = 16


# --------------------------------------------------------------------------------------------
# Compile timing


class CompileClock:
    """Times every outermost `Dispatcher.compile` call: numba's compile and its cache load."""

    def __init__(self):
        self.seconds = 0.0
        self.events: list[tuple[str, float, bool]] = []
        self._depth = 0

    def install(self):
        from numba.core.dispatcher import Dispatcher
        original = Dispatcher.compile
        clock = self

        def compile(disp, sig):
            hits = sum(disp._cache_hits.values())
            clock._depth += 1
            t = time.perf_counter()
            try:
                return original(disp, sig)
            finally:
                dt = time.perf_counter() - t
                clock._depth -= 1
                if clock._depth == 0:
                    clock.seconds += dt
                    loaded = sum(disp._cache_hits.values()) > hits
                    clock.events.append((disp.py_func.__qualname__, dt, loaded))

        Dispatcher.compile = compile


# --------------------------------------------------------------------------------------------
# The steps, as the sdim adapter runs them


def _seed(offset=0):
    import numpy as np
    random.seed(SEED + offset)
    np.random.seed((SEED + offset) % 2 ** 32)


class Job:
    """The objects one comparison job shares, made lazily in harness order."""

    def __init__(self, spec):
        from circuits import build
        self.spec = spec
        self.ir = build(spec)
        self.cache = {}

    def get(self, name, make):
        if name not in self.cache:
            self.cache[name] = make()
        return self.cache[name]

    def circuit(self):
        from sdim_adapter import to_sdim
        return self.get("circuit", lambda: to_sdim(self.ir))

    def program(self):
        from sdim import Program
        return self.get("program", lambda: Program(self.circuit()))

    def dem(self):
        from sdim.dem import DetectorErrorModel
        return self.get("dem", lambda: DetectorErrorModel.from_circuit(self.circuit()))

    def dem_sampler(self):
        return self.get("dem_sampler", lambda: self.dem().compile_sampler(SEED, dtype="auto"))

    def decoder(self):
        from shepherd.decoder import Decoder
        return self.get("decoder", lambda: Decoder.create("pymatching").compile_decoder_for_dem(self.dem()))

    def pool(self, n):
        return self.get(f"pool{n}", lambda: self.dem_sampler().sample(n)[0])

    def call(self, step):
        """The callable the adapter times for `step`: f() per call, or f(n) per shot."""
        from sdim_adapter import to_sdim
        if step == "build":
            return lambda: to_sdim(self.ir)
        if step == "dem":
            from sdim.dem import DetectorErrorModel
            c = self.circuit()
            return lambda: DetectorErrorModel.from_circuit(c)
        if step == "frame_compile":
            from sdim import Program
            c = self.circuit()
            _seed()
            return lambda: Program(c).sample_detectors(1, dtype="auto")
        if step == "frame_sample":
            program = self.program()
            _seed()
            return lambda n: program.sample_detectors(n, dtype="auto")
        if step == "dem_compile":
            dem = self.dem()
            return lambda: dem.compile_sampler(SEED, dtype="auto").sample(1)
        if step == "dem_sample":
            sampler = self.dem_sampler()
            return lambda n: sampler.sample(n)
        if step == "decoder_compile":
            from shepherd.decoder import Decoder
            dem = self.dem()
            return lambda: Decoder.create("pymatching").compile_decoder_for_dem(dem)
        if step == "decode":
            decoder = self.decoder()
            dets = self.pool(1 << 14)
            return lambda k: decoder.decode_shots(dets[:k])
        raise ValueError(step)


def _spec(args):
    from circuits import Spec
    return Spec(args.family, args.d, d=args.q, rotated=not args.unrotated, noise=args.noise, p=args.p,
                fresh_ancillas=args.fresh_ancillas)


# --------------------------------------------------------------------------------------------
# First call


def run_first(args):
    clock = CompileClock()
    t = time.perf_counter()
    import numba  # noqa: F401
    t_numba = time.perf_counter() - t
    clock.install()
    t = time.perf_counter()
    import sdim  # noqa: F401
    import sdim.dem  # noqa: F401
    t_sdim = time.perf_counter() - t
    c_sdim = clock.seconds
    t = time.perf_counter()
    import shepherd  # noqa: F401
    import shepherd.decoder  # noqa: F401
    t_shep = time.perf_counter() - t
    out = {"mode": "first", "q": args.q, "d": args.d, "family": args.family, "noise": args.noise,
           "unrotated": args.unrotated,
           # The folder name only, so that saved results name no machine path.
           "cache_dir": os.path.basename((os.environ.get("NUMBA_CACHE_DIR") or "").rstrip("/")) or None,
           "import": {"numba": t_numba, "sdim": t_sdim, "sdim_compile": c_sdim, "shepherd": t_shep},
           "steps": {}}
    job = Job(_spec(args))
    prof = cProfile.Profile() if args.cprofile else None
    for step in STEPS:
        fn = job.call(step)
        c0, e0 = clock.seconds, len(clock.events)
        if prof:
            prof.enable()
        t = time.perf_counter()
        fn(MIN_SHOTS) if step in PER_SHOT else fn()
        wall = time.perf_counter() - t
        if prof:
            prof.disable()
        ev = clock.events[e0:]
        out["steps"][step] = {"wall": wall, "compile": clock.seconds - c0,
                              "kernels": len(ev), "loaded": sum(1 for e in ev if e[2]),
                              "top_compile": sorted(([e[0], e[1], e[2]] for e in ev), key=lambda e: -e[1])[:5]}
    if prof:
        out["profile"] = top_functions(prof, 25, key="cumtime")
    return out


# --------------------------------------------------------------------------------------------
# Warm call


def jit_entry_points():
    """(module, attribute, dispatcher) of every numba dispatcher in the sdim and shepherd modules."""
    from numba.core.dispatcher import Dispatcher
    out = []
    for name, mod in list(sys.modules.items()):
        if not mod or not (name.startswith("sdim") or name.startswith("shepherd")):
            continue
        for attr, value in list(vars(mod).items()):
            if isinstance(value, Dispatcher):
                out.append((mod, attr, value))
    return out


def wrap_kernels():
    """Replaces every dispatcher in the module globals by a Python wrapper called `JIT:<name>`."""
    for mod, attr, disp in jit_entry_points():
        def make(d):
            def wrapper(*a, **k):
                return d(*a, **k)
            name = "JIT:" + d.py_func.__name__
            wrapper.__code__ = wrapper.__code__.replace(co_name=name, co_qualname=name,
                                                        co_filename="<numba>", co_firstlineno=1)
            return wrapper
        setattr(mod, attr, make(disp))


def top_functions(prof, n, key="tottime"):
    st = pstats.Stats(prof)
    total = sum(v[2] for v in st.stats.values())
    rows = []
    for (fname, line, func), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append({"func": func, "where": f"{os.path.relpath(fname) if fname.startswith('/') else fname}:{line}",
                     "calls": nc, "tottime": tt, "cumtime": ct})
    rows.sort(key=lambda r: -r[key])
    return {"total": total, "rows": rows[:n]}


def _shots_for(fn, target):
    n = MIN_SHOTS
    while True:
        t = time.perf_counter()
        fn(n)
        el = time.perf_counter() - t
        if (el >= target and n >= 1024) or n >= (1 << 20):
            return n
        n = min(1 << 20, max(2 * n, int(n * min(target / max(el, 1e-6), 16))))


def run_warm(args):
    import numpy as np  # noqa: F401
    clock = CompileClock()
    clock.install()
    job = Job(_spec(args))
    fns, shots = {}, {}
    for step in STEPS:
        fn = job.call(step)
        fns[step] = fn
        if step in PER_SHOT:
            fn(MIN_SHOTS)
            shots[step] = _shots_for(fn, args.target)
            fn(shots[step])
        else:
            fn()
    if step == "decode":
        shots["decode"] = min(shots["decode"], 1 << 14)
    compiled_before = clock.seconds
    out = {"mode": "warm", "q": args.q, "d": args.d, "family": args.family, "noise": args.noise,
           "unrotated": args.unrotated, "detectors": job.ir.num_detectors,
           "mechanisms": len(job.dem().mechanisms), "steps": {}}

    def once(step):
        fn = fns[step]
        t = time.perf_counter()
        fn(shots[step]) if step in PER_SHOT else fn()
        return time.perf_counter() - t

    for step in STEPS:
        vals = [once(step) for _ in range(args.repeats)]
        rec = {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "values": vals}
        if step in PER_SHOT:
            rec["shots"] = shots[step]
            rec["per_shot"] = rec["median"] / shots[step]
        if step == "build":
            # Garbage collection: collector time during the timed calls, and the calls without it.
            gc_time = [0.0]
            gens = []
            starts = {}

            def cb(phase, info):
                if phase == "start":
                    starts[0] = time.perf_counter()
                else:
                    dt = time.perf_counter() - starts[0]
                    gc_time[0] += dt
                    gens.append((info["generation"], dt))
            gc.callbacks.append(cb)
            runs = []
            for _ in range(args.repeats * 2):
                gc_time[0] = 0.0
                w = once(step)
                runs.append((w, gc_time[0]))
            gc.callbacks.remove(cb)
            gc.disable()
            nogc = [once(step) for _ in range(args.repeats * 2)]
            gc.enable()
            rec["gc"] = {"with_gc": [r[0] for r in runs], "gc_seconds": [r[1] for r in runs],
                         "no_gc": nogc, "thresholds": gc.get_threshold(),
                         "collections": {g: [sum(1 for x in gens if x[0] == g), sum(x[1] for x in gens if x[0] == g)]
                                         for g in (0, 1, 2)},
                         "tracked_objects": len(gc.get_objects())}
        out["steps"][step] = rec

    # Kernel time: wrapped dispatchers, timed without the profiler, then one profiled call.
    wrap_kernels()
    for step in STEPS:
        prof = cProfile.Profile()
        kt = []
        for _ in range(args.repeats):
            prof2 = cProfile.Profile()
            prof2.enable()
            once(step)
            prof2.disable()
            st = pstats.Stats(prof2).stats
            kt.append(sum(v[2] for (f, _, _), v in st.items() if f == "<numba>"))
            prof = prof2
        rec = out["steps"][step]
        prof_total = sum(v[2] for v in pstats.Stats(prof).stats.values())
        rec["kernel_profiled"] = statistics.median(kt)
        rec["profiled_total"] = prof_total
        rec["top"] = top_functions(prof, 15)
        rec["top_cum"] = top_functions(prof, 15, key="cumtime")
    out["compile_during_warm"] = clock.seconds - compiled_before
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("first", "warm"))
    ap.add_argument("--q", type=int, default=2)
    ap.add_argument("--d", type=int, default=5)
    ap.add_argument("--family", default="surface")
    ap.add_argument("--unrotated", action="store_true")
    ap.add_argument("--noise", default="dep")
    ap.add_argument("--fresh-ancillas", action="store_true",
                    help="new ancillas each round, the circuit of the QuickQudits comparison")
    ap.add_argument("--p", type=float, default=0.001)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--cprofile", action="store_true")
    args = ap.parse_args()
    out = run_first(args) if args.mode == "first" else run_warm(args)
    json.dump(out, sys.stdout)
    print()


if __name__ == "__main__":
    main()
