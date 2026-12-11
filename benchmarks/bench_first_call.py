"""
Import time and the first call of every comparison step, each in a fresh process.

Each run starts a new interpreter that imports the tool, then calls every step of
benchmarks/compare once, in the order of a user's first session: circuit build, DEM build, frame
sampler compile + sample(1), frame sample(16), DEM sampler compile + sample(1), DEM sample(16),
decoder compile and decode(16). It does that twice and reports both passes: the first holds the
JIT (numba compiles or loads its cache), the second is the warm in-process call.

The numba cache is chosen with NUMBA_CACHE_DIR:

    cold    an empty directory per run (every kernel compiles)
    warm    a directory filled by one untimed run before the timed ones (every kernel loads)

stim has no JIT, so its runs are the same in both modes; its steps are the stim adapter's.

Usage:
    python benchmarks/bench_first_call.py [--runs 5] [--q 2 3] [--distance 5] [--modes cold warm]
                                          [--tools sdim stim] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEPS = ("build", "dem", "frame_compile", "frame_sample", "dem_compile", "dem_sample", "decoder_compile", "decode")


def _child(tool: str, q: int, distance: int) -> dict:
    t0 = time.perf_counter()
    if tool == "sdim":
        import sdim  # noqa: F401
        t1 = time.perf_counter()
        import shepherd.decoder  # noqa: F401
    else:
        import stim  # noqa: F401
        t1 = time.perf_counter()
        import pymatching  # noqa: F401
    t2 = time.perf_counter()
    sys.path.insert(0, os.path.join(HERE, "compare"))
    from circuits import Spec, build
    ir = build(Spec("surface", distance, d=q, rotated=True, noise="dep", p=0.001))
    passes = []
    for _ in range(2):
        times = {}

        def timed(name, fn):
            t = time.perf_counter()
            value = fn()
            times[name] = time.perf_counter() - t
            return value

        if tool == "sdim":
            sys.path.insert(0, os.path.join(HERE, "compare", "adapters"))
            from sdim_adapter import to_sdim
            from sdim import Program
            from sdim.dem import DetectorErrorModel
            from shepherd.decoder import Decoder
            c = timed("build", lambda: to_sdim(ir))
            dem = timed("dem", lambda: DetectorErrorModel.from_circuit(c))
            program = Program(c)
            timed("frame_compile", lambda: Program(c).sample_detectors(1, dtype="auto"))
            timed("frame_sample", lambda: program.sample_detectors(16, dtype="auto"))
            timed("dem_compile", lambda: dem.compile_sampler(0, dtype="auto").sample(1))
            sampler = dem.compile_sampler(0, dtype="auto")
            timed("dem_sample", lambda: sampler.sample(16))
            decoder = timed("decoder_compile", lambda: Decoder.create("pymatching").compile_decoder_for_dem(dem))
            dets, _ = sampler.sample(16)
            timed("decode", lambda: decoder.decode_shots(dets))
        else:
            import pymatching
            import stim
            from circuits import to_stim_text
            c = timed("build", lambda: stim.Circuit(to_stim_text(ir)))
            dem = timed("dem", lambda: c.detector_error_model(decompose_errors=True))
            sampler = c.compile_detector_sampler(seed=0)
            timed("frame_compile", lambda: c.compile_detector_sampler(seed=0).sample(
                1, separate_observables=True, bit_packed=True))
            timed("frame_sample", lambda: sampler.sample(16, separate_observables=True, bit_packed=True))
            timed("dem_compile", lambda: dem.compile_sampler(seed=0).sample(1, bit_packed=True))
            dsampler = dem.compile_sampler(seed=0)
            timed("dem_sample", lambda: dsampler.sample(16, bit_packed=True))
            matching = timed("decoder_compile", lambda: pymatching.Matching.from_detector_error_model(dem))
            dets, _, _ = dsampler.sample(16, bit_packed=True)
            timed("decode", lambda: matching.decode_batch(dets, bit_packed_shots=True, bit_packed_predictions=True))
        passes.append(times)
    return {"import": t1 - t0, "import_decoder": t2 - t1, "first": passes[0], "warm": passes[1]}


def _run(tool: str, q: int, distance: int, cache_dir: str | None) -> dict:
    env = dict(os.environ, NUMBA_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([ROOT, os.path.join(ROOT, "shepherd", "src"),
                                           os.environ.get("PYTHONPATH", "")]))
    if cache_dir is not None:
        env["NUMBA_CACHE_DIR"] = cache_dir
    t = time.perf_counter()
    out = subprocess.run([sys.executable, __file__, "--child", tool, str(q), str(distance)], env=env,
                         capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    data = json.loads(out.stdout.strip().splitlines()[-1])
    data["process"] = wall
    return data


def _fmt(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3g} ms"
    return f"{seconds * 1e6:.3g} us"


def _cell(values: list[float]) -> str:
    return f"{_fmt(statistics.median(values))} ({_fmt(min(values))} - {_fmt(max(values))})"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        print(json.dumps(_child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--q", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--modes", nargs="+", default=["cold", "warm"], choices=["cold", "warm"])
    parser.add_argument("--tools", nargs="+", default=["sdim", "stim"], choices=["sdim", "stim"])
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    scratch = os.path.join(HERE, ".first_call_cache")
    results = []
    for q in args.q:
        for tool in args.tools:
            if tool == "stim" and q != 2:
                continue
            for mode in (args.modes if tool == "sdim" else ["none"]):
                runs = []
                for k in range(args.runs):
                    cache = None
                    if tool == "sdim":
                        cache = os.path.join(scratch, f"{mode}-{q}" + (f"-{k}" if mode == "cold" else ""))
                        if mode == "cold":
                            shutil.rmtree(cache, ignore_errors=True)
                        elif k == 0:
                            shutil.rmtree(cache, ignore_errors=True)
                            _run(tool, q, args.distance, cache)
                    runs.append(_run(tool, q, args.distance, cache))
                    if mode == "cold":
                        shutil.rmtree(cache, ignore_errors=True)
                results.append({"tool": tool, "q": q, "distance": args.distance, "mode": mode, "runs": runs})
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"surface code, rotated, d = {args.distance}, dep p = 0.001, NUMBA_NUM_THREADS=1, "
          f"median (min - max) of {args.runs} fresh processes\n")
    head = ["q", "tool", "cache", "pass", "process", "import", "import decoder"] + list(STEPS) + ["sum of steps"]
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in results:
        for which in ("first", "warm"):
            row = [str(r["q"]), r["tool"], r["mode"], which,
                   _cell([x["process"] for x in r["runs"]]) if which == "first" else "",
                   _cell([x["import"] for x in r["runs"]]) if which == "first" else "",
                   _cell([x["import_decoder"] for x in r["runs"]]) if which == "first" else ""]
            row += [_cell([x[which][s] for x in r["runs"]]) for s in STEPS]
            row.append(_cell([sum(x[which].values()) for x in r["runs"]]))
            print("| " + " | ".join(row) + " |")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
