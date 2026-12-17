"""Compare the native fused qudit sampler with both frame paths on Linux.

Run from a native editable build, pinned to one idle CPU:
    python benchmarks/compare/review/fused_qudit.py > initial.jsonl
    python benchmarks/compare/review/fused_qudit.py --holdout > holdout.jsonl

Each worker keeps a separate heap. The full frame and fused paths must emit
identical seeded arrays. The legacy runner uses a different stream and is the
timing baseline. Each sample records ns/shot and minor page faults.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.sdim_adapter import to_sdim  # noqa: E402
from circuits import Spec, build  # noqa: E402
from sdim import Program, _backend, frame_chain, frame_events, program  # noqa: E402

ROUTES = ("full", "legacy", "fused")


def worker(route):
    frame_chain.ENABLED = route != "legacy"
    program._EVENT_FRAME = route != "full"
    original = frame_events._event_frame_q

    def check(*args):
        result = original(*args)
        if result is None or (route == "fused" and result[0].direct is None):
            raise RuntimeError(f"expected {route} event dispatch")
        return result

    frame_events._event_frame_q = check
    for line in sys.stdin:
        arg = json.loads(line)
        if "spec" in arg:
            instance = Program(to_sdim(build(Spec.from_dict(arg["spec"]))))
            shots = arg["shots"]
            print("true", flush=True)
            continue
        seed = arg["seed"]
        np.random.seed(171 + seed)
        random.seed(211 + seed)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        start = perf_counter_ns()
        det, obs = instance.sample_detectors(shots, dtype="auto")
        ns = (perf_counter_ns() - start) / shots
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
        digest = hashlib.sha256(str((det.shape, det.dtype, obs.shape, obs.dtype)).encode())
        digest.update(det)
        digest.update(obs)
        print(json.dumps([ns, faults, digest.hexdigest()]), flush=True)
        del det, obs


def request(proc, args):
    print(json.dumps(args), file=proc.stdin, flush=True)
    text = proc.stdout.readline()
    if not text:
        raise RuntimeError(f"worker exited: {proc.wait()}")
    return json.loads(text)


def compare(holdout):
    print(_backend.report(), sorted(os.sched_getaffinity(0)), file=sys.stderr)
    cases = (("surface", 9, 4097, True), ("repetition", 27, 4097, True), ("surface", 9, 8192, True))
    if holdout:
        cases = (("surface", 5, 16385, True), ("surface", 5, 8191, False),
                 ("surface", 11, 4099, True), ("repetition", 9, 16385, True),
                 ("repetition", 33, 4099, True))
    with ExitStack() as stack:
        procs = {}
        for route in ROUTES:
            proc = stack.enter_context(subprocess.Popen([sys.executable, __file__, "--worker", route],
                                                        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            stack.callback(proc.stdin.close)
            procs[route] = proc
        for q in (3, 5, 7, 65537, 1000003, 2147483629):
            for family, d, n, rotated in cases:
                for probability in ((0.001,) if n == 8192 else (0.001, 0.01)):
                    for noise in ("dep", "biased"):
                        spec = Spec(family, d, d=q, noise=noise, p=probability, rotated=rotated)
                        for proc in procs.values():
                            request(proc, {"spec": spec.to_dict(), "shots": n})
                        samples = {key: [] for key in ROUTES}
                        for seed in range(15):
                            order = ROUTES if seed % 2 else ROUTES[::-1]
                            result = {key: request(procs[key], {"seed": seed + 1000 * holdout}) for key in order}
                            if result["full"][2] != result["fused"][2]:
                                raise RuntimeError(f"row mismatch: {spec.key()}, shots={n}, seed={seed + 1000 * holdout}")
                            if seed >= 3:
                                for key in ROUTES:
                                    samples[key].append(result[key][:2])
                        times = {k: median(x[0] for x in v) for k, v in samples.items()}
                        print(json.dumps(dict(key=spec.key(), n=n, samples=samples, medians=times,
                                              ratio=times["fused"] / times["legacy"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--worker", choices=ROUTES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if _backend.backend() != "native" or not hasattr(_backend._native().EventRunnerQ, "run_chain"):
        parser.error("build the native extension from this benchmark branch first")
    if args.worker:
        worker(args.worker)
    else:
        compare(args.holdout)
