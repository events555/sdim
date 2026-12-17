"""
Speed of sdim.attempts.sample_until_accept and sdim.port against xtim at q = 2.

Both run the Clifford twins of the bundled examples (`sdim.examples`), written as Stim text by
sdim.stim_io for xtim. Each step is timed inside its own process after a warm-up call, so compiling
and start-up are not counted, and the runs of sdim and xtim alternate, `--repeats` times each. The
best time of each is reported, and the ratio sdim / xtim (below 1 means sdim is faster). Pin the
whole run to one core for per-core times:

    taskset -c 2 python benchmarks/bench_attempts.py --xtim-python /root/venv-xtim/bin/python
"""

import argparse
import json
import os
import subprocess
import sys
import textwrap

CASES = [("magic_state_verification_clifford", 0.02), ("encoded_magic_state_clifford", 0.01),
         ("surface_memory_t_layer_clifford", 0.002)]

SDIM_STEP = """
import json, sys, time
from sdim._magic_tools import scale_noise
from sdim.attempts import compile_attempts, sample_until_accept
from sdim.examples import example_stages, load_example
from sdim.port import Consume, compile_segment
a = json.loads(sys.argv[1])
c = scale_noise(load_example(a['name'], 2), a['p'])
st = example_stages(c)
out = {}
prog = compile_attempts(c, st)
sample_until_accept(prog, 1000, seed=0, min_round='auto')
t = time.perf_counter(); sample_until_accept(prog, a['rows'], seed=1, min_round='auto'); out['until_accept'] = time.perf_counter() - t
for label, cons in (('port_dets', Consume(detectors=True)), ('port_groups', Consume(detectors=True, groups=True))):
    seg = compile_segment(c, cons); seg.run(1000, seed=0)
    t = time.perf_counter(); seg.run(a['shots'], seed=1); out[label] = time.perf_counter() - t
print(json.dumps(out))
"""

XTIM_STEP = """
import json, sys, time
import xtim, xtim.attempts as A, xtim.port as P
a = json.loads(sys.argv[1])
text = a['text']
out = {}
prog = A.compile(text, a['stages'])
A.sample_until_accept(prog, 1000, seed=0, min_round='auto')
t = time.perf_counter(); A.sample_until_accept(prog, a['rows'], seed=1, min_round='auto'); out['until_accept'] = time.perf_counter() - t
for label, cons in (('port_dets', P.Consume(dets=True)), ('port_groups', P.Consume(dets=True, groups=True))):
    seg = P.compile(text, cons); seg.run(1000, seed=0)
    t = time.perf_counter(); r = seg.run(a['shots'], seed=1); out[label] = time.perf_counter() - t
print(json.dumps(out))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xtim-python", default=os.environ.get("SDIM_XTIM_PYTHON", "/root/venv-xtim/bin/python"))
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--shots", type=int, default=200_000)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    from sdim._magic_tools import scale_noise
    from sdim.examples import example_stages, load_example
    from sdim.stim_io import to_stim
    env = dict(os.environ, NUMBA_NUM_THREADS="1")
    print(f"| example | step | sdim (s) | xtim (s) | sdim / xtim |\n|---|---|---|---|---|")
    for name, p in CASES:
        c = scale_noise(load_example(name, 2), p)
        a = {"name": name, "p": p, "rows": args.rows, "shots": args.shots, "stages": example_stages(c),
             "text": to_stim(c)}
        best = {"sdim": {}, "xtim": {}}
        for _ in range(args.repeats):
            for who, cmd in (("sdim", [sys.executable, "-c", SDIM_STEP]),
                             ("xtim", [args.xtim_python, "-I", "-c", textwrap.dedent(XTIM_STEP)])):
                res = json.loads(subprocess.run(cmd + [json.dumps(a)], capture_output=True, text=True, check=True,
                                                env=env).stdout)
                for k, v in res.items():
                    best[who][k] = min(v, best[who].get(k, float("inf")))
        for k in best["sdim"]:
            s, x = best["sdim"][k], best["xtim"][k]
            print(f"| {name} | {k} | {s:.4f} | {x:.4f} | {s / x:.2f} |")


if __name__ == "__main__":
    main()
