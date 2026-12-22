"""
Seeded samples of programs with N2 prob_dist noise, pinned to the values they had when the
throwaway generator that validates prob_dist (sdim.program._prob_dist_validator) was made at import.
It is made at its first use now. It draws nothing (size=0) and feeds no sample, so the samples and
the generators' states after them are the same under every seed and call order, also when several
threads build and sample such programs at once. Each check runs in a fresh interpreter, where the
validator is made during the run. The pinned rows use the original frame stream. On the
current stream, compare lazy and eager validator initialization directly.
"""

import json
import os
import subprocess
import sys

import sdim
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))

_PROBE = r'''
import json, random, threading
import numpy as np
import sdim

if EAGER:
    from sdim import program
    program._prob_dist_validator()

def circuit():
    d = 3
    c = sdim.Circuit(3, d)
    dist = [0.0] + [((i * 7) % 11 + 1) / 1000.0 for i in range(1, d ** 4)]
    dist[0] = 1.0 - sum(dist[1:])
    c.add_gate("RESET", [0, 1, 2])
    for _ in range(2):
        c.add_gate("CNOT", 0, 1)
        c.add_gate("N2", 0, 1, prob_dist=dist)
        c.add_gate("N2", 1, 2, prob_dist=dist)
        c.add_gate("N1", 2, prob=0.05)
        c.add_gate("CNOT", 1, 2)
        c.add_gate("M", [1, 2])
        c.add_gate("DETECTOR", expr="rec[-1]")
        c.add_gate("DETECTOR", expr="rec[-2] - rec[-1]")
        c.add_gate("RESET", [1, 2])
    c.add_gate("M", [0])
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c

out = {}
if THREADS:
    # Each call makes one draw from NumPy's global generator (the reference shot draws nothing
    # here), so the results in some order are those of six calls in a row.
    random.seed(11); np.random.seed(11)
    barrier = threading.Barrier(6)
    results = []
    def run():
        barrier.wait()
        det, obs = sdim.Program(circuit()).sample_detectors(5)
        results.append((det.tolist(), obs.tolist()))
    threads = [threading.Thread(target=run) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    out["threads"] = sorted(results)
else:
    random.seed(7); np.random.seed(7)
    det, obs = sdim.Program(circuit()).sample_detectors(6)
    out["frame"] = [det.tolist(), obs.tolist()]
    out["measurements"] = sdim.Program(circuit()).sample_measurements(6).tolist()
    out["tableau"] = sdim.Program(circuit()).sample_measurements(6, method="tableau").tolist()
    out["after"] = [random.random(), int(np.random.randint(0, 2 ** 62, dtype=np.int64))]
print(json.dumps(out))
'''


def _run(threads: bool, *, legacy: bool, eager: bool = False) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_ROOT] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    env["SDIM_FRAME_CHAIN"] = "0" if legacy else "1"
    probe = f"THREADS = {threads}\nEAGER = {eager}\n" + _PROBE
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True,
                         text=True, cwd=os.path.dirname(_ROOT), timeout=600)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("threads", [False, True])
def test_current_stream_does_not_depend_on_validator_initialization(threads):
    lazy = _run(threads, legacy=False)
    assert lazy == _run(threads, legacy=False, eager=True)
    if threads:
        assert len(lazy["threads"]) == 6


def test_seeded_prob_dist_samples_keep_their_values():
    assert _run(False, legacy=True) == {
        "frame": [[
            [0, 1, 2, 0],
            [2, 1, 1, 1],
            [1, 2, 0, 2],
            [2, 1, 2, 2],
            [0, 0, 1, 1],
            [1, 2, 1, 1],
        ], [[1], [1], [0], [1], [0], [0]]],
        "measurements": [
            [0, 0, 0, 1, 1, 1, 1, 2, 1, 2, 1, 2],
            [0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 0],
            [0, 0, 0, 0, 2, 0, 2, 1, 1, 1, 1, 2],
            [0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0],
        ],
        "tableau": [
            [0, 0, 0, 1, 0, 1, 0, 2, 0, 2, 0, 2],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 2, 1, 2, 1, 1, 1, 1, 1],
            [0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0],
            [0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            [0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 2],
        ],
        "after": [0.42451918914251396, 431885845465162947],
    }


_THREADS = [
    [
        [[0, 0, 2, 1], [0, 1, 1, 0], [0, 1, 0, 2], [0, 2, 0, 2], [0, 1, 0, 1]],
        [[2], [1], [2], [0], [2]],
    ],
    [
        [[0, 0, 2, 1], [1, 0, 0, 0], [0, 0, 2, 0], [2, 2, 0, 2], [0, 0, 2, 1]],
        [[0], [2], [1], [1], [1]],
    ],
    [
        [[0, 0, 2, 2], [0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 1, 0], [1, 0, 1, 0]],
        [[1], [0], [0], [1], [1]],
    ],
    [
        [[1, 0, 1, 0], [0, 0, 1, 0], [2, 0, 1, 1], [0, 0, 0, 0], [0, 0, 2, 0]],
        [[1], [0], [2], [0], [2]],
    ],
    [
        [[1, 0, 1, 0], [2, 1, 2, 0], [0, 1, 1, 2], [0, 0, 2, 0], [1, 0, 0, 2]],
        [[1], [0], [0], [2], [0]],
    ],
    [
        [[2, 1, 0, 0], [1, 0, 2, 2], [0, 2, 0, 0], [1, 1, 2, 0], [0, 0, 1, 1]],
        [[0], [1], [0], [2], [0]],
    ],
]


def test_prob_dist_programs_sampled_from_several_threads_keep_their_values():
    assert _run(True, legacy=True) == {"threads": _THREADS}
