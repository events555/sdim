"""Negative controls for the two timing tests (pytest plugin, `-p ctl_plugin`, PYTHONPATH of this directory).

CTL=quad   DetectorErrorModel.from_circuit also does O(n^2) work, n = number of operations: CTL_REPEAT
           sweeps of n x n additions in blocks of 64 rows (a few MB of memory), a stand-in for a quadratic step.
           CTL_EPISODE=S (seconds) limits that work to the first S seconds after the first call of from_circuit and
           CTL_SCALE=f (default 1) scales the number of sweeps: a stall that hits the large circuit and then ends.
CTL=sleep  tests._law.propagate_fault sleeps CTL_SLEEP seconds (default 1.5) before every call.
CTL=refusal  the functions that the law-oracle refusal windows call (circuit_law, circuit_fault_table, dem_law,
           channel_alternatives of tests._law) first do CTL_ACT = burn (CPU work for CTL_SECONDS, default 0.7: a refusal
           that comes after preparation work), sleep (CTL_SECONDS of wall time without CPU: a stall) or prepare
           (circuit_law first runs _walk and _check_deterministic: the real preparation it has to skip). CTL_FIRST=1
           does it on the first call of each function only: one stalled call, not a regression.
"""
import os
import sys
import time

import numpy as np


def pytest_collection_finish(session):
    mode = os.environ.get("CTL", "")
    if mode == "quad":
        from sdim.dem import DetectorErrorModel
        original = DetectorErrorModel.from_circuit
        repeat = float(os.environ.get("CTL_REPEAT", "1"))
        episode = float(os.environ.get("CTL_EPISODE", "0"))
        scale = float(os.environ.get("CTL_SCALE", "1"))
        rows = np.arange(64)
        start = []

        def quadratic(circuit, *args, **kwargs):
            result = original(circuit, *args, **kwargs)
            now = time.monotonic()
            if not start:
                start.append(now)
            if episode and now - start[0] > episode:
                return result
            n = len(circuit.operations)
            cols = np.arange(n)
            for _ in range(max(1, int(repeat))):
                for _ in range(0, max(1, int(n * scale)), 64):
                    np.add.outer(rows, cols).sum()
            return result

        DetectorErrorModel.from_circuit = staticmethod(quadratic)
        print(f"\nCTL quad installed (repeat={repeat}, episode={episode}, scale={scale})", file=sys.stderr)
    elif mode == "sleep":
        from tests import _law
        original = _law.propagate_fault
        pause = float(os.environ.get("CTL_SLEEP", "1.5"))

        def slow(*args, **kwargs):
            time.sleep(pause)
            return original(*args, **kwargs)

        _law.propagate_fault = slow
        print(f"\nCTL sleep installed ({pause} s)", file=sys.stderr)
    elif mode == "refusal":
        from tests import _law
        act = os.environ.get("CTL_ACT", "burn")
        seconds = float(os.environ.get("CTL_SECONDS", "0.7"))
        first = os.environ.get("CTL_FIRST", "") == "1"
        done = set()

        def disturb(name, args):
            if act == "sleep":
                time.sleep(seconds)
            elif act == "burn":
                end = time.process_time() + seconds
                while time.process_time() < end:
                    pass
            elif act == "prepare" and name == "circuit_law":
                walk = _law._walk(args[0])
                _law._check_deterministic(walk)

        def wrap(name):
            original = getattr(_law, name)

            def wrapper(*args, **kwargs):
                if not (first and name in done):
                    done.add(name)
                    disturb(name, args)
                return original(*args, **kwargs)

            setattr(_law, name, wrapper)

        for name in ("circuit_law", "circuit_fault_table", "dem_law", "channel_alternatives"):
            wrap(name)
        print(f"\nCTL refusal installed (act={act}, seconds={seconds}, first={first})", file=sys.stderr)
