"""
Shots of the phase space engine (sdim/_phase_space.py) against the tableau, on rotated surface codes.

    taskset -c 1 python benchmarks/bench_phase_space.py [--quick]

It prints five tables:

1. One noiseless shot, engine and tableau, at each q and distance.
2. Raw records of many noisy shots, engine and Program.sample_measurements.
3. The cost of a shot against the number of rounds, which should be linear.
4. The time to compile the circuit.
5. The same shots through Program, which also checks that the circuit has not changed: the first call
   of a new Program and the later ones, of method="phase_space" and of reference="phase_space",
   against the defaults.

Each number is the median of five runs, in both run orders (the first engine first, then the other
way round).  Pin the process to one core.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent / "compare"), str(Path(__file__).parent / "compare" / "adapters")]
import circuits  # noqa: E402
import sdim_adapter  # noqa: E402

from sdim import Program, _backend, _phase_space  # noqa: E402

DIMENSIONS = (3, 5, 65537, 2147483629)


def surface(d, q, noise="none", rounds=None):
    options = {"noise": noise, "p": 0.001}
    if rounds is not None:
        options["rounds"] = rounds
    return sdim_adapter.to_sdim(circuits.build(circuits.Spec("surface", d, q, **options)))


def compile_circuit(circuit):
    ir, _, _, noise = Program._build_ir([circuit], 1, sample_noise=False)
    return _phase_space.compile_ir(ir, circuit.num_qudits, circuit.dimension, noise)


def median(run, repeats=5):
    """The median time of a run in seconds, each run long enough (20 ms) for the clock."""
    run()
    calls, start = 0, time.perf_counter()
    while time.perf_counter() - start < 0.02:
        run()
        calls += 1
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            run()
        times.append((time.perf_counter() - start) / calls)
    return statistics.median(times)


def both_orders(ours, theirs):
    """The medians (ours, theirs) with ours first, and then with theirs first."""
    first = median(ours), median(theirs)
    b = median(theirs)
    return first, (median(ours), b)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="d = 5 only")
    quick = parser.parse_args().quick
    print(_backend.report())

    print("\n| one noiseless shot | engine us | tableau us | swapped order |\n|---|---|---|---|")
    for d in (5,) if quick else (11, 21):
        for q in DIMENSIONS[:2] if quick else (3, 65537):
            circuit = surface(d, q)
            plan, program = compile_circuit(circuit), Program(circuit)
            (a, b), (c, e) = both_orders(lambda: plan.run(1, 1),
                                         lambda: program.sample_measurements(1, method="tableau"))
            print(f"| d={d} q={q} | {a * 1e6:.0f} | {b * 1e6:.0f} | {c * 1e6:.0f} and {e * 1e6:.0f} |", flush=True)

    print("\n| raw records, 1024 noisy shots | engine ns/shot | frame ns/shot | swapped order |\n|---|---|---|---|")
    for d in (5,) if quick else (11,):
        for q in DIMENSIONS:
            circuit = surface(d, q, "dep")
            plan, program = compile_circuit(circuit), Program(circuit)
            for name, dtype in (("int64", np.dtype(np.int64)), ("auto", np.min_scalar_type(q - 1))):
                out = np.empty((1024, plan.records.shape[0]), dtype=dtype)
                (a, b), (c, e) = both_orders(lambda: plan.run(1, 1024, out=out),
                                             lambda: program.sample_measurements(1024, dtype=name))
                a, b, c, e = (t * 1e9 / 1024 for t in (a, b, c, e))
                print(f"| d={d} q={q} {name} | {a:.0f} | {b:.0f} | {c:.0f} and {e:.0f} |", flush=True)

    d = 5 if quick else 11
    print(f"\n| rounds, d={d} q=3 | one shot us | us per round | noisy uint8 ns/shot | ns per round |\n"
          "|---|---|---|---|---|")
    for rounds in (d, 4 * d, 16 * d):
        plan, noisy = compile_circuit(surface(d, 3, rounds=rounds)), compile_circuit(surface(d, 3, "dep", rounds))
        out = np.empty((1024, noisy.records.shape[0]), dtype=np.uint8)
        a, b = median(lambda: plan.run(1, 1)), median(lambda: noisy.run(1, 1024, out=out)) / 1024
        print(f"| {rounds} | {a * 1e6:.1f} | {a * 1e6 / rounds:.2f} | {b * 1e9:.0f} | {b * 1e9 / rounds:.1f} |")

    print("\n| compile | ms |\n|---|---|")
    for d, noise in ((5, "dep"),) if quick else ((11, "dep"), (21, "none")):
        circuit = surface(d, 3, noise)
        ir, _, _, model = Program._build_ir([circuit], 1, sample_noise=False)
        t = median(lambda: _phase_space.compile_ir(ir, circuit.num_qudits, 3, model))
        print(f"| d={d} {noise} | {t * 1e3:.2f} |")

    print("\n| Program, one noiseless shot | first call ms | later calls ms |\n|---|---|---|")
    for d in (5,) if quick else (11, 21):
        for q in (3, 65537):
            circuit = surface(d, q)
            for options in ({"method": "phase_space"}, {"method": "tableau"}, {"reference": "phase_space"}, {}):
                times = []
                for _ in range(5):
                    fresh = surface(d, q)       # a new circuit, so that no cache of the last one is used
                    start = time.perf_counter()
                    Program(fresh).sample_measurements(1, **options)
                    times.append(time.perf_counter() - start)
                program = Program(circuit)
                program.sample_measurements(1, **options)
                later = median(lambda: program.sample_measurements(1, **options))
                name = " ".join(f"{k}={v}" for k, v in options.items()) or "default"
                print(f"| d={d} q={q} {name} | {statistics.median(times) * 1e3:.2f} | {later * 1e3:.3f} |", flush=True)


if __name__ == "__main__":
    main()
