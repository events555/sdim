"""
Noiseless raw records of rotated surface codes: method="phase_space" against lagsim, which follows
points of phase space in NumPy (https://github.com/shaupthh/lagsim).

lagsim is not a dependency. Install its wheel in an environment of its own, and give that Python:

    uv venv lag && uv pip install --python lag/bin/python --only-binary :all: lagsim==0.1.0
    taskset -c 1 python benchmarks/bench_phase_space_lagsim.py lag/bin/python [--quick]

Both sides run the same gates in one process each, on the core this process is pinned to, and each
number is the median of five runs. The table has both run orders. Before it is timed, lagsim's
records are checked against the relations that sdim's satisfy: the outcomes that are 0 in every shot.
"""

import argparse
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

OTHER = r'''
import pickle, statistics, sys, time
import numpy as np
from lagsim import AffFrame

def run(n, q, ops, shots):
    s, out = AffFrame(q, n, shots, rng=np.random.default_rng(1)), []
    for name, a, b in ops:
        if name == "H": s.h(a)
        elif name == "H_INV": s.h(a); s.h(a); s.h(a)
        elif name == "CNOT": s.c(a, b)
        elif name == "CNOT_INV": s.c_a(-1, a, b)
        elif name == "M": out.append(s.m(a))
        else:
            m = s.m(a)
            out.append(m)
            s.x_a(-m, a)
    return out

n, q, ops, shots, zero = pickle.load(open(sys.argv[1], "rb"))
rows = np.array([np.broadcast_to(np.asarray(r), (shots,)) for r in run(n, q, ops, shots)]) % q
assert not rows[zero].any()
times = []
for _ in range(5):
    start = time.perf_counter()
    run(n, q, ops, shots)
    times.append(time.perf_counter() - start)
print(statistics.median(times))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("python", help="the Python of lagsim's environment")
    parser.add_argument("--quick", action="store_true", help="d = 5 only")
    options = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent))
    from bench_phase_space import median, surface
    from sdim import Program

    print("| d | q | shots | sdim ms | lagsim ms | swapped order |\n|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as folder:
        script, data = Path(folder) / "other.py", Path(folder) / "circuit.pkl"
        script.write_text(OTHER)
        for d in (5,) if options.quick else (11, 21):
            for q in (3, 65537):
                circuit = surface(d, q)
                names = ("H", "H_INV", "CNOT", "CNOT_INV", "M", "RESET")
                ops = [(op.name, op.qudit_index, op.target_index) for op in circuit.operations if op.name in names]
                assert {op.name for op in circuit.operations} <= {*names, "TICK", "DETECTOR", "LOGICAL_OBSERVABLE"}
                # A new circuit: reading `operations` makes instruction objects, and then each call takes longer
                # to check that they have not changed (1.5 ms against 0.07 ms in all at d = 11).
                program = Program(surface(d, q))
                zero = (program.sample_measurements(200, method="phase_space") == 0).all(axis=0).nonzero()[0]
                for shots in (1, 1000):
                    data.write_bytes(pickle.dumps((circuit.num_qudits, q, ops, shots, zero)))

                    def ours():
                        return median(lambda: program.sample_measurements(shots, method="phase_space"))

                    def theirs():
                        return float(subprocess.run([options.python, "-I", str(script), str(data)], check=True,
                                                    capture_output=True, text=True).stdout)

                    a, b = ours(), theirs()
                    e, c = theirs(), ours()
                    a, b, c, e = (1e3 * t for t in (a, b, c, e))
                    print(f"| {d} | {q} | {shots} | {a:.3f} | {b:.1f} | {c:.3f} and {e:.1f} |", flush=True)


if __name__ == "__main__":
    main()
