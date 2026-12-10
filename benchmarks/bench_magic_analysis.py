"""
Size and dimension sweep of `sdim.magic.analyze`.

The circuit is an X-basis repetition memory of distance L with L rounds: L data
qudits in |+>, and L - 1 ancillas that each measure X_i X_(i+1)^-1 once per
round and are reset. After half of the rounds every data qudit gets a T gadget:
T, X, T_INV, X_INV and the diagonal Clifford that makes the gadget act as the
identity, so every detector stays deterministic. The circuit has 2 L T gates.

For each L and d this prints the number of gates, the time of `analyze` (the
best of a few calls after one call that compiles the kernel) and the growth of
the peak resident memory during the call, then the exponent of a power-law fit
of time and of memory against the gate count. Each point runs in its own
process. Building the circuit is not part of what is measured.

    python benchmarks/bench_magic_analysis.py --distances 11 21 41 81 161 --d 3 2147483629
"""

import argparse
import json
import math
import resource
import subprocess
import sys
import time


def memory_circuit(d, length, rounds):
    from sdim import Circuit

    lam = 2 if d == 3 else 1
    circuit = Circuit(2 * length - 1, d)
    data = list(range(length))
    anc = list(range(length, 2 * length - 1))
    circuit.add_gate("H", data)
    for r in range(rounds):
        circuit.add_gate("H", anc)
        for i, a in enumerate(anc):
            circuit.add_gate("CNOT", a, i)
            circuit.add_gate("CNOT_INV", a, i + 1)
        circuit.add_gate("M_X", anc)
        circuit.add_gate("RESET", anc)
        for i in range(len(anc)):
            circuit.add_gate("DETECTOR", expr=f"rec[{i - len(anc)}]")
        if r == rounds // 2 - 1:
            for q in data:
                for name in ["T", "X", "T_INV", "X_INV"] + ["P"] * lam + ["Z"] * lam + ["X", "X_INV"]:
                    circuit.add_gate(name, q)
    circuit.add_gate("M_X", data)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


def point(d, length, repeats):
    """Runs one point in this process and prints its numbers as JSON."""
    from sdim.magic import analyze

    analyze(memory_circuit(d, 3, 2))  # compile the kernel
    circuit = memory_circuit(d, length, length)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        an = analyze(circuit)
        best = min(best, time.perf_counter() - start)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert not an.reference.any()
    print(json.dumps({"gates": len(circuit.operations), "axes": an.num_axes, "targets": an.num_targets,
                      "events": an.num_gauge_events, "columns": an.num_gauge_columns,
                      "kappa": int(an.kappa_ptr[-1]), "seconds": best, "mib": (after - before) / 1024}))


def slope(xs, ys):
    """Least-squares exponent of ys against xs on log-log axes."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(max(y, 1e-9)) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--distances", type=int, nargs="+", default=[11, 21, 41, 81, 161])
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--point", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.point:
        point(args.point[0], args.point[1], args.repeats)
        return
    for d in args.d:
        print(f"d = {d}")
        print(f"{'L':>5} {'gates':>9} {'T gates':>8} {'targets':>8} {'events':>8} {'columns':>8} "
              f"{'nnz kappa':>9} {'seconds':>9} {'MiB':>8}")
        rows = []
        for length in args.distances:
            out = subprocess.run([sys.executable, __file__, "--point", str(d), str(length), "--repeats",
                                  str(args.repeats)], capture_output=True, text=True)
            if out.returncode:
                print(f"{length:>5} failed: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else '?'}")
                continue
            r = json.loads(out.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{length:>5} {r['gates']:>9} {r['axes']:>8} {r['targets']:>8} {r['events']:>8} "
                  f"{r['columns']:>8} {r['kappa']:>9} {r['seconds']:>9.4f} {r['mib']:>8.1f}")
        if len(rows) >= 3:
            gates = [r["gates"] for r in rows]
            print(f"exponent against gates: time {slope(gates, [r['seconds'] for r in rows]):.2f}, "
                  f"time over the last three points {slope(gates[-3:], [r['seconds'] for r in rows[-3:]]):.2f}, "
                  f"memory over the last three points {slope(gates[-3:], [r['mib'] for r in rows[-3:]]):.2f}")
        print()


if __name__ == "__main__":
    main()
