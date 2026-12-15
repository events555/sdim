"""
Size and dimension sweep of `sdim.magic.analyze` and, with `--model`, of `sdim.magic.model`.

The circuit is an X-basis repetition memory of distance L with L rounds: L data
qudits in |+>, and L - 1 ancillas that each measure X_i X_(i+1)^-1 once per
round and are reset. A detector compares each ancilla record with the record
of the round before (the first round is read alone). After half of the rounds
every data qudit gets a T gadget: T, X, T_INV, X_INV and the diagonal Clifford
that makes the gadget act as the identity, so every detector stays
deterministic. The circuit has 2 L T gates.

For each L and d this prints the number of gates, the time of `analyze` (the
best of a few calls after one call that compiles the kernel), split into its
stages, and the growth of the peak resident memory during the call, then the
exponent of a power-law fit of each column against the gate count. The stages
are `Program._build_ir` (an existing step, which compiles the detector
expressions), the backward sweep, the column basis and the determinism test.
"new" is the whole call without `_build_ir`. Each point runs in its own
process. Building the circuit is not part of what is measured.

    python benchmarks/bench_magic_analysis.py --distances 21 41 81 161 321 641 --d 3 2147483629

With `--model` the circuit gets circuit-level noise and the call is `model`: an
N1 after every H, RESET, T and T_INV, an N2 after every CNOT and CNOT_INV, and
a Z-type N1 before every M_X. The two extra stages are reading the noise gates
(the parser of `sdim.dem`) and building the fault table (the test for gauge
shifts, the merge of lines and the CSR arrays). The sweep then also reads the
unit faults. The extra columns are the noise gates, the mechanisms, the rows
of the fault table and the entries of f and tau.

    python benchmarks/bench_magic_analysis.py --model --distances 21 41 81 161 321 --d 3 2147483629

With `--single-round` every detector reads one record, as in a circuit whose
detectors are not differences of rounds. A detector after the T layer then
stays coupled to all earlier rounds, and the sweep costs the (detector, gate)
pairs that meet, about L**3, as the DEM build of `sdim.dem` does on such
detectors.
"""

import argparse
import json
import math
import resource
import subprocess
import sys
import time


def memory_circuit(d, length, rounds, single_round=False):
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
        m = len(anc)
        for i in range(m):
            if r == 0 or single_round:
                circuit.add_gate("DETECTOR", expr=f"rec[{i - m}]")
            else:
                circuit.add_gate("DETECTOR", expr=f"rec[{i - m}] - rec[{i - 2 * m}]")
        if r == rounds // 2 - 1:
            for q in data:
                for name in ["T", "X", "T_INV", "X_INV"] + ["P"] * lam + ["Z"] * lam + ["X", "X_INV"]:
                    circuit.add_gate(name, q)
    circuit.add_gate("M_X", data)
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return circuit


def noisy_memory_circuit(d, length, rounds, single_round=False):
    """`memory_circuit` with circuit-level noise."""
    from sdim import Circuit

    clean = memory_circuit(d, length, rounds, single_round)
    circuit = Circuit(clean.num_qudits, d)
    for instr in clean.operations:
        if instr.name == "M_X":
            circuit.add_gate("N1", instr.qudit_index, prob=0.003, noise_channel="p")
        circuit.operations.append(instr)
        if instr.name in ("CNOT", "CNOT_INV"):
            circuit.add_gate("N2", instr.qudit_index, instr.target_index, prob=0.002)
        elif instr.name in ("H", "RESET", "T", "T_INV"):
            circuit.add_gate("N1", instr.qudit_index, prob=0.001)
    return circuit


STAGES = ("build_ir", "sweep", "basis", "determinism")
MODEL_STAGES = STAGES + ("noise", "table")


def timed_stages(spent):
    """Wraps the four stages of `analyze` so that each call adds its time to `spent`."""
    from sdim import magic
    from sdim.program import Program

    def wrap(owner, name, key):
        inner = getattr(owner, name)

        def outer(*args, **kwargs):
            start = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                spent[key] += time.perf_counter() - start

        setattr(owner, name, staticmethod(outer) if owner is Program else outer)

    wrap(Program, "_build_ir", "build_ir")
    wrap(magic._Sweep, "run", "sweep")
    wrap(magic, "_column_basis", "basis")
    wrap(magic, "_determinism", "determinism")
    if "noise" in spent:
        wrap(magic, "_read_noise", "noise")
        wrap(magic, "_gauge_shifts", "table")
        wrap(magic, "_build_model", "table")


def point(d, length, repeats, single_round, with_model=False):
    """Runs one point in this process and prints its numbers as JSON."""
    from sdim.magic import analyze, model

    stages = MODEL_STAGES if with_model else STAGES
    build = noisy_memory_circuit if with_model else memory_circuit
    call = model if with_model else analyze
    call(build(d, 3, 2))  # compile the kernel
    circuit = build(d, length, length, single_round)
    spent = dict.fromkeys(stages, 0.0)
    timed_stages(spent)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    best = None
    for _ in range(repeats):
        for key in stages:
            spent[key] = 0.0
        start = time.perf_counter()
        result = call(circuit)
        total = time.perf_counter() - start
        if best is None or total < best["seconds"]:
            best = dict(spent, seconds=total, new=total - spent["build_ir"])
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    an = result.analysis if with_model else result
    assert not an.reference.any()
    extra = {}
    if with_model:
        extra = dict(noise_gates=len(result.noise_code), mechanisms=result.num_mechanisms, rows=result.num_rows,
                     nnz_f=len(result.f_target), nnz_tau=len(result.tau_axis), shifts=result.num_gauge_shifts)
    print(json.dumps(dict(best, gates=len(circuit.operations), axes=an.num_axes, targets=an.num_targets,
                          events=an.num_gauge_events, columns=an.num_gauge_columns,
                          mib=(after - before) / 1024, **extra)))


def slope(xs, ys):
    """Least-squares exponent of ys against xs on log-log axes."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(max(y, 1e-9)) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--distances", type=int, nargs="+", default=[21, 41, 81, 161, 321])
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--single-round", action="store_true", help="every detector reads one record")
    parser.add_argument("--model", action="store_true", help="time sdim.magic.model on the circuit with noise")
    parser.add_argument("--point", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.point:
        point(args.point[0], args.point[1], args.repeats, args.single_round, args.model)
        return
    stages = MODEL_STAGES if args.model else STAGES
    columns = ("seconds", "new") + stages
    flags = (["--single-round"] if args.single_round else []) + (["--model"] if args.model else [])
    for d in args.d:
        print(f"d = {d}" + (", single-round detectors" if args.single_round else ""))
        print(f"{'L':>5} {'gates':>9} {'T gates':>8} {'targets':>8} {'events':>8} {'columns':>8} {'total s':>9} "
              f"{'new s':>9} {'build_ir':>9} {'sweep':>9} {'basis':>9} {'determ.':>9} "
              + (f"{'noise':>9} {'table':>9} " if args.model else "") + f"{'MiB':>8}"
              + (f" {'N gates':>9} {'mechs':>9} {'rows':>9} {'nnz f':>9} {'nnz tau':>8} {'shifts':>8}" if args.model
                 else ""))
        rows = []
        for length in args.distances:
            command = [sys.executable, __file__, "--point", str(d), str(length), "--repeats", str(args.repeats)]
            out = subprocess.run(command + flags, capture_output=True, text=True)
            if out.returncode:
                print(f"{length:>5} failed: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else '?'}")
                continue
            r = json.loads(out.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{length:>5} {r['gates']:>9} {r['axes']:>8} {r['targets']:>8} {r['events']:>8} "
                  f"{r['columns']:>8} " + " ".join(f"{r[c]:>9.4f}" for c in columns) + f" {r['mib']:>8.1f}"
                  + (f" {r['noise_gates']:>9} {r['mechanisms']:>9} {r['rows']:>9} {r['nnz_f']:>9} {r['nnz_tau']:>8} "
                     f"{r['shifts']:>8}" if args.model else ""))
        if len(rows) >= 3:
            gates = [r["gates"] for r in rows]
            fits = " ".join(f"{slope(gates, [r[c] for r in rows]):>9.2f}" for c in columns)
            print(f"{'exponent against gates':>51} {fits} {slope(gates, [r['mib'] for r in rows]):>8.2f}")
            fits = " ".join(f"{slope(gates[-3:], [r[c] for r in rows[-3:]]):>9.2f}" for c in columns)
            print(f"{'over the last three points':>51} {fits} "
                  f"{slope(gates[-3:], [r['mib'] for r in rows[-3:]]):>8.2f}")
        print()


if __name__ == "__main__":
    main()
