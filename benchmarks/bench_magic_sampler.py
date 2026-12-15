"""
Size and dimension sweep of the exact sampler `sdim.magic.compile_sampler`.

Two memory circuits with a layer of T gadgets after the middle round, under
circuit-level noise of strength p (0.001 by default):

- `--code rep`: the X-basis repetition memory of distance L with L rounds and
  round-difference detectors (`memory_circuit` of bench_magic_analysis.py),
  with an N1 after every H, RESET, T and T_INV, an N2 after every CNOT and
  CNOT_INV, and a Z-type N1 before every M_X, all at rate p. It has 2 L T
  gates.
- `--code surface`: the Z-basis surface code memory of shepherd,
  `LogicalErrorRate(q, rounds="d").build(surface_code(L, q))`, with on every
  data qudit after the middle round the X-axis T gadget H, T, X, T_INV,
  X_INV, P^lam, Z^lam, X, X_INV, H_INV, which acts as the identity. The noise
  is `NoiseModel.circuit_level(q, p)` (depolarizing after I and after each
  SUM, a shift before M and after RESET). It has 2 n T gates, n the number of
  data qudits.

For each L and d the script prints the size of the model, the time to build
it (`sdim.magic.model`) and to pack it (`MagicSampler`), and the time per
shot of `sample` (the best of a few calls after one call
that compiles the kernel), in dtype "auto". A call draws about `--entries`
values (2**24 by default), so the shots per call fall as the detectors grow,
down to one block of 256, and are at most 2**17. Next to it, the time per shot of
`sdim.dem.CompiledDemSampler` on the same circuit without its T gadgets
(DEM), and of the magic sampler on that T-free circuit (magic T-free). The
column "rot/shot" is the expected number of fired mechanisms per shot that
rotate a live axis, and "coins" the mean number of gauge columns per rotated
live axis. Each point runs in its own process with one sampler thread
(NUMBA_NUM_THREADS=1, so that the times are per core), and the growth of the
peak resident memory during the sampling calls is given in MiB. The last
lines are the exponents of a power-law fit against L and against the number
of detectors.

    python benchmarks/bench_magic_sampler.py --code rep --distances 21 41 81 161 321 --d 3 2147483629
    python benchmarks/bench_magic_sampler.py --code surface --distances 5 7 11 15 21 --d 3 2147483629
"""

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def t_gadget(d):
    """The gates of the T gadget that acts as the identity, in order."""
    lam = 2 if d == 3 else 1
    return ["T", "X", "T_INV", "X_INV"] + ["P"] * lam + ["Z"] * lam + ["X", "X_INV"]


def rep_circuits(d, length, p):
    """(noisy circuit with the T layer, noisy circuit without it) of the repetition memory."""
    from sdim import Circuit
    from bench_magic_analysis import memory_circuit

    out = []
    for magic in (True, False):
        clean = memory_circuit(d, length, length)
        circuit = Circuit(clean.num_qudits, d)
        for instr in clean.operations:
            if not magic and instr.name in ("T", "T_INV", "X", "X_INV", "P", "Z"):
                continue
            if instr.name == "M_X":
                circuit.add_gate("N1", instr.qudit_index, prob=p, noise_channel="p")
            circuit.operations.append(instr)
            if instr.name in ("CNOT", "CNOT_INV"):
                circuit.add_gate("N2", instr.qudit_index, instr.target_index, prob=p)
            elif instr.name in ("H", "RESET", "T", "T_INV"):
                circuit.add_gate("N1", instr.qudit_index, prob=p)
        out.append(circuit)
    return out


def surface_circuits(d, length, p):
    """(noisy circuit with the T layer, noisy circuit without it) of the surface code memory."""
    from sdim import Circuit
    from shepherd.benchmarking.ler import LogicalErrorRate
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel

    code = surface_code(length, d)
    clean = LogicalErrorRate(d, rounds="d").build(code)
    data = list(range(code.n))
    rounds = length
    # A round ends with its third TICK. The gadget goes after round rounds // 2 - 1.
    ticks = [i for i, instr in enumerate(clean.operations) if instr.name == "TICK"]
    cut = ticks[3 * max(rounds // 2, 1) - 1] + 1
    magic = Circuit(clean.num_qudits, d)
    magic.operations.extend(clean.operations[:cut])
    for name in ["H"] + t_gadget(d) + ["H_INV"]:
        magic.add_gates(name, data)
    magic.add_gate("TICK")
    magic.operations.extend(clean.operations[cut:])
    noise = NoiseModel.circuit_level(d, p)
    return noise.apply(magic), noise.apply(clean)


def per_shot(sampler, shots, repeats):
    """The best time per shot of `repeats` calls of `shots` shots, in microseconds."""
    sampler.sample(256)
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        det, obs = sampler.sample(shots)
        best = min(best, time.perf_counter() - start)
        del det, obs
    return 1e6 * best / shots


def point(code, d, length, p, entries, repeats):
    """Runs one point in this process and prints its numbers as JSON."""
    import numpy as np

    from sdim import magic
    from sdim.dem import DetectorErrorModel

    build = rep_circuits if code == "rep" else surface_circuits
    warm, warm_free = build(d, 3, p)
    magic.compile_sampler(warm, seed=0, dtype="auto").sample(300)
    DetectorErrorModel.from_circuit(warm_free).compile_sampler(seed=0, dtype="auto").sample(300)

    start = time.perf_counter()
    circuit, free = build(d, length, p)
    build_seconds = time.perf_counter() - start
    start = time.perf_counter()
    model = magic.model(circuit)
    model_seconds = time.perf_counter() - start
    start = time.perf_counter()
    sampler = magic.MagicSampler(model, seed=1, dtype="auto")
    pack_seconds = time.perf_counter() - start
    # The output is dense, one entry per shot and detector: keep it near `entries` per call.
    an = model.analysis
    shots = min(1 << 17, max(256, entries // max(an.num_targets, 1) // 256 * 256))

    arrays = sampler._arrays
    n_real = arrays.axes[0]
    kap_ptr = arrays.axes[7]
    entries = np.diff(arrays.row_ptr)
    live_rows = np.flatnonzero(np.add.reduceat((arrays.row_tgt >= n_real).astype(np.int64), arrays.row_ptr[:-1])
                               * (entries > 0) > 0) if len(entries) else np.zeros(0, dtype=np.int64)
    mech_of_row = np.repeat(np.arange(model.num_mechanisms), np.diff(model.generator_ptr))
    rotating = np.unique(mech_of_row[live_rows])
    rot_per_shot = float(np.minimum(model.probability[rotating], 1.0).sum())
    coins = float(np.diff(kap_ptr).mean()) if len(kap_ptr) > 1 else 0.0

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    us = per_shot(sampler, shots, repeats)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dem = DetectorErrorModel.from_circuit(free)
    dem_us = per_shot(dem.compile_sampler(seed=1, dtype="auto"), shots, repeats)
    free_us = per_shot(magic.compile_sampler(free, seed=1, dtype="auto"), shots, repeats)
    print(json.dumps(dict(shots=shots,
        gates=len(circuit.operations), axes=an.num_axes, live=len(arrays.live_axis), detectors=an.num_detectors,
        mechanisms=model.num_mechanisms, columns=an.num_gauge_columns, rot_per_shot=rot_per_shot, coins=coins,
        build=build_seconds, model=model_seconds, pack=pack_seconds, us=us, dem_us=dem_us, free_us=free_us,
        mib=(after - before) / 1024)))


def slope(xs, ys):
    """Least-squares exponent of ys against xs on log-log axes."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(max(y, 1e-12)) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--code", choices=("rep", "surface"), default="rep")
    parser.add_argument("--distances", type=int, nargs="+", default=None)
    parser.add_argument("--d", type=int, nargs="+", default=[3, 2147483629])
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--entries", type=int, default=1 << 24,
                        help="shots per call times detectors and observables, at least 256 shots")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--point", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.point:
        point(args.code, args.point[0], args.point[1], args.p, args.entries, args.repeats)
        return
    distances = args.distances or ([21, 41, 81, 161, 321] if args.code == "rep" else [5, 7, 11, 15, 21])
    env = dict(os.environ, NUMBA_NUM_THREADS="1")
    columns = ("model", "pack", "us", "dem_us", "free_us", "mib")
    for d in args.d:
        print(f"{args.code} memory, d = {d}, p = {args.p}, dtype auto, one thread")
        print(f"{'L':>4} {'shots':>6} {'gates':>9} {'T':>6} {'live':>6} {'dets':>7} {'mechs':>8} {'columns':>8} {'rot/shot':>9} "
              f"{'coins':>6} {'model s':>9} {'pack s':>9} {'us/shot':>9} {'DEM us':>9} {'T-free':>9} {'MiB':>7}")
        rows = []
        for length in args.distances or distances:
            command = [sys.executable, __file__, "--code", args.code, "--point", str(d), str(length),
                       "--p", str(args.p), "--entries", str(args.entries), "--repeats", str(args.repeats)]
            out = subprocess.run(command, capture_output=True, text=True, env=env)
            if out.returncode:
                print(f"{length:>4} failed: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else '?'}")
                continue
            r = json.loads(out.stdout.strip().splitlines()[-1])
            r["L"] = length
            rows.append(r)
            print(f"{length:>4} {r['shots']:>6} {r['gates']:>9} {r['axes']:>6} {r['live']:>6} {r['detectors']:>7} "
                  f"{r['mechanisms']:>8} {r['columns']:>8} {r['rot_per_shot']:>9.3f} {r['coins']:>6.2f} "
                  f"{r['model']:>9.3f} {r['pack']:>9.4f} {r['us']:>9.3f} {r['dem_us']:>9.3f} {r['free_us']:>9.3f} "
                  f"{r['mib']:>7.1f}")
        if len(rows) >= 3:
            for key, name in (("L", "L"), ("detectors", "detectors")):
                xs = [r[key] for r in rows]
                fits = " ".join(f"{c} {slope(xs, [r[c] for r in rows]):.2f}" for c in columns[:5])
                print(f"  exponent against {name}: {fits}")
        print()


if __name__ == "__main__":
    main()
