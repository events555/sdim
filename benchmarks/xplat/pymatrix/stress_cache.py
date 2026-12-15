"""Cache-publication stress: threads hammer shared Programs (first calls, cached calls, reads,
in-place mutations); afterwards every seeded serial output must equal a fresh Program's."""
import random
import sys
import threading
import traceback
import os

import numpy as np

from sdim import Circuit, Program


def memory(q, n, rounds, basis_x, noise):
    data, anc = list(range(n)), list(range(n, 2 * n - 1))
    c = Circuit(2 * n - 1, q)
    if basis_x:
        c.add_gates("H", data)
    for _ in range(rounds):
        c.add_gates("RESET", anc)
        c.add_gates("N1", data, prob=noise)
        for i, a in enumerate(anc):
            c.add_gate("CZ", data[i], a)
            c.add_gate("CZ_INV", data[i + 1], a)
        c.add_gates("M", anc)
        for i in range(n - 1):
            c.add_gate("DETECTOR", expr=f"rec[{-(n - 1) + i}]")
    c.add_gates("M_X" if basis_x else "M", data)
    return c


def mutate(c, step, n):
    """An in-place append that changes noise, records and detectors."""
    c.add_gates("N1", [step % n], prob=0.1)
    c.add_gates("M", [n + (step % (n - 1))])
    c.add_gate("DETECTOR", expr="rec[-1]")


def seeded(program, seed, kind):
    random.seed(seed)
    np.random.seed(seed)
    if kind == "det":
        d, o = program.sample_detectors(97)
        return d.tobytes() + o.tobytes()
    if kind == "packed":
        d, o = program.sample_detectors(130, bit_packed=program_q(program) == 2)
        return d.tobytes() + o.tobytes()
    if kind == "meas":
        return program.sample_measurements(65).tobytes()
    if kind == "iter":
        return b"".join(d.tobytes() + o.tobytes() for d, o in program.iter_detectors(150, chunk_size=64))
    raise ValueError(kind)


KINDS = ("det", "packed", "meas", "iter")
MUTATE = os.environ.get("STRESS_MUTATE", "1") == "1"
READS = os.environ.get("STRESS_READS", "1") == "1"
# SHARED=0: each thread makes a fresh Program of the same circuit for every call (the module-level
# caches are shared, the Programs are not), and nothing mutates the circuit.
SHARED = os.environ.get("STRESS_SHARED", "1") == "1"


def program_q(program):
    return program._stress_q


def hammer(shared, circuit, n, q, threads, iters, errors, mutations):
    barrier = threading.Barrier(threads)
    lock = threading.Lock()

    def run(t):
        try:
            barrier.wait()
            for i in range(iters):
                k = KINDS[(t + i) % len(KINDS)]
                program = shared if SHARED else Program(circuit)
                if k == "det":
                    d, _ = program.sample_detectors(33 + t)
                    assert d.shape[0] == 33 + t
                elif k == "packed":
                    program.sample_detectors(70, bit_packed=q == 2)
                elif k == "meas":
                    program.sample_measurements(17)
                else:
                    for _ in program.iter_detectors(40, chunk_size=16):
                        pass
                if READS and t == 0 and i % 7 == 3:
                    program.measurement_results
                if t == 1 and mutations is not None and i % 9 == 4:
                    with lock:
                        mutate(circuit, len(mutations), n)
                        mutations.append(1)
        except Exception:  # noqa: BLE001 - reported by main
            errors.append(traceback.format_exc())

    ts = [threading.Thread(target=run, args=(t,)) for t in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    sys.setswitchinterval(1e-6)
    mismatches = errors_total = checks = 0
    rng = random.Random(seed0)
    for r in range(total):
        q = rng.choice([2, 2, 3, 5, 7, 65537])
        n = rng.choice([3, 5, 8])
        rounds = rng.choice([1, 3, 6])
        basis_x = rng.random() < 0.6
        noise = rng.choice([0.0, 0.01, 0.1])
        mut = rng.random() < 0.5 and MUTATE and SHARED
        circuit = memory(q, n, rounds, basis_x, noise)
        program = Program(circuit)
        program._stress_q = q
        errors = []
        mutations = [] if mut else None
        hammer(program, circuit, n, q, threads=8, iters=12, errors=errors, mutations=mutations)
        errors_total += len(errors)
        for e in errors[:2]:
            print(f"round {r}: ERROR\n{e}", flush=True)
        fresh_c = memory(q, n, rounds, basis_x, noise)
        for s in range(len(mutations or ())):
            mutate(fresh_c, s, n)
        fresh = Program(fresh_c)
        fresh._stress_q = q
        for seed in (r, r + 1000):
            for kind in KINDS:
                checks += 1
                if seeded(program, seed, kind) != seeded(fresh, seed, kind):
                    mismatches += 1
                    print(f"round {r}: MISMATCH q={q} n={n} rounds={rounds} x={basis_x} p={noise} "
                          f"mutations={len(mutations or ())} seed={seed} kind={kind}", flush=True)
    print(f"stress shared={int(SHARED)} mutate={int(MUTATE)} reads={int(READS)} rounds={total} seed={seed0} checks={checks} mismatches={mismatches} errors={errors_total}",
          flush=True)
    return 1 if mismatches or errors_total else 0


if __name__ == "__main__":
    sys.exit(main())
