"""Randomized differential fuzz of the native paths, for the sanitizer builds.

Usage: python -P fuzz_native.py <cases> <seed>

Each case builds a random circuit (random Clifford gates, noise, measurements, resets and
detectors, or a noisy memory circuit) at a random dimension and width. It then samples it
through Program, DetectorErrorModel, the compiled sampler and the fault-count sampler. It uses
shot counts and chunk sizes around the 64-bit word boundaries. Each call prints one line: a
digest of the arrays it returned, or the type and message of the exception it raised. Run the
same command with SDIM_NO_NATIVE=1 and diff the two outputs. They must be identical, because
the extension and the fallbacks make the same draws and raise the same errors. Under ASan,
UBSan or TSan, the native run must also produce no report.
"""
import hashlib
import random
import sys

import numpy as np

from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel

QS = (2, 2, 2, 3, 3, 5, 7, 65537, 1000003, 2147483629)
WIDTHS = (1, 2, 3, 5, 8, 31, 63, 64, 65, 70)
SHOTS = (0, 1, 2, 7, 63, 64, 65, 127, 128, 129, 200, 513)
ONE = ("H", "P", "X", "Z", "H_INV", "P_INV", "X_INV", "Z_INV")
TWO = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")


def digest(value):
    h = hashlib.sha1()
    def feed(v):
        if isinstance(v, np.ndarray):
            h.update(f"{v.dtype.str}{v.shape}".encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, (tuple, list)):
            h.update(f"seq{len(v)}".encode())
            for x in v:
                feed(x)
        else:
            h.update(type(v).__name__.encode())
            if isinstance(v, (int, float, str, bool, type(None))):
                h.update(repr(v).encode())
    feed(value)
    return h.hexdigest()[:16]


def detector_expr(rng, nrec):
    k = rng.randint(1, min(3, nrec))
    picks = rng.sample(range(1, nrec + 1), k)
    return " + ".join(f"{rng.randint(1, 3)}*rec[-{p}]" for p in picks)


def random_circuit(rng, q, n):
    c = Circuit(n, q)
    nrec = 0
    for _ in range(rng.randint(3, 50)):
        r = rng.random()
        if r < 0.35 or n == 1:
            c.add_gate(rng.choice(ONE), rng.randrange(n))
        elif r < 0.55:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        elif r < 0.65:
            c.add_gate("N1", rng.randrange(n), prob=rng.choice([0.0, 0.01, 0.3]),
                       noise_channel=rng.choice(["f", "p", "d"]))
        elif r < 0.7 and n > 1:
            a, b = rng.sample(range(n), 2)
            c.add_gate("N2", a, b, prob=rng.choice([0.01, 0.2]))
        elif r < 0.72:
            c.add_gate("N1", rng.randrange(n), pauli_probs=rng.choice([{"X*": 0.05}, {"Z*": 0.1}, {"X*Z*": 0.02}]))
        elif r < 0.85:
            c.add_gate(rng.choice(["M", "M", "M_X"]), rng.randrange(n))
            nrec += 1
        elif r < 0.9:
            c.add_gate("RESET", rng.randrange(n))
        elif nrec:
            c.add_gate("DETECTOR", expr=detector_expr(rng, nrec))
    c.add_gates("M", list(range(n)))
    nrec += n
    for _ in range(rng.randint(0, 4)):
        c.add_gate("DETECTOR", expr=detector_expr(rng, nrec))
    if rng.random() < 0.5:
        c.add_gate("LOGICAL_OBSERVABLE", expr=detector_expr(rng, nrec))
    return c


def memory_circuit(rng, q, n):
    n = max(2, min(n, 9))
    data, anc = list(range(n)), list(range(n, 2 * n - 1))
    c = Circuit(2 * n - 1, q)
    basis_x = rng.random() < 0.5
    if basis_x:
        c.add_gates("H", data)
    for _ in range(rng.randint(1, 4)):
        c.add_gates("RESET", anc)
        c.add_gates("N1", data, prob=rng.choice([0.01, 0.05]), noise_channel=rng.choice(["f", "p", "d"]))
        for i, a in enumerate(anc):
            c.add_gate("CZ", data[i], a)
            c.add_gate("CZ_INV", data[i + 1], a)
        if rng.random() < 0.3:
            c.add_gate("N2", anc[0], data[0], prob=0.02)
        c.add_gates("M", anc)
        for i in range(n - 1):
            c.add_gate("DETECTOR", expr=f"rec[{-(n - 1) + i}]")
    c.add_gates("M_X" if basis_x else "M", data)
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


def call(label, fn):
    try:
        out = digest(fn())
    except Exception as e:  # noqa: BLE001 - the type and message are part of the result
        out = f"{type(e).__name__}: {str(e)[:160]}"
    print(f"{label} {out}", flush=True)


def seeded(seed, fn):
    def run():
        random.seed(seed)
        np.random.seed(seed)
        return fn()
    return run


def case(i, seed0):
    rng = random.Random(seed0 * 1_000_003 + i)
    q = rng.choice(QS)
    n = rng.choice(WIDTHS)
    memory = rng.random() < 0.4
    c = memory_circuit(rng, q, n) if memory else random_circuit(rng, q, n)
    tag = f"case {i} q={q} n={c.num_qudits} mem={int(memory)}"
    s = rng.randrange(1 << 30)
    shots = rng.choice(SHOTS)
    bp = q == 2 and rng.random() < 0.5
    dtype = rng.choice([np.int64, np.int64, np.uint8, np.int32])
    chunk = rng.choice([None, 1, 7, 64, 100])
    p = Program(c)
    call(f"{tag} det shots={shots} bp={int(bp)} dt={np.dtype(dtype).name} ch={chunk}",
         seeded(s, lambda: p.sample_detectors(shots, chunk_size=chunk, dtype=dtype, bit_packed=bp)))
    method = rng.choice(["frame", "tableau"]) if shots <= 128 else "frame"
    call(f"{tag} meas {method} shots={shots} bp={int(bp)}",
         seeded(s + 1, lambda: p.sample_measurements(shots, chunk_size=chunk, bit_packed=bp, method=method)))
    ich = rng.choice([1, 7, 64, 100])
    call(f"{tag} iter shots={shots} ch={ich}",
         seeded(s + 2, lambda: list(p.iter_detectors(shots, chunk_size=ich))))
    # A second call on the same Program takes the cached paths.
    call(f"{tag} det-again shots={shots}", seeded(s + 3, lambda: p.sample_detectors(shots, dtype=dtype)))
    try:
        dem = DetectorErrorModel.from_circuit(c)
    except Exception as e:  # noqa: BLE001
        print(f"{tag} dem {type(e).__name__}: {str(e)[:160]}", flush=True)
        return
    print(f"{tag} dem ok detectors={dem.num_detectors}", flush=True)
    fast = rng.random() < 0.3
    call(f"{tag} dem.sample shots={shots} fast={int(fast)} bp={int(bp)}",
         lambda: dem.sample(shots, seed=s, bit_packed=bp, fast=fast))
    try:
        sampler = dem.compile_sampler(seed=s, dtype=dtype, fast=fast)
    except Exception as e:  # noqa: BLE001
        print(f"{tag} compile_sampler {type(e).__name__}: {str(e)[:160]}", flush=True)
        sampler = dem.compile_sampler(seed=s, fast=fast)
    rf = rng.random() < 0.3
    mask = None
    if dem.num_detectors and rng.random() < 0.3:
        mask = np.zeros(dem.num_detectors, dtype=bool)
        mask[rng.randrange(dem.num_detectors)] = True
    call(f"{tag} cs.sample shots={shots} rf={int(rf)} ps={int(mask is not None)}",
         lambda: (lambda r: r[0] if rf else r)(sampler.sample(shots, rf, postselect=mask, bit_packed=bp)))
    call(f"{tag} cs.sparse shots={shots}", lambda: sampler.sample_sparse(shots, postselect=mask))
    call(f"{tag} cs.iter shots={shots}", lambda: list(sampler.iter_sample(shots, chunk_size=rng.choice([1, 64, 100]))))
    k = rng.randint(0, 3)
    call(f"{tag} cs.fault_count k={k} shots={shots}", lambda: sampler.sample_with_fault_count(k, shots))


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for i in range(cases):
        case(i, seed0)


if __name__ == "__main__":
    main()
