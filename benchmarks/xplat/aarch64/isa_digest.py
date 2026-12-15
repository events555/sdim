"""
sha256 digests of sdim results at sizes that cross every vector-width tail, to compare instruction sets
(SDIM_NATIVE_ISA = scalar, neon, sse2, avx2, avx512; SDIM_NO_NATIVE=1 for numba), CPU models and platforms.

    python -P isa_digest.py <out.json> [--quick]

Every case is seeded. The cases:
  axpy   sdim._backend.axpy_mod (the kernel with a NEON path) at lengths 0..40 and around 64*k, every q class.
  meas   a wide noisy circuit read out directly: n qudits in {1, 7..9, 63..65, ...}, shots around 64*k.
         Columns and shots cross the byte, 64-bit word and 256/512-bit block boundaries of the packed frame.
  det    a repetition-code memory (frame_prep, compact packed ops, detector storage) with bit-packed and plain
         detectors, sample_measurements and iter_detectors(chunk_size=64).
  rand   random Clifford + noise + MUL circuits (the gate-records kernel), frame and tableau methods.
  dem    sample_detectors(method="dem").
Two runs agree when every digest is equal (compare_digests.py).
"""
import hashlib
import json
import random
import sys
import time

import numpy as np

from sdim import Circuit, Program
from sdim import _backend

QUICK = "--quick" in sys.argv
QS = (2, 3, 5, 7, 65537, 2147483629) if not QUICK else (2, 3, 65537)
SHOTS = (1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1025)
WIDTHS = (1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513)
if QUICK:
    SHOTS = (1, 63, 64, 65, 257, 513)
    WIDTHS = (1, 9, 64, 65, 257)

ONE = ("H", "H_INV", "P", "P_INV", "X", "Z", "X_INV", "Z_INV")
TWO = ("CNOT", "CZ", "CZ_INV", "SWAP")


def h(*arrays):
    d = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        d.update(str(a.dtype).encode() + str(a.shape).encode())
        d.update(a.tobytes())
    return d.hexdigest()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)


def axpy_cases(out):
    lengths = list(range(0, 41)) + [63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4097]
    for q in (2, 3, 5, 7, 255, 256, 257, 65535, 65537, 1000003, 2 ** 31 - 1, 2147483629):
        rng = np.random.default_rng(q)
        res = []
        for n in lengths:
            for c in (0, 1, q - 1, int(rng.integers(0, q))):
                x = rng.integers(0, q, size=n, dtype=np.int64)
                y = rng.integers(0, q, size=n, dtype=np.int64)
                _backend.axpy_mod(y, x, c, q)
                res.append(y)
                z = x.copy()
                _backend.axpy_mod(z, z, c, q)           # x is y
                res.append(z)
        out[f"axpy q={q}"] = h(*res)


def wide_circuit(n, q, seed):
    rng = random.Random(seed)
    c = Circuit(n, q)
    for t in range(n):
        if rng.random() < 0.5:
            c.add_gate("H", t)
    c.add_gates("N1", list(range(n)), prob=0.07)
    for t in range(0, n - 1, 3):
        c.add_gate("CNOT", t, t + 1)
    c.add_gates("M", list(range(n)))
    for t in range(n):
        c.add_gate("DETECTOR", expr=f"rec[{-n + t}]")
    return c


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


def random_circuit(d, n, depth, seed):
    rng = random.Random(seed)
    c = Circuit(n, d)
    m = 0
    for _ in range(depth):
        r = rng.random()
        if r < 0.3 and n > 1:
            a, b = rng.sample(range(n), 2)
            c.add_gate(rng.choice(TWO), a, b)
        elif r < 0.65:
            c.add_gate(rng.choice(ONE), rng.randrange(n))
        elif r < 0.7 and d > 2:
            s = rng.randrange(1, d)
            while np.gcd(s, d) != 1:
                s = rng.randrange(1, d)
            c.add_gate("MUL", rng.randrange(n), a=s)
        elif r < 0.8:
            c.add_gate("N1", rng.randrange(n), prob=0.1)
        elif r < 0.9:
            c.add_gate("M", rng.randrange(n))
            m += 1
        else:
            c.add_gate("RESET", rng.randrange(n))
        if m and rng.random() < 0.1:
            c.add_gate("DETECTOR", expr=f"rec[-{rng.randrange(1, m + 1)}]")
    c.add_gates("M", list(range(n)))
    return c


def cpu_info():
    """What numba's LLVM and NumPy's dispatch saw on this CPU (they pick code by it; sdim's native code does not)."""
    info = {}
    try:
        import llvmlite.binding as ll
        info["llvm_cpu"] = ll.get_host_cpu_name()
        info["llvm_features"] = ",".join(sorted(f for f in ll.get_host_cpu_features().flatten().split(",")
                                              if f.startswith("+")))
    except Exception as e:  # noqa: BLE001
        info["llvm"] = repr(e)
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as f
        info["numpy_features"] = ",".join(sorted(k for k, v in f.items() if v))
    except Exception as e:  # noqa: BLE001
        info["numpy"] = repr(e)
    return info


def main():
    out = {}
    times = {}
    t0 = time.perf_counter()
    axpy_cases(out)
    times["axpy"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in QS:
        for n in WIDTHS:
            p = Program(wide_circuit(n, q, seed=n * 7 + q % 1000))
            for s in SHOTS:
                seed_all(1000 * n + s)
                out[f"meas q={q} n={n} shots={s}"] = h(p.sample_measurements(s))
                seed_all(1000 * n + s + 1)
                d, o = p.sample_detectors(s, bit_packed=(q == 2))
                out[f"wdet q={q} n={n} shots={s} packed={q == 2}"] = h(d, o)
    times["meas"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in QS:
        for n in ((2, 3, 5, 9, 33) if not QUICK else (3, 9)):
            for basis_x in (False, True):
                p = Program(memory(q, n, 3, basis_x, 0.05))
                key = f"q={q} n={n} x={basis_x}"
                for s in SHOTS:
                    seed_all(s)
                    d, o = p.sample_detectors(s)
                    out[f"det {key} shots={s}"] = h(d, o)
                    if q == 2:
                        seed_all(s)
                        d, o = p.sample_detectors(s, bit_packed=True)
                        out[f"detp {key} shots={s}"] = h(d, o)
                seed_all(5)
                out[f"iter {key}"] = h(*[a for d, o in p.iter_detectors(300, chunk_size=64) for a in (d, o)])
                seed_all(6)
                out[f"mm {key}"] = h(p.sample_measurements(129))
                seed_all(7)
                d, o = p.sample_detectors(257, method="dem")
                out[f"dem {key}"] = h(d, o)
    times["det"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    for d in ((2, 3, 5, 7, 11, 65537, 2147483629) if not QUICK else (2, 3, 65537)):
        for seed in range(6 if not QUICK else 2):
            n = (1, 2, 5, 9, 64, 65)[seed % 6]
            c = random_circuit(d, n, 60 + 10 * seed, 1000 * seed + d % 997)
            p = Program(c)
            for s in (1, 64, 65, 513):
                seed_all(seed + s)
                out[f"rand d={d} seed={seed} shots={s}"] = h(p.sample_measurements(s))
            seed_all(seed)
            out[f"tab d={d} seed={seed}"] = h(Program(c).sample_measurements(3, method="tableau"))
    times["rand"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    # Big arrays: 65601 = 64 * 1025 + 1 shots cross 64k and every 128/256/512-bit block tail at once.
    for q in ((2, 3, 65537, 2147483629) if not QUICK else (2, 3)):
        p = Program(wide_circuit(65, q, seed=17 + q % 1000))
        seed_all(q % 1009)
        out[f"big meas q={q} n=65 shots=65601"] = h(p.sample_measurements(65601))
        seed_all(q % 1013)
        out[f"big wdet q={q} n=65 shots=65601"] = h(*p.sample_detectors(65601, bit_packed=(q == 2)))
        p = Program(wide_circuit(257, q, seed=19 + q % 1000))
        seed_all(q % 1019)
        out[f"big meas q={q} n=257 shots=4097"] = h(p.sample_measurements(4097))
        p = Program(memory(q, 9, 3, False, 0.05))
        seed_all(q % 1021)
        out[f"big det q={q} n=9 shots=65601"] = h(*p.sample_detectors(65601))
    times["big"] = time.perf_counter() - t0

    info = {"backend": _backend.report(), "isa": _backend.native_isa() if _backend._native() else None,
            "numpy": np.__version__, "quick": QUICK, "seconds": times, "cases": len(out), "cpu": cpu_info()}
    json.dump({"info": info, "digests": out}, open(sys.argv[1], "w"), indent=1, sort_keys=True)
    print(info)


main()
