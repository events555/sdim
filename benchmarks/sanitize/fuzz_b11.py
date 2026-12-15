"""Differential fuzz of the native surface added in b11, for the sanitizer builds.

Usage: python -P fuzz_b11.py <mode> <cases> <seed>
  mode: cases | mutate | boundary | invalid | threads | all

It extends fuzz_native.py:
  cases     bit_packed=True for frame, tableau and DEM sampling at every dimension (the ValueError
            for d != 2 must match), sample_measurements(method="tableau") with and without
            exposed circuit.operations, then measurement_results and stabilizer_tableau.
  mutate    a Program keeps being used while its circuit changes between calls: add_gate,
            in-place edits of an instruction (qudit_index, gate_id, params), list edits
            (append, insert, del), pickled Programs and circuits, copy.copy and copy.deepcopy.
            After each edit the old Program must give what a fresh Program of the edited
            circuit gives under the same seeds ("fresh=1").
  boundary  empty circuits, 1/64/65/127/128 qudits, op and noise counts around the native
            chunk limits (128, 256, 4096), shots 0/1/63/64/65, odd measurement counts and
            detectors that reach back several rounds.
  invalid   bad shots, chunk sizes, dtypes, methods, postselect masks and add_gates targets
            (negative, huge, bool, float, wrong dtype, non-contiguous, readonly, 2-D).
  threads   4 threads share one Program (sampling, iterators, result reads and add_gate), then
            a serial seeded check of that Program against a fresh one. Run it under TSan.

Each call prints one line: a digest of what it returned plus a digest of the state of both
global generators after it (random consumption), or the exception type and message. Run the
same command with SDIM_NO_NATIVE=1 and diff the outputs; they must be identical. Under ASan,
UBSan or TSan the native run must also produce no report.
"""
import copy
import os
import pickle
import random
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzz_native import digest, memory_circuit, random_circuit  # noqa: E402

from sdim import Circuit, Program  # noqa: E402
from sdim.circuit import CircuitInstruction  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

QS = (2, 2, 3, 3, 5, 65537, 7, 1000003)
WIDTHS = (1, 2, 3, 5, 8, 31, 63, 64, 65, 127, 128)
SHOTS = (0, 1, 2, 7, 63, 64, 65, 127, 128, 129)
ONE = ("H", "P", "X", "Z", "H_INV", "P_INV", "X_INV", "Z_INV")


def plain(v, depth=0):
    """Results and tableaux as nested tuples of arrays and scalars, independent of identity."""
    if depth > 6:
        return type(v).__name__
    if isinstance(v, np.ndarray) or isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return tuple(plain(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return tuple((k, plain(v[k], depth + 1)) for k in sorted(v, key=repr))
    fields = getattr(v, "__dict__", None)
    if fields is not None:
        return (type(v).__name__,) + tuple((k, plain(fields[k], depth + 1)) for k in sorted(fields)
                                           if not k.startswith("_"))
    return type(v).__name__


def rng_state():
    return digest((random.getstate()[1], np.random.get_state()[1], np.random.get_state()[2]))


def call(label, fn):
    try:
        out = digest(fn())
    except Exception as e:  # noqa: BLE001 - the type and message are part of the result
        out = f"{type(e).__name__}: {str(e)[:160]}"
    print(f"{label} {out} rng={rng_state()}", flush=True)
    return out


def seeded(seed, fn):
    def run():
        random.seed(seed)
        np.random.seed(seed)
        return fn()
    return run


def program_state(p):
    return plain((p.measurement_results, p.stabilizer_tableau))


# --------------------------------------------------------------------------- cases

def run_case(i, seed0):
    rng = random.Random(seed0 * 7_000_003 + i)
    q = rng.choice(QS)
    n = rng.choice(WIDTHS)
    memory = rng.random() < 0.3
    c = memory_circuit(rng, q, n) if memory else random_circuit(rng, q, n)
    expose = rng.random() < 0.5
    if expose:
        c.operations  # noqa: B018 - reading it exposes the mutable list
    tag = f"case {i} q={q} n={c.num_qudits} mem={int(memory)} exp={int(expose)}"
    s = rng.randrange(1 << 30)
    shots = rng.choice(SHOTS)
    bp = rng.random() < 0.5
    p = Program(c)
    dmethod = rng.choice(["frame", "frame", "dem"])
    call(f"{tag} det {dmethod} shots={shots} bp={int(bp)}",
         seeded(s, lambda: p.sample_detectors(shots, bit_packed=bp, method=dmethod)))
    tshots = shots if c.num_qudits <= 31 else min(shots, 7)
    call(f"{tag} meas tableau shots={tshots} bp={int(bp)}",
         seeded(s + 1, lambda: p.sample_measurements(tshots, bit_packed=bp, method="tableau")))
    call(f"{tag} state", lambda: program_state(p))
    call(f"{tag} meas frame shots={shots} bp={int(bp)}",
         seeded(s + 2, lambda: p.sample_measurements(shots, bit_packed=bp, chunk_size=rng.choice([None, 7, 64]))))
    call(f"{tag} meas tableau-again shots={min(tshots, 3)}",
         seeded(s + 3, lambda: p.sample_measurements(min(tshots, 3), method="tableau")))
    call(f"{tag} iter shots={shots}",
         seeded(s + 4, lambda: list(p.iter_detectors(shots, chunk_size=rng.choice([1, 64, 100]), bit_packed=bp))))
    call(f"{tag} iter-meas shots={shots}",
         seeded(s + 5, lambda: list(p.iter_measurements(shots, chunk_size=rng.choice([1, 64, 100]), bit_packed=bp))))
    try:
        dem = DetectorErrorModel.from_circuit(c)
    except Exception as e:  # noqa: BLE001
        print(f"{tag} dem {type(e).__name__}: {str(e)[:160]}", flush=True)
        return
    fast = rng.random() < 0.5
    call(f"{tag} dem.sample shots={shots} fast={int(fast)} bp={int(bp)}",
         lambda: dem.sample(shots, seed=s, bit_packed=bp, fast=fast))
    sampler = dem.compile_sampler(seed=s, fast=fast)
    mask = None
    if dem.num_detectors and rng.random() < 0.3:
        mask = np.zeros(dem.num_detectors, dtype=bool)
        mask[rng.randrange(dem.num_detectors)] = True
    call(f"{tag} cs.sample shots={shots} bp={int(bp)} ps={int(mask is not None)}",
         lambda: sampler.sample(shots, postselect=mask, bit_packed=bp))
    call(f"{tag} cs.iter shots={shots} ps={int(mask is not None)}",
         lambda: list(sampler.iter_sample(shots, chunk_size=rng.choice([1, 64, 100]), postselect=mask)))


# --------------------------------------------------------------------------- mutate

def mutate(rng, c, kind):
    """Edit circuit c in place; returns a short description."""
    n = c.num_qudits
    if kind == "add_gate":
        g = rng.choice(ONE)
        c.add_gate(g, rng.randrange(n))
        c.add_gate("M", rng.randrange(n))
        c.add_gate("DETECTOR", expr="rec[-1]")
        return f"add {g}"
    ops = c.operations
    if kind == "qudit_index":
        idx = [k for k, op in enumerate(ops) if op.name in ONE and op.target_index is None]
        if not idx or n == 1:
            return "none"
        k = rng.choice(idx)
        ops[k].qudit_index = (ops[k].qudit_index + 1) % n
        return f"qudit {k}"
    if kind == "gate_id":
        idx = [k for k, op in enumerate(ops) if op.name in ONE]
        if not idx:
            return "none"
        k = rng.choice(idx)
        new = rng.choice(ONE)
        ops[k].gate_id = c.gate_data.get_gate_id(new)
        ops[k].name = new
        ops[k].gate_name = new
        return f"gate {k} {new}"
    if kind == "params":
        idx = [k for k, op in enumerate(ops) if op.params and ("prob" in op.params or "expr" in op.params)]
        if not idx:
            return "none"
        k = rng.choice(idx)
        if "prob" in ops[k].params:
            ops[k].params["prob"] = rng.choice([0.0, 0.05, 0.5])
            return f"prob {k}"
        ops[k].params["expr"] = "rec[-1]"
        return f"expr {k}"
    if kind == "append":
        ops.append(CircuitInstruction(c.gate_data, rng.choice(ONE), rng.randrange(n)))
        ops.append(CircuitInstruction(c.gate_data, "M", rng.randrange(n)))
        return "append"
    if kind == "insert":
        k = rng.randrange(len(ops) + 1)
        ops.insert(k, CircuitInstruction(c.gate_data, rng.choice(ONE), rng.randrange(n)))
        return f"insert {k}"
    if kind == "delete":
        idx = [k for k, op in enumerate(ops) if op.name in ONE]
        if not idx:
            return "none"
        k = rng.choice(idx)
        del ops[k]
        return f"del {k}"
    raise AssertionError(kind)


KINDS = ("add_gate", "qudit_index", "gate_id", "params", "append", "insert", "delete")


def run_mutate(i, seed0):
    rng = random.Random(seed0 * 9_000_011 + i)
    q = rng.choice((2, 3, 5, 65537))
    n = rng.choice((1, 2, 3, 5, 8, 64, 65))
    memory = rng.random() < 0.4
    c = memory_circuit(rng, q, n) if memory else random_circuit(rng, q, n)
    if rng.random() < 0.3:
        c.operations  # noqa: B018
    p = Program(c)
    tag = f"mut {i} q={q} n={c.num_qudits}"
    shots = rng.choice((1, 7, 64, 65))
    tshots = 3 if c.num_qudits <= 31 else 1
    s = rng.randrange(1 << 30)

    def sample(prog, k):
        return (prog.sample_detectors(shots),
                prog.sample_measurements(shots, bit_packed=q == 2),
                prog.sample_measurements(tshots, method="tableau"),
                program_state(prog))

    call(f"{tag} before", seeded(s, lambda: sample(p, 0)))
    for step in range(rng.randint(1, 4)):
        kind = rng.choice(KINDS)
        try:
            what = mutate(rng, c, kind)
        except Exception as e:  # noqa: BLE001
            what = f"{type(e).__name__}: {str(e)[:100]}"
        a = call(f"{tag} step {step} {kind} [{what}] old", seeded(s + step, lambda: sample(p, step)))
        b = call(f"{tag} step {step} {kind} [{what}] new", seeded(s + step, lambda: sample(Program(c), step)))
        print(f"{tag} step {step} fresh={int(a == b)}", flush=True)
    # Pickles and copies of the edited objects.
    pp = pickle.loads(pickle.dumps(p))
    a = call(f"{tag} pickled-program", seeded(s + 9, lambda: sample(pp, 9)))
    b = call(f"{tag} original", seeded(s + 9, lambda: sample(p, 9)))
    print(f"{tag} pickled fresh={int(a == b)}", flush=True)
    c2 = pickle.loads(pickle.dumps(c))
    call(f"{tag} pickled-circuit", seeded(s + 10, lambda: sample(Program(c2), 10)))
    for name, cp in (("copy", copy.copy), ("deepcopy", copy.deepcopy)):
        c3 = cp(c)
        mutate(rng, c3, "add_gate")
        call(f"{tag} {name}-edited", seeded(s + 11, lambda: sample(Program(c3), 11)))
        a = call(f"{tag} {name}-old", seeded(s + 12, lambda: sample(p, 12)))
        b = call(f"{tag} {name}-fresh", seeded(s + 12, lambda: sample(Program(c), 12)))
        print(f"{tag} {name} fresh={int(a == b)}", flush=True)


# --------------------------------------------------------------------------- boundary

def boundary_circuits():
    """(tag, circuit, big): big circuits run fewer tableau shots."""
    for q in (2, 3, 5, 65537):
        yield f"empty q={q}", Circuit(1, q), False
        c = Circuit(1, q)
        c.add_gate("M", 0)
        yield f"one-M q={q}", c, False
        for n in (64, 65, 127, 128):
            c = Circuit(n, q)
            c.add_gates("H" if n % 2 else "X", list(range(0, n, 3)))
            c.add_gates("N1", list(range(n)), prob=0.01, noise_channel="d")
            c.add_gates("M", list(range(n)))
            for k in range(1, n, max(1, n // 9)):
                c.add_gate("DETECTOR", expr=f"rec[-{k}]")
            yield f"wide n={n} q={q}", c, True
        for ops in (127, 128, 129, 255, 256, 257, 4095, 4096, 4097):
            c = Circuit(2, q)
            for k in range(ops - 1):
                if k % 2 == 0:
                    c.add_gate("N1", 0, prob=0.02, noise_channel="f")
                else:
                    c.add_gate("X", 1)
            c.add_gate("M", 0)
            c.add_gate("DETECTOR", expr="rec[-1]")
            yield f"ops={ops} q={q}", c, ops > 1000
        for m in (1, 3, 7, 9, 15, 17):
            c = Circuit(3, q)
            for k in range(m):
                c.add_gate("N1", k % 3, prob=0.1, noise_channel="d")
                c.add_gate("M", k % 3)
            c.add_gate("DETECTOR", expr="rec[-1]")
            c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
            yield f"odd-M m={m} q={q}", c, False
        c = Circuit(3, q)
        for r in range(6):
            c.add_gate("RESET", 2)
            c.add_gate("N1", 0, prob=0.05, noise_channel="d")
            c.add_gate("CNOT", 0, 2)
            c.add_gate("CNOT", 1, 2)
            c.add_gate("M", 2)
            if r >= 2:
                c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]" if q != 2 else "rec[-1] + rec[-3]")
        c.add_gates("M", [0, 1])
        c.add_gate("DETECTOR", expr="rec[-3] + rec[-8]")
        c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
        yield f"rounds q={q}", c, False


def run_boundary():
    for tag, c, big in boundary_circuits():
        p = Program(c)
        for shots in (0, 1, 63, 64, 65):
            for bp in (False, True):
                call(f"{tag} det shots={shots} bp={int(bp)}", seeded(shots, lambda: p.sample_detectors(shots, bit_packed=bp)))
                call(f"{tag} meas shots={shots} bp={int(bp)}", seeded(shots + 1, lambda: p.sample_measurements(shots, bit_packed=bp)))
            ts = min(shots, 2) if big else shots
            call(f"{tag} tableau shots={ts}", seeded(shots + 2, lambda: p.sample_measurements(ts, method="tableau")))
        call(f"{tag} iter", seeded(5, lambda: list(p.iter_detectors(65, chunk_size=64))))
        call(f"{tag} state", lambda: program_state(p))
        try:
            dem = DetectorErrorModel.from_circuit(c)
        except Exception as e:  # noqa: BLE001
            print(f"{tag} dem {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        for shots in (0, 1, 63, 64, 65):
            for bp in (False, True):
                call(f"{tag} dem.sample shots={shots} bp={int(bp)}", lambda: dem.sample(shots, seed=shots, bit_packed=bp))
                call(f"{tag} dem.fast shots={shots} bp={int(bp)}", lambda: dem.sample(shots, seed=shots, bit_packed=bp, fast=True))


# --------------------------------------------------------------------------- invalid

def run_invalid():
    c = Circuit(4, 2)
    c.add_gates("N1", [0, 1, 2, 3], prob=0.1, noise_channel="d")
    c.add_gates("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4]")
    c3 = Circuit(4, 3)
    c3.add_gates("M", [0, 1])
    c3.add_gate("DETECTOR", expr="rec[-1]")
    big = Circuit(2, 65537)
    big.add_gates("M", [0, 1])
    for name, circ in (("q2", c), ("q3", c3), ("q65537", big)):
        p = Program(circ)
        # A valid call of each sampler first compiles the fallback's kernels: before their first
        # compilation they raise other errors for shot counts outside int64.
        call(f"invalid {name} warm", seeded(1, lambda: (p.sample_detectors(2), p.sample_measurements(2),
                                                         list(p.iter_detectors(2)), list(p.iter_measurements(2)),
                                                         p.sample_measurements(2, method="tableau"))))
        for shots in (-1, -(2 ** 63), 2 ** 63, 2 ** 64, 1.0, 2.5, True, False, "3", None,
                      np.int64(5), np.uint64(5), np.int8(-1), np.float64(2.0), np.array(3), np.array([3]),
                      np.uint64(2 ** 63), np.uint64(2 ** 64 - 1)):
            for api in ("det", "meas", "tableau", "iter", "iter-meas"):
                def fn(shots=shots, api=api):
                    if api == "det":
                        return p.sample_detectors(shots)
                    if api == "meas":
                        return p.sample_measurements(shots)
                    if api == "tableau":
                        return p.sample_measurements(shots, method="tableau")
                    if api == "iter":
                        return list(p.iter_detectors(shots))
                    return list(p.iter_measurements(shots))
                call(f"invalid {name} {api} shots={shots!r}", seeded(1, fn))
        for kw in ({"chunk_size": 0}, {"chunk_size": -1}, {"chunk_size": 1.5}, {"chunk_size": True},
                   {"dtype": np.float64}, {"dtype": np.bool_}, {"dtype": np.uint8}, {"dtype": "auto"},
                   {"dtype": "int128"}, {"dtype": object}, {"dtype": np.uint64}, {"bit_packed": True},
                   {"method": "bogus"}, {"method": "dem"}, {"bit_packed": 1, "method": "tableau"}):
            call(f"invalid {name} det {kw}", seeded(2, lambda: p.sample_detectors(5, **kw)))
            call(f"invalid {name} meas {kw}", seeded(3, lambda: p.sample_measurements(5, **kw)))
    dem = DetectorErrorModel.from_circuit(c)
    sampler = dem.compile_sampler(seed=3)
    long = np.zeros(2 * dem.num_detectors, dtype=bool)
    long[0] = True
    readonly = np.zeros(dem.num_detectors, dtype=bool)
    readonly[1] = True
    readonly.flags.writeable = False
    for label, mask in (("noncontig", long[::2]), ("readonly", readonly),
                        ("int", np.array([0, 1], dtype=np.int64)), ("float", np.array([0.0, 1.0])),
                        ("short", np.zeros(1, dtype=bool)), ("long", long),
                        ("2d", np.zeros((1, dem.num_detectors), dtype=bool)), ("list", [False, True]),
                        ("uint8", np.array([0, 1], dtype=np.uint8)), ("fortran", np.asfortranarray(np.zeros((2, 1), dtype=bool))[:, 0])):
        call(f"invalid cs.sample ps={label}", lambda: sampler.sample(9, postselect=mask))
        call(f"invalid cs.sparse ps={label}", lambda: sampler.sample_sparse(9, postselect=mask))
        call(f"invalid dem.sample ps={label}", lambda: dem.sample(9, seed=4, postselect=mask))
    for shots in (-1, 2 ** 63, 1.5, True, "3", np.int64(4)):
        call(f"invalid dem.sample shots={shots!r}", lambda: dem.sample(shots, seed=5))
        call(f"invalid dem.fast shots={shots!r}", lambda: dem.sample(shots, seed=5, fast=True))
        call(f"invalid cs.sample shots={shots!r}", lambda: sampler.sample(shots))
        call(f"invalid cs.fault_count shots={shots!r}", lambda: sampler.sample_with_fault_count(1, shots))
    base = np.arange(12, dtype=np.int64)
    ro = np.arange(4, dtype=np.int64)
    ro.flags.writeable = False
    targets = (("noncontig", base[::3]), ("readonly", ro), ("float", np.arange(4, dtype=np.float64)),
               ("uint64", np.arange(4, dtype=np.uint64)), ("int8", np.arange(4, dtype=np.int8)),
               ("bool", np.ones(4, dtype=bool)), ("negative", np.array([-1, 0])), ("huge", np.array([2 ** 40])),
               ("2d", np.arange(4).reshape(2, 2)), ("big-uint", np.array([2 ** 63], dtype=np.uint64)),
               ("reversed", base[::-1][:4]), ("empty", np.zeros(0, dtype=np.int64)), ("object", np.array([0, 1], dtype=object)))
    for label, t in targets:
        for gate in ("H", "M", "CNOT", "N1"):
            def fn(gate=gate, t=t):
                cc = Circuit(12, 3)
                if gate == "CNOT":
                    cc.add_gates(gate, t, t[::-1] if hasattr(t, "__getitem__") else t)
                elif gate == "N1":
                    cc.add_gates(gate, t, prob=0.1)
                else:
                    cc.add_gates(gate, t)
                ops = cc.operations
                return [(op.name, op.qudit_index, op.target_index, type(op.qudit_index).__name__) for op in ops]
            call(f"invalid add_gates {gate} targets={label}", fn)
            def fn2(gate=gate, t=t):
                cc = Circuit(12, 3)
                if gate == "CNOT":
                    cc.add_gates(gate, t, t[::-1] if hasattr(t, "__getitem__") else t)
                elif gate == "N1":
                    cc.add_gates(gate, t, prob=0.1)
                else:
                    cc.add_gates(gate, t)
                cc.add_gates("M", list(range(12)))
                return Program(cc).sample_measurements(3)
            call(f"invalid add_gates {gate} targets={label} run", seeded(6, fn2))


# --------------------------------------------------------------------------- threads

def run_threads(cases, seed0):
    for i in range(cases):
        rng = random.Random(seed0 * 5_000_101 + i)
        q = rng.choice((2, 3, 5, 65537))
        c = memory_circuit(rng, q, rng.choice((3, 5, 7))) if rng.random() < 0.6 else random_circuit(rng, q, rng.choice((3, 8, 65)))
        if rng.random() < 0.5:
            c.operations  # noqa: B018
        p = Program(c)
        errors = []
        start = threading.Barrier(4)

        def op(t, j):
            if j == 0:
                det, obs = p.sample_detectors(65, bit_packed=q == 2)
                assert det.shape[0] == obs.shape[0] == 65
            elif j == 1:
                r = p.sample_measurements(9, method="tableau")
                assert r.shape[0] == 9
            elif j == 2:
                rows = [det.shape[0] for det, _ in p.iter_detectors(130, chunk_size=64)]
                assert rows == [64, 64, 2], rows
            elif j == 3:
                program_state(p)
            elif j == 4:
                r = p.sample_measurements(64, bit_packed=q == 2)
                assert r.shape[0] == 64
            elif t == 0:
                c.add_gate("X", 0)
            else:
                pickle.loads(pickle.dumps(p)).sample_detectors(3)

        def work(t):
            start.wait()
            for k in range(12):
                try:
                    op(t, (t + k) % 6)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{type(e).__name__}: {e}")

        threads = [threading.Thread(target=work, args=(t,)) for t in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        print(f"threads {i} q={q} n={c.num_qudits} errors={len(errors)} {sorted(set(errors))[:2]}", flush=True)

        def both(prog):
            return (prog.sample_detectors(65), prog.sample_measurements(9, method="tableau"), program_state(prog))
        a = call(f"threads {i} serial shared", seeded(i, lambda: both(p)))
        b = call(f"threads {i} serial fresh", seeded(i, lambda: both(Program(c))))
        print(f"threads {i} fresh={int(a == b)}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    cases = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if mode in ("cases", "all"):
        for i in range(cases):
            run_case(i, seed0)
    if mode in ("mutate", "all"):
        for i in range(cases):
            run_mutate(i, seed0)
    if mode in ("boundary", "all"):
        run_boundary()
    if mode in ("invalid", "all"):
        run_invalid()
    if mode in ("threads", "all"):
        run_threads(max(1, cases // 5), seed0)


if __name__ == "__main__":
    main()
