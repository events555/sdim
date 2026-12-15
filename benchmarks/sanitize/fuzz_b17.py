"""Public-API fuzz of the native code changed between b12m (462192d) and b17 (81ec04d).

Usage: python -P fuzz_b17.py <mode> <cases> <seed>
  mode: dem | decode | hostile | reent | bounds | all

  dem      random circuits at q = 2, 3, 5, 7, 65537, 1000003 -> DetectorErrorModel: dem.sample
           (fast and not, bit_packed at q = 2, postselect), compile_sampler().sample/sample_sparse/
           sample_with_fault_count, to_lines(approximate=True) and Program sampling, with shot counts
           around the 64-shot words (dem_walk, dem_sampler, dem_core, frame_* and tableau_run).
  decode   shepherd decoders (pymatching, union_find) compiled for those models (decode_tables,
           decode_presolve, decode_lift, dem_edges): decode_shots on sampled syndromes, on hostile
           detection arrays (non-contiguous, read-only, wrong dtype, values >= d, negative, huge) and
           after a pickle round trip.
  hostile  __setstate__ with hostile states: CompiledMatchingDecoder with num_observables or
           num_detectors at 2**31, 2**32, 2**61+1, 2**63-1 or -1 and truncated or mis-typed edge
           arrays; Circuit and Program states with fields swapped, truncated or out of range;
           byte-mutated pickles through an Unpickler that only finds sdim, shepherd and numpy names.
  reent    Python code running inside native calls: __index__ of shots and targets, __float__ of
           probabilities, __eq__/__hash__ of str subclasses (gate names, parameter keys), each
           mutating the circuit or program it is being read for.
  bounds   size_t / int64 / int32 boundaries (2**31, 2**32, 2**61+1, 2**63, -1) for shots, chunk
           sizes, qudit indices, dimensions, fault counts and table sizes, on circuits and models
           small enough that a valid call cannot allocate much.

Each call prints one line: a digest of its result plus the global generators' state after it, or
the exception type and message. Diff the native output against SDIM_NO_NATIVE=1: they must be
identical. Under ASan/UBSan/TSan the native run must also produce no report.
"""
import copy
import faulthandler
import io
import os
import pickle
import random
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlib  # noqa: E402

from fuzz_b11 import call as _call, plain, program_state, seeded  # noqa: E402
from fuzz_native import memory_circuit, random_circuit  # noqa: E402

from sdim import Circuit, Program  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402



def call(label, fn):
    """
    fuzz_b11.call with both global generators seeded from the label first (results and RNG digests
    reproducible), under a 300 s watchdog: a call that runs longer (a valid but huge size) ends the
    run with a traceback, which shows as a truncated file in the comparison.
    """
    faulthandler.dump_traceback_later(300, exit=True)
    try:
        return _call(label, seeded(zlib.crc32(label.encode()), fn))
    finally:
        faulthandler.cancel_dump_traceback_later()


QS = (2, 2, 3, 3, 5, 7, 65537, 1000003)
SHOTS = (0, 1, 63, 64, 65, 127, 128, 129, 200)
BIG = (2 ** 31 - 1, 2 ** 31, 2 ** 32, 2 ** 32 + 1, 2 ** 61 + 1, 2 ** 63 - 1, 2 ** 63, 2 ** 64, -1, -(2 ** 63))


def model(rng, q):
    """A random circuit with a detector error model (memory circuits always have one; retry random ones)."""
    for _ in range(20):
        if rng.random() < 0.5:
            c = memory_circuit(rng, q, rng.choice((2, 3, 5, 7)))
        else:
            c = random_circuit(rng, q, rng.choice((1, 2, 3, 5, 8)))
        try:
            return c, DetectorErrorModel.from_circuit(c)
        except ValueError:
            continue
    c = memory_circuit(rng, q, 3)
    return c, DetectorErrorModel.from_circuit(c)


def decoders():
    out = []
    try:
        from shepherd.decoders.pymatching_binarized_qudit_syndromes import MatchingDecoder
        out.append(("pymatching", MatchingDecoder))
    except Exception:  # noqa: BLE001
        pass
    try:
        from shepherd.decoders.union_find import QuditUnionFindDecoder
        out.append(("union_find", QuditUnionFindDecoder))
    except Exception:  # noqa: BLE001
        pass
    return out


# --------------------------------------------------------------------------- dem

def run_dem(cases, seed0):
    for i in range(cases):
        rng = random.Random(seed0 * 7_000_003 + i)
        q = rng.choice(QS)
        c, dem = model(rng, q)
        nd = dem.num_detectors
        tag = f"dem {i} q={q} n={c.num_qudits} nd={nd}"
        shots = rng.choice(SHOTS)
        mask = np.zeros(nd, dtype=bool)
        if nd:
            mask[rng.randrange(nd)] = True
        call(f"{tag} sample {shots}", lambda: dem.sample(shots, seed=i))
        call(f"{tag} fast {shots}", lambda: dem.sample(shots, seed=i, fast=True))
        call(f"{tag} ps {shots}", lambda: dem.sample(shots, seed=i, postselect=mask))
        s = None
        try:
            s = dem.compile_sampler(seed=i)
        except Exception as e:  # noqa: BLE001
            print(f"{tag} compile_sampler {type(e).__name__}: {str(e)[:160]}", flush=True)
        if s is not None:
            call(f"{tag} cs.sample {shots}", lambda: s.sample(shots, return_fired=True))
            call(f"{tag} cs.bp {shots}", lambda: s.sample(shots, bit_packed=True))
            call(f"{tag} cs.sparse {shots}", lambda: s.sample_sparse(shots, return_fired=True))
            call(f"{tag} cs.ps {shots}", lambda: s.sample(shots, postselect=mask))
            for k in (0, 1, 2):
                call(f"{tag} cs.fc{k} {shots}", lambda: s.sample_with_fault_count(k, shots))
        call(f"{tag} to_lines", lambda: dem.to_lines(approximate=True))
        call(f"{tag} gen_lines", lambda: plain(dem.to_generator_lines(approximate=True)))
        p = Program(c)
        call(f"{tag} prog det {shots}", seeded(i, lambda: p.sample_detectors(shots, bit_packed=q == 2)))
        call(f"{tag} prog meas {shots}", seeded(i, lambda: p.sample_measurements(shots)))
        call(f"{tag} prog tab", seeded(i, lambda: p.sample_measurements(min(shots, 9), method="tableau")))
        call(f"{tag} prog iter", seeded(i, lambda: [x for x, _ in p.iter_detectors(shots, chunk_size=64)]))


# --------------------------------------------------------------------------- decode

def hostile_detections(rng, nd, q, shots):
    good = rng.randrange(q) if q < 2 ** 31 else 1
    a = np.full((shots, nd), good, dtype=np.int64)
    ro = a.copy()
    ro.flags.writeable = False
    wide = np.zeros((shots, 2 * nd), dtype=np.int64)
    return (("ok", a), ("noncontig", wide[:, ::2]), ("readonly", ro), ("int32", a.astype(np.int32)),
            ("uint8", (a % 256).astype(np.uint8)), ("float", a.astype(np.float64)), ("bool", a.astype(bool)),
            ("ge_d", np.full((shots, nd), q, dtype=np.int64)), ("neg", np.full((shots, nd), -1, dtype=np.int64)),
            ("huge", np.full((shots, nd), 2 ** 62, dtype=np.int64)), ("1d", a.reshape(-1)),
            ("short", a[:, : max(nd - 1, 0)]), ("long", np.zeros((shots, nd + 1), dtype=np.int64)),
            ("fortran", np.asfortranarray(a)), ("uint64", a.astype(np.uint64)), ("object", a.astype(object)),
            ("empty", np.zeros((0, nd), dtype=np.int64)))


def run_decode(cases, seed0):
    decs = decoders()
    for i in range(cases):
        rng = random.Random(seed0 * 9_000_011 + i)
        q = rng.choice((2, 3, 3, 5, 7, 65537))
        c, dem = model(rng, q)
        nd = dem.num_detectors
        shots = rng.choice((1, 2, 63, 64, 65, 130))
        tag = f"decode {i} q={q} nd={nd} shots={shots}"
        try:
            det, _ = dem.sample(shots, seed=i)
        except Exception as e:  # noqa: BLE001
            print(f"{tag} sample {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        for name, cls in decs:
            comp = None
            try:
                comp = cls().compile_decoder_for_dem(dem)
            except Exception as e:  # noqa: BLE001
                print(f"{tag} {name} compile {type(e).__name__}: {str(e)[:160]}", flush=True)
            if comp is None:
                continue
            call(f"{tag} {name} decode", lambda: comp.decode_shots(det))
            for label, arr in hostile_detections(rng, nd, q, shots):
                call(f"{tag} {name} decode {label}", lambda: comp.decode_shots(arr))
            if hasattr(comp, "decode_shots_with_lines"):
                call(f"{tag} {name} lines", lambda: comp.decode_shots_with_lines(det))
            try:
                back = pickle.loads(pickle.dumps(comp))
                call(f"{tag} {name} pickled decode", lambda: back.decode_shots(det))
            except Exception as e:  # noqa: BLE001
                print(f"{tag} {name} pickle {type(e).__name__}: {str(e)[:160]}", flush=True)


# --------------------------------------------------------------------------- hostile

class _Only(pickle.Unpickler):
    PREFIXES = ("sdim", "shepherd", "numpy", "copyreg", "collections", "builtins")
    SAFE_BUILTINS = {"set", "frozenset", "tuple", "list", "dict", "int", "float", "complex", "bool",
                     "str", "bytes", "bytearray", "slice", "range", "object", "type", "getattr"}

    def find_class(self, module, name):
        if not module.split(".")[0] in self.PREFIXES:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if module == "builtins" and name not in self.SAFE_BUILTINS:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if name in ("system", "popen", "exec", "eval", "load", "loadtxt", "fromfile", "tofile", "save"):
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def mutate_bytes(rng, data):
    b = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        r = rng.random()
        pos = rng.randrange(len(b))
        if r < 0.5:
            b[pos] = rng.randrange(256)
        elif r < 0.7:
            del b[pos:pos + rng.randint(1, 8)]
        elif r < 0.85:
            b[pos:pos] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        else:
            b[pos] = rng.choice((0x7F, 0x80, 0xFF, 0x00))
    return bytes(b)


def hostile_value(rng, v, sizes=True, big=True):
    """
    A hostile replacement for state value v. sizes=False leaves out 2**31 and 2**32, which a
    decoder takes as valid sizes and allocates (tens of GB in either backend). big=False leaves out
    every large integer: union_find's __setstate__ rebuilds in Python and allocates or loops over
    any size it is given, in the fallback as much as with the native module.
    """
    large = ([2 ** 31, 2 ** 32] if sizes else []) + [2 ** 61 + 1, 2 ** 63 - 1, 2 ** 63]
    choices = [-1, 0] + (large if big else []) + [None, "x", 1.5, (), [], {}, np.zeros(0, dtype=np.int64)]
    if big:
        choices.append(np.full(3, 2 ** 40, dtype=np.int64))
    if isinstance(v, np.ndarray):
        choices += [v[:-1] if v.size else v, v.astype(np.int32) if v.dtype.kind in "iu" else v,
                    v.astype(np.float64), np.ascontiguousarray(v[::-1]), v.reshape(-1)[::2]]
    if isinstance(v, list):
        choices += [v[:-1], v + v, list(reversed(v))]
    if isinstance(v, tuple):
        choices += [v[:-1], v + v]
    if isinstance(v, int) and not isinstance(v, bool):
        choices += [v + 1, v - 1, -v] + ([v * 2 ** 32] if big else [])
    return rng.choice(choices)


def safe_loads(data):
    return _Only(io.BytesIO(data)).load()


def use(obj):
    """Exercise a loaded object the way user code would."""
    if isinstance(obj, Circuit):
        p = Program(obj)
        return (p.sample_measurements(3), p.sample_detectors(3), plain(obj.operations))
    if isinstance(obj, Program):
        return (obj.sample_measurements(3), obj.sample_detectors(3), program_state(obj))
    if hasattr(obj, "decode_shots"):
        return obj.decode_shots(np.zeros((2, obj.num_detectors), dtype=np.int64))
    return plain(obj)


def run_hostile(cases, seed0):
    decs = decoders()
    for i in range(cases):
        rng = random.Random(seed0 * 11_000_027 + i)
        q = rng.choice((2, 3, 5, 65537))
        c, dem = model(rng, q)
        objs = [("circuit", c), ("program", Program(c))]
        for name, cls in decs:
            try:
                objs.append((name, cls().compile_decoder_for_dem(dem)))
            except Exception:  # noqa: BLE001
                pass
        for label, obj in objs:
            tag = f"hostile {i} q={q} {label}"
            try:
                state = obj.__getstate__()
            except Exception as e:  # noqa: BLE001
                print(f"{tag} getstate {type(e).__name__}", flush=True)
                continue
            for k in range(4):
                if isinstance(state, dict) and state:
                    st = dict(state)
                    key = rng.choice(sorted(st, key=repr))
                    if label == "pymatching" and rng.random() < 0.5:
                        key = rng.choice(("num_observables", "num_detectors", "dimension", "edge_obs",
                                          "edge_u", "edge_v", "edge_cu", "edge_cv", "edge_weight"))
                    st[key] = hostile_value(rng, st.get(key), sizes=label in ("circuit", "program"),
                                            big=label != "union_find")
                    desc = f"{key}"
                elif isinstance(state, tuple) and state:
                    lst = list(state)
                    j = rng.randrange(len(lst))
                    lst[j] = hostile_value(rng, lst[j])
                    st = tuple(lst)
                    desc = f"[{j}]"
                else:
                    st, desc = hostile_value(rng, state), "whole"

                def fn(st=st):
                    new = type(obj).__new__(type(obj))
                    new.__setstate__(copy.deepcopy(st))
                    return use(new)
                call(f"{tag} setstate{k} {desc}", fn)
            # Mutate a re-pickled copy: the native decoder's empty edge arrays are views (strides 8)
            # where the fallback's are fresh (strides 0), so the first pickle's bytes differ by backend.
            proto = rng.choice((2, 4, 5))
            data = pickle.dumps(pickle.loads(pickle.dumps(obj, protocol=proto)), protocol=proto)
            for k in range(6):
                bad = mutate_bytes(rng, data)
                call(f"{tag} bytes{k}", lambda: use(safe_loads(bad)))


# --------------------------------------------------------------------------- reent

class Sneaky:
    """An int-like whose __index__ / __int__ / __float__ mutate `victim` the first `times` calls."""

    def __init__(self, value, victim, times=1):
        self.value, self.victim, self.times = value, victim, times

    def _poke(self):
        if self.times > 0:
            self.times -= 1
            v = self.victim
            if isinstance(v, Circuit):
                v.add_gate("X", 0)
                v.add_gates("M", [0])
            elif isinstance(v, list):
                v.clear()
            elif isinstance(v, dict):
                v.clear()

    def __index__(self):
        self._poke()
        return int(self.value)

    __int__ = __index__

    def __float__(self):
        self._poke()
        return float(self.value)


class EvilStr(str):
    victim = None

    def __eq__(self, other):
        v = type(self).victim
        if isinstance(v, Circuit):
            v.add_gate("X", 0)
        elif isinstance(v, (list, dict)):
            v.clear()
        return str.__eq__(self, other)

    __hash__ = str.__hash__


def run_reent(cases, seed0):
    for i in range(cases):
        rng = random.Random(seed0 * 13_000_019 + i)
        q = rng.choice((2, 3, 5, 65537))
        c, _ = model(rng, q)
        n = c.num_qudits
        tag = f"reent {i} q={q} n={n}"
        p = Program(c)
        call(f"{tag} shots", seeded(i, lambda: p.sample_detectors(Sneaky(65, c))))
        call(f"{tag} shots meas", seeded(i, lambda: p.sample_measurements(Sneaky(64, c))))
        call(f"{tag} shots tab", seeded(i, lambda: p.sample_measurements(Sneaky(5, c), method="tableau")))
        call(f"{tag} chunk", seeded(i, lambda: [x for x, _ in p.iter_detectors(130, chunk_size=Sneaky(64, c))]))
        call(f"{tag} after", seeded(i, lambda: (p.sample_detectors(9), program_state(p))))
        call(f"{tag} fresh", seeded(i, lambda: (Program(c).sample_detectors(9), program_state(Program(c)))))
        targets = [Sneaky(rng.randrange(n), c, times=rng.randint(0, 2)) for _ in range(rng.randint(1, 4))]
        call(f"{tag} add_gates idx", lambda: (c.add_gates("H", targets), len(c.operations)))
        tl = list(range(n))
        call(f"{tag} add_gates list", lambda: (c.add_gates("M", [Sneaky(t, tl) for t in tl]), len(c.operations)))
        call(f"{tag} prob", lambda: (c.add_gate("N1", 0, prob=Sneaky(0.25, c)), len(c.operations)))
        EvilStr.victim = c
        call(f"{tag} evil name", lambda: (c.add_gate(EvilStr("H"), 0), len(c.operations)))
        call(f"{tag} evil channel", lambda: (c.add_gate("N1", 0, prob=0.1, noise_channel=EvilStr("d")), len(c.operations)))
        probs = {}
        probs[EvilStr("X*")] = 0.05
        EvilStr.victim = probs
        call(f"{tag} evil pauli", lambda: (c.add_gate("N1", 0, pauli_probs=probs), len(c.operations)))
        EvilStr.victim = c
        call(f"{tag} evil run", seeded(i, lambda: (p.sample_detectors(9), p.sample_measurements(9, method="tableau"),
                                                    program_state(p))))
        call(f"{tag} evil fresh", seeded(i, lambda: (Program(c).sample_detectors(9),
                                                     Program(c).sample_measurements(9, method="tableau"))))
        EvilStr.victim = None
        # The operations list mutated from another thread while sampling runs (GIL-released sections).
        ops = c.operations
        stop = threading.Event()

        def churn():
            k = 0
            while not stop.is_set() and k < 200:
                ops.append(copy.copy(ops[-1]))
                ops.pop()
                k += 1
        t = threading.Thread(target=churn)
        t.start()
        try:
            for _ in range(3):
                try:
                    p.sample_detectors(65)
                    p.sample_measurements(9, method="tableau")
                except Exception:  # noqa: BLE001
                    pass
        finally:
            stop.set()
            t.join()
        call(f"{tag} churned", seeded(i, lambda: (p.sample_detectors(9), program_state(p))))


# --------------------------------------------------------------------------- bounds

def run_bounds():
    empty = Circuit(1, 2)
    nomeas = Circuit(2, 3)
    nomeas.add_gate("H", 0)
    one = Circuit(2, 2)
    one.add_gates("M", [0, 1])
    one.add_gate("DETECTOR", expr="rec[-1]")
    for name, c in (("empty", empty), ("nomeas", nomeas), ("one", one)):
        p = Program(c)
        call(f"bounds {name} warm", seeded(1, lambda: (p.sample_detectors(2), p.sample_measurements(2))))
        for v in BIG:
            if 0 <= v < 2 ** 63:
                # A valid huge shot count either allocates it or loops over it (also without outputs):
                # only the output-array paths, which refuse the size before any work, on the empty circuit.
                if name == "empty" and v > 2 ** 40:
                    call(f"bounds {name} meas {v}", lambda: p.sample_measurements(v))
                    call(f"bounds {name} tab {v}", lambda: p.sample_measurements(v, method="tableau"))
                continue
            call(f"bounds {name} det {v}", seeded(1, lambda: p.sample_detectors(v)))
            call(f"bounds {name} meas {v}", seeded(1, lambda: p.sample_measurements(v)))
            call(f"bounds {name} tab {v}", seeded(1, lambda: p.sample_measurements(v, method="tableau")))
            call(f"bounds {name} chunk {v}", seeded(1, lambda: [x for x, _ in p.iter_detectors(3, chunk_size=v)]))
            call(f"bounds {name} bp {v}", seeded(1, lambda: p.sample_detectors(v, bit_packed=True)))
    for v in BIG + (0, 1, 2):
        def mk(v=v):
            c = Circuit(4, 2)
            c.add_gate("H", v)
            return plain(c.operations)
        call(f"bounds qudit {v}", mk)

        def mk2(v=v):
            c = Circuit(4, 2)
            c.add_gates("CNOT", [0, v], [1, 2])
            return plain(c.operations)
        call(f"bounds qudits {v}", mk2)

        def dim(v=v):
            c = Circuit(2, v)
            c.add_gates("M", [0, 1])
            return Program(c).sample_measurements(2)
        call(f"bounds dimension {v}", seeded(2, dim))

        def width(v=v):
            c = Circuit(v, 2)
            return (c.num_qudits, len(c.operations))
        call(f"bounds width {v}", width)

        def rec(v=v):
            c = Circuit(2, 2)
            c.add_gates("M", [0, 1])
            c.add_gate("DETECTOR", expr=f"rec[-{v}]" if v > 0 else f"rec[{v}]")
            return Program(c).sample_detectors(2)
        call(f"bounds rec {v}", seeded(3, rec))
    c = Circuit(4, 3)
    c.add_gates("N1", [0, 1, 2, 3], prob=0.1, noise_channel="d")
    c.add_gates("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] + 2 * rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4]")
    dem = DetectorErrorModel.from_circuit(c)
    s = dem.compile_sampler(seed=4)
    call("bounds warm dem", lambda: (dem.sample(3, seed=1), s.sample(3)))
    for v in BIG:
        call(f"bounds dem.sample {v}", lambda: dem.sample(v, seed=1) if v < 0 or v >= 2 ** 63 else "skip")
        call(f"bounds fc k={v}", lambda: s.sample_with_fault_count(v, 3))
        call(f"bounds fc shots={v}", lambda: s.sample_with_fault_count(1, v) if v < 0 or v >= 2 ** 63 else "skip")
        call(f"bounds to_lines max={v}", lambda: dem.to_lines(v))
        call(f"bounds seed {v}", lambda: dem.sample(3, seed=v))
        call(f"bounds cs seed {v}", lambda: dem.compile_sampler(seed=v).sample(3))
    for name, cls in decoders():
        try:
            comp = cls().compile_decoder_for_dem(dem)
        except Exception as e:  # noqa: BLE001
            print(f"bounds {name} compile {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        for v in (2 ** 61 + 1, 2 ** 63 - 1, 2 ** 64, -1, 0):  # 2**31 and 2**32 are valid sizes: big allocations
            # union_find walks num_detectors in Python (2**61 never ends in either backend).
            for field in ("num_observables", "dimension") + (("num_detectors",) if name == "pymatching" else ()):
                def fn(field=field, v=v):
                    st = comp.__getstate__()
                    st[field] = v
                    new = type(comp).__new__(type(comp))
                    new.__setstate__(st)
                    return new.decode_shots(np.zeros((2, dem.num_detectors), dtype=np.int64))
                call(f"bounds {name} {field}={v}", fn)


def main():
    mode, cases, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if mode in ("dem", "all"):
        run_dem(cases, seed)
    if mode in ("decode", "all"):
        run_decode(cases, seed)
    if mode in ("hostile", "all"):
        run_hostile(cases, seed)
    if mode in ("reent", "all"):
        run_reent(cases, seed)
    if mode in ("bounds", "all"):
        run_bounds()
    print("done", flush=True)


if __name__ == "__main__":
    main()
