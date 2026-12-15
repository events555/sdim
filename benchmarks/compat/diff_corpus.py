"""
Backward-compatibility differential corpus (WP7 audit, Part B(3) and B(4)).

Runs the same deterministic calls in several installed versions of sdim and shepherd, one Python
interpreter per version, and compares what each call returned (values, types, dtypes and shapes),
what it raised (type and message), what it printed and warned, and the state of Python's `random`
and NumPy's global generator after it (random consumption is part of the contract).

    python benchmarks/compat/diff_corpus.py run --env old=/venv-old/bin/python \
        --env new=/venv-new/bin/python --env new-pure=/venv-new/bin/python:SDIM_NO_NATIVE=1 \
        --cases 300 --jobs 12 --out OUT
    python benchmarks/compat/diff_corpus.py compare OUT old new     # (run compares every pair with the first env)
    python benchmarks/compat/diff_corpus.py show OUT ENV CASE KEY   # one stored result in full
    python benchmarks/compat/diff_corpus.py circuit CASE            # the spec of one case

Every case is a circuit spec drawn with `random.Random(case)` only (no sdim code), so every version
builds the same circuit: q in 2, 3, 5, 7, 65537, 2147483629; mirror circuits (a random Clifford
sequence, noise, its inverse and a measurement of every qudit, so the detectors are deterministic),
free circuits (gates, noise, M, M_X and RESET anywhere, detectors on any records, linear and not),
and magic circuits (mirror circuits with T and T_INV at odd prime q).  The error suite (case
"errors") runs a fixed list of invalid inputs and records the exception and the state left behind.

Each env is NAME=PYTHON[:VAR=VALUE[,VAR=VALUE...]].  Workers run with PYTHONHASHSEED=0, one
thread per library, and a timeout per call.  Differences in the keys of EXPECTED_STREAM (the
DEM sampler and sdim.magic sampler streams, documented in CHANGELOG.md) are listed separately;
everything else that differs is a finding.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import warnings
import zlib

QS = (2, 3, 5, 7, 65537, 2147483629)
ONE_Q = ("I", "X", "X_INV", "Z", "Z_INV", "H", "H_INV", "P", "P_INV")
TWO_Q = ("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")
INVERSE = {"I": "I", "X": "X_INV", "X_INV": "X", "Z": "Z_INV", "Z_INV": "Z", "H": "H_INV", "H_INV": "H",
           "P": "P_INV", "P_INV": "P", "CNOT": "CNOT_INV", "CNOT_INV": "CNOT", "CZ": "CZ_INV",
           "CZ_INV": "CZ", "SWAP": "SWAP", "T": "T_INV", "T_INV": "T"}
FRAME_SHOTS = 64
DEM_SHOTS = 512
DECODE_SHOTS = 100
CALL_TIMEOUT = 120

# Keys whose values may differ between versions by a documented change of random stream.  Their
# random consumption (the "rng" entry) must still agree, and the comparison says so separately.
EXPECTED_STREAM = (
    re.compile(r"^dem/sample(_seeded|_fired|_sparse|_auto|_postselect)?$"),
    re.compile(r"^dem/sample_unseeded$"),
    re.compile(r"^magic/sample"),
    re.compile(r"^error/dem/sample_seed_big$"),
)
# Keys whose values may differ in the last bits of merged probabilities (b1459c8, the exact merge,
# listed in benchmarks/fingerprints-changes-exact-merge.txt): compared numerically by `_close_text`.
EXPECTED_ROUNDING = (re.compile(r"^dem/(text|text_nomerge|to_lines|to_lines_approx|to_generator_lines|file_round_trip"
                                r"|fault_count_distribution|labels)$"),
                     re.compile(r"^magic/to_dem$"))

# Documented behaviour changes (key pattern -> where it is documented): listed apart, not findings.
DOCUMENTED = (
    (re.compile(r"^error/(dem_text|magic_text)/unicode_"),
     "CHANGELOG.md Unreleased/Fixed: readers require ASCII digits in numeric fields (03327bb)"),
)


# --------------------------------------------------------------------------------------------
# Circuit specs (stdlib only)


def _prob(rng):
    r = rng.random()
    if r < 0.05:
        return 0.0
    if r < 0.08:
        return 1.0
    return round(rng.uniform(0.001, 0.25), rng.choice((2, 3, 6, 17)))


def _noise(rng, q, n):
    """One noise op on random qudits: (method, gate, control, target, kwargs)."""
    a = rng.randrange(n)
    others = [b for b in range(n) if b != a]
    kind = rng.random()
    if kind < 0.35 or not others:
        r = rng.random()
        if r < 0.6:
            kwargs = {"noise_channel": rng.choice("fpd"), "prob": _prob(rng)}
            if rng.random() < 0.15:
                kwargs["channel"] = kwargs.pop("noise_channel")
            if rng.random() < 0.1:
                kwargs.pop("prob")
        elif r < 0.93:
            words = ["X", "Z", "XZ"] + (["X2", "Z2", "X2Z", "XZ2"] if q > 2 else [])
            keys = rng.sample(words, rng.randint(1, min(3, len(words))))
            kwargs = {"pauli_probs": {k: round(rng.uniform(0, 0.1), 4) for k in keys}}
        else:
            keys = rng.sample(["X*", "Z*", "X*Z*"], rng.randint(1, 3))
            kwargs = {"pauli_probs": {k: round(rng.uniform(0, 0.1), 4) for k in keys}}
        if rng.random() < 0.3:
            return ("add_gates", "N1", sorted(rng.sample(range(n), rng.randint(1, n))), None, kwargs)
        return ("add_gate", "N1", a, None, kwargs)
    b = rng.choice(others)
    r = rng.random()
    if r < 0.5:
        kwargs = {"prob": _prob(rng)}
    elif r < 0.65 and q <= 3:
        size = q ** 4
        p = rng.uniform(0, 0.2)
        weights = [rng.random() if rng.random() < 0.3 else 0.0 for _ in range(size - 1)]
        total = sum(weights) or 1.0
        dist = [1.0 - p] + [p * w / total for w in weights]
        kwargs = {"prob_dist": dist}
    elif r < 0.95:
        words = ["Z,Z", "X,I", "I,Z", "XZ,X", "X,X"]
        keys = rng.sample(words, rng.randint(1, 3))
        kwargs = {"pauli_probs": {k: round(rng.uniform(0, 0.05), 4) for k in keys}}
    else:
        words = ["Z*,Z*", "X*,I", "I,X*Z*", "X*Z*,X*Z*"]
        keys = rng.sample(words, rng.randint(1, 3))
        kwargs = {"pauli_probs": {k: round(rng.uniform(0, 0.05), 4) for k in keys}}
    if rng.random() < 0.25 and n >= 4:
        half = rng.sample(range(n), 4)
        return ("add_gates", "N2", half[:2], half[2:], kwargs)
    return ("add_gate", "N2", a, b, kwargs)


def _unitary(rng, q, n, magic):
    """One Clifford (or T) op and its inverse."""
    r = rng.random()
    if magic and r < 0.15:
        g = rng.choice(("T", "T_INV"))
        a = rng.randrange(n)
        return ("add_gate", g, a, None, {}), ("add_gate", INVERSE[g], a, None, {})
    if r < 0.5 or n == 1:
        g = rng.choice(ONE_Q)
        if rng.random() < 0.25 and n > 1:
            qs = sorted(rng.sample(range(n), rng.randint(2, n)))
            return ("add_gates", g, qs, None, {}), ("add_gates", INVERSE[g], qs, None, {})
        a = rng.randrange(n)
        return ("add_gate", g, a, None, {}), ("add_gate", INVERSE[g], a, None, {})
    if r < 0.6:
        a = rng.randrange(n)
        if q == 2:
            s = rng.choice((1, 3, -1))
            inv = s
        else:
            s = rng.randrange(1, q)
            inv = pow(s, -1, q)
            if rng.random() < 0.2:
                s += q * rng.choice((-1, 1, 2))
        key = "scalar" if rng.random() < 0.1 else "a"
        return ("add_gate", "MUL", a, None, {key: s}), ("add_gate", "MUL", a, None, {"a": inv})
    g = rng.choice(TWO_Q)
    a, b = rng.sample(range(n), 2)
    return ("add_gate", g, a, b, {}), ("add_gate", INVERSE[g], a, b, {})


def spec(case: int) -> dict:
    rng = random.Random(case)
    q = QS[case % len(QS)]
    kind = ("mirror", "free", "mirror", "free", "magic")[(case // len(QS)) % 5]
    if kind == "magic" and q == 2:
        kind = "mirror"
    n = rng.randint(1, 5)
    ops = []
    records = 0
    if kind in ("mirror", "magic"):
        rounds = rng.randint(1, 3)
        for r in range(rounds):
            forward, backward = [], []
            for _ in range(rng.randint(1, 10)):
                f, b = _unitary(rng, q, n, kind == "magic")
                forward.append(f)
                backward.append(b)
            for op in forward:
                ops.append(op)
                if rng.random() < 0.3:
                    ops.append(_noise(rng, q, n))
            if rng.random() < 0.5:
                ops.append(("add_gate", "TICK", None, None, {}))
            ops.extend(reversed(backward))
            if rng.random() < 0.7:
                ops.append(_noise(rng, q, n))
            if rng.random() < 0.5:
                ops.append(("add_gates", "M", list(range(n)), None, {}))
            else:
                ops.extend(("add_gate", "M", a, None, {}) for a in range(n))
            records += n
            for a in range(n):
                here = f"rec[{-(n - a)}]"
                if r == 0 or rng.random() < 0.3:
                    expr = here if rng.random() < 0.95 else f"{here} + {rng.randrange(1, 5)}"
                else:
                    expr = f"{here} - rec[{-(2 * n - a)}]"
                    if rng.random() < 0.2:
                        expr = f"{rng.randrange(1, 4)}*{here} - {rng.randrange(1, 4)}*rec[{-(2 * n - a)}]"
                kw = {"expr": expr}
                if rng.random() < 0.2:
                    kw["label"] = f"d{r}_{a}"
                ops.append(("add_gate", "DETECTOR", None, None, kw))
        obs = rng.randint(0, min(2, n))
        for k in range(obs):
            a = rng.randrange(n)
            ops.append(("add_gate", "LOGICAL_OBSERVABLE", None, None, {"expr": f"rec[{-(n - a)}]"}))
    else:
        for _ in range(rng.randint(3, 30)):
            r = rng.random()
            if r < 0.45:
                ops.append(_unitary(rng, q, n, False)[0])
            elif r < 0.65:
                ops.append(_noise(rng, q, n))
            elif r < 0.85:
                g = rng.choice(("M", "M", "M_X", "RESET"))
                if rng.random() < 0.3 and n > 1:
                    qs = sorted(rng.sample(range(n), rng.randint(2, n)))
                    ops.append(("add_gates", g, qs, None, {}))
                    records += len(qs)
                else:
                    ops.append(("add_gate", g, rng.randrange(n), None, {}))
                    records += 1
            elif records:
                k = rng.randint(1, records)
                choice = rng.random()
                if choice < 0.5:
                    expr = f"rec[-{k}]"
                elif choice < 0.7 and records > 1:
                    expr = f"rec[-{k}] + {rng.randrange(1, q if q < 10 else 10)}*rec[-{rng.randint(1, records)}]"
                elif choice < 0.8:
                    expr = f"rec[{rng.randrange(records)}]"
                elif choice < 0.9 and records > 1:
                    expr = f"(rec[-{k}] == 0) * rec[-{rng.randint(1, records)}]"
                else:
                    expr = f"rec[-{k}] ** 2 + 1"
                gate = "DETECTOR" if rng.random() < 0.8 else "LOGICAL_OBSERVABLE"
                ops.append(("add_gate", gate, None, None, {"expr": expr}))
            else:
                ops.append(("add_gate", "TICK", None, None, {}))
    return {"case": case, "q": q, "n": n, "kind": kind, "ops": ops}


def build(s):
    from sdim import Circuit
    c = Circuit(s["n"], s["q"])
    for method, gate, control, target, kwargs in s["ops"]:
        if method == "add_gates" and not hasattr(c, "add_gates"):
            # origin/main has no add_gates: the same gates one by one (informative runs only).
            for i, a in enumerate(control):
                c.add_gate(gate, a, None if target is None else target[i], **kwargs)
            continue
        getattr(c, method)(gate, control, target, **kwargs)
    return c


# --------------------------------------------------------------------------------------------
# Canonical values


_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:24]


def canon(x, depth=0):
    import numpy as np
    if depth > 12:
        return ["deep", type(x).__name__]
    if x is None or type(x) in (bool, str):
        return [type(x).__name__, x]
    if type(x) is int:
        return ["int", str(x)]
    if type(x) is float:
        return ["float", x.hex()]
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return ["ndarray", "O", list(x.shape), canon(x.tolist(), depth + 1)]
        if x.dtype.kind == "f" and x.size <= 256:
            # Small float arrays (probabilities, fault-count laws) in full, so that a comparison
            # can tell a last-bit rounding change from a real one.
            return ["ndarray", x.dtype.str, list(x.shape), [float(v).hex() for v in x.ravel()]]
        if x.dtype.kind == "f":
            # Larger ones: the exact digest, and that of the values rounded to float32, which
            # last-bit changes of float64 values leave alone (but for a 2^-29 chance per value).
            f32 = _sha(np.ascontiguousarray(x, dtype=np.float32).tobytes())
            return ["ndarray", x.dtype.str, list(x.shape), _sha(np.ascontiguousarray(x).tobytes()), "f32 " + f32]
        return ["ndarray", x.dtype.str, list(x.shape), _sha(np.ascontiguousarray(x).tobytes())]
    if isinstance(x, np.generic):
        return [type(x).__name__, repr(x.item())]
    if isinstance(x, (list, tuple)):
        return [type(x).__name__, [canon(y, depth + 1) for y in x]]
    if isinstance(x, dict):
        return [type(x).__name__, [[canon(k, depth + 1), canon(v, depth + 1)] for k, v in x.items()]]
    if isinstance(x, (set, frozenset)):
        return [type(x).__name__, sorted(json.dumps(canon(y, depth + 1)) for y in x)]
    name = type(x).__module__ + "." + type(x).__qualname__
    if type(x).__name__ == "MeasurementResult":
        return ["MeasurementResult", canon(x.qudit_index), canon(x.deterministic), canon(x.measurement_value),
                canon(x.stabilizer_tableau, depth + 1)]
    if hasattr(x, "x_block") and hasattr(x, "phase_vector"):
        parts = [canon(getattr(x, f, None), depth + 1) for f in
                 ("num_qudits", "dimension", "phase_vector", "z_block", "x_block",
                  "destab_phase_vector", "destab_z_block", "destab_x_block")]
        return ["tableau", type(x).__name__, parts]
    if dataclasses.is_dataclass(x):
        return [name, [[f.name, canon(getattr(x, f.name), depth + 1)] for f in dataclasses.fields(x)]]
    if hasattr(x, "__dict__"):
        return [name, canon({k: v for k, v in vars(x).items() if not k.startswith("_")}, depth + 1)]
    if hasattr(x, "_asdict"):
        return [name, canon(x._asdict(), depth + 1)]
    return [name, _ADDRESS.sub("", repr(x))[:500]]


def rng_digest():
    import numpy as np
    s = random.getstate()
    ns = np.random.get_state()
    return _sha(repr(s).encode()) + ":" + _sha(ns[1].tobytes() + repr(ns[2:]).encode())


def seed_all(seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout(f"call took more than {CALL_TIMEOUT} s")


def run_call(out, key, fn, seed, timings):
    seed_all(seed)
    buf = io.StringIO()
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        signal.alarm(CALL_TIMEOUT)
        try:
            with contextlib.redirect_stdout(buf):
                value = fn()
            result = ["ok", canon(value)]
        except _Timeout as e:
            result = ["timeout", str(e)]
        except Exception as e:  # noqa: BLE001  (what is raised is part of the behaviour compared)
            msg = _ADDRESS.sub("", str(e))
            msg = re.sub(r"/tmp/[^\s'\"]*", "<tmp>", msg)
            result = ["raise", type(e).__module__ + "." + type(e).__qualname__, msg]
        finally:
            signal.alarm(0)
    timings[key] = round(time.perf_counter() - t0, 4)
    printed = buf.getvalue()
    out[key] = {"r": result, "rng": rng_digest(),
                "stdout": printed if len(printed) < 400 else f"<{len(printed)} chars {_sha(printed.encode())}>",
                "warnings": sorted({re.sub(r"/tmp/[^\s'\"]*", "<tmp>", f"{w.category.__name__}: "
                                           f"{_ADDRESS.sub('', str(w.message))}")[:300] for w in caught})}
    return result


# --------------------------------------------------------------------------------------------
# The calls


def _values(results, circuit=None):
    """
    Values of a simulate(shots=1) result list, as an int64 row.  `simulate` lists the results
    grouped by qudit (circuit order within a qudit); with `circuit` the row is put in record
    order (one column per M, M_X and RESET in circuit order), the order of the array samplers.
    """
    import numpy as np
    values = [int(r.measurement_value) for r in results]
    if circuit is None:
        return np.array(values, dtype=np.int64)
    queues = {}
    for r in results:
        queues.setdefault(int(r.qudit_index), []).append(int(r.measurement_value))
    row = []
    for op in circuit.operations:
        if op.gate_name in ("M", "M_X", "RESET"):
            row.append(queues[int(op.qudit_index)].pop(0))
    assert len(row) == len(values) and not any(queues.values())
    return np.array(row, dtype=np.int64)


def circuit_calls(s, out, timings):
    import numpy as np
    from sdim import Program
    from sdim.tableau.tableau_prime import ExtendedTableau
    c = None

    # The seed of a call depends on the case and the key only, so the same key gets the same seed
    # in every version whatever other keys ran before it; `like` borrows another key's seed.
    def call(key, fn, like=None):
        return run_call(out, key, fn, s["case"] * 1000003 + zlib.crc32((like or key).encode()), timings)

    def make():
        nonlocal c
        c = build(s)
        return str(c)

    if call("circuit/text", make)[0] != "ok":
        return
    call("circuit/operations", lambda: [(op.gate_name, op.qudit_index, op.target_index, op.params) for op in c.operations])
    with tempfile.TemporaryDirectory() as tmp:
        def io_round_trip():
            from sdim import read_circuit, write_circuit
            write_circuit(c, "c.chp", comment="audit", directory=tmp)
            with open(os.path.join(tmp, "c.chp")) as f:
                text = f.read()
            back = read_circuit(os.path.join(tmp, "c.chp"))
            return text, str(back), back == c
        call("circuit/io", io_round_trip)
    call("circuit/eq_copy", lambda: (c == build(s), str(c * 2), str(c + c)))

    def simulate(**kw):
        p = Program(c)
        r = p.simulate(**kw)
        return r, p.measurement_results, p.stabilizer_tableau

    call("simulate/1", lambda: simulate())
    call("simulate/1_force", lambda: simulate(force_tableau=True))
    call("simulate/1_record", lambda: simulate(record_tableau=True))
    call("simulate/1_verbose", lambda: simulate(verbose=True, show_gate=True, show_measurement=True))
    call("simulate/4", lambda: simulate(shots=4))
    call("simulate/4_raw", lambda: simulate(shots=4, raw_detector_output=True, show_measurement=True))
    call("simulate/3_force", lambda: simulate(shots=3, force_tableau=True))
    call("simulate/2_record", lambda: simulate(shots=2, record_tableau=True))
    call("sample_measurements/int64", lambda: Program(c).sample_measurements(FRAME_SHOTS))
    call("sample_measurements/auto_chunk", lambda: Program(c).sample_measurements(FRAME_SHOTS, dtype="auto", chunk_size=5))
    call("sample_measurements/int8", lambda: Program(c).sample_measurements(FRAME_SHOTS, dtype=np.int8))
    call("sample_detectors/int64", lambda: Program(c).sample_detectors(FRAME_SHOTS))
    call("sample_detectors/auto_chunk", lambda: Program(c).sample_detectors(FRAME_SHOTS, dtype="auto", chunk_size=7))
    call("sample_detectors/1", lambda: Program(c).sample_detectors(1))
    call("iter_measurements", lambda: list(Program(c).iter_measurements(40, chunk_size=16)))
    call("iter_detectors", lambda: list(Program(c).iter_detectors(40, chunk_size=16)))

    # New in the integration branch (an old version raises TypeError: unexpected keyword).
    call("new/sample_detectors_dem", lambda: Program(c).sample_detectors(FRAME_SHOTS, method="dem"))
    call("new/iter_detectors_dem", lambda: list(Program(c).iter_detectors(40, chunk_size=16, method="dem")))
    if s["q"] == 2:
        def packed(fn_name, **kw):
            p = Program(c)
            got = getattr(p, fn_name)(FRAME_SHOTS, bit_packed=True, **kw)
            return got

        def unpacked_equal(fn_name, **kw):
            # bit_packed rows unpack (little bit order, as documented) to the int8 rows of the
            # same seed: True when they agree.
            seed_all(s["case"] * 7 + 1)
            a = getattr(Program(c), fn_name)(FRAME_SHOTS, bit_packed=True, **kw)
            seed_all(s["case"] * 7 + 1)
            b = getattr(Program(c), fn_name)(FRAME_SHOTS, dtype=np.int8, **kw)
            a, b = (a, b) if isinstance(a, tuple) else ((a,), (b,))
            same = []
            for x, y in zip(a, b):
                bits = np.unpackbits(np.asarray(x, dtype=np.uint8), axis=1, bitorder="little")[:, :y.shape[1]]
                same.append(bool(np.array_equal(bits, y)))
            return same

        call("new/sample_measurements_packed", lambda: packed("sample_measurements"))
        call("new/sample_detectors_packed", lambda: packed("sample_detectors"))
        call("new/claim_packed_measurements", lambda: unpacked_equal("sample_measurements"))
        call("new/claim_packed_detectors", lambda: unpacked_equal("sample_detectors"))

    # One Program through a sequence of calls, with draws of the caller's between them.
    def stateful():
        p = Program(c)
        a = p.sample_measurements(10)
        u = random.random(), float(np.random.random())
        b = p.sample_measurements(10)
        res = p.measurement_results
        tab = p.stabilizer_tableau
        d = p.sample_detectors(10)
        r1 = p.simulate()
        e = p.sample_measurements(5)
        return a, u, b, res, tab, d, r1, e, p.measurement_results, p.stabilizer_tableau

    call("program/stateful", stateful)

    def stateful_iter():
        p = Program(c)
        it = p.iter_measurements(30, chunk_size=10)
        first = next(it)
        u = random.random()
        rest = list(it)
        return first, u, rest, p.measurement_results

    call("program/stateful_iter", stateful_iter)

    def appended():
        p = Program(c)
        p.simulate()
        p.append_circuit(build(s))
        return p.simulate(shots=3), p.sample_measurements(6), p.measurement_results

    call("program/append", appended)

    def from_tableau():
        t = ExtendedTableau(c.num_qudits, c.dimension)
        t.hadamard(0)
        p = Program(c, tableau=t)
        return p.simulate(shots=3), p.measurement_results, p.stabilizer_tableau, t

    call("program/tableau_start", from_tableau)
    call("program/tableau_start_sample", lambda: Program(c, tableau=_hadamard_tableau(c)).sample_measurements(5))

    # sample_measurements(method="tableau") is documented as `shots` successive simulate(shots=1)
    # calls: the old version runs the calls, the new one the method (and the calls, separately).
    def successive(k=6):
        p = Program(c)
        rows = [_values(p.simulate(), c) for _ in range(k)]
        return np.array(rows, dtype=np.int64).reshape(k, -1), p.measurement_results, p.stabilizer_tableau

    call("tableau_rows/successive", successive)

    def method_tableau(k=6):
        p = Program(c)
        try:
            rows = p.sample_measurements(k, method="tableau")
        except TypeError as e:
            if "method" in str(e):
                return "no method="
            raise
        return np.asarray(rows, dtype=np.int64), p.measurement_results, p.stabilizer_tableau

    call("tableau_rows/method", method_tableau, like="tableau_rows/successive")

    if s["kind"] == "magic":
        magic_calls(c, call)
        return
    dem_calls(s, c, call)


def _hadamard_tableau(c):
    from sdim.tableau.tableau_prime import ExtendedTableau
    t = ExtendedTableau(c.num_qudits, c.dimension)
    t.hadamard(0)
    return t


def _line_model(model):
    import numpy as np
    mechs = model.mechanisms
    probs = np.fromiter((m.probability for m in mechs), dtype=np.float64, count=len(mechs))
    gens = [[sorted((int(t), int(v)) for t, v in g.items()) for g in m.generators] for m in mechs]
    return probs, _sha(repr(gens).encode()), _sha(repr([m.source for m in mechs]).encode()), bool(model.approximate)


def dem_calls(s, c, call):
    import numpy as np
    from sdim.dem import DetectorErrorModel
    holder = {}

    def make(merge=True):
        dem = DetectorErrorModel.from_circuit(c, merge=merge)
        if merge:
            holder["dem"] = dem
        return str(dem), dem.num_detectors, dem.num_observables, dem.dimension, dem.approximate

    if call("dem/text", make)[0] != "ok":
        call("dem/text_nomerge", lambda: make(False))
        return
    call("dem/text_nomerge", lambda: make(False))
    dem = holder["dem"]
    call("dem/labels", lambda: (dem.detector_labels, dem.observable_labels))
    with tempfile.TemporaryDirectory() as tmp:
        def round_trip():
            path = os.path.join(tmp, "m.dem")
            dem.write_to_file(path, comment="audit")
            with open(path) as f:
                text = f.read()
            back = DetectorErrorModel.read_from_file(path)
            return text, str(back)
        call("dem/file_round_trip", round_trip)
    if s["q"] <= 7:
        call("dem/to_lines", lambda: _line_model(dem.to_lines()))
    call("dem/to_lines_approx", lambda: _line_model(dem.to_lines(approximate=True)))
    call("dem/to_generator_lines", lambda: _line_model(dem.to_generator_lines(approximate=True)))
    call("dem/fault_count_distribution", lambda: dem.fault_count_distribution(3))
    call("dem/sample_seeded", lambda: dem.sample(DEM_SHOTS, seed=12345))
    call("dem/sample_unseeded", lambda: dem.sample(DEM_SHOTS))
    call("dem/sample_auto", lambda: dem.compile_sampler(seed=7, dtype="auto").sample(DEM_SHOTS))
    call("dem/sample_fired", lambda: dem.compile_sampler(seed=8).sample(DEM_SHOTS, return_fired=True))
    call("dem/sample_sparse", lambda: dem.compile_sampler(seed=9).sample_sparse(DEM_SHOTS))
    call("dem/sampler_unseeded_rng", lambda: dem.compile_sampler().num_detectors)
    call("dem/sample_postselect", lambda: dem.compile_sampler(seed=10).sample(DEM_SHOTS, postselect=[0] if dem.num_detectors else None))
    fc = {}

    def fault_count():
        sampler = dem.compile_sampler(seed=11)
        dets, obs, fired = sampler.sample_with_fault_count(1, DECODE_SHOTS, return_fired=True)
        fc.update(dets=dets, obs=obs, fired=fired, sampler=sampler)
        return dets, obs, fired

    call("dem/sample_with_fault_count", fault_count)
    if fc:
        call("dem/apply_fired", lambda: dem.apply_fired(fc["fired"]))
        call("dem/sampler_apply_fired", lambda: fc["sampler"].apply_fired(fc["fired"]))
    if s["q"] <= 7 and len(s["ops"]) <= 40:
        def legacy():
            from sdim import dem_legacy
            return str(dem_legacy.DetectorErrorModel.from_circuit(c))
        call("dem_legacy/text", legacy)
    decoder_calls(s, c, dem, fc, call)


def decoder_calls(s, c, dem, fc, call):
    import numpy as np
    from sdim import Program
    from shepherd.decoder import Decoder
    from shepherd.task import Task
    seed_all(s["case"] + 77)
    frame_dets = Program(c).sample_detectors(DECODE_SHOTS)[0]
    for name in Decoder.available():
        def predictions(name=name):
            compiled = Decoder.create(name).compile_decoder_for_dem(dem)
            if getattr(compiled, "needs_fired", False):
                if not fc:
                    return "no fault-count shots"
                return np.asarray(compiled.decode_shots_fired(fc["dets"], fc["fired"], fc["sampler"]))
            return np.asarray(compiled.decode_shots(frame_dets)), np.asarray(compiled.decode_shots(fc["dets"])) if fc else None

        call(f"decoder/{name}", predictions)
        call(f"task_id/{name}", lambda name=name: Task(c, name, json_metadata={"q": c.dimension},
                                                       detector_error_model=dem).strong_id())


def magic_calls(c, call):
    def magic():
        import sdim.magic
        return sdim.magic
    call("magic/to_dem", lambda: str(magic().to_dem(c)))
    call("magic/analyze", lambda: _ADDRESS.sub("", repr(magic().analyze(c)))[:2000])
    call("magic/sample", lambda: magic().compile_sampler(c, seed=5).sample(DEM_SHOTS))
    call("magic/sample_unseeded", lambda: magic().compile_sampler(c).sample(DEM_SHOTS))


# --------------------------------------------------------------------------------------------
# Invalid inputs (Part B(4)): the exception and the state left behind


def error_calls(out, timings):
    import numpy as np
    from sdim import Circuit, Program
    from sdim.dem import DetectorErrorModel
    from sdim.tableau.tableau_prime import ExtendedTableau
    def call(key, fn):
        run_call(out, key, fn, 10 ** 9 + zlib.crc32(key.encode()), timings)

    def ctor(*a, **k):
        return lambda: str(Circuit(*a, **k))

    for i, args in enumerate([(0,), (-1,), (2, 1), (2, 0), (2, 2 ** 31), (2.0,), (True,), (2, 3.0), (2, True),
                              ("2",), (2, "3"), (np.int64(2), np.int32(3)), (2, 2 ** 31 - 1)]):
        call(f"error/Circuit{i}{args!r}", ctor(*args))

    bad_gates = [
        ("FOO", 0, None, {}), ("h", 0, None, {}), ("CNOT", 0, None, {}), ("CNOT", 0, 0, {}), ("CNOT", None, 1, {}),
        ("H", None, None, {}), ("H", 0, 1, {}), ("H", [0, None], None, {}), ("H", 1.5, None, {}), ("H", "0", None, {}),
        ("H", True, None, {}), ("H", 7, None, {}), ("H", -1, None, {}), ("H", [], None, {}), ("H", [0, 0], None, {}),
        ("CNOT", [0, 1], [1], {}), ("CNOT", [0, 1], [1, 0], {}), ("CNOT", [0, 1], [2, 2], {}),
        ("MUL", 0, None, {}), ("MUL", 0, None, {"a": 3}), ("MUL", 0, None, {"a": 0}), ("MUL", 0, None, {"a": 1.0}),
        ("MUL", 0, None, {"a": 2, "scalar": 2}), ("N1", 0, None, {"prob": 1.5}), ("N1", 0, None, {"prob": -0.1}),
        ("N1", 0, None, {"prob": float("nan")}), ("N1", 0, None, {"noise_channel": "q"}), ("N1", 0, None, {"foo": 1}),
        ("N1", 0, None, {"pauli_probs": {"Y": 0.1}}), ("N1", 0, None, {"pauli_probs": {"X": 0.7, "Z": 0.6}}),
        ("N1", 0, None, {"pauli_probs": {"X": 0.1}, "prob": 0.1}), ("N1", 0, None, {"pauli_probs": {"X*": 0.1, "Z": 0.1}}),
        ("N1", 0, None, {"pauli_probs": {"X": 0.1, (1, 0): 0.1}}), ("N1", 0, 1, {}), ("N2", 0, 1, {"prob_dist": [1.0, 0.0]}),
        ("N2", 0, None, {"prob": 0.1}), ("N2", 0, 1, {"pauli_probs": {"Z": 0.1}}), ("T", 0, None, {}),
        ("DETECTOR", 0, None, {"expr": "rec[-1]"}), ("DETECTOR", None, None, {"expr": "rec[-1"}),
        ("DETECTOR", None, None, {"expr": "import os"}), ("DETECTOR", None, None, {}), ("TICK", 0, None, {}),
        ("M", 0, 1, {}), ("RESET", None, None, {}),
    ]
    for d in (2, 3, 4):
        for i, (gate, control, target, kwargs) in enumerate(bad_gates):
            for method in ("add_gate", "add_gates"):
                def fn(gate=gate, control=control, target=target, kwargs=kwargs, method=method, d=d):
                    c = Circuit(3, d)
                    c.add_gate("X", 0)
                    try:
                        getattr(c, method)(gate, control, target, **kwargs)
                    except Exception as e:
                        return ["raised", type(e).__name__, _ADDRESS.sub("", str(e)), str(c), len(c.operations)]
                    return ["accepted", str(c), len(c.operations)]
                call(f"error/{method}/d{d}/{i}:{gate}", fn)

    def program_error(make_circuit, action):
        def fn():
            c = make_circuit()
            p = Program(c)
            try:
                value = action(p)
            except Exception as e:
                state = (p.measurement_results, p.stabilizer_tableau, str(c))
                return ["raised", type(e).__name__, _ADDRESS.sub("", str(e)), canon(state)]
            return ["returned", canon(value), canon((p.measurement_results, p.stabilizer_tableau))]
        return fn

    def small(d=3, detector="rec[-1]", t=False):
        def make():
            c = Circuit(2, d)
            c.add_gate("H", 0)
            c.add_gate("N1", 1, prob=0.2)
            if t:
                c.add_gate("T", 0)
            c.add_gate("M", 0)
            c.add_gate("M", 1)
            c.add_gate("DETECTOR", expr=detector)
            return c
        return make

    actions = {
        "simulate0": lambda p: p.simulate(shots=0), "simulate-1": lambda p: p.simulate(shots=-1),
        "simulate1.5": lambda p: p.simulate(shots=1.5), "simulate_str": lambda p: p.simulate(shots="3"),
        "sm0": lambda p: p.sample_measurements(0), "sm-1": lambda p: p.sample_measurements(-1),
        "sm1.5": lambda p: p.sample_measurements(1.5), "sm_chunk0": lambda p: p.sample_measurements(5, chunk_size=0),
        "sm_float": lambda p: p.sample_measurements(5, dtype=np.float32), "sm_str": lambda p: p.sample_measurements(5, dtype="int3"),
        "sm_uint8": lambda p: p.sample_measurements(5, dtype=np.uint8), "sm_bool": lambda p: p.sample_measurements(5, dtype=bool),
        "sd0": lambda p: p.sample_detectors(0), "sd_chunk-1": lambda p: p.sample_detectors(5, chunk_size=-1),
        "sd_float": lambda p: p.sample_detectors(5, dtype=np.float64), "id_bad": lambda p: list(p.iter_detectors(-2)),
        "im_bad": lambda p: list(p.iter_measurements(5, chunk_size=0)),
        "sm_np_int": lambda p: p.sample_measurements(np.int64(3)), "sd_bool": lambda p: p.sample_detectors(True),
    }
    for cname, make in {"plain": small(), "badrec": small(detector="rec[-3]"), "badexpr": small(detector="rec[-1] +"),
                        "magic": small(t=True), "absrec": small(detector="rec[5]"), "d2": small(d=2),
                        "nonlinear": small(detector="rec[-1] / 0")}.items():
        for aname, action in actions.items():
            call(f"error/program/{cname}/{aname}", program_error(make, action))
        call(f"error/program/{cname}/dem", lambda make=make: str(DetectorErrorModel.from_circuit(make())))
    # Program on a circuit changed after it was built.
    def changed():
        c = small()()
        p = Program(c)
        p.simulate()
        c.add_gate("DETECTOR", expr="rec[-9]")
        try:
            p.sample_measurements(3)
        except Exception as e:
            return ["raised", type(e).__name__, str(e), canon((p.measurement_results, p.stabilizer_tableau))]
        return ["ok"]
    call("error/program/changed_after", changed)

    # DEM text readers: a valid text and mutations of it.
    dem_text = ("DIMENSION 3\nDETECTORS 2\nOBSERVABLES 1\n"
                "ERROR(0.11250000000000002) D0=1 # N1[d]@0:q0\nERROR(0.050625) D0=1 | D1=2 L0=1 # N2@1:q0,q1\n")
    magic_text = ("DIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\nAXES 2\nGAUGE 0\nAXIS A0 T 0 |\n"
                  "AXIS A1 T_INV 0 parent=A0 |\nERROR(0.11250000000000002) D0=1 A1=1 # N1[d]@1:q0\n")
    mutations = {
        "ok": [], "unicode_det": [("D0=1 #", "D\uff10=1 #")], "unicode_val": [("D0=1 #", "D0=\uff11 #")],
        "unicode_obs": [("L0=1", "L\u2070=1")], "unicode_prob": [("ERROR(0.1125", "ERROR(0.\u0661125")],
        "unicode_exp": [("ERROR(0.050625)", "ERROR(5.0625e-\uff12)")], "unicode_dim": [("DIMENSION 3", "DIMENSION \u0663")],
        "unicode_count": [("DETECTORS 2", "DETECTORS \u0662"), ("DETECTORS 1", "DETECTORS \u0661")],
        "unicode_axis": [("A1=1", "A\u0661=1")], "prob_gt1": [("ERROR(0.050625)", "ERROR(1.5)")],
        "prob_neg": [("ERROR(0.050625)", "ERROR(-0.1)")], "prob_nan": [("ERROR(0.050625)", "ERROR(nan)")],
        "prob_inf": [("ERROR(0.050625)", "ERROR(inf)")], "prob_hex": [("ERROR(0.050625)", "ERROR(0x1p-4)")],
        "prob_underscore": [("ERROR(0.050625)", "ERROR(0.050_625)")], "prob_space": [("ERROR(0.050625)", "ERROR( 0.050625 )")],
        "det_range": [("D1=2", "D5=2"), ("D0=1 A1", "D5=1 A1")], "coef_range": [("D1=2", "D1=3"), ("D0=1 A1", "D0=3 A1")],
        "coef_zero": [("D1=2", "D1=0")], "coef_neg": [("D1=2", "D1=-1")], "dup_target": [("D1=2", "D1=2 D1=1")],
        "no_value": [("D1=2", "D1")], "plus": [("D1=2", "D+1=2")], "underscore": [("D1=2", "D1_0=2")],
        "composite": [("DIMENSION 3", "DIMENSION 4")], "garbage": [("OBSERVABLES", "FOO 1\nOBSERVABLES")],
        "no_header": [("DIMENSION 3\n", "")], "crlf": [("\n", "\r\n")], "tabs": [(" D0=1 #", "\tD0=1\t#")],
        "empty_alt": [(" | D1=2", " | ")], "trailing_bar": [("L0=1 #", "L0=1 | #")],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name, edits in mutations.items():
            for reader_name, base in (("dem_text", dem_text), ("magic_text", magic_text)):
                text = base
                for old, new in edits:
                    text = text.replace(old, new)
                if text == base and name != "ok":
                    continue

                def read(text=text, name=name, reader_name=reader_name):
                    path = os.path.join(tmp, f"{reader_name}-{name}.dem")
                    with open(path, "w", encoding="utf-8", newline="") as f:
                        f.write(text)
                    if reader_name == "dem_text":
                        dem = DetectorErrorModel.read_from_file(path)
                        return str(dem), dem.num_detectors, dem.num_observables
                    from sdim import magic
                    reader = getattr(magic.MagicDetectorErrorModel, "read_from_file", None) or \
                        getattr(magic.MagicDetectorErrorModel, "from_text", None)
                    if reader is None:
                        return "no reader"
                    return str(reader(path))
                call(f"error/{reader_name}/{name}", read)

    dem = DetectorErrorModel.from_circuit(small()())
    for name, fn in {
        "sample-1": lambda: dem.sample(-1, seed=1), "sample1.5": lambda: dem.sample(1.5, seed=1),
        "sample_seed-1": lambda: dem.sample(3, seed=-1), "sample_seed_str": lambda: dem.sample(3, seed="x"),
        "sample_seed_float": lambda: dem.sample(3, seed=1.0), "sample_seed_big": lambda: dem.sample(3, seed=2 ** 70),
        "sample_dtype": lambda: dem.sample(3, seed=1, dtype=np.float32), "sample_post": lambda: dem.sample(3, seed=1, postselect=[9]),
        "compile_seed_neg": lambda: dem.compile_sampler(seed=-5), "apply_bad": lambda: dem.apply_fired([[99]]),
        "apply_bad2": lambda: dem.apply_fired("x"), "fcd_bad": lambda: dem.fault_count_distribution(-1),
        "swfc_bad": lambda: dem.compile_sampler(seed=1).sample_with_fault_count(-1, 3),
        "to_lines_small": lambda: dem.to_lines(max_lines_per_mechanism=0),
        "sample_0": lambda: dem.sample(0, seed=1), "bitpacked_q3": lambda: dem.sample(3, seed=1, bit_packed=True),
    }.items():
        call(f"error/dem/{name}", fn)

    for name, fn in {
        "tab0": lambda: ExtendedTableau(0, 3), "tab_d1": lambda: ExtendedTableau(2, 1), "tab_h9": lambda: ExtendedTableau(2, 3).hadamard(9),
        "tab_cnot_same": lambda: ExtendedTableau(2, 3).cnot(0, 0), "tab_mul0": lambda: ExtendedTableau(2, 3).multiply(0, 0),
        "tab_measure9": lambda: ExtendedTableau(2, 3).measure(9),
        "read_missing": lambda: __import__("sdim").read_circuit("/nonexistent/x.chp"),
        "rand_circ": lambda: str(__import__("sdim").generate_random_clifford_circuit(3, 20, 3, measurement_rounds=1, seed=4)),
        "rand_circ_unseeded": lambda: str(__import__("sdim").generate_random_clifford_circuit(2, 10, 5)),
        "rand_circ_bad": lambda: __import__("sdim").generate_random_clifford_circuit(0, 10, 5),
    }.items():
        call(f"error/misc/{name}", fn)


# --------------------------------------------------------------------------------------------
# Worker, driver, comparison


def worker(args):
    os.environ.setdefault("PYTHONHASHSEED", "0")
    import numpy as np  # noqa: F401
    import sdim
    meta = {"sdim": sdim.__file__, "python": sys.version.split()[0],
            "native": None, "env": {k: v for k, v in os.environ.items() if k.startswith("SDIM_")}}
    try:
        from sdim._backend import _native
        meta["native"] = _native() is not None
    except Exception as e:  # noqa: BLE001
        meta["native"] = f"n/a: {type(e).__name__}"
    with open(args.out, "a") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for case in args.cases:
            out, timings = {}, {}
            t0 = time.perf_counter()
            s = None if case == "errors" else spec(int(case))
            try:
                if s is None:
                    error_calls(out, timings)
                else:
                    circuit_calls(s, out, timings)
            except Exception as e:  # noqa: BLE001  (an old version without some module)
                out["case_error"] = {"r": ["raise", f"{type(e).__module__}.{type(e).__qualname__}", str(e)[:500]],
                                     "rng": "", "stdout": "", "warnings": []}
            f.write(json.dumps({"case": case, "kind": s and s["kind"], "q": s and s["q"], "results": out,
                                "timings": timings, "seconds": round(time.perf_counter() - t0, 3)}) + "\n")
            f.flush()


def _parse_env(text):
    name, rest = text.split("=", 1)
    python, _, extra = rest.partition(":")
    env = dict(kv.split("=", 1) for kv in extra.split(",") if kv)
    return name, python, env


def run(args):
    envs = [_parse_env(e) for e in args.env]
    os.makedirs(args.out, exist_ok=True)
    cases = ["errors"] + [str(i) for i in range(args.first, args.first + args.cases)]
    per_env = max(1, args.jobs // len(envs))
    procs = []
    for name, python, extra in envs:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        for w in range(per_env):
            mine = cases[w::per_env]
            path = os.path.join(args.out, name, f"part{w}.jsonl")
            if os.path.exists(path):
                os.remove(path)
            env = dict(os.environ)
            env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            for k in ("SDIM_NO_NATIVE", "SDIM_REQUIRE_NATIVE", "SDIM_NATIVE_ISA"):
                env.pop(k, None)
            env.update(extra)
            cmd = ["nice", "-n", "19", python, os.path.abspath(__file__), "worker", "--out", path, "--cases", *mine]
            log = open(os.path.join(args.out, name, f"part{w}.log"), "w")
            procs.append((name, w, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp")))
    for name, w, p in procs:
        p.wait()
        if p.returncode:
            print(f"worker {name}/{w} exited with {p.returncode}", file=sys.stderr)
    first = envs[0][0]
    for name, _, _ in envs[1:]:
        compare_dirs(args.out, first, name)
    if len(envs) > 2:
        compare_dirs(args.out, envs[1][0], envs[2][0])


def load(out, name):
    data, meta = {}, []
    folder = os.path.join(out, name)
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(folder, fn)):
                row = json.loads(line)
                if "meta" in row:
                    meta.append(row["meta"])
                else:
                    data[row["case"]] = row
    return data, meta


_NUMBER = re.compile(r"[-+]?0x[0-9a-f]+(?:\.[0-9a-f]*)?p[-+]?\d+|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


_F64_DIGEST = re.compile(r'"[0-9a-f]{24}", "f32 ')


def _close_text(a, b, ulps=8):
    """Two texts equal except for floats within `ulps` units in the last place of each other."""
    ta, tb = _NUMBER.split(a), _NUMBER.split(b)
    na, nb = _NUMBER.findall(a), _NUMBER.findall(b)
    if ta != tb or len(na) != len(nb):
        return False
    for x, y in zip(na, nb):
        if x == y:
            continue
        fx, fy = (float.fromhex(v) if "x" in v else float(v) for v in (x, y))
        if fx == fy:
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return False
        if abs(fx - fy) > ulps * math.ulp(max(abs(fx), abs(fy))):
            return False
    return True


def _expected(key, patterns):
    return any(p.search(key) for p in patterns)


def compare_dirs(out, a, b):
    A, meta_a = load(out, a)
    B, meta_b = load(out, b)
    lines = [f"# {a} vs {b}", f"meta {a}: {meta_a[:1]}", f"meta {b}: {meta_b[:1]}"]
    counts = {"cases": 0, "keys": 0, "equal": 0, "stream": 0, "stream_rng_differs": 0, "rounding": 0,
              "only_one_side": 0, "finding": 0, "timeouts": 0}
    findings = {}
    for case in sorted(set(A) | set(B), key=lambda c: (c != "errors", int(c) if c.isdigit() else -1)):
        if case not in A or case not in B:
            lines.append(f"case {case}: missing in {a if case not in A else b}")
            continue
        counts["cases"] += 1
        ra, rb = A[case]["results"], B[case]["results"]
        for key in sorted(set(ra) | set(rb)):
            counts["keys"] += 1
            if key not in ra or key not in rb:
                counts["only_one_side"] += 1
                lines.append(f"case {case} {key}: only in {a if key in ra else b}")
                continue
            x, y = ra[key], rb[key]
            if key == "tableau_rows/method":
                # The old version has no method=: the documented equivalent is its successive calls.
                no_x = x["r"] == ["ok", ["str", "no method="]]
                no_y = y["r"] == ["ok", ["str", "no method="]]
                if no_x and not no_y:
                    x = ra["tableau_rows/successive"]
                elif no_y and not no_x:
                    y = rb["tableau_rows/successive"]
                for side, res in ((a, ra), (b, rb)):
                    m, succ = res[key], res["tableau_rows/successive"]
                    if m["r"] != ["ok", ["str", "no method="]] and (m["r"], m["rng"]) != (succ["r"], succ["rng"]):
                        counts["finding"] += 1
                        findings.setdefault("claim/method_tableau_vs_successive", []).append(
                            (case, f"{side}: {key}", _describe_diff(succ, m)))
            if key.startswith("new/claim_"):
                for side, res in ((a, x), (b, y)):
                    if res["r"][0] == "ok" and '["bool", false]' in json.dumps(res["r"]):
                        counts["finding"] += 1
                        findings.setdefault("claim/" + key.split("/", 1)[1], []).append(
                            (case, f"{side}: {key}", json.dumps(res["r"])[:300]))
            if "timeout" in (x["r"][0], y["r"][0]):
                counts["timeouts"] += 1
            if x == y:
                counts["equal"] += 1
                continue
            if x["r"][0] == "raise" and x["r"][1] == "builtins.TypeError" and "unexpected keyword" in x["r"][2]:
                counts["new_parameter"] = counts.get("new_parameter", 0) + 1
                if not key.startswith("new/"):
                    lines.append(f"case {case} {key}: new parameter in {b}: {json.dumps(y['r'])[:200]}")
                continue
            base = key.split("/", 1)[0] + "/" + key.split("/", 1)[1] if "/" in key else key
            if _expected(key, EXPECTED_STREAM):
                if x["rng"] != y["rng"] or x["stdout"] != y["stdout"] or x["warnings"] != y["warnings"] \
                        or x["r"][0] != y["r"][0] or (x["r"][0] == "raise" and x["r"] != y["r"]):
                    counts["stream_rng_differs"] += 1
                    findings.setdefault(_family(key), []).append((case, key, _describe_diff(x, y)))
                else:
                    counts["stream"] += 1
                continue
            if _expected(key, EXPECTED_ROUNDING) and x["r"][0] == y["r"][0] == "ok" and x["rng"] == y["rng"] \
                    and _close_text(*(_F64_DIGEST.sub('"f32 ', json.dumps(v["r"])) for v in (x, y))):
                counts["rounding"] += 1
                continue
            if key.startswith("task_id/") and x["r"][0] == y["r"][0] == "ok" and x["rng"] == y["rng"]:
                # A task id hashes the model's text: it changes exactly when that text changed in
                # its last bits (then both are listed under "rounding").
                tx, ty = ra.get("dem/text"), rb.get("dem/text")
                if tx and ty and tx["r"] != ty["r"] and _close_text(json.dumps(tx["r"]), json.dumps(ty["r"])):
                    counts["rounding"] += 1
                    continue
            reason = next((why for pattern, why in DOCUMENTED if pattern.search(key)), None)
            if reason:
                counts["documented"] = counts.get("documented", 0) + 1
                lines.append(f"case {case} {key}: documented ({reason}): {_describe_diff(x, y)[:300]}")
                continue
            counts["finding"] += 1
            findings.setdefault(_family(key), []).append((case, key, _describe_diff(x, y)))
    lines.append("counts " + json.dumps(counts))
    for fam, rows in sorted(findings.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"\n## {fam}: {len(rows)} differing results")
        for case, key, desc in rows[:12]:
            lines.append(f"  case {case} {key}: {desc}")
    text = "\n".join(lines)
    path = os.path.join(out, f"compare-{a}-vs-{b}.txt")
    with open(path, "w") as f:
        f.write(text + "\n")
    print(text[:6000])
    print("written", path)
    return counts, findings


def _family(key):
    parts = key.split("/")
    if parts[0] == "error":
        return "/".join(parts[:2])
    return parts[0] + "/" + parts[1] if len(parts) > 1 else key


def _describe_diff(x, y):
    what = []
    for field in ("r", "rng", "stdout", "warnings"):
        if x[field] != y[field]:
            if field == "r":
                sx, sy = json.dumps(x["r"]), json.dumps(y["r"])
                i = next((k for k in range(min(len(sx), len(sy))) if sx[k] != sy[k]), min(len(sx), len(sy)))
                what.append(f"value [{sx[max(0, i - 80):i + 120]}] vs [{sy[max(0, i - 80):i + 120]}]")
            else:
                what.append(f"{field} {str(x[field])[:150]!r} vs {str(y[field])[:150]!r}")
    return "; ".join(what)


def show(args):
    data, _ = load(args.out, args.env)
    row = data[args.case]
    if args.key:
        print(json.dumps(row["results"][args.key], indent=1)[:20000])
    else:
        print(json.dumps({k: v["r"][0] for k, v in row["results"].items()}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--out", required=True)
    w.add_argument("--cases", nargs="+", required=True)
    r = sub.add_parser("run")
    r.add_argument("--env", action="append", required=True)
    r.add_argument("--cases", type=int, default=300)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--jobs", type=int, default=12)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("a")
    c.add_argument("b")
    s = sub.add_parser("show")
    s.add_argument("out")
    s.add_argument("env")
    s.add_argument("case")
    s.add_argument("key", nargs="?")
    k = sub.add_parser("circuit")
    k.add_argument("case", type=int)
    args = ap.parse_args(argv)
    if args.cmd == "worker":
        worker(args)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "compare":
        compare_dirs(args.out, args.a, args.b)
    elif args.cmd == "show":
        show(args)
    else:
        print(json.dumps(spec(args.case), indent=1))


if __name__ == "__main__":
    main()
