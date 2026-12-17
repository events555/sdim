"""
fuzz-core interpreter: renders case steps to Python source, executes them in one sdim install and
records, per step, the canonical outcome (value digest with array dtype/shape/strides/flags,
exception type + message, warnings, stdout at the Python and fd level, and digests of
random.getstate() and numpy.random.get_state()).

    python -P interp.py serve            # long-lived worker: one JSON case per stdin line
    python -P interp.py run CASE.json    # one case, prints the records
The rendered source of a case (`render_case`) is what the worker executes, so a reproducer that
prints it is exactly the program that produced the records.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import sys

PRELUDE = r'''
import copy, io, itertools, os, pickle, random, sys, tempfile, contextlib, hashlib
import numpy as np
import sdim
from sdim import Circuit, Program, read_circuit, write_circuit
from sdim.tableau.tableau_prime import ExtendedTableau
from sdim.tableau.tableau_composite import WeylTableau

class _SubInt(int): pass
class _SubStr(str): pass
class _SubList(list): pass
class _SubFloat(float): pass
_TMP = tempfile.mkdtemp(prefix="fzc")

def _arr(dtype, data, mods):
    a = np.array(data, dtype=dtype)
    for m in mods:
        if m == "strided" and a.ndim:
            b = np.zeros((a.shape[0] * 2,) + a.shape[1:], dtype=a.dtype); b[::2] = a; a = b[::2]
        elif m == "readonly":
            a = a.copy(); a.flags.writeable = False
        elif m == "swap":
            a = a.astype(a.dtype.newbyteorder())
        elif m == "fortran":
            a = np.asfortranarray(a)
        elif m == "misaligned":
            buf = np.zeros(a.nbytes + 1, np.uint8); b = buf[1:].view(a.dtype).reshape(a.shape); b[...] = a; a = b
    return a

def _poke(x):
    if isinstance(x, tuple):
        return [_poke(y) for y in x]
    if isinstance(x, np.ndarray):
        if x.size and x.flags.writeable:
            x.flat[0] = x.flat[0] + 1
            return "poked"
        return "readonly" if x.size else "empty"
    return type(x).__name__

def _rt(x, how):
    if how == "copy":
        return copy.copy(x)
    if how == "deepcopy":
        return copy.deepcopy(x)
    if how == "reduce":
        return copy.copy(copy.deepcopy(x))
    proto = {"pickle": pickle.HIGHEST_PROTOCOL, "pickle0": 0, "pickle2": 2}[how]
    return pickle.loads(pickle.dumps(x, protocol=proto))

def _pickle_digest(x):
    data = pickle.dumps(x, protocol=4)
    back = pickle.loads(data)
    return type(back).__name__, str(back)[:2000] if not hasattr(back, "tableau") else back.tableau.tolist()

def _write_text(name, text):
    path = os.path.join(_TMP, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return path

def _tmp_path(name):
    return os.path.join(_TMP, name)

def _read_tmp(name):
    with open(os.path.join(_TMP, name), encoding="utf-8", newline="") as f:
        return f.read()

def _io(c, comment):
    write_circuit(c, "w.chp", comment=comment, directory=_TMP)
    text = _read_tmp("w.chp")
    back = read_circuit(os.path.join(_TMP, "w.chp"))
    return text, str(back), back == c

def _ops(c):
    return [(op.name, getattr(op, "gate_name", None), op.gate_id, op.qudit_index, op.target_index, op.params) for op in c.operations]

def _iadd(a, b):
    before = id(a); a += b; return str(a), id(a) == before

def _imul(a, k):
    before = id(a); a *= k; return str(a), id(a) == before

def _capture(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        value = fn()
    return value, buf.getvalue()

def _sv(r):
    # cirq statevectors differ in the last bits between runs of the same OLD script; compare rounded,
    # as complex128 (b12m returns complex128 where OLD returned complex64: CHANGELOG, documented)
    v, out = r
    return (None if v is None else np.round(np.asarray(v, dtype=np.complex128), 4) + 0.0), out

def _pack(v):
    # stim's bit_packed=True layout (column c in bit c % 8 of byte c // 8), for OLD, which lacks bit_packed
    if isinstance(v, tuple):
        return tuple(_pack(x) for x in v)
    return np.packbits(np.asarray(v).astype(np.uint8), axis=-1, bitorder="little")

def _has_kw(f, k):
    import inspect
    try:
        return k in inspect.signature(f).parameters
    except (TypeError, ValueError):
        return False

def _bp(p, meth, shots, **kw):
    f = getattr(p, meth)
    return f(shots, bit_packed=True, **kw) if _has_kw(f, "bit_packed") else _pack(f(shots, **kw))

def _bpi(p, meth, shots, **kw):
    f = getattr(p, meth)
    if _has_kw(f, "bit_packed"):
        return list(f(shots, bit_packed=True, **kw))
    return [_pack(c) for c in f(shots, **kw)]

def _bld(c, gate, *targets):
    import gc
    before = gc.isenabled()
    with c.building() as x:
        inside = gc.isenabled()
        c.add_gate(gate, *targets)
    return x is c, before, inside, gc.isenabled(), len(c.operations)

def _try(fn):
    try:
        return ["ok", fn()]
    except Exception as e:
        return ["raise", type(e).__name__, str(e)]

def _parallel(fn, count, mask):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    ready = Barrier(count)

    def call(_):
        ready.wait(timeout=30)
        try:
            return fn()
        except Exception as e:
            return ["raise", type(e).__module__ + "." + type(e).__qualname__, mask(str(e))]

    # The scheduler assigns global draws to callers. Keep every result, including
    # duplicates and exceptions, and compare the RNGs only after everyone joins.
    with ThreadPoolExecutor(max_workers=count) as pool:
        return sorted(pool.map(call, range(count)), key=pickle.dumps)

def _tab(t):
    out = [type(t).__name__, t.num_qudits, t.dimension]
    for f in ("phase_vector", "z_block", "x_block", "destab_phase_vector", "destab_z_block", "destab_x_block"):
        v = getattr(t, f, None)
        out.append(None if v is None else np.asarray(v).tolist())
    return out

def _sampler(s):
    return [repr(getattr(s, k, None))[:400] for k in ("num_qudits", "paulis", "probabilities", "total", "uniform", "key", "exponents")]

def _cirq_gate(g):
    import cirq
    return g.num_qubits() if callable(getattr(g, "num_qubits", None)) else None, np.asarray(cirq.unitary(g)).round(12)

def _cirq_circ(c):
    return str(c), repr(c)
'''

_ADDR = re.compile(r" at 0x[0-9a-fA-F]+|0x[0-9a-f]{8,}")


def lit(v):
    """Tagged value -> Python source."""
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return repr(v)
    if isinstance(v, float):
        if v != v:
            return "float('nan')"
        if v in (float("inf"), float("-inf")):
            return f"float('{v}')"
        return repr(v)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        if v and isinstance(v[0], str) and v[0].startswith("$"):
            tag = v[0]
            if tag == "$np":
                return f"np.{v[1]}({lit(v[2])})"
            if tag == "$dtype":
                return f"np.dtype({v[1]!r})"
            if tag == "$type":
                return v[1]
            if tag == "$arr":
                return f"_arr({v[1]!r}, {v[2]!r}, {v[3]!r})"
            if tag == "$sub":
                return f"_Sub{v[1].capitalize()}({lit(v[2])})"
            if tag == "$tuple":
                return "(" + "".join(lit(x) + ", " for x in v[1]) + ")"
            if tag == "$var":
                return v[1]
            if tag == "$f":
                return f"float({v[1]!r})"
            if tag == "$src":
                return v[1]
        return "[" + ", ".join(lit(x) for x in v) + "]"
    raise TypeError(f"cannot render {v!r}")


def _kwname(k):
    return k if k.isidentifier() else None


def render(step):
    """One step -> (source, label).  The source leaves the recorded value in `_`."""
    op = step[0]
    if op == "seed":
        return f"random.seed({step[1]}); np.random.seed({step[1]} % 2**32); _ = None", "seed"
    if op == "let":
        return f"{step[1]} = _ = {step[2]}", "let " + step[2].split("(")[0][:40]
    if op == "do":
        return f"{step[1]}; _ = None", "do " + step[1][:40]
    if op == "show":
        return f"_ = {step[1]}", "show " + step[1].split("(")[0][:40]
    if op == "call":
        _, var, obj, method, args, kwargs, post = step
        parts = [lit(a) for a in args]
        extra = {}
        for k, v in kwargs.items():
            if _kwname(k):
                parts.append(f"{k}={lit(v)}")
            else:
                extra[k] = v
        if extra:
            parts.append("**" + lit(extra))
        expr = f"{obj}.{method}({', '.join(parts)})"
        if isinstance(post, list) and post[0] == "threads":
            if method.startswith("iter_"):
                expr = f"list({expr})"
            return f"_ = _parallel(lambda: {expr}, {post[1]}, _ctx.mask)", f"threads:{method}"
        src = f"_ = {expr}"
        if post == "list":
            src += "; _ = list(_)"
        elif post == "next":
            src += "; _ = next(_)"
        elif post == "take2":
            src += "; _ = list(itertools.islice(_, 2))"
        if var:
            src += f"; {var} = _"
        return src, f"{method}"
    raise ValueError(f"unknown step {op}")


def render_case(case):
    return [render(s) for s in case["steps"]]


# ------------------------------------------------------------------------------------------------
# Canonical values


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def canon(x, ctx, depth=0):
    import numpy as np
    if depth > 14:
        return ["deep", type(x).__name__]
    t = type(x)
    if x is None or t in (bool, str):
        return [t.__name__, ctx.mask(x) if t is str else x]
    if t is int:
        return ["int", str(x)]
    if t is float:
        return ["float", x.hex()]
    if t is complex:
        return ["complex", x.real.hex(), x.imag.hex()]
    if isinstance(x, np.ndarray):
        meta = [list(x.strides), [bool(x.flags.writeable), bool(x.flags.owndata), bool(x.flags.c_contiguous),
                                  bool(x.flags.f_contiguous), bool(x.flags.aligned)], t.__name__]
        if x.dtype == object:
            return ["nd", "O", list(x.shape), canon(x.tolist(), ctx, depth + 1), "meta", meta]
        data = x.tobytes(order="C") if x.dtype.isnative else x.astype(x.dtype.newbyteorder("=")).tobytes()
        return ["nd", x.dtype.str, list(x.shape), _sha(data), "meta", meta]
    if isinstance(x, np.generic):
        return ["np." + t.__name__, repr(x.item())]
    if isinstance(x, (list, tuple)):
        name = t.__name__ if t in (list, tuple) else t.__module__ + "." + t.__qualname__
        if len(x) > 3000:
            return [name, len(x), _sha(json.dumps([canon(y, ctx, depth + 1) for y in x]).encode())]
        return [name, [canon(y, ctx, depth + 1) for y in x]]
    if isinstance(x, dict):
        return [t.__name__, [[canon(k, ctx, depth + 1), canon(v, ctx, depth + 1)] for k, v in x.items()]]
    if isinstance(x, (set, frozenset)):
        return [t.__name__, sorted(json.dumps(canon(y, ctx, depth + 1)) for y in x)]
    if isinstance(x, (bytes, bytearray)):
        return [t.__name__, _sha(bytes(x))]
    if isinstance(x, type):
        return ["type", x.__module__ + "." + x.__qualname__]
    name = t.__module__ + "." + t.__qualname__
    tn = t.__name__
    if tn == "MeasurementResult":
        return ["MeasurementResult", canon(x.qudit_index, ctx), canon(x.deterministic, ctx), canon(x.measurement_value, ctx),
                canon(getattr(x, "stabilizer_tableau", None), ctx, depth + 1)]
    if hasattr(x, "x_block") and hasattr(x, "phase_vector"):
        return ["tableau", tn, [canon(getattr(x, f, None), ctx, depth + 1) for f in
                                ("num_qudits", "dimension", "phase_vector", "z_block", "x_block",
                                 "destab_phase_vector", "destab_z_block", "destab_x_block")]]
    if tn == "Circuit":
        return ["Circuit", canon(x.num_qudits, ctx), canon(x.dimension, ctx), ctx.mask(str(x))]
    if tn == "CircuitInstruction":
        return ["CircuitInstruction", [canon(getattr(x, f, "<missing>"), ctx, depth + 1)
                                       for f in ("name", "gate_id", "qudit_index", "target_index", "params")]]
    if tn == "Program":
        return ["Program", ctx.mask(str(x))[:2000]]
    if tn == "GateData":
        return ["GateData", canon(x.dimension, ctx), canon(x.num_gates, ctx)]
    if hasattr(x, "__iter__") and hasattr(x, "__next__"):
        return ["iterator", name]
    return [name, _sha(ctx.mask(repr(x)).encode())]


class Ctx:
    def __init__(self):
        self.prefixes = []

    def mask(self, s):
        if not isinstance(s, str):
            return s
        s = _ADDR.sub(" at <addr>", s)
        for p, r in self.prefixes:
            s = s.replace(p, r)
        s = re.sub(r"/tmp/fzc[A-Za-z0-9_]+", "<tmp>", s)
        # numba error messages quote sdim's own source by path and line; lines always move between versions.
        s = re.sub(r'File "[^"]*?site-packages/', 'File "<site>/', s)
        s = re.sub(r'(<site>/[\w/.]+\.py)", line \d+', r'\1", line <n>', s)
        s = re.sub(r"(<site>/[\w/.]+\.py) \(\d+\)", r"\1 (<n>)", s)
        return s


def rng_digest():
    import random
    import numpy as np
    s = random.getstate()
    ns = np.random.get_state()
    return _sha(repr(s).encode()) + ":" + _sha(ns[1].tobytes() + repr(ns[2:]).encode())


def execute(case, ctx, ns=None):
    """Run every step of `case` in a fresh namespace; return the list of records."""
    import warnings
    import numpy as np  # noqa: F401
    if ns is None:
        ns = {"__name__": "__fuzz__", "_ctx": ctx}
        exec(PRELUDE, ns)
    recs = []
    for step in case["steps"]:
        src, label = render(step)
        buf, ebuf = io.StringIO(), io.StringIO()
        rec = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(ebuf):
                    exec(compile(src, "<fuzz>", "exec"), ns)
                rec["r"] = ["ok", canon(ns.get("_"), ctx)]
            except NameError as e:
                if any(f"'{v}'" in str(e) for v in ("c0", "c1", "p0", "p1", "t0", "t1", "s0", "g0") + tuple(f"r{i}" for i in range(10))):
                    rec["r"] = ["harness", "undefined " + str(e)]
                else:
                    rec["r"] = ["raise", "builtins.NameError", ctx.mask(str(e))]
            except Exception as e:  # noqa: BLE001
                rec["r"] = ["raise", type(e).__module__ + "." + type(e).__qualname__, ctx.mask(str(e))]
            except BaseException as e:  # noqa: BLE001  (SystemExit etc. raised by the library)
                rec["r"] = ["raise-base", type(e).__module__ + "." + type(e).__qualname__, ctx.mask(str(e))]
        ns["_"] = None
        rec["rng"] = rng_digest()
        if caught:
            rec["w"] = sorted({ctx.mask(f"{w.category.__name__}: {w.message}")[:400] for w in caught})
        out = buf.getvalue()
        if out:
            rec["out"] = ctx.mask(out) if len(out) < 600 else f"<{len(out)} chars {_sha(ctx.mask(out).encode())}>"
        err = ebuf.getvalue()
        if err:
            rec["err"] = ctx.mask(err)[:600]
        recs.append(rec)
    return recs


def make_ctx():
    ctx = Ctx()
    import sdim
    site = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
    ctx.prefixes.append((site, "<site>"))
    ctx.prefixes.append((sys.prefix, "<venv>"))
    return ctx


def meta():
    import sdim
    m = {"sdim": sdim.__file__, "python": sys.version.split()[0], "env": {k: v for k, v in os.environ.items() if k.startswith("SDIM_")}}
    try:
        from sdim._backend import _native
        m["native"] = _native() is not None
    except Exception as e:  # noqa: BLE001
        m["native"] = f"n/a: {type(e).__name__}"
    return m


def serve():
    """Protocol: stdin lines = JSON cases; stdout lines = JSON {"seed", "recs", "t"}.  fd 1 is moved
    to a capture file so that native prints cannot corrupt the protocol; fd-level output is
    recorded as "fdout"."""
    import time
    proto = os.fdopen(os.dup(1), "w")
    cap = open(os.path.join(os.environ.get("FZC_TMP", "/tmp"), f"fzc-fd1-{os.getpid()}.txt"), "w+b")
    os.dup2(cap.fileno(), 1)
    ctx = make_ctx()
    proto.write(json.dumps({"meta": meta()}) + "\n")
    proto.flush()
    for line in sys.stdin:
        case = json.loads(line)
        t0 = time.perf_counter()
        cap.seek(0)
        cap.truncate()
        recs = execute(case, ctx)
        sys.stdout.flush()
        try:
            import ctypes
            ctypes.CDLL(None).fflush(None)
        except Exception:  # noqa: BLE001
            pass
        cap.seek(0)
        fd = cap.read()
        reply = {"seed": case["seed"], "recs": recs, "t": round(time.perf_counter() - t0, 4)}
        if fd:
            reply["fdout"] = _sha(fd) + " " + ctx.mask(fd[:300].decode("utf-8", "replace"))
        proto.write(json.dumps(reply) + "\n")
        proto.flush()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    if sys.argv[1] == "serve":
        serve()
    elif sys.argv[1] == "run":
        case = json.load(open(sys.argv[2]))
        print(json.dumps(execute(case, make_ctx()), indent=1))
