"""
fuzz-dem worker: runs cases in ONE environment and prints one JSON line per case.

    python -P worker.py            < lines of {"id": ..., "seed": S} or {"id": ..., "case": {...}}
    python -P worker.py --one S    one case, then exit (the fresh-process mode)

See gen.py for what a case is.  For each block it records:
  r    ["ok", canon(_)] | ["raise", "module.Type", message] | ["timeout", seconds]
  m    the masked canon (stream / nondet blocks): array bytes and the random-sized leading dims dropped
  rng  digest of random.getstate() and numpy.random.get_state() after the block
  out/err  Python stdout/stderr; warn: "Category: message" in order, including duplicates
  st   for dense sampler rows with an exact law: shots, zero counts per column and the law
Masks (nondeterministic fields): " at 0x..." addresses, the per-case temporary directory.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import random
import re
import shutil
import signal
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen  # noqa: E402

BLOCK_TIMEOUT = int(os.environ.get("FUZZ_DEM_BLOCK_TIMEOUT", "120"))
MAX_TEXT = 1 << 20
# The decimal floats of a big text (DEM probabilities): sent apart, so that the driver can compare a
# `round` block's big texts within EXPECTED_ROUNDING's ulps; integers stay in the hashed skeleton.
_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+")
MAX_BIG_FLOATS = 1 << 21
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_TMP = re.compile(r"[^\s'\"]*fuzzdem-[^\s'\"]*")
with open(os.path.join(HERE, "helpers.py")) as _f:
    PREAMBLE = _f.read()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def _clean(s: str) -> str:
    return _TMP.sub("<tmp>", _ADDRESS.sub("", s))


def canon(x, mask=False, depth=0):
    import numpy as np
    if depth > 14:
        return ["deep", type(x).__name__]
    t = type(x)
    if x is None or t is bool:
        return [t.__name__, x]
    if t is int:
        # In masked (stream) mode the ints a sampler returns (discarded-shot counts) are stream data.
        return ["int*"] if mask else ["int", str(x)]
    if t is float:
        return ["float", x.hex()]
    if t is str:
        if len(x) > MAX_TEXT:
            full = _sha(x.encode("utf-8", "surrogatepass"))
            floats = _FLOAT.findall(x)
            if len(floats) > MAX_BIG_FLOATS:
                return ["str", len(x), full]
            skel = _sha("\0".join(_FLOAT.split(x)).encode("utf-8", "surrogatepass"))
            packed = base64.b64encode(np.array([float(v) for v in floats], dtype="<f8").tobytes()).decode()
            return ["bigstr", full, skel, packed]
        return ["str", _clean(x)]
    if t in (bytes, bytearray):
        return [t.__name__, len(x), _sha(bytes(x))]
    if isinstance(x, np.ndarray):
        f = x.flags
        flags = ("W" if f.writeable else "w") + ("O" if f.owndata else "o") + ("C" if f.c_contiguous else "c")
        sub = "" if t is np.ndarray else t.__module__ + "." + t.__qualname__
        # Strides of a zero-size array carry no information (NumPy fills them arbitrarily): masked.
        strides = list(x.strides) if x.size else "empty"
        if mask:
            # Masked: the row count and the strides (arbitrary when the stream leaves 0 rows) are dropped.
            return ["nd*", sub, x.dtype.str, x.ndim, list(x.shape[1:]), flags]
        flags += ("F" if f.f_contiguous else "f") + ("A" if f.aligned else "a")
        if x.dtype == object:
            body = canon(x.tolist(), mask, depth + 1)
        elif x.dtype.kind == "f" and x.size <= 512:
            body = [float(v).hex() for v in x.ravel()]
        else:
            body = _sha(np.ascontiguousarray(x).tobytes())
        return ["nd", sub, x.dtype.str, list(x.shape), strides, flags, body]
    if isinstance(x, np.generic):
        return ["np." + t.__name__, repr(x.item())]
    if isinstance(x, np.dtype):
        return ["dtype", x.str, x.name]
    if isinstance(x, type):
        return ["type", x.__module__ + "." + x.__qualname__]
    if isinstance(x, (list, tuple)):
        name = t.__name__ if t in (list, tuple) else t.__module__ + "." + t.__qualname__
        return [name, [canon(y, mask, depth + 1) for y in x]]
    if isinstance(x, dict):
        return [t.__name__, [[canon(k, mask, depth + 1), canon(v, mask, depth + 1)] for k, v in x.items()]]
    if isinstance(x, (set, frozenset)):
        return [t.__name__, sorted(json.dumps(canon(y, mask, depth + 1)) for y in x)]
    name = t.__module__ + "." + t.__qualname__
    import dataclasses
    if dataclasses.is_dataclass(x):
        return [name, [[f.name, canon(getattr(x, f.name), mask, depth + 1)] for f in dataclasses.fields(x)]]
    if hasattr(x, "__dict__"):
        return [name, canon({k: v for k, v in sorted(vars(x).items()) if not k.startswith("_")}, mask, depth + 1)]
    return [name, _clean(repr(x))[:2000]]


def rng_digest():
    import numpy as np
    s = random.getstate()
    ns = np.random.get_state()
    return _sha(repr(s).encode()) + ":" + _sha(ns[1].tobytes() + repr(ns[2:]).encode())


def seed_all(seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)


class BlockTimeout(BaseException):
    pass


def _alarm(signum, frame):
    raise BlockTimeout()


def _stats(value, law):
    import numpy as np
    if law is None or not isinstance(value, tuple) or len(value) < 2:
        return None
    det, obs = value[0], value[1]
    if not (isinstance(det, np.ndarray) and isinstance(obs, np.ndarray) and det.ndim == 2 and obs.ndim == 2):
        return None
    if det.shape[0] != obs.shape[0] or det.shape[1] + obs.shape[1] != len(law) or det.shape[0] < 500:
        return None
    z = [int(v) for v in (det == 0).sum(axis=0)] + [int(v) for v in (obs == 0).sum(axis=0)]
    return {"n": int(det.shape[0]), "z": z, "p0": [float(p).hex() for p in law]}


def run_case(case):
    seed = case["seed"]
    ns = {"__name__": "__fuzzdem__"}
    out = []
    t0 = time.perf_counter()
    exec(compile(PREAMBLE, "<preamble>", "exec"), ns)
    tmp = ns.get("_tmp")
    try:
        for idx, key, mode, src in case["blocks"]:
            ns["_"] = None
            ns.pop("_law", None)
            seed_all((int(seed) * 1009 + idx) % (2 ** 63))
            buf = io.StringIO()
            err = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                signal.alarm(BLOCK_TIMEOUT)
                tb = time.perf_counter()
                try:
                    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                        exec(compile(src, f"<block {idx} {key}>", "exec"), ns)
                    value = ns.get("_")
                    rec = {"r": ["ok", canon(value)]}
                    if mode in ("stream", "nondet", "new"):
                        rec["m"] = canon(value, mask=True)
                    if "postselect=" in src and "postselect=None" not in src:
                        st = None
                    elif ns.get("_law") is not None:
                        st = _stats(value, ns.get("_law"))
                    elif key == "s/sample":
                        st = _stats(value, ns.get("_slaw"))
                    else:
                        st = None
                    if st:
                        rec["st"] = st
                except BlockTimeout:
                    rec = {"r": ["timeout", BLOCK_TIMEOUT]}
                except Exception as e:  # noqa: BLE001 (what is raised is compared)
                    rec = {"r": ["raise", type(e).__module__ + "." + type(e).__qualname__, _clean(str(e))]}
                finally:
                    signal.alarm(0)
            rec["rng"] = rng_digest()
            printed = buf.getvalue()
            if printed:
                rec["out"] = _clean(printed)
            if err.getvalue():
                rec["err"] = _clean(err.getvalue())
            if caught:
                rec["warn"] = [_clean(f"{w.category.__name__}: {w.message}") for w in caught]
            rec["t"] = round(time.perf_counter() - tb, 4)
            out.append([idx, key, mode, rec])
            if rec["r"][0] == "timeout":
                break
    finally:
        if tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    return {"seed": seed, "res": out, "secs": round(time.perf_counter() - t0, 3)}


def hello():
    import numpy as np
    import sdim
    try:
        from sdim import _backend
        backend = _backend.backend()
    except Exception:  # noqa: BLE001 (OLD has no _backend)
        backend = "old"
    try:
        import shepherd
        shep = shepherd.__file__
    except Exception as e:  # noqa: BLE001
        shep = f"missing: {e}"
    return {"hello": {"sdim": sdim.__file__, "backend": backend, "numpy": np.__version__, "shepherd": shep,
                      "python": sys.version.split()[0], "pid": os.getpid()}}


def _limit_memory():
    # One runaway call (OLD dem_legacy at q = 2147483629 took 25 GB) must raise MemoryError in its
    # own worker instead of waking the OOM killer of the shared login node.
    import resource
    gb = float(os.environ.get("FUZZ_DEM_MEM_GB", "4"))
    if gb > 0:
        lim = int(gb * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))


def main():
    _limit_memory()
    signal.signal(signal.SIGALRM, _alarm)
    warnings.simplefilter("default")
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        print(json.dumps(hello()), flush=True)
        case = gen.make_case(int(sys.argv[2]))
        r = run_case(case)
        print(json.dumps(r), flush=True)
        return
    print(json.dumps(hello()), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        case = msg["case"] if "case" in msg else gen.make_case(int(msg["seed"]))
        r = run_case(case)
        r["id"] = msg.get("id")
        sys.stdout.write(json.dumps(r) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
