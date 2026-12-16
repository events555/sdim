"""Cross-env pickles of fuzz-generated objects (fuzz-core; complements ../pickle_compat.py).

    python -P xpickle.py dump --seeds S1,S2,... | --seeds A:B  --out DIR/ENV     # in each env
    python -P xpickle.py load --src DIR/P --out DIR/P-in-ENV.jsonl                # in each env C, for each P
    python xpickle.py compare DIR --envs old,native,pure

dump runs each generated case (gen.make_case, the fuzzer's cases) step by step in a fresh namespace
(10 s per step; a case that runs over is skipped), then pickles every sdim object the case left in its
variables (Circuit, Program, tableaux, MeasurementResult lists) with protocols 2 and 5.  It writes
the pickles (base64) and a digest of the case's step records to DIR/ENV/index.jsonl.

compare reports
  - bytes: the pickle bytes of the same (seed, variable, protocol) differ between OLD and an env,
    counted only where the case's step records agree (else the objects differ for a known reason);
  - load:  probe(load(pickle made by P)) in C differs from probe(load(pickle made by C)) in C
    (pickle_compat's rule), or one of them fails to load where the other loads.
A probe seeds `random` and NumPy's global generator, then records canon() of the object and of a
few seeded calls (Program(c).sample_measurements(4), p.sample_measurements(4), t.hadamard(0)).
Run every env one process at a time under `ulimit -v` (8 GB was used): before cf79f3e (fuzz-core F7)
the probe of a 2**40-qudit circuit grew until the OOM killer stopped it, where daa2041 raised at once.
Use the same cap for every load that compare reads: daa2041's error for such a circuit depends on it
(_ArrayMemoryError under the cap; ValueError "array is too big" without one where the host
overcommits memory, as login nodes with vm.overcommit_memory=1 do).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import signal
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VARS = ("c0", "c1", "p0", "p1", "t0", "t1", "s0", "g0") + tuple(f"r{i}" for i in range(10))
STEP_SECONDS = 10
MAX_BYTES = 4 << 20


class _Late(BaseException):
    pass


def _alarm(signum, frame):
    raise _Late()


def _sha(b):
    return hashlib.sha256(b).hexdigest()[:20]


def _is_sdim(x, depth=0):
    mod = type(x).__module__ or ""
    if mod.startswith("sdim"):
        return True
    if depth == 0 and isinstance(x, (list, tuple)) and x:
        return all(_is_sdim(y, 1) for y in x[:8])
    return False


def dump(args):
    import gen
    import interp
    ctx = interp.make_ctx()
    os.makedirs(args.out, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    signal.signal(signal.SIGALRM, _alarm)
    with open(os.path.join(args.out, "index.jsonl"), "w") as out:
        for seed in seeds:
            case = gen.make_case(seed)
            ns = {"__name__": "__fuzz__"}
            exec(interp.PRELUDE, ns)
            recs, late = [], False
            for step in case["steps"]:
                signal.setitimer(signal.ITIMER_REAL, STEP_SECONDS)
                try:
                    recs += interp.execute({"steps": [step]}, ctx, ns)
                except _Late:
                    late = True
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if late or any(r["r"][0] == "raise-base" and "_Late" in r["r"][1] for r in recs[-1:]):
                    late = True
                    break
            row = {"seed": seed, "kind": case["kind"], "recs": _sha(json.dumps(recs, sort_keys=True).encode())}
            if late:
                row["late"] = True
                out.write(json.dumps(row) + "\n")
                continue
            objs = {}
            for v in VARS:
                x = ns.get(v)
                if x is None or not _is_sdim(x):
                    continue
                for proto in (2, 5):
                    key = f"{v}.p{proto}"
                    try:
                        data = pickle.dumps(x, protocol=proto)
                    except Exception as e:  # noqa: BLE001
                        objs[key] = {"type": type(x).__name__, "exc": f"{type(e).__name__}: {ctx.mask(str(e))[:300]}"}
                        continue
                    ent = {"type": type(x).__name__, "sha": _sha(data), "n": len(data)}
                    if len(data) <= MAX_BYTES:
                        ent["b64"] = base64.b64encode(data).decode()
                    objs[key] = ent
            row["objs"] = objs
            out.write(json.dumps(row) + "\n")
            out.flush()


def probe(x, ctx):
    import random
    import numpy as np
    import interp
    from sdim import Program

    def call(fn):
        random.seed(12345)
        np.random.seed(12345)
        try:
            return ["ok", interp.canon(fn(), ctx), interp.rng_digest()]
        except Exception as e:  # noqa: BLE001
            return ["raise", type(e).__module__ + "." + type(e).__qualname__, ctx.mask(str(e))[:500]]

    res = [type(x).__module__ + "." + type(x).__qualname__, call(lambda: x)]
    tn = type(x).__name__
    if tn == "Circuit":
        res.append(call(lambda: Program(x).sample_measurements(4)))
        res.append(call(lambda: (x.num_qudits, x.dimension, len(x.operations))))
    elif tn == "Program":
        res.append(call(lambda: x.sample_measurements(4)))
        res.append(call(lambda: x.simulate(shots=1)))
        res.append(call(lambda: x.stabilizer_tableau))
    elif hasattr(x, "phase_vector"):
        res.append(call(lambda: (x.hadamard(0), x)[1]))
    return res


def load(args):
    import interp
    ctx = interp.make_ctx()
    signal.signal(signal.SIGALRM, _alarm)
    with open(os.path.join(args.src, "index.jsonl")) as src, open(args.out, "w") as out:
        for line in src:
            row = json.loads(line)
            res = {}
            for key, ent in sorted(row.get("objs", {}).items()):
                if "b64" not in ent:
                    continue
                signal.setitimer(signal.ITIMER_REAL, STEP_SECONDS * 3)
                try:
                    try:
                        x = pickle.loads(base64.b64decode(ent["b64"]))
                    except Exception as e:  # noqa: BLE001
                        res[key] = ["load-fails", type(e).__module__ + "." + type(e).__qualname__, ctx.mask(str(e))[:500]]
                        continue
                    res[key] = _sha(json.dumps(probe(x, ctx), sort_keys=True, default=str).encode())
                    if args.full:
                        res[key + ".full"] = probe(pickle.loads(base64.b64decode(ent["b64"])), ctx)
                except _Late:
                    res[key] = ["late"]
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            out.write(json.dumps({"seed": row["seed"], "res": res}) + "\n")
            out.flush()


def parse_seeds(text):
    if ":" in text:
        a, b = text.split(":")
        return list(range(int(a), int(b)))
    if os.path.exists(text):
        return [int(s) for s in open(text).read().split()]
    return [int(s) for s in text.split(",") if s]


def compare(args):
    envs = args.envs.split(",")
    idx = {e: {json.loads(l)["seed"]: json.loads(l) for l in open(os.path.join(args.dir, e, "index.jsonl"))} for e in envs}
    ref = envs[0]
    n_obj = n_cmp = 0
    bytes_diff, rec_diff, load_diff, load_fail = {}, 0, {}, {}
    for seed, row in idx[ref].items():
        if row.get("late"):
            continue
        for e in envs[1:]:
            other = idx[e].get(seed)
            if other is None or other.get("late"):
                continue
            if other["recs"] != row["recs"]:
                rec_diff += 1
                continue
            for key, ent in row.get("objs", {}).items():
                n_obj += 1
                o = other.get("objs", {}).get(key)
                if o is None or o.get("sha") != ent.get("sha") or o.get("exc") != ent.get("exc"):
                    bytes_diff.setdefault((e, ent["type"], key.split(".")[1]), []).append(seed)
    probes = {}
    for p in envs:
        for c in envs:
            path = os.path.join(args.dir, f"{p}-in-{c}.jsonl")
            if os.path.exists(path):
                probes[p, c] = {json.loads(l)["seed"]: json.loads(l)["res"] for l in open(path)}
    for (p, c), rows in probes.items():
        if p == c or (c, c) not in probes:
            continue
        own = probes[c, c]
        for seed, res in rows.items():
            if idx[p].get(seed, {}).get("recs") != idx[c].get(seed, {}).get("recs"):
                continue
            for key, val in res.items():
                n_cmp += 1
                mine = own.get(seed, {}).get(key)
                if isinstance(val, list) and val and val[0] == "load-fails":
                    load_fail.setdefault((p, c, val[1]), []).append((seed, key))
                elif mine is not None and val != mine:
                    tn = idx[p][seed]["objs"][key]["type"]
                    load_diff.setdefault((p, c, tn), []).append((seed, key))
    print(f"objects compared by bytes: {n_obj}; cases with different step records (skipped): {rec_diff}")
    for k, v in sorted(bytes_diff.items()):
        print(f"BYTES differ {ref} vs {k[0]} type {k[1]} protocol {k[2]}: {len(v)} e.g. seeds {v[:6]}")
    print(f"cross-loaded probes compared: {n_cmp}")
    for k, v in sorted(load_fail.items()):
        print(f"LOAD FAILS made-by {k[0]} loaded-in {k[1]}: {k[2]} x{len(v)} e.g. {v[:4]}")
    for k, v in sorted(load_diff.items()):
        print(f"PROBE differs made-by {k[0]} loaded-in {k[1]} type {k[2]}: {len(v)} e.g. {v[:4]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dump", "load", "compare"))
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--seeds")
    ap.add_argument("--out")
    ap.add_argument("--src")
    ap.add_argument("--envs", default="old,native,pure")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    {"dump": dump, "load": load, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
