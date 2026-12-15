"""
collfuzz.py -- shepherd's collector (`collect`, `worker`, `Task`) across versions.

    python -P collfuzz.py ids LO:HI                       one JSON line per seed: the DEM text hash and the
                                                          strong ids (direct, fault_count) of a Task per decoder
    python -P collfuzz.py run LO:HI DIR [--workers W] [--shots N] [--sampling S]
                                                          collect() each seed's tasks into DIR/<seed>.jsonl
                                                          (save_resume_filepath); one JSON line per seed
    python -P collfuzz.py resume LO:HI DIR [--shots N] [--workers W]
                                                          read DIR/<seed>.jsonl (written by another version),
                                                          collect again with the same max_shots (must add no
                                                          shots) and with 2N (must add N per task)

`ids` is deterministic, so two versions must print the same lines: a different strong id means a results
file of one version is not resumed by the other.  `run` is random (collect samples with fresh entropy);
compare two versions' error rates with `compare`:

    python -P collfuzz.py compare A.jsonl B.jsonl          per task, a two-proportion z test of errors/kept
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen  # noqa: E402

DECODERS = ("union_find", "pymatching", "pymatching_keppens")


def circuit(seed):
    """A noisy circuit with detectors and an observable: a repetition code (any small q) or a corpus circuit."""
    from sdim import Circuit  # noqa: F401
    rng = random.Random(seed)
    if seed % 3:
        q = rng.choice((2, 2, 2, 3, 5, 7))
        _, lines = gen.rep_circuit(rng, q)
    else:
        for _ in range(50):
            q, _, kind, lines = gen.corpus_circuit(rng)
            if kind != "magic" and any("LOGICAL_OBSERVABLE" in l for l in lines) and q < 100:
                break
    ns = {"Circuit": Circuit}
    exec("\n".join(lines), ns)
    return ns["c"], q, rng


def tasks_for(seed, decoders=DECODERS):
    from shepherd.task import Task
    c, q, rng = circuit(seed)
    post = ()
    out = []
    for dec in decoders:
        meta = {"seed": seed, "d": dec}
        try:
            t = Task(circuit=c, decoder=dec, json_metadata=meta, postselection=post)
            nd = t.dem().num_detectors
            if nd and rng.random() < 0.2:
                post = (rng.randrange(nd),)
                t = Task(circuit=c, decoder=dec, json_metadata=meta, postselection=post)
            out.append((dec, t, None))
        except Exception as e:  # noqa: BLE001
            out.append((dec, None, f"{type(e).__name__}: {str(e)[:200]}"))
    return q, out


def _err(e):
    return f"raise {type(e).__name__}: {str(e)[:200]}"


def cmd_ids(lo, hi):
    for seed in range(lo, hi):
        rec = {"seed": seed}
        try:
            q, tasks = tasks_for(seed)
            rec["q"] = q
            for dec, t, err in tasks:
                if t is None:
                    rec[dec] = err
                    continue
                try:
                    rec.setdefault("dem", hashlib.sha256(str(t.dem()).encode()).hexdigest()[:16])
                    rec[dec] = [t.strong_id()[:16], t.strong_id("fault_count")[:16], list(t.postselection)]
                except Exception as e:  # noqa: BLE001
                    rec[dec] = _err(e)
        except Exception as e:  # noqa: BLE001
            rec["case"] = _err(e)
        print(json.dumps(rec, sort_keys=True), flush=True)


def _totals(stats):
    return {s.strong_id[:16]: [s.decoder, s.shots, s.errors, s.discards] for s in stats}


def _collect(tasks, workers, shots, path, sampling):
    from shepherd.collect import collect
    return collect(tasks=tasks, num_workers=workers, max_shots=shots, save_resume_filepath=path,
                   start_batch_shots=min(256, shots), sampling=sampling)


def cmd_run(lo, hi, outdir, workers, shots, sampling):
    os.makedirs(outdir, exist_ok=True)
    for seed in range(lo, hi):
        rec = {"seed": seed, "workers": workers, "shots": shots, "sampling": sampling}
        t0 = time.time()
        try:
            q, tasks = tasks_for(seed)
            rec["q"] = q
            ok = [t for _, t, err in tasks if t is not None]
            rec["skipped"] = {dec: err for dec, t, err in tasks if t is None}
            path = os.path.join(outdir, f"{seed}.jsonl")
            if os.path.exists(path):
                os.remove(path)
            # Tasks a decoder cannot compile for (e.g. non-graph-like for matching) make collect raise: run them one
            # at a time so that one does not hide the others.
            rec["tot"] = {}
            for t in ok:
                try:
                    rec["tot"].update(_totals(_collect([t], workers, shots, path, sampling)))
                except Exception as e:  # noqa: BLE001
                    rec["tot"][t.decoder] = _err(e)
        except Exception as e:  # noqa: BLE001
            rec["case"] = _err(e)
            rec["tb"] = traceback.format_exc()[-600:]
        rec["secs"] = round(time.time() - t0, 2)
        print(json.dumps(rec, sort_keys=True), flush=True)


def cmd_resume(lo, hi, outdir, workers, shots, sampling):
    from shepherd.stats import read_stats_file
    for seed in range(lo, hi):
        rec = {"seed": seed, "bad": []}
        path = os.path.join(outdir, f"{seed}.jsonl")
        try:
            before = {k[:16]: [v.decoder, v.shots, v.errors, v.discards] for k, v in read_stats_file(path).items()}
            rec["before"] = before
            _, tasks = tasks_for(seed)
            for t in (t for _, t, err in tasks if t is not None):
                sid = t.strong_id(sampling)[:16]
                if sid not in before:
                    # The other version wrote this task under another id (its DEM text differs): no resume.
                    rec.setdefault("missing", []).append(t.decoder)
                    continue
                try:
                    same = _totals(_collect([t], workers, shots, path, sampling)).get(sid)
                    more = _totals(_collect([t], workers, 2 * shots, path, sampling)).get(sid)
                except Exception as e:  # noqa: BLE001
                    rec["bad"].append([t.decoder, _err(e)])
                    continue
                if same != before[sid]:
                    rec["bad"].append([t.decoder, "resume at max_shots changed totals", before[sid], same])
                if more is None or more[1] < 2 * shots or more[1] - before[sid][1] < shots:
                    rec["bad"].append([t.decoder, "resume at 2*max_shots", before[sid], more])
            after = {k[:16]: [v.decoder, v.shots, v.errors, v.discards] for k, v in read_stats_file(path).items()}
            rec["after"] = after
        except Exception as e:  # noqa: BLE001
            rec["bad"].append(["case", _err(e), traceback.format_exc()[-600:]])
        print(json.dumps(rec, sort_keys=True), flush=True)


def cmd_compare(a, b, zmax=5.0):
    def load(p):
        out = {}
        for line in open(p):
            r = json.loads(line)
            for sid, v in (r.get("tot") or {}).items():
                out[(r["seed"], sid)] = v
        return out
    A, B = load(a), load(b)
    n = bad = 0
    worst = (0.0, None)
    for key in sorted(set(A) | set(B)):
        va, vb = A.get(key), B.get(key)
        if isinstance(va, str) or isinstance(vb, str) or va is None or vb is None:
            if (isinstance(va, str) and va.split(":")[0]) != (isinstance(vb, str) and vb.split(":")[0]):
                print("OUTCOME", key, va, vb)
                bad += 1
            continue
        n += 1
        ka, kb = va[1] - va[3], vb[1] - vb[3]
        ea, eb = va[2], vb[2]
        if ka <= 0 or kb <= 0:
            continue
        p = (ea + eb) / (ka + kb)
        se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / ka + 1 / kb))
        z = (ea / ka - eb / kb) / se if se else 0.0
        # Discard rates: a second two-proportion test.
        pd = (va[3] + vb[3]) / (va[1] + vb[1])
        sd = math.sqrt(max(pd * (1 - pd), 1e-12) * (1 / va[1] + 1 / vb[1]))
        zd = (va[3] / va[1] - vb[3] / vb[1]) / sd if sd else 0.0
        if abs(z) > abs(worst[0]):
            worst = (z, key)
        if abs(z) > zmax or abs(zd) > zmax:
            print("STAT", key, va, vb, round(z, 2), round(zd, 2))
            bad += 1
    print(json.dumps({"compared": n, "bad": bad, "worst_z": [round(worst[0], 2), worst[1]]}))


def main(argv):
    mode = argv[0]
    opt = {"--workers": "0", "--shots": "2000", "--sampling": "direct"}
    rest = []
    i = 1
    while i < len(argv):
        if argv[i] in opt:
            opt[argv[i]] = argv[i + 1]
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    if mode == "compare":
        return cmd_compare(rest[0], rest[1])
    lo, hi = (int(v) for v in rest[0].split(":"))
    w, n, s = int(opt["--workers"]), int(opt["--shots"]), opt["--sampling"]
    if mode == "ids":
        return cmd_ids(lo, hi)
    if mode == "run":
        return cmd_run(lo, hi, rest[1], w, n, s)
    if mode == "resume":
        return cmd_resume(lo, hi, rest[1], w, n, s)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
