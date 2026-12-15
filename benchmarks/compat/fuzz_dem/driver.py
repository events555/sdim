"""
fuzz-dem driver: randomized differential fuzzing of sdim.dem, fault counts, sdim.magic and the
shepherd decoders, OLD (origin/test bc3bd5d) against NEW (the candidate, native and pure).

    python driver.py run --env old=/v-old/bin/python --env new-native=/v-new/bin/python \
        --env new-pure=/v-new/bin/python:SDIM_NO_NATIVE=1 --seeds 0:100000 --jobs 15 --out OUT \
        [--fresh 0.002] [--time-limit SECONDS]
    python driver.py smoke ...same envs... --out OUT          (at most 3 minutes)
    python driver.py run ...same envs... --seeds=-1000:0 --out OUT  (legacy builders only)
    python driver.py shrink --out OUT [--sig N | --all] [--max-tests 80]
    python driver.py summary --out OUT

The first env is the reference (OLD).  Every case runs in every env (gen.py makes it from the seed
with random.Random only).  Every env is compared with the reference, and the NEW envs with each
other (`new-native` and `new-pure` must agree exactly, also on the DEM sampler's rows: the
CHANGELOG says the walk's output does not depend on native versus numba).  Differences are
grouped by a signature (block key, field, exception types) in OUT/findings.jsonl and
OUT/summary.json; `shrink` reduces a finding to a minimal case and writes a standalone
reproducer OUT/repro/<sig>.py (it runs in every env) with the diff.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import gen  # noqa: E402
from diff_corpus import _close_text  # noqa: E402

WORKER = os.path.join(HERE, "worker.py")
CASE_TIMEOUT = 900
THREAD_ENV = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "MKL_NUM_THREADS": "1", "PYTHONWARNINGS": "default"}


def parse_env(text):
    name, rest = text.split("=", 1)
    parts = rest.split(":")
    py = parts[0]
    extra = {}
    for kv in parts[1:]:
        for item in kv.split(","):
            if item:
                k, v = item.split("=", 1)
                extra[k] = v
    return name, py, extra


def env_vars(extra, tmp):
    e = dict(os.environ)
    e.update(THREAD_ENV)
    e.update(extra)
    e["TMPDIR"] = tmp
    return e


# --------------------------------------------------------------------------------------------
# Workers


RECYCLE_MB = int(os.environ.get("FUZZ_DEM_RECYCLE_MB", "1000"))


def _rss_mb(pid) -> float:
    """Resident set of a process in MB (0 when it is gone)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


class Worker:
    """One long-lived worker process (or, with fresh=True, one process per case)."""

    def __init__(self, env, tmp, results, fresh=False):
        self.name, self.py, self.extra = env
        self.tmp = tmp
        self.results = results
        self.fresh = fresh
        self.proc = None
        self.busy = None
        self.since = 0.0
        self.hello = None
        self.cases = 0
        if not fresh:
            self._start()

    def _cmd(self, one=None):
        cmd = ["nice", "-n", "19", self.py, "-P", WORKER]
        if one is not None:
            cmd += ["--one", str(one)]
        return cmd

    def _start(self, one=None):
        self.proc = subprocess.Popen(self._cmd(one), stdin=subprocess.PIPE if one is None else subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=self.tmp,
                                     env=env_vars(self.extra, self.tmp), bufsize=1)
        proc = self.proc
        threading.Thread(target=self._read, args=(proc,), daemon=True).start()
        self._err = collections.deque(maxlen=40)
        threading.Thread(target=self._read_err, args=(proc, self._err), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "hello" in msg:
                self.hello = msg["hello"]
                continue
            self.results.put((self, proc, msg))
        self.results.put((self, proc, None))

    @staticmethod
    def _read_err(proc, buf):
        for line in proc.stderr:
            buf.append(line.rstrip()[:300])

    def submit(self, seed):
        self.busy = seed
        self.since = time.time()
        if self.fresh:
            self._start(one=seed)
        else:
            self.proc.stdin.write(json.dumps({"id": seed, "seed": seed}) + "\n")
            self.proc.stdin.flush()

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                pass

    def restart(self):
        self.kill()
        self.busy = None
        if not self.fresh:
            self._start()


# --------------------------------------------------------------------------------------------
# Comparison


def _nd_sub(a, b):
    """Which part of two canon arrays differs."""
    if a[0] != b[0]:
        return "kind"
    if a[0] == "nd*":
        names = ("kind", "subclass", "dtype", "ndim", "shape", "flags")
    else:
        names = ("kind", "subclass", "dtype", "shape", "strides", "flags", "bytes")
    for i, n in enumerate(names):
        if i < len(a) and i < len(b) and a[i] != b[i]:
            if n == "flags" and isinstance(a[i], str) and isinstance(b[i], str):
                return "flags:" + "".join(sorted({x + y for x, y in zip(a[i], b[i]) if x != y}))
            return n
    return "len"


def _strip_big(v, floats):
    """v with each ["bigstr", sha, skeleton, floats] leaf replaced by its skeleton (floats collected)."""
    import numpy as np

    if isinstance(v, list):
        if len(v) == 4 and v[0] == "bigstr":
            floats.append(np.frombuffer(base64.b64decode(v[3]), dtype="<f8"))
            return ["bigstr", v[2]]
        return [_strip_big(x, floats) for x in v]
    return v


def _close_big(va, vb, ulps=8):
    """Equal outcomes but for the floats of big texts, each within `ulps` (as `_close_text`)."""
    import numpy as np

    fa, fb = [], []
    if _strip_big(va, fa) != _strip_big(vb, fb) or not fa:
        return False
    for x, y in zip(fa, fb):
        if x.shape != y.shape or not (np.isfinite(x) == np.isfinite(y)).all():
            return False
        fin = np.isfinite(x)
        if (x[~fin] != y[~fin]).any():
            return False
        tol = ulps * np.spacing(np.maximum(np.abs(x[fin]), np.abs(y[fin])))
        if (np.abs(x[fin] - y[fin]) > tol).any():
            return False
    return True


def first_diff(a, b, path=""):
    """(path, sub) of the first leaf where two canons differ."""
    if type(a) is not type(b):
        return path, "type"
    if isinstance(a, list):
        if a and a[0] in ("nd", "nd*") and b and b[0] in ("nd", "nd*"):
            return path, _nd_sub(a, b)
        if len(a) != len(b):
            if a and b and a[0] != b[0]:
                return path, "type:" + str(a[0])[:40] + "/" + str(b[0])[:40]
            return path, "len"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                tag = a[0] if isinstance(a[0], str) and i > 0 else ""
                return first_diff(x, y, f"{path}/{tag}[{i}]" if tag else f"{path}[{i}]")
    return path, "value"


def _short(x, n=400):
    s = json.dumps(x)
    return s if len(s) <= n else s[:n] + f"...<{len(s)}>"


def compare_rec(a, b, mode, strict):
    """List of (field, detail) for two block records."""
    out = []
    ra, rb = a["r"], b["r"]
    ma, mb = _is_mem(ra), _is_mem(rb)
    if ma or mb:
        # Every worker runs under an address-space cap (FUZZ_DEM_MEM_GB): a MemoryError says the call
        # needed more memory, not what it would have returned.  One-sided ones are reported apart.
        if ma != mb:
            out.append(("RESOURCE", f"{_short(ra, 300)} | {_short(rb, 300)}"))
        return out
    if ra[0] != rb[0]:
        out.append(("outcome:" + ra[0] + "/" + rb[0], f"{_short(ra, 300)} | {_short(rb, 300)}"))
    elif ra[0] == "raise":
        if ra[1] != rb[1]:
            out.append(("exc-type", f"{ra[1]}: {ra[2][:300]} | {rb[1]}: {rb[2][:300]}"))
        elif ra[2] != rb[2] and not (mode in ("stream", "nondet") and not strict
                                     and re.sub(r"\d+", "#", ra[2]) == re.sub(r"\d+", "#", rb[2])):
            # In stream mode the numbers in a message (which shot, which fired entry) are stream data.
            out.append(("exc-msg", f"{ra[1]}: {ra[2][:400]} | {rb[2][:400]}"))
    elif ra[0] == "ok":
        use_mask = mode == "nondet" or (mode == "stream" and not strict)
        va, vb = (a.get("m"), b.get("m")) if use_mask else (ra[1], rb[1])
        if va != vb:
            if mode == "round" and not strict and (_close_text(json.dumps(va), json.dumps(vb)) or _close_big(va, vb)):
                pass
            else:
                path, sub = first_diff(va, vb)
                out.append(("value:" + sub, f"at {path}: {_short(va)} | {_short(vb)}"))
    if a.get("rng") != b.get("rng"):
        out.append(("rng", f"{a.get('rng')} | {b.get('rng')}"))
    if a.get("out") != b.get("out"):
        out.append(("stdout", f"{_short(a.get('out'))} | {_short(b.get('out'))}"))
    if a.get("err") != b.get("err"):
        out.append(("stderr", f"{_short(a.get('err'))} | {_short(b.get('err'))}"))
    if a.get("warn") != b.get("warn"):
        out.append(("warnings", f"{_short(a.get('warn'))} | {_short(b.get('warn'))}"))
    return out


def _is_mem(r):
    return r[0] == "raise" and ("MemoryError" in r[1] or "bad_alloc" in r[2])


def stats_check(st):
    """Columns whose zero count is impossible under the exact law (|z| > 6.5 or a certain event missed)."""
    n = st["n"]
    bad = []
    for j, (z, p0h) in enumerate(zip(st["z"], st["p0"])):
        p0 = float.fromhex(p0h)
        if not (0.0 <= p0 <= 1.0 + 1e-12):
            continue
        mean = n * p0
        var = n * p0 * (1.0 - p0)
        if p0 >= 1.0 - 1e-15:
            if z != n:
                bad.append((j, z, mean, float("inf")))
            continue
        if p0 <= 1e-15:
            if z != 0:
                bad.append((j, z, mean, float("inf")))
            continue
        dev = abs(z - mean)
        zs = dev / math.sqrt(var) if var > 0 else float("inf")
        if zs > 6.5 and dev > 4:
            bad.append((j, z, round(mean, 2), round(zs, 2)))
    return bad


def exc_type(rec):
    r = rec["r"]
    return r[1].rsplit(".", 1)[-1] if r[0] == "raise" else r[0]


AFTER_MEMORY_ERROR = [0]   # block comparisons skipped because an earlier block of the case ran out of memory


def compare_case(by_env, names):
    """[(pair, idx, key, field, sig, detail)] for one case; the first env is the reference."""
    out = []
    base = names[0]
    pairs = [(base, n, False) for n in names[1:]]
    news = [n for n in names[1:] if n.startswith("new")]
    for i in range(len(news)):
        for j in range(i + 1, len(news)):
            pairs.append((news[i], news[j], True))
    for ea, eb, strict in pairs:
        A, B = by_env[ea], by_env[eb]
        if "crash" in A or "crash" in B:
            if "crash" in A and "crash" in B:
                continue
            c = A.get("crash") or B.get("crash")
            out.append((f"{ea}~{eb}", -1, "case", "crash", f"case|crash|{c['kind']}", _short(c, 600)))
            continue
        ra = {r[0]: r for r in A["res"]}
        rb = {r[0]: r for r in B["res"]}
        after_mem = False
        for idx in sorted(set(ra) | set(rb)):
            if after_mem:
                # A MemoryError in a block (one env or both) stops a call part way, at a point that
                # depends on each process's memory: a sampler it was drawing from is left at a
                # different stream position, so later blocks of the case are not comparable.
                AFTER_MEMORY_ERROR[0] += 1
                continue
            if idx not in ra or idx not in rb:
                k = (ra.get(idx) or rb.get(idx))[1]
                out.append((f"{ea}~{eb}", idx, k, "missing", f"{k}|missing", "block ran in one env only"))
                continue
            _, key, mode, a = ra[idx]
            _, _, _, b = rb[idx]
            if mode == "new" and not strict:
                continue
            for field, detail in compare_rec(a, b, mode, strict):
                sig = f"{key}|{field}|{exc_type(a)}|{exc_type(b)}"
                if strict:
                    sig = "NEWPAIR " + sig
                out.append((f"{ea}~{eb}", idx, key, field, sig, detail))
            after_mem = _is_mem(a["r"]) or _is_mem(b["r"])
    for name in names:
        R = by_env[name]
        for idx, key, mode, rec in R.get("res", ()):
            if "st" in rec:
                bad = stats_check(rec["st"])
                if bad:
                    out.append((name, idx, key, "stats", f"STATS {key}|{'ref' if name == base else 'new'}",
                                f"n={rec['st']['n']} cols(j, zeros, expected, z)={bad[:6]}"))
    return out


# --------------------------------------------------------------------------------------------
# Run


_CALL = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)\(")
_KW = re.compile(r"[(,]\s*([a-z_]+)=")


class Book:
    """Findings, coverage and counters of a run directory."""

    def __init__(self, out, names):
        self.out = out
        self.names = names
        self.path = os.path.join(out, "summary.json")
        if os.path.exists(self.path):
            self.s = json.load(open(self.path))
        else:
            self.s = {"envs": names, "cases": 0, "blocks": 0, "compared": 0, "sigs": {}, "coverage": {},
                      "outcomes": {}, "q": {}, "shape": {}, "calls": {}, "kwargs": {}, "stream_equal": 0,
                      "stats_checked": 0, "secs": {}, "hello": {}, "fresh_cases": 0, "seeds_done": []}
        self.f = open(os.path.join(out, "findings.jsonl"), "a")

    def add(self, seed, case_meta, by_env, diffs, fresh):
        s = self.s
        s["cases"] += 1
        if fresh:
            s["fresh_cases"] += 1
        s["q"][str(case_meta["q"])] = s["q"].get(str(case_meta["q"]), 0) + 1
        s["shape"][case_meta["shape"]] = s["shape"].get(case_meta["shape"], 0) + 1
        ref = by_env[self.names[0]]
        for name in self.names:
            s["secs"][name] = round(s["secs"].get(name, 0.0) + by_env[name].get("secs", 0.0), 2)
        for idx, key, mode, rec in ref.get("res", ()):
            s["blocks"] += 1
            k = f"{key}|{rec['r'][0]}"
            s["outcomes"][k] = s["outcomes"].get(k, 0) + 1
            if "st" in rec:
                s["stats_checked"] += 1
        for b in case_meta["blocks"]:
            for name in set(_CALL.findall(b[3])):
                s["calls"][name] = s["calls"].get(name, 0) + 1
            for kw in set(_KW.findall(b[3])):
                s["kwargs"][kw] = s["kwargs"].get(kw, 0) + 1
        for pair, idx, key, field, sig, detail in diffs:
            e = s["sigs"].setdefault(sig, {"n": 0, "seeds": [], "pairs": [], "example": None})
            e["n"] += 1
            if seed not in e["seeds"] and len(e["seeds"]) < 30:
                e["seeds"].append(seed)
            if pair not in e["pairs"]:
                e["pairs"].append(pair)
            if e["example"] is None:
                e["example"] = {"seed": seed, "pair": pair, "idx": idx, "detail": detail[:1500]}
            self.f.write(json.dumps({"seed": seed, "pair": pair, "idx": idx, "key": key, "field": field, "sig": sig,
                                     "detail": detail[:1500]}) + "\n")

    def save(self):
        self.f.flush()
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.s, f, indent=1, sort_keys=True)
        os.replace(tmp, self.path)


def run(args):
    envs = [parse_env(e) for e in args.env]
    names = [e[0] for e in envs]
    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    lo, hi = (int(x) for x in args.seeds.split(":"))
    step = int(args.step)
    seeds = list(range(lo, hi, step))
    book = Book(args.out, names)
    done = set()
    results = queue.Queue()
    per_env = max(1, args.jobs // len(envs))
    n_fresh = 1 if args.fresh > 0 and per_env > 1 else 0
    pools = {}
    for env in envs:
        ws = [Worker(env, tmp, results) for _ in range(per_env - n_fresh)]
        ws += [Worker(env, tmp, results, fresh=True) for _ in range(n_fresh)]
        pools[env[0]] = ws
    pending = {name: collections.deque() for name in names}
    fresh_q = {name: collections.deque() for name in names}
    for s in seeds:
        if s in done:
            continue
        is_fresh = n_fresh and (int(hashlib.sha256(str(s).encode()).hexdigest(), 16) % 1000) < args.fresh * 1000
        for name in names:
            (fresh_q if is_fresh else pending)[name].append(s)
    fresh_seeds = set(fresh_q[names[0]])
    partial = collections.defaultdict(dict)
    t_start = time.time()
    last_save = time.time()
    total = sum(len(pending[n]) + len(fresh_q[n]) for n in names[:1])
    finished = 0
    stop = False
    while True:
        now = time.time()
        if args.time_limit and now - t_start > args.time_limit:
            if args.cmd == "smoke":
                break
            stop = True
        for name in names:
            for w in pools[name]:
                if w.busy is None and not stop:
                    q = fresh_q[name] if w.fresh else pending[name]
                    if not q and w.fresh:
                        q = pending[name]
                    if q:
                        w.submit(q.popleft())
                elif w.busy is not None and now - w.since > CASE_TIMEOUT:
                    seed = w.busy
                    partial[seed][name] = {"crash": {"kind": "case-timeout", "secs": CASE_TIMEOUT, "env": name}}
                    w.restart()
        busy = any(w.busy is not None for ws in pools.values() for w in ws)
        if not busy and (stop or not any(pending[n] or fresh_q[n] for n in names)):
            break
        try:
            w, proc, msg = results.get(timeout=2.0)
        except queue.Empty:
            msg = "idle"
            w = None
        if w is not None and proc is w.proc:
            if msg is None:
                if w.busy is not None:
                    rc = proc.wait()
                    time.sleep(0.2)
                    partial[w.busy][w.name] = {"crash": {"kind": f"exit {rc}", "stderr": list(w._err)[-8:], "env": w.name}}
                    w.busy = None
                if not w.fresh:
                    w.restart()
            else:
                seed = msg["seed"]
                partial[seed][w.name] = msg
                w.cases += 1
                if w.fresh:
                    proc.wait()
                w.busy = None
                if not w.fresh and _rss_mb(proc.pid) > RECYCLE_MB:
                    # A long-lived worker's heap only grows; near FUZZ_DEM_MEM_GB every big
                    # allocation of the next cases would fail one-sided (RESOURCE).
                    book.s["recycled"] = book.s.get("recycled", 0) + 1
                    w.restart()
        for seed in [s for s, d in partial.items() if len(d) == len(names)]:
            by_env = partial.pop(seed)
            case = gen.make_case(seed)
            diffs = compare_case(by_env, names)
            book.add(seed, case, by_env, diffs, seed in fresh_seeds)
            book.s["after_memory_error"] = AFTER_MEMORY_ERROR[0]
            finished += 1
            if diffs and args.keep_raw:
                with open(os.path.join(args.out, "raw.jsonl"), "a") as f:
                    f.write(json.dumps({"seed": seed, "by_env": by_env}) + "\n")
        if time.time() - last_save > 30:
            for name in names:
                h = next((w.hello for w in pools[name] if w.hello), None)
                if h:
                    book.s["hello"][name] = h
            book.s["elapsed"] = round(time.time() - t_start, 1)
            book.save()
            last_save = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {finished}/{total} cases, {len(book.s['sigs'])} signatures", flush=True)
    for ws in pools.values():
        for w in ws:
            w.kill()
            if w.hello:
                book.s["hello"][w.name] = w.hello
    book.s["elapsed"] = round(time.time() - t_start, 1)
    book.save()
    print(f"done: {finished} cases, {len(book.s['sigs'])} signatures", flush=True)
    summary(args)
    if args.cmd == "smoke" and (not finished or finished != total):
        raise SystemExit(f"incomplete smoke run: {finished}/{total} cases")


# --------------------------------------------------------------------------------------------
# Summary


def summary(args):
    s = json.load(open(os.path.join(args.out, "summary.json")))
    print(f"cases {s['cases']} (fresh-process {s.get('fresh_cases', 0)}), blocks {s['blocks']}, "
          f"stats-checked sampler calls {s['stats_checked']}, envs {s['envs']}")
    print("q:", json.dumps(s["q"], sort_keys=True), " shapes:", json.dumps(s["shape"], sort_keys=True))
    print("env cpu-seconds:", json.dumps(s["secs"]))
    sigs = sorted(s["sigs"].items(), key=lambda kv: -kv[1]["n"])
    print(f"{len(sigs)} signatures:")
    for i, (sig, e) in enumerate(sigs):
        print(f"  [{i}] n={e['n']} seeds={e['seeds'][:5]} pairs={e['pairs']}\n      {sig}\n      {e['example']['detail'][:600]}")


# --------------------------------------------------------------------------------------------
# Shrink


class Runner:
    """Persistent workers of two envs for shrinking; `run(case)` gives their two results."""

    def __init__(self, envs, tmp):
        self.envs = envs
        self.tmp = tmp
        self.procs = {}

    def _proc(self, env):
        p = self.procs.get(env[0])
        if p is None or p.poll() is not None:
            p = subprocess.Popen(["nice", "-n", "19", env[1], "-P", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, cwd=self.tmp, env=env_vars(env[2], self.tmp), bufsize=1)
            json.loads(p.stdout.readline())
            self.procs[env[0]] = p
        return p

    def run(self, case):
        out = {}
        for env in self.envs:
            p = self._proc(env)
            try:
                p.stdin.write(json.dumps({"id": 0, "case": case}) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                out[env[0]] = json.loads(line) if line else {"crash": {"kind": f"exit {p.wait()}"}}
            except (BrokenPipeError, ValueError):
                out[env[0]] = {"crash": {"kind": f"exit {p.wait()}"}}
        return out

    def close(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.kill()


def _has_sig(by_env, names, sig):
    return any(d[4] == sig for d in compare_case(by_env, names))


def shrink_case(case, names, runner, sig, target_idx, max_tests):
    tests = [0]

    def ok(blocks):
        if tests[0] >= max_tests:
            return False
        tests[0] += 1
        c = dict(case, blocks=blocks)
        return _has_sig(runner.run(c), names, sig)

    blocks = case["blocks"]
    keep = [b for b in blocks if b[0] == target_idx]
    # ddmin over the other blocks (preserving order and their seeds).
    others = [b for b in blocks if b[0] != target_idx]
    n = 2
    while others and tests[0] < max_tests:
        chunk = max(1, len(others) // n)
        reduced = False
        for i in range(0, len(others), chunk):
            trial = others[:i] + others[i + chunk:]
            cand = sorted(trial + keep, key=lambda b: b[0])
            if ok(cand):
                others = trial
                n = max(2, n - 1)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(others), n * 2)
    blocks = sorted(others + keep, key=lambda b: b[0])
    # Lines of the model-building blocks.
    for bi, b in enumerate(blocks):
        if b[1] not in ("build", "dem/build"):
            continue
        lines = b[3].split("\n")
        i = 0
        while i < len(lines) and tests[0] < max_tests:
            ln = lines[i]
            if ln.startswith("c.add") or ln.startswith("    ErrorMechanism("):
                trial = lines[:i] + lines[i + 1:]
                cand = [list(x) for x in blocks]
                cand[bi][3] = "\n".join(trial)
                if ok(cand):
                    lines = trial
                    blocks = cand
                    continue
            i += 1
    return dict(case, blocks=blocks), tests[0]


def reproducer(case, names, sig, by_env):
    pre = open(os.path.join(HERE, "helpers.py")).read()
    out = [f"# fuzz-dem reproducer: case seed {case['seed']} (shape {case['shape']}, q {case['q']})",
           f"# signature: {sig}", f"# envs compared: {names}",
           "# run: python -P THIS_FILE   (in each env; diff the outputs)", pre,
           "import hashlib as _h, random as _rm, json as _js",
           "def _seed(s):\n    _rm.seed(s)\n    np.random.seed(s % 2 ** 32)",
           "def _rng():\n    s = np.random.get_state()\n    return (_h.sha256(repr(_rm.getstate()).encode()).hexdigest()[:12], "
           "_h.sha256(s[1].tobytes() + repr(s[2:]).encode()).hexdigest()[:12])",
           "def _show(v):\n    if isinstance(v, np.ndarray):\n        return f'ndarray {v.dtype.str} {v.shape} {v.strides} "
           "W={v.flags.writeable} O={v.flags.owndata} C={v.flags.c_contiguous} sha={_h.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:12]}'\n"
           "    if isinstance(v, (list, tuple)) and not isinstance(v, str):\n        return type(v).__name__ + '(' + ', '.join(_show(x) for x in v) + ')'\n"
           "    return repr(v)[:2000]", ""]
    for idx, key, mode, src in case["blocks"]:
        out.append(f"# ---- block {idx}: {key} ({mode})")
        out.append(f"_seed({(int(case['seed']) * 1009 + idx) % (2 ** 63)})")
        out.append("_ = None\ntry:")
        out.extend("    " + ln for ln in src.split("\n"))
        out.append(f"    print({idx}, {key!r}, 'ok', _show(_))")
        out.append(f"except Exception as _e:\n    print({idx}, {key!r}, 'raise', type(_e).__name__, _strip(str(_e))[:2000])")
        out.append(f"print({idx}, 'rng', _rng())")
    return "\n".join(out) + "\n"


def shrink(args):
    s = json.load(open(os.path.join(args.out, "summary.json")))
    envs = [parse_env(e) for e in args.env]
    names = [e[0] for e in envs]
    rdir = os.path.join(args.out, "repro")
    os.makedirs(rdir, exist_ok=True)
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    sigs = sorted(s["sigs"].items(), key=lambda kv: -kv[1]["n"])
    todo = range(len(sigs)) if args.all else [int(x) for x in args.sig.split(",")]
    index = {}
    ipath = os.path.join(rdir, "index.json")
    if os.path.exists(ipath):
        index = json.load(open(ipath))
    for i in todo:
        sig, e = sigs[i]
        if sig in index:
            continue
        ex = e["example"]
        pair = ex["pair"]
        if "~" in pair:
            a, b = pair.split("~")
        else:
            a, b = names[0], pair
        sub = [env for env in envs if env[0] in (a, b)]
        if a != names[0] and names[0] not in (a, b):
            sub = [env for env in envs if env[0] == a] + [env for env in envs if env[0] == b]
        sub_names = [env[0] for env in sub]
        runner = Runner(sub, tmp)
        case = gen.make_case(ex["seed"])
        t0 = time.time()
        try:
            first = runner.run(case)
            if not _has_sig(first, sub_names, sig):
                index[sig] = {"seed": ex["seed"], "status": "not reproduced in a long-lived pair run (history-dependent?)"}
                continue
            small, ntests = shrink_case(case, sub_names, runner, sig, ex["idx"], args.max_tests)
        finally:
            runner.close()
        # Verify in fresh processes.
        runner = Runner(sub, tmp)
        try:
            res = runner.run(small)
            still = _has_sig(res, sub_names, sig)
        finally:
            runner.close()
        name = hashlib.sha256(sig.encode()).hexdigest()[:10]
        with open(os.path.join(rdir, name + ".py"), "w") as f:
            f.write(reproducer(small, sub_names, sig, res))
        diffs = [d for d in compare_case(res, sub_names) if d[4] == sig]
        with open(os.path.join(rdir, name + ".diff"), "w") as f:
            f.write(f"signature: {sig}\nseed: {ex['seed']}\npairs seen: {e['pairs']}\n\n")
            for d in diffs:
                f.write(f"{d[0]} block {d[1]} {d[2]} {d[3]}:\n  {d[5]}\n")
        index[sig] = {"seed": ex["seed"], "file": name, "blocks": len(small["blocks"]), "tests": ntests,
                      "reproduced_fresh": still, "secs": round(time.time() - t0, 1)}
        with open(ipath, "w") as f:
            json.dump(index, f, indent=1)
        print(f"[{i}] {sig}: {name}.py blocks={len(small['blocks'])} tests={ntests} fresh={still}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "smoke"):
        p = sp.add_parser(name)
        p.add_argument("--env", action="append", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seeds", default="0:10" if name == "smoke" else "0:300")
        p.add_argument("--step", default="1")
        p.add_argument("--jobs", type=int, default=15)
        p.add_argument("--fresh", type=float, default=0.002)
        p.add_argument("--time-limit", type=float, default=0)
        p.add_argument("--keep-raw", action="store_true")
    p = sp.add_parser("shrink")
    p.add_argument("--env", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sig", default="0")
    p.add_argument("--all", action="store_true")
    p.add_argument("--max-tests", type=int, default=80)
    p = sp.add_parser("summary")
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "smoke":
        args.time_limit = min(args.time_limit or 150, 150)
        run(args)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "shrink":
        shrink(args)
    else:
        summary(args)


if __name__ == "__main__":
    main()
